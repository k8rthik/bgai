"""Policy rollouts scored by the engine, and the agent that plays by them.

A rollout applies one candidate move and lets the raw policy play every
seat to the end of the game; the engine's final VPs are the score. The
value net cannot tell candidate moves apart (tree search on it adds ~2 VP
a game), full-game rollouts can: ``tools/rollout_headroom.py`` measures
the per-decision gain with the same ``rollout_finals`` this agent plays by.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bgai.agents.mcts import MCTSAgent
from bgai.arena.driver import SimState, advance, decision
from bgai.arena.snapshot import vps
from bgai.data.ledger_parser import ParsedCommand
from bgai.engine.tm.apply import EngineError
from bgai.engine.tm.state import GameState
from bgai.training.model import PolicyValueNet

MAX_DECISIONS = 5000
"""``run_game``'s decision cap."""
ROLLOUT_EXPLORE = 10
"""Real choices each seat samples in a rollout before it plays argmax: the
window ``tools/rollout_headroom.py`` measured the rollout gain with."""
DEFAULT_CANDS = 4
DEFAULT_ROLLOUTS = 8
VP_SCALE = 150.0
"""The aux head's VP unit, which ``MCTSAgent.vp_weight`` mixes in too."""

FinalVps = dict[str, int]


class GameAborted(Exception):
    """The arena recorded an error (engine rejection or decision cap)."""


class PriorPlayer:
    """Every seat of one game, played from the net's prior.

    One ``MCTSAgent._evaluate`` per decision, the root expansion of a
    search. Its argmax is the move ``MCTSAgent(simulations=1)`` plays,
    since a lone PUCT descent from an unvisited root picks the top prior,
    in half the time (measured 0.26 vs 0.51 s a game). Each seat's first
    ``explore`` real choices
    sample the prior at ``temperature`` instead; build one player per game.
    """

    name = "prior"

    def __init__(self, agent: MCTSAgent, temperature: float, explore: int) -> None:
        self.agent = agent
        self.temperature = temperature
        self.explore = explore
        self._choices: Counter[str] = Counter()

    def choose_sim(
        self, sim: SimState, faction: str, offer: tuple[ParsedCommand, ...], rng: random.Random
    ) -> ParsedCommand:
        if len(offer) == 1:
            return offer[0]
        # search() would re-enumerate the offer run_game already holds
        priors, _value = self.agent._evaluate(sim.game, faction, offer)
        return self.pick(faction, offer, priors, rng)

    def pick(
        self,
        faction: str,
        offer: tuple[ParsedCommand, ...],
        priors: np.ndarray,
        rng: random.Random,
    ) -> ParsedCommand:
        """The move for a real choice whose ``priors`` are already known."""
        priors = priors.astype(np.float64)
        sample = self.temperature > 0 and self._choices[faction] < self.explore
        self._choices[faction] += 1
        if not sample:
            return offer[int(np.argmax(priors))]
        # relative to the top prior, so a low temperature cannot underflow every weight
        weights = (priors / priors.max()) ** (1.0 / self.temperature)
        return rng.choices(offer, weights=weights.tolist())[0]


def top_candidates(priors: np.ndarray, count: int) -> list[int]:
    """Offer indices of the ``count`` highest priors, best first; ties keep
    offer order, so index 0 is the move ``PriorPlayer`` plays at argmax."""
    return [int(i) for i in np.argsort(-priors, kind="stable")[:count]]


Rollout = tuple[SimState, PriorPlayer, random.Random]
"""Where one rollout starts, who plays it, and its random stream."""


def _next_choice(
    sim: SimState,
) -> tuple[SimState, tuple[str, tuple[ParsedCommand, ...]] | None]:
    """``sim`` played through its forced moves, with the pending decision
    that has a real choice, or None at the end of the game."""
    while (pending := decision(sim)) is not None:
        if sim.decisions >= MAX_DECISIONS:
            raise GameAborted(f"decision cap exceeded ({MAX_DECISIONS})")
        if len(pending[1]) > 1:
            return sim, pending
        sim = advance(sim, pending[1][0], current=pending)
    return sim, None


def play_outs(agent: MCTSAgent, starts: Sequence[Rollout]) -> list[FinalVps | Exception]:
    """Final VPs of every rollout in ``starts``, each played to the end by
    its own player on every seat, or the ``EngineError``/``GameAborted``
    that ended it.

    The rollouts step in lockstep, so each step is one forward pass over
    every rollout still facing a choice: evaluating positions is most of a
    rollout's cost, and 32 of them take a quarter of the time in one pass
    that they take one by one (1.9x on whole rollouts). Each rollout draws
    only from its own ``rng``. A batched pass moves priors by ~1e-6, which
    can break an exact tie between two moves differently than a single
    pass does, so a rollout matches one played alone in distribution, not
    move for move."""
    results: list[FinalVps | Exception | None] = [None] * len(starts)
    live = {i: sim for i, (sim, _player, _rng) in enumerate(starts)}
    while live:
        asking = []
        for i in list(live):
            try:
                sim, pending = _next_choice(live[i])
            except (EngineError, GameAborted) as exc:
                results[i] = exc
                del live[i]
                continue
            if pending is None:
                results[i] = vps(sim.game)
                del live[i]
            else:
                live[i] = sim
                asking.append((i, pending))
        if not asking:
            break
        evaluations = agent._evaluate_many([(live[i].game, *pending) for i, pending in asking])
        for (i, pending), (priors, _value) in zip(asking, evaluations, strict=True):
            _sim, player, rng = starts[i]
            try:
                live[i] = advance(live[i], player.pick(*pending, priors, rng), current=pending)
            except EngineError as exc:
                results[i] = exc
                del live[i]
    return results  # type: ignore[return-value]


def rollout_finals(
    agent: MCTSAgent,
    sim: SimState,
    faction: str,
    offer: tuple[ParsedCommand, ...],
    picks: Sequence[int],
    *,
    rollouts: int,
    temperature: float,
    explore: int,
    seed: str,
    first: int = 0,
) -> list[list[FinalVps | Exception]]:
    """``[candidate][rollout]`` final VPs after playing ``offer[pick]`` from
    ``sim``, or the ``EngineError``/``GameAborted`` that ended that rollout.

    The rollouts are numbered from ``first``, and rollout ``j`` is seeded
    ``f"{seed}:{j}"`` for every candidate, so the candidates of one decision
    are compared on common random numbers, across calls too.
    ``sim`` is immutable and ``advance`` returns a new state, so the live
    game is never touched."""
    starts: list[Rollout] = []
    failed: dict[int, EngineError] = {}
    for pick in picks:
        try:
            after = advance(sim, offer[pick], current=(faction, offer))
        except EngineError as exc:
            failed[pick] = exc
            continue
        starts.extend(
            (after, PriorPlayer(agent, temperature, explore), random.Random(f"{seed}:{j}"))
            for j in range(first, first + rollouts)
        )
    finals = iter(play_outs(agent, starts))
    return [
        [failed[pick]] * rollouts if pick in failed else [next(finals) for _ in range(rollouts)]
        for pick in picks
    ]


def _share(vp: int, total: int) -> float:
    return vp / total if total else 0.0


OBJECTIVES: dict[str, Callable[[int, int, float], float]] = {
    "vp": lambda vp, total, w: float(vp),
    "share": lambda vp, total, w: _share(vp, total),
    "mix": lambda vp, total, w: _share(vp, total) + w * vp / VP_SCALE,
}
"""The mover's score for one finished rollout, from (own VP, table VP, ``w``)."""


Plan = tuple[tuple[int, int], ...]
"""Stages of one decision's rollouts, each ``(candidates kept, rollouts each
of them gets in this stage)``."""


def parse_plan(text: str) -> Plan:
    """``"4x16+2x48"`` -> ``((4, 16), (2, 48))``.

    Every stage compares at least two candidates on at least one rollout,
    and no stage keeps more candidates than the one before it."""
    try:
        plan = tuple(
            (int(keep), int(count))
            for keep, count in (stage.split("x") for stage in text.split("+"))
        )
    except ValueError:
        raise ValueError(f"plan must be KxN stages joined by '+', got {text!r}") from None
    for i, (keep, count) in enumerate(plan):
        if keep < 2 or count < 1:
            raise ValueError(f"plan stage {keep}x{count} needs K >= 2 and N >= 1 ({text!r})")
        if i and keep > plan[i - 1][0]:
            raise ValueError(f"plan stage {keep}x{count} keeps more than the stage before it")
    return plan


def _mean(scores: Sequence[float]) -> float:
    return sum(scores) / len(scores) if scores else float("nan")


def _ranked(picks: Sequence[int], scores: dict[int, list[float]]) -> list[int]:
    """``picks`` with a finished rollout, best mean first. The sort is
    stable, so an equal mean keeps the earlier, higher-prior candidate."""
    return sorted((pick for pick in picks if scores[pick]), key=lambda pick: -_mean(scores[pick]))


@dataclass(frozen=True)
class RolloutDecision:
    """One decision as ``RolloutAgent`` made it. Indices are into ``offer``."""

    offer: tuple[ParsedCommand, ...]
    candidates: tuple[int, ...]
    """The moves considered, best prior first; the first is the prior argmax."""
    means: tuple[float, ...]
    """Each candidate's mean objective over its surviving rollouts, NaN when
    none survived. Empty when no rollouts ran."""
    survivors: tuple[int, ...]
    """Rollouts per candidate that reached the end of the game. Under a
    staged plan a candidate dropped early has fewer than one kept on."""
    chosen: int
    rolled_out: bool
    """False for a forced move, a lone candidate and a skipped decision:
    ``chosen`` is then the prior argmax."""

    @property
    def move(self) -> ParsedCommand:
        return self.offer[self.chosen]

    @property
    def switched(self) -> bool:
        return self.chosen != self.candidates[0]


class RolloutAgent:
    """Plays the top-prior candidate whose rollouts end best for the mover.

    Each decision with a real choice takes the ``cands`` highest-prior
    moves and scores each by the mean ``obj`` over ``rollouts`` rollouts
    (``rollout_finals``). Ties, and decisions where no rollout survives,
    go to the higher prior. A rollout samples each seat's next ``explore``
    real choices at ``temp`` and plays argmax after; an ``explore`` of
    ``MAX_DECISIONS`` samples every choice to the end of the game.

    ``plan`` replaces ``cands`` and ``rollouts`` with successive halving
    (``parse_plan``): ``"4x16+2x48"`` gives the 4 highest priors 16
    rollouts each, then the 2 with the best mean 48 more each, and plays
    the better of those two by its mean over all 64. Later stages carry on
    numbering the rollouts, so survivors stay on common random numbers and
    nothing is played twice. A candidate with no finished rollout is never
    kept, and the stages stop once fewer than two candidates are left.
    ``cands=4,rollouts=8`` is the plan ``4x8``.

    A decision whose top prior is at least ``skip_above`` plays the prior
    argmax without rollouts: above 0.9 rollouts gained +0.29 VP a decision
    against +1.72 below 0.4. The default 1.0 never skips.

    Rollout ``j`` of a decision is seeded from ``(seed, setup game id,
    sim.decisions, j)``. ``sim.decisions`` is the driver's own per-game
    decision count, so the agent keeps no per-game state: one instance can
    hold every seat of a table and play table after table, and a game is
    reproducible from its setup and ``seed`` alone. The arena ``rng`` is
    not used.

    ``policy`` shares an already loaded net between agents, so a generator
    can seed one agent per game.
    """

    def __init__(
        self,
        checkpoint_path: Path | None = None,
        name: str = "rollout",
        cands: int | None = None,
        rollouts: int | None = None,
        temp: float = 1.0,
        explore: int = ROLLOUT_EXPLORE,
        obj: str = "vp",
        w: float = 1.0,
        seed: int | str = 0,
        device: str = "cpu",
        net: PolicyValueNet | None = None,
        skip_above: float = 1.0,
        policy: MCTSAgent | None = None,
        plan: str | None = None,
    ) -> None:
        if obj not in OBJECTIVES:
            raise ValueError(f"unknown obj {obj!r} (available: {sorted(OBJECTIVES)})")
        if plan is not None:
            if cands is not None or rollouts is not None:
                raise ValueError("plan replaces cands and rollouts: give one or the other")
            self.plan = parse_plan(plan)
        else:
            cands = DEFAULT_CANDS if cands is None else cands
            rollouts = DEFAULT_ROLLOUTS if rollouts is None else rollouts
            if cands < 1 or rollouts < 1:
                raise ValueError(f"cands and rollouts must be >= 1, got {cands} and {rollouts}")
            self.plan = ((cands, rollouts),)
        if not 0.0 < skip_above <= 1.0:
            raise ValueError(f"skip_above must be in (0, 1], got {skip_above}")
        self.name = name
        self.cands = self.plan[0][0]
        """Candidates the first stage rolls out."""
        self.rollouts = sum(count for _keep, count in self.plan)
        """Rollouts a candidate kept through every stage gets."""
        self.temp = temp
        self.explore = explore
        self.obj = obj
        self.w = w
        self.seed = seed
        self.skip_above = skip_above
        # the one loaded net: this decision's prior and every rollout's policy
        self._policy = policy or MCTSAgent(
            checkpoint_path, simulations=0, device=device, net=net
        )
        self._counters: Counter[str] = Counter(
            decisions=0, rollouts=0, rollout_errors=0, switches=0, skipped=0
        )

    @property
    def counters(self) -> dict[str, int]:
        """Totals since construction: ``decisions`` judged by rollouts,
        ``rollouts`` started, ``rollout_errors`` among them, ``switches``
        away from the prior argmax, and ``skipped`` decisions whose top
        prior reached ``skip_above``."""
        return dict(self._counters)

    def choose(
        self,
        state: GameState,
        faction: str,
        offer: tuple[ParsedCommand, ...],
        rng: random.Random,
    ) -> ParsedCommand:
        raise NotImplementedError(
            "RolloutAgent rolls out from the driver's SimState -- use choose_sim(); "
            "bgai.arena.sim.run_game does when the agent exposes it."
        )

    def choose_sim(
        self, sim: SimState, faction: str, offer: tuple[ParsedCommand, ...], rng: random.Random
    ) -> ParsedCommand:
        return self.decide(sim, faction, offer).move

    def decide(
        self, sim: SimState, faction: str, offer: tuple[ParsedCommand, ...]
    ) -> RolloutDecision:
        """The move for ``faction`` at ``sim`` and how it was reached."""

        def prior_move(picks: Sequence[int]) -> RolloutDecision:
            return RolloutDecision(offer, tuple(picks), (), (), picks[0], rolled_out=False)

        if len(offer) == 1:
            return prior_move([0])
        priors, _value = self._policy._evaluate(sim.game, faction, offer)
        picks = top_candidates(priors, self.cands)
        if len(picks) == 1:
            return prior_move(picks)
        # 1.0 never skips, even on a prior that saturates to exactly 1.0
        if self.skip_above < 1.0 and priors[picks[0]] >= self.skip_above:
            self._counters.update(skipped=1)
            return prior_move(picks)
        score = OBJECTIVES[self.obj]
        scores: dict[int, list[float]] = {pick: [] for pick in picks}
        alive, started, played = picks, 0, 0
        for keep, count in self.plan:
            if played:
                kept = _ranked(alive, scores)[:keep]
                # back in prior order, which is what breaks a tie in every stage
                alive = [pick for pick in alive if pick in kept]
                if len(alive) < 2:
                    break
            finals = rollout_finals(
                self._policy,
                sim,
                faction,
                offer,
                alive,
                rollouts=count,
                temperature=self.temp,
                explore=self.explore,
                seed=f"{self.seed}:{sim.game.setup.game_id}:{sim.decisions}",
                first=played,
            )
            for pick, row in zip(alive, finals, strict=True):
                scores[pick].extend(
                    score(final[faction], sum(final.values()), self.w)
                    for final in row
                    if not isinstance(final, Exception)
                )
            started += len(alive) * count
            played += count
        ranked = _ranked(alive, scores)
        best = ranked[0] if ranked else picks[0]
        survivors = tuple(len(scores[pick]) for pick in picks)
        self._counters.update(
            decisions=1,
            rollouts=started,
            rollout_errors=started - sum(survivors),
            switches=int(best != picks[0]),
        )
        return RolloutDecision(
            offer,
            tuple(picks),
            tuple(_mean(scores[pick]) for pick in picks),
            survivors,
            best,
            rolled_out=True,
        )
