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
SAMPLE_WHOLE_ROLLOUT = MAX_DECISIONS
"""An ``explore`` no seat can exhaust: every choice of a rollout is sampled."""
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


def play_out(sim: SimState, player: PriorPlayer, rng: random.Random) -> FinalVps:
    """Final VPs after ``player`` plays every seat from ``sim`` to the end."""
    while (pending := decision(sim)) is not None:
        if sim.decisions >= MAX_DECISIONS:
            raise GameAborted(f"decision cap exceeded ({MAX_DECISIONS})")
        faction, offer = pending
        sim = advance(sim, player.choose_sim(sim, faction, offer, rng), current=pending)
    return vps(sim.game)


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
) -> list[list[FinalVps | Exception]]:
    """``[candidate][rollout]`` final VPs after playing ``offer[pick]`` from
    ``sim``, or the ``EngineError``/``GameAborted`` that ended that rollout.

    Rollout ``j`` is seeded ``f"{seed}:{j}"`` for every candidate, so the
    candidates of one decision are compared on common random numbers.
    ``sim`` is immutable and ``advance`` returns a new state, so the live
    game is never touched."""
    rows: list[list[FinalVps | Exception]] = []
    for pick in picks:
        try:
            after = advance(sim, offer[pick], current=(faction, offer))
        except EngineError as exc:
            rows.append([exc] * rollouts)
            continue
        row: list[FinalVps | Exception] = []
        for j in range(rollouts):
            player = PriorPlayer(agent, temperature, explore)
            try:
                row.append(play_out(after, player, random.Random(f"{seed}:{j}")))
            except (EngineError, GameAborted) as exc:
                row.append(exc)
        rows.append(row)
    return rows


def _share(vp: int, total: int) -> float:
    return vp / total if total else 0.0


OBJECTIVES: dict[str, Callable[[int, int, float], float]] = {
    "vp": lambda vp, total, w: float(vp),
    "share": lambda vp, total, w: _share(vp, total),
    "mix": lambda vp, total, w: _share(vp, total) + w * vp / VP_SCALE,
}
"""The mover's score for one finished rollout, from (own VP, table VP, ``w``)."""


class RolloutAgent:
    """Plays the top-prior candidate whose rollouts end best for the mover.

    Each decision with a real choice takes the ``cands`` highest-prior
    moves and scores each by the mean ``obj`` over ``rollouts`` rollouts
    (``rollout_finals``). Ties, and decisions where no rollout survives,
    go to the higher prior. ``explore`` is how many of each seat's next
    real choices a rollout samples at ``temp`` before it plays argmax.

    Rollout ``j`` of a decision is seeded from ``(seed, setup game id,
    sim.decisions, j)``. ``sim.decisions`` is the driver's own per-game
    decision count, so the agent keeps no per-game state: one instance can
    hold every seat of a table and play table after table, and a game is
    reproducible from its setup and ``seed`` alone. The arena ``rng`` is
    not used.
    """

    def __init__(
        self,
        checkpoint_path: Path | None = None,
        name: str = "rollout",
        cands: int = 4,
        rollouts: int = 8,
        temp: float = 1.0,
        explore: int = SAMPLE_WHOLE_ROLLOUT,
        obj: str = "vp",
        w: float = 1.0,
        seed: int = 0,
        device: str = "cpu",
        net: PolicyValueNet | None = None,
    ) -> None:
        if obj not in OBJECTIVES:
            raise ValueError(f"unknown obj {obj!r} (available: {sorted(OBJECTIVES)})")
        if cands < 1 or rollouts < 1:
            raise ValueError(f"cands and rollouts must be >= 1, got {cands} and {rollouts}")
        self.name = name
        self.cands = cands
        self.rollouts = rollouts
        self.temp = temp
        self.explore = explore
        self.obj = obj
        self.w = w
        self.seed = seed
        # the one loaded net: this decision's prior and every rollout's policy
        self._policy = MCTSAgent(checkpoint_path, simulations=0, device=device, net=net)
        self._counters: Counter[str] = Counter(
            decisions=0, rollouts=0, rollout_errors=0, switches=0
        )

    @property
    def counters(self) -> dict[str, int]:
        """Totals since construction: ``decisions`` judged by rollouts,
        ``rollouts`` started, ``rollout_errors`` among them, and ``switches``
        away from the prior argmax."""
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
        if len(offer) == 1:
            return offer[0]
        priors, _value = self._policy._evaluate(sim.game, faction, offer)
        picks = top_candidates(priors, self.cands)
        if len(picks) == 1:
            return offer[picks[0]]
        finals = rollout_finals(
            self._policy,
            sim,
            faction,
            offer,
            picks,
            rollouts=self.rollouts,
            temperature=self.temp,
            explore=self.explore,
            seed=f"{self.seed}:{sim.game.setup.game_id}:{sim.decisions}",
        )
        score = OBJECTIVES[self.obj]
        best, best_mean, errors = picks[0], -np.inf, 0
        for pick, row in zip(picks, finals, strict=True):
            scores = [
                score(final[faction], sum(final.values()), self.w)
                for final in row
                if not isinstance(final, Exception)
            ]
            errors += len(row) - len(scores)
            # strict: an equal mean keeps the earlier, higher-prior candidate
            if scores and (mean := sum(scores) / len(scores)) > best_mean:
                best, best_mean = pick, mean
        self._counters.update(
            decisions=1,
            rollouts=len(picks) * self.rollouts,
            rollout_errors=errors,
            switches=int(best != picks[0]),
        )
        return offer[best]
