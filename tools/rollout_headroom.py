"""VP the mover gains per decision when candidates are judged by policy rollouts.

Tree search with the value net adds ~2 VP at any budget, so the net cannot
tell candidate moves apart. This measures what a rollout judge could: at
sampled decisions of raw-policy games, each of the top ``--candidates``
moves by prior is applied and the game is played out ``--rollouts`` times
by the raw policy on all four seats, scored by the engine's final VP.

    .venv/bin/python tools/rollout_headroom.py --games 60 --decisions-per-game 8 \\
        --candidates 4 --rollouts 32 --workers 8 --seed 1 --out headroom.json

Base game ``i`` is ``value_selfplay``'s game ``i`` for the same seed (the
yardstick's setup distribution, T=1 over each seat's first
``EXPLORE_DECISIONS`` choices, argmax after), whatever ``--temperature``
says, so runs at different rollout temperatures judge the same decisions.
A rollout is a fresh ``PriorPlayer``: each seat samples its next
``--explore-decisions`` real choices at ``--temperature`` and plays argmax
after. Rollout ``j`` uses one seed for every candidate of a decision.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import time
from collections import defaultdict
from collections.abc import Callable, Hashable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from value_selfplay import (
    EXPLORE_DECISIONS,
    GameAborted,
    PriorPlayer,
    Step,
    _load_agent,
    play_game,
    sample_positions,
)

from bgai.agents.mcts import MCTSAgent
from bgai.arena.driver import SimState, advance, decision
from bgai.arena.series import table_setup_rng
from bgai.arena.setups import sample_setup
from bgai.arena.snapshot import decision_kind, vps
from bgai.engine.tm.apply import EngineError
from bgai.training.worker_env import pin_single_thread_env
from bgai.training.worker_pool import shielded_pool

DEFAULT_CHECKPOINT = Path("data/checkpoints/arch/base_v7mu26_aux05/best.pt")
BASE_TEMPERATURE = 1.0
"""``value_selfplay``'s ``--temperature`` default, which is also the default
rollout temperature."""
MAX_DECISIONS = 5000
"""``run_game``'s decision cap."""


@dataclass(frozen=True)
class RolloutConfig:
    checkpoint: str
    seed: int
    decisions_per_game: int
    candidates: int
    rollouts: int
    temperature: float
    explore_decisions: int


@dataclass(frozen=True)
class DecisionSample:
    """One sampled decision. ``vp[c][j]`` and ``share[c][j]`` are the mover's
    final VP and VP share in rollout ``j`` after candidate ``c``; candidate 0
    is the prior argmax."""

    game: int
    step: int
    round: int
    kind: str
    faction: str
    offer_size: int
    priors: tuple[float, ...]
    vp: tuple[tuple[int, ...], ...]
    share: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class GameOutcome:
    game: int
    seats: int
    choice_decisions: int | None
    """Decisions of the base game with 2+ legal moves, None if it aborted."""
    samples: tuple[DecisionSample, ...]
    errors: tuple[str, ...]
    rollouts: int


# -- estimator ----------------------------------------------------------------


@dataclass(frozen=True)
class Gain:
    crossfit: float
    naive: float
    switched_half: float
    """Share of the two half-selections that left candidate 0."""
    switched_full: bool


def rollout_gain(scores: np.ndarray) -> Gain:
    """Gain over candidate 0 from choosing by rollout means; ``scores`` is
    ``[candidate, rollout]`` with an even rollout count.

    ``crossfit`` picks the best candidate on one half of the rollouts and
    scores ``mean(pick) - mean(candidate 0)`` on the other half, averaged
    over both directions: unbiased for the gain of selecting with R/2
    rollouts. ``naive`` is ``max(mean) - mean(candidate 0)`` over all
    rollouts, biased up by selecting and scoring on the same noise. Ties go
    to the lower index, so candidate 0 keeps a tie."""
    scores = np.asarray(scores, dtype=np.float64)
    half, odd = divmod(scores.shape[1], 2)
    if odd or half == 0:
        raise ValueError(f"need an even, positive rollout count, got {scores.shape[1]}")
    first, second = scores[:, :half].mean(axis=1), scores[:, half:].mean(axis=1)
    pick_first, pick_second = int(np.argmax(first)), int(np.argmax(second))
    full = scores.mean(axis=1)
    return Gain(
        crossfit=float(
            (second[pick_first] - second[0] + first[pick_second] - first[0]) / 2
        ),
        naive=float(full.max() - full[0]),
        switched_half=((pick_first != 0) + (pick_second != 0)) / 2,
        switched_full=bool(np.argmax(full) != 0),
    )


# -- rollouts -----------------------------------------------------------------


def top_candidates(priors: np.ndarray, count: int) -> list[int]:
    """Offer indices of the ``count`` highest priors, best first; ties keep
    offer order, so index 0 is the move ``PriorPlayer`` plays at argmax."""
    return [int(i) for i in np.argsort(-priors, kind="stable")[:count]]


def play_out(sim: SimState, player: PriorPlayer, rng: random.Random) -> dict[str, int]:
    """Final VPs after ``player`` plays every seat from ``sim`` to the end."""
    while (pending := decision(sim)) is not None:
        if sim.decisions >= MAX_DECISIONS:
            raise GameAborted(f"decision cap exceeded ({MAX_DECISIONS})")
        faction, offer = pending
        sim = advance(sim, player.choose_sim(sim, faction, offer, rng), current=pending)
    return vps(sim.game)


def evaluate_decision(
    cfg: RolloutConfig, agent: MCTSAgent, game: int, index: int, step: Step
) -> DecisionSample:
    """Rollouts for every candidate at ``step``. Raises ``EngineError`` or
    ``GameAborted`` if any candidate or rollout fails."""
    priors, _value = agent._evaluate(step.sim.game, step.faction, step.offer)
    picks = top_candidates(priors, cfg.candidates)
    vp_rows, share_rows = [], []
    for pick in picks:
        after = advance(step.sim, step.offer[pick], current=(step.faction, step.offer))
        vp_row, share_row = [], []
        for j in range(cfg.rollouts):
            player = PriorPlayer(agent, cfg.temperature, cfg.explore_decisions)
            final = play_out(after, player, random.Random(f"{cfg.seed}:{game}:{index}:{j}"))
            total = sum(final.values())
            vp_row.append(final[step.faction])
            share_row.append(final[step.faction] / total if total else 0.0)
        vp_rows.append(tuple(vp_row))
        share_rows.append(tuple(share_row))
    return DecisionSample(
        game=game,
        step=index,
        round=step.sim.game.round,
        kind=decision_kind(step.sim),
        faction=step.faction,
        offer_size=len(step.offer),
        priors=tuple(float(priors[p]) for p in picks),
        vp=tuple(vp_rows),
        share=tuple(share_rows),
    )


def evaluate_game(cfg: RolloutConfig, agent: MCTSAgent, game: int) -> GameOutcome:
    setup = sample_setup(table_setup_rng(cfg.seed, game))
    base = PriorPlayer(agent, BASE_TEMPERATURE, EXPLORE_DECISIONS)
    try:
        traj = play_game(setup, base, random.Random(f"{cfg.seed}:{game}"))
    except GameAborted as exc:
        return GameOutcome(
            game, len(setup.factions), None, (), (f"game {game} ({setup.game_id}): {exc}",), 0
        )
    picks = sample_positions(
        traj, cfg.decisions_per_game, random.Random(f"{cfg.seed}:positions:{game}")
    )
    samples: list[DecisionSample] = []
    errors: list[str] = []
    for index in picks:
        try:
            samples.append(evaluate_decision(cfg, agent, game, index, traj.steps[index]))
        except (EngineError, GameAborted) as exc:
            errors.append(f"game {game} ({setup.game_id}) step {index}: {exc}")
    return GameOutcome(
        game=game,
        seats=len(setup.factions),
        choice_decisions=sum(len(s.offer) > 1 for s in traj.steps),
        samples=tuple(samples),
        errors=tuple(errors),
        rollouts=sum(len(s.vp) * cfg.rollouts for s in samples),
    )


# -- report -------------------------------------------------------------------


def mean_se(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return math.nan, math.nan
    mean = sum(values) / n
    if n == 1:
        return mean, math.nan
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)


def _gain_row(samples: Sequence[DecisionSample]) -> dict:
    vp = [rollout_gain(np.array(s.vp)) for s in samples]
    share = [rollout_gain(np.array(s.share)) for s in samples]
    vp_mean, vp_se = mean_se([g.crossfit for g in vp])
    share_mean, share_se = mean_se([g.crossfit for g in share])
    return {
        "decisions": len(samples),
        "vp_gain": vp_mean,
        "vp_gain_se": vp_se,
        "vp_gain_naive": mean_se([g.naive for g in vp])[0],
        "share_gain": share_mean,
        "share_gain_se": share_se,
        "share_gain_naive": mean_se([g.naive for g in share])[0],
        "switch_rate_half": mean_se([g.switched_half for g in vp])[0],
        "switch_rate_full": mean_se([float(g.switched_full) for g in vp])[0],
    }


def _breakdown(
    samples: Sequence[DecisionSample], key: Callable[[DecisionSample], Hashable]
) -> dict[str, dict]:
    groups: dict[Hashable, list[DecisionSample]] = defaultdict(list)
    for sample in samples:
        groups[key(sample)].append(sample)
    return {str(k): _gain_row(groups[k]) for k in sorted(groups)}


def summarize(outcomes: Sequence[GameOutcome]) -> dict:
    samples = [s for o in outcomes for s in o.samples]
    played = [o for o in outcomes if o.choice_decisions is not None]
    decisions_per_seat = mean_se([o.choice_decisions / o.seats for o in played])[0]
    overall = _gain_row(samples)
    by_game = [
        mean_se([rollout_gain(np.array(s.vp)).crossfit for s in o.samples])[0]
        for o in played
        if o.samples
    ]
    variances = [np.var(np.array(s.vp), axis=1, ddof=1).mean() for s in samples]
    paired = [
        np.var(np.array(s.vp)[1:] - np.array(s.vp)[0], axis=1, ddof=1).mean()
        for s in samples
        if len(s.vp) > 1
    ]
    return {
        **overall,
        "vp_gain_se_by_game": mean_se(by_game)[1],
        "games": len(played),
        "errors": sum(len(o.errors) for o in outcomes),
        "rollouts": sum(o.rollouts for o in outcomes),
        "choice_decisions_per_seat_per_game": decisions_per_seat,
        "projected_vp_gain_per_seat_per_game": overall["vp_gain"] * decisions_per_seat,
        "projected_vp_gain_se": overall["vp_gain_se"] * decisions_per_seat,
        "projection_note": "first-order: mean per-decision gain x decisions per seat, "
        "assumes gains add across a seat's decisions",
        "rollout_vp_sd": math.sqrt(float(np.mean(variances))) if variances else math.nan,
        "rollout_vp_sd_of_paired_difference": math.sqrt(float(np.mean(paired)))
        if paired else math.nan,
        "by_round": _breakdown(samples, lambda s: s.round),
        "by_kind": _breakdown(samples, lambda s: s.kind),
    }


def format_summary(summary: dict) -> str:
    def row(label: str, r: dict) -> str:
        return (
            f"{label:<16}{r['decisions']:>6}  {r['vp_gain']:+7.3f} +/- {r['vp_gain_se']:.3f}"
            f"  {r['vp_gain_naive']:+7.3f}  {r['share_gain']:+8.5f} +/- {r['share_gain_se']:.5f}"
            f"  {r['switch_rate_half']:6.3f}  {r['switch_rate_full']:6.3f}"
        )

    s = summary
    lines = [
        f"{'':<16}{'n':>6}  {'VP gain (crossfit)':<19}  {'naive':>7}  "
        f"{'share gain (crossfit)':<22}  {'sw R/2':>6}  {'sw R':>6}",
        row("all decisions", s),
        *(row(f"round {k}", r) for k, r in s["by_round"].items()),
        *(row(f"kind {k}", r) for k, r in s["by_kind"].items()),
        f"VP gain SE with games as the unit: {s['vp_gain_se_by_game']:.3f}",
        f"2+-move decisions per seat per game: {s['choice_decisions_per_seat_per_game']:.1f}",
        f"projected VP gain per seat per game: {s['projected_vp_gain_per_seat_per_game']:+.1f}"
        f" +/- {s['projected_vp_gain_se']:.1f} ({s['projection_note']})",
        f"per-rollout SD of mover final VP: {s['rollout_vp_sd']:.2f}; of the paired"
        f" difference to candidate 0: {s['rollout_vp_sd_of_paired_difference']:.2f}",
        f"games {s['games']}, rollouts {s['rollouts']}, errors {s['errors']}",
    ]
    return "\n".join(lines)


# -- workers ------------------------------------------------------------------

_WORKER: dict[str, MCTSAgent] = {}


def _init_worker(checkpoint: str) -> None:
    _WORKER["agent"] = _load_agent(checkpoint)


def _run_game(task: tuple[RolloutConfig, int]) -> GameOutcome:
    cfg, game = task
    return evaluate_game(cfg, _WORKER["agent"], game)


def run(cfg: RolloutConfig, games: int, workers: int) -> list[GameOutcome]:
    tasks = [(cfg, game) for game in range(games)]
    outcomes: list[GameOutcome] = []

    def collect(outcome: GameOutcome) -> None:
        outcomes.append(outcome)
        print(
            f"game {outcome.game:>4}: {len(outcome.samples)} decisions, "
            f"{len(outcome.errors)} errors ({len(outcomes)}/{games})",
            flush=True,
        )

    if workers == 1:
        _init_worker(cfg.checkpoint)
        for task in tasks:
            collect(_run_game(task))
    else:
        pin_single_thread_env()  # spawned workers inherit it before importing torch
        with shielded_pool(
            mp.get_context("spawn"),
            processes=workers,
            initializer=_init_worker,
            initargs=(cfg.checkpoint,),
        ) as pool:
            for outcome in pool.imap_unordered(_run_game, tasks):
                collect(outcome)
    return sorted(outcomes, key=lambda o: o.game)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=60)
    parser.add_argument("--decisions-per-game", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--rollouts", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=BASE_TEMPERATURE,
                        help="prior temperature of rollout sampling; 0 rolls out at argmax")
    parser.add_argument("--explore-decisions", type=int, default=EXPLORE_DECISIONS,
                        help="each seat's first N real choices of a rollout sample the prior")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    if min(args.games, args.decisions_per_game, args.workers) < 1 or args.candidates < 2:
        raise SystemExit("--games, --decisions-per-game, --workers >= 1 and --candidates >= 2")
    if args.rollouts < 2 or args.rollouts % 2:
        raise SystemExit("--rollouts must be even and >= 2")

    cfg = RolloutConfig(
        checkpoint=str(args.ckpt),
        seed=args.seed,
        decisions_per_game=args.decisions_per_game,
        candidates=args.candidates,
        rollouts=args.rollouts,
        temperature=args.temperature,
        explore_decisions=args.explore_decisions,
    )
    started = time.perf_counter()
    outcomes = run(cfg, args.games, args.workers)
    summary = {
        **summarize(outcomes),
        "wall_seconds": round(time.perf_counter() - started, 1),
        "workers": args.workers,
    }
    print(format_summary(summary))
    print(f"wall time {summary['wall_seconds']:.0f}s on {args.workers} workers")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "config": asdict(cfg),
                "base_temperature": BASE_TEMPERATURE,
                "base_explore_decisions": EXPLORE_DECISIONS,
                "summary": summary,
                "errors": [e for o in outcomes for e in o.errors],
                "decisions": [asdict(s) for o in outcomes for s in o.samples],
            }
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
