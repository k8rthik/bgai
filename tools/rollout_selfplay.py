"""Self-play games played by RolloutAgent, kept as imitation records of its moves.

``RolloutAgent`` picks among the prior's top moves by full-game rollouts
and plays stronger than the prior it is built on. This plays it in every
seat and writes each decision as an imitation record whose ``chosen`` is
the agent's move, so the ordinary trainer distils the rollouts' judgement
into the policy (expert iteration).

Generate, merge beside the human set (which stays the only validation
data), train:

    .venv/bin/python tools/rollout_selfplay.py \\
        --ckpt data/checkpoints/arch/base_v7mu26_aux05/best.pt \\
        --games 2000 --workers 20 --skip 0.9 --out data/datasets/rollout_selfplay_v8
    .venv/bin/python tools/merge_shard_sets.py --out data/datasets/imitation_v8_ro \\
        data/datasets/imitation_v8 data/datasets/rollout_selfplay_v8
    .venv/bin/python -m bgai.training.train --shards data/datasets/imitation_v8_ro ...

Records carry ``weight = --policy-weight`` on the policy loss, a mover
rating above any ``--min-mover-mu`` cut, and ``period =
ROLLOUT_SELFPLAY_PERIOD``, which keeps them out of every validation split
and marks them as rollout self-play inside a merged set. Value and aux
targets are the finished game's, as in ``value_selfplay``. Each shard also
stores what the rollouts measured, which ``ImitationDataset`` ignores:
record ``r`` owns the next ``ro_counts[r]`` entries of ``ro_cand`` (offer
index, best prior first), ``ro_mean`` (mean objective, NaN when no rollout
survived) and ``ro_n`` (surviving rollouts). Under ``--plan`` a candidate
dropped after an early stage keeps the mean and count it was dropped on, so
``ro_n`` differs between the candidates of one record.

Game ``i`` is played by an agent seeded ``f"{seed}:{i}"`` on the setup
``selfplay_shards`` draws for it, so every game reproduces from
(checkpoint, options, seed, i) and two games on one setup still differ.
Rerunning the same command resumes a killed run.

Measured on two games with base_v7mu26_aux05 at ``--cands 2 --rollouts 2
--skip 0.9``, two processes on a MacBook: 300 s a game per process, 252
records a game, 30% of real choices skipped, and 44% of the records
switched away from the prior argmax. Two rollouts per candidate barely
separate two moves, so much of that 44% is rollout noise; ``ro_mean`` and
``ro_n`` are stored so a trainer can weight or filter by margin.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from bgai.agents.mcts import MCTSAgent
from bgai.agents.rollout import (
    DEFAULT_CANDS,
    DEFAULT_ROLLOUTS,
    ROLLOUT_EXPLORE,
    RolloutAgent,
    RolloutDecision,
)
from bgai.arena.driver import SimState
from bgai.arena.snapshot import vps
from bgai.data.ledger_parser import ParsedCommand
from bgai.engine.tm.setup import GameSetup
from bgai.training import selfplay_shards
from bgai.training.selfplay_shards import (
    ROLLOUT_SELFPLAY_PERIOD,
    GameOutput,
    PlayGame,
    play_game,
    selfplay_provenance,
    trajectory_records,
)


@dataclass(frozen=True)
class RunConfig:
    """What a shard's contents depend on. A resumed run must match it."""

    checkpoint_sha256: str
    seed: int
    games_per_shard: int
    cands: int | None
    rollouts: int | None
    temp: float
    explore: int
    obj: str
    w: float
    skip: float
    policy_weight: float
    only_rollout_decisions: bool


@dataclass(frozen=True)
class StagedRunConfig(RunConfig):
    """A ``--plan`` run, whose ``cands`` and ``rollouts`` are None. Its own
    class so a flat run's stored config is the one written before plans
    existed, and such a run still resumes."""

    plan: str


def allocation(cfg: RunConfig) -> dict[str, object]:
    """The ``RolloutAgent`` options that say where ``cfg`` spends rollouts."""
    if isinstance(cfg, StagedRunConfig):
        return {"plan": cfg.plan}
    return {"cands": cfg.cands, "rollouts": cfg.rollouts}


class _Teacher:
    """Every seat of one game, keeping each ``RolloutDecision`` in the order
    ``run_game`` asked for it."""

    name = "rollout"

    def __init__(self, agent: RolloutAgent) -> None:
        self.agent = agent
        self.decisions: list[RolloutDecision] = []

    def choose_sim(
        self, sim: SimState, faction: str, offer: tuple[ParsedCommand, ...], rng: random.Random
    ) -> ParsedCommand:
        made = self.agent.decide(sim, faction, offer)
        self.decisions.append(made)
        return made.move


def rollout_extra(decisions: list[RolloutDecision]) -> dict[str, np.ndarray]:
    """The rollout measurements of ``decisions``, flat with per-record counts."""
    return {
        "ro_counts": np.array([len(d.means) for d in decisions], dtype=np.int32),
        "ro_cand": np.array(
            [c for d in decisions if d.rolled_out for c in d.candidates], dtype=np.int16
        ),
        "ro_mean": np.array([m for d in decisions for m in d.means], dtype=np.float32),
        "ro_n": np.array([n for d in decisions for n in d.survivors], dtype=np.int16),
    }


def play_teacher_game(cfg: RunConfig, policy: MCTSAgent, i: int, setup: GameSetup) -> GameOutput:
    agent = RolloutAgent(
        policy=policy, **allocation(cfg), temp=cfg.temp,  # type: ignore[arg-type]
        explore=cfg.explore, obj=cfg.obj, w=cfg.w, skip_above=cfg.skip,
        seed=f"{cfg.seed}:{i}",
    )
    teacher = _Teacher(agent)
    traj = play_game(setup, teacher, random.Random(f"{cfg.seed}:{i}"))
    picks = [
        index
        for index, made in enumerate(teacher.decisions)
        if (made.rolled_out if cfg.only_rollout_decisions else len(made.offer) > 1)
    ]
    kept = [teacher.decisions[index] for index in picks]
    provenance = selfplay_provenance(setup, cfg.policy_weight, ROLLOUT_SELFPLAY_PERIOD)
    return GameOutput(
        records=trajectory_records(traj, picks, provenance),
        decisions=len(traj.steps),
        final_vps=vps(traj.final),
        stats={**agent.counters, "recorded_switches": sum(d.switched for d in kept)},
        extra=rollout_extra(kept),
    )


def make_play(cfg: RunConfig, checkpoint: str) -> PlayGame:
    torch.set_num_threads(1)
    policy = MCTSAgent(Path(checkpoint), simulations=0)
    return lambda i, setup: play_teacher_game(cfg, policy, i, setup)


def summarize(stats: Mapping[str, int], games: int, records: int) -> dict:
    judged = stats.get("decisions", 0)
    choices = judged + stats.get("skipped", 0)
    return {
        "rollout_decisions_per_game": round(judged / games, 1) if games else None,
        "skip_rate": round(stats.get("skipped", 0) / choices, 4) if choices else None,
        "switch_fraction": round(stats.get("recorded_switches", 0) / records, 4)
        if records else None,
        "rollouts_played": stats.get("rollouts", 0),
        "rollout_errors": stats.get("rollout_errors", 0),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard-games", type=int, default=5,
                        help="games per shard; a killed run loses at most this many per worker")
    parser.add_argument("--cands", type=int, help=f"default {DEFAULT_CANDS}")
    parser.add_argument("--rollouts", type=int, help=f"default {DEFAULT_ROLLOUTS}")
    parser.add_argument("--plan",
                        help="successive halving in place of --cands/--rollouts: 4x16+2x48 "
                             "rolls 4 candidates 16 times, then the best 2 another 48")
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--explore", type=int, default=ROLLOUT_EXPLORE)
    parser.add_argument("--obj", default="vp")
    parser.add_argument("--w", type=float, default=1.0, help="VP weight of --obj mix")
    parser.add_argument("--skip", type=float, default=1.0,
                        help="play the prior argmax unrolled when its prior is at least this")
    parser.add_argument("--policy-weight", type=float, default=1.0,
                        help="policy-loss weight of every record")
    parser.add_argument("--only-rollout-decisions", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="keep only decisions the rollouts judged; a skipped one "
                             "repeats the prior argmax")
    args = parser.parse_args(argv)
    if min(args.games, args.workers, args.shard_games) < 1:
        raise SystemExit("--games, --workers, --shard-games must be >= 1")
    if args.policy_weight < 0:
        raise SystemExit("--policy-weight must be >= 0")

    if args.plan is not None and (args.cands is not None or args.rollouts is not None):
        raise SystemExit("--plan replaces --cands and --rollouts: give one or the other")
    staged = args.plan is not None
    cfg = (StagedRunConfig if staged else RunConfig)(
        checkpoint_sha256=selfplay_shards.sha256(args.ckpt),
        seed=args.seed,
        games_per_shard=args.shard_games,
        cands=None if staged else DEFAULT_CANDS if args.cands is None else args.cands,
        rollouts=None if staged else DEFAULT_ROLLOUTS if args.rollouts is None else args.rollouts,
        temp=args.temp,
        explore=args.explore,
        obj=args.obj,
        w=args.w,
        skip=args.skip,
        policy_weight=args.policy_weight,
        only_rollout_decisions=args.only_rollout_decisions,
        **({"plan": args.plan} if staged else {}),
    )
    try:  # reject bad agent options before any worker starts
        RolloutAgent(
            policy=object(), **allocation(cfg), obj=cfg.obj, skip_above=cfg.skip,  # type: ignore[arg-type]
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    manifest = selfplay_shards.run(
        cfg, make_play, checkpoint=args.ckpt, out=args.out, games=args.games,
        workers=args.workers, period=ROLLOUT_SELFPLAY_PERIOD, summarize=summarize,
    )
    print(json.dumps(manifest["selfplay"], indent=2))


if __name__ == "__main__":
    main()
