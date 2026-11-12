"""Self-play games played by the raw policy, kept as VALUE-ONLY imitation records.

The value and aux heads learn from ~64k human game outcomes. This makes
many more: every seat is played by the net's prior (one forward pass per
decision), and ``--positions-per-game`` decisions per game become records
in the imitation shard format with ``weight = 0``. ``train.py`` weights
only the policy loss per record, so these records teach value and aux and
leave the policy to the human data.

    .venv/bin/python tools/value_selfplay.py \\
        --checkpoint data/checkpoints/arch/base_v7mu26_aux05/best.pt \\
        --games 250000 --workers 20 --out data/datasets/value_selfplay_v7
    .venv/bin/python tools/merge_shard_sets.py --out data/datasets/imitation_v7_vsp \\
        data/datasets/imitation_v7 data/datasets/value_selfplay_v7

Game ``i`` plays with ``Random(f"{seed}:{i}")`` on the setup
``selfplay_shards`` draws for it, so every game reproduces from
(checkpoint, seed, i). Sharding and resume are ``selfplay_shards.run``'s.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch

from bgai.agents.mcts import MCTSAgent
from bgai.agents.rollout import PriorPlayer
from bgai.arena.snapshot import vps
from bgai.engine.tm.setup import GameSetup
from bgai.training import selfplay_shards
from bgai.training.selfplay_shards import (
    GameOutput,
    PlayGame,
    Step,
    Trajectory,
    play_game,
    trajectory_records,
)

__all__ = ["PriorPlayer", "Step", "play_game", "trajectory_records"]

EXPLORE_DECISIONS = 10
"""Each seat's first N real choices sample the prior at T=1, argmax after.

Argmax play is deterministic per setup, and 250k games over the 64k clean
setups would be ~74% duplicates, so some sampling is needed. It saturates
fast. Measured with base_v7mu26_aux05 on 100 setups x 2 replicate games;
seat VP vs argmax (110.9) is paired over 400 setups, except N=3 (100):

    N    replicate |dVP|/seat   records inside window   seat VP vs argmax
    0          0.0                     0%                  0.0
    3         14.4                     3%                 +0.2
    10        15.6                    11%                 -1.5 +/- 0.4
    30        16.0                    34%                 -4.2 +/- 0.4

AlphaZero's 30 buys 0.4 VP more spread than 10 for 4 VP weaker games and a
third of the records labelled through sampled moves."""


def sample_positions(traj: Trajectory, k: int, rng: random.Random) -> list[int]:
    """Up to ``k`` distinct step indices, uniform over the decisions with a
    real choice (the human records skip forced moves too), ascending."""
    eligible = [i for i, step in enumerate(traj.steps) if len(step.offer) > 1]
    return sorted(rng.sample(eligible, min(k, len(eligible))))


@dataclass(frozen=True)
class RunConfig:
    """What a shard's contents depend on. A resumed run must match it."""

    checkpoint_sha256: str
    seed: int
    games_per_shard: int
    positions_per_game: int
    temperature: float
    explore_decisions: int


def _load_agent(checkpoint: str) -> MCTSAgent:
    torch.set_num_threads(1)
    return MCTSAgent(Path(checkpoint), simulations=0)


def make_play(cfg: RunConfig, checkpoint: str) -> PlayGame:
    agent = _load_agent(checkpoint)

    def play(i: int, setup: GameSetup) -> GameOutput:
        player = PriorPlayer(agent, cfg.temperature, cfg.explore_decisions)
        traj = play_game(setup, player, random.Random(f"{cfg.seed}:{i}"))
        picks = sample_positions(
            traj, cfg.positions_per_game, random.Random(f"{cfg.seed}:positions:{i}")
        )
        return GameOutput(trajectory_records(traj, picks), len(traj.steps), vps(traj.final))

    return play


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--games-per-shard", type=int, default=1000)
    parser.add_argument("--positions-per-game", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="prior temperature while exploring; 0 plays argmax throughout")
    parser.add_argument("--explore-decisions", type=int, default=EXPLORE_DECISIONS,
                        help="each seat's first N real choices sample the prior")
    args = parser.parse_args(argv)
    if min(args.games, args.workers, args.games_per_shard, args.positions_per_game) < 1:
        raise SystemExit("--games, --workers, --games-per-shard, --positions-per-game must be >= 1")

    cfg = RunConfig(
        checkpoint_sha256=selfplay_shards.sha256(args.checkpoint),
        seed=args.seed,
        games_per_shard=args.games_per_shard,
        positions_per_game=args.positions_per_game,
        temperature=args.temperature,
        explore_decisions=args.explore_decisions,
    )
    manifest = selfplay_shards.run(
        cfg, make_play, checkpoint=args.checkpoint, out=args.out, games=args.games,
        workers=args.workers,
    )
    print(json.dumps(manifest["selfplay"], indent=2))


if __name__ == "__main__":
    main()
