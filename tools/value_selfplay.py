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

Game ``i`` draws its setup from ``table_setup_rng(seed, i)``, the
yardstick's setup distribution, and plays with ``Random(f"{seed}:{i}")``,
so every game reproduces from (checkpoint, seed, i). Shard ``s`` holds
games ``[s*G, (s+1)*G)`` and is done once its ``shard_*.json`` sidecar
matches the run; rerunning the same command resumes an interrupted run,
and a larger ``--games`` extends a finished one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from bgai.agents.mcts import MCTSAgent
from bgai.arena.driver import SimState, advance
from bgai.arena.series import table_setup_rng
from bgai.arena.setups import sample_setup
from bgai.arena.sim import run_game
from bgai.arena.snapshot import vps
from bgai.data.ledger_parser import ParsedCommand
from bgai.engine.tm.apply import apply
from bgai.engine.tm.setup import GameSetup
from bgai.engine.tm.state import GameState
from bgai.training.dataset_build import pack_records
from bgai.training.extract import DecisionRecord, pending_record
from bgai.training.provenance import NO_SEASON, VAL_SEASON_MIN, GameProvenance
from bgai.training.vocab import ENCODING_VERSION, SHARD_FORMAT
from bgai.training.vp_to_come import VpLedger
from bgai.training.worker_env import pin_single_thread_env

SELFPLAY_PERIOD = 0
"""Months since year 0, earlier than any validation boundary, so every
record lands on the train side of whichever human set it is merged with."""
SELFPLAY_MOVER_MU = 99.0
"""Above any ``--min-mover-mu`` cut (human ratings top out near 45), so a
skill filter keeps these records."""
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


@dataclass(frozen=True)
class Step:
    """One decision ``run_game`` asked for, and the move played."""

    sim: SimState
    faction: str
    offer: tuple[ParsedCommand, ...]
    chosen: int

    @property
    def move(self) -> ParsedCommand:
        return self.offer[self.chosen]


@dataclass(frozen=True)
class Trajectory:
    steps: tuple[Step, ...]
    final: GameState


class GameAborted(Exception):
    """The arena recorded an error (engine rejection or decision cap)."""


class _Recorder:
    """Seat wrapper that logs every decision ``run_game`` hands its agent."""

    def __init__(self, agent: PriorPlayer) -> None:
        self.agent = agent
        self.name = agent.name
        self.steps: list[Step] = []

    def choose_sim(
        self, sim: SimState, faction: str, offer: tuple[ParsedCommand, ...], rng: random.Random
    ) -> ParsedCommand:
        choice = self.agent.choose_sim(sim, faction, offer, rng)
        self.steps.append(Step(sim, faction, offer, offer.index(choice)))
        return choice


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


def play_game(setup: GameSetup, player: PriorPlayer, rng: random.Random) -> Trajectory:
    """One game through ``run_game``'s loop with ``player`` in every seat.
    Raises ``GameAborted`` when the arena records an error."""
    recorder = _Recorder(player)
    result = run_game(setup, dict.fromkeys(setup.factions, recorder), rng)
    if result.error is not None:
        raise GameAborted(result.error)
    last = recorder.steps[-1]
    final = advance(last.sim, last.move, current=(last.faction, last.offer)).game
    if vps(final) != dict(result.vps):
        raise RuntimeError(
            f"{setup.game_id}: recorded game ended {vps(final)}, run_game {dict(result.vps)}"
        )
    return Trajectory(tuple(recorder.steps), final)


def sample_positions(traj: Trajectory, k: int, rng: random.Random) -> list[int]:
    """Up to ``k`` distinct step indices, uniform over the decisions with a
    real choice (the human records skip forced moves too), ascending."""
    eligible = [i for i, step in enumerate(traj.steps) if len(step.offer) > 1]
    return sorted(rng.sample(eligible, min(k, len(eligible))))


def selfplay_provenance(setup: GameSetup) -> GameProvenance:
    return GameProvenance(
        season=NO_SEASON,
        division=NO_SEASON,
        period=SELFPLAY_PERIOD,
        weight=0.0,
        seat_mu=dict.fromkeys(setup.factions, SELFPLAY_MOVER_MU),
    )


def trajectory_records(traj: Trajectory, picks: list[int]) -> list[DecisionRecord]:
    """Records at ``picks``. Rest-of-game VP comes from the ledger the corpus
    extraction uses, fed each decision's own ``apply``; VP that changes
    between decisions (income, final scoring) is round flow, which the
    ledger books as "other" when it catches up. Raises ``ValueError`` if
    the ``vp_to_come`` invariant fails."""
    final_vp = vps(traj.final)
    provenance = selfplay_provenance(traj.final.setup)
    ledger = VpLedger()
    wanted = set(picks)
    pending = []
    for i, step in enumerate(traj.steps):
        pre = step.sim.game
        if i in wanted:
            pending.append(
                pending_record(
                    pre, step.faction, step.offer, step.chosen, final_vp, provenance, ledger
                )
            )
        post = apply(pre, step.faction, step.move)
        ledger.on_apply(pre, step.faction, step.move, post, None)
    ledger.snapshot(traj.final)  # catch up through final scoring
    return [p.finish(ledger, final_vp) for p in pending]


# -- shards -------------------------------------------------------------------


@dataclass(frozen=True)
class RunConfig:
    """What a shard's contents depend on. A resumed run must match it."""

    checkpoint_sha256: str
    seed: int
    games_per_shard: int
    positions_per_game: int
    temperature: float
    explore_decisions: int


def shard_games(cfg: RunConfig, games: int, shard: int) -> range:
    start = shard * cfg.games_per_shard
    return range(start, min(games, start + cfg.games_per_shard))


def _sidecar(out: Path, shard: int) -> Path:
    return out / f"shard_{shard:05d}.json"


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def generate_shard(
    cfg: RunConfig, agent: MCTSAgent, games: range, out: Path, shard: int
) -> dict:
    """Play ``games``, write ``shard_NNNNN.npz`` and then its sidecar (the
    done marker), and return the sidecar."""
    started = time.perf_counter()
    records: list[DecisionRecord] = []
    failed: list[str] = []
    played = decisions = vp_total = seats = 0
    for i in games:
        setup = sample_setup(table_setup_rng(cfg.seed, i))
        player = PriorPlayer(agent, cfg.temperature, cfg.explore_decisions)
        try:
            traj = play_game(setup, player, random.Random(f"{cfg.seed}:{i}"))
        except GameAborted as exc:
            failed.append(f"game {i} ({setup.game_id}): {exc}")
            continue
        picks = sample_positions(
            traj, cfg.positions_per_game, random.Random(f"{cfg.seed}:positions:{i}")
        )
        records.extend(trajectory_records(traj, picks))
        played += 1
        decisions += len(traj.steps)
        vp_total += sum(vps(traj.final).values())
        seats += len(setup.factions)
    npz = out / f"shard_{shard:05d}.npz"
    if records:
        tmp = out / f"shard_{shard:05d}.tmp.npz"
        np.savez_compressed(tmp, **pack_records(records))
        tmp.replace(npz)
    meta = {
        "config": asdict(cfg),
        "first_game": games.start,
        "end_game": games.stop,
        "games": played,
        "records": len(records),
        "bytes": npz.stat().st_size if records else 0,
        "decisions": decisions,
        "seat_vp_mean": round(vp_total / seats, 2) if played else None,
        "seconds": round(time.perf_counter() - started, 2),
        "failed_games": failed,
    }
    _write_atomic(_sidecar(out, shard), json.dumps(meta))
    return meta


def finished_shards(out: Path, cfg: RunConfig, games: int) -> set[int]:
    """Shards whose sidecar matches ``cfg`` and the game range this run
    plans for them. A sidecar from another config stops the run: mixing
    configs in one directory is never what the operator meant."""
    done: set[int] = set()
    for path in sorted(out.glob("shard_*.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta["config"] != asdict(cfg):
            raise SystemExit(
                f"{path} was generated with {meta['config']}, this run is {asdict(cfg)}; "
                f"use another --out"
            )
        shard = int(path.stem.removeprefix("shard_"))
        planned = shard_games(cfg, games, shard)
        if (meta["first_game"], meta["end_game"]) == (planned.start, planned.stop):
            done.add(shard)
    return done


def write_manifest(out: Path, cfg: RunConfig, checkpoint: Path) -> dict:
    """``ImitationDataset``'s manifest over every finished shard on disk."""
    metas = [
        (path, json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(out.glob("shard_*.json"))
    ]
    shards = [
        {"file": path.with_suffix(".npz").name, "records": m["records"], "games": m["games"]}
        for path, m in metas
        if m["records"]
    ]
    games = sum(m["games"] for _, m in metas)
    seconds = sum(m["seconds"] for _, m in metas)
    records = sum(s["records"] for s in shards)
    size = sum(m["bytes"] for _, m in metas)
    manifest = {
        "encoding_version": ENCODING_VERSION,
        "shard_format": SHARD_FORMAT,
        "val_season_min": VAL_SEASON_MIN,
        "val_period_min": SELFPLAY_PERIOD + 1,
        "games_per_shard": cfg.games_per_shard,
        "shards": shards,
        "record_count": records,
        "train_records": records,
        "val_records": 0,
        "failed_games": [f for _, m in metas for f in m["failed_games"]],
        "selfplay": {
            "checkpoint": str(checkpoint),
            **asdict(cfg),
            "games": games,
            "decisions_per_game": round(sum(m["decisions"] for _, m in metas) / games, 1)
            if games else None,
            "records_per_game": round(records / games, 2) if games else None,
            "bytes_per_game": round(size / games) if games else None,
            "games_per_worker_hour": round(3600 * games / seconds) if seconds else None,
        },
    }
    _write_atomic(out / "manifest.json", json.dumps(manifest, indent=2))
    return manifest


# -- workers ------------------------------------------------------------------

_WORKER: dict[str, MCTSAgent] = {}


def _load_agent(checkpoint: str) -> MCTSAgent:
    torch.set_num_threads(1)
    return MCTSAgent(Path(checkpoint), simulations=0)


def _init_worker(checkpoint: str) -> None:
    _WORKER["agent"] = _load_agent(checkpoint)


def _run_shard(task: tuple[RunConfig, int, int, str]) -> tuple[int, dict]:
    cfg, games, shard, out = task
    return shard, generate_shard(
        cfg, _WORKER["agent"], shard_games(cfg, games, shard), Path(out), shard
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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
        checkpoint_sha256=_sha256(args.checkpoint),
        seed=args.seed,
        games_per_shard=args.games_per_shard,
        positions_per_game=args.positions_per_game,
        temperature=args.temperature,
        explore_decisions=args.explore_decisions,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    n_shards = -(-args.games // cfg.games_per_shard)
    done = finished_shards(args.out, cfg, args.games)
    todo = [s for s in range(n_shards) if s not in done]
    print(f"{len(done)} of {n_shards} shards done, {len(todo)} to play", flush=True)
    tasks = [(cfg, args.games, shard, str(args.out)) for shard in todo]

    def report(shard: int, meta: dict) -> None:
        manifest = write_manifest(args.out, cfg, args.checkpoint)
        rate = 3600 * meta["games"] / meta["seconds"] if meta["seconds"] else 0.0
        print(
            f"shard {shard:05d}: {meta['games']} games, {meta['records']} records, "
            f"{meta['seconds']:.0f}s ({rate:.0f} games/h), seat VP {meta['seat_vp_mean']}, "
            f"{len(meta['failed_games'])} failed; total {manifest['selfplay']['games']} games",
            flush=True,
        )

    if tasks and args.workers == 1:
        _WORKER["agent"] = _load_agent(str(args.checkpoint))
        for task in tasks:
            report(*_run_shard(task))
    elif tasks:
        pin_single_thread_env()  # spawned workers inherit it before importing torch
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            args.workers, initializer=_init_worker, initargs=(str(args.checkpoint),)
        ) as pool:
            for shard, meta in pool.imap_unordered(_run_shard, tasks):
                report(shard, meta)
    print(json.dumps(write_manifest(args.out, cfg, args.checkpoint)["selfplay"], indent=2))


if __name__ == "__main__":
    main()
