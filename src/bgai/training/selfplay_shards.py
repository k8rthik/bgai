"""Self-play games written as imitation shards: what every generator shares.

``tools/value_selfplay.py`` and ``tools/rollout_selfplay.py`` differ in who
plays and which decisions they keep. The setup distribution, the record
targets, the resumable shards, the manifest and the worker pool are here.

Game ``i`` draws its setup from ``table_setup_rng(seed, i)``, the
yardstick's setup distribution. Shard ``s`` holds games ``[s*G, (s+1)*G)``
and is done once its ``shard_*.json`` sidecar matches the run; rerunning
the same command resumes an interrupted run, and a larger ``--games``
extends a finished one.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import random
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from bgai.agents.rollout import GameAborted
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
ROLLOUT_SELFPLAY_PERIOD = 1
"""``SELFPLAY_PERIOD`` for records whose ``chosen`` is a rollout agent's
move. The shard format has no source field, and no human game was played
in year 0, so ``period`` tells the two self-play kinds and the human
records apart inside a merged set."""
SELFPLAY_MOVER_MU = 99.0
"""Above any ``--min-mover-mu`` cut (human ratings top out near 45), so a
skill filter keeps these records."""


class SeatPlayer(Protocol):
    name: str

    def choose_sim(
        self, sim: SimState, faction: str, offer: tuple[ParsedCommand, ...], rng: random.Random
    ) -> ParsedCommand: ...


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


class _Recorder:
    """Seat wrapper that logs every decision ``run_game`` hands its agent."""

    def __init__(self, agent: SeatPlayer) -> None:
        self.agent = agent
        self.name = agent.name
        self.steps: list[Step] = []

    def choose_sim(
        self, sim: SimState, faction: str, offer: tuple[ParsedCommand, ...], rng: random.Random
    ) -> ParsedCommand:
        choice = self.agent.choose_sim(sim, faction, offer, rng)
        self.steps.append(Step(sim, faction, offer, offer.index(choice)))
        return choice


def play_game(setup: GameSetup, player: SeatPlayer, rng: random.Random) -> Trajectory:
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


def selfplay_provenance(
    setup: GameSetup, weight: float = 0.0, period: int = SELFPLAY_PERIOD
) -> GameProvenance:
    """``weight`` scales the policy loss only (``train._losses``); 0 makes a
    record value-only."""
    return GameProvenance(
        season=NO_SEASON,
        division=NO_SEASON,
        period=period,
        weight=weight,
        seat_mu=dict.fromkeys(setup.factions, SELFPLAY_MOVER_MU),
    )


def trajectory_records(
    traj: Trajectory, picks: Sequence[int], provenance: GameProvenance | None = None
) -> list[DecisionRecord]:
    """Records at ``picks``. Rest-of-game VP comes from the ledger the corpus
    extraction uses, fed each decision's own ``apply``; VP that changes
    between decisions (income, final scoring) is round flow, which the
    ledger books as "other" when it catches up. Raises ``ValueError`` if
    the ``vp_to_come`` invariant fails."""
    final_vp = vps(traj.final)
    if provenance is None:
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


class RunConfig(Protocol):
    """A frozen dataclass of everything a shard's contents depend on. A
    resumed run must match it field for field."""

    seed: int
    games_per_shard: int


@dataclass(frozen=True)
class GameOutput:
    """One finished game, as its generator wants it written."""

    records: list[DecisionRecord]
    decisions: int
    final_vps: Mapping[str, int]
    """In seat order."""
    stats: Mapping[str, int] = field(default_factory=dict)
    """Generator-specific counts, summed per shard and over the run."""
    extra: Mapping[str, np.ndarray] = field(default_factory=dict)
    """Arrays stored beside the imitation fields, concatenated over the
    shard's games. ``ImitationDataset`` ignores them."""


PlayGame = Callable[[int, GameSetup], GameOutput]
"""Plays game ``i`` on its setup; raises ``GameAborted`` to drop the game."""
MakePlay = Callable[[Any, str], PlayGame]
"""``(cfg, checkpoint path) -> PlayGame``, called once per process; a
module-level function, so a spawned worker can import it."""
Summarize = Callable[[Mapping[str, int], int, int], dict]
"""``(summed stats, games, records) -> `` extra keys for the manifest's
``selfplay`` block."""


def shard_games(cfg: RunConfig, games: int, shard: int) -> range:
    start = shard * cfg.games_per_shard
    return range(start, min(games, start + cfg.games_per_shard))


def _sidecar(out: Path, shard: int) -> Path:
    return out / f"shard_{shard:05d}.json"


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def generate_shard(cfg: RunConfig, play: PlayGame, games: range, out: Path, shard: int) -> dict:
    """Play ``games``, write ``shard_NNNNN.npz`` and then its sidecar (the
    done marker), and return the sidecar."""
    started = time.perf_counter()
    records: list[DecisionRecord] = []
    extras: list[Mapping[str, np.ndarray]] = []
    failed: list[str] = []
    stats: Counter[str] = Counter()
    seat_vp: Counter[int] = Counter()
    seat_games: Counter[int] = Counter()
    played = decisions = 0
    for i in games:
        setup = sample_setup(table_setup_rng(cfg.seed, i))
        try:
            game = play(i, setup)
        except GameAborted as exc:
            failed.append(f"game {i} ({setup.game_id}): {exc}")
            continue
        records.extend(game.records)
        if game.records:
            extras.append(game.extra)
        stats.update(game.stats)
        played += 1
        decisions += game.decisions
        for seat, vp in enumerate(game.final_vps.values()):
            seat_vp[seat] += vp
            seat_games[seat] += 1
    npz = out / f"shard_{shard:05d}.npz"
    if records:
        arrays = pack_records(records)
        for key in extras[0]:
            arrays[key] = np.concatenate([extra[key] for extra in extras])
        tmp = out / f"shard_{shard:05d}.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        tmp.replace(npz)
    seats = sum(seat_games.values())
    meta = {
        "config": asdict(cfg),
        "first_game": games.start,
        "end_game": games.stop,
        "games": played,
        "records": len(records),
        "bytes": npz.stat().st_size if records else 0,
        "decisions": decisions,
        "seat_vp_mean": round(sum(seat_vp.values()) / seats, 2) if played else None,
        "seat_vp": [seat_vp[s] for s in sorted(seat_games)],
        "seat_games": [seat_games[s] for s in sorted(seat_games)],
        "stats": dict(stats),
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


def _seat_means(metas: Sequence[dict]) -> list[float]:
    """Mean final VP by seat position (sidecars from before it was kept
    count for nothing)."""
    vp: Counter[int] = Counter()
    n: Counter[int] = Counter()
    for meta in metas:
        for seat, (total, games) in enumerate(
            zip(meta.get("seat_vp", ()), meta.get("seat_games", ()), strict=True)
        ):
            vp[seat] += total
            n[seat] += games
    return [round(vp[s] / n[s], 2) for s in sorted(n) if n[s]]


def write_manifest(
    out: Path,
    cfg: RunConfig,
    checkpoint: Path,
    *,
    period: int = SELFPLAY_PERIOD,
    summarize: Summarize | None = None,
    workers: int = 1,
) -> dict:
    """``ImitationDataset``'s manifest over every finished shard on disk.
    Every record is on the train side: the boundary sits just past
    ``period``, the one every record of the run carries."""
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
    stats: Counter[str] = Counter()
    for _, m in metas:
        stats.update(m.get("stats", {}))
    failed = [f for _, m in metas for f in m["failed_games"]]
    per_worker_hour = round(3600 * games / seconds) if seconds else None
    manifest = {
        "encoding_version": ENCODING_VERSION,
        "shard_format": SHARD_FORMAT,
        "val_season_min": VAL_SEASON_MIN,
        "val_period_min": period + 1,
        "games_per_shard": cfg.games_per_shard,
        "shards": shards,
        "record_count": records,
        "train_records": records,
        "val_records": 0,
        "failed_games": failed,
        "selfplay": {
            "checkpoint": str(checkpoint),
            **asdict(cfg),
            "games": games,
            "records": records,
            "errors": len(failed),
            "decisions_per_game": round(sum(m["decisions"] for _, m in metas) / games, 1)
            if games else None,
            "records_per_game": round(records / games, 2) if games else None,
            "bytes_per_game": round(size / games) if games else None,
            "seat_vp_mean": _seat_means([m for _, m in metas]),
            "games_per_worker_hour": per_worker_hour,
            "games_per_hour": per_worker_hour * workers if per_worker_hour else None,
            **(summarize(stats, games, records) if summarize else {}),
        },
    }
    _write_atomic(out / "manifest.json", json.dumps(manifest, indent=2))
    return manifest


# -- workers ------------------------------------------------------------------

_WORKER: dict[str, PlayGame] = {}


def _init_worker(make_play: MakePlay, cfg: RunConfig, checkpoint: str) -> None:
    _WORKER["play"] = make_play(cfg, checkpoint)


def _run_shard(task: tuple[RunConfig, int, int, str]) -> tuple[int, dict]:
    cfg, games, shard, out = task
    return shard, generate_shard(
        cfg, _WORKER["play"], shard_games(cfg, games, shard), Path(out), shard
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(
    cfg: RunConfig,
    make_play: MakePlay,
    *,
    checkpoint: Path,
    out: Path,
    games: int,
    workers: int,
    period: int = SELFPLAY_PERIOD,
    summarize: Summarize | None = None,
) -> dict:
    """Play every unfinished shard of the run and return the manifest,
    rewritten after each shard so a killed run leaves a loadable set."""
    out.mkdir(parents=True, exist_ok=True)
    n_shards = -(-games // cfg.games_per_shard)
    done = finished_shards(out, cfg, games)
    todo = [s for s in range(n_shards) if s not in done]
    print(f"{len(done)} of {n_shards} shards done, {len(todo)} to play", flush=True)
    tasks = [(cfg, games, shard, str(out)) for shard in todo]

    def manifest() -> dict:
        return write_manifest(
            out, cfg, checkpoint, period=period, summarize=summarize, workers=workers
        )

    def report(shard: int, meta: dict) -> None:
        total = manifest()["selfplay"]["games"]
        rate = 3600 * meta["games"] / meta["seconds"] if meta["seconds"] else 0.0
        print(
            f"shard {shard:05d}: {meta['games']} games, {meta['records']} records, "
            f"{meta['seconds']:.0f}s ({rate:.0f} games/h), seat VP {meta['seat_vp_mean']}, "
            f"{len(meta['failed_games'])} failed; total {total} games",
            flush=True,
        )

    if tasks and workers == 1:
        _init_worker(make_play, cfg, str(checkpoint))
        for task in tasks:
            report(*_run_shard(task))
    elif tasks:
        pin_single_thread_env()  # spawned workers inherit it before importing torch
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            workers, initializer=_init_worker, initargs=(make_play, cfg, str(checkpoint))
        ) as pool:
            for shard, meta in pool.imap_unordered(_run_shard, tasks):
                report(shard, meta)
    return manifest()
