"""Decision extraction: replay capture -> DecisionRecords (plan Task 5).

For every ``Kind.DECISION`` command in a game's ledger, capture the
pre-apply state, compute the faction's canonical legal candidates, and
locate the replayed command among them **by encoded features** (raw-text
and color-alias differences make ``ParsedCommand`` equality unusable;
``encode_move`` normalizes both). Records with fewer than 2 candidates
carry no choice and are skipped silently; a replayed command that fails
to match any candidate is counted in ``skipped`` (a soundness signal --
the corpus containment sweep predicts 0).

Per-seat targets are mover-relative with one row per seat slot
(``encode_state.MAX_SEATS``), zero past the table's seats; the record's
``globals`` seat mask says which rows hold a seat.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from bgai.arena.sim import canonical_moves
from bgai.data.ledger_parser import ParsedCommand
from bgai.engine.tm.legal import legal_moves_for
from bgai.engine.tm.legal_match import match_index
from bgai.engine.tm.replay import replay_game
from bgai.engine.tm.setup import load_setup
from bgai.engine.tm.state import GameState
from bgai.training.encode_move import encode_move
from bgai.training.encode_state import encode_state, pad_seats
from bgai.training.provenance import GameProvenance
from bgai.training.vocab import FACTION_INDEX, hex_rows
from bgai.training.vp_to_come import VpLedger, VpSnapshot


@dataclass(frozen=True)
class DecisionRecord:
    hex_planes: np.ndarray  # (113, HEX_FEAT_DIM) int8
    globals: np.ndarray  # (GLOBAL_DIM,) int16
    candidates: np.ndarray  # (n_cand, MOVE_FIELDS) int16, canonical order
    chosen: int
    final_vps: np.ndarray  # (MAX_SEATS,) int16, mover-relative seat slots
    season: int  # league season, or provenance.NO_SEASON
    division: int  # league division, or provenance.NO_SEASON
    period: int  # months since year 0 -- defined for every game
    weight: float  # table-quality sample weight
    mover_faction_id: int
    mover_mu: float  # the moving player's TrueSkill mu, NaN when unrated
    vp_to_come: np.ndarray  # (MAX_SEATS, 3) int16, seat slots x vp_to_come.SOURCES
    final_towns: np.ndarray  # (MAX_SEATS,) int8, town count per seat slot at game end


def _final_vps_by_faction(game_id: str, meta_df: pl.DataFrame) -> dict[str, int]:
    row = meta_df.filter(pl.col("game_id") == game_id)
    return {k: int(v) for k, v in json.loads(row["final_vp"][0]).items()}


def extract_game(
    game_id: str,
    moves_df: pl.DataFrame,
    deltas_df: pl.DataFrame,
    meta_df: pl.DataFrame | None = None,
    *,
    provenance: GameProvenance,
) -> tuple[list[DecisionRecord], int]:
    """Returns (records, n_unmatched). Raises if the replay itself fails
    (clean games are expected to replay -- a failure here is a bug, not
    data noise), or if the rest-of-game VP targets break their invariant
    (``vp_to_come``).

    ``provenance`` is supplied by the caller rather than parsed out of
    ``game_id``: population ids carry no season or division, and inferring
    one would mean training on a fabricated weight.

    Raises ``vocab.UnsupportedBoard`` before replaying a game on a map the
    encoder has no rows for.
    """
    hex_rows(load_setup(game_id).board)
    if meta_df is None:
        meta_df = pl.read_parquet("data/datasets/games_meta.parquet")
    vps = _final_vps_by_faction(game_id, meta_df)

    pending: list[PendingRecord] = []
    ledger = VpLedger()
    unmatched = 0

    def hook(state: GameState, faction: str, cmd: ParsedCommand) -> None:
        nonlocal unmatched
        candidates = canonical_moves(legal_moves_for(state, faction))
        if len(candidates) < 2:
            return
        chosen = match_index(candidates, cmd)
        if chosen is None:
            unmatched += 1
            return
        pending.append(
            pending_record(state, faction, candidates, chosen, vps, provenance, ledger)
        )

    result = replay_game(
        game_id, moves_df, deltas_df, on_decision=hook, on_apply=ledger.on_apply
    )
    if result.error is not None:
        raise RuntimeError(f"{game_id} failed to replay during extraction: {result.error}")
    try:
        records = [p.finish(ledger, vps) for p in pending]
    except ValueError as exc:
        raise RuntimeError(f"{game_id}: rest-of-game VP invariant broken: {exc}") from exc
    return records, unmatched


@dataclass(frozen=True)
class PendingRecord:
    """A decision record whose rest-of-game targets wait for the game to end."""

    fields: dict[str, Any]
    snapshot: VpSnapshot
    order: tuple[str, ...]

    def finish(self, ledger: VpLedger, final_vp: Mapping[str, int]) -> DecisionRecord:
        """``ledger`` must have seen the whole game. Raises ``ValueError``
        when the ``vp_to_come`` invariant fails."""
        return DecisionRecord(
            **self.fields,
            vp_to_come=pad_seats(ledger.targets(self.snapshot, self.order, dict(final_vp))),
            final_towns=pad_seats(np.array([ledger.towns[f] for f in self.order], dtype=np.int8)),
        )


def pending_record(
    state: GameState,
    faction: str,
    candidates: tuple[ParsedCommand, ...],
    chosen: int,
    final_vp: Mapping[str, int],
    provenance: GameProvenance,
    ledger: VpLedger,
) -> PendingRecord:
    """Encode the decision ``faction`` faces in ``state`` (``chosen`` indexes
    ``candidates``) and snapshot ``ledger``, which must be caught up to
    ``state``."""
    seats = state.setup.factions
    pivot = seats.index(faction)
    order = seats[pivot:] + seats[:pivot]
    enc = encode_state(state, faction)
    fields = dict(
        hex_planes=enc.hex_planes,
        globals=enc.globals,
        candidates=np.stack([encode_move(c, state, faction) for c in candidates]),
        chosen=chosen,
        final_vps=pad_seats(np.array([final_vp[f] for f in order], dtype=np.int16)),
        season=provenance.season,
        division=provenance.division,
        period=provenance.period,
        weight=provenance.weight,
        mover_faction_id=FACTION_INDEX[faction],
        mover_mu=provenance.seat_mu.get(faction, math.nan),
    )
    return PendingRecord(fields, ledger.snapshot(state), order)
