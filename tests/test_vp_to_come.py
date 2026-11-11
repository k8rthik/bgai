"""Rest-of-game VP targets by source (training.vp_to_come, engine.tm.vp_sources)."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from bgai.engine.tm.replay import replay_game
from bgai.engine.tm.tiles import TOWN_TILES
from bgai.engine.tm.towns import town_tile_vp
from bgai.engine.tm.vp_sources import score_tile_vp, town_vp
from bgai.training.encode_state import MAX_SEATS
from bgai.training.provenance import GameProvenance
from bgai.training.vp_to_come import VpLedger

# Dwarves in corpus game 0000011 (final 115 VP). Scoring-tile VP, read off
# the game's ledger against its round tiles: r2 TE upgrade 4; r3 three
# dwellings x 2; r4 one dig of 2 spades x 2; r5 SA 5 + SH 5; r6 three TP
# upgrades x 3 -> 33. Towns: TW5 (8 VP) and TW3 (9 VP), no TOWN round tile
# in r6 -> 17. Total from the 20-VP start: 95.
GAME = "0000011"
DWARVES_START = (33, 17, 95)


@pytest.fixture(scope="module")
def dfs() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    return (
        pl.read_parquet("data/datasets/moves.parquet"),
        pl.read_parquet("data/datasets/deltas.parquet"),
        pl.read_parquet("data/datasets/games_meta.parquet"),
    )


@pytest.fixture(scope="module")
def traced(dfs):
    """(applies, decisions, ledger) for GAME: every apply with its split,
    and every decision with the ledger snapshot taken just before it."""
    moves_df, deltas_df, _ = dfs
    ledger = VpLedger()
    applies, decisions = [], []

    def on_apply(pre, faction, cmd, post, oracle_cult):
        tile = score_tile_vp(pre, faction, cmd, post, oracle_cult)
        delta = post.factions[faction].vp - pre.factions[faction].vp
        applies.append((pre.round, faction, cmd, tile, town_vp(pre, post), delta))
        ledger.on_apply(pre, faction, cmd, post, oracle_cult)

    def on_decision(state, faction, cmd):
        decisions.append((faction, cmd, ledger.snapshot(state)))

    result = replay_game(GAME, moves_df, deltas_df, on_decision=on_decision, on_apply=on_apply)
    assert result.error is None and result.mismatches == ()
    return applies, decisions, ledger


def _final(meta: pl.DataFrame, game_id: str) -> dict[str, int]:
    row = meta.filter(pl.col("game_id") == game_id)
    return {k: int(v) for k, v in json.loads(row["final_vp"][0]).items()}


def test_apply_split_separates_round_tile_town_and_other_vp(traced) -> None:
    applies, _, _ = traced
    by_cmd = {(r, f, c.raw): (tile, town, d) for r, f, c, tile, town, d in applies}
    # r2 TE upgrade: all 4 VP from the round tile
    assert by_cmd[(2, "dwarves", "upgrade loc=E7 building=TE")] == ({"dwarves": 4}, {}, 4)
    # r6 TP upgrade: 6 VP, of which the TP>>3 round tile is 3 (the rest is a favor)
    assert by_cmd[(6, "dwarves", "upgrade loc=D4 building=TP")] == ({"dwarves": 3}, {}, 6)
    # founding with TW3: the tile's 9 VP are town VP, none from the round tile
    assert by_cmd[(6, "dwarves", "gain_town tile=TW3 n1=1")] == ({}, {"dwarves": 9}, 9)
    # a pass bonus is neither
    assert by_cmd[(1, "dwarves", "pass tile=BON5")] == ({}, {}, 4)


def test_targets_at_game_start_match_the_hand_count(traced, dfs) -> None:
    _, decisions, ledger = traced
    final = _final(dfs[2], GAME)
    _, _, first = decisions[0]
    assert tuple(ledger.targets(first, ("dwarves",), final)[0]) == DWARVES_START
    every_seat = ledger.targets(first, ledger.factions, final)
    assert list(every_seat[:, 2]) == [final[f] - 20 for f in ledger.factions]


def test_town_vp_to_come_drops_by_the_founded_tile(traced, dfs) -> None:
    _, decisions, ledger = traced
    final = _final(dfs[2], GAME)
    dwarves = [(c, s) for f, c, s in decisions if f == "dwarves"]
    at = next(i for i, (c, _) in enumerate(dwarves) if c.verb == "gain_town" and c.tile == "TW3")
    town_before = ledger.targets(dwarves[at][1], ("dwarves",), final)[0, 1]
    town_after = ledger.targets(dwarves[at + 1][1], ("dwarves",), final)[0, 1]
    assert (town_before, town_after) == (9, 0)
    last_tp = max(i for i, (c, _) in enumerate(dwarves) if c.verb == "upgrade")
    assert ledger.targets(dwarves[last_tp][1], ("dwarves",), final)[0, 0] == 3


@pytest.mark.parametrize("game_id", ["4pLeague_S10_D1L1_G1", "4pLeague_S70_D3L1_G4"])
def test_town_to_come_covers_every_upcoming_founding(dfs, game_id) -> None:
    moves_df, deltas_df, meta = dfs
    ledger = VpLedger()
    decisions = []
    replay_game(
        game_id, moves_df, deltas_df, on_apply=ledger.on_apply,
        on_decision=lambda s, f, c: decisions.append((f, c, ledger.snapshot(s))),
    )
    final = _final(meta, game_id)
    foundings = [(f, c, s) for f, c, s in decisions if c.verb == "gain_town"]
    assert foundings
    for f, cmd, snap in foundings:
        tile, town, total = ledger.targets(snap, (f,), final)[0]
        assert town >= town_tile_vp(f, cmd.tile) >= TOWN_TILES[cmd.tile].vp
        assert total >= town


def test_extracted_records_carry_mover_relative_targets(dfs) -> None:
    from bgai.training.extract import extract_game

    moves_df, deltas_df, meta = dfs
    prov = GameProvenance(season=0, division=0, period=24_000, weight=1.0)
    records, _ = extract_game(GAME, moves_df, deltas_df, meta, provenance=prov)
    final = _final(meta, GAME)
    first = records[0]
    assert first.vp_to_come.shape == (MAX_SEATS, 3) and first.vp_to_come.dtype == np.int16
    assert list(first.vp_to_come[:4, 2]) == list(first.final_vps[:4] - 20)
    assert sorted(first.final_vps[:4].tolist()) == sorted(final.values())
    assert not first.vp_to_come[4:].any() and first.final_vps[4] == 0
    assert all((r.vp_to_come >= 0).all() for r in records)
    # rest-of-game totals only shrink as the game goes on (the last record is
    # before the final scoring, which still pays out)
    totals = [int(r.vp_to_come[:, 2].sum()) for r in records]
    assert totals[0] == sum(final.values()) - 80 and 0 < totals[-1] < totals[0]
    # dwarves founded 2 towns; every record agrees on the table's final count
    assert len({int(r.final_towns.sum()) for r in records}) == 1
    assert 2 in records[0].final_towns.tolist()


def test_a_final_vp_the_replay_cannot_reach_is_refused(dfs) -> None:
    from bgai.training.extract import extract_game

    moves_df, deltas_df, meta = dfs
    final = _final(meta, GAME)
    wrong = {**final, "dwarves": final["dwarves"] + 1}
    bad_meta = meta.filter(pl.col("game_id") == GAME).with_columns(
        pl.lit(json.dumps(wrong)).alias("final_vp")
    )
    prov = GameProvenance(season=0, division=0, period=24_000, weight=1.0)
    with pytest.raises(RuntimeError, match="invariant"):
        extract_game(GAME, moves_df, deltas_df, bad_meta, provenance=prov)
