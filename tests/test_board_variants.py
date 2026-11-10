"""A game's board comes from its own map data (``metadata.base_map``).

Real raw games are all on the original map; the other maps are certified
terrains from ``tests/map_terrains.py``, fed through the same loader a
fetched game will go through.
"""

from __future__ import annotations

import copy
import glob
import gzip
import json
import pickle
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from map_terrains import (
    FIRE_ICE_1_ID,
    FIRE_ICE_2_ID,
    FJORDS_21_ID,
    LOON_LAKES_16_ID,
    ORIGINAL_2017_VP_ID,
    ORIGINAL_ID,
    TERRAINS,
)

from bgai.arena.driver import advance, decision, new_game
from bgai.arena.setup_factory import fresh_setup
from bgai.engine.tm.board import BASE_MAP, RIVER, base_board, board_from_terrain, terrain_id
from bgai.engine.tm.connectivity import directly_adjacent
from bgai.engine.tm.factions_data import FACTIONS
from bgai.engine.tm.setup import load_setup
from bgai.engine.tm.state import GameState, Phase
from bgai.env.codec import setup_from_dict, setup_to_dict

_SCORE_TILE: dict[str, Any] = {
    "vp": {"TP": 3},
    "cult": "WATER",
    "vp_mode": "build",
    "income": {"SPADE": 1},
    "req": 4,
    "income_display": "4 WATER -> 1 SPADE",
    "vp_display": "TP >> 3",
}

RAW_GAMES = sorted(glob.glob("data/raw/games/*.json.gz"))


def _raw(metadata: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "metadata": {"player_count": 2, **metadata},
        "options": {},
        "factions": {"nomads": {"start_order": 1}, "darklings": {"start_order": 2}},
        "score_tiles": [copy.deepcopy(_SCORE_TILE) for _ in range(6)],
        "pool": {f"BON{i}": {} for i in range(1, 6)},
        **extra,
    }


def _load(tmp_path: Path, raw: dict[str, Any]):
    with gzip.open(tmp_path / "g.json.gz", "wt", encoding="utf-8") as f:
        json.dump(raw, f)
    return load_setup("g", raw_dir=tmp_path)


def _variant(map_id: str) -> dict[str, Any]:
    return {"map_variant": map_id, "base_map": TERRAINS[map_id], "vp_variant": None}


@pytest.mark.skipif(not RAW_GAMES, reason="no crawled games available")
def test_base_game_board_reproduces_base_map() -> None:
    path = RAW_GAMES[0]
    raw = json.loads(gzip.decompress(Path(path).read_bytes()))
    board = load_setup(Path(path).name.removesuffix(".json.gz")).board

    assert board is base_board()
    assert board.terrain == tuple(BASE_MAP)
    assert terrain_id(board.terrain) == ORIGINAL_ID
    snapshot = {k: v for k, v in raw["map"].items() if isinstance(v, dict) and "row" in v}
    assert set(snapshot) == set(board.hexes)
    for key, cell in snapshot.items():
        hex_ = board.hexes[key]
        assert (int(cell["row"]), int(cell["col"])) == (hex_.row, hex_.col), key
        assert (cell["color"] == RIVER) == (hex_.color == RIVER), key


# Spot checks read straight off each terrain's first land row.
_FIRST_ROW = {
    FIRE_ICE_1_ID: ({"B1": "brown", "B2": "brown", "B3": "black"}, "A1", 112),
    FIRE_ICE_2_ID: ({"A1": "brown", "A5": "brown", "A10": "blue"}, None, 113),
    LOON_LAKES_16_ID: ({"B1": "gray", "B8": "red", "B9": "green"}, "A1", 112),
    FJORDS_21_ID: ({"A1": "green", "A2": "black", "A3": "brown"}, "r33", 113),
}


@pytest.mark.parametrize("map_id", sorted(_FIRST_ROW))
def test_variant_game_starts_on_its_own_terrain(tmp_path: Path, map_id: str) -> None:
    setup = _load(tmp_path, _raw(_variant(map_id)))
    hexes = GameState.initial(setup).hexes
    colors, absent, count = _FIRST_ROW[map_id]

    assert {key: hexes[key].color for key in colors} == colors
    if absent is not None:
        assert absent not in hexes
    assert len(hexes) == count


def test_adjacency_follows_the_games_map(tmp_path: Path) -> None:
    # Fire & Ice side 1's first land row is row index 1, so B1 = (1, 0)
    # sits on an odd row: map.pm pairs it with (2, 0) and (2, 1) below,
    # and (1, 1) is its first river hex. Row 0 is empty.
    state = GameState.initial(_load(tmp_path, _raw(_variant(FIRE_ICE_1_ID))))
    assert directly_adjacent(state, "B1") == {"r0", "C1", "C2"}


def test_terrain_that_does_not_hash_to_the_map_id_is_refused(tmp_path: Path) -> None:
    metadata = {"map_variant": FIRE_ICE_2_ID, "base_map": list(BASE_MAP)}
    with pytest.raises(ValueError, match="does not hash"):
        _load(tmp_path, _raw(metadata))


def test_variant_without_terrain_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no metadata.base_map"):
        _load(tmp_path, _raw({"map_variant": FIRE_ICE_1_ID}))


def test_original_map_id_without_terrain_loads_the_base_board(tmp_path: Path) -> None:
    assert _load(tmp_path, _raw({"map_variant": ORIGINAL_ID})).board is base_board()


def test_snapshot_that_disagrees_with_the_terrain_is_refused(tmp_path: Path) -> None:
    snapshot = {
        key: {"row": h.row, "col": h.col, "color": h.color}
        for key, h in base_board().hexes.items()
    }
    _load(tmp_path, _raw({}, map=snapshot))
    snapshot["A1"] = {**snapshot["A1"], "row": 1}
    with pytest.raises(ValueError, match="A1"):
        _load(tmp_path, _raw({}, map=snapshot))


def test_vp_variant_map_sets_starting_vp(tmp_path: Path) -> None:
    metadata = {
        "map_variant": ORIGINAL_2017_VP_ID,
        "base_map": list(BASE_MAP),
        "vp_variant": "original_2017",
    }
    # Game/Constants.pm %vp_setups original_2017: darklings 15, nomads 19.
    vp_setup = {"darklings": 15, "nomads": 19, "fakirs": 33}
    setup = _load(tmp_path, _raw(metadata, vp_setup=vp_setup))
    factions = GameState.initial(setup).factions

    assert setup.board is base_board()
    assert (factions["nomads"].vp, factions["darklings"].vp) == (19, 15)


def test_non_variant_map_starts_everyone_on_twenty(tmp_path: Path) -> None:
    factions = GameState.initial(_load(tmp_path, _raw({}))).factions
    assert {fs.vp for fs in factions.values()} == {20}


@pytest.mark.parametrize("map_id", sorted(TERRAINS))
def test_full_game_plays_on_every_map(map_id: str) -> None:
    board = board_from_terrain(tuple(TERRAINS[map_id]))
    setup = replace(fresh_setup(seed=11), board=board)
    sim = new_game(setup)

    faction, offer = decision(sim)
    home = FACTIONS[faction].color
    assert {m.loc for m in offer} == {k for k, h in board.hexes.items() if h.color == home}

    rng = random.Random(map_id)
    while (current := decision(sim)) is not None:
        sim = advance(sim, rng.choice(current[1]), current)
    assert sim.game.phase == Phase.FINISHED
    assert set(sim.game.hexes) == set(board.hexes)
    assert all(pair in board.bridgable for pair in sim.game.bridges)


def test_board_is_one_object_per_terrain_across_pickling() -> None:
    board = board_from_terrain(tuple(TERRAINS[FIRE_ICE_1_ID]))
    assert board_from_terrain(tuple(TERRAINS[FIRE_ICE_1_ID])) is board
    setup = replace(fresh_setup(seed=3), board=board)
    assert pickle.loads(pickle.dumps(setup)).board is board


def test_codec_round_trips_the_board_and_starting_vp() -> None:
    base = fresh_setup(seed=5)
    variant = replace(
        base,
        board=board_from_terrain(tuple(TERRAINS[FJORDS_21_ID])),
        starting_vp={"darklings": 15},
    )
    assert setup_from_dict(setup_to_dict(variant)) == variant
    assert setup_from_dict(setup_to_dict(variant)).board is variant.board
    assert "terrain" not in setup_to_dict(base)


@pytest.mark.parametrize(
    "terrain",
    [
        ["brown", "gray"],
        ["brown", "lava", "E"],
        ["brown"] * 14 + ["E"],
    ],
    ids=["no-row-end", "unknown-token", "row-too-wide"],
)
def test_malformed_terrain_is_refused(tmp_path: Path, terrain: list[str]) -> None:
    with pytest.raises(ValueError, match="base_map invalid"):
        _load(tmp_path, _raw({"base_map": terrain}))
