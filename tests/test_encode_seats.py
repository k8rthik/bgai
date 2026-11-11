"""Encoding v6: seat slots for 2- to 5-player tables, hex rows by board cell.

The corpus is all 4-player on the original map, so the tables here are
synthetic (``seat_setups``) and the maps are the certified terrains of
``map_terrains``. The 4-player prefix is pinned separately, against the v5
encoder's digests (``test_encode_state_parity``).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from map_terrains import FIRE_ICE_1_ID, FIRE_ICE_2_ID, FJORDS_21_ID, LOON_LAKES_16_ID, TERRAINS
from seat_setups import SEATS, random_positions, synthetic_setup

from bgai.arena.driver import decision, new_game
from bgai.arena.setup_factory import fresh_setup
from bgai.engine.tm.board import RIVER, base_board, board_from_terrain
from bgai.engine.tm.setup import GameSetup
from bgai.training.encode_move import encode_move
from bgai.training.encode_state import (
    GLOBAL_DIM,
    GLOBAL_DIM_V5,
    HEX_FEAT_DIM,
    HEX_OWNER_OFFSET,
    MAX_SEATS,
    PLAYER_COUNTS,
    SEAT_MASK,
    SEAT_SECTIONS,
    encode_state,
    present_seats,
)
from bgai.training.vocab import COLOR_INDEX, COLORS, HEXES, UnsupportedBoard, hex_rows

_SECTIONS = ("seat", "economy", "scoring", "plan", "rivals")


def _table(count: int) -> GameSetup:
    return fresh_setup(seed=5) if count == 4 else synthetic_setup(SEATS[count])


@pytest.fixture(scope="module", params=PLAYER_COUNTS, ids=lambda c: f"{c}p")
def positions(request: pytest.FixtureRequest) -> tuple[int, list]:
    count = request.param
    return count, [sim.game for sim in random_positions(_table(count), seed=count, every=3)]


def test_fifth_slots_mask_and_count_are_appended_after_v5() -> None:
    fifth = [SEAT_SECTIONS[name].starts[MAX_SEATS - 1] for name in _SECTIONS]
    widths = [SEAT_SECTIONS[name].width for name in _SECTIONS]
    assert fifth[0] == GLOBAL_DIM_V5 == 655
    assert [a + w for a, w in zip(fifth, widths, strict=True)] == [*fifth[1:], SEAT_MASK]
    assert GLOBAL_DIM == SEAT_MASK + MAX_SEATS + len(PLAYER_COUNTS) == 780
    assert HEX_FEAT_DIM == HEX_OWNER_OFFSET + MAX_SEATS == 18


def test_a_seats_blocks_read_the_same_in_every_slot(positions) -> None:
    count, states = positions
    assert len(states) > 15
    for state in states[::2]:
        seats = state.setup.factions
        encoded = {f: encode_state(state, f).globals for f in seats}
        for mover in seats:
            for slot in range(count):
                seat = seats[(seats.index(mover) + slot) % count]
                for name in _SECTIONS:
                    section = SEAT_SECTIONS[name]
                    got = section.block(encoded[mover], slot)
                    assert np.array_equal(got, section.block(encoded[seat], 0)), (name, slot)
                assert SEAT_SECTIONS["seat"].block(encoded[mover], slot).any()


def test_absent_slots_are_zero_and_the_mask_and_count_name_the_table(positions) -> None:
    count, states = positions
    for state in states[::3]:
        for mover in state.setup.factions:
            enc = encode_state(state, mover)
            assert present_seats(enc.globals).tolist() == [s < count for s in range(MAX_SEATS)]
            one_hot = enc.globals[SEAT_MASK + MAX_SEATS :].tolist()
            assert one_hot == [int(c == count) for c in PLAYER_COUNTS]
            for slot in range(count, MAX_SEATS):
                for name in _SECTIONS:
                    assert not SEAT_SECTIONS[name].block(enc.globals, slot).any(), (name, slot)
            assert not enc.hex_planes[:, HEX_OWNER_OFFSET + count :].any()


def test_hex_owner_columns_follow_the_movers_seat_order(positions) -> None:
    count, states = positions
    state = states[-1]
    seats = state.setup.factions
    owned = {key: hx.owner for key, hx in state.hexes.items() if hx.owner is not None}
    assert set(owned.values()) == set(seats)
    for mover in seats:
        planes = encode_state(state, mover).hex_planes
        for row, key in enumerate(HEXES):
            want = np.zeros(MAX_SEATS, dtype=np.int8)
            if key in owned:
                want[(seats.index(owned[key]) - seats.index(mover)) % count] = 1
            assert np.array_equal(planes[row, HEX_OWNER_OFFSET:], want), (mover, key)


def test_the_original_map_keeps_the_sorted_key_rows() -> None:
    assert hex_rows(base_board()) == HEXES


def _original_row(board, key: str) -> int:
    cell = board.hexes[key]
    base = base_board().hexes
    return next(
        i for i, k in enumerate(HEXES) if (base[k].row, base[k].col) == (cell.row, cell.col)
    )


@pytest.mark.parametrize("map_id", [FIRE_ICE_2_ID, FJORDS_21_ID], ids=["fire_ice_2", "fjords"])
def test_a_map_on_the_original_cells_puts_each_cell_on_its_original_row(map_id: str) -> None:
    board = board_from_terrain(tuple(TERRAINS[map_id]))
    sim = new_game(replace(fresh_setup(seed=11), board=board))
    faction, offer = decision(sim)
    planes = encode_state(sim.game, faction).hex_planes
    for key, hx in board.hexes.items():
        row = planes[_original_row(board, key)]
        if hx.color == RIVER:
            assert row[len(COLORS)] == 1 and not row[: len(COLORS)].any(), key
        else:
            assert row[COLOR_INDEX[hx.color]] == 1 and row[len(COLORS)] == 0, key
    for move in offer:
        assert encode_move(move, sim.game, faction)[1] == _original_row(board, move.loc) + 1


@pytest.mark.parametrize(
    "map_id", [FIRE_ICE_1_ID, LOON_LAKES_16_ID], ids=["fire_ice_1", "loon_lakes"]
)
def test_a_map_on_other_cells_is_refused(map_id: str) -> None:
    board = board_from_terrain(tuple(TERRAINS[map_id]))
    sim = new_game(replace(fresh_setup(seed=11), board=board))
    faction, offer = decision(sim)
    with pytest.raises(UnsupportedBoard):
        encode_state(sim.game, faction)
    with pytest.raises(UnsupportedBoard):
        encode_move(offer[0], sim.game, faction)
