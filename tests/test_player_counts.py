"""Player-count rules at 2, 3 and 5 seats (the corpus is all 4-player).

Expected values come from the reference rules (jsnell/terra-mystica):
``acting.pm`` ``register_faction`` (166-193) for the setup order,
``commands.pm`` ``command_randomize`` (1087) for a ``players + 3`` bonus
pool, and ``scoring.pm`` ``score_type_rankings`` (54-76) for final scoring,
which pays 18/12/6 (8/4/2 per cult) to the top three *levels* among the
seats present and splits a tied level's points evenly.
"""

from __future__ import annotations

import copy
import gzip
import json
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from bgai.arena.driver import SimState, advance, decision, new_game
from bgai.engine.tm.scoring import compute_cult_scoring, network_awards
from bgai.engine.tm.setup import GameOptions, GameSetup, load_setup
from bgai.engine.tm.state import GameState, Phase
from bgai.engine.tm.tiles import SCORE_TILES

SEATS: dict[int, tuple[str, ...]] = {
    2: ("chaosmagicians", "nomads"),
    3: ("witches", "nomads", "chaosmagicians"),
    5: ("engineers", "nomads", "mermaids", "chaosmagicians", "darklings"),
}


def _setup(factions: tuple[str, ...]) -> GameSetup:
    count = len(factions)
    return GameSetup(
        game_id=f"synthetic_{count}p",
        options=GameOptions(),
        factions=factions,
        score_tiles=tuple(SCORE_TILES[f"SCORE{i}"] for i in (2, 3, 4, 5, 6, 7)),
        bonus_tiles=tuple(f"BON{i}" for i in range(1, count + 4)),
        player_count=count,
    )


def _step(sim: SimState, prefer_pass: bool) -> tuple[SimState, str, Phase]:
    current = decision(sim)
    assert current is not None
    faction, offer = current
    phase = sim.game.phase
    passes = [m for m in offer if m.verb == "pass"]
    choice = passes[0] if prefer_pass and passes else offer[0]
    return advance(sim, choice, current), faction, phase


@pytest.mark.parametrize("count", sorted(SEATS))
def test_setup_order_snakes_over_every_seat(count: int) -> None:
    seats = SEATS[count]
    forward = [f for f in seats if f != "chaosmagicians"]
    expected_dwellings = forward + forward[::-1] + ["nomads", "chaosmagicians"]
    expected_bonus = list(seats[::-1])

    sim = new_game(_setup(seats))
    dwellings: list[str] = []
    bonus: list[str] = []
    while sim.game.phase in (Phase.SETUP_DWELLINGS, Phase.SETUP_BONUS):
        sim, faction, phase = _step(sim, prefer_pass=False)
        (dwellings if phase == Phase.SETUP_DWELLINGS else bonus).append(faction)

    assert dwellings == expected_dwellings
    assert bonus == expected_bonus
    assert sim.game.round == 1


@pytest.mark.parametrize("count", sorted(SEATS))
def test_round_one_plays_out_with_legal_moves(count: int) -> None:
    seats = SEATS[count]
    sim = new_game(_setup(seats))
    acted: set[str] = set()
    while sim.game.round < 2:
        sim, faction, phase = _step(sim, prefer_pass=True)
        if phase == Phase.ACTIONS:
            acted.add(faction)

    game = sim.game
    held = [game.factions[f].bonus for f in seats]
    unheld = set(game.setup.bonus_tiles) - set(held)
    assert acted == set(seats)
    assert set(game.turn_order) == set(seats)
    assert None not in held and len(set(held)) == count
    assert len(unheld) == 3
    assert all(game.bonus_coins[tile] >= 1 for tile in unheld)


@pytest.mark.parametrize("count", sorted(SEATS))
def test_full_game_finishes(count: int) -> None:
    rng = random.Random(count)
    sim = new_game(_setup(SEATS[count]))
    while (current := decision(sim)) is not None:
        sim = advance(sim, rng.choice(current[1]), current)
    assert sim.game.phase == Phase.FINISHED
    assert sim.game.round == 6


# --------------------------------------------------------------------------
# bonus pool size from the raw game JSON
# --------------------------------------------------------------------------

_SCORE_TILE: dict[str, Any] = {
    "vp": {"TP": 3},
    "cult": "WATER",
    "vp_mode": "build",
    "income": {"SPADE": 1},
    "req": 4,
    "income_display": "4 WATER -> 1 SPADE",
    "vp_display": "TP >> 3",
}


def _write_raw(tmp_path: Path, seats: tuple[str, ...], bonus_count: int) -> Path:
    raw = {
        "metadata": {"player_count": len(seats)},
        "options": {},
        "factions": {name: {"start_order": i + 1} for i, name in enumerate(seats)},
        "score_tiles": [copy.deepcopy(_SCORE_TILE) for _ in range(6)],
        "pool": {f"BON{i}": {} for i in range(1, bonus_count + 1)},
    }
    with gzip.open(tmp_path / "g.json.gz", "wt", encoding="utf-8") as f:
        json.dump(raw, f)
    return tmp_path


@pytest.mark.parametrize("count", sorted(SEATS))
def test_bonus_pool_is_players_plus_three(tmp_path: Path, count: int) -> None:
    raw_dir = _write_raw(tmp_path, SEATS[count], count + 3)
    assert len(load_setup("g", raw_dir=raw_dir).bonus_tiles) == count + 3


@pytest.mark.parametrize("count", sorted(SEATS))
@pytest.mark.parametrize("delta", [-1, 1])
def test_bonus_pool_of_another_size_is_refused(tmp_path: Path, count: int, delta: int) -> None:
    raw_dir = _write_raw(tmp_path, SEATS[count], count + 3 + delta)
    with pytest.raises(ValueError, match="bonus tiles"):
        load_setup("g", raw_dir=raw_dir)


# --------------------------------------------------------------------------
# final scoring rankings
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sizes", "expected"),
    [
        ({"a": 9, "b": 4}, {"a": 18, "b": 12}),
        ({"a": 5, "b": 5}, {"a": 15, "b": 15}),
        ({"a": 7, "b": 5, "c": 2}, {"a": 18, "b": 12, "c": 6}),
        ({"a": 9, "b": 8, "c": 6, "d": 6, "e": 1}, {"a": 18, "b": 12, "c": 3, "d": 3}),
        ({"a": 9, "b": 9, "c": 9, "d": 2, "e": 1}, {"a": 12, "b": 12, "c": 12}),
    ],
    ids=["2p", "2p-tie", "3p", "5p-tied-third", "5p-three-way-first"],
)
def test_network_awards_cover_only_the_seats_present(
    sizes: dict[str, int], expected: dict[str, int]
) -> None:
    assert network_awards(sizes) == expected


@pytest.mark.parametrize(
    ("count", "fire", "expected"),
    [
        (2, (3, 1), {0: 8, 1: 4}),
        (3, (3, 1, 0), {0: 8, 1: 4}),
        (5, (4, 4, 2, 1, 0), {0: 6, 1: 6, 2: 2}),
    ],
)
def test_cult_majority_pays_the_seats_present(
    count: int, fire: tuple[int, ...], expected: dict[int, int]
) -> None:
    seats = SEATS[count]
    state = GameState.initial(_setup(seats))
    cults = {
        name: {**{c: 0 for c in state.cults[name]}, "FIRE": steps}
        for name, steps in zip(seats, fire, strict=True)
    }
    awards = compute_cult_scoring(replace(state, cults=cults))["FIRE"]
    assert awards == {seats[i]: vp for i, vp in expected.items()}
