"""A setup survives JSON: same table, same game."""

from __future__ import annotations

import json
import random
from dataclasses import replace

import pytest
from seat_setups import SEATS, synthetic_setup
from web_helpers import HAS_CORPUS, NEEDS_CORPUS, four_seat_setup

from bgai.arena.driver import advance, decision, new_game
from bgai.engine.tm.setup import GameOptions, GameSetup
from bgai.engine.tm.setup_json import setup_from_json, setup_to_json
from bgai.engine.tm.state_key import game_key


def _through_json(setup: GameSetup) -> GameSetup:
    return setup_from_json(json.loads(json.dumps(setup_to_json(setup))))


def _random_game(setup: GameSetup, seed: int) -> tuple[list[str], tuple, dict[str, int]]:
    rng = random.Random(seed)
    sim = new_game(setup)
    moves: list[str] = []
    while (pending := decision(sim)) is not None:
        choice = rng.choice(pending[1])
        moves.append(f"{pending[0]} {choice.verb} {choice.loc} {choice.tile}")
        sim = advance(sim, choice, pending)
    return moves, game_key(sim.game), {f: s.vp for f, s in sim.game.factions.items()}


@pytest.mark.parametrize("factions", [*SEATS.values(), ("witches", "nomads", "giants", "fakirs")])
def test_synthetic_setups_round_trip(factions: tuple[str, ...]) -> None:
    setup = replace(
        synthetic_setup(factions),
        options=GameOptions(strict_leech=True, shipping_bonus=True),
        starting_vp={factions[0]: 23},
    )
    assert _through_json(setup) == setup


def test_a_game_plays_identically_from_the_round_tripped_setup() -> None:
    setup = four_seat_setup()
    assert _random_game(_through_json(setup), 11) == _random_game(setup, 11)


@pytest.mark.parametrize(
    "broken",
    [
        {"factions": ["witches", "witches", "nomads", "giants"]},
        {"factions": ["witches", "nomads", "giants", "nobody"]},
        {"score_tiles": ["SCORE1"]},
        {"bonus_tiles": ["BON1"]},
        {"options": ["not_an_option"]},
        {"terrain": "base"},
        {"starting_vp": {"witches": "20"}},
        {"player_count": True},
    ],
)
def test_malformed_setups_are_refused(broken: dict) -> None:
    with pytest.raises(ValueError):
        setup_from_json({**setup_to_json(four_seat_setup()), **broken})


@pytest.mark.skipif(not HAS_CORPUS, reason=NEEDS_CORPUS)
def test_real_setups_round_trip_and_replay() -> None:
    from bgai.arena.setups import sample_setup

    setups = [sample_setup(random.Random(seed)) for seed in range(40)]
    for setup in setups:
        assert _through_json(setup) == setup
    for seed, setup in enumerate(setups[:3]):
        assert _random_game(_through_json(setup), seed) == _random_game(setup, seed)
