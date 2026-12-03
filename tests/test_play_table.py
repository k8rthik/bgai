"""bgai.play.table: a table is rebuilt exactly from the moves of its log."""

from __future__ import annotations

import random

import pytest
from web_helpers import four_seat_setup

from bgai.arena.snapshot import move_string
from bgai.engine.tm.state_key import game_key
from bgai.play.table import Table, play, play_forced, replay, start


def _seeded_game(seed: int, human: str | None, stop_after: int | None = None) -> Table:
    rng = random.Random(seed)
    table = start(seed, four_seat_setup(), human)
    while table.pending is not None and len(table.log) != stop_after:
        table = play(table, rng.randrange(len(table.pending[1])))
    return table


@pytest.mark.parametrize("human", ["nomads", None])
def test_replay_reproduces_a_full_game(human: str | None) -> None:
    played = _seeded_game(4, human)
    assert played.pending is None and len(played.log) > 100

    rebuilt = replay(played.setup, human, [e["move"] for e in played.log], seed=4)
    assert rebuilt.log == played.log
    assert rebuilt.pending is None
    assert game_key(rebuilt.sim.game) == game_key(played.sim.game)
    assert rebuilt.sim.game == played.sim.game
    assert rebuilt.bridge_owner == played.bridge_owner


def test_replay_stops_at_the_same_pending_decision() -> None:
    played = _seeded_game(9, "witches", stop_after=120)
    rebuilt = replay(played.setup, "witches", [e["move"] for e in played.log])
    assert rebuilt.pending == played.pending
    assert rebuilt.sim == played.sim


def test_replay_fails_loudly_on_a_move_the_position_does_not_offer() -> None:
    played = _seeded_game(9, None, stop_after=30)
    moves = [e["move"] for e in played.log]
    with pytest.raises(ValueError, match="move 30 .* is not offered"):
        replay(played.setup, None, [*moves, "build loc=Z99"])
    finished = _seeded_game(4, None)
    with pytest.raises(ValueError, match="after the game ended"):
        replay(finished.setup, None, [*[e["move"] for e in finished.log], "pass"])


def test_forced_moves_play_themselves_and_are_logged_as_forced() -> None:
    table = play_forced(_seeded_game(2, "nomads", stop_after=60))
    assert table.pending is None or len(table.pending[1]) > 1

    walk = start(table.seed, table.setup, table.human)
    for entry in table.log:
        assert walk.pending is not None
        offered = [move_string(m) for m in walk.pending[1]]
        assert entry["forced"] == (len(offered) == 1)
        walk = play(walk, offered.index(entry["move"]))
    assert any(e["forced"] for e in table.log)
