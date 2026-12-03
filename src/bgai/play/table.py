"""One game at a decision point, as an immutable value.

``start`` deals a table, ``play`` returns the table after one candidate
is played, ``replay`` rebuilds a table from the move strings of its log,
and ``position_view`` is the JSON a page draws. Nothing here knows about
threads, HTTP or which agent sits where.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from http import HTTPStatus

from bgai.arena.driver import SimState, advance, decision, new_game
from bgai.arena.snapshot import (
    board_json,
    decision_kind,
    move_hexes,
    move_string,
    move_text,
    setup_json,
    state_json,
    vps,
)
from bgai.data.ledger_parser import ParsedCommand
from bgai.engine.tm.setup import GameSetup
from bgai.engine.tm.tiles import TOWN_TILES

LOG_TAIL = 60
BOARD = board_json()

Offer = tuple[ParsedCommand, ...]


class PlayError(Exception):
    """A request the table cannot honour; ``code`` is its HTTP status."""

    def __init__(self, code: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Table:
    """A game at a decision point. ``pending`` is ``decision(sim)``,
    computed once; ``human`` is None in watch mode."""

    seed: int
    setup: GameSetup
    human: str | None
    sim: SimState
    pending: tuple[str, Offer] | None
    bridge_owner: Mapping[frozenset[str], str]
    log: tuple[dict, ...]

    @property
    def human_to_move(self) -> bool:
        """A real choice for the human; single-move offers play themselves."""
        return (
            self.pending is not None and self.pending[0] == self.human and len(self.pending[1]) > 1
        )


def start(seed: int, setup: GameSetup, human: str | None) -> Table:
    sim = new_game(setup)
    return Table(seed, setup, human, sim, decision(sim), {}, ())


def play(table: Table, index: int, think_s: float | None = None) -> Table:
    """``table`` after the pending faction plays candidate ``index``."""
    assert table.pending is not None
    faction, offer = table.pending
    choice = offer[index]
    sim = advance(table.sim, choice, table.pending)
    built = dict.fromkeys(sim.game.bridges - table.sim.game.bridges, faction)
    entry = {
        "i": table.sim.decisions,
        "round": table.sim.game.round,
        "faction": faction,
        "kind": decision_kind(table.sim),
        "text": move_text(choice),
        "move": move_string(choice),
        "hexes": move_hexes(choice),
        "bot": faction != table.human,
        "forced": len(offer) == 1,
        "vp_gain": sim.game.factions[faction].vp - table.sim.game.factions[faction].vp,
        "think_s": None if think_s is None else round(think_s, 3),
    }
    return replace(
        table,
        sim=sim,
        pending=decision(sim),
        bridge_owner={**table.bridge_owner, **built},
        log=(*table.log, entry),
    )


def play_forced(table: Table) -> Table:
    """``table`` after every single-move offer in a row has played itself."""
    while table.pending is not None and len(table.pending[1]) == 1:
        table = play(table, 0)
    return table


def replay(setup: GameSetup, human: str | None, moves: Sequence[str], seed: int = 0) -> Table:
    """The table whose log reads ``moves`` (``move_string`` of each entry,
    forced ones included), rebuilt from the deal. Raises ``ValueError`` on
    a move the position does not offer."""
    table = start(seed, setup, human)
    for number, move in enumerate(moves):
        if table.pending is None:
            raise ValueError(f"move {number} ({move!r}) comes after the game ended")
        faction, offer = table.pending
        offered = [move_string(candidate) for candidate in offer]
        if move not in offered:
            raise ValueError(f"move {number} ({move!r}) is not offered to {faction}")
        table = play(table, offered.index(move))
    return table


def resolve_seat(setup: GameSetup, seat: object) -> str | None:
    if seat is None:
        return setup.factions[0]
    if seat == "watch":
        return None
    if isinstance(seat, int) and 0 <= seat < len(setup.factions):
        return setup.factions[seat]
    if isinstance(seat, str) and seat in setup.factions:
        return seat
    raise PlayError(
        HTTPStatus.BAD_REQUEST,
        f"seat must be one of {list(setup.factions)}, a seat index 0-3, or 'watch'",
    )


def preview(seed: int, setup: GameSetup) -> dict:
    return {"seed": seed, "game_id": setup.game_id, **setup_json(setup, TOWN_TILES)}


def candidates(table: Table) -> list[dict]:
    """The pending offer as the page lists it; empty once the game is over."""
    offer = table.pending[1] if table.pending else ()
    return [
        {
            "index": i,
            "verb": m.verb,
            "move": move_string(m),
            "text": move_text(m),
            "hexes": move_hexes(m),
        }
        for i, m in enumerate(offer)
    ]


def position_view(table: Table) -> dict:
    """Everything a page draws that depends only on the table. The caller
    adds what belongs to its session: status, version, candidates, undo."""
    game = table.sim.game
    return {
        "game": {
            "seed": table.seed,
            "game_id": table.setup.game_id,
            "human": table.human,
            **setup_json(table.setup, TOWN_TILES),
        },
        "board": BOARD,
        "round": game.round,
        "phase": game.phase.value,
        "to_move": table.pending[0] if table.pending else None,
        "kind": decision_kind(table.sim) if table.pending else None,
        "state": state_json(game, table.bridge_owner),
        "vp": vps(game),
        "log": list(table.log[-LOG_TAIL:]),
        "log_total": len(table.log),
        "final_vp": vps(game) if table.pending is None else None,
    }
