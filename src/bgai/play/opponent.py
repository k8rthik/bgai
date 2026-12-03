"""The opponent request: the one message every opponent model sees,
whether it runs in the page or behind an HTTP endpoint.

``opponent_request`` describes the pending decision of a table.
``table_from_request`` is the other end: it validates a request and
rebuilds the same table from the setup and the move log, so a remote
opponent searches the real position instead of trusting a snapshot.
The contract is written down in ``docs/web-play.md``.
"""

from __future__ import annotations

from bgai.arena.snapshot import decision_kind, move_string, move_text, state_json, vps
from bgai.engine.tm.setup_json import setup_from_json, setup_to_json
from bgai.play.table import Table, replay

PROTOCOL = 1
MAX_MOVES = 5000


class RequestMismatch(ValueError):
    """The request is well formed but does not describe the position its
    own setup and moves lead to (a different engine build, or a bug)."""


def opponent_request(table: Table, engine: str) -> dict:
    if table.pending is None:
        raise ValueError("the game is over: no decision to request")
    faction, offer = table.pending
    game = table.sim.game
    return {
        "protocol": PROTOCOL,
        "engine": engine,
        "setup": setup_to_json(table.setup),
        "human": table.human,
        "moves": [entry["move"] for entry in table.log],
        "faction": faction,
        "round": game.round,
        "kind": decision_kind(table.sim),
        "candidates": [
            {"index": i, "move": move_string(m), "text": move_text(m)} for i, m in enumerate(offer)
        ],
        "state": state_json(game, table.bridge_owner),
        "vp": vps(game),
    }


def _candidate_moves(request: dict) -> list[str]:
    listed = request.get("candidates")
    if not isinstance(listed, list) or not listed:
        raise ValueError("'candidates' must be a non-empty list")
    moves: list[str] = []
    for position, candidate in enumerate(listed):
        if not isinstance(candidate, dict) or candidate.get("index") != position:
            raise ValueError("'candidates' must be objects indexed 0..n-1 in order")
        if not isinstance(candidate.get("move"), str):
            raise ValueError("every candidate needs a 'move' string")
        moves.append(candidate["move"])
    return moves


def _log_moves(request: dict) -> list[str]:
    moves = request.get("moves")
    if not isinstance(moves, list) or not all(isinstance(m, str) for m in moves):
        raise ValueError("'moves' must be a list of move strings")
    if len(moves) > MAX_MOVES:
        raise ValueError(f"'moves' is longer than {MAX_MOVES}")
    return moves


def table_from_request(request: object) -> Table:
    """The table a request describes, pending on the requested decision.

    Raises ``ValueError`` for a malformed request and ``RequestMismatch``
    when the rebuilt position offers something else than the request says.
    """
    if not isinstance(request, dict):
        raise ValueError("the request must be a JSON object")
    if request.get("protocol") != PROTOCOL:
        raise ValueError(f"unsupported protocol {request.get('protocol')!r}, expected {PROTOCOL}")
    human = request.get("human")
    if human is not None and not isinstance(human, str):
        raise ValueError("'human' must be a faction name or null")
    setup = setup_from_json(request.get("setup"))
    listed = _candidate_moves(request)
    try:
        table = replay(setup, human, _log_moves(request))
    except ValueError as exc:
        raise RequestMismatch(f"the move log does not replay: {exc}") from exc
    if table.pending is None:
        raise RequestMismatch("the move log ends the game: nothing to decide")
    faction, offer = table.pending
    if faction != request.get("faction"):
        asked = request.get("faction")
        raise RequestMismatch(f"the position is {faction}'s decision, not {asked!r}")
    if [move_string(m) for m in offer] != listed:
        raise RequestMismatch("the position offers different candidates than the request lists")
    return table


def answer_index(request: dict, answer: object) -> int:
    """The candidate index an opponent's answer names: ``{"index": n}`` or
    ``{"move": "<move string>"}``. Raises ``ValueError`` otherwise."""
    moves = _candidate_moves(request)
    if not isinstance(answer, dict):
        raise ValueError("the answer must be a JSON object")
    index, move = answer.get("index"), answer.get("move")
    if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(moves):
        return index
    if isinstance(move, str) and move in moves:
        return moves.index(move)
    raise ValueError("the answer must name a candidate by 'index' or by 'move'")
