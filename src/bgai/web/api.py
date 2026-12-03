"""The browser-facing session: one game, driven call by call.

Loaded under Pyodide from ``bgai-engine.zip`` (``tools/build_web_bundle.py``).
Every function takes and returns plain JSON-shaped Python objects. The
page owns the clock and the seats: it calls ``play`` for the human and for
the bots alike, asking ``builtin_choose`` or a remote model (through
``opponent_request``) which candidate a bot wants. Single-move offers play
themselves. Errors raise ``PlayError`` with a message fit to show.

From JavaScript use ``call_json``: it takes the arguments and returns the
result as JSON text, so no proxy conversion is involved (Pyodide turns a
JS ``null`` into its own ``JsNull``, not ``None``, on the direct route).
``docs/web-play.md`` is the contract.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache
from http import HTTPStatus
from typing import Literal

from bgai.agents import Agent, GreedyAgent, RandomAgent
from bgai.engine.tm.setup import GameSetup
from bgai.engine.tm.setup_json import setup_from_json
from bgai.play import opponent
from bgai.play import table as play_table
from bgai.play.table import PlayError, Table

Status = Literal["idle", "human", "bot", "over"]


@dataclass(frozen=True)
class Builtin:
    label: str
    factory: Callable[[], Agent]


BUILTINS: dict[str, Builtin] = {
    "greedy": Builtin("Greedy (one-move lookahead)", GreedyAgent),
    "random": Builtin("Random", RandomAgent),
}
"""In-page opponents. A pure-Python agent becomes selectable by adding
one entry; it is constructed once, on first use."""


@dataclass(frozen=True)
class Session:
    setups: tuple[GameSetup, ...] = ()
    table: Table | None = None
    history: tuple[Table, ...] = ()
    version: int = 0


_session = Session()


def _commit(session: Session) -> dict:
    global _session
    _session = replace(session, version=_session.version + 1)
    return view()


def _status(table: Table | None) -> Status:
    if table is None:
        return "idle"
    if table.pending is None:
        return "over"
    return "human" if table.human_to_move else "bot"


def _pending_table() -> Table:
    table = _session.table
    if table is None or table.pending is None:
        raise PlayError(HTTPStatus.CONFLICT, f"no decision is pending ({_status(table)})")
    return table


def _setup_for(seed: int) -> GameSetup:
    setups = _session.setups
    if not setups:
        raise PlayError(HTTPStatus.CONFLICT, "no setups loaded: call load_setups first")
    return setups[random.Random(seed).randrange(len(setups))]


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PlayError(HTTPStatus.BAD_REQUEST, f"{name} must be an integer")
    return value


@cache
def engine_id() -> str:
    """The bundle this module was imported from: the first 12 hex digits
    of the zip's sha256 (``manifest.json``'s ``engine``), or ``"dev"``
    when running from a source tree."""
    archive = getattr(__loader__, "archive", None)
    if archive is None:
        return "dev"
    with open(archive, "rb") as zipped:
        return hashlib.sha256(zipped.read()).hexdigest()[:12]


def load_setups(setups: list[dict]) -> int:
    """Replace the tables ``new_game`` and ``preview`` draw from."""
    global _session
    try:
        loaded = tuple(setup_from_json(entry) for entry in setups)
    except ValueError as exc:
        raise PlayError(HTTPStatus.BAD_REQUEST, f"bad setup: {exc}") from exc
    _session = replace(_session, setups=loaded)
    return len(loaded)


def preview(seed: int) -> dict:
    """The table ``new_game(seed, ...)`` would deal."""
    seed = _integer(seed, "seed")
    return play_table.preview(seed, _setup_for(seed))


def new_game(seed: int | None, seat: object) -> dict:
    """Deal the table for ``seed`` (random when None). ``seat`` is the
    human's faction name, seat index, or ``"watch"`` for no human."""
    seed = random.randrange(1_000_000) if seed is None else _integer(seed, "seed")
    setup = _setup_for(seed)
    table = play_table.start(seed, setup, play_table.resolve_seat(setup, seat))
    return _commit(replace(_session, table=play_table.play_forced(table), history=()))


def view() -> dict:
    table = _session.table
    if table is None:
        return {"status": "idle", "version": _session.version}
    return {
        "status": _status(table),
        "version": _session.version,
        "error": None,
        **play_table.position_view(table),
        "candidates": play_table.candidates(table),
        "can_undo": bool(_session.history),
    }


def play(index: int, version: int | None = None) -> dict:
    """Play candidate ``index`` for whoever is pending, human or bot. A
    ``version`` other than the current one is rejected as stale."""
    if version is not None and _integer(version, "version") != _session.version:
        raise PlayError(
            HTTPStatus.CONFLICT,
            f"stale move: the position is at version {_session.version}, "
            f"the move was for {version}",
        )
    table = _pending_table()
    assert table.pending is not None
    offered = len(table.pending[1])
    if not 0 <= _integer(index, "index") < offered:
        raise PlayError(
            HTTPStatus.BAD_REQUEST, f"index {index} outside the offer (0..{offered - 1})"
        )
    history = (*_session.history, table) if table.human_to_move else _session.history
    after = play_table.play_forced(play_table.play(table, index))
    return _commit(replace(_session, table=after, history=history))


def undo() -> dict:
    """Back to the human's previous decision."""
    if not _session.history:
        raise PlayError(HTTPStatus.CONFLICT, "nothing to undo")
    return _commit(
        replace(_session, table=_session.history[-1], history=_session.history[:-1])
    )


def opponent_request() -> dict:
    """The model-agnostic description of the pending bot decision."""
    table = _pending_table()
    if table.human_to_move:
        raise PlayError(HTTPStatus.CONFLICT, "the pending decision is the human's")
    return opponent.opponent_request(table, engine_id())


@cache
def _builtin(name: str) -> Agent:
    if name not in BUILTINS:
        raise PlayError(
            HTTPStatus.BAD_REQUEST, f"unknown builtin agent {name!r} (have {sorted(BUILTINS)})"
        )
    return BUILTINS[name].factory()


def builtin_choose(name: str) -> int:
    """The candidate index builtin agent ``name`` picks for the pending
    decision. Deterministic in (seed, position), so undo and replay agree."""
    table = _pending_table()
    assert table.pending is not None
    faction, offer = table.pending
    rng = random.Random(f"{table.seed}:{table.sim.decisions}:{name}")
    return offer.index(_builtin(name).choose(table.sim.game, faction, offer, rng))


def builtin_agents() -> list[dict]:
    return [{"id": name, "label": builtin.label} for name, builtin in BUILTINS.items()]


CALLS: dict[str, Callable[..., object]] = {
    f.__name__: f
    for f in (
        load_setups,
        preview,
        new_game,
        view,
        play,
        undo,
        opponent_request,
        builtin_choose,
        builtin_agents,
        engine_id,
    )
}


def call_json(name: str, args_json: str = "[]") -> str:
    """The JavaScript bridge: call api function ``name`` with the JSON
    array ``args_json`` as its arguments. Returns JSON text, either
    ``{"ok": true, "result": ...}`` or, for a ``PlayError``,
    ``{"ok": false, "error": "<message>", "status": <http-style code>}``.
    Anything else that goes wrong is a bug and raises."""
    try:
        args = json.loads(args_json)
        if name not in CALLS or not isinstance(args, list):
            raise PlayError(HTTPStatus.BAD_REQUEST, f"no api call {name!r} with those arguments")
        return json.dumps({"ok": True, "result": CALLS[name](*args)})
    except PlayError as exc:
        return json.dumps({"ok": False, "error": str(exc), "status": int(exc.code)})
