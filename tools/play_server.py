"""Play Terra Mystica against the bot in a browser.

    uv run python tools/play_server.py --port 8765    # then open http://localhost:8765

One process holds the engine, one MCTS agent and one game. The human
takes one seat of a corpus setup (``sample_setup``) and the agent plays
the other three. A background thread advances bot decisions while the
page polls ``GET /api/state``. At the default 1024 simulations a bot
decision takes about 0.5-0.7 s on an M-series laptop (max ~1.5 s), so a
round of three bots can take 10-20 s; ``--sims`` trades strength for speed.

API (JSON, 127.0.0.1 only):
    GET  /api/preview?seed=N       the setup that seed draws
    POST /api/new {seed?, seat?}   seat: faction, seat index, or "watch"
    GET  /api/state                position, whose decision, the human's offer, recent log
    GET  /api/log                  every move played so far
    POST /api/move {index, version?}  play candidate ``index``; a ``version`` other
                                   than the current one is rejected as stale
    POST /api/undo                 back to the human's previous decision
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qs, urlsplit

from bgai.arena.driver import SimState, advance, decision, new_game
from bgai.arena.setups import sample_setup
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

UI = Path(__file__).resolve().parent / "play_ui" / "index.html"
DEFAULT_CHECKPOINT = Path("data/checkpoints/arch/base_v4mu26_cos_240k_s11/best.pt")
DEFAULT_SIMS = 1024
LOG_TAIL = 60

Offer = tuple[ParsedCommand, ...]
Chooser = Callable[[SimState, str, Offer, random.Random], ParsedCommand]
Status = Literal["idle", "human", "thinking", "over", "error"]


class PlayError(Exception):
    def __init__(self, code: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.code = code


# -- one game, immutable -------------------------------------------------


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


def preview(seed: int) -> dict:
    setup = sample_setup(random.Random(seed))
    return {"seed": seed, "game_id": setup.game_id, **setup_json(setup, TOWN_TILES)}


# -- the session: one game, one bot thread -------------------------------


class Session:
    """Owns the current ``Table``. HTTP threads read it and play the
    human's moves under ``_cond``; one worker thread plays every other
    decision. A bot move is applied only if the table it searched is
    still current, so a new game or an undo discards a search in flight."""

    def __init__(self, choose: Chooser, announce: Callable[[dict], None] = lambda _: None) -> None:
        self._choose = choose
        self._announce = announce
        self._cond = threading.Condition()
        self._table: Table | None = None
        self._history: tuple[Table, ...] = ()
        self._error: str | None = None
        self._version = 0
        self._rng = random.Random(0)
        threading.Thread(target=self._bot_loop, name="bots", daemon=True).start()

    def _set(self, table: Table, history: tuple[Table, ...]) -> None:
        self._table, self._history = table, history
        self._version += 1
        self._cond.notify_all()

    def _status(self) -> Status:
        table = self._table
        if table is None:
            return "idle"
        if self._error is not None:
            return "error"
        if table.pending is None:
            return "over"
        return "human" if table.human_to_move else "thinking"

    # -- commands (HTTP threads) --

    def new(self, seed: int | None, seat: object) -> None:
        seed = random.randrange(1_000_000) if seed is None else seed
        setup = sample_setup(random.Random(seed))
        table = start(seed, setup, resolve_seat(setup, seat))
        with self._cond:
            self._error = None
            self._rng = random.Random(seed)
            self._set(table, ())

    def move(self, index: int, version: int | None = None) -> None:
        with self._cond:
            if version is not None and version != self._version:
                raise PlayError(
                    HTTPStatus.CONFLICT,
                    f"stale move: the position is at version {self._version}, "
                    f"the move was for {version}",
                )
            if self._status() != "human":
                raise PlayError(HTTPStatus.CONFLICT, f"not your decision ({self._status()})")
            table = self._table
            assert table is not None and table.pending is not None
            if not 0 <= index < len(table.pending[1]):
                raise PlayError(
                    HTTPStatus.BAD_REQUEST,
                    f"index {index} outside the offer (0..{len(table.pending[1]) - 1})",
                )
            self._set(play(table, index), (*self._history, table))

    def undo(self) -> None:
        with self._cond:
            if not self._history:
                raise PlayError(HTTPStatus.CONFLICT, "nothing to undo")
            self._error = None
            self._set(self._history[-1], self._history[:-1])

    # -- the bot thread --

    def _bot_loop(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._status() == "thinking")
                table, rng = self._table, self._rng
            assert table is not None and table.pending is not None
            faction, offer = table.pending
            try:
                if len(offer) == 1:
                    nxt = play(table, 0)
                else:
                    started = time.perf_counter()
                    choice = self._choose(table.sim, faction, offer, rng)
                    nxt = play(table, offer.index(choice), time.perf_counter() - started)
            except Exception as exc:  # surface agent/engine bugs on the page
                with self._cond:
                    if self._table is table:
                        self._error = f"{faction}: {type(exc).__name__}: {exc}"
                continue
            with self._cond:
                if self._table is not table:
                    continue
                self._set(nxt, self._history)
            if nxt.log[-1]["bot"]:
                self._announce(nxt.log[-1])

    # -- views --

    def log(self) -> list[dict]:
        with self._cond:
            return list(self._table.log) if self._table else []

    def view(self) -> dict:
        with self._cond:
            table, status = self._table, self._status()
            version, error, can_undo = self._version, self._error, bool(self._history)
        if table is None:
            return {"status": status, "version": version}
        game = table.sim.game
        faction, offer = table.pending or (None, ())
        thinks = [e["think_s"] for e in table.log if e["think_s"] is not None]
        return {
            "status": status,
            "version": version,
            "error": error,
            "game": {
                "seed": table.seed,
                "game_id": table.setup.game_id,
                "human": table.human,
                **setup_json(table.setup, TOWN_TILES),
            },
            "board": BOARD,
            "round": game.round,
            "phase": game.phase.value,
            "to_move": faction,
            "kind": decision_kind(table.sim) if faction else None,
            "state": state_json(game, table.bridge_owner),
            "vp": vps(game),
            "candidates": [
                {
                    "index": i,
                    "verb": m.verb,
                    "move": move_string(m),
                    "text": move_text(m),
                    "hexes": move_hexes(m),
                }
                for i, m in enumerate(offer)
            ]
            if status == "human"
            else [],
            "log": list(table.log[-LOG_TAIL:]),
            "log_total": len(table.log),
            "can_undo": can_undo,
            "bot_time": {
                "n": len(thinks),
                "mean_s": round(sum(thinks) / len(thinks), 3) if thinks else None,
                "max_s": max(thinks, default=None),
            },
            "final_vp": vps(game) if status == "over" else None,
        }


BOARD = board_json()


# -- HTTP ------------------------------------------------------------------


def _int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PlayError(HTTPStatus.BAD_REQUEST, f"{name} must be an integer")
    return value


def _seed(value: object) -> int | None:
    if value in (None, ""):
        return None
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value)
    return _int(value, "seed")


def make_server(session: Session, port: int) -> ThreadingHTTPServer:
    def get_preview(query: dict, _: dict) -> dict:
        seed = _seed(query.get("seed", [""])[0])
        return preview(random.randrange(1_000_000) if seed is None else seed)

    def post_new(_: dict, body: dict) -> dict:
        session.new(_seed(body.get("seed")), body.get("seat"))
        return session.view()

    def post_move(_: dict, body: dict) -> dict:
        version = body.get("version")
        session.move(
            _int(body.get("index"), "index"), None if version is None else _int(version, "version")
        )
        return session.view()

    def post_undo(_: dict, __: dict) -> dict:
        session.undo()
        return session.view()

    routes: dict[tuple[str, str], Callable[[dict, dict], object]] = {
        ("GET", "/api/state"): lambda _q, _b: session.view(),
        ("GET", "/api/log"): lambda _q, _b: session.log(),
        ("GET", "/api/preview"): get_preview,
        ("POST", "/api/new"): post_new,
        ("POST", "/api/move"): post_move,
        ("POST", "/api/undo"): post_undo,
    }

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: HTTPStatus, payload: object) -> None:
            self._send(code, json.dumps(payload).encode(), "application/json")

        def _dispatch(self, method: str) -> None:
            url = urlsplit(self.path)
            if method == "GET" and url.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, UI.read_bytes(), "text/html; charset=utf-8")
                return
            route = routes.get((method, url.path))
            if route is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": f"no route {method} {url.path}"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}") if length else {}
                if not isinstance(body, dict):
                    raise PlayError(HTTPStatus.BAD_REQUEST, "body must be a JSON object")
                self._json(HTTPStatus.OK, route(parse_qs(url.query), body))
            except PlayError as exc:
                self._json(exc.code, {"error": str(exc)})
            except json.JSONDecodeError as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": f"bad JSON: {exc}"})
            except Exception as exc:  # an engine bug must reach the page, not drop the socket
                traceback.print_exc()
                self._json(
                    HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"}
                )

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass  # the page polls /api/state; per-request lines are noise

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def announce_bot_move(entry: dict) -> None:
    think = "" if entry["think_s"] is None else f"  ({entry['think_s']:.2f}s)"
    print(f"R{entry['round']} {entry['faction']}: {entry['text']}{think}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--sims", type=int, default=DEFAULT_SIMS)
    parser.add_argument("--threads", type=int, default=1, help="torch intra-op threads")
    args = parser.parse_args()

    import torch

    from bgai.agents.mcts import MCTSAgent

    torch.set_num_threads(args.threads)
    agent = MCTSAgent(
        args.checkpoint, simulations=args.sims, top_k=8, max_depth=48, leaf_batch=16, c_puct=2.5
    )
    server = make_server(Session(agent.choose_sim, announce_bot_move), args.port)
    print(f"bot: {args.checkpoint} at {args.sims} simulations")
    print(f"open http://localhost:{server.server_address[1]}", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()


if __name__ == "__main__":
    main()
