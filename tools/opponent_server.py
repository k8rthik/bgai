"""Serve one agent as a remote Terra Mystica opponent.

    uv run python tools/opponent_server.py --agent greedy --port 8770
    uv run python tools/opponent_server.py --port 8770 \\
        --agent rollout:ckpt=data/checkpoints/<run>/best.pt

``--agent`` is an arena spec (``bgai.arena.run.parse_spec``): greedy,
random, imitation, mcts or rollout with their options. Torch is imported
only when the spec names a net-backed agent.

    POST /choose   body: an opponent request (docs/web-play.md, protocol 1)
                   200 {"index": n}       the candidate the agent plays
                   400 {"error": "..."}   malformed request
                   409 {"error": "..."}   the request does not replay to the
                                          position it claims (engine mismatch)
    GET  /health   200 {"protocol": 1, "agent": "<name>"}

The position is rebuilt from the request's setup and move log, never
taken from its snapshot. Requests are served one at a time. Every
response carries permissive CORS headers, since the page calls from
another origin; the server binds 127.0.0.1 unless ``--host`` says otherwise.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer

from bgai.agents.base import Agent
from bgai.arena.run import build_agent
from bgai.play.opponent import PROTOCOL, RequestMismatch, table_from_request

MAX_BODY_BYTES = 1_000_000
CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "POST, GET, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Max-Age": "86400",
}


class Refusal(Exception):
    def __init__(self, code: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.code = code


def choose(request: object, agent: Agent, rng: random.Random) -> int:
    """The candidate index ``agent`` plays in the position ``request``
    describes. Raises ``ValueError`` (malformed) or ``RequestMismatch``."""
    table = table_from_request(request)
    assert table.pending is not None
    faction, offer = table.pending
    chooser = getattr(agent, "choose_sim", None)
    choice = (
        chooser(table.sim, faction, offer, rng)
        if chooser is not None
        else agent.choose(table.sim.game, faction, offer, rng)
    )
    return offer.index(choice)


def answer(body: bytes, agent: Agent, rng: random.Random) -> dict:
    try:
        request = json.loads(body)
    except ValueError as exc:
        raise Refusal(HTTPStatus.BAD_REQUEST, "the body is not valid JSON") from exc
    try:
        return {"index": choose(request, agent, rng)}
    except RequestMismatch as exc:
        raise Refusal(HTTPStatus.CONFLICT, str(exc)) from exc
    except ValueError as exc:
        raise Refusal(HTTPStatus.BAD_REQUEST, str(exc)) from exc


def make_server(agent: Agent, host: str, port: int, seed: int = 0) -> HTTPServer:
    rng = random.Random(seed)

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code: HTTPStatus, payload: dict | None) -> None:
            body = b"" if payload is None else json.dumps(payload).encode()
            self.send_response(code)
            for header, value in CORS_HEADERS.items():
                self.send_header(header, value)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> bytes:
            length = self.headers.get("Content-Length", "")
            if not length.isdigit():
                raise Refusal(HTTPStatus.LENGTH_REQUIRED, "Content-Length is required")
            if int(length) > MAX_BODY_BYTES:
                raise Refusal(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"body over {MAX_BODY_BYTES} bytes"
                )
            return self.rfile.read(int(length))

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._json(HTTPStatus.NO_CONTENT, None)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._json(HTTPStatus.OK, {"protocol": PROTOCOL, "agent": agent.name})
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/choose":
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            try:
                self._json(HTTPStatus.OK, answer(self._body(), agent, rng))
            except Refusal as exc:
                self.close_connection = True
                self._json(exc.code, {"error": str(exc)})
            except Exception as exc:  # the page gets a status, the operator the cause
                print(f"choose failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "the agent failed"})

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    return HTTPServer((host, port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--agent", required=True, help="arena agent spec, e.g. greedy")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--seed", type=int, default=0, help="seeds the agent's randomness")
    args = parser.parse_args()
    try:
        agent = build_agent(args.agent)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    server = make_server(agent, args.host, args.port, args.seed)
    host, port = server.server_address[:2]
    print(f"opponent {agent.name!r} on http://{host}:{port}/choose", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()


if __name__ == "__main__":
    main()
