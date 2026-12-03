"""tools/opponent_server.py over HTTP: what a page on another origin sees."""

from __future__ import annotations

import http.client
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from urllib.parse import urlsplit

import pytest
from web_helpers import four_seat_setup, load_tool

from bgai.agents import GreedyAgent
from bgai.play.opponent import opponent_request
from bgai.play.table import play, play_forced, start


@pytest.fixture
def url() -> Iterator[str]:
    server = load_tool("opponent_server").make_server(GreedyAgent(), "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def request_body() -> dict:
    table = play_forced(start(0, four_seat_setup(), None))
    for _ in range(25):
        table = play_forced(play(table, 0))
    return opponent_request(table, "dev")


def _send(url: str, method: str, body: bytes | None = None) -> tuple[int, dict, dict]:
    request = urllib.request.Request(url, data=body, method=method)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raw, status, headers = response.read(), response.status, dict(response.headers)
    except urllib.error.HTTPError as exc:
        raw, status, headers = exc.read(), exc.code, dict(exc.headers)
    return status, json.loads(raw) if raw else {}, headers


def test_choose_answers_a_legal_index_with_cors(url: str, request_body: dict) -> None:
    status, answer, headers = _send(f"{url}/choose", "POST", json.dumps(request_body).encode())
    assert status == 200
    assert 0 <= answer["index"] < len(request_body["candidates"])
    assert headers["Access-Control-Allow-Origin"] == "*"

    status, _, headers = _send(f"{url}/choose", "OPTIONS")
    assert status == 204
    assert "POST" in headers["Access-Control-Allow-Methods"]
    assert "Content-Type" in headers["Access-Control-Allow-Headers"]
    assert _send(f"{url}/health", "GET")[1] == {"protocol": 1, "agent": "greedy"}


def test_bad_requests_get_a_status_and_a_plain_message(url: str, request_body: dict) -> None:
    def post(payload: object) -> tuple[int, dict, dict]:
        return _send(f"{url}/choose", "POST", json.dumps(payload).encode())

    stale = {**request_body, "moves": request_body["moves"][:-1]}
    status, error, headers = post(stale)
    assert status == 409 and "error" in error
    assert headers["Access-Control-Allow-Origin"] == "*"
    assert post({**request_body, "faction": "nobody"})[0] == 409
    assert post([1, 2, 3])[0] == 400
    assert post({**request_body, "setup": {"id": 3}})[0] == 400
    assert post({**request_body, "candidates": "all"})[0] == 400
    assert _send(f"{url}/choose", "POST", b"{not json")[0] == 400
    assert _send(f"{url}/nope", "POST", b"{}")[0] == 404


def test_an_oversized_body_is_refused_before_it_is_read(url: str) -> None:
    limit = load_tool("opponent_server").MAX_BODY_BYTES
    connection = http.client.HTTPConnection(urlsplit(url).netloc, timeout=30)
    connection.putrequest("POST", "/choose")
    connection.putheader("Content-Length", str(limit + 1))
    connection.endheaders()
    assert connection.getresponse().status == 413
    connection.close()
