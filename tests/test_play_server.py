"""tools/play_server.py: a human playing over HTTP gets the arena's game."""

from __future__ import annotations

import importlib.util
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from bgai.agents.mcts import MCTSAgent
from bgai.arena.setups import sample_setup
from bgai.arena.sim import run_game
from bgai.training.model import ModelConfig, PolicyValueNet

TOOL = Path(__file__).resolve().parents[1] / "tools" / "play_server.py"
SEED = 5
SEAT = 1


def _tool():
    spec = importlib.util.spec_from_file_location("play_server", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _agent(net: PolicyValueNet) -> MCTSAgent:
    return MCTSAgent(net=net, simulations=4, top_k=4, max_depth=8, leaf_batch=4)


class Picker:
    """The human's policy: candidate 0, or a seeded random candidate. The
    same object answers over HTTP (``index``) and inside ``run_game``."""

    name = "human"

    def __init__(self, seed: int | None) -> None:
        self._rng = None if seed is None else random.Random(seed)

    def index(self, n: int) -> int:
        return 0 if self._rng is None else self._rng.randrange(n)

    def choose(self, game, faction, offer, rng):
        return offer[self.index(len(offer))] if len(offer) > 1 else offer[0]


@pytest.fixture
def net() -> PolicyValueNet:
    torch.manual_seed(0)
    return PolicyValueNet(ModelConfig(hidden=64, embed=32, move_hidden=32, dropout=0.0))


@pytest.fixture
def base_url(net: PolicyValueNet) -> Iterator[str]:
    ps = _tool()
    server = ps.make_server(ps.Session(_agent(net).choose_sim), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _call(url: str, body: dict | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def _settled(base_url: str) -> dict:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        status, view = _call(f"{base_url}/api/state")
        assert status == 200
        if view["status"] != "thinking":
            return view
        time.sleep(0.005)
    raise AssertionError("bots never handed the decision back")


@pytest.mark.parametrize("pick_seed", [None, 3], ids=["first", "random"])
def test_human_plays_a_whole_game_over_http(
    base_url: str, net: PolicyValueNet, pick_seed: int | None
) -> None:
    setup = sample_setup(random.Random(SEED))
    human = setup.factions[SEAT]
    status, view = _call(f"{base_url}/api/new", {"seed": SEED, "seat": SEAT})
    assert status == 200 and view["game"]["human"] == human

    kinds: set[str] = set()
    picker = Picker(pick_seed)
    first = True
    while (view := _settled(base_url))["status"] == "human":
        assert view["to_move"] == human
        assert [c["index"] for c in view["candidates"]] == list(range(len(view["candidates"])))
        assert len(view["candidates"]) > 1
        kinds.add(view["kind"])
        if first:
            stale, err = _call(f"{base_url}/api/move", {"index": 0, "version": view["version"] - 1})
            assert stale == 409 and "stale" in err["error"]
            outside = len(view["candidates"])
            bad, err = _call(f"{base_url}/api/move", {"index": outside, "version": view["version"]})
            assert bad == 400 and "outside the offer" in err["error"]
            first = False
        index = picker.index(len(view["candidates"]))
        status, after = _call(f"{base_url}/api/move", {"index": index, "version": view["version"]})
        assert status == 200, after
        assert after["version"] > view["version"]

    assert view["status"] == "over", view.get("error")
    seats = {f: _agent(net) for f in setup.factions} | {human: Picker(pick_seed)}
    arena = run_game(setup, seats, random.Random(SEED))
    assert arena.error is None
    assert view["final_vp"] == dict(arena.vps)
    assert view["log_total"] == arena.decisions
    assert kinds >= {"setup_dwelling", "setup_bonus", "action"}

    late, err = _call(f"{base_url}/api/move", {"index": 0})
    assert late == 409 and "not your decision" in err["error"]


def test_page_and_errors(base_url: str) -> None:
    with urllib.request.urlopen(f"{base_url}/", timeout=10) as response:
        assert response.headers["Content-Type"].startswith("text/html")
        assert b"/api/state" in response.read()
    assert _call(f"{base_url}/api/state")[1]["status"] == "idle"
    status, err = _call(f"{base_url}/api/new", {"seed": SEED, "seat": "Nobody"})
    assert status == 400 and "seat must be one of" in err["error"]
    assert _call(f"{base_url}/api/nope")[0] == 404
