"""bgai.web.api: a page can run a whole game through it, and what it
loads needs nothing outside the standard library."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from web_helpers import FOUR_SEATS, REPO, four_seat_setup, load_tool

from bgai.engine.tm.setup_json import setup_to_json
from bgai.play.table import PlayError
from bgai.web import api

BLOCKED = ("polars", "numpy", "torch", "orjson", "pyarrow")
_BLOCK_HEAVY_IMPORTS = f"""
import sys

class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {BLOCKED!r}:
            raise ImportError(f"blocked import: {{name}}")

sys.meta_path.insert(0, Block())
"""
_PLAY_A_GAME = """
import json
from bgai.web import api

api.load_setups(json.loads(sys.argv[1]))
view = api.new_game(5, 1)
while view["status"] != "over":
    index = 0 if view["status"] == "human" else api.builtin_choose("greedy")
    view = api.play(index, view["version"])
print(json.dumps({"file": api.__file__, "engine": api.engine_id(), "vp": view["final_vp"]}))
"""


@pytest.fixture
def setups() -> list[dict]:
    listed = [setup_to_json(four_seat_setup())]
    assert api.load_setups(listed) == 1
    return listed


def _bot_step(view: dict, agent: str = "greedy") -> dict:
    return api.play(api.builtin_choose(agent), view["version"])


def _to_human(view: dict) -> dict:
    while view["status"] == "bot":
        view = _bot_step(view)
    return view


def test_a_full_game_through_the_api(setups: list[dict]) -> None:
    assert api.preview(3)["seats"] == list(FOUR_SEATS)
    view = api.new_game(3, "nomads")
    assert view["game"]["human"] == "nomads"
    seen: set[str] = set()
    while view["status"] != "over":
        assert view["status"] in ("human", "bot")
        assert (view["status"] == "human") == (view["to_move"] == "nomads")
        assert [c["index"] for c in view["candidates"]] == list(range(len(view["candidates"])))
        assert len(view["candidates"]) > 1, "single-move offers must play themselves"
        seen.add(view["status"])
        view = api.play(0, view["version"]) if view["status"] == "human" else _bot_step(view)

    assert seen == {"human", "bot"}
    assert set(view["final_vp"]) == set(FOUR_SEATS)
    assert view["final_vp"] == view["vp"]
    assert view["candidates"] == [] and view["to_move"] is None
    assert any(e["forced"] for e in view["log"])
    assert "bot_time" not in view
    assert json.loads(json.dumps(view)) == view
    with pytest.raises(PlayError, match="no decision is pending"):
        api.play(0)


def test_watch_mode_has_no_human(setups: list[dict]) -> None:
    view = api.new_game(1, "watch")
    assert view["game"]["human"] is None
    for _ in range(40):
        assert view["status"] == "bot"
        view = _bot_step(view, "random")
    assert not view["can_undo"]


def test_stale_and_out_of_range_moves_are_rejected(setups: list[dict]) -> None:
    view = _to_human(api.new_game(2, 0))
    with pytest.raises(PlayError, match="stale move"):
        api.play(0, view["version"] - 1)
    with pytest.raises(PlayError, match="outside the offer"):
        api.play(len(view["candidates"]), view["version"])
    with pytest.raises(PlayError, match="index must be an integer"):
        api.play("0", view["version"])  # type: ignore[arg-type]
    assert api.view() == view
    with pytest.raises(PlayError, match="seat must be one of"):
        api.new_game(2, "nobody")


def test_undo_returns_to_the_previous_human_decision(setups: list[dict]) -> None:
    def position(view: dict) -> dict:
        return {k: v for k, v in view.items() if k not in ("version", "can_undo")}

    first = _to_human(api.new_game(6, "witches"))
    assert not first["can_undo"]
    second = _to_human(api.play(1, first["version"]))
    assert second["can_undo"] and second["log_total"] > first["log_total"]
    third = _to_human(api.play(0, second["version"]))

    back = api.undo()
    assert position(back) == position(second) and back["version"] > third["version"]
    assert position(api.undo()) == position(first)
    with pytest.raises(PlayError, match="nothing to undo"):
        api.undo()
    assert position(_to_human(api.play(1, api.view()["version"]))) == position(second)


def test_opponent_request_is_answered_by_the_opponent_server_logic(setups: list[dict]) -> None:
    import random

    from bgai.agents import GreedyAgent
    from bgai.play.opponent import RequestMismatch, answer_index

    server = load_tool("opponent_server")
    view = _to_human(api.new_game(8, "engineers"))
    with pytest.raises(PlayError, match="the human's"):
        api.opponent_request()
    while view["status"] != "bot" or view["log_total"] < 40:
        view = api.play(0, _to_human(view)["version"])

    request = json.loads(json.dumps(api.opponent_request()))
    assert request["protocol"] == 1 and request["engine"] == "dev"
    assert request["setup"] == setups[0] and request["human"] == "engineers"
    assert request["faction"] == view["to_move"] and request["kind"] == view["kind"]
    assert len(request["moves"]) == view["log_total"]
    assert [(c["index"], c["move"], c["text"]) for c in request["candidates"]] == [
        (c["index"], c["move"], c["text"]) for c in view["candidates"]
    ]

    index = server.choose(request, GreedyAgent(), random.Random(0))
    assert answer_index(request, {"index": index}) == index
    assert answer_index(request, {"move": request["candidates"][index]["move"]}) == index
    assert api.play(index, view["version"])["log_total"] > view["log_total"]

    with pytest.raises(RequestMismatch, match="different candidates"):
        server.choose(
            {**request, "candidates": request["candidates"][:-1]}, GreedyAgent(), random.Random(0)
        )
    with pytest.raises(RequestMismatch, match="does not replay"):
        server.choose({**request, "moves": request["moves"][1:]}, GreedyAgent(), random.Random(0))
    with pytest.raises(ValueError, match="unsupported protocol"):
        server.choose({**request, "protocol": 2}, GreedyAgent(), random.Random(0))


def test_call_json_bridges_results_and_errors(setups: list[dict]) -> None:
    assert json.loads(api.call_json("load_setups", json.dumps([setups]))) == {
        "ok": True,
        "result": 1,
    }
    dealt = json.loads(api.call_json("new_game", "[null, null]"))
    assert dealt["ok"] and dealt["result"]["game"]["human"] == FOUR_SEATS[0]
    refused = json.loads(api.call_json("play", "[0, -1]"))
    assert refused == {"ok": False, "error": refused["error"], "status": 409}
    assert "stale move" in refused["error"]
    assert json.loads(api.call_json("no_such_call"))["status"] == 400
    assert json.loads(api.call_json("builtin_agents"))["result"] == [
        {"id": "greedy", "label": api.BUILTINS["greedy"].label},
        {"id": "random", "label": api.BUILTINS["random"].label},
    ]


def test_the_api_imports_without_any_heavy_dependency() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _BLOCK_HEAVY_IMPORTS + "import bgai.web.api"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_the_engine_zip_alone_plays_a_full_game(tmp_path, setups: list[dict]) -> None:
    import hashlib

    zipped = load_tool("build_web_bundle").engine_zip(REPO / "src")
    assert zipped == load_tool("build_web_bundle").engine_zip(REPO / "src"), "zip not reproducible"
    archive = tmp_path / "bgai-engine.zip"
    archive.write_bytes(zipped)
    script = f"import sys\nsys.path.insert(0, {str(archive)!r})\n" + _BLOCK_HEAVY_IMPORTS
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script + _PLAY_A_GAME, json.dumps(setups)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    played = json.loads(result.stdout)
    assert played["file"].startswith(str(archive))
    assert played["engine"] == hashlib.sha256(zipped).hexdigest()[:12]
    assert set(played["vp"]) == set(FOUR_SEATS)
