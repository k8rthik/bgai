"""tools/record_replay.py: the recorded game is the arena's game."""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import torch

from bgai.agents.mcts import MCTSAgent
from bgai.arena.setups import sample_setup
from bgai.arena.sim import run_game
from bgai.training.model import ModelConfig, PolicyValueNet

TOOL = Path(__file__).resolve().parents[1] / "tools" / "record_replay.py"
SIMS = 4


def _tool():
    spec = importlib.util.spec_from_file_location("record_replay", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _agent(net: PolicyValueNet) -> MCTSAgent:
    return MCTSAgent(net=net, simulations=SIMS, top_k=4, max_depth=8, leaf_batch=4)


def test_recorded_game_reproduces_run_game_and_is_viewer_shaped() -> None:
    rr = _tool()
    torch.manual_seed(0)
    net = PolicyValueNet(ModelConfig(hidden=64, embed=32, move_hidden=32, dropout=0.0))
    setup = sample_setup(random.Random(5))

    recording = rr.record_game(setup, _agent(net), random.Random(1))
    steps = recording.steps
    arena = run_game(setup, dict.fromkeys(setup.factions, _agent(net)), random.Random(1))
    payload = json.loads(
        json.dumps(rr.replay_json(setup, recording, table=0, checkpoint="x", sims=SIMS))
    )

    assert arena.error is None
    assert payload["meta"]["final_vp"] == dict(arena.vps)
    assert len(steps) == arena.decisions
    assert steps[-1]["vp_after"] == dict(arena.vps)
    assert len(payload["meta"]["score_tiles"]) == 6
    assert steps[0]["state"]["hexes"] == {}

    searched = [s for s in steps if s["searched"]]
    assert searched and all(len(s["candidates"]) > 1 for s in searched)
    for s in searched:
        visits = [c["visits"] for c in s["candidates"]]
        assert visits[s["chosen"]] == max(visits)
        assert sum(visits) == SIMS
    forced = [s for s in steps if not s["searched"]]
    assert all(len(s["candidates"]) == 1 and s["chosen"] == 0 for s in forced)
    assert {s["kind"] for s in steps} >= {"setup_dwelling", "setup_bonus", "action"}
