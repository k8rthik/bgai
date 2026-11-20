"""tools/value_selfplay.py and tools/merge_shard_sets.py: self-play value
records in the imitation shard format, merged beside the human set."""

from __future__ import annotations

import importlib.util
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import bgai
import bgai.arena.driver as driver
from bgai.agents.mcts import MCTSAgent
from bgai.arena.series import table_setup_rng
from bgai.arena.setups import sample_setup
from bgai.arena.snapshot import vps
from bgai.training.dataset import ImitationDataset, collate
from bgai.training.dataset_build import build
from bgai.training.encode_state import MAX_SEATS
from bgai.training.model import AUX_BLOCKS, ModelConfig, PolicyValueNet
from bgai.training.train import TrainConfig, _losses, train
from bgai.training.vocab import ENCODING_VERSION
from bgai.training.vp_to_come import VpLedger

ROOT = Path(__file__).resolve().parents[1]
GAMES, PER_SHARD, POSITIONS = 3, 2, 12
NET = ModelConfig(
    hidden=64, embed=32, move_hidden=32, dropout=0.0,
    aux_head=True, aux_vp_to_come=True, value_simplex=True,
)


def _tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


vsp = _tool("value_selfplay")
merge_tool = _tool("merge_shard_sets")


def _net() -> PolicyValueNet:
    torch.manual_seed(0)
    return PolicyValueNet(NET)


def _args(ckpt: Path, out: Path, games: int = GAMES, *extra: str) -> list[str]:
    return [
        "--checkpoint", str(ckpt), "--out", str(out), "--games", str(games),
        "--games-per-shard", str(PER_SHARD), "--positions-per-game", str(POSITIONS), *extra,
    ]


def _arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("ckpt") / "tiny.pt"
    torch.save(
        {"model": _net().state_dict(), "encoding_version": ENCODING_VERSION,
         "config": {"model_config": NET.__dict__}},
        path,
    )
    return path


@pytest.fixture(scope="module")
def selfplay(ckpt, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("sets") / "selfplay"
    vsp.main(_args(ckpt, out))
    return out


@pytest.fixture(scope="module")
def human(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("sets") / "human"
    # one game either side of the season split (val_season_min=67)
    build(out, game_ids=["4pLeague_S1_D1L1_G1", "4pLeague_S70_D3L1_G4"])
    return out


@pytest.fixture(scope="module")
def merged(human, selfplay, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("merged") / "set"
    merge_tool.merge(out, [human, selfplay])
    return out


def test_records_load_as_train_only_value_records(selfplay) -> None:
    train_ds = ImitationDataset(selfplay, "train", min_mover_mu=26)
    assert len(train_ds) == GAMES * POSITIONS
    assert len(ImitationDataset(selfplay, "val")) == 0
    items = [train_ds[i] for i in range(len(train_ds))]
    assert all(item["weight"] == 0.0 for item in items)
    for item in items:
        assert 0 <= item["chosen"] < item["candidates"].shape[0]
        assert item["aux"].shape == (AUX_BLOCKS, MAX_SEATS)
        assert torch.isclose(item["value"].sum(), torch.tensor(1.0))
    manifest = json.loads((selfplay / "manifest.json").read_text())
    assert manifest["selfplay"]["games"] == GAMES
    assert [s["records"] for s in manifest["shards"]] == [2 * POSITIONS, POSITIONS]


def _engine_applies(sim, move, faction, offer) -> tuple[list[tuple], object]:
    """Every engine ``apply`` the driver makes for one advance, and its result."""
    seen: list[tuple] = []
    real = driver.apply

    def spy(state, f, cmd, **kw):
        post = real(state, f, cmd, **kw)
        seen.append((state, f, cmd, post))
        return post

    driver.apply = spy
    try:
        nxt = driver.advance(sim, move, current=(faction, offer))
    finally:
        driver.apply = real
    return seen, nxt


def test_vp_to_come_matches_a_ledger_that_sees_every_engine_apply(ckpt) -> None:
    setup = sample_setup(table_setup_rng(0, 0))
    agent = MCTSAgent(ckpt, simulations=0)
    traj = vsp.play_game(setup, vsp.PriorPlayer(agent, 1.0, 30), random.Random(0))
    picks = [i for i, s in enumerate(traj.steps) if len(s.offer) > 1]
    records = vsp.trajectory_records(traj, picks)

    reference, snaps = VpLedger(), {}
    for i, step in enumerate(traj.steps):
        if i in picks:
            snaps[i] = reference.snapshot(step.sim.game)
        applies, nxt = _engine_applies(step.sim, step.move, step.faction, step.offer)
        for pre, f, cmd, post in applies:
            reference.on_apply(pre, f, cmd, post, None)
    reference.snapshot(nxt.game)
    final = vps(traj.final)
    assert vps(nxt.game) == final

    seats = setup.factions
    for i, record in zip(picks, records, strict=True):
        faction = traj.steps[i].faction
        order = seats[seats.index(faction):] + seats[: seats.index(faction)]
        expected = reference.targets(snaps[i], order, final)
        assert np.array_equal(record.vp_to_come[:4], expected)
        assert not record.vp_to_come[4:].any() and record.final_vps[4] == 0
        now = traj.steps[i].sim.game
        assert list(record.vp_to_come[:4, 2]) == [final[f] - now.factions[f].vp for f in order]
        assert list(record.final_vps[:4]) == [final[f] for f in order]
    assert any(r.vp_to_come[:, 0].any() for r in records)  # the round tiles paid out


def test_self_play_records_add_no_policy_gradient(human, selfplay) -> None:
    human_ds = ImitationDataset(human, "train")
    human_items = [human_ds[i] for i in range(24)]
    sp = ImitationDataset(selfplay, "train")
    sp_items = [sp[i] for i in range(len(sp))]
    net = _net()

    def grads(items, term: int) -> list[torch.Tensor]:
        net.zero_grad()
        _losses(net, collate(items), value_weight=0.5, rank_weight=1.0, aux_weight=0.5)[
            term
        ].backward()
        return [
            torch.zeros_like(p) if p.grad is None else p.grad.clone()
            for p in net.parameters()
        ]

    policy, value = 1, 2
    assert all((g == 0).all() for g in grads(sp_items, policy))
    assert any((g != 0).any() for g in grads(sp_items, value))
    mixed = grads(human_items + sp_items, policy)
    alone = grads(human_items, policy)
    assert any((g != 0).any() for g in alone)
    assert all(torch.allclose(m, a, atol=1e-6) for m, a in zip(mixed, alone, strict=True))


def test_merge_keeps_human_validation_and_adds_self_play_to_train(
    human, selfplay, merged
) -> None:
    n_sp = GAMES * POSITIONS
    for mu in (None, 26.0):
        assert len(ImitationDataset(merged, "train", min_mover_mu=mu)) == (
            len(ImitationDataset(human, "train", min_mover_mu=mu)) + n_sp
        )
    val_m, val_h = ImitationDataset(merged, "val"), ImitationDataset(human, "val")
    assert len(val_m) == len(val_h) > 0
    for i in range(len(val_h)):
        a, b = val_m[i], val_h[i]
        assert a.keys() == b.keys()
        assert all(torch.equal(torch.as_tensor(a[k]), torch.as_tensor(b[k])) for k in a)
    link = merged / "selfplay"
    assert link.is_symlink() and not link.readlink().is_absolute()
    human_manifest = json.loads((human / "manifest.json").read_text())
    merged_manifest = json.loads((merged / "manifest.json").read_text())
    assert merged_manifest["val_records"] == human_manifest["val_records"]


def test_merge_refuses_a_set_with_validation_records(human, selfplay, tmp_path) -> None:
    with pytest.raises(SystemExit, match="validation side"):
        merge_tool.merge(tmp_path / "bad", [selfplay, human])


def test_a_repeated_set_is_sampled_that_many_times_more(human, selfplay, tmp_path) -> None:
    out = tmp_path / "repeated"
    merge_tool.main(["--out", str(out), str(human), str(selfplay), "--repeat", "selfplay=3"])
    n_sp = GAMES * POSITIONS
    assert len(ImitationDataset(out, "train")) == len(ImitationDataset(human, "train")) + 3 * n_sp
    assert len(ImitationDataset(out, "val")) == len(ImitationDataset(human, "val"))
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["train_records"] == len(ImitationDataset(human, "train")) + 3 * n_sp


@pytest.mark.parametrize("repeat, message", [
    ({"human": 2}, "not train-only sets"),
    ({"nope": 2}, "not train-only sets"),
    ({"selfplay": 0}, ">= 1"),
])
def test_merge_refuses_a_bad_repeat(human, selfplay, tmp_path, repeat, message) -> None:
    with pytest.raises(SystemExit, match=message):
        merge_tool.merge(tmp_path / "bad", [human, selfplay], repeat)


def test_train_runs_on_the_merged_set(merged, tmp_path) -> None:
    last = train(TrainConfig(
        shards=merged, out=tmp_path / "run", epochs=5, batch_size=16, device="cpu",
        max_steps=3, log_every=1000, aux_weight=0.5, rank_weight=1.0, value_simplex=True,
        min_mover_mu=26.0, arch={"hidden": 64, "embed": 32, "move_hidden": 32},
    ))
    assert last["step"] == 3 and np.isfinite(last["loss"])


def test_resume_skips_finished_shards_and_regenerates_the_rest(ckpt, tmp_path, capsys) -> None:
    out = tmp_path / "sp"
    vsp.main(_args(ckpt, out))
    first = {p.name: p.stat().st_mtime_ns for p in out.glob("shard_00000.*")}
    before = _arrays(out / "shard_00001.npz")
    (out / "shard_00001.json").unlink()  # crashed after the npz, before its sidecar
    capsys.readouterr()

    vsp.main(_args(ckpt, out))
    assert "1 of 2 shards done, 1 to play" in capsys.readouterr().out
    assert {p.name: p.stat().st_mtime_ns for p in out.glob("shard_00000.*")} == first
    after = _arrays(out / "shard_00001.npz")
    assert before.keys() == after.keys()
    assert all(np.array_equal(before[k], after[k]) for k in before)

    vsp.main(_args(ckpt, out, GAMES + 1))  # one more game lands in the last shard
    assert {p.name: p.stat().st_mtime_ns for p in out.glob("shard_00000.*")} == first
    assert json.loads((out / "manifest.json").read_text())["selfplay"]["games"] == GAMES + 1
    with pytest.raises(SystemExit, match="another --out"):
        vsp.main(_args(ckpt, out, GAMES, "--seed", "1"))


def test_worker_pool_writes_the_same_shards_as_one_process(ckpt, selfplay, tmp_path) -> None:
    out = tmp_path / "pool"
    src = str(Path(bgai.__file__).resolve().parents[1])
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "value_selfplay.py"), *_args(ckpt, out),
         "--workers", "2"],
        capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": src},
    )
    assert result.returncode == 0, result.stderr
    pooled = json.loads((out / "manifest.json").read_text())
    serial = json.loads((selfplay / "manifest.json").read_text())
    assert pooled["shards"] == serial["shards"]
    for shard in serial["shards"]:  # worker processes hash differently
        a, b = _arrays(out / shard["file"]), _arrays(selfplay / shard["file"])
        assert a.keys() == b.keys()
        assert all(np.array_equal(a[k], b[k]) for k in a)
