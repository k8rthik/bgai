"""tools/rollout_selfplay.py: RolloutAgent self-play as imitation records of
its moves, merged beside the human set and trained on."""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from bgai.agents import rollout
from bgai.agents.mcts import MCTSAgent
from bgai.agents.rollout import RolloutAgent
from bgai.arena.series import table_setup_rng
from bgai.arena.setups import sample_setup
from bgai.arena.sim import run_game
from bgai.training.dataset import ImitationDataset
from bgai.training.dataset_build import build
from bgai.training.model import ModelConfig, PolicyValueNet
from bgai.training.selfplay_shards import ROLLOUT_SELFPLAY_PERIOD, sha256
from bgai.training.train import TrainConfig, train
from bgai.training.vocab import ENCODING_VERSION

ROOT = Path(__file__).resolve().parents[1]
GAMES, PER_SHARD, WEIGHT, SKIP = 3, 2, 0.5, 0.2
NET = ModelConfig(
    hidden=64, embed=32, move_hidden=32, dropout=0.0,
    aux_head=True, aux_vp_to_come=True, value_simplex=True,
)
real_play_outs = rollout.play_outs


def _tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rsp = _tool("rollout_selfplay")
merge_tool = _tool("merge_shard_sets")


def scripted_play_outs(_agent, starts):
    """Finals drawn from each rollout's own seed and its place in the batch,
    so candidates differ and a rerun repeats: a whole game of real rollouts
    is ~400 decisions and takes minutes even on a tiny net."""
    return [
        {
            f: random.Random(f"{rng.random()}:{k}:{f}").randrange(60, 160)
            for f in sim.game.setup.factions
        }
        for k, (sim, _player, rng) in enumerate(starts)
    ]


def _args(ckpt: Path, out: Path, games: int = GAMES, *extra: str) -> list[str]:
    return [
        "--ckpt", str(ckpt), "--out", str(out), "--games", str(games),
        "--shard-games", str(PER_SHARD), "--cands", "3", "--rollouts", "2",
        "--skip", str(SKIP), "--policy-weight", str(WEIGHT), *extra,
    ]


def _arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


@pytest.fixture(scope="module")
def scripted():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rollout, "play_outs", scripted_play_outs)
        yield


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory) -> Path:
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("ckpt") / "tiny.pt"
    torch.save(
        {"model": PolicyValueNet(NET).state_dict(), "encoding_version": ENCODING_VERSION,
         "config": {"model_config": NET.__dict__}},
        path,
    )
    return path


@pytest.fixture(scope="module")
def synthetic(ckpt, scripted, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("sets") / "rollout"
    rsp.main(_args(ckpt, out))
    return out


@pytest.fixture(scope="module")
def human(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("sets") / "human"
    # one game either side of the season split (val_season_min=67)
    build(out, game_ids=["4pLeague_S1_D1L1_G1", "4pLeague_S70_D3L1_G4"])
    return out


def _rows(arrays: dict[str, np.ndarray]) -> list[tuple[list[int], list[float]]]:
    """Per record, the candidates the rollouts judged and their means."""
    ends = np.cumsum(arrays["ro_counts"])
    return [
        (arrays["ro_cand"][end - n : end].tolist(), arrays["ro_mean"][end - n : end].tolist())
        for n, end in zip(arrays["ro_counts"], ends, strict=True)
    ]


def test_records_load_as_weighted_train_only_rollout_records(synthetic, ckpt) -> None:
    manifest = json.loads((synthetic / "manifest.json").read_text())
    run = manifest["selfplay"]
    train_ds = ImitationDataset(synthetic, "train", min_mover_mu=26)
    assert len(train_ds) == run["records"] == manifest["train_records"] > 100
    assert len(ImitationDataset(synthetic, "val")) == 0
    for i in range(0, len(train_ds), 37):
        item = train_ds[i]
        assert item["weight"] == WEIGHT
        assert 0 <= item["chosen"] < item["candidates"].shape[0]
        assert torch.isclose(item["value"].sum(), torch.tensor(1.0))

    switched = records = 0
    for shard in manifest["shards"]:
        arrays = _arrays(synthetic / shard["file"])
        assert (arrays["period"] == ROLLOUT_SELFPLAY_PERIOD).all()
        for chosen, (cands, means) in zip(arrays["chosen"], _rows(arrays), strict=True):
            # the best mean, the earlier (higher-prior) candidate on a tie
            assert chosen == cands[int(np.nanargmax(means))]
            switched += chosen != cands[0]
            records += 1
    assert run["switch_fraction"] == round(switched / records, 4) > 0
    assert (run["games"], run["errors"], run["rollout_errors"]) == (GAMES, 0, 0)
    assert 0 < run["skip_rate"] < 1
    assert len(run["seat_vp_mean"]) == 4 and run["games_per_hour"] > 0
    assert run["checkpoint_sha256"] == sha256(ckpt)
    assert (run["cands"], run["rollouts"], run["skip"], run["policy_weight"]) == (
        3, 2, SKIP, WEIGHT,
    )


def test_chosen_is_the_move_the_agent_played_where_rollouts_ran(synthetic, ckpt, scripted) -> None:
    """Game 0 again, through the arena with a seat that only watches."""
    agent = RolloutAgent(
        policy=MCTSAgent(ckpt, simulations=0), cands=3, rollouts=2, skip_above=SKIP, seed="0:0"
    )
    judged: list[tuple[int, int]] = []

    class Watched:
        name = "watched"

        def choose_sim(self, sim, faction, offer, rng):
            before = agent.counters["decisions"]
            choice = agent.choose_sim(sim, faction, offer, rng)
            if agent.counters["decisions"] > before:
                judged.append((len(offer), offer.index(choice)))
            return choice

    setup = sample_setup(table_setup_rng(0, 0))
    result = run_game(setup, dict.fromkeys(setup.factions, Watched()), random.Random(0))
    assert result.error is None and agent.counters["skipped"] > 0

    arrays = _arrays(synthetic / "shard_00000.npz")
    n = len(judged)
    assert list(zip(arrays["cand_counts"][:n], arrays["chosen"][:n], strict=True)) == judged
    # the game's last record sees the mover finish on its real final VP
    assert arrays["final_vps"][n - 1][0] in result.vps.values()


def test_every_real_choice_is_kept_on_request(ckpt, scripted, tmp_path) -> None:
    out = tmp_path / "all"
    rsp.main(_args(ckpt, out, 1, "--no-only-rollout-decisions", "--shard-games", "1"))
    every = _arrays(out / "shard_00000.npz")
    run = json.loads((out / "manifest.json").read_text())["selfplay"]
    skipped = int((every["ro_counts"] == 0).sum())
    assert skipped > 0 and len(every["chosen"]) == run["records"]
    assert skipped / len(every["chosen"]) == pytest.approx(run["skip_rate"], abs=1e-4)
    assert len(ImitationDataset(out, "train", min_mover_mu=26)) == run["records"]


def test_a_killed_run_resumes_to_the_same_shards(
    ckpt, scripted, synthetic, tmp_path, capsys
) -> None:
    out = tmp_path / "killed"
    rsp.main(_args(ckpt, out))
    first = {p.name: p.stat().st_mtime_ns for p in out.glob("shard_00000.*")}
    (out / "shard_00001.json").unlink()  # killed after the npz, before its sidecar
    (out / "shard_00001.npz").write_bytes(b"torn")
    capsys.readouterr()

    rsp.main(_args(ckpt, out))
    assert "1 of 2 shards done, 1 to play" in capsys.readouterr().out
    assert {p.name: p.stat().st_mtime_ns for p in out.glob("shard_00000.*")} == first
    for name in ("shard_00000.npz", "shard_00001.npz"):
        again, reference = _arrays(out / name), _arrays(synthetic / name)
        assert again.keys() == reference.keys()
        assert all(np.array_equal(again[k], reference[k], equal_nan=True) for k in again)
    with pytest.raises(SystemExit, match="another --out"):
        rsp.main(_args(ckpt, out, GAMES, "--rollouts", "3"))


def test_training_runs_on_human_plus_rollout_records(human, synthetic, tmp_path) -> None:
    merged = tmp_path / "merged"
    merge_tool.merge(merged, [human, synthetic])
    n_synthetic = json.loads((synthetic / "manifest.json").read_text())["record_count"]
    assert len(ImitationDataset(merged, "train", min_mover_mu=26)) == (
        len(ImitationDataset(human, "train", min_mover_mu=26)) + n_synthetic
    )
    val, human_val = ImitationDataset(merged, "val"), ImitationDataset(human, "val")
    assert len(val) == len(human_val) > 0
    assert all(val._files[s].parent.name == "human" for s, _row in val.index)

    last = train(TrainConfig(
        shards=merged, out=tmp_path / "run", epochs=5, batch_size=16, device="cpu",
        max_steps=2, log_every=1000, aux_weight=0.5, rank_weight=1.0, value_simplex=True,
        min_mover_mu=26.0, arch={"hidden": 64, "embed": 32, "move_hidden": 32},
    ))
    assert last["step"] == 2 and np.isfinite(last["loss"])


def test_bad_agent_options_stop_the_run_before_it_plays(ckpt, tmp_path) -> None:
    with pytest.raises(SystemExit, match="unknown obj"):
        rsp.main(_args(ckpt, tmp_path / "bad", GAMES, "--obj", "wins"))
    assert not (tmp_path / "bad").exists()


def test_a_plan_run_records_each_candidates_own_rollout_count(
    ckpt, scripted, synthetic, tmp_path
) -> None:
    out = tmp_path / "staged"
    base = ["--ckpt", str(ckpt), "--out", str(out), "--games", "1", "--skip", str(SKIP)]
    rsp.main([*base, "--plan", "3x1+2x2"])
    run = json.loads((out / "manifest.json").read_text())["selfplay"]
    assert (run["plan"], run["cands"], run["rollouts"]) == ("3x1+2x2", None, None)
    arrays = _arrays(out / "shard_00000.npz")
    ends = np.cumsum(arrays["ro_counts"])
    counts = {tuple(sorted(arrays["ro_n"][end - n : end])) for n, end in
              zip(arrays["ro_counts"], ends, strict=True)}
    # two-move decisions, when the game has any, roll both moves through both stages
    assert {(1, 3, 3)} <= counts <= {(1, 3, 3), (3, 3)}
    assert run["rollouts_played"] == int(arrays["ro_n"].sum())

    # a flat run's stored config has no plan key, so runs from before plans resume
    assert "plan" not in json.loads((synthetic / "manifest.json").read_text())["selfplay"]
    with pytest.raises(SystemExit, match="--plan replaces"):
        rsp.main([*base, "--plan", "3x1+2x2", "--cands", "3"])
    with pytest.raises(SystemExit, match="plan stage"):
        rsp.main([*base[:2], "--out", str(tmp_path / "bad"), "--games", "1", "--plan", "2x1+3x1"])


def test_real_rollouts_finish_a_game_the_recorder_writes(ckpt) -> None:
    """Scripted finals up to the last decisions, then the real rollouts."""
    cfg = rsp.RunConfig(
        checkpoint_sha256="", seed=0, games_per_shard=1, cands=2, rollouts=1, temp=1.0,
        explore=10, obj="vp", w=1.0, skip=1.0, policy_weight=1.0, only_rollout_decisions=True,
    )
    policy = MCTSAgent(ckpt, simulations=0)
    setup = sample_setup(table_setup_rng(0, 0))
    real: list[int] = []

    def play(cut: int):
        def play_outs(agent, starts):
            if starts[0][0].decisions < cut:
                return scripted_play_outs(agent, starts)
            real.append(len(starts))
            return real_play_outs(agent, starts)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(rollout, "play_outs", play_outs)
            return rsp.play_teacher_game(cfg, policy, 0, setup)

    scripted_game = play(10**9)
    game = play(scripted_game.decisions - 20)
    assert real and game.stats["rollout_errors"] == 0
    assert len(game.records) == game.stats["decisions"] == len(game.extra["ro_counts"])
    last = game.records[-1]
    assert sorted(last.final_vps[:4]) == sorted(game.final_vps.values())
    assert last.weight == 1.0 and last.period == ROLLOUT_SELFPLAY_PERIOD
