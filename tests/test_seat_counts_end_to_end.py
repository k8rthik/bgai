"""2-, 3- and 5-player tables, which the corpus never has, through search,
self-play records and shards, and both training loops with a fresh v6 net."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from seat_setups import SEATS, random_positions, synthetic_setup
from selfplay_helpers import records_equal

from bgai.agents.mcts import MCTSAgent
from bgai.arena.driver import SimState, decision
from bgai.training.dataset import ImitationDataset, collate
from bgai.training.dataset_build import pack_records
from bgai.training.encode_state import LEGACY_SEATS, MAX_SEATS, present_seats
from bgai.training.model import AUX_BLOCKS, AUX_FINAL_BLOCKS, ModelConfig, PolicyValueNet
from bgai.training.provenance import VAL_SEASON_MIN
from bgai.training.selfplay import SelfPlayConfig, SelfPlayRecord, play_game
from bgai.training.selfplay_finetune import FineTuneConfig, fine_tune
from bgai.training.shards import read_shard, shard_name, write_shard
from bgai.training.train import TrainConfig, train
from bgai.training.vocab import ENCODING_VERSION, SHARD_FORMAT

ROOT = Path(__file__).resolve().parents[1]
COUNTS = sorted(SEATS)
SMALL = {"hidden": 64, "embed": 32, "move_hidden": 32}
NET = ModelConfig(**SMALL, dropout=0.0, value_simplex=True, aux_head=True, aux_vp_to_come=True)


def _tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


vsp = _tool("value_selfplay")


def _net(cfg: ModelConfig = NET) -> PolicyValueNet:
    torch.manual_seed(0)
    return PolicyValueNet(cfg).eval()


def _midgame(count: int) -> SimState:
    positions = random_positions(synthetic_setup(SEATS[count]), seed=count, every=1)
    return next(sim for sim in positions[len(positions) // 2 :] if len(decision(sim)[1]) > 3)


def _table(count: int) -> list[bool]:
    return [slot < count for slot in range(MAX_SEATS)]


@pytest.mark.parametrize("count", COUNTS)
def test_search_backs_up_a_share_vector_over_the_tables_seats(count: int) -> None:
    agent = MCTSAgent(net=_net(), simulations=32, leaf_batch=4, top_k=6, max_depth=12)
    sim = _midgame(count)
    faction, offer = decision(sim)
    _, value = agent._evaluate(sim.game, faction, offer)
    assert value.shape == (MAX_SEATS,)
    assert math.isclose(float(value[:count].sum()), 1.0, abs_tol=1e-5)
    assert not value[count:].any()
    root = agent.search(sim)
    assert root.action_value.shape == (len(offer), count) and root.total_visits == 32
    # every backup is one share vector over the table's seats
    assert math.isclose(float(root.action_value.sum()), root.total_visits, rel_tol=1e-4)
    assert agent.choose_sim(sim, faction, offer, random.Random(0)) in offer


def test_a_four_seat_head_refuses_a_five_seat_table() -> None:
    agent = MCTSAgent(net=_net(replace(NET, seats=LEGACY_SEATS)), simulations=4)
    with pytest.raises(ValueError, match="4-seat"):
        agent.search(_midgame(5))


@pytest.fixture(scope="module")
def selfplay_records() -> dict[int, list[SelfPlayRecord]]:
    cfg = SelfPlayConfig(simulations=4, fast_prior=1.0)
    out = {}
    for count in COUNTS:
        agent = MCTSAgent(net=_net(), simulations=4, leaf_batch=2, top_k=4, max_depth=8)
        out[count] = play_game(agent, synthetic_setup(SEATS[count]), random.Random(count), cfg)
    return out


@pytest.mark.parametrize("count", COUNTS)
def test_self_play_records_hold_the_tables_seats(selfplay_records, count: int) -> None:
    records = selfplay_records[count]
    assert len(records) > 20
    for r in records:
        assert present_seats(r.globals).tolist() == _table(count)
        assert r.final_shares.shape == (MAX_SEATS,) and not r.final_shares[count:].any()
        assert math.isclose(float(r.final_shares.sum()), 1.0, abs_tol=1e-5)
        assert r.aux_target.shape == (AUX_FINAL_BLOCKS, MAX_SEATS)
        assert not r.aux_target[:, count:].any() and r.aux_target[0, :count].all()


def test_self_play_shards_round_trip_and_fine_tune_every_table_size(
    selfplay_records, tmp_path: Path
) -> None:
    records = [r for count in COUNTS for r in selfplay_records[count]]
    path = tmp_path / shard_name(0, 0, 0)
    write_shard(path, records, ckpt_iteration=0, actor_id=0, seed=0, config_hash="t", n_games=3)
    _, back = read_shard(path)
    assert all(records_equal(a, b) for a, b in zip(records, back, strict=True))

    net, frozen = _net().train(), _net()
    before = [p.detach().clone() for p in net.parameters()]
    parts = fine_tune(net, frozen, back, FineTuneConfig(batch_size=16), torch.device("cpu"))
    assert parts and all(math.isfinite(v) for v in parts.values()), parts
    assert any(not torch.equal(a, p) for a, p in zip(before, net.parameters(), strict=True))


@pytest.fixture(scope="module")
def imitation_shards(tmp_path_factory) -> Path:
    """One prior-played game per table size; the 3-player game is validation."""
    out = tmp_path_factory.mktemp("seat_counts")
    agent = MCTSAgent(net=_net())
    shards = []
    for i, count in enumerate(COUNTS):
        player = vsp.PriorPlayer(agent, temperature=1.0, explore=3)
        traj = vsp.play_game(synthetic_setup(SEATS[count]), player, random.Random(count))
        picks = vsp.sample_positions(traj, 24, random.Random(count))
        records = [
            replace(r, period=int(count == 3), weight=1.0)
            for r in vsp.trajectory_records(traj, picks)
        ]
        name = f"shard_{i:04d}.npz"
        np.savez_compressed(out / name, **pack_records(records))
        shards.append({"file": name, "records": len(records), "games": 1})
    manifest = {
        "encoding_version": ENCODING_VERSION, "shard_format": SHARD_FORMAT,
        "val_season_min": VAL_SEASON_MIN, "val_period_min": 1, "shards": shards,
    }
    (out / "manifest.json").write_text(json.dumps(manifest))
    return out


def test_imitation_batches_mix_table_sizes_and_mask_each_row(imitation_shards: Path) -> None:
    train_ds, val_ds = (ImitationDataset(imitation_shards, s) for s in ("train", "val"))
    items = [train_ds[i] for i in range(len(train_ds))] + [val_ds[i] for i in range(len(val_ds))]
    counts = sorted({int(item["seat_mask"].sum()) for item in items})
    assert counts == COUNTS and len(val_ds) > 0
    batch = collate(items)
    present = batch["seat_mask"]
    assert torch.equal(present, torch.from_numpy(present_seats(batch["globals"].numpy())))
    assert (batch["value"][~present] == 0).all()
    assert batch["aux"].shape[1:] == (AUX_BLOCKS, MAX_SEATS)
    torch.testing.assert_close(batch["value"].sum(-1), torch.ones(len(items)))
    with torch.no_grad():
        _, value = _net()(
            batch["hex_planes"], batch["globals"], batch["faction"],
            batch["candidates"], batch["cand_mask"],
        )
    assert (value[~present] == 0).all() and (value[present] > 0).all()
    torch.testing.assert_close(value.sum(-1), torch.ones(len(items)))


def test_imitation_training_runs_on_mixed_table_sizes(
    imitation_shards: Path, tmp_path: Path
) -> None:
    last = train(TrainConfig(
        shards=imitation_shards, out=tmp_path / "run", epochs=50, batch_size=16, device="cpu",
        max_steps=20, val_every_steps=10, log_every=1000, aux_weight=0.5, rank_weight=1.0,
        value_simplex=True, arch=SMALL,
    ))
    assert last["step"] == 20
    assert all(math.isfinite(last[k]) for k in ("loss", "value", "aux", "pairwise")), last
