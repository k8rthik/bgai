"""Imitation aux head: shards carry rest-of-game VP targets, ``--aux-weight``
trains them, and every older checkpoint still loads and searches."""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
from selfplay_helpers import four_seats

from bgai.agents.mcts import MCTSAgent
from bgai.arena.driver import decision, new_game
from bgai.engine.tm.setup import load_setup
from bgai.training.checkpoint_io import save_atomic
from bgai.training.dataset import ImitationDataset
from bgai.training.dataset_build import build
from bgai.training.encode_move import MOVE_FIELDS, encode_move
from bgai.training.encode_state import GLOBAL_DIM, HEX_FEAT_DIM, MAX_SEATS, encode_state
from bgai.training.model import (
    AUX_BLOCKS,
    AUX_FINAL_BLOCKS,
    ModelConfig,
    PolicyValueNet,
    model_config_from_checkpoint,
)
from bgai.training.selfplay import regularized_loss
from bgai.training.selfplay_finetune import load_trainable_nets
from bgai.training.train import TrainConfig, train
from bgai.training.vocab import ENCODING_VERSION, FACTION_INDEX, SHARD_FORMAT
from bgai.training.vp_to_come import VP_TO_COME_SCALE

SMALL = {"hidden": 64, "embed": 32, "move_hidden": 32}
# spans the season split (val_season_min=67), so both sides are non-empty
GAMES = ["4pLeague_S10_D1L1_G1", "4pLeague_S70_D3L1_G4", "4pLeague_S69_D3L3_G1"]


@pytest.fixture(scope="module")
def shards(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("shards")
    stats = build(out, game_ids=GAMES)
    assert stats.failed_games == ()
    return out


def test_tiny_build_has_the_rest_of_game_arrays(shards: Path) -> None:
    manifest = json.loads((shards / "manifest.json").read_text())
    assert manifest["shard_format"] == SHARD_FORMAT == 5
    shard = np.load(shards / manifest["shards"][0]["file"])
    n = shard["chosen"].shape[0]
    assert shard["vp_to_come"].shape == (n, MAX_SEATS, 3)
    assert shard["vp_to_come"].dtype == np.int16
    assert shard["final_towns"].shape == (n, MAX_SEATS) and shard["final_towns"].dtype == np.int8
    assert not shard["vp_to_come"][:, 4].any() and not shard["final_towns"][:, 4].any()
    assert (shard["vp_to_come"] >= 0).all()

    ds = ImitationDataset(shards, "train")
    item = ds[0]
    shard_index, row = ds.index[0]
    raw = np.load(ds._files[shard_index])
    aux = item["aux"].numpy()
    assert aux.shape == (AUX_BLOCKS, MAX_SEATS)
    np.testing.assert_allclose(aux[0], raw["final_vps"][row] / 150.0, rtol=1e-6)
    np.testing.assert_allclose(aux[1], raw["final_towns"][row] / 3.0, rtol=1e-6)
    # then one block of seats per source: score tile, town, total
    expected = (raw["vp_to_come"][row] / VP_TO_COME_SCALE).T
    np.testing.assert_allclose(aux[2:], expected, rtol=1e-6)


def _metrics(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]


def test_aux_weight_trains_the_rest_of_game_head(shards: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    train(TrainConfig(shards=shards, out=out, epochs=5, batch_size=32, device="cpu",
                      max_steps=20, val_every_steps=1, log_every=1000, seed=0,
                      aux_weight=0.5, arch=SMALL))
    rows = _metrics(out)
    assert rows[-1]["step"] == 20
    auxes = [row["aux"] for row in rows]
    assert auxes[-1] < 0.9 * auxes[0]
    falls = sum(b < a for a, b in zip(auxes, auxes[1:], strict=False))
    assert falls >= 15  # nearly every step
    ckpt = torch.load(out / "last.pt", weights_only=False)
    cfg = model_config_from_checkpoint(ckpt)
    assert cfg.aux_head and cfg.aux_vp_to_come
    assert ckpt["model"]["aux_head.2.weight"].shape[0] == AUX_BLOCKS * MAX_SEATS


def test_aux_weight_zero_builds_the_plain_net(shards: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    train(TrainConfig(shards=shards, out=out, epochs=1, batch_size=32, device="cpu",
                      max_steps=2, log_every=1000, arch=SMALL))
    ckpt = torch.load(out / "last.pt", weights_only=False)
    assert not any(k.startswith("aux_head") for k in ckpt["model"])
    assert model_config_from_checkpoint(ckpt) == ModelConfig(**SMALL)
    assert all("aux" not in row for row in _metrics(out))


def _saved(path: Path, cfg: ModelConfig, drop: tuple[str, ...] = ()) -> PolicyValueNet:
    """Checkpoint a fresh net; ``drop`` removes ModelConfig fields from the
    stored dict, as a checkpoint written before they existed would lack them."""
    torch.manual_seed(0)
    net = PolicyValueNet(cfg)
    stored = {k: v for k, v in asdict(cfg).items() if k not in drop}
    save_atomic({"model": net.state_dict(), "encoding_version": ENCODING_VERSION,
                 "iteration": 3, "config": {"value_simplex": cfg.value_simplex,
                                            "aux_head": cfg.aux_head,
                                            "model_config": stored}}, path)
    return net


@pytest.mark.parametrize("cfg,vp_weight", [
    (ModelConfig(**SMALL, dropout=0.0), 0.0),  # imitation net, no aux head
    (ModelConfig(**SMALL, dropout=0.0, value_simplex=True, aux_head=True), 0.3),  # self-play
    (ModelConfig(**SMALL, dropout=0.0, value_simplex=True, aux_head=True,
                 aux_vp_to_come=True), 0.3),  # this branch's imitation net
])
def test_every_checkpoint_kind_loads_strictly_and_searches(tmp_path, cfg, vp_weight) -> None:
    path = tmp_path / "net.pt"
    _saved(path, cfg, drop=() if cfg.aux_vp_to_come else ("aux_vp_to_come",))
    agent = MCTSAgent(checkpoint_path=path, simulations=8, vp_weight=vp_weight)
    assert agent.net.cfg == cfg
    sim = new_game(load_setup("4pLeague_S10_D1L1_G1"))
    faction, offer = decision(sim)
    assert agent.choose_sim(sim, faction, offer, random.Random(0)) in offer


def test_vp_weight_reads_the_final_vp_block_of_the_wide_head(tmp_path) -> None:
    cfg = ModelConfig(**SMALL, dropout=0.0, value_simplex=True, aux_head=True,
                      aux_vp_to_come=True)
    net = _saved(tmp_path / "net.pt", cfg)
    plain, weighted = MCTSAgent(net=net), MCTSAgent(net=net, vp_weight=0.5)
    sim = new_game(load_setup("4pLeague_S10_D1L1_G1"))
    faction, offer = decision(sim)
    _, v0 = plain._evaluate(sim.game, faction, offer)
    _, v1 = weighted._evaluate(sim.game, faction, offer)
    enc = encode_state(sim.game, faction)
    cand = np.stack([encode_move(m, sim.game, faction) for m in offer])
    with torch.no_grad():
        _, _, aux = net.forward_with_aux(
            torch.from_numpy(enc.hex_planes.astype(np.float32))[None],
            torch.from_numpy(enc.globals.astype(np.float32))[None],
            torch.tensor([FACTION_INDEX[faction]]),
            torch.from_numpy(cand.astype(np.int64))[None],
            torch.ones((1, len(offer)), dtype=torch.bool),
        )
    assert aux.shape == (1, AUX_BLOCKS * MAX_SEATS)
    np.testing.assert_allclose(v1, v0 + 0.5 * aux[0, :MAX_SEATS].numpy(), atol=1e-5)


def test_self_play_finetunes_a_wide_imitation_base_on_its_final_block(tmp_path) -> None:
    cfg = ModelConfig(**SMALL, dropout=0.0, value_simplex=True, aux_head=True,
                      aux_vp_to_come=True)
    path = tmp_path / "base.pt"
    _saved(path, cfg)
    nets = load_trainable_nets(path, None, torch.device("cpu"))
    assert nets.model_cfg == cfg  # strict load, wide head kept
    batch = four_seats({"hex_planes": torch.randn(3, 113, HEX_FEAT_DIM),
                        "globals": torch.randn(3, GLOBAL_DIM),
                        "faction": torch.randint(0, 14, (3,)),
                        "candidates": torch.randint(0, 7, (3, 4, MOVE_FIELDS)),
                        "cand_mask": torch.ones((3, 4), dtype=torch.bool),
                        "value": torch.full((3, 4), 0.25), "visits": torch.rand(3, 4) + 0.1,
                        "aux_target": torch.rand(3, AUX_FINAL_BLOCKS * 4)})
    nets.net.train()
    loss, parts = regularized_loss(nets.net, nets.frozen, batch, lambda_kl=1.0)
    loss.backward()
    grad = nets.net.aux_head[2].weight.grad
    assert parts["aux"] > 0
    final = AUX_FINAL_BLOCKS * MAX_SEATS
    assert grad[:final].abs().sum() > 0
    assert grad[final:].abs().sum() == 0


def test_aux_vp_to_come_needs_the_aux_head() -> None:
    with pytest.raises(ValueError, match="aux_head"):
        PolicyValueNet(ModelConfig(**SMALL, aux_vp_to_come=True))
