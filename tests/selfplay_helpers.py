"""Shared fixtures for the actor/learner self-play tests.

Everything here is synthetic on purpose: a tiny ``PolicyValueNet`` whose
architecture is recorded in the checkpoint (so workers in spawned
processes rebuild it from the file alone) and hand-built
``SelfPlayRecord`` lists with the real dtypes/shapes, so shard and
learner tests never need to play a game or touch ``data/``.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from bgai.training.checkpoint_io import save_atomic
from bgai.training.encode_move import MOVE_FIELDS
from bgai.training.encode_state import GLOBAL_DIM, HEX_FEAT_DIM, MAX_SEATS, SEAT_MASK
from bgai.training.model import AUX_FINAL_BLOCKS, ModelConfig, PolicyValueNet
from bgai.training.selfplay import SelfPlayRecord
from bgai.training.vocab import ENCODING_VERSION, HEXES

TINY = ModelConfig(hidden=64, embed=32, move_hidden=32, dropout=0.0, aux_head=True)


def tiny_net(seed: int = 0, cfg: ModelConfig = TINY) -> PolicyValueNet:
    torch.manual_seed(seed)
    return PolicyValueNet(cfg)


def checkpoint_payload(net: PolicyValueNet, iteration: int) -> dict:
    return {
        "model": net.state_dict(),
        "encoding_version": ENCODING_VERSION,
        "iteration": iteration,
        "config": {
            "value_simplex": net.cfg.value_simplex,
            "aux_head": net.cfg.aux_head,
            "model_config": asdict(net.cfg),
        },
    }


def write_tiny_checkpoint(path: Path, iteration: int = 0, seed: int = 0) -> PolicyValueNet:
    net = tiny_net(seed)
    save_atomic(checkpoint_payload(net, iteration), path)
    return net


_FOUR_SEATS = np.array([1, 1, 1, 1, 0])


def four_seats(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A hand-built training batch made a 4-player table: the globals' seat
    mask, the value targets' five slots and the seat mask, and the aux
    targets' (blocks, seats) layout."""
    present = torch.from_numpy(_FOUR_SEATS).bool()
    n = len(batch["globals"])
    globals_ = batch["globals"].clone()
    globals_[:, SEAT_MASK : SEAT_MASK + MAX_SEATS] = present.float()
    out = {
        **batch,
        "globals": globals_,
        "value": torch.cat([batch["value"], torch.zeros(n, 1)], dim=1),
        "seat_mask": present.expand(n, -1),
    }
    if "aux_target" in batch:
        blocks = batch["aux_target"].reshape(n, AUX_FINAL_BLOCKS, 4)
        out["aux_target"] = torch.cat([blocks, torch.zeros(n, AUX_FINAL_BLOCKS, 1)], dim=2)
    return out


def synthetic_records(
    n: int, rng: np.random.Generator, *, with_aux: bool = True, max_cand: int = 9
) -> list[SelfPlayRecord]:
    """4-player records with ragged candidate sets (1..max_cand) and binary
    hex planes."""
    out = []
    for _ in range(n):
        k = int(rng.integers(1, max_cand + 1))
        shares = rng.random(4).astype(np.float32)
        shares /= shares.sum()
        hex_planes = rng.integers(0, 2, (len(HEXES), HEX_FEAT_DIM)).astype(np.int8)
        globals_ = rng.integers(-3, 40, (GLOBAL_DIM,)).astype(np.int16)
        globals_[SEAT_MASK : SEAT_MASK + MAX_SEATS] = _FOUR_SEATS
        candidates = rng.integers(0, 8, (k, MOVE_FIELDS)).astype(np.int16)
        visits = rng.integers(0, 50, (k,)).astype(np.float32)
        faction_id, seat = int(rng.integers(0, 14)), int(rng.integers(0, 4))
        aux = rng.random(8).astype(np.float32).reshape(AUX_FINAL_BLOCKS, 4) if with_aux else None
        out.append(
            SelfPlayRecord(
                hex_planes=hex_planes,
                globals=globals_,
                candidates=candidates,
                visits=visits,
                faction_id=faction_id,
                seat=seat,
                final_shares=np.append(shares, np.float32(0)),
                aux_target=None if aux is None else np.pad(aux, ((0, 0), (0, 1))),
            )
        )
    return out


def records_equal(a: SelfPlayRecord, b: SelfPlayRecord) -> bool:
    def same(x, y) -> bool:
        if x is None or y is None:
            return x is None and y is None
        return x.dtype == y.dtype and x.shape == y.shape and bool(np.array_equal(x, y))

    return (
        same(a.hex_planes, b.hex_planes)
        and same(a.globals, b.globals)
        and same(a.candidates, b.candidates)
        and same(a.visits, b.visits)
        and a.faction_id == b.faction_id
        and a.seat == b.seat
        and same(a.final_shares, b.final_shares)
        and same(a.aux_target, b.aux_target)
    )
