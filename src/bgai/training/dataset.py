"""Torch dataset + collate over imitation shards (plan Task 6).

Shards are loaded lazily per worker and cached; candidate sets are ragged
so ``collate`` pads to the batch maximum and returns a bool mask the
model uses to blank out padding before the softmax.
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from bgai.training.encode_move import MOVE_FIELDS
from bgai.training.encode_state import present_seats
from bgai.training.model import final_economy_target
from bgai.training.provenance import NO_SEASON
from bgai.training.vocab import ENCODING_VERSION, SHARD_FORMAT
from bgai.training.vp_to_come import VP_TO_COME_SCALE

Split = Literal["train", "val"]


def val_mask(
    seasons: np.ndarray, periods: np.ndarray, val_season_min: int, val_period_min: int
) -> np.ndarray:
    """Which records fall on the validation side of a manifest's boundary.
    League games split on season exactly as they always did; population
    games split on the date that boundary implies."""
    is_league = seasons != NO_SEASON
    return np.where(is_league, seasons >= val_season_min, periods >= val_period_min)

DEFAULT_CACHED_SHARDS = 6
"""Resident shard budget. At ~193 MB decompressed this is ~1.2 GB, which
pairs with ``ShardBlockSampler(shards_per_block=4)`` -- the block plus
headroom for the loader reading ahead into the next one."""


class ImitationDataset(Dataset):
    """Decision records from a shard directory, filtered to one split.

    The split is a time boundary, so validation contains only games played
    after every training game -- no future leakage (master plan Phase 5).
    League games use the season boundary they always used
    (``manifest['val_season_min']``) so their split is bit-identical to the
    pre-population runs; population games, which carry no season, use the
    wall-clock month that boundary falls on (``manifest['val_period_min']``).
    """

    def __init__(
        self,
        shard_dir: Path,
        split: Split,
        max_cached_shards: int = DEFAULT_CACHED_SHARDS,
        weight_power: float = 1.0,
        min_mover_mu: float | None = None,
        mover_mu_center: float | None = None,
        mover_mu_scale: float = 1.0,
        train_fraction: float = 1.0,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        if max_cached_shards < 1:
            raise ValueError(f"max_cached_shards must be >= 1, got {max_cached_shards}")
        self.max_cached_shards = max_cached_shards
        if weight_power <= 0:
            raise ValueError(f"weight_power must be > 0, got {weight_power}")
        self.weight_power = weight_power
        if mover_mu_scale <= 0:
            raise ValueError(f"mover_mu_scale must be > 0, got {mover_mu_scale}")
        self.mover_mu_center = mover_mu_center
        self.mover_mu_scale = mover_mu_scale
        manifest = json.loads((self.shard_dir / "manifest.json").read_text())
        if manifest["encoding_version"] != ENCODING_VERSION:
            raise ValueError(
                f"shards were built with encoding v{manifest['encoding_version']}, "
                f"code is v{ENCODING_VERSION} -- rebuild the dataset"
            )
        if manifest.get("shard_format") != SHARD_FORMAT:
            raise ValueError(
                f"shards are format v{manifest.get('shard_format', 1)}, code is "
                f"v{SHARD_FORMAT} -- they lack per-record fields the loader reads "
                f"(period/weight from v2, mover_mu from v3, vp_to_come/final_towns "
                f"from v4, seat slots from v5); rebuild the dataset"
            )
        self.val_season_min = int(manifest["val_season_min"])
        self.val_period_min = int(manifest["val_period_min"])
        self._files = [self.shard_dir / s["file"] for s in manifest["shards"]]
        # bounded LRU: shards decompress to ~193 MB, so the whole set is
        # ~62 GB -- caching them all exhausts RAM partway through an epoch
        self._cache: OrderedDict[int, dict[str, np.ndarray]] = OrderedDict()

        # (shard_index, row_index) for every record on this side of the split
        if not 0 < train_fraction <= 1:
            raise ValueError(f"train_fraction must be in (0, 1], got {train_fraction}")
        # data-scaling runs drop whole shards (200 games each), never single
        # records: a game's decisions are correlated, so record-level
        # subsampling would keep almost every game and overstate the cut
        used = range(len(self._files))
        if split == "train" and train_fraction < 1:
            order = np.random.default_rng(0).permutation(len(self._files))
            used = sorted(order[: max(1, round(train_fraction * len(self._files)))].tolist())
        self.index: list[tuple[int, int]] = []
        for shard_index in used:
            path = self._files[shard_index]
            with np.load(path) as data:
                seasons, periods = data["season"], data["period"]
                mover_mu = data["mover_mu"] if min_mover_mu is not None else None
            is_val = val_mask(seasons, periods, self.val_season_min, self.val_period_min)
            mask = is_val if split == "val" else ~is_val
            if mover_mu is not None:
                # NaN (an unrated mover) compares False, so it is dropped
                mask = mask & (mover_mu >= min_mover_mu)
            keep = np.flatnonzero(mask)
            self.index.extend((shard_index, int(row)) for row in keep)

    def __len__(self) -> int:
        return len(self.index)

    def _shard(self, shard_index: int) -> dict[str, np.ndarray]:
        cached = self._cache.get(shard_index)
        if cached is not None:
            self._cache.move_to_end(shard_index)
            return cached
        with np.load(self._files[shard_index]) as data:
            cached = {k: data[k] for k in data.files}
        # offsets for the flat candidate array
        cached["cand_offsets"] = np.concatenate(
            [[0], np.cumsum(cached["cand_counts"])]
        ).astype(np.int64)
        self._cache[shard_index] = cached
        while len(self._cache) > self.max_cached_shards:
            self._cache.popitem(last=False)
        return cached

    def __getitem__(self, i: int) -> dict[str, Any]:
        shard_index, row = self.index[i]
        shard = self._shard(shard_index)
        start = int(shard["cand_offsets"][row])
        end = int(shard["cand_offsets"][row + 1])
        final = shard["final_vps"][row].astype(np.float32)
        # value target: each seat's share of the table's final VP, so the
        # head is scale-free and sums to 1 across the mover-relative seats
        share = final / max(float(final.sum()), 1.0)
        to_come = shard["vp_to_come"][row].astype(np.float32) / VP_TO_COME_SCALE
        aux = np.concatenate([
            final_economy_target(final, shard["final_towns"][row].astype(np.float32)),
            to_come.T,  # one block per source, like the head's layout
        ])
        globals_ = shard["globals"][row]
        return {
            "hex_planes": torch.from_numpy(shard["hex_planes"][row].astype(np.float32)),
            "globals": torch.from_numpy(globals_.astype(np.float32)),
            "candidates": torch.from_numpy(shard["cand_flat"][start:end].astype(np.int64)),
            "chosen": int(shard["chosen"][row]),
            "value": torch.from_numpy(share),
            "seat_mask": torch.from_numpy(present_seats(globals_)),
            "aux": torch.from_numpy(aux),
            "weight": float(shard["weight"][row]) ** self.weight_power * self._skill(shard, row),
            "faction": int(shard["mover_faction"][row]),
        }


    def _skill(self, shard: dict[str, np.ndarray], row: int) -> float:
        """Soft mover-skill weight ``sigmoid((mu - center) / scale)``; 1.0
        when no center is set, 0.0 for an unrated mover."""
        if self.mover_mu_center is None:
            return 1.0
        mu = float(shard["mover_mu"][row])
        if np.isnan(mu):
            return 0.0
        return 1.0 / (1.0 + math.exp(-(mu - self.mover_mu_center) / self.mover_mu_scale))


def collate(batch: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
    max_cands = max(item["candidates"].shape[0] for item in batch)
    n = len(batch)
    cand = torch.zeros((n, max_cands, MOVE_FIELDS), dtype=torch.long)
    mask = torch.zeros((n, max_cands), dtype=torch.bool)
    for i, item in enumerate(batch):
        k = item["candidates"].shape[0]
        cand[i, :k] = item["candidates"]
        mask[i, :k] = True
    return {
        "hex_planes": torch.stack([b["hex_planes"] for b in batch]),
        "globals": torch.stack([b["globals"] for b in batch]),
        "candidates": cand,
        "cand_mask": mask,
        "chosen": torch.tensor([b["chosen"] for b in batch], dtype=torch.long),
        "value": torch.stack([b["value"] for b in batch]),
        "seat_mask": torch.stack([b["seat_mask"] for b in batch]),
        "aux": torch.stack([b["aux"] for b in batch]),
        "weight": torch.tensor([b["weight"] for b in batch], dtype=torch.float32),
        "faction": torch.tensor([b["faction"] for b in batch], dtype=torch.long),
    }
