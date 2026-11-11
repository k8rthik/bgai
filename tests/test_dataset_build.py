"""Shard builder (plan 2026-08-04-imitation-phase5, Task 5)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from map_terrains import FIRE_ICE_1_ID, TERRAINS

import bgai.training.extract as extract
from bgai.arena.setups import clean_game_ids
from bgai.engine.tm.board import board_from_terrain
from bgai.training.dataset_build import build
from bgai.training.encode_state import HEX_FEAT_DIM, MAX_SEATS
from bgai.training.vocab import ENCODING_VERSION


def test_build_mini_dataset(tmp_path: Path) -> None:
    stats = build(tmp_path, limit=6)
    assert stats.record_count > 300
    assert stats.unmatched == 0
    assert stats.failed_games == ()

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["encoding_version"] == ENCODING_VERSION
    assert manifest["record_count"] == stats.record_count
    assert sum(s["records"] for s in manifest["shards"]) == stats.record_count

    shard = np.load(tmp_path / manifest["shards"][0]["file"])
    n = shard["chosen"].shape[0]
    assert shard["hex_planes"].shape == (n, 113, HEX_FEAT_DIM)
    assert shard["cand_counts"].sum() == shard["cand_flat"].shape[0]
    assert (shard["chosen"] < shard["cand_counts"]).all()
    assert (shard["cand_counts"] >= 2).all()
    assert shard["final_vps"].shape == (n, MAX_SEATS) and not shard["final_vps"][:, 4].any()
    assert manifest["unsupported_board_games"] == []


def test_a_game_on_a_map_the_encoder_cannot_hold_is_skipped_and_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = list(clean_game_ids()[:3])
    real = extract.load_setup
    fire_ice_1 = board_from_terrain(tuple(TERRAINS[FIRE_ICE_1_ID]))

    def load_setup(game_id: str, *args, **kwargs):
        setup = real(game_id, *args, **kwargs)
        return replace(setup, board=fire_ice_1) if game_id == ids[1] else setup

    monkeypatch.setattr(extract, "load_setup", load_setup)
    stats = build(tmp_path, game_ids=ids)
    assert stats.unsupported_board_games == (ids[1],)
    assert stats.failed_games == () and stats.record_count > 0
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["unsupported_board_games"] == [ids[1]]


def test_weight_power_sharpens_strength_weighting(tmp_path) -> None:
    """The baked-in weights span only 0.6-1.0 (1.67x), so training treats
    an elite table almost like a weak one. weight_power re-shapes them at
    load time, without rebuilding a 2.5 GB shard set."""
    import numpy as np

    from bgai.training.dataset import ImitationDataset

    build(tmp_path, limit=4)
    flat = ImitationDataset(tmp_path, "train", weight_power=1.0)
    sharp = ImitationDataset(tmp_path, "train", weight_power=8.0)
    fw = np.array([flat[i]["weight"] for i in range(min(200, len(flat)))])
    sw = np.array([sharp[i]["weight"] for i in range(min(200, len(sharp)))])
    assert np.allclose(sw, fw**8)
    if fw.max() > fw.min():
        assert (sw.max() / max(sw.min(), 1e-9)) > (fw.max() / max(fw.min(), 1e-9))


def test_mover_mu_is_stored_and_min_mover_mu_keeps_only_stronger_movers(tmp_path) -> None:
    import pytest

    from bgai.training.dataset import ImitationDataset
    from bgai.training.vocab import SHARD_FORMAT

    build(tmp_path, limit=4)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["shard_format"] == SHARD_FORMAT
    mus = np.concatenate(
        [np.load(tmp_path / s["file"])["mover_mu"] for s in manifest["shards"]]
    )
    assert mus.dtype == np.float32 and np.isfinite(mus).any()
    assert ((mus > 0) | np.isnan(mus)).all()

    everyone = ImitationDataset(tmp_path, "train")
    cut = float(np.nanmedian(mus))
    strong = ImitationDataset(tmp_path, "train", min_mover_mu=cut)
    assert 0 < len(strong) < len(everyone)
    shards = [np.load(tmp_path / s["file"])["mover_mu"] for s in manifest["shards"]]
    assert all(shards[s][r] >= cut for s, r in strong.index)
    assert set(strong.index) <= set(everyone.index)

    manifest["shard_format"] = SHARD_FORMAT - 1
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="format"):
        ImitationDataset(tmp_path, "train")


def test_parts_merge_into_the_full_build(tmp_path: Path, monkeypatch) -> None:
    import bgai.training.dataset_build as db

    monkeypatch.setattr(db, "GAMES_PER_SHARD", 2)
    full, parted = tmp_path / "full", tmp_path / "parted"
    db.build(full, limit=5)
    for i in range(2):
        db.build(parted, limit=5, part=(i, 2))
    db.merge_parts(parted)

    want = json.loads((full / "manifest.json").read_text())
    got = json.loads((parted / "manifest.json").read_text())
    assert got == want
    assert not list(parted.glob("manifest.part*.json"))
    for shard in want["shards"]:
        a, b = np.load(full / shard["file"]), np.load(parted / shard["file"])
        assert all(np.array_equal(a[k], b[k], equal_nan=k == "mover_mu") for k in a.files)


def test_mover_mu_center_weights_stronger_movers_more(tmp_path) -> None:
    import math

    from bgai.training.dataset import ImitationDataset

    build(tmp_path, limit=4)
    plain = ImitationDataset(tmp_path, "train")
    soft = ImitationDataset(tmp_path, "train", mover_mu_center=28.0, mover_mu_scale=1.5)
    assert soft.index == plain.index  # soft weighting drops nothing
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    mus = [np.load(tmp_path / s["file"])["mover_mu"] for s in manifest["shards"]]
    for i in range(0, len(plain), max(1, len(plain) // 25)):
        s, r = plain.index[i]
        expected = plain[i]["weight"] / (1 + math.exp(-(float(mus[s][r]) - 28.0) / 1.5))
        assert abs(soft[i]["weight"] - expected) < 1e-6


def test_train_fraction_keeps_whole_shards_and_leaves_val_alone(tmp_path, monkeypatch) -> None:
    import bgai.training.dataset_build as db
    from bgai.training.dataset import ImitationDataset

    monkeypatch.setattr(db, "GAMES_PER_SHARD", 1)
    db.build(tmp_path, limit=4)
    full = ImitationDataset(tmp_path, "train")
    half = ImitationDataset(tmp_path, "train", train_fraction=0.5)
    shards_full = {s for s, _ in full.index}
    shards_half = {s for s, _ in half.index}
    assert shards_half < shards_full and len(shards_half) == 2
    assert [x for x in full.index if x[0] in shards_half] == half.index
    assert ImitationDataset(tmp_path, "val", train_fraction=0.5).index == ImitationDataset(
        tmp_path, "val"
    ).index
