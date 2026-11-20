"""Merge imitation shard sets under one manifest, without copying a shard.

    .venv/bin/python tools/merge_shard_sets.py --out data/datasets/imitation_v7_vsp \\
        data/datasets/imitation_v7 data/datasets/value_selfplay_v7

The first set is the base: the merged manifest keeps its train/val
boundary, so the merged validation split is exactly the base's. Every
later set must be train-only under that boundary (``value_selfplay`` and
``rollout_selfplay`` records are); a set with any record on the validation
side is refused,
because those records would silently join validation. ``--out`` gets one
relative symlink per set and a manifest whose shard paths go through
them, so ``train.py --shards OUT`` reads every set in place. Rerunning
the same command rewrites the links and the manifest.

``--repeat rollout_selfplay_v8=64`` lists that set's shards 64 times, so a
small teacher set is sampled at a useful rate next to the human corpus.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from bgai.training.dataset import val_mask


def _manifest(shard_dir: Path) -> dict:
    return json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))


def _check_train_only(shard_dir: Path, manifest: dict, base: dict) -> None:
    for shard in manifest["shards"]:
        with np.load(shard_dir / shard["file"]) as data:
            seasons, periods = data["season"], data["period"]
        n_val = int(
            val_mask(seasons, periods, base["val_season_min"], base["val_period_min"]).sum()
        )
        if n_val:
            raise SystemExit(
                f"{shard_dir / shard['file']}: {n_val} records fall on the base set's "
                f"validation side; only train-only sets can be merged into it"
            )


def merge(out: Path, sets: Sequence[Path], repeat: Mapping[str, int] | None = None) -> dict:
    """Write ``out/manifest.json`` over ``sets`` (base first) and return it.

    ``repeat`` maps a train-only set's directory name to how many times its
    shards are listed: ``ImitationDataset`` indexes shards by manifest
    position, so a set listed K times is sampled K times as often."""
    if len(sets) < 2:
        raise SystemExit("need a base set and at least one set to merge into it")
    manifests = [_manifest(s) for s in sets]
    base = manifests[0]
    for shard_dir, manifest in zip(sets, manifests, strict=True):
        for key in ("encoding_version", "shard_format"):
            if manifest.get(key) != base.get(key):
                raise SystemExit(f"{shard_dir}: {key} {manifest.get(key)} != base {base.get(key)}")
    names = [s.resolve().name for s in sets]
    if len(set(names)) != len(names):
        raise SystemExit(f"set directories need distinct names, got {names}")
    repeat = dict(repeat or {})
    unknown = sorted(set(repeat) - set(names[1:]))
    if unknown:
        raise SystemExit(f"--repeat names {unknown} are not train-only sets of {names[1:]}")
    if any(k < 1 for k in repeat.values()):
        raise SystemExit(f"--repeat counts must be >= 1, got {repeat}")
    counts = [1] + [repeat.get(name, 1) for name in names[1:]]
    for shard_dir, manifest in zip(sets[1:], manifests[1:], strict=True):
        _check_train_only(shard_dir, manifest, base)

    out.mkdir(parents=True, exist_ok=True)
    for shard_dir, name in zip(sets, names, strict=True):
        link = out / name
        if link.is_symlink():
            link.unlink()
        elif link.exists():
            raise SystemExit(f"{link} exists and is not a symlink")
        target = os.path.relpath(shard_dir.resolve(), out.resolve())
        link.symlink_to(target, target_is_directory=True)

    extra = sum(m["record_count"] * k for m, k in zip(manifests[1:], counts[1:], strict=True))
    merged = {
        **base,
        "shards": [
            {**shard, "file": f"{name}/{shard['file']}"}
            for name, manifest, k in zip(names, manifests, counts, strict=True)
            for _ in range(k)
            for shard in manifest["shards"]
        ],
        "record_count": base["record_count"] + extra,
        "train_records": base["train_records"] + extra,
        "val_records": base["val_records"],
        "sources": [
            {"name": name, "path": str(shard_dir), "shards": len(m["shards"]),
             "records": m["record_count"], "repeat": k}
            for name, shard_dir, m, k in zip(names, sets, manifests, counts, strict=True)
        ],
    }
    tmp = out / "manifest.tmp"
    tmp.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    tmp.replace(out / "manifest.json")
    return merged


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("sets", type=Path, nargs="+", help="base set first, then train-only sets")
    parser.add_argument("--repeat", action="append", default=[], metavar="NAME=K",
                        help="list train-only set NAME (its directory name) K times, "
                             "so it is sampled K times as often; repeatable")
    args = parser.parse_args(argv)
    repeat: dict[str, int] = {}
    for item in args.repeat:
        name, sep, count = item.rpartition("=")
        if not sep or not name or not count.isdigit():
            raise SystemExit(f"--repeat takes NAME=K, got {item!r}")
        repeat[name] = int(count)
    merged = merge(args.out, args.sets, repeat)
    for source in merged["sources"]:
        print(f"{source['name']}: {source['shards']} shards, {source['records']} records"
              f" x{source['repeat']}")
    print(
        f"{args.out}: {len(merged['shards'])} shards, {merged['train_records']} train / "
        f"{merged['val_records']} val records"
    )


if __name__ == "__main__":
    main()
