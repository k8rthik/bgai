"""Build the browser bundle for the Terra Mystica demo page.

    uv run python tools/build_web_bundle.py --out DIR [--setups 300] [--seed 0]

Run it from a checkout that has the corpus (``data/raw/games`` and
``data/datasets``); the setups are drawn from it. Writes into DIR:

    bgai-engine.zip   the import closure of ``bgai.web.api`` and nothing
                      else; put the zip itself on ``sys.path``
    setups.json       N distinct clean 4-player base-map setups
                      (``setup_to_json``), ids "s000".."sNNN"
    manifest.json     {"protocol", "engine", "setups", "builtins", "python"}

The zip is byte-for-byte reproducible from the same sources, and
``engine`` (first 12 hex digits of its sha256) is what
``bgai.web.api.engine_id()`` reports from inside it.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import subprocess
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import bgai
from bgai.arena.setups import clean_game_ids
from bgai.engine.tm.board import base_board
from bgai.engine.tm.setup import GameSetup, load_setup
from bgai.engine.tm.setup_json import setup_to_json
from bgai.play.opponent import PROTOCOL
from bgai.web import api

ENTRY_MODULE = "bgai.web.api"
ZIP_NAME, SETUPS_NAME, MANIFEST_NAME = "bgai-engine.zip", "setups.json", "manifest.json"
ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)
PYTHON_REQUIRES = ">=3.12"
SEATS = 4
_LIST_CLOSURE = (
    f"import sys, {ENTRY_MODULE}\n"
    "for name, module in sorted(sys.modules.items()):\n"
    "    if name == 'bgai' or name.startswith('bgai.'):\n"
    "        print(module.__file__)\n"
)


def closure_files(source_root: Path) -> list[Path]:
    """Every ``bgai`` source file importing the entry module loads, found
    by importing it in a fresh interpreter that sees only ``source_root``."""
    listed = subprocess.run(
        [sys.executable, "-c", _LIST_CLOSURE],
        env={"PYTHONPATH": str(source_root), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    files = sorted(Path(line) for line in listed.stdout.splitlines())
    outside = [f for f in files if not f.is_relative_to(source_root)]
    if outside:
        raise RuntimeError(f"closure reaches outside {source_root}: {outside}")
    return files


def engine_zip(source_root: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path in closure_files(source_root):
            info = zipfile.ZipInfo(path.relative_to(source_root).as_posix(), ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes(), compresslevel=9)
    return buffer.getvalue()


def _playable(setup: GameSetup) -> bool:
    return (
        setup.player_count == SEATS
        and len(setup.factions) == SEATS
        and setup.board is base_board()
        and not setup.starting_vp
    )


def corpus_setups(count: int, seed: int) -> list[dict]:
    """``count`` distinct playable setups in a seeded order, renamed so
    nothing in the bundle points back at the game a setup came from."""
    ids = list(clean_game_ids())
    random.Random(seed).shuffle(ids)
    picked: dict[str, dict] = {}
    for game_id in ids:
        if len(picked) == count:
            break
        setup = replace(load_setup(game_id), dropped_at_row={})
        if not _playable(setup):
            continue
        anonymous = setup_to_json(replace(setup, game_id=""))
        picked.setdefault(json.dumps(anonymous, sort_keys=True), anonymous)
    if len(picked) < count:
        raise SystemExit(f"the corpus has only {len(picked)} distinct playable setups")
    width = max(3, len(str(count - 1)))
    return [{**setup, "id": f"s{i:0{width}d}"} for i, setup in enumerate(picked.values())]


def _dump(payload: object) -> bytes:
    return (json.dumps(payload, separators=(",", ":")) + "\n").encode()


def build(out: Path, count: int, seed: int) -> dict:
    zipped = engine_zip(Path(bgai.__file__).resolve().parents[1])
    manifest = {
        "protocol": PROTOCOL,
        "engine": hashlib.sha256(zipped).hexdigest()[:12],
        "setups": count,
        "builtins": api.builtin_agents(),
        "python": PYTHON_REQUIRES,
    }
    setups = corpus_setups(count, seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / ZIP_NAME).write_bytes(zipped)
    (out / SETUPS_NAME).write_bytes(_dump(setups))
    (out / MANIFEST_NAME).write_bytes(_dump(manifest))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--setups", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    manifest = build(args.out, args.setups, args.seed)
    size = (args.out / ZIP_NAME).stat().st_size
    print(f"{args.out}: engine {manifest['engine']} ({size} bytes), {args.setups} setups")


if __name__ == "__main__":
    main()
