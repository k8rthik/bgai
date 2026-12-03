"""Shared pieces for the play-table, web-api and bundle tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from seat_setups import synthetic_setup

from bgai.engine.tm.setup import GameSetup

REPO = Path(__file__).resolve().parents[1]
FOUR_SEATS = ("witches", "nomads", "chaosmagicians", "engineers")
HAS_CORPUS = Path("data/raw/games").is_dir() and Path("data/datasets/moves.parquet").is_file()
NEEDS_CORPUS = "needs the crawled corpus under data/ (run from a checkout that has it)"


def four_seat_setup() -> GameSetup:
    return synthetic_setup(FOUR_SEATS)


def load_tool(name: str) -> ModuleType:
    """Import ``tools/<name>.py`` as a module."""
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
