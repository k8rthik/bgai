"""Synthetic setups at 2, 3 and 5 seats (the corpus is all 4-player)."""

from __future__ import annotations

import random

from bgai.arena.driver import SimState, advance, decision, new_game
from bgai.engine.tm.setup import GameOptions, GameSetup
from bgai.engine.tm.tiles import SCORE_TILES

SEATS: dict[int, tuple[str, ...]] = {
    2: ("chaosmagicians", "nomads"),
    3: ("witches", "nomads", "chaosmagicians"),
    5: ("engineers", "nomads", "mermaids", "chaosmagicians", "darklings"),
}


def synthetic_setup(factions: tuple[str, ...]) -> GameSetup:
    count = len(factions)
    return GameSetup(
        game_id=f"synthetic_{count}p",
        options=GameOptions(),
        factions=factions,
        score_tiles=tuple(SCORE_TILES[f"SCORE{i}"] for i in (2, 3, 4, 5, 6, 7)),
        bonus_tiles=tuple(f"BON{i}" for i in range(1, count + 4)),
        player_count=count,
    )


def random_positions(setup: GameSetup, seed: int, every: int = 7) -> list[SimState]:
    """Every ``every``-th decision of one seeded random game on ``setup``."""
    rng = random.Random(seed)
    sim = new_game(setup)
    out: list[SimState] = []
    while (current := decision(sim)) is not None:
        if sim.decisions % every == 0:
            out.append(sim)
        sim = advance(sim, rng.choice(current[1]), current)
    return out
