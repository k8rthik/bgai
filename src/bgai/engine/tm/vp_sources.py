"""Attribute the VP one ``apply()`` granted to the round's scoring tile and
to town tiles, using the engine's own scoring rather than a re-derivation.

Scoring tile: every scoring-tile grant reads ``tiles.scored_vp`` against
``state.setup.score_tiles[state.round - 1]`` (``actions_build``,
``actions_terraform``, ``actions_power``, ``towns``). Re-applying the same
command to the pre-state with that one tile's ``vp`` table emptied gives
the counterfactual without the tile; the difference per faction is the
tile's VP. Only the ``vp`` table changes, so cult income, which reads the
same tile's ``cult``/``req``/``cult_income``, is untouched.

Town tile: ``towns.town_tile_vp`` for each tile appended to a faction's
``towns`` (``apply_town_tile`` grants exactly that, plus the scoring-tile
part already counted above).
"""

from __future__ import annotations

from dataclasses import replace

from bgai.data.ledger_parser import ParsedCommand
from bgai.engine.tm.apply import apply
from bgai.engine.tm.state import GameState
from bgai.engine.tm.towns import town_tile_vp


def _without_current_score_tile(state: GameState) -> GameState:
    tiles = list(state.setup.score_tiles)
    tiles[state.round - 1] = replace(tiles[state.round - 1], vp=())
    return replace(state, setup=replace(state.setup, score_tiles=tuple(tiles)))


def score_tile_vp(
    pre: GameState,
    faction: str,
    cmd: ParsedCommand,
    post: GameState,
    oracle_cult: str | None = None,
) -> dict[str, int]:
    """Per faction, the VP ``apply(pre, faction, cmd) == post`` earned from
    the current round's scoring tile (factions with 0 omitted)."""
    changed = any(post.factions[f].vp != pre.factions[f].vp for f in pre.factions)
    if pre.round < 1 or not changed:
        return {}
    without = apply(_without_current_score_tile(pre), faction, cmd, oracle_cult=oracle_cult)
    out = {f: post.factions[f].vp - without.factions[f].vp for f in pre.factions}
    return {f: v for f, v in out.items() if v}


def town_vp(pre: GameState, post: GameState) -> dict[str, int]:
    """Per faction, the town-tile VP (tile + TOWN passive, no scoring tile)
    of every town founded between ``pre`` and ``post``."""
    out: dict[str, int] = {}
    for f, fs in post.factions.items():
        founded = fs.towns[len(pre.factions[f].towns):]
        if founded:
            out[f] = sum(town_tile_vp(f, t) for t in founded)
    return out
