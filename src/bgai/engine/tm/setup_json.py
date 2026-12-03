"""``GameSetup`` as plain JSON, for shipping a table to a browser or a
remote opponent and rebuilding it there.

    {"id": "s017", "player_count": 4, "factions": ["witches", ...],
     "options": ["strict_leech", ...], "score_tiles": ["SCORE3", ...],
     "bonus_tiles": ["BON1", ...], "terrain": null, "starting_vp": {}}

``options`` lists the ``GameOptions`` fields that are on. ``score_tiles``
are ``SCORE_TILES`` names, round 1 to 6. ``terrain`` is null for the base
map, else the map's terrain token list (``board_from_terrain``). The drop
history is not carried: a table that is played has every seat live.
"""

from __future__ import annotations

from collections.abc import Container
from dataclasses import fields

from bgai.engine.tm.board import Board, base_board, board_from_terrain
from bgai.engine.tm.factions_data import FACTIONS
from bgai.engine.tm.setup import GameOptions, GameSetup
from bgai.engine.tm.tiles import BONUS_TILES, SCORE_TILES, score_tile_id

_OPTION_NAMES = tuple(f.name for f in fields(GameOptions))


def setup_to_json(setup: GameSetup) -> dict:
    is_base = setup.board.terrain == base_board().terrain
    return {
        "id": setup.game_id,
        "player_count": setup.player_count,
        "factions": list(setup.factions),
        "options": [name for name in _OPTION_NAMES if getattr(setup.options, name)],
        "score_tiles": [score_tile_id(tile) for tile in setup.score_tiles],
        "bonus_tiles": list(setup.bonus_tiles),
        "terrain": None if is_base else list(setup.board.terrain),
        "starting_vp": dict(setup.starting_vp),
    }


def _strings(data: dict, key: str, known: Container[str]) -> tuple[str, ...]:
    values = data.get(key)
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ValueError(f"setup {key!r} must be a list of strings")
    unknown = [v for v in values if v not in known]
    if unknown:
        raise ValueError(f"setup {key!r} has unknown entries {unknown}")
    return tuple(values)


def _board(terrain: object) -> Board:
    if terrain is None:
        return base_board()
    if not isinstance(terrain, list) or not all(isinstance(t, str) for t in terrain):
        raise ValueError("setup 'terrain' must be null or a list of terrain tokens")
    return board_from_terrain(tuple(terrain))


def _starting_vp(value: object, factions: tuple[str, ...]) -> dict[str, int]:
    if not isinstance(value, dict) or not all(
        name in factions and isinstance(vp, int) and not isinstance(vp, bool)
        for name, vp in value.items()
    ):
        raise ValueError("setup 'starting_vp' must map seated factions to integers")
    return dict(value)


def setup_from_json(data: object) -> GameSetup:
    """Rebuild a setup, raising ``ValueError`` on anything malformed."""
    if not isinstance(data, dict):
        raise ValueError("setup must be a JSON object")
    game_id, player_count = data.get("id"), data.get("player_count")
    if not isinstance(game_id, str):
        raise ValueError("setup 'id' must be a string")
    if isinstance(player_count, bool) or not isinstance(player_count, int):
        raise ValueError("setup 'player_count' must be an integer")
    factions = _strings(data, "factions", FACTIONS)
    if len(set(factions)) != len(factions):
        raise ValueError("setup 'factions' repeats a faction")
    score_tiles = _strings(data, "score_tiles", SCORE_TILES)
    bonus_tiles = _strings(data, "bonus_tiles", BONUS_TILES)
    if len(score_tiles) != 6 or len(bonus_tiles) != player_count + 3:
        raise ValueError("setup needs 6 score tiles and player_count + 3 bonus tiles")
    return GameSetup(
        game_id=game_id,
        options=GameOptions(**dict.fromkeys(_strings(data, "options", _OPTION_NAMES), True)),
        factions=factions,
        score_tiles=tuple(SCORE_TILES[name] for name in score_tiles),
        bonus_tiles=bonus_tiles,
        player_count=player_count,
        board=_board(data.get("terrain")),
        starting_vp=_starting_vp(data.get("starting_vp", {}), factions),
    )
