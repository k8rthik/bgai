"""Board geometry: hex layout, coordinates, direct adjacency, bridge spans.

Ported from the reference implementation (jsnell/terra-mystica, MIT):
``Game/Constants.pm`` (@base_map) and ``map.pm`` (setup_base_map,
setup_direct_adjacencies, setup_valid_bridges, hex_distance). Land hexes
are keyed "A1".."I13" (letter row, 1-based number skipping rivers); river
hexes are "r0".."r35".

A board is built from a *terrain* list in ``map.pm``'s ``$base_map`` format:
row-major terrain colors, ``"x"`` for river, ``"E"`` ending each row. Every
map the site offers is one such list, stored in its ``map_variant`` table
and served on a game's ``metadata.base_map`` (``DB/Game.pm``
``get_game_metadata`` lines 101-105); a game on the original map carries
none and ``tracker.pm`` line 185 falls back to ``@base_map``. A map's id is
``sha1_hex`` of its space-joined terrain (``Server/Map.pm`` ``save``,
lines 121-122), plus ``" <vp_variant>"`` for a VP-variant map
(``add-map-vp-variant.pl`` line 29).

Boards are interned per terrain (:func:`board_from_terrain`): equal terrain
is the identical object, in this process and after unpickling. Geometry
caches keyed by ``id(board)`` (``connectivity.py``) rely on that.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cache, lru_cache

# Row-major terrain layout; "x" is river, "E" ends a row. Verbatim from
# Game/Constants.pm in jsnell/terra-mystica.
BASE_MAP = """
brown gray green blue yellow red brown black red green blue red black E
yellow x x brown black x x yellow black x x yellow E
x x black x gray x green x green x gray x x E
green blue yellow x x red blue x red x red brown E
black brown red blue black brown gray yellow x x green black blue E
gray green x x yellow green x x x brown gray brown E
x x x gray x red x green x yellow black blue yellow E
yellow blue brown x x x blue black x gray brown gray E
red black gray blue red green yellow brown gray x blue green red E
""".split()  # noqa: SIM905 — row layout readability beats a flat list literal

RIVER = "white"
RIVER_CELL = "x"
ROW_END = "E"
TERRAIN_COLORS = frozenset({"black", "blue", "brown", "gray", "green", "red", "yellow"})
MAX_ROW_CELLS = 13
"""``setup_base_map`` reads at most 14 cells per row (``for my $ci
(0..13)``) and a 14-cell row would swallow its own ``E`` into the next
row; every real map has at most 13."""


@dataclass(frozen=True)
class Hex:
    key: str
    color: str  # original terrain color, or "white" for river
    row: int
    col: int


@dataclass(frozen=True, eq=False)
class Board:
    terrain: tuple[str, ...]
    hexes: dict[str, Hex]
    adjacent: dict[str, frozenset[str]]
    bridgable: frozenset[frozenset[str]]
    """Legal bridge spans (``map.pm`` ``setup_valid_bridges``)."""

    def land_hexes(self) -> list[str]:
        return [k for k, h in self.hexes.items() if h.color != RIVER]

    def __reduce__(self) -> tuple[object, tuple[tuple[str, ...]]]:
        return (board_from_terrain, (self.terrain,))


def terrain_id(terrain: tuple[str, ...], vp_variant: str | None = None) -> str:
    text = " ".join(terrain)
    if vp_variant:
        text = f"{text} {vp_variant}"
    return hashlib.sha1(text.encode()).hexdigest()  # noqa: S324 — the site's id scheme


def _validate_terrain(terrain: tuple[str, ...]) -> None:
    if not terrain or terrain[-1] != ROW_END:
        raise ValueError(f"terrain must end a row with {ROW_END!r}")
    unknown = sorted(set(terrain) - TERRAIN_COLORS - {RIVER_CELL, ROW_END})
    if unknown:
        raise ValueError(f"unknown terrain tokens {unknown}")
    width = 0
    for cell in terrain:
        width = 0 if cell == ROW_END else width + 1
        if width > MAX_ROW_CELLS:
            raise ValueError(f"terrain row wider than {MAX_ROW_CELLS} cells")


def _layout(terrain: tuple[str, ...]) -> dict[str, Hex]:
    hexes: dict[str, Hex] = {}
    row_label = "A"
    row_idx = 0
    col_idx = 0
    land_col = 1
    river_idx = 0
    for cell in terrain:
        if cell == ROW_END:
            row_label = chr(ord(row_label) + 1)
            row_idx += 1
            col_idx = 0
            land_col = 1
            continue
        if cell == RIVER_CELL:
            key = f"r{river_idx}"
            hexes[key] = Hex(key=key, color=RIVER, row=row_idx, col=col_idx)
            river_idx += 1
        else:
            key = f"{row_label}{land_col}"
            hexes[key] = Hex(key=key, color=cell, row=row_idx, col=col_idx)
            land_col += 1
        col_idx += 1
    return hexes


def _adjacency(hexes: dict[str, Hex]) -> dict[str, frozenset[str]]:
    by_coord = {(h.row, h.col): h.key for h in hexes.values()}
    adjacent: dict[str, frozenset[str]] = {}
    for h in hexes.values():
        col = h.col
        neighbors = [by_coord.get((h.row, col + 1)), by_coord.get((h.row, col - 1))]
        # Adjacent rows: offset the column by one for every other row.
        offset_col = col - 1 if h.row % 2 == 0 else col
        neighbors += [
            by_coord.get((h.row - 1, offset_col)),
            by_coord.get((h.row - 1, offset_col + 1)),
            by_coord.get((h.row + 1, offset_col)),
            by_coord.get((h.row + 1, offset_col + 1)),
        ]
        adjacent[h.key] = frozenset(n for n in neighbors if n is not None)
    return adjacent


def _bridgable(
    hexes: dict[str, Hex], adjacent: dict[str, frozenset[str]]
) -> frozenset[frozenset[str]]:
    """Legal bridge spans: ``map.pm`` ``setup_valid_bridges`` (lines 164-203).

    Two land hexes are bridgable if they sit across a single-river-hex gap
    in one of three geometric layouts (same column two rows apart with a
    river/off-board pair between; or one of the two diagonal one-row
    layouts with a river directly between), *and* they share at least one
    common river-hex neighbor -- which is exactly what ``map.pm``'s
    ``range{1}{other} == 1`` check means under ``setup_hex_ranges``'s
    river-only BFS (a hex's river-distance-1 set is precisely "any hex
    adjacent to a river hex that is itself adjacent to the source").
    Cross-checked against 29 distinct real ``bridge X:Y`` ledger rows
    pulled from the crawled corpus: zero mismatches (see task-8 report).
    """
    by_coord = {(h.row, h.col): h.key for h in hexes.values()}

    def get(row: int, col: int) -> str | None:
        return by_coord.get((row, col))

    def is_river(key: str | None) -> bool:
        return key is not None and hexes[key].color == RIVER

    def rivers_next_to(key: str) -> set[str]:
        return {n for n in adjacent[key] if hexes[n].color == RIVER}

    pairs: set[frozenset[str]] = set()

    def record(this_key: str, other_key: str | None) -> None:
        if other_key is None or hexes[other_key].color == RIVER:
            return
        if rivers_next_to(this_key) & rivers_next_to(other_key):
            pairs.add(frozenset({this_key, other_key}))

    for h in hexes.values():
        if h.color == RIVER:
            continue
        row, col = h.row, h.col
        offset_col = col - 1 if row % 2 == 0 else col

        sw, se = get(row + 1, offset_col), get(row + 1, offset_col + 1)
        if (
            (is_river(sw) and is_river(se))
            or (is_river(sw) and se is None)
            or (is_river(se) and sw is None)
        ):
            record(h.key, get(row + 2, col))

        if is_river(get(row, col - 1)) and is_river(get(row + 1, offset_col)):
            record(h.key, get(row + 1, offset_col - 1))
        if is_river(get(row, col + 1)) and is_river(get(row + 1, offset_col + 1)):
            record(h.key, get(row + 1, offset_col + 2))

    return frozenset(pairs)


@cache
def board_from_terrain(terrain: tuple[str, ...]) -> Board:
    """The interned board for one ``map.pm`` terrain list (module docstring).

    Raises ``ValueError`` for a list ``setup_base_map`` would misread.
    """
    _validate_terrain(terrain)
    hexes = _layout(terrain)
    adjacent = _adjacency(hexes)
    return Board(
        terrain=terrain, hexes=hexes, adjacent=adjacent, bridgable=_bridgable(hexes, adjacent)
    )


@lru_cache(maxsize=1)
def base_board() -> Board:
    return board_from_terrain(tuple(BASE_MAP))


def hex_distance(a: str, b: str, board: Board | None = None) -> int:
    """Crow-flies hex distance (port of map.pm hex_distance)."""
    board = board or base_board()
    ha, hb = board.hexes[a], board.hexes[b]
    if a == b:
        return 0
    rdelta = abs(ha.row - hb.row)
    cdelta = abs((ha.col * 2 + ha.row % 2) - (hb.col * 2 + hb.row % 2))
    if cdelta < rdelta:
        return rdelta
    dist = 0
    while rdelta > 1:
        rdelta -= 2
        cdelta -= 2
        dist += 2
    if rdelta:
        cdelta -= 1
        dist += 1
    return dist + cdelta // 2
