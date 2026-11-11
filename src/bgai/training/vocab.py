"""Frozen vocabularies for imitation encoding (plan Task 1).

Every categorical the encoders emit indexes into one of these tuples.
``ENCODING_VERSION`` is stamped into every shard manifest; bump it on
ANY change to these vocabularies or to the encoders' layouts -- a
checkpoint is only compatible with shards of the same version.
"""

from __future__ import annotations

from functools import cache

from bgai.engine.tm.board import Board, base_board, terrain_id
from bgai.engine.tm.factions_data import CULTS, FACTION_SPECIAL_ACTIONS, FACTIONS
from bgai.engine.tm.tiles import BONUS_TILES, FAVOR_TILES, POWER_ACTIONS, TOWN_TILES

ENCODING_VERSION = 6


def require_checkpoint_encoding(version: object) -> None:
    """Raise ``ValueError`` unless a checkpoint stamped with encoding
    ``version`` can run under this code.

    Datasets and shards must match ``ENCODING_VERSION`` exactly, but a
    checkpoint may be older: encodings from v2 on only append to the
    ``globals`` vector, v6 also appends a column to each hex-plane row, and
    the net reads the prefixes it was trained on (``ModelConfig.global_dim``,
    ``ModelConfig.hex_feat_dim``). Every future layout change must stay
    append-only or tighten this check.
    """
    if not isinstance(version, int) or not 1 <= version <= ENCODING_VERSION:
        raise ValueError(f"checkpoint encoding v{version} not loadable by code v{ENCODING_VERSION}")

SHARD_FORMAT = 5
"""Shard *field layout*, versioned separately from the encoders. v2 added
per-record ``period``/``weight`` so population games -- which carry no
league season or division -- can be split and weighted. v3 added
per-record ``mover_mu``, the moving player's TrueSkill mean, so training
can keep strong players' decisions only. v4 added per-record
``vp_to_come`` (rest-of-game VP by source, ``training.vp_to_come``) and
``final_towns``, the auxiliary-head targets. v5 gives ``final_vps``,
``final_towns`` and ``vp_to_come`` one row per seat slot
(``encode_state.MAX_SEATS``), zero past the table's seats. The loader
refuses older shards rather than guessing the missing fields."""

HEXES: tuple[str, ...] = tuple(sorted(base_board().hexes))
"""The original map's hex keys, sorted: hex-plane row ``i`` is the board
cell ``HEXES[i]`` occupies on that map (``hex_rows``)."""
HEX_INDEX: dict[str, int] = {h: i for i, h in enumerate(HEXES)}


class UnsupportedBoard(ValueError):
    """A map whose cells are not the original map's 113. Hex planes and
    move hex ids have one row per original cell, so such a map has no
    encoding."""


@cache
def hex_rows(board: Board) -> tuple[str, ...]:
    """``board``'s hex key on each hex-plane row.

    Rows are board cells (row, col), in the order ``HEXES`` gives the
    original map's. A map on the same cells -- rivers moved or land
    recoloured, as on Fire & Ice side 2 or Fjords v2.1 -- puts each cell on
    its original row under whatever key that map gives it, so a row means
    the same place on every such map. On the original map this is
    ``HEXES``. Raises ``UnsupportedBoard`` for any other cell set.
    """
    base = base_board().hexes
    by_cell = {(h.row, h.col): key for key, h in board.hexes.items()}
    cells = [(base[key].row, base[key].col) for key in HEXES]
    if by_cell.keys() != set(cells):
        raise UnsupportedBoard(
            f"map {terrain_id(board.terrain)[:12]} has {len(by_cell)} cells, "
            f"{len(by_cell.keys() - set(cells))} of them off the original map's {len(cells)}"
        )
    return tuple(by_cell[cell] for cell in cells)


@cache
def hex_index(board: Board) -> dict[str, int]:
    """``board``'s hex key -> hex-plane row (``hex_rows``); equal to
    ``HEX_INDEX`` on the original map."""
    return {key: row for row, key in enumerate(hex_rows(board))}

# Every verb the encoders can meet: the 18 corpus decision verbs, plus
# the three verbs only *generated* play produces -- `lose_spade` (the
# arena's income-window forfeit) and `gain_cult`/`lose_marker` (offered
# by legal_moves as pending answers / marker retirement, and so present
# among candidate sets even though no ledger row is a bare one). Both
# invariants are pinned in tests/test_vocab.py.
VERBS: tuple[str, ...] = (
    "action", "advance", "bridge", "build", "burn", "connect", "convert",
    "decline", "dig", "done", "gain_cult", "gain_favor", "gain_town", "leech",
    "lose_marker", "lose_spade", "pass", "send", "transform", "upgrade", "wait",
    # Appended 2026-08-13 (faction-audit fix 8be2cce): the Cultists
    # all-declined bonus became a forced single-move offer in live play,
    # so search now encodes it. APPEND-ONLY here -- earlier ids are load-
    # bearing for every existing checkpoint and encoded dataset, and the
    # verb-field embedding (size 32) has room without any weight change.
    "cultist_leech_bonus",
)
VERB_INDEX: dict[str, int] = {v: i for i, v in enumerate(VERBS)}

TILES: tuple[str, ...] = tuple(
    sorted(BONUS_TILES) + sorted(FAVOR_TILES) + sorted(TOWN_TILES)
    + sorted(POWER_ACTIONS) + sorted(FACTION_SPECIAL_ACTIONS)
)
TILE_INDEX: dict[str, int] = {t: i for i, t in enumerate(TILES)}

COLORS: tuple[str, ...] = ("black", "blue", "brown", "gray", "green", "red", "yellow")
COLOR_INDEX: dict[str, int] = {c: i for i, c in enumerate(COLORS)}

CULTS4: tuple[str, ...] = tuple(CULTS)
CULT_INDEX: dict[str, int] = {c: i for i, c in enumerate(CULTS4)}

RESOURCES: tuple[str, ...] = ("C", "P", "PW", "VP", "W")
RESOURCE_INDEX: dict[str, int] = {r: i for i, r in enumerate(RESOURCES)}

FACTION_NAMES: tuple[str, ...] = tuple(sorted(FACTIONS))
FACTION_INDEX: dict[str, int] = {f: i for i, f in enumerate(FACTION_NAMES)}

BUILDINGS: tuple[str, ...] = ("D", "TP", "TE", "SH", "SA")
BUILDING_INDEX: dict[str, int] = {b: i for i, b in enumerate(BUILDINGS)}


def normalize_color(color: str) -> str:
    """The corpus spells gray both ways; the vocabulary holds one."""
    return "gray" if color == "grey" else color
