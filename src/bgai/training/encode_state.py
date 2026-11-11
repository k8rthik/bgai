"""State -> numpy encoding, v6 (plan Task 3; bump ``ENCODING_VERSION`` on
any layout change, and only ever append: a net trained on an older
encoding reads its prefixes, ``ModelConfig.global_dim`` entries of
``globals`` and ``ModelConfig.hex_feat_dim`` columns of each hex row).

Everything is mover-relative: seat slots are ordered [mover, next
clockwise, ...] by rotating ``state.setup.factions`` to the mover, and
hex ownership is a mover-relative seat one-hot. A table of 2 to 5 seats
fills that many slots; a slot past the table's seats reads all zeros.
Values are stored as small ints (counts, not normalized); the torch data
loader converts to float and scales.

Layout (verified by tests/test_encode_state.py):
- ``hex_planes`` (113, HEX_FEAT_DIM) int8, one row per original-map cell
  (``vocab.hex_rows``; on the original map, row = vocab.HEXES order):
  terrain color one-hot (7) | river flag (1) | building one-hot (5) |
  owner mover-relative seat one-hot, slots 0-3 (4) | owner slot 4 (1, v6)
- ``globals`` (GLOBAL_DIM,) int16:
  4 seat blocks of SEAT_BLOCK each, then game context:
  round one-hot (7, index=round 0..6) | phase one-hot (6) |
  6 score tiles x (cult one-hot incl CULT_P (5) | req (1)) |
  bonus-pool multi-hot (10) | power-actions-taken multi-hot (6) |
  pending-decision count (1)
  -- that is the whole v1 vector, ``GLOBAL_DIM_V1`` = 294 entries. v2
  appends the economy block, engine-derived facts an MLP over raw cells
  cannot compute (connectivity, income):
  4 economy seat blocks of ECON_SEAT_BLOCK (17) each, same seat order:
  next-round income C, W, P, PW (4) | best open cluster power,
  structures (SA counts twice), town power threshold, open clusters at
  or above the threshold (4) | structures left in supply D, TP, TE, SH,
  SA (5) | unbuilt reachable land hexes at 0, 1, 2, 3 spades from home
  terrain (4)
  then town tiles left per tile id (8, sorted) | favor tiles left per
  tile id (12, sorted)
  -- that is the whole v2 vector, ``GLOBAL_DIM_V2`` = 382 entries. v3
  appends the scoring block:
  4 scoring seat blocks of SCORE_SEAT_BLOCK (15) each, same seat order:
  network size, end-game network VP, cult-majority VP over the 4 tracks,
  leftover-resource VP (4) | rank on each cult track (4) | steps to the
  next power-granting cult space on each track (4) | own dwellings next
  to an opponent structure, leech power offered to this seat, leech
  power this seat offers the others (3)
  then each round's score tile id one-hot (6 x 9, SCORE1..SCORE9): the
  v1 cult/req pair cannot tell SCORE3 (D >> 2, 4 WATER -> P) from
  SCORE6 (TP >> 3, 4 WATER -> spade).
  -- that is the whole v3 vector, ``GLOBAL_DIM_V3`` = 496 entries. v4
  appends the plan block, what this round and the next pay for and how
  far each seat is from paying for it:
  4 plan seat blocks of PLAN_SEAT_BLOCK (18) each, same seat order:
  workers and priests per spade, spades affordable from workers/priests,
  spades from one power action (4) | best open cluster's power and
  structures still missing for a town (2) | empty land hexes adjacent to
  that cluster at 0, 1, 2, 3 spades (4) | its D->TP, TP->TE, TP->SH,
  TE->SA upgrades affordable now (4) | empty land hexes adjacent to any
  own structure at 0, 1, 2, 3 spades (4)
  then the current and the next round's score tile, PLAN_TILE_DIM (17)
  each: VP per D, TP, TE, SH/SA, spade, town (6) | its end-of-round cult
  one-hot FIRE, WATER, EARTH, AIR, CULT_P (5) | cult steps per reward
  (1) | reward per step-multiple in C, W, P, PW, SPADE (5)
  then rounds left after this one (1).
  -- that is the whole v4 vector, ``GLOBAL_DIM_V4`` = 603 entries. v5
  appends the rivals block, what the other seats can take from this one
  and it from them:
  4 rival seat blocks of RIVAL_SEAT_BLOCK (9) each, same seat order:
  usable power now, power that fills bowl 3 (2) | leech power offered to
  this seat by opponent dwellings within one spade, hexes offering it
  (2) | empty land both this seat and an opponent reach, at this seat's
  spade cost 0, 1, 2+ (3) | how many of those touch its best open
  cluster (1) | empty land next to an opponent's best open cluster that
  this seat reaches within one spade (1)
  then coins on each bonus tile in the pool (10, sorted) | for each power
  action ACT1-ACT6, the other seats still to pass that can pay for it now
  (6).
  -- that is the whole v5 vector, ``GLOBAL_DIM_V5`` = 655 entries. v6
  seats 2-, 3- and 5-player tables. Every section above keeps its four
  slots in place, and v6 appends slot 4's block of each, in section
  order: seat (57) | economy (17) | scoring (15) | plan (18) | rivals (9)
  then which of the 5 slots hold a seat (5, ``SEAT_MASK``) | player count
  one-hot over 2, 3, 4, 5 (4). ``SEAT_SECTIONS`` gives every slot's
  offset. A 4-player state leaves slot 4 at zero, so its first
  ``GLOBAL_DIM_V5`` entries and ``HEX_FEAT_DIM_V5`` hex columns are v5's.

Economy semantics:
- income is ``income.faction_income`` summed over its base, building,
  bonus-tile and favor buckets. Round-scoring cult income is not in it
  (the engine pays that separately at round end).
- an open cluster is a plain (direct adjacency + bridge) cluster that
  overlaps no founded town, as ``town_shaping.town_progress`` reads it;
  Mermaids' river-skip clusters are not included. "Best" is the cluster
  closest to a town by town_progress's measure, ties broken on power then
  structures. These stay populated when the town pool is empty; the pool
  counts say whether a town can still be founded.
- spade distance is the colour-wheel distance from the hex's terrain to
  the faction's home terrain for every faction, including Giants (who
  pay 2 spades for any transform) and Fakirs/Dwarves (whose reach counts
  carpet/tunnel range via ``connectivity.reachable``).

Scoring semantics (v3):
- the first four entries are ``scoring.projected_vp``'s parts if the
  game ended now: ``network_size`` (shipping, tunnelling, carpet and the
  Mermaids river skip count), its 18/12/6 award against every seat's
  current size, the 8/4/2 cult awards with the engine's tie split, and
  ``resource_vp``. ``projected_vp`` = VP (v1 seat block) + these three
  awards.
- cult rank counts the other seats at the same or a higher position, so
  0 is alone in first and a tie ranks every tied seat below the top
  (the engine splits tied awards and breaks no ties).
- cult steps is the smallest number of steps ``cults.advance`` would
  turn into power from here: 3/5/7 always, 10 only while the 10 space is
  unclaimed and the seat holds an unspent key. 0 when no step can pay.
- contact follows leech's geometry (``connectivity.directly_adjacent``,
  bridges included; structure power D 1, TP/TE 2, SH/SA 3; an opponent
  structure is any building of another colour). A dwelling next to one
  upgrades to a trading post at the undoubled price. Offered-to-seat sums,
  over every opponent structure, this seat's adjacent structure power --
  what it would be offered if each of them were upgraded once.
  Offered-by-seat is the mirror over this seat's structures. Neither is
  capped by bowls or gated on the round, unlike a live leech offer.

Plan semantics (v4):
- per-spade cost is the faction's dig cost at its dig level
  (``FactionData.dig``; Darklings pay a priest). Spades from resources
  is how many digs that cost covers now. Spades from power is the most
  one open spade power action (ACT5, ACT6) yields with bowl 3 plus
  everything bowl 2 can burn; it is not gated on the seat having passed.
- the cluster is the one v2's town progress picks; among clusters tied on
  power and structures, the one whose lowest hex key sorts last. Missing
  power and structures are 0 once it is big enough. Adjacent hexes use
  ``connectivity.directly_adjacent`` (bridges included), which is how a
  new building joins a cluster. An upgrade counts when the seat has the
  building in supply and holds its cost now; a trading post costs double
  coins with no other colour adjacent (``leech.has_leechable_neighbor``).
  Each upgrade is priced alone, not jointly with the others.
- spade buckets here are what the seat pays to make the hex home terrain
  (``spade_transform_cost``: Giants pay 2 for any change), unlike v2's
  colour-wheel buckets.
- score tile VP is ``tiles.scored_vp`` for the event's mode (build for
  structures, gain for spades and towns); a tile pays for one of them.
  Round 0 (setup) has no current tile; round 6 has no next tile. Both
  read as zeros.
- ACT1-ACT6 availability is not encoded again: it is the complement of
  v1's taken flags, and their power costs never change.

Rivals semantics (v5):
- usable power is bowl 3 plus what bowl 2 can burn, the same count v4's
  spades-from-power reads. Power that fills bowl 3 is
  ``Power.gainable``: gains beyond it are lost, so it also caps what a
  leech can pay this seat.
- an opponent is any other seat that has not dropped. Reach is
  ``connectivity.reachable`` (shipping, BON4, tunnels and carpets
  included), restricted to empty land; spade cost is
  ``spade_transform_cost`` as in v4 (Giants pay 2 for any change), so
  "within one spade" is cost 0 or 1.
- the leech offer at a hex is ``leech._raw_leech_by_color`` for this
  seat's colour: its structure power next to the hex, bridges included,
  and 0 in setup, where the engine offers no leech. It is not capped by
  bowls. It sums over the hexes next to this seat's structures that some
  opponent reaches within one spade, and the hex count counts those
  hexes whose offer is above 0.
- contested land is any empty land hex this seat and at least one
  opponent reach, at any cost to the opponent. Best open clusters are
  v4's, so "touching" uses the same ``directly_adjacent`` edge.
- bonus coins are ``GameState.bonus_coins`` for each tile in the game's
  pool that no seat holds, 0 for the others (v1 marks which are in it).
- a power action that is already taken reads 0. Bidders exclude the
  mover, seats that have passed, and dropped seats.

Seat semantics (v6):
- slot i holds the seat i places clockwise of the mover, and a seat's
  block reads the same in whichever slot it lands. Facts over "the other
  seats" (cult rank, contact, leech, contest, bidders, network awards)
  read every seat at the table, so they hold at any player count.
- an absent slot is all zeros in every section and in the hex owner
  columns; the mask, not a zero block, says whether a slot holds a seat.
- hex rows are board cells, not hex keys, so a map that moves rivers or
  recolours land on the original 113 cells (Fire & Ice side 2, Fjords
  v2.1) encodes; a map with other cells raises ``vocab.UnsupportedBoard``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from operator import is_
from typing import NamedTuple

import numpy as np

from bgai.engine.tm import actions_terraform as _registers_giants_hooks  # noqa: F401
from bgai.engine.tm.board import Board
from bgai.engine.tm.connectivity import directly_adjacent, effective_shipping, reachable
from bgai.engine.tm.cults import advance
from bgai.engine.tm.factions.hooks import hooks_for
from bgai.engine.tm.factions_data import FACTIONS
from bgai.engine.tm.income import faction_income
from bgai.engine.tm.leech import _raw_leech_by_color, has_leechable_neighbor
from bgai.engine.tm.legal_shared import affordable, resource_amount
from bgai.engine.tm.memo import state_memo
from bgai.engine.tm.power import Power
from bgai.engine.tm.scoring import compute_cult_scoring, network_awards, network_size, resource_vp
from bgai.engine.tm.state import GameState, HexState, Phase
from bgai.engine.tm.terraform import spade_distance
from bgai.engine.tm.tiles import (
    BONUS_TILES,
    FAVOR_TILES,
    POWER_ACTIONS,
    SCORE_TILES,
    TOWN_TILES,
    ScoringTile,
    scored_vp,
)
from bgai.engine.tm.towns import (
    _town_threshold,
    building_power_value,
    open_clusters,
    open_town_clusters,
)
from bgai.training.vocab import (
    BUILDING_INDEX,
    BUILDINGS,
    COLOR_INDEX,
    COLORS,
    CULT_INDEX,
    CULTS4,
    FACTION_INDEX,
    FACTION_NAMES,
    HEXES,
    hex_rows,
)

_BON_IDS: tuple[str, ...] = tuple(sorted(BONUS_TILES))
_BON_INDEX = {t: i for i, t in enumerate(_BON_IDS)}
_FAV_IDS: tuple[str, ...] = tuple(sorted(FAVOR_TILES))
_FAV_INDEX = {t: i for i, t in enumerate(_FAV_IDS)}
_TOWN_IDS: tuple[str, ...] = tuple(sorted(TOWN_TILES))
_PHASES: tuple[Phase, ...] = tuple(Phase)
_PHASE_INDEX = {p: i for i, p in enumerate(_PHASES)}

MAX_SEATS = 5
"""Seat slots per section from v6: tables of 2 to 5 players."""
PLAYER_COUNTS: tuple[int, ...] = (2, 3, 4, 5)
_LEGACY_SEATS = 4
"""Slots every section held in place through v5; v6 appends the fifth."""

HEX_OWNER_OFFSET = len(COLORS) + 1 + len(BUILDINGS)  # 7 + 1 + 5 = 13
HEX_FEAT_DIM_V5 = HEX_OWNER_OFFSET + _LEGACY_SEATS  # 17
"""Hex row width through v5. A net trained at it reads the leading
``HEX_FEAT_DIM_V5`` columns of every later row (``ModelConfig.hex_feat_dim``)."""
HEX_FEAT_DIM = HEX_OWNER_OFFSET + MAX_SEATS  # 18

# Per-seat block: faction one-hot | C,W,P,priest_pool,VP | bowls (3) |
# shipping,dig | spades,extra_actions | passed | is_active | cults (4) |
# keys | bridges_built | bonus one-hot (10) | favors multi-hot (12) |
# towns count
_FACTION_OH = len(FACTION_NAMES)  # 14
_RES_OFFSET = _FACTION_OH
_N_RES = 5
_BOWLS_OFFSET = _RES_OFFSET + _N_RES
_TRACKS_OFFSET = _BOWLS_OFFSET + 3
_SPADES_OFFSET = _TRACKS_OFFSET + 2
_FLAGS_OFFSET = _SPADES_OFFSET + 2
_CULTS_OFFSET = _FLAGS_OFFSET + 2
_KEYS_OFFSET = _CULTS_OFFSET + len(CULTS4)
_BON_OFFSET = _KEYS_OFFSET + 2
_FAV_OFFSET = _BON_OFFSET + len(_BON_IDS)
_TOWNS_OFFSET = _FAV_OFFSET + len(_FAV_IDS)
SEAT_BLOCK = _TOWNS_OFFSET + 1  # 57

_CTX_ROUND = _LEGACY_SEATS * SEAT_BLOCK
_CTX_PHASE = _CTX_ROUND + 7
_CTX_SCORE = _CTX_PHASE + len(_PHASES)
_SCORE_TILE_DIM = len(CULTS4) + 1 + 1  # cult one-hot + CULT_P flag folded + req
_CTX_BON_POOL = _CTX_SCORE + 6 * _SCORE_TILE_DIM
_CTX_ACTS = _CTX_BON_POOL + len(_BON_IDS)
_CTX_PENDING = _CTX_ACTS + 6
GLOBAL_DIM_V1 = _CTX_PENDING + 1
"""Width of the v1 globals vector. Later encodings only append, so a net
trained at this width reads the leading ``GLOBAL_DIM_V1`` entries of any
later encoding (``ModelConfig.global_dim``)."""

_INCOME_RESOURCES = ("C", "W", "P", "PW")
_TOWN_STRUCTURES = 4
_MAX_SPADES = 3
_ECON_INCOME = 0
_ECON_TOWN = _ECON_INCOME + len(_INCOME_RESOURCES)
_ECON_SUPPLY = _ECON_TOWN + 4
_ECON_TARGETS = _ECON_SUPPLY + len(BUILDINGS)
ECON_SEAT_BLOCK = _ECON_TARGETS + _MAX_SPADES + 1  # 17

_ECON_BASE = GLOBAL_DIM_V1
_CTX_TOWN_POOL = _ECON_BASE + _LEGACY_SEATS * ECON_SEAT_BLOCK
_CTX_FAVOR_POOL = _CTX_TOWN_POOL + len(_TOWN_IDS)
GLOBAL_DIM_V2 = _CTX_FAVOR_POOL + len(_FAV_IDS)
"""Width of the v2 globals vector (v1 plus the economy block)."""

_SCORE_PROJECTION = 0  # network size, network VP, cult VP, resource VP
_SCORE_CULT_RANK = _SCORE_PROJECTION + 4
_SCORE_CULT_STEPS = _SCORE_CULT_RANK + len(CULTS4)
_SCORE_CONTACT = _SCORE_CULT_STEPS + len(CULTS4)
SCORE_SEAT_BLOCK = _SCORE_CONTACT + 3  # 15

_SCORE_BASE = GLOBAL_DIM_V2
_CTX_SCORE_IDS = _SCORE_BASE + _LEGACY_SEATS * SCORE_SEAT_BLOCK
GLOBAL_DIM_V3 = _CTX_SCORE_IDS + 6 * len(SCORE_TILES)
"""Width of the v3 globals vector (v2 plus the scoring block)."""

_UPGRADES: tuple[tuple[str, str], ...] = (("D", "TP"), ("TP", "TE"), ("TP", "SH"), ("TE", "SA"))
_PLAN_SPADES = 0  # W per spade, P per spade, spades from resources, spades from power
_PLAN_TOWN_NEEDS = _PLAN_SPADES + 4
_PLAN_TOWN_EDGE = _PLAN_TOWN_NEEDS + 2
_PLAN_UPGRADES = _PLAN_TOWN_EDGE + _MAX_SPADES + 1
_PLAN_TARGETS = _PLAN_UPGRADES + len(_UPGRADES)
PLAN_SEAT_BLOCK = _PLAN_TARGETS + _MAX_SPADES + 1  # 18

# (event types, scoring mode): the tile pays the best of the types
_TILE_EVENTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("D",), "build"),
    (("TP",), "build"),
    (("TE",), "build"),
    (("SH", "SA"), "build"),
    (("SPADE",), "gain"),
    (_TOWN_IDS, "gain"),
)
_TILE_CULTS = (*CULTS4, "CULT_P")
_TILE_REWARDS = ("C", "W", "P", "PW", "SPADE")
PLAN_TILE_DIM = len(_TILE_EVENTS) + len(_TILE_CULTS) + 1 + len(_TILE_REWARDS)  # 17

_PLAN_BASE = GLOBAL_DIM_V3
_CTX_PLAN_TILES = _PLAN_BASE + _LEGACY_SEATS * PLAN_SEAT_BLOCK
_CTX_ROUNDS_LEFT = _CTX_PLAN_TILES + 2 * PLAN_TILE_DIM
GLOBAL_DIM_V4 = _CTX_ROUNDS_LEFT + 1
"""Width of the v4 globals vector (v3 plus the plan block)."""

_CONTEST_SPADES = 2  # contested hexes bucket this seat's spade cost 0, 1, 2+
_RIVAL_POWER = 0  # usable power now, power that fills bowl 3
_RIVAL_LEECH = _RIVAL_POWER + 2  # leech power offered, hexes offering it
_RIVAL_CONTESTED = _RIVAL_LEECH + 2
_RIVAL_AT_CLUSTER = _RIVAL_CONTESTED + _CONTEST_SPADES + 1
_RIVAL_THREAT = _RIVAL_AT_CLUSTER + 1
RIVAL_SEAT_BLOCK = _RIVAL_THREAT + 1  # 9

_ACT_IDS: tuple[str, ...] = tuple(sorted(POWER_ACTIONS))
_RIVAL_BASE = GLOBAL_DIM_V4
_CTX_BON_COINS = _RIVAL_BASE + _LEGACY_SEATS * RIVAL_SEAT_BLOCK
_CTX_ACT_CONTEST = _CTX_BON_COINS + len(_BON_IDS)
GLOBAL_DIM_V5 = _CTX_ACT_CONTEST + len(_ACT_IDS)
"""Width of the v5 globals vector (v4 plus the rivals block)."""

_FIFTH_SEAT = GLOBAL_DIM_V5
_FIFTH_ECON = _FIFTH_SEAT + SEAT_BLOCK
_FIFTH_SCORE = _FIFTH_ECON + ECON_SEAT_BLOCK
_FIFTH_PLAN = _FIFTH_SCORE + SCORE_SEAT_BLOCK
_FIFTH_RIVAL = _FIFTH_PLAN + PLAN_SEAT_BLOCK
SEAT_MASK = _FIFTH_RIVAL + RIVAL_SEAT_BLOCK
"""Offset of the 5 seat-present flags, one per mover-relative slot."""
_PLAYER_COUNT = SEAT_MASK + MAX_SEATS
GLOBAL_DIM = _PLAYER_COUNT + len(PLAYER_COUNTS)


class SeatSection(NamedTuple):
    """A per-seat block: its width and where each mover-relative slot's
    copy starts in ``globals``."""

    width: int
    starts: tuple[int, ...]

    def block(self, values: np.ndarray, slot: int) -> np.ndarray:
        """Slot ``slot``'s block of an encoded ``globals`` vector."""
        start = self.starts[slot]
        return values[..., start : start + self.width]


def _section(first: int, width: int, fifth: int) -> SeatSection:
    return SeatSection(width, (*range(first, first + _LEGACY_SEATS * width, width), fifth))


SEAT_SECTIONS: dict[str, SeatSection] = {
    "seat": _section(0, SEAT_BLOCK, _FIFTH_SEAT),
    "economy": _section(_ECON_BASE, ECON_SEAT_BLOCK, _FIFTH_ECON),
    "scoring": _section(_SCORE_BASE, SCORE_SEAT_BLOCK, _FIFTH_SCORE),
    "plan": _section(_PLAN_BASE, PLAN_SEAT_BLOCK, _FIFTH_PLAN),
    "rivals": _section(_RIVAL_BASE, RIVAL_SEAT_BLOCK, _FIFTH_RIVAL),
}
"""Every per-seat section by name (module docstring): slots 0-3 sit where
v1-v5 put them, slot 4 in v6's appended tail."""
_SEAT_STARTS = SEAT_SECTIONS["seat"].starts

_SPADE_ACTIONS: tuple[tuple[str, int, int], ...] = tuple(
    (name, act.cost_power, act.gain["SPADE"])
    for name, act in POWER_ACTIONS.items()
    if "SPADE" in act.gain
)


def _score_tile_key(tile: ScoringTile) -> tuple:
    # the rules a tile carries; display strings vary with where it was parsed
    return (tile.cult, tile.req, tile.vp_mode, tile.vp, tile.cult_income)


_SCORE_TILE_INDEX = {
    _score_tile_key(SCORE_TILES[name]): i for i, name in enumerate(sorted(SCORE_TILES))
}

_INT16 = np.iinfo(np.int16)


@dataclass(frozen=True)
class StateEncoding:
    hex_planes: np.ndarray
    globals: np.ndarray


def _seat_order(state: GameState, faction: str) -> tuple[str, ...]:
    seats = state.setup.factions
    if len(seats) not in PLAYER_COUNTS:
        raise ValueError(f"{len(seats)} seats; the encoding holds {PLAYER_COUNTS}")
    pivot = seats.index(faction)
    return seats[pivot:] + seats[:pivot]


def present_seats(globals_: np.ndarray) -> np.ndarray:
    """Which mover-relative slots of an encoded ``globals`` vector (or a
    stack of them) hold a seat, as bools of width ``MAX_SEATS``."""
    return globals_[..., SEAT_MASK : SEAT_MASK + MAX_SEATS] > 0


def pad_seats(per_seat: np.ndarray) -> np.ndarray:
    """``per_seat`` (one row per seat, mover-relative) zero-padded to
    ``MAX_SEATS`` rows: the slot layout every per-seat target uses."""
    pad = [(0, MAX_SEATS - len(per_seat))] + [(0, 0)] * (per_seat.ndim - 1)
    return np.pad(per_seat, pad)


@state_memo(maxsize=2048)
def _hex_planes(
    hexes: Mapping[str, HexState], faction: str, seats: tuple[str, ...], board: Board
) -> np.ndarray:
    """Hex rows, memoised on the ``state.hexes`` mapping object.

    The engine rebuilds that mapping only when a hex changes (a build,
    upgrade or transform); every other move -- converts, passes, power
    actions, leech answers, cult sends -- hands the child state the very
    same mapping object, so a search tree shares it widely. The rows
    depend on nothing else but the mover-relative seat order, which is a
    function of ``(seats, faction)``, and the board's cell order.
    """
    pivot = seats.index(faction)
    seat_of = {name: i for i, name in enumerate(seats[pivot:] + seats[:pivot])}
    planes = np.zeros((len(HEXES), HEX_FEAT_DIM), dtype=np.int8)
    for row, hex_key in enumerate(hex_rows(board)):
        hx = hexes[hex_key]
        if hx.color in COLOR_INDEX:
            planes[row, COLOR_INDEX[hx.color]] = 1
        else:  # river
            planes[row, len(COLORS)] = 1
        if hx.building is not None:
            planes[row, len(COLORS) + 1 + BUILDING_INDEX[hx.building]] = 1
        if hx.owner is not None and hx.owner in seat_of:
            planes[row, HEX_OWNER_OFFSET + seat_of[hx.owner]] = 1
    planes.setflags(write=False)
    return planes


def _income(state: GameState, name: str) -> list[int]:
    buckets = faction_income(state.factions[name], FACTIONS[name]).values()
    return [sum(b.get(r, 0) for b in buckets) for r in _INCOME_RESOURCES]


def _closeness(cluster: tuple[int, int], threshold: int) -> tuple[float, int, int]:
    power, count = cluster
    return (min(1.0, power / threshold) * min(1.0, count / _TOWN_STRUCTURES), power, count)


def _town_progress(state: GameState, name: str) -> list[int]:
    threshold = _town_threshold(state.factions[name])
    found = open_clusters(state, name)
    power, count = max(found, key=lambda c: _closeness(c, threshold), default=(0, 0))
    ready = sum(1 for p, _ in found if p >= threshold)
    return [power, count, threshold, ready]


def _supply(state: GameState, name: str) -> list[int]:
    built = state.factions[name].buildings
    tracks = FACTIONS[name].buildings
    return [tracks[b].max_count - len(built.get(b, ())) for b in BUILDINGS]


def _expansion_targets(state: GameState, name: str) -> list[int]:
    home = FACTIONS[name].color
    buckets = [0] * (_MAX_SPADES + 1)
    for hex_key in reachable(state, name):
        hx = state.hexes[hex_key]
        if hx.building is None and hx.color in COLOR_INDEX:
            buckets[spade_distance(hx.color, home)] += 1
    return buckets


def _contact(state: GameState) -> dict[str, list[int]]:
    """Per faction: [own dwellings next to an opponent structure, leech
    power offered to it, leech power it offers] (module docstring)."""
    out: dict[str, list[int]] = {}
    for name, fs in state.factions.items():
        color = FACTIONS[name].color
        touching = offered_to = offered_by = 0
        for building, hexes in fs.buildings.items():
            power = building_power_value(building)
            for hex_key in hexes:
                rivals = [
                    building_power_value(hx.building)
                    for hx in (state.hexes[n] for n in directly_adjacent(state, hex_key))
                    if hx.building is not None and hx.color != color
                ]
                if building == "D" and rivals:
                    touching += 1
                offered_to += power * len(rivals)
                offered_by += sum(rivals)
        out[name] = [touching, offered_to, offered_by]
    return out


def _next_power_step(position: int, keys: int, track_open: bool) -> int:
    for steps in range(1, 11 - position):
        if advance(position, steps, keys, track_open).power_gained:
            return steps
    return 0


def _cult_standing(state: GameState) -> dict[str, list[int]]:
    """Per faction: [cult-majority VP now, rank per track (4), steps to the
    next power-granting space per track (4)] (module docstring)."""
    awards = compute_cult_scoring(state)
    out: dict[str, list[int]] = {}
    for name, fs in state.factions.items():
        mine = state.cults[name]
        vp = sum(awards[cult].get(name, 0) for cult in CULTS4)
        ranks = [
            sum(state.cults[other][cult] >= mine[cult] for other in state.factions if other != name)
            for cult in CULTS4
        ]
        steps = [
            _next_power_step(mine[cult], fs.keys, state.cult_10[cult] is None) for cult in CULTS4
        ]
        out[name] = [vp, *ranks, *steps]
    return out


def _usable_power(power: Power) -> int:
    """Power a seat can spend right now: bowl 3 plus everything bowl 2 can
    burn (``Power.burn`` takes two bowl-2 tokens per point)."""
    return power.usable + power.bowl2 // 2


def _spade_economy(state: GameState, name: str) -> list[int]:
    fs = state.factions[name]
    dig = FACTIONS[name].dig.cost[fs.dig_level]
    paid = [(res, amount) for res, amount in dig.items() if amount > 0]
    from_resources = min((resource_amount(fs, res) // amount for res, amount in paid), default=0)
    power = _usable_power(fs.power)
    from_power = max(
        (
            spades
            for act, cost, spades in _SPADE_ACTIONS
            if act not in state.power_actions_taken and power >= cost
        ),
        default=0,
    )
    return [dig.get("W", 0), dig.get("P", 0), from_resources, from_power]


def _land_costs(state: GameState, name: str, hexes: frozenset[str]) -> dict[str, int]:
    """The empty land hexes among ``hexes``, each with the spades this seat
    pays to make it home terrain."""
    home = FACTIONS[name].color
    cost = hooks_for(name).spade_transform_cost
    out: dict[str, int] = {}
    for hex_key in hexes:
        hx = state.hexes[hex_key]
        if hx.building is None and hx.color in COLOR_INDEX:
            out[hex_key] = cost(state, name, hx.color, home)
    return out


def _land_by_spades(state: GameState, name: str, hexes: frozenset[str]) -> list[int]:
    buckets = [0] * (_MAX_SPADES + 1)
    for spades in _land_costs(state, name, hexes).values():
        buckets[spades] += 1
    return buckets


def _neighbours(state: GameState, hexes: frozenset[str]) -> frozenset[str]:
    return frozenset().union(*(directly_adjacent(state, h) for h in hexes)) - hexes


def _upgrade_cost(state: GameState, name: str, new: str, hex_key: str) -> dict[str, int]:
    cost = dict(FACTIONS[name].buildings[new].cost)
    if new == "TP" and not has_leechable_neighbor(state, name, hex_key):
        cost["C"] = cost.get("C", 0) * 2
    return cost


@dataclass(frozen=True)
class _PlanShape:
    """What a seat's own buildings, favors and the bridges fix: the town
    shortfall of the best open cluster, the hexes next to it and next to
    any own structure, and the cluster's upgrades in supply as
    (``_UPGRADES`` index, new building, hex)."""

    needs: list[int]
    cluster_edge: frozenset[str]
    own_edge: frozenset[str]
    upgrades: tuple[tuple[int, str, str], ...]


def _plan_shape(state: GameState, name: str) -> _PlanShape:
    fs = state.factions[name]
    threshold = _town_threshold(fs)
    found = list(zip(open_town_clusters(state, name), open_clusters(state, name), strict=True))
    # clusters come in set order, which varies with PYTHONHASHSEED: break
    # ties on the hexes themselves
    cluster, (power, count) = max(
        found,
        key=lambda c: (*_closeness(c[1], threshold), min(c[0])),
        default=(frozenset(), (0, 0)),
    )
    tracks = FACTIONS[name].buildings
    return _PlanShape(
        needs=[max(0, threshold - power), max(0, _TOWN_STRUCTURES - count)],
        cluster_edge=_neighbours(state, cluster),
        own_edge=_neighbours(state, frozenset().union(*fs.buildings.values())),
        upgrades=tuple(
            (i, new, hex_key)
            for i, (old, new) in enumerate(_UPGRADES)
            if len(fs.buildings.get(new, ())) < tracks[new].max_count
            for hex_key in cluster
            if state.hexes[hex_key].building == old
        ),
    )


@dataclass(frozen=True)
class _PlanGeometry:
    """``_PlanShape`` read against the board: the town shortfall and the
    cluster-edge land buckets, upgrade costs, own-edge land buckets."""

    town: list[int]
    upgrades: tuple[tuple[int, dict[str, int]], ...]
    targets: list[int]


def _plan_geometry(state: GameState, name: str, shape: _PlanShape) -> _PlanGeometry:
    return _PlanGeometry(
        town=shape.needs + _land_by_spades(state, name, shape.cluster_edge),
        upgrades=tuple(
            (i, _upgrade_cost(state, name, new, hex_key)) for i, new, hex_key in shape.upgrades
        ),
        targets=_land_by_spades(state, name, shape.own_edge),
    )


def _affordable_upgrades(state: GameState, name: str, geometry: _PlanGeometry) -> list[int]:
    fs = state.factions[name]
    counts = [0] * len(_UPGRADES)
    for i, cost in geometry.upgrades:
        counts[i] += affordable(fs, cost)
    return counts


def _plan_tile(tile: ScoringTile | None) -> list[int]:
    if tile is None:
        return [0] * PLAN_TILE_DIM
    vp = [max(scored_vp(tile, t, mode) for t in types) for types, mode in _TILE_EVENTS]
    reward = dict(tile.cult_income)
    return (
        vp
        + [int(tile.cult == cult) for cult in _TILE_CULTS]
        + [tile.req]
        + [reward.get(r, 0) for r in _TILE_REWARDS]
    )


def _plan_context(tiles: tuple[ScoringTile, ...], round_: int) -> list[int]:
    current = tiles[round_ - 1] if round_ >= 1 else None
    upcoming = tiles[round_] if round_ < len(tiles) else None
    return _plan_tile(current) + _plan_tile(upcoming) + [len(tiles) - round_]


class _IdentityCache[V]:
    """Values keyed on the identity of immutable engine objects plus
    hashable scalars. Engine objects are never mutated after construction
    (see ``engine.tm.memo``) and each entry pins the objects it keys on, so
    an id cannot be recycled while its entry lives. FIFO eviction."""

    def __init__(self, maxsize: int) -> None:
        self.maxsize = maxsize
        self._table: dict[tuple, tuple[tuple[object, ...], V]] = {}

    def get(self, objs: tuple[object, ...], scalars: tuple, compute: Callable[[], V]) -> V:
        key = (*map(id, objs), *scalars)
        hit = self._table.get(key)
        if hit is not None and all(map(is_, hit[0], objs)):
            return hit[1]
        value = compute()
        if len(self._table) >= self.maxsize:
            del self._table[next(iter(self._table))]
        self._table[key] = (objs, value)
        return value

    def clear(self) -> None:
        self._table.clear()


# ``reachable``/``clusters`` memoise per GameState, which is new at every
# search leaf. The parts below are keyed on exactly what they read, which a
# leaf shares with its parent for every seat (and every part) its move did
# not touch: a convert or a pass leaves the mover's buildings, and so its
# holdings, untouched; only a build changes ``hexes`` and the targets.
_holdings_cache: _IdentityCache[list[int]] = _IdentityCache(8192)
_targets_cache: _IdentityCache[list[int]] = _IdentityCache(8192)
_network_cache: _IdentityCache[int] = _IdentityCache(8192)
_resource_cache: _IdentityCache[int] = _IdentityCache(8192)
_cult_cache: _IdentityCache[dict[str, list[int]]] = _IdentityCache(2048)
_contact_cache: _IdentityCache[dict[str, list[int]]] = _IdentityCache(2048)
_seat_plan_cache: _IdentityCache[tuple[int, ...]] = _IdentityCache(8192)
_spade_cache: _IdentityCache[list[int]] = _IdentityCache(8192)
_shape_cache: _IdentityCache[_PlanShape] = _IdentityCache(8192)
_geometry_cache: _IdentityCache[_PlanGeometry] = _IdentityCache(8192)
_upgrade_cache: _IdentityCache[list[int]] = _IdentityCache(8192)
_plan_context_cache: _IdentityCache[list[int]] = _IdentityCache(64)
_reach_cache: _IdentityCache[frozenset[str]] = _IdentityCache(8192)
_rival_cache: _IdentityCache[dict[str, list[int]]] = _IdentityCache(2048)
_CACHES = (
    _holdings_cache,
    _targets_cache,
    _network_cache,
    _resource_cache,
    _cult_cache,
    _contact_cache,
    _seat_plan_cache,
    _spade_cache,
    _shape_cache,
    _geometry_cache,
    _upgrade_cache,
    _plan_context_cache,
    _reach_cache,
    _rival_cache,
)


def _seat_economy(state: GameState, name: str) -> list[int]:
    fs = state.factions[name]
    founded = state.founded_towns.get(name, ())
    holdings = _holdings_cache.get(
        (fs.buildings, fs.favors, state.bridges, founded),
        (name, fs.bonus),
        lambda: _income(state, name) + _town_progress(state, name) + _supply(state, name),
    )
    targets = _targets_cache.get(
        (fs.buildings, state.bridges, state.hexes),
        (name, fs.bonus, fs.shipping, fs.passed, fs.teleport_level),
        lambda: _expansion_targets(state, name),
    )
    return holdings + targets


def _seat_network_size(state: GameState, name: str) -> int:
    fs = state.factions[name]
    return _network_cache.get(
        (fs.buildings, state.bridges),
        (name, effective_shipping(state, name), fs.teleport_level),
        lambda: network_size(state, name),
    )


@functools.lru_cache(maxsize=4096)
def _network_awards(sizes: tuple[tuple[str, int], ...]) -> dict[str, int]:
    return network_awards(dict(sizes))


def _seat_resource_vp(state: GameState, name: str) -> int:
    # keyed on what the conversion reads, not on ``fs``, which every move
    # of this seat replaces
    fs = state.factions[name]
    return _resource_cache.get(
        (fs.power,), (name, fs.coins, fs.workers, fs.priests), lambda: resource_vp(fs, name)
    )


def clear_caches() -> None:
    """Drop the economy and scoring memo tables (benchmarks and tests)."""
    for cache in _CACHES:
        cache.clear()
    _network_awards.cache_clear()


def _in_place(rows: Sequence[Sequence[int]], width: int) -> list[int]:
    """Slots 0-3 of a section, flat, with absent seats' blocks as zeros."""
    values: list[int] = []
    for row in rows[:_LEGACY_SEATS]:
        values += row
    return values + [0] * (width * max(0, _LEGACY_SEATS - len(rows)))


def _pools(state: GameState) -> list[int]:
    return [state.towns_pool.get(t, 0) for t in _TOWN_IDS] + [
        state.favors_pool.get(t, 0) for t in _FAV_IDS
    ]


def _scoring(state: GameState, order: tuple[str, ...]) -> list[list[int]]:
    sizes = {name: _seat_network_size(state, name) for name in state.factions}
    network_vp = _network_awards(tuple(sizes.items()))
    keys = tuple(fs.keys for fs in state.factions.values())
    cults = _cult_cache.get((state.cults, state.cult_10), keys, lambda: _cult_standing(state))
    contact = _contact_cache.get((state.hexes, state.bridges), (), lambda: _contact(state))
    rows: list[list[int]] = []
    for name in order:
        cult_vp, *standing = cults[name]
        rows.append([
            sizes[name], network_vp.get(name, 0), cult_vp, _seat_resource_vp(state, name),
            *standing, *contact[name],
        ])
    return rows


def _seat_shape(state: GameState, name: str) -> _PlanShape:
    # an opponent's build changes ``hexes`` but not this seat's shape
    fs = state.factions[name]
    return _shape_cache.get(
        (fs.buildings, fs.favors, state.bridges, state.founded_towns.get(name, ())),
        (name,),
        lambda: _plan_shape(state, name),
    )


def _seat_plan_parts(state: GameState, name: str) -> tuple[int, ...]:
    fs = state.factions[name]
    spades = _spade_cache.get(
        (fs.power, state.power_actions_taken),
        (name, fs.dig_level, fs.workers, fs.priests),
        lambda: _spade_economy(state, name),
    )
    shape = _seat_shape(state, name)
    geometry = _geometry_cache.get(
        (shape, state.hexes), (name,), lambda: _plan_geometry(state, name, shape)
    )
    upgrades = _upgrade_cache.get(
        (geometry,),
        (fs.coins, fs.workers, fs.priests),
        lambda: _affordable_upgrades(state, name, geometry),
    )
    return (*spades, *geometry.town, *upgrades, *geometry.targets)


def _seat_plan(state: GameState, name: str) -> tuple[int, ...]:
    # a leaf shares every seat but the mover's FactionState with its parent
    fs = state.factions[name]
    return _seat_plan_cache.get(
        (fs, state.hexes, state.bridges, state.power_actions_taken, state.founded_towns),
        (name,),
        lambda: _seat_plan_parts(state, name),
    )


def _plan_tiles(state: GameState) -> list[int]:
    tiles = state.setup.score_tiles
    return _plan_context_cache.get(
        (tiles,), (state.round,), lambda: _plan_context(tiles, state.round)
    )


def _seat_reach(state: GameState, name: str) -> frozenset[str]:
    # keyed without ``hexes``: an opponent's build or a transform leaves it
    fs = state.factions[name]
    return _reach_cache.get(
        (fs.buildings, state.bridges),
        (name, effective_shipping(state, name), fs.teleport_level),
        lambda: reachable(state, name),
    )


def _rival_board(state: GameState) -> dict[str, list[int]]:
    """Per faction: [leech power offered by opponent dwellings within one
    spade of their reach, hexes offering it, contested land at this seat's
    spade cost 0, 1, 2+, contested land next to its best open cluster,
    opponents' cluster-edge land it reaches within one spade] (module
    docstring)."""
    names = tuple(state.factions)
    land = {name: _land_costs(state, name, _seat_reach(state, name)) for name in names}
    cheap = {name: frozenset(h for h, c in land[name].items() if c <= 1) for name in names}
    shapes = {name: _seat_shape(state, name) for name in names}
    live = [name for name in names if not state.factions[name].dropped]
    out: dict[str, list[int]] = {}
    for name in names:
        rivals = [other for other in live if other != name]
        color = FACTIONS[name].color
        leech_power = leech_hexes = 0
        for hex_key in shapes[name].own_edge:
            builder = next((other for other in rivals if hex_key in cheap[other]), None)
            if builder is None:
                continue
            offered = _raw_leech_by_color(state, builder, hex_key).get(color, 0)
            if offered:
                leech_power += offered
                leech_hexes += 1
        theirs = frozenset().union(*(land[other] for other in rivals))
        contested = {h: c for h, c in land[name].items() if h in theirs}
        buckets = [0] * (_CONTEST_SPADES + 1)
        for spades in contested.values():
            buckets[min(spades, _CONTEST_SPADES)] += 1
        at_cluster = len(shapes[name].cluster_edge.intersection(contested))
        their_edges = frozenset().union(*(shapes[other].cluster_edge for other in rivals))
        out[name] = [leech_power, leech_hexes, *buckets, at_cluster, len(cheap[name] & their_edges)]
    return out


def _rivals(state: GameState, order: tuple[str, ...]) -> tuple[list[list[int]], list[int]]:
    """(per-seat rows in ``order``, the bonus-coin and power-action context)."""
    factions = state.factions
    board = _rival_cache.get(
        (
            state.hexes,
            state.bridges,
            state.founded_towns,
            *(fs.buildings for fs in factions.values()),
            *(fs.favors for fs in factions.values()),
        ),
        (
            state.setup.factions,
            state.round == 0,
            *(
                (effective_shipping(state, n), fs.teleport_level, fs.dropped)
                for n, fs in factions.items()
            ),
        ),
        lambda: _rival_board(state),
    )
    rows = []
    for name in order:
        power = factions[name].power
        rows.append([_usable_power(power), power.gainable(), *board[name]])
    held = {fs.bonus for fs in factions.values()}
    pool = state.setup.bonus_tiles
    context = [
        state.bonus_coins.get(t, 0) if t in pool and t not in held else 0 for t in _BON_IDS
    ]
    bidders = [
        _usable_power(fs.power)
        for name, fs in factions.items()
        if name != order[0] and not fs.passed and not fs.dropped
    ]
    context += [
        0
        if act in state.power_actions_taken
        else sum(p >= POWER_ACTIONS[act].cost_power for p in bidders)
        for act in _ACT_IDS
    ]
    return rows, context


def encode_state(state: GameState, faction: str) -> StateEncoding:
    order = _seat_order(state, faction)
    setup = state.setup
    # Read-only shared array: consumers copy (astype/np.stack) before use.
    planes = _hex_planes(state.hexes, faction, setup.factions, setup.board)

    g = np.zeros(GLOBAL_DIM, dtype=np.int16)
    active = state.turn_order[state.active_index] if state.turn_order else None
    for seat, name in enumerate(order):
        fs = state.factions[name]
        base = _SEAT_STARTS[seat]
        g[base + FACTION_INDEX[name]] = 1
        g[base + _RES_OFFSET : base + _RES_OFFSET + _N_RES] = (
            fs.coins, fs.workers, fs.priests, fs.priest_pool, fs.vp
        )
        g[base + _BOWLS_OFFSET : base + _BOWLS_OFFSET + 3] = (
            fs.power.bowl1, fs.power.bowl2, fs.power.bowl3
        )
        g[base + _TRACKS_OFFSET : base + _TRACKS_OFFSET + 2] = (fs.shipping, fs.dig_level)
        g[base + _SPADES_OFFSET : base + _SPADES_OFFSET + 2] = (
            fs.spades_available, fs.extra_actions
        )
        g[base + _FLAGS_OFFSET] = int(fs.passed)
        g[base + _FLAGS_OFFSET + 1] = int(name == active)
        for cult in CULTS4:
            g[base + _CULTS_OFFSET + CULT_INDEX[cult]] = state.cults[name][cult]
        g[base + _KEYS_OFFSET] = fs.keys
        g[base + _KEYS_OFFSET + 1] = fs.bridges_built
        if fs.bonus is not None:
            g[base + _BON_OFFSET + _BON_INDEX[fs.bonus]] = 1
        for fav in fs.favors:
            g[base + _FAV_OFFSET + _FAV_INDEX[fav]] += 1
        g[base + _TOWNS_OFFSET] = len(fs.towns)

    g[_CTX_ROUND + state.round] = 1
    g[_CTX_PHASE + _PHASE_INDEX[state.phase]] = 1
    for r, tile in enumerate(state.setup.score_tiles):
        base = _CTX_SCORE + r * _SCORE_TILE_DIM
        if tile.cult in CULT_INDEX:
            g[base + CULT_INDEX[tile.cult]] = 1
        else:  # CULT_P (temple-scoring-tile)
            g[base + len(CULTS4)] = 1
        g[base + len(CULTS4) + 1] = tile.req
    for bon in state.setup.bonus_tiles:
        g[_CTX_BON_POOL + _BON_INDEX[bon]] = 1
    for act in state.power_actions_taken:
        # ACT1..ACT6 only; faction specials tracked per-faction via actions_used
        if act.startswith("ACT") and act[3:].isdigit():
            g[_CTX_ACTS + int(act[3:]) - 1] = 1
    g[_CTX_PENDING] = len(state.pending)
    economy = [_seat_economy(state, name) for name in order]
    scoring = _scoring(state, order)
    derived = (
        _in_place(economy, ECON_SEAT_BLOCK) + _pools(state) + _in_place(scoring, SCORE_SEAT_BLOCK)
    )
    g[_ECON_BASE:_CTX_SCORE_IDS] = np.clip(derived, _INT16.min, _INT16.max)
    for r, tile in enumerate(state.setup.score_tiles):
        g[_CTX_SCORE_IDS + r * len(SCORE_TILES) + _SCORE_TILE_INDEX[_score_tile_key(tile)]] = 1
    plan = [_seat_plan(state, name) for name in order]
    g[_PLAN_BASE:_RIVAL_BASE] = _in_place(plan, PLAN_SEAT_BLOCK) + _plan_tiles(state)
    rivals, rival_context = _rivals(state, order)
    g[_RIVAL_BASE:GLOBAL_DIM_V5] = _in_place(rivals, RIVAL_SEAT_BLOCK) + rival_context

    if len(order) > _LEGACY_SEATS:
        fifth = _LEGACY_SEATS
        g[_FIFTH_ECON:_FIFTH_PLAN] = np.clip(
            [*economy[fifth], *scoring[fifth]], _INT16.min, _INT16.max
        )
        g[_FIFTH_PLAN:SEAT_MASK] = [*plan[fifth], *rivals[fifth]]
    g[SEAT_MASK : SEAT_MASK + len(order)] = 1
    g[_PLAYER_COUNT + PLAYER_COUNTS.index(len(order))] = 1

    return StateEncoding(hex_planes=planes, globals=g)
