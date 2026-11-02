"""Rest-of-game VP targets for imitation records, split by source.

For a decision record (the pre-decision state, so the chosen move's own VP
counts as still to come), per mover-relative seat:

    score_tile  VP the seat will still earn from round scoring tiles
                (D/TP/TE/SH+SA builds, spades, towns founded under a TOWN
                tile; ``vp_sources.score_tile_vp``)
    town        VP it will still earn from town tiles, faction TOWN
                passive included (``vp_sources.town_vp``)
    total       final VP minus current VP (every source, leech losses too)

``VpLedger`` watches every ``apply()`` of a replay (``replay_game``'s
``on_apply``) and keeps per-faction running sums. A record snapshots the
sums when it is taken; to-come is the end-of-game sum minus the snapshot.

The rest of the VP ("other": pass bonuses, track advances, favors, leech,
endgame scoring, ...) is summed independently from the observed VP
changes, so ``score_tile + town + other == final - current`` is a real
check: it fails if a VP change escapes the ledger or the replay's final VP
disagrees with ``games_meta``. ``targets`` raises on any violation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bgai.data.ledger_parser import ParsedCommand
from bgai.engine.tm.state import GameState
from bgai.engine.tm.vp_sources import score_tile_vp, town_vp

SOURCES = ("score_tile", "town", "total")
VP_TO_COME_SCALE = np.array([50.0, 40.0, 150.0], dtype=np.float32)
"""Divisors (in ``SOURCES`` order) that put each target in ~[0, 1]. Measured
on 400 corpus games (149,770 records), from the first decision: score_tile
p99 44 / max 59, town p99 36 / max 44, total p99 144 / max 156 (150 is
also the self-play aux head's final-VP divisor)."""


@dataclass(frozen=True)
class VpSnapshot:
    vp: dict[str, int]
    score_tile: dict[str, int]
    town: dict[str, int]
    other: dict[str, int]


class VpLedger:
    """Running per-faction VP sums by source; starts at the first state it sees."""

    def __init__(self) -> None:
        self.factions: tuple[str, ...] = ()
        self.score_tile: dict[str, int] = {}
        self.town: dict[str, int] = {}
        self.other: dict[str, int] = {}
        self.vp: dict[str, int] = {}
        self.towns: dict[str, int] = {}
        """Town count per faction in the latest state seen (final after the replay)."""

    def _observe(self, state: GameState) -> None:
        self.vp = {f: state.factions[f].vp for f in self.factions}
        self.towns = {f: len(state.factions[f].towns) for f in self.factions}

    def _catch_up(self, state: GameState) -> None:
        """VP that changed outside ``apply()`` (round flow) is "other"."""
        if not self.factions:
            self.factions = tuple(state.setup.factions)
            for sums in (self.score_tile, self.town, self.other):
                sums.update(dict.fromkeys(self.factions, 0))
            self._observe(state)
        for f in self.factions:
            self.other[f] += state.factions[f].vp - self.vp[f]
        self._observe(state)

    def on_apply(
        self, pre: GameState, faction: str, cmd: ParsedCommand, post: GameState,
        oracle_cult: str | None,
    ) -> None:
        self._catch_up(pre)
        tile = score_tile_vp(pre, faction, cmd, post, oracle_cult)
        town = town_vp(pre, post)
        for f in self.factions:
            delta = post.factions[f].vp - pre.factions[f].vp
            self.score_tile[f] += tile.get(f, 0)
            self.town[f] += town.get(f, 0)
            self.other[f] += delta - tile.get(f, 0) - town.get(f, 0)
        self._observe(post)

    def snapshot(self, state: GameState) -> VpSnapshot:
        self._catch_up(state)
        return VpSnapshot(dict(self.vp), dict(self.score_tile), dict(self.town), dict(self.other))

    def targets(
        self, snap: VpSnapshot, order: tuple[str, ...], final_vp: dict[str, int]
    ) -> np.ndarray:
        """``(4, 3)`` int16: ``order``'s seats x ``SOURCES`` to come after ``snap``.

        Raises ``ValueError`` when the invariant fails for any seat."""
        rows = []
        for f in order:
            tile = self.score_tile[f] - snap.score_tile[f]
            town = self.town[f] - snap.town[f]
            other = self.other[f] - snap.other[f]
            total = final_vp[f] - snap.vp[f]
            if tile + town + other != total or tile < 0 or town < 0:
                raise ValueError(
                    f"{f}: score_tile {tile} + town {town} + other {other} != "
                    f"final {final_vp[f]} - current {snap.vp[f]}"
                )
            rows.append((tile, town, total))
        return np.array(rows, dtype=np.int16)
