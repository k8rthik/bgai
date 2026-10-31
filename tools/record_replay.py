"""Record one arena game decision by decision, for the replay viewer.

Plays the yardstick's table ``--table`` (``tools/human_standing.py``: all
four seats held by one MCTS agent, setup drawn by ``table_setup_rng(1, T)``)
through the same loop as ``bgai.arena.sim.run_game``, and writes a JSON
file holding, for every decision the driver asks for: the position, every
candidate move with the root's prior, visit count and own-seat Q (when the
agent searched), the chosen move, and the VP right after it resolved.

    .venv/bin/python tools/record_replay.py --table 84 --out data/replays/table84.json

After recording, the same setup is replayed through ``run_game`` and the
final VPs must match (``--no-check`` skips that second game).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from bgai.agents.mcts import MCTSAgent
from bgai.arena.driver import SimState, advance, decision, new_game
from bgai.arena.series import table_setup_rng
from bgai.arena.setups import sample_setup
from bgai.arena.sim import run_game
from bgai.data.ledger_parser import ParsedCommand
from bgai.engine.tm.board import RIVER, base_board
from bgai.engine.tm.factions_data import CULTS, FACTION_SPECIAL_ACTIONS, FACTIONS
from bgai.engine.tm.income import faction_income
from bgai.engine.tm.legal import pending_answer_moves
from bgai.engine.tm.replay import _COMMAND_FIELDS
from bgai.engine.tm.setup import GameSetup
from bgai.engine.tm.state import GameState, Phase
from bgai.engine.tm.tiles import (
    BONUS_TILES,
    FAVOR_TILES,
    POWER_ACTIONS,
    SCORE_TILES,
    TOWN_TILES,
    ScoringTile,
)

STANDING_SEED = 1
GAMES_META = Path("data/datasets/games_meta.parquet")
DEFAULT_CHECKPOINTS = (
    Path("data/checkpoints/arch/base_v4mu26_cos_240k_s11/best.pt"),
    Path("data/checkpoints/arch/base_v3mu26_cos_240k_s11/best.pt"),
)
BUILDING_NAMES = {
    "D": "dwelling",
    "TP": "trading post",
    "TE": "temple",
    "SH": "stronghold",
    "SA": "sanctuary",
}
GAIN_LABELS: dict[str, str | None] = {
    "C": "C",
    "W": "W",
    "P": "P",
    "PW": "PW",
    "VP": "VP",
    "KEY": "key",
    "SPADE": "spade",
    "BRIDGE": "bridge",
    "CULT": "cult step",
    "FIRE": "FIRE",
    "WATER": "WATER",
    "EARTH": "EARTH",
    "AIR": "AIR",
    "GAIN_ACTION": "actions",
    "FREE_TF": "free transform",
    "FREE_TP": "free trading post",
    "FREE_D": "free dwelling",
    "GAIN_SHIP": "shipping",
    "ship": "shipping",
    "carpet_range": "range",
    "CULTS_ON_SAME_TRACK": None,
    "TF_NEED_HEX_ADJACENCY": None,
    "TELEPORT_NO_TF": None,
}
ACTION_GAINS: dict[str, Mapping[str, int]] = {
    **{name: a.gain for name, a in POWER_ACTIONS.items()},
    **{name: a["gain"] for name, a in FACTION_SPECIAL_ACTIONS.items()},
    **{name: t.special_action for name, t in BONUS_TILES.items() if t.special_action},
    **{name: t.special_action for name, t in FAVOR_TILES.items() if t.special_action},
}


# -- tile texts -----------------------------------------------------------


def _gains(mapping: Mapping[str, int]) -> str:
    return " ".join(
        f"+{n} {GAIN_LABELS.get(k, k)}" for k, n in mapping.items() if GAIN_LABELS.get(k, k)
    )


def score_tile_id(tile: ScoringTile) -> str:
    def shape(t: ScoringTile) -> tuple:
        return (t.cult, t.req, t.vp_mode, t.vp, t.cult_income)

    return next(name for name, ref in SCORE_TILES.items() if shape(ref) == shape(tile))


def score_tile_text(name: str) -> str:
    tile = SCORE_TILES[name]
    return f"{tile.vp_display} | {tile.income_display}"


def bonus_tile_text(name: str) -> str:
    tile = BONUS_TILES[name]
    parts = [_gains(tile.income)]
    if tile.special_action:
        parts.append(f"action {_gains(tile.special_action)}")
    if tile.pass_vp:
        parts.append("pass " + ", ".join(f"{k} x{n}" for k, n in tile.pass_vp))
    if tile.passive:
        parts.append(_gains(tile.passive))
    return " | ".join(parts)


def favor_tile_text(name: str) -> str:
    tile = FAVOR_TILES[name]
    parts = [f"+{tile.steps} {tile.cult}"]
    if tile.income:
        parts.append(f"income {_gains(tile.income)}")
    if tile.special_action:
        parts.append(f"action {_gains(tile.special_action)}")
    if tile.passive.get("TOWN_SIZE"):
        parts.append("town power 6")
    if tile.vp:
        parts.append(", ".join(f"{k} >> {n}" for k, n in tile.vp.items()))
    if tile.pass_vp:
        parts.append(
            ", ".join(f"pass {k} {'/'.join(map(str, v[1:]))}" for k, v in tile.pass_vp.items())
        )
    return " | ".join(parts)


def town_tile_text(name: str) -> str:
    tile = TOWN_TILES[name]
    return f"{tile.vp} VP {_gains(tile.gain)}"


# -- moves ----------------------------------------------------------------


def move_string(cmd: ParsedCommand) -> str:
    """The repo's ``verb field=value`` rendering (``replay._reconstruct_raw``):
    total over every verb and unique per candidate, unlike the parse-back
    ``mcp.render.render_command``, which has no form for bookkeeping verbs."""
    fields = [f"{k}={getattr(cmd, k)}" for k in _COMMAND_FIELDS if getattr(cmd, k) is not None]
    return " ".join([cmd.verb, *fields])


def _tile_label(tile: str) -> str:
    for prefix, text in (
        ("BON", bonus_tile_text),
        ("FAV", favor_tile_text),
        ("TW", town_tile_text),
    ):
        if tile.startswith(prefix):
            return f"{tile} ({text(tile)})"
    return tile


def _action_label(tile: str) -> str:
    return f"{tile} ({_gains(ACTION_GAINS[tile])})" if tile in ACTION_GAINS else tile


MOVE_TEXT: dict[str, Callable[[ParsedCommand], str]] = {
    "build": lambda m: f"Build dwelling on {m.loc}",
    "upgrade": lambda m: f"Upgrade {m.loc} to {BUILDING_NAMES.get(m.building, m.building)}",
    "transform": lambda m: f"Transform {m.loc}" + (f" to {m.color}" if m.color else " to home"),
    "dig": lambda m: f"Dig {m.n1} spade(s)" + (f" on {m.loc}" if m.loc else ""),
    "send": lambda m: f"Send priest to {m.cult}" + (f" for {m.n1}" if m.n1 else ""),
    "action": lambda m: f"Action {_action_label(m.tile)}",
    "pass": lambda m: f"Pass, take {_tile_label(m.tile)}" if m.tile else "Pass",
    "leech": lambda m: f"Leech {m.n1} from {m.target}",
    "decline": lambda m: f"Decline power from {m.target}",
    "convert": lambda m: f"Convert {m.n1} {m.res1} to {m.n2} {m.res2}",
    "burn": lambda m: f"Burn {m.n1} power",
    "advance": lambda m: {"ship": "Advance shipping", "dig": "Advance digging"}.get(
        m.reason, f"Advance {m.reason}"
    ),
    "bridge": lambda m: f"Bridge {m.loc}-{m.loc2}",
    "connect": lambda m: f"Connect {m.loc}" + (f"-{m.loc2}" if m.loc2 else ""),
    "gain_favor": lambda m: f"Take {_tile_label(m.tile)}",
    "gain_town": lambda m: f"Take {_tile_label(m.tile)}",
    "gain_cult": lambda m: f"+{m.n1 or 1} {m.cult}",
    "lose_cult": lambda m: f"-{m.n1 or 1} {m.cult}",
    "lose_spade": lambda m: f"Forfeit {m.n1 or 1} spade(s)",
    "lose_marker": lambda m: f"Give up {m.reason}",
    "done": lambda m: "End turn",
    "cultist_leech_bonus": lambda m: "Cultists leech bonus",
}


def move_text(cmd: ParsedCommand) -> str:
    render = MOVE_TEXT.get(cmd.verb)
    return render(cmd) if render else move_string(cmd)


# -- positions ------------------------------------------------------------


def decision_kind(sim: SimState) -> str:
    """What the driver is asking, in ``driver.decision``'s own precedence:
    a blocking pending answer, a setup placement, a spade window, else the
    ordinary actions turn."""
    game = sim.game
    for pending in game.pending:
        if pending_answer_moves(game, pending.faction):
            return pending.kind
    if game.phase == Phase.SETUP_DWELLINGS:
        return "setup_dwelling"
    if game.phase == Phase.SETUP_BONUS:
        return "setup_bonus"
    if game.phase in (Phase.INCOME, Phase.CLEANUP):
        return "spade"
    return "action"


def _terrain(color: str) -> str:
    return "river" if color == RIVER else color


def board_json() -> list[dict]:
    board = base_board()
    return [
        {
            "key": h.key,
            "row": h.row,
            "col": h.col,
            "terrain": _terrain(h.color),
            "adj": sorted(board.adjacent[h.key]),
        }
        for h in board.hexes.values()
    ]


def _income(game: GameState, faction: str) -> dict[str, int]:
    total = dict.fromkeys(("C", "W", "P", "PW"), 0)
    for bucket in faction_income(game.factions[faction], FACTIONS[faction]).values():
        for resource, amount in bucket.items():
            total[resource] += amount
    return total


def _faction_json(game: GameState, faction: str) -> dict:
    fs = game.factions[faction]
    return {
        "vp": fs.vp,
        "c": fs.coins,
        "w": fs.workers,
        "p": fs.priests,
        "pw": [fs.power.bowl1, fs.power.bowl2, fs.power.bowl3],
        "shipping": fs.shipping,
        "dig": fs.dig_level,
        "cults": {c: game.cults[faction][c] for c in CULTS},
        "keys": fs.keys,
        "bonus": fs.bonus,
        "favors": list(fs.favors),
        "towns": list(fs.towns),
        "passed": fs.passed,
        "income": _income(game, faction),
    }


def state_json(game: GameState, bridge_owner: Mapping[frozenset[str], str]) -> dict:
    base = base_board().hexes
    hexes = {
        key: {"terrain": _terrain(hx.color), "building": hx.building, "owner": hx.owner}
        for key, hx in game.hexes.items()
        if hx.color != base[key].color or hx.building is not None
    }
    return {
        "hexes": hexes,
        "bridges": [[*sorted(b), bridge_owner.get(b)] for b in sorted(game.bridges, key=sorted)],
        "factions": {f: _faction_json(game, f) for f in game.setup.factions},
        "bonus_coins": dict(game.bonus_coins),
        "favors_left": dict(game.favors_pool),
        "towns_left": dict(game.towns_pool),
        "actions_taken": sorted(game.power_actions_taken),
    }


# -- the game -------------------------------------------------------------


def _vps(game: GameState) -> dict[str, int]:
    return {f: game.factions[f].vp for f in game.setup.factions}


def _searched_choice(
    agent: MCTSAgent,
    sim: SimState,
    faction: str,
    offer: tuple[ParsedCommand, ...],
    rng: random.Random,
) -> tuple[int, list[dict]]:
    """Search once, read the root, and let ``choose_sim`` pick from that
    same root (its own ``search`` call is short-circuited to the finished
    root, so the pick costs no extra simulations and perturbs nothing)."""
    root = agent.search(sim)
    assert root is not None
    agent.search = lambda _sim: root  # type: ignore[method-assign]
    try:
        choice = agent.choose_sim(sim, faction, offer, rng)
    finally:
        del agent.search
    chosen = offer.index(choice)
    expected = int(np.argmax(root.visits)) if root.total_visits else int(np.argmax(root.priors))
    assert chosen == expected, f"choose_sim picked {chosen}, argmax visits is {expected}"
    q = root.action_value[:, root.seat]
    candidates = [
        {
            "move": move_string(m),
            "text": move_text(m),
            "prior": round(float(root.priors[i]), 4),
            "visits": int(root.visits[i]),
            "q": round(float(q[i] / root.visits[i]), 4) if root.visits[i] else None,
        }
        for i, m in enumerate(offer)
    ]
    return chosen, candidates


@dataclass(frozen=True)
class Recording:
    steps: list[dict]
    final: GameState
    final_state: dict


def record_game(
    setup: GameSetup,
    agent: MCTSAgent,
    rng: random.Random,
    log_every: int = 0,
) -> Recording:
    """Every decision of one game, all seats played by ``agent``, through
    ``run_game``'s loop. Returns the steps and the finished position."""
    sim = new_game(setup)
    bridge_owner: dict[frozenset[str], str] = {}
    steps: list[dict] = []
    started = time.time()
    while (pending := decision(sim)) is not None:
        faction, offer = pending
        step = {
            "i": len(steps),
            "round": sim.game.round,
            "phase": sim.game.phase.value,
            "faction": faction,
            "kind": decision_kind(sim),
            "state": state_json(sim.game, bridge_owner),
        }
        if len(offer) > 1:
            chosen, candidates = _searched_choice(agent, sim, faction, offer, rng)
        else:
            chosen = 0
            candidates = [
                {
                    "move": move_string(offer[0]),
                    "text": move_text(offer[0]),
                    "prior": None,
                    "visits": None,
                    "q": None,
                }
            ]
        before = sim.game.bridges
        sim = advance(sim, offer[chosen])
        bridge_owner.update(dict.fromkeys(sim.game.bridges - before, faction))
        steps.append(
            {
                **step,
                "candidates": candidates,
                "chosen": chosen,
                "searched": len(offer) > 1,
                "vp_after": _vps(sim.game),
            }
        )
        if log_every and len(steps) % log_every == 0:
            print(
                f"  {len(steps)} decisions, round {sim.game.round}, {time.time() - started:.0f}s",
                flush=True,
            )
    return Recording(steps, sim.game, state_json(sim.game, bridge_owner))


def human_final_vp(game_id: str, path: Path = GAMES_META) -> dict[str, int] | None:
    meta = pl.read_parquet(path, columns=["game_id", "final_vp"]).filter(
        pl.col("game_id") == game_id
    )
    return json.loads(meta["final_vp"][0]) if meta.height else None


def replay_json(
    setup: GameSetup,
    recording: Recording,
    *,
    table: int,
    checkpoint: str,
    sims: int,
) -> dict:
    final = recording.final
    score_ids = [score_tile_id(t) for t in setup.score_tiles]
    return {
        "meta": {
            "game_id": setup.game_id,
            "table": table,
            "checkpoint": checkpoint,
            "sims": sims,
            "seats": list(setup.factions),
            "colors": {f: FACTIONS[f].color for f in setup.factions},
            "score_tiles": score_ids,
            "score_tile_text": {t: score_tile_text(t) for t in dict.fromkeys(score_ids)},
            "bonus_tiles": list(setup.bonus_tiles),
            "bonus_tile_text": {t: bonus_tile_text(t) for t in setup.bonus_tiles},
            "favor_tile_text": {t: favor_tile_text(t) for t in FAVOR_TILES},
            "town_tile_text": {t: town_tile_text(t) for t in final.towns_pool},
            "final_vp": _vps(final),
            "human_final_vp": human_final_vp(setup.game_id),
        },
        "board": board_json(),
        "steps": recording.steps,
        "final_state": recording.final_state,
    }


def _default_checkpoint() -> Path:
    return next((p for p in DEFAULT_CHECKPOINTS if p.exists()), DEFAULT_CHECKPOINTS[0])


def _agent(checkpoint: Path, sims: int) -> MCTSAgent:
    # the yardstick's agent spec (data/standing/*.json "agent")
    return MCTSAgent(checkpoint, simulations=sims, top_k=8, max_depth=48, leaf_batch=16, c_puct=2.5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=_default_checkpoint())
    parser.add_argument("--table", type=int, default=84)
    parser.add_argument("--sims", type=int, default=512)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--no-check", action="store_true", help="skip replaying the setup through run_game"
    )
    args = parser.parse_args()

    setup = sample_setup(table_setup_rng(STANDING_SEED, args.table))
    game_rng = lambda: random.Random(f"{STANDING_SEED}:{args.table}")  # noqa: E731
    print(f"table {args.table}: {setup.game_id} {list(setup.factions)}", flush=True)
    recording = record_game(setup, _agent(args.checkpoint, args.sims), game_rng(), log_every=50)
    steps = recording.steps
    payload = replay_json(
        setup, recording, table=args.table, checkpoint=str(args.checkpoint), sims=args.sims
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, separators=(",", ":")))
    searched = sum(s["searched"] for s in steps)
    size_mb = args.out.stat().st_size / 1e6
    print(f"wrote {args.out}: {len(steps)} steps ({searched} searched), {size_mb:.2f} MB")
    print(f"recorded final VP {payload['meta']['final_vp']}")
    if args.no_check:
        return
    fresh = _agent(args.checkpoint, args.sims)
    result = run_game(setup, dict.fromkeys(setup.factions, fresh), game_rng())
    print(f"run_game final VP {dict(result.vps)} error={result.error}")
    if dict(result.vps) != payload["meta"]["final_vp"]:
        raise SystemExit("REPRODUCTION FAILED: recorded game diverged from run_game")
    print("reproduction check: recorded final VP == run_game final VP")


if __name__ == "__main__":
    main()
