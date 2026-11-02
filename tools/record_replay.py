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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from bgai.agents.mcts import MCTSAgent
from bgai.arena.driver import SimState, advance, decision, new_game
from bgai.arena.series import table_setup_rng
from bgai.arena.setups import sample_setup
from bgai.arena.sim import run_game
from bgai.arena.snapshot import (
    board_json,
    decision_kind,
    move_string,
    move_text,
    setup_json,
    state_json,
    vps,
)
from bgai.data.ledger_parser import ParsedCommand
from bgai.engine.tm.setup import GameSetup
from bgai.engine.tm.state import GameState

STANDING_SEED = 1
GAMES_META = Path("data/datasets/games_meta.parquet")
DEFAULT_CHECKPOINTS = (
    Path("data/checkpoints/arch/base_v4mu26_cos_240k_s11/best.pt"),
    Path("data/checkpoints/arch/base_v3mu26_cos_240k_s11/best.pt"),
)
# -- the game -------------------------------------------------------------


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
                "vp_after": vps(sim.game),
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
    return {
        "meta": {
            "game_id": setup.game_id,
            "table": table,
            "checkpoint": checkpoint,
            "sims": sims,
            **setup_json(setup, final.towns_pool),
            "final_vp": vps(final),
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
