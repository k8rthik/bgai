# Playing Terra Mystica in a browser

The engine runs in the page under Pyodide. The page owns the clock and the
seats; the Python side holds one game and answers calls. Which model plays
the other seats is decided by the page, one decision at a time, through a
single message: the **opponent request**.

```
page (JS harness)
  ├─ bgai.web.api        in Pyodide: the game, the view, the candidates
  ├─ builtin agent       in Pyodide: api.builtin_choose("greedy") -> index
  └─ remote model        POST <url>/choose  opponent request -> {"index": n}
```

Code: `src/bgai/web/api.py` (session), `src/bgai/play/table.py` (the
immutable table), `src/bgai/play/opponent.py` (the request and its
validation), `tools/opponent_server.py` (reference remote opponent),
`tools/build_web_bundle.py` (the bundle), `tools/web_smoke.mjs` (a full
game under Pyodide in node).

## The bundle

```
cd <checkout that has data/>          # the setups are drawn from the corpus
uv run python tools/build_web_bundle.py --out DIR [--setups 300] [--seed 0]
```

| file | what it is |
| --- | --- |
| `bgai-engine.zip` | The import closure of `bgai.web.api`, computed, not listed by hand. Pure Python, standard library only. Put the zip itself on `sys.path`. Byte-for-byte reproducible from the same sources. |
| `setups.json` | N distinct 4-player base-map tables in the setup JSON shape below, ids `s000`… No source game id is carried. |
| `manifest.json` | `{"protocol": 1, "engine": "<id>", "setups": N, "builtins": [{"id", "label"}], "python": ">=3.12"}` |

`engine` is the first 12 hex digits of the zip's sha256. Inside the zip,
`api.engine_id()` computes the same value from the archive it was imported
from, so it cannot drift from the manifest. From a source tree it is `"dev"`.
Unpacking the zip instead of importing from it also yields `"dev"`.

Check a bundle end to end (pyodide is not a repo dependency; install it
anywhere and pass its folder):

```
node tools/web_smoke.mjs DIR <path to node_modules/pyodide>
```

## Loading it in a page

```js
const py = await loadPyodide();
py.FS.writeFile("/bgai-engine.zip", new Uint8Array(await (await fetch("bgai-engine.zip")).arrayBuffer()));
py.runPython(`import sys; sys.path.insert(0, "/bgai-engine.zip")`);
const api = py.pyimport("bgai.web.api");

const call = (name, ...args) => {
  const reply = JSON.parse(api.call_json(name, JSON.stringify(args)));
  if (!reply.ok) throw new Error(reply.error);   // reply.status is an HTTP-style code
  return reply.result;
};
call("load_setups", await (await fetch("setups.json")).json());
let view = call("new_game", null, "watch");
```

In a worker, load Pyodide with `await import(".../pyodide.mjs")` from a module
worker (`new Worker(url, {type: "module"})`): Pyodide 314 refuses classic
workers and `importScripts`.

Use `call_json`. Calling `api.play(...)` directly also works, but arguments
then need `py.toPy`, results need `.toJs({dict_converter: Object.fromEntries})`,
and a JS `null` arrives in Python as Pyodide's `JsNull`, not `None`.
`call_json(name, args_json)` returns `{"ok": true, "result": ...}` or, for a
request the game refuses, `{"ok": false, "error": "<message>", "status": 400|409}`.
Anything else that goes wrong is a bug and surfaces as a `PythonError`.

Measured in node 26 with pyodide 314.0.8 (Python 3.14) on an M-series
laptop: runtime start 1.3-1.5 s, engine import 0.21 s, 300 setups 8 ms, a
whole 148-decision game with the greedy builtin 0.17 s, worst single call
10 ms. The engine is not the slow part; a worker keeps the 1-2 s runtime
start off the page's main thread.

## API

All take and return JSON values. One game at a time.

| call | returns | notes |
| --- | --- | --- |
| `load_setups(setups)` | count | Replaces the tables games are dealt from. |
| `preview(seed)` | `{seed, game_id, seats, colors, score_tiles, ...}` | The table `new_game(seed, ...)` would deal. |
| `new_game(seed, seat)` | view | `seed` null = random. `seat`: faction name, seat index, `"watch"`, or null for seat 0. |
| `view()` | view | |
| `play(index, version)` | view | Plays candidate `index` for whoever is pending, human or bot. The page decides who may call it. `version` null skips the stale check. |
| `undo()` | view | Back to the human's previous decision (bot moves since are discarded). |
| `opponent_request()` | request | For the pending non-human decision. Refused when it is the human's. |
| `builtin_choose(id)` | index | Runs an in-page agent on the pending decision. Deterministic in (seed, position). Works for the human's seat too (a hint button). |
| `builtin_agents()` | `[{id, label}]` | |
| `engine_id()` | string | |

The loop a page runs:

```js
while (view.status !== "over") {
  let index;
  if (view.status === "human") index = await humanPicks(view.candidates);
  else if (opponent.kind === "builtin") index = call("builtin_choose", opponent.id);
  else index = await remoteChoose(opponent.url, call("opponent_request"));
  view = call("play", index, view.version);
}
```

Single-move offers never reach the page: `new_game`, `play` and `undo` play
them and log them with `forced: true`. So `status` is `"human"` or `"bot"`
only when there is a real choice.

## The view

```
{
  "status": "idle" | "human" | "bot" | "over",
  "version": int,            # bumps on every new_game / play / undo
  "error": null,             # kept for shape parity with tools/play_server.py
  "game": {"seed", "game_id", "human": "<faction>"|null,
           "seats": [faction x4], "colors": {faction: colour},
           "score_tiles": ["SCORE3", ...6], "score_tile_text": {id: text},
           "bonus_tiles": [...], "bonus_tile_text": {...},
           "favor_tile_text": {...}, "town_tile_text": {...}},
  "board": [{"key": "A1", "row", "col", "terrain", "adj": [keys]}, ...],   # the base map
  "round": int, "phase": str,
  "to_move": "<faction>"|null, "kind": "<decision kind>"|null,
  "state": {"hexes": {key: {"terrain", "building", "owner"}},   # only hexes that differ from the board
            "bridges": [[a, b, owner], ...],
            "factions": {faction: {"vp", "c", "w", "p", "pw": [b1, b2, b3], "shipping", "dig",
                                   "cults": {FIRE, WATER, EARTH, AIR}, "keys", "bonus",
                                   "favors": [...], "towns": [...], "passed", "income": {C, W, P, PW}}},
            "bonus_coins": {...}, "favors_left": {...}, "towns_left": {...}, "actions_taken": [...]},
  "vp": {faction: int},
  "candidates": [{"index", "verb", "move", "text", "hexes": [keys]}, ...],   # human AND bot; [] when over
  "log": [entry, ...],       # the last 60
  "log_total": int,
  "can_undo": bool,
  "final_vp": {faction: int} | null                                          # set when status is "over"
}
```

A log entry: `{"i", "round", "faction", "kind", "text", "move", "hexes",
"bot", "forced", "vp_gain", "think_s": null}`. `kind` is one of
`setup_dwelling`, `setup_bonus`, `action`, `spade`, or a pending-answer kind
(`leech`, `gain_favor`, `gain_town`, `bridge`, `cult_choice`, `free_d`,
`free_tp`, `free_tf`, `convert_w_to_p`, `carpet`, `tunnel`,
`cultist_bonus_due`). Before any game the view is just
`{"status": "idle", "version": n}`.

This is `tools/play_server.py`'s view with three differences: `status` has
`"bot"` where the server has `"thinking"`/`"error"`; `candidates` is filled
for bot decisions too; there is no `bot_time`. `tools/play_ui/index.html`
is a working renderer of the server's shape (it polls, and reads
`"thinking"` and `bot_time`), so it is a reference for drawing, not a
drop-in page.

## Setup JSON

`bgai.engine.tm.setup_json`: `setup_to_json(setup)` / `setup_from_json(dict)`.

```
{"id": "s017", "player_count": 4,
 "factions": ["witches", "nomads", "chaosmagicians", "engineers"],   # seat order
 "options": ["strict_leech", "shipping_bonus"],                     # GameOptions fields that are on
 "score_tiles": ["SCORE3", ...],                                    # rounds 1..6
 "bonus_tiles": ["BON1", ...],                                      # player_count + 3
 "terrain": null,                                                   # null = base map, else terrain tokens
 "starting_vp": {}}                                                 # overrides of the default 20
```

## Opponent request (protocol 1)

The one seam every opponent sees, in the page or remote.

```
{"protocol": 1,
 "engine": "<bundle id>",
 "setup": <setup JSON>,
 "human": "<faction>" | null,
 "moves": ["<move string>", ...],      # the whole log in order, forced moves included
 "faction": "<to move>", "round": int, "kind": "<decision kind>",
 "candidates": [{"index": int, "move": str, "text": str}, ...],
 "state": <view.state>, "vp": {faction: int}}
```

Answer: `{"index": n}` or `{"move": "<move string>"}`. The page plays it
with `play(index, version)`; for a `move` answer it looks the string up in
`candidates` (`bgai.play.opponent.answer_index` does this in Python).

`setup` + `moves` are enough to rebuild the exact position:
`bgai.play.table.replay(setup_from_json(setup), human, moves)`. A move
string is `verb field=value ...` and is unique within an offer. `state`,
`vp`, `round`, `kind` and `text` are a convenience for models that read a
snapshot (an LLM, say) and are never trusted by the reference server.

`bgai.play.opponent.table_from_request(request)` validates a request,
replays it, and raises `RequestMismatch` unless the rebuilt position is the
same faction's decision over the same candidate move strings. That is how
an opponent built against a different engine version is caught.

## Serving a model remotely

```
uv run python tools/opponent_server.py --agent greedy --port 8770
uv run python tools/opponent_server.py --port 8770 \
    --agent "mcts:ckpt=data/checkpoints/<run>/best.pt,sims=1024,top_k=8,batch=16"
uv run python tools/opponent_server.py --port 8770 \
    --agent "rollout:ckpt=data/checkpoints/<run>/best.pt"
```

`--agent` is an arena spec (`bgai.arena.run.parse_spec`): `greedy`,
`random`, `imitation`, `mcts`, `rollout`, with the same options the arena
takes. Torch is imported only for the net-backed ones.

| request | response |
| --- | --- |
| `POST /choose` with an opponent request | `200 {"index": n}` |
| malformed body or request | `400 {"error": "..."}` |
| request does not replay to the position it claims | `409 {"error": "..."}` |
| body over 1 MB | `413` |
| agent raised | `500 {"error": "the agent failed"}` (cause on the server's stderr) |
| `GET /health` | `200 {"protocol": 1, "agent": "<name>"}` |
| `OPTIONS *` | `204` |

Every response carries `Access-Control-Allow-Origin: *`. The server binds
127.0.0.1 and serves one request at a time; `--host 0.0.0.0` exposes it, and
then it wants a reverse proxy with TLS and rate limiting in front, since it
has neither and one `/choose` costs a full search. From an HTTPS page,
browsers block plain-HTTP origins as mixed content; `http://127.0.0.1` is
the usual exception (Chrome and Firefox allow it, possibly behind a
local-network permission prompt; Safari may not), so a public demo needs the
model behind HTTPS.

From the page:

```js
const remoteChoose = async (url, request) => {
  const response = await fetch(`${url}/choose`, {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(request)});
  const answer = await response.json();
  if (!response.ok) throw new Error(answer.error);
  return answer.index;
};
```

Any server that accepts the request and returns an index is an opponent.
Writing one in Python around another model:

```python
from bgai.play.opponent import table_from_request

table = table_from_request(request)          # ValueError / RequestMismatch
faction, offer = table.pending
choice = my_model.choose_sim(table.sim, faction, offer, rng)   # or .choose(table.sim.game, ...)
return {"index": offer.index(choice)}
```

## Adding a builtin agent

A builtin runs in the page, so it must be pure Python with no imports
outside the standard library and `bgai`'s own polars-free modules. Implement
the `Agent` protocol (`src/bgai/agents/base.py`) and add one entry to
`BUILTINS` in `src/bgai/web/api.py`:

```python
"mine": Builtin("My agent", MyAgent),
```

Rebuild the bundle. The builder follows the import closure, so the new
module is packed without further edits, `manifest.json` lists it under
`builtins`, and `tests/test_web_api.py` fails if the closure now reaches
polars, numpy, torch, orjson or pyarrow. A model that needs torch is not a
builtin: serve it with `tools/opponent_server.py`.
