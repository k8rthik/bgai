// Plays one full game in Pyodide through the public bgai.web.api, loading
// only what the demo page loads: bgai-engine.zip, setups.json, manifest.json.
//
//   node tools/web_smoke.mjs <bundle dir> <path to node_modules/pyodide>
//
// The repo carries no node dependencies: install pyodide anywhere
// (`npm install pyodide` in a scratch directory) and pass its folder.
// Build the bundle first with tools/build_web_bundle.py. Exits non-zero
// on any failure and prints load and game timings.

import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [bundleDir, pyodideDir] = process.argv.slice(2);
if (!bundleDir || !pyodideDir) {
  console.error("usage: node tools/web_smoke.mjs <bundle dir> <path to node_modules/pyodide>");
  process.exit(2);
}
const read = (name) => fs.readFileSync(path.join(bundleDir, name));
const manifest = JSON.parse(read("manifest.json"));
const setups = JSON.parse(read("setups.json"));
const ms = (since) => Math.round(performance.now() - since);

let mark = performance.now();
const { loadPyodide } = await import(pathToFileURL(path.join(pyodideDir, "pyodide.mjs")).href);
const py = await loadPyodide();
const runtimeMs = ms(mark);

mark = performance.now();
py.FS.writeFile("/bgai-engine.zip", read("bgai-engine.zip"));
py.runPython(`import sys; sys.path.insert(0, "/bgai-engine.zip")`);
const api = py.pyimport("bgai.web.api");
const importMs = ms(mark);

// The harness's whole bridge: JSON text in, JSON text out.
const call = (name, ...args) => {
  const reply = JSON.parse(api.call_json(name, JSON.stringify(args)));
  if (!reply.ok) throw new Error(`${name}: ${reply.error}`);
  return reply.result;
};
const check = (ok, message) => {
  if (!ok) throw new Error(message);
};

mark = performance.now();
check(call("load_setups", setups) === manifest.setups, "setup count differs from the manifest");
const setupsMs = ms(mark);
check(call("engine_id") === manifest.engine, "engine id differs from the manifest");
check(
  JSON.stringify(call("builtin_agents")) === JSON.stringify(manifest.builtins),
  "builtins differ from the manifest",
);

const seed = 7;
mark = performance.now();
const stale = JSON.parse(api.call_json("play", JSON.stringify([0, -1])));
check(!stale.ok && stale.status === 409, "a play before any game was not refused");
let view = call("new_game", seed, 1);
const human = view.game.human;
let humanMoves = 0;
let botMoves = 0;
let worstStepMs = 0;
let request = null;
while (view.status !== "over") {
  const step = performance.now();
  if (view.status === "human") {
    check(view.to_move === human, "human status without the human to move");
    view = call("play", 0, view.version);
    humanMoves += 1;
  } else {
    check(view.status === "bot", `unexpected status ${view.status}`);
    if (request === null) request = call("opponent_request");
    view = call("play", call("builtin_choose", "greedy"), view.version);
    botMoves += 1;
  }
  worstStepMs = Math.max(worstStepMs, performance.now() - step);
}
const gameMs = ms(mark);

check(request.protocol === manifest.protocol, "opponent request protocol");
check(request.engine === manifest.engine, "opponent request engine id");
check(request.candidates.length > 1, "opponent request has no real choice");
check(Object.keys(view.final_vp).length === 4, "no final VPs");
check(view.log_total >= humanMoves + botMoves, "log shorter than the moves played");

console.log(
  JSON.stringify({
    pyodide: py.version,
    python: py.runPython("import sys; sys.version.split()[0]"),
    engine: manifest.engine,
    runtime_load_ms: runtimeMs,
    engine_import_ms: importMs,
    load_setups_ms: setupsMs,
    game_ms: gameMs,
    worst_step_ms: Math.round(worstStepMs),
    decisions: view.log_total,
    human_moves: humanMoves,
    bot_moves: botMoves,
    final_vp: view.final_vp,
  }),
);
