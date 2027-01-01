// Calls around one that runs out of memory. Started by js_api.mjs with little wasm memory and a semseg model on stdin.
// Usage: node --wasm-max-mem-pages=N crates/folo-wasm/tests/crash.mjs <package directory> < model.folo
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const pkg = process.argv[2];
const { default: start, FoloSemSeg } = await import(pathToFileURL(join(pkg, "folo_wasm.js")));
await start({ module_or_path: readFileSync(join(pkg, "folo_wasm_bg.wasm")) });
console.error = () => {}; // the module reports each crash there as well

const SIDE = 640;
const options = { backend: "cpu", imgsz: SIDE };
const bytes = new Uint8Array(readFileSync(0));
const [model, other] = [await FoloSemSeg.load(bytes, options), await FoloSemSeg.load(bytes, options)];
const image = (height) => ({ data: new Uint8ClampedArray(SIDE * height * 4), width: SIDE, height });
const answer = async (of) => (await of.predict(image(32))).mask;
const want = await answer(model);
const crashed = /^FOLO crashed in this call, .*\. Reload the page, or load the module again in a new worker/;

for (let round = 0; round < 20; round++) {
  const calls = [answer(other), model.predict(image(SIDE)), answer(other), answer(model)];
  // A call that never ends stops Node here, with exit code 13.
  const [before, large, ...behind] = await Promise.allSettled(calls);
  if (round === 0) {
    assert.deepEqual(before.value, want);
    assert.match(large.reason.message, crashed);
  }
  // A crashed call keeps its memory, so any later call may fail as well. But it never returns a wrong answer.
  assert.ok(large.reason instanceof Error, `round ${round}`);
  for (const call of [before, ...behind]) {
    if (call.status === "fulfilled") assert.deepEqual(call.value, want, `round ${round}`);
    else assert.ok(call.reason instanceof Error, `round ${round}`);
  }
}
process.stdout.write("ok");
