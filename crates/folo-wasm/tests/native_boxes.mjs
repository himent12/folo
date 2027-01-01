// The built module has to find the boxes of the native build, in plain Node: no browser and no model file.
// `native_boxes.rs` checks the recorded boxes on the native side. Both make the same model and image from formulas
// (`native_model.mjs`).
// Usage: node crates/folo-wasm/tests/native_boxes.mjs [package directory, default apps/studio/public/folo-wasm]
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import { HEIGHT, WIDTH, image, model, recorded, shapes } from "./native_model.mjs";

const repo = fileURLToPath(new URL("../../../", import.meta.url));
const pkg = resolve(process.argv[2] ?? join(repo, "apps/studio/public/folo-wasm"));
const folo = await import(pathToFileURL(join(pkg, "folo_wasm.js")));
await folo.default({ module_or_path: readFileSync(join(pkg, "folo_wasm_bg.wasm")) });

test("a detector on the CPU finds the boxes of the native build", async (t) => {
  const detector = await folo.FoloDetector.load(model(), { backend: "cpu" });
  for (const [name, rect] of Object.entries(shapes)) {
    const { boxes } = await detector.detect(image(), WIDTH, HEIGHT, { preset: "fast", rect });
    boxes.forEach((b, i) => {
      // JSON turns a number that is not finite into null, and a difference to null is one to 0.
      const numbers = [b.score, b.x1, b.y1, b.x2, b.y2];
      assert.ok(numbers.every(Number.isFinite), `${name}: a number is missing in ${JSON.stringify(b)}`);
      assert.ok(i === 0 || b.score <= boxes[i - 1].score, `${name}: box ${i} has a higher score than the one before`);
    });
    const far = { score: 0, px: 0 };
    for (const want of recorded[name]) {
      const px = (b) => Math.max(...["x1", "y1", "x2", "y2"].map((k) => Math.abs(b[k] - want[k])));
      const same = boxes.filter((b) => b.class === want.class && b.name === want.name);
      const [found] = same.sort((a, b) => px(a) - px(b));
      assert.ok(found, `${name}: no box for ${JSON.stringify(want)}`);
      far.score = Math.max(far.score, Math.abs(found.score - want.score));
      far.px = Math.max(far.px, px(found));
    }
    t.diagnostic(`${name}: ${boxes.length} boxes, largest difference ${far.score} in a score, ${far.px} px in a box`);
    assert.equal(boxes.length, recorded[name].length, `${name}: number of boxes`);
    assert.ok(far.score < 1e-4 && far.px < 0.05, `${name}: too far from the native boxes`);
  }
  detector.free();
});
