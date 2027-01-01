// The built module has to find the boxes of the native build, in plain Node: no browser and no model file.
// `native_boxes.rs` checks the recorded boxes on the native side. Both make the same model and image from formulas.
// Usage: node crates/folo-wasm/tests/native_boxes.mjs [package directory, default apps/studio/public/folo-wasm]
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

const repo = fileURLToPath(new URL("../../../", import.meta.url));
const pkg = resolve(process.argv[2] ?? join(repo, "apps/studio/public/folo-wasm"));
const folo = await import(pathToFileURL(join(pkg, "folo_wasm.js")));
await folo.default({ module_or_path: readFileSync(join(pkg, "folo_wasm_bg.wasm")) });

const recorded = JSON.parse(readFileSync(new URL("native_boxes.json", import.meta.url), "utf8"));
/** Channels of the box branch with `compact_box`, as in the published folo-n. */
const compact = { conv0: [24], conv1: [32, 24], out: [64, 32] };
/** Names and shapes of the tensors of folo-n with 80 classes, in the order of the model. The file is without `compact_box`. */
const names = readFileSync(join(repo, "crates/folo-vision/tests/golden/folo-n-names.txt"), "utf8");
const tensors = names.trim().split(/\r?\n/).map((line) => {
  const space = line.indexOf(" ");
  const [name, shape] = [line.slice(0, space), JSON.parse(line.slice(space))];
  const [, layer] = name.match(/^head\.box\.p[345]\.(conv0|conv1|out)\./) ?? [];
  return [name, layer ? shape.map((n, i) => compact[layer][i] ?? n) : shape];
});
const [WIDTH, HEIGHT] = [200, 120];

/** A function from an index to a number from 0 to below 1, which depends on `name` and the index alone. */
const noise = (name) => {
  let hash = 2166136261;
  for (const c of name) hash = Math.imul(hash ^ c.charCodeAt(0), 16777619);
  return (i) => {
    let x = (hash + Math.imul(i, 2654435769)) | 0;
    x = Math.imul(x ^ (x >>> 16), 0x85ebca6b);
    x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35);
    return ((x ^ (x >>> 16)) >>> 0) / 2 ** 32;
  };
};

/** The value at each index of tensor `name`. `variances` gives one value per batch norm. */
const values = (name, shape, variances) => {
  const last = name.slice(name.lastIndexOf(".") + 1);
  const [, branch, level] = name.match(/^head\.(box|cls)\.p([345])\.out\./) ?? [];
  const at = level - 3;
  if (last === "running_var") {
    const variance = variances.next().value;
    return () => variance;
  }
  if (last === "weight" && shape.length === 4) {
    const gain = branch === "cls" ? recorded.class_gains[at] : branch === "box" ? recorded.box_gain : 1;
    const [limit, random] = [gain / Math.sqrt(shape[1] * shape[2] * shape[3]), noise(name)];
    return (i) => limit * (2 * random(i) - 1);
  }
  if (last === "weight") return () => 1;
  // Each level finds only its own third of the classes, so the class of a box tells its level.
  if (last === "bias" && branch === "cls") return (i) => (i % 3 === at ? recorded.class_biases[at] : -60);
  // Short distances are likelier, so that few boxes end at the edge of the image.
  if (last === "bias" && branch === "box") return (i) => -0.25 * (i % 16);
  return () => 0;
};

const model = () => {
  const config = {
    family: "folo", spec: 1, scale: "n", depth: 0.5, width: 0.25, max_channels: 1024, num_classes: 80, in_channels: 3,
    strides: [8, 16, 32], reg_max: 16, head: "o2m", bn_eps: 0.001, bn_momentum: 0.03,
    compact_box: true,
  };
  const metadata = {
    "folo.format": "1", "folo.kind": "weights", "folo.task": "detect", "folo.arch": "folo-n", "folo.imgsz": "256",
    "folo.config": JSON.stringify(config),
    "folo.classes": JSON.stringify(Array.from({ length: 80 }, (_, i) => `c${i}`)),
  };
  const [header, parts, variances] = [{ __metadata__: metadata }, [], recorded.variances.values()];
  let size = 0;
  for (const [name, shape] of tensors) {
    const data = new Float32Array(shape.reduce((a, b) => a * b));
    const value = values(name, shape, variances);
    for (let i = 0; i < data.length; i++) data[i] = value(i);
    header[name] = { dtype: "F32", shape, data_offsets: [size, (size += data.byteLength)] };
    parts.push(data);
  }
  assert.ok(variances.next().done, "one variance per batch norm");
  const json = new TextEncoder().encode(JSON.stringify(header));
  const bytes = new Uint8Array(8 + json.length + size);
  new DataView(bytes.buffer).setBigUint64(0, BigInt(json.length), true);
  bytes.set(json, 8);
  let at = 8 + json.length;
  for (const { buffer } of parts) {
    bytes.set(new Uint8Array(buffer), at);
    at += buffer.byteLength;
  }
  return bytes;
};

/** RGBA, in blocks of 8x8 pixels of one colour each. */
const image = () => {
  const [rgba, random] = [new Uint8Array(WIDTH * HEIGHT * 4).fill(255), noise("picture 325")];
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const block = (y >> 3) * (WIDTH / 8) + (x >> 3);
      for (let c = 0; c < 3; c++) rgba[(y * WIDTH + x) * 4 + c] = Math.floor(random(block * 3 + c) * 256);
    }
  }
  return rgba;
};

test("a detector on the CPU finds the boxes of the native build", async (t) => {
  const detector = await folo.FoloDetector.load(model(), { backend: "cpu" });
  // The square input is large enough for the Winograd kernels of 4x4 tiles, the other one uses those of 2x2 tiles.
  for (const [name, rect] of [["trimmed", true], ["square", false]]) {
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
