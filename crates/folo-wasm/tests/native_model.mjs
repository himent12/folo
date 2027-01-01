// The model and the image of the recorded boxes, made from formulas, so that no weights are stored. `native_boxes.rs`
// makes the same ones natively and records the boxes. `native_boxes.mjs` uses them for the browser module.
// For the check of the Python wheels (scripts/build_wheel.py, `--boxes`), this writes them into a new folder:
// node crates/folo-wasm/tests/native_model.mjs DIR
import assert from "node:assert/strict";
import { mkdirSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const repo = fileURLToPath(new URL("../../../", import.meta.url));
export const recorded = JSON.parse(readFileSync(new URL("native_boxes.json", import.meta.url), "utf8"));
/** Whether `rect` is on for the boxes of each name. The square canvas is large enough for the Winograd kernels of 4x4
 * tiles, the other one uses those of 2x2 tiles. */
export const shapes = { trimmed: true, square: false };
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
export const [WIDTH, HEIGHT] = [200, 120];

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

export const model = () => {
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
export const image = () => {
  const [rgba, random] = [new Uint8Array(WIDTH * HEIGHT * 4).fill(255), noise("picture 325")];
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const block = (y >> 3) * (WIDTH / 8) + (x >> 3);
      for (let c = 0; c < 3; c++) rgba[(y * WIDTH + x) * 4 + c] = Math.floor(random(block * 3 + c) * 256);
    }
  }
  return rgba;
};

if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const dir = process.argv[2];
  assert.ok(dir, "usage: node native_model.mjs DIR");
  mkdirSync(dir); // A folder that exists may hold the files of another version.
  const runs = Object.entries(shapes).map(([name, rect]) => ({ name, rect, boxes: recorded[name] }));
  writeFileSync(join(dir, "model.folo"), model());
  writeFileSync(join(dir, "image.rgba"), image());
  writeFileSync(join(dir, "boxes.json"), JSON.stringify({ width: WIDTH, height: HEIGHT, runs }));
}
