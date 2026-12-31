// How the built module reads JS values, checked in plain Node: no browser, no model file, under a second.
// Usage: node crates/folo-wasm/tests/js_api.mjs [package directory, default apps/studio/public/folo-wasm]
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import { runInNewContext } from "node:vm";

const repo = fileURLToPath(new URL("../../../", import.meta.url));
const pkg = resolve(process.argv[2] ?? join(repo, "apps/studio/public/folo-wasm"));
const folo = await import(pathToFileURL(join(pkg, "folo_wasm.js")));
const {
  FoloClassifier, FoloDetector, FoloObbDetector, FoloOmni, FoloPoseEstimator, FoloSegmenter, FoloSemSeg, FoloTracker,
  FoloWorld, inspectModelTask,
} = folo;
await folo.default({ module_or_path: readFileSync(join(pkg, "folo_wasm_bg.wasm")) });

const box = (o = {}) => ({ class: 1, name: "a", score: 0.9, x1: 10, y1: 10, x2: 50, y2: 60, ...o });
const far = (o = {}) => box({ x1: 200, x2: 260, ...o });
const aliased = (o = {}) => {
  const { class: class_id, ...rest } = far(o);
  return { class_id, ...rest };
};
const hidden = (o, key, value) => Object.defineProperty(o, key, { value, enumerable: false });
const update = (boxes, options) => new FoloTracker(options).update(boxes);
const message = (boxes) => {
  try {
    update(boxes);
  } catch (e) {
    assert.ok(e instanceof Error);
    return e.message;
  }
  return "no error";
};
/** `o` with property `key` replaced by a getter over `values`, one per read; `reads` counts them. */
const counted = (o, key, ...values) => {
  const reads = { n: 0 };
  const get = () => {
    const v = values[Math.min(reads.n++, values.length - 1)];
    if (v instanceof Error) throw v;
    return v;
  };
  return [Object.defineProperty(o, key, { get, enumerable: true, configurable: true }), reads];
};

test("plain boxes and boxes in any other accepted form track alike", () => {
  const plain = update([box(), far()]);
  assert.deepEqual(plain.map((b) => [b.track_id, b.class, b.name, b.x1]), [[1, 1, "a", 10], [2, 1, "a", 200]]);
  assert.deepEqual(update([box(), aliased()]), plain);
  assert.deepEqual(update([aliased({ x1: 10, x2: 50 }), far()]), plain);
  assert.deepEqual(update([Object.assign(Object.create(null), box()), far({ x1: new Number(200) })]), plain);
  const { y2, x2, y1, x1, score, name, class: cls } = far();
  assert.deepEqual(update([box(), { y2, x2, y1, x1, score, name, class: cls }]), plain);
});

test("a box's own toJSON is honoured even when it is not enumerable", () => {
  for (const at of [0, 1]) {
    const boxes = [box(), far()];
    hidden(boxes[at], "toJSON", () => ({ ...(at ? far() : box()), class: 4 }));
    const classes = Object.fromEntries(update(boxes).map((b) => [b.x1, b.class]));
    assert.deepEqual(classes, at ? { 10: 1, 200: 4 } : { 10: 4, 200: 1 });

    hidden((boxes[at] = box()), "toJSON", () => {
      throw new Error("no");
    });
    assert.equal(message(boxes), "invalid options: `toJSON()` threw");

    [boxes[at]] = counted(box(), "toJSON", new Error("no"));
    Object.defineProperty(boxes[at], "toJSON", { enumerable: false });
    assert.equal(message(boxes), "invalid options: cannot read property `toJSON`");
  }
});

test("a throwing getter is reported, not retried", () => {
  for (const key of ["class", "name", "score", "x1", "y2"]) {
    const [b, reads] = counted(box(), key, new Error("first read"), box()[key]);
    assert.equal(message([far(), b]), `invalid options: cannot read property \`${key}\``);
    assert.equal(reads.n, 1, key);
  }
});

test("every getter runs once, whatever the other boxes and properties are", () => {
  const others = {
    alias: aliased(),
    "boxed number": far({ y1: new Number(10) }),
    "undefined name": far({ name: undefined }),
    "extra key": far({ track_id: 7 }),
    "null prototype": Object.assign(Object.create(null), far()),
    toJSON: far({ toJSON: () => far() }),
  };
  for (const [what, other] of Object.entries(others)) {
    for (const first of [true, false]) {
      const [b, reads] = counted(box(), "x1", 10, 20, 30);
      const out = update(first ? [b, other] : [other, b]);
      assert.equal(reads.n, 1, what);
      assert.deepEqual(out.map((o) => o.x1).sort((p, q) => p - q), [10, 200], what);
    }
  }
  // The box that needs the general conversion is itself the one with the getters.
  for (const odd of [{ y2: new Number(60) }, { name: undefined }, { track_id: 7 }]) {
    const [b, x1] = counted(box(odd), "x1", 10, 20);
    const [, score] = counted(b, "score", 0.9, 0.1);
    const [out] = update([b]);
    assert.deepEqual([x1.n, score.n, out.x1, Math.fround(0.9) === Math.fround(out.score)], [1, 1, 10, true]);
  }
});

test("properties are read in key order", () => {
  const log = [];
  const spy = (o) => new Proxy(o, { get: (t, k) => (log.push(k), t[k]) });
  const { class: cls, ...rest } = box();
  update([spy({ y2: 60, ...rest, class: cls })]);
  assert.deepEqual(log, ["toJSON", "y2", "name", "score", "x1", "y1", "x2", "class"]);
});

test("a key containing a comma is not two keys", () => {
  const { class: cls, name, ...rest } = far();
  const odd = hidden({ "class,name": 1, ...rest }, "class", cls);
  hidden(odd, "name", name);
  assert.equal(message([box(), odd]), "update: invalid detection boxes: missing field `class`");
});

test("a negative score too small for f32 sorts below zero; -0 does not", () => {
  const all = { highThresh: 0, lowThresh: 0, newTrackThresh: 0 };
  const order = (left, right) => update([box({ score: left }), far({ score: right })], all).map((b) => b.x1);
  assert.deepEqual(order(-1e-50, 0), [200, 10]);
  assert.deepEqual(order(-0, 0), [10, 200]);
  assert.deepEqual(order(0, 0), [10, 200]);
});

test("invalid boxes are reported by index, after every box was read", () => {
  const big = `1${"0".repeat(39)}`;
  assert.equal(message([box(), far({ x2: Number(big) })]), `update: boxes[1].x2 overflows f32 range, got ${big}`);
  assert.equal(message([box({ class: 1.5 }), 4]), "update: boxes[1] must be an object");
  const badClass = "update: invalid detection boxes: invalid type: floating point `-1.0`, expected u32";
  assert.equal(message([box(), far({ class: -1 })]), badClass);
  assert.equal(message([box({ class: 1.5 }), far({ y1: NaN })]), "invalid options: boxes[1].y1 must be finite, got NaN");
  const [b, reads] = counted(far(), "x1", 200);
  assert.match(message([box({ class: "1" }), b]), /^update: invalid detection boxes: invalid type: string/);
  assert.equal(reads.n, 1);
});

test("a tracker takes the options of its own kind", () => {
  const config = (options) => new FoloTracker(options).config();
  assert.equal(config().kind, "bytetrack");
  assert.equal(config().gmc, undefined);
  const bot = config({ kind: "botsort", withReid: true, proximityIou: 0.25 });
  assert.deepEqual([bot.kind, bot.gmc, bot.withReid, bot.proximityIou], ["botsort", "sparse_block_flow", true, 0.25]);
  const oc = config({ kind: "ocsort", deltaT: 5, useLowScores: true });
  assert.deepEqual([oc.kind, oc.gmc, oc.deltaT, oc.useLowScores], ["ocsort", "none", 5, true]);
  for (const [options, error] of [
    [{ kind: "sort" }, /invalid options: .*sort/],
    [{ deltaT: 3 }, /deltaT is not an option of the bytetrack tracker/],
    [{ kind: "ocsort", withReid: true }, /withReid is not an option of the ocsort tracker/],
    [{ kind: "ocsort", deltaT: 0 }, "invalid options: deltaT must be an integer in 1..=1000, got 0"],
    [{ kind: "ocsort", inertia: 1.5 }, "invalid options: inertia must be finite and in [0, 1], got 1.5"],
    [{ kind: "botsort", gmc: "orb" }, /invalid options: .*orb/],
  ]) {
    assert.throws(() => config(options), typeof error === "string" ? { message: error } : error, JSON.stringify(options));
  }
});

test("a tracker reads the frame only if it uses frames", () => {
  const frame = { data: new Uint8ClampedArray(64 * 48 * 4).fill(90), width: 64, height: 48 };
  const plain = new FoloTracker();
  assert.equal(plain.info().usesFrames, false);
  const [unread, reads] = counted({ width: 64, height: 48 }, "data", new Error("read"));
  assert.equal(plain.update([box()], unread).length, 1);
  assert.equal(reads.n, 0);

  const bot = new FoloTracker({ kind: "botsort" });
  assert.equal(bot.info().usesFrames, true);
  assert.deepEqual(bot.update([box()], frame).map((b) => b.track_id), [1]);
  assert.deepEqual(bot.update([box({ x1: 12 })], frame.data, 64, 48).map((b) => b.track_id), [1]);
  assert.deepEqual(bot.update([box({ x1: 14 })]).map((b) => b.track_id), [1], "a frame without an image");
  assert.throws(() => bot.update([box()], frame.data), Error);
  assert.throws(() => bot.update([box()], { ...frame, height: 47 }), /expected 12032 RGBA bytes/);
  assert.equal(bot.info().frameId, 3, "a call that throws leaves the tracker as it was");
});

test("boxes of the task classes are tracked as they are", () => {
  const outline = Array.from({ length: 30_000 }, (_, i) => i % 97);
  const mask = { area: 900.5, polygons: [outline, [1, 2, 3, 4, 5, 6]] };
  const plain = update([box(), far()]);
  assert.deepEqual(update([box(mask), far(mask)]), plain);
  assert.deepEqual(update([box({ rle: { size: [60, 50], counts: outline } }), far()]), plain);
  assert.deepEqual(update([box({ keypoints: Array(17).fill([20, 30, 0.9]) }), far()]), plain);
  const turned = { cx: 20, cy: 30, w: 8, h: 6, angle: 0.7, corners: [[25, 30], [21, 35], [15, 30], [19, 25]] };
  assert.deepEqual(update([box(turned), far(turned)]), plain);

  class Box {
    constructor(o) {
      Object.assign(this, o);
    }
  }
  const foreign = runInNewContext("(json) => JSON.parse(json)");
  for (const form of [
    (b) => new Box(b),
    (b) => Object.assign(Object.create(null), b),
    (b) => foreign(JSON.stringify(b)),
    (b) => ({ toJSON: () => b }),
  ]) {
    assert.deepEqual(update([form(box(mask)), form(far(mask))]), plain, String(form));
  }
  assert.deepEqual(update(Object.assign([], { toJSON: () => [box(mask), far(mask)] })), plain);
  assert.equal(message(Object.assign([], { toJSON: () => "boxes" })), "update: expected an array of detection boxes");
});

/** A `.folo` file with these metadata and tensors, whose `rest` bytes of data are zeros. */
const file = (metadata, rest = 0, tensors = {}) => {
  const header = new TextEncoder().encode(JSON.stringify({ __metadata__: metadata, ...tensors }));
  const bytes = new Uint8Array(8 + header.length + rest);
  new DataView(bytes.buffer).setBigUint64(0, BigInt(header.length), true);
  bytes.set(header, 8);
  return bytes;
};
const described = { "folo.format": "1", "folo.kind": "weights", "folo.arch": "folo-n", "folo.config": '{"family":"any","spec":1}' };
const task = (name, rest) => file({ ...described, "folo.task": name }, rest);

test("inspectModelTask reads the header and nothing else", () => {
  for (const name of ["segment", "pose", "obb", "classify", "world", "omni", "semseg", "depth"]) {
    assert.equal(inspectModelTask(task(name)), name);
  }
  const big = task("segment", 64 << 20);
  assert.equal(inspectModelTask(big.buffer), "segment");
  assert.equal(inspectModelTask(big.subarray(0, big.length - 1)), "segment");
  const shifted = new Uint8Array(big.length + 3);
  shifted.set(task("pose"), 3);
  assert.equal(inspectModelTask(shifted.subarray(3)), "pose");
  for (const bad of [new Uint8Array(0), new Uint8Array(64).fill(255), task("pose").slice(0, 20)]) {
    assert.throws(() => inspectModelTask(bad), /^Error: inspectModelTask: not a \.folo file/);
  }
  assert.throws(() => inspectModelTask("model.folo"), Error);
});

test("loading a model with the wrong class names the right one", async () => {
  const options = { backend: "cpu" };
  const error = (is, want, use) => ({
    message: `this .folo file holds a \`${is}\` model, not a \`${want}\` model; load it with ${use}`,
  });
  await assert.rejects(FoloDetector.load(task("segment"), options), error("segment", "detect", "FoloSegmenter"));
  await assert.rejects(FoloSegmenter.load(task("pose"), options), error("pose", "segment", "FoloPoseEstimator"));
  await assert.rejects(FoloPoseEstimator.load(task("omni"), options), error("omni", "pose", "FoloOmni"));
  await assert.rejects(FoloObbDetector.load(task("classify"), options), error("classify", "obb", "FoloClassifier"));
  await assert.rejects(FoloClassifier.load(task("obb"), options), error("obb", "classify", "FoloObbDetector"));
  await assert.rejects(FoloSemSeg.load(task("segment"), options), error("segment", "semseg", "FoloSegmenter"));
  await assert.rejects(FoloSegmenter.load(task("semseg"), options), error("semseg", "segment", "FoloSemSeg"));
  await assert.rejects(FoloObbDetector.load(task("depth"), options), {
    message: "this .folo file holds a `depth` model, not a `obb` model",
  });
});

/** A semantic segmentation model that gives every pixel class 2: its weights are zeros, but for the bias of that class. */
async function semsegModel(classes) {
  const detector = {
    family: "folo", spec: 1, scale: "n", depth: 0.5, width: 0.25, max_channels: 1024, num_classes: classes.length,
    in_channels: 3, strides: [8, 16, 32], reg_max: 16, head: "o2m", bn_eps: 0.001, bn_momentum: 0.03,
  };
  const config = { family: "folo-semseg", spec: 1, arch: "folo-n", classes, imgsz: 32, detector, ignore_index: 255 };
  const metadata = { ...described, "folo.task": "semseg", "folo.arch": "folo-n-semseg", "folo.config": JSON.stringify(config) };
  const weights = (shapes) => {
    const tensors = {};
    let end = 0;
    for (const [name, shape] of shapes) {
      const start = end;
      end += 4 * shape.reduce((n, d) => n * d, 1);
      tensors[name] = { dtype: "F32", shape, data_offsets: [start, end] };
    }
    const bytes = file(metadata, end, tensors);
    const bias = tensors["decoder.out.bias"];
    if (bias?.shape[0] === classes.length) {
      new DataView(bytes.buffer).setFloat32(bytes.length - end + bias.data_offsets[0] + 4 * 2, 1, true);
    }
    return bytes;
  };
  // The loader names the tensors that a file lacks, and then the shapes that it wants.
  const problems = (shapes) => FoloSemSeg.load(weights(shapes), { backend: "cpu" }).then(() => assert.fail("loaded"), (e) => e.message);
  const names = [...(await problems([])).matchAll(/missing `([^`]+)`/g)].map((m) => m[1]);
  const empty = await problems(names.map((name) => [name, [0]]));
  const wanted = empty.matchAll(/`([^`]+)` has shape \[0\] in the file, \[([\d, ]+)\] in the model/g);
  const shapes = [...wanted].map((m) => [m[1], m[2].split(", ").map(Number)]);
  assert.ok(names.length > 100 && shapes.length === names.length, `${names.length} names, ${shapes.length} shapes`);
  return weights(shapes);
}

test("semantic segmentation returns a mask as bytes and paints it", async () => {
  const classes = ["road", "person", "sky"];
  const model = await FoloSemSeg.load(await semsegModel(classes), { backend: "cpu", modelId: "m" });
  const { colors, task: of } = model.info();
  assert.deepEqual([of, model.backend, colors], ["semseg", "cpu", ["#4cc9f0", "#f72585", "#ffb703"]]);
  const image = { data: Uint8ClampedArray.from({ length: 6 * 4 * 4 }, (_, i) => i), width: 6, height: 4 };
  const { timing, ...result } = await model.predict(image);
  assert.deepEqual(result, {
    model_id: "m",
    image: { width: 6, height: 4 },
    mask: { width: 6, height: 4, data: new Uint8Array(24).fill(2) },
    classes: [{ class: 2, name: "sky", pixels: 24, fraction: 1 }],
    device: "cpu",
    backend: "cpu",
  });
  assert.ok(timing.total_ms > 0);
  assert.equal((await model.predict(image.data, 6, 4, { rect: false })).mask.data.length, 24);
  await assert.rejects(model.predict(image, undefined, undefined, { maskSize: 31 }), /^Error: mask_size must be in 32/);

  // A mask over an image twice as large, with a value that is no class.
  const mask = { width: 3, height: 2, data: Uint8Array.of(0, 1, 2, 255, 0, 1) };
  const rgb = [[0x4c, 0xc9, 0xf0], [0xf7, 0x25, 0x85], [0xff, 0xb7, 0x03]];
  const layer = (of, alpha) => Uint8ClampedArray.from([...of].flatMap((c) => (c < 3 ? [...rgb[c], alpha] : [0, 0, 0, 0])));
  assert.deepEqual(model.colorize(mask), layer(mask.data, 128));
  assert.deepEqual(model.colorize(mask, { opacity: 1, classes: ["Person"] }), layer([9, 1, 9, 9, 9, 1], 255));
  const own = model.colorize(mask, { opacity: 1, colors: ["#010203", "#040506", "#070809"] });
  assert.deepEqual([...own.subarray(0, 12)], [1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255]);
  const before = image.data.slice();
  const painted = model.overlayRgba(mask, image, undefined, undefined, { opacity: 1 });
  const want = before.map((v, i) => {
    const [pixel, channel] = [i >> 2, i % 4];
    const c = mask.data[3 * Math.floor(pixel / 12) + Math.floor((pixel % 6) / 2)];
    return channel < 3 && c < 3 ? rgb[c][channel] : v;
  });
  assert.deepEqual(painted, want);
  assert.deepEqual(model.overlayRgba(mask, image.data, 6, 4, { opacity: 1 }), want);
  assert.deepEqual(image.data, before, "the image stays as it is");

  const detached = Uint8Array.of(0, 1, 2, 255, 0, 1);
  structuredClone(detached, { transfer: [detached.buffer] });
  for (const [bad, message] of [
    [undefined, "colorize: expected a mask { data, width, height }"],
    [mask.data, "colorize: expected a mask { data, width, height }"],
    [{ ...mask, width: 4 }, "colorize: expected one byte per pixel of a 4x2 mask, got 6"],
    [{ ...mask, height: 0 }, "colorize: height must be a positive integer, got 0"],
    [{ ...mask, data: [0, 1, 2, 0, 1, 2] }, "colorize: expected a Uint8Array, Uint8ClampedArray or ArrayBuffer"],
    [{ ...mask, data: detached }, "colorize: the buffer is detached (it was transferred)"],
  ]) {
    assert.throws(() => model.colorize(bad), { message });
  }
  assert.throws(() => model.colorize(mask, { opacity: 2 }), /opacity must be finite and in \[0, 1\], got 2/);
  assert.throws(() => model.overlayRgba(mask, image.data), { message: "overlayRgba: width and height are required" });
  model.free();
});

test("auto loading rejects bytes that are not a .folo file without asking for a WebGPU adapter", async () => {
  globalThis.window ??= globalThis;
  globalThis.Window ??= class {
    static [Symbol.hasInstance](v) {
      return v === globalThis;
    }
  };
  let asked = 0;
  const requestAdapter = async () => (asked++, null);
  Object.defineProperty(globalThis.navigator, "gpu", { value: { requestAdapter }, configurable: true });
  const empty = Uint8Array.of(2, 0, 0, 0, 0, 0, 0, 0, 0x7b, 0x7d); // a complete header, `{}`, without metadata
  const bad = [new Uint8Array(0), new Uint8Array(64).fill(7), empty.slice(0, 9)];
  for (const model of [FoloWorld, FoloOmni]) {
    for (const bytes of bad) await assert.rejects(model.load(bytes, { backend: "auto" }), Error);
  }
  await assert.rejects(FoloWorld.loadWithVae(empty, bad[1], { backend: "auto" }), Error);
  assert.equal(asked, 0);
  await assert.rejects(FoloWorld.load(empty, { backend: "auto" }), Error);
  assert.ok(asked > 0, "control: the counter sees the check that a readable header leads to");
});
