// How the built module reads JS values, checked in plain Node: no browser, no model file, under a second.
// Usage: node crates/folo-wasm/tests/js_api.mjs [package directory, default apps/studio/public/folo-wasm]
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

const repo = fileURLToPath(new URL("../../../", import.meta.url));
const pkg = resolve(process.argv[2] ?? join(repo, "apps/studio/public/folo-wasm"));
const { default: init, FoloOmni, FoloTracker, FoloWorld } = await import(pathToFileURL(join(pkg, "folo_wasm.js")));
await init({ module_or_path: readFileSync(join(pkg, "folo_wasm_bg.wasm")) });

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
