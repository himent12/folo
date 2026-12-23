// Deterministic unit tests for FOLO Studio video active-learning core modules.
import { describe, expect, it } from 'vitest';
import type { ScoredBox } from '$lib/api/types';
import {
  DEFAULT_DHASH_THRESHOLD,
  LUMA_CELL_DIFF_THRESH,
  LUMA_GRID_H,
  LUMA_GRID_LEN,
  LUMA_GRID_W,
  LUMA_MAX_DIFF_CELLS,
  dhashRgb,
  dhashRgba,
  formatDhash,
  hammingDistance,
  lumaGrid64x36Rgb,
  lumaGrid64x36Rgba,
  lumaGridsNearDuplicate,
  parseDhash,
} from './dhash';
import {
  DEFAULT_REVIEW_BUDGET,
  compareBeforeAfter,
  computePriorityScore,
  framesAreNearDuplicates,
  selectReviewFrames,
  type CandidateFrame,
  type EvalRunSnapshot,
} from './ranking';
import { planVideoSampling } from './sampling';
import {
  DisappearanceDetector,
  boxIoU,
  scoreModelDisagreement,
  scoreUncertainty,
  type SelectionReason,
  type TrackableBox,
} from './signals';

function makeRgb(width: number, height: number, pixel: (x: number, y: number) => [number, number, number]): Uint8Array {
  const out = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const [r, g, b] = pixel(x, y);
      const off = (y * width + x) * 3;
      out[off] = r;
      out[off + 1] = g;
      out[off + 2] = b;
    }
  }
  return out;
}

function rgbToRgba(rgb: Uint8Array, alphaFn: (i: number) => number = () => 255): Uint8ClampedArray {
  const n = rgb.length / 3;
  const out = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) {
    out[i * 4] = rgb[i * 3]!;
    out[i * 4 + 1] = rgb[i * 3 + 1]!;
    out[i * 4 + 2] = rgb[i * 3 + 2]!;
    out[i * 4 + 3] = alphaFn(i);
  }
  return out;
}

function box(
  cls: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  score = 0.9,
  name = `cls_${cls}`,
): ScoredBox {
  return { class: cls, name, score, x1, y1, x2, y2 };
}

function trackedBox(
  trackId: number | undefined,
  cls: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  score = 0.9,
): TrackableBox {
  const base = box(cls, x1, y1, x2, y2, score);
  return trackId === undefined ? base : { ...base, track_id: trackId };
}

/** Generates a deterministic 64-bit hash with pairwise distance >> threshold for index `seed`. */
function sceneDhash(seed: number): bigint {
  // Deterministic 18x16 checkerboard/wave pattern keyed by `seed` so real dHash values are well separated.
  const rgb = makeRgb(18, 16, (x, y) => {
    const cellX = Math.floor(x / 2);
    const cellY = Math.floor(y / 2);
    let h = ((seed + 1) * 0x45d9f3b) ^ (cellX * 0x27d4eb2d) ^ (cellY * 0x165667b1);
    h = Math.imul(h ^ (h >>> 16), 0x45d9f3b);
    const v = ((h ^ (h >>> 16)) >>> 0) & 0xff;
    return [v, (v * 3 + seed * 17) & 0xff, (255 - v) & 0xff];
  });
  return dhashRgb(rgb, 18, 16);
}

describe('dhash', () => {
  it('matches Rust folo-data::dhash_image on empty, flat, gradient, alternating, and non-divisible grids', () => {
    expect(DEFAULT_DHASH_THRESHOLD).toBe(6);
    expect(dhashRgb(new Uint8Array(0), 0, 0)).toBe(0n);
    expect(dhashRgba(new Uint8ClampedArray(0), 0, 10)).toBe(0n);
    expect(() => dhashRgb(new Uint8Array(10), 9, 8)).toThrow(/image buffer/i);

    const flat = makeRgb(18, 16, () => [120, 80, 40]);
    expect(dhashRgb(flat, 18, 16)).toBe(0n);

    const dec = makeRgb(18, 16, (x) => {
      const v = 255 - x * 12;
      return [v, v, v];
    });
    expect(dhashRgb(dec, 18, 16)).toBe(0xffff_ffff_ffff_ffffn);
    expect(formatDhash(dhashRgb(dec, 18, 16))).toBe('ffffffffffffffff');

    const inc = makeRgb(18, 16, (x) => {
      const v = x * 12;
      return [v, v, v];
    });
    expect(dhashRgb(inc, 18, 16)).toBe(0n);
    expect(formatDhash(dhashRgb(inc, 18, 16))).toBe('0000000000000000');

    // Exact 9x8 alternating bright/dark columns -> bits 0, 2, 4, 6 set in every row (0x55 per byte).
    const alt = makeRgb(9, 8, (x) => (x % 2 === 0 ? [240, 240, 240] : [10, 10, 10]));
    expect(dhashRgb(alt, 9, 8)).toBe(0x5555_5555_5555_5555n);

    // Non-divisible width 10: xEdges = [0,1,2,3,4,5,6,7,8,10], so tile 8 has width 2 while tiles 0..7 have width 1.
    // Uniform value across tiles 7 and 8 must compare equal via cross-multiplication (bit 7 = 0).
    const unevenEqual = makeRgb(10, 8, () => [100, 100, 100]);
    expect(dhashRgb(unevenEqual, 10, 8)).toBe(0n);
    // Tile 7 (x=7) = 101 vs Tile 8 (x=8,9) = [100, 101] -> mean(tile 7) = 101 > mean(tile 8) = 100.5 -> bit 7 set on all 8 rows!
    const unevenStrict = makeRgb(10, 8, (x) => {
      if (x === 7) return [101, 101, 101];
      if (x === 8) return [100, 100, 100];
      if (x === 9) return [101, 101, 101];
      return [0, 0, 0];
    });
    expect(dhashRgb(unevenStrict, 10, 8)).toBe(0x8080_8080_8080_8080n);

    // RGBA must match RGB bit-for-bit regardless of alpha values.
    const rgba = rgbToRgba(alt, (i) => (i * 73) & 0xff);
    expect(dhashRgba(rgba, 9, 8)).toBe(dhashRgb(alt, 9, 8));
  });

  it('matches Rust folo-data::dhash_image < 9x8 resize fallback and 64x48 invariance checks', () => {
    // Mirrors crates/folo-data/src/audit.rs:763-771.
    expect(dhashRgb(makeRgb(4, 3, () => [120, 80, 40]), 4, 3)).toBe(0n);
    const tiny = makeRgb(5, 4, (x) => {
      const v = 255 - x * 50;
      return [v, v, v];
    });
    expect(dhashRgb(tiny, 5, 4)).toBe(0xffff_ffff_ffff_ffffn);

    // Wide-short image triggers box prefilter along X while height < 8.
    const wideShort = makeRgb(36, 4, (x) => {
      const v = Math.max(0, 255 - x * 7);
      return [v, v, v];
    });
    expect(dhashRgb(wideShort, 36, 4)).toBe(0xffff_ffff_ffff_ffffn);

    // Mirrors crates/folo-data/src/audit.rs:713-736.
    const scene = makeRgb(64, 48, (x, y) => [
      Math.min(255, x * 4 + (y > 24 ? 40 : 0)),
      (x * 3 + y * 2) % 255,
      Math.max(0, 255 - x * 3),
    ]);
    const hOrig = dhashRgb(scene, 64, 48);
    expect(hammingDistance(hOrig, hOrig)).toBe(0);

    // 1-pixel noise perturbation stays within distance <= 1.
    const noisy = new Uint8Array(scene);
    noisy[(10 * 64 + 12) * 3] = 255;
    expect(hammingDistance(hOrig, dhashRgb(noisy, 64, 48))).toBeLessThanOrEqual(1);

    // Horizontal mirror is perceptually distinct (distance >> 6).
    const mirrored = makeRgb(64, 48, (x, y) => {
      const off = (y * 64 + (63 - x)) * 3;
      return [scene[off]!, scene[off + 1]!, scene[off + 2]!];
    });
    expect(hammingDistance(hOrig, dhashRgb(mirrored, 64, 48))).toBeGreaterThanOrEqual(20);
  });

  it('formats, parses, and computes exact 64-bit Hamming distances', () => {
    expect(formatDhash(0x0012_abcd_0000_00ffn)).toBe('0012abcd000000ff');
    expect(parseDhash('0012abcd000000ff')).toBe(0x0012_abcd_0000_00ffn);
    expect(parseDhash('0x0012ABCD000000FF')).toBe(0x0012_abcd_0000_00ffn);
    expect(parseDhash('')).toBeNull();
    expect(parseDhash('abcd')).toBeNull();
    expect(parseDhash('0012abcd000000ff0')).toBeNull();
    expect(parseDhash('zzzzzzzzzzzzzzzz')).toBeNull();

    expect(hammingDistance(0n, 0xffff_ffff_ffff_ffffn)).toBe(64);
    expect(hammingDistance(0x0000_0000_ffff_ffffn, 0xffff_ffff_0000_0000n)).toBe(64);
    expect(hammingDistance(0x0000_0000_ffff_ffffn, 0n)).toBe(32);
    for (let bit = 0; bit < 64; bit++) {
      expect(hammingDistance(0n, 1n << BigInt(bit))).toBe(1);
    }
  });

  it('computes exact 64x36 local luma grids (including <64/<36 fallback) and early-aborts on the 7th changed cell', () => {
    expect(LUMA_GRID_W).toBe(64);
    expect(LUMA_GRID_H).toBe(36);
    expect(LUMA_GRID_LEN).toBe(2304);
    expect(LUMA_CELL_DIFF_THRESH).toBe(10);
    expect(LUMA_MAX_DIFF_CELLS).toBe(6);

    // Exact BT.601 rounded integer mean: (77*100 + 150*150 + 29*200 + 128) / 256 = floor(36128 / 256) = 141.
    const flat = makeRgb(128, 72, () => [100, 150, 200]);
    const gRgb = lumaGrid64x36Rgb(flat, 128, 72);
    const gRgba = lumaGrid64x36Rgba(rgbToRgba(flat, (i) => i & 0xff), 128, 72);
    expect(gRgb.length).toBe(LUMA_GRID_LEN);
    expect(gRgb.every((v) => v === 141)).toBe(true);
    expect(gRgba).toEqual(gRgb);

    // Sub-grid dimensions (<64 and <36): nearest-column/row fallback with area = 1 per cell.
    const tiny = makeRgb(16, 9, (x, y) => {
      const v = (x * 13 + y * 5) & 0xff;
      return [v, v, v];
    });
    const gTiny = lumaGrid64x36Rgb(tiny, 16, 9);
    expect(gTiny.length).toBe(LUMA_GRID_LEN);
    for (let gy = 0; gy < 36; gy++) {
      const sy = Math.floor((gy * 9) / 36);
      for (let gx = 0; gx < 64; gx++) {
        const sx = Math.floor((gx * 16) / 64);
        expect(gTiny[gy * 64 + gx]).toBe((sx * 13 + sy * 5) & 0xff);
      }
    }

    // Threshold & early-abort: 6 differing cells => near-duplicate (true); 7th differing cell => distinct (false) without scanning all 2304 cells.
    const base = new Uint8Array(LUMA_GRID_LEN).fill(100);
    const sixDiff = new Uint8Array(base);
    for (let i = 0; i < 6; i++) sixDiff[i] = 110;
    expect(lumaGridsNearDuplicate(base, sixDiff)).toBe(true);

    const sevenDiff = new Uint8Array(sixDiff);
    sevenDiff[6] = 110;
    let reads = 0;
    const spied = new Proxy(sevenDiff, {
      get(target, prop) {
        if (typeof prop === 'string' && /^\d+$/.test(prop)) reads++;
        return Reflect.get(target, prop, target);
      },
    });
    expect(lumaGridsNearDuplicate(base, spied)).toBe(false);
    expect(reads).toBe(7);
  });

  it('matches Rust-generated golden dHash and 64x36 luma vectors on nonuniform RGB and uneven dimensions', () => {
    const fnv1a32 = (bytes: Uint8Array): string => {
      let h = 0x811c9dc5;
      for (let i = 0; i < bytes.length; i++) h = Math.imul(h ^ bytes[i]!, 0x01000193);
      return (h >>> 0).toString(16).padStart(8, '0');
    };
    const cases: { w: number; h: number; dhash: string; fnv: string; sample: number[] }[] = [
      { w: 17, h: 13, dhash: 'f555a57a538cfc88', fnv: '1f9ac51c', sample: [46, 100, 127, 98, 98] },
      { w: 80, h: 50, dhash: 'aa5595aa5295aaca', fnv: '86015f77', sample: [46, 77, 142, 157, 73] },
      { w: 7, h: 5, dhash: '36f6e0c0c0c08000', fnv: 'fb2dbbed', sample: [46, 94, 170, 79, 79] },
      { w: 23, h: 5, dhash: '81832e0a3a3270c4', fnv: '507f9e43', sample: [46, 148, 41, 76, 76] },
    ];
    for (const c of cases) {
      const rgb = makeRgb(c.w, c.h, (x, y) => [
        (x * 37 + y * 17 + x * y * 3) % 251,
        (x * 13 + y * 53 + 29) % 256,
        255 - ((x * 23 + y * 11) % 256),
      ]);
      expect(formatDhash(dhashRgb(rgb, c.w, c.h))).toBe(c.dhash);
      const grid = lumaGrid64x36Rgb(rgb, c.w, c.h);
      expect(fnv1a32(grid)).toBe(c.fnv);
      expect([grid[0], grid[31], grid[64 * 17 + 33], grid[64 * 35 + 62], grid[64 * 35 + 63]]).toEqual(c.sample);
    }
  });
});

describe('sampling', () => {
  it('bounds a 30-minute clip to <= 360 frames with burst resets, final-second coverage, and strict guard gaps', () => {
    const plan = planVideoSampling([{ clip: 'session_30m.mp4', durationSec: 1800, fps: 6 }]);

    // Bounded total sample count across both pools.
    expect(plan.samples.length).toBeGreaterThan(0);
    expect(plan.samples.length).toBeLessThanOrEqual(360);
    expect(plan.samples.length + plan.representativeHoldout.length).toBeLessThanOrEqual(360);

    // Representative holdout carved out BEFORE hard-frame ranking and completely disjoint from scan pool.
    expect(plan.representativeHoldout.length).toBe(15);
    expect(plan.representativeHoldout.every((p) => p.representative && p.splitRole === 'test')).toBe(true);
    expect(plan.samples.every((p) => !p.representative && p.splitRole !== 'test')).toBe(true);

    // Final-second reach (>= 1795s) without seeking past EOF.
    const allPts = [...plan.samples, ...plan.representativeHoldout];
    const maxTsSec = Math.max(...allPts.map((p) => p.timestampMs)) / 1000;
    expect(maxTsSec).toBeGreaterThanOrEqual(1795);
    expect(maxTsSec).toBeLessThanOrEqual(1799.95);

    // Monotonic timestamps and exact burst boundaries (`isBurstStart` set on every burst's first frame).
    const burstStarts = plan.samples.filter((p) => p.isBurstStart);
    expect(burstStarts.length).toBeGreaterThanOrEqual(20);
    const seenBursts = new Set<number>();
    for (let i = 0; i < plan.samples.length; i++) {
      const cur = plan.samples[i]!;
      if (i > 0) expect(cur.timestampMs).toBeGreaterThan(plan.samples[i - 1]!.timestampMs);
      if (cur.isBurstStart) {
        expect(seenBursts.has(cur.burstId)).toBe(false);
        seenBursts.add(cur.burstId);
      } else {
        expect(seenBursts.has(cur.burstId)).toBe(true);
      }
    }

    // Strict 15s guard gap between train, val, and test timestamps.
    const trainPts = plan.samples.filter((p) => p.splitRole === 'train');
    const valPts = plan.samples.filter((p) => p.splitRole === 'val');
    const testPts = plan.representativeHoldout;
    expect(trainPts.length).toBeGreaterThan(0);
    expect(valPts.length).toBeGreaterThan(0);

    const maxTrainMs = Math.max(...trainPts.map((p) => p.timestampMs));
    const minValMs = Math.min(...valPts.map((p) => p.timestampMs));
    const maxValMs = Math.max(...valPts.map((p) => p.timestampMs));
    const minTestMs = Math.min(...testPts.map((p) => p.timestampMs));
    expect(minValMs - maxTrainMs).toBeGreaterThanOrEqual(15_000);
    expect(minTestMs - maxValMs).toBeGreaterThanOrEqual(15_000);

    // Explicit train-only 30-min clip distributes 60 x 6 = 360 burst frames all the way to the final second.
    const trainOnly = planVideoSampling([{ clip: 'train_30m.mp4', durationSec: 1800, fps: 6, role: 'train' }]);
    expect(trainOnly.samples.length).toBe(360);
    expect(trainOnly.representativeHoldout.length).toBe(0);
    expect(trainOnly.samples.filter((p) => p.isBurstStart).length).toBe(60);
    expect(trainOnly.samples[0]!.timestampMs).toBe(0);
    expect(trainOnly.samples[trainOnly.samples.length - 1]!.timestampMs / 1000).toBeGreaterThanOrEqual(1795);

    // Deterministic repeatability.
    expect(planVideoSampling([{ clip: 'session_30m.mp4', durationSec: 1800, fps: 6 }])).toEqual(plan);
  });

  it('uses whole-clip separation for multi-clip inputs and reports 2-clip val time blocks', () => {
    const three = planVideoSampling([
      { clip: 'game.mp4', durationSec: 120, fps: 30 },
      { clip: 'game2.mp4', durationSec: 120, fps: 30 },
      { clip: 'game3.mp4', durationSec: 120, fps: 30 },
    ]);

    expect(three.samples.filter((p) => p.clip === 'game.mp4').every((p) => p.splitRole === 'train')).toBe(true);
    expect(three.samples.filter((p) => p.clip === 'game2.mp4').every((p) => p.splitRole === 'val')).toBe(true);
    expect(three.samples.some((p) => p.clip === 'game3.mp4')).toBe(false);
    expect(three.representativeHoldout.length).toBe(15);
    expect(three.representativeHoldout.every((p) => p.clip === 'game3.mp4' && p.splitRole === 'test' && p.representative)).toBe(true);
    expect(three.clipRanges.every((r) => r.source === 'whole_clip')).toBe(true);

    // Two auto clips: clip 2 -> untouched test, clip 1 -> train + val time block with warning.
    const two = planVideoSampling([
      { clip: 'clip1.mp4', durationSec: 120 },
      { clip: 'clip2.mp4', durationSec: 120 },
    ]);
    expect(two.representativeHoldout.every((p) => p.clip === 'clip2.mp4' && p.splitRole === 'test')).toBe(true);
    expect(two.clipRanges.some((r) => r.clip === 'clip1.mp4' && r.splitRole === 'val' && r.source === 'time_block')).toBe(true);
    expect(two.warnings.some((w) => /time block/i.test(w))).toBe(true);

    // Short uniform clip emits a single contiguous burst (burstId = 0, isBurstStart only on frame 0).
    const shortPlan = planVideoSampling([{ clip: 'short.mp4', durationSec: 5, role: 'train' }]);
    expect(shortPlan.samples.length).toBe(10);
    expect(shortPlan.samples.every((p) => p.burstId === 0)).toBe(true);
    expect(shortPlan.samples.filter((p) => p.isBurstStart).length).toBe(1);
    expect(shortPlan.samples[0]!.isBurstStart).toBe(true);

    // Single-burst fallback on a long clip spreads all budgeted frames to EOF instead of packing at t=0.
    const sparse = planVideoSampling([{ clip: 'long.mp4', durationSec: 120, role: 'train' }], { maxSamples: 8, burstFrames: 6 });
    expect(sparse.samples.length).toBe(8);
    expect(sparse.samples[0]!.timestampMs).toBe(0);
    expect(sparse.samples.at(-1)!.timestampMs / 1000).toBeGreaterThanOrEqual(119.5);

    // Single auto clip with testFraction: 0 still carves the requested validation block with guard gap.
    const noTest = planVideoSampling([{ clip: 'session_30m.mp4', durationSec: 1800, fps: 6 }], { testFraction: 0, valFraction: 0.2, guardGapSec: 15 });
    expect(noTest.representativeHoldout.length).toBe(0);
    const noTestTrain = noTest.clipRanges.find((r) => r.splitRole === 'train')!;
    const noTestVal = noTest.clipRanges.find((r) => r.splitRole === 'val')!;
    expect(noTestTrain).toBeDefined();
    expect(noTestVal).toBeDefined();
    expect(noTestVal.startSec - noTestTrain.endSec).toBeGreaterThanOrEqual(15 - 1e-6);
    expect(noTest.samples.some((p) => p.splitRole === 'val')).toBe(true);
    expect(noTest.warnings.some((w) => /test sampling is disabled/i.test(w))).toBe(true);
  });
});

describe('signals', () => {
  it('scores borderline confidence and overlapping multi-class ambiguity while ignoring confident clean frames', () => {
    expect(boxIoU(box(0, 0, 0, 100, 100), box(0, 0, 0, 100, 100))).toBe(1);
    expect(boxIoU(box(0, 0, 0, 50, 50), box(0, 100, 100, 150, 150))).toBe(0);

    const confident = scoreUncertainty([box(0, 10, 10, 80, 80, 0.94), box(1, 200, 200, 280, 280, 0.88)]);
    expect(confident.score).toBe(0);
    expect(confident.uncertainCount).toBe(0);
    expect(confident.ambiguousPairs).toBe(0);
    expect(confident.detail).toBeNull();

    const nearThresh = scoreUncertainty([box(0, 10, 10, 80, 80, 0.28)]);
    const upperBand = scoreUncertainty([box(0, 10, 10, 80, 80, 0.56)]);
    expect(nearThresh.uncertainCount).toBe(1);
    expect(nearThresh.score).toBeGreaterThan(upperBand.score);
    expect(nearThresh.minScore).toBe(0.28);
    expect(nearThresh.detail).toContain('borderline');

    const conflict = scoreUncertainty([
      box(0, 100, 100, 200, 200, 0.85, 'car'),
      box(1, 104, 102, 198, 202, 0.82, 'truck'),
    ]);
    expect(conflict.ambiguousPairs).toBe(1);
    expect(conflict.score).toBeGreaterThan(0.7);
    expect(conflict.detail).toContain('class conflict');

    // Boxes below confThreshold are ignored for minScore and ambiguousPairs.
    const subThresh = scoreUncertainty([
      box(0, 100, 100, 200, 200, 0.9, 'car'),
      box(1, 102, 102, 198, 198, 0.05, 'truck'),
    ], { confThreshold: 0.25 });
    expect(subThresh.score).toBe(0);
    expect(subThresh.ambiguousPairs).toBe(0);
    expect(subThresh.minScore).toBe(0.9);
  });

  it('detects interior disappearances, bridged flickers, empty drops, border exits, burst resets, and IoU fallback', () => {
    const W = 1000;
    const H = 1000;

    // 1. Interior disappearance + bridged 1-frame flicker boost.
    const det = new DisappearanceDetector();
    expect(det.update([trackedBox(1, 0, 400, 400, 480, 480), trackedBox(2, 0, 700, 700, 760, 760)], W, H).score).toBe(0);
    expect(det.update([trackedBox(1, 0, 410, 400, 490, 480), trackedBox(2, 0, 700, 700, 760, 760)], W, H).score).toBe(0);
    const drop = det.update([trackedBox(2, 0, 700, 700, 760, 760)], W, H);
    expect(drop.disappearedCount).toBe(1);
    expect(drop.emptyDrop).toBe(false);
    expect(drop.score).toBeGreaterThan(0.6);

    const flicker = det.update([trackedBox(1, 0, 430, 400, 510, 480), trackedBox(2, 0, 700, 700, 760, 760)], W, H);
    expect(flicker.bridgedFlickerCount).toBe(1);
    expect(flicker.score).toBeGreaterThan(drop.score);

    // 1b. Bridged 2-frame flicker even when tracker assigns a fresh track_id upon reappearance.
    det.reset();
    det.update([trackedBox(5, 0, 400, 400, 480, 480)], W, H);
    det.update([trackedBox(5, 0, 405, 400, 485, 480)], W, H);
    expect(det.update([], W, H).disappearedCount).toBe(1);
    expect(det.update([], W, H).disappearedCount).toBe(0);
    const reIdFlicker = det.update([trackedBox(42, 0, 415, 400, 495, 480)], W, H);
    expect(reIdFlicker.bridgedFlickerCount).toBe(1);
    expect(reIdFlicker.score).toBeGreaterThan(drop.score);

    // 2. Viewport-border exit does NOT trigger disappearance.
    det.reset();
    det.update([trackedBox(10, 0, 120, 400, 200, 480)], W, H);
    det.update([trackedBox(10, 0, 55, 400, 135, 480)], W, H);
    const borderExit = det.update([], W, H);
    expect(borderExit.disappearedCount).toBe(0);
    expect(borderExit.emptyDrop).toBe(false);
    expect(borderExit.score).toBe(0);

    // 3. Sudden empty-frame drop when sole interior object vanishes.
    det.reset();
    det.update([trackedBox(20, 0, 450, 450, 530, 530)], W, H);
    det.update([trackedBox(20, 0, 455, 450, 535, 530)], W, H);
    const emptyDrop = det.update([], W, H);
    expect(emptyDrop.disappearedCount).toBe(1);
    expect(emptyDrop.emptyDrop).toBe(true);
    expect(emptyDrop.score).toBeGreaterThan(drop.score);

    // 4. Burst boundary `reset()` prevents false cross-window disappearance.
    det.reset();
    det.update([trackedBox(30, 0, 400, 400, 500, 500)], W, H);
    det.update([trackedBox(30, 0, 405, 400, 505, 500)], W, H);
    det.reset();
    const afterBurstJump = det.update([trackedBox(99, 1, 200, 200, 260, 260)], W, H);
    expect(afterBurstJump.disappearedCount).toBe(0);
    expect(afterBurstJump.score).toBe(0);

    // 5. Greedy IoU fallback works cleanly without explicit `track_id`s (server predict mode).
    const fallback = new DisappearanceDetector();
    expect(fallback.update([box(0, 300, 300, 380, 380)], W, H).score).toBe(0);
    expect(fallback.update([box(0, 310, 300, 390, 380)], W, H).score).toBe(0);
    const fallbackDrop = fallback.update([], W, H);
    expect(fallbackDrop.disappearedCount).toBe(1);
    expect(fallbackDrop.emptyDrop).toBe(true);
    const fallbackFlicker = fallback.update([box(0, 330, 300, 410, 380)], W, H);
    expect(fallbackFlicker.bridgedFlickerCount).toBe(1);
    expect(fallbackFlicker.score).toBeGreaterThan(0.8);
  });

  it('scores two-model disagreement across misses, extras, class mismatches, and confidence gaps', () => {
    const a = box(0, 100, 100, 200, 200, 0.9, 'person');
    const identical = scoreModelDisagreement([a], [a]);
    expect(identical.score).toBe(0);
    expect(identical.detail).toBeNull();

    const missed = scoreModelDisagreement([a], [a, box(0, 400, 400, 480, 480, 0.85, 'person')]);
    expect(missed.unmatchedCompare).toBe(1);
    expect(missed.unmatchedPrimary).toBe(0);
    expect(missed.score).toBeGreaterThan(0.6);

    const extra = scoreModelDisagreement([a, box(1, 400, 400, 480, 480, 0.7, 'car')], [a]);
    expect(extra.unmatchedPrimary).toBe(1);
    expect(extra.unmatchedCompare).toBe(0);
    expect(extra.score).toBeGreaterThan(0.6);

    const clsDiff = scoreModelDisagreement([a], [box(2, 102, 98, 202, 200, 0.88, 'cyclist')]);
    expect(clsDiff.classMismatches).toBe(1);
    expect(clsDiff.unmatchedPrimary).toBe(0);
    expect(clsDiff.unmatchedCompare).toBe(0);
    expect(clsDiff.score).toBeGreaterThan(0.7);

    const confGap = scoreModelDisagreement([box(0, 100, 100, 200, 200, 0.92)], [box(0, 100, 100, 200, 200, 0.35)]);
    expect(confGap.maxConfGap).toBeCloseTo(0.57, 6);
    expect(confGap.score).toBeGreaterThan(0.5);

    const smallGap = scoreModelDisagreement([box(0, 100, 100, 200, 200, 0.9)], [box(0, 100, 100, 200, 200, 0.85)]);
    expect(smallGap.score).toBe(0);
  });
});

describe('ranking', () => {
  function makeCandidate(overrides: Partial<CandidateFrame> & { id: string; dhash: bigint }): CandidateFrame {
    const u = overrides.uncertaintyScore ?? 0;
    const d = overrides.disappearanceScore ?? 0;
    const g = overrides.disagreementScore ?? 0;
    return {
      id: overrides.id,
      clip: overrides.clip ?? 'clip.mp4',
      timestampMs: overrides.timestampMs ?? 0,
      frameIndex: overrides.frameIndex ?? 0,
      width: overrides.width ?? 640,
      height: overrides.height ?? 360,
      dhash: overrides.dhash,
      lumaGrid: overrides.lumaGrid,
      contentKey: overrides.contentKey,
      boxes: overrides.boxes ?? [],
      reasons: overrides.reasons ?? ['uncertain'],
      detail: overrides.detail ?? 'signal',
      uncertaintyScore: u,
      disappearanceScore: d,
      disagreementScore: g,
      priorityScore: overrides.priorityScore ?? computePriorityScore({ uncertaintyScore: u, disappearanceScore: d, disagreementScore: g }),
      splitHint: overrides.splitHint ?? 'train',
      representative: overrides.representative,
    };
  }

  it('deterministically selects a diverse top-50 budget independent of input permutation', () => {
    expect(DEFAULT_REVIEW_BUDGET).toBe(50);
    const reasonsCycle: SelectionReason[] = ['uncertain', 'disappeared', 'disagreement', 'empty_frame'];
    const pool: CandidateFrame[] = [];
    for (let i = 0; i < 90; i++) {
      const r = reasonsCycle[i % reasonsCycle.length]!;
      pool.push(
        makeCandidate({
          id: `f_${String(i).padStart(3, '0')}`,
          clip: 'game.mp4',
          timestampMs: i * 1000,
          frameIndex: i * 6,
          dhash: sceneDhash(i),
          reasons: [r],
          priorityScore: 0.95 - i * 0.005,
          splitHint: 'train',
        }),
      );
    }

    const forward = selectReviewFrames(pool);
    const reversed = selectReviewFrames([...pool].reverse());
    expect(forward.selected.length).toBe(50);
    expect(reversed.selected.map((f) => f.id)).toEqual(forward.selected.map((f) => f.id));
    expect(forward.reasonCounts.uncertain).toBeGreaterThan(0);
    expect(forward.reasonCounts.disappeared).toBeGreaterThan(0);
    expect(forward.reasonCounts.disagreement).toBeGreaterThan(0);
    expect(forward.reasonCounts.empty_frame).toBeGreaterThan(0);
  });

  it('deduplicates a 30s clip repeated 60x across 30 minutes and prevents any cross-split leakage', () => {
    // 20 distinct scenes inside a 30s loop, repeated 60x across 1800s (train, val, and representative test).
    const loopFrames = 20;
    const loopHashes = Array.from({ length: loopFrames }, (_, i) => sceneDhash(1000 + i));
    const candidates: CandidateFrame[] = [];

    // Reserve representative test frames from the final 270s (loops 51..59).
    for (let k = 0; k < 10; k++) {
      const tsSec = 1530 + k * 25;
      const sceneIdx = Math.floor(tsSec % 30) % loopFrames;
      candidates.push(
        makeCandidate({
          id: `rep_${k}`,
          clip: 'loop_30m.mp4',
          timestampMs: tsSec * 1000,
          frameIndex: tsSec * 6,
          dhash: loopHashes[sceneIdx]!,
          reasons: ['representative_holdout'],
          priorityScore: 0,
          splitHint: 'test',
          representative: true,
        }),
      );
    }

    // Hard candidates across 60 loops spanning train (0..1140s) and val (1155..1515s).
    for (let loop = 0; loop < 50; loop++) {
      for (let s = 0; s < loopFrames; s++) {
        const tsSec = loop * 30 + s * 1.5;
        if (tsSec > 1515) continue;
        if (tsSec > 1140 && tsSec < 1155) continue;
        const splitHint = tsSec <= 1140 ? 'train' : 'val';
        candidates.push(
          makeCandidate({
            id: `cand_${loop}_${s}`,
            clip: 'loop_30m.mp4',
            timestampMs: Math.round(tsSec * 1000),
            frameIndex: Math.round(tsSec * 6),
            dhash: loopHashes[s]!,
            reasons: ['uncertain'],
            priorityScore: 0.9 - (s * 0.01) - (loop * 0.0005),
            splitHint,
          }),
        );
      }
    }

    const res = selectReviewFrames(candidates, { budget: 50, guardGapSec: 15 });
    expect(res.droppedDuplicates).toBeGreaterThan(500);
    expect(res.representativeTest.length).toBeGreaterThan(0);
    expect(res.warnings.length).toBeGreaterThan(0);
    expect(res.warnings.some((w) => /leaking across/i.test(w))).toBe(true);

    // Zero near-duplicates anywhere across selected + representativeTest combined.
    const combined = [...res.representativeTest, ...res.selected];
    for (let i = 0; i < combined.length; i++) {
      for (let j = i + 1; j < combined.length; j++) {
        expect(hammingDistance(combined[i]!.dhash, combined[j]!.dhash)).toBeGreaterThan(DEFAULT_DHASH_THRESHOLD);
      }
    }
  });

  it('enforces cross-split same-clip guardGapSec even when frames are visually distinct', () => {
    const candidates: CandidateFrame[] = [
      makeCandidate({ id: 'rep_test', clip: 'c1.mp4', timestampMs: 100_000, dhash: sceneDhash(1), splitHint: 'test', representative: true, reasons: ['representative_holdout'], priorityScore: 0 }),
      makeCandidate({ id: 'val_too_close', clip: 'c1.mp4', timestampMs: 92_000, dhash: sceneDhash(2), splitHint: 'val', priorityScore: 0.95 }),
      makeCandidate({ id: 'val_safe', clip: 'c1.mp4', timestampMs: 80_000, dhash: sceneDhash(3), splitHint: 'val', priorityScore: 0.85 }),
      makeCandidate({ id: 'train_too_close_to_val', clip: 'c1.mp4', timestampMs: 70_000, dhash: sceneDhash(4), splitHint: 'train', priorityScore: 0.80 }),
      makeCandidate({ id: 'train_safe', clip: 'c1.mp4', timestampMs: 50_000, dhash: sceneDhash(5), splitHint: 'train', priorityScore: 0.75 }),
    ];

    const res = selectReviewFrames(candidates, { guardGapSec: 15 });
    expect(res.droppedGuardGap).toBe(2);
    expect(res.selected.map((f) => f.id)).toEqual(['val_safe', 'train_safe']);
    expect(res.warnings.some((w) => /guard gap/i.test(w))).toBe(true);
  });

  it('produces honest matched-settings before/after verdicts, surfacing regressions and split disclosures', () => {
    const base: EvalRunSnapshot = {
      modelId: 'm_base',
      modelName: 'folo-s v1',
      split: 'test',
      splitRole: 'untouched_test',
      imgsz: 640,
      conf: 0.25,
      iou: 0.7,
      images: 120,
      boxes: 480,
      map50: 0.72,
      map50_95: 0.50,
      precision: 0.78,
      recall: 0.69,
      perClass: [
        { class: 0, name: 'player', map50: 0.80, map50_95: 0.56, precision: 0.82, recall: 0.76 },
        { class: 1, name: 'boss', map50: 0.64, map50_95: 0.44, precision: 0.74, recall: 0.62 },
      ],
    };

    // Genuine improvement on untouched test.
    const improved = compareBeforeAfter(base, {
      ...base,
      modelId: 'm_ft',
      modelName: 'folo-s ft',
      map50: 0.79,
      map50_95: 0.57,
      precision: 0.83,
      recall: 0.75,
      perClass: [
        { class: 0, name: 'player', map50: 0.85, map50_95: 0.62, precision: 0.86, recall: 0.80 },
        { class: 1, name: 'boss', map50: 0.73, map50_95: 0.52, precision: 0.80, recall: 0.70 },
      ],
    });
    expect(improved.settingsMatched).toBe(true);
    expect(improved.verdict).toBe('improved');
    expect(improved.deltas.map50_95).toBeCloseTo(0.07, 6);
    expect(improved.improvedClasses).toEqual(['player', 'boss']);
    expect(improved.regressedClasses).toEqual([]);
    expect(improved.disclosure).toBeNull();

    // Honest regression surfacing regressed class.
    const regressed = compareBeforeAfter(base, {
      ...base,
      modelId: 'm_bad',
      modelName: 'folo-s bad',
      map50: 0.68,
      map50_95: 0.45,
      precision: 0.72,
      recall: 0.66,
      perClass: [
        { class: 0, name: 'player', map50: 0.79, map50_95: 0.55, precision: 0.81, recall: 0.75 },
        { class: 1, name: 'boss', map50: 0.57, map50_95: 0.35, precision: 0.63, recall: 0.57 },
      ],
    });
    expect(regressed.verdict).toBe('regressed');
    expect(regressed.regressedClasses).toEqual(['player', 'boss']);
    expect(regressed.deltas.map50_95).toBeCloseTo(-0.05, 6);

    // Mixed trade-off: overall mAP up slightly, but one class regressed -> NEVER hidden as 'improved'.
    const mixed = compareBeforeAfter(base, {
      ...base,
      modelId: 'm_mix',
      modelName: 'folo-s mix',
      map50: 0.75,
      map50_95: 0.52,
      precision: 0.73,
      recall: 0.76,
      perClass: [
        { class: 0, name: 'player', map50: 0.88, map50_95: 0.64, precision: 0.84, recall: 0.84 },
        { class: 1, name: 'boss', map50: 0.62, map50_95: 0.40, precision: 0.62, recall: 0.68 },
      ],
    });
    expect(mixed.verdict).toBe('mixed');
    expect(mixed.improvedClasses).toEqual(['player']);
    expect(mixed.regressedClasses).toEqual(['boss']);

    // Unmatched settings: different imgsz and conf + preset explanation.
    const unmatched = compareBeforeAfter(
      { ...base, presetOrResolutionNote: 'Balanced preset (imgsz=640)' },
      { ...base, modelId: 'm_unmatched', imgsz: 512, conf: 0.35, map50_95: 0.65, presetOrResolutionNote: 'Balanced preset (imgsz=512)' },
    );
    expect(unmatched.settingsMatched).toBe(false);
    expect(unmatched.verdict).toBe('unmatched');
    expect(unmatched.settingDifferences.some((d) => /imgsz=640.*imgsz=512/.test(d))).toBe(true);
    expect(unmatched.settingDifferences.some((d) => /conf=0\.25.*conf=0\.35/.test(d))).toBe(true);
    expect(unmatched.settingDifferences.some((d) => /Balanced preset/.test(d))).toBe(true);

    // Unchanged within tolerance.
    const unchanged = compareBeforeAfter(base, {
      ...base,
      modelId: 'm_same',
      modelName: 'folo-s same',
      map50_95: 0.5004,
      map50: 0.7203,
    });
    expect(unchanged.settingsMatched).toBe(true);
    expect(unchanged.verdict).toBe('unchanged');

    // Checkpoint validation disclosure vs untouched test.
    const valBefore: EvalRunSnapshot = { ...base, split: 'val', splitRole: 'checkpoint_val' };
    const valAfter: EvalRunSnapshot = { ...valBefore, modelId: 'm_val_ft', map50_95: 0.55, map50: 0.76 };
    const onVal = compareBeforeAfter(valBefore, valAfter);
    expect(onVal.verdict).toBe('improved');
    expect(onVal.splitRole).toBe('checkpoint_val');
    expect(onVal.disclosure).not.toBeNull();
    expect(onVal.disclosure!).toMatch(/checkpoint/i);
  });

  it('preserves static-camera moving-subject frames while blocking cross-clip near/exact copies and preserving classic dHash mode', () => {
    // Build stationary 800x450 court background with strong monotonic lighting so global 9x8 dHash collides across frames.
    const W = 800;
    const H = 450;
    const baseCourt = new Uint8Array(W * H * 3);
    for (let y = 0; y < H; y++) {
      const rowLuma = y < 90 ? 225 : y > 390 ? 215 : 235;
      for (let x = 0; x < W; x++) {
        const grad = Math.floor((x * 185) / W);
        const line = (y === 225 || x === 400) ? 15 : 0;
        const v = Math.min(255, Math.max(0, rowLuma - grad + line));
        const off = (y * W + x) * 3;
        baseCourt[off] = v;
        baseCourt[off + 1] = Math.max(0, v - 10);
        baseCourt[off + 2] = Math.max(0, v - 20);
      }
    }

    const paintSubject = (sx: number, sy: number, sw = 28, sh = 48): Uint8Array => {
      const buf = new Uint8Array(baseCourt);
      for (let y = sy; y < sy + sh; y++) {
        for (let x = sx; x < sx + sw; x++) {
          const off = (y * W + x) * 3;
          // Moderate-contrast jersey (~50 luma below background) leaves global 9x8 tile ordering intact while shifting ~12 64x36 cells.
          buf[off] = Math.max(0, buf[off]! - 55);
          buf[off + 1] = Math.max(0, buf[off + 1]! - 55);
          buf[off + 2] = Math.max(0, buf[off + 2]! - 55);
        }
      }
      return buf;
    };

    const positions: [number, number][] = [
      [80, 170],
      [200, 180],
      [330, 195],
      [460, 175],
      [590, 200],
      [700, 185],
    ];
    const frames = positions.map(([px, py], i) => {
      const rgb = paintSubject(px, py);
      return {
        rgb,
        candidate: makeCandidate({
          id: `court_${i}`,
          clip: 'game2.mp4',
          timestampMs: i * 1000,
          frameIndex: i * 6,
          width: W,
          height: H,
          dhash: dhashRgb(rgb, W, H),
          lumaGrid: lumaGrid64x36Rgb(rgb, W, H),
          priorityScore: 0.9 - i * 0.01,
          splitHint: 'train',
        }),
      };
    });

    // Global 9x8 dHash collides across every moving-subject frame on the fixed camera.
    const h0 = frames[0]!.candidate.dhash;
    for (const f of frames) expect(hammingDistance(h0, f.candidate.dhash)).toBe(0);

    // Two-stage dHash + 64x36 local luma keeps ALL 6 moving-subject frames distinct.
    const localResult = selectReviewFrames(frames.map((f) => f.candidate), { budget: 20 });
    expect(localResult.selected.length).toBe(6);
    expect(localResult.droppedDuplicates).toBe(0);

    // Classic pure dHash behavior is preserved when lumaGrid is omitted OR when useLocalLumaCheck is false.
    const withoutGrid = selectReviewFrames(
      frames.map((f) => ({ ...f.candidate, lumaGrid: undefined })),
      { budget: 20 },
    );
    expect(withoutGrid.selected.length).toBe(1);
    expect(withoutGrid.droppedDuplicates).toBe(5);

    const localDisabled = selectReviewFrames(frames.map((f) => f.candidate), { budget: 20, useLocalLumaCheck: false });
    expect(localDisabled.selected.length).toBe(1);
    expect(localDisabled.droppedDuplicates).toBe(5);

    // Cross-clip near-duplicate (JPEG-like ±4 luma jitter under a DIFFERENT clip ID) is rejected across splits.
    const jitteredRgb = new Uint8Array(frames[0]!.rgb);
    for (let i = 0; i < jitteredRgb.length; i++) {
      const delta = ((i % 9) - 4); // deterministic [-4..+4]
      jitteredRgb[i] = Math.min(255, Math.max(0, jitteredRgb[i]! + delta));
    }
    const crossClipNearCopy = makeCandidate({
      id: 'copied_val_near',
      clip: 'renamed-other-clip.mp4',
      timestampMs: 50_000,
      width: W,
      height: H,
      dhash: dhashRgb(jitteredRgb, W, H),
      lumaGrid: lumaGrid64x36Rgb(jitteredRgb, W, H),
      priorityScore: 0.95,
      splitHint: 'val',
    });
    expect(framesAreNearDuplicates(frames[0]!.candidate, crossClipNearCopy)).toBe(true);

    // Exact contentKey copy placed in representative test under another clip ID is ALWAYS blocked even with synthetic differing hashes.
    const contentKeyTrain = makeCandidate({
      ...frames[1]!.candidate,
      id: 'train_keyed',
      contentKey: 'sha256:exact-frame-copy',
    });
    const contentKeyTest = makeCandidate({
      id: 'test_keyed_other_clip',
      clip: 'another-clip-id.mp4',
      timestampMs: 120_000,
      dhash: sceneDhash(999),
      lumaGrid: new Uint8Array(LUMA_GRID_LEN).fill(250),
      contentKey: 'sha256:exact-frame-copy',
      reasons: ['representative_holdout'],
      priorityScore: 0,
      splitHint: 'test',
      representative: true,
    });
    expect(framesAreNearDuplicates(contentKeyTrain, contentKeyTest)).toBe(true);

    const crossSplitRes = selectReviewFrames([frames[0]!.candidate, crossClipNearCopy, contentKeyTrain, contentKeyTest], { budget: 20 });
    expect(crossSplitRes.representativeTest.map((f) => f.id)).toEqual(['test_keyed_other_clip']);
    expect(crossSplitRes.selected.map((f) => f.id)).toEqual(['copied_val_near']);
    expect(crossSplitRes.droppedDuplicates).toBe(2);
    expect(crossSplitRes.warnings.some((w) => /leaking across/i.test(w))).toBe(true);
  });

  it('reserves val quota under equal-priority clips and warns honestly when val is duplicated or missing', () => {
    // 57 train (clip-a) + 48 val (clip-b) + 15 representative test (clip-c), all equal priority 0.9, budget = 50.
    const candidates: CandidateFrame[] = [];
    for (let i = 0; i < 57; i++) {
      candidates.push(makeCandidate({ id: `tr_${i}`, clip: 'clip-a.mp4', timestampMs: i * 1000, dhash: sceneDhash(2000 + i), priorityScore: 0.9, splitHint: 'train' }));
    }
    for (let i = 0; i < 48; i++) {
      candidates.push(makeCandidate({ id: `va_${i}`, clip: 'clip-b.mp4', timestampMs: i * 1000, dhash: sceneDhash(3000 + i), priorityScore: 0.9, splitHint: 'val' }));
    }
    for (let i = 0; i < 15; i++) {
      candidates.push(makeCandidate({ id: `te_${i}`, clip: 'clip-c.mp4', timestampMs: i * 1000, dhash: sceneDhash(4000 + i), reasons: ['representative_holdout'], priorityScore: 0, splitHint: 'test', representative: true }));
    }

    const res = selectReviewFrames(candidates, { budget: 50 });
    expect(res.representativeTest.length).toBe(15);
    expect(res.selected.length).toBe(50);
    expect(res.selected.filter((f) => f.splitHint === 'train').length).toBe(40);
    expect(res.selected.filter((f) => f.splitHint === 'val').length).toBe(10);

    // When all val candidates are duplicates of train (with valBudgetFraction=0 so train fills first) or of representativeTest, emit honest missing-val warning.
    const dupValOfTest: CandidateFrame[] = [
      ...Array.from({ length: 12 }, (_, i) => makeCandidate({ id: `t_${i}`, clip: 'clip-a.mp4', timestampMs: i * 1000, dhash: sceneDhash(5000 + i), priorityScore: 0.9, splitHint: 'train' })),
      ...Array.from({ length: 5 }, (_, i) => makeCandidate({ id: `v_dup_${i}`, clip: 'clip-b.mp4', timestampMs: i * 1000, dhash: sceneDhash(6000 + i), priorityScore: 0.9, splitHint: 'val' })),
      ...Array.from({ length: 5 }, (_, i) => makeCandidate({ id: `rep_${i}`, clip: 'clip-c.mp4', timestampMs: i * 1000, dhash: sceneDhash(6000 + i), reasons: ['representative_holdout'], priorityScore: 0, splitHint: 'test', representative: true })),
    ];
    const dupValRes = selectReviewFrames(dupValOfTest, { budget: 20 });
    expect(dupValRes.selected.filter((f) => f.splitHint === 'val').length).toBe(0);
    expect(dupValRes.warnings.some((w) => /no validation frames survived/i.test(w))).toBe(true);

    // When val is an exact duplicate of train, zero frames leak across splits and honest warnings are emitted.
    const identicalTrainVal: CandidateFrame[] = [
      ...Array.from({ length: 8 }, (_, i) => makeCandidate({ id: `tr_only_${i}`, clip: 'clip-a.mp4', timestampMs: i * 1000, dhash: sceneDhash(7000 + i), priorityScore: 0.9, splitHint: 'train' })),
      ...Array.from({ length: 8 }, (_, i) => makeCandidate({ id: `va_copy_${i}`, clip: 'clip-b.mp4', timestampMs: i * 1000, dhash: sceneDhash(7000 + i), priorityScore: 0.9, splitHint: 'val' })),
    ];
    const identicalRes = selectReviewFrames(identicalTrainVal, { budget: 20 });
    expect(identicalRes.selected.length).toBe(8);
    expect(identicalRes.droppedDuplicates).toBe(8);
    expect(identicalRes.warnings.some((w) => /leaking across/i.test(w))).toBe(true);

    const dupValAfterTrain = selectReviewFrames(identicalTrainVal, { budget: 20, valBudgetFraction: 0 });
    expect(dupValAfterTrain.selected.filter((f) => f.splitHint === 'val').length).toBe(0);
    expect(dupValAfterTrain.warnings.some((w) => /no validation frames survived/i.test(w))).toBe(true);

    // Missing val and test entirely emits an honest holdout warning.
    const trainOnlyRes = selectReviewFrames(
      Array.from({ length: 10 }, (_, i) => makeCandidate({ id: `only_${i}`, clip: 'clip-a.mp4', timestampMs: i * 1000, dhash: sceneDhash(8000 + i), priorityScore: 0.9, splitHint: 'train' })),
      { budget: 20 },
    );
    expect(trainOnlyRes.warnings.some((w) => /no validation or untouched representative test/i.test(w))).toBe(true);

    // Non-representative `test` candidates are ignored with an explicit warning and never routed into `val`.
    const badTestRes = selectReviewFrames([
      makeCandidate({ id: 'tr_1', clip: 'a.mp4', timestampMs: 1000, dhash: sceneDhash(9001), priorityScore: 0.9, splitHint: 'train' }),
      makeCandidate({ id: 'bad_test', clip: 'c.mp4', timestampMs: 2000, dhash: sceneDhash(9002), priorityScore: 0.95, splitHint: 'test', representative: false }),
    ], { budget: 10 });
    expect(badTestRes.selected.map((f) => f.id)).toEqual(['tr_1']);
    expect(badTestRes.representativeTest).toEqual([]);
    expect(badTestRes.warnings.some((w) => /non-representative 'test'/i.test(w))).toBe(true);
  });
});
