// Deterministic unit tests for FOLO Studio video active-learning core modules.
import { describe, expect, it } from 'vitest';
import type { ModelMetrics, ScoredBox } from '$lib/api/types';
import {
  DEFAULT_DHASH_THRESHOLD, LUMA_CELL_DIFF_THRESH, LUMA_GRID_H, LUMA_GRID_LEN, LUMA_GRID_W, LUMA_MAX_DIFF_CELLS,
  dhashRgb, dhashRgba, formatDhash, hammingDistance, lumaGrid64x36Rgb, lumaGrid64x36Rgba, lumaGridsNearDuplicate, parseDhash,
} from './dhash';
import { DEFAULT_REVIEW_BUDGET, compareBeforeAfter, framesAreNearDuplicates, selectReviewFrames, type CandidateFrame, type EvalRunSnapshot } from './ranking';
import { planVideoSampling } from './sampling';
import { DisappearanceDetector, boxIoU, scoreModelDisagreement, scoreUncertainty, type SelectionReason, type TrackableBox } from './signals';

function makeRgb(width: number, height: number, pixel: (x: number, y: number) => [number, number, number]): Uint8Array {
  const out = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const [r, g, b] = pixel(x, y), off = (y * width + x) * 3;
      out[off] = r; out[off + 1] = g; out[off + 2] = b;
    }
  }
  return out;
}

function rgbToRgba(rgb: Uint8Array, alphaFn: (i: number) => number = () => 255): Uint8ClampedArray {
  const n = rgb.length / 3, out = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) { out[i * 4] = rgb[i * 3]!; out[i * 4 + 1] = rgb[i * 3 + 1]!; out[i * 4 + 2] = rgb[i * 3 + 2]!; out[i * 4 + 3] = alphaFn(i); }
  return out;
}

const gray = (v: number): [number, number, number] => [v, v, v];
const box = (cls: number, x1: number, y1: number, x2: number, y2: number, score = 0.9, name = `cls_${cls}`): ScoredBox => ({ class: cls, name, score, x1, y1, x2, y2 });
const trackedBox = (track_id: number, ...args: Parameters<typeof box>): TrackableBox => ({ ...box(...args), track_id });

function sceneDhash(seed: number): bigint {
  return dhashRgb(makeRgb(18, 16, (x, y) => {
    let h = ((seed + 1) * 0x45d9f3b) ^ (Math.floor(x / 2) * 0x27d4eb2d) ^ (Math.floor(y / 2) * 0x165667b1);
    h = Math.imul(h ^ (h >>> 16), 0x45d9f3b);
    const v = ((h ^ (h >>> 16)) >>> 0) & 0xff;
    return [v, (v * 3 + seed * 17) & 0xff, (255 - v) & 0xff];
  }), 18, 16);
}

describe('dhash', () => {
  it('matches Rust folo-data::dhash_image on empty, flat, gradient, alternating, and non-divisible grids', () => {
    const dec = makeRgb(18, 16, (x) => gray(255 - x * 12)), inc = makeRgb(18, 16, (x) => gray(x * 12));
    const alt = makeRgb(9, 8, (x) => gray(x % 2 === 0 ? 240 : 10));
    expect([
      DEFAULT_DHASH_THRESHOLD, dhashRgb(new Uint8Array(0), 0, 0), dhashRgba(new Uint8ClampedArray(0), 0, 10),
      dhashRgb(makeRgb(18, 16, () => [120, 80, 40]), 18, 16), dhashRgb(dec, 18, 16), formatDhash(dhashRgb(dec, 18, 16)),
      dhashRgb(inc, 18, 16), formatDhash(dhashRgb(inc, 18, 16)), dhashRgb(alt, 9, 8),
      dhashRgb(makeRgb(10, 8, () => gray(100)), 10, 8),
      dhashRgb(makeRgb(10, 8, (x) => gray(x < 7 ? 0 : x === 8 ? 100 : 101)), 10, 8),
      dhashRgba(rgbToRgba(alt, (i) => (i * 73) & 0xff), 9, 8),
    ]).toEqual([
      6, 0n, 0n, 0n, 0xffff_ffff_ffff_ffffn, 'ffffffffffffffff', 0n, '0000000000000000',
      0x5555_5555_5555_5555n, 0n, 0x8080_8080_8080_8080n, 0x5555_5555_5555_5555n,
    ]);
    expect(() => dhashRgb(new Uint8Array(10), 9, 8)).toThrow(/image buffer/i);
  });

  it('matches Rust folo-data::dhash_image < 9x8 resize fallback and 64x48 invariance checks', () => {
    expect([
      dhashRgb(makeRgb(4, 3, () => [120, 80, 40]), 4, 3),
      dhashRgb(makeRgb(5, 4, (x) => gray(255 - x * 50)), 5, 4),
      dhashRgb(makeRgb(36, 4, (x) => gray(Math.max(0, 255 - x * 7))), 36, 4),
    ]).toEqual([0n, 0xffff_ffff_ffff_ffffn, 0xffff_ffff_ffff_ffffn]);

    const scene = makeRgb(64, 48, (x, y) => [Math.min(255, x * 4 + (y > 24 ? 40 : 0)), (x * 3 + y * 2) % 255, Math.max(0, 255 - x * 3)]);
    const hOrig = dhashRgb(scene, 64, 48), noisy = new Uint8Array(scene);
    noisy[(10 * 64 + 12) * 3] = 255;
    const mirrored = makeRgb(64, 48, (x, y) => { const off = (y * 64 + (63 - x)) * 3; return [scene[off]!, scene[off + 1]!, scene[off + 2]!]; });
    expect(hammingDistance(hOrig, hOrig)).toBe(0);
    expect(hammingDistance(hOrig, dhashRgb(noisy, 64, 48))).toBeLessThanOrEqual(1);
    expect(hammingDistance(hOrig, dhashRgb(mirrored, 64, 48))).toBeGreaterThanOrEqual(20);
  });

  it('formats, parses, and computes exact 64-bit Hamming distances', () => {
    expect([
      formatDhash(0x0012_abcd_0000_00ffn), parseDhash('0012abcd000000ff'), parseDhash('0x0012ABCD000000FF'),
      parseDhash(''), parseDhash('abcd'), parseDhash('0012abcd000000ff0'), parseDhash('zzzzzzzzzzzzzzzz'),
      hammingDistance(0n, 0xffff_ffff_ffff_ffffn), hammingDistance(0x0000_0000_ffff_ffffn, 0xffff_ffff_0000_0000n),
      hammingDistance(0x0000_0000_ffff_ffffn, 0n),
    ]).toEqual(['0012abcd000000ff', 0x0012_abcd_0000_00ffn, 0x0012_abcd_0000_00ffn, null, null, null, null, 64, 64, 32]);
    for (let bit = 0; bit < 64; bit++) expect(hammingDistance(0n, 1n << BigInt(bit))).toBe(1);
  });

  it('computes exact 64x36 local luma grids (including <64/<36 fallback) and early-aborts on the 7th changed cell', () => {
    expect([LUMA_GRID_W, LUMA_GRID_H, LUMA_GRID_LEN, LUMA_CELL_DIFF_THRESH, LUMA_MAX_DIFF_CELLS]).toEqual([64, 36, 2304, 10, 6]);
    const flat = makeRgb(128, 72, () => [100, 150, 200]), gRgb = lumaGrid64x36Rgb(flat, 128, 72);
    expect([gRgb.length, gRgb.every((v) => v === 141)]).toEqual([LUMA_GRID_LEN, true]);
    expect(lumaGrid64x36Rgba(rgbToRgba(flat, (i) => i & 0xff), 128, 72)).toEqual(gRgb);

    const gTiny = lumaGrid64x36Rgb(makeRgb(16, 9, (x, y) => gray((x * 13 + y * 5) & 0xff)), 16, 9);
    expect(gTiny.length).toBe(LUMA_GRID_LEN);
    for (let gy = 0; gy < 36; gy++) for (let gx = 0; gx < 64; gx++) expect(gTiny[gy * 64 + gx]).toBe((Math.floor((gx * 16) / 64) * 13 + Math.floor((gy * 9) / 36) * 5) & 0xff);

    const base = new Uint8Array(LUMA_GRID_LEN).fill(100), sixDiff = new Uint8Array(base);
    for (let i = 0; i < 6; i++) sixDiff[i] = 110;
    expect(lumaGridsNearDuplicate(base, sixDiff)).toBe(true);
    const sevenDiff = new Uint8Array(sixDiff); sevenDiff[6] = 110;
    let reads = 0;
    const spied = new Proxy(sevenDiff, { get(t, prop) { if (typeof prop === 'string' && /^\d+$/.test(prop)) reads++; return Reflect.get(t, prop, t); } });
    expect([lumaGridsNearDuplicate(base, spied), reads]).toEqual([false, 7]);
  });

  it('matches Rust-generated golden dHash and 64x36 luma vectors on nonuniform RGB and uneven dimensions', () => {
    const fnv1a32 = (bytes: Uint8Array) => {
      let h = 0x811c9dc5;
      for (let i = 0; i < bytes.length; i++) h = Math.imul(h ^ bytes[i]!, 0x01000193);
      return (h >>> 0).toString(16).padStart(8, '0');
    };
    const cases: [number, number, string, string, number[]][] = [
      [17, 13, 'f555a57a538cfc88', '1f9ac51c', [46, 100, 127, 98, 98]],
      [80, 50, 'aa5595aa5295aaca', '86015f77', [46, 77, 142, 157, 73]],
      [7, 5, '36f6e0c0c0c08000', 'fb2dbbed', [46, 94, 170, 79, 79]],
      [23, 5, '81832e0a3a3270c4', '507f9e43', [46, 148, 41, 76, 76]],
    ];
    for (const [w, h, dhash, fnv, sample] of cases) {
      const rgb = makeRgb(w, h, (x, y) => [(x * 37 + y * 17 + x * y * 3) % 251, (x * 13 + y * 53 + 29) % 256, 255 - ((x * 23 + y * 11) % 256)]);
      const grid = lumaGrid64x36Rgb(rgb, w, h);
      expect([formatDhash(dhashRgb(rgb, w, h)), fnv1a32(grid), [grid[0], grid[31], grid[64 * 17 + 33], grid[64 * 35 + 62], grid[64 * 35 + 63]]])
        .toEqual([dhash, fnv, sample]);
    }
  });
});

describe('sampling', () => {
  it('bounds a 30-minute clip to <= 360 frames with burst resets, final-second coverage, and strict guard gaps', () => {
    const plan = planVideoSampling([{ clip: 'session_30m.mp4', durationSec: 1800, fps: 6 }]);
    const maxTsSec = Math.max(...[...plan.samples, ...plan.representativeHoldout].map((p) => p.timestampMs)) / 1000;
    expect([
      plan.samples.length > 0, plan.samples.length + plan.representativeHoldout.length <= 360,
      plan.representativeHoldout.length, plan.representativeHoldout.every((p) => p.representative && p.splitRole === 'test'),
      plan.samples.every((p) => !p.representative && p.splitRole !== 'test'),
      maxTsSec >= 1795 && maxTsSec <= 1799.95, plan.samples.filter((p) => p.isBurstStart).length >= 20,
    ]).toEqual([true, true, 15, true, true, true, true]);

    const seenBursts = new Set<number>();
    for (let i = 0; i < plan.samples.length; i++) {
      const cur = plan.samples[i]!;
      if (i > 0) expect(cur.timestampMs).toBeGreaterThan(plan.samples[i - 1]!.timestampMs);
      expect(seenBursts.has(cur.burstId)).toBe(!cur.isBurstStart);
      if (cur.isBurstStart) seenBursts.add(cur.burstId);
    }

    const trainPts = plan.samples.filter((p) => p.splitRole === 'train'), valPts = plan.samples.filter((p) => p.splitRole === 'val');
    expect(trainPts.length).toBeGreaterThan(0);
    expect(valPts.length).toBeGreaterThan(0);
    expect(Math.min(...valPts.map((p) => p.timestampMs)) - Math.max(...trainPts.map((p) => p.timestampMs))).toBeGreaterThanOrEqual(15_000);
    expect(Math.min(...plan.representativeHoldout.map((p) => p.timestampMs)) - Math.max(...valPts.map((p) => p.timestampMs))).toBeGreaterThanOrEqual(15_000);

    const trainOnly = planVideoSampling([{ clip: 'train_30m.mp4', durationSec: 1800, fps: 6, role: 'train' }]);
    expect([trainOnly.samples.length, trainOnly.representativeHoldout.length, trainOnly.samples.filter((p) => p.isBurstStart).length, trainOnly.samples[0]!.timestampMs, trainOnly.samples.at(-1)!.timestampMs / 1000 >= 1795])
      .toEqual([360, 0, 60, 0, true]);
    expect(planVideoSampling([{ clip: 'session_30m.mp4', durationSec: 1800, fps: 6 }])).toEqual(plan);
  });

  it('uses whole-clip separation for multi-clip inputs and reports 2-clip val time blocks', () => {
    const three = planVideoSampling([{ clip: 'game.mp4', durationSec: 120, fps: 30 }, { clip: 'game2.mp4', durationSec: 120, fps: 30 }, { clip: 'game3.mp4', durationSec: 120, fps: 30 }]);
    const two = planVideoSampling([{ clip: 'clip1.mp4', durationSec: 120 }, { clip: 'clip2.mp4', durationSec: 120 }]);
    const shortPlan = planVideoSampling([{ clip: 'short.mp4', durationSec: 5, role: 'train' }]);
    const sparse = planVideoSampling([{ clip: 'long.mp4', durationSec: 120, role: 'train' }], { maxSamples: 8, burstFrames: 6 });
    const noTest = planVideoSampling([{ clip: 'session_30m.mp4', durationSec: 1800, fps: 6 }], { testFraction: 0, valFraction: 0.2, guardGapSec: 15 });
    const noTestTrain = noTest.clipRanges.find((r) => r.splitRole === 'train')!, noTestVal = noTest.clipRanges.find((r) => r.splitRole === 'val')!;

    expect([
      three.samples.filter((p) => p.clip === 'game.mp4').every((p) => p.splitRole === 'train'),
      three.samples.filter((p) => p.clip === 'game2.mp4').every((p) => p.splitRole === 'val'),
      three.samples.some((p) => p.clip === 'game3.mp4'), three.representativeHoldout.length,
      three.representativeHoldout.every((p) => p.clip === 'game3.mp4' && p.splitRole === 'test' && p.representative),
      three.clipRanges.every((r) => r.source === 'whole_clip'),
      two.representativeHoldout.every((p) => p.clip === 'clip2.mp4' && p.splitRole === 'test'),
      two.clipRanges.some((r) => r.clip === 'clip1.mp4' && r.splitRole === 'val' && r.source === 'time_block'),
      two.warnings.some((w) => /time block/i.test(w)),
      shortPlan.samples.length, shortPlan.samples.every((p) => p.burstId === 0), shortPlan.samples.filter((p) => p.isBurstStart).length, shortPlan.samples[0]!.isBurstStart,
      sparse.samples.length, sparse.samples[0]!.timestampMs, sparse.samples.at(-1)!.timestampMs / 1000 >= 119.5,
      noTest.representativeHoldout.length, noTestVal.startSec - noTestTrain.endSec >= 15 - 1e-6, noTest.samples.some((p) => p.splitRole === 'val'),
      noTest.warnings.some((w) => /test sampling is disabled/i.test(w)),
    ]).toEqual([true, true, false, 15, true, true, true, true, true, 10, true, 1, true, 8, 0, true, 0, true, true, true]);
  });
});

describe('signals', () => {
  it('scores borderline confidence and overlapping multi-class ambiguity while ignoring confident clean frames', () => {
    const confident = scoreUncertainty([box(0, 10, 10, 80, 80, 0.94), box(1, 200, 200, 280, 280, 0.88)]);
    const nearThresh = scoreUncertainty([box(0, 10, 10, 80, 80, 0.28)]), upperBand = scoreUncertainty([box(0, 10, 10, 80, 80, 0.56)]);
    const conflict = scoreUncertainty([box(0, 100, 100, 200, 200, 0.85, 'car'), box(1, 104, 102, 198, 202, 0.82, 'truck')]);
    const subThresh = scoreUncertainty([box(0, 100, 100, 200, 200, 0.9, 'car'), box(1, 102, 102, 198, 198, 0.05, 'truck')], { confThreshold: 0.25 });
    expect([
      boxIoU(box(0, 0, 0, 100, 100), box(0, 0, 0, 100, 100)), boxIoU(box(0, 0, 0, 50, 50), box(0, 100, 100, 150, 150)),
      confident.score, confident.uncertainCount, confident.ambiguousPairs, confident.detail,
      nearThresh.uncertainCount, nearThresh.score > upperBand.score, nearThresh.minScore, nearThresh.detail?.includes('borderline'),
      conflict.ambiguousPairs, conflict.score > 0.7, conflict.detail?.includes('class conflict'),
      subThresh.score, subThresh.ambiguousPairs, subThresh.minScore,
    ]).toEqual([1, 0, 0, 0, 0, null, 1, true, 0.28, true, 1, true, true, 0, 0, 0.9]);
  });

  it('detects interior disappearances, bridged flickers, empty drops, border exits, burst resets, and IoU fallback', () => {
    const [W, H] = [1000, 1000], det = new DisappearanceDetector();
    expect([
      det.update([trackedBox(1, 0, 400, 400, 480, 480), trackedBox(2, 0, 700, 700, 760, 760)], W, H).score,
      det.update([trackedBox(1, 0, 410, 400, 490, 480), trackedBox(2, 0, 700, 700, 760, 760)], W, H).score,
    ]).toEqual([0, 0]);
    const drop = det.update([trackedBox(2, 0, 700, 700, 760, 760)], W, H);
    const flicker = det.update([trackedBox(1, 0, 430, 400, 510, 480), trackedBox(2, 0, 700, 700, 760, 760)], W, H);
    expect([drop.disappearedCount, drop.emptyDrop, drop.score > 0.6, flicker.bridgedFlickerCount, flicker.score > drop.score]).toEqual([1, false, true, 1, true]);

    det.reset(); det.update([trackedBox(5, 0, 400, 400, 480, 480)], W, H); det.update([trackedBox(5, 0, 405, 400, 485, 480)], W, H);
    expect([det.update([], W, H).disappearedCount, det.update([], W, H).disappearedCount]).toEqual([1, 0]);
    const reIdFlicker = det.update([trackedBox(42, 0, 415, 400, 495, 480)], W, H);
    expect([reIdFlicker.bridgedFlickerCount, reIdFlicker.score > drop.score]).toEqual([1, true]);

    det.reset(); det.update([trackedBox(10, 0, 120, 400, 200, 480)], W, H); det.update([trackedBox(10, 0, 55, 400, 135, 480)], W, H);
    const borderExit = det.update([], W, H);
    expect([borderExit.disappearedCount, borderExit.emptyDrop, borderExit.score]).toEqual([0, false, 0]);

    det.reset(); det.update([trackedBox(20, 0, 450, 450, 530, 530)], W, H); det.update([trackedBox(20, 0, 455, 450, 535, 530)], W, H);
    const emptyDrop = det.update([], W, H);
    expect([emptyDrop.disappearedCount, emptyDrop.emptyDrop, emptyDrop.score > drop.score]).toEqual([1, true, true]);

    det.reset(); det.update([trackedBox(30, 0, 400, 400, 500, 500)], W, H); det.update([trackedBox(30, 0, 405, 400, 505, 500)], W, H);
    det.reset();
    const afterBurst = det.update([trackedBox(99, 1, 200, 200, 260, 260)], W, H);
    expect([afterBurst.disappearedCount, afterBurst.score]).toEqual([0, 0]);

    const fb = new DisappearanceDetector();
    expect([fb.update([box(0, 300, 300, 380, 380)], W, H).score, fb.update([box(0, 310, 300, 390, 380)], W, H).score]).toEqual([0, 0]);
    const fbDrop = fb.update([], W, H), fbFlicker = fb.update([box(0, 330, 300, 410, 380)], W, H);
    expect([fbDrop.disappearedCount, fbDrop.emptyDrop, fbFlicker.bridgedFlickerCount, fbFlicker.score > 0.8]).toEqual([1, true, 1, true]);
  });

  it('scores two-model disagreement across misses, extras, class mismatches, and confidence gaps', () => {
    const a = box(0, 100, 100, 200, 200, 0.9, 'person');
    const identical = scoreModelDisagreement([a], [a]);
    const missed = scoreModelDisagreement([a], [a, box(0, 400, 400, 480, 480, 0.85, 'person')]);
    const extra = scoreModelDisagreement([a, box(1, 400, 400, 480, 480, 0.7, 'car')], [a]);
    const clsDiff = scoreModelDisagreement([a], [box(2, 102, 98, 202, 200, 0.88, 'cyclist')]);
    const confGap = scoreModelDisagreement([box(0, 100, 100, 200, 200, 0.92)], [box(0, 100, 100, 200, 200, 0.35)]);
    const smallGap = scoreModelDisagreement([box(0, 100, 100, 200, 200, 0.9)], [box(0, 100, 100, 200, 200, 0.85)]);
    expect([
      identical.score, identical.detail, missed.unmatchedCompare, missed.unmatchedPrimary, missed.score > 0.6,
      extra.unmatchedPrimary, extra.unmatchedCompare, extra.score > 0.6,
      clsDiff.classMismatches, clsDiff.unmatchedPrimary, clsDiff.unmatchedCompare, clsDiff.score > 0.7,
      confGap.score > 0.5, smallGap.score,
    ]).toEqual([0, null, 1, 0, true, 1, 0, true, 1, 0, 0, true, true, 0]);
    expect(confGap.maxConfGap).toBeCloseTo(0.57, 6);
  });
});

describe('ranking', () => {
  type RankingFields = Partial<CandidateFrame> & Pick<CandidateFrame, 'priorityScore'>;
  const makeCandidate = (overrides: RankingFields & Pick<CandidateFrame, 'id' | 'dhash'>): CandidateFrame => ({
    clip: 'clip.mp4', timestampMs: 0, frameIndex: 0, width: 640, height: 360, boxes: [], reasons: ['uncertain'],
    detail: 'signal', splitHint: 'train', uncertaintyScore: 0, disappearanceScore: 0, disagreementScore: 0, ...overrides,
  });
  const holdout = (): RankingFields => ({ splitHint: 'test', representative: true, reasons: ['representative_holdout'], priorityScore: 0 });
  const gameFrame = (id: string, clip: string, second: number, dhash: bigint, overrides: RankingFields) =>
    makeCandidate({ id, clip, dhash, timestampMs: Math.round(second * 1000), frameIndex: Math.round(second * 6), ...overrides });

  it('deterministically selects a diverse top-50 budget independent of input permutation', () => {
    expect(DEFAULT_REVIEW_BUDGET).toBe(50);
    const reasonsCycle: SelectionReason[] = ['uncertain', 'disappeared', 'disagreement', 'empty_frame'];
    const pool = Array.from({ length: 90 }, (_, i) => gameFrame(`f_${String(i).padStart(3, '0')}`, 'game.mp4', i, sceneDhash(i), {
      reasons: [reasonsCycle[i % reasonsCycle.length]!], priorityScore: 0.95 - i * 0.005,
    }));
    const forward = selectReviewFrames(pool), reversed = selectReviewFrames([...pool].reverse());
    expect([
      forward.selected.length, reversed.selected.map((f) => f.id),
      forward.reasonCounts.uncertain > 0, forward.reasonCounts.disappeared > 0, forward.reasonCounts.disagreement > 0, forward.reasonCounts.empty_frame > 0,
    ]).toEqual([50, forward.selected.map((f) => f.id), true, true, true, true]);
  });

  it('deduplicates a 30s clip repeated 60x across 30 minutes and prevents any cross-split leakage', () => {
    const loopFrames = 20, loopHashes = Array.from({ length: loopFrames }, (_, i) => sceneDhash(1000 + i)), candidates: CandidateFrame[] = [];
    for (let k = 0; k < 10; k++) candidates.push(gameFrame(`rep_${k}`, 'loop_30m.mp4', 1530 + k * 25, loopHashes[Math.floor((1530 + k * 25) % 30) % loopFrames]!, holdout()));
    for (let loop = 0; loop < 50; loop++) {
      for (let s = 0; s < loopFrames; s++) {
        const tsSec = loop * 30 + s * 1.5;
        if (tsSec > 1515 || (tsSec > 1140 && tsSec < 1155)) continue;
        candidates.push(gameFrame(`cand_${loop}_${s}`, 'loop_30m.mp4', tsSec, loopHashes[s]!, { priorityScore: 0.9 - s * 0.01 - loop * 0.0005, splitHint: tsSec <= 1140 ? 'train' : 'val' }));
      }
    }
    const res = selectReviewFrames(candidates, { budget: 50, guardGapSec: 15 });
    expect([res.droppedDuplicates > 500, res.representativeTest.length > 0, res.warnings.some((w) => /leaking across/i.test(w))]).toEqual([true, true, true]);
    const combined = [...res.representativeTest, ...res.selected];
    for (let i = 0; i < combined.length; i++) for (let j = i + 1; j < combined.length; j++) expect(hammingDistance(combined[i]!.dhash, combined[j]!.dhash)).toBeGreaterThan(DEFAULT_DHASH_THRESHOLD);
  });

  it('enforces cross-split same-clip guardGapSec even when frames are visually distinct', () => {
    const res = selectReviewFrames([
      makeCandidate({ id: 'rep_test', clip: 'c1.mp4', timestampMs: 100_000, dhash: sceneDhash(1), ...holdout() }),
      makeCandidate({ id: 'val_too_close', clip: 'c1.mp4', timestampMs: 92_000, dhash: sceneDhash(2), splitHint: 'val', priorityScore: 0.95 }),
      makeCandidate({ id: 'val_safe', clip: 'c1.mp4', timestampMs: 80_000, dhash: sceneDhash(3), splitHint: 'val', priorityScore: 0.85 }),
      makeCandidate({ id: 'train_too_close_to_val', clip: 'c1.mp4', timestampMs: 70_000, dhash: sceneDhash(4), splitHint: 'train', priorityScore: 0.80 }),
      makeCandidate({ id: 'train_safe', clip: 'c1.mp4', timestampMs: 50_000, dhash: sceneDhash(5), splitHint: 'train', priorityScore: 0.75 }),
    ], { guardGapSec: 15 });
    expect([res.droppedGuardGap, res.selected.map((f) => f.id), res.warnings.some((w) => /guard gap/i.test(w))]).toEqual([2, ['val_safe', 'train_safe'], true]);
  });

  it('produces honest matched-settings before/after verdicts, surfacing regressions and split disclosures', () => {
    const snap = (modelId: string, modelName: string, scores: Record<'overall' | 'player' | 'boss', ModelMetrics>): EvalRunSnapshot => ({
      modelId, modelName, split: 'test', splitRole: 'untouched_test', imgsz: 640, conf: 0.25, iou: 0.7, images: 120, boxes: 480,
      ...scores.overall, perClass: [{ class: 0, name: 'player', ...scores.player }, { class: 1, name: 'boss', ...scores.boss }],
    });
    const base = snap('m_base', 'folo-s v1', {
      overall: { map50: 0.72, map50_95: 0.50, precision: 0.78, recall: 0.69 },
      player: { map50: 0.80, map50_95: 0.56, precision: 0.82, recall: 0.76 },
      boss: { map50: 0.64, map50_95: 0.44, precision: 0.74, recall: 0.62 },
    });
    const improved = compareBeforeAfter(base, snap('m_ft', 'folo-s ft', {
      overall: { map50: 0.79, map50_95: 0.57, precision: 0.83, recall: 0.75 },
      player: { map50: 0.85, map50_95: 0.62, precision: 0.86, recall: 0.80 },
      boss: { map50: 0.73, map50_95: 0.52, precision: 0.80, recall: 0.70 },
    }));
    const regressed = compareBeforeAfter(base, snap('m_bad', 'folo-s bad', {
      overall: { map50: 0.68, map50_95: 0.45, precision: 0.72, recall: 0.66 },
      player: { map50: 0.79, map50_95: 0.55, precision: 0.81, recall: 0.75 },
      boss: { map50: 0.57, map50_95: 0.35, precision: 0.63, recall: 0.57 },
    }));
    const mixed = compareBeforeAfter(base, snap('m_mix', 'folo-s mix', {
      overall: { map50: 0.75, map50_95: 0.52, precision: 0.73, recall: 0.76 },
      player: { map50: 0.88, map50_95: 0.64, precision: 0.84, recall: 0.84 },
      boss: { map50: 0.62, map50_95: 0.40, precision: 0.62, recall: 0.68 },
    }));
    const unmatched = compareBeforeAfter(
      { ...base, presetOrResolutionNote: 'Balanced preset (imgsz=640)' },
      { ...base, modelId: 'm_unmatched', imgsz: 512, conf: 0.35, map50_95: 0.65, presetOrResolutionNote: 'Balanced preset (imgsz=512)' },
    );
    const unchanged = compareBeforeAfter(base, { ...base, modelId: 'm_same', modelName: 'folo-s same', map50_95: 0.5004, map50: 0.7203 });
    const valBefore: EvalRunSnapshot = { ...base, split: 'val', splitRole: 'checkpoint_val' };
    const onVal = compareBeforeAfter(valBefore, { ...valBefore, modelId: 'm_val_ft', map50_95: 0.55, map50: 0.76 });

    expect([
      improved.settingsMatched, improved.verdict, improved.improvedClasses, improved.regressedClasses, improved.disclosure,
      regressed.verdict, regressed.regressedClasses, mixed.verdict, mixed.improvedClasses, mixed.regressedClasses,
      unmatched.settingsMatched, unmatched.verdict,
      unmatched.settingDifferences.some((d) => /imgsz=640.*imgsz=512/.test(d)),
      unmatched.settingDifferences.some((d) => /conf=0\.25.*conf=0\.35/.test(d)),
      unmatched.settingDifferences.some((d) => /Balanced preset/.test(d)),
      unchanged.settingsMatched, unchanged.verdict, onVal.verdict, onVal.splitRole, /checkpoint/i.test(onVal.disclosure ?? ''),
    ]).toEqual([
      true, 'improved', ['player', 'boss'], [], null, 'regressed', ['player', 'boss'], 'mixed', ['player'], ['boss'],
      false, 'unmatched', true, true, true, true, 'unchanged', 'improved', 'checkpoint_val', true,
    ]);
    expect(improved.deltas.map50_95).toBeCloseTo(0.07, 6);
    expect(regressed.deltas.map50_95).toBeCloseTo(-0.05, 6);
  });

  it('preserves static-camera moving-subject frames while blocking cross-clip near/exact copies and preserving classic dHash mode', () => {
    const [W, H] = [800, 450];
    const baseCourt = makeRgb(W, H, (x, y) => {
      const v = Math.min(255, Math.max(0, (y < 90 ? 225 : y > 390 ? 215 : 235) - Math.floor((x * 185) / W) + (y === 225 || x === 400 ? 15 : 0)));
      return [v, Math.max(0, v - 10), Math.max(0, v - 20)];
    });
    const paintSubject = (sx: number, sy: number) => {
      const buf = new Uint8Array(baseCourt);
      for (let y = sy; y < sy + 48; y++) for (let x = sx; x < sx + 28; x++) {
        const off = (y * W + x) * 3;
        buf[off] = Math.max(0, buf[off]! - 55); buf[off + 1] = Math.max(0, buf[off + 1]! - 55); buf[off + 2] = Math.max(0, buf[off + 2]! - 55);
      }
      return buf;
    };
    const frames = ([[80, 170], [200, 180], [330, 195], [460, 175], [590, 200], [700, 185]] as const).map(([px, py], i) => {
      const rgb = paintSubject(px, py);
      return { rgb, candidate: gameFrame(`court_${i}`, 'game2.mp4', i, dhashRgb(rgb, W, H), { width: W, height: H, lumaGrid: lumaGrid64x36Rgb(rgb, W, H), priorityScore: 0.9 - i * 0.01 }) };
    });
    for (const f of frames) expect(hammingDistance(frames[0]!.candidate.dhash, f.candidate.dhash)).toBe(0);

    const localResult = selectReviewFrames(frames.map((f) => f.candidate), { budget: 20 });
    const withoutGrid = selectReviewFrames(frames.map((f) => ({ ...f.candidate, lumaGrid: undefined })), { budget: 20 });
    const localDisabled = selectReviewFrames(frames.map((f) => f.candidate), { budget: 20, useLocalLumaCheck: false });
    expect([localResult.selected.length, localResult.droppedDuplicates, withoutGrid.selected.length, withoutGrid.droppedDuplicates, localDisabled.selected.length, localDisabled.droppedDuplicates])
      .toEqual([6, 0, 1, 5, 1, 5]);

    const jitteredRgb = new Uint8Array(frames[0]!.rgb);
    for (let i = 0; i < jitteredRgb.length; i++) jitteredRgb[i] = Math.min(255, Math.max(0, jitteredRgb[i]! + ((i % 9) - 4)));
    const crossClipNearCopy = makeCandidate({
      id: 'copied_val_near', clip: 'renamed-other-clip.mp4', timestampMs: 50_000, width: W, height: H,
      dhash: dhashRgb(jitteredRgb, W, H), lumaGrid: lumaGrid64x36Rgb(jitteredRgb, W, H), priorityScore: 0.95, splitHint: 'val',
    });
    const contentKeyTrain = makeCandidate({ ...frames[1]!.candidate, id: 'train_keyed', contentKey: 'sha256:exact-frame-copy' });
    const contentKeyTest = makeCandidate({
      id: 'test_keyed_other_clip', clip: 'another-clip-id.mp4', timestampMs: 120_000, dhash: sceneDhash(999),
      lumaGrid: new Uint8Array(LUMA_GRID_LEN).fill(250), contentKey: 'sha256:exact-frame-copy', ...holdout(),
    });
    const crossSplitRes = selectReviewFrames([frames[0]!.candidate, crossClipNearCopy, contentKeyTrain, contentKeyTest], { budget: 20 });
    expect([
      framesAreNearDuplicates(frames[0]!.candidate, crossClipNearCopy), framesAreNearDuplicates(contentKeyTrain, contentKeyTest),
      crossSplitRes.representativeTest.map((f) => f.id), crossSplitRes.selected.map((f) => f.id),
      crossSplitRes.droppedDuplicates, crossSplitRes.warnings.some((w) => /leaking across/i.test(w)),
    ]).toEqual([true, true, ['test_keyed_other_clip'], ['copied_val_near'], 2, true]);
  });

  it('reserves val quota under equal-priority clips and warns honestly when val is duplicated or missing', () => {
    const clipFrames = (split: 'train' | 'val' | 'test', prefix: string, length: number, seed: number) =>
      Array.from({ length }, (_, i) => makeCandidate({
        id: `${prefix}_${i}`, clip: { train: 'clip-a.mp4', val: 'clip-b.mp4', test: 'clip-c.mp4' }[split],
        timestampMs: i * 1000, dhash: sceneDhash(seed + i), ...(split === 'test' ? holdout() : { splitHint: split, priorityScore: 0.9 }),
      }));

    const res = selectReviewFrames([...clipFrames('train', 'tr', 57, 2000), ...clipFrames('val', 'va', 48, 3000), ...clipFrames('test', 'te', 15, 4000)], { budget: 50 });
    const dupValRes = selectReviewFrames([...clipFrames('train', 't', 12, 5000), ...clipFrames('val', 'v_dup', 5, 6000), ...clipFrames('test', 'rep', 5, 6000)], { budget: 20 });
    const identicalTrainVal = [...clipFrames('train', 'tr_only', 8, 7000), ...clipFrames('val', 'va_copy', 8, 7000)];
    const identicalRes = selectReviewFrames(identicalTrainVal, { budget: 20 });
    const dupValAfterTrain = selectReviewFrames(identicalTrainVal, { budget: 20, valBudgetFraction: 0 });
    const trainOnlyRes = selectReviewFrames(clipFrames('train', 'only', 10, 8000), { budget: 20 });
    const badTestRes = selectReviewFrames([
      makeCandidate({ id: 'tr_1', clip: 'a.mp4', timestampMs: 1000, dhash: sceneDhash(9001), priorityScore: 0.9, splitHint: 'train' }),
      makeCandidate({ id: 'bad_test', clip: 'c.mp4', timestampMs: 2000, dhash: sceneDhash(9002), priorityScore: 0.95, splitHint: 'test', representative: false }),
    ], { budget: 10 });

    expect([
      res.representativeTest.length, res.selected.length, res.selected.filter((f) => f.splitHint === 'train').length, res.selected.filter((f) => f.splitHint === 'val').length,
      dupValRes.selected.filter((f) => f.splitHint === 'val').length, dupValRes.warnings.some((w) => /no validation frames survived/i.test(w)),
      identicalRes.selected.length, identicalRes.droppedDuplicates, identicalRes.warnings.some((w) => /leaking across/i.test(w)),
      dupValAfterTrain.selected.filter((f) => f.splitHint === 'val').length, dupValAfterTrain.warnings.some((w) => /no validation frames survived/i.test(w)),
      trainOnlyRes.warnings.some((w) => /no validation or untouched representative test/i.test(w)),
      badTestRes.selected.map((f) => f.id), badTestRes.representativeTest, badTestRes.warnings.some((w) => /non-representative 'test'/i.test(w)),
    ]).toEqual([15, 50, 40, 10, 0, true, 8, 8, true, 0, true, true, ['tr_1'], [], true]);
  });
});
