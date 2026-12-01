// Unit tests for local estimation, schedule/short-run math, queue wording, and Start-from weights hints.
import { describe, expect, it } from 'vitest';
import type { Model, Run } from '$lib/api/types';
import { AMP_SPEEDUP, autoCloseMosaic, closeMosaicEpochs, defaultImgsz, estimate, oomScale, shortRun, warmup, warmupIters } from './estimate';
import { aheadLine, aheadOf, startedToast, startHintOf } from './summary';

const GiB = 2 ** 30;

describe('estimate, schedule, and shortRun math', () => {
  it('scales low OOM estimates by 5% past GPU memory and leaves others alone', () => {
    const k = oomScale(8 * GiB, 16 * GiB);
    expect(k).toBeCloseTo(2.1);
    expect(8 * GiB * k).toBeGreaterThan(16 * GiB);
    expect(oomScale(27 * GiB, 16 * GiB)).toBe(1);
    expect(oomScale(0, 16 * GiB)).toBe(1);
  });

  it("matches engine warmupIters and warmup examples (docs/MODEL.md §8.3–8.4)", () => {
    for (const [we, ep, spe, want] of [
      [3, 30, 13, 39],
      [0, 30, 13, 0],
      [3, 1, 13, 0],
      [3, 10, 13, 39],
      [3, 12, 3, 9],
      [0.5, 37, 9, 5],
      [0.5, 334, 1, 1],
      [3, 4, 3, 9],
      [3, 3, 5, 10],
    ] as const) {
      expect(warmupIters(we, ep, spe)).toBe(want);
    }
    expect(warmup(800, 10, 16)).toEqual({ stepsPerEpoch: 13, accumulate: 4, steps: 130, warmup: 39 });
    expect(warmup(1000, 100, 64).stepsPerEpoch).toBe(16);
    expect(warmup(1000, 100, 128).stepsPerEpoch).toBe(8);
    expect(warmup(64, 5, 16)).toEqual({ stepsPerEpoch: 1, accumulate: 4, steps: 5, warmup: 3 });
    expect(warmup(64, 1, 16).warmup).toBe(0);
    expect(warmup(100_000, 100, 16).warmup).toBe(Math.round(3 * Math.ceil(6250 / 4)));
  });

  it('flags short runs from scratch and warmup-heavy runs, suggesting trainer epochs', () => {
    expect(shortRun(1920, 100, 16, true)).toBeNull();
    expect(shortRun(800, 10, 16, true)).toEqual({ stepsPerEpoch: 13, accumulate: 4, steps: 130, warmup: 39, scratch: true, warmupHeavy: false, epochs: 16 });
    expect(shortRun(800, 10, 16, false)).toBeNull();
    expect(shortRun(800, 16, 16, true)).toBeNull();
    expect(shortRun(1920, 5, 16, false)).toEqual({ stepsPerEpoch: 30, accumulate: 4, steps: 150, warmup: 90, scratch: false, warmupHeavy: true, epochs: 6 });
    expect(shortRun(1920, 6, 16, false)).toBeNull();
    expect(shortRun(64, 4, 16, false)).toMatchObject({ warmup: 3, steps: 4, warmupHeavy: true, epochs: 6 });
    expect(shortRun(64, 20, 16, false)).toBeNull();
    expect(shortRun(1920, 5, 16, true)).toMatchObject({ scratch: true, warmupHeavy: true, epochs: 7 });
    expect(shortRun(800, 5, 32, true)).toMatchObject({ stepsPerEpoch: 13, accumulate: 2, steps: 65, warmup: 39, epochs: 16 });
    expect(shortRun(3200, 3, 64, true)).toMatchObject({ stepsPerEpoch: 50, scratch: true, epochs: 4 });
    expect(shortRun(3200, 4, 64, true)).toMatchObject({ scratch: false, warmupHeavy: true, epochs: 6 });
    expect(shortRun(0, 10, 16, true)).toBeNull();
    expect(shortRun(1920, Number.NaN, 16, true)).toBeNull();
  });

  it('caps close_mosaic at half the run and derives defaultImgsz for uniform small images', () => {
    expect([20, 30, 12, 8, 1].map((e) => closeMosaicEpochs(10, e))).toEqual([10, 10, 6, 4, 0]);
    expect(closeMosaicEpochs(3, 100)).toBe(3);
    expect([1, 2, 5, 20, 100].map(autoCloseMosaic)).toEqual([0, 1, 2, 10, 10]);
    for (const [sizes, want] of [
      [[[320, 320], [320, 320]], 320],
      [[[300, 200]], 320],
      [[[1024, 768]], 640],
      [[[320, 320], [480, 480]], 640],
      [[], 640],
      [null, 640],
    ] as [readonly (readonly [number, number])[] | null, number][]) {
      expect(defaultImgsz(sizes)).toBe(want);
    }
  });

  it('reproduces reference benchmark rates, mixed-precision speedups, spreads, and image-size scaling', () => {
    const f32 = estimate('folo-s', 1000, 10, 16, 640, false);
    const amp = estimate('folo-s', 1000, 10, 16, 640, false, true);
    expect(amp.imgsPerS / f32.imgsPerS).toBeCloseTo(AMP_SPEEDUP['folo-s']!);
    expect(amp.vramBytes).toBeLessThan(f32.vramBytes);
    expect(estimate('folo-m', 1000, 10, 16, 640, false, true).imgsPerS / estimate('folo-m', 1000, 10, 16, 640, false).imgsPerS).toBeCloseTo(AMP_SPEEDUP['folo-s']!);
    expect(estimate('folo-n', 1000, 10, 16, 640, true, true)).toEqual(estimate('folo-n', 1000, 10, 16, 640, true));

    const n = estimate('folo-n', 1000, 10, 16, 640, false);
    expect(n.imgsPerS).toBeCloseTo(208);
    expect(n.vramBytes / 2 ** 20).toBeCloseTo(3474, -1);

    const all = estimate('folo-n', 2000, 10, 16, 640, false, false, { valImages: 200 });
    const closed = estimate('folo-n', 2000, 10, 16, 640, false, false, { valImages: 200, closeEpochs: 5 });
    expect(all.totalSeconds).toBeCloseTo(6 + 10 * (2000 / 208 + 200 / 275));
    expect(closed.totalSeconds).toBeLessThan(all.totalSeconds);
    expect(estimate('folo-n', 2000, 10, 16, 640, false, false, { valImages: 0 }).totalSeconds).toBeCloseTo(6 + 10 * (2000 / 208 + 2000 / 275));

    const here = estimate('folo-s', 1000, 10, 16, 640, false, false, { sameMachine: true });
    expect([here.lowSeconds / here.totalSeconds, here.highSeconds / here.totalSeconds]).toEqual([0.7, 1.6].map((x) => expect.closeTo(x)));
    const other = estimate('folo-s', 1000, 10, 16, 640, false);
    expect([other.lowSeconds / other.totalSeconds, other.highSeconds / other.totalSeconds]).toEqual([0.4, 3].map((x) => expect.closeTo(x)));
    expect(estimate('folo-s', 1000, 10, 16, 480, false).imgsPerS / f32.imgsPerS).toBeCloseTo((640 / 480) ** (2 * 0.55));
  });
});

describe('queue status and startHintOf', () => {
  const run = (name: string, status: Run['status'], queue_position: number | null = null, extra: Partial<Run> = {}) =>
    ({ id: `run_${name}`, name, status, queue_position, eta_s: null, config: {}, ...extra }) as Run;

  it('reports queue wait lines and Queued/Started toasts accurately', () => {
    expect(aheadOf([run('done', 'completed'), run('old', 'failed')], false)).toBeNull();
    expect(aheadOf([run('q-one', 'running')], true)).toBeNull();
    expect(aheadOf([run('far', 'running', null, { cloud: {} as Run['cloud'] })], false)).toBeNull();

    const one = aheadOf([run('q-one', 'running', null, { eta_s: 30, epoch: 2, epochs: 5, step: 60, steps_per_epoch: 50 })], false)!;
    expect(one.position).toBe(1);
    expect(aheadLine(one)).toBe('q-one is training: this run waits in the queue and starts when it ends (it ends in about 30s).');
    const first = aheadOf([run('q-one', 'running', null, { eta_s: 23, epoch: 1, epochs: 5, step: 3, steps_per_epoch: 50 })], false)!;
    expect(aheadLine(first)).toBe('q-one is training: this run waits in the queue and starts when it ends.');
    const three = aheadOf([run('q-one', 'running'), run('q-two', 'queued', 1), run('q-three', 'queued', 2)], false)!;
    expect(three.position).toBe(3);
    expect(aheadLine(three)).toBe('q-one is training and 2 runs wait: this run will be 3rd in the queue.');
    expect(aheadLine(aheadOf([run('q-one', 'queued')], false)!)).toBe('q-one is starting: this run waits in the queue and starts when it ends.');

    const busy = aheadOf([run('q-one', 'running')], false);
    expect(startedToast(run('q-two', 'queued', 1), busy)).toEqual({ title: 'Queued q-two', place: '1st in queue' });
    expect(startedToast(run('q-two', 'queued', 1), null)).toEqual({ title: 'Started q-two', place: null });
    expect(startedToast(run('q-two', 'queued', null), busy)).toEqual({ title: 'Started q-two', place: null });
    expect(startedToast(run('q-three', 'queued', 2), null)).toEqual({ title: 'Queued q-three', place: '2nd in queue' });
  });

  it('notes class-output reset only when checkpoint classes differ from dataset classes', () => {
    const model = (m: Partial<Model>) => ({ id: 'm', name: 'm', arch: 'folo-n', classes: [], metrics: null, source: 'run', ...m }) as unknown as Model;
    const coco = model({ id: 'folo-n-coco-v2', source: 'published', about: 'folo-n from scratch on COCO train2017', classes: Array.from({ length: 80 }, (_, i) => `c${i}`) });
    const none = () => ({ split: null, dataset: null }) as never;
    const bccd = { name: 'bccd', classes: ['RBC', 'WBC', 'Platelets'] };

    expect(startHintOf(coco, none, 'folo-n', 1, [], bccd)).toBe(
      "Pretrained on COCO (80 classes) · good for fine-tuning. Its classes are not bccd's: the class outputs start fresh, other weights are kept where their shapes match.",
    );
    expect(startHintOf(model({ classes: ['RBC', 'WBC', 'Platelets'] }), none, 'folo-n', 1, [], bccd)).not.toContain('start fresh');
    expect(startHintOf(model({ classes: ['WBC', 'RBC', 'Platelets'] }), none, 'folo-n', 1, [], bccd)).toContain("Its classes are not bccd's");
    expect(startHintOf(model({}), none, 'folo-n', 1, [], bccd)).toBe('Fine-tuning from a trained model converges much faster.');
  });
});
