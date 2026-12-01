// @vitest-environment happy-dom
// Validation, name/device/valSplit helpers, DatasetSection note, WhyLine, reviewRows, and EstimateFigures pluralization.
import { computed, flush, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { Resource } from '$lib/api/resource';
import type { SystemInfo } from '$lib/api/types';
import type { ListedDataset } from '../datasets/problem';
import type { CloudPick } from './cloudPick';
import DatasetSection from './DatasetSection';
import EstimateFigures, { type EstimateFiguresState } from './EstimateFigures';
import { reviewRows } from './summary';
import { WhyLine } from './SummaryRail';
import { cleanErrors, mountComponent, mountHost, teardownRunNew } from './testHelpers';
import { canonicalDevice, clipName, errorCount, firstError, jumpTarget, missingDevice, nameHint, nameLength, noValNote, runName, uniqueName, type FormErrors, type Jump } from './validation';

afterEach(teardownRunNew);

describe('run names, devices, and valSplit note', () => {
  it('sanitizes run names across scripts, counts Unicode characters, deduplicates, and formats hints', () => {
    for (const [raw, want] of [
      ['my first run', 'my-first-run'], ['  café: v2!  ', 'café-v2'], ['shapes_1k.v2-n', 'shapes_1k.v2-n'],
      ['!!!', ''], ['ünïcødé-名前', 'ünïcødé-名前'], ['名前', '名前'], ['Москва 2', 'Москва-2'], ['cafe\u0301 🐟 run', 'cafe\u0301-run'],
    ] as const) {
      expect(runName(raw)).toBe(want);
    }
    expect(nameHint('名前', new Set(), true)).toBeNull();
    expect(nameLength('𠀀𠀀')).toBe(2);
    expect(clipName('a𠀀b', 2)).toBe('a𠀀');

    const wide = '𠀀'.repeat(64);
    expect(uniqueName(wide, new Set())).toBe(wide);
    expect(uniqueName(wide, new Set([wide]))).toBe(`${'𠀀'.repeat(62)}-2`);
    expect(uniqueName('shapes-n', new Set())).toBe('shapes-n');
    expect(uniqueName('shapes-n', new Set(['shapes-n', 'shapes-n-2']))).toBe('shapes-n-3');
    const long = 'd'.repeat(70);
    expect(uniqueName(long, new Set())).toBe('d'.repeat(64));
    expect(uniqueName(long, new Set(['d'.repeat(64)]))).toBe(`${'d'.repeat(62)}-2`);

    const taken = new Set(['shapes-n']);
    expect(nameHint('shapes-n', taken, true)).toBe('A run called shapes-n already exists. Pick another name to tell them apart.');
    expect(nameHint('shapes-n', taken, false)).toBeNull();
    expect(nameHint('my run', taken, true)).toBe('Saved as my-run: letters, digits, dot, dash and underscore.');
    expect(nameHint('my-run', taken, true)).toBeNull();
  });

  it('canonicalizes device spellings and detects missing GPUs by ordinal', () => {
    expect(['gpu:00', 'GPU:0', ' cuda:0 ', 'gpu', 'CUDA', 'gpu:+0'].map(canonicalDevice)).toEqual(Array(6).fill('gpu:0'));
    for (const [raw, want] of [['cuda:12', 'gpu:12'], [' CPU ', 'cpu'], ['', 'auto'], ['Auto', 'auto'], ['gpu:x', 'gpu:x']] as const) {
      expect(canonicalDevice(raw)).toBe(want);
    }
    const sys = { gpus: [{ ordinal: 0, name: 'GPU', backend: 'vulkan', memory_bytes: 0, util: null }] } as unknown as SystemInfo;
    expect(missingDevice('gpu:00', sys)).toBeNull();
    expect(missingDevice('GPU:0', sys)).toBeNull();
    expect(missingDevice('gpu:1', sys)).toEqual({ device: 'gpu:1', gone: true, detail: '' });
    expect(missingDevice('gpu:1', undefined)).toBeNull();
  });

  it('notes train-only datasets and stays silent for val-split, empty, or undefined datasets', () => {
    expect(noValNote({ splits: { train: 192, val: 0, test: 0 } })).toMatch(/^No validation images: each epoch is scored on the training images/);
    expect(noValNote({ splits: { train: 192, val: 48, test: 0 } })).toBeNull();
    expect(noValNote({ splits: { train: 0, val: 0, test: 0 } })).toBeNull();
    expect(noValNote(undefined)).toBeNull();
  });
});

describe('New run validation summary, WhyLine, DatasetSection, and EstimateFigures', () => {
  it('counts errors, reports remaining errors in firstError, and jumps to first enabled dataset radio', () => {
    expect(errorCount(cleanErrors())).toBe(0);
    expect(firstError(cleanErrors())).toBeNull();
    const one = { ...cleanErrors(), epochs: 'A whole number from 1 to 10,000.' };
    expect(errorCount(one)).toBe(1);
    expect(firstError(one)).toEqual({ text: 'Epochs: A whole number from 1 to 10,000.', key: 'epochs', more: 0 });
    const three = { ...one, name: 'Give the run a name.', seed: 'A whole number from 0 up.' };
    expect(errorCount(three)).toBe(3);
    expect(firstError(three)).toEqual({ text: 'Run name: Give the run a name.', key: 'name', more: 2 });

    const host = mountHost();
    host.innerHTML = '<input type="radio" name="dataset" disabled /><input type="radio" name="dataset" id="ds-first" />';
    expect(jumpTarget('data')?.id).toBe('ds-first');
  });

  it('reactively updates (+N more) in WhyLine and jumps to the first error', () => {
    const jump = vi.fn();
    const why = signal<{ text: string; key: Jump; more?: number } | null>({ text: 'Run name: empty', key: 'name', more: 2 });
    const { target } = mountComponent(() => <WhyLine id="start-why" why={why.get()} jump={jump} />);
    expect(target.querySelector('#start-why')?.textContent).toBe('Run name: empty (+2 more)');
    target.querySelector<HTMLButtonElement>('#start-why button')!.click();
    expect(jump).toHaveBeenCalledWith('name');

    why.set({ text: 'Epochs: bad', key: 'epochs', more: 0 });
    flush();
    expect(target.querySelector('#start-why')?.textContent).toBe('Epochs: bad');
    why.set(null);
    flush();
    expect(target.querySelector('#start-why')).toBeNull();
  });

  it('flags amp, cloud hours (as Stop after), lr0, seed, and close_mosaic errors in reviewRows', () => {
    const errs: FormErrors = {
      ...cleanErrors(),
      amp: 'Not available on this server now.', hours: 'Pick a stop-after limit.',
      lr0: 'Greater than 0 and below 10.', seed: 'A whole number from 0 up.', close: 'A whole number up to the epoch count.',
    };
    const fakeCloud = { provider: 'RunPod', provisions: true, preemptRetries: signal<number | null>(0), offer: computed(() => ({ gpu: 'RTX 4090' })) } as unknown as CloudPick;
    const rows = reviewRows({
      dataset: undefined, errors: errs, arch: 'folo-s', epochs: 50, batchN: 16, imgszN: 640, onCloud: true, cloudPick: fakeCloud,
      deviceLabel: 'Auto', deviceMsg: null, caps: undefined, ampOn: true, weights: 'none', picked: undefined, optimizer: 'auto', e2e: false, spotResumeOn: true,
    });
    const byKey = new Map(rows.map((r) => [r.key, r]));
    expect(byKey.get('runon')?.warn).toBe(false);
    expect(byKey.get('hours')).toEqual({ key: 'hours', label: 'Stop after', value: 'Invalid', warn: true });
    expect(byKey.get('preempt')).toEqual({ key: 'preempt', label: 'Spot auto-resume', value: 'Off', warn: false });
    expect(byKey.get('amp')?.warn).toBe(true);
    expect(byKey.get('lr0')).toEqual({ key: 'lr0', label: 'Learning rate', value: 'Invalid', warn: true });
    expect(byKey.get('seed')).toEqual({ key: 'seed', label: 'Seed', value: 'Invalid', warn: true });
    expect(byKey.get('close')).toEqual({ key: 'close', label: 'Close mosaic', value: 'Invalid', warn: true });
  });

  it('shows and announces DatasetSection’s train-only note and drops it for a val-split dataset', () => {
    const ds = (id: string, train: number, val: number) =>
      ({ id, name: id, format: 'yolo', path: `D:/data/${id}`, splits: { train, val, test: 0 }, classes: ['bolt'] }) as unknown as ListedDataset;
    const list = [ds('train-only', 192, 0), ds('with-val', 192, 48)];
    const id = signal('with-val');
    const datasets = { data: list } as unknown as Resource<ListedDataset[]>;
    const { target } = mountComponent(() => (
      <DatasetSection datasets={datasets} bind:datasetId={id} dataset={list.find((d) => d.id === id.get())} errors={cleanErrors()} />
    ));
    const note = () => target.querySelector('#dataset-note')?.textContent?.trim() ?? null;
    const describedBy = (sel: string) => target.querySelector(sel)?.getAttribute('aria-describedby') ?? null;

    expect(note()).toBeNull();
    expect(target.querySelector('[aria-live="polite"]')).not.toBeNull();
    target.querySelector<HTMLInputElement>('input[name="dataset"][value="train-only"]')!.click();
    flush();
    expect(id.get()).toBe('train-only');
    expect(note()).toMatch(/^No validation images: each epoch is scored on the training images/);
    expect(target.querySelector('[aria-live="polite"] #dataset-note')).not.toBeNull();
    expect(describedBy('[role="radiogroup"]')).toBe('dataset-note');
    expect(describedBy('select#dataset-pick')).toContain('dataset-note');

    target.querySelector<HTMLInputElement>('input[name="dataset"][value="with-val"]')!.click();
    flush();
    expect(note()).toBeNull();
    expect(describedBy('[role="radiogroup"]')).toBeNull();
    expect(describedBy('select#dataset-pick') ?? '').not.toContain('dataset-note');
  });

  it('uses singular "optimizer step" for 1 and plural "optimizer steps" for 0 and 2+ in EstimateFigures', () => {
    const cfg = signal<[number, number, number]>([0, 0, 0]);
    const epochs = signal(0);
    const val = <T,>(v: T) => computed(() => v);
    const s: EstimateFiguresState = {
      noFigures: val(false), estReady: val(true), batchN: val(16), stepsOpen: signal(false), estStale: val(false),
      estimating: signal(false), memShown: val(false), vram: val(0), onCloud: val(false), cloudCost: val(null),
      gpuMem: val(null), scale: val(1), onCpu: val(false), vramLevel: val(null), vramPct: val(0), noFit: val(false),
      fix: val(null), fixLoading: val(false), shortWhy: signal(true), epochs,
      cloudPick: { offer: val(undefined), hours: signal(0) } as unknown as CloudPick,
      sched: computed(() => ({ stepsPerEpoch: cfg.get()[0], accumulate: 4, steps: cfg.get()[1], warmup: 0 })),
      est: computed(() => ({
        stepsPerEpoch: Math.max(1, cfg.get()[0]), imgsPerS: 100, epochSeconds: 1, totalSeconds: 7, lowSeconds: 5, highSeconds: 10,
        vramBytes: 1024 ** 3, phases: [{ phase: 'mosaic' as const, epochs: Math.max(1, cfg.get()[2]), train_imgs_per_s: 100, epoch_s: 1 }],
        valImages: 4, valImgsPerS: 200, startupS: 6,
      })),
      shown: computed(() => ({
        lo: 5, hi: 10, rough: false, basis: 'Reference', how: 'Reference timing.', updated: null,
        phases: [{ phase: 'mosaic' as const, epochs: Math.max(1, cfg.get()[2]), train_imgs_per_s: 100, epoch_s: 1 }],
        val: { images: 4, rate: 200, reference: true }, startup: 6, vram: 1024 ** 3, vramMeasured: false,
      })),
      short: computed(() => ({ stepsPerEpoch: cfg.get()[0], accumulate: 4, steps: cfg.get()[1], warmup: 0, scratch: true, warmupHeavy: false, epochs: 200 })),
    };
    const { target } = mountComponent(() => <EstimateFigures s={s} where="rail" />);
    for (const [spe, total, ep, expectedSched, expectedCallout, expectedDetail] of [
      [0, 0, 0, '0 optimizer steps / epoch', 'Too short to learn: 0 optimizer steps.', '0 epochs × 0 optimizer steps.'],
      [1, 1, 1, '1 optimizer step / epoch', 'Too short to learn: 1 optimizer step.', '1 epoch × 1 optimizer step.'],
      [2, 4, 2, '2 optimizer steps / epoch', 'Too short to learn: 4 optimizer steps.', '2 epochs × 2 optimizer steps.'],
    ] as const) {
      cfg.set([spe, total, ep]);
      epochs.set(ep);
      flush();
      expect(target.querySelector('dd.sched button.steps')?.textContent).toContain(expectedSched);
      expect(target.querySelector('.short p.callout span')?.textContent?.trim()).toBe(expectedCallout);
      expect(target.querySelector('.short-why p')?.textContent?.replace(/\s+/g, ' ').trim()).toContain(expectedDetail);
    }
  });
});
