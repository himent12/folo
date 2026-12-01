// @vitest-environment happy-dom
import { flush as flushSync } from 'fw';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { MockApi } from '$lib/api/mock';
import {
  button, captureDownloads, makeAccuracyFixture, makeBenchFixture, makeBox, makeEntryFixture, makeEntryImage, pickOption, radio, stubClientSize, useBenchDom, waitUntil,
} from '../testHelpers';
import ImagesSection from './ImagesSection';

const BENCH = makeBenchFixture({ images: 3, classes: ['bolt', 'nut'] });
const ENTRY = makeEntryFixture();
const ACCURACY = makeAccuracyFixture({ precision: 0.8, recall: 0.75, f1: 0.77, best_conf: 0.5, map50: 0.8, map50_95: 0.6 });
const PIXEL = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';

const SAMPLE_IMAGES = [
  makeEntryImage('im_fn', [makeBox(0, 10, 10, 50, 50), makeBox(1, 80, 80, 120, 120)], [makeBox(0, 10, 10, 50, 50, 0.9)], 1, 0, 'missed_only.jpg'),
  makeEntryImage('im_fp', [makeBox(1, 20, 20, 60, 60)], [makeBox(0, 20, 20, 60, 60, 0.82), makeBox(0, 130, 130, 160, 160, 0.41)], 1, 2, 'mismatch_fp.jpg'),
  makeEntryImage('im_clean', [makeBox(0, 10, 10, 50, 50)], [makeBox(0, 10, 10, 50, 50, 0.95)], 0, 0, 'clean.jpg'),
];

const env = useBenchDom();

beforeEach(() => {
  stubClientSize(240, 240);
  const api = hub.api as MockApi;
  api.benchEntryImages = vi.fn(async () => ({ total: SAMPLE_IMAGES.length, conf: 0.5, images: SAMPLE_IMAGES }));
  api.benchImageUrl = vi.fn(async () => PIXEL);
});

describe('ImagesSection: Per-Image Error-Analysis Explorer', () => {
  it('filters by FN/FP/errors, sorts diagnostically, toggles GT/Pred/Errors layers, and shows per-box IoU & class mismatches', async () => {
    env.mount(() => <ImagesSection bench={BENCH} entry={ENTRY} accuracy={ACCURACY} />);
    await waitUntil(() => env.target.querySelectorAll('#images .tile:not(.sk)').length === 3, 'all 3 tiles loaded');

    const tileFiles = () => [...env.target.querySelectorAll('#images .tile:not(.sk)')].map((t) => t.getAttribute('aria-label')!.split(':')[0]);
    expect(tileFiles()).toEqual(['mismatch_fp.jpg', 'missed_only.jpg', 'clean.jpg']);

    const filterGroup = env.target.querySelector('[role="radiogroup"][aria-label="Filter images by error"]')!;
    radio('False pos (FP)', filterGroup)!.click();
    flushSync();
    expect(tileFiles()).toEqual(['mismatch_fp.jpg']);
    expect(env.target.querySelector('#images .count')?.textContent).toContain('1 matching of 3 loaded');

    filterGroup.querySelector<HTMLButtonElement>('[role="radio"]')!.click();
    flushSync();
    pickOption(env.target.querySelector<HTMLSelectElement>('select[aria-label="Sort evaluated images"]')!, 'lowest-score');
    expect(tileFiles()).toEqual(['mismatch_fp.jpg', 'missed_only.jpg', 'clean.jpg']);

    const predToggle = button('Pred', env.target.querySelector('[aria-label="Canvas box layers"]')!)!;
    expect(predToggle.getAttribute('aria-pressed')).toBe('true');
    predToggle.click();
    flushSync();
    expect(predToggle.getAttribute('aria-pressed')).toBe('false');
    expect(env.target.querySelectorAll('#images .tile .box.wrong, #images .tile .box.right')).toHaveLength(0);
    expect(env.target.querySelectorAll('#images .tile .box.plain-truth, #images .tile .box.missed').length).toBeGreaterThan(0);
    predToggle.click();
    flushSync();

    env.target.querySelector<HTMLButtonElement>('#images .tile')!.click();
    flushSync();
    const dlg = await waitUntil(() => env.target.querySelector('dialog[open]'), 'image inspector modal');
    const listText = dlg.querySelector('.v-list')?.textContent ?? '';
    expect(listText).toContain('Class mismatch (GT: nut)');
    expect(listText).toContain('Background FP');
    expect(listText).toContain('Missed · pred bolt');

    button('Errors', dlg.querySelector('[aria-label="Canvas box layers"]')!)!.click();
    flushSync();
    expect(dlg.querySelectorAll('.box .x')).toHaveLength(0);
    expect(dlg.querySelectorAll('.box.plain-pred')).toHaveLength(2);
    expect(dlg.querySelectorAll('.box.plain-truth')).toHaveLength(1);
  });

  it('exports filtered FP/FN error-analysis CSV and JSON from ImagesSection and disables export when no errors exist', async () => {
    const dl = captureDownloads(env);
    env.mount(() => <ImagesSection bench={BENCH} entry={ENTRY} accuracy={ACCURACY} />);
    await waitUntil(() => env.target.querySelectorAll('#images .tile:not(.sk)').length === 3, 'all 3 tiles loaded');

    const csvBtn = env.target.querySelector<HTMLButtonElement>('[data-bench-error-export="csv"]')!;
    const jsonBtn = env.target.querySelector<HTMLButtonElement>('[data-bench-error-export="json"]')!;
    expect([csvBtn.disabled, jsonBtn.disabled]).toEqual([false, false]);

    radio('False pos (FP)', env.target.querySelector('[role="radiogroup"][aria-label="Filter images by error"]')!)!.click();
    flushSync();
    csvBtn.click();
    jsonBtn.click();
    expect(dl.click).toHaveBeenCalledTimes(2);
    const [csv, json] = await dl.read();
    expect(csv!.text).toContain('mismatch_fp.jpg');
    expect(csv!.text).toContain(',FP,class-mismatch,');
    expect(csv!.text).toContain(',FP,background,');
    expect(csv!.text).not.toContain(',FN,');
    expect(JSON.parse(json!.text)).toMatchObject({ filter: 'fp', summary: { fp: 2, fn: 0 } });

    (hub.api as MockApi).benchEntryImages = vi.fn(async () => ({ total: 1, conf: 0.5, images: [SAMPLE_IMAGES[2]!] }));
    env.mount(() => <ImagesSection bench={BENCH} entry={ENTRY} accuracy={ACCURACY} />);
    await waitUntil(() => env.target.querySelectorAll('#images .tile:not(.sk)').length === 1, 'clean tile loaded');
    expect(env.target.querySelector<HTMLButtonElement>('[data-bench-error-export="csv"]')?.disabled).toBe(true);
    expect(env.target.querySelector<HTMLButtonElement>('[data-bench-error-export="json"]')?.disabled).toBe(true);
  });
});
