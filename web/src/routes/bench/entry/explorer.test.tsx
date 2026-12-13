// @vitest-environment happy-dom
// Bench entry explorer tests: error-analysis CSV/JSON export, ImagesSection explorer, MatchView geometry/chips, and RobustnessSection focus safety.
import { flush, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { MockApi } from '$lib/api/mock';
import type { BenchResult } from '$lib/api/types';
import { pendingBlobRevokeCount, revokePendingBlobUrls, toCsv } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import {
  button, captureDownloads, makeAccuracyFixture, makeBenchFixture, makeBox as b, makeEntryFixture, makeEntryImage,
  makeResultFixture, pickOption, pressKey, radio, stubClientSize, useBenchDom, waitUntil,
} from '../testHelpers';
import {
  buildBenchErrorExportCsvRows, buildBenchErrorExportJson, collectBenchErrorRows, ERROR_EXPORT_CSV_HEADERS,
  exportBenchErrorsCsv, exportBenchErrorsJson, filterAndSortImages,
} from './errorExport';
import ImagesSection, { MatchView } from './ImagesSection';
import { RobustnessSection } from './Sections';

const env = useBenchDom();
const PIXEL = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
const px = (v: string) => parseFloat(v);

describe('bench/entry errorExport & ImagesSection explorer', () => {
  const CLASSES = ['bolt', '=nut', 'washer'];
  const IMAGES = [
    makeEntryImage('im_1', [b(0, 0, 0, 20, 20), b(1, 50, 50, 70, 70), b(2, 100, 100, 120, 120)], [b(0, 0, 0, 20, 20, 0.95), b(0, 50, 50, 70, 70, 0.81), b(2, 100, 100, 110, 110, 0.64), b(1, 160, 160, 180, 180, 0.42)], 2, 3, 'img_01.jpg'),
    makeEntryImage('im_clean', [b(0, 10, 10, 30, 30)], [b(0, 10, 10, 30, 30, 0.99)], 0, 0, 'clean.jpg'),
  ];

  it('collects filtered FP/FN rows, writes formula-safe CSV/JSON downloads with toast and Blob cleanup', () => {
    const analyzedAll = filterAndSortImages(IMAGES, 'all', 'worst', CLASSES);
    const allErrors = collectBenchErrorRows(analyzedAll, 'all', CLASSES, true);
    expect(allErrors.map((r) => [r.box_key, r.error_type, r.error_category])).toEqual([
      ['d1', 'FP', 'class-mismatch'], ['d2', 'FP', 'localization'], ['d3', 'FP', 'background'], ['t1', 'FN', 'class-mismatch'], ['t2', 'FN', 'localization'],
    ]);
    expect(allErrors[0]).toMatchObject({ image_id: 'im_1', image_file: 'img_01.jpg', condition: 'unchanged', severity: null, class_name: 'bolt', other_class_name: '=nut', confidence: 0.81, iou: 1, x1: 50, y1: 50, x2: 70, y2: 70 });
    for (const [f, types] of [['fn', ['FN', 'FN']], ['fp', ['FP', 'FP', 'FP']]] as const) {
      expect(collectBenchErrorRows(filterAndSortImages(IMAGES, f, f, CLASSES), f, CLASSES, true).map((r) => r.error_type)).toEqual([...types]);
    }
    expect(collectBenchErrorRows(analyzedAll, 'all', CLASSES, false).every((r) => r.confidence === null)).toBe(true);

    const input = { bench: { id: 'bn_1', name: 'Fasteners QA', classes: CLASSES }, entry: { id: 'be_1', name: 'folo-s', scored: true }, analyzed: filterAndSortImages(IMAGES, 'errors', 'worst', CLASSES), filter: 'errors' as const, sort: 'worst' as const, conf: 0.5, loadedImages: 2, totalImages: 10 };
    const json = buildBenchErrorExportJson(input);
    expect(json.summary).toEqual({ total_errors: 5, fp: 3, fn: 2, by_category: { duplicate: 0, 'class-mismatch': 2, localization: 2, background: 1, missed: 0 } });
    const csv = toCsv(ERROR_EXPORT_CSV_HEADERS, buildBenchErrorExportCsvRows(json.errors));
    expect(csv).toContain('image_id,image_file,image_width,image_height,condition,severity,box_key,error_type,error_category');
    expect(csv).toContain("'=nut");

    const dl = captureDownloads(env);
    for (const [run, arg, title] of [[exportBenchErrorsCsv, input, 'Error analysis CSV exported'], [exportBenchErrorsJson, { ...input, filter: 'all' as const, analyzed: analyzedAll }, 'Error analysis JSON exported']] as const) {
      expect(run(arg)).toBe(true);
      expect(toast.items[0]).toMatchObject({ title, detail: expect.stringContaining('5 errors across 1 image (2 of 10 loaded)') });
    }
    expect(dl.raw[0]?.filename).toBe('bench-fasteners-qa-folo-s-errors.csv');
    expect([dl.click.mock.calls.length, pendingBlobRevokeCount()]).toEqual([2, 2]);
    revokePendingBlobUrls();

    const cleanOnly = filterAndSortImages([IMAGES[1]!], 'all', 'worst', CLASSES);
    expect([exportBenchErrorsCsv({ ...input, analyzed: cleanOnly }), exportBenchErrorsJson({ ...input, analyzed: cleanOnly })]).toEqual([false, false]);
  });

  it('filters, sorts, toggles layers, inspects boxes, and exports filtered errors in ImagesSection', async () => {
    const bench = makeBenchFixture({ images: 3, classes: ['bolt', 'nut'] }), entry = makeEntryFixture();
    const acc = makeAccuracyFixture({ precision: 0.8, recall: 0.75, f1: 0.77, best_conf: 0.5, map50: 0.8, map50_95: 0.6 });
    const sample = [
      makeEntryImage('im_fn', [b(0, 10, 10, 50, 50), b(1, 80, 80, 120, 120)], [b(0, 10, 10, 50, 50, 0.9)], 1, 0, 'missed_only.jpg'),
      makeEntryImage('im_fp', [b(1, 20, 20, 60, 60)], [b(0, 20, 20, 60, 60, 0.82), b(0, 130, 130, 160, 160, 0.41)], 1, 2, 'mismatch_fp.jpg'),
      makeEntryImage('im_clean', [b(0, 10, 10, 50, 50)], [b(0, 10, 10, 50, 50, 0.95)], 0, 0, 'clean.jpg'),
    ];
    stubClientSize(240, 240);
    const api = hub.api as MockApi;
    api.benchEntryImages = vi.fn(async () => ({ total: sample.length, conf: 0.5, images: sample }));
    api.benchImageUrl = vi.fn(async () => PIXEL);
    const dl = captureDownloads(env);
    const exportBtns = () => (['csv', 'json'] as const).map((k) => env.target.querySelector<HTMLButtonElement>(`[data-bench-error-export="${k}"]`)!);
    const tileFiles = () => [...env.target.querySelectorAll('#images .tile:not(.sk)')].map((t) => t.querySelector('.image-description')!.textContent!.split(':')[0]);

    env.mount(() => <ImagesSection bench={bench} entry={entry} accuracy={acc} />);
    await waitUntil(() => env.target.querySelectorAll('#images .tile:not(.sk)').length === 3, 'all 3 tiles loaded');
    expect(tileFiles()).toEqual(['mismatch_fp.jpg', 'missed_only.jpg', 'clean.jpg']);

    const filterGroup = env.target.querySelector('[role="radiogroup"][aria-label="Filter images by error"]')!;
    radio('False pos (FP)', filterGroup)!.click(); flush();
    expect(tileFiles()).toEqual(['mismatch_fp.jpg']);
    expect(env.target.querySelector('#images .count')?.textContent).toContain('1 matching of 3 loaded');

    const [csvBtn, jsonBtn] = exportBtns() as [HTMLButtonElement, HTMLButtonElement];
    expect([csvBtn.disabled, jsonBtn.disabled, csvBtn.getAttribute('aria-label'), jsonBtn.getAttribute('aria-label')]).toEqual([false, false, 'Export loaded errors as CSV', 'Export loaded errors as JSON']);
    expect(env.target.querySelector('.export-acts .num')?.textContent).toMatch(/3 of 3 loaded · 1 matching/);
    csvBtn.click(); jsonBtn.click();
    expect(dl.click).toHaveBeenCalledTimes(2);
    const [csv, json] = await dl.read();
    expect(csv!.text).toContain('mismatch_fp.jpg'); expect(csv!.text).toContain(',FP,class-mismatch,'); expect(csv!.text).toContain(',FP,background,'); expect(csv!.text).not.toContain(',FN,');
    expect(JSON.parse(json!.text)).toMatchObject({ filter: 'fp', summary: { fp: 2, fn: 0 } });

    filterGroup.querySelector<HTMLButtonElement>('[role="radio"]')!.click(); flush();
    pickOption(env.target.querySelector<HTMLSelectElement>('select[aria-label="Sort evaluated images"]')!, 'lowest-score');
    expect(tileFiles()).toEqual(['mismatch_fp.jpg', 'missed_only.jpg', 'clean.jpg']);

    const predToggle = button('Pred', env.target.querySelector('[aria-label="Canvas box layers"]')!)!;
    expect(predToggle.getAttribute('aria-pressed')).toBe('true');
    predToggle.click(); flush();
    expect(predToggle.getAttribute('aria-pressed')).toBe('false');
    expect(env.target.querySelectorAll('#images .tile .box.wrong, #images .tile .box.right')).toHaveLength(0);
    expect(env.target.querySelectorAll('#images .tile .box.plain-truth, #images .tile .box.missed').length).toBeGreaterThan(0);
    predToggle.click(); flush();

    env.target.querySelector<HTMLButtonElement>('#images .tile')!.click(); flush();
    const dlg = await waitUntil(() => env.target.querySelector('dialog[open]'), 'image inspector modal');
    const listText = dlg.querySelector('.v-list')?.textContent ?? '';
    for (const s of ['Class mismatch (GT: nut)', 'Background FP', 'Missed · pred bolt']) expect(listText).toContain(s);
    button('Error marks', dlg.querySelector('[aria-label="Canvas box layers"]')!)!.click(); flush();
    expect([dlg.querySelectorAll('.box .x').length, dlg.querySelectorAll('.box.plain-pred').length, dlg.querySelectorAll('.box.plain-truth').length]).toEqual([0, 2, 1]);

    api.benchEntryImages = vi.fn(async () => ({ total: 1, conf: 0.5, images: [sample[2]!] }));
    env.mount(() => <ImagesSection bench={bench} entry={entry} accuracy={acc} />);
    await waitUntil(() => env.target.querySelectorAll('#images .tile:not(.sk)').length === 1, 'clean tile loaded');
    expect(exportBtns().map((x) => x.disabled)).toEqual([true, true]);
  });
});

describe('MatchView & RobustnessSection', () => {
  const shown = (w: number, h: number, view: () => JSX.Element) => (stubClientSize(w, h), env.mount(view), env.target);
  const inset = () => env.target.querySelector<HTMLElement>('img')!.style.inset;
  const chipPositions = (root: HTMLElement) => [...root.querySelectorAll<HTMLElement>('.box')].map((x) => { const ch = x.querySelector<HTMLElement>('.chip')!; return { x: px(x.style.left) + px(ch.style.left), y: px(x.style.top) + px(ch.style.top) }; });

  it('cancels image loads on unmount, handles edge-safe insets, off-image boxes, and non-overlapping chips', () => {
    env.mount(() => <MatchView src="/api/bench/b/images/0" width={100} height={100} truth={[]} detections={[]} classes={['a']} />);
    const img = env.target.querySelector('img')!;
    expect(img.getAttribute('src')).toBe('/api/bench/b/images/0');
    env.unmount();
    expect(img.hasAttribute('src')).toBe(false);

    const root1 = shown(216, 162, () => <MatchView src="/x.jpg" width={640} height={480} truth={[b(0, 0, 0, 640, 480)]} detections={[]} classes={['a']} />);
    const [l, t, w, h] = ['left', 'top', 'width', 'height'].map((k) => px(root1.querySelector<HTMLElement>('.box.missed')!.style[k as 'left'])) as [number, number, number, number];
    expect([l >= 2, t >= 2, l + w <= 214, t + h <= 160, inset()]).toEqual([true, true, true, true, '2.5px']);

    shown(216, 162, () => <MatchView src="/x.jpg" width={640} height={480} truth={[b(0, 638, 100, 640, 200)]} detections={[]} classes={['a']} />);
    const sliver = env.target.querySelector<HTMLElement>('.box')!;
    expect([px(sliver.style.width), px(sliver.style.left) + 3 <= 216]).toEqual([1, true]);

    for (const [cw, ch, iw, ih, tr, dt, full] of [
      [216, 162, 640, 480, [], [b(0, 656, 100, 690, 200, 0.9)], false],
      [640, 480, 640, 480, [b(0, 0, 0, 640, 480)], [], true],
      [320, 10, 4096, 128, [b(0, 0, 0, 50, 128)], [], false],
    ] as const) {
      shown(cw, ch, () => <MatchView src="/x.jpg" width={iw} height={ih} truth={[...tr]} detections={[...dt]} classes={['a']} full={full} />);
      expect(inset()).toBe('0px');
      expect(env.target.querySelector('.box')).not.toBeNull();
    }

    const rootOff = shown(216, 162, () => <MatchView src="/x.jpg" width={640} height={480} truth={[]} detections={[b(0, 0, 0, 640, 480, 0.9), b(0, -16, 100, -12, 200, 0.9)]} classes={['a']} />);
    expect(inset()).not.toBe('0px');
    const [, off] = [...rootOff.querySelectorAll<HTMLElement>('.box')];
    expect(px(off!.style.left)).toBeCloseTo(-16 * 0.3375, 6);
    expect(px(off!.style.width)).toBeCloseTo(4 * 0.3375, 6);

    for (const [truths, secondTop] of [
      [[b(0, 40, 0, 130, 9), b(0, 40, 16, 190, 60)], null],
      [[b(0, 40, 0, 50, 4), b(0, 40, 43, 50, 43.2)], 43],
    ] as const) {
      const root = shown(216, 162, () => <MatchView src={null} width={216} height={162} truth={[...truths]} detections={[]} classes={['a']} full />);
      const at = chipPositions(root);
      expect(at).toHaveLength(2);
      if (secondTop !== null) expect(px(root.querySelectorAll<HTMLElement>('.box')[1]!.style.top)).toBe(secondTop);
      if (Math.abs(at[0]!.x - at[1]!.x) < 1) expect(Math.abs(at[0]!.y - at[1]!.y)).toBeGreaterThanOrEqual(14);
    }
  });

  it('restores RobustnessSection focus on vanishing cell without stealing external focus', () => {
    const entry = makeEntryFixture({ id: 'be_1', name: 'e1' });
    const bench = makeBenchFixture({ id: 'bn_1', name: 'Test', classes: ['box'], plan: { conditions: [{ condition: 'haze', severities: [1, 3], weight: 1 }] } });
    const BOTH = [{ condition: 'haze', severities: [1, 3] }, { condition: 'blur', severities: [2, 4] }], HAZE = [{ condition: 'haze', severities: [1, 3] }];
    const mountRob = () => {
      const res = signal<BenchResult>(makeResultFixture(BOTH, entry));
      env.mount(() => <RobustnessSection result={res.get()} entry={entry} bench={bench} catalog={undefined} />);
      const blur4 = [...env.target.querySelectorAll<HTMLButtonElement>('button.cell')].find((x) => x.getAttribute('aria-label')?.startsWith('blur, severity 4'))!;
      blur4.focus(); blur4.click(); flush();
      return { res, blur4 };
    };

    const { res, blur4 } = mountRob();
    expect([blur4.tabIndex, blur4 !== null, document.activeElement === blur4]).toEqual([0, true, true]);
    res.set(makeResultFixture(HAZE, entry)); flush();
    const activeCells = [...env.target.querySelectorAll<HTMLButtonElement>('button.cell[tabindex="0"]')];
    expect([activeCells.length, activeCells[0]!.getAttribute('aria-label')?.includes('haze'), document.activeElement === activeCells[0]]).toEqual([1, true, true]);
    expect(() => pressKey(document.activeElement!, 'ArrowRight')).not.toThrow();
    expect(env.target.querySelector<HTMLButtonElement>('button.cell[tabindex="0"]')?.getAttribute('aria-label')).toContain('haze, severity 3');

    env.resetSubcase();
    const outside = Object.assign(document.createElement('button'), { textContent: 'outside' });
    env.target.appendChild(outside);
    const { res: res2 } = mountRob();
    outside.focus();
    expect(document.activeElement).toBe(outside);
    res2.set(makeResultFixture(HAZE, entry)); flush();
    expect(document.activeElement).toBe(outside);
  });
});
