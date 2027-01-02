// @vitest-environment happy-dom
// Result screens & entry explorer: entry states, failure gallery, error export, MatchView, RobustnessSection focus, New loop, loop page/tab, section panels, zero-F1 captions, and leaderboard ranking.
import { flush, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Bench, BenchEntry as BenchEntryT, BenchResult as BenchResultT } from '$lib/api/types';
import { conf } from '$lib/format';
import { router } from '$lib/router';
import { pendingBlobRevokeCount, revokePendingBlobUrls, toCsv } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import BenchCompare from '../BenchCompare';
import BenchEntry from '../BenchEntry';
import BenchLoop from '../BenchLoop';
import BenchmarkPage from '../Benchmark';
import ImagesSection, { GALLERY_PAGE, MatchView } from './entry/ImagesSection';
import {
  buildBenchErrorExportCsvRows, buildBenchErrorExportJson, collectBenchErrorRows, ERROR_EXPORT_CSV_HEADERS,
  exportBenchErrorsCsv, exportBenchErrorsJson, filterAndSortImages,
} from './export';
import { AccuracySection, CalibrationSection, RobustnessSection, RunningPanel, SelfLabelSection } from './entry/Sections';
import {
  button, captureDownloads, click, clickBtn, dlg, makeAccuracyFixture, makeBenchFixture, makeBox as b,
  makeEntryFixture, makeEntryImage, makeResultFixture, mountNewLoop, pickOption, pressKey, q, qa, radio, settle,
  speakChart, stubClientSize, submitBtn, submitForm, text, typeInput, useBenchDom, waitUntil, withWidth,
} from './testHelpers';
import { FROZEN, loopPlanText } from './words';

const env = useBenchDom();
const page = (comp: Parameters<typeof env.page>[0], path: string) => env.page(comp, path, 16);

describe("an entry's page & section panels", () => {
  it('reads a complete entry, heatmap preview, and keyboard charts', async () => {
    await withWidth(async () => {
      await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f101');
      const links = qa<HTMLAnchorElement>('nav.jump a').map((a) => a.getAttribute('href')!);
      expect(links).toHaveLength(7); for (const id of links) expect(q(id)).not.toBeNull();
      const pts = qa('#score .r[data-axis] .c-pts').map((x) => Number(x.textContent!.replace('+', '')));
      expect(pts.reduce((a, c) => a + c, 0)).toBeCloseTo(Number(q('#score .r.sum .c-pts').textContent), 6);

      const jump = q('#robustness .preview-jump'), previewAnchor = q<HTMLDivElement>('#robustness .preview-anchor');
      click(q<HTMLButtonElement>('#robustness button.cell[aria-label^="Distance, severity 3:"]'));
      expect(q('[role="status"]', jump)?.textContent).toMatch(/Preview: Distance · severity 3/);
      const scrollSpy = vi.fn(); previewAnchor.scrollIntoView = scrollSpy; clickBtn('View preview', jump);
      expect([scrollSpy.mock.calls.length, previewAnchor.contains(document.activeElement)]).toEqual([1, true]);
      for (const s of speakChart('#self-labeling')) expect(s).toMatch(/^From [01]\.\d+ up:/);
      for (const s of speakChart('#calibration')) expect(s).toMatch(/\d/);
    });
  }, 10000);

  it('paginates gallery, opens image viewer, and preserves pages across bench rename', async () => {
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f101');
    const tiles = () => qa<HTMLButtonElement>('#images .tile:not(.sk)');
    expect(tiles()).toHaveLength(GALLERY_PAGE);
    clickBtn(/^Show \d+ more/); await settle(16); expect(tiles()).toHaveLength(2 * GALLERY_PAGE);
    click(tiles()[0]!); await settle(12); expect(q('.v-pos', dlg())?.textContent).toBe('1 of 360');
    const pages = vi.spyOn(hub.api, 'benchEntryImages');
    await hub.api.updateBench('bn_3c90', { name: 'Renamed' }); await settle(12);
    expect([pages.mock.calls.length, tiles().length]).toEqual([0, 2 * GALLERY_PAGE]);
  });

  it('renders unscored, running, and failed entry states', async () => {
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f104');
    expect([Boolean(q('#score')), q('#calibration svg'), /did not report confidences/.test(q('#calibration .n-why')?.textContent ?? '')]).toEqual([true, null, true]);
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f108'); expect([qa('.passes .pill.now').length, q('nav.jump')]).toEqual([1, null]);
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f107'); expect(text()).toContain((await hub.api.benchEntry('bn_3c90', 'be_f107')).error!);
  });

  it('renders RunningPanel queue copy, Calibration/Accuracy/SelfLabel edge cases, zero-F1 captions, and leaderboard ranking', async () => {
    const common = { bench: makeBenchFixture(), catalog: undefined, lost: false, ahead: [makeEntryFixture({ name: 'Orchard' })] };
    env.open(RunningPanel, { ...common, entry: makeEntryFixture({ status: 'queued' }) });
    expect([/one at a time.*Orchard/.test(q('.run-lead').textContent ?? ''), /GPU/i.test(text())]).toEqual([true, false]);
    env.open(RunningPanel, { ...common, entry: makeEntryFixture({ status: 'queued', contestant: { kind: 'agent', agent: 'codex', model: null, effort: 'low' } }) });
    expect(q('.run-lead').textContent).toBe('Waiting to start.');

    const bin = (lo: number, count: number, gap = 0) => ({ lo, hi: lo + 0.1, count, confidence: lo + 0.05, precision: lo + 0.05 - gap });
    env.open(CalibrationSection, { result: { calibration: { ece: 0.0242, detections: 100, bins: [bin(0.2, 15), bin(0.5, 22, 0.11), bin(0.7, 63)] } } as unknown as BenchResultT, entry: {} as BenchEntryT, bench: {} as Bench });
    expect([q('#calibration .tone')?.textContent, q('#calibration .sentence')?.textContent]).toEqual(['Well calibrated', expect.stringContaining('Some of its scores are off by more')]);
    env.open(AccuracySection, { result: { accuracy: makeAccuracyFixture({ map_small: null }) } as unknown as BenchResultT, entry: { images: 48, scored: false, missing_classes: [] } as unknown as BenchEntryT, bench: { classes: [], images: 360 } as unknown as Bench });
    expect(qa('#accuracy .sizes li').find((li) => /Small/.test(li.textContent ?? ''))?.textContent).toMatch(/None in the 48 images it ran/);
    env.open(SelfLabelSection, { result: { self_labeling: { target_precision: 0.9, threshold: null, precision: 0.95, recall: 0.62, mean_iou: 0.8, labels_per_image: 0.83, labels: 40, readiness: 'ready', curve: [{ confidence: 0, precision: 0.95, recall: 0.62, labels: 40 }] } } as unknown as BenchResultT, entry: { scored: false, images: 48 } as unknown as BenchEntryT, loop: null });
    expect(qa('#self-labeling .kv > div').some((d) => q('dt', d).textContent === 'Axis (objects at 90%)' && q('dd', d).textContent === '62%')).toBe(true);

    const realRes = hub.api.benchResult.bind(hub.api), realImgs = hub.api.benchEntryImages.bind(hub.api);
    vi.spyOn(hub.api, 'benchResult').mockImplementation(async (id, eid) => { const r = await realRes(id, eid); return { ...r, accuracy: { ...r.accuracy, precision: 0, recall: 0, f1: 0, best_conf: 1 } }; });
    vi.spyOn(hub.api, 'benchEntryImages').mockImplementation(async (id, eid, q2) => { const p = await realImgs(id, eid, q2); return { total: 2, conf: 0, images: p.images.slice(0, 2).map((im) => ({ ...im, detections: [], wrong: 0, missed: im.image.boxes.length })) }; });
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f101'); await settle(24);
    expect([q('#accuracy p.cap').textContent, q('#images .what').textContent]).toEqual(['F1 is 0 at every confidence, so there is no best-F1 confidence.', expect.stringMatching(/^It made no detections on the unchanged images\./)]);
  });

  it('unfreezes stopped plan', async () => {
    const stoppedExt = await hub.api.startBenchEntry('bn_9f03', { name: 'gone', contestant: { kind: 'external', open: true } });
    await page(BenchmarkPage, '/benchmarks/bn_9f03?tab=conditions'); expect(text()).toContain(FROZEN);
    await hub.api.stopBenchEntry('bn_9f03', stoppedExt.id);
    await page(BenchmarkPage, '/benchmarks/bn_9f03?tab=conditions'); expect(text()).not.toContain(FROZEN);
  });

  it('ranks leaderboard and Compare chips with stale entries', async () => {
    await page(BenchmarkPage, '/benchmarks/bn_3c90');
    const rows = qa('table.board tbody tr[data-id]');
    expect([rows[0]!.dataset.id, q('td.rank', rows.find((r) => r.dataset.id === 'be_f100')!)?.textContent?.startsWith('—'), conf(0.25)]).toEqual(['be_f101', true, '0.25']);
    await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_f100');
    expect(qa('.chips .chip').map((x) => q('.st', x)?.textContent ?? '')).toEqual(['', 'Earlier version']);
  });
});

describe('New loop & loops pages', () => {
  const qd = <T extends Element = HTMLElement>(sel: string) => q<T>(`dialog[open] ${sel}`);
  const send = async () => (submitForm(), await settle(20));

  it('validates NewLoopDialog, maps config errors, tracks arch defaults, and requires explicit conf when missing', async () => {
    await mountNewLoop(env);
    expect(['m_fast_n', 'm_mini_n', 'm_coco_s'].map((id) => q<HTMLOptionElement>(`option[value="${id}"]`, qd('select[id$="-teacher"]')).disabled)).toEqual([false, true, true]);
    expect(qd('.s-text').textContent).toBe(loopPlanText({ generations: 1, epochs: 30, poolImages: 1920, teacherEntry: true }));

    const { onstarted } = await mountNewLoop(env, { teacher: 'm_fast_n' });
    const [ep, sz] = [qd<HTMLInputElement>('input[id$="-ep"]'), qd<HTMLInputElement>('input[id$="-sz"]')];
    typeInput(ep, '0'); typeInput(sz, '650'); await send(); expect(onstarted).not.toHaveBeenCalled();
    vi.spyOn(hub.api, 'startBenchLoop').mockRejectedValueOnce(new ApiError(400, 'invalid_config', 'imgsz must be at least 64 for training, got 32'));
    typeInput(ep, '20'); typeInput(sz, '32'); await send();
    expect(document.getElementById(`${sz.id}-error`)?.textContent).toMatch(/imgsz must be at least 64/);
    typeInput(sz, '640'); await send(); expect(onstarted).toHaveBeenCalledWith(expect.objectContaining({ status: 'running' }));

    await mountNewLoop(env, { benchId: 'bn_5e12' });
    pickOption(qd<HTMLSelectElement>('select[id$="-teacher"]'), 'm_shapes_s'); await settle(); expect(qd<HTMLSelectElement>('select[id$="-arch"]').value).toBe('folo-s');
    pickOption(qd<HTMLSelectElement>('select[id$="-arch"]'), 'folo-m'); await settle();
    pickOption(qd<HTMLSelectElement>('select[id$="-teacher"]'), 'm_shapes_e5'); await settle(); expect(qd<HTMLSelectElement>('select[id$="-arch"]').value).toBe('folo-m');

    await mountNewLoop(env, { teacher: 'm_shapes_e5', benchId: 'bn_5e12' });
    expect([qd('.fc').getAttribute('data-forecast'), submitBtn().disabled]).toEqual(['none', true]);
    typeInput(qd<HTMLInputElement>('input[id$="-conf"]'), '0.30'); await settle(20);
    expect([qd('.fc').getAttribute('data-forecast'), submitBtn().disabled]).toEqual(['ok', false]);
  });

  it('renders BenchLoop improved/gen0/failed/running states and legacy ?loop= redirect', async () => {
    await page(BenchLoop, '/benchmarks/bn_5e12/loops/bl_07d1');
    expect([q('.v-word')?.textContent, qa('table.gens tbody tr').length]).toEqual(['Improved', 4]);

    hub.api = new MockApi('bench-loop-gen0', 0); await page(BenchLoop, '/benchmarks/bn_3c90/loops/bl_g0a1');
    expect([qa('.steps li .s-state').map((x) => x.textContent), qa('table.gens tbody tr.future').length]).toEqual([['now'], 2]);
    await hub.api.stopBenchLoop('bn_3c90', 'bl_g0a1'); vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 60_000);
    await page(BenchLoop, '/benchmarks/bn_3c90/loops/bl_g0a1'); expect(q('.hint')?.textContent).toBe('No generation was graded.');

    env.resetSubcase(); await page(BenchLoop, '/benchmarks/bn_5e12/loops/bl_9e40');
    expect([Boolean(q('[role=alert]')), q('.steps')]).toEqual([true, null]);
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    await page(BenchmarkPage, '/benchmarks/bn_5e12?tab=loops&loop=bl_07d1');
    expect(go).toHaveBeenCalledWith('/benchmarks/bn_5e12/loops/bl_07d1', { replace: true });

    env.resetSubcase();
    const real = hub.api.datasets.bind(hub.api), made = (await hub.api.benchLoop('bn_3c90', 'bl_f3a0')).generations[1]!.labels!.dataset_id;
    let calls = 0;
    vi.spyOn(hub.api, 'datasets').mockImplementation(async (s) => { const list = await real(s); return ++calls === 1 ? list : [...list, { ...list[0]!, id: made, name: 'gen 1' }]; });
    await page(BenchLoop, '/benchmarks/bn_3c90/loops/bl_f3a0');
    expect([/dataset deleted/.test(text()), Boolean(q(`a[href$="/datasets/${made}"]`))]).toEqual([false, true]);
  });
});

describe('ImagesSection error explorer, errorExport, MatchView & RobustnessSection', () => {
  const PIXEL = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
  const px = (v: string) => parseFloat(v), CLASSES = ['bolt', '=nut', 'washer'];

  it('exports formula-safe error CSV/JSON and drives ImagesSection filters, layers, inspector, MatchView, and RobustnessSection focus', async () => {
    const IMAGES = [
      makeEntryImage('im_1', [b(0, 0, 0, 20, 20), b(1, 50, 50, 70, 70), b(2, 100, 100, 120, 120)], [b(0, 0, 0, 20, 20, 0.95), b(0, 50, 50, 70, 70, 0.81), b(2, 100, 100, 110, 110, 0.64), b(1, 160, 160, 180, 180, 0.42)], 2, 3, 'img_01.jpg'),
      makeEntryImage('im_clean', [b(0, 10, 10, 30, 30)], [b(0, 10, 10, 30, 30, 0.99)], 0, 0, 'clean.jpg'),
    ];
    const analyzed = filterAndSortImages(IMAGES, 'errors', 'worst', CLASSES), input = { bench: { id: 'bn_1', name: 'Fasteners QA', classes: CLASSES }, entry: { id: 'be_1', name: 'folo-s', scored: true }, analyzed, filter: 'errors' as const, sort: 'worst' as const, conf: 0.5, loadedImages: 2, totalImages: 10 };
    const json = buildBenchErrorExportJson(input), csv = toCsv(ERROR_EXPORT_CSV_HEADERS, buildBenchErrorExportCsvRows(json.errors));
    expect([collectBenchErrorRows(analyzed, 'fp', CLASSES, true).length, json.summary.total_errors, csv.includes("'=nut")]).toEqual([3, 5, true]);
    const dl0 = captureDownloads(env);
    expect([exportBenchErrorsCsv(input), exportBenchErrorsJson(input), dl0.click.mock.calls.length, pendingBlobRevokeCount(), toast.items[0]?.title]).toEqual([true, true, 2, 2, 'Error analysis JSON exported']);
    revokePendingBlobUrls();
    expect(exportBenchErrorsCsv({ ...input, analyzed: filterAndSortImages([IMAGES[1]!], 'all', 'worst', CLASSES) })).toBe(false);

    env.resetSubcase(); stubClientSize(240, 240);
    const bench = makeBenchFixture({ images: 3, classes: ['bolt', 'nut'] }), entry = makeEntryFixture(), acc = makeAccuracyFixture({ best_conf: 0.5 });
    const sample = [
      makeEntryImage('im_fn', [b(0, 10, 10, 50, 50), b(1, 80, 80, 120, 120)], [b(0, 10, 10, 50, 50, 0.9)], 1, 0, 'missed_only.jpg'),
      makeEntryImage('im_fp', [b(1, 20, 20, 60, 60)], [b(0, 20, 20, 60, 60, 0.82), b(0, 130, 130, 160, 160, 0.41)], 1, 2, 'mismatch_fp.jpg'),
      makeEntryImage('im_clean', [b(0, 10, 10, 50, 50)], [b(0, 10, 10, 50, 50, 0.95)], 0, 0, 'clean.jpg'),
    ];
    const api = hub.api as MockApi;
    api.benchEntryImages = vi.fn(async () => ({ total: sample.length, conf: 0.5, images: sample }));
    api.benchImageUrl = vi.fn(async () => PIXEL);
    const dl = captureDownloads(env), tileFiles = () => qa('#images .tile:not(.sk)', env.target).map((t) => q('.image-description', t).textContent!.split(':')[0]);
    env.mount(() => <ImagesSection bench={bench} entry={entry} accuracy={acc} />);
    await waitUntil(() => qa('#images .tile:not(.sk)', env.target).length === 3, '3 tiles');
    expect(tileFiles()).toEqual(['mismatch_fp.jpg', 'missed_only.jpg', 'clean.jpg']);
    click(radio('False pos (FP)', q('[role="radiogroup"][aria-label="Filter images by error"]', env.target))!);
    expect(tileFiles()).toEqual(['mismatch_fp.jpg']);
    q<HTMLButtonElement>('[data-bench-error-export="csv"]', env.target).click();
    expect((await dl.read())[0]!.text).toContain(',FP,class-mismatch,');

    click(button('Pred', q('[aria-label="Canvas box layers"]', env.target))!);
    expect(qa('#images .tile .box.wrong, #images .tile .box.right', env.target)).toHaveLength(0);
    click(button('Pred', q('[aria-label="Canvas box layers"]', env.target))!);
    click(q<HTMLButtonElement>('#images .tile', env.target));
    const modal = await waitUntil(() => q('dialog[open]', env.target), 'inspector modal');
    expect(q('.v-list', modal).textContent).toContain('Class mismatch (GT: nut)');
    click(button('Error marks', q('[aria-label="Canvas box layers"]', modal))!);
    expect([qa('.box .x', modal).length, qa('.box.plain-pred', modal).length]).toEqual([0, 2]);

    stubClientSize(216, 162);
    env.mount(() => <MatchView src="/x.jpg" width={640} height={480} truth={[b(0, 0, 0, 640, 480)]} detections={[]} classes={['a']} />);
    const img = q<HTMLElement>('img', env.target); expect([img.style.inset, px(q<HTMLElement>('.box.missed', env.target).style.left) >= 2]).toEqual(['2.5px', true]);
    env.unmount(); expect(img.hasAttribute('src')).toBe(false);

    const res = signal<BenchResultT>(makeResultFixture([{ condition: 'haze', severities: [1, 3] }, { condition: 'blur', severities: [2, 4] }], entry));
    env.mount(() => <RobustnessSection result={res.get()} entry={entry} bench={bench} catalog={undefined} />);
    const blur4 = qa<HTMLButtonElement>('button.cell', env.target).find((x) => x.getAttribute('aria-label')?.startsWith('blur, severity 4'))!;
    blur4.focus(); click(blur4); res.set(makeResultFixture([{ condition: 'haze', severities: [1, 3] }], entry)); flush();
    const activeCell = q<HTMLButtonElement>('button.cell[tabindex="0"]', env.target);
    expect([activeCell.getAttribute('aria-label')?.includes('haze'), document.activeElement === activeCell]).toEqual([true, true]);
    pressKey(activeCell, 'ArrowRight'); expect(q<HTMLButtonElement>('button.cell[tabindex="0"]', env.target).getAttribute('aria-label')).toContain('haze, severity 3');
  });
});
