// @vitest-environment happy-dom
// Unit tests for Dataset(s): health/insights/report export, ImagePager, CLI/issue/remove/chip helpers, URL state, names, changes, and problem classification.
import { computed, createRoot, effect, flush } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, type Api } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { DatasetIssue, DatasetIssuesQuery, IssueCounts } from '$lib/api/types';
import { toCsv } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import { DEFAULT_STATE, emptyFilterSummary, leftForDataset, readState, returnQuery, writeState } from '../Datasets';
import { cleanPath, isFullPath, NAME_RE, nameFromPath, suggestName, uniqueName } from '../datasets/AddDatasetDialog';
import { landed, type Generation } from '../datasets/changes';
import { datasetProblem, isUnlabeled } from '../datasets/problem';
import { buildDatasetCurateCli, curateCliCopiedMessage, runsImpact, writtenByServer, type CurateCliMode } from './DatasetCurateCli';
import {
  buildDatasetHealthReportCsvRows, buildDatasetHealthReportJson, computeDatasetInsights, countBinLabel,
  DATASET_REPORT_CSV_HEADERS, exportDatasetReportCsv, exportDatasetReportJson, findingCount, healthChecks,
  issueAuditTag, issueCaption, kindLabel, noTraining, shareBelow, sizeBinLabel,
} from './health';
import { ImagePager, MAX_CACHED_PAGES, PAGE } from './ImageGrid';
import { loadIssues, loadKinds } from './StatsTab';
import { captureDownloads, deferred, makeDataset, makeImg, makePagedApi, makeStats, useDatasetDom } from './testHelpers';
import { rankedClassChips } from './ToolbarControls';

const ds = (over = {}) => makeDataset({ id: 'ds_x', name: 'x', path: '/x', classes: ['a', 'b', 'c'], splits: { train: 800, val: 200, test: 0 }, ...over });
const st = (over = {}) => makeStats({ class_counts: [1000, 1000, 1000], box_size_hist: { edges: [0, 0.05, 0.1, 1], counts: [10, 990, 2000] }, boxes_per_image_hist: { edges: [0, 1, 2, 4], counts: [0, 500, 500] }, ...over });
const mkCounts = (error: number, warning: number, by_kind: IssueCounts['by_kind'] = {}): IssueCounts => ({ error, warning, info: 0, by_kind });

describe('Dataset health, insights, and report export', () => {
  const env = useDatasetDom();

  it('computes healthChecks, findingCount, issue merging, histogram labels, noTraining, and insights', () => {
    expect([healthChecks(ds(), st()).map((x) => x.id), findingCount(healthChecks(ds(), st()))]).toEqual([['ok'], 0]);
    const h = healthChecks(ds(), st({ broken_labels: 3, empty_images: 20, box_size_hist: { edges: [0, 0.05, 1], counts: [500, 2500] } }));
    expect([h.map((x) => x.severity), findingCount(h), h.find((x) => x.id === 'tiny')?.action]).toEqual([
      ['danger', 'warning', 'info'], 3, { label: 'Train at 960 px', path: '/runs/new?dataset=ds_x&imgsz=960' },
    ]);

    const one = healthChecks(ds({ splits: { train: 1, val: 0, test: 0 } }), st()).find((x) => x.id === 'small')!;
    expect([one.title, one.short, one.tiny]).toEqual(['Small dataset (1 image)', 'only 1 image', '1 image']);
    expect(healthChecks(ds({ splits: { train: 120, val: 30, test: 0 } }), st()).find((x) => x.id === 'small')?.title).toBe('Small dataset (150 images)');

    const imb = healthChecks(ds(), st({ class_counts: [1200, 600, 200] }));
    expect(imb.find((x) => x.id === 'imbalance')).toMatchObject({ severity: 'warning', title: expect.stringContaining('6.0×'), detail: expect.stringContaining('a has 1,200') });
    expect(imb.some((x) => x.id === 'ok')).toBe(false);
    const ordered = healthChecks(ds(), st({ broken_labels: 3, class_counts: [1000, 0, 1000], empty_images: 5 }));
    expect([ordered[0]?.severity, ordered[1]?.severity, ordered.at(-1)?.id]).toEqual(['danger', 'danger', 'empty']);
    expect(healthChecks(ds(), st({ box_size_hist: { edges: [0, 0.05, 0.1, 1], counts: [400, 600, 2000] } })).find((x) => x.id === 'tiny')?.title).toMatch(/^13% /);
    expect(healthChecks(ds(), st({ box_size_hist: { edges: [0, 0.05, 0.1, 1], counts: [250, 750, 2000] } })).some((x) => x.id === 'tiny')).toBe(false);
    expect([healthChecks(ds(), st({ empty_images: 12 })).find((x) => x.id === 'empty')?.severity, healthChecks(ds(), st({ empty_images: 300 })).find((x) => x.id === 'empty')?.severity]).toEqual(['info', 'warning']);
    expect(healthChecks(ds({ splits: { train: 1000, val: 0, test: 0 } }), st()).some((x) => x.id === 'no-val')).toBe(true);

    const w = healthChecks(ds(), st(), mkCounts(0, 4));
    expect(w.find((x) => x.id === 'check-warnings')).toMatchObject({ title: '4 warnings from the dataset check', short: '4 check warnings', issues: 'warning' });
    expect([findingCount(w), healthChecks(ds(), st(), mkCounts(0, 0)).map((x) => x.id), healthChecks(ds(), st(), mkCounts(2, 0)).map((x) => x.id)]).toEqual([1, ['ok'], ['check-errors']]);
    const broken = healthChecks(ds(), st({ broken_labels: 3 }), mkCounts(3, 0));
    expect([broken.map((x) => x.id), broken[0]?.detail.includes('this page updates by itself'), broken[0]?.detail.includes('re-register')]).toEqual([['broken'], true, false]);
    expect(broken[0]).toMatchObject({ issues: 'error', kinds: ['broken_label', 'class_overflow', 'out_of_range_box'] });
    expect(healthChecks(ds(), st({ broken_labels: 3 }), mkCounts(3, 0, { broken_label: 1, class_overflow: 1, out_of_range_box: 1 })).map((x) => x.id)).toEqual(['broken']);
    const mixed = healthChecks(ds(), st({ broken_labels: 3 }), mkCounts(5, 0, { broken_label: 3, corrupt_image: 1, missing_image: 1 }));
    expect([mixed.map((x) => x.id), mixed.map((x) => x.files)]).toEqual([['broken', 'check-errors'], [3, 2]]);

    const edges = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1];
    expect(edges.slice(0, -1).map((lo, i) => sizeBinLabel(lo, edges[i + 1] ?? 1))).toEqual(['<1%', '1–2%', '2–5%', '5–10%', '10–20%', '20–50%', '≥50%']);
    expect([countBinLabel(0, 1, false), countBinLabel(2, 4, false), countBinLabel(32, 64, true), shareBelow({ edges: [0, 1, 2, 3], counts: [1, 1, 2] }, 2), noTraining(ds())]).toEqual(['0', '2–3', '32+', 0.5, null]);
    for (const [splits, want] of [
      [{ train: 0, val: 0, test: 72 }, 'all 72 images are in the test split'],
      [{ train: 0, val: 1, test: 0 }, 'its 1 image is in the val split'],
      [{ train: 0, val: 1200, test: 30 }, 'its 1,230 images are in the val and test splits'],
      [{ train: 0, val: 0, test: 0 }, 'it has no images'],
    ] as const) expect(noTraining(ds({ splits }))?.where).toBe(want);

    const clean = computeDatasetInsights(makeDataset(), makeStats());
    expect(clean).toMatchObject({ totalImages: 1000, imbalanceRatio: 1.2, imbalanced: false, balanceTone: 'ok', qualityTone: 'ok', underrepresented: [], missingClasses: [], noVal: false, noTrain: false });
    expect(clean.boxesPerImage).toBeCloseTo(3.0);
    expect([clean.mostCommon?.name, clean.rarest?.name, clean.splits.map((s) => [s.split, Math.round(s.pct)])]).toEqual(['bolt', 'washer', [['train', 80], ['val', 15], ['test', 5]]]);
    const imbI = computeDatasetInsights(makeDataset(), makeStats({ boxes: 1270, class_counts: [1000, 220, 50] }));
    expect([imbI.imbalanceRatio, imbI.imbalanced, imbI.balanceTone, imbI.underrepresented.map((c) => c.name), imbI.rarest?.cls]).toEqual([20, true, 'warning', ['washer'], 2]);
    const bad = computeDatasetInsights(
      makeDataset({ splits: { train: 100, val: 0, test: 0 } }),
      makeStats({ boxes: 500, empty_images: 15, broken_labels: 2, class_counts: [400, 100, 0], box_size_hist: { edges: [0, 0.05, 1], counts: [120, 380] } }),
      { error: 2, warning: 4, info: 15, by_kind: { clipped_box: 4 } },
    );
    expect(bad).toMatchObject({ missingClasses: [{ cls: 2, name: 'washer' }], balanceTone: 'danger', qualityTone: 'danger', emptyWarn: true, tinyWarn: true, checkWarnings: 4, noVal: true });
    expect(computeDatasetInsights(makeDataset({ splits: { train: 0, val: 0, test: 0 } }), makeStats({ boxes: 0, class_counts: [0, 0, 0], box_size_hist: { edges: [0, 1], counts: [0] } })))
      .toMatchObject({ totalImages: 0, boxesPerImage: null, imbalanceRatio: null, emptyPct: 0, tinyBoxPct: 0, noTrain: true, noVal: true });
  });

  it('builds structured JSON/CSV health reports and triggers downloads with toast feedback', () => {
    const rDs = makeDataset({ id: 'ds_parts', name: 'parts-qa', path: 'D:/datasets/parts-qa', classes: ['bolt', '=nut', 'washer'], created: '2026-11-10T00:00:00Z', splits: { train: 80, val: 20, test: 0 } });
    const rSt = makeStats({ boxes: 650, empty_images: 15, broken_labels: 2, class_counts: [600, 50, 0], box_size_hist: { edges: [0, 0.05, 1], counts: [100, 550] }, boxes_per_image_hist: { edges: [0, 1, 4, 8], counts: [15, 60, 25] } });
    const rCounts: IssueCounts = { error: 2, warning: 4, info: 15, by_kind: { broken_label: 2, clipped_box: 3, duplicate_image: 1, empty_image: 15 } };

    const json = buildDatasetHealthReportJson(rDs, rSt, rCounts);
    expect(json.summary).toMatchObject({ total_images: 100, total_boxes: 650, boxes_per_image: 6.5, empty_images: 15, broken_labels: 2, class_count: 3, present_classes: 2, missing_classes: 1, imbalance_ratio: 12, tiny_boxes: 100 });
    expect(json.splits).toEqual({ train: 80, val: 20, test: 0, train_pct: 80, val_pct: 20, test_pct: 0 });
    expect(json.classes).toEqual([
      { class_id: 0, name: 'bolt', boxes: 600, share_pct: 92.31, status: 'ok' },
      { class_id: 1, name: '=nut', boxes: 50, share_pct: 7.69, status: 'rare' },
      { class_id: 2, name: 'washer', boxes: 0, share_pct: 0, status: 'missing' },
    ]);
    for (const id of ['broken', 'missing', 'imbalance']) expect(json.health_findings.some((f) => f.id === id)).toBe(true);
    expect(json.check_issues?.by_kind).toEqual([
      { kind: 'broken_label', label: 'Broken label', severity: 'error', count: 2 },
      { kind: 'clipped_box', label: 'Clipped box', severity: 'warning', count: 3 },
      { kind: 'duplicate_image', label: 'Duplicate image', severity: 'warning', count: 1 },
      { kind: 'empty_image', label: 'Empty image', severity: 'info', count: 15 },
    ]);
    const future = buildDatasetHealthReportJson(rDs, rSt, { ...rCounts, by_kind: { ...rCounts.by_kind, future_check: 2 } as unknown as IssueCounts['by_kind'] });
    expect(future.check_issues?.by_kind.find((e) => e.kind === 'future_check')).toEqual({ kind: 'future_check', label: 'Future check', severity: 'unknown', count: 2 });

    const rows = buildDatasetHealthReportCsvRows(rDs, rSt, rCounts);
    expect(rows.some((r) => r[0] === 'split' && r[1] === 'train' && r[2] === 80)).toBe(true);
    expect(rows.some((r) => r[0] === 'class' && r[1] === '=nut' && r[2] === 50)).toBe(true);
    expect(rows.some((r) => r[0] === 'check_issue' && r[1] === 'Clipped box' && r[2] === 3)).toBe(true);
    const csv = toCsv(DATASET_REPORT_CSV_HEADERS, rows);
    expect(csv).toContain('section,name,count,share_pct,severity,detail\r\n');
    expect(csv).toContain("class,'=nut,50,7.69,warning,fewer than 100 boxes\r\n");

    const dl = captureDownloads(env);
    vi.useFakeTimers();
    env.onCleanup(() => void vi.useRealTimers());
    expect(exportDatasetReportCsv(rDs, rSt, rCounts)).toBe(true);
    expect(toast.items[0]?.title).toBe('Health report CSV exported');
    expect(exportDatasetReportJson(rDs, rSt, rCounts)).toBe(true);
    expect(toast.items).toHaveLength(1);
    expect(toast.items[0]?.title).toBe('Health report JSON exported');
    expect(dl.raw).toHaveLength(2);
    expect([dl.createSpy.mock.calls.length, dl.clickSpy.mock.calls.length]).toEqual([2, 2]);
    vi.advanceTimersByTime(1000);
    expect(dl.revokeSpy).toHaveBeenCalledTimes(2);
  });
});

describe('ImagePager', () => {
  const saved = hub.api;
  afterEach(() => { hub.api = saved; });

  it('handles flaky retries, empty reloads, per-page reactivity isolation, and stale reload()/find() drops', async () => {
    const mock = new MockApi('normal', 0);
    let failOnce = true;
    hub.api = { datasetImages: (id, q) => (q.offset === 100 && failOnce ? ((failOnce = false), Promise.reject(new Error('flaky'))) : mock.datasetImages(id, q)) } as Api;
    const pager = new ImagePager('ds_fasteners', undefined, undefined);
    await pager.at(0);
    await pager.at(150);
    expect([pager.total, !!pager.error, pager.get(150)]).toEqual([2400, true, undefined]);
    pager.retry();
    await pager.at(150);
    expect([pager.error, pager.get(150)?.id !== undefined]).toEqual([undefined, true]);

    let none = true;
    hub.api = { datasetImages: async (id, q) => (none ? { total: 0, images: [] } : mock.datasetImages(id, q)) } as Api;
    const emptyPager = new ImagePager('ds_fasteners', undefined, 2);
    await emptyPager.at(0);
    expect(emptyPager.total).toBe(0);
    none = false; emptyPager.reload();
    await vi.waitFor(() => expect(emptyPager.total).toBeGreaterThan(0));

    hub.api = { datasetImages: (id, q) => mock.datasetImages(id, q) } as Api;
    const iso = new ImagePager('ds_fasteners', undefined, undefined);
    let p0 = 0, p0Rev = 0, p1 = 0;
    const stop = createRoot((dispose) => { effect(() => { void iso.get(0); p0++; }); effect(() => { void iso.revisionOf(0); p0Rev++; }); effect(() => { void iso.get(PAGE); p1++; }); return dispose; });
    try {
      flush(); expect([p0, p0Rev, p1]).toEqual([1, 1, 1]);
      await iso.at(0); flush(); expect([p0, p0Rev, p1]).toEqual([2, 2, 1]);
      await iso.at(PAGE); flush(); expect([p0, p0Rev, p1]).toEqual([2, 2, 2]);
    } finally { stop(); }

    let first = 'before.jpg', hold: Promise<void> | null = null;
    const reads: number[] = [];
    hub.api = {
      datasetImages: async (id, q) => {
        const name = first; reads.push(q.offset ?? 0);
        const page = await mock.datasetImages(id, q);
        if (hold) await hold;
        return { ...page, images: page.images.map((im, k) => (k === 0 && q.offset === 0 ? { ...im, file: name } : im)) };
      },
    } as Api;
    const r1 = new ImagePager('ds_fasteners', undefined, undefined);
    await r1.at(0);
    const g1 = deferred(); hold = g1.promise;
    const early = r1.at(250);
    first = 'after.jpg'; r1.reload(); hold = null;
    expect([r1.get(0)?.file, r1.indexOf(r1.get(0)!.id)]).toEqual(['before.jpg', 0]);
    await vi.waitFor(() => expect(r1.get(0)?.file).toBe('after.jpg'));
    g1.resolve(); await early.catch(() => undefined);
    expect([r1.get(250), reads.filter((o) => o === 0).length, r1.revision, r1.revisionOf(0), r1.revisionOf(250), r1.refreshed]).toEqual([undefined, 2, 1, 1, 0, 1]);

    let fail = false;
    const flakyApi: Partial<Api> = { datasetImages: (id, q) => (fail ? Promise.reject(new Error('offline')) : mock.datasetImages(id, q)) };
    hub.api = flakyApi as Api;
    const r2 = new ImagePager('ds_fasteners', undefined, undefined);
    const last = await r2.at(99);
    fail = true; r2.reload(); r2.get(0);
    await vi.waitFor(() => expect(r2.error).toBeTruthy());
    await expect(r2.find(last!.id)).rejects.toThrow('offline');
    const spy = vi.spyOn(flakyApi, 'datasetImages');
    fail = false; r2.retry();
    await vi.waitFor(() => expect(r2.error).toBeUndefined());
    expect(spy).toHaveBeenCalledOnce();

    const g2 = deferred(); let firstInflight = true;
    hub.api = { datasetImages: async (id, q) => { if (q.offset === 100 && firstInflight) { firstInflight = false; await g2.promise; } return mock.datasetImages(id, q); } } as Api;
    const r3 = new ImagePager('ds_fasteners', undefined, undefined);
    await r3.at(0); r3.ensure(100, 120); r3.reload(); g2.resolve();
    expect(r3.get(100)).toBeUndefined();
    await vi.waitFor(() => expect(r3.get(100)?.id).toBeDefined());
  });

  it('enforces LRU eviction, visible-first ensure(), 1-page caps, detached re-subscribes, and dispose() bailouts', async () => {
    const reads: number[] = [];
    let ver = 'v1';
    hub.api = makePagedApi({ total: 1200, filePrefix: () => ver, onRead: (q) => void reads.push((q.offset ?? 0) / PAGE) });
    expect(MAX_CACHED_PAGES).toBe(50);

    const lru = new ImagePager('ds_big', undefined, undefined, 0, 3);
    await lru.at(0); await lru.at(PAGE); await lru.at(2 * PAGE);
    expect([lru.cachedPages, lru.get(0)?.id]).toEqual([3, 'img_0']);
    await lru.at(3 * PAGE);
    expect([lru.cachedPages, lru.get(0)?.id, lru.get(PAGE), lru.indexOf(`img_${PAGE}`)]).toEqual([3, 'img_0', undefined, -1]);
    const before = reads.length;
    expect((await lru.at(PAGE))?.id).toBe(`img_${PAGE}`);
    expect([reads.length, lru.cachedPages]).toEqual([before + 1, 3]);

    const order = new ImagePager('ds_big', undefined, undefined);
    await order.at(0); reads.length = 0;
    order.ensure(2 * PAGE, 6 * PAGE, 3 * PAGE, 5 * PAGE);
    await vi.waitFor(() => expect(reads).toHaveLength(4));
    expect(reads).toEqual([3, 4, 2, 5]);

    const obs = new ImagePager('ds_big', undefined, 0, 0, 3);
    let seen: string | undefined;
    const stopObs = createRoot((dispose) => { effect(() => { seen = obs.get(0)?.file; }); return dispose; });
    try {
      await obs.at(0); flush(); expect(seen).toBe('v1_0.jpg');
      expect([await obs.find('img_missing'), obs.get(0)?.file, obs.indexOf('img_0')]).toEqual([-1, 'v1_0.jpg', 0]);
      ver = 'v2'; obs.reload(); flush();
      await vi.waitFor(() => { flush(); expect(seen).toBe('v2_0.jpg'); });
    } finally { stopObs(); }

    const cap1 = new ImagePager('ds_big', undefined, undefined, 0, 1);
    const stopCap = createRoot((dispose) => { effect(() => { void cap1.get(0); }); return dispose; });
    try {
      await cap1.at(0); flush();
      expect([await cap1.find('img_500'), cap1.indexOf('img_500'), cap1.get(500)?.id]).toEqual([500, 500, 'img_500']);
    } finally { stopCap(); }

    const gA = deferred(), gB = deferred();
    hub.api = makePagedApi({ total: 500, onRead: async (q) => { if ((q.offset ?? 0) === 0) await gA.promise; if ((q.offset ?? 0) === PAGE) await gB.promise; } });
    const conc = new ImagePager('ds_big', undefined, undefined, 0, 1);
    const a = conc.at(0), b = conc.at(PAGE);
    gA.resolve(); gB.resolve();
    expect((await Promise.all([a, b])).map((im) => im?.id)).toEqual(['img_0', `img_${PAGE}`]);

    // Detached computed re-subscribe
    let tag = 'v1';
    hub.api = makePagedApi({ total: 200, filePrefix: () => tag });
    const det = new ImagePager('ds_detach', undefined, undefined);
    const firstC = computed(() => det.get(0));
    const vals: (string | undefined)[] = [];
    const s1 = createRoot((dispose) => { effect(() => void vals.push(firstC.get()?.file)); return dispose; });
    flush(); s1();
    await det.at(0); flush();
    const s2 = createRoot((dispose) => { effect(() => void vals.push(firstC.get()?.file)); return dispose; });
    try {
      flush(); expect(vals.at(-1)).toBe('v1_0.jpg');
      tag = 'v2'; det.reload(); flush(); await Promise.resolve(); await Promise.resolve(); flush();
      expect(vals.at(-1)).toBe('v2_0.jpg');
    } finally { s2(); }

    // Interrupted find(), cold lookup, and post-dispose bailout
    const g1 = deferred(), g2 = deferred();
    let calls = 0;
    hub.api = makePagedApi({ total: 300, prefix: () => 'alpha', onRead: async () => { const my = ++calls; if (my === 1) await g1.promise; else if (my === 2) await g2.promise; } });
    const rf = new ImagePager('ds_rf', undefined, 0);
    const pendingFound = rf.find('alpha_3');
    rf.reload(); g1.resolve();
    await new Promise((r) => setTimeout(r, 0));
    expect(rf.total).toBeNull();
    g2.resolve();
    expect([await pendingFound, calls]).toEqual([3, 2]);
    rf.dispose();
    expect([await rf.find('alpha_missing'), await rf.at(250), calls]).toEqual([-1, undefined, 2]);

    let smallCalls = 0;
    hub.api = makePagedApi({ total: 10, onRead: () => void smallCalls++ });
    expect([await new ImagePager('ds_sc', undefined, 0).find('img_3'), smallCalls]).toEqual([3, 1]);

    const pageGate = deferred<{ total: number; images: ReturnType<typeof makeImg>[] }>();
    hub.api = { datasetImages: () => pageGate.promise } as unknown as Api;
    const dp1 = new ImagePager('ds_dp1', undefined, undefined);
    const pendingAt = dp1.at(0); dp1.dispose();
    pageGate.resolve({ total: 10, images: [makeImg(0, 'beta')] });
    expect([await pendingAt, dp1.get(0), dp1.total]).toEqual([undefined, undefined, null]);

    let scanCalls = 0; const scanStarted = deferred();
    hub.api = {
      datasetImages: (_id, _q, sig) => {
        scanCalls++;
        if (scanCalls === 1) return Promise.resolve({ total: 500, images: Array.from({ length: PAGE }, (_, k) => makeImg(k, 'beta')) });
        return new Promise((_res, rej) => { sig?.addEventListener('abort', () => rej(new DOMException('aborted', 'AbortError')), { once: true }); scanStarted.resolve(); });
      },
    } as Api;
    const dp2 = new ImagePager('ds_dp2', undefined, 0);
    const pendingFind = dp2.find('beta_450');
    await scanStarted.promise; dp2.dispose();
    expect(await pendingFind).toBe(-1);
  });
});

describe('Dataset(s) CLI, issues, remove, class-chip, URL state, names, changes, and problem helpers', () => {
  afterEach(() => { vi.restoreAllMocks(); vi.resetModules(); });

  it('builds shell-safe curation CLI commands, warnings, and placeholder guidance', () => {
    const baseDs = makeDataset({ id: 'ds_fasteners', name: 'fasteners', path: 'D:/datasets/fasteners', classes: ['bolt', 'hex nut', '-washer'], splits: { train: 800, val: 160, test: 40 } });
    const baseSt = makeStats({ boxes: 1450, empty_images: 140, class_counts: [900, 400, 150], box_size_hist: { edges: [0, 0.05, 1], counts: [50, 1400] }, boxes_per_image_hist: { edges: [0, 1, 2, 4], counts: [140, 400, 460] } });
    const noEmpty = { ...baseSt, empty_images: 0 };
    const cases: Array<[ReturnType<typeof makeDataset>, CurateCliMode, Parameters<typeof buildDatasetCurateCli>[2], string]> = [
      [baseDs, 'check', {}, 'folo dataset check D:/datasets/fasteners --perceptual --fix-dry-run'],
      [baseDs, 'split', {}, 'folo dataset split D:/datasets/fasteners --out <out_dir>/fasteners-split --val 0.2 --seed 0'],
      [baseDs, 'filter', { stats: baseSt }, 'folo dataset filter D:/datasets/fasteners --out <out_dir>/fasteners-filtered --drop-empty-images'],
      [baseDs, 'filter', { stats: noEmpty, activeSplit: 'val' }, 'folo dataset filter D:/datasets/fasteners --out <out_dir>/fasteners-filtered --split val'],
      [baseDs, 'merge', {}, 'folo dataset merge D:/datasets/fasteners <other_dataset> --out <out_dir>/fasteners-merged --splits stratified --val 0.2'],
      [baseDs, 'convert', {}, 'folo dataset convert D:/datasets/fasteners <out_dir>/fasteners-coco --to coco'],
      [{ ...baseDs, format: 'coco' }, 'convert', {}, 'folo dataset convert D:/datasets/fasteners <out_dir>/fasteners-yolo --to yolo'],
      [baseDs, 'convert', { targetFormat: 'voc' }, 'folo dataset convert D:/datasets/fasteners <out_dir>/fasteners-voc --to voc'],
      [{ ...baseDs, path: '-leading-dash' }, 'convert', { targetFormat: 'coco' }, 'folo dataset convert --to coco -- -leading-dash <out_dir>/fasteners-coco'],
      [baseDs, 'export', {}, 'folo dataset export D:/datasets/fasteners --out <out_dir> --format coco --images copy'],
      [baseDs, 'export', { activeSplit: 'val', cocoImageMode: 'reference', cocoPretty: true }, 'folo dataset export D:/datasets/fasteners --out <out_dir> --format coco --split val --images reference --pretty'],
      [{ ...baseDs, path: '-leading-dash' }, 'export', { cocoImageMode: 'link' }, 'folo dataset export --out <out_dir> --format coco --images link -- -leading-dash'],
      [{ ...baseDs, path: "-O'Brien's data" }, 'check', {}, "folo dataset check --perceptual --fix-dry-run -- '-O''Brien''s data'"],
      [{ ...baseDs, path: "-O'Brien's data" }, 'filter', { stats: noEmpty, activeClass: 1 }, "folo dataset filter --out <out_dir>/fasteners-filtered --include-class 'hex nut' -- '-O''Brien''s data'"],
      [baseDs, 'filter', { stats: noEmpty, activeClass: 2 }, 'folo dataset filter D:/datasets/fasteners --out <out_dir>/fasteners-filtered --include-class=-washer'],
      [{ ...baseDs, path: 'D:\\my datasets\\fasteners\\' }, 'export', {}, "folo dataset export 'D:\\my datasets\\fasteners' --out <out_dir> --format coco --images copy"],
      [{ ...baseDs, path: 'D:\\' }, 'export', {}, 'folo dataset export D:/ --out <out_dir> --format coco --images copy'],
      [{ ...baseDs, path: '--%' }, 'export', {}, 'folo dataset export ./--% --out <out_dir> --format coco --images copy'],
      [{ ...baseDs, path: 'D:\\my datasets\\fasteners\\' }, 'convert', {}, "folo dataset convert 'D:\\my datasets\\fasteners' <out_dir>/fasteners-coco --to coco"],
      [{ ...baseDs, path: '--%' }, 'merge', {}, 'folo dataset merge ./--% <other_dataset> --out <out_dir>/fasteners-merged --splits stratified --val 0.2'],
    ];
    for (const [d, mode, opts, want] of cases) expect(buildDatasetCurateCli(d, mode, opts).command).toBe(want);

    const edgeDs = { ...baseDs, classes: ['nut, washer', 'kid"s class', 'back`tick'] };
    const comma = buildDatasetCurateCli(edgeDs, 'filter', { stats: noEmpty, activeClass: 0 });
    const dquote = buildDatasetCurateCli(edgeDs, 'filter', { stats: noEmpty, activeClass: 1 });
    const backtick = buildDatasetCurateCli(edgeDs, 'filter', { stats: noEmpty, activeClass: 2 });
    const badPath = buildDatasetCurateCli({ ...baseDs, name: 'bad; rm -rf /', path: '/data/bad"dir' }, 'convert');
    expect([comma.command.includes('--include-class'), comma.warning]).toEqual([false, expect.stringContaining('comma')]);
    expect([dquote.command.includes('--include-class'), dquote.warning]).toEqual([false, expect.stringContaining('double quote')]);
    expect([backtick.warning, backtick.command.includes("--include-class 'back`tick'"), backtick.description.includes('back`tick')]).toEqual([null, true, true]);
    expect([badPath.command.includes('<dataset_path>'), badPath.command.includes('rm -rf'), badPath.warning]).toEqual([true, false, expect.stringContaining('Windows PowerShell')]);
    for (const [snippet, want] of [
      [buildDatasetCurateCli(baseDs, 'check'), 'Run this audit & dedup command from your terminal.'],
      [buildDatasetCurateCli(baseDs, 'export'), 'Replace <out_dir> before running this export coco command.'],
      [buildDatasetCurateCli(baseDs, 'merge'), 'Replace <other_dataset> and <out_dir> before running this merge command.'],
      [badPath, 'Replace <dataset_path> and <out_dir> before running this convert command.'],
      [buildDatasetCurateCli({ ...baseDs, path: '/data/bad"dir' }, 'merge'), 'Replace <dataset_path>, <other_dataset> and <out_dir> before running this merge command.'],
      [buildDatasetCurateCli({ ...baseDs, path: '/data/road/<archive>', classes: ['<unknown>', 'bolt'] }, 'check'), 'Run this audit & dedup command from your terminal.'],
    ] as const) expect(curateCliCopiedMessage(snippet)).toBe(want);
  });

  it('loads legacy/modern issues, ranks class chips, summarizes run impact, and classifies dataset problems', async () => {
    const all: DatasetIssue[] = [
      ...Array.from({ length: 1500 }, (_, i): DatasetIssue => ({ kind: 'empty_image', severity: 'info', file: `images/train/${String(i).padStart(6, '0')}.png`, line: null, message: 'no boxes' })),
      { kind: 'broken_label', severity: 'error', file: 'labels/val/000002.txt', line: 3, message: 'bad' },
      { kind: 'class_overflow', severity: 'error', file: 'labels/val/000001.txt', line: 1, message: 'bad' },
    ];
    const oldApi = { async datasetIssues(_id: string, q: DatasetIssuesQuery) { const m = all.filter((i) => !q.kind || i.kind === q.kind); const off = q.offset ?? 0; return { total: m.length, issues: m.slice(off, off + Math.min(1000, q.limit ?? 100)) }; } };
    const err = await loadIssues(oldApi, 'ds', 'error');
    expect([err.total, err.counts, err.byKind, err.list.map((i) => i.file)]).toEqual([2, undefined, { broken_label: 1, class_overflow: 1 }, ['labels/val/000001.txt', 'labels/val/000002.txt']]);
    expect((await loadIssues(oldApi, 'ds', 'info', 1200)).list).toHaveLength(1200);
    const sub = await loadKinds({ async datasetIssues(id, q) { return q.kind === 'corrupt_image' ? { total: 1, issues: [{ kind: 'corrupt_image' as const, severity: 'error' as const, file: 'images/fake.jpg', line: null, message: 'cannot decode' }] } : oldApi.datasetIssues(id, q); } }, 'ds', 'error', ['broken_label', 'class_overflow']);
    expect([sub.total, sub.list.map((i) => i.kind)]).toEqual([2, ['class_overflow', 'broken_label']]);

    const c = { error: 1, warning: 2, info: 1, by_kind: { broken_label: 1, clipped_box: 1, duplicate_image: 1, empty_image: 1 } };
    const queries: DatasetIssuesQuery[] = [];
    const modern = { async datasetIssues(_id: string, q: DatasetIssuesQuery) { queries.push(q); const m = [{ kind: 'clipped_box' as const, severity: 'warning' as const, file: 'b.txt', line: 1, message: 'c', fix: 'clip' }, { kind: 'duplicate_image' as const, severity: 'warning' as const, file: 'a.png', line: null, message: 'd', fix: 'rm' }].filter((i) => (!q.kind || i.kind === q.kind) && (!q.severity || i.severity === q.severity)); return { total: m.length, issues: m, counts: c }; } };
    const w = await loadIssues(modern, 'ds', 'warning');
    expect([queries, w.total, w.list.map((i) => i.fix), w.byKind]).toEqual([[{ severity: 'warning', offset: 0, limit: 1000 }], 2, ['rm', 'clip'], { clipped_box: 1, duplicate_image: 1 }]);
    expect([issueCaption('error', 3), issueCaption('warning', 1), issueCaption('warning', 2, 'clipped_box'), issueCaption('info', 1200), issueCaption('error', 0)]).toEqual([
      '3 errors: these files are left out of training until fixed.', '1 warning: training still uses these files.',
      '2 clipped box warnings: training still uses these files.', '1,200 notes: nothing to fix.', null,
    ]);
    for (const [issue, want] of [
      [{ kind: 'duplicate_image', message: 'perceptual split leakage (train, val, dHash max distance 4): near-duplicate' }, 'Perceptual leakage'],
      [{ kind: 'duplicate_image', message: 'split leakage (train, val): same bytes' }, 'Split leakage'],
      [{ kind: 'duplicate_image', message: 'perceptual near-duplicate of images/train/01.jpg' }, 'Near-duplicate'],
      [{ kind: 'duplicate_image', message: 'same bytes as images/train/split leakage/perceptual_dhash.jpg' }, null],
      [{ kind: 'clipped_box', message: 'split leakage (train, val): comment' }, null],
    ] as const) expect(issueAuditTag(issue as Pick<DatasetIssue, 'kind' | 'message'>)).toBe(want);
    expect([kindLabel('duplicate_image'), kindLabel('near_duplicate_image'), kindLabel('toString')]).toEqual(['Duplicate image', 'Near duplicate image', 'ToString']);

    const collapsed = rankedClassChips(['a', 'b', 'c', 'd', 'e'], [10, 50, 0, 50, 2], undefined, false, 3);
    const pinned = rankedClassChips(['a', 'b', 'c', 'd', 'e'], [10, 50, 0, 50, 2], 2, false, 3);
    const expanded = rankedClassChips(['a', 'b', 'c', 'd', 'e'], [10, 50, 0, 50, 2], 2, true, 3);
    expect([collapsed.visible.map((x) => x.cls), collapsed.hiddenCount, pinned.visible.map((x) => x.cls), expanded.visible.map((x) => x.cls)]).toEqual([[1, 3, 0], 2, [1, 3, 0, 2], [1, 3, 0, 4, 2]]);

    expect(runsImpact([])).toBeNull();
    expect(runsImpact([{ name: 'a', status: 'completed' }])?.active).toBeNull();
    expect(runsImpact([{ name: 'a', status: 'completed' }, { name: 'cells-s', status: 'running' }])?.active).toBe('cells-s is training or queued on it now: it carries on.');
    expect(runsImpact([{ name: 'a', status: 'queued' }, { name: 'b', status: 'running' }])?.active).toBe('2 runs are training or queued on it now: they carry on.');
    for (const [p, dir, want] of [['D:/folo/datasets/shapes-synth', 'D:/folo', true], ['d:\\FOLO\\datasets\\shapes-synth\\', 'D:/folo/', true], ['/home/me/.folo/datasets/x', '/home/me/.folo', true], ['D:/folo/datasets', 'D:/folo', false], ['D:/folo-other/datasets/x', 'D:/folo', false], ['D:/folo/datasets/x', undefined, false]] as const) {
      expect(writtenByServer(p, dir)).toBe(want);
    }

    expect(datasetProblem(new ApiError(404, 'path_not_found', 'gone'))).toBe('missing');
    expect(datasetProblem(new ApiError(400, 'invalid_dataset', 'bad'))).toBe('unreadable');
    expect([datasetProblem(new ApiError(404, 'dataset_not_found', 'no')), datasetProblem(new TypeError('net'))]).toEqual([undefined, undefined]);
    expect([isUnlabeled(new ApiError(400, 'unknown_format', "'D:/x' has 2 images but no labels")), isUnlabeled(new ApiError(400, 'unknown_format', 'no yaml'))]).toEqual([true, false]);
  });

  it('round-trips Datasets URL state, names/paths, landed matching, and lazy leave listeners', async () => {
    const s = { format: 'yolo', sort: 'images', q: 'fasteners v2' } as const;
    expect(writeState(s)).toBe('format=yolo&sort=images&q=fasteners+v2');
    expect(readState(new URLSearchParams(writeState(s)))).toEqual(s);
    const inList = { ...s, view: 'list' as const };
    expect(readState(new URLSearchParams(writeState(inList)))).toEqual(inList);
    expect(writeState({ ...DEFAULT_STATE, view: 'grid' }, new URLSearchParams('view=list&add=folder'))).toBe('add=folder');
    expect(readState(new URLSearchParams('view=bad'))).toEqual(DEFAULT_STATE);
    expect([writeState(DEFAULT_STATE), readState(new URLSearchParams('format=voc&sort=size')), readState(new URLSearchParams('q=fast%0A%0Deners')).q]).toEqual(['', DEFAULT_STATE, 'fasteners']);
    const existing = new URLSearchParams('add=folder&format=coco&q=old');
    expect([writeState({ format: 'yolo', sort: 'boxes', q: 'new' }, existing), writeState(DEFAULT_STATE, existing)]).toEqual(['add=folder&format=yolo&sort=boxes&q=new', 'add=folder']);
    expect([emptyFilterSummary({ format: 'yolo', q: 'z' }), emptyFilterSummary({ format: 'coco', q: ' ' }), emptyFilterSummary({ format: 'all', q: 'z' }), emptyFilterSummary({ format: 'all', q: '' })]).toEqual([
      'No YOLO datasets match "z".', 'No COCO datasets found.', 'No datasets match "z".', 'Try another format or search term.',
    ]);
    leftForDataset(3, 'format=yolo&q=fast');
    expect([returnQuery(4, new URLSearchParams()), returnQuery(4, new URLSearchParams())]).toEqual(['format=yolo&q=fast', null]);
    leftForDataset(3, 'format=yolo');
    expect(returnQuery(4, new URLSearchParams('q=other'))).toBeNull();

    for (const [raw, want] of [['my dataset!', 'my-dataset'], ['  _photos (2024)/  ', 'photos-2024'], ['!!!', null], ['', null]] as const) expect(suggestName(raw)).toBe(want);
    for (const raw of ['a'.repeat(80) + '!', 'x y z', '-a-', 'ok.name_1']) expect(NAME_RE.test(suggestName(raw)!)).toBe(true);
    for (const [p, want] of [['D:\\folo-data\\finetune\\bccd\\annotations\\instances_test.json', 'bccd'], ['D:/data/coco/instances_val.json', 'instances_val'], ['/home/me/fasteners/data.yaml', 'fasteners'], ['D:/data/my set - v2/', 'my-set-v2'], ['', '']] as const) expect(nameFromPath(p)).toBe(want);
    const taken = new Set(['shapes-synth', 'shapes-synth-2', 'bccd']);
    expect([uniqueName('shapes-synth', taken), uniqueName('BCCD', taken), uniqueName('a'.repeat(64), new Set(['a'.repeat(64)]))]).toEqual(['shapes-synth-3', 'BCCD-2', `${'a'.repeat(62)}-2`]);
    for (const [raw, want] of [['"D:\\data\\pills"', 'D:\\data\\pills'], ["  'D:/data/my set'  ", 'D:/data/my set'], ['"D:/data/x', '"D:/data/x'], ["D:/it's", "D:/it's"]] as const) expect(cleanPath(raw)).toBe(want);
    for (const p of ['D:\\data', 'd:/data', '\\\\nas\\sets', '/home/me/data']) expect(isFullPath(p)).toBe(true);
    for (const p of ['bccd', './x', 'D:', 'D:data', '~/data']) expect(isFullPath(p)).toBe(false);

    const reading = (path: string): Generation => ({ server: 'http://127.0.0.1:7878', name: 'coco', since: 0, ids: [], path, what: 'Reading coco' });
    for (const [asked, got, ok] of [['D:\\data\\coco\\', 'D:/data/coco', true], ['d:/Data/./sets/../coco', 'D:/data/coco', true], ['\\\\?\\UNC\\nas\\share\\coco', '//nas/share/coco', true], ['/data/COCO', '/data/coco', false], ['D:/data/coco', 'D:/data/coco-2', false]] as const) {
      expect(landed(reading(asked), [{ id: 'ds_1', name: 'other', path: got }])).toBe(ok);
    }

    const add = vi.spyOn(window, 'addEventListener');
    const changes = await import('../datasets/changes');
    const leaveEvents = () => add.mock.calls.map((c) => c[0]).filter((t) => ['beforeunload', 'pagehide', 'pageshow'].includes(t));
    expect(leaveEvents()).toEqual([]);
    const g = { server: 'http://127.0.0.1:7878', name: 'shapes', since: 0, ids: [] };
    changes.generationStarted(g); changes.generationStarted(g);
    expect([leaveEvents(), changes.pageLeaving()]).toEqual([['beforeunload', 'pagehide', 'pageshow'], false]);
    window.dispatchEvent(new Event('pagehide')); expect(changes.pageLeaving()).toBe(true);
    window.dispatchEvent(new Event('pageshow')); expect(changes.pageLeaving()).toBe(false);
  });
});
