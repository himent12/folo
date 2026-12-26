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
import {
  buildBenchErrorExportCsvRows, buildBenchErrorExportJson, collectBenchErrorRows, ERROR_EXPORT_CSV_HEADERS,
  exportBenchErrorsCsv, exportBenchErrorsJson, filterAndSortImages,
} from './entry/errorExport';
import ImagesSection, { GALLERY_PAGE, MatchView } from './entry/ImagesSection';
import { AccuracySection, CalibrationSection, RobustnessSection, RunningPanel, SelfLabelSection } from './entry/Sections';
import {
  button, captureDownloads, click, clickBtn, dlg, makeAccuracyFixture, makeBenchFixture, makeBox as b,
  makeEntryFixture, makeEntryImage, makeResultFixture, mountNewLoop, pickOption, pressKey, q, qa, radio, settle,
  speakChart, stubClientSize, submitBtn, submitForm, text, typeInput, useBenchDom, waitUntil, withWidth,
} from './testHelpers';
import { FROZEN, loopPlanText } from './words';

const env = useBenchDom();
const page = (comp: Parameters<typeof env.page>[0], path: string) => env.page(comp, path, 16);

async function failGen0Loop(end: 'entry' | 'loop', expectedStatus: 'failed' | 'stopped') {
  const l = await hub.api.benchLoop('bn_3c90', 'bl_g0a1');
  if (end === 'entry') await hub.api.stopBenchEntry('bn_3c90', l.generations[0]!.entry_id!);
  else await hub.api.stopBenchLoop('bn_3c90', 'bl_g0a1');
  vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 60_000);
  expect((await hub.api.benchLoop('bn_3c90', 'bl_g0a1')).status).toBe(expectedStatus);
}

describe("an entry's page", () => {
  it('reads a complete entry: rows that add up, every section, heatmap preview, and keyboard charts', async () => {
    await withWidth(async () => {
      await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f101');
      const links = qa<HTMLAnchorElement>('nav.jump a').map((a) => a.getAttribute('href')!);
      expect(links).toHaveLength(7); for (const id of links) expect(q(id)).not.toBeNull();

      const pts = qa('#score .r[data-axis] .c-pts').map((x) => Number(x.textContent!.replace('+', '')));
      const total = Number(q('#score .r.sum .c-pts').textContent);
      expect([pts.length, q('#score .big')?.textContent]).toEqual([5, String(total)]);
      expect(pts.reduce((a, b) => a + b, 0)).toBeCloseTo(total, 6);

      const rows = qa('#robustness .heat tbody tr'), means = rows.map((r) => Number(q('.mean', r).textContent!.replace('%', '')));
      expect([rows.length, means]).toEqual([12, [...means].sort((a, b) => a - b)]);

      const lead = q('#robustness .lead').textContent!;
      expect([/stronger a cell’s shade, the more it lost/.test(lead), /darker|lighter/i.test(lead)]).toEqual([true, false]);

      const jump = q('#robustness .preview-jump');
      click(q<HTMLButtonElement>('#robustness button.cell[aria-label^="Distance, severity 3:"]'));
      expect(q('[role="status"]', jump)?.textContent).toMatch(/Preview: Distance · severity 3/);

      const previewAnchor = q<HTMLDivElement>('#robustness .preview-anchor'), scrollSpy = vi.fn();
      previewAnchor.scrollIntoView = scrollSpy;
      clickBtn('View preview', jump);
      expect(scrollSpy).toHaveBeenCalledWith({ block: 'start' }); expect(previewAnchor.contains(document.activeElement)).toBe(true);

      click(qa<HTMLButtonElement>('[role="radio"]', previewAnchor).find((r) => r.textContent?.trim() === '2')!);
      expect(q('[role="status"]', jump)?.textContent).toMatch(/Preview: Distance · severity 2/);

      for (const s of speakChart('#self-labeling')) expect(s).toMatch(/^From [01]\.\d+ up: [\d,]+ labels?, \d+% right/);
      for (const s of speakChart('#calibration')) expect(s).toMatch(/\d/);
    });
  });

  it('pages entry images and opens the large viewer', async () => {
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f101');
    await settle(16);
    const tiles = () => qa<HTMLButtonElement>('#images .tile:not(.sk)');
    expect(tiles()).toHaveLength(GALLERY_PAGE);
    clickBtn(/^Show \d+ more/); await settle(16); expect(tiles()).toHaveLength(2 * GALLERY_PAGE);
    click(tiles()[0]!); await settle(12);
    expect([q('.v-pos', dlg())?.textContent, qa('.v-list li', dlg()).length > 0]).toEqual(['1 of 360', true]);
    clickBtn(/^Next/, dlg()); await settle(12); expect(q('.v-pos', dlg())?.textContent).toBe('2 of 360');
  });

  it('shows unscored agent, scored agent (#739), running, and failed entry states', async () => {
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f104');
    expect([Boolean(q('#score')), q('#calibration svg'), q('#robustness .heat'), /did not report confidences/.test(q('#calibration .n-why')?.textContent ?? ''), /^weight \d+%\d+% in the plan$/.test(q('#score .r[data-axis="accuracy"] .c-w').textContent!)]).toEqual([true, null, null, true, true]);

    const realEntries = hub.api.benchEntries.bind(hub.api), realResult = hub.api.benchResult.bind(hub.api);
    const modelResult = await realResult('bn_3c90', 'be_f101');
    const scoredAxes = modelResult.entry.score!.axes.map((a) => (a.axis === 'robustness' ? { ...a, value: null } : a));
    vi.spyOn(hub.api, 'benchEntries').mockImplementation(async (id, s) => (await realEntries(id, s)).map((e) => (e.id === 'be_f104' ? { ...e, scored: true, score: { ...e.score!, axes: scoredAxes } } : e)));
    vi.spyOn(hub.api, 'benchResult').mockImplementation(async (id, eid, s) => {
      const r = await realResult(id, eid, s);
      return eid !== 'be_f104' ? r : { ...r, entry: { ...r.entry, scored: true, score: { ...r.entry.score!, axes: scoredAxes } }, calibration: modelResult.calibration, self_labeling: modelResult.self_labeling };
    });
    await withWidth(async () => {
      await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f104');
      expect([/^ECE /.test(q('#score .r[data-axis="calibration"] .c-raw')?.textContent ?? ''), Boolean(q('#calibration svg')), Boolean(q('#calibration .tone')?.textContent), Boolean(q('#self-labeling svg')), q('#self-labeling .one')]).toEqual([true, true, true, true, null]);
    });

    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f108');
    expect([qa('.passes .pill.done').length > 0, qa('.passes .pill.now').length, q('nav.jump')]).toEqual([true, 1, null]);
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f107');
    expect(text()).toContain((await hub.api.benchEntry('bn_3c90', 'be_f107')).error!);
  });
});

describe('New loop', () => {
  const qd = <T extends Element = HTMLElement>(sel: string) => q<T>(`dialog[open] ${sel}`);
  const send = async () => (submitForm(), await settle(24));
  const fieldError = (input: HTMLElement) => document.getElementById(`${input.id}-error`)?.textContent ?? null;

  it('filters teachers, validates fields, and maps refused config errors to fields', async () => {
    await mountNewLoop(env);
    const sel = qd<HTMLSelectElement>('select[id$="-teacher"]');
    expect(['m_fast_n', 'm_mini_n', 'm_coco_s'].map((id) => q<HTMLOptionElement>(`option[value="${id}"]`, sel).disabled)).toEqual([false, true, true]);
    expect(qd('.s-text').textContent).toBe(loopPlanText({ generations: 1, epochs: 30, poolImages: 1920, teacherEntry: true }));

    const { onstarted } = await mountNewLoop(env, { teacher: 'm_fast_n' });
    expect(qd('.fc').getAttribute('data-forecast')).toBe('ok');
    const [ep, sz] = [qd<HTMLInputElement>('input[id$="-ep"]'), qd<HTMLInputElement>('input[id$="-sz"]')];
    typeInput(ep, '0'); typeInput(sz, '650'); await send();
    expect([Boolean(fieldError(ep)), Boolean(fieldError(sz)), onstarted.mock.calls.length]).toEqual([true, true, 0]);

    const start = vi.spyOn(hub.api, 'startBenchLoop').mockRejectedValueOnce(new ApiError(400, 'invalid_config', 'imgsz must be at least 64 for training, got 32'));
    typeInput(ep, '20'); typeInput(sz, '32'); await send();
    expect([start.mock.calls.length, /imgsz must be at least 64/.test(fieldError(sz) ?? ''), q('dialog[open] .error-state')]).toEqual([1, true, null]);
    typeInput(sz, '640'); await send();
    expect(onstarted).toHaveBeenCalledWith(expect.objectContaining({ status: 'running', config: expect.objectContaining({ teacher: 'm_fast_n', student: expect.objectContaining({ epochs: 20 }) }) }));
  });

  it('tracks architecture defaults across teacher switches', async () => {
    await mountNewLoop(env, { benchId: 'bn_5e12' });
    const teacher = qd<HTMLSelectElement>('select[id$="-teacher"]'), arch = () => qd<HTMLSelectElement>('select[id$="-arch"]').value;
    pickOption(teacher, 'm_shapes_s'); await settle(); expect(arch()).toBe('folo-s');
    pickOption(teacher, 'm_shapes_e5'); await settle(); expect(arch()).toBe('folo-n');
    pickOption(qd<HTMLSelectElement>('select[id$="-arch"]'), 'folo-m'); await settle();
    pickOption(teacher, 'm_shapes_s'); await settle(); expect(arch()).toBe('folo-m');
  });

  it('resets architecture defaults when reopened', async () => {
    await page(BenchmarkPage, '/benchmarks/bn_3c90?tab=loops');
    const arch = () => qd<HTMLSelectElement>('select[id$="-arch"]').value;
    const openLoop = async () => (clickBtn('New loop'), await settle()), closeLoop = async () => (clickBtn('Cancel', dlg()), await settle());
    for (let k = 0; k < 2; k++) { await openLoop(); expect([arch(), qd<HTMLInputElement>('input[id$="-sz"]').value, submitBtn().disabled], `opening ${k + 1}`).toEqual(['folo-n', '640', false]); await closeLoop(); }
    await openLoop(); pickOption(qd<HTMLSelectElement>('select[id$="-arch"]'), 'folo-m'); await settle(); expect(arch()).toBe('folo-m');
    await closeLoop(); await openLoop(); expect(arch()).toBe('folo-n');
  });

  it('preserves forecast on bench events', async () => {
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f103'); await settle(24);
    clickBtn(/^Test it: start a loop/); await settle(); expect(qd('.fc').getAttribute('data-forecast')).toBe('ok');
    const results = vi.spyOn(hub.api, 'benchResult'); let during: string | null | undefined;
    const off = hub.api.benchEvents('bn_3c90', { bench: () => (flush(), (during = q('dialog[open] .fc')?.getAttribute('data-forecast'))) });
    await hub.api.updateBench('bn_3c90', { name: 'Fasteners, renamed' }); off(); expect(during).toBe('ok');
    await settle(24); expect([results.mock.calls.length, qd('.fc').getAttribute('data-forecast')]).toEqual([0, 'ok']);
  });

  it('requires explicit confidence when threshold or best-F1 is absent', async () => {
    await mountNewLoop(env, { teacher: 'm_shapes_e5', benchId: 'bn_5e12' });
    const fc = () => qd('.fc'), confInput = qd<HTMLInputElement>('input[id$="-conf"]');
    expect([fc().getAttribute('data-forecast'), fc().getAttribute('role'), qd<HTMLInputElement>('input[type=checkbox]').disabled, confInput.value, submitBtn().disabled]).toEqual(['none', 'alert', true, '', true]);
    typeInput(confInput, '0.9'); await settle(24); expect([fc().getAttribute('data-forecast'), submitBtn().disabled]).toEqual(['stops', false]);

    const right = () => Number(/(\d+)% of its labels are right/.exec(fc().textContent!)![1]);
    typeInput(confInput, '0.30'); await settle(24); expect(fc().getAttribute('data-forecast')).toBe('ok');
    const before = right(); typeInput(confInput, '0.05'); await settle(24);
    expect([/From 0\.050, /.test(fc().textContent ?? ''), right() < before]).toEqual([true, true]);

    const real = hub.api.benchResult.bind(hub.api);
    vi.spyOn(hub.api, 'benchResult').mockImplementation(async (id, entryId) => {
      const r = await real(id, entryId);
      return { ...r, accuracy: { ...r.accuracy, precision: 0, recall: 0, f1: 0, best_conf: 1 }, self_labeling: { ...r.self_labeling, readiness: 'not_ready' } };
    });
    await mountNewLoop(env, { teacher: 'm_fast_n' }); clickBtn('Keep labels from a lower confidence', qd('.fc')); await settle(24);
    const field = qd<HTMLInputElement>('input[id$="-conf"]');
    expect([field.value, /This teacher has no measured best confidence: set one yourself\./.test(qd('.conf').textContent ?? '')]).toEqual(['', true]);
    typeInput(field, '0.4'); await settle(24); expect(qd('.fc').textContent).toMatch(/From 0\.40, /);
  });
});

describe('loops page, loops tab, and failure gallery', () => {
  it('renders improved, gen0, starved/failed, and legacy redirect loop states', async () => {
    await page(BenchLoop, '/benchmarks/bn_5e12/loops/bl_07d1');
    expect([q('.v-word')?.textContent, qa('table.gens tbody tr').length, qa('table.gens tbody .ln').length]).toEqual(['Improved', 4, 3]);

    hub.api = new MockApi('bench-loop-gen0', 0); await page(BenchLoop, '/benchmarks/bn_3c90/loops/bl_g0a1');
    expect([qa('.steps li .s-state').map((x) => x.textContent), qa('table.gens tbody tr.future').length]).toEqual([['now'], 2]);

    hub.api = new MockApi('normal', 0); await page(BenchLoop, '/benchmarks/bn_5e12/loops/bl_9e40');
    expect([text().includes((await hub.api.benchLoop('bn_5e12', 'bl_9e40')).error!), Boolean(q('[role=alert]')), q('.steps'), qa('table.gens tbody .no-value .sr-only').map((x) => x.textContent)]).toEqual([true, true, null, ['not benchmarked', 'not benchmarked', 'not run', 'not run']]);

    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    await page(BenchmarkPage, '/benchmarks/bn_5e12?tab=loops&loop=bl_07d1');
    expect(go).toHaveBeenCalledWith('/benchmarks/bn_5e12/loops/bl_07d1', { replace: true });
  });

  it('handles running loop dataset refetch and live link discovery', async () => {
    const datasets = vi.spyOn(hub.api, 'datasets');
    await page(BenchLoop, '/benchmarks/bn_3c90/loops/bl_f3a0');
    expect([qa('table.gens tbody .no-value .sr-only').map((x) => x.textContent).includes('not yet'), qa('.steps li .s-state').map((x) => x.textContent), Boolean(button(/^Stop loop/)), datasets.mock.calls.length]).toEqual([true, ['done', 'now', 'next'], true, 2]);
    await settle(16); expect([datasets.mock.calls.length, /dataset deleted/.test(text())]).toEqual([2, true]);

    env.resetSubcase();
    const real = hub.api.datasets.bind(hub.api), made = (await hub.api.benchLoop('bn_3c90', 'bl_f3a0')).generations[1]!.labels!.dataset_id;
    let calls = 0;
    vi.spyOn(hub.api, 'datasets').mockImplementation(async (s) => { const list = await real(s); return ++calls === 1 ? list : [...list, { ...list[0]!, id: made, name: 'fasteners-n-best loop gen 1' }]; });
    await page(BenchLoop, '/benchmarks/bn_3c90/loops/bl_f3a0');
    expect([/dataset deleted/.test(text()), Boolean(q(`a[href$="/datasets/${made}"]`))]).toEqual([false, true]);
  });

  it('handles gen0 chart hint and loops tab failure/missing labels', async () => {
    for (const [end, status] of [['entry', 'failed'], ['loop', 'stopped']] as const) {
      env.resetSubcase({ scenario: 'bench-loop-gen0' }); await page(BenchLoop, '/benchmarks/bn_3c90/loops/bl_g0a1');
      expect(q('.hint')?.textContent).toMatch(/^No generation graded yet: the first point is the teacher’s/);
      await failGen0Loop(end, status); await settle(24); expect(q('.hint')?.textContent).toBe('No generation was graded.');
    }

    env.resetSubcase(); await page(BenchmarkPage, '/benchmarks/bn_5e12?tab=loops');
    const loop = (await hub.api.benchLoops('bn_5e12')).find((l) => l.name === 'shapes-n-early loop')!, failed = await hub.api.benchLoop('bn_5e12', 'bl_9e40');
    expect([loop.generations.filter((g) => g.score !== null).length, /→/.test(qa('ul.rows li').find((r) => /shapes-n-early loop/.test(r.textContent ?? ''))!.querySelector('.m-meta')?.textContent ?? ''), qa('table.loops tbody tr').find((r) => r.textContent?.includes(failed.name))!.querySelector('.cause')?.textContent?.includes(failed.error!.slice(0, 40))]).toEqual([1, false, true]);

    env.resetSubcase({ scenario: 'bench-loop-gen0' });
    const missing = async () => {
      await page(BenchmarkPage, '/benchmarks/bn_3c90?tab=loops');
      const l = await hub.api.benchLoop('bn_3c90', 'bl_g0a1');
      return qa('.no-value .sr-only', qa('table.loops tbody tr').find((r) => r.textContent?.includes(l.name))!).map((x) => x.textContent);
    };
    expect(await missing()).toEqual(['no score yet', 'no verdict yet']);
    await failGen0Loop('entry', 'failed'); expect(await missing()).toEqual(['no score', 'no verdict']);
  });

  it('keeps failure gallery pages and open modal intact when bench events arrive', async () => {
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f101'); await settle(16);
    const tiles = () => qa<HTMLButtonElement>('#images .tile:not(.sk)');
    clickBtn(/^Show 24 more/); await settle(16); expect(tiles()).toHaveLength(2 * GALLERY_PAGE);
    click(tiles()[30]!); await settle(12); expect(q('.v-pos', dlg())?.textContent).toBe('31 of 360');
    const pages = vi.spyOn(hub.api, 'benchEntryImages');
    await hub.api.updateBench('bn_3c90', { name: 'Fasteners, renamed' }); await settle(16);
    expect([pages.mock.calls.length, tiles().length, q('.v-pos', dlg())?.textContent, qa('.v-list li', dlg()).length > 0]).toEqual([0, 2 * GALLERY_PAGE, '31 of 360', true]);
  });
});

describe('entry section panels, zero-F1 gallery captions, and leaderboard ranking', () => {
  it('describes queued entries without guessing a device or placing agents in the model queue', () => {
    const common = { bench: makeBenchFixture(), catalog: undefined, lost: false, ahead: [makeEntryFixture({ name: 'Orchard' })] };
    const entry = makeEntryFixture({ status: 'queued' });
    env.open(RunningPanel, { ...common, entry });
    expect(q('.run-lead').textContent).toMatch(/one at a time.*Orchard/);
    expect(text()).not.toMatch(/GPU/i);
    env.open(RunningPanel, { ...common, entry: { ...entry, contestant: { kind: 'agent', agent: 'codex', model: null, effort: 'low' } } });
    expect(q('.run-lead').textContent).toBe('Waiting to start.');

    const label = (e: BenchEntryT) => `${e.name} · ${e.id}`;
    env.open(RunningPanel, {
      ...common, entry, entryLabel: label,
      ahead: [makeEntryFixture({ id: 'be_q1', name: 'Orchard' }), makeEntryFixture({ id: 'be_q2', name: 'Orchard' })],
    });
    expect(q('.run-lead').textContent).toContain('Orchard · be_q1, Orchard · be_q2 are ahead in the queue.');

    const progress = { done: 5, total: 10, condition: null, severity: null };
    env.open(RunningPanel, { ...common, ahead: [], entry: makeEntryFixture({ id: 'be_r1', name: 'Orchard', status: 'running', progress }), entryLabel: label });
    expect(q('[role="progressbar"]').getAttribute('aria-label')).toBe('Orchard · be_r1 progress');

    env.open(RunningPanel, {
      ...common, ahead: [], entryLabel: label,
      entry: makeEntryFixture({ id: 'be_x1', name: 'Orchard', status: 'running', contestant: { kind: 'external' }, progress }),
    });
    expect(q('[role="progressbar"]').getAttribute('aria-label')).toBe('Orchard · be_x1: records received');
  });

  type Page = Awaited<ReturnType<typeof hub.api.benchEntryImages>>;
  const EVERY = /^Its detections at every confidence \(there is no best-F1 confidence\), on the unchanged images\./;
  const noDets = (list: Page['images']) => list.map((im) => ({ ...im, detections: [], wrong: 0, missed: im.image.boxes.length }));
  const NO_F1 = 'F1 is 0 at every confidence, so there is no best-F1 confidence.';

  async function loadZeroF1(accuracy: Partial<BenchResultT['accuracy']>, gallery: (real: Page) => Page) {
    const [result, images] = [hub.api.benchResult.bind(hub.api), hub.api.benchEntryImages.bind(hub.api)];
    vi.spyOn(hub.api, 'benchResult').mockImplementation(async (id, eid) => { const r = await result(id, eid); return { ...r, accuracy: { ...r.accuracy, precision: 0, recall: 0, f1: 0, best_conf: 1, ...accuracy } }; });
    vi.spyOn(hub.api, 'benchEntryImages').mockImplementation(async (id, eid, query) => gallery(await images(id, eid, query)));
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f101'); await settle(40);
    return { accuracy: q('#accuracy p.cap').textContent ?? '', images: q('#images .what').textContent ?? '', tiles: qa('#images .tile:not(.sk)').map((t) => q('.image-description', t).textContent) };
  }

  it('renders calibration outlier tone, partial-entry missing size, and unscored self-labeling labels', () => {
    const bin = (lo: number, count: number, gap = 0) => ({ lo, hi: lo + 0.1, count, confidence: lo + 0.05, precision: lo + 0.05 - gap });
    const bins = [{ lo: 0, hi: 0.1, count: 0, confidence: null, precision: null }, bin(0.1, 0), bin(0.2, 15), bin(0.3, 15), bin(0.4, 15), bin(0.5, 22, 0.11), bin(0.6, 15), bin(0.7, 18), bin(0.8, 0), bin(0.9, 0)];
    env.open(CalibrationSection, { result: { calibration: { ece: 0.0242, detections: 100, bins } } as unknown as BenchResultT, entry: {} as BenchEntryT, bench: {} as Bench });
    expect([q('#calibration .tone')?.textContent, q('#calibration .sentence')?.textContent]).toEqual(['Well calibrated', 'Close to the diagonal on average (ECE 0.02). Some of its scores are off by more: read the bins.']);

    const accuracy = { map50_95: 0.4, ci95: [0.35, 0.45], map50: 0.6, map75: 0.4, precision: 0.8, recall: 0.5, f1: 0.6, best_conf: 1, map_small: null, map_medium: 0.4, map_large: 0.45, per_class: [] };
    env.open(AccuracySection, { result: { accuracy } as unknown as BenchResultT, entry: { images: 48, scored: false, missing_classes: [] } as unknown as BenchEntryT, bench: { classes: [], images: 360 } as unknown as Bench });
    const small = qa('#accuracy .sizes li').find((li) => /Small/.test(li.textContent ?? ''))!.textContent!;
    expect([/in this benchmark/.test(small), /None in the 48 images it ran/.test(small)]).toEqual([false, true]);

    const self_labeling = { target_precision: 0.9, threshold: null, precision: 0.95, recall: 0.62, mean_iou: 0.8, labels_per_image: 0.83, labels: 40, readiness: 'ready', curve: [{ confidence: 0, precision: 0.95, recall: 0.62, labels: 40 }] };
    env.open(SelfLabelSection, { result: { self_labeling } as unknown as BenchResultT, entry: { scored: false, images: 48 } as unknown as BenchEntryT, loop: null });
    const kv = Object.fromEntries(qa('#self-labeling .kv > div').map((d) => [q('dt', d).textContent, q('dd', d).textContent]));
    expect([kv['Axis (objects at 90%)'], Object.keys(kv).some((k) => /none kept/.test(k))]).toEqual(['62%', false]);
  });

  it.each<[string, Partial<BenchResultT['accuracy']>, (real: Page) => Page, (said: Awaited<ReturnType<typeof loadZeroF1>>) => void]>([
    ['100 wrong above 1 right shows every detection without claiming none is right', {}, (real) => {
      const im = real.images.find((x) => x.image.boxes.length)!, truth = im.image.boxes[0]!;
      return { total: 1, conf: 0, images: [{ image: { ...im.image, boxes: [truth] }, detections: [...Array.from({ length: 100 }, () => ({ class: truth.class, score: 0.9, x1: 0, y1: 0, x2: 1, y2: 1 })), { ...truth, score: 0.3 }], missed: 0, wrong: 100 }] };
    }, (s) => expect([s.accuracy, s.tiles, EVERY.test(s.images), /none is right|no detection is right|right detection/i.test(s.accuracy + s.images)]).toEqual([NO_F1, [expect.stringMatching(/: 1 of 1 found, 0 missed, 100 wrong\. Open$/)], true, false])],
    ['older FOLO entry shows detections from 1.00 up', {}, (real) => ({ total: real.total, images: noDets(real.images) }),
      (s) => expect([/^Its detections from confidence 1\.00 up, on the unchanged images: an older FOLO graded it, and running the benchmark again shows every detection\./.test(s.images), /every confidence|best F1/.test(s.images)]).toEqual([true, false])],
    ['no detections made across whole gallery', {}, (real) => ({ total: 2, conf: 0, images: noDets(real.images.slice(0, 2)) }), (s) => expect(s.images).toMatch(/^It made no detections on the unchanged images\./)],
    ['cutoff caption while first page has none and more pages remain', {}, (real) => {
      const none = noDets([real.images[0]!])[0]!;
      return { total: 27, conf: 0, images: Array.from({ length: 24 }, (_, i) => ({ ...none, image: { ...none.image, id: `i${i}`, file: `${i}.jpg` } })) };
    }, (s) => expect([s.tiles.length, EVERY.test(s.images), /no detections|every detection it made/i.test(s.images)]).toEqual([24, true, false])],
    ['no class evaluated reports no best-F1 and never 0.00', { best_conf: 0, map_small: null, per_class: [] },
      (real) => ({ total: 1, conf: 0, images: [{ image: { ...real.images[0]!.image, boxes: [] }, detections: [{ class: 0, score: 0.3, x1: 0, y1: 0, x2: 5, y2: 5 }], missed: 0, wrong: 1 }] }),
      (s) => expect([s.accuracy, EVERY.test(s.images), /0\.00/.test(s.accuracy + s.images)]).toEqual([NO_F1, true, false])],
  ])('zero-F1: %s', async (_name, acc, gallery, check) => check(await loadZeroF1(acc, gallery)));

  it('keeps normal entry images at best F1, shows open external records, unfreezes stopped plan, and ranks leaderboard', async () => {
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f101'); await settle(40);
    const r = await hub.api.benchResult('bn_3c90', 'be_f101');
    expect(q('#images .what').textContent!.startsWith(`Its detections from confidence ${conf(r.accuracy.best_conf)} up (its best F1), on the unchanged images.`)).toBe(true);

    const images = (await hub.api.benchImages('bn_3c90', { limit: 1000 })).images;
    const openExt = await hub.api.startBenchEntry('bn_3c90', { name: 'yolo-big', contestant: { kind: 'external', open: true, predictions: images.slice(0, 120).map((i) => ({ image: i.id, boxes: [] })) } });
    await page(BenchEntry, `/benchmarks/bn_3c90/entries/${openExt.id}`);
    expect([/120 of 13,320 records/.test(text()), q('.passes')]).toEqual([true, null]);

    const stoppedExt = await hub.api.startBenchEntry('bn_9f03', { name: 'gone', contestant: { kind: 'external', open: true } });
    await page(BenchmarkPage, '/benchmarks/bn_9f03?tab=conditions'); expect(text()).toContain(FROZEN);
    await hub.api.stopBenchEntry('bn_9f03', stoppedExt.id);
    await page(BenchmarkPage, '/benchmarks/bn_9f03?tab=conditions');
    expect([text().includes(FROZEN), button(/^Design with an agent/)?.disabled]).toEqual([false, false]);

    await page(BenchmarkPage, '/benchmarks/bn_3c90');
    const rows = qa('table.board tbody tr[data-id]'), ids = rows.map((row) => row.dataset.id), rank = (row: HTMLElement) => q('td.rank', row)?.textContent?.trim() ?? '';
    expect(rank(rows.find((row) => row.dataset.id === 'be_f100')!)).not.toMatch(/^\d+$/);
    const finishedCurrent = rows.filter((row) => /^\d+$/.test(rank(row)));
    expect(finishedCurrent.length).toBeGreaterThan(1);
    for (const row of finishedCurrent) expect(ids.indexOf(row.dataset.id)).toBeLessThan(ids.indexOf('be_f100'));
    const mini = rows.find((row) => /fasteners-mini-n/.test(row.textContent ?? ''))!;
    expect([rows[0]!.dataset.id, Boolean(q('path.off', mini)), q('line.whisker', mini), Boolean(q('line.whisker', rows[0]!)), q('table.board tbody tr[data-id="be_f107"] td.cost .no-value .sr-only')?.textContent, q('table.board tbody tr[data-id="be_f108"] td.cost .no-value .sr-only')?.textContent]).toEqual(['be_f101', true, null, true, 'unavailable', 'not yet']);

    await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_f100');
    const chips = qa('.chips .chip');
    expect([chips.map((x) => q('.st', x)?.textContent ?? ''), chips.map((x) => q('.nm', x)?.textContent), qa('.cmp tbody .dd').map((x) => x.textContent).includes('±0')]).toEqual([['', 'Earlier version'], ['fasteners-s-v1', 'fasteners-s-v1'], false]);
  });
});

describe('bench/entry explorer, errorExport, MatchView & RobustnessSection', () => {
  const PIXEL = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
  const px = (v: string) => parseFloat(v), CLASSES = ['bolt', '=nut', 'washer'];
  const IMAGES = [
    makeEntryImage('im_1', [b(0, 0, 0, 20, 20), b(1, 50, 50, 70, 70), b(2, 100, 100, 120, 120)], [b(0, 0, 0, 20, 20, 0.95), b(0, 50, 50, 70, 70, 0.81), b(2, 100, 100, 110, 110, 0.64), b(1, 160, 160, 180, 180, 0.42)], 2, 3, 'img_01.jpg'),
    makeEntryImage('im_clean', [b(0, 10, 10, 30, 30)], [b(0, 10, 10, 30, 30, 0.99)], 0, 0, 'clean.jpg'),
  ];

  it('collects filtered FP/FN rows and writes formula-safe CSV/JSON downloads with toast and Blob cleanup', () => {
    const analyzedAll = filterAndSortImages(IMAGES, 'all', 'worst', CLASSES), allErrors = collectBenchErrorRows(analyzedAll, 'all', CLASSES, true);
    expect(allErrors.map((r) => [r.box_key, r.error_type, r.error_category])).toEqual([['d1', 'FP', 'class-mismatch'], ['d2', 'FP', 'localization'], ['d3', 'FP', 'background'], ['t1', 'FN', 'class-mismatch'], ['t2', 'FN', 'localization']]);
    expect(allErrors[0]).toMatchObject({ image_id: 'im_1', image_file: 'img_01.jpg', condition: 'unchanged', severity: null, class_name: 'bolt', other_class_name: '=nut', confidence: 0.81, iou: 1, x1: 50, y1: 50, x2: 70, y2: 70 });
    for (const [f, types] of [['fn', ['FN', 'FN']], ['fp', ['FP', 'FP', 'FP']]] as const) expect(collectBenchErrorRows(filterAndSortImages(IMAGES, f, f, CLASSES), f, CLASSES, true).map((r) => r.error_type)).toEqual([...types]);
    expect(collectBenchErrorRows(analyzedAll, 'all', CLASSES, false).every((r) => r.confidence === null)).toBe(true);

    const input = { bench: { id: 'bn_1', name: 'Fasteners QA', classes: CLASSES }, entry: { id: 'be_1', name: 'folo-s', scored: true }, analyzed: filterAndSortImages(IMAGES, 'errors', 'worst', CLASSES), filter: 'errors' as const, sort: 'worst' as const, conf: 0.5, loadedImages: 2, totalImages: 10 };
    const json = buildBenchErrorExportJson(input), csv = toCsv(ERROR_EXPORT_CSV_HEADERS, buildBenchErrorExportCsvRows(json.errors));
    expect(json.summary).toEqual({ total_errors: 5, fp: 3, fn: 2, by_category: { duplicate: 0, 'class-mismatch': 2, localization: 2, background: 1, missed: 0 } });
    expect([csv.includes('image_id,image_file,image_width,image_height,condition,severity,box_key,error_type,error_category'), csv.includes("'=nut")]).toEqual([true, true]);

    const dl = captureDownloads(env);
    for (const [run, arg, title] of [[exportBenchErrorsCsv, input, 'Error analysis CSV exported'], [exportBenchErrorsJson, { ...input, filter: 'all' as const, analyzed: analyzedAll }, 'Error analysis JSON exported']] as const) {
      expect(run(arg)).toBe(true);
      expect(toast.items[0]).toMatchObject({ title, detail: expect.stringContaining('5 errors across 1 image (2 of 10 loaded)') });
    }
    expect([dl.raw[0]?.filename, dl.click.mock.calls.length, pendingBlobRevokeCount()]).toEqual(['bench-fasteners-qa-folo-s-errors.csv', 2, 2]);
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
    const exportBtns = () => (['csv', 'json'] as const).map((k) => q<HTMLButtonElement>(`[data-bench-error-export="${k}"]`, env.target));
    const tileFiles = () => qa('#images .tile:not(.sk)', env.target).map((t) => q('.image-description', t).textContent!.split(':')[0]);

    env.mount(() => <ImagesSection bench={bench} entry={entry} accuracy={acc} />);
    await waitUntil(() => qa('#images .tile:not(.sk)', env.target).length === 3, 'all 3 tiles loaded');
    expect(tileFiles()).toEqual(['mismatch_fp.jpg', 'missed_only.jpg', 'clean.jpg']);

    const filterGroup = q('[role="radiogroup"][aria-label="Filter images by error"]', env.target);
    click(radio('False pos (FP)', filterGroup)!);
    expect([tileFiles(), q('#images .count', env.target)?.textContent?.includes('1 matching of 3 loaded')]).toEqual([['mismatch_fp.jpg'], true]);

    const [csvBtn, jsonBtn] = exportBtns() as [HTMLButtonElement, HTMLButtonElement];
    expect([csvBtn.disabled, jsonBtn.disabled, csvBtn.getAttribute('aria-label'), jsonBtn.getAttribute('aria-label'), /3 of 3 loaded · 1 matching/.test(q('.export-acts .num', env.target)?.textContent ?? '')]).toEqual([false, false, 'Export loaded errors as CSV', 'Export loaded errors as JSON', true]);
    csvBtn.click(); jsonBtn.click();
    expect(dl.click).toHaveBeenCalledTimes(2);
    const [csv, json] = await dl.read();
    expect([csv!.text.includes('mismatch_fp.jpg'), csv!.text.includes(',FP,class-mismatch,'), csv!.text.includes(',FP,background,'), csv!.text.includes(',FN,')]).toEqual([true, true, true, false]);
    expect(JSON.parse(json!.text)).toMatchObject({ filter: 'fp', summary: { fp: 2, fn: 0 } });

    click(q<HTMLButtonElement>('[role="radio"]', filterGroup));
    pickOption(q<HTMLSelectElement>('select[aria-label="Sort evaluated images"]', env.target), 'lowest-score');
    expect(tileFiles()).toEqual(['mismatch_fp.jpg', 'missed_only.jpg', 'clean.jpg']);

    const predToggle = button('Pred', q('[aria-label="Canvas box layers"]', env.target))!;
    expect(predToggle.getAttribute('aria-pressed')).toBe('true'); click(predToggle);
    expect([predToggle.getAttribute('aria-pressed'), qa('#images .tile .box.wrong, #images .tile .box.right', env.target).length, qa('#images .tile .box.plain-truth, #images .tile .box.missed', env.target).length > 0]).toEqual(['false', 0, true]);
    click(predToggle);

    click(q<HTMLButtonElement>('#images .tile', env.target));
    const modal = await waitUntil(() => q('dialog[open]', env.target), 'image inspector modal'), listText = q('.v-list', modal)?.textContent ?? '';
    for (const s of ['Class mismatch (GT: nut)', 'Background FP', 'Missed · pred bolt']) expect(listText).toContain(s);
    click(button('Error marks', q('[aria-label="Canvas box layers"]', modal))!);
    expect([qa('.box .x', modal).length, qa('.box.plain-pred', modal).length, qa('.box.plain-truth', modal).length]).toEqual([0, 2, 1]);

    api.benchEntryImages = vi.fn(async () => ({ total: 1, conf: 0.5, images: [sample[2]!] }));
    env.mount(() => <ImagesSection bench={bench} entry={entry} accuracy={acc} />);
    await waitUntil(() => qa('#images .tile:not(.sk)', env.target).length === 1, 'clean tile loaded');
    expect(exportBtns().map((x) => x.disabled)).toEqual([true, true]);
  });

  it('handles MatchView unmount/insets/chips and restores RobustnessSection focus without stealing external focus', () => {
    const shown = (w: number, h: number, view: () => JSX.Element) => (stubClientSize(w, h), env.mount(view), env.target);
    const inset = () => q<HTMLElement>('img', env.target).style.inset;
    const chipPos = (root: HTMLElement) => qa<HTMLElement>('.box', root).map((x) => { const ch = q<HTMLElement>('.chip', x); return { x: px(x.style.left) + px(ch.style.left), y: px(x.style.top) + px(ch.style.top) }; });

    env.mount(() => <MatchView src="/api/bench/b/images/0" width={100} height={100} truth={[]} detections={[]} classes={['a']} />);
    const img = q('img', env.target); expect(img.getAttribute('src')).toBe('/api/bench/b/images/0');
    env.unmount(); expect(img.hasAttribute('src')).toBe(false);

    const root1 = shown(216, 162, () => <MatchView src="/x.jpg" width={640} height={480} truth={[b(0, 0, 0, 640, 480)]} detections={[]} classes={['a']} />);
    const [l, t, w, h] = ['left', 'top', 'width', 'height'].map((k) => px(q<HTMLElement>('.box.missed', root1).style[k as 'left'])) as [number, number, number, number];
    expect([l >= 2, t >= 2, l + w <= 214, t + h <= 160, inset()]).toEqual([true, true, true, true, '2.5px']);

    shown(216, 162, () => <MatchView src="/x.jpg" width={640} height={480} truth={[b(0, 638, 100, 640, 200)]} detections={[]} classes={['a']} />);
    const sliver = q<HTMLElement>('.box', env.target); expect([px(sliver.style.width), px(sliver.style.left) + 3 <= 216]).toEqual([1, true]);

    for (const [cw, ch, iw, ih, tr, dt, full] of [[216, 162, 640, 480, [], [b(0, 656, 100, 690, 200, 0.9)], false], [640, 480, 640, 480, [b(0, 0, 0, 640, 480)], [], true], [320, 10, 4096, 128, [b(0, 0, 0, 50, 128)], [], false]] as const) {
      shown(cw, ch, () => <MatchView src="/x.jpg" width={iw} height={ih} truth={[...tr]} detections={[...dt]} classes={['a']} full={full} />);
      expect([inset(), Boolean(q('.box', env.target))]).toEqual(['0px', true]);
    }
    const rootOff = shown(216, 162, () => <MatchView src="/x.jpg" width={640} height={480} truth={[]} detections={[b(0, 0, 0, 640, 480, 0.9), b(0, -16, 100, -12, 200, 0.9)]} classes={['a']} />);
    expect(inset()).not.toBe('0px');
    const [, off] = qa<HTMLElement>('.box', rootOff);
    expect(px(off!.style.left)).toBeCloseTo(-16 * 0.3375, 6); expect(px(off!.style.width)).toBeCloseTo(4 * 0.3375, 6);

    for (const [truths, secondTop] of [[[b(0, 40, 0, 130, 9), b(0, 40, 16, 190, 60)], null], [[b(0, 40, 0, 50, 4), b(0, 40, 43, 50, 43.2)], 43]] as const) {
      const root = shown(216, 162, () => <MatchView src={null} width={216} height={162} truth={[...truths]} detections={[]} classes={['a']} full />), at = chipPos(root);
      expect(at).toHaveLength(2);
      if (secondTop !== null) expect(px(qa<HTMLElement>('.box', root)[1]!.style.top)).toBe(secondTop);
      if (Math.abs(at[0]!.x - at[1]!.x) < 1) expect(Math.abs(at[0]!.y - at[1]!.y)).toBeGreaterThanOrEqual(14);
    }

    const entry = makeEntryFixture({ id: 'be_1', name: 'e1' }), bench = makeBenchFixture({ id: 'bn_1', name: 'Test', classes: ['box'], plan: { conditions: [{ condition: 'haze', severities: [1, 3], weight: 1 }] } });
    const BOTH = [{ condition: 'haze', severities: [1, 3] }, { condition: 'blur', severities: [2, 4] }], HAZE = [{ condition: 'haze', severities: [1, 3] }];
    const mountRob = () => {
      const res = signal<BenchResultT>(makeResultFixture(BOTH, entry));
      env.mount(() => <RobustnessSection result={res.get()} entry={entry} bench={bench} catalog={undefined} />);
      const blur4 = qa<HTMLButtonElement>('button.cell', env.target).find((x) => x.getAttribute('aria-label')?.startsWith('blur, severity 4'))!;
      blur4.focus(); click(blur4);
      return { res, blur4 };
    };
    const { res, blur4 } = mountRob();
    expect([blur4.tabIndex, document.activeElement === blur4]).toEqual([0, true]);
    res.set(makeResultFixture(HAZE, entry)); flush();
    const activeCells = qa<HTMLButtonElement>('button.cell[tabindex="0"]', env.target);
    expect([activeCells.length, activeCells[0]!.getAttribute('aria-label')?.includes('haze'), document.activeElement === activeCells[0]]).toEqual([1, true, true]);
    expect(() => pressKey(document.activeElement!, 'ArrowRight')).not.toThrow();
    expect(q<HTMLButtonElement>('button.cell[tabindex="0"]', env.target)?.getAttribute('aria-label')).toContain('haze, severity 3');

    env.resetSubcase();
    const outside = Object.assign(document.createElement('button'), { textContent: 'outside' }); env.target.appendChild(outside);
    const { res: res2 } = mountRob(); outside.focus(); expect(document.activeElement).toBe(outside);
    res2.set(makeResultFixture(HAZE, entry)); flush(); expect(document.activeElement).toBe(outside);
  });
});
