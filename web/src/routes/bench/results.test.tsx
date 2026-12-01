// @vitest-environment happy-dom
// Result screens against MockApi: entry states, failure gallery, compare, New loop, loop page/tab, panels, and leaderboard.
import { flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Bench, BenchEntry as BenchEntryT, BenchResult as BenchResultT } from '$lib/api/types';
import { conf } from '$lib/format';
import { router } from '$lib/router';
import { installShortcuts } from '$lib/shell/shortcuts';
import { keyPrefs } from '$lib/ui/keyPrefs';
import BenchCompare from '../BenchCompare';
import BenchEntry from '../BenchEntry';
import BenchLoop from '../BenchLoop';
import BenchmarkPage from '../Benchmark';
import AccuracySection from './entry/AccuracySection';
import CalibrationSection from './entry/CalibrationSection';
import { GALLERY_PAGE } from './entry/ImagesSection';
import SelfLabelSection from './entry/SelfLabelSection';
import {
  button, click, clickBtn, dlg, goRoute, mountNewLoop, pickOption, pressKey, q, qa, settle,
  speakChart, stubRouterGo, submitBtn, submitForm, text, typeInput, useBenchDom, withWidth,
} from './testHelpers';
import { FROZEN, loopPlanText } from './words';

const env = useBenchDom();
const page = (comp: Parameters<typeof env.page>[0], path: string) => env.page(comp, path, 24);

async function failGen0Loop(end: 'entry' | 'loop', expectedStatus: 'failed' | 'stopped') {
  const l = await hub.api.benchLoop('bn_3c90', 'bl_g0a1');
  if (end === 'entry') await hub.api.stopBenchEntry('bn_3c90', l.generations[0]!.entry_id!);
  else await hub.api.stopBenchLoop('bn_3c90', 'bl_g0a1');
  vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 60_000);
  expect((await hub.api.benchLoop('bn_3c90', 'bl_g0a1')).status).toBe(expectedStatus);
}

describe("an entry's page", () => {
  it('reads a complete entry: rows that add up, every section, its charts by keyboard, its images paged and opened large', async () => {
    await withWidth(async () => {
      await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f101');
      const links = qa<HTMLAnchorElement>('nav.jump a').map((a) => a.getAttribute('href')!);
      expect(links).toHaveLength(7);
      for (const id of links) expect(q(id)).not.toBeNull();

      const pts = qa('#score .r[data-axis] .c-pts').map((x) => Number(x.textContent!.replace('+', '')));
      const total = Number(q('#score .r.sum .c-pts').textContent);
      expect(pts).toHaveLength(5);
      expect(pts.reduce((a, b) => a + b, 0)).toBeCloseTo(total, 6);
      expect(q('#score .big')?.textContent).toBe(String(total));

      const rows = qa('#robustness .heat tbody tr');
      expect(rows).toHaveLength(12);
      const means = rows.map((r) => Number(q('.mean', r).textContent!.replace('%', '')));
      expect(means).toEqual([...means].sort((a, b) => a - b));

      const lead = q('#robustness .lead').textContent!;
      expect(lead).toMatch(/stronger a cell’s shade, the more it lost/);
      expect(lead).not.toMatch(/darker|lighter/i);

      const jump = q('#robustness .preview-jump');
      click(q<HTMLButtonElement>('#robustness button.cell[aria-label^="Distance, severity 3:"]'));
      expect(q('[role="status"]', jump)?.textContent).toMatch(/Preview: Distance · severity 3/);

      const previewAnchor = q<HTMLDivElement>('#robustness .preview-anchor');
      const scrollSpy = vi.fn();
      previewAnchor.scrollIntoView = scrollSpy;
      clickBtn('View preview', jump);
      expect(scrollSpy).toHaveBeenCalledWith({ block: 'start' });
      expect(previewAnchor.contains(document.activeElement)).toBe(true);

      click(qa<HTMLButtonElement>('[role="radio"]', previewAnchor).find((r) => r.textContent?.trim() === '2')!);
      expect(q('[role="status"]', jump)?.textContent).toMatch(/Preview: Distance · severity 2/);

      for (const s of speakChart('#self-labeling')) expect(s).toMatch(/^From [01]\.\d+ up: [\d,]+ labels?, \d+% right/);
      for (const s of speakChart('#calibration')) expect(s).toMatch(/\d/);
    });

    await settle(24);
    const tiles = () => qa<HTMLButtonElement>('#images .tile:not(.sk)');
    expect(tiles()).toHaveLength(GALLERY_PAGE);
    clickBtn(/^Show \d+ more/);
    await settle(24);
    expect(tiles()).toHaveLength(2 * GALLERY_PAGE);
    click(tiles()[0]!);
    await settle(24);
    expect(q('.v-pos', dlg())?.textContent).toBe('1 of 360');
    expect(qa('.v-list li', dlg()).length).toBeGreaterThan(0);
    clickBtn(/^Next/, dlg());
    await settle(24);
    expect(q('.v-pos', dlg())?.textContent).toBe('2 of 360');
  });

  it('shows unscored agent, scored agent (#739), running, and failed entry states', async () => {
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f104');
    expect([Boolean(q('#score')), q('#calibration svg'), q('#robustness .heat')]).toEqual([true, null, null]);
    expect(q('#calibration .n-why')?.textContent).toMatch(/did not report confidences/);
    expect(q('#score .r[data-axis="accuracy"] .c-w').textContent!).toMatch(/^weight \d+%\d+% in the plan$/);

    const realEntries = hub.api.benchEntries.bind(hub.api);
    const realResult = hub.api.benchResult.bind(hub.api);
    const modelResult = await realResult('bn_3c90', 'be_f101');
    const scoredAxes = modelResult.entry.score!.axes.map((a) => (a.axis === 'robustness' ? { ...a, value: null } : a));
    vi.spyOn(hub.api, 'benchEntries').mockImplementation(async (id, s) =>
      (await realEntries(id, s)).map((e) => (e.id === 'be_f104' ? { ...e, scored: true, score: { ...e.score!, axes: scoredAxes } } : e)),
    );
    vi.spyOn(hub.api, 'benchResult').mockImplementation(async (id, eid, s) => {
      const r = await realResult(id, eid, s);
      return eid !== 'be_f104' ? r : { ...r, entry: { ...r.entry, scored: true, score: { ...r.entry.score!, axes: scoredAxes } }, calibration: modelResult.calibration, self_labeling: modelResult.self_labeling };
    });
    await withWidth(async () => {
      await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f104');
      expect(q('#score .r[data-axis="calibration"] .c-raw')?.textContent).toMatch(/^ECE /);
      expect([Boolean(q('#calibration svg')), Boolean(q('#calibration .tone')?.textContent), Boolean(q('#self-labeling svg')), q('#self-labeling .one')]).toEqual([true, true, true, null]);
    });

    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f108');
    expect(qa('.passes .pill.done').length).toBeGreaterThan(0);
    expect([qa('.passes .pill.now').length, q('nav.jump')]).toEqual([1, null]);
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f107');
    expect(text()).toContain((await hub.api.benchEntry('bn_3c90', 'be_f107')).error!);
  });
});

describe('the compare page', () => {
  it('lines up entries, deduplicates IDs, explains low-conf calibration and too-few entries, and retries load failures', async () => {
    await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_f104');
    expect([qa('.chips .chip').length, q('.cmp thead th.e-col .role')?.textContent, qa('.cmp tbody tr').length]).toEqual([2, 'Baseline', 6]);
    expect(text()).toMatch(/48 of 360 images/);

    await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_f101,be_f104');
    await settle(40);
    expect(qa('.chips .chip .nm').map((x) => x.textContent)).toEqual(['fasteners-s-v1', 'Claude Code (sonnet)']);
    expect(qa('.cmp thead th.e-col')).toHaveLength(2);

    await page(BenchCompare, '/benchmarks/bn_7a41/compare?entries=be_p201,be_p205');
    await settle(40);
    const note = qa('.pair p.note').map((p) => p.textContent ?? '').find((t) => /yolo26n-pond-raw/.test(t)) ?? '';
    expect(note).toMatch(/yolo26n-pond-raw: no detection on the unchanged images reached confidence 0\.1/);
    expect(note).not.toMatch(/no confidences/);

    await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_gone');
    expect([q('.cmp'), Boolean(q('a[href="#/benchmarks/bn_3c90"]'))]).toEqual([null, true]);

    const real = hub.api.benchResult.bind(hub.api);
    let fail = true;
    vi.spyOn(hub.api, 'benchResult').mockImplementation(async (b, e, s) => {
      if (fail && e === 'be_f103') throw new ApiError(500, 'internal', 'the result file could not be read');
      return real(b, e, s);
    });
    await withWidth(async () => {
      await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_f103');
      expect(q('.pair')).toBeNull();
      fail = false;
      clickBtn(/^Retry|^Try again/);
      await settle(24);
      expect(button(/^Retry|^Try again/)).toBeUndefined();
      for (const s of speakChart('.pair > :nth-child(1)')) expect(s).toMatch(/\d/);
    });
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    click(q<HTMLButtonElement>('.chip button.rm[aria-label="Remove fasteners-n-best"]'));
    expect(go).toHaveBeenCalledWith('/benchmarks/bn_3c90/compare?entries=be_f101', { replace: true });
    pickOption(q<HTMLSelectElement>('.add select'), 'be_f102');
    expect(go).toHaveBeenLastCalledWith('/benchmarks/bn_3c90/compare?entries=be_f101,be_f103,be_f102', { replace: true });
  });

  it('pins with 1–4, rotates with B without hijacking G B, unpins on Escape, and resets the Add select', async () => {
    env.onCleanup(installShortcuts({ palette: () => {}, shortcuts: () => {} }));
    await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_f102,be_f104');
    await settle(40);
    expect(text()).toContain('ran no conditions: it has no dots here.');
    const chips = () => qa<HTMLButtonElement>('.chips .chip button.ck');
    expect(chips().map((b) => b.getAttribute('aria-keyshortcuts'))).toEqual(['1', '2', '3']);

    pressKey(window, '2');
    expect(chips()[1]!.getAttribute('aria-pressed')).toBe('true');
    expect(pressKey(document.body, 'Escape').defaultPrevented).toBe(true);
    expect(chips()[1]!.getAttribute('aria-pressed')).toBe('false');

    pressKey(window, '3');
    expect(chips()[2]!.getAttribute('aria-pressed')).toBe('true');
    const go = stubRouterGo();
    click(q<HTMLButtonElement>('.chip button.rm[aria-label="Remove Claude Code (sonnet)"]'));
    expect(chips()).toHaveLength(2);
    pressKey(document.body, 'Escape');
    expect(go).toHaveBeenLastCalledWith('/benchmarks/bn_3c90');

    goRoute('/benchmarks/bn_3c90/compare?entries=be_f101,be_f102,be_f104');
    go.mockClear();
    pressKey(window, 'b');
    expect(go).toHaveBeenLastCalledWith('/benchmarks/bn_3c90/compare?entries=be_f102,be_f104,be_f101', { replace: true });
    pressKey(window, 'b');
    expect(go).toHaveBeenLastCalledWith('/benchmarks/bn_3c90/compare?entries=be_f104,be_f101,be_f102', { replace: true });

    keyPrefs.singleKeys = false;
    flushSync();
    expect(chips().every((b) => b.getAttribute('aria-keyshortcuts') === null)).toBe(true);
    pressKey(window, '1');
    expect(chips()[0]!.getAttribute('aria-pressed')).toBe('false');
    keyPrefs.singleKeys = true;
    flushSync();

    go.mockClear();
    pressKey(window, 'g');
    pressKey(window, 'b');
    expect(go).toHaveBeenCalledWith('/benchmarks');

    go.mockClear();
    await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_f102');
    await settle(40);
    const sel = q<HTMLSelectElement>('select[aria-label="Add an entry to the comparison"]');
    const opt = [...sel.options].find((o) => o.value !== '')!;
    pickOption(sel, opt.value);
    expect(go).toHaveBeenCalledWith(`/benchmarks/bn_3c90/compare?entries=be_f101,be_f102,${opt.value}`, { replace: true });
    expect(sel.value).toBe('');
  });
});

describe('New loop', () => {
  const qd = <T extends Element = HTMLElement>(sel: string) => q<T>(`dialog[open] ${sel}`);
  const send = async () => (submitForm(), await settle(24));
  const fieldError = (input: HTMLElement) => document.getElementById(`${input.id}-error`)?.textContent ?? null;

  it('filters teachers, validates fields, maps refused config errors to fields, and starts', async () => {
    await mountNewLoop(env);
    const sel = qd<HTMLSelectElement>('select[id$="-teacher"]');
    expect(['m_fast_n', 'm_mini_n', 'm_coco_s'].map((id) => q<HTMLOptionElement>(`option[value="${id}"]`, sel).disabled)).toEqual([false, true, true]);
    expect(qd('.s-text').textContent).toBe(loopPlanText({ generations: 1, epochs: 30, poolImages: 1920, teacherEntry: true }));

    const { onstarted } = await mountNewLoop(env, { teacher: 'm_fast_n' });
    expect(qd('.fc').getAttribute('data-forecast')).toBe('ok');
    const [ep, sz] = [qd<HTMLInputElement>('input[id$="-ep"]'), qd<HTMLInputElement>('input[id$="-sz"]')];
    typeInput(ep, '0');
    typeInput(sz, '650');
    await send();
    expect([Boolean(fieldError(ep)), Boolean(fieldError(sz)), onstarted.mock.calls.length]).toEqual([true, true, 0]);

    const start = vi.spyOn(hub.api, 'startBenchLoop').mockRejectedValueOnce(new ApiError(400, 'invalid_config', 'imgsz must be at least 64 for training, got 32'));
    typeInput(ep, '20');
    typeInput(sz, '32');
    await send();
    expect(start).toHaveBeenCalledTimes(1);
    expect(fieldError(sz)).toMatch(/imgsz must be at least 64/);
    expect(q('dialog[open] .error-state')).toBeNull();
    typeInput(sz, '640');
    await send();
    expect(onstarted).toHaveBeenCalledWith(expect.objectContaining({ status: 'running', config: expect.objectContaining({ teacher: 'm_fast_n', student: expect.objectContaining({ epochs: 20 }) }) }));
  });

  it('tracks teacher architecture defaults and resets across reopenings', async () => {
    await mountNewLoop(env, { benchId: 'bn_5e12' });
    const teacher = qd<HTMLSelectElement>('select[id$="-teacher"]');
    const arch = () => qd<HTMLSelectElement>('select[id$="-arch"]').value;
    pickOption(teacher, 'm_shapes_s');
    await settle();
    expect(arch()).toBe('folo-s');
    pickOption(teacher, 'm_shapes_e5');
    await settle();
    expect(arch()).toBe('folo-n');
    pickOption(qd<HTMLSelectElement>('select[id$="-arch"]'), 'folo-m');
    await settle();
    pickOption(teacher, 'm_shapes_s');
    await settle();
    expect(arch()).toBe('folo-m');

    await page(BenchmarkPage, '/benchmarks/bn_3c90?tab=loops');
    const openLoop = async () => (clickBtn('New loop'), await settle());
    const closeLoop = async () => (clickBtn('Cancel', dlg()), await settle());
    for (let k = 0; k < 2; k++) {
      await openLoop();
      expect([arch(), qd<HTMLInputElement>('input[id$="-sz"]').value, submitBtn().disabled], `opening ${k + 1}`).toEqual(['folo-n', '640', false]);
      await closeLoop();
    }
    await openLoop();
    pickOption(qd<HTMLSelectElement>('select[id$="-arch"]'), 'folo-m');
    await settle();
    expect(arch()).toBe('folo-m');
    await closeLoop();
    await openLoop();
    expect(arch()).toBe('folo-n');
  });

  it('keeps its forecast while the benchmark changes under it (a `bench` event and the lists loaded again)', async () => {
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f103');
    await settle(24);
    clickBtn(/^Test it: start a loop/);
    await settle();
    expect(qd('.fc').getAttribute('data-forecast')).toBe('ok');
    const results = vi.spyOn(hub.api, 'benchResult');
    let during: string | null | undefined;
    const off = hub.api.benchEvents('bn_3c90', { bench: () => (flushSync(), (during = q('dialog[open] .fc')?.getAttribute('data-forecast'))) });
    await hub.api.updateBench('bn_3c90', { name: 'Fasteners, renamed' });
    off();
    expect(during).toBe('ok');
    await settle(24);
    expect([results.mock.calls.length, qd('.fc').getAttribute('data-forecast')]).toEqual([0, 'ok']);
  });

  it('requires explicit confidence when threshold or best-F1 is absent and forecasts live', async () => {
    await mountNewLoop(env, { teacher: 'm_shapes_e5', benchId: 'bn_5e12' });
    const fc = () => qd('.fc');
    const confInput = qd<HTMLInputElement>('input[id$="-conf"]');
    expect([fc().getAttribute('data-forecast'), fc().getAttribute('role'), qd<HTMLInputElement>('input[type=checkbox]').disabled, confInput.value, submitBtn().disabled]).toEqual([
      'none', 'alert', true, '', true,
    ]);
    typeInput(confInput, '0.9');
    await settle(24);
    expect([fc().getAttribute('data-forecast'), submitBtn().disabled]).toEqual(['stops', false]);

    const right = () => Number(/(\d+)% of its labels are right/.exec(fc().textContent!)![1]);
    typeInput(confInput, '0.30');
    await settle(24);
    expect(fc().getAttribute('data-forecast')).toBe('ok');
    const before = right();
    typeInput(confInput, '0.05');
    await settle(24);
    expect(fc().textContent).toMatch(/From 0\.050, /);
    expect(right()).toBeLessThan(before);

    const real = hub.api.benchResult.bind(hub.api);
    vi.spyOn(hub.api, 'benchResult').mockImplementation(async (id, entryId) => {
      const r = await real(id, entryId);
      return { ...r, accuracy: { ...r.accuracy, precision: 0, recall: 0, f1: 0, best_conf: 1 }, self_labeling: { ...r.self_labeling, readiness: 'not_ready' } };
    });
    await mountNewLoop(env, { teacher: 'm_fast_n' });
    clickBtn('Keep labels from a lower confidence', qd('.fc'));
    await settle(24);
    const field = qd<HTMLInputElement>('input[id$="-conf"]');
    expect(field.value).toBe('');
    expect(qd('.conf').textContent).toMatch(/This teacher has no measured best confidence: set one yourself\./);
    typeInput(field, '0.4');
    await settle(24);
    expect(qd('.fc').textContent).toMatch(/From 0\.40, /);
  });
});

describe("loops page, loops tab, and failure gallery", () => {
  it('renders improved, gen0, starved/failed, running, legacy redirect, and dataset refetch states', async () => {
    await page(BenchLoop, '/benchmarks/bn_5e12/loops/bl_07d1');
    expect([q('.v-word')?.textContent, qa('table.gens tbody tr').length, qa('table.gens tbody .ln').length]).toEqual(['Improved', 4, 3]);

    hub.api = new MockApi('bench-loop-gen0', 0);
    await page(BenchLoop, '/benchmarks/bn_3c90/loops/bl_g0a1');
    expect(qa('.steps li .s-state').map((x) => x.textContent)).toEqual(['now']);
    expect(qa('table.gens tbody tr.future')).toHaveLength(2);

    hub.api = new MockApi('normal', 0);
    await page(BenchLoop, '/benchmarks/bn_5e12/loops/bl_9e40');
    expect(text()).toContain((await hub.api.benchLoop('bn_5e12', 'bl_9e40')).error!);
    expect([Boolean(q('[role=alert]')), q('.steps')]).toEqual([true, null]);
    expect(qa('table.gens tbody .no-value .sr-only').map((x) => x.textContent)).toEqual(['not benchmarked', 'not benchmarked', 'not run', 'not run']);

    const datasets = vi.spyOn(hub.api, 'datasets');
    await page(BenchLoop, '/benchmarks/bn_3c90/loops/bl_f3a0');
    expect(qa('table.gens tbody .no-value .sr-only').map((x) => x.textContent)).toContain('not yet');
    expect(qa('.steps li .s-state').map((x) => x.textContent)).toEqual(['done', 'now', 'next']);
    expect(button(/^Stop loop/)).toBeTruthy();
    expect(datasets.mock.calls.length).toBe(2);
    await settle(24);
    expect(datasets.mock.calls.length).toBe(2);
    expect(text()).toMatch(/dataset deleted/);

    vi.restoreAllMocks();
    const real = hub.api.datasets.bind(hub.api);
    const made = (await hub.api.benchLoop('bn_3c90', 'bl_f3a0')).generations[1]!.labels!.dataset_id;
    let calls = 0;
    vi.spyOn(hub.api, 'datasets').mockImplementation(async (s) => {
      const list = await real(s);
      return ++calls === 1 ? list : [...list, { ...list[0]!, id: made, name: 'fasteners-n-best loop gen 1' }];
    });
    await page(BenchLoop, '/benchmarks/bn_3c90/loops/bl_f3a0');
    expect(text()).not.toMatch(/dataset deleted/);
    expect(q(`a[href$="/datasets/${made}"]`)).not.toBeNull();

    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    await page(BenchmarkPage, '/benchmarks/bn_5e12?tab=loops&loop=bl_07d1');
    expect(go).toHaveBeenCalledWith('/benchmarks/bn_5e12/loops/bl_07d1', { replace: true });
  });

  it('promises chart point only while running and renders loops tab failure/missing labels', async () => {
    for (const [end, status] of [['entry', 'failed'], ['loop', 'stopped']] as const) {
      hub.api = new MockApi('bench-loop-gen0', 0);
      await page(BenchLoop, '/benchmarks/bn_3c90/loops/bl_g0a1');
      expect(q('.hint')?.textContent).toMatch(/^No generation graded yet: the first point is the teacher’s/);
      await failGen0Loop(end, status);
      await settle(24);
      expect(q('.hint')?.textContent).toBe('No generation was graded.');
      vi.restoreAllMocks();
    }

    hub.api = new MockApi('normal', 0);
    await page(BenchmarkPage, '/benchmarks/bn_5e12?tab=loops');
    const loop = (await hub.api.benchLoops('bn_5e12')).find((l) => l.name === 'shapes-n-early loop')!;
    expect(loop.generations.filter((g) => g.score !== null)).toHaveLength(1);
    expect(qa('ul.rows li').find((r) => /shapes-n-early loop/.test(r.textContent ?? ''))!.querySelector('.m-meta')?.textContent).not.toMatch(/→/);
    const failed = await hub.api.benchLoop('bn_5e12', 'bl_9e40');
    expect(qa('table.loops tbody tr').find((r) => r.textContent?.includes(failed.name))!.querySelector('.cause')?.textContent).toContain(failed.error!.slice(0, 40));

    hub.api = new MockApi('bench-loop-gen0', 0);
    const missing = async () => {
      await page(BenchmarkPage, '/benchmarks/bn_3c90?tab=loops');
      const l = await hub.api.benchLoop('bn_3c90', 'bl_g0a1');
      return qa('.no-value .sr-only', qa('table.loops tbody tr').find((r) => r.textContent?.includes(l.name))!).map((x) => x.textContent);
    };
    expect(await missing()).toEqual(['no score yet', 'no verdict yet']);
    await failGen0Loop('entry', 'failed');
    expect(await missing()).toEqual(['no score', 'no verdict']);
  });

  it('keeps failure gallery pages and open modal intact when bench events arrive', async () => {
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f101');
    await settle(40);
    const tiles = () => qa<HTMLButtonElement>('#images .tile:not(.sk)');
    clickBtn(/^Show 24 more/);
    await settle(40);
    expect(tiles()).toHaveLength(2 * GALLERY_PAGE);
    click(tiles()[30]!);
    await settle(24);
    expect(q('.v-pos', dlg())?.textContent).toBe('31 of 360');
    const pages = vi.spyOn(hub.api, 'benchEntryImages');
    await hub.api.updateBench('bn_3c90', { name: 'Fasteners, renamed' });
    await settle(40);
    expect([pages.mock.calls.length, tiles().length, q('.v-pos', dlg())?.textContent]).toEqual([0, 2 * GALLERY_PAGE, '31 of 360']);
    expect(qa('.v-list li', dlg()).length).toBeGreaterThan(0);
  });
});

describe('entry section panels & zero-F1 gallery captions', () => {
  it('renders calibration outlier tone, partial-entry missing size, and unscored self-labeling labels', () => {
    const bin = (lo: number, count: number, gap = 0) => ({ lo, hi: lo + 0.1, count, confidence: lo + 0.05, precision: lo + 0.05 - gap });
    const bins = [{ lo: 0, hi: 0.1, count: 0, confidence: null, precision: null }, bin(0.1, 0), bin(0.2, 15), bin(0.3, 15), bin(0.4, 15), bin(0.5, 22, 0.11), bin(0.6, 15), bin(0.7, 18), bin(0.8, 0), bin(0.9, 0)];
    env.open(CalibrationSection, { result: { calibration: { ece: 0.0242, detections: 100, bins } } as unknown as BenchResultT, entry: {} as BenchEntryT, bench: {} as Bench });
    expect(q('#calibration .tone')?.textContent).toBe('Well calibrated');
    expect(q('#calibration .sentence')?.textContent).toBe('Close to the diagonal on average (ECE 0.02). Some of its scores are off by more: read the bins.');

    const accuracy = { map50_95: 0.4, ci95: [0.35, 0.45], map50: 0.6, map75: 0.4, precision: 0.8, recall: 0.5, f1: 0.6, best_conf: 1, map_small: null, map_medium: 0.4, map_large: 0.45, per_class: [] };
    env.open(AccuracySection, { result: { accuracy } as unknown as BenchResultT, entry: { images: 48, scored: false, missing_classes: [] } as unknown as BenchEntryT, bench: { classes: [], images: 360 } as unknown as Bench });
    const small = qa('#accuracy .sizes li').find((li) => /Small/.test(li.textContent ?? ''))!;
    expect(small.textContent).not.toMatch(/in this benchmark/);
    expect(small.textContent).toMatch(/None in the 48 images it ran/);

    const self_labeling = { target_precision: 0.9, threshold: null, precision: 0.95, recall: 0.62, mean_iou: 0.8, labels_per_image: 0.83, labels: 40, readiness: 'ready', curve: [{ confidence: 0, precision: 0.95, recall: 0.62, labels: 40 }] };
    env.open(SelfLabelSection, { result: { self_labeling } as unknown as BenchResultT, entry: { scored: false, images: 48 } as BenchEntryT, loop: null });
    const kv = Object.fromEntries(qa('#self-labeling .kv > div').map((d) => [q('dt', d).textContent, q('dd', d).textContent]));
    expect(kv['Axis (objects at 90%)']).toBe('62%');
    expect(Object.keys(kv).some((k) => /none kept/.test(k))).toBe(false);
  });

  type Page = Awaited<ReturnType<typeof hub.api.benchEntryImages>>;
  const EVERY = /^Its detections at every confidence \(there is no best-F1 confidence\), on the unchanged images\./;

  async function loadZeroF1(accuracy: Partial<BenchResultT['accuracy']>, gallery: (real: Page) => Page) {
    const [result, images] = [hub.api.benchResult.bind(hub.api), hub.api.benchEntryImages.bind(hub.api)];
    vi.spyOn(hub.api, 'benchResult').mockImplementation(async (id, eid) => {
      const r = await result(id, eid);
      return { ...r, accuracy: { ...r.accuracy, precision: 0, recall: 0, f1: 0, best_conf: 1, ...accuracy } };
    });
    vi.spyOn(hub.api, 'benchEntryImages').mockImplementation(async (id, eid, query) => gallery(await images(id, eid, query)));
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f101');
    await settle(40);
    return { accuracy: q('#accuracy p.cap').textContent ?? '', images: q('#images .what').textContent ?? '', tiles: qa('#images .tile:not(.sk)').map((t) => t.getAttribute('aria-label')) };
  }

  const noDets = (list: Page['images']) => list.map((im) => ({ ...im, detections: [], wrong: 0, missed: im.image.boxes.length }));
  const NO_F1 = 'F1 is 0 at every confidence, so there is no best-F1 confidence.';

  it.each<[string, Partial<BenchResultT['accuracy']>, (real: Page) => Page, (said: Awaited<ReturnType<typeof loadZeroF1>>) => void]>([
    [
      '100 wrong above 1 right shows every detection without claiming none is right',
      {},
      (real) => {
        const im = real.images.find((x) => x.image.boxes.length)!;
        const truth = im.image.boxes[0]!;
        const wrong = Array.from({ length: 100 }, () => ({ class: truth.class, score: 0.9, x1: 0, y1: 0, x2: 1, y2: 1 }));
        return { total: 1, conf: 0, images: [{ image: { ...im.image, boxes: [truth] }, detections: [...wrong, { ...truth, score: 0.3 }], missed: 0, wrong: 100 }] };
      },
      (s) => {
        expect([s.accuracy, s.tiles]).toEqual([NO_F1, [expect.stringMatching(/: 1 of 1 found, 0 missed, 100 wrong\. Open$/)]]);
        expect(s.images).toMatch(EVERY);
        expect(s.accuracy + s.images).not.toMatch(/none is right|no detection is right|right detection/i);
      },
    ],
    [
      'older FOLO entry shows detections from 1.00 up',
      {},
      (real) => ({ total: real.total, images: noDets(real.images) }),
      (s) => {
        expect(s.images).toMatch(/^Its detections from confidence 1\.00 up, on the unchanged images: an older FOLO graded it, and running the benchmark again shows every detection\./);
        expect(s.images).not.toMatch(/every confidence|best F1/);
      },
    ],
    ['no detections made across whole gallery', {}, (real) => ({ total: 2, conf: 0, images: noDets(real.images.slice(0, 2)) }), (s) => expect(s.images).toMatch(/^It made no detections on the unchanged images\./)],
    [
      'cutoff caption while first page has none and more pages remain',
      {},
      (real) => {
        const none = noDets([real.images[0]!])[0]!;
        return { total: 27, conf: 0, images: Array.from({ length: 24 }, (_, i) => ({ ...none, image: { ...none.image, id: `i${i}`, file: `${i}.jpg` } })) };
      },
      (s) => {
        expect(s.tiles).toHaveLength(24);
        expect(s.images).toMatch(EVERY);
        expect(s.images).not.toMatch(/no detections|every detection it made/i);
      },
    ],
    [
      'no class evaluated reports no best-F1 and never 0.00',
      { best_conf: 0, map_small: null, per_class: [] },
      (real) => ({ total: 1, conf: 0, images: [{ image: { ...real.images[0]!.image, boxes: [] }, detections: [{ class: 0, score: 0.3, x1: 0, y1: 0, x2: 5, y2: 5 }], missed: 0, wrong: 1 }] }),
      (s) => {
        expect(s.accuracy).toBe(NO_F1);
        expect(s.images).toMatch(EVERY);
        expect(s.accuracy + s.images).not.toMatch(/0\.00/);
      },
    ],
  ])('zero-F1: %s', async (_name, acc, gallery, check) => check(await loadZeroF1(acc, gallery)));

  it('keeps normal entry images at best F1, shows open external records, unfreezes stopped plan, and ranks leaderboard', async () => {
    await page(BenchEntry, '/benchmarks/bn_3c90/entries/be_f101');
    await settle(40);
    const r = await hub.api.benchResult('bn_3c90', 'be_f101');
    expect(q('#images .what').textContent!.startsWith(`Its detections from confidence ${conf(r.accuracy.best_conf)} up (its best F1), on the unchanged images.`)).toBe(true);

    const images = (await hub.api.benchImages('bn_3c90', { limit: 1000 })).images;
    const openExt = await hub.api.startBenchEntry('bn_3c90', { name: 'yolo-big', contestant: { kind: 'external', open: true, predictions: images.slice(0, 120).map((i) => ({ image: i.id, boxes: [] })) } });
    await page(BenchEntry, `/benchmarks/bn_3c90/entries/${openExt.id}`);
    expect(text()).toMatch(/120 of 13,320 records/);
    expect(q('.passes')).toBeNull();

    const stoppedExt = await hub.api.startBenchEntry('bn_9f03', { name: 'gone', contestant: { kind: 'external', open: true } });
    await page(BenchmarkPage, '/benchmarks/bn_9f03?tab=conditions');
    expect(text()).toContain(FROZEN);
    await hub.api.stopBenchEntry('bn_9f03', stoppedExt.id);
    await page(BenchmarkPage, '/benchmarks/bn_9f03?tab=conditions');
    expect(text()).not.toContain(FROZEN);
    expect(button(/^Design with an agent/)?.disabled).toBe(false);

    await page(BenchmarkPage, '/benchmarks/bn_3c90');
    const rows = qa('table.board tbody tr[data-id]');
    const ids = rows.map((row) => row.dataset.id);
    const rank = (row: HTMLElement) => q('td.rank', row)?.textContent?.trim() ?? '';
    expect(rank(rows.find((row) => row.dataset.id === 'be_f100')!)).not.toMatch(/^\d+$/);
    const finishedCurrent = rows.filter((row) => /^\d+$/.test(rank(row)));
    expect(finishedCurrent.length).toBeGreaterThan(1);
    for (const row of finishedCurrent) expect(ids.indexOf(row.dataset.id)).toBeLessThan(ids.indexOf('be_f100'));
    expect(rows[0]!.dataset.id).toBe('be_f101');

    const mini = rows.find((row) => /fasteners-mini-n/.test(row.textContent ?? ''))!;
    expect([Boolean(q('path.off', mini)), q('line.whisker', mini), Boolean(q('line.whisker', rows[0]!))]).toEqual([true, null, true]);
    expect([q('table.board tbody tr[data-id="be_f107"] td.cost .no-value .sr-only')?.textContent, q('table.board tbody tr[data-id="be_f108"] td.cost .no-value .sr-only')?.textContent]).toEqual([
      'unavailable',
      'not yet',
    ]);

    await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_f100');
    expect(qa('.chips .chip').map((x) => /earlier version/.test(x.textContent ?? ''))).toEqual([false, true]);
    expect(qa('.cmp tbody .dd').map((x) => x.textContent)).not.toContain('±0');
  });
});
