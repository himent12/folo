// @vitest-environment happy-dom
// BenchCompare, export/a11y (Benchmarks, Benchmark, BenchCompare, Models), CSV/Markdown export, and CompareCli regression-gate builder.
import { flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { Bench, BenchEntry } from '$lib/api/types';
import { metric } from '$lib/format';
import { prefs } from '$lib/prefs';
import { router } from '$lib/router';
import { gChord, installShortcuts } from '$lib/shell/shortcuts';
import { keyPrefs } from '$lib/ui/keyPrefs';
import Benchmark from '../Benchmark';
import BenchCompare from '../BenchCompare';
import Benchmarks from '../Benchmarks';
import Models from '../Models';
import { hostEl, setViewportWidth, until } from '../routeTestHarness.testing';
import { diffAsPrinted, dotOffsets } from './charts';
import { buildBenchCompareCli, parseMinDelta } from './compare/CompareCli';
import { entryLabels } from './compare/state';
import { compareExport, compareMarkdown, leaderboardExport } from './export';
import { scoreText } from './words';
import {
  button, captureDownloads, click, clickBtn, clickMenuItem, goRoute, pickOption, pressKey,
  q, qa, radio, settle, speakChart, stubClipboard, stubRouterGo, text, typeInput, useBenchDom, waitUntil, withWidth,
} from './testHelpers';

const env = useBenchDom();
const page = (comp: Parameters<typeof env.page>[0], path: string, rounds = 20) => env.page(comp, path, rounds);

it('keeps partial grading counts on phone baseline switch, holds laptop reading across scroll, and offsets close dots', async () => {
  expect([dotOffsets([0, 1], [0.49, 0.45, 0.51, 0.49], 100), dotOffsets([0, 1], [0.49, 0.45, 0.51, null], 400), dotOffsets([0, 1], [0.49, 0.45, 0.51, null], 1000)]).toEqual([[-18, -6, 6, 18], [-6, 0, 6, 0], [0, 0, 0, 0]]);

  setViewportWidth(320, 640);
  await page(BenchCompare, '#/benchmarks/bn_3c90/compare?entries=be_f101,be_f102,be_f104,be_f106');
  const checkSamples = () => {
    const chart = q('.dots[aria-label^="AP50-95 per class"]', env.target), row = q('li.row', chart);
    expect(q('.sub', row).textContent).toBe('49–370 graded');
    click(row);
    const entries = qa('.readout .rv', row), partial = entries.find((e) => q('.entry', e).textContent?.includes('Claude Code'))!;
    expect([entries.length, q('.sample', partial).textContent, /Claude Code[^,]+49 of 370 graded/.test(q('[aria-live]', chart).textContent ?? '')]).toEqual([4, '49 of 370 graded', true]);
  };
  checkSamples();
  pickOption(q<HTMLSelectElement>('.sbs-base select', env.target), 'be_f104'); await settle(6);
  expect(q<HTMLSelectElement>('.sbs-base select', env.target).value).toBe('be_f104');
  checkSamples();

  setViewportWidth(1024, 640);
  await page(BenchCompare, '#/benchmarks/bn_3c90/compare?entries=be_f101,be_f102,be_f104,be_f106');
  const chart = q<HTMLElement>('.dots[aria-label^="AP50-95 per class"]', env.target), [first, next] = qa('li.row', chart);
  const move = (row: Element, y: number) => { row.dispatchEvent(new PointerEvent('pointermove', { pointerType: 'mouse', clientX: 260, clientY: y, bubbles: true })); flushSync(); };
  const heading = () => q('.readings .t', chart).textContent;
  move(first!, 425);
  const partial = qa('.readings .rv', chart).find((e) => q('.entry', e).textContent?.includes('Claude Code'))!;
  expect([heading(), q('.sample', partial).textContent]).toEqual(['screw', '49 of 370 graded']);
  move(next!, 425); expect(heading()).toBe('screw');
  move(next!, 428); expect(heading()).toBe(q('.nm', next!).textContent);
});

function splitGfmCells(line: string): string[] {
  const inner = line.trim().replace(/^\|/, '').replace(/\|$/, ''), cells: string[] = [];
  let cur = '';
  for (let i = 0; i < inner.length; i++) {
    const ch = inner[i]!;
    if (ch === '\\' && i + 1 < inner.length) cur += inner[++i]!;
    else if (ch === '|') { cells.push(cur.trim()); cur = ''; }
    else cur += ch;
  }
  return [...cells, cur.trim()];
}

describe('BenchCompare page, coordination & keyboard shortcuts', () => {
  it('lines up entries, deduplicates IDs, explains low-conf calibration and too-few entries', async () => {
    await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_f104', 16);
    expect([qa('.chips .chip').length, q('.cmp thead th.e-col .role')?.textContent, qa('.cmp tbody tr').length, /48 of 360 images/.test(text())]).toEqual([2, 'Baseline', 6, true]);

    await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_f101,be_f104', 16);
    expect([qa('.chips .chip .nm').map((x) => x.textContent), qa('.cmp thead th.e-col').length]).toEqual([['fasteners-s-v1', 'Claude Code (sonnet)'], 2]);

    await page(BenchCompare, '/benchmarks/bn_7a41/compare?entries=be_p201,be_p205', 24);
    const note = qa('.pair p.note').map((p) => p.textContent ?? '').find((t) => /yolo26n-pond-raw/.test(t)) ?? '';
    expect([/yolo26n-pond-raw: no detection on the unchanged images reached confidence 0\.1/.test(note), /no confidences/.test(note)]).toEqual([true, false]);

    await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_gone', 16);
    expect([q('.cmp'), Boolean(q('a[href="#/benchmarks/bn_3c90"]'))]).toEqual([null, true]);
  });

  it('retries failed benchResult, edits selection, and coordinates Escape/slots/hover/pending SSE/omissions', async () => {
    const real = hub.api.benchResult.bind(hub.api); let fail = true;
    vi.spyOn(hub.api, 'benchResult').mockImplementation(async (b, e, s) => { if (fail && e === 'be_f103') throw new ApiError(500, 'internal', 'the result file could not be read'); return real(b, e, s); });
    await withWidth(async () => {
      await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_f103', 16); expect(q('.pair')).toBeNull();
      fail = false; clickBtn(/^Retry|^Try again/); await settle(16); expect(button(/^Retry|^Try again/)).toBeUndefined();
      for (const s of speakChart('.pair > :nth-child(1)')) expect(s).toMatch(/\d/);
    });
    const go0 = vi.spyOn(router, 'go').mockImplementation(() => {});
    click(q<HTMLButtonElement>('.chip button.rm[aria-label="Remove fasteners-n-best"]'));
    expect(go0).toHaveBeenCalledWith('/benchmarks/bn_3c90/compare?entries=be_f101', { replace: true });
    pickOption(q<HTMLSelectElement>('.add select'), 'be_f102');
    expect(go0).toHaveBeenLastCalledWith('/benchmarks/bn_3c90/compare?entries=be_f101,be_f103,be_f102', { replace: true });

    env.resetSubcase();
    const entries = await hub.api.benchEntries('bn_3c90'), done = entries.filter((e) => e.status === 'done'), running = entries.find((e) => e.status === 'running' || e.status === 'queued')!;
    const cmpPath = (ids: string[]) => `/benchmarks/bn_3c90/compare?entries=${ids.join(',')}`, chips = () => qa('.chips .chip', env.target);

    env.route(BenchCompare, cmpPath([done[0]!.id, done[1]!.id]));
    const firstChip = await until(() => q<HTMLButtonElement>('button.ck', env.target), 'chips');
    click(firstChip); expect(firstChip.getAttribute('aria-pressed')).toBe('true');
    gChord.set(true); expect([pressKey(document, 'Escape').defaultPrevented, firstChip.getAttribute('aria-pressed')]).toEqual([false, 'true']); gChord.set(false);
    pressKey(document, 'Escape', { repeat: true }); expect(firstChip.getAttribute('aria-pressed')).toBe('true');
    const pop = hostEl('div'); pop.className = 'info-pop open';
    expect([pressKey(document, 'Escape').defaultPrevented, firstChip.getAttribute('aria-pressed')]).toEqual([false, 'true']);
    pop.remove(); expect([pressKey(document, 'Escape').defaultPrevented, firstChip.getAttribute('aria-pressed')]).toEqual([true, 'false']);

    const go = stubRouterGo();
    env.route(BenchCompare, cmpPath([done[0]!.id, 'missing1', 'missing2', 'missing3']));
    pickOption(await until(() => (chips().length === 1 ? q<HTMLSelectElement>('.add select', env.target) : null), 'Add picker'), done[1]!.id);
    expect([go.mock.calls.at(-1), chips().length, Boolean(q('.add select', env.target))]).toEqual([[cmpPath([done[0]!.id, done[1]!.id]), { replace: true }], 2, true]);
    goRoute(cmpPath([done[0]!.id, done[1]!.id, 'missing1', 'missing2']));
    expect([chips().length, Boolean(q('.add select', env.target))]).toEqual([2, true]);

    env.route(BenchCompare, cmpPath([done[0]!.id, done[1]!.id, done[2]!.id])); await until(() => chips().length === 3, '3 chips');
    const c0 = q('.chips .chip', env.target)!; c0.dispatchEvent(new PointerEvent('pointerenter', { bubbles: true })); flushSync();
    click(q<HTMLButtonElement>('button.rm', c0)!); pickOption(q<HTMLSelectElement>('.add select', env.target)!, done[0]!.id);
    expect([chips().length, qa('.iv li.dim', env.target).length]).toEqual([3, 0]);

    env.route(BenchCompare, cmpPath([done[0]!.id, done[1]!.id, 'be_gone']));
    const notice = await until(() => (chips().length === 2 ? q('[data-missing-entries]', env.target) : null), 'missing notice');
    expect([notice.textContent?.includes('be_gone'), notice.textContent?.includes('Omitted unavailable entry')]).toEqual([true, true]);
    expect(go).toHaveBeenCalledWith(cmpPath([done[0]!.id, done[1]!.id]), { replace: true });
    const dismiss = q<HTMLButtonElement>('button', notice)!; dismiss.focus(); click(dismiss); await Promise.resolve();
    expect([q('[data-missing-entries]', env.target), q('.chips', env.target)?.contains(document.activeElement)]).toEqual([null, true]);

    env.route(BenchCompare, cmpPath([done[0]!.id, done[1]!.id, 'be_gone', 'be_also_gone']));
    const plural = await until(() => q('[data-missing-entries]', env.target), 'plural notice');
    expect([plural.textContent?.includes('Omitted 2 unavailable entries'), q('[role="status"]', env.target)?.textContent?.includes('Omitted 2 unavailable entries')]).toEqual([true, true]);
    goRoute(cmpPath([done[1]!.id, done[2]!.id])); expect([q('[data-missing-entries]', env.target), chips().length]).toEqual([null, 2]);

    let entryCb: ((e: { from: number; to: number; traverse: boolean }) => void) | undefined;
    const realOnEntry = router.onEntry.bind(router);
    const onEntrySpy = vi.spyOn(router, 'onEntry').mockImplementation((fn) => ((entryCb = fn), realOnEntry(fn)));
    env.route(BenchCompare, cmpPath([done[0]!.id, done[1]!.id, 'be_gone']));
    await until(() => q('[data-missing-entries]', env.target)?.textContent?.includes('be_gone'), 'omission');
    entryCb?.({ from: 1, to: 0, traverse: true }); flushSync(); expect(q('[data-missing-entries]', env.target)).toBeNull();
    onEntrySpy.mockRestore();

    // Use a deterministic test-only benchEvents subscription so MockApi's pollStream resyncs/ticks and
    // MockBench.advance() cannot re-emit the still-running fixture over the injected `done` entry.
    let emitEntry: ((e: BenchEntry) => void) | undefined;
    const eventsSpy = vi.spyOn(hub.api, 'benchEvents').mockImplementation((_id, h) => {
      let open = true;
      const emit = (e: BenchEntry) => { if (open) h.entry?.(e); };
      emitEntry = emit;
      return () => { open = false; if (emitEntry === emit) emitEntry = undefined; };
    });
    const realResult = hub.api.benchResult.bind(hub.api);
    let completedRunning: BenchEntry | null = null;
    const resultSpy = vi.spyOn(hub.api, 'benchResult').mockImplementation(async (b, e, s) => {
      const doneEntry = completedRunning;
      return doneEntry && e === doneEntry.id ? { ...(await realResult(b, done[0]!.id, s)), entry: doneEntry } : realResult(b, e, s);
    });
    go.mockClear();
    env.route(BenchCompare, cmpPath([done[0]!.id, done[1]!.id, running.id]));
    const pendingNote = await until(() => (chips().length === 2 ? q('[data-pending-entries]', env.target) : null), 'pending');
    expect([pendingNote.textContent?.includes(running.name), go.mock.calls.length, q('[data-missing-entries]', env.target)]).toEqual([true, 0, null]);
    pressKey(window, 'b'); expect(go).toHaveBeenLastCalledWith(cmpPath([done[1]!.id, done[0]!.id, running.id]), { replace: true });
    pickOption(q<HTMLSelectElement>('.add select', env.target)!, done[2]!.id);
    expect([go.mock.calls.at(-1)?.[0], q('.add select', env.target)]).toEqual([cmpPath([done[1]!.id, done[0]!.id, done[2]!.id, running.id]), null]);
    click(q<HTMLButtonElement>('.chips .chip button.rm', env.target)!);
    expect(go).toHaveBeenLastCalledWith(cmpPath([done[0]!.id, done[2]!.id, running.id]), { replace: true });
    completedRunning = { ...done[0]!, id: running.id, name: running.name };
    expect(emitEntry).toBeTypeOf('function');
    emitEntry!(completedRunning);
    await until(() => chips().length === 3 && !q('[data-pending-entries]', env.target), 'pending joined');

    completedRunning = null;
    resultSpy.mockRestore();
    env.route(BenchCompare, cmpPath([done[0]!.id, running.id, 'be_gone']));
    await until(() => env.target.textContent?.includes('2 entries in this link are') && q('[data-pending-entries]', env.target)?.textContent?.includes(running.name), 'combined missing');
    eventsSpy.mockRestore();
  });

  it('pins with 1–4, rotates with B without hijacking G B, unpins on Escape, and resets the Add select', async () => {
    env.onCleanup(installShortcuts({ palette: () => {}, shortcuts: () => {} }));
    await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_f102,be_f104', 20);
    expect(text()).toContain('ran no conditions: it has no dots here.');
    const chips = () => qa<HTMLButtonElement>('.chips .chip button.ck'), bars = () => qa<HTMLElement>('.cmp .score-track > span').map((b) => b.style.width), initial = bars();
    expect([initial.length, qa<HTMLElement>('.sbs .score-track > span').map((b) => b.style.width), chips().map((b) => b.getAttribute('aria-keyshortcuts'))]).toEqual([3, initial, ['1', '2', '3']]);

    pressKey(window, '2'); expect(chips()[1]!.getAttribute('aria-pressed')).toBe('true');
    expect([pressKey(document.body, 'Escape').defaultPrevented, chips()[1]!.getAttribute('aria-pressed')]).toEqual([true, 'false']);

    pressKey(window, '3'); expect(chips()[2]!.getAttribute('aria-pressed')).toBe('true');
    const go = stubRouterGo();
    click(q<HTMLButtonElement>('.chip button.rm[aria-label="Remove Claude Code (sonnet)"]'));
    expect([chips().length, bars()]).toEqual([2, initial.slice(0, 2)]);
    pressKey(document.body, 'Escape'); expect(go).toHaveBeenLastCalledWith('/benchmarks/bn_3c90');

    goRoute('/benchmarks/bn_3c90/compare?entries=be_f101,be_f102,be_f104'); go.mockClear();
    pressKey(window, 'b'); expect([go.mock.calls.at(-1), bars()]).toEqual([['/benchmarks/bn_3c90/compare?entries=be_f102,be_f104,be_f101', { replace: true }], [initial[1], initial[2], initial[0]]]);
    pressKey(window, 'b'); expect(go).toHaveBeenLastCalledWith('/benchmarks/bn_3c90/compare?entries=be_f104,be_f101,be_f102', { replace: true });

    keyPrefs.singleKeys = false; flushSync();
    expect(chips().every((b) => b.getAttribute('aria-keyshortcuts') === null)).toBe(true);
    pressKey(window, '1'); expect(chips()[0]!.getAttribute('aria-pressed')).toBe('false');
    keyPrefs.singleKeys = true; flushSync();

    go.mockClear(); pressKey(window, 'g'); pressKey(window, 'b'); expect(go).toHaveBeenCalledWith('/benchmarks');

    go.mockClear(); await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_f102', 20);
    const sel = q<HTMLSelectElement>('select[aria-label="Add an entry to the comparison"]'), opt = [...sel.options].find((o) => o.value !== '')!;
    pickOption(sel, opt.value);
    expect([go.mock.calls.at(-1), sel.value]).toEqual([[`/benchmarks/bn_3c90/compare?entries=be_f101,be_f102,${opt.value}`, { replace: true }], '']);
  });
});

describe('Export, Markdown/CSV, and a11y', () => {
  async function verifyListExport(opts: {
    comp: Parameters<typeof env.page>[0]; route: string; filterLabel: string; query: string;
    expectedStatus: string | RegExp; menuLabel: string; csvName: string; emptyQuery: string;
    expectEmptyStatus?: string; expectNoMenuOnEmpty?: boolean; expectResetStatus?: string;
  }) {
    const dl = captureDownloads(env); await page(opts.comp, opts.route, 18);
    const status = q('[data-filter-status]', env.target), search = q<HTMLInputElement>(`input[aria-label="${opts.filterLabel}"]`, env.target);
    expect([status.getAttribute('role'), status.getAttribute('aria-live'), status.textContent]).toEqual(['status', 'polite', '']);
    typeInput(search, opts.query);
    if (typeof opts.expectedStatus === 'string') expect(status.textContent).toBe(opts.expectedStatus); else expect(status.textContent).toMatch(opts.expectedStatus);
    await clickMenuItem(env.target, opts.menuLabel, 'Export CSV'); await clickMenuItem(env.target, opts.menuLabel, 'Export JSON');
    const files = await dl.read(); expect([files.length, files[0]!.filename]).toEqual([2, opts.csvName]);

    typeInput(search, opts.emptyQuery);
    if (opts.expectEmptyStatus) expect(status.textContent).toBe(opts.expectEmptyStatus);
    if (opts.expectNoMenuOnEmpty) expect(q(`button[aria-label="${opts.menuLabel}"]`, env.target)).toBeNull();
    const clear = button('Clear filters', env.target)!; clear.focus(); click(clear); await Promise.resolve();
    expect([search.value, document.activeElement === search]).toEqual(['', true]);
    if (opts.expectResetStatus) expect(status.textContent).toBe(opts.expectResetStatus);
    return files;
  }

  it('exports filtered Benchmarks, single Benchmark leaderboard, and filtered Models with live-region and focus restoration', async () => {
    const [bCsv, bJson] = await verifyListExport({ comp: Benchmarks, route: '#/benchmarks', filterLabel: 'Filter benchmarks', query: 'Fasteners', expectedStatus: 'Showing 1 of 4 benchmarks.', menuLabel: 'Export benchmarks', csvName: 'folo-benchmarks.csv', emptyQuery: 'no-such-benchmark-xyz', expectEmptyStatus: 'Showing 0 of 4 benchmarks.', expectResetStatus: 'Showing all 4 benchmarks.' });
    expect([bCsv!.text.includes('Fasteners val'), bCsv!.text.includes('Pond fish')]).toEqual([true, false]);
    expect(JSON.parse(bJson!.text)).toMatchObject({ count: 1, benchmarks: [{ name: 'Fasteners val' }] });

    env.resetSubcase(); const dl = captureDownloads(env); await page(Benchmark, '#/benchmarks/bn_3c90', 18);
    await clickMenuItem(env.target, 'More benchmark actions', 'Export leaderboard CSV');
    await clickMenuItem(env.target, 'More benchmark actions', 'Export leaderboard JSON');
    const original = prefs.activeTheme;
    const alternate = original.mode === 'dark' ? 'contrast-dark' : 'paper';
    const palette = prefs.themesFor(original.mode).find((t) => t.id === alternate)!.color;
    try {
      prefs.useTheme(alternate);
      await clickMenuItem(env.target, 'More benchmark actions', 'Export leaderboard chart (SVG)');
    } finally {
      prefs.useTheme(original.id);
    }
    const [lbCsv, lbJson, lbChart] = await dl.read(), parsedLb = JSON.parse(lbJson!.text);
    expect(lbChart!.filename).toBe('benchmark-fasteners-val-leaderboard.svg');
    expect(lbChart!.text).toContain('Fasteners val');
    expect(lbChart!.text).toContain('mAP50–95');
    const parsed = new DOMParser().parseFromString(lbChart!.text, 'image/svg+xml');
    expect(parsed.documentElement.localName).toBe('svg');
    expect(parsed.querySelector('rect')?.getAttribute('fill')).toBe(palette.bg.panel);
    expect(parsed.querySelector('text')?.getAttribute('fill')).toBe(palette.text.primary);
    expect(parsed.querySelectorAll('g > title')).toHaveLength(parsedLb.entries.filter((e: { rank: number | null }) => e.rank !== null).slice(0, 12).length);
    const labels = [...parsed.querySelectorAll('g > text')].map((el) => el.textContent);
    for (const e of parsedLb.entries) {
      if (e.rank === null) continue;
      expect(labels).toContain(scoreText(e.score));
      expect(labels).toContain(metric(e.map50_95));
      if (e.ci95) expect(labels).toContain(e.ci95.map(metric).join('–'));
    }
    expect(labels.filter((label) => label.includes('48 of 360 images'))).toHaveLength(2);
    expect(parsed.querySelector('desc')?.textContent).toContain('48 of 360 images');
    expect([lbCsv!.filename, lbCsv!.text.includes('rank,id,name,contestant,status,score'), parsedLb.benchmark.id, parsedLb.count > 0]).toEqual(['benchmark-fasteners-val-leaderboard.csv', true, 'bn_3c90', true]);

    env.resetSubcase();
    const [mCsv, mJson] = await verifyListExport({ comp: Models, route: '#/models', filterLabel: 'Filter models', query: 'folo-n', expectedStatus: /^Showing \d+ of \d+ models\.$/, menuLabel: 'Export models', csvName: 'folo-models.csv', emptyQuery: 'no-such-model-xyz', expectNoMenuOnEmpty: true });
    const parsedM = JSON.parse(mJson!.text);
    expect([mCsv!.text.includes('group,dataset,split,ranked,mark,id,name,arch'), parsedM.count > 0, parsedM.models.every((m: { arch: string; name: string }) => `${m.name} ${m.arch}`.toLowerCase().includes('folo-n'))]).toEqual([true, true, true]);
  });

  it('exports BenchCompare, enforces WCAG 2.5.3 labels, SideBySide copy/CSV, phone shortcuts, adder/picker focus, and DotRows Escape scoping', async () => {
    const dl = captureDownloads(env); stubRouterGo();
    const [e0, e1, e2, e3] = (await hub.api.benchEntries('bn_3c90')).filter((e) => e.status === 'done' && e.score);
    await page(BenchCompare, `#/benchmarks/bn_3c90/compare?entries=${e0!.id},${e1!.id},${e2!.id}`, 18);
    expect([qa('table.cmp thead th[scope="col"]', env.target).length, qa('table.cmp tbody th[scope="row"]', env.target).length >= 6]).toEqual([4, true]);

    const bench = await hub.api.bench('bn_3c90'), labels = entryLabels([e0!, e1!, e2!], [e0!, e1!, e2!].map((e) => e.fingerprint !== bench.fingerprint));
    const [e1Label, e2Label] = [labels.get(e1!.id)!, labels.get(e2!.id)!];
    const swapBtn = q<HTMLButtonElement>(`button.swap[aria-label="Make baseline: ${e1Label}"]`, env.target);
    swapBtn.focus(); click(swapBtn); await Promise.resolve();
    expect([q('table.cmp', env.target)?.contains(document.activeElement), q('.sr-only[role="status"]', env.target)?.textContent?.includes(`Baseline set to ${e1Label}`)]).toEqual([true, true]);

    await clickMenuItem(env.target, 'Export comparison', 'Export CSV'); await clickMenuItem(env.target, 'Export comparison', 'Export JSON');
    const [cCsv, cJson] = await dl.read(), parsedCmp = JSON.parse(cJson!.text);
    expect([cCsv!.filename, cCsv!.text.includes(`${e1Label} (baseline)`), parsedCmp.baseline_id, parsedCmp.entries.length]).toEqual(['benchmark-fasteners-val-compare.csv', true, e1!.id, 3]);

    const rmBtn = q<HTMLButtonElement>(`button.rm[aria-label="Remove ${e2Label}"]`, env.target);
    rmBtn.focus(); click(rmBtn); await Promise.resolve();
    expect([document.activeElement?.classList.contains('ck'), q('.sr-only[role="status"]', env.target)?.textContent?.includes(`Removed ${e2Label}`)]).toEqual([true, true]);

    await page(BenchCompare, `#/benchmarks/bn_3c90/compare?entries=${e0!.id},${e1!.id},${e2!.id}`, 18);
    const adder = q<HTMLSelectElement>('select[aria-label="Add an entry to the comparison"]', env.target);
    adder.focus(); pickOption(adder, e3!.id); await Promise.resolve();
    expect([q('select[aria-label="Add an entry to the comparison"]', env.target), document.activeElement?.getAttribute('data-entry-id'), q('.sr-only[role="status"]', env.target)?.textContent?.includes(`Added ${e3!.name} to comparison.`)]).toEqual([null, e3!.id, true]);

    const baseSelect = q<HTMLSelectElement>('.sbs-base select', env.target), baseLabels = [...baseSelect.options].map((o) => o.textContent);
    expect([baseLabels.some((l) => l?.includes('fasteners-s-v1 · earlier version')), baseLabels.some((l) => l?.includes('fasteners-s-v1 · score')), new Set(baseLabels).size === baseLabels.length, baseSelect.value]).toEqual([true, true, true, e0!.id]);
    pickOption(baseSelect, e2!.id); await Promise.resolve();
    expect([baseSelect.value, q('.sr-only[role="status"]', env.target)?.textContent?.includes(`Baseline set to ${e2!.name}.`)]).toEqual([e2!.id, true]);

    await settle(6);
    const firstPin = q<HTMLButtonElement>('button.ck', env.target); click(firstPin);
    const dots = q('.dots[role="group"]', env.target), firstDotRow = q('li.row', dots), scrollSpy = vi.fn();
    firstDotRow.scrollIntoView = scrollSpy; dots.focus(); pressKey(dots, 'ArrowDown');
    expect(firstDotRow.classList.contains('on')).toBe(true); expect(scrollSpy).toHaveBeenCalledWith({ block: 'nearest' });
    expect([pressKey(dots, 'Escape').defaultPrevented, firstDotRow.classList.contains('on'), firstPin.getAttribute('aria-pressed')]).toEqual([true, false, 'true']);
    expect([pressKey(dots, 'Escape').defaultPrevented, firstPin.getAttribute('aria-pressed')]).toEqual([true, 'false']);
    click(firstDotRow); firstDotRow.dispatchEvent(new PointerEvent('pointerleave', { pointerType: 'touch' })); flushSync();
    expect([q('.readout .t', dots).textContent, qa('.readout .rv', dots).length]).toEqual([q('.nm', firstDotRow).textContent, qa('.chips .chip', env.target).length]);

    setViewportWidth(390);
    await page(BenchCompare, `#/benchmarks/bn_3c90/compare?entries=${e0!.id},${e1!.id}`, 18);
    expect(q('[role="menu"]', env.target)).toBeNull();
    pressKey(window, '1'); expect(q<HTMLButtonElement>('button.ck', env.target).getAttribute('aria-pressed')).toBe('true');
    pressKey(document, 'Escape'); expect(q<HTMLButtonElement>('button.ck', env.target).getAttribute('aria-pressed')).toBe('false');

    env.resetSubcase();
    const dl2 = captureDownloads(env), { written } = stubClipboard(env), b2 = await hub.api.bench('bn_3c90');
    const [d0, d1, d2] = (await hub.api.benchEntries('bn_3c90')).filter((e) => e.status === 'done' && e.score);
    await page(BenchCompare, `/benchmarks/bn_3c90/compare?entries=${d0!.id},${d1!.id},${d2!.id}`, 20);
    const copyBtn = env.target.querySelector<HTMLButtonElement>('[data-compare-copy-md]')!;
    copyBtn.click(); await waitUntil(() => written.length > 0 && copyBtn.textContent?.trim() === 'Copied', 'clipboard write');
    expect([written[0]?.includes('## Score & axes'), written[0]?.includes('## Stress conditions (accuracy kept)')]).toEqual([true, true]);
    env.target.querySelector<HTMLButtonElement>('[data-compare-download-csv]')!.click(); await waitUntil(() => dl2.raw.length > 0, 'CSV download');
    const [csv] = await dl2.read(), dLabels = entryLabels([d0!, d1!, d2!], [d0!, d1!, d2!].map((e) => e.fingerprint !== b2.fingerprint));
    expect([csv!.filename, csv!.text.includes('Score,'), csv!.text.includes('Condition · '), csv!.text.includes(`${dLabels.get(d0!.id)!} (baseline)`), csv!.text.includes(dLabels.get(d1!.id)!)]).toEqual(['benchmark-fasteners-val-compare.csv', true, true, true, true]);
  });

  it('matches rounding boundaries, GFM escaping, stale deltas, Benchmark Escape, and colliding-name disambiguation', async () => {
    const bench = (await hub.api.bench('bn_3c90')) as Bench, entries = await hub.api.benchEntries('bn_3c90');
    const staleEntry = entries.find((e) => e.fingerprint !== bench.fingerprint)!, [a, b] = entries.filter((e) => e.status === 'done' && e.score && e.fingerprint === bench.fingerprint);

    const reordered: BenchEntry = { ...a!, score: { ...a!.score!, axes: [...a!.score!.axes].reverse() } };
    const lb = leaderboardExport(bench, [reordered, staleEntry]).json as { entries: Array<{ rank: number | null; earlier_version: boolean; axes: Record<string, number | null> }> };
    expect([lb.entries[0]!.rank, lb.entries[0]!.axes.accuracy, lb.entries[1]!.earlier_version, lb.entries[1]!.rank]).toEqual([1, a!.score!.axes.find((x) => x.axis === 'accuracy')!.value, true, null]);

    type CmpJson = { measures: Array<{ values: Array<{ delta: number | null; delta_printed: string | null }> }>; conditions: Array<{ values: Array<{ delta_printed: string | null }> }> };
    const cmp = compareExport(bench, [a!, b!], [{ key: 'robustness', label: 'Robustness', values: [0.684, 0.676], fmt: (v) => v.toFixed(2), d: 2 }, { key: 'calibration', label: 'Calibration', values: [0.686, 0.684], fmt: (v) => v.toFixed(2), d: 2 }], [false, false], () => new Set(), [], [undefined, undefined]).json as CmpJson;
    expect(cmp.measures[0]!.values[1]!).toMatchObject({ delta: 0, delta_printed: diffAsPrinted(0.676, 0.684, 2) });
    expect(cmp.measures[1]!.values[1]!).toMatchObject({ delta: -0.01, delta_printed: diffAsPrinted(0.684, 0.686, 2) });
    const stale = compareExport(bench, [a!, b!], [{ key: 'robustness', label: 'Robustness', values: [0.8, 0.7], fmt: (v) => v.toFixed(2), d: 2 }], [false, true], () => new Set(), [], [undefined, undefined]).json as CmpJson;
    expect(stale.measures[0]!.values[1]!).toMatchObject({ delta: null, delta_printed: null });

    const e0: BenchEntry = { ...a!, name: 'foo\\|bar \\' }, e1: BenchEntry = { ...b!, name: '`cand` A &amp; B [v2](https://x) *b*' };
    const rows = [{ key: 'score', label: 'Score', values: [72.4, 78.9], fmt: (v: number) => v.toFixed(1), d: 1 }, { key: 'accuracy', label: 'Accuracy · mAP50-95', values: [0.612, 0.654], fmt: (v: number) => v.toFixed(3), d: 3 }, { key: 'robustness', label: 'Robustness', values: [0.8, Number.NaN], fmt: (v: number) => v.toFixed(2), d: 2 }];
    const conditions = [{ key: 'blur', name: 'Motion blur', values: [0.78, 0.86] }, { key: 'low_light', name: 'Low light', values: [0.82, null] }];
    const bestFn = (_k: string, vals: (number | null)[]) => (vals[1]! > vals[0]! ? new Set([1]) : new Set<number>());
    const payload = compareExport(bench, [e0, e1], rows, [false, false], bestFn, [{ text: 'cand ran 1 of 2 conditions.' }], [undefined, undefined], conditions), pJson = payload.json as CmpJson;
    expect([payload.rows.length, payload.rows[0], payload.rows[3], payload.rows[4], pJson.conditions.length, pJson.conditions[0]!.values[1]!.delta_printed, pJson.conditions[1]!.values[1]!.delta_printed]).toEqual([5, ['Score', 72.4, 78.9, 6.5], ['Condition · Motion blur', 0.78, 0.86, 0.08], ['Condition · Low light', 0.82, null, null], 2, '+8 pp', null]);

    const md = compareMarkdown(bench, [e0, e1], rows, [false, false], bestFn, [{ text: 'cand ran 1 of 2 conditions.' }], conditions);
    const tableLines = md.split('\n').filter((l) => l.startsWith('|'));
    expect(tableLines.length).toBeGreaterThanOrEqual(8);
    for (const line of tableLines) expect(splitGfmCells(line)).toHaveLength(4);
    const headerCells = splitGfmCells(tableLines[0]!);
    expect([headerCells[1], headerCells[2], tableLines[0]!.includes('foo\\\\\\|bar \\\\ (baseline)'), tableLines[0]!.includes('\\`cand\\` A \\&amp; B \\[v2\\](https://x) \\*b\\*')]).toEqual(['foo\\|bar \\ (baseline)', '`cand` A &amp; B [v2](https://x) *b*', true, true]);
    for (const s of [`# Benchmark comparison: ${bench.name}`, '| Score | 72.4 | **78.9** | +6.5 |', '| Robustness | 0.80 | — | — |', '## Stress conditions (accuracy kept)', '| Motion blur | 78% | 86% | +8 pp |', '| Low light | 82% | — | — |']) expect(md).toContain(s);
    const staleMd = compareMarkdown(bench, [e0, e1], rows, [false, true], () => new Set(), [], conditions);
    expect([staleMd.includes('| Score | 72.4 | 78.9 | — |'), staleMd.includes('| Motion blur | 78% | 86% | — |')]).toEqual([true, true]);

    await page(Benchmark, '#/benchmarks/bn_3c90', 18); expect(pressKey(document, 'Escape').defaultPrevented).toBe(false);
    const boxes = qa<HTMLInputElement>('table.board tbody input[type="checkbox"]', env.target);
    click(boxes[0]!); click(boxes[1]!); expect(q('button[aria-label="Clear selection"]', env.target)).not.toBeNull();
    gChord.set(true); expect([pressKey(boxes[1]!, 'Escape').defaultPrevented, Boolean(q('button[aria-label="Clear selection"]', env.target))]).toEqual([false, true]); gChord.set(false);
    const pop = hostEl('div'); pop.className = 'info-pop open';
    expect([pressKey(boxes[1]!, 'Escape').defaultPrevented, Boolean(q('button[aria-label="Clear selection"]', env.target))]).toEqual([false, true]); pop.remove();

    boxes[1]!.focus(); expect([pressKey(boxes[1]!, 'Escape').defaultPrevented, q('button[aria-label="Clear selection"]', env.target)]).toEqual([true, null]);
    click(boxes[0]!); click(boxes[1]!);
    const clearBtn = q<HTMLButtonElement>('button[aria-label="Clear selection"]', env.target), h1 = q('h1[data-route-focus]', env.target);
    expect(h1).not.toBeNull(); clearBtn.focus(); expect(pressKey(clearBtn, 'Escape').defaultPrevented).toBe(true);
    await Promise.resolve(); expect([q('button[aria-label="Clear selection"]', env.target), document.activeElement === h1]).toEqual([null, true]);

    const mk = (id: string, name: string, total: number): BenchEntry => ({ id, name, score: { total, axes: [], partial: false } }) as unknown as BenchEntry;
    const uLabels = entryLabels([mk('be_1', 'dup', 82.41), mk('be_2', 'dup', 82.44), mk('be_3', 'dup', 79.1), mk('be_4', 'solo', 90.0)], [false, false, true, false]);
    expect(['be_1', 'be_2', 'be_3', 'be_4'].map((id) => uLabels.get(id))).toEqual(['dup · score 82.4 (be_1)', 'dup · score 82.4 (be_2)', 'dup · earlier version · score 79.1', 'solo']);

    await page(BenchCompare, '#/benchmarks/bn_3c90/compare?entries=be_f101,be_f100,be_f102', 18);
    const pinLabels = qa<HTMLButtonElement>('.chips .chip button.ck', env.target).map((x) => x.getAttribute('aria-label') ?? x.textContent?.trim());
    expect([qa('.score-track').length, new Set(pinLabels).size, new Set(qa('.chips .chip a.act', env.target).map((x) => x.getAttribute('aria-label'))).size, new Set(qa('.chips .chip button.rm', env.target).map((x) => x.getAttribute('aria-label'))).size, qa('table.cmp button.swap', env.target).some((x) => x.getAttribute('aria-label')?.startsWith('Make baseline: fasteners-s-v1 · earlier version')), pinLabels[0]?.startsWith('fasteners-s-v1 · score '), pinLabels[1]?.startsWith('fasteners-s-v1 · earlier version')]).toEqual([0, 3, 3, 3, true, true, true]);

    const dots = q('.dots[role="group"]', env.target); dots.focus(); pressKey(dots, 'ArrowDown');
    expect([q('[aria-live]', dots)?.textContent?.includes('fasteners-s-v1 · score '), q('[aria-live]', dots)?.textContent?.includes('fasteners-s-v1 · earlier version')]).toEqual([true, true]);

    const origEntries = hub.api.benchEntries.bind(hub.api);
    vi.spyOn(hub.api, 'benchEntries').mockImplementation(async (id, s) => (await origEntries(id, s)).map((e) => (e.id === 'be_f102' ? { ...e, name: 'fasteners-s-v1', map50_95: 0.3, ci95: [0.25, 0.35] as [number, number] } : e)));
    await page(BenchCompare, '#/benchmarks/bn_3c90/compare?entries=be_f101,be_f102', 18);
    expect((q('.verdict', env.target)?.textContent?.match(/fasteners-s-v1 · score /g) ?? []).length).toBe(2);

    // Add entry… picker, addEntry announcement, pending note, noRobust/noCal notes, and failedResult disambiguate duplicates
    env.resetSubcase();
    stubRouterGo();
    const realEntries2 = hub.api.benchEntries.bind(hub.api), realResult2 = hub.api.benchResult.bind(hub.api);
    vi.spyOn(hub.api, 'benchEntries').mockImplementation(async (id, s) =>
      (await realEntries2(id, s)).map((e) => (e.id === 'be_f108' ? { ...e, name: 'fasteners-s-v1' } : e)),
    );
    await page(BenchCompare, '#/benchmarks/bn_3c90/compare?entries=be_f102,be_f103,be_f108', 20);
    const addOpts = [...q<HTMLSelectElement>('select[aria-label="Add an entry to the comparison"]', env.target).options].map((o) => o.textContent);
    expect(addOpts.some((t) => t?.startsWith('fasteners-s-v1 · be_f100 · score '))).toBe(true);
    expect(addOpts.some((t) => t?.startsWith('fasteners-s-v1 · be_f101 · score '))).toBe(true);
    expect(q('[data-pending-entries]', env.target)?.textContent).toContain('Waiting for fasteners-s-v1 · be_f108 to finish');

    await page(BenchCompare, '#/benchmarks/bn_3c90/compare?entries=be_f101,be_f102', 20);
    pickOption(q<HTMLSelectElement>('select[aria-label="Add an entry to the comparison"]', env.target), 'be_f100');
    expect(q('.sr-only[role="status"]', env.target)?.textContent).toMatch(/Added fasteners-s-v1 · earlier version .* to comparison\./);

    vi.spyOn(hub.api, 'benchResult').mockImplementation(async (b, eid, s) => {
      const r = await realResult2(b, eid, s);
      return eid === 'be_f100' ? { ...r, robustness: null, calibration: null } : r;
    });
    await page(BenchCompare, '#/benchmarks/bn_3c90/compare?entries=be_f101,be_f100', 20);
    const notes = qa('p.note', env.target).map((p) => p.textContent ?? '');
    expect(notes.some((t) => /fasteners-s-v1 · earlier version .* ran no conditions/.test(t))).toBe(true);
    expect(notes.some((t) => /fasteners-s-v1 · earlier version .*: .*, not measured\./.test(t))).toBe(true);

    vi.spyOn(hub.api, 'benchResult').mockImplementation(async (b, eid, s) => {
      if (eid === 'be_f100') throw new ApiError(500, 'internal', 'boom');
      return realResult2(b, eid, s);
    });
    await page(BenchCompare, '#/benchmarks/bn_3c90/compare?entries=be_f101,be_f100', 20);
    expect(env.target.textContent).toMatch(/Could not load the result of fasteners-s-v1 · earlier version/);
  });

  it('shows unscored intervals without treating single-point AP as a comparable result', async () => {
    const entries = hub.api.benchEntries.bind(hub.api);
    vi.spyOn(hub.api, 'benchEntries').mockImplementation(async (id, s) => (await entries(id, s)).map((e) => (e.id === 'be_f102' ? { ...e, scored: false, map50_95: 0.99, ci95: [0.98, 1] as [number, number] } : e)));
    await page(BenchCompare, '#/benchmarks/bn_3c90/compare?entries=be_f101,be_f102', 18);
    const row = qa('table.cmp tbody tr', env.target).find((x) => x.textContent?.includes('Accuracy'));
    expect([qa('.iv-plot', env.target).length, q('.verdict', env.target).textContent, Boolean(row), qa('.best, .dd', row!).length]).toEqual([2, '', true, 0]);
  });
});

describe('CompareCli & buildBenchCompareCli', () => {
  const BASE = { benchId: 'bn_3c90', baselineId: 'be_a1', candidateId: 'be_b2' };

  it.each<[string, Parameters<typeof buildBenchCompareCli>[0], { line: string; argv?: string[]; error?: RegExp | null }]>([
    ['default table', BASE, { argv: ['bench', 'compare', 'bn_3c90', 'be_a1', 'be_b2'], line: 'folo bench compare bn_3c90 be_a1 be_b2' }],
    ['markdown + failOnRegression', { ...BASE, format: 'markdown', failOnRegression: true }, { argv: ['bench', 'compare', 'bn_3c90', 'be_a1', 'be_b2', '--format', 'markdown', '--fail-on-regression'], line: 'folo bench compare bn_3c90 be_a1 be_b2 --format markdown --fail-on-regression' }],
    ['csv + negative minDelta with =', { ...BASE, format: 'csv', failOnRegression: true, minDelta: '-0.5' }, { argv: ['bench', 'compare', 'bn_3c90', 'be_a1', 'be_b2', '--format', 'csv', '--fail-on-regression', '--min-delta=-0.5'], line: 'folo bench compare bn_3c90 be_a1 be_b2 --format csv --fail-on-regression --min-delta=-0.5' }],
    ['positive minDelta as two tokens', { ...BASE, failOnRegression: true, minDelta: '1.25' }, { line: 'folo bench compare bn_3c90 be_a1 be_b2 --fail-on-regression --min-delta 1.25' }],
    ['quotes unsafe chars for PowerShell', { benchId: "bn O'Brien", baselineId: 'be$1', candidateId: 'be;2', failOnRegression: true, minDelta: '0.25' }, { line: "folo bench compare 'bn O''Brien' 'be$1' 'be;2' --fail-on-regression --min-delta 0.25" }],
    ['guards dash-prefixed positionals with --', { benchId: '-bn', baselineId: 'be_1', candidateId: 'be_2', format: 'markdown', serverUrl: 'http://gpu-box:7878' }, { argv: ['bench', 'compare', '--format', 'markdown', '--server', 'http://gpu-box:7878', '--', '-bn', 'be_1', 'be_2'], line: 'folo bench compare --format markdown --server http://gpu-box:7878 -- -bn be_1 be_2' }],
    ['rejects non-finite minDelta', { benchId: 'bn_1', baselineId: 'be_1', candidateId: 'be_2', failOnRegression: true, minDelta: 'nope' }, { line: '', error: /finite/i }],
    ['ignores stale minDelta when gate is off', { benchId: 'bn_1', baselineId: 'be_1', candidateId: 'be_2', failOnRegression: false, minDelta: 'nope' }, { line: 'folo bench compare bn_1 be_1 be_2' }],
  ])('builds CLI command: %s', (_label, input, expected) => {
    const out = buildBenchCompareCli(input);
    if (expected.error) expect(out.minDeltaError).toMatch(expected.error);
    else { expect([out.minDeltaError, out.line]).toEqual([null, expected.line]); if (expected.argv) expect(out.argv).toEqual(expected.argv); }
  });

  it('normalizes -0 and wires CompareCli inside BenchCompare', async () => {
    expect(parseMinDelta('-0')).toEqual({ value: 0, error: null });
    const [e0, e1, e2] = (await hub.api.benchEntries('bn_3c90')).filter((e) => e.status === 'done' && e.score);
    await page(BenchCompare, `/benchmarks/bn_3c90/compare?entries=${e0!.id},${e1!.id},${e2!.id}`, 20);

    const toggle = env.target.querySelector<HTMLButtonElement>('[data-compare-cli-toggle]')!;
    expect(toggle.getAttribute('aria-expanded')).toBe('false'); click(toggle); expect(toggle.getAttribute('aria-expanded')).toBe('true');

    const root = env.target.querySelector<HTMLElement>('[data-bench-compare-cli]')!, cmdText = () => root.querySelector('code')?.textContent?.trim() ?? '';
    expect(cmdText()).toBe(`folo bench compare bn_3c90 ${e0!.id} ${e1!.id} --fail-on-regression`);
    pickOption(root.querySelector<HTMLSelectElement>('select')!, e2!.id);
    expect(cmdText()).toBe(`folo bench compare bn_3c90 ${e0!.id} ${e2!.id} --fail-on-regression`);

    click(radio(/^Markdown$/, root)!);
    const deltaInput = root.querySelector<HTMLInputElement>('[data-compare-cli-min-delta]')!; typeInput(deltaInput, '-0.5');
    const expectedMd = `folo bench compare bn_3c90 ${e0!.id} ${e2!.id} --format markdown --fail-on-regression --min-delta=-0.5`;
    expect(cmdText()).toBe(expectedMd);

    const { writeText } = stubClipboard(env);
    root.querySelector<HTMLButtonElement>('button[aria-label="Copy command"]')!.click(); await Promise.resolve();
    expect(writeText).toHaveBeenCalledWith(expectedMd);

    typeInput(deltaInput, 'abc');
    expect([/finite/i.test(root.querySelector('[role="alert"]')?.textContent ?? ''), root.querySelector('code')]).toEqual([true, null]);

    const failBox = root.querySelector<HTMLInputElement>('[data-compare-cli-fail]')!;
    failBox.checked = false; failBox.dispatchEvent(new Event('change', { bubbles: true })); flushSync();
    expect([root.querySelector('[role="alert"]'), cmdText()]).toEqual([null, `folo bench compare bn_3c90 ${e0!.id} ${e2!.id} --format markdown`]);

    const swapButtons = [...env.target.querySelectorAll<HTMLButtonElement>('button.swap')];
    click(swapButtons.find((b) => b.getAttribute('aria-label')?.includes(e2!.name)) ?? swapButtons.at(-1)!);
    expect([cmdText().includes(`${e2!.id} ${e2!.id}`), /^folo bench compare bn_3c90 be_\w+ be_\w+ --format markdown$/.test(cmdText())]).toEqual([false, true]);

    const prevServer = prefs.serverUrl; env.onCleanup(() => (prefs.serverUrl = prevServer));
    prefs.serverUrl = 'http://gpu-box:7878'; flushSync(); await settle(1);
    expect([cmdText().includes('--server http://gpu-box:7878'), root.textContent?.includes('FOLO_TOKEN')]).toEqual([true, true]);
  });
});
