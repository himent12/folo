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
import { buildBenchCompareCli, entryLabels, parseMinDelta } from './compare/SideBySide';
import { compareExport, compareMarkdown, leaderboardExport } from './export';
import { scoreText } from './words';
import {
  button, captureDownloads, click, clickBtn, clickMenuItem, goRoute, pickOption, pressKey,
  q, qa, radio, settle, speakChart, stubClipboard, stubRouterGo, text, typeInput, useBenchDom, waitUntil, withWidth,
} from './testHelpers';

const env = useBenchDom();
const page = (comp: Parameters<typeof env.page>[0], path: string, rounds = 20) => env.page(comp, path, rounds);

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

describe('BenchCompare page, DotRows, coordination & keyboard shortcuts', () => {
  it('offsets close dots, preserves partial counts on phone/laptop DotRows, and lines up/dedupes entries', async () => {
    expect([dotOffsets([0, 1], [0.49, 0.45, 0.51, 0.49], 100), dotOffsets([0, 1], [0.49, 0.45, 0.51, null], 400)]).toEqual([[-18, -6, 6, 18], [-6, 0, 6, 0]]);
    setViewportWidth(320, 640);
    await page(BenchCompare, '#/benchmarks/bn_3c90/compare?entries=be_f101,be_f102,be_f104,be_f106');
    const checkSamples = () => {
      const chart = q('.dots[aria-label^="AP50-95 per class"]', env.target), row = q('li.row', chart);
      click(row);
      const partial = qa('.readout .rv', row).find((e) => q('.entry', e).textContent?.includes('Claude Code'))!;
      expect([q('.sub', row).textContent, q('.sample', partial).textContent]).toEqual(['49–370 graded', '49 of 370 graded']);
    };
    checkSamples(); pickOption(q<HTMLSelectElement>('.sbs-base select', env.target), 'be_f104'); await settle(6); checkSamples();
  });

  it('lines up and dedupes entries, shows calibration absence, and handles missing pairs', async () => {
    setViewportWidth(1024, 640);
    await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_f101,be_f104', 16);
    expect([qa('.chips .chip .nm').map((x) => x.textContent), q('.cmp thead th.e-col .role')?.textContent, /48 of 360 images/.test(text())]).toEqual([['fasteners-s-v1', 'Claude Code (sonnet)'], 'Baseline', true]);

    await page(BenchCompare, '/benchmarks/bn_7a41/compare?entries=be_p201,be_p205', 24);
    expect(qa('.pair p.note').some((p) => /yolo26n-pond-raw: no detection on the unchanged images reached confidence 0\.1/.test(p.textContent ?? ''))).toBe(true);
    await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_gone', 16);
    expect([q('.cmp'), Boolean(q('a[href="#/benchmarks/bn_3c90"]'))]).toEqual([null, true]);
  });

  it('retries failed benchResult, handles omissions, pending SSE joins, Escape, 1–4 pin, B rotate, and G B chord', async () => {
    const real = hub.api.benchResult.bind(hub.api); let fail = true;
    vi.spyOn(hub.api, 'benchResult').mockImplementation(async (b, e, s) => { if (fail && e === 'be_f103') throw new ApiError(500, 'internal', 'boom'); return real(b, e, s); });
    await withWidth(async () => {
      await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_f103', 16); expect(q('.pair')).toBeNull();
      fail = false; clickBtn(/^Retry|^Try again/); await settle(16);
      for (const s of speakChart('.pair > :nth-child(1)')) expect(s).toMatch(/\d/);
    });

    env.resetSubcase();
    const entries = await hub.api.benchEntries('bn_3c90'), done = entries.filter((e) => e.status === 'done'), running = entries.find((e) => e.status === 'running' || e.status === 'queued')!;
    const cmpPath = (ids: string[]) => `/benchmarks/bn_3c90/compare?entries=${ids.join(',')}`, chips = () => qa('.chips .chip', env.target), go = stubRouterGo();

    env.route(BenchCompare, cmpPath([done[0]!.id, done[1]!.id, 'be_gone']));
    const notice = await until(() => (chips().length === 2 ? q('[data-missing-entries]', env.target) : null), 'missing notice');
    expect([notice.textContent?.includes('be_gone'), go.mock.calls.at(-1)]).toEqual([true, [cmpPath([done[0]!.id, done[1]!.id]), { replace: true }]]);
    click(q<HTMLButtonElement>('button', notice)!); expect(q('[data-missing-entries]', env.target)).toBeNull();

    let emitEntry: ((e: BenchEntry) => void) | undefined, completedRunning: BenchEntry | null = null;
    vi.spyOn(hub.api, 'benchEvents').mockImplementation((_id, h) => { emitEntry = (e) => h.entry?.(e); return () => {}; });
    const realRes = hub.api.benchResult.bind(hub.api);
    vi.spyOn(hub.api, 'benchResult').mockImplementation(async (b, e, s) => (completedRunning && e === completedRunning.id ? { ...(await realRes(b, done[0]!.id, s)), entry: completedRunning } : realRes(b, e, s)));
    env.route(BenchCompare, cmpPath([done[0]!.id, done[1]!.id, running.id]));
    await until(() => chips().length === 2 && q('[data-pending-entries]', env.target)?.textContent?.includes(running.name), 'pending');
    completedRunning = { ...done[0]!, id: running.id, name: running.name }; emitEntry!(completedRunning);
    await until(() => chips().length === 3 && !q('[data-pending-entries]', env.target), 'pending joined');
  });

  it('supports Escape, 1–4 pin, B rotate, and G B chord shortcuts on BenchCompare', async () => {
    env.onCleanup(installShortcuts({ palette: () => {}, shortcuts: () => {} }));
    await page(BenchCompare, '/benchmarks/bn_3c90/compare?entries=be_f101,be_f102,be_f104', 20);
    const pinBtns = () => qa<HTMLButtonElement>('.chips .chip button.ck', env.target), go2 = stubRouterGo();
    pressKey(window, '2'); expect(pinBtns()[1]!.getAttribute('aria-pressed')).toBe('true');
    pressKey(window, 'g'); expect(gChord.get()).toBe(true);
    pressKey(document, 'Escape'); expect([gChord.get(), pinBtns()[1]!.getAttribute('aria-pressed')]).toEqual([false, 'true']);
    const pop = hostEl('div'); pop.className = 'info-pop open'; expect(pressKey(document, 'Escape').defaultPrevented).toBe(false); pop.remove();
    expect([pressKey(document.body, 'Escape').defaultPrevented, pinBtns()[1]!.getAttribute('aria-pressed')]).toEqual([true, 'false']);
    pressKey(window, 'b'); expect(go2).toHaveBeenLastCalledWith('/benchmarks/bn_3c90/compare?entries=be_f102,be_f104,be_f101', { replace: true });
    keyPrefs.singleKeys = false; flushSync(); pressKey(window, '1'); expect(pinBtns()[0]!.getAttribute('aria-pressed')).toBe('false'); keyPrefs.singleKeys = true; flushSync();
    go2.mockClear(); pressKey(window, 'g'); pressKey(window, 'b'); expect(go2).toHaveBeenCalledWith('/benchmarks');
  });
});

describe('Export, Markdown/CSV, disambiguation, and CompareCli', () => {
  it('exports filtered Benchmarks and Benchmark leaderboard (CSV/JSON/SVG)', async () => {
    const dl = captureDownloads(env); await page(Benchmarks, '#/benchmarks', 18);
    const search = q<HTMLInputElement>('input[aria-label="Filter benchmarks"]', env.target);
    typeInput(search, 'Fasteners'); expect(q('[data-filter-status]', env.target).textContent).toBe('Showing 1 of 4 benchmarks.');
    await clickMenuItem(env.target, 'Export benchmarks', 'Export CSV'); await clickMenuItem(env.target, 'Export benchmarks', 'Export JSON');
    const [bCsv, bJson] = await dl.read();
    expect([bCsv!.filename, bCsv!.text.includes('Fasteners val'), JSON.parse(bJson!.text).count]).toEqual(['folo-benchmarks.csv', true, 1]);
    typeInput(search, 'no-such-xyz'); click(button('Clear filters', env.target)!); await Promise.resolve();
    expect([search.value, document.activeElement === search]).toEqual(['', true]);

    env.resetSubcase(); const dl2 = captureDownloads(env); await page(Benchmark, '#/benchmarks/bn_3c90', 18);
    await clickMenuItem(env.target, 'More benchmark actions', 'Export leaderboard CSV');
    await clickMenuItem(env.target, 'More benchmark actions', 'Export leaderboard JSON');
    const origTheme = prefs.activeTheme, alt = origTheme.mode === 'dark' ? 'contrast-dark' : 'paper';
    const pal = prefs.themesFor(origTheme.mode).find((t) => t.id === alt)!.color;
    try { prefs.useTheme(alt); await clickMenuItem(env.target, 'More benchmark actions', 'Export leaderboard chart (SVG)'); } finally { prefs.useTheme(origTheme.id); }
    const [lbCsv, lbJson, lbSvg] = await dl2.read(), parsedLb = JSON.parse(lbJson!.text), svgDoc = new DOMParser().parseFromString(lbSvg!.text, 'image/svg+xml');
    expect([lbCsv!.filename, lbSvg!.filename, svgDoc.documentElement.localName, svgDoc.querySelector('rect')?.getAttribute('fill'), parsedLb.benchmark.id]).toEqual(['benchmark-fasteners-val-leaderboard.csv', 'benchmark-fasteners-val-leaderboard.svg', 'svg', pal.bg.panel, 'bn_3c90']);
  });

  it('exports Models CSV and BenchCompare Markdown/CSV', async () => {
    const dl3 = captureDownloads(env); await page(Models, '#/models', 18);
    typeInput(q<HTMLInputElement>('input[aria-label="Filter models"]', env.target), 'folo-n');
    await clickMenuItem(env.target, 'Export models', 'Export CSV');
    expect((await dl3.read())[0]!.filename).toBe('folo-models.csv');

    env.resetSubcase(); const dl4 = captureDownloads(env), { written } = stubClipboard(env); stubRouterGo();
    const [e0, e1, e2] = (await hub.api.benchEntries('bn_3c90')).filter((e) => e.status === 'done' && e.score);
    await page(BenchCompare, `#/benchmarks/bn_3c90/compare?entries=${e0!.id},${e1!.id},${e2!.id}`, 18);
    q<HTMLButtonElement>('[data-compare-copy-md]', env.target).click();
    await waitUntil(() => written.length > 0, 'md copied');
    expect([written[0]?.includes('## Score & axes'), written[0]?.includes('## Stress conditions (accuracy kept)')]).toEqual([true, true]);
    q<HTMLButtonElement>('[data-compare-download-csv]', env.target).click(); await waitUntil(() => dl4.raw.length > 0, 'csv dl');
    expect((await dl4.read())[0]!.filename).toBe('benchmark-fasteners-val-compare.csv');
  });

  it('handles GFM escaping, stale/unscored deltas, duplicate labels, Benchmark Escape, and CompareCli', async () => {
    const bench = (await hub.api.bench('bn_3c90')) as Bench, entries = await hub.api.benchEntries('bn_3c90');
    const staleEntry = entries.find((e) => e.fingerprint !== bench.fingerprint)!, [a, b] = entries.filter((e) => e.status === 'done' && e.score && e.fingerprint === bench.fingerprint);
    const lb = leaderboardExport(bench, [a!, staleEntry]).json as { entries: Array<{ rank: number | null; earlier_version: boolean }> };
    expect([lb.entries[0]!.rank, lb.entries[1]!.earlier_version, lb.entries[1]!.rank]).toEqual([1, true, null]);

    const e0: BenchEntry = { ...a!, name: 'foo\\|bar \\' }, e1: BenchEntry = { ...b!, name: '`cand` A &amp; B *b*' };
    const rows = [{ key: 'score', label: 'Score', values: [72.4, 78.9], fmt: (v: number) => v.toFixed(1), d: 1 }, { key: 'robustness', label: 'Robustness', values: [0.8, Number.NaN], fmt: (v: number) => v.toFixed(2), d: 2 }];
    const conds = [{ key: 'blur', name: 'Motion blur', values: [0.78, 0.86] }, { key: 'low_light', name: 'Low light', values: [0.82, null] }];
    const cmp = compareExport(bench, [e0, e1], rows, [false, false], () => new Set([1]), [], [undefined, undefined], conds);
    const md = compareMarkdown(bench, [e0, e1], rows, [false, false], () => new Set([1]), [], conds);
    const tableLines = md.split('\n').filter((l) => l.startsWith('|'));
    for (const line of tableLines) expect(splitGfmCells(line)).toHaveLength(4);
    expect([cmp.rows[0], md.includes('| Score | 72.4 | **78.9** | +6.5 |'), md.includes('| Robustness | 0.80 | — | — |'), md.includes('| Motion blur | 78% | 86% | +8 pp |'), diffAsPrinted(0.676, 0.684, 2)]).toEqual([['Score', 72.4, 78.9, 6.5], true, true, true, '±0']);

    const mk = (id: string, name: string, total: number): BenchEntry => ({ id, name, score: { total, axes: [], partial: false } }) as unknown as BenchEntry;
    const uLabels = entryLabels([mk('be_1', 'dup', 82.41), mk('be_2', 'dup', 82.44), mk('be_3', 'dup', 79.1), mk('be_4', 'solo', 90.0)], [false, false, true, false]);
    expect(['be_1', 'be_2', 'be_3', 'be_4'].map((id) => uLabels.get(id))).toEqual(['dup · score 82.4 (be_1)', 'dup · score 82.4 (be_2)', 'dup · earlier version · score 79.1', 'solo']);

    await page(Benchmark, '/benchmarks/bn_3c90', 18);
    const boxes = await until(() => { const b = qa<HTMLInputElement>('table.board tbody input[type="checkbox"]', env.target); return b.length >= 2 ? b : null; }, 'board checkboxes');
    click(boxes[0]!); click(boxes[1]!);
    const clearBtn = q<HTMLButtonElement>('button[aria-label="Clear selection"]', env.target); clearBtn.focus();
    expect(pressKey(clearBtn, 'Escape').defaultPrevented).toBe(true); await Promise.resolve();
    expect([q('button[aria-label="Clear selection"]', env.target), document.activeElement === q('h1[data-route-focus]', env.target)]).toEqual([null, true]);

    const BASE = { benchId: 'bn_3c90', baselineId: 'be_a1', candidateId: 'be_b2' };
    for (const [input, want] of [
      [BASE, 'folo bench compare bn_3c90 be_a1 be_b2'],
      [{ ...BASE, format: 'markdown' as const, failOnRegression: true, minDelta: '-0.5' }, 'folo bench compare bn_3c90 be_a1 be_b2 --format markdown --fail-on-regression --min-delta=-0.5'],
      [{ benchId: '-bn', baselineId: 'be_1', candidateId: 'be_2', serverUrl: 'http://gpu-box:7878' }, 'folo bench compare --server http://gpu-box:7878 -- -bn be_1 be_2'],
    ] as const) expect(buildBenchCompareCli(input).line).toBe(want);
    expect([buildBenchCompareCli({ ...BASE, failOnRegression: true, minDelta: 'nope' }).minDeltaError, parseMinDelta('-0'), metric(0.5)]).toEqual([expect.stringMatching(/finite/i), { value: 0, error: null }, '0.500']);

    const [c0, c1, c2] = entries.filter((e) => e.status === 'done' && e.score);
    await page(BenchCompare, `/benchmarks/bn_3c90/compare?entries=${c0!.id},${c1!.id},${c2!.id}`, 20);
    click(q<HTMLButtonElement>('[data-compare-cli-toggle]', env.target));
    const root = q<HTMLElement>('[data-bench-compare-cli]', env.target), cmd = () => root.querySelector('code')?.textContent?.trim() ?? '';
    expect(cmd()).toBe(`folo bench compare bn_3c90 ${c0!.id} ${c1!.id} --fail-on-regression`);
    pickOption(q<HTMLSelectElement>('select', root), c2!.id); click(radio(/^Markdown$/, root)!);
    typeInput(q<HTMLInputElement>('[data-compare-cli-min-delta]', root), '-0.5');
    expect(cmd()).toBe(`folo bench compare bn_3c90 ${c0!.id} ${c2!.id} --format markdown --fail-on-regression --min-delta=-0.5`);
    typeInput(q<HTMLInputElement>('[data-compare-cli-min-delta]', root), 'abc'); expect(root.querySelector('code')).toBeNull();
  });
});
