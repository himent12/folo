// @vitest-environment happy-dom
import { describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { Bench, BenchEntry } from '$lib/api/types';
import { gChord } from '$lib/shell/shortcuts';
import Benchmark from '../Benchmark';
import BenchCompare from '../BenchCompare';
import Benchmarks from '../Benchmarks';
import Models from '../Models';
import { diffAsPrinted } from './charts';
import { entryLabels } from './compare/state';
import { compareExport, leaderboardExport } from './export';
import { button, captureDownloads, click, clickMenuItem, pickOption, pressKey, q, qa, settle, stubRouterGo, typeInput, useBenchDom } from './testHelpers';

const env = useBenchDom();

describe('Benchmarks, BenchCompare, and Models export & a11y', () => {
  async function verifyListExport(opts: {
    comp: Parameters<typeof env.page>[0];
    route: string;
    filterLabel: string;
    query: string;
    expectedStatus: string | RegExp;
    menuLabel: string;
    csvName: string;
    emptyQuery: string;
    expectEmptyStatus?: string;
    expectNoMenuOnEmpty?: boolean;
    expectResetStatus?: string;
  }) {
    const dl = captureDownloads();
    await env.page(opts.comp, opts.route, 18);
    const status = q('[data-filter-status]', env.target);
    expect([status.getAttribute('role'), status.getAttribute('aria-live'), status.textContent]).toEqual(['status', 'polite', '']);

    const search = q<HTMLInputElement>(`input[aria-label="${opts.filterLabel}"]`, env.target);
    typeInput(search, opts.query);
    if (typeof opts.expectedStatus === 'string') expect(status.textContent).toBe(opts.expectedStatus);
    else expect(status.textContent).toMatch(opts.expectedStatus);

    await clickMenuItem(env.target, opts.menuLabel, 'Export CSV');
    await clickMenuItem(env.target, opts.menuLabel, 'Export JSON');
    const files = await dl.read();
    expect(files).toHaveLength(2);
    expect(files[0]!.filename).toBe(opts.csvName);

    typeInput(search, opts.emptyQuery);
    if (opts.expectEmptyStatus) expect(status.textContent).toBe(opts.expectEmptyStatus);
    if (opts.expectNoMenuOnEmpty) expect(q(`button[aria-label="${opts.menuLabel}"]`, env.target)).toBeNull();
    const clear = button('Clear filters', env.target)!;
    clear.focus();
    click(clear);
    await Promise.resolve();
    expect([search.value, document.activeElement]).toEqual(['', search]);
    if (opts.expectResetStatus) expect(status.textContent).toBe(opts.expectResetStatus);
    return files;
  }

  it('exports filtered Benchmarks, single Benchmark leaderboard, and filtered Models with live-region and focus restoration', async () => {
    const [bCsv, bJson] = await verifyListExport({
      comp: Benchmarks, route: '#/benchmarks', filterLabel: 'Filter benchmarks', query: 'Fasteners', expectedStatus: 'Showing 1 of 4 benchmarks.',
      menuLabel: 'Export benchmarks', csvName: 'folo-benchmarks.csv', emptyQuery: 'no-such-benchmark-xyz',
      expectEmptyStatus: 'Showing 0 of 4 benchmarks.', expectResetStatus: 'Showing all 4 benchmarks.',
    });
    expect(bCsv!.text).toContain('Fasteners val');
    expect(bCsv!.text).not.toContain('Pond fish');
    expect(JSON.parse(bJson!.text)).toMatchObject({ count: 1, benchmarks: [{ name: 'Fasteners val' }] });

    const dl = captureDownloads();
    await env.page(Benchmark, '#/benchmarks/bn_3c90', 18);
    await clickMenuItem(env.target, 'More benchmark actions', 'Export leaderboard CSV');
    await clickMenuItem(env.target, 'More benchmark actions', 'Export leaderboard JSON');
    const lbFiles = await dl.read();
    expect(lbFiles).toHaveLength(2);
    const [lbCsv, lbJson] = lbFiles;
    expect(lbCsv!.filename).toBe('benchmark-fasteners-val-leaderboard.csv');
    expect(lbCsv!.text).toContain('rank,id,name,contestant,status,score');
    const parsedLb = JSON.parse(lbJson!.text);
    expect(parsedLb.benchmark.id).toBe('bn_3c90');
    expect(parsedLb.count).toBeGreaterThan(0);

    const [mCsv, mJson] = await verifyListExport({
      comp: Models, route: '#/models', filterLabel: 'Filter models', query: 'folo-n', expectedStatus: /^Showing \d+ of \d+ models\.$/,
      menuLabel: 'Export models', csvName: 'folo-models.csv', emptyQuery: 'no-such-model-xyz', expectNoMenuOnEmpty: true,
    });
    expect(mCsv!.text).toContain('group,dataset,split,ranked,mark,id,name,arch');
    const parsedM = JSON.parse(mJson!.text);
    expect(parsedM.count).toBeGreaterThan(0);
    expect(parsedM.models.every((m: { arch: string; name: string }) => `${m.name} ${m.arch}`.toLowerCase().includes('folo-n'))).toBe(true);
  });

  it('exports BenchCompare, enforces WCAG 2.5.3 labels, phone shortcuts, adder/picker focus, and DotRows Escape scoping', async () => {
    const dl = captureDownloads();
    stubRouterGo();
    const [e0, e1, e2, e3] = (await hub.api.benchEntries('bn_3c90')).filter((e) => e.status === 'done' && e.score);
    await env.page(BenchCompare, `#/benchmarks/bn_3c90/compare?entries=${e0!.id},${e1!.id},${e2!.id}`, 18);
    expect(qa('table.cmp thead th[scope="col"]', env.target).length).toBe(4);
    expect(qa('table.cmp tbody th[scope="row"]', env.target).length).toBeGreaterThanOrEqual(6);

    const bench = await hub.api.bench('bn_3c90');
    const labels = entryLabels([e0!, e1!, e2!], [e0!, e1!, e2!].map((e) => e.fingerprint !== bench.fingerprint));
    const [e1Label, e2Label] = [labels.get(e1!.id)!, labels.get(e2!.id)!];
    const swapBtn = q<HTMLButtonElement>(`button.swap[aria-label="Make baseline: ${e1Label}"]`, env.target);
    swapBtn.focus();
    click(swapBtn);
    await Promise.resolve();
    expect(q('table.cmp', env.target)?.contains(document.activeElement)).toBe(true);
    expect(q('.sr-only[role="status"]', env.target)?.textContent).toContain(`Baseline set to ${e1Label}`);

    await clickMenuItem(env.target, 'Export comparison', 'Export CSV');
    await clickMenuItem(env.target, 'Export comparison', 'Export JSON');
    const cmpFiles = await dl.read();
    expect(cmpFiles).toHaveLength(2);
    const [cCsv, cJson] = cmpFiles;
    expect(cCsv!.filename).toBe('benchmark-fasteners-val-compare.csv');
    expect(cCsv!.text).toContain(`${e1Label} (baseline)`);
    expect(JSON.parse(cJson!.text)).toMatchObject({ baseline_id: e1!.id, entries: expect.any(Array) });
    expect(JSON.parse(cJson!.text).entries).toHaveLength(3);

    const rmBtn = q<HTMLButtonElement>(`button.rm[aria-label="Remove ${e2Label}"]`, env.target);
    rmBtn.focus();
    click(rmBtn);
    await Promise.resolve();
    expect(document.activeElement?.classList.contains('ck')).toBe(true);
    expect(q('.sr-only[role="status"]', env.target)?.textContent).toContain(`Removed ${e2Label}`);

    await env.page(BenchCompare, `#/benchmarks/bn_3c90/compare?entries=${e0!.id},${e1!.id},${e2!.id}`, 18);
    const adder = q<HTMLSelectElement>('select[aria-label="Add an entry to the comparison"]', env.target);
    adder.focus();
    pickOption(adder, e3!.id);
    await Promise.resolve();
    expect(q('select[aria-label="Add an entry to the comparison"]', env.target)).toBeNull();
    expect(document.activeElement?.getAttribute('data-entry-id')).toBe(e3!.id);
    expect(q('.sr-only[role="status"]', env.target)?.textContent).toContain(`Added ${e3!.name} to comparison.`);

    const baseSelect = q<HTMLSelectElement>('.sbs-base select', env.target);
    const baseLabels = [...baseSelect.options].map((o) => o.textContent);
    expect(baseLabels.some((l) => l?.includes('fasteners-s-v1 · earlier version'))).toBe(true);
    expect(baseLabels.some((l) => l?.includes('fasteners-s-v1 · score'))).toBe(true);
    expect(new Set(baseLabels).size).toBe(baseLabels.length);
    expect(baseSelect.value).toBe(e0!.id);
    pickOption(baseSelect, e2!.id);
    await Promise.resolve();
    expect(baseSelect.value).toBe(e2!.id);
    expect(q('.sr-only[role="status"]', env.target)?.textContent).toContain(`Baseline set to ${e2!.name}.`);

    await settle(6);
    const firstPin = q<HTMLButtonElement>('button.ck', env.target);
    click(firstPin);
    const dots = q('.dots[role="group"]', env.target);
    const firstDotRow = q('li.row', dots);
    const scrollSpy = vi.fn();
    firstDotRow.scrollIntoView = scrollSpy;
    dots.focus();
    pressKey(dots, 'ArrowDown');
    expect(firstDotRow.classList.contains('on')).toBe(true);
    expect(scrollSpy).toHaveBeenCalledWith({ block: 'nearest' });
    expect([pressKey(dots, 'Escape').defaultPrevented, firstDotRow.classList.contains('on'), firstPin.getAttribute('aria-pressed')]).toEqual([true, false, 'true']);
    expect([pressKey(dots, 'Escape').defaultPrevented, firstPin.getAttribute('aria-pressed')]).toEqual([true, 'false']);

    const win = window as unknown as { happyDOM?: { setViewport(v: { width: number }): void } };
    const prevWidth = window.innerWidth;
    win.happyDOM?.setViewport({ width: 390 });
    env.onCleanup(() => win.happyDOM?.setViewport({ width: prevWidth }));
    await env.page(BenchCompare, `#/benchmarks/bn_3c90/compare?entries=${e0!.id},${e1!.id}`, 18);
    expect(q('[role="menu"]', env.target)).toBeNull();
    pressKey(window, '1');
    expect(q<HTMLButtonElement>('button.ck', env.target).getAttribute('aria-pressed')).toBe('true');
    pressKey(document, 'Escape');
    expect(q<HTMLButtonElement>('button.ck', env.target).getAttribute('aria-pressed')).toBe('false');
  });

  it('matches printed rounding boundaries, suppresses stale deltas, handles Benchmark Escape, and disambiguates colliding names', async () => {
    const bench = await hub.api.bench('bn_3c90');
    const entries = await hub.api.benchEntries('bn_3c90');
    const staleEntry = entries.find((e) => e.fingerprint !== bench.fingerprint)!;
    const [a, b] = entries.filter((e) => e.status === 'done' && e.score && e.fingerprint === bench.fingerprint);

    const reordered: BenchEntry = { ...a!, score: { ...a!.score!, axes: [...a!.score!.axes].reverse() } };
    const lb = leaderboardExport(bench, [reordered, staleEntry]).json as { entries: Array<{ rank: number | null; earlier_version: boolean; axes: Record<string, number | null> }> };
    expect([lb.entries[0]!.rank, lb.entries[0]!.axes.accuracy, lb.entries[1]!.earlier_version, lb.entries[1]!.rank]).toEqual([
      1, a!.score!.axes.find((x) => x.axis === 'accuracy')!.value, true, null,
    ]);

    type CmpJson = { measures: Array<{ values: Array<{ delta: number | null; delta_printed: string | null }> }> };
    const cmp = compareExport(
      bench as Bench, [a!, b!],
      [{ key: 'robustness', label: 'Robustness', values: [0.684, 0.676], fmt: (v) => v.toFixed(2), d: 2 }, { key: 'calibration', label: 'Calibration', values: [0.686, 0.684], fmt: (v) => v.toFixed(2), d: 2 }],
      [false, false], () => new Set(), [], [undefined, undefined],
    ).json as CmpJson;
    expect(cmp.measures[0]!.values[1]!).toMatchObject({ delta: 0, delta_printed: diffAsPrinted(0.676, 0.684, 2) });
    expect(cmp.measures[1]!.values[1]!).toMatchObject({ delta: -0.01, delta_printed: diffAsPrinted(0.684, 0.686, 2) });
    const stale = compareExport(bench as Bench, [a!, b!], [{ key: 'robustness', label: 'Robustness', values: [0.8, 0.7], fmt: (v) => v.toFixed(2), d: 2 }], [false, true], () => new Set(), [], [undefined, undefined]).json as CmpJson;
    expect(stale.measures[0]!.values[1]!).toMatchObject({ delta: null, delta_printed: null });

    await env.page(Benchmark, '#/benchmarks/bn_3c90', 18);
    expect(pressKey(document, 'Escape').defaultPrevented).toBe(false);
    const boxes = qa<HTMLInputElement>('table.board tbody input[type="checkbox"]', env.target);
    click(boxes[0]!);
    click(boxes[1]!);
    expect(q('button[aria-label="Clear selection"]', env.target)).not.toBeNull();

    gChord.set(true);
    expect(pressKey(boxes[1]!, 'Escape').defaultPrevented).toBe(false);
    expect(q('button[aria-label="Clear selection"]', env.target)).not.toBeNull();
    gChord.set(false);

    const pop = document.createElement('div');
    pop.className = 'info-pop open';
    document.body.appendChild(pop);
    env.onCleanup(() => pop.remove());
    expect(pressKey(boxes[1]!, 'Escape').defaultPrevented).toBe(false);
    expect(q('button[aria-label="Clear selection"]', env.target)).not.toBeNull();
    pop.remove();

    boxes[1]!.focus();
    expect([pressKey(boxes[1]!, 'Escape').defaultPrevented, q('button[aria-label="Clear selection"]', env.target)]).toEqual([true, null]);
    click(boxes[0]!);
    click(boxes[1]!);
    const clearBtn = q<HTMLButtonElement>('button[aria-label="Clear selection"]', env.target);
    clearBtn.focus();
    expect(pressKey(clearBtn, 'Escape').defaultPrevented).toBe(true);
    await Promise.resolve();
    expect([q('button[aria-label="Clear selection"]', env.target), document.activeElement]).toEqual([null, q('h1[data-route-focus]', env.target)]);

    const mk = (id: string, name: string, total: number): BenchEntry => ({ id, name, score: { total, axes: [], partial: false } }) as unknown as BenchEntry;
    const uLabels = entryLabels([mk('be_1', 'dup', 82.41), mk('be_2', 'dup', 82.44), mk('be_3', 'dup', 79.1), mk('be_4', 'solo', 90.0)], [false, false, true, false]);
    expect(['be_1', 'be_2', 'be_3', 'be_4'].map((id) => uLabels.get(id))).toEqual(['dup · score 82.4 (be_1)', 'dup · score 82.4 (be_2)', 'dup · earlier version · score 79.1', 'solo']);

    await env.page(BenchCompare, '#/benchmarks/bn_3c90/compare?entries=be_f101,be_f100,be_f102', 18);
    const pinLabels = qa<HTMLButtonElement>('.chips .chip button.ck', env.target).map((x) => x.getAttribute('aria-label') ?? x.textContent?.trim());
    expect([
      new Set(pinLabels).size,
      new Set(qa('.chips .chip a.act', env.target).map((x) => x.getAttribute('aria-label'))).size,
      new Set(qa('.chips .chip button.rm', env.target).map((x) => x.getAttribute('aria-label'))).size,
    ]).toEqual([3, 3, 3]);
    expect(qa('table.cmp button.swap', env.target).some((x) => x.getAttribute('aria-label')?.startsWith('Make baseline: fasteners-s-v1 · earlier version'))).toBe(true);
    expect([pinLabels[0]?.startsWith('fasteners-s-v1 · score '), pinLabels[1]?.startsWith('fasteners-s-v1 · earlier version')]).toEqual([true, true]);

    const dots = q('.dots[role="group"]', env.target);
    dots.focus();
    pressKey(dots, 'ArrowDown');
    expect(q('[aria-live]', dots)?.textContent).toContain('fasteners-s-v1 · score ');
    expect(q('[aria-live]', dots)?.textContent).toContain('fasteners-s-v1 · earlier version');

    const origEntries = hub.api.benchEntries.bind(hub.api);
    vi.spyOn(hub.api, 'benchEntries').mockImplementation(async (id, s) =>
      (await origEntries(id, s)).map((e) => (e.id === 'be_f102' ? { ...e, name: 'fasteners-s-v1', map50_95: 0.3, ci95: [0.25, 0.35] as [number, number] } : e)),
    );
    await env.page(BenchCompare, '#/benchmarks/bn_3c90/compare?entries=be_f101,be_f102', 18);
    expect((q('.verdict', env.target)?.textContent?.match(/fasteners-s-v1 · score /g) ?? []).length).toBe(2);
  });
});
