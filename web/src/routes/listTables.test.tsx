// @vitest-environment happy-dom
// Models and Datasets lists (Runs: runsList.test.tsx): responsive column alignment, dataset cards & mosaics,
// model score groups & tie marks, missing-value sort order, and failed-table aria-busy / RecentRuns Created width.
import { flush as flushSync } from 'fw';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { MockApi, type Scenario } from '$lib/api/mock';
import { page as pageMeta } from '$lib/shell/crumbs';
import Benchmarks from './Benchmarks';
import Datasets from './Datasets';
import LabelJobs from './LabelJobs';
import Models from './Models';
import RecentRuns from './overview/RecentRuns';
import Runs from './Runs';
import {
  btn, click, expectDisabledToolbar, loadBaseCss, looseHeaders, mountView, openRoute, q, qa, readSource,
  setViewportWidth, tableColumns, teardownRoute, typeIn, until,
} from './routeTestHarness.testing';

const WIDTHS = [1280, 1279, 1024, 1023, 820];
beforeAll(loadBaseCss);
afterEach(teardownRoute);

const waitTable = (t: HTMLElement, sel: string, ready: (el: HTMLTableElement) => boolean, what: string) =>
  until(() => { const el = q<HTMLTableElement>(sel, t); return el && ready(el) ? el : null; }, what);

function expectAligned(table: HTMLTableElement) {
  const heads = WIDTHS.map((w) => {
    setViewportWidth(w);
    const { head, rows } = tableColumns(table);
    expect(rows.length, `rows at ${w}`).toBeGreaterThan(0);
    for (const n of rows) expect(n, `cells per row at ${w} px`).toBe(head);
    return head;
  });
  expect(heads.at(-1)).toBeLessThan(heads[0]!);
}

function ownRules(file: string, el: Element): string[] {
  const src = readSource(file);
  const css = src.slice(src.lastIndexOf('css`')).replace(/\/\*[\s\S]*?\*\//g, '');
  const matches = (sel: string) => { try { return el.matches(sel.trim()); } catch { return false; } };
  return [...css.matchAll(/([^{}]+)\{([^{}]*)\}/g)].filter(([, sel]) => sel!.split(',').some(matches)).map(([, , body]) => body!);
}

describe('Models & Datasets list geometry, cards, score groups, and sort order', () => {
  it('aligns Models columns loaded/loading, bounds truncating names, and renders Datasets cards, mosaics, and empty/error states', async () => {
    const { target } = openRoute('/models', () => <Models />, { api: 'normal' });
    const loaded = await waitTable(target, 'table.models', (t) => !!q('tbody tr[data-row]', t), 'the rows');
    expectAligned(loaded);
    expect([qa<HTMLElement>('tr[data-row]', loaded).filter((r) => !r.dataset.id), looseHeaders(loaded)]).toEqual([[], ['Model']]);
    for (const row of qa<HTMLElement>('tr[data-row]', loaded)) {
      const cell = q('td.name-cell', row)!;
      const link = q('a.name.truncate', cell)!;
      expect(link.getAttribute('title'), `name of ${row.dataset.id}`).toBeTruthy();
      expect([
        link.getAttribute('title')!.startsWith(row.getAttribute('aria-label')!),
        ownRules('src/routes/Models.tsx', cell).some((b) => /max-width:\s*0\s*;/.test(b)),
        ownRules('src/routes/Models.tsx', link).some((b) => /display:\s*block\s*;/.test(b)),
      ]).toEqual([true, true, true]);
    }

    const { target: tLoad } = openRoute('/models', () => <Models />, { api: 'loading' });
    const sk = q<HTMLTableElement>('table.models', tLoad)!;
    expectAligned(sk);
    expect([looseHeaders(sk), q<HTMLInputElement>('.list-toolbar .lt-search input', tLoad)!.disabled]).toEqual([['Model'], false]);

    let lastUnmount!: () => void;
    for (const scenario of ['empty', 'error'] as const) {
      const { target: tState, unmount } = openRoute('/models', () => <Models />, { api: scenario });
      lastUnmount = unmount;
      const frame = await waitTable(tState, 'table.models', (t) => !!q('tr.state', t), `${scenario} state`);
      expect([q('thead', frame), qa('[aria-sort]', frame).length]).toEqual([null, 0]);
      expectDisabledToolbar(tState);
    }
    expect(pageMeta.ownsCreate).toBe(false);
    lastUnmount(); flushSync();
    expect(pageMeta.ownsCreate).toBe(false);

    // Datasets cards, mosaics, search footer counts, loading skeletons, and empty/error toolbars.
    vi.stubGlobal('IntersectionObserver', undefined);
    const cards = (t: HTMLElement) => qa<HTMLElement>('.cards > .card', t);
    const api = new MockApi('normal', 0);
    const list = await api.datasets();
    const asked = vi.spyOn(api, 'datasetImages');
    const { target: tDs } = openRoute('/datasets', () => <Datasets />, { api });
    await until(() => cards(tDs).length === list.length && q('.cards .mosaic .dsimg', tDs), 'cards and mosaics');
    expect(asked.mock.calls.every(([, qOpts]) => qOpts.limit === 4 && qOpts.offset === undefined)).toBe(true);
    for (const card of cards(tDs)) {
      const d = list.find((x) => x.id === card.dataset.id)!;
      const link = q<HTMLAnchorElement>('a.name', card)!;
      expect([
        link.getAttribute('href'), link.getAttribute('title'), q('.tag', card)?.textContent,
        card.textContent?.includes(`${d.classes.length} ${d.classes.length === 1 ? 'class' : 'classes'}`),
        card.textContent?.includes(d.path), qa('.mosaic .tile', card).length,
      ]).toEqual([`#/datasets/${d.id}`, d.name, d.format.toUpperCase(), true, false, 4]);
    }
    expect([q('header .sub', tDs)?.textContent?.includes(`${list.length} datasets`), q('.list-foot', tDs)]).toEqual([true, null]);

    const input = q<HTMLInputElement>('.list-toolbar .lt-search input', tDs)!;
    typeIn(input, list[0]!.name);
    const n = cards(tDs).length;
    expect([n < list.length, q('.list-foot', tDs)?.textContent?.includes(`${n} of ${list.length} datasets`)]).toEqual([true, true]);
    typeIn(input, 'zebra');
    expect([cards(tDs).length, q('.list-foot', tDs)?.textContent?.includes(`0 of ${list.length} datasets`)]).toEqual([0, true]);

    const { target: tDsLoad } = openRoute('/datasets', () => <Datasets />, { api: 'loading' });
    expect([qa('.cards > .card[aria-hidden="true"]', tDsLoad).length > 0, q<HTMLInputElement>('.list-toolbar .lt-search input', tDsLoad)!.disabled]).toEqual([true, false]);

    for (const scenario of ['empty', 'error'] as const) {
      const { target: tState } = openRoute('/datasets', () => <Datasets />, { api: scenario });
      await until(() => q('.state', tState)?.textContent?.trim(), `${scenario} state`);
      expect(cards(tState)).toHaveLength(0);
      expectDisabledToolbar(tState);
      if (scenario === 'error') {
        expect(pageMeta.ownsCreate).toBe(true);
        const add = await until(() => qa<HTMLButtonElement>('header button', tState).find((b) => b.textContent?.includes('Add dataset') && b.disabled), 'disabled Add dataset');
        expect(document.getElementById(add.getAttribute('aria-describedby') ?? '')?.textContent).toBeTruthy();
      }
    }
  });

  it('ranks score groups with joint-best/same-as-best marks, sorts Size bytes & missing/NaN last, and shows data_dir import guidance', async () => {
    const groups = (t: HTMLElement) => qa('table.models tr.group th', t);
    const markOf = (t: HTMLElement, name: string) =>
      qa('table.models tbody tr', t).find((tr) => q('a.name', tr)?.textContent === name)!.querySelector('.best')?.textContent ?? null;

    const api = new MockApi('normal', 0);
    const bytesOf = new Map((await api.models()).map((m) => [m.name, m.bytes]));
    const { target } = openRoute('/models', () => <Models />, { api });
    await waitTable(target, 'table.models', () => !!groups(target)[0]?.textContent?.includes('split of'), 'the groups');
    expect(groups(target).map((th) => th.firstElementChild?.textContent)).toEqual([
      'Validation split of fasteners', 'Validation split of shapes', 'Validation split of shapes-hard',
      'Published weights · split unknown', 'Imported · split unknown',
    ]);
    expect(groups(target).map((th) => th.textContent!.includes('not ranked'))).toEqual([false, false, false, true, true]);
    const published = qa('table.models tbody', target).find((b) => q('tr.group', b)?.textContent?.includes('Published weights'))!;
    expect([q('a.name', published)?.textContent, q('.best', published), markOf(target, 'fasteners-n-best'), markOf(target, 'fasteners-n-f16')]).toEqual([
      'folo-n-coco', null, 'joint best', 'joint best',
    ]);

    const heads = qa('table.models thead th', target);
    const at = heads.findIndex((th) => th.textContent?.trim() === 'Size');
    expect(at).toBeGreaterThan(0);
    for (const tr of qa<HTMLTableRowElement>('table.models tbody tr[data-row]', target)) {
      const cell = tr.cells[at]!;
      const unit = q('.size-unit', cell)?.textContent;
      expect(['B', 'KiB', 'MiB', 'GiB']).toContain(unit);
      expect(cell.textContent!.trim()).toMatch(new RegExp(`^[0-9,.]+ ${unit}$`));
    }
    click(q<HTMLButtonElement>('button', heads[at]!)!);
    await until(() => heads[at]!.getAttribute('aria-sort'), 'sorted by size');
    for (const body of qa('table.models tbody', target)) {
      const sizes = qa('tr[data-row] a.name', body).map((a) => bytesOf.get(a.textContent!)!);
      expect([sizes, sizes.slice().reverse()]).toContainEqual([...sizes].sort((a, b) => a - b));
    }

    const { target: tTrain } = openRoute('/models', () => <Models />, { api: 'train-split' as Scenario });
    await waitTable(tTrain, 'table.models', () => !!groups(tTrain)[0]?.textContent?.includes('split of'), 'train-split groups');
    expect(groups(tTrain).map((th) => th.firstElementChild?.textContent)).toContain('Training split of fasteners-mini');

    // Empty data_dir import guidance + last===best "same as best".
    const emptyApi = new MockApi('empty', 0);
    const sys = emptyApi.system.bind(emptyApi);
    emptyApi.system = async () => ({ ...(await sys()), data_dir: 'D:/folo-data' });
    const { target: tEmp } = openRoute('/models', () => <Models />, { api: emptyApi });
    const state = await waitTable(tEmp, 'table.models', (t) => !!q('tr.state', t)?.textContent?.includes('D:/folo-data'), 'empty state');
    expect([q('tr.state', state)!.textContent?.includes('To import a .folo file, copy it into D:/folo-data/models on the server'), q('header', tEmp)?.textContent?.includes('To import a .folo file')]).toEqual([true, false]);

    const sameApi = new MockApi('normal', 0);
    const [models, runs] = [sameApi.models.bind(sameApi), sameApi.runs.bind(sameApi)];
    const best = (await models()).find((m) => m.id === 'm_fast_n')!;
    sameApi.models = async () => [...(await models()), { ...best, id: 'm_fast_n-last', name: 'fasteners-n-last' }];
    sameApi.runs = async () => (await runs()).map((r) => (r.id === best.run_id ? { ...r, status: 'completed', best: { epoch: r.epochs, map50_95: best.metrics!.map50_95 } } : r));
    const { target: tSame } = openRoute('/models', () => <Models />, { api: sameApi });
    await waitTable(tSame, 'table.models', (t) => !!t.textContent?.includes('fasteners-n-last') && !!t.textContent?.includes('same as best'), 'same as best');
    expect([markOf(tSame, 'fasteners-n-last'), markOf(tSame, 'fasteners-n-best')]).toEqual(['same as best', 'joint best']);

    // Missing/NaN values stay last in both asc and desc on Models and Benchmarks.
    const nanApi = new MockApi('normal', 0);
    const runBase = (await nanApi.runs())[0]!;
    const mk = (id: string, name: string, m95: number | null, m50: number | null, runId: string | null) => ({
      ...best, id, name, run_id: runId, dataset_id: null, source: 'file' as const,
      metrics: m95 === null || m50 === null ? null : { ...best.metrics!, map50_95: m95, map50: m50 },
    });
    nanApi.runs = async () => [{ ...runBase, id: 'run_a', name: 'run-alpha' }, { ...runBase, id: 'run_z', name: 'run-zebra' }];
    nanApi.models = async () => [
      mk('m_none', 'alpha-missing', null, null, null), mk('m_nan', 'bravo-nan', Number.NaN, Number.NaN, null),
      mk('m_zero', 'charlie-zero', 0, 0, 'run_z'), mk('m_high', 'delta-high', 0.9, 0.95, 'run_a'),
    ];
    const { target: tNan } = openRoute('/models', () => <Models />, { api: nanApi });
    await waitTable(tNan, 'table.models', (t) => qa('tbody tr[data-row]', t).length === 4, 'four models');
    const names = () => qa<HTMLAnchorElement>('table.models tbody tr[data-row] a.name', tNan).map((a) => a.textContent!);
    const clickCol = (label: string) => click(qa('table.models thead th', tNan).find((x) => x.textContent?.trim() === label)!.querySelector('button')!);
    const [desc, asc] = [['delta-high', 'charlie-zero', 'alpha-missing', 'bravo-nan'], ['charlie-zero', 'delta-high', 'alpha-missing', 'bravo-nan']];
    expect(names()).toEqual(desc);
    clickCol('mAP50-95'); expect(names()).toEqual(asc);
    clickCol('mAP50'); expect(names()).toEqual(desc);
    clickCol('mAP50'); expect(names()).toEqual(asc);
    clickCol('Source run'); expect(names()).toEqual(desc);
    clickCol('Source run'); expect(names()).toEqual(asc);

    const bApi = new MockApi('normal', 0);
    const b0 = (await bApi.benches())[0]!;
    bApi.benches = async () => [
      { ...b0, id: 'bn_none', name: 'alpha-no-leader', best: null },
      { ...b0, id: 'bn_nan', name: 'bravo-nan', best: { entry_id: 'e0', name: 'nan', score: Number.NaN, partial: false } },
      { ...b0, id: 'bn_zero', name: 'charlie-zero', best: { entry_id: 'e1', name: 'zero', score: 0, partial: false } },
      { ...b0, id: 'bn_high', name: 'delta-high', best: { entry_id: 'e2', name: 'high', score: 0.91, partial: false } },
    ];
    const { target: tB } = openRoute('/benchmarks', () => <Benchmarks />, { api: bApi });
    await waitTable(tB, 'table', (t) => qa('tbody tr[data-row]', t).length === 4, 'four benchmarks');
    const bNames = () => qa<HTMLAnchorElement>('table tbody tr[data-row] a.name', tB).map((a) => a.textContent!);
    const clickLeader = () => click(qa('table thead th', tB).find((x) => x.textContent?.trim() === 'Leader')!.querySelector('button')!);
    clickLeader(); expect(bNames()).toEqual(['delta-high', 'charlie-zero', 'alpha-no-leader', 'bravo-nan']);
    clickLeader(); expect(bNames()).toEqual(['charlie-zero', 'delta-high', 'alpha-no-leader', 'bravo-nan']);
  });
});

describe('Failed list tables clear aria-busy (playtest R4) and RecentRuns Created width (playtest R13)', () => {
  it.each([
    ['Runs', () => <Runs />, '/runs', 'table.runs'],
    ['Models', () => <Models />, '/models', 'table.models'],
    ['Benchmarks', () => <Benchmarks />, '/benchmarks', 'table.benches'],
    ['LabelJobs', () => <LabelJobs />, '/datasets/label', 'table.jobs'],
  ] as [string, () => JSX.Element, string, string][])('%s clears aria-busy on initial error and after failed Retry', async (name, renderPage, path, sel) => {
    setViewportWidth(390);
    const { target } = openRoute(path, renderPage, { api: 'error' });
    const hasRetry = (el: HTMLTableElement) => qa('button', el).some((b) => b.textContent?.trim() === 'Retry');
    const initial = await waitTable(target, sel, hasRetry, `${name} error`);
    expect([initial.isConnected, initial.getAttribute('aria-busy')]).toEqual([true, 'false']);
    click(btn(initial, 'Retry'));
    const after = await waitTable(target, sel, (el) => el !== initial && hasRetry(el), `${name} post-retry`);
    expect([after.isConnected, after.getAttribute('aria-busy')]).toEqual([true, 'false']);
  });

  it('Overview RecentRuns clears aria-busy when failed and reserves >=104px for full Created timestamps', async () => {
    const { target: tErr } = mountView(() => <RecentRuns all={undefined} recent={[]} failed error={new Error('down')} retry={() => {}} dsLabel={() => null} />);
    expect(q('table', tErr)?.getAttribute('aria-busy')).toBe('false');
    const oldRun = { ...(await new MockApi('normal', 0).runs())[0]!, created: '2025-10-28T04:20:00Z' };
    const { target } = mountView(() => <RecentRuns all={[oldRun]} recent={[oldRun]} failed={false} error={null} retry={() => {}} dsLabel={() => 'shapes'} />);
    const [th, td] = [q<HTMLTableCellElement>('thead th.c-created', target)!, q<HTMLTableCellElement>('tbody td.c-created', target)!];
    expect([Number.parseInt(th.style.width, 10) >= 104, td.classList.contains('num'), Boolean(td.getAttribute('title'))]).toEqual([true, true, true]);
  });
});
