// @vitest-environment happy-dom
// Consolidated cross-list tests: empty-server first steps, single-DOM responsive lists, URL filter/sort sync, shared watched.source, Models/Datasets geometry/cards/score groups/sort order, failed aria-busy, and RecentRuns width.
import { flush as flushSync } from 'fw';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import { Resource } from '$lib/api/resource';
import { runsChanged } from '$lib/api/runs';
import type { Dataset } from '$lib/api/types';
import { router } from '$lib/router';
import { page as pageMeta } from '$lib/shell/crumbs';
import { watched } from '$lib/shell/runList';
import BenchLoop from './BenchLoop';
import Benchmarks from './Benchmarks';
import Datasets from './Datasets';
import { datasetsChanged } from './datasets/changes';
import LabelJobs from './LabelJobs';
import Models from './Models';
import Overview from './Overview';
import RecentRuns from './overview/RecentRuns';
import Playground from './Playground';
import Run from './Run';
import RunCompare from './RunCompare';
import RunNew from './RunNew';
import Runs from './Runs';
import {
  btn, chooseOpt, click, deferred, expectDisabledToolbar, loadBaseCss, looseHeaders, mountView,
  onTeardown, openRoute, q, qa, readSource, resetSubcase, settle, setupHub, setViewportWidth,
  stubDialogEnv, stubMatchMedia, tableColumns, teardownRoute, typeIn, until,
} from './routeTestHarness.testing';

const WIDTHS = [1280, 1279, 1024, 1023, 820];
beforeAll(loadBaseCss);
afterEach(teardownRoute);

const waitEmptyAction = (t: HTMLElement, match?: string) => until(() => { const el = q<HTMLAnchorElement>('.empty .actions a', t); return el && (!match || el.textContent?.includes(match)) ? el : null; }, match ?? 'empty action');
const waitTable = (t: HTMLElement, sel: string, ready: (el: HTMLTableElement) => boolean, what: string) => until(() => { const el = q<HTMLTableElement>(sel, t); return el && ready(el) ? el : null; }, what);
const clickCol = (root: HTMLElement, sel: string, label: string) => click(qa(`${sel} thead th`, root).find((x) => x.textContent?.trim() === label)!.querySelector('button')!);
const rowNames = (root: HTMLElement, sel: string) => qa<HTMLAnchorElement>(`${sel} tbody tr[data-row] a.name`, root).map((a) => a.textContent!);

async function mountSharedSource() {
  let shared!: Resource<Awaited<ReturnType<typeof hub.api.runs>>>;
  function ShellSource() { shared = new Resource((s) => hub.api.runs(s)); watched.source = shared; return <div />; }
  mountView(() => <ShellSource />); await until(() => shared.data, 'shared runs data'); return shared;
}
function expectPoliteStatus(target: HTMLElement) {
  const [filterStatus, liveNote] = [q<HTMLElement>('[data-filter-status]', target)!, q<HTMLElement>('[data-live-note]', target)!];
  for (const el of [filterStatus, liveNote]) expect([el.getAttribute('role'), el.getAttribute('aria-live')]).toEqual(['status', 'polite']);
  return { filterStatus, liveNote };
}
function expectAligned(table: HTMLTableElement) {
  const heads = WIDTHS.map((w) => {
    setViewportWidth(w); const { head, rows } = tableColumns(table);
    expect(rows.length, `rows at ${w}`).toBeGreaterThan(0); for (const n of rows) expect(n, `cells per row at ${w} px`).toBe(head); return head;
  });
  expect(heads.at(-1)).toBeLessThan(heads[0]!);
}
function ownRules(file: string, el: Element): string[] {
  const src = readSource(file), css = src.slice(src.lastIndexOf('css`')).replace(/\/\*[\s\S]*?\*\//g, '');
  return [...css.matchAll(/([^{}]+)\{([^{}]*)\}/g)].filter(([, sel]) => sel!.split(',').some((s) => { try { return el.matches(s.trim()); } catch { return false; } })).map(([, , body]) => body!);
}

describe('Empty server first steps, single-DOM responsive lists, and failed aria-busy', () => {
  it.each([['Runs', () => <Runs />, '/runs'], ['Models', () => <Models />, '/models'], ['Playground', () => <Playground />, '/playground']] as [string, () => JSX.Element, string][])(
    '%s asks for Add dataset when empty, New run with a dataset, and reacts to late/cross-tab updates', async (_name, renderPage, path) => {
      const [one] = await new MockApi('normal', 0).datasets(), { target: tEmpty } = openRoute(path, renderPage, { api: 'empty' });
      const addLink = await waitEmptyAction(tEmpty, 'Add dataset'); expect([addLink.getAttribute('href'), tEmpty.textContent?.includes('dataset first')]).toEqual(['#/datasets?add=folder', true]);
      const apiOne = new MockApi('empty', 0), asked = deferred(); apiOne.datasets = async () => (asked.resolve(), [one!]);
      const { target: tOne } = openRoute(path, renderPage, { api: apiOne }); await asked.promise; await settle();
      const newRun = await waitEmptyAction(tOne); expect([newRun.textContent?.includes('New run'), newRun.getAttribute('href')]).toEqual([true, '#/runs/new']);
      const apiLate = new MockApi('empty', 0), late = deferred<Dataset[]>(); apiLate.datasets = () => late.promise;
      const { target: tLate } = openRoute(path, renderPage, { api: apiLate }); expect((await waitEmptyAction(tLate)).textContent).toContain('New run');
      late.resolve([]); await settle(); expect((await waitEmptyAction(tLate, 'Add dataset')).getAttribute('href')).toBe('#/datasets?add=folder');
      for (const how of ['tab', 'visibility'] as const) {
        const apiFlip = new MockApi('empty', 0); let list: Dataset[] = []; apiFlip.datasets = async () => list;
        const { target: tFlip } = openRoute(path, renderPage, { api: apiFlip }); await waitEmptyAction(tFlip, 'Add dataset');
        list = [one!]; if (how === 'visibility') document.dispatchEvent(new Event('visibilitychange')); else datasetsChanged();
        expect((await waitEmptyAction(tFlip, 'New run')).getAttribute('href')).toBe('#/runs/new');
      }
      const apiRace = new MockApi('empty', 0), early: ((v: Dataset[]) => void)[] = []; let added = false;
      apiRace.datasets = () => (added ? Promise.resolve([one!]) : new Promise<Dataset[]>((r) => early.push(r)));
      const { target: tRace } = openRoute(path, renderPage, { api: apiRace }); await until(() => early.length > 0, 'datasets requested');
      added = true; document.dispatchEvent(new Event('visibilitychange')); for (const answer of early) answer([]); await settle();
      const afterRace = await waitEmptyAction(tRace, 'New run'); await settle();
      expect([afterRace.textContent?.includes('New run'), q('a[href="#/datasets?add=folder"]', tRace), afterRace.getAttribute('href')]).toEqual([true, null, '#/runs/new']);
    });

  it.each([['Runs', () => <Runs />, '/runs'], ['Overview', () => <Overview />, '/']] as [string, () => JSX.Element, string][])('%s flips header Add dataset <-> New run on dataset add/delete', async (_name, renderPage, path) => {
    const [one] = await new MockApi('normal', 0).datasets(), api0 = new MockApi('normal', 0); api0.datasets = async () => [];
    const { target: t0 } = openRoute(path, renderPage, { api: api0 }); await until(() => q('a[href="#/datasets?add=folder"]', t0), 'Add dataset'); expect(q('a[href="#/runs/new"]', t0)).toBeNull();
    for (const deleting of [true, false]) {
      const api = new MockApi('normal', 0), asked = deferred(); let list: Dataset[] = deleting ? [one!] : []; api.datasets = async () => (asked.resolve(), list);
      const { target } = openRoute(path, renderPage, { api }); await asked.promise; await settle();
      const waitHeader = (want: string) => until(() => { const hrefs = qa('header .actions a', target).map((a) => a.getAttribute('href')); return hrefs.includes(want) ? hrefs : null; }, want);
      await waitHeader(deleting ? '#/runs/new' : '#/datasets?add=folder'); list = deleting ? [] : [one!]; document.dispatchEvent(new Event('visibilitychange'));
      expect(await waitHeader(deleting ? '#/datasets?add=folder' : '#/runs/new')).not.toContain(deleting ? '#/runs/new' : '#/datasets?add=folder');
    }
  });

  it.each([
    ['Runs', () => <Runs />, '/runs', 'table.runs tbody tr[data-row]', 'ul.rows li', 'table.runs'],
    ['Models', () => <Models />, '/models', 'table.models tbody tr[data-row]', 'div.rows section li', 'table.models'],
    ['Datasets', () => <Datasets />, '/datasets', 'ul.cards > li.card', '.phone-list ul.rows li.m-row', null],
    ['Benchmarks', () => <Benchmarks />, '/benchmarks', 'table.benches tbody tr[data-row]', 'ul.rows li', 'table.benches'],
    ['LabelJobs', () => <LabelJobs />, '/datasets/label', 'table.jobs tbody tr[data-row]', 'ul.rows li.m-row', 'table.jobs'],
  ] as [string, () => JSX.Element, string, string, string, string | null][])('%s swaps desktop/phone single DOM, keeps phone empty state, and clears aria-busy on error', async (name, renderPage, path, desktopSel, phoneSel, tableSel) => {
    const media = stubMatchMedia(false), { target } = openRoute(path, renderPage, { api: 'normal', syncHistory: false });
    await until(() => q(desktopSel, target), `${name} desktop`); expect([qa(desktopSel, target).length > 0, q(phoneSel, target)]).toEqual([true, null]);
    media.setPhone(true); await until(() => q(phoneSel, target), `${name} phone`); expect([q(desktopSel, target), qa(phoneSel, target).length > 0]).toEqual([null, true]);
    media.setPhone(false); await until(() => q(desktopSel, target), `${name} desktop restored`); expect(q(phoneSel, target)).toBeNull();
    media.setPhone(true); const { target: tEmpty } = openRoute(path, renderPage, { api: 'empty', syncHistory: false });
    await until(() => q('.empty, .state', tEmpty), `${name} phone empty`); expect([q(phoneSel, tEmpty), q(desktopSel, tEmpty)]).toEqual([null, null]);
    if (tableSel) {
      setViewportWidth(390); const { target: tErr } = openRoute(path, renderPage, { api: 'error' }), hasRetry = (el: HTMLTableElement) => qa('button', el).some((b) => b.textContent?.trim() === 'Retry');
      const initial = await waitTable(tErr, tableSel, hasRetry, `${name} error`); expect([initial.isConnected, initial.getAttribute('aria-busy')]).toEqual([true, 'false']);
      click(btn(initial, 'Retry')); const after = await waitTable(tErr, tableSel, (el) => el !== initial && hasRetry(el), `${name} post-retry`); expect([after.isConnected, after.getAttribute('aria-busy')]).toEqual([true, 'false']);
    }
  });

  it('checks phone list controls (Models picker, Datasets mosaic skip, Benchmarks sort) and RecentRuns Created width', async () => {
    const media = stubMatchMedia(false), { target: tMod } = openRoute('/models', () => <Models />, { api: 'normal', syncHistory: false });
    await until(() => q('table.models tbody tr[data-row]', tMod), 'models desktop'); expect([Boolean(q('.lt-filter .seg', tMod)), q('.lt-filter .ds-pick', tMod)]).toEqual([true, null]);
    media.setPhone(true); await until(() => q('.lt-filter .ds-pick select', tMod), 'models phone picker'); expect(q('.lt-filter .seg', tMod)).toBeNull();

    resetSubcase(); stubMatchMedia(true); vi.stubGlobal('IntersectionObserver', undefined);
    const api = new MockApi('normal', 0), imagesSpy = vi.spyOn(api, 'datasetImages'), { target: tDs } = openRoute('/datasets', () => <Datasets />, { api, syncHistory: false });
    await until(() => qa('.phone-list ul.rows li.m-row', tDs).length > 0, 'phone dataset rows'); expect([q('ul.cards', tDs), imagesSpy.mock.calls.length]).toEqual([null, 0]);

    resetSubcase(); const bMedia = stubMatchMedia(false), { target: tB } = openRoute('/benchmarks', () => <Benchmarks />, { api: 'normal', syncHistory: false });
    await until(() => q('table.benches tbody tr[data-row]', tB), 'benchmarks desktop'); expect(q('#benches-sort', tB)).toBeNull();
    bMedia.setPhone(true); const select = await until(() => q<HTMLSelectElement>('#benches-sort', tB), 'phone sort'), names = () => qa('ul.rows li .name', tB).map((el) => el.textContent?.trim());
    chooseOpt(select, 'images'); expect([router.route.query.get('sort'), router.route.query.get('dir')]).toEqual(['images', 'desc']);
    const descOrder = names(); click(q<HTMLButtonElement>('.lt-sort button', tB)!); expect([router.route.query.get('dir'), names().at(-1)]).toEqual(['asc', descOrder[0]]);

    const { target: tErr } = mountView(() => <RecentRuns all={undefined} recent={[]} failed error={new Error('down')} retry={() => {}} dsLabel={() => null} />);
    expect(q('table', tErr)?.getAttribute('aria-busy')).toBe('false');
    const oldRun = { ...(await new MockApi('normal', 0).runs())[0]!, created: '2025-10-28T04:20:00Z' }, { target: tRec } = mountView(() => <RecentRuns all={[oldRun]} recent={[oldRun]} failed={false} error={null} retry={() => {}} dsLabel={() => 'shapes'} />);
    const [th, td] = [q<HTMLTableCellElement>('thead th.c-created', tRec)!, q<HTMLTableCellElement>('tbody td.c-created', tRec)!];
    expect([Number.parseInt(th.style.width, 10) >= 104, td.classList.contains('num'), Boolean(td.getAttribute('title'))]).toEqual([true, true, true]);
  });
});

describe('URL filter/sort sync, shared watched.source, and Models/Datasets list tables', () => {
  it('syncs Datasets, Models, and Runs URL state without pushState and recovers empty filters with focus', async () => {
    stubDialogEnv(); setupHub('normal'); const [push, go] = [vi.spyOn(history, 'pushState'), vi.spyOn(router, 'go')];
    const { target, unmount } = openRoute('/datasets?format=yolo&sort=images&q=fast', () => <Datasets />); await settle(14);
    const search = q<HTMLInputElement>('input[aria-label="Filter datasets"]', target)!;
    expect([search.value, q<HTMLSelectElement>('#datasets-sort', target)!.value, q('[role="radio"][aria-checked="true"]', target)?.textContent?.includes('YOLO')]).toEqual(['fast', 'images', true]);
    typeIn(search, 'zebra');
    expect([go.mock.calls.at(-1), location.hash, push.mock.calls.length, q('.empty', target)?.textContent?.includes('No YOLO datasets match "zebra".')]).toEqual([['/datasets?format=yolo&sort=images&q=zebra', { replace: true }], '#/datasets?format=yolo&sort=images&q=zebra', 0, true]);
    const { filterStatus, liveNote } = expectPoliteStatus(target), clear = btn(target, 'Clear filters'); clear.focus(); click(clear); await Promise.resolve();
    expect([search.value, location.hash, liveNote.textContent, document.activeElement === search, filterStatus.textContent]).toEqual(['', '#/datasets?sort=images', 'Cleared dataset filters.', true, expect.stringMatching(/^Showing all \d+ datasets\.$/)]);

    router.go('/datasets/ds_fasteners'); unmount(); router.go('/datasets');
    const ret = mountView(() => <Datasets />); await settle(14); expect([location.hash, q<HTMLSelectElement>('#datasets-sort', ret.target)!.value]).toEqual(['#/datasets?sort=images', 'images']);
    router.go('/datasets?format=coco&q=shapes', { replace: true }); flushSync();
    expect([q<HTMLInputElement>('input[aria-label="Filter datasets"]', ret.target)!.value, q('[role="radio"][aria-checked="true"]', ret.target)?.textContent?.includes('COCO')]).toEqual(['shapes', true]);

    const { target: tAdd } = openRoute('/datasets?add=folder', () => <Datasets />); await settle(14);
    const dlg = () => q<HTMLDialogElement>('dialog', tAdd)!, s2 = q<HTMLInputElement>('input[aria-label="Filter datasets"]', tAdd)!;
    expect(dlg().open).toBe(true); typeIn(s2, 'fast'); expect(location.hash).toBe('#/datasets?add=folder&q=fast');
    router.go('/datasets?q=fast', { replace: true }); flushSync(); expect([dlg().open, s2.value]).toEqual([false, 'fast']);
    router.go('/datasets?add=folder&q=fast', { replace: true }); flushSync(); expect(dlg().open).toBe(true);
    click(q<HTMLButtonElement>('dialog button[aria-label="Close"]', tAdd)!); expect([dlg().open, location.hash]).toEqual([false, '#/datasets?q=fast']);
    onTeardown(router.holdWhile((to) => to.name === 'dataset')); router.go('/datasets/ds_fasteners'); typeIn(s2, 'fast2'); expect([router.location.name, location.hash]).toEqual(['dataset', '#/datasets/ds_fasteners']);

    resetSubcase(); stubDialogEnv(); const push2 = vi.spyOn(history, 'pushState'), baseApi = new MockApi('normal', 0), realRuns = await baseApi.runs(), runsGate = deferred<typeof realRuns>();
    vi.spyOn(baseApi, 'runs').mockReturnValue(runsGate.promise);
    const { target: tHold } = openRoute('/models?group=ds_fasteners:val', () => <Models />, { api: baseApi }); await settle(6); expect([q('.empty', tHold), q('[data-filter-status]', tHold)?.textContent]).toEqual([null, '']);
    runsGate.resolve(realRuns); await settle(10); expect(qa('table.models tbody tr[data-row]', tHold).length).toBeGreaterThan(0);

    const { target: tM, unmount: umM } = openRoute('/models?group=~published&sort=bytes&dir=asc&q=coco', () => <Models />, { api: 'normal' }); await settle(18); push2.mockClear();
    const mSearch = q<HTMLInputElement>('input[aria-label="Filter models"]', tM)!;
    expect([mSearch.value, qa('table.models thead th', tM).find((th) => th.textContent?.trim() === 'Size')!.getAttribute('aria-sort'), qa('table.models tbody tr[data-row]', tM).length]).toEqual(['coco', 'ascending', 1]);
    expect(q('table.models tbody a.name', tM)?.textContent).toBe('folo-n');
    typeIn(mSearch, 'no-match-xyz'); expect([location.hash, push2.mock.calls.length, q('.empty', tM)?.textContent?.includes('No models in Published weights match "no-match-xyz".')]).toEqual(['#/models?group=%7Epublished&q=no-match-xyz&sort=bytes&dir=asc', 0, true]);
    const mClear = btn(tM, 'Clear filters'); mClear.focus(); click(mClear); await Promise.resolve(); expect([mSearch.value, location.hash, document.activeElement === mSearch]).toEqual(['', '#/models?sort=bytes&dir=asc', true]);
    router.go('/models?group=ds_deleted:val', { replace: true }); flushSync();
    expect([q('.empty', tM)?.textContent?.includes('No models match the selected group filter.'), q<HTMLButtonElement>('[role="radiogroup"] button[role="radio"][tabindex="0"]', tM)?.textContent?.includes('Unknown group')]).toEqual([true, true]);
    router.go('/models/m_fast_n'); umM(); router.go('/models'); const retM = mountView(() => <Models />); await settle(10); expect(location.hash).toBe('#/models?group=ds_deleted%3Aval');
    setViewportWidth(390); flushSync(); await Promise.resolve(); const mSel = q<HTMLSelectElement>('#models-ds', retM.target)!; expect([mSel.value, mSel.selectedOptions[0]?.textContent?.includes('Unknown group')]).toEqual(['ds_deleted:val', true]);

    setViewportWidth(1280); const { target: tREmpty } = openRoute('/runs?status=failed', () => <Runs />, { api: 'empty' }); await settle(12); expect(q('[data-filter-status]', tREmpty)?.textContent).toBe('');
    const { target: tRuns } = openRoute('/runs?status=failed&q=no-such-run', () => <Runs />, { api: 'normal' }); await settle(16); push2.mockClear();
    const rSearch = q<HTMLInputElement>('input[aria-label="Filter runs"]', tRuns)!, rSt = expectPoliteStatus(tRuns);
    expect([rSearch.value, q('.empty', tRuns)?.textContent?.includes('No failed runs match "no-such-run".')]).toEqual(['no-such-run', true]);
    const rClear = btn(tRuns, 'Clear filters'); rClear.focus(); click(rClear); await Promise.resolve();
    expect([rSearch.value, location.hash, push2.mock.calls.length, rSt.liveNote.textContent, document.activeElement === rSearch, rSt.filterStatus.textContent]).toEqual(['', '#/runs', 0, 'Cleared run filters.', true, expect.stringMatching(/^Showing all \d+ runs\.$/)]);
  });

  it('reuses watched.source across routes, invalidates on runsChanged, and confirms missing RunCompare IDs', async () => {
    const api = setupHub('normal', { bumpEpoch: true }), runsSpy = vi.spyOn(api, 'runs'), shared = await mountSharedSource(), id = shared.data![0]!.id;
    expect(runsSpy).toHaveBeenCalledTimes(1);
    // All seven routes must open within the same two-second freshness window, even on a busy worker.
    const now = vi.spyOn(Date, 'now').mockReturnValue(shared.updated!);
    for (const [path, renderPage] of [['/runs', () => <Runs />], [`/runs/${id}`, () => <Run />], ['/models', () => <Models />], ['/playground', () => <Playground />], [`/runs/compare?ids=${id}`, () => <RunCompare />], ['/runs/new', () => <RunNew />], ['/benchmarks/bench_01/loops/loop_01', () => <BenchLoop />]] as [string, () => JSX.Element][]) {
      const v = openRoute(path, renderPage, { replace: false, syncHistory: false }); await Promise.resolve(); flushSync(); v.unmount();
    }
    now.mockRestore();
    expect(runsSpy).toHaveBeenCalledTimes(1);

    resetSubcase(); const api2 = setupHub('normal', { bumpEpoch: true }), baseRuns = await api2.runs(); let list = baseRuns, call = 0;
    const held = deferred(), spy2 = vi.spyOn(api2, 'runs').mockImplementation(async () => list), sh2 = await mountSharedSource(), upd = sh2.updated;
    expect([upd !== null, spy2.mock.calls.length]).toEqual([true, 1]);
    list = baseRuns.slice(1); spy2.mockImplementation(async () => (++call === 1 && (await held.promise), list));
    runsChanged(); expect(sh2.updated).toBe(upd);
    const { target } = openRoute('/runs', () => <Runs />, { replace: false, syncHistory: false }); expect(target.textContent).not.toContain(baseRuns[0]!.name);
    held.resolve(); await until(() => target.textContent?.includes(baseRuns[1]!.name), 'updated runs'); expect(target.textContent).not.toContain(baseRuns[0]!.name);

    resetSubcase(); const api3 = setupHub('normal', { bumpEpoch: true }), done = (await api3.runs()).filter((r) => r.status !== 'queued'), a = done[0]!, fresh = { ...a, id: 'run_fresh_ext', name: 'fresh-ext' };
    let current = done; vi.spyOn(api3, 'runs').mockImplementation(async () => current);
    const realM = api3.runMetrics.bind(api3); vi.spyOn(api3, 'runMetrics').mockImplementation((rid, s) => realM(rid === fresh.id ? a.id : rid, s));
    await mountSharedSource(); current = [...done, fresh];
    const first = openRoute(`/runs/compare?ids=${a.id},${fresh.id}`, () => <RunCompare />, { replace: false, syncHistory: false });
    await until(() => first.target.textContent?.includes('fresh-ext'), 'fresh run'); expect(router.route.query.get('ids')).toBe(`${a.id},${fresh.id}`);
    first.unmount(); current = done; openRoute(`/runs/compare?ids=${a.id},run_deleted`, () => <RunCompare />, { replace: false, syncHistory: false });
    await until(() => router.route.query.get('ids') === a.id, 'deleted run dropped');
  });

  it('aligns Models/Datasets tables & cards, ranks score groups, sorts bytes & missing/NaN last, and shows import guidance', async () => {
    const { target } = openRoute('/models', () => <Models />, { api: 'normal' }), loaded = await waitTable(target, 'table.models', (t) => !!q('tbody tr[data-row]', t), 'the rows');
    expectAligned(loaded); expect([qa<HTMLElement>('tr[data-row]', loaded).filter((r) => !r.dataset.id), looseHeaders(loaded)]).toEqual([[], ['Model']]);
    for (const row of qa<HTMLElement>('tr[data-row]', loaded)) {
      const cell = q('td.name-cell', row)!, link = q('a.name.truncate', cell)!; expect(link.getAttribute('title'), `name of ${row.dataset.id}`).toBeTruthy();
      expect([link.getAttribute('title')!.startsWith(row.getAttribute('aria-label')!), ownRules('src/routes/Models.tsx', cell).some((b) => /max-width:\s*0\s*;/.test(b)), ownRules('src/routes/Models.tsx', link).some((b) => /display:\s*block\s*;/.test(b))]).toEqual([true, true, true]);
    }
    const { target: tLoad } = openRoute('/models', () => <Models />, { api: 'loading' }), sk = q<HTMLTableElement>('table.models', tLoad)!;
    expectAligned(sk); expect([looseHeaders(sk), q<HTMLInputElement>('.list-toolbar .lt-search input', tLoad)!.disabled]).toEqual([['Model'], false]);
    let lastUnmount!: () => void;
    for (const scenario of ['empty', 'error'] as const) {
      const { target: tState, unmount } = openRoute('/models', () => <Models />, { api: scenario }); lastUnmount = unmount;
      const frame = await waitTable(tState, 'table.models', (t) => !!q('tr.state', t), `${scenario} state`); expect([q('thead', frame), qa('[aria-sort]', frame).length]).toEqual([null, 0]); expectDisabledToolbar(tState);
    }
    expect(pageMeta.ownsCreate).toBe(false); lastUnmount(); flushSync(); expect(pageMeta.ownsCreate).toBe(false);

    vi.stubGlobal('IntersectionObserver', undefined);
    const cards = (t: HTMLElement) => qa<HTMLElement>('.cards > .card', t), api = new MockApi('normal', 0), list = await api.datasets(), asked = vi.spyOn(api, 'datasetImages');
    const { target: tDs } = openRoute('/datasets', () => <Datasets />, { api }); await until(() => cards(tDs).length === list.length && q('.cards .mosaic .dsimg', tDs), 'cards and mosaics');
    expect(asked.mock.calls.every(([, qOpts]) => qOpts.limit === 4 && qOpts.offset === undefined)).toBe(true);
    for (const card of cards(tDs)) {
      const d = list.find((x) => x.id === card.dataset.id)!, link = q<HTMLAnchorElement>('a.name', card)!;
      expect([link.getAttribute('href'), link.getAttribute('title'), q('.tag', card)?.textContent, card.textContent?.includes(`${d.classes.length} ${d.classes.length === 1 ? 'class' : 'classes'}`), card.textContent?.includes(d.path), qa('.mosaic .tile', card).length]).toEqual([`#/datasets/${d.id}`, d.name, d.format.toUpperCase(), true, false, 4]);
    }
    expect([q('header .sub', tDs)?.textContent?.includes(`${list.length} datasets`), q('.list-foot', tDs)]).toEqual([true, null]);
    const input = q<HTMLInputElement>('.list-toolbar .lt-search input', tDs)!; typeIn(input, list[0]!.name); const n = cards(tDs).length;
    expect([n < list.length, q('.list-foot', tDs)?.textContent?.includes(`${n} of ${list.length} datasets`)]).toEqual([true, true]);
    typeIn(input, 'zebra'); expect([cards(tDs).length, q('.list-foot', tDs)?.textContent?.includes(`0 of ${list.length} datasets`)]).toEqual([0, true]);
    const { target: tDsLoad } = openRoute('/datasets', () => <Datasets />, { api: 'loading' }); expect([qa('.cards > .card[aria-hidden="true"]', tDsLoad).length > 0, q<HTMLInputElement>('.list-toolbar .lt-search input', tDsLoad)!.disabled]).toEqual([true, false]);
    for (const scenario of ['empty', 'error'] as const) {
      const { target: tState } = openRoute('/datasets', () => <Datasets />, { api: scenario }); await until(() => q('.state', tState)?.textContent?.trim(), `${scenario} state`);
      expect(cards(tState)).toHaveLength(0); expectDisabledToolbar(tState);
      if (scenario === 'error') { expect(pageMeta.ownsCreate).toBe(true); const add = await until(() => qa<HTMLButtonElement>('header button', tState).find((b) => b.textContent?.includes('Add dataset') && b.disabled), 'disabled Add dataset'); expect(document.getElementById(add.getAttribute('aria-describedby') ?? '')?.textContent).toBeTruthy(); }
    }

    const groups = (t: HTMLElement) => qa('table.models tr.group th', t), markOf = (t: HTMLElement, name: string) => qa('table.models tbody tr', t).find((tr) => q('a.name', tr)?.textContent === name)!.querySelector('.best')?.textContent ?? null;
    const apiM = new MockApi('normal', 0), bytesOf = new Map((await apiM.models()).map((m) => [m.name, m.bytes])), { target: tM } = openRoute('/models', () => <Models />, { api: apiM });
    await waitTable(tM, 'table.models', () => !!groups(tM)[0]?.textContent?.includes('split of'), 'the groups');
    expect([groups(tM).map((th) => th.firstElementChild?.textContent), groups(tM).map((th) => th.textContent!.includes('not ranked'))]).toEqual([['Validation split of fasteners', 'Validation split of shapes', 'Validation split of shapes-hard', 'Published weights · split unknown', 'Imported · split unknown'], [false, false, false, true, true]]);
    const published = qa('table.models tbody', tM).find((b) => q('tr.group', b)?.textContent?.includes('Published weights'))!;
    expect([q('a.name', published)?.textContent, q('.best', published), markOf(tM, 'fasteners-n-best'), markOf(tM, 'fasteners-n-f16')]).toEqual(['folo-n', null, 'joint best', 'joint best']);
    const heads = qa('table.models thead th', tM), at = heads.findIndex((th) => th.textContent?.trim() === 'Size'); expect(at).toBeGreaterThan(0);
    for (const tr of qa<HTMLTableRowElement>('table.models tbody tr[data-row]', tM)) { const cell = tr.cells[at]!, unit = q('.size-unit', cell)?.textContent; expect(['B', 'KiB', 'MiB', 'GiB']).toContain(unit); expect(cell.textContent!.trim()).toMatch(new RegExp(`^[0-9,.]+ ${unit}$`)); }
    click(q<HTMLButtonElement>('button', heads[at]!)!); await until(() => heads[at]!.getAttribute('aria-sort'), 'sorted by size');
    for (const body of qa('table.models tbody', tM)) { const sizes = qa('tr[data-row] a.name', body).map((a) => bytesOf.get(a.textContent!)!); expect([sizes, sizes.slice().reverse()]).toContainEqual([...sizes].sort((a, b) => a - b)); }

    const { target: tTrain } = openRoute('/models', () => <Models />, { api: 'train-split' as Scenario });
    await waitTable(tTrain, 'table.models', () => !!groups(tTrain)[0]?.textContent?.includes('split of'), 'train-split groups'); expect(groups(tTrain).map((th) => th.firstElementChild?.textContent)).toContain('Training split of fasteners-mini');

    const emptyApi = new MockApi('empty', 0), sys = emptyApi.system.bind(emptyApi); emptyApi.system = async () => ({ ...(await sys()), data_dir: 'D:/folo-data' });
    const { target: tEmp } = openRoute('/models', () => <Models />, { api: emptyApi }), state = await waitTable(tEmp, 'table.models', (t) => !!q('tr.state', t)?.textContent?.includes('D:/folo-data'), 'empty state');
    expect([q('tr.state', state)!.textContent?.includes('To import a .folo file, copy it into D:/folo-data/models on the server'), q('header', tEmp)?.textContent?.includes('To import a .folo file')]).toEqual([true, false]);

    const sameApi = new MockApi('normal', 0), [models, runs] = [sameApi.models.bind(sameApi), sameApi.runs.bind(sameApi)], best = (await models()).find((m) => m.id === 'm_fast_n')!;
    sameApi.models = async () => [...(await models()), { ...best, id: 'm_fast_n-last', name: 'fasteners-n-last' }];
    sameApi.runs = async () => (await runs()).map((r) => (r.id === best.run_id ? { ...r, status: 'completed', best: { epoch: r.epochs, map50_95: best.metrics!.map50_95 } } : r));
    const { target: tSame } = openRoute('/models', () => <Models />, { api: sameApi }); await waitTable(tSame, 'table.models', (t) => !!t.textContent?.includes('fasteners-n-last') && !!t.textContent?.includes('same as best'), 'same as best');
    expect([markOf(tSame, 'fasteners-n-last'), markOf(tSame, 'fasteners-n-best')]).toEqual(['same as best', 'joint best']);

    const nanApi = new MockApi('normal', 0), runBase = (await nanApi.runs())[0]!;
    const mk = (id: string, name: string, m95: number | null, m50: number | null, runId: string | null) => ({ ...best, id, name, run_id: runId, dataset_id: null, source: 'file' as const, metrics: m95 === null || m50 === null ? null : { ...best.metrics!, map50_95: m95, map50: m50 } });
    nanApi.runs = async () => [{ ...runBase, id: 'run_a', name: 'run-alpha' }, { ...runBase, id: 'run_z', name: 'run-zebra' }];
    nanApi.models = async () => [mk('m_none', 'alpha-missing', null, null, null), mk('m_nan', 'bravo-nan', Number.NaN, Number.NaN, null), mk('m_zero', 'charlie-zero', 0, 0, 'run_z'), mk('m_high', 'delta-high', 0.9, 0.95, 'run_a')];
    const { target: tNan } = openRoute('/models', () => <Models />, { api: nanApi }); await waitTable(tNan, 'table.models', (t) => qa('tbody tr[data-row]', t).length === 4, 'four models');
    const [desc, asc] = [['delta-high', 'charlie-zero', 'alpha-missing', 'bravo-nan'], ['charlie-zero', 'delta-high', 'alpha-missing', 'bravo-nan']]; expect(rowNames(tNan, 'table.models')).toEqual(desc);
    for (const [col, want] of [['mAP50-95', asc], ['mAP50', desc], ['mAP50', asc], ['Source run', desc], ['Source run', asc]] as const) { clickCol(tNan, 'table.models', col); expect(rowNames(tNan, 'table.models')).toEqual(want); }

    const bApi = new MockApi('normal', 0), b0 = (await bApi.benches())[0]!;
    bApi.benches = async () => [{ ...b0, id: 'bn_none', name: 'alpha-no-leader', best: null }, { ...b0, id: 'bn_nan', name: 'bravo-nan', best: { entry_id: 'e0', name: 'nan', score: Number.NaN, partial: false } }, { ...b0, id: 'bn_zero', name: 'charlie-zero', best: { entry_id: 'e1', name: 'zero', score: 0, partial: false } }, { ...b0, id: 'bn_high', name: 'delta-high', best: { entry_id: 'e2', name: 'high', score: 0.91, partial: false } }];
    const { target: tB } = openRoute('/benchmarks', () => <Benchmarks />, { api: bApi }); await waitTable(tB, 'table', (t) => qa('tbody tr[data-row]', t).length === 4, 'four benchmarks');
    for (const want of [['delta-high', 'charlie-zero', 'alpha-no-leader', 'bravo-nan'], ['charlie-zero', 'delta-high', 'alpha-no-leader', 'bravo-nan']]) { clickCol(tB, 'table', 'Leader'); expect(rowNames(tB, 'table')).toEqual(want); }
  });
});
