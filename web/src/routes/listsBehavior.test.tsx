// @vitest-environment happy-dom
// Consolidated cross-list behavior tests: empty-server first steps, single-DOM responsive lists,
// URL filter/sort sync + empty-state recovery, and shared `watched.source` reuse across routes.
import { flush as flushSync } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import { Resource } from '$lib/api/resource';
import { runsChanged } from '$lib/api/runs';
import type { Dataset } from '$lib/api/types';
import { router } from '$lib/router';
import { watched } from '$lib/shell/runList';
import BenchLoop from './BenchLoop';
import Benchmarks from './Benchmarks';
import Datasets from './Datasets';
import { datasetsChanged } from './datasets/changes';
import LabelJobs from './LabelJobs';
import Models from './Models';
import Overview from './Overview';
import Playground from './Playground';
import Run from './Run';
import RunCompare from './RunCompare';
import RunNew from './RunNew';
import Runs from './Runs';
import {
  btn, chooseOpt, click, deferred, mountView, onTeardown, openRoute, q, qa, resetSubcase, settle,
  setupHub, setViewportWidth, stubDialogEnv, stubMatchMedia, teardownRoute, typeIn, until,
} from './routeTestHarness.testing';

afterEach(teardownRoute);

const waitEmptyAction = (t: HTMLElement, match?: string) =>
  until(() => { const el = q<HTMLAnchorElement>('.empty .actions a', t); return el && (!match || el.textContent?.includes(match)) ? el : null; }, match ?? 'empty action');

async function mountSharedSource() {
  let shared!: Resource<Awaited<ReturnType<typeof hub.api.runs>>>;
  function ShellSource() { shared = new Resource((s) => hub.api.runs(s)); watched.source = shared; return <div />; }
  mountView(() => <ShellSource />);
  await until(() => shared.data, 'shared runs data');
  return shared;
}

function expectPoliteStatus(target: HTMLElement) {
  const [filterStatus, liveNote] = [q<HTMLElement>('[data-filter-status]', target)!, q<HTMLElement>('[data-live-note]', target)!];
  for (const el of [filterStatus, liveNote]) expect([el.getAttribute('role'), el.getAttribute('aria-live')]).toEqual(['status', 'polite']);
  return { filterStatus, liveNote };
}

describe('Empty server first steps & header actions', () => {
  it.each([
    ['Runs', () => <Runs />, '/runs'], ['Models', () => <Models />, '/models'], ['Playground', () => <Playground />, '/playground'],
  ] as [string, () => JSX.Element, string][])('%s asks for Add dataset when empty, New run with a dataset, and reacts to late/cross-tab updates', async (_name, renderPage, path) => {
    const [one] = await new MockApi('normal', 0).datasets();
    const { target: tEmpty } = openRoute(path, renderPage, { api: 'empty' });
    const addLink = await waitEmptyAction(tEmpty, 'Add dataset');
    expect([addLink.getAttribute('href'), tEmpty.textContent?.includes('dataset first')]).toEqual(['#/datasets?add=folder', true]);

    const apiOne = new MockApi('empty', 0), asked = deferred();
    apiOne.datasets = async () => (asked.resolve(), [one!]);
    const { target: tOne } = openRoute(path, renderPage, { api: apiOne });
    await asked.promise; await settle();
    const newRun = await waitEmptyAction(tOne);
    expect([newRun.textContent?.includes('New run'), newRun.getAttribute('href')]).toEqual([true, '#/runs/new']);

    const apiLate = new MockApi('empty', 0), late = deferred<Dataset[]>();
    apiLate.datasets = () => late.promise;
    const { target: tLate } = openRoute(path, renderPage, { api: apiLate });
    expect((await waitEmptyAction(tLate)).textContent).toContain('New run');
    late.resolve([]); await settle();
    expect((await waitEmptyAction(tLate, 'Add dataset')).getAttribute('href')).toBe('#/datasets?add=folder');

    for (const how of ['tab', 'visibility'] as const) {
      const apiFlip = new MockApi('empty', 0);
      let list: Dataset[] = [];
      apiFlip.datasets = async () => list;
      const { target: tFlip } = openRoute(path, renderPage, { api: apiFlip });
      await waitEmptyAction(tFlip, 'Add dataset');
      list = [one!];
      if (how === 'visibility') document.dispatchEvent(new Event('visibilitychange')); else datasetsChanged();
      expect((await waitEmptyAction(tFlip, 'New run')).getAttribute('href')).toBe('#/runs/new');
    }

    const apiRace = new MockApi('empty', 0), early: ((v: Dataset[]) => void)[] = [];
    let added = false;
    apiRace.datasets = () => (added ? Promise.resolve([one!]) : new Promise<Dataset[]>((r) => early.push(r)));
    const { target: tRace } = openRoute(path, renderPage, { api: apiRace });
    await until(() => early.length > 0, 'datasets requested');
    added = true; document.dispatchEvent(new Event('visibilitychange'));
    for (const answer of early) answer([]);
    await settle();
    const afterRace = await waitEmptyAction(tRace, 'New run');
    await settle();
    expect([afterRace.textContent?.includes('New run'), q('a[href="#/datasets?add=folder"]', tRace), afterRace.getAttribute('href')]).toEqual([true, null, '#/runs/new']);
  });

  it.each([['Runs', () => <Runs />, '/runs'], ['Overview', () => <Overview />, '/']] as [string, () => JSX.Element, string][])('%s flips header Add dataset <-> New run on dataset add/delete', async (_name, renderPage, path) => {
    const [one] = await new MockApi('normal', 0).datasets();
    const api0 = new MockApi('normal', 0); api0.datasets = async () => [];
    const { target: t0 } = openRoute(path, renderPage, { api: api0 });
    await until(() => q('a[href="#/datasets?add=folder"]', t0), 'Add dataset');
    expect(q('a[href="#/runs/new"]', t0)).toBeNull();
    for (const deleting of [true, false]) {
      const api = new MockApi('normal', 0), asked = deferred();
      let list: Dataset[] = deleting ? [one!] : [];
      api.datasets = async () => (asked.resolve(), list);
      const { target } = openRoute(path, renderPage, { api });
      await asked.promise; await settle();
      const waitHeader = (want: string) => until(() => { const hrefs = qa('header .actions a', target).map((a) => a.getAttribute('href')); return hrefs.includes(want) ? hrefs : null; }, want);
      await waitHeader(deleting ? '#/runs/new' : '#/datasets?add=folder');
      list = deleting ? [] : [one!];
      document.dispatchEvent(new Event('visibilitychange'));
      expect(await waitHeader(deleting ? '#/datasets?add=folder' : '#/runs/new')).not.toContain(deleting ? '#/runs/new' : '#/datasets?add=folder');
    }
  });
});

describe('Single-DOM responsive lists', () => {
  it.each([
    ['Runs', () => <Runs />, '/runs', 'table.runs tbody tr[data-row]', 'ul.rows li'],
    ['Models', () => <Models />, '/models', 'table.models tbody tr[data-row]', 'div.rows section li'],
    ['Datasets', () => <Datasets />, '/datasets', 'ul.cards > li.card', '.phone-list ul.rows li.m-row'],
    ['Benchmarks', () => <Benchmarks />, '/benchmarks', 'table.benches tbody tr[data-row]', 'ul.rows li'],
    ['LabelJobs', () => <LabelJobs />, '/datasets/label', 'table.jobs tbody tr[data-row]', 'ul.rows li.m-row'],
  ] as [string, () => JSX.Element, string, string, string][])('%s mounts desktop OR phone DOM, swaps on resize, and keeps phone empty state', async (name, renderPage, path, desktopSel, phoneSel) => {
    const media = stubMatchMedia(false);
    const { target } = openRoute(path, renderPage, { api: 'normal', syncHistory: false });
    await until(() => q(desktopSel, target), `${name} desktop`);
    expect([qa(desktopSel, target).length > 0, q(phoneSel, target)]).toEqual([true, null]);
    media.setPhone(true);
    await until(() => q(phoneSel, target), `${name} phone`);
    expect([q(desktopSel, target), qa(phoneSel, target).length > 0]).toEqual([null, true]);
    media.setPhone(false);
    await until(() => q(desktopSel, target), `${name} desktop restored`);
    expect(q(phoneSel, target)).toBeNull();
    media.setPhone(true);
    const { target: tEmpty } = openRoute(path, renderPage, { api: 'empty', syncHistory: false });
    await until(() => q('.empty, .state', tEmpty), `${name} phone empty`);
    expect([q(phoneSel, tEmpty), q(desktopSel, tEmpty)]).toEqual([null, null]);
  });

  it('Models swaps group control, Datasets skips phone mosaics, and Benchmarks supports phone sort + dir toggle', async () => {
    const media = stubMatchMedia(false);
    const { target: tMod } = openRoute('/models', () => <Models />, { api: 'normal', syncHistory: false });
    await until(() => q('table.models tbody tr[data-row]', tMod), 'models desktop');
    expect([Boolean(q('.lt-filter .seg', tMod)), q('.lt-filter .ds-pick', tMod)]).toEqual([true, null]);
    media.setPhone(true);
    await until(() => q('.lt-filter .ds-pick select', tMod), 'models phone picker');
    expect(q('.lt-filter .seg', tMod)).toBeNull();

    resetSubcase(); stubMatchMedia(true); vi.stubGlobal('IntersectionObserver', undefined);
    const api = new MockApi('normal', 0), imagesSpy = vi.spyOn(api, 'datasetImages');
    const { target: tDs } = openRoute('/datasets', () => <Datasets />, { api, syncHistory: false });
    await until(() => qa('.phone-list ul.rows li.m-row', tDs).length > 0, 'phone dataset rows');
    expect([q('ul.cards', tDs), imagesSpy.mock.calls.length]).toEqual([null, 0]);

    resetSubcase();
    const bMedia = stubMatchMedia(false);
    const { target: tB } = openRoute('/benchmarks', () => <Benchmarks />, { api: 'normal', syncHistory: false });
    await until(() => q('table.benches tbody tr[data-row]', tB), 'benchmarks desktop');
    expect(q('#benches-sort', tB)).toBeNull();
    bMedia.setPhone(true);
    const select = await until(() => q<HTMLSelectElement>('#benches-sort', tB), 'phone sort');
    const rowNames = () => qa('ul.rows li .name', tB).map((el) => el.textContent?.trim());
    chooseOpt(select, 'images');
    expect([router.route.query.get('sort'), router.route.query.get('dir')]).toEqual(['images', 'desc']);
    const descOrder = rowNames();
    click(q<HTMLButtonElement>('.lt-sort button', tB)!);
    expect(router.route.query.get('dir')).toBe('asc');
    expect(rowNames().at(-1)).toBe(descOrder[0]);
  });
});

describe('URL filter/sort sync, empty-state recovery, and shared watched.source', () => {
  it('syncs Datasets, Models, and Runs URL state without pushState and recovers empty filters with focus', async () => {
    stubDialogEnv(); setupHub('normal');
    const [push, go] = [vi.spyOn(history, 'pushState'), vi.spyOn(router, 'go')];
    const { target, unmount } = openRoute('/datasets?format=yolo&sort=images&q=fast', () => <Datasets />);
    await settle(14);
    const search = q<HTMLInputElement>('input[aria-label="Filter datasets"]', target)!;
    expect([search.value, q<HTMLSelectElement>('#datasets-sort', target)!.value, q('[role="radio"][aria-checked="true"]', target)?.textContent?.includes('YOLO')]).toEqual(['fast', 'images', true]);
    typeIn(search, 'zebra');
    expect([go.mock.calls.at(-1), location.hash, push.mock.calls.length, q('.empty', target)?.textContent?.includes('No YOLO datasets match "zebra".')]).toEqual([['/datasets?format=yolo&sort=images&q=zebra', { replace: true }], '#/datasets?format=yolo&sort=images&q=zebra', 0, true]);
    const { filterStatus, liveNote } = expectPoliteStatus(target);
    const clear = btn(target, 'Clear filters');
    clear.focus(); click(clear); await Promise.resolve();
    expect([search.value, location.hash, liveNote.textContent, document.activeElement === search]).toEqual(['', '#/datasets?sort=images', 'Cleared dataset filters.', true]);
    expect(filterStatus.textContent).toMatch(/^Showing all \d+ datasets\.$/);

    router.go('/datasets/ds_fasteners'); unmount(); router.go('/datasets');
    const ret = mountView(() => <Datasets />); await settle(14);
    expect([location.hash, q<HTMLSelectElement>('#datasets-sort', ret.target)!.value]).toEqual(['#/datasets?sort=images', 'images']);
    router.go('/datasets?format=coco&q=shapes', { replace: true }); flushSync();
    expect([q<HTMLInputElement>('input[aria-label="Filter datasets"]', ret.target)!.value, q('[role="radio"][aria-checked="true"]', ret.target)?.textContent?.includes('COCO')]).toEqual(['shapes', true]);

    const { target: tAdd } = openRoute('/datasets?add=folder', () => <Datasets />); await settle(14);
    const dlg = () => q<HTMLDialogElement>('dialog', tAdd)!, s2 = q<HTMLInputElement>('input[aria-label="Filter datasets"]', tAdd)!;
    expect(dlg().open).toBe(true);
    typeIn(s2, 'fast'); expect(location.hash).toBe('#/datasets?add=folder&q=fast');
    router.go('/datasets?q=fast', { replace: true }); flushSync(); expect([dlg().open, s2.value]).toEqual([false, 'fast']);
    router.go('/datasets?add=folder&q=fast', { replace: true }); flushSync(); expect(dlg().open).toBe(true);
    click(q<HTMLButtonElement>('dialog button[aria-label="Close"]', tAdd)!); expect([dlg().open, location.hash]).toEqual([false, '#/datasets?q=fast']);
    onTeardown(router.holdWhile((to) => to.name === 'dataset'));
    router.go('/datasets/ds_fasteners'); typeIn(s2, 'fast2');
    expect([router.location.name, location.hash]).toEqual(['dataset', '#/datasets/ds_fasteners']);

    // Models & Runs
    resetSubcase(); stubDialogEnv();
    const push2 = vi.spyOn(history, 'pushState'), baseApi = new MockApi('normal', 0);
    const realRuns = await baseApi.runs(), runsGate = deferred<typeof realRuns>();
    vi.spyOn(baseApi, 'runs').mockReturnValue(runsGate.promise);
    const { target: tHold } = openRoute('/models?group=ds_fasteners:val', () => <Models />, { api: baseApi });
    await settle(6); expect([q('.empty', tHold), q('[data-filter-status]', tHold)?.textContent]).toEqual([null, '']);
    runsGate.resolve(realRuns); await settle(10); expect(qa('table.models tbody tr[data-row]', tHold).length).toBeGreaterThan(0);

    const { target: tM, unmount: umM } = openRoute('/models?group=~published&sort=bytes&dir=asc&q=coco', () => <Models />, { api: 'normal' });
    await settle(18); push2.mockClear();
    const mSearch = q<HTMLInputElement>('input[aria-label="Filter models"]', tM)!;
    expect([mSearch.value, qa('table.models thead th', tM).find((th) => th.textContent?.trim() === 'Size')!.getAttribute('aria-sort'), qa('table.models tbody tr[data-row]', tM).length]).toEqual(['coco', 'ascending', 1]);
    typeIn(mSearch, 'no-match-xyz');
    expect([location.hash, push2.mock.calls.length, q('.empty', tM)?.textContent?.includes('No models in Published weights match "no-match-xyz".')]).toEqual(['#/models?group=%7Epublished&q=no-match-xyz&sort=bytes&dir=asc', 0, true]);
    const mClear = btn(tM, 'Clear filters'); mClear.focus(); click(mClear); await Promise.resolve();
    expect([mSearch.value, location.hash, document.activeElement === mSearch]).toEqual(['', '#/models?sort=bytes&dir=asc', true]);
    router.go('/models?group=ds_deleted:val', { replace: true }); flushSync();
    expect([q('.empty', tM)?.textContent?.includes('No models match the selected group filter.'), q<HTMLButtonElement>('[role="radiogroup"] button[role="radio"][tabindex="0"]', tM)?.textContent?.includes('Unknown group')]).toEqual([true, true]);
    router.go('/models/m_fast_n'); umM(); router.go('/models');
    const retM = mountView(() => <Models />); await settle(10);
    expect(location.hash).toBe('#/models?group=ds_deleted%3Aval');
    setViewportWidth(390); flushSync(); await Promise.resolve();
    const mSel = q<HTMLSelectElement>('#models-ds', retM.target)!;
    expect([mSel.value, mSel.selectedOptions[0]?.textContent?.includes('Unknown group')]).toEqual(['ds_deleted:val', true]);

    setViewportWidth(1280);
    const { target: tREmpty } = openRoute('/runs?status=failed', () => <Runs />, { api: 'empty' }); await settle(12);
    expect(q('[data-filter-status]', tREmpty)?.textContent).toBe('');
    const { target: tRuns } = openRoute('/runs?status=failed&q=no-such-run', () => <Runs />, { api: 'normal' }); await settle(16); push2.mockClear();
    const rSearch = q<HTMLInputElement>('input[aria-label="Filter runs"]', tRuns)!, rSt = expectPoliteStatus(tRuns);
    expect([rSearch.value, q('.empty', tRuns)?.textContent?.includes('No failed runs match "no-such-run".')]).toEqual(['no-such-run', true]);
    const rClear = btn(tRuns, 'Clear filters'); rClear.focus(); click(rClear); await Promise.resolve();
    expect([rSearch.value, location.hash, push2.mock.calls.length, rSt.liveNote.textContent, document.activeElement === rSearch]).toEqual(['', '#/runs', 0, 'Cleared run filters.', true]);
    expect(rSt.filterStatus.textContent).toMatch(/^Showing all \d+ runs\.$/);
  });

  it('reuses watched.source across routes, invalidates on runsChanged, and confirms missing RunCompare IDs', async () => {
    const api = setupHub('normal', { bumpEpoch: true }), runsSpy = vi.spyOn(api, 'runs');
    const shared = await mountSharedSource();
    expect(runsSpy).toHaveBeenCalledTimes(1);
    const id = shared.data![0]!.id;
    for (const [path, renderPage] of [
      ['/runs', () => <Runs />], [`/runs/${id}`, () => <Run />], ['/models', () => <Models />], ['/playground', () => <Playground />],
      [`/runs/compare?ids=${id}`, () => <RunCompare />], ['/runs/new', () => <RunNew />], ['/benchmarks/bench_01/loops/loop_01', () => <BenchLoop />],
    ] as [string, () => JSX.Element][]) {
      const v = openRoute(path, renderPage, { replace: false, syncHistory: false });
      await Promise.resolve(); flushSync(); v.unmount();
    }
    expect(runsSpy).toHaveBeenCalledTimes(1);

    resetSubcase();
    const api2 = setupHub('normal', { bumpEpoch: true }), baseRuns = await api2.runs();
    let list = baseRuns, call = 0;
    const held = deferred(), spy2 = vi.spyOn(api2, 'runs').mockImplementation(async () => list);
    const sh2 = await mountSharedSource(), upd = sh2.updated;
    expect([upd !== null, spy2.mock.calls.length]).toEqual([true, 1]);
    list = baseRuns.slice(1);
    spy2.mockImplementation(async () => (++call === 1 && (await held.promise), list));
    runsChanged(); expect(sh2.updated).toBe(upd);
    const { target } = openRoute('/runs', () => <Runs />, { replace: false, syncHistory: false });
    expect(target.textContent).not.toContain(baseRuns[0]!.name);
    held.resolve(); await until(() => target.textContent?.includes(baseRuns[1]!.name), 'updated runs');
    expect(target.textContent).not.toContain(baseRuns[0]!.name);

    resetSubcase();
    const api3 = setupHub('normal', { bumpEpoch: true }), done = (await api3.runs()).filter((r) => r.status !== 'queued');
    const a = done[0]!, fresh = { ...a, id: 'run_fresh_ext', name: 'fresh-ext' };
    let current = done;
    vi.spyOn(api3, 'runs').mockImplementation(async () => current);
    const realM = api3.runMetrics.bind(api3);
    vi.spyOn(api3, 'runMetrics').mockImplementation((rid, s) => realM(rid === fresh.id ? a.id : rid, s));
    await mountSharedSource();
    current = [...done, fresh];
    const first = openRoute(`/runs/compare?ids=${a.id},${fresh.id}`, () => <RunCompare />, { replace: false, syncHistory: false });
    await until(() => first.target.textContent?.includes('fresh-ext'), 'fresh run');
    expect(router.route.query.get('ids')).toBe(`${a.id},${fresh.id}`);
    first.unmount(); current = done;
    openRoute(`/runs/compare?ids=${a.id},run_deleted`, () => <RunCompare />, { replace: false, syncHistory: false });
    await until(() => router.route.query.get('ids') === a.id, 'deleted run dropped');
  });
});
