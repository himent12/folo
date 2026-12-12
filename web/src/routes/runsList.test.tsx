// @vitest-environment happy-dom
// The Runs list (Models and Datasets: listTables.test.tsx): container-query column parity, empty/error states,
// row checkboxes, URL sort/search/filter/selection sync, row menus, dataset removal, and UNIFIED §4 columns.
import { flush as flushSync } from 'fw';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { ApiError, type RunEventHandlers } from '$lib/api/client';
import { MockApi, type Scenario } from '$lib/api/mock';
import type { Run as RunT } from '$lib/api/types';
import { duration } from '$lib/format';
import { parse, router } from '$lib/router';
import { page as pageMeta } from '$lib/shell/crumbs';
import { toast } from '$lib/ui/toast';
import Run from './Run';
import Runs from './Runs';
import {
  btn, click, deferred, expectDisabledToolbar, loadBaseCss, looseHeaders, mountView, openRoute, q, qa, readSource,
  resetSubcase, settle, setViewportWidth, stubMatchMedia, tableColumns, teardownRoute, textOf, typeIn, until,
} from './routeTestHarness.testing';

beforeAll(loadBaseCss);
afterEach(teardownRoute);

const open = (path = '/runs', api: Scenario | MockApi = 'normal') => openRoute(path, () => <Runs />, { api });
const waitTable = (t: HTMLElement, ready: (el: HTMLTableElement) => boolean, what: string) =>
  until(() => { const el = q<HTMLTableElement>('table.runs', t); return el && ready(el) ? el : null; }, what);
const rowIds = (t: HTMLElement) => qa<HTMLElement>('table.runs tbody tr[data-id]', t).map((r) => r.dataset.id!);
const waitRows = (t: HTMLElement) => until(() => (rowIds(t).length ? rowIds(t) : null), 'rows');

const DROPS: [number, string, string[]][] = [
  [1139, 'cq-trend', ['Trend']],
  [1023, 'cq-dur', ['Duration']],
  [927, 'cq-created', ['Created']],
  [831, 'cq-ctx', ['Architecture', 'Dataset']],
];

function expectSameColumns(table: HTMLTableElement) {
  const rules: [number, string][] = [];
  for (const m of readSource('src/routes/Runs.tsx').matchAll(/@container \(max-width: (\d+)px\) \{\s*\.runs :global\(\.(cq-[\w-]+)\) \{([^}]*)\}/g)) {
    expect(m[3]!.trim(), `the declaration under ${m[1]} px`).toBe('display: none;');
    rules.push([Number(m[1]), m[2]!]);
  }
  expect(rules).toEqual(DROPS.map(([w, c]) => [w, c]));
  const cq = (el: Element) => [...el.classList].find((c) => c.startsWith('cq-'));
  const span = (el: Element) => Number(el.getAttribute('colspan') ?? 1);
  const heads = qa('thead th', table);
  const rows = qa('tbody tr', table).map((tr) => [...tr.children]).filter((cells) => cells.every((td) => span(td) === 1));
  expect(rows.length, 'rows').toBeGreaterThan(0);
  for (const [, c, names] of DROPS) expect(heads.filter((th) => cq(th) === c).map((th) => th.textContent?.trim())).toEqual(names);
  for (const cells of rows) expect(cells.length).toBe(heads.length);
  const all = heads.map((th) => th.textContent?.trim());
  for (const width of [1140, ...DROPS.flatMap(([w]) => [w + 1, w])]) {
    const hidden = new Set(DROPS.filter(([w]) => width <= w).map(([, c]) => c));
    const visible = (el: Element) => !hidden.has(cq(el) ?? '');
    const gone = DROPS.filter(([w]) => width <= w).flatMap(([, , names]) => names);
    expect(heads.filter(visible).map((th) => th.textContent?.trim()), `heads at ${width} px`).toEqual(all.filter((h) => !gone.includes(h!)));
    for (const cells of rows) expect(cells.map(visible), `cells at ${width} px`).toEqual(heads.map(visible));
  }
}

describe('Runs table geometry, states, checkboxes, and UNIFIED §4 columns', () => {
  it('keeps column parity loaded/loading, disables toolbar on empty/error, aligns checkbox selection, and renders UNIFIED §4 columns + facts', async () => {
    const api = new MockApi('normal', 0);
    const runsList = await api.runs();
    const done = runsList.find((r) => r.status === 'completed' && r.best && r.dataset)!;
    const { target } = open('/runs', api);
    const loaded = await waitTable(target, (t) => !!q(`tr[data-id="${done.id}"] .cell-cut`, t)?.textContent?.includes(done.dataset!.name), 'the rows');
    expectSameColumns(loaded);
    expect(looseHeaders(loaded)).toEqual(['Run']);

    // UNIFIED §4 columns, header facts, and footer count only when narrowed.
    expect(qa('thead th', loaded).map((th) => th.textContent?.trim())).toEqual([
      'Select for comparison', 'Run', 'Architecture', 'Dataset', 'Status', 'Progress', 'Best mAP50-95', 'Trend', 'Duration', 'Created', 'Actions',
    ]);
    const cells = [...q(`tr[data-id="${done.id}"]`, loaded)!.children];
    const arch = q('.ident', cells[2]!)!;
    expect([arch.textContent, arch.classList.contains('mono'), cells[5]!.textContent?.includes(`${done.epoch} / ${done.epochs}`), cells[6]!.getAttribute('title')]).toEqual([
      done.config.arch, false, true, `Best at epoch ${done.best!.epoch}`,
    ]);
    expect(cells[2]!.getAttribute('title')).toMatch(/^(From |From scratch)/);
    await until(() => q('header .sub', target)?.textContent?.includes(`${runsList.length} runs`), 'header facts');
    const wide = q('header .sub.wide-only', target)!.textContent!.trim();
    expect([wide.split(' · ').length > 2, wide.includes('of training'), q('header .sub.phone-only', target)!.textContent!.trim(), q('.list-foot', target)]).toEqual([
      true, true, wide.split(' · ').slice(0, 2).join(' · '), null,
    ]);

    // Checkbox cell selects without navigating, toggles picking state, and preserves visible column alignment.
    setViewportWidth(820);
    const shown = (el: Element) => getComputedStyle(el).display !== 'none';
    const heads = () => qa('thead th', loaded).filter(shown).map((th) => th.textContent?.trim());
    const before = heads();
    expect([before[0], loaded.classList.contains('pickable'), loaded.classList.contains('picking')]).toEqual(['Select for comparison', false, false]);
    expect(readSource('src/routes/Runs.tsx')).toContain('.runs tbody tr:is(:hover, :focus-within, .on) .check input');
    const go = vi.spyOn(router, 'go');
    const label = q<HTMLLabelElement>('tbody tr[data-row] .check label', loaded)!;
    click(label);
    const id = label.closest('tr')!.dataset.id!;
    expect([go.mock.calls, label.closest('tr')!.classList.contains('on'), loaded.classList.contains('picking')]).toEqual([[[`/runs?sel=${id}`, { replace: true }]], true, true]);
    setViewportWidth(820);
    expect(heads()).toEqual(before);
    for (const n of tableColumns(loaded).rows) expect(n).toBe(before.length);
    go.mockRestore();

    // Loading skeleton + empty/error states.
    const { target: tLoad } = open('/runs', 'loading');
    const skeleton = q<HTMLTableElement>('table.runs', tLoad)!;
    expectSameColumns(skeleton);
    expect([looseHeaders(skeleton), q<HTMLInputElement>('.list-toolbar .lt-search input', tLoad)!.disabled]).toEqual([['Run'], false]);
    let lastUnmount!: () => void;
    for (const scenario of ['empty', 'error'] as const) {
      const { target: tState, unmount } = open('/runs', scenario);
      lastUnmount = unmount;
      const frame = await waitTable(tState, (t) => !!q('tr.state', t), `${scenario} state`);
      expect([q('thead', frame), qa('[aria-sort]', frame).length]).toEqual([null, 0]);
      expectDisabledToolbar(tState);
      if (scenario === 'error') {
        expect(pageMeta.ownsCreate).toBe(true);
        const add = await until(() => qa<HTMLButtonElement>('header button', tState).find((b) => b.textContent?.includes('New run') && b.disabled), 'disabled New run');
        expect(document.getElementById(add.getAttribute('aria-describedby') ?? '')?.textContent).toBeTruthy();
      }
    }
    lastUnmount(); flushSync();
    expect(pageMeta.ownsCreate).toBe(false);
  });
});

describe('Runs: deep links, URL sync, selection cap, row menus, duration, tooltips, and datasets', () => {
  it.each(['finished', 'stopped', 'constructor'])('treats invalid ?status=%s as no filter', async (status) => {
    const { target, api } = open(`/runs?status=${status}`);
    expect((await waitRows(target)).length).toBe((await api.runs()).length);
  });

  it('syncs ?status/?sort/?q/?sel= across URL/Escape return, enforces 4-run cap tooltip, and clears selection returning focus', async () => {
    const { target, api } = open('/runs?status=failed');
    const all = await api.runs();
    const failed = all.filter((r) => r.status === 'failed').length;
    expect(failed).toBeGreaterThan(0);
    await until(() => rowIds(target).length === failed, 'failed rows');
    expect((await until(() => q('.list-foot', target), 'footer')).textContent?.trim()).toBe(`${failed} of ${all.length} runs`);
    const search = q<HTMLInputElement>('.lt-search input', target)!;
    expect(search.type).toBe('search');
    typeIn(search, 'zzz-no-such-run');
    expect(q('.list-foot', target)?.textContent?.trim()).toBe(`0 of ${all.length} runs`);

    const scored = all.filter((r) => r.best).sort((a, b) => b.best!.map50_95 - a.best!.map50_95);
    const { target: tSort } = open(`/runs?sort=map&dir=desc&sel=${scored[0]!.id}`, api);
    await waitRows(tSort);
    expect([
      rowIds(tSort).slice(0, scored.length),
      q('th[aria-sort]', tSort)?.textContent,
      q('th[aria-sort]', tSort)?.getAttribute('aria-sort'),
      q<HTMLInputElement>(`tr[data-id="${scored[0]!.id}"] input[type="checkbox"]`, tSort)?.checked,
    ]).toEqual([scored.map((r) => r.id), expect.stringContaining('Best mAP50-95'), 'descending', true]);

    // Header sort click toggles asc -> default; duplicate ?sel= dedupes; 4-run cap shows tooltip; Clear restores focus.
    const { target: tQ } = open('/runs?q=shapes', api);
    await waitRows(tQ);
    expect(q<HTMLInputElement>('input[aria-label="Filter runs"]', tQ)?.value).toBe('shapes');
    const go = vi.spyOn(router, 'go');
    const head = () => qa<HTMLButtonElement>('th button.sort', tQ).find((b) => b.textContent?.includes('Created'))!;
    click(head());
    expect(go).toHaveBeenLastCalledWith('/runs?q=shapes&sort=created&dir=asc', { replace: true });
    click(head());
    expect(go).toHaveBeenLastCalledWith('/runs?q=shapes', { replace: true });
    go.mockRestore();

    const [firstId, secondId] = [all[0]!.id, all[1]!.id];
    const { target: tDup } = open(`/runs?sel=${firstId},${firstId}`, api);
    await waitRows(tDup);
    const compareEl = () => qa<HTMLElement>('header a, header button', tDup).find((el) => el.textContent?.includes('Compare'))!;
    expect([q('.count', compareEl())?.textContent?.trim(), compareEl().hasAttribute('disabled') || compareEl().getAttribute('aria-disabled') === 'true', q('header .cmp-hint', tDup)?.textContent?.includes('Select one more run to compare')]).toEqual([
      '1', true, true,
    ]);
    click(q<HTMLInputElement>(`tr[data-id="${secondId}"] .check input`, tDup)!);
    expect([q('.count', compareEl())?.textContent?.trim(), compareEl().getAttribute('href'), compareEl().hasAttribute('disabled'), compareEl().getAttribute('aria-disabled')]).toEqual([
      '2', `#/runs/compare?ids=${firstId},${secondId}`, false, null,
    ]);

    const { target: tSel } = open('/runs', api);
    const tbl = await waitTable(tSel, (t) => qa('tbody tr[data-row]', t).length >= 5, 'five rows');
    expect(q('header button[aria-label="Clear selection"]', tSel)).toBeNull();
    const goSel = vi.spyOn(router, 'go').mockImplementation((path) => { history.replaceState(history.state, '', `#${path}`); router.route = parse(location.hash); });
    const boxes = qa<HTMLInputElement>('tbody tr[data-row] .check input', tbl);
    click(boxes[0]!); click(boxes[1]!);
    expect([goSel.mock.calls.length, goSel.mock.calls.at(-1)]).toEqual([2, [`/runs?sel=${rowIds(tSel)[0]},${rowIds(tSel)[1]}`, { replace: true }]]);
    goSel.mockRestore();
    click(boxes[2]!); click(boxes[3]!);
    expect(boxes[4]!.disabled).toBe(true);

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const capped = boxes[4]!.closest<HTMLLabelElement>('label.hit')!;
    capped.dispatchEvent(new Event('pointerenter'));
    vi.advanceTimersByTime(500);
    expect(document.getElementById('folo-tooltip')?.textContent).toBe('Compare up to 4 runs');
    capped.dispatchEvent(new Event('pointerleave'));
    vi.advanceTimersByTime(200);
    vi.useRealTimers();

    const clear = q<HTMLButtonElement>('header button[aria-label="Clear selection"]', tSel)!;
    expect(clear.textContent?.trim()).toBe('Clear');
    clear.focus(); click(clear);
    const searchInput = q('.lt-search input', tSel);
    expect(searchInput).not.toBeNull();
    expect([qa('td.check input:checked', tbl).length, boxes[4]!.disabled, q('header button[aria-label="Clear selection"]', tSel)]).toEqual([
      0, false, null,
    ]);
    expect(document.activeElement).toBe(searchInput);

    // Escape return from /runs/:id restores ?sel=.
    const first = open(`/runs?sel=${firstId},${secondId}`, api);
    await waitRows(first.target);
    router.go(`/runs/${firstId}`); first.unmount(); router.go('/runs');
    const ret = mountView(() => <Runs />);
    await waitRows(ret.target);
    await until(() => location.hash === `#/runs?sel=${firstId},${secondId}` && qa('td.check input:checked', ret.target).length === 2, 'restored selection');
  });

  it('handles ⋯ menus, duration minus paused_s, desktop/phone tooltips, removed datasets, and newly created datasets', async () => {
    const api = new MockApi('normal', 0);
    const runs = await api.runs();
    const done = runs.find((r) => r.status === 'completed' && r.model_id && r.dataset)!;
    const running = runs.find((r) => r.status === 'running')!;
    const resumed = { ...done, started: '2026-11-10T18:00:00Z', finished: '2026-11-11T08:30:00Z', paused_s: 14 * 3600 };
    vi.spyOn(api, 'runs').mockResolvedValue(runs.map((r) => (r.id === done.id ? resumed : r)));

    const { target } = open('/runs', api);
    const row = await until(() => (q(`tr[data-id="${done.id}"] .sub`, target)?.textContent?.includes(done.dataset!.name) ? q(`tr[data-id="${done.id}"]`, target) : null), 'done row');
    expect(qa('td', row).map((td) => td.textContent?.trim())).toContain(duration(30 * 60));
    expect(qa('.sub .truncate', row).find((e) => e.textContent?.trim() === done.dataset!.name)?.getAttribute('title')).toBe(done.dataset!.name);

    const doneBtn = q<HTMLButtonElement>(`tr[data-id="${done.id}"] td.act button`, target)!;
    click(doneBtn);
    expect(qa('[role="menuitem"]').map((e) => e.textContent?.trim())).toEqual(['Open model', 'Try in Playground', 'Delete run']);
    click(doneBtn);

    click(q<HTMLButtonElement>(`tr[data-id="${running.id}"] td.act button`, target)!);
    const items = qa<HTMLElement>('[role="menuitem"]');
    expect([items.map((e) => e.textContent?.trim()), items[0]!.getAttribute('href')]).toEqual([['Open run', 'Stop'], `#/runs/${running.id}`]);
    click(items[1]!);
    expect(q('dialog[open]')?.textContent).toContain(`Stop ${running.name}?`);

    // Removed dataset shows "(removed)" without raw id; newly created dataset re-reads once without "(removed)".
    const aRem = new MockApi('normal', 0);
    const doneRem = (await aRem.runs()).find((r) => r.status === 'completed' && r.dataset)!;
    await aRem.deleteDataset(doneRem.config.dataset_id);
    const { target: tRem } = open('/runs', aRem);
    await until(() => q(`tr[data-id="${doneRem.id}"]`, tRem)?.textContent?.includes(`${doneRem.dataset!.name} (removed)`), 'removed dataset');
    expect(q('table.runs tbody', tRem)!.textContent).not.toMatch(/ds_/);

    const aNew = new MockApi('normal', 0);
    const all = aNew.datasets.bind(aNew);
    let calls = 0;
    vi.spyOn(aNew, 'datasets').mockImplementation(async (...a) => {
      const list = await all(...a);
      return calls++ === 0 ? list.filter((d) => d.id !== done.config.dataset_id) : list;
    });
    const { target: tNew } = open('/runs', aNew);
    const seen: string[] = [];
    await until(() => {
      const s = q(`tr[data-id="${done.id}"]`, tNew)?.textContent ?? '';
      seen.push(s);
      return calls >= 2 && s.includes(done.dataset!.name);
    }, 're-read datasets');
    expect([q(`tr[data-id="${done.id}"]`, tNew)?.textContent?.includes('(removed)'), seen.some((t) => t.includes('(removed)'))]).toEqual([false, false]);

    stubMatchMedia(true);
    const { target: tPhone } = open('/runs', api);
    const pRow = await until(() => qa<HTMLElement>('.rows li', tPhone).find((l) => q('.name', l)?.textContent?.trim() === done.name && q('.r-meta', l)?.textContent?.includes(done.dataset!.name)), 'phone row');
    expect([q('.name', pRow)?.getAttribute('title'), qa('.r-meta .truncate', pRow).find((e) => e.textContent?.trim() === done.dataset!.name)?.getAttribute('title')]).toEqual([done.name, done.dataset!.name]);
  });

  it('manages queue order, 409 rollback, feature gating, cloud hand-over phases, wait estimates, and SSE Start-next race', async () => {
    const qRow = (t: HTMLElement, id: string) => q<HTMLTableRowElement>(`table.runs tr[data-id="${id}"]`, t)!;
    const place = (t: HTMLElement, id: string) => q('.place', qRow(t, id))?.textContent?.trim();
    const openMenu = (t: HTMLElement, id: string) => (click(q<HTMLButtonElement>('td.act button', qRow(t, id))!), qa<HTMLButtonElement>('[role="menuitem"]', qRow(t, id)));
    const openQ = async (api = new MockApi('normal', 0), waitBtn = true) => {
      const res = open('/runs', api);
      await until(() => q(waitBtn ? 'tr[data-id="run_q7c5"] td.act button' : 'tr[data-id="run_q7c5"]', res.target), 'runs loaded');
      return res;
    };

    const api = new MockApi('normal', 0);
    const { target } = await openQ(api);
    expect([place(target, 'run_q4n2'), place(target, 'run_q7c5'), openMenu(target, 'run_7d1e').map(textOf)]).toEqual(['1st in queue', '2nd in queue', ['Open run', 'Stop']]);
    click(document.body);
    expect(openMenu(target, 'run_q4n2').map(textOf)).toEqual(['Move down', 'Remove from queue']);
    const q7Menu = openMenu(target, 'run_q7c5');
    expect(q7Menu.map(textOf)).toEqual(['Start next', 'Move up', 'Remove from queue']);

    const move = vi.spyOn(api, 'moveRun'), ok = vi.spyOn(toast, 'success');
    click(q7Menu.find((b) => textOf(b) === 'Start next')!);
    expect([place(target, 'run_q7c5'), place(target, 'run_q4n2')]).toEqual(['1st in queue', '2nd in queue']);
    await until(() => ok.mock.calls.length > 0, 'success toast');
    expect(ok).toHaveBeenCalledWith('fasteners-m starts next', 'When fasteners-s finishes.');
    expect(move).toHaveBeenCalledWith('run_q7c5', { action: 'start' });
    expect(Object.fromEntries((await api.runs()).filter((r) => r.queue_position).map((r) => [r.id, r.queue_position]))).toEqual({ run_q7c5: 1, run_q4n2: 2 });

    // 409 rollback & no-queue-control gating
    const api2 = new MockApi('normal', 0);
    const { target: t2 } = await openQ(api2);
    const gate = deferred<never>();
    vi.spyOn(api2, 'moveRun').mockReturnValue(gate.promise);
    const info = vi.spyOn(toast, 'info');
    click(openMenu(t2, 'run_q7c5').find((b) => textOf(b) === 'Move up')!);
    expect(place(t2, 'run_q7c5')).toBe('1st in queue');
    gate.reject(new ApiError(409, 'run_not_queued', "run 'run_q7c5' is running, not waiting in the queue"));
    await until(() => place(t2, 'run_q7c5') === '2nd in queue', 'rolled back');
    expect(info).toHaveBeenCalledWith('It already started', 'fasteners-m left the queue before the move.');

    const apiNoQ = new MockApi('normal', 0);
    vi.spyOn(apiNoQ, 'system').mockResolvedValue({ cpu: { name: 'cpu', threads: 1, util: 0 }, memory: { used_bytes: 0, total_bytes: 1 }, gpus: [], features: [] });
    const { target: tNoQ } = await openQ(apiNoQ, false);
    await new Promise((r) => setTimeout(r, 20)); flushSync();
    expect([qa('td.act button[aria-label^="Queue actions"]', tNoQ).length, openMenu(tNoQ, 'run_q7c5').map(textOf), place(tNoQ, 'run_q7c5')]).toEqual([0, ['Open run', 'Remove from queue'], undefined]);

    // Cloud hand-over phase on desktop, phone, and detail page
    const apiC = new MockApi('cloud-upload', 0), listC = apiC.runs.bind(apiC);
    vi.spyOn(apiC, 'runs').mockImplementation(async () => (await listC()).map((r) => (r.id === 'run_c9e4' ? { ...r, queue_position: 3 } : r)));
    const { target: tC } = await openQ(apiC);
    const badge = q('.badge', qRow(tC, 'run_c9e4'))!;
    expect([badge.textContent?.trim(), badge.classList.contains('queued'), place(tC, 'run_c9e4'), openMenu(tC, 'run_c9e4').map(textOf)]).toEqual(['Uploading data', true, undefined, ['Open run', 'Stop']]);
    click(document.body);
    stubMatchMedia(true);
    const { target: tCP } = open('/runs', apiC);
    expect((await until(() => q('ul.rows a[href$="/runs/run_c9e4"] .r-meta', tCP), 'phone row')).textContent).toMatch(/^Uploading data/);
    resetSubcase();
    const { target: tPage } = openRoute('/runs/run_c9e4', () => <Run />, { api: 'cloud-upload' });
    expect((await until(() => q('.badge', tPage), 'page badge')).textContent?.trim()).toBe('Uploading data');

    // Wait estimates & Start-next 409/SSE race
    const openWaitLine = async (a: MockApi) => {
      const { target: t } = openRoute('/runs/run_q7c5', () => <Run />, { api: a });
      const text = await until(() => qa('p, div', t).map((e) => e.textContent ?? '').find((x) => /Starts (in|after)/.test(x) && /\(.*\)\./.test(x)), 'queue line');
      return { target: t, text: text.replace(/\s+/g, ' ') };
    };
    const { text: noEst } = await openWaitLine(new MockApi('no-throughput', 0));
    expect([/Starts in about/.test(noEst), /Starts in more than|Starts after/.test(noEst), /not known yet/.test(noEst)]).toEqual([false, true, true]);
    const apiW = new MockApi('normal', 0), runsW = apiW.runs.bind(apiW);
    vi.spyOn(apiW, 'runs').mockImplementation(async (...a) => (await runsW(...a)).map((r): RunT => (r.status === 'running' ? { ...r, epoch: 1, step: 3, steps_per_epoch: 50, eta_s: 23 } : r)));
    const { target: tW, text: wText } = await openWaitLine(apiW);
    expect([wText.includes('23s left'), wText.includes('time left not known yet'), /about (under|~)/.test(wText), /more than \d+s/.test(wText), q('#queue', tW)?.textContent?.includes('23s left')]).toEqual([false, true, false, false, false]);

    const apiR = new MockApi('normal', 0);
    let handlers: RunEventHandlers = {};
    vi.spyOn(apiR, 'runEvents').mockImplementation((_id, h) => ((handlers = h), () => {}));
    const { target: tR } = openRoute('/runs/run_q7c5', () => <Run />, { api: apiR });
    const start = await until(() => btn(tR, /Start next/, '.callout button'), 'Start next button');
    const queued = await apiR.run('run_q7c5'), held = deferred<typeof queued>(), real = apiR.run.bind(apiR);
    let first = true;
    vi.spyOn(apiR, 'run').mockImplementation((id: string) => (first ? ((first = false), held.promise) : real(id)));
    vi.spyOn(apiR, 'moveRun').mockRejectedValue(new ApiError(409, 'run_not_queued', "run 'run_q7c5' is starting, not waiting in the queue"));
    start.click(); await until(() => !first, 'refresh requested');
    handlers.status?.({ status: 'running', error: null, steps_per_epoch: 50, epochs: queued.epochs }); flushSync();
    expect(q('.badge', tR)?.textContent?.trim()).toBe('Running');
    held.resolve({ ...queued, status: 'queued', queue_position: null }); await settle(2);
    expect(q('.badge', tR)?.textContent?.trim()).toBe('Running');
  });
});
