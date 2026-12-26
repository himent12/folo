// @vitest-environment happy-dom
// Compare runs: phone two-at-a-time pagination & baseline persistence, desktop side-by-side diffs & shortcuts,
// live polling/recovery/partial failure, slot reclamation, 404 loop guard, Precision metric, and phone sheet resize.
import { flush as flushSync, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, hub, type Api } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Run } from '$lib/api/types';
import { metric } from '$lib/format';
import { router } from '$lib/router';
import { watched } from '$lib/shell/runList';
import RunWatch from '$lib/shell/RunWatch';
import { gChord } from '$lib/shell/shortcuts';
import { COMPARE_READ_TIMEOUT_MS } from './compare/state';
import {
  btn, captureDownloads, chooseOpt, click, deferred, hostEl, openRoute, pressKey, q, qa, resetSubcase,
  setupHub, setViewportWidth, stubClientSize, stubClipboard, stubDescriptor, stubDialogEnv, teardownRoute, tickFake, until,
} from './routeTestHarness.testing';
import { makeCloud } from './run/testHelpers';
import { emaSetting } from './run/runModel';
import RunCompare, { COMPARE_POLL_MS } from './RunCompare';

let api: MockApi;
beforeEach(() => { stubDialogEnv(); api = setupHub('normal'); });
afterEach(teardownRoute);

const chipText = (t: HTMLElement, name: string) => qa('.chip', t).find((el) => el.textContent?.includes(name))?.textContent ?? '';
const chipButtons = (t: HTMLElement) => qa<HTMLButtonElement>('.chip button.key', t);
const tableBaseline = (table: Element) => q('thead .base-tag', table)?.closest('th')?.querySelector('.th-name')?.textContent;
const openCompare = (ids: string[], width = 1440) => (setViewportWidth(width), openRoute(`/runs/compare?ids=${ids.join(',')}`, () => <RunCompare />, { syncHistory: false }));
const completedRuns = async (n: number) => (await api.runs()).filter((r) => r.status === 'completed').slice(0, n);
const nonQueuedRuns = async (n: number) => (await api.runs()).filter((r) => r.status !== 'queued').slice(0, n);

describe('Compare runs: phone pagination, desktop diffs, shortcuts, and deep links', () => {
  it('pages two-at-a-time on phone independently of chip emphasis and resets removed baseline', async () => {
    const runs = await nonQueuedRuns(4);
    expect([runs.length, new Set(runs.map((r) => r.best?.epoch)).size]).toEqual([4, 4]);
    const [names, all] = [runs.map((r) => r.name), runs.map((r) => r.id)];
    const { target } = openCompare(all, 390);
    const table = await until(() => q('#cmp-table table.two', target), 'paired table');
    await until(() => qa('tbody tr', table).some((tr) => q('td.k', tr)?.textContent === 'Precision · recall' && tr.textContent?.includes('ep ')), 'precision · recall');

    const check = (baseline: string, other: string) => {
      expect([qa('thead th', table).slice(1).map((th) => q('.th-name', th)?.textContent), q('colgroup', table), Boolean(qa('thead th', table)[1]!.querySelector('.base-tag'))]).toEqual([[baseline, other], null, true]);
      const rows = qa('tbody tr:not(.fold)', table);
      expect(rows.length).toBeGreaterThan(3);
      for (const tr of rows) expect(qa('td', tr)).toHaveLength(3);
      const cells = qa('td', rows.find((tr) => q('td.k', tr)?.textContent === 'Precision · recall')!).slice(1).map((td) => td.textContent ?? '');
      [baseline, other].forEach((n, i) => { const ep = runs.find((r) => r.name === n)?.best?.epoch; expect(cells[i]).toContain(ep != null ? `ep ${ep}` : '—'); });
    };

    check(names[0]!, names[1]!);
    click(q<HTMLButtonElement>('button[aria-label="Next run"]', target)!); check(names[0]!, names[2]!);
    const chipD = chipButtons(target).find((b) => b.textContent === names[3])!;
    click(chipD); expect(chipD.getAttribute('aria-pressed')).toBe('true'); check(names[0]!, names[2]!);
    const swap = q<HTMLButtonElement>(`#cmp-table button[aria-label="Swap baseline to ${names[2]}"]`, target)!;
    swap.focus(); click(swap); check(names[2]!, names[0]!);
    await until(() => document.activeElement === q('thead .base-tag', table)?.closest('th'), 'baseline column focus');
    click(chipButtons(target).find((b) => b.textContent === names[1])!); check(names[2]!, names[0]!);
    click(q<HTMLButtonElement>('button[aria-label="Next run"]', target)!);
    const secondHead = qa('#cmp-table thead th .th-name', target)[1]?.textContent ?? '';
    check(names[2]!, secondHead); expect(secondHead).not.toBe(names[0]);

    const heads = (t: HTMLElement) => qa('#cmp-table thead th .th-name', t).map((th) => th.textContent);
    click(q<HTMLButtonElement>('button.manage', target)!);
    click(await until(() => q<HTMLButtonElement>(`button[aria-label="Remove ${names[2]}"]`), 'Remove button'));
    expect(router.route.query.get('ids')).toBe([all[0], all[1], all[3]].join(','));
    await until(() => q('#cmp-table table.two', target), 'paired table again');
    expect(heads(target)[0]).toBe(names[0]);
    router.go(`/runs/compare?ids=${all.join(',')}`, { replace: true }); flushSync();
    await until(() => qa('.chip', target).length === 4, 'four runs again');
    expect([heads(target)[0], tableBaseline(q('#cmp-table table', target)!)]).toEqual([names[0], names[0]]);
  });

  it('marks per-dataset best, diffs/EMA, shortcuts (B/1-4/Escape/menu), AddRun reset, and ?ids= dedup/missing', async () => {
    const runs = await nonQueuedRuns(4), { target } = openCompare(runs.map((r) => r.id));
    const table = await until(() => q('#cmp-table table', target), 'table');
    expect(tableBaseline(table)).toBe(runs[0]!.name);
    const best = qa('tbody tr', table).find((tr) => q('td.k', tr)?.textContent?.startsWith('Best mAP50-95'))!;
    const datasets = new Set(runs.map((r) => r.config.dataset_id));
    const shared = [...datasets].filter((d) => runs.filter((r) => r.config.dataset_id === d).length > 1);
    expect(qa('.tag', best)).toHaveLength(shared.length);
    if (datasets.size > 1) for (const t of qa('.tag', best)) expect(t.textContent).toMatch(/^(joint )?best on /);
    const rows = qa('tbody tr', table).filter((tr) => q('td.cfg', tr));
    expect(rows.length).toBeGreaterThan(0);
    for (const tr of rows) {
      const cells = qa('td.cfg', tr);
      expect(cells[0]!.classList.contains('base')).toBe(true);
      for (const td of cells.slice(1)) expect(td.classList.contains('diff') !== td.classList.contains('same')).toBe(true);
    }
    expect(q('td.cfg.same', table)).toBeTruthy();

    const a = (await api.runs()).find((r) => r.status === 'completed' && !r.cloud)!;
    const twin = { ...a, id: 'run_twin', name: 'twin', epoch: a.epoch + 1, epochs: a.epochs + 1, config: { ...a.config, imgsz: a.config.imgsz + 32 } };
    const [realRuns, realMetrics] = [api.runs.bind(api), api.runMetrics.bind(api)];
    vi.spyOn(api, 'runs').mockImplementation(async (...rest) => [...(await realRuns(...rest)), twin]);
    vi.spyOn(api, 'runMetrics').mockImplementation((id, ...rest) => realMetrics(id === twin.id ? a.id : id, ...rest));
    const { target: t2 } = openCompare([a.id, twin.id]);
    expect((await until(() => q('#cmp-table .meta', t2), 'meta')).textContent).toBe('1 setting differs');
    click(q<HTMLButtonElement>('#cmp-table tr.fold button', t2)!);
    const ema = await until(() => qa('#cmp-table tbody tr', t2).find((tr) => q('td.k', tr)?.textContent === 'EMA'), 'EMA row');
    expect(qa('td.cfg', ema).map((td) => td.textContent)).toEqual([emaSetting(a.resolved!)!.value, emaSetting(a.resolved!)!.value]);

    resetSubcase();
    const r3 = runs.slice(0, 3), { target: tKey } = openCompare(r3.map((r) => r.id));
    const tbl = await until(() => q('#cmp-table table', tKey), 'key table');
    expect(tableBaseline(tbl)).toBe(r3[0]!.name);
    pressKey(window, 'b'); expect(tableBaseline(tbl)).toBe(r3[1]!.name);
    expect(q('thead th:nth-child(2) .th-name', tbl)?.textContent).toBe(r3[1]!.name);
    pressKey(window, 'b'); pressKey(window, 'b'); expect(tableBaseline(tbl)).toBe(r3[0]!.name);

    pressKey(window, '2');
    expect([chipButtons(tKey)[1]!.getAttribute('aria-pressed'), chipButtons(tKey).map((b) => b.getAttribute('aria-keyshortcuts'))]).toEqual(['true', ['1', '2', '3']]);
    pressKey(window, '2', { repeat: true }); pressKey(window, 'b', { repeat: true });
    expect([chipButtons(tKey)[1]!.getAttribute('aria-pressed'), tableBaseline(tbl)]).toEqual(['true', r3[0]!.name]);

    gChord.set(true);
    expect([pressKey(document, 'Escape').defaultPrevented, chipButtons(tKey)[1]!.getAttribute('aria-pressed')]).toEqual([false, 'true']);
    gChord.set(false);

    chipButtons(tKey)[0]!.dispatchEvent(new FocusEvent('focusin', { bubbles: true })); flushSync();
    pressKey(window, '2'); expect(chipButtons(tKey)[1]!.getAttribute('aria-pressed')).toBe('false');
    pressKey(window, '2');
    expect([chipButtons(tKey)[1]!.getAttribute('aria-pressed'), pressKey(document, 'Escape').defaultPrevented, chipButtons(tKey)[1]!.getAttribute('aria-pressed')]).toEqual(['true', true, 'false']);
    pressKey(window, '1'); expect(chipButtons(tKey)[0]!.getAttribute('aria-pressed')).toBe('true');
    pressKey(window, '1'); expect(chipButtons(tKey)[0]!.getAttribute('aria-pressed')).toBe('false');

    const menu = hostEl('div'); menu.setAttribute('role', 'menu');
    pressKey(window, '2'); pressKey(window, 'b');
    expect([chipButtons(tKey)[1]!.getAttribute('aria-pressed'), tableBaseline(tbl)]).toEqual(['false', r3[0]!.name]);
    menu.remove();

    const { target: tAdd } = openCompare([r3[0]!.id]);
    const select = await until(() => q<HTMLSelectElement>('select[aria-label="Add a run to the comparison"]', tAdd), 'Add run select');
    chooseOpt(select, r3[1]!.id);
    expect([select.value, router.route.query.get('ids')]).toEqual(['', `${r3[0]!.id},${r3[1]!.id}`]);

    const { target: tDup } = openCompare([r3[0]!.id, r3[0]!.id, r3[1]!.id]);
    expect(qa('thead th .th-name', await until(() => q('#cmp-table table', tDup), 'dedup table')).map((n) => n.textContent)).toEqual([r3[0]!.name, r3[1]!.name]);
    const { target: tMiss } = openCompare([r3[0]!.id, 'run_gone', r3[1]!.id]);
    await until(() => q('#cmp-table table', tMiss) && (q('.swap', tMiss) || tMiss.textContent?.includes("Could not load these runs' metrics")), 'chart');
    expect(tMiss.textContent).not.toContain("Could not load these runs' metrics");
  });
});

async function openPollingPair(first: string, second: string) {
  vi.useFakeTimers();
  const { target } = openCompare([first, second]);
  await tickFake();
  return target;
}

async function expectPollingStopped(spy: { mock: { calls: unknown[] } }) {
  const before = spy.mock.calls.length;
  await tickFake(COMPARE_POLL_MS * 4);
  expect(spy.mock.calls.length).toBe(before);
}

describe('Compare: live polling, recovery, and partial failure', () => {
  it('bounds the initial wait without cancelling the shell’s shared run list read', async () => {
    vi.useFakeTimers();
    const snapshot = await api.runs(), pending = deferred<typeof snapshot>();
    const list = vi.spyOn(api as Api, 'runs').mockReturnValueOnce(pending.promise);
    const { target } = openRoute('/runs/compare?ids=run_7d1e,run_c19a', () => <><RunWatch /><RunCompare /></>);
    await tickFake(COMPARE_READ_TIMEOUT_MS);
    expect(list).toHaveBeenCalledTimes(1);
    expect(list.mock.calls[0]![0]?.aborted).toBe(false);
    expect(target.textContent).toContain('The run list took too long to load.');
    click(btn(target, 'Retry'));
    await tickFake();
    expect(chipText(target, 'fasteners-s')).toContain('live');
    pending.resolve(snapshot);
    await tickFake();
    expect(watched.runs?.length).toBe(snapshot.length);
  });

  it('expires a stalled run refresh, resumes polling and ignores its late result', async () => {
    vi.useFakeTimers();
    const list = vi.spyOn(api as Api, 'runs'), stalled = deferred<Awaited<ReturnType<typeof api.runs>>>();
    const { target, unmount } = openCompare(['run_7d1e', 'run_c19a']);
    await tickFake();
    list.mockReturnValueOnce(stalled.promise);
    await tickFake(COMPARE_POLL_MS + COMPARE_READ_TIMEOUT_MS);
    expect(list).toHaveBeenCalledTimes(2);
    expect(list.mock.calls[1]![0]?.aborted).toBe(true);
    expect(target.textContent).toContain('Run updates paused');
    expect(chipText(target, 'fasteners-s')).not.toContain('live');
    await tickFake(COMPARE_POLL_MS);
    expect(list).toHaveBeenCalledTimes(3);
    expect(target.textContent).not.toContain('Run updates paused');
    stalled.resolve([]);
    await tickFake();
    expect(chipText(target, 'fasteners-s')).toContain('live');
    list.mockReturnValueOnce(new Promise(() => {}));
    await tickFake(COMPARE_POLL_MS);
    unmount();
    expect(list.mock.calls.at(-1)![0]?.aborted).toBe(true);
  });

  it('holds only the affected curve during metrics failures or worker silence', async () => {
    stubClientSize(960);
    const [a, b] = await completedRuns(2);
    const cloud = makeCloud({ phase: 'training', unanswered_since: new Date().toISOString() });
    let epoch = 2, silent = false;
    vi.spyOn(api, 'runs').mockImplementation(async () => [
      { ...a!, status: 'running', epoch }, { ...b!, status: 'running', epoch: 2, cloud: silent ? cloud : undefined },
    ]);
    const metrics = api.runMetrics.bind(api);
    const read = vi.spyOn(api, 'runMetrics').mockImplementation(async (id, ...rest) => {
      const m = await metrics(id, ...rest);
      return { ...m, epochs: m.epochs.slice(0, id === a!.id ? epoch - 1 : 1) };
    });
    const target = await openPollingPair(a!.id, b!.id);
    const pulses = () => qa('.end-live', target).length;
    expect(pulses()).toBe(2);
    epoch++;
    read.mockRejectedValueOnce(new ApiError(503, 'unavailable', 'metrics unavailable'));
    await tickFake(COMPARE_POLL_MS);
    expect(chipText(target, a!.name)).toContain('metrics failed');
    expect(chipText(target, b!.name)).toContain('live');
    expect(pulses()).toBe(1);
    expect(qa('.end-beat', target)).toHaveLength(1);
    await tickFake(COMPARE_POLL_MS);
    expect(chipText(target, a!.name)).toContain('live');
    expect(pulses()).toBe(2);
    silent = true;
    await tickFake(COMPARE_POLL_MS);
    expect(chipText(target, b!.name)).not.toContain('live');
    expect(pulses()).toBe(1);
    silent = false;
    await tickFake(COMPARE_POLL_MS);
    expect(pulses()).toBe(2);
  });

  it('holds the last run snapshot in the chart, table and exports until run list polling recovers', async () => {
    stubClientSize(960);
    const list = vi.spyOn(api, 'runs'), copy = stubClipboard(), downloads = captureDownloads();
    const target = await openPollingPair('run_7d1e', 'run_a2f0');
    const updated = new Date().toISOString();
    const elapsed = () => qa('#cmp-table tbody tr', target).find((tr) => q('td.k', tr)?.textContent === 'Duration')!.children[1]!.textContent;
    const initial = elapsed(), live = () => chipText(target, 'fasteners-s').includes('live');
    const markers = () => [qa('.end-live', target).length, qa('.end-beat', target).length,
      qa('.end-label', target).filter((node) => node.textContent?.includes('live')).length];
    expect(live()).toBe(true);
    expect(markers()).toEqual([1, 1, 1]);
    const failure = new ApiError(503, 'unavailable', 'runs unavailable');
    list.mockRejectedValueOnce(failure).mockRejectedValueOnce(failure);
    await tickFake(COMPARE_POLL_MS * 2);
    expect(target.textContent).toContain('Run updates paused');
    expect([live(), elapsed(), chipText(target, 'shapes-hard-m').includes('failed')]).toEqual([false, initial, true]);
    expect(q('#cmp-table .badge.running.held', target)).toBeTruthy();
    expect(q('#cmp-table', target)?.textContent).toContain('Last known status');
    expect(markers()).toEqual([0, 0, 0]);
    click(btn(target, 'Copy Markdown'));
    click(btn(target, 'Download CSV'));
    await tickFake();
    expect(copy.mock.calls[0]![0]).toContain(`| Duration | ${initial} |`);
    const csv = await downloads.raw[0]!.blob.text();
    expect(csv).toContain(`result,Duration,yes,${initial},`);
    expect(csv).toContain('metadata,Run list stale,no,yes,yes');
    expect(csv).toContain(`metadata,Run list last refreshed,no,${updated},${updated}`);
    expect(copy.mock.calls[0]![0]).toContain(`Run list stale. Last refreshed ${updated}`);

    click(btn(target, 'Retry'));
    await tickFake();
    expect(target.textContent).not.toContain('Run updates paused');
    expect(live()).toBe(true);
    expect(elapsed()).not.toBe(initial);
    expect(markers()).toEqual([1, 1, 1]);
    expect(qa('#cmp-table td.k', target).map((td) => td.textContent)).toContain('Status');
    click(btn(target, 'Download CSV'));
    expect(await downloads.raw[1]!.blob.text()).not.toContain('metadata,');
    list.mockRejectedValueOnce(failure);
    await tickFake(COMPARE_POLL_MS);
    expect(live()).toBe(false);
    await tickFake(COMPARE_POLL_MS);
    expect(live()).toBe(true);
  });

  async function watchPair(done: Run, other: Run, { training = true, gate = null, failSibling = false }: {
    training?: boolean; gate?: Promise<void> | null; failSibling?: boolean;
  }) {
    const [listRuns, readMetrics] = [api.runs.bind(api), api.runMetrics.bind(api)];
    const state = { training, gate, fail: 0, epoch: 2, deleted: false, failSibling };
    const runsSpy = vi.spyOn(api, 'runs').mockImplementation(async (...a) =>
      (await listRuns(...a)).filter((r) => !(state.deleted && r.id === other.id))
        .map((r) => (state.training && r.id === done.id ? { ...r, status: 'running', epoch: state.epoch, best: null } : r)),
    );
    vi.spyOn(api, 'runMetrics').mockImplementation(async (id, ...rest) => {
      const [tr, ep, held] = [state.training, state.epoch, id === done.id ? state.gate : null];
      if (id === done.id && state.fail > 0) { state.fail--; throw new ApiError(500, 'internal', 'the metrics could not be read'); }
      if (id === other.id && state.failSibling) throw new ApiError(500, 'internal', 'broken');
      if (id === other.id && state.deleted) throw new ApiError(404, 'run_not_found', 'no such run');
      const m = await readMetrics(id, ...rest);
      if (held) await held;
      return tr && id === done.id ? { ...m, epochs: m.epochs.slice(0, ep - 1) } : m;
    });
    const target = await openPollingPair(done.id, other.id);
    return { target, state, runsSpy, chip: () => chipText(target, done.name), other };
  }

  async function trainingCompare(gate: Promise<void> | null = null, training = true) {
    const [done, other] = await completedRuns(2);
    const full = (await api.runMetrics(done!.id)).epochs;
    const pair = await watchPair(done!, other!, { training, gate });
    const last = metric(full.at(-1)!.val.map50_95);
    expect(metric(full[0]!.val.map50_95)).not.toBe(last);
    return { ...pair, first: metric(full[0]!.val.map50_95), second: metric(full[1]!.val.map50_95), last };
  }

  it('reacts to a hub outage before polling and leaves recovered terminal runs idle', async () => {
    stubClientSize(960);
    const copy = stubClipboard(), downloads = captureDownloads();
    const offline = signal(false), back = signal(0);
    vi.spyOn(hub, 'offline', 'get').mockImplementation(() => offline.get());
    vi.spyOn(hub, 'back', 'get').mockImplementation(() => back.get());
    const { target, state, runsSpy, chip, last } = await trainingCompare();
    expect(chip()).toContain('live');
    offline.set(true);
    await tickFake();
    expect(chip()).not.toContain('live');
    expect(target.textContent).toContain('Run updates paused');
    expect(runsSpy).toHaveBeenCalledTimes(1);
    const read = runsSpy.getMockImplementation()!, pending = deferred<Awaited<ReturnType<typeof read>>>();
    runsSpy.mockReturnValueOnce(pending.promise);
    offline.set(false); back.set(1);
    await tickFake(COMPARE_POLL_MS * 2);
    expect(chip()).not.toContain('live');
    expect(q('.end-live', target)).toBeNull();
    expect(target.textContent).toContain('Run updates paused');
    expect(q('#cmp-table', target)?.textContent).toContain('Last known status');
    click(btn(target, 'Copy Markdown'));
    click(btn(target, 'Download CSV'));
    await tickFake();
    expect(copy.mock.calls[0]![0]).toContain('Run list stale');
    expect(await downloads.raw[0]!.blob.text()).toContain('metadata,Run list stale,');
    state.training = false;
    pending.resolve(await read());
    await tickFake();
    expect(chip()).toContain(last);
    expect(chip()).not.toContain('live');
    expect(target.textContent).not.toContain('Run updates paused');
    offline.set(true);
    expect(runsSpy).toHaveBeenCalledTimes(2);
    await expectPollingStopped(runsSpy);
  });

  it.each(['batch', 'individual'])('expires a hung %s metrics read and retries the affected curve', async (path) => {
    stubClientSize(960);
    const back = signal(0);
    vi.spyOn(hub, 'back', 'get').mockImplementation(() => back.get());
    const { target, state, chip, second, other } = await trainingCompare();
    expect(q('.end-live', target)).toBeTruthy();
    const gate = deferred(), reads = vi.mocked(api.runMetrics);
    reads.mockClear();
    state.gate = gate.promise;
    if (path === 'batch') back.set(1);
    else state.epoch++;
    await tickFake(path === 'batch' ? 0 : COMPARE_POLL_MS);
    expect(reads).toHaveBeenCalledTimes(path === 'batch' ? 2 : 1);
    const stalled = reads.mock.calls.find(([id]) => id !== other.id)![1]!;
    state.epoch = 3;
    await tickFake(COMPARE_READ_TIMEOUT_MS);
    expect(stalled.aborted).toBe(true);
    expect(chip()).toContain('metrics failed');
    expect(chipText(target, other.name)).not.toContain('metrics failed');
    expect(q('.end-live', target)).toBeNull();
    state.gate = null;
    await tickFake(COMPARE_POLL_MS);
    expect(chip()).toContain('live');
    expect(chip()).toContain(second);
    expect(q('.end-live', target)).toBeTruthy();
    gate.resolve();
    await tickFake();
    expect(chip()).toContain(second);
  });

  it('keeps Retry focused and shares the pending refresh when a run finishes during an outage', async () => {
    const { target, state, runsSpy, chip, last } = await trainingCompare();
    runsSpy.mockRejectedValueOnce(new Error('offline'));
    await tickFake(COMPARE_POLL_MS);
    const retry = btn(target, 'Retry'), read = runsSpy.getMockImplementation()!;
    retry.focus();
    state.training = false;
    const pending = deferred<Awaited<ReturnType<typeof read>>>();
    runsSpy.mockReturnValueOnce(pending.promise);
    await tickFake(COMPARE_POLL_MS);
    expect(document.activeElement).toBe(retry);
    expect(retry.disabled).toBe(false);
    click(retry);
    expect(runsSpy).toHaveBeenCalledTimes(3);
    pending.resolve(await read());
    await tickFake();
    expect(chip()).toContain(last);
    expect(chip()).not.toContain('live');
    expect(target.textContent).not.toContain('Run updates paused');
    expect(runsSpy).toHaveBeenCalledTimes(3);
    await expectPollingStopped(runsSpy);
  });

  it('follows a live run through completion, in-flight metrics overlap, transient refresh failure, and sibling deletion', async () => {
    const t1 = await trainingCompare();
    expect([t1.chip().includes('live'), t1.chip().includes(t1.first)]).toEqual([true, true]);
    t1.state.training = false; await tickFake(COMPARE_POLL_MS);
    expect([t1.chip().includes('live'), t1.chip().includes(t1.last)]).toEqual([false, true]);

    resetSubcase();
    const gate = deferred(), t2 = await trainingCompare(gate.promise);
    expect(t2.chip()).toContain('live');
    t2.state.training = false; t2.state.gate = null; await tickFake(COMPARE_POLL_MS);
    expect(t2.chip()).not.toContain('live');
    gate.resolve(); await tickFake(); expect(t2.chip()).toContain(t2.last);

    resetSubcase();
    const t3 = await trainingCompare();
    t3.state.training = false; t3.state.fail = 1; await tickFake(COMPARE_POLL_MS);
    expect(q('.stale-note', t3.target)?.textContent).toContain("Could not refresh these runs' metrics");
    await tickFake(COMPARE_POLL_MS);
    expect([q('.stale-note', t3.target), t3.chip().includes(t3.last)]).toEqual([null, true]);

    resetSubcase();
    const t4 = await trainingCompare();
    t4.state.epoch = 3; await tickFake(COMPARE_POLL_MS); expect(t4.chip()).toContain(t4.second);
    t4.state.deleted = true; await tickFake(COMPARE_POLL_MS);
    expect(qa('.chip', t4.target).some((el) => el.textContent?.includes(t4.other.name))).toBe(false);
    t4.state.training = false; await tickFake(COMPARE_POLL_MS);
    expect([t4.chip().includes('live'), t4.chip().includes(t4.last)]).toEqual([false, true]);
  });

  it('re-reads early-failed runs, stops polling terminal/mid-epoch runs, resumes on visibility, and isolates sibling 500s', async () => {
    const [a, b] = await completedRuns(2);
    const [fullA, fullB] = await Promise.all([api.runMetrics(a!.id).then((m) => m.epochs), api.runMetrics(b!.id).then((m) => m.epochs)]);
    const [listRuns, readMetrics] = [api.runs.bind(api), api.runMetrics.bind(api)];

    const listed = deferred(); let reads = 0;
    vi.spyOn(api, 'runs').mockImplementation(async (...args) => ((await listed.promise), (await listRuns(...args)).map((r) => (r.id === a!.id ? { ...r, status: 'failed', epoch: 1, best: null } : r))));
    vi.spyOn(api, 'runMetrics').mockImplementation(async (id, ...rest) => {
      const m = await readMetrics(id, ...rest);
      return id === a!.id ? { ...m, epochs: m.epochs.slice(0, reads++ === 0 ? 0 : 1) } : m;
    });
    const target = await openPollingPair(a!.id, b!.id); expect(reads).toBe(1);
    listed.resolve(); await tickFake(); await tickFake(COMPARE_POLL_MS);
    expect(chipText(target, a!.name)).toContain(metric(fullA[0]!.val.map50_95));
    await tickFake(COMPARE_POLL_MS); expect(reads).toBe(2);

    resetSubcase();
    const t = await trainingCompare(null, false);
    expect(t.chip()).not.toContain('live');
    await expectPollingStopped(t.runsSpy);
    t.state.training = true;
    const vis = vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('hidden');
    document.dispatchEvent(new Event('visibilitychange')); await tickFake(); expect(t.chip()).not.toContain('live');
    vis.mockReturnValue('visible');
    document.dispatchEvent(new Event('visibilitychange')); await tickFake(); expect(t.chip()).toContain('live');
    t.state.training = false; await tickFake(COMPARE_POLL_MS);
    await expectPollingStopped(t.runsSpy);

    resetSubcase();
    const runsSpy2 = vi.spyOn(api, 'runs').mockImplementation(async (...args) => (await listRuns(...args)).map((r) => (r.id === a!.id ? { ...r, status: 'failed', epoch: 2, best: null } : r)));
    vi.spyOn(api, 'runMetrics').mockImplementation(async (id, ...rest) => { const m = await readMetrics(id, ...rest); return id === a!.id ? { ...m, epochs: m.epochs.slice(0, 1) } : m; });
    await openPollingPair(a!.id, b!.id);
    await expectPollingStopped(runsSpy2);

    resetSubcase();
    const { target: tSib, state: st } = await watchPair(a!, b!, { failSibling: true });
    expect([chipText(tSib, a!.name).includes(metric(fullA[0]!.val.map50_95)), chipText(tSib, b!.name).includes('metrics failed')]).toEqual([true, true]);
    st.training = false; await tickFake(COMPARE_POLL_MS);
    expect([chipText(tSib, a!.name).includes(metric(fullA.at(-1)!.val.map50_95)), chipText(tSib, b!.name).includes('metrics failed')]).toEqual([true, true]);
    st.failSibling = false; await tickFake(COMPARE_POLL_MS);
    expect([q('.stale-note', tSib), chipText(tSib, b!.name).includes(metric(fullB.at(-1)!.val.map50_95)), chipText(tSib, a!.name).includes(metric(fullA.at(-1)!.val.map50_95))]).toEqual([null, true, true]);
  });
});

describe('Compare: slot reclamation, Retry/404 loop guard, Precision, and layout edges', () => {
  it('reconciles missing IDs out of ?ids= and handles per-run Retry, full ErrorState Retry, and confirmed 404 loop guard', async () => {
    const { target: tM } = openCompare(['missing_1', 'missing_2', 'missing_3', 'missing_4']);
    const notice = await until(() => q('[data-missing-runs]', tM), 'missing runs notice');
    expect([
      notice.textContent?.includes('Removed 4 missing runs'), notice.textContent?.includes('missing_1'), notice.textContent?.includes('missing_4'),
      router.route.query.get('ids'), Boolean(q('.empty select[aria-label="Add a run to the comparison"]', tM)), tM.textContent?.includes('Pick runs to compare'),
    ]).toEqual([true, true, true, null, true, true]);
    click(q<HTMLButtonElement>('button', notice)!); expect(q('[data-missing-runs]', tM)).toBeNull();

    const [n1] = await nonQueuedRuns(1), { target: tPart } = openCompare([n1!.id, 'gone_1', 'gone_2', 'gone_3']);
    await until(() => q('[data-missing-runs]', tPart), 'missing notice');
    expect([router.route.query.get('ids'), qa('.chip', tPart).length, Boolean(q('select[aria-label="Add a run to the comparison"]', tPart))]).toEqual([n1!.id, 1, true]);

    resetSubcase();
    const [a, b] = await completedRuns(2), [realRuns, realMetrics] = [api.runs.bind(api), api.runMetrics.bind(api)];
    const [fullA, fullB] = await Promise.all([realMetrics(a!.id).then((m) => m.epochs), realMetrics(b!.id).then((m) => m.epochs)]);
    let failB = true;
    const metricsSpy = vi.spyOn(api, 'runMetrics').mockImplementation(async (id, ...rest) => {
      if (id === b!.id && failB) throw new ApiError(500, 'internal', 'metrics unavailable');
      return realMetrics(id, ...rest);
    });
    const target = await openPollingPair(a!.id, b!.id);
    expect([
      Boolean(q('.swap', target)), chipText(target, a!.name).includes(metric(fullA.at(-1)!.val.map50_95)),
      chipText(target, b!.name).includes('metrics failed'), Boolean(q(`a[aria-label="Open ${b!.name}"]`, target)),
      q('.stale-note', target)?.textContent?.includes(`Could not load metrics for ${b!.name}`),
    ]).toEqual([true, true, true, true, true]);
    metricsSpy.mockClear(); failB = false;
    click(q<HTMLButtonElement>(`button[aria-label="Retry metrics for ${b!.name}"]`, target)!); await tickFake();
    expect([q('.stale-note', target), metricsSpy.mock.calls.length, chipText(target, b!.name).includes(metric(fullB.at(-1)!.val.map50_95))]).toEqual([null, 1, true]);
    expect(metricsSpy).toHaveBeenCalledWith(b!.id, expect.any(AbortSignal));

    resetSubcase();
    let failAll = true;
    vi.spyOn(api, 'runMetrics').mockImplementation(async (id, ...rest) => (failAll ? Promise.reject(new ApiError(500, 'internal', 'all metrics down')) : realMetrics(id, ...rest)));
    const { target: tAll } = openCompare([a!.id, b!.id]);
    await until(() => tAll.textContent?.includes("Could not load these runs' metrics"), 'full error state');
    expect(q('.stale-note', tAll)).toBeNull();
    failAll = false; click(btn(tAll, /^Retry$/));
    await until(() => q('.swap', tAll) && !tAll.textContent?.includes("Could not load these runs' metrics"), 'recovered');

    resetSubcase();
    let [runsCall, bCalls] = [0, 0], bState: '500' | '404' = '500';
    const heldRefresh = deferred();
    vi.spyOn(api, 'runs').mockImplementation(async (...rest) => {
      const list = await realRuns(...rest);
      if (++runsCall === 1) return list;
      await heldRefresh.promise;
      return list.filter((r) => r.id !== b!.id);
    });
    vi.spyOn(api, 'runMetrics').mockImplementation(async (id, ...rest) => {
      if (id === b!.id) { bCalls++; throw bState === '500' ? new ApiError(500, 'internal', 'boom') : new ApiError(404, 'run_not_found', 'deleted'); }
      return realMetrics(id, ...rest);
    });
    const t404 = await openPollingPair(a!.id, b!.id); expect(bCalls).toBe(1);
    bState = '404'; click(q<HTMLButtonElement>(`button[aria-label="Retry metrics for ${b!.name}"]`, t404)!);
    await tickFake(); expect(bCalls).toBe(2);
    heldRefresh.resolve(); await tickFake();
    expect([router.route.query.get('ids'), bCalls]).toEqual([a!.id, 2]);
  });

  it('supports Precision metric, zero-detection label, By-progress cursor reset on X switch, and phone sheet close across resize', async () => {
    const [a, b] = await completedRuns(2), mA = await api.runMetrics(a!.id);
    const { target } = openCompare([a!.id, b!.id]); await until(() => q('.swap', target), 'chart');
    const precRadio = btn(q('[role="radiogroup"][aria-label="Metric"]', target)!, 'Precision', '[role="radio"]');
    click(precRadio);
    expect([precRadio.getAttribute('aria-checked'), chipText(target, a!.name).includes(metric(mA.epochs.at(-1)!.val.precision)), q('.chips-head .at', target)!.textContent?.includes('at best-F1 conf')]).toEqual(['true', true, true]);

    const realMetrics = api.runMetrics.bind(api);
    vi.spyOn(api, 'runMetrics').mockImplementation(async (id, ...rest) => {
      const m = await realMetrics(id, ...rest);
      return id !== a!.id ? m : { ...m, epochs: m.epochs.map((e) => ({ ...e, val: { map50: 0, map50_95: 0, precision: 0, recall: 0, per_class: [], best_f1_conf: 1 } })) };
    });
    const { target: tZero } = openCompare([a!.id, b!.id]);
    const pr = await until(() => qa('#cmp-table tbody tr', tZero).find((tr) => q('td.k', tr)?.textContent === 'Precision · recall' && tr.textContent?.includes('ep ')), 'precision · recall');
    const cells = qa('td', pr).slice(1).map((td) => td.textContent ?? '');
    expect([cells[0]?.includes('no detections'), cells[0]?.includes('conf 1.00'), cells[1]?.includes(`ep ${b!.best?.epoch}`)]).toEqual([true, false, true]);

    resetSubcase();
    const listRuns = api.runs.bind(api);
    const ep = (base: Awaited<ReturnType<typeof realMetrics>>['epochs'][number], epoch: number, m: number) => ({ ...base, epoch, val: { ...base.val, map50: m, map50_95: m, precision: 0.5, recall: 0.5, per_class: [], best_f1_conf: 0.5 } });
    vi.spyOn(api, 'runs').mockImplementation(async (...args) => (await listRuns(...args)).map((r) => (r.id === a!.id ? { ...r, epochs: 10, epoch: 10 } : r.id === b!.id ? { ...r, epochs: 50, epoch: 50 } : r)));
    vi.spyOn(api, 'runMetrics').mockImplementation(async (id, ...rest) => {
      const m = await realMetrics(id, ...rest), base = m.epochs[0]!;
      return id === a!.id ? { ...m, epochs: Array.from({ length: 10 }, (_, i) => ep(base, i + 1, 0.2 + i * 0.05)) } : id === b!.id ? { ...m, epochs: Array.from({ length: 50 }, (_, i) => ep(base, i + 1, 0.1 + i * 0.01)) } : m;
    });
    stubDescriptor(HTMLElement.prototype, 'clientWidth', { get: () => 640 });
    const { target: tProg } = openCompare([a!.id, b!.id]);
    const svg = await until(() => q<SVGSVGElement>('.plot svg', tProg), 'chart svg');
    for (const k of ['Home', 'ArrowRight', 'ArrowRight', 'ArrowRight']) pressKey(svg, k);
    expect([chipText(tProg, a!.name).includes(metric(0.2)), q('.chips-head .at', tProg)!.textContent?.includes('% through')]).toEqual([true, true]);
    click(qa<HTMLButtonElement>('[aria-label="X axis"] [role="radio"]', tProg).find((el) => el.textContent?.includes('epoch'))!);
    expect(q('.chips-head .at', tProg)!.textContent).toContain('Latest');

    resetSubcase(); stubDialogEnv();
    const { target: tSheet } = openCompare([a!.id, b!.id], 768);
    await until(() => q('.c-head', tSheet), 'tablet layout');
    setViewportWidth(390);
    click(await until(() => btn(tSheet, /^Edit$/), 'phone Edit button')); expect(q('dialog[open]')).not.toBeNull();
    setViewportWidth(768); await until(() => !!q('.c-head', tSheet), 'tablet again'); expect(q('dialog[open]')).toBeNull();
    setViewportWidth(390); await until(() => !q('.c-head', tSheet), 'phone again'); expect(q('dialog[open]')).toBeNull();
  });
});
