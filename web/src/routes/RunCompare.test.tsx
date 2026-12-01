// @vitest-environment happy-dom
import { flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/index';
import { metric } from '$lib/format';
import { parse, router } from '$lib/router';
import { gChord } from '$lib/shell/shortcuts';
import { btn, click, deferred, pressKey, q, qa, radio, setViewportWidth, stubDescriptor, tickFake, until, useModelDom } from './model/testHelpers';
import { emaSetting } from './run/resolved';
import RunCompare, { COMPARE_POLL_MS } from './RunCompare';

const env = useModelDom();
const resetSubcase = () => {
  env.unmount();
  vi.useRealTimers();
  vi.restoreAllMocks();
};
const chipText = (name: string) => qa('.chip', env.target).find((el) => el.textContent?.includes(name))?.textContent ?? '';
const chipButtons = () => qa<HTMLButtonElement>('.chip button.key', env.target);
const tableBaseline = (table: Element) => table.querySelector('thead .base-tag')?.closest('th')?.querySelector('.th-name')?.textContent;

function openCompare(ids: string[], width = 1440) {
  setViewportWidth(env, width);
  router.route = parse(`#/runs/compare?ids=${ids.join(',')}`);
  env.mount(() => <RunCompare />);
}

async function completedRuns(count: number) {
  return (await env.api.runs()).filter((r) => r.status === 'completed').slice(0, count);
}

async function nonQueuedRuns(count: number) {
  return (await env.api.runs()).filter((r) => r.status !== 'queued').slice(0, count);
}

describe('Compare runs on a phone: two at a time', () => {
  it('keeps every row on the baseline and paged run; baseline stays independent of chip emphasis', async () => {
    const runs = await nonQueuedRuns(4);
    expect(runs).toHaveLength(4);
    expect(new Set(runs.map((r) => r.best?.epoch)).size).toBe(4);
    const names = runs.map((r) => r.name);
    openCompare(runs.map((r) => r.id), 390);
    const table = await until(() => env.target.querySelector('#cmp-table table.two'), 'paired table');
    await until(() => qa('tbody tr', table).some((tr) => tr.querySelector('td.k')?.textContent === 'Precision · recall' && tr.textContent?.includes('ep ')), 'precision · recall');

    function check(baseline: string, other: string) {
      expect(qa('thead th', table).slice(1).map((th) => th.querySelector('.th-name')?.textContent)).toEqual([baseline, other]);
      expect(table.querySelector('colgroup')).toBeNull();
      expect(qa('thead th', table)[1]!.querySelector('.base-tag')).not.toBeNull();
      const rows = qa('tbody tr:not(.fold)', table);
      expect(rows.length).toBeGreaterThan(3);
      for (const tr of rows) expect(qa('td', tr)).toHaveLength(3);
      const pr = rows.find((tr) => tr.querySelector('td.k')?.textContent === 'Precision · recall')!;
      const cells = qa('td', pr).slice(1).map((td) => td.textContent ?? '');
      [baseline, other].forEach((n, i) => {
        const ep = runs.find((r) => r.name === n)?.best?.epoch;
        expect(cells[i]).toContain(ep != null ? `ep ${ep}` : '—');
      });
    }

    check(names[0]!, names[1]!);
    click(q<HTMLButtonElement>('button[aria-label="Next run"]', env.target));
    check(names[0]!, names[2]!);

    const chipD = chipButtons().find((b) => b.textContent === names[3])!;
    click(chipD);
    expect(chipD.getAttribute('aria-pressed')).toBe('true');
    check(names[0]!, names[2]!);

    click(q<HTMLButtonElement>(`#cmp-table button[aria-label="Make ${names[2]} the baseline"]`, env.target));
    check(names[2]!, names[0]!);

    click(chipButtons().find((b) => b.textContent === names[1])!);
    check(names[2]!, names[0]!);
    click(q<HTMLButtonElement>('button[aria-label="Next run"]', env.target));
    const secondHead = qa('#cmp-table thead th .th-name', env.target)[1]?.textContent ?? '';
    check(names[2]!, secondHead);
    expect(secondHead).not.toBe(names[0]);
  });

  it('forgets a baseline removed from the comparison: adding it back does not restore baseline', async () => {
    const runs = await nonQueuedRuns(4);
    const names = runs.map((r) => r.name);
    const all = runs.map((r) => r.id);
    openCompare(all, 390);
    await until(() => env.target.querySelector('#cmp-table table.two'), 'paired table');
    const heads = () => qa('#cmp-table thead th .th-name', env.target).map((th) => th.textContent);

    click(q<HTMLButtonElement>('button[aria-label="Next run"]', env.target));
    click(q<HTMLButtonElement>(`#cmp-table button[aria-label="Make ${names[2]} the baseline"]`, env.target));
    expect(heads()[0]).toBe(names[2]);

    click(q<HTMLButtonElement>('button.manage', env.target));
    click(await until(() => document.querySelector<HTMLButtonElement>(`button[aria-label="Remove ${names[2]}"]`), 'Remove button'));
    expect(router.route.query.get('ids')).toBe([all[0], all[1], all[3]].join(','));
    await until(() => env.target.querySelector('#cmp-table table.two'), 'paired table again');
    expect(heads()[0]).toBe(names[0]);

    router.go(`/runs/compare?ids=${all.join(',')}`, { replace: true });
    flushSync();
    await until(() => qa('.chip', env.target).length === 4, 'four runs again');
    expect(heads()[0]).toBe(names[0]);
    expect(tableBaseline(q('#cmp-table table', env.target))).toBe(names[0]);
  });
});

describe('Compare: side-by-side table, singular diff count, keyboard shortcuts, and deep links', () => {
  it("marks each dataset's best and distinguishes baseline, diff, and same cells", async () => {
    const runs = await nonQueuedRuns(4);
    openCompare(runs.map((r) => r.id));
    const table = await until(() => env.target.querySelector('#cmp-table table'), 'table');
    expect(tableBaseline(table)).toBe(runs[0]!.name);
    const best = qa('tbody tr', table).find((tr) => tr.querySelector('td.k')?.textContent?.startsWith('Best mAP50-95'))!;
    const datasets = new Set(runs.map((r) => r.config.dataset_id));
    const shared = [...datasets].filter((d) => runs.filter((r) => r.config.dataset_id === d).length > 1);
    expect(qa('.tag', best)).toHaveLength(shared.length);
    if (datasets.size > 1) for (const t of qa('.tag', best)) expect(t.textContent).toMatch(/^(joint )?best on /);
    const rows = qa('tbody tr', table).filter((tr) => tr.querySelector('td.cfg'));
    expect(rows.length).toBeGreaterThan(0);
    for (const tr of rows) {
      const cells = qa('td.cfg', tr);
      expect(cells[0]!.classList.contains('base')).toBe(true);
      for (const td of cells.slice(1)) expect(td.classList.contains('diff') !== td.classList.contains('same')).toBe(true);
    }
    expect(table.querySelector('td.cfg.same')).toBeTruthy();
  });

  it('uses singular "1 setting differs" and unfolds identical EMA settings', async () => {
    const a = (await env.api.runs()).find((r) => r.status === 'completed' && !r.cloud)!;
    const twin = { ...a, id: 'run_twin', name: 'twin', config: { ...a.config, imgsz: a.config.imgsz + 32 } };
    const realRuns = env.api.runs.bind(env.api);
    const realMetrics = env.api.runMetrics.bind(env.api);
    env.api.runs = async (...rest) => [...(await realRuns(...rest)), twin];
    env.api.runMetrics = (id, ...rest) => realMetrics(id === twin.id ? a.id : id, ...rest);
    openCompare([a.id, twin.id]);
    const meta = await until(() => env.target.querySelector('#cmp-table .meta'), 'side by side');
    expect(meta.textContent).toBe('1 setting differs');
    click(q<HTMLButtonElement>('#cmp-table tr.fold button', env.target));
    const ema = await until(() => qa('#cmp-table tbody tr', env.target).find((tr) => tr.querySelector('td.k')?.textContent === 'EMA'), 'EMA row');
    expect(qa('td.cfg', ema).map((td) => td.textContent)).toEqual([emaSetting(a.resolved!)!.value, emaSetting(a.resolved!)!.value]);
  });

  it('supports B baseline cycling, 1–4 pinning, Escape unpinning, menu/chord suppression, and AddRun select reset', async () => {
    const runs = await nonQueuedRuns(3);
    openCompare(runs.map((r) => r.id));
    const table = await until(() => env.target.querySelector('#cmp-table table'), 'table');
    expect(tableBaseline(table)).toBe(runs[0]!.name);

    pressKey(window, 'b');
    expect(tableBaseline(table)).toBe(runs[1]!.name);
    pressKey(window, 'b');
    pressKey(window, 'b');
    expect(tableBaseline(table)).toBe(runs[0]!.name);

    pressKey(window, '2');
    expect(chipButtons()[1]!.getAttribute('aria-pressed')).toBe('true');
    expect(chipButtons().map((b) => b.getAttribute('aria-keyshortcuts'))).toEqual(['1', '2', '3']);

    // Repeat events are ignored by discrete 1–4 and B shortcuts.
    pressKey(window, '2', { repeat: true });
    pressKey(window, 'b', { repeat: true });
    expect(chipButtons()[1]!.getAttribute('aria-pressed')).toBe('true');
    expect(tableBaseline(table)).toBe(runs[0]!.name);

    // Armed G-chord suppresses Escape unpinning.
    gChord.set(true);
    try {
      const chordEsc = pressKey(document, 'Escape');
      expect(chordEsc.defaultPrevented).toBe(false);
      expect(chipButtons()[1]!.getAttribute('aria-pressed')).toBe('true');
    } finally {
      gChord.set(false);
    }

    // Focusing chip 1 and pressing 2 clears hover and toggles pin; Escape unpins and prevents back-nav.
    chipButtons()[0]!.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    flushSync();
    pressKey(window, '2');
    expect(chipButtons()[1]!.getAttribute('aria-pressed')).toBe('false');
    pressKey(window, '2');
    expect(chipButtons()[1]!.getAttribute('aria-pressed')).toBe('true');
    expect(pressKey(document, 'Escape').defaultPrevented).toBe(true);
    expect(chipButtons()[1]!.getAttribute('aria-pressed')).toBe('false');

    pressKey(window, '1');
    expect(chipButtons()[0]!.getAttribute('aria-pressed')).toBe('true');
    pressKey(window, '1');
    expect(chipButtons()[0]!.getAttribute('aria-pressed')).toBe('false');

    // Open menu suppresses both 1–4 and B.
    const menu = document.body.appendChild(Object.assign(document.createElement('div'), { role: 'menu' }));
    menu.setAttribute('role', 'menu');
    env.onTeardown(() => menu.remove());
    pressKey(window, '2');
    pressKey(window, 'b');
    expect(chipButtons()[1]!.getAttribute('aria-pressed')).toBe('false');
    expect(tableBaseline(table)).toBe(runs[0]!.name);
    menu.remove();

    // AddRun resets native select back to placeholder.
    openCompare([runs[0]!.id]);
    const select = await until(() => env.target.querySelector<HTMLSelectElement>('select[aria-label="Add a run to the comparison"]'), 'Add run select');
    select.value = runs[1]!.id;
    select.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
    expect(select.value).toBe('');
    expect(router.route.query.get('ids')).toBe(`${runs[0]!.id},${runs[1]!.id}`);
  });

  it('deduplicates ?ids= and renders healthy runs when a deep link includes a deleted run', async () => {
    const [a, b] = await nonQueuedRuns(2);
    openCompare([a!.id, a!.id, b!.id]);
    const table = await until(() => env.target.querySelector('#cmp-table table'), 'table');
    expect(qa('thead th .th-name', table).map((n) => n.textContent)).toEqual([a!.name, b!.name]);

    openCompare([a!.id, 'run_gone', b!.id]);
    await until(() => env.target.querySelector('#cmp-table table'), 'table');
    await until(() => env.target.querySelector('.swap') || env.target.textContent?.includes("Could not load these runs' metrics"), 'chart');
    expect(env.target.textContent).not.toContain("Could not load these runs' metrics");
  });
});

describe('Compare: live polling, recovery, and partial failure', () => {
  async function trainingCompare(gate: Promise<void> | null = null, training = true) {
    const [done, other] = await completedRuns(2);
    const full = (await env.api.runMetrics(done!.id)).epochs;
    const listRuns = env.api.runs.bind(env.api);
    const readMetrics = env.api.runMetrics.bind(env.api);
    const state = { training, gate, fail: 0, epoch: 2, deleted: false };
    const runsSpy = vi.spyOn(env.api, 'runs').mockImplementation(async (...a) => {
      const training = state.training;
      const list = (await listRuns(...a)).filter((r) => !(state.deleted && r.id === other!.id));
      return list.map((r) => (training && r.id === done!.id ? { ...r, status: 'running', epoch: state.epoch, best: null } : r));
    });
    vi.spyOn(env.api, 'runMetrics').mockImplementation(async (id, ...rest) => {
      const training = state.training;
      const epoch = state.epoch;
      const held = id === done!.id ? state.gate : null;
      if (id === done!.id && state.fail > 0) { state.fail--; throw new ApiError(500, 'internal', 'the metrics could not be read'); }
      if (id === other!.id && state.deleted) throw new ApiError(404, 'run_not_found', 'no such run');
      const m = await readMetrics(id, ...rest);
      if (held) await held;
      return training && id === done!.id ? { ...m, epochs: m.epochs.slice(0, epoch - 1) } : m;
    });
    vi.useFakeTimers();
    openCompare([done!.id, other!.id]);
    const last = metric(full.at(-1)!.val.map50_95);
    expect(metric(full[0]!.val.map50_95)).not.toBe(last);
    return { state, runsSpy, chip: () => chipText(done!.name), first: metric(full[0]!.val.map50_95), second: metric(full[1]!.val.map50_95), last, other: other! };
  }

  it('follows a live run through completion, in-flight metrics overlap, transient refresh failure, and sibling deletion', async () => {
    // 1. Live growth and completion.
    const t1 = await trainingCompare();
    await tickFake();
    expect(t1.chip()).toContain('live');
    expect(t1.chip()).toContain(t1.first);
    t1.state.training = false;
    await tickFake(COMPARE_POLL_MS);
    expect(t1.chip()).not.toContain('live');
    expect(t1.chip()).toContain(t1.last);

    // 2. Completion observed while first metrics answer is still in flight.
    resetSubcase();
    const gate = deferred();
    const t2 = await trainingCompare(gate.promise);
    await tickFake();
    expect(t2.chip()).toContain('live');
    t2.state.training = false;
    t2.state.gate = null;
    await tickFake(COMPARE_POLL_MS);
    expect(t2.chip()).not.toContain('live');
    gate.resolve();
    await tickFake();
    expect(t2.chip()).toContain(t2.last);

    // 3. Failed refresh shows stale note and recovers automatically next poll.
    resetSubcase();
    const t3 = await trainingCompare();
    await tickFake();
    t3.state.training = false;
    t3.state.fail = 1;
    await tickFake(COMPARE_POLL_MS);
    expect(env.target.querySelector('.stale-note')?.textContent).toContain("Could not refresh these runs' metrics");
    await tickFake(COMPARE_POLL_MS);
    expect(env.target.querySelector('.stale-note')).toBeNull();
    expect(t3.chip()).toContain(t3.last);

    // 4. Sibling deleted mid-training: surviving run still follows to completion.
    resetSubcase();
    const t4 = await trainingCompare();
    await tickFake();
    t4.state.epoch = 3;
    await tickFake(COMPARE_POLL_MS);
    expect(t4.chip()).toContain(t4.second);
    t4.state.deleted = true;
    await tickFake(COMPARE_POLL_MS);
    expect(qa('.chip', env.target).some((el) => el.textContent?.includes(t4.other.name))).toBe(false);
    t4.state.training = false;
    await tickFake(COMPARE_POLL_MS);
    expect(t4.chip()).not.toContain('live');
    expect(t4.chip()).toContain(t4.last);
  });

  it('re-reads a failed run whose metrics arrived before the runs list, and stops polling once terminal runs sync', async () => {
    const [run, other] = await completedRuns(2);
    const full = (await env.api.runMetrics(run!.id)).epochs;
    const listRuns = env.api.runs.bind(env.api);
    const readMetrics = env.api.runMetrics.bind(env.api);
    const listed = deferred();
    let reads = 0;
    vi.spyOn(env.api, 'runs').mockImplementation(async (...a) => {
      const list = await listRuns(...a);
      await listed.promise;
      return list.map((r) => (r.id === run!.id ? { ...r, status: 'failed', epoch: 1, best: null } : r));
    });
    vi.spyOn(env.api, 'runMetrics').mockImplementation(async (id, ...rest) => {
      const m = await readMetrics(id, ...rest);
      return id === run!.id ? { ...m, epochs: m.epochs.slice(0, reads++ === 0 ? 0 : 1) } : m;
    });
    vi.useFakeTimers();
    openCompare([run!.id, other!.id]);
    await tickFake();
    expect(reads).toBe(1);
    listed.resolve();
    await tickFake();
    await tickFake(COMPARE_POLL_MS);
    expect(chipText(run!.name)).toContain(metric(full[0]!.val.map50_95));
    await tickFake(COMPARE_POLL_MS);
    expect(reads).toBe(2);

    // Idle stop + visibilitychange resume + stop again.
    resetSubcase();
    const t = await trainingCompare(null, false);
    await tickFake();
    expect(t.chip()).not.toContain('live');
    const afterSync = t.runsSpy.mock.calls.length;
    await tickFake(COMPARE_POLL_MS * 4);
    expect(t.runsSpy.mock.calls.length).toBe(afterSync);
    t.state.training = true;
    const vis = vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('hidden');
    document.dispatchEvent(new Event('visibilitychange'));
    await tickFake();
    expect(t.chip()).not.toContain('live');
    vis.mockReturnValue('visible');
    document.dispatchEvent(new Event('visibilitychange'));
    await tickFake();
    expect(t.chip()).toContain('live');
    t.state.training = false;
    await tickFake(COMPARE_POLL_MS);
    const afterComplete = t.runsSpy.mock.calls.length;
    await tickFake(COMPARE_POLL_MS * 4);
    expect(t.runsSpy.mock.calls.length).toBe(afterComplete);
  });

  it('stops polling for a mid-epoch failed run once synced, and advances a healthy live run beside a failing one', async () => {
    const [a, b] = await completedRuns(2);
    const listRuns = env.api.runs.bind(env.api);
    const readMetrics = env.api.runMetrics.bind(env.api);
    const runsSpy = vi.spyOn(env.api, 'runs').mockImplementation(async (...args) =>
      (await listRuns(...args)).map((r) => (r.id === a!.id ? { ...r, status: 'failed', epoch: 2, best: null } : r)),
    );
    vi.spyOn(env.api, 'runMetrics').mockImplementation(async (id, ...rest) => {
      const m = await readMetrics(id, ...rest);
      return id === a!.id ? { ...m, epochs: m.epochs.slice(0, 1) } : m;
    });
    vi.useFakeTimers();
    openCompare([a!.id, b!.id]);
    await tickFake();
    const afterSync = runsSpy.mock.calls.length;
    await tickFake(COMPARE_POLL_MS * 4);
    expect(runsSpy.mock.calls.length).toBe(afterSync);

    // Healthy live run advances while sibling fails 500 persistently, then recovers.
    resetSubcase();
    const fullA = (await env.api.runMetrics(a!.id)).epochs;
    const fullB = (await env.api.runMetrics(b!.id)).epochs;
    const st = { training: true, epoch: 2, failB: true };
    vi.spyOn(env.api, 'runs').mockImplementation(async (...args) =>
      (await listRuns(...args)).map((r) => (st.training && r.id === a!.id ? { ...r, status: 'running', epoch: st.epoch, best: null } : r)),
    );
    vi.spyOn(env.api, 'runMetrics').mockImplementation(async (id, ...rest) => {
      if (id === b!.id && st.failB) throw new ApiError(500, 'internal', 'broken');
      const m = await readMetrics(id, ...rest);
      return st.training && id === a!.id ? { ...m, epochs: m.epochs.slice(0, st.epoch - 1) } : m;
    });
    vi.useFakeTimers();
    openCompare([a!.id, b!.id]);
    await tickFake();
    expect(chipText(a!.name)).toContain(metric(fullA[0]!.val.map50_95));
    expect(chipText(b!.name)).toContain('metrics failed');
    st.training = false;
    await tickFake(COMPARE_POLL_MS);
    expect(chipText(a!.name)).toContain(metric(fullA.at(-1)!.val.map50_95));
    expect(chipText(b!.name)).toContain('metrics failed');
    st.failB = false;
    await tickFake(COMPARE_POLL_MS);
    expect(env.target.querySelector('.stale-note')).toBeNull();
    expect(chipText(b!.name)).toContain(metric(fullB.at(-1)!.val.map50_95));
    expect(chipText(a!.name)).toContain(metric(fullA.at(-1)!.val.map50_95));
  });
});

describe('Compare: slot reclamation, partial/total metrics recovery, 404 loop guard, Precision, and layout edges', () => {
  it('reconciles missing IDs out of ?ids= (all missing or alongside valid runs) and restores the picker', async () => {
    openCompare(['missing_1', 'missing_2', 'missing_3', 'missing_4']);
    const notice = await until(() => env.target.querySelector('[data-missing-runs]'), 'missing runs notice');
    expect(notice.textContent).toContain('Removed 4 missing runs');
    expect(notice.textContent).toContain('missing_1');
    expect(notice.textContent).toContain('missing_4');
    expect(router.route.query.get('ids')).toBeNull();
    expect(env.target.textContent).toContain('Pick runs to compare');
    expect(env.target.querySelector('.empty select[aria-label="Add a run to the comparison"]')).not.toBeNull();
    click(q<HTMLButtonElement>('button', notice));
    expect(env.target.querySelector('[data-missing-runs]')).toBeNull();

    env.unmount();
    const [a] = await nonQueuedRuns(1);
    openCompare([a!.id, 'gone_1', 'gone_2', 'gone_3']);
    await until(() => env.target.querySelector('[data-missing-runs]'), 'missing notice');
    expect(router.route.query.get('ids')).toBe(a!.id);
    expect(qa('.chip', env.target)).toHaveLength(1);
    expect(env.target.querySelector('select[aria-label="Add a run to the comparison"]')).not.toBeNull();
  });

  it('handles per-run Retry, total ErrorState Retry, and confirmed 404 without spinning runMetrics', async () => {
    const [a, b] = await completedRuns(2);
    const realRuns = env.api.runs.bind(env.api);
    const realMetrics = env.api.runMetrics.bind(env.api);
    const fullA = (await realMetrics(a!.id)).epochs;
    const fullB = (await realMetrics(b!.id)).epochs;

    // Partial failure -> per-run Retry.
    let failB = true;
    const metricsSpy = vi.spyOn(env.api, 'runMetrics').mockImplementation(async (id, ...rest) => {
      if (id === b!.id && failB) throw new ApiError(500, 'internal', 'metrics unavailable');
      return realMetrics(id, ...rest);
    });
    vi.useFakeTimers();
    openCompare([a!.id, b!.id]);
    await tickFake();
    expect(env.target.querySelector('.swap')).not.toBeNull();
    expect(chipText(a!.name)).toContain(metric(fullA.at(-1)!.val.map50_95));
    expect(chipText(b!.name)).toContain('metrics failed');
    expect(env.target.querySelector(`a[aria-label="Open ${b!.name}"]`)).not.toBeNull();
    expect(env.target.querySelector('.stale-note')?.textContent).toContain(`Could not load metrics for ${b!.name}`);
    metricsSpy.mockClear();
    failB = false;
    click(q<HTMLButtonElement>(`button[aria-label="Retry metrics for ${b!.name}"]`, env.target));
    await tickFake();
    expect(env.target.querySelector('.stale-note')).toBeNull();
    expect(metricsSpy).toHaveBeenCalledTimes(1);
    expect(metricsSpy).toHaveBeenCalledWith(b!.id, expect.any(AbortSignal));
    expect(chipText(b!.name)).toContain(metric(fullB.at(-1)!.val.map50_95));

    // Total initial failure -> ErrorState Retry.
    resetSubcase();
    let failAll = true;
    vi.spyOn(env.api, 'runMetrics').mockImplementation(async (id, ...rest) => {
      if (failAll) throw new ApiError(500, 'internal', 'all metrics down');
      return realMetrics(id, ...rest);
    });
    openCompare([a!.id, b!.id]);
    await until(() => env.target.textContent?.includes("Could not load these runs' metrics"), 'full error state');
    expect(env.target.querySelector('.stale-note')).toBeNull();
    failAll = false;
    click(btn(/^Retry$/, env.target)!);
    await until(() => env.target.querySelector('.swap') && !env.target.textContent?.includes("Could not load these runs' metrics"), 'recovered');

    // Confirmed 404 while runs refresh is held must not loop runMetrics.
    resetSubcase();
    let runsCall = 0;
    const heldRefresh = deferred();
    vi.spyOn(env.api, 'runs').mockImplementation(async (...rest) => {
      const list = await realRuns(...rest);
      if (++runsCall === 1) return list;
      await heldRefresh.promise;
      return list.filter((r) => r.id !== b!.id);
    });
    let bState: '500' | '404' = '500';
    let bCalls = 0;
    vi.spyOn(env.api, 'runMetrics').mockImplementation(async (id, ...rest) => {
      if (id === b!.id) {
        bCalls++;
        throw bState === '500' ? new ApiError(500, 'internal', 'boom') : new ApiError(404, 'run_not_found', 'deleted');
      }
      return realMetrics(id, ...rest);
    });
    vi.useFakeTimers();
    openCompare([a!.id, b!.id]);
    await tickFake();
    expect(bCalls).toBe(1);
    bState = '404';
    click(q<HTMLButtonElement>(`button[aria-label="Retry metrics for ${b!.name}"]`, env.target));
    await tickFake();
    expect(bCalls).toBe(2);
    heldRefresh.resolve();
    await tickFake();
    expect(router.route.query.get('ids')).toBe(a!.id);
    expect(bCalls).toBe(2);
  });

  it('supports Precision metric, shows "no detections" for zero-detection runs, resets By-progress cursor on X switch, and keeps phone sheet closed across resize', async () => {
    const [a, b] = await completedRuns(2);
    const mA = await env.api.runMetrics(a!.id);
    openCompare([a!.id, b!.id]);
    await until(() => env.target.querySelector('.swap'), 'chart');
    const precRadio = radio('Precision', q('[role="radiogroup"][aria-label="Metric"]', env.target));
    click(precRadio);
    expect(precRadio.getAttribute('aria-checked')).toBe('true');
    expect(chipText(a!.name)).toContain(metric(mA.epochs.at(-1)!.val.precision));
    expect(q('.chips-head .at', env.target).textContent).toContain('at best-F1 conf');

    // Zero-detection run displays "no detections", never "conf 1.00".
    const realMetrics = env.api.runMetrics.bind(env.api);
    vi.spyOn(env.api, 'runMetrics').mockImplementation(async (id, ...rest) => {
      const m = await realMetrics(id, ...rest);
      if (id !== a!.id) return m;
      const val = { map50: 0, map50_95: 0, precision: 0, recall: 0, per_class: [], best_f1_conf: 1 };
      return { ...m, epochs: m.epochs.map((e) => ({ ...e, val })) };
    });
    openCompare([a!.id, b!.id]);
    const pr = await until(() => qa('#cmp-table tbody tr', env.target).find((tr) => tr.querySelector('td.k')?.textContent === 'Precision · recall' && tr.textContent?.includes('ep ')), 'precision · recall');
    const cells = qa('td', pr).slice(1).map((td) => td.textContent ?? '');
    expect(cells[0]).toContain('no detections');
    expect(cells[0]).not.toContain('conf 1.00');
    expect(cells[1]).toContain(`ep ${b!.best?.epoch}`);

    // By-progress crosshair tolerance and cursor reset on X axis switch.
    resetSubcase();
    const listRuns = env.api.runs.bind(env.api);
    const ep = (base: Awaited<ReturnType<typeof realMetrics>>['epochs'][number], epoch: number, m: number) => ({
      ...base, epoch, val: { ...base.val, map50: m, map50_95: m, precision: 0.5, recall: 0.5, per_class: [], best_f1_conf: 0.5 },
    });
    vi.spyOn(env.api, 'runs').mockImplementation(async (...args) =>
      (await listRuns(...args)).map((r) => (r.id === a!.id ? { ...r, epochs: 10, epoch: 10 } : r.id === b!.id ? { ...r, epochs: 50, epoch: 50 } : r)),
    );
    vi.spyOn(env.api, 'runMetrics').mockImplementation(async (id, ...rest) => {
      const m = await realMetrics(id, ...rest);
      const base = m.epochs[0]!;
      if (id === a!.id) return { ...m, epochs: Array.from({ length: 10 }, (_, i) => ep(base, i + 1, 0.2 + i * 0.05)) };
      if (id === b!.id) return { ...m, epochs: Array.from({ length: 50 }, (_, i) => ep(base, i + 1, 0.1 + i * 0.01)) };
      return m;
    });
    stubDescriptor(env, HTMLElement.prototype, 'clientWidth', { get: () => 640 });
    openCompare([a!.id, b!.id]);
    const svg = await until(() => env.target.querySelector<SVGSVGElement>('.plot svg'), 'chart svg');
    pressKey(svg, 'Home');
    pressKey(svg, 'ArrowRight');
    pressKey(svg, 'ArrowRight');
    pressKey(svg, 'ArrowRight');
    expect(chipText(a!.name)).toContain(metric(0.2));
    expect(q('.chips-head .at', env.target).textContent).toContain('% through');
    click(qa<HTMLButtonElement>('[aria-label="X axis"] [role="radio"]', env.target).find((el) => el.textContent?.includes('epoch'))!);
    expect(q('.chips-head .at', env.target).textContent).toContain('Latest');

    // Phone sheet does not reopen after resizing phone -> tablet -> phone.
    resetSubcase();
    openCompare([a!.id, b!.id], 768);
    await until(() => env.target.querySelector('.c-head'), 'tablet layout');
    setViewportWidth(env, 390);
    click(await until(() => btn(/^Edit$/, env.target), 'phone Edit button'));
    expect(document.querySelector('dialog[open]')).not.toBeNull();
    setViewportWidth(env, 768);
    await until(() => !!env.target.querySelector('.c-head'), 'tablet again');
    expect(document.querySelector('dialog[open]')).toBeNull();
    setViewportWidth(env, 390);
    await until(() => !env.target.querySelector('.c-head'), 'phone again');
    expect(document.querySelector('dialog[open]')).toBeNull();
  });
});
