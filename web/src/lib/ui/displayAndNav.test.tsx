// @vitest-environment happy-dom
// Consolidated display & navigation suites: ErrorState, rowNav, TileGrid, Note, PathText, SortHeader, Stat, and StatusBadge.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { flush, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import type { RunCloud, RunStatus } from '$lib/api/types';
import { fromHTML } from '../../../framework/testing';
import ErrorState, { type ErrorStateProps } from './ErrorState';
import Note from './Note';
import PathText, { splitPath } from './PathText';
import { forgetRows, navRows, rowNav, settleTabStop, stepRow, type RowNavOptions } from './rowNav';
import SortHeader from './SortHeader';
import Stat, { figureParts } from './Stat';
import StatusBadge, { statusWord, type StatusBadgeProps } from './StatusBadge';
import { fireKey, hostEl, makeRect, mountUi, onTeardown, stubResizeObserver, teardownUi } from './testHelpers.testing';
import TileGrid, { type TileGridProps } from './TileGrid';

afterEach(() => { teardownUi(); forgetRows(); });

describe('ErrorState', () => {
  const show = (props: ErrorStateProps) => {
    const { target, unmount } = mountUi(() => <ErrorState {...props} />);
    return { target, text: (sel: string) => target.querySelector(sel)?.textContent ?? null, lines: () => [...target.querySelectorAll('.code .line')].map((e) => e.textContent), done: () => { unmount(); target.remove(); } };
  };

  it('formats hints, OOM details, custom screen hints, deleted resources, GET request titles, and connect_refused', () => {
    const r1 = show({ error: new ApiError(404, 'device_not_found', 'device gpu:3 is not available', 'this machine has gpu:0, cpu; use device `auto` or `cpu`'), title: 'Could not start' });
    expect([r1.text('.msg'), r1.text('.hint')]).toEqual(['Device gpu:3 is not available.', 'This machine has gpu:0, cpu; use device auto or cpu.']);
    expect([...r1.target.querySelectorAll('.hint code')].map((e) => e.textContent)).toEqual(['auto', 'cpu']);
    r1.done();

    const r2 = show({ error: new ApiError(507, 'gpu_out_of_memory', 'the GPU ran out of memory (wgpu backend: Out of Memory)', 'lower `batch` or `imgsz`, or use a smaller `arch` (folo-n, folo-s)'), title: 'Prediction failed', actions: () => fromHTML('<button class="extra">Run in this browser</button>') });
    expect([r2.text('.msg'), r2.text('.hint'), r2.text('.code .line'), r2.text('.acts .extra')]).toEqual(['The GPU ran out of memory.', 'Lower batch or imgsz, or use a smaller arch (folo-n, folo-s).', 'wgpu backend: Out of Memory', 'Run in this browser']);
    r2.done();

    const r3 = show({ error: new ApiError(507, 'gpu_out_of_memory', 'the GPU ran out of memory (wgpu backend: Out of Memory)', 'lower `batch` or `imgsz`'), title: 'Prediction failed', hint: 'Run it in this browser instead.' });
    expect(r3.text('.hint')).toBe('Run it in this browser instead.');
    expect(r3.lines()).toContain('Server hint: Lower batch or imgsz.');
    r3.done();

    for (const [code, title, msg, list, path] of [
      ['run_not_found', 'Run not found', 'This run was deleted or the link is wrong.', 'All runs', '#/runs'],
      ['model_not_found', 'Model not found', 'This model was deleted or the link is wrong.', 'All models', '#/models'],
      ['dataset_not_found', 'Dataset not found', 'This dataset was deleted or the link is wrong.', 'All datasets', '#/datasets'],
      ['bench_not_found', 'Benchmark not found', 'This benchmark was deleted or the link is wrong.', 'All benchmarks', '#/benchmarks'],
      ['label_job_not_found', 'Labeling job not found', 'This labeling job was deleted or the link is wrong.', 'All labeling jobs', '#/datasets/label'],
    ]) {
      const r = show({ error: new ApiError(404, code!, `thing 'x_1' does not exist`, 'list_things (MCP) or GET /api/things lists the things that exist'), title: 'Could not load this', retry: () => {} });
      expect([r.text('.title'), r.text('.msg'), r.target.querySelector('.hint'), r.text('.code .line')]).toEqual([title, msg, null, `${code} · HTTP 404`]);
      expect(r.target.textContent).not.toContain('MCP');
      const btns = [...r.target.querySelectorAll('.acts a, .acts button')];
      expect(btns.map((b) => b.textContent?.trim())).toEqual([list]);
      expect(btns[0]!.getAttribute('href')).toBe(path);
      r.done();
    }

    const page = hostEl('div'); page.className = 'page'; page.innerHTML = '<header><a href="#/models">All models</a></header>';
    mountUi(() => <ErrorState error={new ApiError(404, 'model_not_found', "model 'm_1' does not exist")} />, page);
    expect(page.querySelector('.err .acts')).toBeNull();

    const dev = show({ error: new ApiError(404, 'device_not_found', 'no gpu:3', null), retry: () => {}, title: 'Could not start' });
    expect([dev.text('.title'), dev.text('.acts button')]).toEqual(['Could not start', 'Retry']);
    dev.done();
    const agent = show({ error: new ApiError(409, 'run_active', 'a run is active', 'run_status (GET /api/runs/{id}) has its state'), title: 'Could not delete' });
    expect(agent.target.querySelector('.hint')).toBeNull();
    expect(agent.lines()).toContain('Server hint: Run_status (GET /api/runs/{id}) has its state.');
    agent.done();

    for (const [req, title] of [['GET /api/runs', 'Could not load runs'], ['GET /api/runs/run_1', 'Could not load this run'], ['GET /api/runs/run_1/metrics', "Could not load the run's metrics"], ['GET /api/label/jobs', 'Could not load labeling jobs'], ['GET /api/system', 'Could not load the system information'], ['GET /api//system', 'Could not load the system information']]) {
      const r = show({ error: new ApiError(500, 'internal', 'boom', null, req) });
      expect(r.text('.title')).toBe(title); expect(r.lines()).toEqual(['internal · HTTP 500', req]); r.done();
    }
    expect(show({ error: new ApiError(500, 'internal', 'boom', null, 'POST /api/runs') }).text('.title')).toBe('The server ran into a problem');
    expect(show({ error: new Error('boom') }).text('.title')).toBe('Something went wrong');
    expect(show({ error: new ApiError(500, 'internal', 'boom', null) }).target.querySelector('.hint')).toBeNull();

    const cr = show({ error: new ApiError(0, 'connect_refused', "This server needs a token (folo serve --token), which Studio can't send."), title: 'Could not load the overview', retry: () => {} });
    expect([cr.text('.title'), cr.target.querySelector('details.code')]).toEqual(['Could not load the overview', null]);
    expect(cr.text('.msg')).toContain('folo serve --token');
    expect([...cr.target.querySelectorAll('.acts button, .acts a')].map((el) => el.textContent?.trim())).toEqual(['Connection settings', 'Retry']);
  });
});

describe('rowNav', () => {
  const table = (n: number) => {
    const t = hostEl('table');
    t.innerHTML = `<tbody>${Array.from({ length: n }, (_, i) => `<tr data-row data-id="r${i}"><td><a href="#/r${i}">r${i}</a></td></tr>`).join('')}</tbody>`;
    return { t, rows: [...t.querySelectorAll<HTMLTableRowElement>('tr')] };
  };
  const attachNav = (t: HTMLElement, opts?: RowNavOptions) => { const nav = rowNav(t, opts); onTeardown(() => nav.destroy()); return nav; };

  it('steps rows, settles tab stops, navigates with J/K/arrows/Enter/X, respects typing/dialogs, and resumes by id across routes', async () => {
    const rs = [1, 2, 3].map(() => document.createElement('tr'));
    expect(stepRow(rs, rs[0]!, 1)).toBe(rs[1]); expect(stepRow(rs, rs[2]!, 1)).toBe(rs[2]); expect(stepRow(rs, rs[0]!, -1)).toBe(rs[0]);
    expect(stepRow(rs, null, 1)).toBe(rs[0]); expect(stepRow(rs, rs[1]!, 'last')).toBe(rs[2]); expect(stepRow([], null, 1)).toBeUndefined();
    settleTabStop(rs, rs[1]); expect(rs.map((r) => r.tabIndex)).toEqual([-1, 0, -1]);
    settleTabStop(rs, document.createElement('tr')); expect(rs.map((r) => r.tabIndex)).toEqual([0, -1, -1]);

    const t1 = table(3), open = vi.fn();
    attachNav(t1.t);
    expect(t1.rows.map((r) => r.tabIndex)).toEqual([0, -1, -1]);
    t1.rows[0]!.focus(); fireKey(t1.rows[0]!, 'j');
    expect(document.activeElement).toBe(t1.rows[1]); expect(t1.rows.map((r) => r.tabIndex)).toEqual([-1, 0, -1]);
    fireKey(t1.rows[1]!, 'ArrowDown'); expect(document.activeElement).toBe(t1.rows[2]);
    fireKey(t1.rows[2]!, 'k'); fireKey(t1.rows[1]!, 'ArrowUp'); expect(document.activeElement).toBe(t1.rows[0]);
    t1.rows[0]!.addEventListener('click', open); fireKey(t1.rows[0]!, 'Enter'); expect(open).toHaveBeenCalledOnce();
    teardownUi(); forgetRows();

    const t2 = table(2), toggle = vi.fn();
    attachNav(t2.t, { toggle });
    t2.rows[1]!.focus(); fireKey(t2.rows[1]!, 'x'); expect(toggle).toHaveBeenCalledWith(t2.rows[1]);
    const link = t2.rows[1]!.querySelector('a')!;
    link.focus(); expect(fireKey(link, 'k').defaultPrevented).toBe(false); expect(document.activeElement).toBe(link);
    teardownUi(); forgetRows();

    const t3 = table(2);
    attachNav(t3.t);
    (document.activeElement as HTMLElement | null)?.blur();
    fireKey(document.body, 'j'); expect(document.activeElement).toBe(t3.rows[0]);
    const input = hostEl('input'); input.focus(); fireKey(input, 'j'); expect(document.activeElement).toBe(input);
    input.blur(); const beforeModal = document.activeElement;
    const dlg = hostEl('dialog'); dlg.setAttribute('open', '');
    const modalEv = fireKey(document.body, 'j');
    expect([modalEv.defaultPrevented, document.activeElement, t3.rows.includes(document.activeElement as HTMLTableRowElement)]).toEqual([false, beforeModal, false]);
    teardownUi(); forgetRows();

    location.hash = '#/runs';
    const first = table(4), nav1 = attachNav(first.t);
    first.rows[0]!.focus(); fireKey(first.rows[0]!, 'j'); fireKey(first.rows[1]!, 'j'); fireKey(first.rows[2]!, 'Enter');
    nav1.destroy(); first.t.remove();
    const again = hostEl('table'); attachNav(again);
    again.innerHTML = `<tbody>${[0, 1, 2, 3].map((i) => `<tr data-row data-id="r${i}"></tr>`).join('')}</tbody>`;
    await new Promise((r) => setTimeout(r));
    const aRows = [...again.querySelectorAll<HTMLElement>('tr')];
    expect(aRows.map((r) => r.tabIndex)).toEqual([-1, -1, 0, -1]);
    (document.activeElement as HTMLElement | null)?.blur();
    fireKey(window, 'j'); expect(document.activeElement).toBe(aRows[2]);
    fireKey(aRows[2]!, 'j'); expect(document.activeElement).toBe(aRows[3]);
    location.hash = '#/models';
    const other = table(3); attachNav(other.t); expect(other.rows.map((r) => r.tabIndex)).toEqual([0, -1, -1]);
    teardownUi(); forgetRows();

    location.hash = '#/datasets';
    const makeDup = () => {
      const t = hostEl('table'); t.setAttribute('aria-label', 'Datasets');
      t.innerHTML = `<tbody>${['ds_a', 'ds_b', 'ds_c'].map((id) => `<tr data-row data-id="${id}" aria-label="shapes"></tr>`).join('')}</tbody>`;
      return { t, rows: [...t.querySelectorAll<HTMLElement>('tr')] };
    };
    const d1 = makeDup(), nd = attachNav(d1.t); d1.rows[1]!.focus(); nd.destroy(); d1.t.remove();
    const d2 = makeDup(); attachNav(d2.t); expect(d2.rows.map((r) => r.tabIndex)).toEqual([-1, 0, -1]);
  });

  it('short-circuits hidden containers, skips CSS-hidden rows, ignores cell-only mutations, and checks only next row', async () => {
    const t1 = table(4), rootVis = vi.fn().mockReturnValue(false), rowVis = t1.rows.map(() => vi.fn().mockReturnValue(true));
    Object.defineProperty(t1.t, 'checkVisibility', { value: rootVis, configurable: true });
    t1.rows.forEach((r, i) => Object.defineProperty(r, 'checkVisibility', { value: rowVis[i], configurable: true }));
    expect(navRows(t1.t)).toEqual([]); expect(rootVis).toHaveBeenCalledTimes(1);
    for (const spy of rowVis) expect(spy).not.toHaveBeenCalled();
    rootVis.mockReturnValue(true); rowVis[1]!.mockReturnValue(false); t1.rows[3]!.hidden = true;
    expect(navRows(t1.t)).toEqual([t1.rows[0], t1.rows[2]]);
    attachNav(t1.t); t1.rows[0]!.focus(); for (const spy of rowVis) spy.mockClear();
    fireKey(t1.rows[0]!, 'ArrowDown');
    expect(document.activeElement).toBe(t1.rows[2]); expect(t1.rows.slice(0, 3).map((r) => r.tabIndex)).toEqual([-1, -1, 0]);
    expect(rowVis[0]).not.toHaveBeenCalled(); expect(rowVis[1]).toHaveBeenCalledTimes(1); expect(rowVis[2]).toHaveBeenCalledTimes(1);
    teardownUi(); forgetRows();

    const t2 = table(4), rv2 = vi.fn().mockReturnValue(true), rw2 = t2.rows.map(() => vi.fn().mockReturnValue(true));
    Object.defineProperty(t2.t, 'checkVisibility', { value: rv2, configurable: true });
    t2.rows.forEach((r, i) => Object.defineProperty(r, 'checkVisibility', { value: rw2[i], configurable: true }));
    attachNav(t2.t); expect(rv2).toHaveBeenCalledTimes(1);
    t2.rows[0]!.querySelector('td')!.appendChild(Object.assign(document.createElement('span'), { textContent: 'epoch 4' }));
    await new Promise((r) => setTimeout(r, 0)); expect(rv2).toHaveBeenCalledTimes(1);
    t2.rows[0]!.focus(); rv2.mockClear(); for (const spy of rw2) spy.mockClear();
    fireKey(t2.rows[0]!, 'j');
    expect(document.activeElement).toBe(t2.rows[1]); expect(rv2).toHaveBeenCalledTimes(1); expect(rw2[1]).toHaveBeenCalledTimes(1);
    expect(rw2[2]).not.toHaveBeenCalled(); expect(rw2[3]).not.toHaveBeenCalled();
    const extra = document.createElement('tr'); extra.setAttribute('data-row', ''); extra.dataset.id = 'r4';
    t2.t.querySelector('tbody')!.appendChild(extra);
    await new Promise((r) => setTimeout(r, 0));
    expect([rv2.mock.calls.length, extra.tabIndex]).toEqual([2, -1]);
  });
});

describe('TileGrid', () => {
  const setupGridEnv = () => {
    vi.useFakeTimers();
    let gridTop = 0, gridWidth = 800;
    vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockImplementation(function (this: HTMLElement) { return this.classList.contains('grid') ? gridWidth : 0; });
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) { return makeRect({ left: 0, top: this.classList.contains('grid') ? gridTop : 0, width: 800, height: 0, right: 0 }); });
    vi.spyOn(window, 'innerHeight', 'get').mockReturnValue(600);
    return {
      setWidth: (w: number) => (gridWidth = w),
      scrollToTop: async (top: number, ms = 20) => { gridTop = top; window.dispatchEvent(new Event('scroll')); await vi.advanceTimersByTimeAsync(ms); flush(); },
      mountGrid: (over: Partial<TileGridProps> = {}) => mountUi(() => <TileGrid total={400} density="m" aspect={4 / 3} label={(i) => `tile ${i}`} onopen={() => {}} toolbar=".toolbar" tile={(i) => <span>{i()}</span>} {...over} />),
    };
  };

  it('avoids rAF starvation, stabilises tabIdx on sub-row scroll, clamps onrange, biases directional overscan, caches toolbar, and coalesces ResizeObserver', async () => {
    const g1 = setupGridEnv(), ranges1: [number, number][] = [], cancelSpy = vi.spyOn(window, 'cancelAnimationFrame'), rafSpy = vi.spyOn(window, 'requestAnimationFrame');
    g1.mountGrid({ onrange: (lo, hi) => ranges1.push([lo, hi]) });
    ranges1.length = 0; cancelSpy.mockClear(); rafSpy.mockClear();
    for (let k = 1; k <= 6; k++) await g1.scrollToTop(-k * 160, 8);
    await vi.advanceTimersByTimeAsync(20); flush();
    expect(cancelSpy).not.toHaveBeenCalled();
    expect(ranges1.length).toBeGreaterThanOrEqual(2); expect(ranges1.at(-1)![0]).toBeGreaterThan(0);
    teardownUi();

    const g2 = setupGridEnv(), v2 = g2.mountGrid();
    await g2.scrollToTop(-1000);
    const tabCell = () => v2.target.querySelector<HTMLElement>('.cell[tabindex="0"]')?.dataset.i;
    const before = tabCell(); expect(Number(before)).toBeGreaterThan(0);
    await g2.scrollToTop(-1005); expect(tabCell()).toBe(before);
    teardownUi();

    const g3 = setupGridEnv(), total = signal(10), ranges3: [number, number, number, number][] = [];
    const v3 = mountUi(() => <TileGrid total={total.get()} density="m" aspect={4 / 3} label={(i) => `tile ${i}`} onopen={() => {}} onrange={(lo, hi, vLo, vHi) => ranges3.push([lo, hi, vLo, vHi])} toolbar=".toolbar" directional tile={(i) => <span>{i()}</span>} />);
    const lr = ranges3.at(-1)!;
    expect(lr[0] >= 0 && lr[1] <= 10 && lr[2] >= lr[0] && lr[3] >= lr[2] && lr[3] <= lr[1]).toBe(true);
    v3.target.querySelector<HTMLElement>('.cell[data-i="9"]')!.dispatchEvent(new FocusEvent('focus')); flush();
    expect(v3.target.querySelector<HTMLElement>('.cell[tabindex="0"]')?.dataset.i).toBe('9');
    total.set(9); flush();
    const active = v3.target.querySelector<HTMLElement>('.cell[tabindex="0"]');
    expect(active).not.toBeNull(); expect(Number(active!.dataset.i)).toBeLessThan(9);
    await g3.scrollToTop(1200);
    const below = ranges3.at(-1)!;
    expect(below.every((v) => v >= 0 && v <= 9) && below[2] <= below[3]).toBe(true);
    teardownUi();

    const g4 = setupGridEnv(), tb = hostEl('div'); tb.className = 'toolbar';
    const qsSpy = vi.spyOn(document, 'querySelector'), aspect = signal(4 / 3), ranges4: [number, number, number, number][] = [];
    const v4 = mountUi(() => <TileGrid total={400} density="m" aspect={aspect.get()} label={(i) => `tile ${i}`} onopen={() => {}} onrange={(lo, hi, vLo, vHi) => ranges4.push([lo, hi, vLo, vHi])} toolbar=".toolbar" directional tile={(i) => <span>{i()}</span>} />);
    qsSpy.mockClear();
    await g4.scrollToTop(-20 * 154);
    expect([ranges4.at(-1)![2] - ranges4.at(-1)![0], ranges4.at(-1)![1] - ranges4.at(-1)![3]]).toEqual([4, 12]);
    expect(qsSpy).not.toHaveBeenCalled();
    await g4.scrollToTop(-10 * 154 - 40);
    expect([ranges4.at(-1)![2] - ranges4.at(-1)![0], ranges4.at(-1)![1] - ranges4.at(-1)![3]]).toEqual([12, 4]);
    const beforeSub = ranges4.length; await g4.scrollToTop(-10 * 154 - 36); expect(ranges4.length).toBe(beforeSub);
    tb.remove(); hostEl('div').className = 'toolbar'; qsSpy.mockClear();
    window.dispatchEvent(new Event('resize')); await vi.advanceTimersByTimeAsync(20); flush();
    expect(qsSpy).toHaveBeenCalledWith('.toolbar');
    aspect.set(0); flush();
    const h = parseFloat((v4.target.querySelector('.grid') as HTMLElement).style.height);
    expect(Number.isFinite(h) && h > 0).toBe(true);
    teardownUi();

    const g5 = setupGridEnv(), ro = stubResizeObserver(), raf5 = vi.spyOn(window, 'requestAnimationFrame'), caf5 = vi.spyOn(window, 'cancelAnimationFrame');
    const v5 = g5.mountGrid({ total: 16 }), grid = v5.target.querySelector('.grid') as HTMLElement, initH = grid.style.height;
    expect([grid.getAttribute('aria-colcount'), ro.callbacks.length]).toEqual(['4', 1]);
    raf5.mockClear(); ro.trigger(); expect(raf5).not.toHaveBeenCalled();
    g5.setWidth(360); ro.trigger(); ro.trigger(); flush();
    expect(raf5).toHaveBeenCalledTimes(1); expect([grid.style.height, grid.getAttribute('aria-colcount')]).toEqual([initH, '4']);
    await vi.advanceTimersByTimeAsync(20); flush();
    expect(grid.getAttribute('aria-colcount')).toBe('2'); expect(grid.style.height).not.toBe(initH);
    g5.setWidth(600); ro.trigger(); v5.unmount();
    expect(caf5).toHaveBeenCalled(); expect(ro.disconnect).toHaveBeenCalledTimes(1);
  });
});

describe('Note, PathText, SortHeader, Stat, and StatusBadge', () => {
  it('renders Note spacing, PathText middle-elision + rAF resize, SortHeader aria-sort, Stat figureParts/CSS, and StatusBadge handover/pulse CSS', async () => {
    const sp = hostEl('span'); sp.append('0.000833');
    mountUi(() => <Note text="(requested 0.01)" fact />, sp);
    expect(sp.textContent).toBe('0.000833 (requested 0.01)');

    expect(splitPath('D:/folo-sweep3/studio-data/work/messy/place-a/cells')).toEqual({ head: 'D:/folo-sweep3/studio-data/work/messy', tail: '/place-a/cells' });
    expect([splitPath('D:/folo-sweep3/studio-data/work/messy/place-b/cells').tail, splitPath('D:/data/coco'), splitPath('/data/coco/'), splitPath('C:\\Users\\me\\data\\bccd'), splitPath('/'), splitPath('D:/'), splitPath('C:\\')]).toEqual([
      '/place-b/cells', { head: '', tail: 'D:/data/coco' }, { head: '', tail: '/data/coco' }, { head: 'C:\\Users\\me', tail: '\\data\\bccd' }, { head: '', tail: '/' }, { head: '', tail: 'D:/' }, { head: '', tail: 'C:\\' },
    ]);
    vi.useFakeTimers();
    const ro = stubResizeObserver(), rafSpy = vi.spyOn(window, 'requestAnimationFrame'), cafSpy = vi.spyOn(window, 'cancelAnimationFrame');
    const pt = mountUi(() => PathText({ path: 'D:/folo-sweep3/studio-data/work/messy/place-a/cells' }));
    const root = pt.target.querySelector('.ui-path') as HTMLElement, head = root.querySelector('.head') as HTMLElement;
    let sw = 100; const cw = 100;
    Object.defineProperty(head, 'scrollWidth', { get: () => sw }); Object.defineProperty(head, 'clientWidth', { get: () => cw });
    expect([root.classList.contains('cut'), ro.callbacks.length]).toEqual([false, 1]);
    sw = 240; ro.trigger(); ro.trigger();
    expect(rafSpy).toHaveBeenCalledTimes(1); expect(root.classList.contains('cut')).toBe(false);
    await vi.advanceTimersByTimeAsync(20); expect(root.classList.contains('cut')).toBe(true);
    ro.trigger(); pt.unmount();
    expect(cafSpy).toHaveBeenCalled(); expect(ro.disconnect).toHaveBeenCalledTimes(1);
    teardownUi();

    const onsort = vi.fn();
    const sorted = mountUi(() => <SortHeader label="mAP50-95" dir="desc" onsort={onsort} align="right" />, hostEl('tr')).target.querySelector('th')!;
    expect(sorted.getAttribute('aria-sort')).toBe('descending');
    sorted.querySelector('button')!.click(); flush(); expect(onsort).toHaveBeenCalledOnce();
    expect(mountUi(() => <SortHeader label="Model" dir={null} onsort={() => {}} />, hostEl('tr')).target.querySelector('th')!.hasAttribute('aria-sort')).toBe(false);

    expect(figureParts('12m 02s')).toEqual([{ t: '12', k: 'n' }, { t: 'm', k: 'u' }, { t: ' 02', k: 'n' }, { t: 's', k: 'u' }]);
    expect(figureParts('1h 04m').map((p) => p.k)).toEqual(['n', 'u', 'n', 'u']);
    expect(figureParts('7m')).toEqual([{ t: '7', k: 'n' }, { t: 'm', k: 'u' }]);
    expect(figureParts('0.849 / 0.762')).toEqual([{ t: '0.849', k: 'n' }, { t: ' / ', k: 'slash' }, { t: '0.762', k: 'n' }]);
    for (const v of ['0.494', '1,234', '—', '2.62']) expect(figureParts(v)).toEqual([{ t: v, k: 'n' }]);
    const st = mountUi(() => (<><Stat label="Throughput" value="314" unit="img/s" /><Stat label="Time left" value="12m 02s" /><Stat label="Precision / Recall" value="0.849 / 0.762" size="lg" /></>));
    const [ips, time, pr] = [...st.target.querySelectorAll('.value')];
    expect([ips!.textContent, ips!.querySelector('.unit')!.textContent, [...time!.querySelectorAll('.unit')].map((u) => u.textContent), pr!.querySelector('.slash')!.textContent, pr!.textContent, pr!.querySelector('.unit')]).toEqual([
      '314img/s', 'img/s', ['m', 's'], ' / ', '0.849 / 0.762', null,
    ]);
    const statSrc = readFileSync(resolve(process.cwd(), 'src/lib/ui/Stat.tsx'), 'utf8'), unitCss = statSrc.match(/\n {2}\.unit \{([^}]*)\}/)![1]!;
    expect(unitCss).toContain('font-size: var(--type-sm-size)'); expect(unitCss).toContain('color: var(--text-tertiary)');
    expect(statSrc).not.toMatch(/\.(lg|sm) \.unit/);

    const run = (status: RunStatus, phase?: string) => ({ status, cloud: phase === undefined ? undefined : ({ phase } as RunCloud) });
    const badge = (props: StatusBadgeProps) => mountUi(() => <StatusBadge {...props} />).target.querySelector<HTMLElement>('.badge')!;
    expect([statusWord(run('queued', 'provisioning')), statusWord(run('queued', 'booting')), statusWord(run('queued', 'syncing')), statusWord(run('queued', 'training')), statusWord(run('queued')), statusWord(run('running', 'training')), statusWord(run('completed', 'released'))]).toEqual([
      'Provisioning', 'Booting', 'Uploading data', 'Queued', 'Queued', 'Running', 'Completed',
    ]);
    const pill = badge({ run: run('queued', 'syncing') }), job = badge({ state: { status: 'running', label: 'Labeling' }, plain: true });
    expect([pill.classList.contains('queued'), pill.textContent?.trim(), badge({ run: run('queued', 'provisioning'), plain: true, dotOnly: true }).querySelector('.sr-only')?.textContent, job.classList.contains('running'), job.textContent?.trim()]).toEqual([
      true, 'Uploading data', 'Provisioning', true, 'Labeling',
    ]);
    const live = badge({ run: run('running') }), held = badge({ run: run('running'), lastKnown: 'Last known: Running · 2m ago' });
    expect([live.classList.contains('running'), live.classList.contains('held'), live.querySelector('.dot') !== null, held.classList.contains('running'), held.classList.contains('held')]).toEqual([true, false, true, true, true]);
    const sbCss = readFileSync(resolve(import.meta.dirname, 'StatusBadge.tsx'), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
    expect(sbCss).not.toContain('live-pulse');
    expect(sbCss).toContain('.running:not(.held) .dot::after');
    expect(sbCss).toContain('@keyframes status-badge-pulse');
    expect(sbCss).toContain('will-change: transform, opacity');
    expect(sbCss).toMatch(/@media \(prefers-reduced-motion: reduce\)[\s\S]*content: none/);
  });
});
