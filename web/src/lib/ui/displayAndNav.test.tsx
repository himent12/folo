// @vitest-environment happy-dom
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

  it('formats hints, OOM details, deleted resources, GET request titles, and connect_refused', () => {
    const r1 = show({ error: new ApiError(404, 'device_not_found', 'device gpu:3 is not available', 'use device `auto` or `cpu`'), title: 'Could not start' });
    expect([r1.text('.msg'), [...r1.target.querySelectorAll('.hint code')].map((e) => e.textContent)]).toEqual(['Device gpu:3 is not available.', ['auto', 'cpu']]);
    r1.done();

    const r2 = show({ error: new ApiError(507, 'gpu_out_of_memory', 'the GPU ran out of memory (wgpu backend: Out of Memory)', 'lower `batch`'), title: 'Prediction failed', hint: 'Run in browser.', actions: () => fromHTML('<button class="extra">Run</button>') });
    expect([r2.text('.msg'), r2.text('.hint'), r2.lines(), r2.text('.acts .extra')]).toEqual(['The GPU ran out of memory.', 'Run in browser.', ['wgpu backend: Out of Memory', 'Server hint: Lower batch.', 'gpu_out_of_memory · HTTP 507'], 'Run']);
    r2.done();

    for (const [code, title, list, path] of [
      ['run_not_found', 'Run not found', 'All runs', '#/runs'],
      ['model_not_found', 'Model not found', 'All models', '#/models'],
      ['dataset_not_found', 'Dataset not found', 'All datasets', '#/datasets'],
      ['bench_not_found', 'Benchmark not found', 'All benchmarks', '#/benchmarks'],
      ['label_job_not_found', 'Labeling job not found', 'All labeling jobs', '#/datasets/label'],
    ]) {
      const r = show({ error: new ApiError(404, code!, 'missing', 'list_things (MCP) lists them'), title: 'Could not load', retry: () => {} });
      const btn = r.target.querySelector('.acts a, .acts button')!;
      expect([r.text('.title'), r.target.querySelector('.hint'), btn.textContent?.trim(), btn.getAttribute('href')]).toEqual([title, null, list, path]);
      r.done();
    }

    const page = hostEl('div'); page.className = 'page'; page.innerHTML = '<header><a href="#/models">All models</a></header>';
    mountUi(() => <ErrorState error={new ApiError(404, 'model_not_found', 'missing')} />, page);
    expect(page.querySelector('.err .acts')).toBeNull();

    for (const [req, title] of [['GET /api/runs', 'Could not load runs'], ['GET /api/runs/run_1/metrics', "Could not load the run's metrics"], ['GET /api//system', 'Could not load the system information'], ['POST /api/runs', 'The server ran into a problem']]) {
      const r = show({ error: new ApiError(500, 'internal', 'boom', null, req) });
      expect(r.text('.title')).toBe(title); r.done();
    }
    const cr = show({ error: new ApiError(0, 'connect_refused', 'Needs token'), title: 'Could not load', retry: () => {} });
    expect([cr.target.querySelector('details.code'), [...cr.target.querySelectorAll('.acts button, .acts a')].map((el) => el.textContent?.trim())]).toEqual([null, ['Connection settings', 'Retry']]);
  });
});

describe('rowNav', () => {
  const table = (n: number) => {
    const t = hostEl('table');
    t.innerHTML = `<tbody>${Array.from({ length: n }, (_, i) => `<tr data-row data-id="r${i}"><td><a href="#/r${i}">r${i}</a></td></tr>`).join('')}</tbody>`;
    return { t, rows: [...t.querySelectorAll<HTMLTableRowElement>('tr')] };
  };
  const attachNav = (t: HTMLElement, opts?: RowNavOptions) => { const nav = rowNav(t, opts); onTeardown(() => nav.destroy()); return nav; };

  it('steps rows, handles J/K/arrows/Enter/X/dialogs, persists across routes, and skips hidden rows without scanning everything', async () => {
    const rs = [1, 2, 3].map(() => document.createElement('tr'));
    expect([stepRow(rs, rs[0]!, 1), stepRow(rs, null, 1), stepRow(rs, rs[1]!, 'last'), stepRow([], null, 1)]).toEqual([rs[1], rs[0], rs[2], undefined]);
    settleTabStop(rs, rs[1]); expect(rs.map((r) => r.tabIndex)).toEqual([-1, 0, -1]);

    location.hash = '#/runs';
    const t1 = table(4), open = vi.fn(), toggle = vi.fn(), nav1 = attachNav(t1.t, { toggle });
    t1.rows[0]!.focus(); fireKey(t1.rows[0]!, 'j'); fireKey(t1.rows[1]!, 'ArrowDown');
    expect(document.activeElement).toBe(t1.rows[2]);
    t1.rows[2]!.addEventListener('click', open); fireKey(t1.rows[2]!, 'Enter'); fireKey(t1.rows[2]!, 'x');
    expect([open.mock.calls.length, toggle.mock.calls[0]?.[0]]).toEqual([1, t1.rows[2]]);
    const input = hostEl('input'); input.focus(); fireKey(input, 'j'); expect(document.activeElement).toBe(input);
    const dlg = hostEl('dialog'); dlg.setAttribute('open', ''); input.blur();
    expect(fireKey(document.body, 'j').defaultPrevented).toBe(false);
    dlg.remove(); nav1.destroy(); t1.t.remove();

    const again = hostEl('table'); attachNav(again);
    again.innerHTML = `<tbody>${[0, 1, 2, 3].map((i) => `<tr data-row data-id="r${i}"></tr>`).join('')}</tbody>`;
    await new Promise((r) => setTimeout(r));
    expect([...again.querySelectorAll<HTMLElement>('tr')].map((r) => r.tabIndex)).toEqual([-1, -1, 0, -1]);
    teardownUi(); forgetRows();

    const t2 = table(4), rootVis = vi.fn().mockReturnValue(false), rowVis = t2.rows.map(() => vi.fn().mockReturnValue(true));
    Object.defineProperty(t2.t, 'checkVisibility', { value: rootVis, configurable: true });
    t2.rows.forEach((r, i) => Object.defineProperty(r, 'checkVisibility', { value: rowVis[i], configurable: true }));
    expect([navRows(t2.t), rowVis[0]!.mock.calls.length]).toEqual([[], 0]);
    rootVis.mockReturnValue(true); rowVis[1]!.mockReturnValue(false); t2.rows[3]!.hidden = true;
    expect(navRows(t2.t)).toEqual([t2.rows[0], t2.rows[2]]);
    attachNav(t2.t); t2.rows[0]!.focus(); rowVis.forEach((s) => s.mockClear());
    fireKey(t2.rows[0]!, 'ArrowDown');
    expect([document.activeElement === t2.rows[2], rowVis[1]!.mock.calls.length, rowVis[2]!.mock.calls.length]).toEqual([true, 1, 1]);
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

  it('handles directional overscan, clamping, rAF scroll/resize coalescing, toolbar caching, and stable tabIdx', async () => {
    const g = setupGridEnv(), tb = hostEl('div'); tb.className = 'toolbar';
    const qsSpy = vi.spyOn(document, 'querySelector'), cafSpy = vi.spyOn(window, 'cancelAnimationFrame');
    const total = signal(400), aspect = signal(4 / 3), ranges: [number, number, number, number][] = [];
    const v = mountUi(() => <TileGrid total={total.get()} density="m" aspect={aspect.get()} label={(i) => `tile ${i}`} onopen={() => {}} onrange={(lo, hi, vLo, vHi) => ranges.push([lo, hi, vLo, vHi])} toolbar=".toolbar" directional tile={(i) => <span>{i()}</span>} />);
    qsSpy.mockClear();
    await g.scrollToTop(-20 * 154);
    expect([ranges.at(-1)![2] - ranges.at(-1)![0], ranges.at(-1)![1] - ranges.at(-1)![3], qsSpy.mock.calls.length, cafSpy.mock.calls.length]).toEqual([4, 12, 0, 0]);
    await g.scrollToTop(-10 * 154 - 40);
    expect([ranges.at(-1)![2] - ranges.at(-1)![0], ranges.at(-1)![1] - ranges.at(-1)![3]]).toEqual([12, 4]);
    const tabBefore = v.target.querySelector<HTMLElement>('.cell[tabindex="0"]')?.dataset.i;
    await g.scrollToTop(-10 * 154 - 36);
    expect(v.target.querySelector<HTMLElement>('.cell[tabindex="0"]')?.dataset.i).toBe(tabBefore);
    tb.remove(); hostEl('div').className = 'toolbar';
    window.dispatchEvent(new Event('resize')); await vi.advanceTimersByTimeAsync(20); flush();
    expect(qsSpy).toHaveBeenCalledWith('.toolbar');
    total.set(9); aspect.set(0); flush();
    expect(Number.isFinite(parseFloat((v.target.querySelector('.grid') as HTMLElement).style.height))).toBe(true);
    teardownUi();

    const g2 = setupGridEnv(), ro = stubResizeObserver(), raf = vi.spyOn(window, 'requestAnimationFrame');
    const v2 = g2.mountGrid({ total: 16 }), grid = v2.target.querySelector('.grid') as HTMLElement;
    raf.mockClear(); g2.setWidth(360); ro.trigger(); ro.trigger(); flush();
    expect(raf).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(20); flush();
    expect(grid.getAttribute('aria-colcount')).toBe('2');
    v2.unmount(); expect(ro.disconnect).toHaveBeenCalledTimes(1);
  });
});

describe('Note, PathText, SortHeader, Stat, and StatusBadge', () => {
  it('renders Note, PathText middle-elision, SortHeader, Stat figureParts/CSS, and StatusBadge cloud/pulse CSS', async () => {
    const sp = hostEl('span'); sp.append('0.000833');
    mountUi(() => <Note text="(requested 0.01)" fact />, sp);
    expect(sp.textContent).toBe('0.000833 (requested 0.01)');

    expect([splitPath('D:/a/b/c/d'), splitPath('D:/data/coco'), splitPath('C:\\Users\\me\\data\\bccd'), splitPath('/')]).toEqual([
      { head: 'D:/a/b', tail: '/c/d' }, { head: '', tail: 'D:/data/coco' }, { head: 'C:\\Users\\me', tail: '\\data\\bccd' }, { head: '', tail: '/' },
    ]);
    vi.useFakeTimers();
    const ro = stubResizeObserver(), pt = mountUi(() => PathText({ path: 'D:/a/b/c/d' }));
    const root = pt.target.querySelector('.ui-path') as HTMLElement, head = root.querySelector('.head') as HTMLElement;
    let sw = 100; Object.defineProperty(head, 'scrollWidth', { get: () => sw }); Object.defineProperty(head, 'clientWidth', { get: () => 100 });
    sw = 240; ro.trigger(); await vi.advanceTimersByTimeAsync(20);
    expect(root.classList.contains('cut')).toBe(true);
    pt.unmount(); expect(ro.disconnect).toHaveBeenCalledTimes(1);
    teardownUi();

    const onsort = vi.fn();
    const th = mountUi(() => <SortHeader label="mAP" dir="desc" onsort={onsort} align="right" />, hostEl('tr')).target.querySelector('th')!;
    th.querySelector('button')!.click(); flush();
    expect([th.getAttribute('aria-sort'), onsort.mock.calls.length]).toEqual(['descending', 1]);

    expect([figureParts('12m 02s'), figureParts('0.849 / 0.762'), figureParts('0.494')]).toEqual([
      [{ t: '12', k: 'n' }, { t: 'm', k: 'u' }, { t: ' 02', k: 'n' }, { t: 's', k: 'u' }],
      [{ t: '0.849', k: 'n' }, { t: ' / ', k: 'slash' }, { t: '0.762', k: 'n' }],
      [{ t: '0.494', k: 'n' }],
    ]);
    const st = mountUi(() => (<><Stat label="T" value="314" unit="img/s" /><Stat label="PR" value="0.849 / 0.762" size="lg" /></>));
    expect([...st.target.querySelectorAll('.value')].map((e) => e.textContent)).toEqual(['314img/s', '0.849 / 0.762']);
    const statSrc = readFileSync(resolve(process.cwd(), 'src/lib/ui/Stat.tsx'), 'utf8');
    expect(statSrc).not.toMatch(/\.(lg|sm) \.unit/);

    const run = (status: RunStatus, phase?: string) => ({ status, cloud: phase === undefined ? undefined : ({ phase } as RunCloud) });
    const badge = (props: StatusBadgeProps) => mountUi(() => <StatusBadge {...props} />).target.querySelector<HTMLElement>('.badge')!;
    expect([statusWord(run('queued', 'provisioning')), statusWord(run('queued', 'syncing')), statusWord(run('queued')), statusWord(run('running', 'training'))]).toEqual(['Provisioning', 'Uploading data', 'Queued', 'Running']);
    const held = badge({ run: run('running'), lastKnown: 'Last known' });
    expect([badge({ run: run('queued', 'syncing') }).textContent?.trim(), held.classList.contains('held')]).toEqual(['Uploading data', true]);
    const sbCss = readFileSync(resolve(import.meta.dirname, 'StatusBadge.tsx'), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
    expect([sbCss.includes('live-pulse'), sbCss.includes('.running:not(.held) .dot::after'), /@media \(prefers-reduced-motion: reduce\)[\s\S]*content: none/.test(sbCss)]).toEqual([false, true, true]);
  });
});
