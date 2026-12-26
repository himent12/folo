// @vitest-environment happy-dom
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { flush, signal, tick } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import type { RunCloud, RunStatus } from '$lib/api/types';
import { revokePendingBlobUrls } from '$lib/tableExport';
import { createTestScope, fireKey, firePointer, fromHTML, makeRect } from '../../../framework/testing';
import { backdropClose, OPEN_GRACE_MS } from './backdrop';
import { balancedColumns, fitColumns } from './balancedGrid';
import Dialog from './Dialog';
import DialogStatusRegion from './DialogStatus';
import ErrorState, { type ErrorStateProps } from './ErrorState';
import { DialogStatus } from './feedback';
import Field from './Field.tsx';
import { undescribedFields } from './fieldA11y';
import { rememberFocus } from './focus';
import Gate from './Gate';
import InfoButton, { type InfoButtonProps } from './InfoButton';
import Input from './Input';
import { describedBy } from './internal';
import Menu, { type MenuProps } from './Menu';
import { motion, reducedMotion } from './motion';
import Note from './Note';
import { isOffline, OFFLINE_REASON } from './offline';
import Panel from './Panel';
import PathText, { splitPath } from './PathText';
import { forgetRows, navRows, rowNav, settleTabStop, stepRow, type RowNavOptions } from './rowNav';
import Segmented, { type SegmentedOption } from './Segmented';
import Select from './Select';
import { SHEET_CLOSE_PX, sheetDrag } from './sheetDrag';
import Slider from './Slider';
import SortHeader from './SortHeader';
import Stat, { figureParts } from './Stat';
import StatusBadge, { statusWord, type StatusBadgeProps } from './StatusBadge';
import Switch from './Switch';
import Tabs from './Tabs';
import TileGrid, { type Density, type TileGridProps } from './TileGrid';
import { toast } from './toast';

const env = createTestScope({
  autoAfterEach: true, autoFlush: true, restoreMocks: true,
  afterMocks: () => { for (const t of [...toast.items]) toast.dismiss(t.id); toast.hold(false); revokePendingBlobUrls(); forgetRows(); },
});
const { defer: onTeardown, hostEl, mount: mountUi, reset: teardownUi, setViewportWidth, stubDialog, stubMatchMedia, stubProp: stubDescriptor, stubResizeObserver } = env;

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
    const height = vi.spyOn(window, 'innerHeight', 'get').mockReturnValue(600);
    return {
      setHeight: (h: number) => height.mockReturnValue(h),
      setWidth: (w: number) => (gridWidth = w),
      scrollToTop: async (top: number, ms = 20) => { gridTop = top; window.dispatchEvent(new Event('scroll')); await vi.advanceTimersByTimeAsync(ms); flush(); },
      mountGrid: (over: Partial<TileGridProps> = {}) => mountUi(() => <TileGrid total={400} density="m" aspect={4 / 3} label={(i) => `tile ${i}`} onopen={() => {}} toolbar=".toolbar" tile={(i) => <span>{i()}</span>} {...over} />),
    };
  };

  it('keeps keyboard focus on the same image when a resize reuses or removes its cell', async () => {
    const g = setupGridEnv(), onopen = vi.fn(), { target } = g.mountGrid({ onopen });
    const cell = (i: number) => target.querySelector<HTMLElement>(`[data-i="${i}"]`)!;
    const resize = async (width: number) => {
      g.setWidth(width);
      window.dispatchEvent(new Event('resize'));
      await vi.advanceTimersByTimeAsync(20);
      flush();
    };

    cell(4).focus();
    await resize(360); // Four columns to two. The old cell now shows image 2.
    expect(document.activeElement).toBe(cell(4));
    expect(cell(4).tabIndex).toBe(0);
    fireKey(cell(4), 'Enter');
    expect(onopen).toHaveBeenCalledWith(4);

    await resize(800);
    cell(3).focus();
    await resize(360); // The fourth column disappears.
    expect(document.activeElement).toBe(cell(3));
    fireKey(cell(3), 'ArrowDown');
    await tick();
    expect(document.activeElement).toBe(cell(5));

    const outside = hostEl('button');
    outside.focus();
    await resize(800);
    expect(document.activeElement).toBe(outside);
  });

  it('reveals a focused row on height-only resize but lets the user scroll away or change focus', async () => {
    const g = setupGridEnv(), onopen = vi.fn();
    g.setHeight(1200);
    const { target } = g.mountGrid({ onopen }), grid = target.querySelector<HTMLElement>('.grid')!;
    let y = 0;
    vi.spyOn(grid, 'getBoundingClientRect').mockImplementation(() => makeRect({ top: -y }));
    vi.spyOn(window, 'scrollY', 'get').mockImplementation(() => y);
    const scroll = vi.spyOn(window, 'scrollTo').mockImplementation((pos: number | ScrollToOptions) => {
      if (typeof pos !== 'number') y = pos.top ?? y;
    });
    const cell = () => grid.querySelector<HTMLElement>('[data-i="20"]');
    cell()!.focus();
    g.setHeight(375);
    window.dispatchEvent(new Event('resize'));
    await vi.advanceTimersByTimeAsync(20);
    expect(grid.getAttribute('aria-colcount')).toBe('4');
    expect(y).toBeGreaterThan(0);
    expect(document.activeElement).toBe(cell());
    fireKey(cell()!, 'Enter');
    expect(onopen).toHaveBeenCalledWith(20);

    scroll.mockClear();
    y = 3000;
    window.dispatchEvent(new Event('scroll'));
    await vi.advanceTimersByTimeAsync(20);
    expect(cell()).toBeNull();
    expect(scroll).not.toHaveBeenCalled();

    grid.querySelector<HTMLElement>('[tabindex="0"]')!.focus();
    g.setHeight(600);
    window.dispatchEvent(new Event('resize'));
    const outside = hostEl('button');
    outside.focus();
    await vi.advanceTimersByTimeAsync(20);
    expect(document.activeElement).toBe(outside);
    expect(scroll).not.toHaveBeenCalled();
  });

  it.each([
    ['above', 4, 0, -340],
    ['in the gap above', 4, 0, -304],
    ['below', 24, -600, -280],
  ] as const)('does not scroll back to a focused tile in overscan %s the viewport on resize', async (_side, i, from, to) => {
    const g = setupGridEnv(), { target } = g.mountGrid({ directional: true });
    const scroll = vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
    await g.scrollToTop(from);
    const cell = target.querySelector<HTMLElement>(`[data-i="${i}"]`)!;
    cell.focus();
    await g.scrollToTop(to);
    expect(document.activeElement).toBe(cell);
    g.setWidth(780);
    window.dispatchEvent(new Event('resize'));
    await vi.advanceTimersByTimeAsync(20);
    expect(scroll).not.toHaveBeenCalled();
  });

  it('keeps focus and Enter on the same image when an overscan cell is reused', async () => {
    const g = setupGridEnv(), onopen = vi.fn(), { target } = g.mountGrid({ directional: true, onopen });
    const scroll = vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
    const cell = (i: number) => target.querySelector<HTMLElement>(`[data-i="${i}"]`)!;
    const original = cell(4);
    original.focus();
    await g.scrollToTop(-304);
    expect(document.activeElement).toBe(original);
    g.setWidth(500);
    window.dispatchEvent(new Event('resize'));
    await vi.advanceTimersByTimeAsync(20);
    expect(original).toBe(cell(2));
    expect(document.activeElement).toBe(cell(4));
    expect(cell(4).tabIndex).toBe(0);
    expect(scroll).not.toHaveBeenCalled();
    fireKey(document.activeElement!, 'Enter');
    expect(onopen).toHaveBeenCalledWith(4);
  });

  it('drops focus from a recycled cell when the original image is no longer mounted', async () => {
    const g = setupGridEnv(), onopen = vi.fn(), { target } = g.mountGrid({ directional: true, onopen });
    const scroll = vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
    await g.scrollToTop(-300);
    const original = target.querySelector<HTMLElement>('[data-i="16"]')!;
    original.focus();
    await g.scrollToTop(0);
    expect(document.activeElement).toBe(original);
    g.setWidth(500);
    window.dispatchEvent(new Event('resize'));
    await vi.advanceTimersByTimeAsync(20);
    expect(original.dataset.i).toBe('8');
    expect(target.querySelector('[data-i="16"]')).toBeNull();
    expect(document.activeElement).toBe(document.body);
    fireKey(document.activeElement!, 'Enter');
    expect(onopen).not.toHaveBeenCalled();
    expect(scroll).not.toHaveBeenCalled();
  });

  it('respects a scroll past the focused row in the same frame as a height change', async () => {
    const g = setupGridEnv(), { target } = g.mountGrid({ directional: true });
    const scroll = vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
    const cell = target.querySelector<HTMLElement>('[data-i="4"]')!;
    cell.focus();
    g.setHeight(560);
    window.dispatchEvent(new Event('resize'));
    await g.scrollToTop(-304);
    expect(document.activeElement).toBe(cell);
    expect(scroll).not.toHaveBeenCalled();
  });

  it('keeps focus across a coalesced width-resize clamping scroll and moveTo async scroll', async () => {
    const g = setupGridEnv(), onopen = vi.fn();
    g.setWidth(360);
    const { target } = g.mountGrid({ onopen }), grid = target.querySelector<HTMLElement>('.grid')!;
    let y = 0, deferScroll = false, pendingY: number | null = null;
    vi.spyOn(grid, 'getBoundingClientRect').mockImplementation(() => makeRect({ top: -y }));
    vi.spyOn(window, 'scrollY', 'get').mockImplementation(() => y);
    vi.spyOn(window, 'scrollTo').mockImplementation((pos: number | ScrollToOptions) => {
      if (typeof pos === 'number' || pos.top === undefined) return;
      if (deferScroll) pendingY = Math.max(0, pos.top);
      else y = Math.max(0, pos.top);
    });
    const cell = (i: number) => grid.querySelector<HTMLElement>(`[data-i="${i}"]`);

    cell(0)!.focus();
    fireKey(cell(0)!, 'End');
    await tick();
    expect(document.activeElement).toBe(cell(399));

    // Dragging wider shrinks .grid height and emits a clamping scroll in the same frame as resize.
    g.setWidth(800);
    window.dispatchEvent(new Event('resize'));
    y = 12000;
    window.dispatchEvent(new Event('scroll'));
    await vi.advanceTimersByTimeAsync(20);
    expect(document.activeElement).toBe(cell(399));
    expect(cell(399)!.tabIndex).toBe(0);
    fireKey(cell(399)!, 'Enter');
    expect(onopen).toHaveBeenCalledWith(399);

    // An async scroll event from moveTo coalesced with a height-only resize still reveals the tile.
    g.setHeight(1200);
    y = 0;
    window.dispatchEvent(new Event('resize'));
    window.dispatchEvent(new Event('scroll'));
    await vi.advanceTimersByTimeAsync(20);
    cell(8)!.focus();
    deferScroll = true;
    g.setHeight(375);
    window.dispatchEvent(new Event('resize'));
    await vi.advanceTimersByTimeAsync(20);
    expect(pendingY).toBeGreaterThan(0);

    const movedY = pendingY!;
    deferScroll = false;
    y = movedY;
    g.setHeight(220);
    window.dispatchEvent(new Event('resize'));
    window.dispatchEvent(new Event('scroll'));
    await vi.advanceTimersByTimeAsync(20);
    expect(y).toBeGreaterThan(movedY);
    expect(document.activeElement).toBe(cell(8));
  });

  it('clears scrolledDuringResize before later aspect or density changes', async () => {
    const g = setupGridEnv(), aspect = signal(4 / 3), density = signal<Density>('m');
    const { target } = mountUi(() => <TileGrid total={400} density={density.get()} aspect={aspect.get()} label={(i) => `tile ${i}`} onopen={() => {}} toolbar=".toolbar" directional tile={(i) => <span>{i()}</span>} />);
    const grid = target.querySelector<HTMLElement>('.grid')!;
    let y = 0;
    vi.spyOn(grid, 'getBoundingClientRect').mockImplementation(() => makeRect({ top: -y }));
    vi.spyOn(window, 'scrollY', 'get').mockImplementation(() => y);
    const scroll = vi.spyOn(window, 'scrollTo').mockImplementation((pos: number | ScrollToOptions) => {
      if (typeof pos !== 'number' && pos.top !== undefined) y = Math.max(0, pos.top);
    });
    const cell = (i: number) => grid.querySelector<HTMLElement>(`[data-i="${i}"]`);

    cell(4)!.focus();
    g.setHeight(560);
    window.dispatchEvent(new Event('resize'));
    y = 304;
    window.dispatchEvent(new Event('scroll'));
    await vi.advanceTimersByTimeAsync(20);
    flush();
    expect(scroll).not.toHaveBeenCalled();

    // Aspect changes without an intervening measure() must still reveal the focused tile.
    cell(20)!.focus();
    aspect.set(0.5);
    flush();
    await tick();
    expect(scroll).toHaveBeenCalled();
    expect(y).toBeGreaterThan(304);
    expect(document.activeElement).toBe(cell(20));

    // Even when focus is outside the grid during height-resize+scroll, the flag must clear before a density change.
    const outside = hostEl('button');
    outside.focus();
    aspect.set(4 / 3);
    flush();
    g.setHeight(520);
    window.dispatchEvent(new Event('resize'));
    y = 0;
    window.dispatchEvent(new Event('scroll'));
    await vi.advanceTimersByTimeAsync(20);
    flush();

    scroll.mockClear();
    cell(11)!.focus();
    density.set('l');
    flush();
    await tick();
    expect(scroll).toHaveBeenCalled();
    expect(y).toBeGreaterThan(0);
    expect(document.activeElement).toBe(cell(11));
  });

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

describe('Field, Gate, Segmented, Tabs, focus, motion, and balancedGrid', () => {
  function FieldsFixture(props: { error?: string | null }) {
    const error = () => props.error ?? null, seg = signal('a'), sel = signal('a'), on = signal(false), level = signal(0.5);
    const options = [{ value: 'a', label: 'A' }, { value: 'b', label: 'B' }];
    return (
      <>
        <Field label="Name" for="f-input" hint="Letters." error={error()}><Input id="f-input" aria-describedby="extra" /></Field>
        <Field label="Size" for="f-seg" hint="Per batch." error={error()}><Segmented id="f-seg" label="Size" bind:value={seg} options={options} /></Field>
        <Field label="Model" for="f-select" hint="Trained." error={error()}><Select id="f-select" bind:value={sel} options={options} /></Field>
        <Field label="Fast" for="f-switch" hint="Tensor." error={error()}><Switch id="f-switch" label="Fast" hint="GPU." bind:checked={on} /></Field>
        <Field label="Level" hint="How much." error={error()}><Slider label="Level" bind:value={level} /></Field>
      </>
    );
  }

  it('wires Field hints/errors/a11y, Gate reasons, describedBy, and isOffline', () => {
    const ok = mountUi(() => <FieldsFixture />);
    expect([undescribedFields(ok.target), ok.target.querySelector('#f-input')!.getAttribute('aria-describedby'), ok.target.querySelector('#f-switch')!.getAttribute('aria-describedby')]).toEqual([[], 'extra f-input-hint', 'f-switch-desc f-switch-hint']);
    teardownUi();

    const bad = mountUi(() => <FieldsFixture error="Pick one." />);
    expect([undescribedFields(bad.target), bad.target.querySelector('#f-input')!.getAttribute('aria-describedby'), bad.target.querySelector('#f-input-error')!.getAttribute('role')]).toEqual([[], 'extra f-input-error', 'alert']);
    for (const sel of ['#f-input', '#f-seg', '#f-select']) expect(bad.target.querySelector(sel)!.getAttribute('aria-invalid')).toBe('true');
    teardownUi();

    const raw = mountUi(() => <Field label="Seed" for="seed" hint="Whole number.">{() => fromHTML('<input id="seed" />')}</Field>);
    expect([undescribedFields(raw.target), describedBy('a b', undefined, 'b', '', 'c'), describedBy(undefined, null)]).toEqual([['Seed: its input is not described by #seed-hint'], 'a b c', undefined]);
    const g = mountUi(() => <Gate reason={OFFLINE_REASON}>{(why: () => string | undefined) => fromHTML(`<button disabled aria-describedby="${why() ?? ''}">Add</button>`)}</Gate>);
    expect(document.getElementById(g.target.querySelector('button')!.getAttribute('aria-describedby')!)?.textContent).toBe('Server offline');
    expect([isOffline(new ApiError(0, 'network', 'down')), isOffline(new ApiError(500, 'internal', 'boom')), isOffline(undefined)]).toEqual([true, false, false]);
  });

  it('handles Segmented disabled tips/roving focus, Tabs, rememberFocus, motion, and balancedGrid', () => {
    const opts = signal<SegmentedOption<'server' | 'webgpu' | 'cpu'>[]>([
      { value: 'server', label: 'Server' }, { value: 'webgpu', label: 'WebGPU', disabled: true, tip: 'No WebGPU' }, { value: 'cpu', label: 'CPU' },
    ]);
    const val = signal<'server' | 'webgpu' | 'cpu'>('server'), onchange = vi.fn();
    const view = mountUi(() => <Segmented label="Run on" bind:value={val} onchange={onchange} options={opts.get()} />);
    const radios = () => [...view.target.querySelectorAll<HTMLButtonElement>('button[role="radio"]')];
    expect([radios()[1]!.disabled, document.getElementById(radios()[1]!.getAttribute('aria-describedby')!)?.textContent]).toEqual([true, 'No WebGPU']);
    opts.set([{ value: 'server', label: 'Server' }, { value: 'webgpu', label: 'WebGPU' }, { value: 'cpu', label: 'CPU' }]); flush();
    expect([view.target.querySelector('.tip'), radios()[1]!.disabled]).toEqual([null, false]);
    radios()[1]!.click(); flush(); expect([val.get(), onchange.mock.calls[0]?.[0]]).toEqual(['webgpu', 'webgpu']);
    opts.set([{ value: 'server', label: 'Server' }, { value: 'webgpu', label: 'WebGPU', disabled: true, tip: 'Busy' }, { value: 'cpu', label: 'CPU' }]); flush();
    expect(document.getElementById(radios()[1]!.getAttribute('aria-describedby')!)?.textContent).toBe('Busy');
    teardownUi();

    const v1 = signal('missing'), s1 = mountUi(() => <Segmented label="G" bind:value={v1} options={[{ value: 'all', label: 'All' }, { value: 'a', label: 'A' }, { value: 'b', label: 'B' }]} />);
    fireKey(s1.target.querySelector('[role="radiogroup"]')!, 'ArrowLeft'); flush();
    expect(v1.get()).toBe('b');
    const v2 = signal('a'), s2 = mountUi(() => <Segmented label="G" disabled bind:value={v2} options={[{ value: 'a', label: 'A' }, { value: 'b', label: 'B' }]} />);
    fireKey(s2.target.querySelector('[role="radiogroup"]')!, 'ArrowRight'); flush();
    expect(v2.get()).toBe('a');
    teardownUi();

    const tv = signal('missing'), t1 = mountUi(() => <Tabs label="Views" bind:value={tv} tabs={[{ value: 'a', label: 'A' }, { value: 'b', label: 'B' }, { value: 'c', label: 'C' }]} />);
    const tabs = [...t1.target.querySelectorAll<HTMLButtonElement>('[role="tab"]')];
    tabs[0]!.focus(); fireKey(tabs[0]!, 'ArrowRight'); flush();
    expect([tv.get(), document.activeElement === tabs[1]]).toEqual(['b', true]);
    const ev = signal(''), t2 = mountUi(() => <Tabs label="Empty" bind:value={ev} tabs={[]} />);
    expect(fireKey(t2.target.querySelector('[role="tablist"]')!, 'ArrowRight').defaultPrevented).toBe(false);

    const opener = hostEl('button'), inside = hostEl('button'), fallback = hostEl('button'), elsewhere = hostEl('button');
    opener.focus(); const r1 = rememberFocus(); inside.focus(); inside.remove(); r1();
    expect(document.activeElement).toBe(opener);
    opener.focus(); const rKeep = rememberFocus(); elsewhere.focus(); rKeep();
    expect(document.activeElement).toBe(elsewhere);
    const innDis = hostEl('button');
    opener.focus(); const rDis = rememberFocus(() => fallback); innDis.focus(); opener.disabled = true; innDis.remove(); rDis();
    expect(document.activeElement).toBe(fallback);
    const op2 = hostEl('button'), inn2 = hostEl('button');
    op2.focus(); const r2 = rememberFocus(() => fallback); inn2.focus(); op2.remove(); inn2.remove(); r2();
    expect(document.activeElement).toBe(fallback);

    const mm = (reduce: boolean) => vi.fn((q: string) => ({ matches: reduce && q.includes('reduce'), media: q }) as unknown as MediaQueryList);
    vi.stubGlobal('matchMedia', mm(false)); expect([reducedMotion(), motion(160)]).toEqual([false, 160]);
    vi.stubGlobal('matchMedia', mm(true)); expect([reducedMotion(), motion(160)]).toEqual([true, 0]);
    for (let n = 1; n <= 10; n++) for (let max = 1; max <= 5; max++) { const c = balancedColumns(n, max); expect(c <= max && (c === 1 || n % c !== 1)).toBe(true); }
    expect([fitColumns(1144, 280, 16), fitColumns(1200, 280, 16), fitColumns(200, 280, 16)]).toEqual([3, 4, 1]);
  });
});

describe('Overlays: Dialog, DialogStatus, backdropClose, sheetDrag, Menu & InfoButton', () => {
  const settle = async () => { flush(); await tick(); };
  const setupDialog = (oncloseImpl?: () => void) => {
    stubDialog(); if (!window.matchMedia) stubMatchMedia(() => false);
    const opener = hostEl('button'); opener.textContent = 'Open'; opener.focus();
    const open = signal(true), onclose = vi.fn(oncloseImpl);
    const { target, unmount } = mountUi(() => <Dialog open={open.get()} title="Confirm" onclose={onclose} />);
    return { opener, open, onclose, dialog: target.querySelector<HTMLDialogElement>('dialog')!, unmount };
  };

  it('handles Dialog focus/cancel, DialogStatus, backdropClose, sheetDrag, Menu, and InfoButton', async () => {
    const a = setupDialog(); a.dialog.open = false; a.dialog.dispatchEvent(new Event('close')); flush();
    expect([a.onclose.mock.calls.length, document.activeElement === a.opener]).toEqual([1, true]); teardownUi();
    const b = setupDialog(); b.unmount(); expect([b.onclose.mock.calls.length, document.activeElement === b.opener]).toEqual([0, true]); teardownUi();
    const c = setupDialog(() => c.open.set(false)); vi.spyOn(c.dialog, 'close').mockImplementation(() => { c.dialog.open = false; });
    const cancel = new Event('cancel', { cancelable: true }); c.dialog.dispatchEvent(cancel);
    expect([cancel.defaultPrevented, c.dialog.open, c.onclose.mock.calls.length, document.activeElement === c.opener]).toEqual([true, false, 1, true]);
    c.dialog.dispatchEvent(new Event('close')); expect(c.onclose).toHaveBeenCalledTimes(1);
    c.open.set(true); flush(); c.dialog.querySelector<HTMLButtonElement>('button[aria-label="Close"]')!.click();
    expect([c.dialog.open, c.onclose.mock.calls.length, document.activeElement === c.opener]).toEqual([false, 2, true]); teardownUi();

    const status = new DialogStatus(), { target } = mountUi(() => <DialogStatusRegion status={status} />);
    status.success('Done'); flush(); status.error(new Error('again'), 'Could not remove'); flush();
    expect(target.querySelector('[role=alert] [data-notice]')?.textContent).toContain('again');
    status.clear(); flush(); expect(target.querySelector('[data-notice]')).toBeNull();
    status.show('error', 'Failed', 'Run `claude -p hi` in a terminal.'); flush();
    expect([...target.querySelectorAll('.detail code')].map((x) => x.textContent)).toEqual(['claude -p hi']); teardownUi();

    vi.useFakeTimers();
    const dialog = document.createElement('dialog'), inside = dialog.appendChild(document.createElement('button'));
    let closed = 0; const bc = backdropClose(() => dialog, () => closed++);
    const press = (down: Element, up: Element, x = 100, y = 100) => { bc.onpointerdown({ target: down, clientX: x, clientY: y } as unknown as PointerEvent); bc.onclick({ target: up } as unknown as MouseEvent); };
    const pagePress = () => { document.dispatchEvent(new PointerEvent('pointerdown', { clientX: 100, clientY: 100 })); document.dispatchEvent(new PointerEvent('pointerup', { clientX: 100, clientY: 100 })); };
    pagePress(); bc.opened(); vi.advanceTimersByTime(120); press(dialog, dialog, 101, 99);
    pagePress(); bc.opened(); vi.advanceTimersByTime(120);
    const md = new MouseEvent('mousedown', { cancelable: true, detail: 2 });
    bc.onpointerdown({ target: inside, clientX: 102, clientY: 101 } as unknown as PointerEvent); bc.onmousedown(md);
    expect([closed, md.defaultPrevented]).toEqual([0, true]);
    vi.advanceTimersByTime(OPEN_GRACE_MS); press(inside, dialog); press(dialog, dialog); expect(closed).toBe(1); teardownUi();

    const sheet = hostEl('div'), head = hostEl('div', sheet), close = vi.fn(), aDrag = sheetDrag(head, { sheet: () => sheet, close }); onTeardown(() => aDrag.destroy());
    const ptr = (type: string, y: number, t: Element = head) => { const e = new MouseEvent(type, { bubbles: true, clientY: y, button: 0 }); Object.defineProperty(e, 'pointerId', { value: 1 }); t.dispatchEvent(e); };
    ptr('pointerdown', 100); ptr('pointermove', 120); expect(sheet.style.transform).toBe('translateY(20px)');
    ptr('pointerup', 120); expect([close.mock.calls.length, sheet.style.transform]).toEqual([0, '']);
    ptr('pointerdown', 100); ptr('pointermove', 100 + SHEET_CLOSE_PX * 2); ptr('pointercancel', 100 + SHEET_CLOSE_PX * 2);
    expect([close.mock.calls.length, sheet.style.transform]).toEqual([0, '']);
    const btn = hostEl('button', head); ptr('pointerdown', 100, btn); ptr('pointermove', 200); ptr('pointerup', 200); expect(close).not.toHaveBeenCalled();
    ptr('pointerdown', 100); ptr('pointermove', 100 + SHEET_CLOSE_PX + 8); ptr('pointerup', 100 + SHEET_CLOSE_PX + 8); expect(close).toHaveBeenCalledOnce(); teardownUi();

    // Menu
    const setupMenu = (props: MenuProps) => { const { target, unmount } = mountUi(() => <Menu {...props} />); const trigger = target.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"]')!; return { target, trigger, unmount, openMenu: async () => { trigger.click(); await settle(); } }; };
    const run = vi.fn(), items = signal([{ label: 'Delete run', danger: true, onclick: run }, { label: 'Compare', onclick: () => {} }, { label: 'Duplicate', onclick: () => {} }]), disabled = signal(true);
    const v = mountUi(() => <Menu label="More actions" text="Actions" disabled={disabled.get()} items={items.get()} />), trig = v.target.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"]')!;
    fireKey(trig, 'ArrowDown'); flush(); expect(v.target.querySelector('[role="menu"]')).toBeNull();
    disabled.set(false); flush(); trig.focus(); fireKey(trig, 'ArrowDown'); await settle();
    const list = v.target.querySelector('[role="menu"]')!, focused = () => (document.activeElement as HTMLElement | null)?.textContent?.trim();
    expect([[...list.querySelectorAll('[role="menuitem"]')].map((e) => e.textContent?.trim()), list.querySelector('[role="separator"] + [role="menuitem"]')?.textContent?.trim()]).toEqual([['Compare', 'Duplicate', 'Delete run'], 'Delete run']);
    fireKey(list, 'End'); expect(focused()).toBe('Delete run'); fireKey(list, 'Home'); fireKey(list, 'd'); expect(focused()).toBe('Duplicate'); fireKey(list, 'd'); expect(focused()).toBe('Delete run');
    (document.activeElement as HTMLElement).click(); flush(); expect([run.mock.calls.length, v.target.querySelector('[role="menu"]'), document.activeElement === trig]).toEqual([1, null, true]);
    trig.click(); await settle(); items.set([]); await settle(); expect([v.target.querySelector('[role="menu"]'), document.activeElement === trig]).toEqual([null, true]); teardownUi();

    const m = setupMenu({ label: 'More', items: [{ label: 'One', onclick: () => {} }] }), docEsc = vi.fn(), onDoc = (e: KeyboardEvent) => e.key === 'Escape' && docEsc(e);
    document.addEventListener('keydown', onDoc); onTeardown(() => document.removeEventListener('keydown', onDoc)); await m.openMenu();
    const dlg = hostEl('dialog'); dlg.open = true; fireKey(dlg, 'Escape'); flush(); expect(m.target.querySelector('[role="menu"]')).not.toBeNull();
    dlg.remove(); docEsc.mockClear(); fireKey(m.target.querySelector('[role="menu"]')!, 'Escape'); flush();
    expect([docEsc.mock.calls.length, m.target.querySelector('[role="menu"]'), document.activeElement === m.trigger]).toEqual([0, null, true]); teardownUi();

    setViewportWidth(390);
    const phRun = vi.fn(), ph = setupMenu({ label: 'More run actions', items: [{ label: 'Start next', onclick: phRun }, { label: 'Duplicate', onclick: () => {} }] });
    await ph.openMenu(); const phMenu = ph.target.querySelector('dialog [role="menu"]')!;
    expect(phMenu.closest('dialog')?.querySelector('h2')?.textContent).toBe('More run actions');
    phMenu.querySelector<HTMLElement>('[role="menuitem"]')!.click(); await settle(); expect(phRun).toHaveBeenCalledOnce(); teardownUi();

    let isPhone = true; const mm = stubMatchMedia(() => isPhone);
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(() => makeRect({ left: 900, top: window.innerHeight - 40, width: 36, height: 36 }));
    for (const k of ['offsetHeight', 'scrollHeight', 'clientHeight'] as const) vi.spyOn(HTMLElement.prototype, k, 'get').mockImplementation(function (this: HTMLElement) { return this.getAttribute('role') === 'menu' ? 120 : 0; });
    const sw = setupMenu({ label: 'Actions', items: [{ label: 'Open', href: '#/m' }, { label: 'Delete', danger: true, onclick: () => {} }], fixed: true });
    await sw.openMenu(); expect(sw.target.querySelector('dialog [role="menu"]')).not.toBeNull();
    isPhone = false; mm.notify(); await settle();
    const dm = sw.target.querySelector<HTMLElement>('.list.fixed[role="menu"]')!;
    expect([dm.style.top, dm.contains(document.activeElement)]).toEqual([`${window.innerHeight - 40 - 6 - 120}px`, true]); teardownUi();

    // InfoButton
    const setupInfo = (props: Partial<InfoButtonProps>) => { const { target: t } = mountUi(() => <InfoButton label="What the loss terms mean" {...props} />); return { target: t, button: t.querySelector<HTMLButtonElement>('button')! }; };
    const info = setupInfo({ text: 'Loss: how wrong.', how: 'A long method.' }), pop = document.getElementById(info.button.getAttribute('aria-controls')!)!;
    stubDescriptor(window, 'innerHeight', { value: 600 }); let natural = 120;
    info.button.getBoundingClientRect = () => makeRect({ x: 300, y: 400, width: 24, height: 24 });
    pop.getBoundingClientRect = () => makeRect({ x: 0, y: 0, width: 320, height: pop.style.maxHeight ? parseFloat(pop.style.maxHeight) : natural });
    firePointer(info.button, 'pointerdown'); info.button.click(); flush(); expect([info.button.getAttribute('aria-expanded'), pop.classList.contains('open')]).toEqual(['true', true]);
    natural = 500; const fold = pop.querySelector<HTMLDetailsElement>('details.info-how')!; fold.open = true; fold.dispatchEvent(new Event('toggle'));
    expect(parseFloat(pop.style.maxHeight)).toBeLessThan(500);
    const dlg2 = hostEl('dialog'); dlg2.open = true; fireKey(hostEl('button', dlg2), 'Escape'); flush(); expect(info.button.getAttribute('aria-expanded')).toBe('true');
    dlg2.remove(); info.button.focus(); fireKey(document, 'Escape'); flush(); expect([info.button.getAttribute('aria-expanded'), document.activeElement === info.button]).toEqual(['false', true]); teardownUi();

    const region = hostEl('dl'); region.id = 'metric-help'; const d = setupInfo({ label: 'Metrics', controls: 'metric-help' });
    d.button.click(); flush(); firePointer(region, 'pointerdown'); flush(); expect(d.button.getAttribute('aria-expanded')).toBe('true');
    fireKey(document, 'Escape'); flush(); expect(d.button.getAttribute('aria-expanded')).toBe('false'); teardownUi();

    const shown = new WeakSet<Element>(), realMatches = Element.prototype.matches;
    stubDescriptor(HTMLElement.prototype as unknown as Record<string, unknown>, 'showPopover', { value(this: HTMLElement) { shown.add(this); }, writable: true });
    stubDescriptor(HTMLElement.prototype as unknown as Record<string, unknown>, 'hidePopover', { value(this: HTMLElement) { shown.delete(this); }, writable: true });
    stubDescriptor(Element.prototype, 'matches', { value(this: Element, q: string) { return q === ':popover-open' ? shown.has(this) : realMatches.call(this, q); }, writable: true });
    let phone = true; const mm2 = stubMatchMedia((q) => q.includes('max-width: 767px') && phone);
    const bp = mountUi(() => <Panel title="Box size" actions={() => <InfoButton chart label="How box size is measured" text="Size = √(box area ÷ image area)." />}><p class="readout">44,433 boxes</p></Panel>), bpBtn = bp.target.querySelector<HTMLButtonElement>('button.info-btn')!;
    bpBtn.click(); flush(); const bpReg = document.getElementById(bpBtn.getAttribute('aria-controls')!)!;
    expect([bpReg.classList.contains('info-region'), bpReg.hidden]).toEqual([true, false]);
    phone = false; mm2.notify(); const bpPop = bp.target.querySelector<HTMLElement>('.info-pop')!;
    expect([shown.has(bpPop), bpBtn.getAttribute('aria-expanded'), bpReg.hidden]).toEqual([true, 'true', true]);
    phone = true; mm2.notify(); expect([bp.target.querySelector('.info-pop'), bpReg.hidden]).toEqual([null, false]);
  });
});
