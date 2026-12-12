// @vitest-environment happy-dom
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { flush } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { fireFocus, fireKey, firePointer, hostEl, makeRect, mountUi, onTeardown, teardownUi } from './testHelpers.testing';
import Toaster from './Toaster';
import { boundsFor, placeTip, tooltip, type TooltipOptions } from './tooltip';

const flyState = vi.hoisted(() => ({ duration: 0 }));
vi.mock('fw', async (orig) => ({ ...(await orig<typeof import('fw')>()), fly: () => (flyState.duration ? { duration: flyState.duration } : {}) }));
import { errorDetail, humanHint, toast, TOAST_MS } from './toast';

afterEach(() => { flyState.duration = 0; teardownUi(); });

describe('tooltip', () => {
  const attach = (el: HTMLElement, opts: TooltipOptions) => { const t = tooltip(el, opts); onTeardown(() => t.destroy()); return t; };
  const tipEl = () => document.getElementById('folo-tooltip');
  const isShown = () => tipEl()?.hasAttribute('data-show') ?? false;
  const hover = (el: EventTarget, ms = 500) => { firePointer(el, 'pointerenter', { bubbles: false }); if (ms) vi.advanceTimersByTime(ms); };
  const unhover = (el: EventTarget, ms = 0) => { firePointer(el, 'pointerleave', { bubbles: false }); if (ms) vi.advanceTimersByTime(ms); };

  it('handles hover/focus/Escape, hover bridge, modal dialog hosting, live update, scroll cleanup, and placement', () => {
    vi.useFakeTimers();
    const b1 = hostEl('button'); b1.setAttribute('aria-describedby', 'hint');
    attach(b1, 'Stop the run'); hover(b1);
    expect([b1.getAttribute('aria-describedby'), isShown()]).toEqual(['hint folo-tooltip', true]);
    unhover(b1, 50); hover(tipEl()!); expect(isShown()).toBe(true);
    fireKey(document, 'Escape');
    expect([isShown(), b1.getAttribute('aria-describedby'), tipEl()!.hidden]).toEqual([false, 'hint', true]);

    const wrap = hostEl('span'), b2 = hostEl('button', wrap);
    attach(wrap, { text: 'Zoom in', keys: '+' });
    vi.spyOn(b2, 'matches').mockImplementation((sel: string) => sel === ':focus-visible');
    fireFocus(b2, 'focusin'); vi.advanceTimersByTime(10);
    expect([isShown(), b2.getAttribute('aria-describedby')]).toEqual([true, 'folo-tooltip']);
    fireFocus(b2, 'focusout'); expect(isShown()).toBe(false);

    const dlg = hostEl('dialog'); dlg.setAttribute('open', '');
    const zoom = hostEl('button', dlg), tZoom = attach(zoom, 'Zoom');
    hover(zoom); expect(tipEl()!.parentElement).toBe(dlg);
    tZoom.update('Zoom 2x'); expect(tipEl()!.textContent).toBe('Zoom 2x');
    tZoom.update(null); expect(isShown()).toBe(false);
    teardownUi();

    vi.useFakeTimers();
    const scroller = hostEl('div'), sb = hostEl('button', scroller);
    const addSpy = vi.spyOn(window, 'addEventListener'), removeSpy = vi.spyOn(window, 'removeEventListener');
    attach(sb, 'Scroll away'); hover(sb);
    const scrollAdd = addSpy.mock.calls.find(([type]) => type === 'scroll');
    scroller.dispatchEvent(new Event('scroll', { bubbles: false }));
    expect([isShown(), removeSpy.mock.calls.some((c) => c[0] === 'scroll' && c[1] === scrollAdd?.[1] && c[2] === true)]).toEqual([false, true]);
    const baseCss = readFileSync(resolve(import.meta.dirname, '../design/base.css'), 'utf8');
    expect(baseCss.match(/\.folo-tooltip\s*\{([^}]*)\}/)?.[1] ?? '').toMatch(/\bdisplay:\s*none\b/);
    expect(baseCss.match(/\.folo-tooltip\[data-show\]\s*\{([^}]*)\}/)?.[1] ?? '').toMatch(/\bdisplay:\s*flex\b/);

    const view = { left: 4, top: 4, right: 1020, bottom: 764 }, size = { width: 240, height: 40 };
    expect(placeTip({ left: 400, top: 300, right: 480, bottom: 320 }, size, 'top', view)).toEqual({ x: 320, y: 252, side: 'top', arrow: 120 });
    expect(placeTip({ left: 400, top: 10, right: 480, bottom: 30 }, size, 'top', view)).toMatchObject({ side: 'bottom', y: 38 });
    expect(placeTip({ left: 1014, top: 300, right: 1020, bottom: 316 }, size, 'top', view).arrow).toBe(size.width - 8);
    expect(placeTip({ left: 100, top: 400, right: 290, bottom: 428 }, size, 'right', { left: 4, top: 4, right: 386, bottom: 840 }).side).toBe('top');
    const bar = hostEl('header'); bar.setAttribute('data-tip-chrome', ''); bar.getBoundingClientRect = () => makeRect({ left: 0, top: 0, width: 1024, height: 48 });
    const btn = hostEl('button'); btn.getBoundingClientRect = () => makeRect({ left: 960, top: 72, width: 40, height: 28 });
    const b = boundsFor(btn, 240);
    expect([b.top, placeTip(btn.getBoundingClientRect(), size, 'top', b).side]).toEqual([56, 'bottom']);
  });
});

describe('toast & Toaster', () => {
  const setup = () => { const field = hostEl('input'), { unmount } = mountUi(() => <Toaster />); field.focus(); return { field, unmount }; };
  const focusClose = (sel = '.toast .close', from: EventTarget | null = null) => {
    const close = document.querySelector<HTMLButtonElement>(sel)!; close.focus(); fireFocus(close, 'focusin', from); return close;
  };
  const stubOutro = (row: HTMLElement) => {
    const anims: { onfinish: (() => void) | null; cancel(): void; finished: Promise<void>; currentTime: number }[] = [];
    row.animate = (() => { const a = { onfinish: null as (() => void) | null, cancel() {}, finished: Promise.resolve(), currentTime: 0 }; anims.push(a); return a; }) as unknown as typeof row.animate;
    return anims;
  };

  it('strips agent hints, preserves focus across dismissal/outro, expires by tone, deduplicates, pauses on hover, and syncs --toast-h', async () => {
    expect([
      humanHint('label images first: POST /api/label/jobs/{id}/start, or draw boxes by hand'),
      humanHint('stop it first (POST /api/runs/r1/stop)'),
      humanHint('list_models (MCP) or GET /api/models lists them'),
      errorDetail(new ApiError(409, 'connection_in_use', "connection 'c1' has active run(s) r1", 'stop its runs and wait until GET /api/cloud/instances shows its instances terminated')),
    ]).toEqual([
      'label images first, or draw boxes by hand', 'stop it first', null,
      "Connection 'c1' has active run(s) r1. Stop its runs and wait until its instances are terminated.",
    ]);

    vi.useFakeTimers();
    toast.info('Saved');
    const act = toast.success('Done', undefined, { label: 'Open', run: () => {} }), err = toast.error(new Error('nope'), 'Failed');
    vi.advanceTimersByTime(TOAST_MS.note); expect(toast.items.map((t) => t.id)).toEqual([act, err]);
    vi.advanceTimersByTime(TOAST_MS.action - TOAST_MS.note); expect(toast.items.map((t) => t.id)).toEqual([err]);
    vi.advanceTimersByTime(TOAST_MS.error - TOAST_MS.action); expect(toast.items).toEqual([]);

    toast.error(new Error('x'), 'Failed', { key: 'p' }); toast.success('OK', undefined, undefined, { key: 'p' }); toast.info('Copied'); toast.info('Copied');
    expect(toast.items.map((t) => t.title)).toEqual(['OK', 'Copied']);
    teardownUi();

    flyState.duration = 160;
    const { field, unmount } = setup();
    Object.defineProperty(document.querySelector<HTMLElement>('.toaster')!, 'offsetHeight', { configurable: true, value: 70 });
    const toastH = () => document.documentElement.style.getPropertyValue('--toast-h');
    const id = toast.show({ tone: 'info', title: 'Scoped', key: 'op', timeout: 5000 });
    toast.error(new Error('boom'), 'Err'); flush();
    expect([...document.querySelectorAll('.toast')].map((t) => t.getAttribute('role'))).toEqual(['status', 'alert']);
    expect(toastH()).toBe('86px');
    const row = document.querySelector<HTMLLIElement>(`[data-toast="${id}"]`)!, anims = stubOutro(row);
    focusClose(`[data-toast="${id}"] .close`, field);
    toast.clear('op'); flush();
    expect([row.isConnected, document.activeElement === field]).toEqual([true, true]);
    await vi.waitFor(() => expect(anims.at(-1)?.onfinish).toBeTypeOf('function'));
    anims.at(-1)!.onfinish!(); anims.at(-1)!.onfinish!();
    await vi.waitFor(() => expect(row.isConnected).toBe(false));
    const sec = document.querySelector<HTMLElement>('.toaster')!;
    vi.useFakeTimers();
    const hoverInfo = toast.info('Hover');
    vi.advanceTimersByTime(TOAST_MS.note - 500);
    firePointer(sec, 'pointerenter', { bubbles: false });
    vi.advanceTimersByTime(TOAST_MS.error + 5000);
    expect(toast.items.some((t) => t.id === hoverInfo)).toBe(true);
    firePointer(sec, 'pointerleave', { bubbles: false });
    vi.advanceTimersByTime(2000);
    expect(toast.items.some((t) => t.id === hoverInfo)).toBe(true);
    vi.advanceTimersByTime(600);
    expect(toast.items.some((t) => t.id === hoverInfo)).toBe(false);
    unmount(); expect(toastH()).toBe('');
  });
});
