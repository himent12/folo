// @vitest-environment happy-dom
// Consolidated tooltip (interactions + placeTip/boundsFor) and toast/Toaster (hints, timing, focus, outro, --toast-h) tests.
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
  const isShown = () => tipEl()?.hasAttribute('data-show');
  const hover = (el: EventTarget, ms = 500) => { firePointer(el, 'pointerenter', { bubbles: false }); if (ms) vi.advanceTimersByTime(ms); };
  const unhover = (el: EventTarget, ms = 0) => { firePointer(el, 'pointerleave', { bubbles: false }); if (ms) vi.advanceTimersByTime(ms); };
  const focusVisible = (el: HTMLElement) => vi.spyOn(el, 'matches').mockImplementation((sel: string) => sel === ':focus-visible' || Element.prototype.matches.call(el, sel));

  it('handles Escape, focus-visible inside wrappers, single-target tracking, hover bridge, delay cancel, and modal dialog hosting', () => {
    vi.useFakeTimers();
    const b1 = hostEl('button'); b1.setAttribute('aria-describedby', 'hint');
    attach(b1, 'Stop the run'); hover(b1);
    expect([b1.getAttribute('aria-describedby'), isShown()]).toEqual(['hint folo-tooltip', true]);
    fireKey(document, 'Escape');
    expect(tipEl()).not.toBeNull();
    expect([isShown(), b1.getAttribute('aria-describedby')]).toEqual([false, 'hint']);
    teardownUi();

    vi.useFakeTimers();
    const wrap = hostEl('span'), b2 = hostEl('button', wrap);
    attach(wrap, { text: 'Zoom in', keys: '+' }); focusVisible(b2);
    fireFocus(b2, 'focusin'); vi.advanceTimersByTime(10);
    expect([isShown(), b2.getAttribute('aria-describedby'), wrap.hasAttribute('aria-describedby')]).toEqual([true, 'folo-tooltip', false]);
    fireFocus(b2, 'focusout');
    expect([isShown(), b2.hasAttribute('aria-describedby')]).toEqual([false, false]);
    teardownUi();

    vi.useFakeTimers();
    const w2 = hostEl('span'), fa = hostEl('button', w2), fb = hostEl('button', w2);
    fa.setAttribute('aria-describedby', 'hint-a');
    const tw = attach(w2, 'Zoom'); hover(w2);
    expect(fa.getAttribute('aria-describedby')).toBe('hint-a folo-tooltip');
    focusVisible(fb); fireFocus(fb, 'focusin'); vi.advanceTimersByTime(10);
    expect([fa.getAttribute('aria-describedby'), fb.getAttribute('aria-describedby')]).toEqual(['hint-a', 'folo-tooltip']);
    tw.destroy();
    expect([fa.getAttribute('aria-describedby'), fb.hasAttribute('aria-describedby')]).toEqual(['hint-a', false]);
    teardownUi();

    vi.useFakeTimers();
    const b3 = hostEl('button'); attach(b3, 'Stop the run'); hover(b3);
    const tip = tipEl()!;
    expect(isShown()).toBe(true);
    unhover(b3, 50); hover(tip); expect(isShown()).toBe(true);
    unhover(tip, 200); expect(isShown()).toBe(false);
    vi.setSystemTime(Date.now() + 60_000);
    const b4 = hostEl('button'); attach(b4, 'Compare runs'); hover(b4, 50); unhover(b4, 550);
    expect(isShown() ?? false).toBe(false);
    teardownUi();

    vi.useFakeTimers();
    const dlg = hostEl('dialog'); dlg.setAttribute('open', '');
    const zoom = hostEl('button', dlg), page = hostEl('button');
    attach(zoom, { text: 'Zoom in', keys: '+' }); attach(page, 'Compare runs');
    hover(zoom);
    const tDlg = tipEl()!;
    expect(tDlg.parentElement).toBe(dlg);
    expect([isShown(), zoom.getAttribute('aria-describedby')]).toEqual([true, 'folo-tooltip']);
    fireKey(document, 'Escape');
    expect([isShown(), zoom.hasAttribute('aria-describedby')]).toEqual([false, false]);
    hover(page);
    expect(tDlg.parentElement).toBe(document.body);
    expect(page.getAttribute('aria-describedby')).toBe('folo-tooltip');
  });

  it('isolates unrelated unmounts/updates, repaints live, removes exact scroll listener, handles handoff, and hides cleanly from a11y tree', () => {
    vi.useFakeTimers(); vi.setSystemTime(Date.now() + 60_000);
    const active = hostEl('button'), other = hostEl('button');
    const tActive = attach(active, 'Keep open'), tOther = attach(other, 'Unrelated');
    hover(active, 100); tOther.destroy(); other.remove(); vi.advanceTimersByTime(400);
    expect([isShown(), tipEl()!.textContent, active.getAttribute('aria-describedby')]).toEqual([true, 'Keep open', 'folo-tooltip']);
    const another = hostEl('button'); attach(another, 'Transient').destroy(); another.remove();
    expect([isShown(), active.getAttribute('aria-describedby')]).toEqual([true, 'folo-tooltip']);
    tActive.destroy();
    expect([isShown(), active.hasAttribute('aria-describedby')]).toEqual([false, false]);
    teardownUi();

    vi.useFakeTimers();
    const u1 = hostEl('button'), u2 = hostEl('button');
    const tu1 = attach(u1, { text: 'Theme: Midnight (dark)', side: 'bottom' }), tu2 = attach(u2, 'Other tip');
    hover(u1);
    expect([isShown(), tipEl()!.textContent, u1.getAttribute('aria-describedby')]).toEqual([true, 'Theme: Midnight (dark)', 'folo-tooltip']);
    tu2.update(null);
    expect([isShown(), tipEl()!.textContent, u1.getAttribute('aria-describedby')]).toEqual([true, 'Theme: Midnight (dark)', 'folo-tooltip']);
    tu1.update({ text: 'Theme: Light', side: 'bottom' });
    expect([isShown(), tipEl()!.textContent, u1.getAttribute('aria-describedby')]).toEqual([true, 'Theme: Light', 'folo-tooltip']);
    tu1.update(null);
    expect([isShown(), u1.hasAttribute('aria-describedby')]).toEqual([false, false]);
    teardownUi();

    vi.useFakeTimers();
    const scroller = hostEl('div'), sibling = hostEl('div'), sb = hostEl('button', scroller);
    const addSpy = vi.spyOn(window, 'addEventListener'), removeSpy = vi.spyOn(window, 'removeEventListener');
    attach(sb, 'Scroll away'); hover(sb);
    const scrollAdd = addSpy.mock.calls.find(([type]) => type === 'scroll');
    expect(scrollAdd?.[2]).toEqual({ capture: true, passive: true });
    expect(typeof scrollAdd?.[1]).toBe('function');
    sibling.dispatchEvent(new Event('scroll', { bubbles: false }));
    expect([isShown(), sb.getAttribute('aria-describedby')]).toEqual([true, 'folo-tooltip']);
    scroller.dispatchEvent(new Event('scroll', { bubbles: false }));
    expect([isShown(), sb.hasAttribute('aria-describedby')]).toEqual([false, false]);
    expect(removeSpy).toHaveBeenCalledWith('scroll', scrollAdd?.[1], true);
    hover(sb); window.dispatchEvent(new Event('scroll')); expect(isShown()).toBe(false);
    teardownUi();

    vi.useFakeTimers();
    const ha = hostEl('button'), hb = hostEl('button'); ha.setAttribute('aria-describedby', 'hint-a');
    const tha = attach(ha, 'First'); attach(hb, 'Second');
    hover(ha); const tip = tipEl()!;
    hover(hb, 0); window.dispatchEvent(new Event('scroll')); vi.advanceTimersByTime(500);
    expect([isShown(), ha.getAttribute('aria-describedby'), hb.hasAttribute('aria-describedby')]).toEqual([false, 'hint-a', false]);
    hover(ha); expect(ha.getAttribute('aria-describedby')).toBe('hint-a folo-tooltip');
    unhover(ha); hover(hb);
    expect([isShown(), tip.textContent, ha.getAttribute('aria-describedby'), hb.getAttribute('aria-describedby')]).toEqual([true, 'Second', 'hint-a', 'folo-tooltip']);
    fireKey(document, 'Escape'); unhover(tip); hover(hb);
    expect([isShown(), hb.getAttribute('aria-describedby')]).toEqual([true, 'folo-tooltip']);
    hover(ha); expect([isShown(), tip.hidden, tip.textContent]).toEqual([true, false, 'First']);
    tha.destroy(); ha.remove();
    expect([isShown(), tip.hidden, tip.textContent]).toEqual([false, true, '']);
    hover(hb);
    expect([isShown(), tip.hidden, tip.textContent]).toEqual([true, false, 'Second']);
    fireKey(document, 'Escape');
    expect([isShown(), tip.hidden, tip.textContent]).toEqual([false, true, '']);
    const baseCss = readFileSync(resolve(import.meta.dirname, '../design/base.css'), 'utf8');
    expect(baseCss.match(/\.folo-tooltip\s*\{([^}]*)\}/)?.[1] ?? '').toMatch(/\bdisplay:\s*none\b/);
    expect(baseCss.match(/\.folo-tooltip\[data-show\]\s*\{([^}]*)\}/)?.[1] ?? '').toMatch(/\bdisplay:\s*flex\b/);
  });

  it('places tooltips with collision flipping, rail clamping, corner inset, chrome bounds, and side fallback', () => {
    const view = { left: 4, top: 4, right: 1020, bottom: 764 }, size = { width: 240, height: 40 };
    expect(placeTip({ left: 400, top: 300, right: 480, bottom: 320 }, size, 'top', view)).toEqual({ x: 320, y: 252, side: 'top', arrow: 120 });
    expect(placeTip({ left: 400, top: 10, right: 480, bottom: 30 }, size, 'top', view)).toMatchObject({ side: 'bottom', y: 38 });
    const anchor = { left: 890, top: 505, right: 983, bottom: 521 };
    const rail = placeTip(anchor, size, 'top', { ...view, left: 700, right: 999 });
    expect([rail.x + size.width, rail.x + rail.arrow]).toEqual([999, Math.round((anchor.left + anchor.right) / 2)]);
    expect(placeTip({ left: 1014, top: 300, right: 1020, bottom: 316 }, size, 'top', view).arrow).toBe(size.width - 8);
    expect(placeTip({ left: 100, top: 400, right: 290, bottom: 428 }, size, 'right', { left: 4, top: 4, right: 386, bottom: 840 }).side).toBe('top');

    const bar = hostEl('header'); bar.setAttribute('data-tip-chrome', '');
    bar.getBoundingClientRect = () => makeRect({ left: 0, top: 0, width: 1024, height: 48 });
    const btn = hostEl('button'); btn.getBoundingClientRect = () => makeRect({ left: 960, top: 72, width: 40, height: 28 });
    const b = boundsFor(btn, 240), placed = placeTip(btn.getBoundingClientRect(), size, 'top', b);
    expect([b.top, b.right, placed.side]).toEqual([56, (document.documentElement.clientWidth || window.innerWidth) - 8, 'bottom']);
    expect(placed.x + 240).toBeLessThanOrEqual(b.right);
  });
});

describe('toast & Toaster', () => {
  const setup = () => {
    const field = hostEl('input'), { unmount } = mountUi(() => <Toaster />);
    field.focus();
    return { field, unmount };
  };
  const focusClose = (sel = '.toast .close', from: EventTarget | null = null) => {
    const close = document.querySelector<HTMLButtonElement>(sel)!;
    close.focus(); fireFocus(close, 'focusin', from);
    return close;
  };
  const hasToast = (id: number) => toast.items.some((t) => t.id === id);
  const hoverStack = (ms: number) => {
    const section = document.querySelector<HTMLElement>('.toaster')!;
    firePointer(section, 'pointerenter', { bubbles: false }); vi.advanceTimersByTime(ms); firePointer(section, 'pointerleave', { bubbles: false });
  };
  const stubOutro = (row: HTMLElement) => {
    const anims: { onfinish: (() => void) | null; cancel(): void; finished: Promise<void>; currentTime: number }[] = [];
    row.animate = (() => { const a = { onfinish: null as (() => void) | null, cancel() {}, finished: Promise.resolve(), currentTime: 0 }; anims.push(a); return a; }) as unknown as typeof row.animate;
    return anims;
  };

  it('strips agent endpoints from hints while keeping user remedies and errorDetail sentences', () => {
    expect(humanHint('label images first: POST /api/label/jobs/{id}/start, or draw boxes by hand')).toBe('label images first, or draw boxes by hand');
    expect(humanHint('stop it first: POST /api/runs/r1/stop')).toBe('stop it first');
    expect(humanHint('stop it first (POST /api/runs/r1/stop)')).toBe('stop it first');
    expect(humanHint('nothing to stop: the run has finished; run_status (GET /api/runs/{id}) has its result')).toBe('nothing to stop: the run has finished');
    expect(humanHint('it may have expired (an hour without a part) or been completed; start a new one with POST /api/uploads')).toBe('it may have expired (an hour without a part) or been completed');
    expect(humanHint('cloud compute needs a server with the `cloud` feature (GET /api/system lists its features)')).toBe('cloud compute needs a server with the `cloud` feature');
    expect([humanHint('list_models (MCP) or GET /api/models lists them'), humanHint('GET /api/cloud/connections (`folo cloud connections`, MCP cloud_connections) lists them'), humanHint('see docs/API.md for the endpoints'), humanHint('stop it first')]).toEqual([null, null, null, 'stop it first']);
    expect(errorDetail(new ApiError(400, 'invalid_dataset', "labeling job 'lb_1' has no labeled image yet", 'label images first: POST /api/label/jobs/lb_1/start, or draw boxes by hand'))).toBe("Labeling job 'lb_1' has no labeled image yet. Label images first, or draw boxes by hand.");
    expect(errorDetail(new ApiError(409, 'connection_in_use', "connection 'c1' has active run(s) r1", 'stop its runs and wait until GET /api/cloud/instances shows its instances terminated'))).toBe("Connection 'c1' has active run(s) r1. Stop its runs and wait until its instances are terminated.");
  });

  it('preserves focus, holds timers while focused, releases on programmatic/outro dismissal and unmount', () => {
    const a = setup(), id1 = toast.info('Saved'); flush();
    expect(document.querySelector('.toast')).not.toBeNull(); expect(document.activeElement).toBe(a.field);
    toast.dismiss(id1); flush(); expect(document.activeElement).toBe(a.field);
    toast.error(new Error('boom'), 'Prediction failed'); flush();
    const down = new MouseEvent('mousedown', { bubbles: true, cancelable: true });
    document.querySelector<HTMLButtonElement>('.toast .close')!.dispatchEvent(down);
    expect(down.defaultPrevented).toBe(true);
    focusClose('.toast .close', a.field).click(); flush();
    expect(document.activeElement).toBe(a.field);
    toast.show({ tone: 'info', title: 'A', timeout: 0 }); toast.show({ tone: 'info', title: 'B', timeout: 0 }); flush();
    const [closeA, closeB] = [...document.querySelectorAll<HTMLButtonElement>('.toast .close')];
    closeA!.focus(); fireFocus(closeA!, 'focusin', a.field); closeB!.click(); flush();
    expect(document.activeElement).toBe(closeA);
    teardownUi();

    vi.useFakeTimers();
    const b = setup(), holdId = toast.show({ tone: 'info', title: 'Hold', timeout: 20 }); flush();
    focusClose();
    const later = toast.show({ tone: 'info', title: 'Later', timeout: 20 });
    vi.advanceTimersByTime(60);
    expect([hasToast(holdId), hasToast(later)]).toEqual([true, true]);
    b.unmount(); vi.advanceTimersByTime(3000);
    expect([hasToast(holdId), hasToast(later)]).toEqual([false, false]);
    teardownUi();

    for (const dur of [0, 160]) {
      vi.useFakeTimers(); flyState.duration = dur;
      const c = setup(), id = toast.show({ tone: 'info', title: 'Scoped', key: 'op', timeout: 50 }), other = toast.show({ tone: 'info', title: 'Other', timeout: 50 });
      flush();
      const row = document.querySelector<HTMLLIElement>(`[data-toast="${id}"]`)!;
      if (dur) stubOutro(row);
      const close = focusClose(`[data-toast="${id}"] .close`, c.field);
      expect(document.activeElement).toBe(close);
      toast.clear('op'); flush();
      if (dur) expect(row.isConnected).toBe(true);
      expect(document.activeElement).toBe(c.field);
      vi.advanceTimersByTime(3000);
      expect(hasToast(other)).toBe(false);
      flyState.duration = 0; teardownUi();
    }
  });

  it('expires by tone, deduplicates by key/content, uses per-toast roles, pauses on hover with 2.5s grace, and syncs --toast-h', async () => {
    vi.useFakeTimers();
    const plain = toast.info('Saved'), act = toast.success('Run finished', undefined, { label: 'Open run', run: () => {} }), err = toast.error(new Error('nope'), 'Prediction failed');
    const by = (id: number) => toast.items.find((t) => t.id === id)?.timeout;
    expect(by(plain)! < by(act)! && by(act)! < by(err)!).toBe(true);
    const shown = () => toast.items.map((t) => t.id);
    vi.advanceTimersByTime(TOAST_MS.note); expect(shown()).toEqual([act, err]);
    vi.advanceTimersByTime(TOAST_MS.action - TOAST_MS.note); expect(shown()).toEqual([err]);
    vi.advanceTimersByTime(TOAST_MS.error - TOAST_MS.action); expect(shown()).toEqual([]);

    toast.error(new Error('Unsupported image'), 'Prediction failed', { key: 'predict' });
    toast.error(new Error('Unsupported image'), 'Prediction failed', { key: 'predict' });
    expect(toast.items.map((t) => t.title)).toEqual(['Prediction failed']);
    toast.success('Detected 3 objects', undefined, undefined, { key: 'predict' });
    expect(toast.items.map((t) => t.title)).toEqual(['Detected 3 objects']);
    toast.info('Copied'); toast.info('Copied'); toast.info('Copied');
    expect(toast.items.map((t) => t.title)).toEqual(['Detected 3 objects', 'Copied']);
    teardownUi();

    setup(); toast.info('Saved'); toast.error(new Error('nope')); flush();
    expect(document.querySelector('.toaster ol')?.hasAttribute('aria-live')).toBe(false);
    expect([...document.querySelectorAll('.toast')].map((t) => t.getAttribute('role'))).toEqual(['status', 'alert']);
    teardownUi();

    vi.useFakeTimers(); setup(); await Promise.resolve();
    const eid = toast.error(new Error('boom'), 'Run failed'); flush();
    vi.advanceTimersByTime(100); hoverStack(400); vi.advanceTimersByTime(15_000);
    expect(hasToast(eid)).toBe(true);
    vi.advanceTimersByTime(4900); expect(hasToast(eid)).toBe(false);
    const nid = toast.info('Saved'); flush();
    vi.advanceTimersByTime(5500); hoverStack(500); vi.advanceTimersByTime(2000);
    expect(hasToast(nid)).toBe(true);
    vi.advanceTimersByTime(600); expect(hasToast(nid)).toBe(false);
    teardownUi();

    flyState.duration = 160;
    const { unmount } = setup();
    Object.defineProperty(document.querySelector<HTMLElement>('.toaster')!, 'offsetHeight', { configurable: true, value: 70 });
    const toastH = () => document.documentElement.style.getPropertyValue('--toast-h');
    const hid = toast.success('JSON exported', 'Saved Model A/B comparison JSON.'); flush();
    expect(toastH()).toBe('86px');
    const row = document.querySelector<HTMLLIElement>(`[data-toast="${hid}"]`)!, anims = stubOutro(row);
    toast.dismiss(hid); flush();
    await vi.waitFor(() => expect(anims.at(-1)?.onfinish).toBeTypeOf('function'));
    expect([row.isConnected, toastH()]).toEqual([true, '86px']);
    anims.at(-1)!.onfinish!(); anims.at(-1)!.onfinish!();
    await vi.waitFor(() => { expect(row.isConnected).toBe(false); expect(toastH()).toBe(''); });
    toast.info('Still open'); flush(); expect(toastH()).toBe('86px');
    unmount(); expect(toastH()).toBe('');
  });
});
