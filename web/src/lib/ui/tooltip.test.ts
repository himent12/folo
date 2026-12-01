// @vitest-environment happy-dom
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireFocus, fireKey, firePointer, hostEl, makeRect, onTeardown, teardownUi } from './testHelpers.testing';
import { boundsFor, placeTip, tooltip, type TooltipOptions } from './tooltip';

afterEach(teardownUi);

const attach = (el: HTMLElement, opts: TooltipOptions) => { const t = tooltip(el, opts); onTeardown(() => t.destroy()); return t; };
const tipEl = () => document.getElementById('folo-tooltip');
const isShown = () => tipEl()?.hasAttribute('data-show');
const hover = (el: EventTarget, ms = 500) => { firePointer(el, 'pointerenter', { bubbles: false }); if (ms) vi.advanceTimersByTime(ms); };
const unhover = (el: EventTarget, ms = 0) => { firePointer(el, 'pointerleave', { bubbles: false }); if (ms) vi.advanceTimersByTime(ms); };
const focusVisible = (el: HTMLElement) =>
  vi.spyOn(el, 'matches').mockImplementation((sel: string) => sel === ':focus-visible' || Element.prototype.matches.call(el, sel));

describe('tooltip', () => {
  describe('interactions', () => {
    beforeEach(() => vi.useFakeTimers());

    it('closes on Escape and keeps the element’s own description', () => {
      const b = hostEl('button');
      b.setAttribute('aria-describedby', 'hint');
      attach(b, 'Stop the run');
      hover(b);
      expect(b.getAttribute('aria-describedby')).toBe('hint folo-tooltip');
      expect(isShown()).toBe(true);
      fireKey(document, 'Escape');
      expect(tipEl()).not.toBeNull();
      expect(isShown()).toBe(false);
      expect(b.getAttribute('aria-describedby')).toBe('hint');
    });

    it('shows for keyboard focus inside a wrapper and describes the focused button', () => {
      const wrap = hostEl('span');
      const b = hostEl('button', wrap);
      attach(wrap, { text: 'Zoom in', keys: '+' });
      focusVisible(b);
      fireFocus(b, 'focusin');
      vi.advanceTimersByTime(10);
      expect(isShown()).toBe(true);
      expect(b.getAttribute('aria-describedby')).toBe('folo-tooltip');
      expect(wrap.hasAttribute('aria-describedby')).toBe(false);
      fireFocus(b, 'focusout');
      expect(isShown()).toBe(false);
      expect(b.hasAttribute('aria-describedby')).toBe(false);
    });

    it('describes one element at a time: hover the first button, focus the second, destroy', () => {
      const wrap = hostEl('span');
      const a = hostEl('button', wrap);
      const b = hostEl('button', wrap);
      a.setAttribute('aria-describedby', 'hint-a');
      const t = attach(wrap, 'Zoom');
      hover(wrap);
      expect(a.getAttribute('aria-describedby')).toBe('hint-a folo-tooltip');
      focusVisible(b);
      fireFocus(b, 'focusin');
      vi.advanceTimersByTime(10);
      expect(a.getAttribute('aria-describedby')).toBe('hint-a');
      expect(b.getAttribute('aria-describedby')).toBe('folo-tooltip');
      t.destroy();
      expect(a.getAttribute('aria-describedby')).toBe('hint-a');
      expect(b.hasAttribute('aria-describedby')).toBe(false);
    });

    it('stays while the pointer moves from the trigger onto the tooltip, and hides after it leaves both', () => {
      const b = hostEl('button');
      attach(b, 'Stop the run');
      hover(b);
      const tip = tipEl()!;
      expect(isShown()).toBe(true);
      unhover(b, 50);
      hover(tip);
      expect(isShown()).toBe(true);
      unhover(tip, 200);
      expect(isShown()).toBe(false);
    });

    it('never opens when the pointer leaves before the delay is up', () => {
      vi.setSystemTime(Date.now() + 60_000);
      const b = hostEl('button');
      attach(b, 'Compare runs');
      hover(b, 50);
      unhover(b, 550);
      expect(isShown() ?? false).toBe(false);
    });

    it('renders inside the open modal dialog that holds its anchor, and back in the body outside one', () => {
      const dialog = hostEl('dialog');
      dialog.setAttribute('open', '');
      const zoom = hostEl('button', dialog);
      const page = hostEl('button');
      attach(zoom, { text: 'Zoom in', keys: '+' });
      attach(page, 'Compare runs');
      hover(zoom);
      const tip = tipEl()!;
      expect(tip.parentElement).toBe(dialog);
      expect(isShown()).toBe(true);
      expect(zoom.getAttribute('aria-describedby')).toBe('folo-tooltip');
      fireKey(document, 'Escape');
      expect(isShown()).toBe(false);
      expect(zoom.hasAttribute('aria-describedby')).toBe(false);
      hover(page);
      expect(tip.parentElement).toBe(document.body);
      expect(page.getAttribute('aria-describedby')).toBe('folo-tooltip');
    });

    it('does not dismiss an open or pending tooltip when an unrelated tooltip anchor unmounts', () => {
      vi.setSystemTime(Date.now() + 60_000);
      const active = hostEl('button');
      const other = hostEl('button');
      const tActive = attach(active, 'Keep open');
      const tOther = attach(other, 'Unrelated');

      hover(active, 100);
      tOther.destroy();
      other.remove();
      vi.advanceTimersByTime(400);
      expect(isShown()).toBe(true);
      expect(tipEl()!.textContent).toBe('Keep open');
      expect(active.getAttribute('aria-describedby')).toBe('folo-tooltip');

      const another = hostEl('button');
      attach(another, 'Transient').destroy();
      another.remove();
      expect(isShown()).toBe(true);
      expect(active.getAttribute('aria-describedby')).toBe('folo-tooltip');

      tActive.destroy();
      expect(isShown()).toBe(false);
      expect(active.hasAttribute('aria-describedby')).toBe(false);
    });

    it('ignores update(null) on unrelated anchors and dismisses when the active anchor clears', () => {
      const active = hostEl('button');
      const other = hostEl('button');
      const tActive = attach(active, 'Active tip');
      const tOther = attach(other, 'Other tip');
      hover(active);
      expect(isShown()).toBe(true);
      tOther.update(null);
      expect(isShown()).toBe(true);
      expect(active.getAttribute('aria-describedby')).toBe('folo-tooltip');
      tActive.update(null);
      expect(isShown()).toBe(false);
      expect(active.hasAttribute('aria-describedby')).toBe(false);
    });

    it('repaints an already-open tooltip live when update() receives new options', () => {
      const b = hostEl('button');
      const t = attach(b, { text: 'Theme: Midnight (dark)', side: 'bottom' });
      hover(b);
      expect(isShown()).toBe(true);
      expect(tipEl()!.textContent).toBe('Theme: Midnight (dark)');
      t.update({ text: 'Theme: Light', side: 'bottom' });
      expect(isShown()).toBe(true);
      expect(tipEl()!.textContent).toBe('Theme: Light');
      expect(b.getAttribute('aria-describedby')).toBe('folo-tooltip');
    });

    it('dismisses on ancestor or window scroll, ignores unrelated sibling scrollers, and removes the exact listener', () => {
      const scroller = hostEl('div');
      const sibling = hostEl('div');
      const b = hostEl('button', scroller);
      const addSpy = vi.spyOn(window, 'addEventListener');
      const removeSpy = vi.spyOn(window, 'removeEventListener');
      attach(b, 'Scroll away');

      hover(b);
      expect(isShown()).toBe(true);
      const scrollAdd = addSpy.mock.calls.find(([type]) => type === 'scroll');
      expect(scrollAdd?.[2]).toEqual({ capture: true, passive: true });
      const scrollListener = scrollAdd?.[1];
      expect(typeof scrollListener).toBe('function');

      sibling.dispatchEvent(new Event('scroll', { bubbles: false }));
      expect(isShown()).toBe(true);
      expect(b.getAttribute('aria-describedby')).toBe('folo-tooltip');

      scroller.dispatchEvent(new Event('scroll', { bubbles: false }));
      expect(isShown()).toBe(false);
      expect(b.hasAttribute('aria-describedby')).toBe(false);
      expect(removeSpy).toHaveBeenCalledWith('scroll', scrollListener, true);

      hover(b);
      expect(isShown()).toBe(true);
      window.dispatchEvent(new Event('scroll'));
      expect(isShown()).toBe(false);
    });

    it('cancels a queued handoff on scroll and keeps handoff descriptions and grace timers clean', () => {
      const a = hostEl('button');
      const b = hostEl('button');
      a.setAttribute('aria-describedby', 'hint-a');
      attach(a, 'First');
      attach(b, 'Second');

      hover(a);
      const tip = tipEl()!;
      expect(isShown()).toBe(true);
      hover(b, 0);
      window.dispatchEvent(new Event('scroll'));
      vi.advanceTimersByTime(500);
      expect(isShown()).toBe(false);
      expect(a.getAttribute('aria-describedby')).toBe('hint-a');
      expect(b.hasAttribute('aria-describedby')).toBe(false);

      hover(a);
      expect(a.getAttribute('aria-describedby')).toBe('hint-a folo-tooltip');
      unhover(a);
      hover(b);
      expect(isShown()).toBe(true);
      expect(tip.textContent).toBe('Second');
      expect(a.getAttribute('aria-describedby')).toBe('hint-a');
      expect(b.getAttribute('aria-describedby')).toBe('folo-tooltip');

      fireKey(document, 'Escape');
      unhover(tip);
      hover(b);
      expect(isShown()).toBe(true);
      expect(b.getAttribute('aria-describedby')).toBe('folo-tooltip');
    });

    it('hides the shared tooltip from the accessibility tree and clears stale text on dismissal and unmount', () => {
      const a = hostEl('button');
      const b = hostEl('button');
      const tA = attach(a, 'Change since the previous epoch.');
      attach(b, 'Next tip');

      hover(a);
      const tip = tipEl()!;
      expect(isShown()).toBe(true);
      expect(tip.hidden).toBe(false);
      expect(tip.textContent).toBe('Change since the previous epoch.');

      tA.destroy();
      a.remove();
      expect(isShown()).toBe(false);
      expect(tip.hidden).toBe(true);
      expect(tip.textContent).toBe('');

      hover(b);
      expect(isShown()).toBe(true);
      expect(tip.hidden).toBe(false);
      expect(tip.textContent).toBe('Next tip');
      fireKey(document, 'Escape');
      expect(isShown()).toBe(false);
      expect(tip.hidden).toBe(true);
      expect(tip.textContent).toBe('');

      const baseCss = readFileSync(resolve(import.meta.dirname, '../design/base.css'), 'utf8');
      expect(baseCss.match(/\.folo-tooltip\s*\{([^}]*)\}/)?.[1] ?? '').toMatch(/\bdisplay:\s*none\b/);
      expect(baseCss.match(/\.folo-tooltip\[data-show\]\s*\{([^}]*)\}/)?.[1] ?? '').toMatch(/\bdisplay:\s*flex\b/);
    });
  });

  describe('placeTip', () => {
    const view = { left: 4, top: 4, right: 1020, bottom: 764 };
    const size = { width: 240, height: 40 };

    it('centres above the anchor when there is room, the arrow on the anchor', () => {
      expect(placeTip({ left: 400, top: 300, right: 480, bottom: 320 }, size, 'top', view)).toEqual({ x: 320, y: 252, side: 'top', arrow: 120 });
    });

    it('flips below when the top has no room', () => {
      const p = placeTip({ left: 400, top: 10, right: 480, bottom: 30 }, size, 'top', view);
      expect(p.side).toBe('bottom');
      expect(p.y).toBe(38);
    });

    it('shifts inside a rail’s right edge and keeps the arrow on the anchor', () => {
      const anchor = { left: 890, top: 505, right: 983, bottom: 521 };
      const p = placeTip(anchor, size, 'top', { ...view, left: 700, right: 999 });
      expect(p.x + size.width).toBe(999);
      expect(p.x + p.arrow).toBe(Math.round((anchor.left + anchor.right) / 2));
    });

    it('keeps the arrow off the corners when the anchor sits at the bounds’ edge', () => {
      expect(placeTip({ left: 1014, top: 300, right: 1020, bottom: 316 }, size, 'top', view).arrow).toBe(size.width - 8);
    });

    it('keeps 8 px from the viewport and treats fixed chrome as outside: near the top bar it flips below', () => {
      const bar = hostEl('header');
      bar.setAttribute('data-tip-chrome', '');
      bar.getBoundingClientRect = () => makeRect({ left: 0, top: 0, width: 1024, height: 48 });
      const anchor = hostEl('button');
      anchor.getBoundingClientRect = () => makeRect({ left: 960, top: 72, width: 40, height: 28 });
      const b = boundsFor(anchor, 240);
      expect(b.top).toBe(56);
      expect(b.right).toBe((document.documentElement.clientWidth || window.innerWidth) - 8);
      const p = placeTip(anchor.getBoundingClientRect(), size, 'top', b);
      expect(p.side).toBe('bottom');
      expect(p.x + 240).toBeLessThanOrEqual(b.right);
    });

    it('moves a side tooltip that fits neither side above the anchor', () => {
      expect(placeTip({ left: 100, top: 400, right: 290, bottom: 428 }, size, 'right', { left: 4, top: 4, right: 386, bottom: 840 }).side).toBe('top');
    });
  });
});
