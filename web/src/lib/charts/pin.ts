// Touch/pointer pin readout, keyboard cursor stepping, and shared structural comparators for charts.
import { effect, signal, type Signal } from 'fw';
import { isTyping } from '$lib/keys';
import { gChord } from '$lib/shell/shortcuts';
import { createRectCache, localPointer, type RectCache } from './rectCache';

/** What a touch gesture asks of the chart's cursor. */
export type PinAction = { kind: 'set'; px: number } | { kind: 'clear' } | { kind: 'none' };

/** Value-equality comparators shared by chart computeds so unchanged polls never move scales. */
export const samePair = (a: readonly number[], b: readonly number[]) => a[0] === b[0] && a[1] === b[1];
export const sameNums = (a: readonly number[], b: readonly number[]) => a.length === b.length && a.every((v, i) => v === b[i]);
export const sameMargin = (a: { top: number; right: number; bottom: number; left: number }, b: { top: number; right: number; bottom: number; left: number }) =>
  a.top === b.top && a.right === b.right && a.bottom === b.bottom && a.left === b.left;

/** True while a higher-priority overlay (dialog, menu, tooltip, or popover) is open and owns Escape first. */
export function hasChartEscapeBlocker(): boolean {
  if (document.querySelector('dialog[open], [aria-expanded="true"][aria-haspopup], [role="menu"], #folo-tooltip[data-show], .info-pop.open')) return true;
  try {
    return !!document.querySelector('[popover]:popover-open');
  } catch {
    return false;
  }
}

/** Whether an Escape keydown should dismiss a chart's active readout/pin instead of deferring to an overlay or input. */
export function canDismissChartOnEscape(e: KeyboardEvent, global = false): boolean {
  if (e.key !== 'Escape' || e.defaultPrevented || e.isComposing || e.ctrlKey || e.metaKey || e.altKey) return false;
  if (global && isTyping(e)) return false;
  return !gChord.peek() && !hasChartEscapeBlocker();
}

/** Sideways travel (px) before a touch counts as a scrub; below it the gesture is still a tap or scroll. */
export const SCRUB_SLOP = 6;
/** A tap this close (px) to the pinned cursor dismisses it; further away it moves the cursor there. */
export const TAP_HIT = 24;

/** One touch gesture on the plot, from pointerdown to pointerup or pointercancel. */
export class TouchGesture {
  private scrubbing = false;
  constructor(
    private readonly x0: number,
    private readonly y0: number,
    private readonly pinnedPx: number | null,
  ) {}

  /** Once sideways travel exceeds SCRUB_SLOP and vertical drift, scrub and follow the pointer. */
  move(px: number, py: number): PinAction {
    if (!this.scrubbing) {
      const dx = Math.abs(px - this.x0);
      if (dx < SCRUB_SLOP || dx <= Math.abs(py - this.y0)) return { kind: 'none' };
      this.scrubbing = true;
    }
    return { kind: 'set', px };
  }

  /** Lifting after a tap pins or toggles off within TAP_HIT; lifting after a scrub keeps the cursor. */
  up(px: number): PinAction {
    if (this.scrubbing) return { kind: 'none' };
    return this.pinnedPx !== null && Math.abs(px - this.pinnedPx) <= TAP_HIT ? { kind: 'clear' } : { kind: 'set', px };
  }

  /** Browser took over the gesture (vertical scroll): leave the cursor unchanged. */
  cancel(): PinAction {
    return { kind: 'none' };
  }
}

export interface PlotPointerOptions {
  size: () => { w: number; h: number };
  pinnedPx: () => number | null;
  onClear: () => void;
  /** Attempt to pin at `px`; return true when a valid data point was pinned. */
  onPin: (px: number) => boolean;
  onMove: (px: number, py: number) => void;
  onLeave: () => void;
  onClick?: (e: PointerEvent) => void;
  onTouchUp?: (px: number, py: number, isPinned: boolean) => void;
  onBeforePointer?: () => void;
}

/** Shared pointer/touch-pin controller for SVG charts (LineChart, XYChart, Histogram). */
export function usePlotPointer(o: PlotPointerOptions): {
  pinned: Signal<boolean>;
  svgEl: Signal<SVGSVGElement | undefined>;
  rectCache: RectCache;
  handlers: {
    onpointerenter: () => void;
    onpointerdown: (e: PointerEvent) => void;
    onpointerup: (e: PointerEvent) => void;
    onpointercancel: () => void;
    onpointermove: (e: PointerEvent) => void;
    onpointerleave: (e: PointerEvent) => void;
  };
} {
  const pinned = signal(false);
  const svgEl = signal<SVGSVGElement>();
  const rectCache = createRectCache();
  let gesture: TouchGesture | null = null;
  const touchy = (e: PointerEvent) => e.pointerType === 'touch' || e.pointerType === 'pen';
  const local = (e: PointerEvent) => {
    const { w, h } = o.size();
    return localPointer(rectCache, e.currentTarget as SVGElement, e, w, h);
  };
  const apply = (a: PinAction) => {
    if (a.kind === 'clear') {
      pinned.set(false);
      o.onClear();
    } else if (a.kind === 'set' && o.onPin(a.px)) {
      pinned.set(true);
    }
  };

  effect(() => {
    if (!pinned.get()) return;
    const outside = (e: PointerEvent) => {
      const el = svgEl.peek();
      if (el && !el.contains(e.target as Node)) apply({ kind: 'clear' });
    };
    const esc = (e: KeyboardEvent) => {
      if (canDismissChartOnEscape(e, true)) {
        e.preventDefault();
        apply({ kind: 'clear' });
      }
    };
    document.addEventListener('pointerdown', outside, true);
    document.addEventListener('keydown', esc);
    return () => {
      document.removeEventListener('pointerdown', outside, true);
      document.removeEventListener('keydown', esc);
    };
  });

  return {
    pinned,
    svgEl,
    rectCache,
    handlers: {
      onpointerenter: () => rectCache.clear(),
      onpointerdown(e: PointerEvent) {
        o.onBeforePointer?.();
        if (!touchy(e)) return;
        rectCache.clear();
        const { px, py } = local(e);
        gesture = new TouchGesture(px, py, pinned.peek() ? o.pinnedPx() : null);
      },
      onpointerup(e: PointerEvent) {
        if (!touchy(e)) {
          o.onClick?.(e);
          return;
        }
        if (!gesture) return;
        const { px, py } = local(e);
        apply(gesture.up(px));
        gesture = null;
        o.onTouchUp?.(px, py, pinned.peek());
      },
      onpointercancel() {
        if (gesture) apply(gesture.cancel());
        gesture = null;
      },
      onpointermove(e: PointerEvent) {
        o.onBeforePointer?.();
        const { px, py } = local(e);
        if (touchy(e)) {
          if (gesture) apply(gesture.move(px, py));
          return;
        }
        pinned.set(false);
        o.onMove(px, py);
      },
      onpointerleave(e: PointerEvent) {
        rectCache.clear();
        if (!touchy(e) && !pinned.peek()) o.onLeave();
      },
    },
  };
}

/** Shared keyboard navigation (ArrowLeft/Right, Home/End, Escape) returning the next index, 'clear', or null. */
export function stepCursorKey(
  e: KeyboardEvent,
  o: { count: number; current: number | null; first?: number; shiftStep: number; active: boolean },
): number | 'clear' | null {
  if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return null;
  if (e.key === 'Escape') {
    if (!o.active || !canDismissChartOnEscape(e)) return null;
    e.preventDefault();
    return 'clear';
  }
  if (!o.count) return null;
  const step = e.shiftKey ? o.shiftStep : 1;
  let i: number;
  if (e.key === 'ArrowRight') i = o.current === null ? (o.first ?? 0) : Math.min(o.count - 1, o.current + step);
  else if (e.key === 'ArrowLeft') i = o.current === null ? o.count - 1 : Math.max(0, o.current - step);
  else if (e.key === 'Home') i = 0;
  else if (e.key === 'End') i = o.count - 1;
  else return null;
  e.preventDefault();
  return i;
}
