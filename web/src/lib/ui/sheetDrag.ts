// Pointer drag-to-dismiss action (`use:sheetDrag`) for phone bottom sheets (`ui/Dialog` and Playground sheets).
import { on } from './internal';

/** Pull distance (px) required before releasing closes the sheet. */
export const SHEET_CLOSE_PX = 48;

export interface SheetDragOptions {
  /** Element translated during the drag. */
  sheet: () => HTMLElement | null | undefined;
  /** Invoked when released past `SHEET_CLOSE_PX`. */
  close: () => void;
  /** Optional predicate gating drag activation (e.g. phone viewport only). */
  enabled?: () => boolean;
}

/** Action (`use:sheetDrag`) for a sheet's grab area; presses on interactive controls inside stay clicks. */
export function sheetDrag(node: HTMLElement, opts: SheetDragOptions) {
  let o = opts;
  let from: number | null = null;
  let dy = 0;
  let pointer = -1;

  const move = (y: number) => {
    const el = o.sheet();
    if (!el) return;
    dy = Math.max(0, y);
    el.style.transform = dy ? `translateY(${dy}px)` : '';
  };
  const end = (e: PointerEvent): number | null => {
    if (from === null || e.pointerId !== pointer) return null;
    const pulled = dy;
    from = null;
    pointer = -1;
    if (node.hasPointerCapture?.(e.pointerId)) node.releasePointerCapture(e.pointerId);
    const el = o.sheet();
    if (el) el.style.transition = '';
    move(0);
    dy = 0;
    return pulled;
  };
  const off = [
    on<PointerEvent>(node, 'pointerdown', (e) => {
      if ((o.enabled && !o.enabled()) || e.button !== 0 || (e.target as Element).closest('button, a, input, select, textarea, [role="tab"]')) return;
      from = e.clientY;
      pointer = e.pointerId;
      node.setPointerCapture?.(e.pointerId);
      const el = o.sheet();
      if (el) el.style.transition = 'none';
    }),
    on<PointerEvent>(node, 'pointermove', (e) => { if (from !== null && e.pointerId === pointer) move(e.clientY - from); }),
    on<PointerEvent>(node, 'pointerup', (e) => { const pulled = end(e); if (pulled !== null && pulled > SHEET_CLOSE_PX) o.close(); }),
    on<PointerEvent>(node, 'pointercancel', (e) => { end(e); }),
    on<PointerEvent>(node, 'lostpointercapture', (e) => { end(e); }),
  ];
  return {
    update(next: SheetDragOptions) { o = next; },
    destroy() { off.forEach((f) => f()); },
  };
}
