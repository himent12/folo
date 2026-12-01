// Modal `<dialog>` backdrop close handler that ignores drags starting inside and double-click opener spillovers.

/** Window (ms) after pointer-triggered open during which a nearby press is treated as the second half of a double-click. */
export const OPEN_GRACE_MS = 500;
/** Maximum distance (px) from the opening press for a double-click continuation. */
export const DOUBLE_CLICK_SLOP_PX = 16;
const OPENER_MS = 250;

let last: { x: number; y: number; up: number } | null = null;
let listening = false;
function listen() {
  if (listening || typeof document === 'undefined') return;
  listening = true;
  const opts = { capture: true, passive: true };
  document.addEventListener('pointerdown', (e) => (last = { x: e.clientX, y: e.clientY, up: Number.POSITIVE_INFINITY }), opts);
  document.addEventListener('pointerup', () => last && (last.up = performance.now()), opts);
}

/** Returns `opened`, `onpointerdown`, `onmousedown`, and `onclick` backdrop handlers for a `<dialog>`. */
export function backdropClose(dialog: () => HTMLDialogElement, close: () => void) {
  listen();
  let opener: { x: number; y: number; at: number } | null = null;
  let down = false;
  let continuing = false;
  return {
    opened() {
      const now = performance.now();
      opener = last && now - Math.min(last.up, now) < OPENER_MS ? { x: last.x, y: last.y, at: now } : null;
    },
    onpointerdown(e: PointerEvent) {
      const o = opener;
      opener = null;
      const continues = !!o && performance.now() - o.at < OPEN_GRACE_MS && Math.hypot(e.clientX - o.x, e.clientY - o.y) <= DOUBLE_CLICK_SLOP_PX;
      continuing = continues;
      down = e.target === dialog() && !continues;
    },
    onmousedown(e: MouseEvent) {
      if (continuing) e.preventDefault();
      continuing = false;
    },
    onclick(e: MouseEvent) {
      if (e.target === dialog() && down) close();
      down = false;
    },
  };
}
