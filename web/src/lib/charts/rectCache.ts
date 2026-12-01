// Component-scoped DOMRect cache across high-frequency pointer/wheel bursts, invalidated on scroll/resize/TTL.
import { onCleanup } from 'fw';

export interface RectCache {
  /** Returns the cached DOMRect for `el`, measuring lazily if cleared, expired, or for another element. */
  get(el: Element): DOMRect;
  /** Invalidates the cached rect so the next `get()` re-measures. */
  clear(): void;
}

const active = new Set<() => void>();
const TTL_MS = 200;
const invalidateAll = () => active.forEach((clear) => clear());

function toggleGlobal(on: boolean) {
  if (typeof window === 'undefined') return;
  const fn = on ? window.addEventListener : window.removeEventListener;
  // Capture catches inner-container scrolls; bubble catches synthetic window scroll events.
  fn.call(window, 'scroll', invalidateAll, on ? { capture: true, passive: true } : { capture: true });
  fn.call(window, 'scroll', invalidateAll, on ? { passive: true } : false);
  fn.call(window, 'resize', invalidateAll, on ? { passive: true } : false);
}

/** Creates a component-scoped DOMRect cache, automatically unregistered on cleanup. */
export function createRectCache(): RectCache {
  let cachedEl: Element | null = null;
  let cachedRect: DOMRect | null = null;
  let cachedAt = 0;
  const clear = () => {
    cachedEl = cachedRect = null;
    cachedAt = 0;
  };
  if (active.size === 0) toggleGlobal(true);
  active.add(clear);
  onCleanup(() => {
    active.delete(clear);
    if (active.size === 0) toggleGlobal(false);
    clear();
  });
  return {
    get(el: Element): DOMRect {
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
      if (cachedRect && cachedEl === el && now - cachedAt < TTL_MS) return cachedRect;
      cachedEl = el;
      cachedAt = now;
      return (cachedRect = el.getBoundingClientRect());
    },
    clear,
  };
}

/** Converts a pointer event on `el` into element-local CSS coordinates, self-healing on out-of-bounds shifts. */
export function localPointer(cache: RectCache, el: Element, e: PointerEvent, width: number, height: number): { px: number; py: number } {
  let r = cache.get(el);
  let px = e.clientX - r.left;
  let py = e.clientY - r.top;
  if (px < 0 || px > width || py < 0 || py > height) {
    cache.clear();
    r = cache.get(el);
    px = e.clientX - r.left;
    py = e.clientY - r.top;
  }
  return { px, py };
}
