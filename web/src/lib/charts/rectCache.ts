// Component-scoped DOMRect cache across high-frequency pointer/wheel bursts, invalidated on scroll/resize/TTL.
import { onCleanup } from 'fw';

export interface RectCache { get(el: Element): DOMRect; clear(): void }

const active = new Set<() => void>(), TTL_MS = 200, invalidateAll = () => active.forEach((clear) => clear());
const EVENTS: readonly [string, boolean][] = [['scroll', true], ['scroll', false], ['resize', false]];

function toggleGlobal(on: boolean) {
  if (typeof window === 'undefined') return;
  for (const [ev, capture] of EVENTS) {
    if (on) window.addEventListener(ev, invalidateAll, capture ? { capture: true, passive: true } : { passive: true });
    else window.removeEventListener(ev, invalidateAll, capture ? { capture: true } : false);
  }
}

/** Creates a component-scoped DOMRect cache, automatically unregistered on cleanup. */
export function createRectCache(): RectCache {
  let cachedEl: Element | null = null, cachedRect: DOMRect | null = null, cachedAt = 0;
  const clear = () => { cachedEl = cachedRect = null; cachedAt = 0; };
  if (active.size === 0) toggleGlobal(true);
  active.add(clear);
  onCleanup(() => { active.delete(clear); if (active.size === 0) toggleGlobal(false); clear(); });
  return {
    get(el: Element): DOMRect {
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
      if (cachedRect && cachedEl === el && now - cachedAt < TTL_MS) return cachedRect;
      cachedEl = el; cachedAt = now;
      return (cachedRect = el.getBoundingClientRect());
    },
    clear,
  };
}

/** Converts a pointer event on `el` into element-local CSS coordinates, self-healing on out-of-bounds shifts. */
export function localPointer(cache: RectCache, el: Element, e: PointerEvent, width: number, height: number): { px: number; py: number } {
  const read = () => { const r = cache.get(el); return { px: e.clientX - r.left, py: e.clientY - r.top }; };
  const p = read();
  if (p.px < 0 || p.px > width || p.py < 0 || p.py > height) { cache.clear(); return read(); }
  return p;
}
