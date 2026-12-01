// Chart label widths measured on a single shared 2D canvas with bounded caching (falling back to labelWidth).
import { labelWidth } from './endLabels';

const MAX_CACHE = 512;
let sharedCtx: CanvasRenderingContext2D | null | undefined;
let cachedTheme: string | undefined;
let fontsBound = false;
const fontByWeight: Partial<Record<'semibold' | 'regular', string>> = {};
const widthsByFont = new Map<string, Map<string, number>>();
const clearWidths = () => widthsByFont.clear();

function getCtx(): CanvasRenderingContext2D | null {
  if (sharedCtx === undefined) {
    try {
      sharedCtx = document.createElement('canvas').getContext('2d');
    } catch {
      sharedCtx = null;
    }
  }
  return sharedCtx;
}

function resolveFont(weight: 'semibold' | 'regular'): string {
  const root = document.documentElement;
  const theme = `${root.dataset.theme ?? ''}|${root.dataset.themeId ?? ''}|${root.style.cssText}`;
  if (theme !== cachedTheme) {
    cachedTheme = theme;
    fontByWeight.semibold = fontByWeight.regular = undefined;
  }
  let font = fontByWeight[weight];
  if (!font) {
    const cs = getComputedStyle(root);
    const wt = weight === 'regular' ? cs.getPropertyValue('--weight-regular').trim() || 400 : cs.getPropertyValue('--weight-semibold').trim() || 600;
    font = fontByWeight[weight] = `${wt} ${cs.getPropertyValue('--type-sm-size').trim()} ${cs.getPropertyValue('--font-sans')}`;
  }
  return font;
}

/** Resets shared canvas, font, and width caches (tests). */
export function resetTextMeasurerCache() {
  if (fontsBound && typeof document !== 'undefined') document.fonts?.removeEventListener?.('loadingdone', clearWidths);
  fontsBound = false;
  sharedCtx = cachedTheme = fontByWeight.semibold = fontByWeight.regular = undefined;
  widthsByFont.clear();
}

/** Measures 12 px label widths as drawn (`semibold` includes the 4 px halo; `regular` is for legends). */
export function textMeasurer(weight: 'semibold' | 'regular' = 'semibold'): (t: string) => number {
  return (t: string): number => {
    const ctx = getCtx();
    if (!ctx) return labelWidth(t);
    if (!fontsBound && typeof document !== 'undefined') {
      fontsBound = true;
      document.fonts?.addEventListener?.('loadingdone', clearWidths);
      void document.fonts?.ready?.then(clearWidths, () => {});
    }
    let font: string;
    try {
      font = resolveFont(weight);
    } catch {
      return labelWidth(t);
    }
    const key = `${weight}|${font}`;
    let cache = widthsByFont.get(key);
    if (!cache) widthsByFont.set(key, (cache = new Map()));
    const hit = cache.get(t);
    if (hit !== undefined) return hit;
    if (ctx.font !== font) ctx.font = font;
    const w = ctx.measureText(t).width;
    if (!w) return labelWidth(t);
    const measured = Math.ceil(w) + (weight === 'regular' ? 0 : 4);
    if (cache.size >= MAX_CACHE) cache.clear();
    cache.set(t, measured);
    return measured;
  };
}
