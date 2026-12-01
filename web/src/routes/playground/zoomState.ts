// Shared zoom/pan state and coordinate helpers for single and synchronized Compare Playground viewports.
import { signal, type Signal } from 'fw';

export const MIN_ZOOM = 1;
export const MAX_ZOOM = 8;
export const ZOOM_STEP = 1.5;

export interface ZoomState {
  z: Signal<number>;
  nx: Signal<number>;
  ny: Signal<number>;
  glide: Signal<boolean>;
  clipping: Signal<boolean>;
  viewportW: Signal<number>;
  viewportH: Signal<number>;
}

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

export const createZoomState = (): ZoomState => ({
  z: signal(1),
  nx: signal(0),
  ny: signal(0),
  glide: signal(false),
  clipping: signal(false),
  viewportW: signal(0),
  viewportH: signal(0),
});

/** Computes the contained (letterboxed) image rectangle inside a viewport `(vw, vh)`. */
export function fittedImageRect(vw: number, vh: number, imgW?: number, imgH?: number): { ox: number; oy: number; rw: number; rh: number } {
  if (!vw || !vh) return { ox: 0, oy: 0, rw: 0, rh: 0 };
  if (!imgW || !imgH) return { ox: 0, oy: 0, rw: vw, rh: vh };
  const s = Math.min(vw / imgW, vh / imgH);
  const rw = imgW * s;
  const rh = imgH * s;
  return { ox: (vw - rw) / 2, oy: (vh - rh) / 2, rw, rh };
}

/** Clamps a center-relative pixel pan offset so the zoomed canvas never pulls away from the stage edge. */
export function clampPan(offset: number, size: number, scale: number): number {
  if (!Number.isFinite(offset) || !Number.isFinite(size) || !Number.isFinite(scale) || scale <= 1.001 || size <= 0) return 0;
  const limit = (size * (scale - 1)) / 2;
  return clamp(offset, -limit, limit);
}

export const panToPx = (norm: number, basis: number, viewportSize: number, scale: number): number =>
  !Number.isFinite(norm) || basis <= 0 || viewportSize <= 0 || scale <= 1.001 ? 0 : clampPan(norm * basis, viewportSize, scale);

export const pxToNormPan = (px: number, basis: number, viewportSize: number, scale: number): number =>
  !Number.isFinite(px) || basis <= 0 || viewportSize <= 0 || scale <= 1.001 ? 0 : clampPan(px, viewportSize, scale) / basis;

/** Converts a live Split-overlay viewport percentage (0..100) into the exact image-space split percentage (0..100). */
export function viewportSplitToImagePct(opts: {
  splitPct: number;
  viewportW: number;
  viewportH: number;
  imgW: number;
  imgH: number;
  z: number;
  nx: number;
}): number {
  const pct = clamp(opts.splitPct, 0, 100);
  const { viewportW: vw, viewportH: vh, imgW, imgH, z, nx } = opts;
  if (!vw || !vh || !imgW || !imgH) return pct;
  const { ox, rw } = fittedImageRect(vw, vh, imgW, imgH);
  if (rw <= 0) return pct;
  const scale = Number.isFinite(z) && z > 1.001 ? z : 1;
  const tx = panToPx(nx, rw, vw, scale);
  const canvasX = vw / 2 + ((pct / 100) * vw - vw / 2 - tx) / scale;
  return clamp(((canvasX - ox) / rw) * 100, 0, 100);
}

/** Computes the next (scale, tx, ty) when zooming around a viewport-local point `(px, py)`. */
export function zoomToward(
  current: { z: number; tx: number; ty: number },
  factor: number,
  px: number,
  py: number,
  width: number,
  height: number,
): { z: number; tx: number; ty: number } {
  const cz = Number.isFinite(current.z) && current.z > 0 ? clamp(current.z, MIN_ZOOM, MAX_ZOOM) : MIN_ZOOM;
  if (!Number.isFinite(factor) || factor <= 0) return { z: cz, tx: clampPan(current.tx, width, cz), ty: clampPan(current.ty, height, cz) };
  const nz = clamp(cz * factor, MIN_ZOOM, MAX_ZOOM);
  if (nz <= 1.001) return { z: 1, tx: 0, ty: 0 };
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0 || !Number.isFinite(px) || !Number.isFinite(py)) {
    return { z: nz, tx: 0, ty: 0 };
  }
  const dx = px - width / 2;
  const dy = py - height / 2;
  const ux = (dx - clampPan(current.tx, width, cz)) / cz;
  const uy = (dy - clampPan(current.ty, height, cz)) / cz;
  return { z: nz, tx: clampPan(dx - ux * nz, width, nz), ty: clampPan(dy - uy * nz, height, nz) };
}

/** Zooms a shared `ZoomState` around its viewport center by `factor`. */
export function zoomCenter(state: ZoomState, factor: number, eased = true): void {
  const cz = state.z.peek();
  const nz = clamp(cz * factor, MIN_ZOOM, MAX_ZOOM);
  if (nz <= 1.001) return resetZoomState(state, eased);
  const ratio = nz / cz;
  state.glide.set(eased);
  state.z.set(nz);
  state.nx.set(state.nx.peek() * ratio);
  state.ny.set(state.ny.peek() * ratio);
}

/** Resets a shared `ZoomState` back to Fit (100%, centered). */
export function resetZoomState(state: ZoomState, eased = true): void {
  state.glide.set(eased);
  state.z.set(1);
  state.nx.set(0);
  state.ny.set(0);
}
