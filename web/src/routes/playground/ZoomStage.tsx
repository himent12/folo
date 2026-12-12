/**
 * Interactive zoom and pan viewport (`ZoomStage`), compact HUD (`ZoomHud`), and shared image-space zoom/pan state
 * helpers for single and synchronized Compare Playground viewports.
 */
import Maximize from '$icons/maximize';
import Minus from '$icons/minus';
import Plus from '$icons/plus';
import { computed, css, effect, onCleanup, onWindow, signal, untrack, type Signal } from 'fw';
import Button from '$lib/ui/Button';
import { tooltip } from '$lib/ui/tooltip';

export const MIN_ZOOM = 1, MAX_ZOOM = 8, ZOOM_STEP = 1.5;
const DBLCLICK_ZOOM = 2, CLICK_SLOP = 4, CLIP_FALLBACK_MS = 220;
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

export interface ZoomState {
  z: Signal<number>; nx: Signal<number>; ny: Signal<number>; glide: Signal<boolean>;
  clipping: Signal<boolean>; viewportW: Signal<number>; viewportH: Signal<number>;
}

export const createZoomState = (): ZoomState => ({
  z: signal(1), nx: signal(0), ny: signal(0), glide: signal(false), clipping: signal(false), viewportW: signal(0), viewportH: signal(0),
});

export function fittedImageRect(vw: number, vh: number, imgW?: number, imgH?: number): { ox: number; oy: number; rw: number; rh: number } {
  if (!vw || !vh) return { ox: 0, oy: 0, rw: 0, rh: 0 };
  if (!imgW || !imgH) return { ox: 0, oy: 0, rw: vw, rh: vh };
  const s = Math.min(vw / imgW, vh / imgH), rw = imgW * s, rh = imgH * s;
  return { ox: (vw - rw) / 2, oy: (vh - rh) / 2, rw, rh };
}

export function clampPan(offset: number, size: number, scale: number): number {
  if (!Number.isFinite(offset) || !Number.isFinite(size) || !Number.isFinite(scale) || scale <= 1.001 || size <= 0) return 0;
  const limit = (size * (scale - 1)) / 2;
  return clamp(offset, -limit, limit);
}

export const panToPx = (norm: number, basis: number, viewportSize: number, scale: number): number =>
  !Number.isFinite(norm) || basis <= 0 || viewportSize <= 0 || scale <= 1.001 ? 0 : clampPan(norm * basis, Math.min(basis, viewportSize), scale);

export const pxToNormPan = (px: number, basis: number, viewportSize: number, scale: number): number =>
  !Number.isFinite(px) || basis <= 0 || viewportSize <= 0 || scale <= 1.001 ? 0 : clampPan(px, Math.min(basis, viewportSize), scale) / basis;

/** Map a fraction of the visible image to the divider in the viewport and the cut in a full-resolution export. */
export function splitGeometry(opts: { splitPct: number; viewportW: number; viewportH: number; imgW: number; imgH: number; z: number; nx: number }) {
  const pct = clamp(opts.splitPct, 0, 100), { viewportW: vw, viewportH: vh, imgW, imgH, z, nx } = opts;
  const { rw } = fittedImageRect(vw, vh, imgW, imgH);
  if (rw <= 0 || !imgW || !imgH) return { left: 0, right: 100, divider: pct, imagePct: pct, start: 0, end: 100 };
  const scale = Number.isFinite(z) && z > 1.001 ? z : 1, tx = panToPx(nx, rw, vw, scale);
  const width = rw * scale, origin = (vw - width) / 2 + tx;
  const left = Math.max(0, origin), right = Math.min(vw, origin + width);
  const cut = left + (right - left) * pct / 100;
  const imageX = (x: number) => clamp((x - origin) / width * 100, 0, 100);
  return { left: left / vw * 100, right: right / vw * 100, divider: cut / vw * 100, imagePct: imageX(cut), start: imageX(left), end: imageX(right) };
}

/** Portion of the source image visible under the pan and zoom transform, in percent.
 * Split views further restrict the horizontal extent at their divider. */
export function visibleLabelSlice(zoom: ZoomState, w: number, h: number, split?: readonly [number, number]) {
  const z = zoom.z.get();
  if (z <= 1.001) return split;
  const viewportW = zoom.viewportW.get(), viewportH = zoom.viewportH.get();
  const horizontal = splitGeometry({ viewportW, viewportH, imgW: w, imgH: h, z, nx: zoom.nx.get(), splitPct: 0 });
  const vertical = splitGeometry({ viewportW: viewportH, viewportH: viewportW, imgW: h, imgH: w, z, nx: zoom.ny.get(), splitPct: 0 });
  return [split?.[0] ?? horizontal.start, split?.[1] ?? horizontal.end, vertical.start, vertical.end] as const;
}

/** Move the viewport over the image. Only a focused stage owns the arrow keys. */
export function panWithKeys(e: KeyboardEvent, state: ZoomState, imgW?: number, imgH?: number) {
  if (e.target !== e.currentTarget || e.defaultPrevented || e.ctrlKey || e.altKey || e.metaKey || e.isComposing) return;
  const z = state.z.peek();
  if (z <= 1.001) return;
  const dx = e.key === 'ArrowLeft' ? 1 : e.key === 'ArrowRight' ? -1 : 0;
  const dy = e.key === 'ArrowUp' ? 1 : e.key === 'ArrowDown' ? -1 : 0;
  if (!dx && !dy && e.key !== 'Home') return;
  const { width, height } = (e.currentTarget as HTMLElement).getBoundingClientRect();
  const { rw, rh } = fittedImageRect(width, height, imgW, imgH);
  if (!rw || !rh) return;
  e.preventDefault();
  e.stopPropagation();
  const step = e.shiftKey ? 96 : 32;
  state.glide.set(false);
  state.nx.set(e.key === 'Home' ? 0 : pxToNormPan(panToPx(state.nx.peek(), rw, width, z) + dx * step, rw, width, z));
  state.ny.set(e.key === 'Home' ? 0 : pxToNormPan(panToPx(state.ny.peek(), rh, height, z) + dy * step, rh, height, z));
}

export function zoomToward(current: { z: number; tx: number; ty: number }, factor: number, px: number, py: number, width: number, height: number): { z: number; tx: number; ty: number } {
  const cz = Number.isFinite(current.z) && current.z > 0 ? clamp(current.z, MIN_ZOOM, MAX_ZOOM) : MIN_ZOOM;
  if (!Number.isFinite(factor) || factor <= 0) return { z: cz, tx: clampPan(current.tx, width, cz), ty: clampPan(current.ty, height, cz) };
  const nz = clamp(cz * factor, MIN_ZOOM, MAX_ZOOM);
  if (nz <= 1.001) return { z: 1, tx: 0, ty: 0 };
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0 || !Number.isFinite(px) || !Number.isFinite(py)) return { z: nz, tx: 0, ty: 0 };
  const dx = px - width / 2, dy = py - height / 2;
  const ux = (dx - clampPan(current.tx, width, cz)) / cz, uy = (dy - clampPan(current.ty, height, cz)) / cz;
  return { z: nz, tx: clampPan(dx - ux * nz, width, nz), ty: clampPan(dy - uy * nz, height, nz) };
}

export function resetZoomState(state: ZoomState, eased = true): void {
  state.glide.set(eased); state.z.set(1); state.nx.set(0); state.ny.set(0);
}

export function zoomCenter(state: ZoomState, factor: number, eased = true): void {
  const cz = state.z.peek(), nz = clamp(cz * factor, MIN_ZOOM, MAX_ZOOM);
  if (nz <= 1.001) return resetZoomState(state, eased);
  const ratio = nz / cz;
  state.glide.set(eased); state.z.set(nz); state.nx.set(state.nx.peek() * ratio); state.ny.set(state.ny.peek() * ratio);
}

export interface ZoomStageProps { resetKey: string | null; imageWidth?: number; imageHeight?: number; zoom?: ZoomState; hideHud?: boolean; panLabel?: string | false; children?: JSX.Element }
export interface ZoomHudProps { zoom: ZoomState; onZoom?: (factor: number) => void; onReset?: () => void; elevated?: boolean }

function listenWin<K extends keyof WindowEventMap>(events: K[], fn: (e: WindowEventMap[K]) => void, opts?: AddEventListenerOptions): () => void {
  for (const ev of events) window.addEventListener(ev, fn as EventListener, opts);
  return () => { for (const ev of events) window.removeEventListener(ev, fn as EventListener, opts); };
}

export function ZoomHud(props: ZoomHudProps) {
  const hud = signal<HTMLDivElement | undefined>(undefined);
  const zoomed = computed(() => props.zoom.z.get() > 1.001);
  const zoomLabel = computed(() => (zoomed.get() ? `${Math.round(props.zoom.z.get() * 100)}%` : 'Fit'));
  let alive = true;
  onCleanup(() => (alive = false));

  function keepFocus(fallback: 'in' | 'out') {
    const box = hud.peek(), active = document.activeElement as HTMLElement | null;
    if (!box || !active || !box.contains(active)) return;
    queueMicrotask(() => {
      if (!alive || !box.isConnected) return;
      const now = document.activeElement as HTMLElement | null;
      if (!now || now === document.body || (now === active && (active as HTMLButtonElement).disabled)) {
        box.querySelector<HTMLButtonElement>(`[data-zoom="${fallback}"]:not(:disabled)`)?.focus({ preventScroll: true });
      }
    });
  }

  effect(() => { const v = props.zoom.z.get(); if (v <= 1.001) keepFocus('in'); else if (v >= MAX_ZOOM - 0.001) keepFocus('out'); });

  function step(factor: number) {
    if (props.onZoom) props.onZoom(factor); else zoomCenter(props.zoom, factor, true);
    const nz = props.zoom.z.peek();
    if (nz <= 1.001) keepFocus('in'); else if (nz >= MAX_ZOOM - 0.001) keepFocus('out');
  }
  function reset() { if (props.onReset) props.onReset(); else resetZoomState(props.zoom, true); keepFocus('in'); }

  return (
    <div class="zoom-hud" class:elevated={!!props.elevated} ref={hud} role="group" aria-label="Image zoom">
      <span use:tooltip={'Zoom out'}><Button size="sm" variant="ghost" icon={Minus} data-zoom="out" aria-label="Zoom out" disabled={!zoomed.get()} onclick={() => step(1 / ZOOM_STEP)} /></span>
      <span class="zoom-tip" use:tooltip={zoomed.get() ? 'Reset zoom (double-click)' : 'Double-click image to zoom'}>
        <button type="button" class="zoom-pct num" disabled={!zoomed.get()} aria-label={zoomed.get() ? `Zoom ${Math.round(props.zoom.z.get() * 100)}%, reset to fit` : 'Fit · Zoom 100%'} onclick={reset}>
          {zoomLabel.get()}
        </button>
      </span>
      <span use:tooltip={'Zoom in'}><Button size="sm" variant="ghost" icon={Plus} data-zoom="in" aria-label="Zoom in" disabled={props.zoom.z.get() >= MAX_ZOOM - 0.001} onclick={() => step(ZOOM_STEP)} /></span>
      <span use:tooltip={'Reset zoom (double-click)'}><Button size="sm" variant="ghost" icon={Maximize} aria-label="Reset zoom" disabled={!zoomed.get()} onclick={reset} /></span>
    </div>
  );
}

export default function ZoomStage(props: ZoomStageProps) {
  const state = props.zoom ?? createZoomState(), { z, nx, ny, glide, clipping } = state;
  const viewport = signal<HTMLDivElement | undefined>(undefined), vw = signal(0), vh = signal(0), panning = signal(false);
  const zoomed = computed(() => z.get() > 1.001);
  const basis = (w: number, h: number) => fittedImageRect(w, h, props.imageWidth, props.imageHeight);
  const canvasStyle = computed(() => {
    const scale = z.get();
    if (scale <= 1.001) return undefined;
    const w = vw.get(), h = vh.get(), { rw, rh } = basis(w, h);
    return { transform: `translate(${panToPx(nx.get(), rw, w, scale)}px, ${panToPx(ny.get(), rh, h, scale)}px) scale(${scale})` };
  });

  let drag: { id: number; x: number; y: number; startTx: number; startTy: number; moved: boolean; captured: boolean } | null = null;
  let windowDragCleanup: (() => void) | null = null, cancelUpCleanup: (() => void) | null = null;
  let suppressClick = false, suppressTimer: ReturnType<typeof setTimeout> | undefined, clipTimer: ReturnType<typeof setTimeout> | undefined;
  let canceledPointerId: number | null = null;

  const clearSuppress = () => { suppressClick = false; clearTimeout(suppressTimer); suppressTimer = undefined; };
  const clearClipTimer = () => { clearTimeout(clipTimer); clipTimer = undefined; };
  const detachWindowDrag = () => { windowDragCleanup?.(); windowDragCleanup = null; };
  const clearCanceledPointer = () => { canceledPointerId = null; cancelUpCleanup?.(); cancelUpCleanup = null; };
  const releaseDragCapture = (pointerId: number) => { try { viewport.peek()?.releasePointerCapture?.(pointerId); } catch {} };
  const armReturnClip = () => { clearClipTimer(); clipping.set(true); clipTimer = setTimeout(() => { clipTimer = undefined; clipping.set(false); }, CLIP_FALLBACK_MS); };
  const armClickSuppress = () => { clearSuppress(); suppressClick = true; suppressTimer = setTimeout(clearSuppress, 0); };

  function cancelDrag(suppressNextUp = false) {
    if (!drag) { if (!suppressNextUp) clearCanceledPointer(); return; }
    const { captured, id, moved } = drag;
    drag = null; detachWindowDrag(); panning.set(false);
    if (captured) releaseDragCapture(id);
    clearCanceledPointer();
    if (suppressNextUp && moved) {
      canceledPointerId = id;
      cancelUpCleanup = listenWin(['pointerup', 'pointercancel'], (e) => {
        if (e.pointerId !== canceledPointerId) return;
        clearCanceledPointer();
        if (e.type === 'pointerup') armClickSuppress();
      }, { capture: true });
    }
  }

  onCleanup(() => { clearSuppress(); clearClipTimer(); cancelDrag(false); });
  onWindow('blur', () => cancelDrag(false));
  onCleanup(listenWin(['keydown'], (e) => { if (e.key === 'Escape' && drag) { cancelDrag(true); e.preventDefault(); e.stopPropagation(); } }, { capture: true }));

  function stageSize() {
    const r = viewport.peek()?.getBoundingClientRect();
    const width = r && r.width > 0 ? r.width : vw.peek(), height = r && r.height > 0 ? r.height : vh.peek();
    if (width > 0 && vw.peek() !== width) vw.set(width);
    if (height > 0 && vh.peek() !== height) vh.set(height);
    return { width, height, left: r?.left ?? 0, top: r?.top ?? 0 };
  }

  const setClipForReset = (eased: boolean, wasZoomed: boolean) => { if (eased && wasZoomed) armReturnClip(); else { clearClipTimer(); clipping.set(false); } };

  function reset(eased = true) { cancelDrag(true); setClipForReset(eased, z.peek() > 1.001); resetZoomState(state, eased); }

  function zoomAt(factor: number, px?: number, py?: number, eased = true) {
    cancelDrag(true);
    const { width, height } = stageSize(), { rw, rh } = basis(width, height), scale = z.peek();
    const next = zoomToward({ z: scale, tx: panToPx(nx.peek(), rw, width, scale), ty: panToPx(ny.peek(), rh, height, scale) }, factor, px ?? width / 2, py ?? height / 2, width, height);
    setClipForReset(eased && next.z <= 1.001, scale > 1.001);
    glide.set(eased); z.set(next.z); nx.set(pxToNormPan(next.tx, rw, width, next.z)); ny.set(pxToNormPan(next.ty, rh, height, next.z));
  }

  effect(() => {
    const el = viewport.get();
    if (!el) return;
    const sync = () => {
      const r = el.getBoundingClientRect();
      if (r.width > 0) { vw.set(r.width); state.viewportW.set(r.width); }
      if (r.height > 0) { vh.set(r.height); state.viewportH.set(r.height); }
    };
    sync();
    const ro = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(sync);
    ro?.observe(el);
    return () => ro?.disconnect();
  });

  let lastResetKey = untrack(() => props.resetKey);
  effect(() => {
    const next = props.resetKey;
    if (next === lastResetKey) return;
    lastResetKey = next;
    untrack(() => { clearSuppress(); clearCanceledPointer(); reset(false); });
  });

  effect(() => {
    const el = viewport.get();
    if (!el) return;
    const onwheel = (e: WheelEvent) => {
      if (e.deltaY === 0 || (e.target instanceof Element && e.target.closest('.zoom-hud'))) return;
      if (!e.ctrlKey && z.peek() <= 1.001 && e.deltaY > 0) return;
      e.preventDefault();
      const { left, top, height } = stageSize(), unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? Math.max(height, 100) : 1;
      zoomAt(Math.exp(-e.deltaY * unit * (e.ctrlKey ? 0.01 : 0.002)), e.clientX - left, e.clientY - top, false);
    };
    const onClickCapture = (e: MouseEvent) => { if (!suppressClick) return; clearSuppress(); e.preventDefault(); e.stopPropagation(); };
    el.addEventListener('wheel', onwheel, { passive: false }); el.addEventListener('click', onClickCapture, true);
    return () => { el.removeEventListener('wheel', onwheel); el.removeEventListener('click', onClickCapture, true); };
  });

  function finishDrag(e: PointerEvent) {
    if (!drag || drag.id !== e.pointerId) return;
    const { moved, captured } = drag;
    drag = null; detachWindowDrag(); panning.set(false);
    if (captured) releaseDragCapture(e.pointerId);
    if (moved) armClickSuppress();
  }

  function onpointerdown(e: PointerEvent) {
    clearCanceledPointer();
    if (drag || e.button !== 0 || z.peek() <= 1.001) return;
    if (e.target instanceof Element && e.target.closest('.zoom-hud, .split-divider, button, a')) return;
    const { width, height } = stageSize(), { rw, rh } = basis(width, height), scale = z.peek();
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY, startTx: panToPx(nx.peek(), rw, width, scale), startTy: panToPx(ny.peek(), rh, height, scale), moved: false, captured: false };
    detachWindowDrag();
    windowDragCleanup = listenWin(['pointerup', 'pointercancel'], finishDrag);
  }

  function onpointermove(e: PointerEvent) {
    if (!drag || drag.id !== e.pointerId) return;
    if (e.pointerType === 'mouse' && (e.buttons & 1) === 0) return finishDrag(e);
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (!drag.moved) {
      if (Math.hypot(dx, dy) <= CLICK_SLOP) return;
      drag.moved = true; panning.set(true); glide.set(false);
      try { viewport.peek()?.setPointerCapture?.(e.pointerId); drag.captured = true; } catch {}
    }
    const { width, height } = stageSize(), { rw, rh } = basis(width, height), scale = z.peek();
    nx.set(pxToNormPan(drag.startTx + dx, rw, width, scale)); ny.set(pxToNormPan(drag.startTy + dy, rh, height, scale));
  }

  function ondblclick(e: MouseEvent) {
    if (e.target instanceof Element && e.target.closest('.zoom-hud, .split-divider, button, a')) return;
    if (z.peek() > 1.001) return reset(true);
    const { left, top } = stageSize();
    zoomAt(DBLCLICK_ZOOM, e.clientX - left, e.clientY - top, true);
  }

  function oncanvastransitionend(e: TransitionEvent) {
    if (e.target === e.currentTarget && e.propertyName === 'transform' && z.peek() <= 1.001) { clearClipTimer(); clipping.set(false); }
  }

  return (
    <>
      <div class="zoom-stage" class:zoomed={zoomed.get()} class:clip={zoomed.get() || clipping.get()} class:panning={panning.get()}
        role={props.panLabel === false ? undefined : 'group'} tabindex={zoomed.get() && props.panLabel !== false ? 0 : undefined}
        aria-label={props.panLabel === false ? undefined : props.panLabel ?? 'Image viewport'}
        aria-description={zoomed.get() && props.panLabel !== false ? 'Arrow keys pan, Shift moves farther, Home centers the image.' : undefined}
        onkeydown={(e) => { if (props.panLabel !== false && !drag) { stageSize(); panWithKeys(e, state, props.imageWidth, props.imageHeight); } }}
        ref={viewport} onpointerdown={onpointerdown} onpointermove={onpointermove} onpointerup={finishDrag} onpointercancel={finishDrag} onlostpointercapture={finishDrag} ondblclick={ondblclick}>
        <div class="zoom-canvas" class:glide={glide.get()} style={canvasStyle.get()} ontransitionend={oncanvastransitionend}>{props.children}</div>
      </div>
      {props.hideHud ? null : (
        <div class="zoom-tools">
          {props.imageWidth && props.imageHeight ? <span class="pixels num">{props.imageWidth}×{props.imageHeight} px</span> : null}
          <ZoomHud zoom={state} onZoom={(f) => zoomAt(f)} onReset={() => reset(true)} />
        </div>
      )}
    </>
  );
}

css`
  .zoom-stage { position: relative; isolation: isolate; width: 100%; height: 100%; }
  .zoom-tools { display: contents; }
  .pixels { display: none; }
  .zoom-stage.clip { overflow: hidden; }
  .zoom-stage.zoomed { cursor: grab; touch-action: none; }
  .zoom-stage:focus-visible::after { content: ''; position: absolute; inset: 0; z-index: 2; border: 2px solid var(--focus); box-shadow: inset 0 0 0 1px var(--bg-inset); pointer-events: none; }
  .zoom-stage.panning { cursor: grabbing; user-select: none; }
  .zoom-canvas { position: relative; z-index: 0; isolation: isolate; width: 100%; height: 100%; transform-origin: center center; }
  .zoom-canvas.glide { transition: transform var(--dur-fast) var(--ease-out); }
  @media (prefers-reduced-motion: reduce) {
    .zoom-canvas.glide { transition: none; }
  }
  .zoom-hud {
    position: absolute; right: var(--space-2); bottom: var(--space-2); z-index: 2;
    display: inline-flex; align-items: center; gap: 2px; padding: 2px;
    border-radius: var(--radius-md); background: color-mix(in srgb, var(--bg-overlay) 92%, transparent);
    border: 1px solid var(--line-default); box-shadow: var(--shadow-md);
  }
  .zoom-hud.elevated { z-index: 5; }
  .zoom-hud > span { display: inline-flex; }
  .zoom-pct {
    min-width: 44px; height: var(--control-sm); padding: 0 var(--space-1); border-radius: var(--radius-sm);
    font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary);
    text-align: center; cursor: pointer;
    transition: background-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard);
  }
  .zoom-pct:hover:not(:disabled) { background: var(--bg-hover); color: var(--text-primary); }
  .zoom-pct:disabled { cursor: default; color: var(--text-tertiary); }
  @media (max-width: 767px) {
    .zoom-tools {
      display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); padding: var(--space-1) var(--space-2);
      background: var(--bg-panel); border-top: 1px solid var(--line-subtle);
    }
    .zoom-tools .zoom-hud { position: static; margin-left: auto; box-shadow: none; }
    .pixels { display: block; color: var(--text-secondary); font-size: var(--type-sm-size); }
  }
  @media (pointer: coarse) {
    .zoom-pct { height: 44px; }
  }
`;
