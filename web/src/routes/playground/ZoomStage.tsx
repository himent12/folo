/**
 * Interactive zoom and pan viewport (`ZoomStage`) and compact HUD (`ZoomHud`) for single and synchronized Compare
 * Playground viewports: cursor-anchored wheel zoom, drag-to-pan with click slop, double-click zoom/reset, and
 * automatic reset when the displayed image source changes.
 */
import Maximize from '$icons/maximize';
import Minus from '$icons/minus';
import Plus from '$icons/plus';
import { computed, css, effect, onCleanup, onWindow, signal, untrack } from 'fw';
import Button from '$lib/ui/Button';
import { tooltip } from '$lib/ui/tooltip';
import {
  clampPan,
  createZoomState,
  fittedImageRect,
  MAX_ZOOM,
  MIN_ZOOM,
  panToPx,
  pxToNormPan,
  resetZoomState,
  ZOOM_STEP,
  zoomCenter,
  zoomToward,
  type ZoomState,
} from './zoomState';

export { clampPan, createZoomState, MAX_ZOOM, MIN_ZOOM, zoomToward, type ZoomState };

export interface ZoomStageProps {
  /** Changing this key resets zoom and pan back to Fit (e.g. when a new image is loaded). */
  resetKey: string | null;
  imageWidth?: number;
  imageHeight?: number;
  /** Optional external zoom state shared across synchronized Compare A/B panes. */
  zoom?: ZoomState;
  hideHud?: boolean;
  children?: JSX.Element;
}

export interface ZoomHudProps {
  zoom: ZoomState;
  onZoom?: (factor: number) => void;
  onReset?: () => void;
  /** Render above split-overlay layers (`z-index: 5`). */
  elevated?: boolean;
}

const DBLCLICK_ZOOM = 2;
const CLICK_SLOP = 4;
const CLIP_FALLBACK_MS = 220;

/** Compact zoom HUD (`-`, percentage/Fit readout, `+`, Reset) driving a `ZoomState`. */
export function ZoomHud(props: ZoomHudProps) {
  const hud = signal<HTMLDivElement | undefined>(undefined);
  const zoomed = computed(() => props.zoom.z.get() > 1.001);
  const zoomLabel = computed(() => (zoomed.get() ? `${Math.round(props.zoom.z.get() * 100)}%` : 'Fit'));
  let alive = true;
  onCleanup(() => (alive = false));

  /** Keeps keyboard focus inside the zoom HUD when the active zoom button disables at a zoom boundary. */
  function keepFocus(fallback: 'in' | 'out') {
    const box = hud.peek();
    const active = document.activeElement as HTMLElement | null;
    if (!box || !active || !box.contains(active)) return;
    queueMicrotask(() => {
      if (!alive || !box.isConnected) return;
      const now = document.activeElement as HTMLElement | null;
      if (!now || now === document.body || (now === active && (active as HTMLButtonElement).disabled)) {
        box.querySelector<HTMLButtonElement>(`[data-zoom="${fallback}"]:not(:disabled)`)?.focus({ preventScroll: true });
      }
    });
  }

  effect(() => {
    const v = props.zoom.z.get();
    if (v <= 1.001) keepFocus('in');
    else if (v >= MAX_ZOOM - 0.001) keepFocus('out');
  });

  function step(factor: number) {
    if (props.onZoom) props.onZoom(factor);
    else zoomCenter(props.zoom, factor, true);
    const nz = props.zoom.z.peek();
    if (nz <= 1.001) keepFocus('in');
    else if (nz >= MAX_ZOOM - 0.001) keepFocus('out');
  }

  function reset() {
    if (props.onReset) props.onReset();
    else resetZoomState(props.zoom, true);
    keepFocus('in');
  }

  return (
    <div class="zoom-hud" class:elevated={!!props.elevated} ref={hud} role="group" aria-label="Image zoom">
      <span use:tooltip={'Zoom out'}>
        <Button size="sm" variant="ghost" icon={Minus} data-zoom="out" aria-label="Zoom out" disabled={!zoomed.get()} onclick={() => step(1 / ZOOM_STEP)} />
      </span>
      <span class="zoom-tip" use:tooltip={zoomed.get() ? 'Reset zoom (double-click)' : 'Double-click image to zoom'}>
        <button
          type="button"
          class="zoom-pct num"
          disabled={!zoomed.get()}
          aria-label={zoomed.get() ? `Zoom ${Math.round(props.zoom.z.get() * 100)}%, reset to fit` : 'Zoom 100%, fitted'}
          onclick={reset}
        >
          {zoomLabel.get()}
        </button>
      </span>
      <span use:tooltip={'Zoom in'}>
        <Button size="sm" variant="ghost" icon={Plus} data-zoom="in" aria-label="Zoom in" disabled={props.zoom.z.get() >= MAX_ZOOM - 0.001} onclick={() => step(ZOOM_STEP)} />
      </span>
      <span use:tooltip={'Reset zoom (double-click)'}>
        <Button size="sm" variant="ghost" icon={Maximize} aria-label="Reset zoom" disabled={!zoomed.get()} onclick={reset} />
      </span>
    </div>
  );
}

export default function ZoomStage(props: ZoomStageProps) {
  const state = props.zoom ?? createZoomState();
  const { z, nx, ny, glide, clipping } = state;
  const viewport = signal<HTMLDivElement | undefined>(undefined);
  const vw = signal(0);
  const vh = signal(0);
  const panning = signal(false);

  const zoomed = computed(() => z.get() > 1.001);
  const basis = (w: number, h: number) => fittedImageRect(w, h, props.imageWidth, props.imageHeight);
  const canvasStyle = computed(() => {
    const scale = z.get();
    if (scale <= 1.001) return undefined;
    const w = vw.get();
    const h = vh.get();
    const { rw, rh } = basis(w, h);
    return { transform: `translate(${panToPx(nx.get(), rw, w, scale)}px, ${panToPx(ny.get(), rh, h, scale)}px) scale(${scale})` };
  });

  let drag: { id: number; x: number; y: number; startTx: number; startTy: number; moved: boolean; captured: boolean } | null = null;
  let windowDragCleanup: (() => void) | null = null;
  let suppressClick = false;
  let suppressTimer: ReturnType<typeof setTimeout> | undefined;
  let clipTimer: ReturnType<typeof setTimeout> | undefined;
  let canceledPointerId: number | null = null;
  let cancelUpCleanup: (() => void) | null = null;

  const clearSuppress = () => {
    suppressClick = false;
    clearTimeout(suppressTimer);
    suppressTimer = undefined;
  };
  const clearClipTimer = () => {
    clearTimeout(clipTimer);
    clipTimer = undefined;
  };
  const detachWindowDrag = () => {
    windowDragCleanup?.();
    windowDragCleanup = null;
  };
  const clearCanceledPointer = () => {
    canceledPointerId = null;
    cancelUpCleanup?.();
    cancelUpCleanup = null;
  };
  const releaseDragCapture = (pointerId: number) => {
    try { viewport.peek()?.releasePointerCapture?.(pointerId); } catch {}
  };
  const armReturnClip = () => {
    clearClipTimer();
    clipping.set(true);
    clipTimer = setTimeout(() => { clipTimer = undefined; clipping.set(false); }, CLIP_FALLBACK_MS);
  };
  const armClickSuppress = () => {
    clearSuppress();
    suppressClick = true;
    suppressTimer = setTimeout(clearSuppress, 0);
  };

  function cancelDrag(suppressNextUp = false) {
    if (!drag) {
      if (!suppressNextUp) clearCanceledPointer();
      return;
    }
    const { captured, id, moved } = drag;
    drag = null;
    detachWindowDrag();
    panning.set(false);
    if (captured) releaseDragCapture(id);
    clearCanceledPointer();
    if (suppressNextUp && moved) {
      canceledPointerId = id;
      const onUp = (e: PointerEvent) => {
        if (e.pointerId !== canceledPointerId) return;
        clearCanceledPointer();
        if (e.type === 'pointerup') armClickSuppress();
      };
      window.addEventListener('pointerup', onUp, { capture: true });
      window.addEventListener('pointercancel', onUp, { capture: true });
      cancelUpCleanup = () => {
        window.removeEventListener('pointerup', onUp, { capture: true });
        window.removeEventListener('pointercancel', onUp, { capture: true });
      };
    }
  }

  onCleanup(() => {
    clearSuppress();
    clearClipTimer();
    cancelDrag(false);
  });
  onWindow('blur', () => cancelDrag(false));
  const onEscapeCapture = (e: KeyboardEvent) => {
    if (e.key !== 'Escape' || !drag) return;
    cancelDrag(true);
    e.preventDefault();
    e.stopPropagation();
  };
  window.addEventListener('keydown', onEscapeCapture, { capture: true });
  onCleanup(() => window.removeEventListener('keydown', onEscapeCapture, { capture: true }));

  function stageSize() {
    const r = viewport.peek()?.getBoundingClientRect();
    const width = r && r.width > 0 ? r.width : vw.peek();
    const height = r && r.height > 0 ? r.height : vh.peek();
    if (width > 0 && vw.peek() !== width) vw.set(width);
    if (height > 0 && vh.peek() !== height) vh.set(height);
    return { width, height, left: r?.left ?? 0, top: r?.top ?? 0 };
  }

  function setClipForReset(eased: boolean, wasZoomed: boolean) {
    if (eased && wasZoomed) armReturnClip();
    else { clearClipTimer(); clipping.set(false); }
  }

  function reset(eased = true) {
    cancelDrag(true);
    setClipForReset(eased, z.peek() > 1.001);
    resetZoomState(state, eased);
  }

  function zoomAt(factor: number, px?: number, py?: number, eased = true) {
    cancelDrag(true);
    const { width, height } = stageSize();
    const { rw, rh } = basis(width, height);
    const scale = z.peek();
    const next = zoomToward(
      { z: scale, tx: panToPx(nx.peek(), rw, width, scale), ty: panToPx(ny.peek(), rh, height, scale) },
      factor,
      px ?? width / 2,
      py ?? height / 2,
      width,
      height,
    );
    setClipForReset(eased && next.z <= 1.001, scale > 1.001);
    glide.set(eased);
    z.set(next.z);
    nx.set(pxToNormPan(next.tx, rw, width, next.z));
    ny.set(pxToNormPan(next.ty, rh, height, next.z));
  }

  // Track viewport size so pan clamping adapts on window resize.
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

  // Reset zoom and pan whenever a new image source loads (skip initial mount).
  let lastResetKey = untrack(() => props.resetKey);
  effect(() => {
    const next = props.resetKey;
    if (next === lastResetKey) return;
    lastResetKey = next;
    untrack(() => { clearSuppress(); clearCanceledPointer(); reset(false); });
  });

  // Non-passive wheel listener for cursor-anchored zooming without trapping unzoomed downward page scroll.
  effect(() => {
    const el = viewport.get();
    if (!el) return;
    const onwheel = (e: WheelEvent) => {
      if (e.deltaY === 0 || (e.target instanceof Element && e.target.closest('.zoom-hud'))) return;
      if (!e.ctrlKey && z.peek() <= 1.001 && e.deltaY > 0) return;
      e.preventDefault();
      const { left, top, height } = stageSize();
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? Math.max(height, 100) : 1;
      zoomAt(Math.exp(-e.deltaY * unit * (e.ctrlKey ? 0.01 : 0.002)), e.clientX - left, e.clientY - top, false);
    };
    const onClickCapture = (e: MouseEvent) => {
      if (!suppressClick) return;
      clearSuppress();
      e.preventDefault();
      e.stopPropagation();
    };
    el.addEventListener('wheel', onwheel, { passive: false });
    el.addEventListener('click', onClickCapture, true);
    return () => {
      el.removeEventListener('wheel', onwheel);
      el.removeEventListener('click', onClickCapture, true);
    };
  });

  function finishDrag(e: PointerEvent) {
    if (!drag || drag.id !== e.pointerId) return;
    const { moved, captured } = drag;
    drag = null;
    detachWindowDrag();
    panning.set(false);
    if (captured) releaseDragCapture(e.pointerId);
    if (moved) armClickSuppress();
  }

  function onpointerdown(e: PointerEvent) {
    clearCanceledPointer();
    if (drag || e.button !== 0 || z.peek() <= 1.001) return;
    if (e.target instanceof Element && e.target.closest('.zoom-hud, .split-divider, button, a')) return;
    const { width, height } = stageSize();
    const { rw, rh } = basis(width, height);
    const scale = z.peek();
    drag = {
      id: e.pointerId,
      x: e.clientX,
      y: e.clientY,
      startTx: panToPx(nx.peek(), rw, width, scale),
      startTy: panToPx(ny.peek(), rh, height, scale),
      moved: false,
      captured: false,
    };
    detachWindowDrag();
    window.addEventListener('pointerup', finishDrag);
    window.addEventListener('pointercancel', finishDrag);
    windowDragCleanup = () => {
      window.removeEventListener('pointerup', finishDrag);
      window.removeEventListener('pointercancel', finishDrag);
    };
  }

  function onpointermove(e: PointerEvent) {
    if (!drag || drag.id !== e.pointerId) return;
    if (e.pointerType === 'mouse' && (e.buttons & 1) === 0) return finishDrag(e);
    const dx = e.clientX - drag.x;
    const dy = e.clientY - drag.y;
    if (!drag.moved) {
      if (Math.hypot(dx, dy) <= CLICK_SLOP) return;
      drag.moved = true;
      panning.set(true);
      glide.set(false);
      try {
        viewport.peek()?.setPointerCapture?.(e.pointerId);
        drag.captured = true;
      } catch {}
    }
    const { width, height } = stageSize();
    const { rw, rh } = basis(width, height);
    const scale = z.peek();
    nx.set(pxToNormPan(drag.startTx + dx, rw, width, scale));
    ny.set(pxToNormPan(drag.startTy + dy, rh, height, scale));
  }

  function ondblclick(e: MouseEvent) {
    if (e.target instanceof Element && e.target.closest('.zoom-hud, .split-divider, button, a')) return;
    if (z.peek() > 1.001) return reset(true);
    const { left, top } = stageSize();
    zoomAt(DBLCLICK_ZOOM, e.clientX - left, e.clientY - top, true);
  }

  function oncanvastransitionend(e: TransitionEvent) {
    if (e.target === e.currentTarget && e.propertyName === 'transform' && z.peek() <= 1.001) {
      clearClipTimer();
      clipping.set(false);
    }
  }

  return (
    <div
      class="zoom-stage"
      class:zoomed={zoomed.get()}
      class:clip={zoomed.get() || clipping.get()}
      class:panning={panning.get()}
      ref={viewport}
      onpointerdown={onpointerdown}
      onpointermove={onpointermove}
      onpointerup={finishDrag}
      onpointercancel={finishDrag}
      onlostpointercapture={finishDrag}
      ondblclick={ondblclick}
    >
      <div class="zoom-canvas" class:glide={glide.get()} style={canvasStyle.get()} ontransitionend={oncanvastransitionend}>
        {props.children}
      </div>
      {props.hideHud ? null : <ZoomHud zoom={state} onZoom={(f) => zoomAt(f)} onReset={() => reset(true)} />}
    </div>
  );
}

css`
  .zoom-stage { position: relative; isolation: isolate; width: 100%; height: 100%; }
  .zoom-stage.clip { overflow: hidden; }
  .zoom-stage.zoomed { cursor: grab; touch-action: none; }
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
  @media (pointer: coarse) {
    .zoom-pct { height: 44px; }
  }
`;
