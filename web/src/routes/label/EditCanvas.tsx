/** Pointer canvas for drawing, moving, and resizing bounding boxes on one image in the labeling editor. */
import { bindable, computed, css, effect, Index, onCleanup, onWindow, signal } from 'fw';
import type { Box, LabelImage } from '$lib/api/types';
import DatasetImage from '$lib/detect/DatasetImage';
import { dragTo, fit, grab, HANDLE_REACH, HANDLE_REACH_TOUCH, HANDLES, handleAt, isClick, settle, toImage, toScreen, type Drag } from './boxEdit';

export interface EditCanvasProps {
  jobId: string;
  img: LabelImage;
  classes: readonly string[];
  boxes: Box[];
  selected?: number | null;
  hovered: number | null;
  cls: number;
  disabled: boolean;
  onchange: (boxes: Box[]) => void;
  scale?: number;
}

export default function EditCanvas(props: EditCanvasProps) {
  const selected = bindable(props, 'selected');
  const scale = bindable(props, 'scale', 0);
  const cw = signal(0);
  const ch = signal(0);
  let el: HTMLDivElement | undefined;
  const drag = signal<Drag | null>(null);
  const shown = signal<Box | null>(null);
  let press: [number, number] = [0, 0];
  let dragged = false;
  let pressedOn: Box[] = [];
  let pressedImgId: string | null = null;
  let activePointerId: number | null = null;

  function cancelDrag() {
    if (activePointerId !== null) {
      const id = activePointerId;
      activePointerId = null;
      try { el?.releasePointerCapture?.(id); } catch { /* already released */ }
    }
    drag.set(null);
    shown.set(null);
  }

  effect(() => {
    const boxes = props.boxes;
    const imgId = props.img.id;
    const off = props.disabled;
    if (drag.peek() && (off || boxes !== pressedOn || imgId !== pressedImgId)) cancelDrag();
  });
  onCleanup(cancelDrag);
  onWindow('blur', cancelDrag);
  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key !== 'Escape' || !drag.peek()) return;
    cancelDrag();
    e.preventDefault();
    e.stopPropagation();
  };
  window.addEventListener('keydown', onKeyDown, { capture: true });
  onCleanup(() => window.removeEventListener('keydown', onKeyDown, { capture: true }));

  const place = computed(() => (cw.get() > 0 && ch.get() > 0 && props.img.width > 0 && props.img.height > 0 ? fit(props.img.width, props.img.height, cw.get(), ch.get()) : null));
  effect(() => { scale.set(place.get()?.s ?? 0); });

  const view = computed(() => {
    const d = drag.get();
    const s = shown.get();
    if (!d || !s) return props.boxes;
    if (d.grip.kind === 'draw') return [...props.boxes, s];
    const i = d.grip.index;
    return props.boxes.map((b, k) => (k === i ? s : b));
  });
  const active = computed(() => (drag.get()?.grip.kind === 'draw' && shown.get() ? props.boxes.length : (selected.get() ?? null)));
  const handles = computed(() => {
    const a = active.get();
    const b = a === null ? undefined : view.get()[a];
    const p = place.get();
    return !b || !p || props.disabled ? [] : HANDLES.map((h) => toScreen(p, ...handleAt(b, h)));
  });

  function point(e: PointerEvent): [number, number] | null {
    const p = place.peek();
    if (!p || !el) return null;
    const r = el.getBoundingClientRect();
    return toImage(p, e.clientX - r.left, e.clientY - r.top);
  }

  function onpointerdown(e: PointerEvent) {
    const p = place.peek();
    if (props.disabled || !p || e.button !== 0 || activePointerId !== null) return;
    const pt = point(e);
    if (!pt) return;
    e.preventDefault();
    const dialog = el!.closest('dialog');
    if (dialog && document.activeElement !== dialog && dialog.contains(document.activeElement)) dialog.focus();
    activePointerId = e.pointerId;
    try { el!.setPointerCapture?.(e.pointerId); } catch { /* synthetic test pointer */ }
    press = [e.clientX, e.clientY];
    dragged = false;
    pressedOn = props.boxes;
    pressedImgId = props.img.id;
    const [x, y] = pt;
    const reach = (e.pointerType === 'touch' ? HANDLE_REACH_TOUCH : HANDLE_REACH) / p.s;
    const boxes = props.boxes;
    const grip = grab(boxes, selected.peek() ?? null, x, y, reach);
    if (grip.kind !== 'draw') selected.set(grip.index);
    const d: Drag = { grip, from: [x, y], start: grip.kind === 'draw' ? null : (boxes[grip.index] ?? null), cls: props.cls };
    drag.set(d);
    shown.set(dragTo(d, x, y, props.img.width, props.img.height));
  }

  function onpointermove(e: PointerEvent) {
    const d = drag.peek();
    if (!d || activePointerId !== e.pointerId) return;
    if (e.pointerType === 'mouse' && (e.buttons & 1) === 0) return void cancelDrag();
    const pt = point(e);
    if (!pt) return;
    dragged ||= !isClick(press, [e.clientX, e.clientY]);
    shown.set(dragTo(d, pt[0], pt[1], props.img.width, props.img.height));
  }

  function onpointerup(e: PointerEvent) {
    const d = drag.peek();
    const s = shown.peek();
    if (!d || !s || activePointerId !== e.pointerId) return;
    const boxes = props.boxes;
    if (boxes !== pressedOn || props.img.id !== pressedImgId) return void cancelDrag();
    const r = settle(boxes, d, s, !dragged);
    const moved = r.boxes.length !== boxes.length || r.boxes.some((b, i) => b !== boxes[i]);
    selected.set(r.selected);
    cancelDrag();
    if (moved) props.onchange(r.boxes);
  }

  const onpointerabort = (e: PointerEvent) => { if (activePointerId === e.pointerId) cancelDrag(); };

  return (
    <div
      class="canvas"
      class:off={props.disabled}
      bind:clientWidth={cw}
      bind:clientHeight={ch}
      ref={(e) => (el = e)}
      onpointerdown={onpointerdown}
      onpointermove={onpointermove}
      onpointerup={onpointerup}
      onpointercancel={onpointerabort}
      onlostpointercapture={onpointerabort}
    >
      <DatasetImage
        jobId={props.jobId} imageId={props.img.id} width={props.img.width} height={props.img.height}
        boxes={view.get()} classes={props.classes} scores={false}
        active={props.hovered} selected={active.get()} alt={props.img.file}
      />
      <div class="hit">
        <Index each={handles.get()}>{(h) => <span class="grip" style:left={`${h()[0]}px`} style:top={`${h()[1]}px`}></span>}</Index>
      </div>
    </div>
  );
}

css`
  .canvas { position: relative; width: 100%; height: 100%; min-height: 0; border-radius: var(--radius-md); background: var(--bg-inset); overflow: hidden; cursor: crosshair; touch-action: none; }
  .canvas.off { cursor: default; }
  .hit { position: absolute; inset: 0; }
  .grip { position: absolute; width: 8px; height: 8px; margin: -4px 0 0 -4px; border-radius: 2px; background: var(--accent-solid); box-shadow: 0 0 0 1px var(--class-halo); pointer-events: none; }
  @media (pointer: coarse) {
    .grip { width: 12px; height: 12px; margin: -6px 0 0 -6px; }
  }
`;
