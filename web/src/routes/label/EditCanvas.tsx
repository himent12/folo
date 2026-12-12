/** Labeling editor geometry/history helpers, pointer `EditCanvas`, and quick class/shortcut `EditorHints`. */
import { bindable, computed, css, effect, For, Index, onCleanup, onWindow, signal } from 'fw';
import type { Box, LabelImage } from '$lib/api/types';
import { classInk } from '$lib/design/classInk';
import DatasetImage from '$lib/detect/DatasetImage';
import { fadeScroll } from '$lib/ui/fadeScroll';
import Kbd from '$lib/ui/Kbd';

// ---------- Geometry, editing, history, and navigation helpers ----------
export const MIN_SIDE = 2;
export const HANDLE_REACH = 8;
export const HANDLE_REACH_TOUCH = 16;
export const CLICK_SLOP = 4;
export const HISTORY_MAX = 200;

export const isClick = (a: readonly [number, number], b: readonly [number, number]) =>
  Math.max(Math.abs(b[0] - a[0]), Math.abs(b[1] - a[1])) < CLICK_SLOP;

export interface Placement { s: number; ox: number; oy: number; }
export function fit(width: number, height: number, cw: number, ch: number): Placement {
  if (![width, height, cw, ch].every((v) => Number.isFinite(v) && v > 0)) return { s: 0, ox: 0, oy: 0 };
  const s = Math.min(cw / width, ch / height);
  return { s, ox: (cw - width * s) / 2, oy: (ch - height * s) / 2 };
}
export const toImage = (p: Placement, x: number, y: number): [number, number] =>
  !Number.isFinite(p.s) || p.s <= 0 ? [0, 0] : [(x - p.ox) / p.s, (y - p.oy) / p.s];
export const toScreen = (p: Placement, x: number, y: number): [number, number] => [p.ox + x * p.s, p.oy + y * p.s];

export type Handle = 'nw' | 'n' | 'ne' | 'e' | 'se' | 's' | 'sw' | 'w';
export const HANDLES: readonly Handle[] = ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w'];
export const handleAt = (b: Box, h: Handle): [number, number] => [
  h.includes('w') ? b.x1 : h.includes('e') ? b.x2 : (b.x1 + b.x2) / 2,
  h.includes('n') ? b.y1 : h.includes('s') ? b.y2 : (b.y1 + b.y2) / 2,
];

export type Grip = { kind: 'resize'; index: number; handle: Handle } | { kind: 'move'; index: number } | { kind: 'draw' };
export function grab(boxes: readonly Box[], selected: number | null, x: number, y: number, reach: number): Grip {
  const sel = selected === null ? undefined : boxes[selected];
  // Keep the middle half draggable at any zoom. Only shrink the inward
  // reach of the handles, preserving the full target on the outside.
  const interior = sel && Math.abs(x - (sel.x1 + sel.x2) / 2) < (sel.x2 - sel.x1) / 4
    && Math.abs(y - (sel.y1 + sel.y2) / 2) < (sel.y2 - sel.y1) / 4;
  if (sel && selected !== null && !interior) {
    let best: { handle: Handle; d: number } | null = null;
    for (const handle of HANDLES) {
      const [hx, hy] = handleAt(sel, handle), d = Math.max(Math.abs(hx - x), Math.abs(hy - y));
      if (d <= reach && (!best || d < best.d)) best = { handle, d };
    }
    if (best) return { kind: 'resize', index: selected, handle: best.handle };
  }
  let hit = -1, area = Infinity;
  boxes.forEach((b, i) => {
    const a = (b.x2 - b.x1) * (b.y2 - b.y1);
    if (x >= b.x1 && x <= b.x2 && y >= b.y1 && y <= b.y2 && a < area) [hit, area] = [i, a];
  });
  return hit >= 0 ? { kind: 'move', index: hit } : { kind: 'draw' };
}

const clamp = (v: number, hi: number) => Math.max(0, Math.min(hi, v));
export const clampBox = (b: Box, width: number, height: number): Box => ({
  class: b.class, x1: clamp(Math.min(b.x1, b.x2), width), y1: clamp(Math.min(b.y1, b.y2), height),
  x2: clamp(Math.max(b.x1, b.x2), width), y2: clamp(Math.max(b.y1, b.y2), height),
});
export const tooSmall = (b: Box) => b.x2 - b.x1 < MIN_SIDE || b.y2 - b.y1 < MIN_SIDE;

export interface Drag { grip: Grip; from: [number, number]; start: Box | null; cls: number; }
export function dragTo(d: Drag, x: number, y: number, width: number, height: number): Box {
  const [fx, fy] = d.from;
  if (d.grip.kind === 'draw' || !d.start) return clampBox({ class: d.cls, x1: fx, y1: fy, x2: x, y2: y }, width, height);
  const b = d.start;
  if (d.grip.kind === 'move') return nudge(b, x - fx, y - fy, width, height);
  const h = d.grip.handle, dx = x - fx, dy = y - fy;
  return clampBox({
    class: b.class, x1: h.includes('w') ? b.x1 + dx : b.x1, x2: h.includes('e') ? b.x2 + dx : b.x2,
    y1: h.includes('n') ? b.y1 + dy : b.y1, y2: h.includes('s') ? b.y2 + dy : b.y2,
  }, width, height);
}

export function settle(boxes: readonly Box[], d: Drag, shown: Box, click = false): { boxes: Box[]; selected: number | null } {
  if (d.grip.kind === 'draw') return click || tooSmall(shown) ? { boxes: [...boxes], selected: null } : { boxes: [...boxes, shown], selected: boxes.length };
  const i = d.grip.index;
  if (click || tooSmall(shown)) return { boxes: [...boxes], selected: i };
  return { boxes: boxes.map((b, k) => (k === i ? shown : b)), selected: i };
}

export function newBox(width: number, height: number, cls: number): Box {
  const short = Math.max(0, Math.min(width, height)), side = Math.min(short, Math.max(MIN_SIDE, Math.round(short / 4)));
  const x1 = Math.max(0, Math.round((width - side) / 2)), y1 = Math.max(0, Math.round((height - side) / 2));
  return { class: cls, x1, y1, x2: x1 + side, y2: y1 + side };
}
export function nudge(b: Box, dx: number, dy: number, width: number, height: number): Box {
  const c = clampBox(b, width, height), w = c.x2 - c.x1, h = c.y2 - c.y1;
  const x1 = clamp(c.x1 + dx, width - w), y1 = clamp(c.y1 + dy, height - h);
  return { class: b.class, x1, y1, x2: x1 + w, y2: y1 + h };
}
export function stretch(b: Box, dw: number, dh: number, width: number, height: number): Box {
  const x1 = clamp(b.x1, width), y1 = clamp(b.y1, height);
  return { class: b.class, x1, y1, x2: Math.min(width, Math.max(x1 + MIN_SIDE, b.x2 + dw)), y2: Math.min(height, Math.max(y1 + MIN_SIDE, b.y2 + dh)) };
}
export const sameBox = (a: Box, b: Box): boolean => a.class === b.class && a.x1 === b.x1 && a.y1 === b.y1 && a.x2 === b.x2 && a.y2 === b.y2;
export const sameBoxes = (a: readonly Box[], b: readonly Box[]): boolean => a.length === b.length && a.every((x, i) => sameBox(x, b[i]!));
export function duplicateBox(b: Box, width: number, height: number): Box {
  const c = clampBox(b, width, height), step = Math.max(8, Math.round(Math.min(width, height) * 0.02));
  const dx = c.x2 + step <= width ? step : c.x1 - step >= 0 ? -step : Math.max(0, width - c.x2);
  const dy = c.y2 + step <= height ? step : c.y1 - step >= 0 ? -step : Math.max(0, height - c.y2);
  return tidy(nudge(c, dx, dy, width, height));
}
export function adaptBoxesToImage(
  boxes: readonly Box[], fromWidth: number, fromHeight: number, toWidth: number, toHeight: number, classCount: number,
): Box[] {
  if (toWidth <= 0 || toHeight <= 0 || classCount <= 0) return [];
  const sx = fromWidth > 0 && fromWidth !== toWidth ? toWidth / fromWidth : 1;
  const sy = fromHeight > 0 && fromHeight !== toHeight ? toHeight / fromHeight : 1;
  const out: Box[] = [];
  for (const b of boxes) {
    if (!Number.isInteger(b.class) || b.class < 0 || b.class >= classCount) continue;
    const scaled = tidy(clampBox({ class: b.class, x1: b.x1 * sx, y1: b.y1 * sy, x2: b.x2 * sx, y2: b.y2 * sy }, toWidth, toHeight));
    if (!tooSmall(scaled)) out.push(scaled);
  }
  return out;
}
export function tidy(b: Box): Box {
  const r = (v: number) => Math.round(v * 10) / 10;
  return { class: b.class, x1: r(b.x1), y1: r(b.y1), x2: r(b.x2), y2: r(b.y2) };
}

/** Per-image undo/redo stack (up to `HISTORY_MAX` steps); consecutive edits of the same non-null `kind` coalesce. */
export class History<T> {
  past: T[] = [];
  future: T[] = [];
  #last: string | null = null;
  record(before: T, kind: string | null = null) {
    if (kind === null || kind !== this.#last) { this.past.push(before); if (this.past.length > HISTORY_MAX) this.past.shift(); }
    this.future = []; this.#last = kind;
  }
  undo(current: T): T | undefined {
    const prev = this.past.pop();
    if (prev === undefined) return undefined;
    this.future.push(current); this.#last = null; return prev;
  }
  redo(current: T): T | undefined {
    const next = this.future.pop();
    if (next === undefined) return undefined;
    this.past.push(current); this.#last = null; return next;
  }
  seal() { this.#last = null; }
  clear() { this.past = []; this.future = []; this.#last = null; }
}

function nextMatching(images: readonly LabelImage[], fromId: string, pred: (x: LabelImage) => boolean): string | null {
  const i = images.findIndex((x) => x.id === fromId);
  const ring = i < 0 ? images : [...images.slice(i + 1), ...images.slice(0, i)];
  return ring.find((x) => x.id !== fromId && pred(x))?.id ?? null;
}
export const nextToReview = (images: readonly LabelImage[], fromId: string) => nextMatching(images, fromId, (x) => x.status === 'labeled' && !x.reviewed);
export const nextUnlabeled = (images: readonly LabelImage[], fromId: string) => nextMatching(images, fromId, (x) => x.status === 'pending' || x.status === 'failed');
export function previousLabeledImage(all: readonly LabelImage[], visible: readonly LabelImage[], currentId: string): LabelImage | null {
  const before = (list: readonly LabelImage[]) => {
    const idx = list.findIndex((x) => x.id === currentId);
    for (let i = idx - 1; i >= 0; i--) if (list[i]!.boxes.length > 0) return list[i]!;
    return null;
  };
  return before(visible) ?? before(all);
}
export function copyPrevTooltip(prev: LabelImage | null, locked: boolean): { text: string; keys?: string } {
  if (locked) return { text: 'Copy previous unavailable while the agent is labeling' };
  if (!prev) return { text: 'No previous image has boxes to copy', keys: 'P' };
  const n = prev.boxes.length;
  return { text: `Copy ${n} ${n === 1 ? 'box' : 'boxes'} from ${prev.file}`, keys: 'P' };
}
export const boxDimensions = (b: Box): string => `${Math.round(b.x2 - b.x1)}×${Math.round(b.y2 - b.y1)}`;
export function historyTooltip(kind: 'undo' | 'redo', count: number, locked: boolean): { text: string; keys?: string } {
  const label = kind === 'undo' ? 'Undo' : 'Redo';
  if (locked) return { text: `${label} unavailable while the agent is labeling` };
  const keys = kind === 'undo' ? 'Mod+Z' : 'Mod+Shift+Z';
  return count > 0 ? { text: `${label} (${count} ${count === 1 ? 'step' : 'steps'})`, keys } : { text: `Nothing to ${kind}`, keys };
}

// ---------- EditCanvas ----------
export interface EditCanvasProps {
  jobId: string; img: LabelImage; classes: readonly string[]; boxes: Box[];
  selected?: number | null; hovered: number | null; cls: number; disabled: boolean;
  /** Touch can scroll and tap to select until the user explicitly enables drawing. */
  touchEdit?: boolean;
  onready?: (id: string, ready: boolean) => void;
  onretryfocus?: () => void;
  onchange: (boxes: Box[]) => void;
}

export default function EditCanvas(props: EditCanvasProps) {
  const selected = bindable(props, 'selected');
  // Live labels can be replaced on every event. Keep the decoded pixels until their IDs change.
  const jobId = computed(() => props.jobId), imageId = computed(() => props.img.id);
  const precisePointer = signal(false);
  const cw = signal(0), ch = signal(0);
  let el: HTMLDivElement | undefined;
  const drag = signal<Drag | null>(null), shown = signal<Box | null>(null);
  let press: [number, number] = [0, 0], dragged = false, pressedOn: Box[] = [], pressedImgId: string | null = null, activePointerId: number | null = null;

  let selecting = false;
  function cancelDrag() {
    selecting = false;
    if (activePointerId !== null) {
      const id = activePointerId; activePointerId = null;
      try { el?.releasePointerCapture?.(id); } catch { /* already released */ }
    }
    drag.set(null); shown.set(null);
  }
  effect(() => {
    const boxes = props.boxes, imgId = props.img.id, off = props.disabled;
    const edit = props.touchEdit;
    if (activePointerId !== null && (off || boxes !== pressedOn || imgId !== pressedImgId || (selecting && edit))) cancelDrag();
  });
  onCleanup(cancelDrag);
  onWindow('blur', cancelDrag);
  const onKeyDown = (e: KeyboardEvent) => { if (e.key === 'Escape' && drag.peek()) { cancelDrag(); e.preventDefault(); e.stopPropagation(); } };
  window.addEventListener('keydown', onKeyDown, { capture: true });
  onCleanup(() => window.removeEventListener('keydown', onKeyDown, { capture: true }));

  const place = computed(() => (cw.get() > 0 && ch.get() > 0 && props.img.width > 0 && props.img.height > 0 ? fit(props.img.width, props.img.height, cw.get(), ch.get()) : null));
  const view = computed(() => {
    const d = drag.get(), s = shown.get();
    if (!d || !s) return props.boxes;
    const g = d.grip;
    return g.kind === 'draw' ? [...props.boxes, s] : props.boxes.map((b, k) => (k === g.index ? s : b));
  });
  const active = computed(() => (drag.get()?.grip.kind === 'draw' && shown.get() ? props.boxes.length : (selected.get() ?? null)));
  const handles = computed(() => {
    const a = active.get(), b = a === null ? undefined : view.get()[a], p = place.get();
    return !b || !p || props.disabled || (props.touchEdit === false && !precisePointer.get()) ? [] : HANDLES.map((h) => toScreen(p, ...handleAt(b, h)));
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
    press = [e.clientX, e.clientY]; dragged = false; pressedOn = props.boxes; pressedImgId = props.img.id;
    activePointerId = e.pointerId;
    // In browse mode let the browser take the gesture for scrolling or pinching.
    // Commit only a stationary tap on pointerup, never a drag or a canceled swipe.
    precisePointer.set(e.pointerType === 'mouse' || e.pointerType === 'pen');
    selecting = e.pointerType === 'touch' && props.touchEdit === false;
    if (selecting) return;
    e.preventDefault();
    const dialog = el!.closest('dialog');
    if (dialog && document.activeElement !== dialog && dialog.contains(document.activeElement)) dialog.focus();
    try { el!.setPointerCapture?.(e.pointerId); } catch { /* synthetic test pointer */ }
    const [x, y] = pt, reach = (e.pointerType === 'touch' ? HANDLE_REACH_TOUCH : HANDLE_REACH) / p.s, boxes = props.boxes;
    const grip = grab(boxes, selected.peek() ?? null, x, y, reach);
    if (grip.kind !== 'draw') selected.set(grip.index);
    const d: Drag = { grip, from: [x, y], start: grip.kind === 'draw' ? null : (boxes[grip.index] ?? null), cls: props.cls };
    drag.set(d); shown.set(dragTo(d, x, y, props.img.width, props.img.height));
  }
  function onpointermove(e: PointerEvent) {
    if (activePointerId === null && props.touchEdit === false) {
      precisePointer.set(e.pointerType === 'mouse' || e.pointerType === 'pen');
    }
    if (activePointerId !== e.pointerId) return;
    dragged ||= !isClick(press, [e.clientX, e.clientY]);
    const d = drag.peek();
    if (!d) return;
    if (e.pointerType === 'mouse' && (e.buttons & 1) === 0) return void cancelDrag();
    const pt = point(e);
    if (!pt) return;
    shown.set(dragTo(d, pt[0], pt[1], props.img.width, props.img.height));
  }
  function onpointerup(e: PointerEvent) {
    if (selecting && activePointerId === e.pointerId) {
      const pt = point(e);
      if (pt && !dragged && isClick(press, [e.clientX, e.clientY]) && props.boxes === pressedOn && props.img.id === pressedImgId && !props.disabled) {
        const hit = grab(props.boxes, null, ...pt, 0);
        selected.set(hit.kind === 'draw' ? null : hit.index);
      }
      return void cancelDrag();
    }
    const d = drag.peek(), s = shown.peek();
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
      class="canvas" class:off={props.disabled} class:browse={props.touchEdit === false || props.disabled} class:editing={!!props.touchEdit && !props.disabled} bind:clientWidth={cw} bind:clientHeight={ch} ref={(e) => (el = e)}
      onpointerdown={onpointerdown} onpointermove={onpointermove} onpointerup={onpointerup}
      onpointercancel={onpointerabort} onlostpointercapture={onpointerabort}
    >
      <DatasetImage
        onready={props.onready} onretryfocus={props.onretryfocus} jobId={jobId.get()} imageId={imageId.get()} width={props.img.width} height={props.img.height}
        boxes={view.get()} classes={props.classes} scores={false}
        active={props.hovered} selected={active.get()} alt={props.img.file}
      />
      <div class="hit"><Index each={handles.get()}>{(h) => <span class="grip" style:left={`${h()[0]}px`} style:top={`${h()[1]}px`}></span>}</Index></div>
    </div>
  );
}

// ---------- EditorHints ----------
export interface EditorHintsProps {
  classes: readonly string[]; activeClass: number; hasSelection: boolean; disabled: boolean; touch: boolean; onselectclass: (cls: number) => void;
}
const SHORTCUTS: readonly { keys: readonly string[]; label: string }[] = [
  { keys: ['Mod+Z'], label: 'Undo' }, { keys: ['J', 'K'], label: 'Next / Prev' }, { keys: ['U'], label: 'Next unlabeled' },
  { keys: ['D'], label: 'Duplicate' }, { keys: ['P'], label: 'Copy prev' }, { keys: ['Del'], label: 'Delete' }, { keys: ['Enter'], label: 'Review / Save' },
];

export function EditorHints(props: EditorHintsProps) {
  const quick = () => props.classes.slice(0, 9).map((name, cls) => ({ cls, name }));
  const keySpan = () => { const n = Math.min(props.classes.length, 9); return n <= 1 ? '1' : `1–${n}`; };
  const stripEl = signal<HTMLDivElement | null>(null);
  const keepStrip = (el: HTMLDivElement) => { stripEl.set(el); return { destroy: () => { if (stripEl.peek() === el) stripEl.set(null); } }; };

  effect(() => {
    const strip = stripEl.get(), cls = props.activeClass;
    if (!strip || props.classes.length === 0) return;
    const btn = strip.querySelector<HTMLButtonElement>(`button[data-cls="${cls}"]`);
    if (!btn) return;
    const maxScroll = Math.max(0, strip.scrollWidth - strip.clientWidth);
    if (maxScroll <= 0) return;
    const sr = strip.getBoundingClientRect(), br = btn.getBoundingClientRect();
    if (br.width > 0 && sr.width > 0) {
      const pad = Math.max(0, Math.min(48, Math.floor((sr.width - br.width) / 2)));
      let next = strip.scrollLeft;
      if (br.left < sr.left + pad) next = Math.max(0, strip.scrollLeft + (br.left - sr.left) - pad);
      else if (br.right > sr.right - pad) next = Math.min(maxScroll, strip.scrollLeft + (br.right - sr.right) + pad);
      if (next !== strip.scrollLeft) { strip.scrollLeft = next; strip.dispatchEvent(new Event('scroll')); }
    } else btn.scrollIntoView?.({ block: 'nearest', inline: 'nearest' });
  });

  return (
    <div class="ed-hints">
      {quick().length > 0 ? (
        <div class="class-keys" role="group" aria-label={props.hasSelection ? 'Set selected box class' : 'Active drawing class'} data-scrolls use:fadeScroll use:keepStrip>
          <For each={quick()} key={(item) => item.cls}>
            {(item) => {
              const active = () => props.activeClass === item().cls;
              return (
                <button type="button" class="ck" class:active={active()} data-cls={item().cls} aria-pressed={active()} disabled={props.disabled} onclick={() => props.onselectclass(item().cls)}>
                  {props.touch ? null : <Kbd keys={String(item().cls + 1)} subtle />}
                  <span class="sw" style:background={classInk(item().cls)} aria-hidden="true"></span>
                  <span class="cname truncate">{item().name}</span>
                </button>
              );
            }}
          </For>
        </div>
      ) : null}
      {!props.touch ? (
        <div class="key-strip" role="group" aria-label="Keyboard shortcuts">
          {quick().length > 0 ? <span class="kh"><Kbd keys={keySpan()} subtle /><span>{props.hasSelection ? 'Set class' : 'Draw class'}</span></span> : null}
          {SHORTCUTS.map((s) => <span class="kh">{s.keys.map((k) => <Kbd keys={k} subtle />)}<span>{s.label}</span></span>)}
        </div>
      ) : null}
    </div>
  );
}

css`
  .canvas { position: relative; width: 100%; height: 100%; min-height: 0; border-radius: var(--radius-md); background: var(--bg-inset); overflow: hidden; cursor: crosshair; touch-action: none; }
  .canvas.off { cursor: default; }
  .canvas.browse { touch-action: pan-y pinch-zoom; }
  .canvas.editing { outline: 2px solid var(--accent-line); }
  .hit { position: absolute; inset: 0; }
  .canvas.off .hit { pointer-events: none; }
  .grip { position: absolute; width: 8px; height: 8px; margin: -4px 0 0 -4px; border-radius: 2px; background: var(--accent-solid); box-shadow: 0 0 0 1px var(--class-halo); pointer-events: none; }
  .ed-hints { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--space-2); min-width: 0; }
  .class-keys { display: flex; align-items: center; flex-wrap: nowrap; gap: 6px; overflow-x: auto; scrollbar-width: none; padding: 2px 0; min-width: 0; }
  .class-keys:focus-visible, .ck:focus-visible { outline-offset: -2px; }
  .class-keys:global([data-fade='end']) { mask-image: linear-gradient(90deg, #000 calc(100% - 48px), transparent); }
  .class-keys:global([data-fade='start']) { mask-image: linear-gradient(90deg, transparent, #000 48px); }
  .class-keys:global([data-fade='both']) { mask-image: linear-gradient(90deg, transparent, #000 48px, #000 calc(100% - 48px), transparent); }
  .ck { display: inline-flex; align-items: center; gap: 6px; flex-shrink: 0; max-width: 180px; height: var(--control-sm); padding: 0 var(--space-2); border-radius: var(--radius-sm); border: 1px solid var(--line-subtle); background: var(--bg-panel); color: var(--text-secondary); font-size: var(--type-sm-size); line-height: var(--type-sm-line); transition: border-color var(--dur-fast) var(--ease-standard), background-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard); }
  .ck.active { border-color: var(--text-tertiary); background: var(--bg-active); color: var(--text-primary); }
  .ck:disabled { color: var(--text-disabled); cursor: not-allowed; }
  .sw { width: 8px; height: 8px; border-radius: 2px; flex-shrink: 0; box-shadow: inset 0 0 0 1px var(--chart-swatch-edge); }
  .cname { min-width: 0; font-weight: var(--weight-medium); }
  .key-strip { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-1) var(--space-3); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .kh { display: inline-flex; align-items: center; gap: 4px; white-space: nowrap; }
  @media (hover: hover) { .ck:hover:not(:disabled, .active) { border-color: var(--line-strong); background: var(--bg-hover); color: var(--text-primary); } }
  @media (pointer: coarse) {
    .grip { width: 12px; height: 12px; margin: -6px 0 0 -6px; }
    .ck { min-width: 44px; min-height: 44px; justify-content: center; }
  }
  @media (max-width: 767px) { .key-strip, .ck :global(.kbd) { display: none; } }
`;
