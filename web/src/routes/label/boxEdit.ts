// Geometry, drag/keyboard editing, undo/redo history, navigation, and tooltip helpers for the labeling editor.
import type { Box, LabelImage } from '$lib/api/types';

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

export function handleAt(b: Box, h: Handle): [number, number] {
  return [
    h.includes('w') ? b.x1 : h.includes('e') ? b.x2 : (b.x1 + b.x2) / 2,
    h.includes('n') ? b.y1 : h.includes('s') ? b.y2 : (b.y1 + b.y2) / 2,
  ];
}

export type Grip = { kind: 'resize'; index: number; handle: Handle } | { kind: 'move'; index: number } | { kind: 'draw' };

export function grab(boxes: readonly Box[], selected: number | null, x: number, y: number, reach: number): Grip {
  const sel = selected === null ? undefined : boxes[selected];
  if (sel && selected !== null) {
    let best: { handle: Handle; d: number } | null = null;
    for (const handle of HANDLES) {
      const [hx, hy] = handleAt(sel, handle);
      const d = Math.max(Math.abs(hx - x), Math.abs(hy - y));
      if (d <= reach && (!best || d < best.d)) best = { handle, d };
    }
    if (best) return { kind: 'resize', index: selected, handle: best.handle };
  }
  let hit = -1;
  let area = Infinity;
  boxes.forEach((b, i) => {
    const a = (b.x2 - b.x1) * (b.y2 - b.y1);
    if (x >= b.x1 && x <= b.x2 && y >= b.y1 && y <= b.y2 && a < area) [hit, area] = [i, a];
  });
  return hit >= 0 ? { kind: 'move', index: hit } : { kind: 'draw' };
}

const clamp = (v: number, hi: number) => Math.max(0, Math.min(hi, v));

export function clampBox(b: Box, width: number, height: number): Box {
  return {
    class: b.class,
    x1: clamp(Math.min(b.x1, b.x2), width),
    y1: clamp(Math.min(b.y1, b.y2), height),
    x2: clamp(Math.max(b.x1, b.x2), width),
    y2: clamp(Math.max(b.y1, b.y2), height),
  };
}

export const tooSmall = (b: Box) => b.x2 - b.x1 < MIN_SIDE || b.y2 - b.y1 < MIN_SIDE;

export interface Drag { grip: Grip; from: [number, number]; start: Box | null; cls: number; }

export function dragTo(d: Drag, x: number, y: number, width: number, height: number): Box {
  const [fx, fy] = d.from;
  if (d.grip.kind === 'draw' || !d.start) return clampBox({ class: d.cls, x1: fx, y1: fy, x2: x, y2: y }, width, height);
  const b = d.start;
  if (d.grip.kind === 'move') return nudge(b, x - fx, y - fy, width, height);
  const h = d.grip.handle;
  const dx = x - fx;
  const dy = y - fy;
  return clampBox(
    {
      class: b.class,
      x1: h.includes('w') ? b.x1 + dx : b.x1,
      x2: h.includes('e') ? b.x2 + dx : b.x2,
      y1: h.includes('n') ? b.y1 + dy : b.y1,
      y2: h.includes('s') ? b.y2 + dy : b.y2,
    },
    width,
    height,
  );
}

export function settle(boxes: readonly Box[], d: Drag, shown: Box, click = false): { boxes: Box[]; selected: number | null } {
  if (d.grip.kind === 'draw') {
    return click || tooSmall(shown) ? { boxes: [...boxes], selected: null } : { boxes: [...boxes, shown], selected: boxes.length };
  }
  const i = d.grip.index;
  if (click || tooSmall(shown)) return { boxes: [...boxes], selected: i };
  return { boxes: boxes.map((b, k) => (k === i ? shown : b)), selected: i };
}

export const keyStep = (scale: number): number => (scale > 0 ? Math.max(1, Math.round(1 / scale)) : 1);

export function newBox(width: number, height: number, cls: number): Box {
  const short = Math.max(0, Math.min(width, height));
  const side = Math.min(short, Math.max(MIN_SIDE, Math.round(short / 4)));
  const x1 = Math.max(0, Math.round((width - side) / 2));
  const y1 = Math.max(0, Math.round((height - side) / 2));
  return { class: cls, x1, y1, x2: x1 + side, y2: y1 + side };
}

export function nudge(b: Box, dx: number, dy: number, width: number, height: number): Box {
  const c = clampBox(b, width, height);
  const w = c.x2 - c.x1;
  const h = c.y2 - c.y1;
  const x1 = clamp(c.x1 + dx, width - w);
  const y1 = clamp(c.y1 + dy, height - h);
  return { class: b.class, x1, y1, x2: x1 + w, y2: y1 + h };
}

export function stretch(b: Box, dw: number, dh: number, width: number, height: number): Box {
  const x1 = clamp(b.x1, width);
  const y1 = clamp(b.y1, height);
  return { class: b.class, x1, y1, x2: Math.min(width, Math.max(x1 + MIN_SIDE, b.x2 + dw)), y2: Math.min(height, Math.max(y1 + MIN_SIDE, b.y2 + dh)) };
}

export const sameBox = (a: Box, b: Box): boolean =>
  a.class === b.class && a.x1 === b.x1 && a.y1 === b.y1 && a.x2 === b.x2 && a.y2 === b.y2;

export const sameBoxes = (a: readonly Box[], b: readonly Box[]): boolean =>
  a.length === b.length && a.every((x, i) => sameBox(x, b[i]!));

export function duplicateBox(b: Box, width: number, height: number): Box {
  const c = clampBox(b, width, height);
  const step = Math.max(8, Math.round(Math.min(width, height) * 0.02));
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
    if (kind === null || kind !== this.#last) {
      this.past.push(before);
      if (this.past.length > HISTORY_MAX) this.past.shift();
    }
    this.future = [];
    this.#last = kind;
  }

  undo(current: T): T | undefined {
    const prev = this.past.pop();
    if (prev === undefined) return undefined;
    this.future.push(current);
    this.#last = null;
    return prev;
  }

  redo(current: T): T | undefined {
    const next = this.future.pop();
    if (next === undefined) return undefined;
    this.past.push(current);
    this.#last = null;
    return next;
  }

  seal() { this.#last = null; }
  clear() { this.past = []; this.future = []; this.#last = null; }
}

function nextMatching(images: readonly LabelImage[], fromId: string, pred: (x: LabelImage) => boolean): string | null {
  const i = images.findIndex((x) => x.id === fromId);
  const ring = i < 0 ? images : [...images.slice(i + 1), ...images.slice(0, i)];
  return ring.find((x) => x.id !== fromId && pred(x))?.id ?? null;
}

export const nextToReview = (images: readonly LabelImage[], fromId: string) =>
  nextMatching(images, fromId, (x) => x.status === 'labeled' && !x.reviewed);

export const nextUnlabeled = (images: readonly LabelImage[], fromId: string) =>
  nextMatching(images, fromId, (x) => x.status === 'pending' || x.status === 'failed');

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
