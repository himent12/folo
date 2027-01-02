// Canvas frame drawing, RGBA-to-dataURL conversion, action labels, keyboard mappings, and shared World helpers.
import { effect, untrack, type Signal } from 'fw';
import type { WorldAction, WorldActionSpace, WorldCheckpointKind, WorldOdeSolver, WorldRun } from '$lib/api/types';
import { cancelImage } from '$lib/detect/cancelImage';
import { toast } from '$lib/ui/toast';
import { onRowSelectKey } from '../routeUi';

export { onRowSelectKey as rowSelectKey };
export interface RunCheckpointTarget { runId: string; checkpoint: WorldCheckpointKind; }
export type WorldPlaygroundTarget = { kind: 'model'; modelId: string } | { kind: 'run'; runId: string; checkpoint: WorldCheckpointKind };

/** Opens a world run's checkpoint (or trained model fallback) in the World Playground. */
export function openWorldRunPlayground(r: WorldRun, onOpen: (target: WorldPlaygroundTarget) => void, preferred?: WorldCheckpointKind) {
  if (r.has_best || r.has_checkpoint) onOpen({ kind: 'run', runId: r.id, checkpoint: preferred && r.has_best && r.has_checkpoint ? preferred : r.has_best ? 'best' : 'last' });
  else if (r.model_id) onOpen({ kind: 'model', modelId: r.model_id });
}

export const SOLVER_OPTIONS: { value: WorldOdeSolver; label: string }[] = [
  { value: 'euler', label: 'Euler' }, { value: 'midpoint', label: 'Midpoint' }, { value: 'heun', label: 'Heun' }, { value: 'unipc2', label: 'UniPC-2' },
];
/** Formats an ODE solver identifier using its user-facing label (`unipc2` -> `UniPC-2`). */
export const solverLabel = (solver: WorldOdeSolver): string => SOLVER_OPTIONS.find((o) => o.value === solver)?.label ?? solver;
/** Formats a denoise/rollout step count with proper singular/plural grammar. */
export const formatSteps = (n: number): string => `${n} ${n === 1 ? 'step' : 'steps'}`;
export const CHECKPOINT_OPTIONS: { value: WorldCheckpointKind; label: string }[] = [{ value: 'best', label: 'best' }, { value: 'last', label: 'last' }];
export const ROLLOUT_METRIC_OPTIONS: { value: 'psnr' | 'ssim'; label: string }[] = [{ value: 'psnr', label: 'PSNR' }, { value: 'ssim', label: 'SSIM' }];

/** Keep explicit missing measurements between readings. A skipped evaluation has no row at all. */
export function rolloutPoints<T>(rows: T[], x: (row: T) => number, value: (row: T) => number | null | undefined) {
  const points: { x: number; y: number }[] = [];
  for (const row of rows) {
    const y = value(row);
    if (y === undefined || (!points.length && !Number.isFinite(y))) continue;
    points.push({ x: x(row), y: y ?? NaN });
  }
  while (points.length && !Number.isFinite(points.at(-1)!.y)) points.pop();
  return points;
}
export const errMsg = (err: unknown) => (err instanceof Error ? err.message : String(err));

/** Deletes a World catalog item, clears selection if active, refreshes, and shows toast feedback. */
export async function removeWorldItem(
  del: () => Promise<unknown>, id: string, selectedId: Signal<string | null>,
  onRefresh: () => void, success: string, errTitle: string, onRemoved?: () => void,
) {
  try {
    await del();
    if (selectedId.peek() === id) { onRemoved?.(); selectedId.set(null); }
    onRefresh(); toast.info(success);
  } catch (err) { toast.error(err, errTitle); }
}

export function parseWholeInt(raw: string): number | null {
  const t = raw.trim();
  if (!/^-?\d+$/.test(t)) return null;
  const n = Number(t);
  return Number.isSafeInteger(n) ? n : null;
}

export function autoSelectFirst(list: () => { id: string }[], selectedId: Signal<string | null>, keep?: (id: string) => boolean) {
  effect(() => {
    const items = list(), cur = untrack(() => selectedId.get());
    if (items.length) { if (!cur || (!items.some((x) => x.id === cur) && !keep?.(cur))) selectedId.set(items[0]!.id); }
    else if (cur && !keep?.(cur)) selectedId.set(null);
  });
}

/** Renders tight RGBA bytes onto a 2D canvas without smoothing so low-res world frames stay crisp. */
export function drawRgbaToCanvas(canvas: HTMLCanvasElement, rgba: Uint8Array, width: number, height: number): boolean {
  if (width <= 0 || height <= 0 || rgba.length !== width * height * 4 || typeof ImageData === 'undefined') return false;
  const ctx = canvas.getContext('2d');
  if (!ctx) return false;
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  ctx.imageSmoothingEnabled = false;
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
  return true;
}

/** Only replace the previous pixels if the requested frame decodes and is still current. */
export function drawUrlToCanvas(canvas: HTMLCanvasElement, src: string, width: number, height: number, signal: AbortSignal): Promise<boolean> {
  return new Promise((resolve) => {
    if (signal.aborted) return resolve(false);
    const img = new Image(), cancel = () => { img.onload = img.onerror = null; cancelImage(img); resolve(false); };
    signal.addEventListener('abort', cancel, { once: true });
    img.onload = () => {
      signal.removeEventListener('abort', cancel);
      const ctx = canvas.getContext('2d');
      if (!ctx || signal.aborted) return resolve(false);
      try {
        if (canvas.width !== width) canvas.width = width;
        if (canvas.height !== height) canvas.height = height;
        ctx.imageSmoothingEnabled = false; ctx.globalCompositeOperation = 'copy'; ctx.drawImage(img, 0, 0, width, height);
        resolve(true);
      } catch { resolve(false); }
    };
    img.onerror = () => { signal.removeEventListener('abort', cancel); resolve(false); };
    img.src = src;
  });
}

/** Converts tight RGBA bytes into a PNG data URL (used for browser counterfactual filmstrips). */
export function rgbaToDataUrl(rgba: Uint8Array, width: number, height: number): string {
  if (typeof document === 'undefined' || width <= 0 || height <= 0) return '';
  try {
    const c = document.createElement('canvas'); c.width = width; c.height = height;
    const ctx = c.getContext('2d');
    if (!ctx || typeof ImageData === 'undefined') return '';
    ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
    return c.toDataURL('image/png');
  } catch { return ''; }
}

/** Formats any discrete or continuous action cleanly for badges, scrubbers, and branch cards. */
export function formatAction(space: WorldActionSpace | null | undefined, action: WorldAction): string {
  if (typeof action === 'number') return space?.kind === 'discrete' ? (space.names[action] ?? `action ${action}`) : String(action);
  const names = space?.kind === 'continuous' ? (space.names ?? []) : [];
  return action.map((v, i) => `${names[i] ? `${names[i]} ` : ''}${v.toFixed(2)}`).join(', ');
}
/** Summarizes an action space into a concise human-readable label. */
export const formatActionSpace = (space: WorldActionSpace): string =>
  space.kind === 'discrete' ? `Discrete (${space.names.length})` : space.kind === 'continuous' ? `Continuous (${space.dim}D)` : 'Unknown';

const KEY_RES: [string[], RegExp][] = [
  [['arrowup', 'w'], /^(up|north|forward|accelerate)$/i], [['arrowdown', 's'], /^(down|south|back|backward|brake)$/i],
  [['arrowleft', 'a'], /^(left|west|steer_left)$/i], [['arrowright', 'd'], /^(right|east|steer_right)$/i],
];
/** Maps a keyboard event key to a discrete action index based on action names (`up`/`down`/`left`/`right`/`noop`). */
export function keyToDiscreteAction(key: string, names: readonly string[]): number | null {
  const k = key.toLowerCase();
  for (const [ks, re] of KEY_RES) if (ks.includes(k)) { const i = names.findIndex((n) => re.test(n)); return i >= 0 ? i : null; }
  if (key === ' ' || k === 'spacebar') { const i = names.findIndex((n) => /^(noop|fire|action|stay|idle|brake)$/i.test(n)); return i >= 0 ? i : 0; }
  const digit = /^[1-9]$/.exec(k);
  return digit && Number(digit[0]) - 1 < names.length ? Number(digit[0]) - 1 : null;
}

const diagonal = /^(up|down)_(left|right)$/;
/** Keep custom action names intact while spelling out the built-in Arena controls. */
export const actionLabel = (name: string): string => (name === 'noop' ? 'No-op' : diagonal.test(name) ? name.replace('_', ' ') : name);
const PAD_BINDINGS = [
  { key: 'ArrowUp', hint: 'W', slot: 'up' }, { key: 'ArrowLeft', hint: 'A', slot: 'left' },
  { key: ' ', hint: 'Space', slot: 'center' }, { key: 'ArrowRight', hint: 'D', slot: 'right' }, { key: 'ArrowDown', hint: 'S', slot: 'down' },
];
/** Position the pad without changing the action indexes sent to the session. */
export function actionKeys(names: readonly string[]) {
  const keys = PAD_BINDINGS.map((b) => ({ ...b, index: keyToDiscreteAction(b.key, names) }));
  const vertical = keys.some((k) => k.index !== null && (k.slot === 'up' || k.slot === 'down'));
  const pad = names.map((name, index) => {
    const match = keys.find((k) => k.index === index && k.slot !== 'center') ?? keys.find((k) => k.index === index);
    const slot = match?.slot ?? (vertical && diagonal.test(name) && names.indexOf(name) === index ? name : undefined);
    return { name: actionLabel(name), index, slot, hint: match?.hint ?? (index < 9 ? String(index + 1) : ''), row: !vertical || slot?.startsWith('up') ? 1 : slot?.startsWith('down') ? 3 : 2 };
  });
  const col = (slot?: string) => (slot?.endsWith('left') ? 1 : slot?.endsWith('right') ? 3 : 2);
  return pad.every((k) => k.slot) ? pad.sort((a, b) => a.row - b.row || col(a.slot) - col(b.slot)) : pad;
}

/** Candidate actions for counterfactual branch comparisons (all discrete actions ordered non-noop first, or 3 continuous presets). */
export function defaultCounterfactualActions(space: WorldActionSpace): { id: string; label: string; action: WorldAction }[] {
  if (space.kind === 'discrete') {
    const picks = space.names.map((name, idx) => ({ id: String(idx), label: name, action: idx as WorldAction }));
    const nonNoop = picks.filter((p) => p.label.toLowerCase() !== 'noop');
    return nonNoop.length >= 2 ? [...nonNoop, ...picks.filter((p) => p.label.toLowerCase() === 'noop')] : picks;
  }
  if (space.kind === 'continuous') {
    const mk = (vals: number[]) => Array.from({ length: space.dim }, (_, i) => Math.max(space.low[i] ?? -1, Math.min(space.high[i] ?? 1, vals[i] ?? 0)));
    return [{ id: 'left', label: 'Steer left', action: mk([-0.75, 0.5]) }, { id: 'straight', label: 'Straight', action: mk([0, 0.6]) }, { id: 'right', label: 'Steer right', action: mk([0.75, 0.5]) }];
  }
  return [];
}

/** Formats PSNR in dB or an em-dash when null / undefined (exact zero MSE). */
export const formatPsnr = (psnr: number | null | undefined): string => (typeof psnr === 'number' && Number.isFinite(psnr) ? `${psnr.toFixed(2)} dB` : '—');
/** Resolves effective `[width, height]` from optional rectangular fields and square fallback `imgsz`. */
export const resolveWorldSize = (width: number | null | undefined, height: number | null | undefined, fallback: number): [number, number] =>
  [typeof width === 'number' && width > 0 ? width : fallback, typeof height === 'number' && height > 0 ? height : fallback];
/** Formats rectangular or square world frame dimensions as `W×H`. */
export const formatWorldSize = (width: number | null | undefined, height: number | null | undefined, fallback: number): string =>
  resolveWorldSize(width, height, fallback).join('×');
