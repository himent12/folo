// Canvas frame drawing, RGBA-to-dataURL conversion, action labels, and keyboard mappings for World Playground.
import type { WorldAction, WorldActionSpace } from '$lib/api/types';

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
    const img = new Image();
    const cancel = () => {
      img.onload = img.onerror = null;
      img.removeAttribute('src');
      resolve(false);
    };
    if (signal.aborted) { resolve(false); return; }
    signal.addEventListener('abort', cancel, { once: true });
    img.onload = () => {
      signal.removeEventListener('abort', cancel);
      const ctx = canvas.getContext('2d');
      if (!ctx || signal.aborted) { resolve(false); return; }
      try {
        if (canvas.width !== width) canvas.width = width;
        if (canvas.height !== height) canvas.height = height;
        ctx.imageSmoothingEnabled = false;
        ctx.globalCompositeOperation = 'copy';
        ctx.drawImage(img, 0, 0, width, height);
        resolve(true);
      } catch { resolve(false); }
    };
    img.onerror = () => {
      signal.removeEventListener('abort', cancel);
      resolve(false);
    };
    img.src = src;
  });
}

/** Converts tight RGBA bytes into a PNG data URL (used for browser counterfactual filmstrips). */
export function rgbaToDataUrl(rgba: Uint8Array, width: number, height: number): string {
  if (typeof document === 'undefined' || width <= 0 || height <= 0) return '';
  try {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx || typeof ImageData === 'undefined') return '';
    ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
    return canvas.toDataURL('image/png');
  } catch {
    return '';
  }
}

/** Formats any discrete or continuous action cleanly for badges, scrubbers, and branch cards. */
export function formatAction(space: WorldActionSpace | null | undefined, action: WorldAction): string {
  if (typeof action === 'number') {
    if (space?.kind === 'discrete') return space.names[action] ?? `action ${action}`;
    return String(action);
  }
  const names = space?.kind === 'continuous' ? (space.names ?? []) : [];
  return action.map((v, i) => `${names[i] ? `${names[i]} ` : ''}${v.toFixed(2)}`).join(', ');
}

/** Summarizes an action space into a concise human-readable label. */
export function formatActionSpace(space: WorldActionSpace): string {
  if (space.kind === 'discrete') return `Discrete (${space.names.length})`;
  if (space.kind === 'continuous') return `Continuous (${space.dim}D)`;
  return 'Unknown';
}

/** Maps a keyboard event key to a discrete action index based on action names (`up`/`down`/`left`/`right`/`noop`). */
export function keyToDiscreteAction(key: string, names: readonly string[]): number | null {
  const k = key.toLowerCase();
  const find = (re: RegExp) => names.findIndex((n) => re.test(n));
  if (k === 'arrowup' || k === 'w') { const i = find(/^(up|north|forward|accelerate)$/i); return i >= 0 ? i : null; }
  if (k === 'arrowdown' || k === 's') { const i = find(/^(down|south|back|backward|brake)$/i); return i >= 0 ? i : null; }
  if (k === 'arrowleft' || k === 'a') { const i = find(/^(left|west|steer_left)$/i); return i >= 0 ? i : null; }
  if (k === 'arrowright' || k === 'd') { const i = find(/^(right|east|steer_right)$/i); return i >= 0 ? i : null; }
  if (key === ' ' || k === 'spacebar') { const i = find(/^(noop|fire|action|stay|idle|brake)$/i); return i >= 0 ? i : 0; }
  const digit = /^[1-9]$/.exec(k);
  if (digit) {
    const idx = Number(digit[0]) - 1;
    return idx < names.length ? idx : null;
  }
  return null;
}

const diagonal = /^(up|down)_(left|right)$/;

/** Keep custom action names intact while spelling out the built-in Arena controls. */
export function actionLabel(name: string): string {
  if (name === 'noop') return 'No-op';
  return diagonal.test(name) ? name.replace('_', ' ') : name;
}

/** Position the pad without changing the action indexes sent to the session. */
export function actionKeys(names: readonly string[]) {
  const bindings = [
    { key: 'ArrowUp', hint: 'W', slot: 'up' },
    { key: 'ArrowLeft', hint: 'A', slot: 'left' },
    { key: ' ', hint: 'Space', slot: 'center' },
    { key: 'ArrowRight', hint: 'D', slot: 'right' },
    { key: 'ArrowDown', hint: 'S', slot: 'down' },
  ];
  const keys = bindings.map((binding) => ({ ...binding, index: keyToDiscreteAction(binding.key, names) }));
  const vertical = keys.some((k) => k.index !== null && (k.slot === 'up' || k.slot === 'down'));
  const pad = names.map((name, index) => {
    const match = keys.find((k) => k.index === index && k.slot !== 'center') ?? keys.find((k) => k.index === index);
    // The nine-action Arena adds diagonals on the number keys. Duplicated names in
    // custom action sets need separate buttons, so only the first can claim a slot.
    const slot = match?.slot ?? (vertical && diagonal.test(name) && names.indexOf(name) === index ? name : undefined);
    return {
      name: actionLabel(name), index, slot,
      hint: match?.hint ?? (index < 9 ? String(index + 1) : ''),
      row: !vertical || slot?.startsWith('up') ? 1 : slot?.startsWith('down') ? 3 : 2,
    };
  });
  // The named slots use a spatial grid. Match its reading order in the DOM so
  // Tab traverses each row. Custom action sets keep their supplied order.
  const col = (slot?: string) => slot?.endsWith('left') ? 1 : slot?.endsWith('right') ? 3 : 2;
  return pad.every((k) => k.slot) ? pad.sort((a, b) => a.row - b.row || col(a.slot) - col(b.slot)) : pad;
}

/** Candidate actions for counterfactual branch comparisons (all discrete actions ordered non-noop first, or 3 continuous presets). */
export function defaultCounterfactualActions(space: WorldActionSpace): { id: string; label: string; action: WorldAction }[] {
  if (space.kind === 'discrete') {
    const picks = space.names.map((name, idx) => ({ id: String(idx), label: name, action: idx as WorldAction }));
    const nonNoop = picks.filter((p) => p.label.toLowerCase() !== 'noop');
    const noop = picks.filter((p) => p.label.toLowerCase() === 'noop');
    return nonNoop.length >= 2 ? [...nonNoop, ...noop] : picks;
  }
  if (space.kind === 'continuous') {
    const mk = (vals: number[]) => Array.from({ length: space.dim }, (_, i) => {
      const lo = space.low[i] ?? -1, hi = space.high[i] ?? 1;
      const v = vals[i] ?? 0;
      return Math.max(lo, Math.min(hi, v));
    });
    return [
      { id: 'left', label: 'Steer left', action: mk([-0.75, 0.5]) },
      { id: 'straight', label: 'Straight', action: mk([0, 0.6]) },
      { id: 'right', label: 'Steer right', action: mk([0.75, 0.5]) },
    ];
  }
  return [];
}

/** Formats PSNR in dB or an em-dash when null / undefined (exact zero MSE). */
export function formatPsnr(psnr: number | null | undefined): string {
  return typeof psnr === 'number' && Number.isFinite(psnr) ? `${psnr.toFixed(2)} dB` : '—';
}

/** Resolves effective `[width, height]` from optional rectangular fields and square fallback `imgsz`. */
export function resolveWorldSize(
  width: number | null | undefined,
  height: number | null | undefined,
  fallback: number,
): [number, number] {
  const w = typeof width === 'number' && width > 0 ? width : fallback;
  const h = typeof height === 'number' && height > 0 ? height : fallback;
  return [w, h];
}

/** Formats rectangular or square world frame dimensions as `W×H`. */
export function formatWorldSize(
  width: number | null | undefined,
  height: number | null | undefined,
  fallback: number,
): string {
  const [w, h] = resolveWorldSize(width, height, fallback);
  return `${w}×${h}`;
}
