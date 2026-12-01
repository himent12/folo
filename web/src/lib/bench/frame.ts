// Image and box placement inside a differently shaped frame (`object-fit: contain` + edge inset).
import type { Box } from '$lib/api/types';

/** Scale and top-left offset of an image inside a frame, in frame pixels. */
export interface Fit { s: number; ox: number; oy: number }

type RectBox = Pick<Box, 'x1' | 'y1' | 'x2' | 'y2'>;

/** Fits a `width × height` image inside a `cw × ch` frame; null until both have positive size. */
export function containFit(cw: number, ch: number, width: number, height: number): Fit | null {
  if (!(cw > 0 && ch > 0 && width > 0 && height > 0)) return null;
  const s = Math.min(cw / width, ch / height);
  return { s, ox: (cw - width * s) / 2, oy: (ch - height * s) / 2 };
}

/** Maps an image pixel box into frame pixel coordinates. */
export const placeBox = (f: Fit, b: RectBox) => ({ left: f.ox + b.x1 * f.s, top: f.oy + b.y1 * f.s, width: (b.x2 - b.x1) * f.s, height: (b.y2 - b.y1) * f.s });

/** Largest mark reach (px) needed as edge room so boxes near a clipping frame edge stay visible; 0 if none clip. */
export function edgeRoom(f: Fit, cw: number, ch: number, boxes: readonly (RectBox & { reach: number })[]): number {
  let room = 0;
  for (const b of boxes) {
    const r = placeBox(f, b);
    if (Math.min(r.left, r.top, cw - r.left - r.width, ch - r.top - r.height) < b.reach) room = Math.max(room, b.reach);
  }
  return room;
}

/** `containFit` inside `cw × ch` inset by `room` px on every side (null when no room remains). */
export function insetFit(cw: number, ch: number, width: number, height: number, room: number): Fit | null {
  const f = containFit(cw - 2 * room, ch - 2 * room, width, height);
  return f && { s: f.s, ox: f.ox + room, oy: f.oy + room };
}
