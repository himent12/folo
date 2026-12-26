// Deterministic 800x450 fixed-camera synthetic video sources for Node/Vitest orchestration and stress testing.
import type { Box } from '$lib/api/types';
import type { ClipRole } from './sampling';
import { encodeRgbaToBmp24, type DecodedVideoFrame, type VideoFrameSource } from './scanner';

export interface CourtSubjectBox {
  x: number; y: number; width: number; height: number;
  /** Luminance contrast delta applied to the subject patch relative to the court background. Default: -55. */
  delta?: number;
}

export interface SyntheticSubject {
  id: number; class: number; name: string; x0: number; y0: number;
  /** Horizontal velocity in pixels per second. */
  vx: number;
  /** Vertical velocity in pixels per second. */
  vy: number;
  width: number; height: number; startMs?: number; endMs?: number;
  /** Optional intervals `[startMs, endMs]` where a noisy detector might drop this subject (still rendered in pixels). */
  dropRangesMs?: readonly [number, number][];
  delta?: number;
}

export interface SyntheticClipSpec {
  clip: string; durationMs: number; fps?: number; role?: ClipRole; width?: number; height?: number;
  subjects?: readonly SyntheticSubject[];
  /** Optional per-pixel deterministic jitter amplitude (`0..=6`) to simulate re-encoded footage. */
  jitter?: number;
  /** Whether `seekFrame` eagerly attaches a 24-bit BMP blob (default `false` so scanner controls memory-bounded encoding). */
  eagerBlob?: boolean;
}

export interface SyntheticVideoSource extends VideoFrameSource {
  readonly seekCalls: number;
  groundTruthAt(timestampMs: number): (Box & { id: number; name: string; dropped: boolean })[];
}

export interface LoopedStressSpec {
  clip: string; loopDurationMs?: number; totalDurationMs?: number; fps?: number; role?: ClipRole;
  width?: number; height?: number; subjects?: readonly SyntheticSubject[]; jitter?: number;
}

const DEFAULT_WIDTH = 800, DEFAULT_HEIGHT = 450;
const baseCourtCache = new Map<string, Uint8ClampedArray>();
const clampByte = (v: number) => (v < 0 ? 0 : v > 255 ? 255 : v);

function getBaseCourtRgba(width: number, height: number): Uint8ClampedArray {
  const key = `${width}x${height}`, cached = baseCourtCache.get(key);
  if (cached) return cached;
  const rgba = new Uint8ClampedArray(width * height * 4);
  const topWall = Math.floor(height * 0.2), botWall = Math.floor(height * 0.87);
  const midY = Math.floor(height / 2), midX = Math.floor(width / 2);
  for (let y = 0; y < height; y++) {
    const rowLuma = y < topWall ? 225 : y > botWall ? 215 : 235;
    for (let x = 0; x < width; x++) {
      // Strong monotonic lighting keeps global 9x8 dHash tile ordering stable across player motion.
      const v = clampByte(rowLuma - Math.floor((x * 185) / Math.max(1, width)) + (y === midY || x === midX ? 15 : 0));
      const off = (y * width + x) * 4;
      rgba[off] = v; rgba[off + 1] = clampByte(v - 10); rgba[off + 2] = clampByte(v - 20); rgba[off + 3] = 255;
    }
  }
  baseCourtCache.set(key, rgba);
  return rgba;
}

/**
 * Renders a deterministic fixed-camera court RGBA frame (`800x450` default) with moving subject patches.
 * Global 9x8 dHash collides across subject motion while 64x36 local mean-luminance cleanly separates positions.
 */
export function renderCourtFrameRgba(width: number, height: number, subjects: readonly CourtSubjectBox[], jitter = 0): Uint8ClampedArray {
  const out = new Uint8ClampedArray(getBaseCourtRgba(width, height));
  for (const s of subjects) {
    const x0 = Math.max(0, Math.floor(s.x)), y0 = Math.max(0, Math.floor(s.y));
    const x1 = Math.min(width, Math.ceil(s.x + s.width)), y1 = Math.min(height, Math.ceil(s.y + s.height));
    const delta = s.delta ?? -55;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const off = (y * width + x) * 4;
        out[off] = clampByte(out[off]! + delta);
        out[off + 1] = clampByte(out[off + 1]! + delta);
        out[off + 2] = clampByte(out[off + 2]! + delta);
      }
    }
  }
  if (jitter > 0) {
    const span = jitter * 2 + 1;
    for (let i = 0; i < out.length; i += 4) {
      const d = ((i / 4) % span) - jitter;
      out[i] = clampByte(out[i]! + d); out[i + 1] = clampByte(out[i + 1]! + d); out[i + 2] = clampByte(out[i + 2]! + d);
    }
  }
  return out;
}

const DEFAULT_SUBJECTS: readonly SyntheticSubject[] = [
  { id: 1, class: 0, name: 'player', x0: 140, y0: 170, vx: 22, vy: 4, width: 28, height: 48 },
  { id: 2, class: 0, name: 'player', x0: 560, y0: 210, vx: -18, vy: -3, width: 28, height: 48 },
];
const LOOP_SUBJECTS: readonly SyntheticSubject[] = [
  { id: 1, class: 0, name: 'player', x0: 90, y0: 170, vx: 19, vy: 2, width: 28, height: 48 },
  { id: 2, class: 0, name: 'player', x0: 650, y0: 230, vx: -17, vy: -2, width: 28, height: 48 },
];

function evalSubjects(subjects: readonly SyntheticSubject[], timestampMs: number, width: number, height: number) {
  const tSec = timestampMs / 1000;
  const out: (Box & { id: number; name: string; dropped: boolean; delta?: number })[] = [];
  for (const s of subjects) {
    if ((s.startMs !== undefined && timestampMs < s.startMs) || (s.endMs !== undefined && timestampMs > s.endMs)) continue;
    const x1 = s.x0 + s.vx * tSec, y1 = s.y0 + s.vy * tSec, x2 = x1 + s.width, y2 = y1 + s.height;
    if (x2 <= 0 || y2 <= 0 || x1 >= width || y1 >= height) continue;
    const cx1 = Math.max(0, x1), cy1 = Math.max(0, y1), cx2 = Math.min(width, x2), cy2 = Math.min(height, y2);
    if (cx2 - cx1 < 2 || cy2 - cy1 < 2) continue;
    const dropped = (s.dropRangesMs ?? []).some(([lo, hi]) => timestampMs >= lo && timestampMs <= hi);
    out.push({ id: s.id, class: s.class, name: s.name, x1: cx1, y1: cy1, x2: cx2, y2: cy2, dropped, delta: s.delta });
  }
  return out;
}

/** Creates a deterministic headless `VideoFrameSource` suitable for Node/Vitest without DOM video codecs. */
export function createSyntheticVideoSource(spec: SyntheticClipSpec): SyntheticVideoSource {
  const width = spec.width ?? DEFAULT_WIDTH, height = spec.height ?? DEFAULT_HEIGHT;
  const subjects = spec.subjects ?? DEFAULT_SUBJECTS, jitter = Math.max(0, Math.floor(spec.jitter ?? 0));
  let seekCalls = 0;
  return {
    clip: spec.clip, durationMs: spec.durationMs, width, height, fps: spec.fps ?? 6, role: spec.role,
    get seekCalls() { return seekCalls; },
    groundTruthAt: (timestampMs) =>
      evalSubjects(subjects, timestampMs, width, height).map(({ id, class: cls, name, x1, y1, x2, y2, dropped }) => ({
        id, class: cls, name, x1, y1, x2, y2, dropped,
      })),
    async seekFrame(timestampMs: number, signal?: AbortSignal): Promise<DecodedVideoFrame> {
      if (signal?.aborted) throw new DOMException('Synthetic seek aborted.', 'AbortError');
      seekCalls++;
      const clampedTs = Math.min(Math.max(0, spec.durationMs - 50), Math.max(0, Math.round(timestampMs)));
      const patches: CourtSubjectBox[] = evalSubjects(subjects, clampedTs, width, height)
        .map((b) => ({ x: b.x1, y: b.y1, width: b.x2 - b.x1, height: b.y2 - b.y1, delta: b.delta }));
      const rgba = renderCourtFrameRgba(width, height, patches, jitter);
      return { clip: spec.clip, timestampMs: clampedTs, width, height, rgba, blob: spec.eagerBlob ? encodeRgbaToBmp24(rgba, width, height) : undefined };
    },
    dispose() {},
  };
}

/** Creates a 30-minute (default `1_800_000 ms`) repeated-loop synthetic source repeating a `30_000 ms` segment 60x. */
export function createLoopedStressSource(spec: LoopedStressSpec): SyntheticVideoSource {
  const loopMs = Math.max(1000, Math.floor(spec.loopDurationMs ?? 30_000));
  const totalMs = Math.max(loopMs, Math.floor(spec.totalDurationMs ?? 1_800_000));
  const base = createSyntheticVideoSource({ ...spec, durationMs: loopMs, subjects: spec.subjects ?? LOOP_SUBJECTS });
  let seekCalls = 0;
  return {
    clip: spec.clip, durationMs: totalMs, width: base.width, height: base.height, fps: base.fps, role: spec.role,
    get seekCalls() { return seekCalls; },
    groundTruthAt: (timestampMs) => base.groundTruthAt(Math.max(0, Math.round(timestampMs)) % loopMs),
    async seekFrame(timestampMs: number, signal?: AbortSignal): Promise<DecodedVideoFrame> {
      if (signal?.aborted) throw new DOMException('Synthetic loop seek aborted.', 'AbortError');
      seekCalls++;
      const clampedTs = Math.min(Math.max(0, totalMs - 50), Math.max(0, Math.round(timestampMs)));
      return { ...(await base.seekFrame(clampedTs % loopMs, signal)), clip: spec.clip, timestampMs: clampedTs };
    },
    dispose() { base.dispose(); },
  };
}
