// Out of GPU memory detection, fix ranking, and VRAM-fitted retry suggestions (`507 gpu_out_of_memory`, docs/API.md).

import { ApiError, type Api } from '$lib/api/client';
import type { Arch, SystemInfo, TrainConfig } from '$lib/api/types';
import { smallerArchInFamily } from '$lib/arch';
import { hasFeature } from '$lib/api/queue';
import { referenceVram } from '$lib/reference';
import { withoutInexactSeed } from '$lib/seed';

export const OOM_CODE = 'gpu_out_of_memory';
/** How lists name the cause instead of the driver text. */
export const OOM_LABEL = 'Out of GPU memory';
/** At or below this batch, halving it again rarely helps: a smaller image or model leads. */
export const SMALL_BATCH = 4;
/** The image sizes New run offers, smallest first. */
export const IMGSZ_STEPS = [320, 480, 640, 960, 1280];

const PREFIX = /^the GPU ran out of memory\s*/i;
const GPU_WORDINGS = [PREFIX, /^gpu(:\d+)? out of memory\b/i, /\bwgpu backend: out ?of ?memory\b/i];

/** Whether a failed run's `error` or API error indicates GPU out-of-memory. */
export function isOom(e: unknown): boolean {
  if (e instanceof ApiError && e.code === OOM_CODE) return true;
  const msg = (typeof e === 'string' ? e : e instanceof Error ? e.message : '').trim();
  return GPU_WORDINGS.some((re) => re.test(msg));
}

/** Extracts the driver's report inside an OOM message, or returns the older message whole. */
export function oomDetail(msg: string | null | undefined): string | null {
  if (!msg) return null;
  const m = msg.trim();
  if (!PREFIX.test(m)) return m || null;
  const rest = m.replace(PREFIX, '');
  const inner = rest.startsWith('(') && rest.endsWith(')') ? rest.slice(1, -1) : rest;
  return inner.trim() || null;
}

export type OomFixKind = 'batch' | 'imgsz' | 'arch' | 'cpu';
export interface OomFix {
  kind: OomFixKind;
  label: string;
  /** The New run query that applies it next to `from=<run id>`. */
  query: Record<string, string>;
  /** Forecast peak GPU memory with this fix (`fitFixes`), when forecast. */
  vram?: number;
  /** Whether that forecast fits the GPU with `OOM_HEADROOM` to spare. */
  fits?: boolean;
}

/** A smaller batch: half, rounded down, at least 1. */
export const halfBatch = (b: number) => Math.max(1, Math.floor(b / 2));

/** Candidate fixes ordered by likelihood: halve batch above `SMALL_BATCH`, else smaller imgsz, smaller arch, then CPU fallback. */
export function oomFixes(c: Pick<TrainConfig, 'batch' | 'imgsz' | 'arch' | 'device'>): OomFix[] {
  const hb = halfBatch(c.batch);
  const batch: OomFix[] = c.batch > 1 ? [{ kind: 'batch', label: `Retry with batch ${hb}`, query: { batch: String(hb) } }] : [];
  const size = [...IMGSZ_STEPS].reverse().find((s) => s < c.imgsz);
  const imgsz: OomFix[] = size ? [{ kind: 'imgsz', label: `Retry at ${size} px`, query: { imgsz: String(size) } }] : [];
  const smaller = smallerArchInFamily(c.arch);
  const arch: OomFix[] = smaller ? [{ kind: 'arch', label: `Retry with ${smaller}`, query: { arch: smaller } }] : [];
  const out = c.batch > SMALL_BATCH ? [...batch, ...imgsz, ...arch] : [...imgsz, ...arch, ...batch];
  if (!out.length && c.device !== 'cpu') out.push({ kind: 'cpu', label: 'Retry on the CPU', query: { device: 'cpu' } });
  return out;
}

/** Share of GPU memory a fix leaves free: a forecast fits at or under 90%. */
export const OOM_HEADROOM = 0.1;

/** Forecast of peak GPU memory: server-measured or reference model. */
export interface VramForecast {
  bytes: number;
  measured: boolean;
}
export type VramOf = (c: TrainConfig) => Promise<VramForecast | null>;

/** Whether `bytes` fits in `gpuBytes` with `OOM_HEADROOM` to spare. */
export const fitsGpu = (bytes: number, gpuBytes: number) => bytes <= gpuBytes * (1 - OOM_HEADROOM);

/** Calibration multiplier so a failed run's underestimate exceeds `gpuBytes` by 5% (1 if already over). */
export const oomScale = (failedBytes: number, gpuBytes: number): number =>
  failedBytes > 0 && failedBytes < gpuBytes * 1.05 ? (gpuBytes * 1.05) / failedBytes : 1;

/** `oomScale` from the reference model for a failed run's settings. */
export const oomCalibration = (failed: Pick<TrainConfig, 'arch' | 'imgsz' | 'batch' | 'amp' | 'device'>, gpuBytes: number | null): number =>
  !gpuBytes || failed.device === 'cpu' ? 1 : oomScale(referenceVram(failed.arch, failed.imgsz, failed.batch, failed.amp ?? false), gpuBytes);

/** Measured peaks pass through unchanged; reference estimates are scaled by `scale`. */
export const forecastBytes = (f: VramForecast, scale: number) => (f.measured ? f.bytes : f.bytes * scale);

/** Server forecast (`POST /api/runs/estimate`) when supported, falling back to `referenceVram`. */
export function vramForecaster(api: Pick<Api, 'estimateRun'>, system: SystemInfo | null | undefined, signal?: AbortSignal): VramOf {
  const local = (c: TrainConfig): VramForecast => ({ bytes: referenceVram(c.arch, c.imgsz, c.batch, c.amp ?? false), measured: false });
  const served = hasFeature(system, 'run_estimate');
  return async (c) => {
    if (c.device === 'cpu') return null;
    if (!served) return local(c);
    try {
      const r = await api.estimateRun(withoutInexactSeed(c), signal);
      return r.est_peak_vram_bytes === null ? local(c) : { bytes: r.est_peak_vram_bytes, measured: r.vram_source === 'measured' };
    } catch {
      if (signal?.aborted) throw new DOMException('aborted', 'AbortError');
      return local(c);
    }
  };
}

/** A batch and its forecast, and whether that fits. */
export interface BatchFit {
  batch: number;
  bytes: number;
  fits: boolean;
}

/** Binary searches `1..max` for the largest batch whose forecast fits (at most `ceil(log2(max + 1))` calls). */
export async function largestFittingBatch(max: number, bytesAt: (batch: number) => Promise<number | null>, fits: (bytes: number) => boolean): Promise<BatchFit | null> {
  if (max < 1) return null;
  let lo = 0, hi = max, fitBytes = 0, missBytes = 0;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    const v = await bytesAt(mid);
    if (v === null) return null;
    if (fits(v)) { lo = mid; fitBytes = v; } else { hi = mid - 1; missBytes = v; }
  }
  return lo > 0 ? { batch: lo, bytes: fitBytes, fits: true } : { batch: 1, bytes: missBytes, fits: false };
}

/** Forecasts and adjusts `oomFixes` to fit `gpuBytes` with `OOM_HEADROOM`; falls back to CPU first if none fits. */
export async function fitFixes(c: TrainConfig, gpuBytes: number | null, vramOf: VramOf, scale = 1): Promise<OomFix[]> {
  const base = oomFixes(c);
  if (!gpuBytes || c.device === 'cpu') return base;
  const fits = (v: number) => fitsGpu(v, gpuBytes);
  const out = await Promise.all(
    base.map(async (fix): Promise<OomFix> => {
      if (fix.kind === 'cpu') return { ...fix, fits: true };
      const change: Partial<TrainConfig> = fix.kind === 'imgsz' ? { imgsz: Number(fix.query.imgsz) } : fix.kind === 'arch' ? { arch: fix.query.arch as Arch } : {};
      const bytesAt = async (b: number) => {
        const f = await vramOf({ ...c, ...change, batch: b });
        return f ? forecastBytes(f, scale) : null;
      };
      if (fix.kind !== 'batch') {
        const v = await bytesAt(c.batch);
        if (v === null) return fix;
        if (fits(v) || c.batch === 1) return { ...fix, vram: v, fits: fits(v) };
      }
      const found = await largestFittingBatch(c.batch - 1, bytesAt, fits);
      if (!found) return fix;
      const { batch: b, bytes: v } = found;
      if (!found.fits) return { ...fix, vram: v, fits: false };
      return fix.kind === 'batch'
        ? { ...fix, label: `Retry with batch ${b}`, query: { batch: String(b) }, vram: v, fits: true }
        : { ...fix, label: `${fix.label}, batch ${b}`, query: { ...fix.query, batch: String(b) }, vram: v, fits: true };
    }),
  );
  const fit = out.filter((f) => f.fits !== false);
  return fit.length ? fit : [{ kind: 'cpu', label: 'Retry on the CPU', query: { device: 'cpu' }, fits: true }, ...out];
}

/** First non-CPU fix from `fitFixes` that fits, or null. */
export async function fitFix(c: TrainConfig, gpuBytes: number | null, vramOf: VramOf, scale = 1): Promise<OomFix | null> {
  return (await fitFixes(c, gpuBytes, vramOf, scale)).find((f) => f.fits === true && f.kind !== 'cpu') ?? null;
}

/** Formats an `OomFix` label as a New run action ("Use batch 8", "Use 640 px, batch 16", "Use the CPU"). */
export const useLabel = (f: OomFix) => f.label.replace(/^Retry (with|at|on) /, 'Use ');

/** `/runs/new?from=<id>&…`: New run prefilled from the run, with the fix applied. */
export const retryPath = (runId: string, fix?: OomFix): string => `/runs/new?${new URLSearchParams({ from: runId, ...(fix?.query ?? {}) })}`;

/** Short cause shown in run lists for a failed run ("Out of GPU memory"), or null. */
export const failureCause = (run: { status: string; error: string | null }): string | null =>
  run.status === 'failed' && isOom(run.error) ? OOM_LABEL : null;
