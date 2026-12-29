// Out of GPU memory detection, fix ranking, and VRAM-fitted retry suggestions (`507 gpu_out_of_memory`, docs/API.md).
import { ApiError, type Api } from '$lib/api/client';
import type { Arch, SystemInfo, TrainConfig } from '$lib/api/types';
import { smallerArchInFamily } from '$lib/arch';
import { hasFeature } from '$lib/api/queue';
import { referenceVram } from '$lib/reference';
import { withoutInexactSeed } from '$lib/seed';

export const OOM_CODE = 'gpu_out_of_memory', OOM_LABEL = 'Out of GPU memory', SMALL_BATCH = 4, OOM_HEADROOM = 0.1;
export const IMGSZ_STEPS = [320, 480, 640, 960, 1280];

const PREFIX = /^the GPU ran out of memory\s*/i;
const GPU_WORDINGS = [PREFIX, /^gpu(:\d+)? out of memory\b/i, /\bwgpu backend: out ?of ?memory\b/i];

export function isOom(e: unknown, code?: string): boolean {
  if (code === OOM_CODE || (e instanceof ApiError && e.code === OOM_CODE)) return true;
  const msg = (typeof e === 'string' ? e : e instanceof Error ? e.message : '').trim();
  return GPU_WORDINGS.some((re) => re.test(msg));
}

export function oomDetail(msg: string | null | undefined): string | null {
  const m = msg?.trim();
  if (!m || !PREFIX.test(m)) return m || null;
  const rest = m.replace(PREFIX, '');
  return (rest.startsWith('(') && rest.endsWith(')') ? rest.slice(1, -1) : rest).trim() || null;
}

export type OomFixKind = 'batch' | 'imgsz' | 'arch' | 'cpu';
export interface OomFix { kind: OomFixKind; label: string; query: Record<string, string>; vram?: number; fits?: boolean; }
export interface VramForecast { bytes: number; measured: boolean; }
export type VramOf = (c: TrainConfig) => Promise<VramForecast | null>;
export interface BatchFit { batch: number; bytes: number; fits: boolean; }

export const halfBatch = (b: number) => Math.max(1, Math.floor(b / 2));

export function oomFixes(c: Pick<TrainConfig, 'batch' | 'imgsz' | 'arch' | 'device'>): OomFix[] {
  const hb = halfBatch(c.batch), size = [...IMGSZ_STEPS].reverse().find((s) => s < c.imgsz), smaller = smallerArchInFamily(c.arch);
  const batch: OomFix[] = c.batch > 1 ? [{ kind: 'batch', label: `Review with batch ${hb}`, query: { batch: String(hb) } }] : [];
  const imgsz: OomFix[] = size ? [{ kind: 'imgsz', label: `Review at ${size} px`, query: { imgsz: String(size) } }] : [];
  const arch: OomFix[] = smaller ? [{ kind: 'arch', label: `Review with ${smaller}`, query: { arch: smaller } }] : [];
  const out = c.batch > SMALL_BATCH ? [...batch, ...imgsz, ...arch] : [...imgsz, ...arch, ...batch];
  if (!out.length && c.device !== 'cpu') out.push({ kind: 'cpu', label: 'Review on the CPU', query: { device: 'cpu' } });
  return out;
}

export const fitsGpu = (bytes: number, gpuBytes: number) => bytes <= gpuBytes * (1 - OOM_HEADROOM);
export const oomScale = (failedBytes: number, gpuBytes: number): number => (failedBytes > 0 && failedBytes < gpuBytes * 1.05 ? (gpuBytes * 1.05) / failedBytes : 1);
export const oomCalibration = (failed: Pick<TrainConfig, 'arch' | 'imgsz' | 'batch' | 'amp' | 'device'>, gpuBytes: number | null): number =>
  !gpuBytes || failed.device === 'cpu' ? 1 : oomScale(referenceVram(failed.arch, failed.imgsz, failed.batch, failed.amp ?? false), gpuBytes);
export const forecastBytes = (f: VramForecast, scale: number) => (f.measured ? f.bytes : f.bytes * scale);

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

export async function largestFittingBatch(max: number, bytesAt: (batch: number) => Promise<number | null>, fits: (bytes: number) => boolean): Promise<BatchFit | null> {
  if (max < 1) return null;
  let lo = 0, hi = max, fitBytes = 0, missBytes = 0;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2), v = await bytesAt(mid);
    if (v === null) return null;
    if (fits(v)) (lo = mid, fitBytes = v); else (hi = mid - 1, missBytes = v);
  }
  return lo > 0 ? { batch: lo, bytes: fitBytes, fits: true } : { batch: 1, bytes: missBytes, fits: false };
}

export async function fitFixes(c: TrainConfig, gpuBytes: number | null, vramOf: VramOf, scale = 1): Promise<OomFix[]> {
  const base = oomFixes(c);
  if (!gpuBytes || c.device === 'cpu') return base;
  const fits = (v: number) => fitsGpu(v, gpuBytes);
  const out = await Promise.all(base.map(async (fix): Promise<OomFix> => {
    if (fix.kind === 'cpu') return { ...fix, fits: true };
    const change: Partial<TrainConfig> = fix.kind === 'imgsz' ? { imgsz: Number(fix.query.imgsz) } : fix.kind === 'arch' ? { arch: fix.query.arch as Arch } : {};
    const bytesAt = async (b: number) => { const f = await vramOf({ ...c, ...change, batch: b }); return f ? forecastBytes(f, scale) : null; };
    if (fix.kind !== 'batch') {
      const v = await bytesAt(c.batch);
      if (v === null) return fix;
      if (fits(v) || c.batch === 1) return { ...fix, vram: v, fits: fits(v) };
    }
    const found = await largestFittingBatch(c.batch - 1, bytesAt, fits);
    if (!found) return fix;
    if (!found.fits) return { ...fix, vram: found.bytes, fits: false };
    return fix.kind === 'batch'
      ? { ...fix, label: `Review with batch ${found.batch}`, query: { batch: String(found.batch) }, vram: found.bytes, fits: true }
      : { ...fix, label: `${fix.label}, batch ${found.batch}`, query: { ...fix.query, batch: String(found.batch) }, vram: found.bytes, fits: true };
  }));
  const fit = out.filter((f) => f.fits !== false);
  return fit.length ? fit : [{ kind: 'cpu', label: 'Review on the CPU', query: { device: 'cpu' }, fits: true }, ...out];
}

export const fitFix = async (c: TrainConfig, gpuBytes: number | null, vramOf: VramOf, scale = 1): Promise<OomFix | null> =>
  (await fitFixes(c, gpuBytes, vramOf, scale)).find((f) => f.fits === true && f.kind !== 'cpu') ?? null;
export const useLabel = (f: OomFix) => f.label.replace(/^Review (with|at|on) /, 'Use ');
export const retryPath = (runId: string, fix?: OomFix): string => `/runs/new?${new URLSearchParams({ from: runId, ...(fix?.query ?? {}) })}`;
export const failureCause = (run: { status: string; error: string | null; error_code?: string }): string | null =>
  run.status === 'failed' && isOom(run.error, run.error_code) ? OOM_LABEL : null;
