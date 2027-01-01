// Measured throughput and run-estimate provenance/wording shared across screens (docs/API.md).
import type { Api } from '$lib/api/client';
import { hasFeature as hasServerFeature } from '$lib/api/queue';
import type { Arch, InferThroughput, RunEstimate, SystemInfo, ThroughputTable, TrainThroughput } from '$lib/api/types';
import { ago, num } from '$lib/format';

export type ThroughputFeature = 'throughput' | 'run_estimate' | 'benchmark';
export const hasFeature = (sys: SystemInfo | null | undefined, f: ThroughputFeature) => hasServerFeature(sys, f);

export async function loadThroughput(api: Api, signal?: AbortSignal): Promise<ThroughputTable | null> {
  try {
    const sys = await api.system(signal);
    return hasFeature(sys, 'throughput') ? await api.throughput(signal) : null;
  } catch (e) {
    if (e instanceof DOMException && e.name === 'AbortError') throw e;
    return null;
  }
}

export const measuredHere = (t: ThroughputTable, r: TrainThroughput | InferThroughput): boolean =>
  r.source === 'measured' && (r.device === t.device ? r.measured_on === t.device_name : r.device === 'cpu');
export const measuredRows = (t: ThroughputTable) => ({
  training: t.training.filter((r) => r.source === 'measured'),
  inference: t.inference.filter((r) => r.source === 'measured'),
});
const matchesRow = (t: ThroughputTable, r: TrainThroughput | InferThroughput, arch: Arch, imgsz: number) =>
  r.arch === arch && r.imgsz === imgsz && r.device === t.device && measuredHere(t, r);
export const measuredLatency = (t: ThroughputTable | null | undefined, arch: Arch, imgsz = 640): InferThroughput | undefined =>
  t?.inference.filter((r) => matchesRow(t, r, arch, imgsz)).sort((a, b) => b.samples - a.samples)[0];
export const measuredTraining = (t: ThroughputTable | null | undefined, arch: Arch, imgsz = 640): TrainThroughput | undefined =>
  t?.training.filter((r) => !r.amp && matchesRow(t, r, arch, imgsz)).sort((a, b) => Math.abs(a.batch - 16) - Math.abs(b.batch - 16) || b.samples - a.samples)[0];

export const latencyMs = (x: number) => `${num(x, x < 10 ? 2 : 1)} ms`;
export const latencyRange = (lo: number, hi: number) => `${num(lo, lo < 10 ? 2 : 1)}–${num(hi, hi < 10 ? 2 : 1)} ms`;

const minutes = (s: number, up: boolean) => Math.max(1, up ? Math.ceil(s / 60) : Math.floor(s / 60));
const hours = (s: number) => (s / 3600).toFixed(s < 36_000 ? 1 : 0);

export function timeRange(lo: number, hi: number): string {
  const a = Math.max(0, Math.min(lo, hi)), b = Math.max(lo, hi);
  if (b < 60) return 'under 1 min';
  if (b < 3600) { const [x, y] = [minutes(a, false), minutes(b, true)]; return x === y ? `~${x} min` : `${x}–${y} min`; }
  if (a >= 3600) { const [x, y] = [hours(a), hours(b)]; return x === y ? `~${x} h` : `${x}–${y} h`; }
  return `${minutes(a, false)} min – ${hours(b)} h`;
}

export const thisDevice = (device: string) => (device === 'cpu' ? 'this CPU' : 'this GPU');
export const referenceBasis = (sameModel: boolean, cpu: boolean) =>
  sameModel ? 'Reference benchmarks · not run here yet' : `Wide range: not run on this ${cpu ? 'CPU' : 'GPU'} yet`;

export function basisLine(e: RunEstimate): string {
  const b = e.basis;
  if (b.source === 'measured' && b.exact) return `Measured on ${thisDevice(e.device)} · ${num(b.samples)} ${b.samples === 1 ? 'sample' : 'samples'}`;
  if (b.source === 'measured')
    return e.confidence === 'low' ? `Wide range: scaled from ${b.arch} at ${b.imgsz} px` : `Scaled from ${b.arch} at ${b.imgsz} px on ${thisDevice(e.device)}`;
  return referenceBasis(b.measured_on === e.device_name, e.device === 'cpu');
}

export const confidenceLine = (e: RunEstimate): string =>
  e.confidence === 'high' ? 'Measured here with these very settings, so the range is narrow.'
    : e.confidence === 'medium' ? 'Measured here, but with few samples or nearby settings: a wider range.'
      : 'Nothing close to these settings was measured here: a wide range.';
export const updatedWords = (r: { updated: string | null }, now = Date.now()) => (r.updated ? ago(r.updated, now) : 'reference');
