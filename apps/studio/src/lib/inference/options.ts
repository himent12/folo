// Inference presets & enhancement options (SAHI tiled inference and Test-Time Augmentation) shared by browser WASM, server API, and UI.
import type { BoxFusion, EffectiveInference, InferencePreset, InferenceTask, NmsKind, PresetProfileEntry, ScoreRule } from '$lib/api/types';

export type InferenceMode = 'standard' | 'sahi' | 'tta';
export type TtaScalePreset = 'multi' | 'single';
export type WasmPrecision = 'f32' | 'f16' | 'int8';
export type BrowserPrecision = 'auto' | WasmPrecision;
export const DEFAULT_INFERENCE_PRESET: InferencePreset = 'balanced';
export const INFERENCE_PRESET_OPTIONS: readonly { value: InferencePreset; label: string; tip: string }[] = [
  { value: 'fast', label: 'Fast', tip: 'Lowest latency: plain NMS (IoU 0.70) or NMS-free o2o top-k.' },
  { value: 'balanced', label: 'Balanced', tip: 'Checkpoint-aware default: SEBF + DFL-Rank (IoU 0.78) on COCO o2m, model-free SEBF on custom checkpoints.' },
  { value: 'accurate', label: 'Accurate', tip: 'Highest accuracy: adds RGB edge refinement on COCO o2m and analytical DFL-Loop on custom o2m.' },
];
export const BROWSER_PRECISION_OPTIONS: readonly { value: BrowserPrecision; label: string }[] = [
  { value: 'auto', label: 'Auto' }, { value: 'f32', label: 'f32' }, { value: 'f16', label: 'f16' }, { value: 'int8', label: 'INT8' },
];

export interface TileOptions { tileSize: number; overlap: number; fullImage: boolean }
export interface TtaOptions { hflip: boolean; scales: readonly number[] }
export interface InferenceConfig { preset?: InferencePreset; mode: InferenceMode; tile: TileOptions; tta: TtaOptions; precision?: BrowserPrecision }
export type InferenceMeta = { mode: 'sahi'; tile_size: number; overlap: number; full_image: boolean } | { mode: 'tta'; hflip: boolean; scales: number[] };
export interface WasmDetectOptions {
  preset?: InferencePreset; conf?: number; iou?: number; maxDet?: number; rect?: boolean; head?: 'o2m' | 'o2o';
  fusion?: BoxFusion; fusionIou?: number; score?: ScoreRule; nmsKind?: NmsKind; iouAlpha?: number; refineEdges?: boolean;
  perClassConf?: Record<number, number>; confInclusive?: boolean;
}
export interface WasmTileDetectOptions extends WasmDetectOptions { tileSize?: number; overlap?: number; fullImage?: boolean }
export interface WasmTtaDetectOptions extends WasmDetectOptions { hflip?: boolean; scales?: number[]; mergeIou?: number }
export interface WasmProfileOptions {
  budgetMs?: number; overridePreset?: InferencePreset; task?: InferenceTask; imgsz?: number; rect?: boolean;
  conf?: number; maxDet?: number; head?: 'o2m' | 'o2o'; warmup?: number; repeats?: number;
}
export interface ServerTilePayload { tile_width: number; tile_height: number; overlap_x: number; overlap_y: number; full_image: boolean; max_det: number }
export interface ServerTtaPayload { hflip: boolean; scales: number[]; merge_iou?: number; max_det: number }
export interface BaseDetectOptions {
  preset?: InferencePreset; conf: number; iou?: number; maxDet: number; rect?: boolean;
  perClassConf?: Readonly<Record<number, number>> | null; confInclusive?: boolean;
}

export const TILE_SIZE_OPTIONS = [320, 512, 640, 1024] as const, TILE_OVERLAP_OPTIONS = [0, 0.1, 0.2, 0.3] as const;
export const TTA_MULTI_SCALES = [0.83, 1.0, 1.17] as const, TTA_SINGLE_SCALES = [1.0] as const;
export const DEFAULT_TILE_OPTIONS: TileOptions = { tileSize: 640, overlap: 0.2, fullImage: true };
export const DEFAULT_TTA_OPTIONS: TtaOptions = { hflip: true, scales: [...TTA_MULTI_SCALES] };
export const DEFAULT_INFERENCE_CONFIG: InferenceConfig = { preset: DEFAULT_INFERENCE_PRESET, mode: 'standard', tile: { ...DEFAULT_TILE_OPTIONS }, tta: { hflip: DEFAULT_TTA_OPTIONS.hflip, scales: [...DEFAULT_TTA_OPTIONS.scales] } };

export const normalizeInferencePreset = (v: unknown): InferencePreset => (v === 'fast' || v === 'balanced' || v === 'accurate' ? v : DEFAULT_INFERENCE_PRESET);
export const inferencePresetLabel = (p: InferencePreset | null | undefined): string => (p === 'fast' ? 'Fast' : p === 'accurate' ? 'Accurate' : p === 'balanced' ? 'Balanced' : 'Custom');
export const checkpointProfileLabel = (profile: string | null | undefined): string =>
  profile === 'coco_o2m' ? 'COCO o2m' : profile === 'custom_o2m' ? 'Custom o2m' : profile === 'iou_head' ? 'IoU-head o2m' : profile === 'o2o' ? 'End-to-end o2o' : profile || 'Custom';
export function effectiveSummary(eff: EffectiveInference | null | undefined): string | null {
  if (!eff) return null;
  const parts: string[] = [inferencePresetLabel(eff.preset), checkpointProfileLabel(eff.checkpoint_profile)];
  if (eff.head === 'o2o') parts.push('top-k');
  else {
    if (eff.fusion !== 'none') parts.push(eff.fusion.toUpperCase());
    if (eff.score !== 'none') parts.push(eff.score);
    if (eff.nms_kind !== 'standard') parts.push(eff.nms_kind + (eff.nms_sigma == null ? '' : ` σ=${eff.nms_sigma.toFixed(2)}`));
    parts.push(`IoU ${eff.iou.toFixed(2)}`);
    if (eff.refine_edges) parts.push('edge refine');
  }
  return parts.join(' · ');
}

const mergeIou = (iou?: number) => (iou !== undefined && iou >= 0.99 ? 0.7 : iou);
export const ttaScalePreset = (scales: readonly number[]): TtaScalePreset => (scales.length === 1 && scales[0] === 1 ? 'single' : 'multi');
export const scalesForPreset = (preset: TtaScalePreset): number[] => [...(preset === 'single' ? TTA_SINGLE_SCALES : TTA_MULTI_SCALES)];
export const inferenceMetaOf = (cfg: InferenceConfig | null | undefined): InferenceMeta | undefined =>
  !cfg || cfg.mode === 'standard' ? undefined
  : cfg.mode === 'sahi' ? { mode: 'sahi', tile_size: cfg.tile.tileSize, overlap: cfg.tile.overlap, full_image: cfg.tile.fullImage }
  : { mode: 'tta', hflip: cfg.tta.hflip, scales: [...cfg.tta.scales] };
export const inferenceMetaKey = (meta: InferenceMeta | null | undefined): string =>
  !meta ? 'standard' : meta.mode === 'sahi' ? `sahi:${meta.tile_size}:${meta.overlap}:${meta.full_image ? 1 : 0}` : `tta:${meta.hflip ? 1 : 0}:${meta.scales.join(',')}`;
export const inferenceConfigKey = (cfg: InferenceConfig | null | undefined): string => inferenceMetaKey(inferenceMetaOf(cfg));
const ttaTag = (m: Extract<InferenceMeta, { mode: 'tta' }>) => `TTA ${m.scales.length}×${m.hflip ? ' + flip' : ''}`;
export const inferenceMetaLabel = (meta: InferenceMeta | null | undefined): string | null =>
  !meta ? null : meta.mode === 'sahi' ? `SAHI ${meta.tile_size}px · ${Math.round(meta.overlap * 100)}%${meta.full_image ? ' + full' : ''}` : ttaTag(meta);
export const inferenceShortTag = (meta: InferenceMeta | null | undefined): string | null =>
  !meta ? null : meta.mode === 'sahi' ? `SAHI ${meta.tile_size}px` : ttaTag(meta);

export function sanitizeWasmPerClassConf(map: Readonly<Record<number, number>> | null | undefined): Record<number, number> | undefined {
  if (!map) return undefined;
  const out: Record<number, number> = {};
  let count = 0;
  for (const [k, v] of Object.entries(map)) {
    if (!/^(?:0|[1-9]\d*)$/.test(k)) continue;
    const id = Number(k);
    if (Number.isSafeInteger(id) && id <= 0xffff_ffff && typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1) (out[id] = v, count++);
  }
  return count > 0 ? out : undefined;
}

export function toWasmDetectOptions(base: BaseDetectOptions): WasmDetectOptions {
  const perClassConf = sanitizeWasmPerClassConf(base.perClassConf);
  return {
    ...(base.preset !== undefined && { preset: base.preset }),
    conf: base.conf,
    ...(base.iou !== undefined && { iou: base.iou }),
    maxDet: base.maxDet,
    ...(typeof base.rect === 'boolean' && { rect: base.rect }),
    ...(perClassConf && { perClassConf }),
    ...(typeof base.confInclusive === 'boolean' && { confInclusive: base.confInclusive }),
  };
}
export const toWasmTileOptions = (base: BaseDetectOptions, tile: TileOptions): WasmTileDetectOptions => ({ ...toWasmDetectOptions(base), tileSize: tile.tileSize, overlap: tile.overlap, fullImage: tile.fullImage });
export const toWasmTtaOptions = (base: BaseDetectOptions, tta: TtaOptions): WasmTtaDetectOptions => ({ ...toWasmDetectOptions(base), hflip: tta.hflip, scales: [...tta.scales], mergeIou: mergeIou(base.iou) });
export const normalizeBrowserPrecision = (v: unknown): BrowserPrecision => (v === 'f32' || v === 'f16' || v === 'int8' ? v : 'auto');
export const toServerTilePayload = (tile: TileOptions, maxDet: number): ServerTilePayload => ({ tile_width: tile.tileSize, tile_height: tile.tileSize, overlap_x: tile.overlap, overlap_y: tile.overlap, full_image: tile.fullImage, max_det: maxDet });
export const toServerTtaPayload = (tta: TtaOptions, maxDet: number, iou?: number): ServerTtaPayload => ({ hflip: tta.hflip, scales: [...tta.scales], merge_iou: mergeIou(iou), max_det: maxDet });

const sameProfileExec = (a: PresetProfileEntry, b: PresetProfileEntry) =>
  a.effective.fusion === b.effective.fusion && a.effective.score === b.effective.score && a.effective.refine_edges === b.effective.refine_edges && a.effective.iou === b.effective.iou;

/** Picks the best distinct preset meeting `budget` (or the fastest when all exceed it) and formats its summary reason. */
export function selectProfilePreset(
  presets: readonly PresetProfileEntry[], budget: number | null,
  fallback: { recommended: InferencePreset; meets_budget: boolean | null; reason: string },
): { recommended: InferencePreset; meets_budget: boolean | null; reason: string } {
  if (budget === null) return fallback;
  const bStr = budget >= 1 ? budget.toFixed(1) : budget >= 0.05 ? budget.toFixed(2) : String(budget);
  const distinct = presets.filter((e, i) => !presets.slice(0, i).some((p) => sameProfileExec(p, e)));
  const pick = [...distinct].reverse().find((e) => e.median_ms <= budget);
  if (pick) return { recommended: pick.preset, meets_budget: true, reason: `${pick.preset} meets the ${bStr} ms budget (median ${pick.median_ms.toFixed(2)} ms, p90 ${pick.p90_ms.toFixed(2)} ms)` };
  const fastest = distinct.reduce((best, cur) => (cur.median_ms < best.median_ms ? cur : best), distinct[0]!);
  return { recommended: fastest.preset, meets_budget: false, reason: `fastest measured preset (${fastest.preset}, median ${fastest.median_ms.toFixed(2)} ms) exceeds the ${bStr} ms budget` };
}
