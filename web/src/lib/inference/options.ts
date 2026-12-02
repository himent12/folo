// Inference enhancement options (SAHI tiled inference and Test-Time Augmentation) shared by browser WASM, server API, and UI.
export type InferenceMode = 'standard' | 'sahi' | 'tta';
export type TtaScalePreset = 'multi' | 'single';
export type WasmPrecision = 'f32' | 'f16' | 'int8';
export type BrowserPrecision = 'auto' | WasmPrecision;

export const BROWSER_PRECISION_OPTIONS: readonly { value: BrowserPrecision; label: string }[] = [
  { value: 'auto', label: 'Auto' }, { value: 'f32', label: 'f32' }, { value: 'f16', label: 'f16' }, { value: 'int8', label: 'INT8' },
];

export interface TileOptions { tileSize: number; overlap: number; fullImage: boolean }
export interface TtaOptions { hflip: boolean; scales: readonly number[] }
export interface InferenceConfig { mode: InferenceMode; tile: TileOptions; tta: TtaOptions; precision?: BrowserPrecision }
export type InferenceMeta = { mode: 'sahi'; tile_size: number; overlap: number; full_image: boolean } | { mode: 'tta'; hflip: boolean; scales: number[] };
export interface WasmDetectOptions { conf?: number; iou?: number; maxDet?: number; perClassConf?: Record<number, number>; confInclusive?: boolean }
export interface WasmTileDetectOptions extends WasmDetectOptions { tileSize?: number; overlap?: number; fullImage?: boolean }
export interface WasmTtaDetectOptions extends WasmDetectOptions { hflip?: boolean; scales?: number[]; mergeIou?: number }
export interface ServerTilePayload { tile_width: number; tile_height: number; overlap_x: number; overlap_y: number; full_image: boolean; max_det: number }
export interface ServerTtaPayload { hflip: boolean; scales: number[]; merge_iou: number; max_det: number }
export interface BaseDetectOptions { conf: number; iou: number; maxDet: number; perClassConf?: Readonly<Record<number, number>> | null; confInclusive?: boolean }

export const TILE_SIZE_OPTIONS = [320, 512, 640, 1024] as const;
export const TILE_OVERLAP_OPTIONS = [0, 0.1, 0.2, 0.3] as const;
export const TTA_MULTI_SCALES = [0.83, 1.0, 1.17] as const;
export const TTA_SINGLE_SCALES = [1.0] as const;
export const DEFAULT_TILE_OPTIONS: TileOptions = { tileSize: 640, overlap: 0.2, fullImage: true };
export const DEFAULT_TTA_OPTIONS: TtaOptions = { hflip: true, scales: [...TTA_MULTI_SCALES] };
export const DEFAULT_INFERENCE_CONFIG: InferenceConfig = { mode: 'standard', tile: { ...DEFAULT_TILE_OPTIONS }, tta: { hflip: DEFAULT_TTA_OPTIONS.hflip, scales: [...DEFAULT_TTA_OPTIONS.scales] } };

const mergeIou = (iou: number) => (iou >= 0.99 ? 0.7 : iou);
export const ttaScalePreset = (scales: readonly number[]): TtaScalePreset => (scales.length === 1 && scales[0] === 1 ? 'single' : 'multi');
export const scalesForPreset = (preset: TtaScalePreset): number[] => (preset === 'single' ? [...TTA_SINGLE_SCALES] : [...TTA_MULTI_SCALES]);
export const inferenceMetaOf = (cfg: InferenceConfig | null | undefined): InferenceMeta | undefined =>
  !cfg || cfg.mode === 'standard' ? undefined
  : cfg.mode === 'sahi' ? { mode: 'sahi', tile_size: cfg.tile.tileSize, overlap: cfg.tile.overlap, full_image: cfg.tile.fullImage }
  : { mode: 'tta', hflip: cfg.tta.hflip, scales: [...cfg.tta.scales] };
export const inferenceMetaKey = (meta: InferenceMeta | null | undefined): string =>
  !meta ? 'standard' : meta.mode === 'sahi' ? `sahi:${meta.tile_size}:${meta.overlap}:${meta.full_image ? 1 : 0}` : `tta:${meta.hflip ? 1 : 0}:${meta.scales.join(',')}`;
export const inferenceConfigKey = (cfg: InferenceConfig | null | undefined): string => inferenceMetaKey(inferenceMetaOf(cfg));
export const inferenceMetaLabel = (meta: InferenceMeta | null | undefined): string | null =>
  !meta ? null : meta.mode === 'sahi' ? `SAHI ${meta.tile_size}px · ${Math.round(meta.overlap * 100)}%${meta.full_image ? ' + full' : ''}` : `TTA ${meta.scales.length}×${meta.hflip ? ' + flip' : ''}`;
export const inferenceShortTag = (meta: InferenceMeta | null | undefined): string | null =>
  !meta ? null : meta.mode === 'sahi' ? `SAHI ${meta.tile_size}px` : `TTA ${meta.scales.length}×${meta.hflip ? ' + flip' : ''}`;

const CANONICAL_CLASS_ID = /^(?:0|[1-9]\d*)$/;
export function sanitizeWasmPerClassConf(map: Readonly<Record<number, number>> | null | undefined): Record<number, number> | undefined {
  if (!map) return undefined;
  const out: Record<number, number> = {};
  let count = 0;
  for (const [k, v] of Object.entries(map)) {
    if (!CANONICAL_CLASS_ID.test(k)) continue;
    const id = Number(k);
    if (!Number.isSafeInteger(id) || id > 0xffff_ffff || typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 1) continue;
    out[id] = v; count++;
  }
  return count > 0 ? out : undefined;
}

export function toWasmDetectOptions(base: BaseDetectOptions): WasmDetectOptions {
  const perClassConf = sanitizeWasmPerClassConf(base.perClassConf);
  return { conf: base.conf, iou: base.iou, maxDet: base.maxDet, ...(perClassConf ? { perClassConf } : {}), ...(typeof base.confInclusive === 'boolean' ? { confInclusive: base.confInclusive } : {}) };
}
export const toWasmTileOptions = (base: BaseDetectOptions, tile: TileOptions): WasmTileDetectOptions => ({ ...toWasmDetectOptions(base), tileSize: tile.tileSize, overlap: tile.overlap, fullImage: tile.fullImage });
export const toWasmTtaOptions = (base: BaseDetectOptions, tta: TtaOptions): WasmTtaDetectOptions => ({ ...toWasmDetectOptions(base), hflip: tta.hflip, scales: [...tta.scales], mergeIou: mergeIou(base.iou) });
export const normalizeBrowserPrecision = (v: unknown): BrowserPrecision => (v === 'f32' || v === 'f16' || v === 'int8' ? v : 'auto');
export const toServerTilePayload = (tile: TileOptions, maxDet: number): ServerTilePayload => ({ tile_width: tile.tileSize, tile_height: tile.tileSize, overlap_x: tile.overlap, overlap_y: tile.overlap, full_image: tile.fullImage, max_det: maxDet });
export const toServerTtaPayload = (tta: TtaOptions, maxDet: number, iou: number): ServerTtaPayload => ({ hflip: tta.hflip, scales: [...tta.scales], merge_iou: mergeIou(iou), max_det: maxDet });
