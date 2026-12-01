// Tab-scoped Playground session memory, Model Detail threshold handoff, and URL query serialization/parsing.
import { hub } from '$lib/api/index';
import type { Dataset, DatasetImage as Img, Prediction, Split } from '$lib/api/types';
import type { InferenceConfig } from '$lib/inference/browser';
import type { CompareViewMode } from './compare';
import { isFiniteUnit, normalizePerClassConf, parseClassId, roundConf, sortedClassIds, type PerClassConfMap } from './perClassConf';
import { DEFAULTS } from './predict';
import type { Source } from './source';

export type KeptSource = { kind: 'file'; file: Blob; name: string; width: number; height: number } | { kind: 'dataset'; ds: Dataset; img: Img; at?: number };

export interface Session {
  source: KeptSource | null;
  pred: Prediction | null;
  runOn: string;
  inference?: InferenceConfig;
  conf: number;
  iou: number;
  maxDet: number;
  perClassConf?: PerClassConfMap;
  perClassModelId?: string | null;
  perClassClasses?: string[];
  labels: boolean;
  scores: boolean;
  truth: boolean;
  hidden: number[];
}

export interface ThresholdHandoff { modelId: string; modelName?: string; globalConf: number; perClassConf: PerClassConfMap; classes: string[] }
export interface ImageRef { dataset: string; image: string; split: Split; at: number | null }
export interface FromUrl { model: string | null; image: ImageRef | null; conf: number | null; iou: number | null; maxDet: number | null }
export interface CompareFromUrl { compare: boolean; modelB: string | null; view: CompareViewMode | null }

export const HANDOFF_TTL_MS = 30_000;
const MAX_PCC_URL_LEN = 1200, SPLITS: readonly string[] = ['train', 'val', 'test'], PAGE = 200, MAX_PAGES = 25;

let kept: { server: string; session: Session } | null = null;
let stagedHandoff: { server: string; stagedAt: number; handoff: ThresholdHandoff } | null = null;

export const session = {
  get: (): Session | null => (kept?.server === hub.server ? kept.session : null),
  set: (s: Session | null) => void (kept = s && { server: hub.server, session: s }),
};

export function stageThresholdHandoff(h: ThresholdHandoff): void {
  stagedHandoff = {
    server: hub.server,
    stagedAt: Date.now(),
    handoff: { ...h, globalConf: roundConf(h.globalConf), perClassConf: normalizePerClassConf(h.perClassConf), classes: [...h.classes] },
  };
}

export function consumeThresholdHandoff(modelId: string | null): ThresholdHandoff | null {
  const pending = stagedHandoff;
  stagedHandoff = null;
  if (!pending || pending.server !== hub.server || Date.now() - pending.stagedAt > HANDOFF_TTL_MS || !modelId || pending.handoff.modelId !== modelId) return null;
  return pending.handoff;
}

export function serializePerClassParam(map: Readonly<Record<number, number>> | null | undefined): string | null {
  const norm = normalizePerClassConf(map), ids = sortedClassIds(norm);
  if (!ids.length) return null;
  const encoded = ids.map((id) => `${id}:${norm[id]!}`).join(',');
  return encoded.length <= MAX_PCC_URL_LEN ? encoded : null;
}

export function perClassFromUrl(q: URLSearchParams): PerClassConfMap | null {
  if (!q.has('pcc')) return null;
  const raw = q.get('pcc') ?? '';
  if (!raw.trim()) return {};
  const out: PerClassConfMap = {};
  for (const token of raw.split(',')) {
    const trimmed = token.trim(), colon = trimmed.indexOf(':');
    if (colon <= 0) continue;
    const id = parseClassId(trimmed.slice(0, colon).trim()), vStr = trimmed.slice(colon + 1).trim(), v = vStr ? Number(vStr) : NaN;
    if (id !== null && isFiniteUnit(v)) out[id] = roundConf(v);
  }
  return Object.keys(out).length ? out : null;
}

export const keep = (s: Source | null): KeptSource | null =>
  !s ? null : s.kind === 'file' ? { kind: 'file', file: s.file, name: s.name, width: s.width, height: s.height } : s;

export const restore = (s: KeptSource): Source => (s.kind === 'file' ? { ...s, url: URL.createObjectURL(s.file) } : s);

function numberParam(q: URLSearchParams, key: string, min: number, max: number): number | null {
  const raw = q.get(key), v = raw === null || !raw.trim() ? NaN : Number(raw);
  return Number.isFinite(v) && v >= min && v <= max ? v : null;
}

export function fromUrl(q: URLSearchParams): FromUrl {
  const dataset = q.get('dataset'), image = q.get('image'), split = q.get('split') ?? 'val', at = numberParam(q, 'at', 0, Number.MAX_SAFE_INTEGER);
  return {
    model: q.get('model') || null,
    image: dataset && image && SPLITS.includes(split) ? { dataset, image, split: split as Split, at: at === null ? null : Math.floor(at) } : null,
    conf: numberParam(q, 'conf', 0, 1),
    iou: numberParam(q, 'iou', 0.05, 0.95),
    maxDet: numberParam(q, 'max', 1, 300),
  };
}

export function compareFromUrl(q: URLSearchParams): CompareFromUrl {
  const rawView = q.get('view');
  return {
    compare: q.get('compare') === '1' || q.get('compare') === 'true',
    modelB: q.get('modelB') || null,
    view: rawView === 'split' || rawView === 'side-by-side' ? rawView : null,
  };
}

export function playgroundPath(s: {
  model: string | null;
  source: Source | null;
  imageRef?: ImageRef | null;
  conf: number;
  iou: number;
  maxDet: number;
  perClassConf?: Readonly<Record<number, number>> | null;
  explicitConf?: boolean;
  explicitPerClass?: boolean;
  compare?: boolean;
  modelB?: string | null;
  view?: CompareViewMode;
}): string {
  const q = new URLSearchParams();
  if (s.model) q.set('model', s.model);
  if (s.compare) {
    q.set('compare', '1');
    if (s.modelB) q.set('modelB', s.modelB);
    if (s.view && s.view !== 'side-by-side') q.set('view', s.view);
  }
  const ref = s.imageRef ?? (s.source?.kind === 'dataset' ? { dataset: s.source.ds.id, image: s.source.img.id, split: s.source.img.split, at: s.source.at ?? null } : null);
  if (ref) {
    q.set('dataset', ref.dataset); q.set('image', ref.image); q.set('split', ref.split);
    if (ref.at !== null) q.set('at', String(ref.at));
  }
  const normPcc = normalizePerClassConf(s.perClassConf), pccCount = Object.keys(normPcc).length, pcc = serializePerClassParam(normPcc);
  if (s.conf !== DEFAULTS.conf || s.explicitConf || pccCount > 0) q.set('conf', String(s.conf));
  if (s.iou !== DEFAULTS.iou) q.set('iou', String(s.iou));
  if (s.maxDet !== DEFAULTS.maxDet) q.set('max', String(s.maxDet));
  if (pcc !== null) q.set('pcc', pcc);
  else if (s.explicitPerClass && pccCount === 0) q.set('pcc', '');
  const qs = String(q);
  return `/playground${qs ? `?${qs}` : ''}`;
}

export async function findImage(ref: ImageRef, signal?: AbortSignal): Promise<{ ds: Dataset; img: Img; at: number } | null> {
  const ds = await hub.api.dataset(ref.dataset, signal);
  if (ref.at !== null) {
    const img = (await hub.api.datasetImages(ds.id, { split: ref.split, offset: ref.at, limit: 1 }, signal)).images[0];
    if (img?.id === ref.image) return { ds, img, at: ref.at };
  }
  for (let p = 0; p < MAX_PAGES; p++) {
    const page = await hub.api.datasetImages(ds.id, { split: ref.split, offset: p * PAGE, limit: PAGE }, signal);
    const i = page.images.findIndex((x) => x.id === ref.image);
    if (i >= 0) return { ds, img: page.images[i]!, at: p * PAGE + i };
    if ((p + 1) * PAGE >= page.total) break;
  }
  return null;
}
