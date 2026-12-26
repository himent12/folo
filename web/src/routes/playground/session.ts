// Tab-scoped Playground session memory, Model Detail threshold handoff, URL query serialization/parsing, and live URL sync.
import { effect, onCleanup, signal, untrack, type Signal } from 'fw';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { Dataset, DatasetImage as Img, InferencePreset, Prediction, Split } from '$lib/api/types';
import { DEFAULT_INFERENCE_PRESET, inferenceMetaKey, type InferenceConfig } from '$lib/inference/browser';
import { router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import { formatConfThreshold, isFiniteUnit, normalizePerClassConf, parseClassId, roundConf, sortedClassIds, type PerClassConfMap } from './perClassConf';
import { takePlaygroundImage } from './openImage';
import { DEFAULTS, predPresetKey, type Source } from './predict';
import type { CompareViewMode } from './useCompare';

type KeptSource = { kind: 'file'; file: Blob; name: string; width: number; height: number } | { kind: 'dataset'; ds: Dataset; img: Img; at?: number };
export interface Session {
  source: KeptSource | null; pred: Prediction | null; runOn: string; inference?: InferenceConfig;
  conf: number; iou: number; iouOverridden?: boolean; maxDet: number; perClassConf?: PerClassConfMap; perClassModelId?: string | null; perClassClasses?: string[];
  labels: boolean; scores: boolean; truth: boolean; hidden: number[];
}
interface ThresholdHandoff { modelId: string; modelName?: string; globalConf: number; perClassConf: PerClassConfMap; classes: string[] }
interface ImageRef { dataset: string; image: string; split: Split; at: number | null }
interface FromUrl { model: string | null; image: ImageRef | null; conf: number | null; iou: number | null; maxDet: number | null }

export const HANDOFF_TTL_MS = 30_000, URL_DELAY_MS = 300;
const MAX_PCC_URL_LEN = 1200, SPLITS: readonly string[] = ['train', 'val', 'test'], PAGE = 200, MAX_PAGES = 25;

let kept: { server: string; session: Session } | null = null;
let stagedHandoff: { server: string; stagedAt: number; handoff: ThresholdHandoff } | null = null;

export const session = {
  get: (): Session | null => (kept?.server === hub.server ? kept.session : null),
  set: (s: Session | null) => void (kept = s && { server: hub.server, session: s }),
};

export function stageThresholdHandoff(h: ThresholdHandoff): void {
  stagedHandoff = {
    server: hub.server, stagedAt: Date.now(),
    handoff: { ...h, globalConf: roundConf(h.globalConf), perClassConf: normalizePerClassConf(h.perClassConf), classes: [...h.classes] },
  };
}

export function consumeThresholdHandoff(modelId: string | null): ThresholdHandoff | null {
  const pending = stagedHandoff;
  stagedHandoff = null;
  return pending && pending.server === hub.server && Date.now() - pending.stagedAt <= HANDOFF_TTL_MS && modelId && pending.handoff.modelId === modelId ? pending.handoff : null;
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

const keep = (s: Source | null): KeptSource | null => (!s ? null : s.kind === 'file' ? { kind: 'file', file: s.file, name: s.name, width: s.width, height: s.height } : s);
const restore = (s: KeptSource): Source => (s.kind === 'file' ? { ...s, url: URL.createObjectURL(s.file) } : s);
const numberParam = (q: URLSearchParams, key: string, min: number, max: number): number | null => {
  const raw = q.get(key), v = raw === null || !raw.trim() ? NaN : Number(raw);
  return Number.isFinite(v) && v >= min && v <= max ? v : null;
};

export function fromUrl(q: URLSearchParams): FromUrl {
  const dataset = q.get('dataset'), image = q.get('image'), split = q.get('split') ?? 'val', at = numberParam(q, 'at', 0, Number.MAX_SAFE_INTEGER);
  return {
    model: q.get('model') || null,
    image: dataset && image && SPLITS.includes(split) ? { dataset, image, split: split as Split, at: at === null ? null : Math.floor(at) } : null,
    conf: numberParam(q, 'conf', 0, 1), iou: numberParam(q, 'iou', 0.05, 0.95), maxDet: numberParam(q, 'max', 1, 300),
  };
}

export function presetFromUrl(q: URLSearchParams): InferencePreset | null {
  const raw = q.get('preset')?.trim().toLowerCase();
  return raw === 'fast' || raw === 'balanced' || raw === 'accurate' ? raw : null;
}

const compareFromUrl = (q: URLSearchParams) => {
  const rawView = q.get('view');
  return { compare: q.get('compare') === '1' || q.get('compare') === 'true', modelB: q.get('modelB') || null, view: rawView === 'split' || rawView === 'side-by-side' ? (rawView as CompareViewMode) : null };
};

export function playgroundPath(s: {
  model: string | null; source: Source | null; imageRef?: ImageRef | null;
  conf: number; iou: number; iouOverridden?: boolean; o2o?: boolean; maxDet: number; preset?: InferencePreset | null; perClassConf?: Readonly<Record<number, number>> | null;
  explicitConf?: boolean; explicitPerClass?: boolean; compare?: boolean; modelB?: string | null; view?: CompareViewMode;
}): string {
  const q = new URLSearchParams();
  if (s.model) q.set('model', s.model);
  if (s.preset && s.preset !== DEFAULT_INFERENCE_PRESET) q.set('preset', s.preset);
  if (s.compare) { q.set('compare', '1'); if (s.modelB) q.set('modelB', s.modelB); if (s.view && s.view !== 'side-by-side') q.set('view', s.view); }
  const ref = s.imageRef ?? (s.source?.kind === 'dataset' ? { dataset: s.source.ds.id, image: s.source.img.id, split: s.source.img.split, at: s.source.at ?? null } : null);
  if (ref) { q.set('dataset', ref.dataset); q.set('image', ref.image); q.set('split', ref.split); if (ref.at !== null) q.set('at', String(ref.at)); }
  const normPcc = normalizePerClassConf(s.perClassConf), pccCount = Object.keys(normPcc).length, pcc = serializePerClassParam(normPcc);
  if (s.conf !== DEFAULTS.conf || s.explicitConf || pccCount > 0) q.set('conf', String(s.conf));
  if (s.iouOverridden && !s.o2o) q.set('iou', String(s.iou));
  if (s.maxDet !== DEFAULTS.maxDet) q.set('max', String(s.maxDet));
  if (pcc !== null) q.set('pcc', pcc);
  else if (s.explicitPerClass && pccCount === 0) q.set('pcc', '');
  const qs = String(q);
  return `/playground${qs ? `?${qs}` : ''}`;
}

async function findImage(ref: ImageRef, sig?: AbortSignal): Promise<{ ds: Dataset; img: Img; at: number } | null> {
  const ds = await hub.api.dataset(ref.dataset, sig);
  if (ref.at !== null) {
    const img = (await hub.api.datasetImages(ds.id, { split: ref.split, offset: ref.at, limit: 1 }, sig)).images[0];
    if (img?.id === ref.image) return { ds, img, at: ref.at };
  }
  for (let p = 0; p < MAX_PAGES; p++) {
    const page = await hub.api.datasetImages(ds.id, { split: ref.split, offset: p * PAGE, limit: PAGE }, sig);
    const i = page.images.findIndex((x) => x.id === ref.image);
    if (i >= 0) return { ds, img: page.images[i]!, at: p * PAGE + i };
    if ((p + 1) * PAGE >= page.total) break;
  }
  return null;
}

export interface Kept {
  source: Signal<Source | null>; pred: Signal<Prediction | null>; predMatchesSource?: () => boolean; runOn: Signal<string>;
  inference?: { config: () => InferenceConfig; restore: (cfg: InferenceConfig) => void; preset?: Signal<InferencePreset> };
  conf: Signal<number>; iou: Signal<number>; iouOverridden?: Signal<boolean>; o2o?: () => boolean; maxDet: Signal<number>; perClassConf?: Signal<PerClassConfMap>;
  classes?: () => string[]; onRestorePerClassOrigin?: (origin: { modelId: string | null; classes: string[] }) => void;
  labels: Signal<boolean>; scores: Signal<boolean>; truth: Signal<boolean>; hidden: Signal<Set<number>>;
  compare?: Signal<boolean>; modelB?: () => string | null; pickModelB?: (id: string) => void; compareView?: Signal<CompareViewMode>;
  setFiles: (files: readonly File[]) => void;
  setSource: (s: Source) => void; choose: () => () => boolean; model: () => string | null; pickModel: (id: string) => void;
  onModelUrl?: (write: (id: string) => void) => void;
}

const sourceKey = (s: Source) => (s.kind === 'file' ? `file:${s.name}:${s.file.size}` : `ds:${s.ds.id}:${s.img.id}`);

/** Restores and persists Playground session/URL state; returns a one-shot `restored(...)` reuse check. */
export function keepSession(k: Kept): (model: string, s: Source, runOn: string, infKey?: string, presetKey?: string) => boolean {
  const saved = session.get(), url = fromUrl(router.route.query), urlPcc = perClassFromUrl(router.route.query), urlPreset = presetFromUrl(router.route.query);
  const handoff = consumeThresholdHandoff(url.model);
  let perClassOrigin: { modelId: string | null; classes: string[] } | null = null;
  let keepExplicitConf = false, keepExplicitEmptyPcc = false;

  const setPcc = (map: PerClassConfMap, origin: { modelId: string | null; classes: string[] } | null, notifyOrigin = !!origin) => {
    perClassOrigin = origin;
    if (notifyOrigin) k.onRestorePerClassOrigin?.(origin ?? { modelId: null, classes: [] });
    k.perClassConf?.set(normalizePerClassConf(map));
  };

  const applyCompare = (q: URLSearchParams, live: boolean) => {
    if (!k.compare) return;
    const c = compareFromUrl(q);
    if (live) { k.compare.set(c.compare); k.compareView?.set(c.view ?? 'side-by-side'); }
    else { if (c.compare) k.compare.set(true); if (c.view) k.compareView?.set(c.view); }
    if (c.modelB) k.pickModelB?.(c.modelB);
  };

  const applyHandoff = (h: ThresholdHandoff, notify: boolean) => {
    const norm = normalizePerClassConf(h.perClassConf);
    keepExplicitConf = true; keepExplicitEmptyPcc = !Object.keys(norm).length;
    setPcc(norm, { modelId: h.modelId, classes: [...h.classes] }, true);
    if (notify) {
      const n = Object.keys(norm).length, from = h.modelName ? ` from ${h.modelName}` : '';
      toast.clear('model-thresholds');
      toast.success(
        'Calibrated thresholds applied',
        n > 0 ? `Global ${formatConfThreshold(h.globalConf)} and ${n} ${n === 1 ? 'class threshold' : 'class thresholds'}${from}.` : `Global confidence ${formatConfThreshold(h.globalConf)}${from}.`,
        undefined, { key: 'playground-thresholds' },
      );
    }
  };

  applyCompare(router.route.query, false);
  if (saved) { k.labels.set(saved.labels); k.scores.set(saved.scores); k.truth.set(saved.truth); k.runOn.set(saved.runOn); if (saved.inference) k.inference?.restore(saved.inference); }
  if (urlPreset) k.inference?.preset?.set(urlPreset);

  keepExplicitConf = handoff !== null || url.conf === DEFAULTS.conf;
  keepExplicitEmptyPcc = (handoff !== null && !Object.keys(handoff.perClassConf).length) || (urlPcc !== null && !Object.keys(urlPcc).length);
  if (handoff && k.perClassConf) applyHandoff(handoff, true);
  else if (urlPcc !== null && k.perClassConf) setPcc(urlPcc, url.model ? { modelId: url.model, classes: [] } : null);
  else if (saved?.perClassConf && k.perClassConf) setPcc(saved.perClassConf, { modelId: saved.perClassModelId ?? saved.pred?.model_id ?? null, classes: [...(saved.perClassClasses ?? [])] }, true);
  k.conf.set(handoff?.globalConf ?? url.conf ?? saved?.conf ?? DEFAULTS.conf);
  const restoreIou = !urlPreset && saved?.iouOverridden;
  k.iou.set(url.iou ?? (restoreIou ? saved.iou : DEFAULTS.iou));
  k.iouOverridden?.set(url.iou !== null || !!restoreIou);
  k.maxDet.set(url.maxDet ?? saved?.maxDet ?? DEFAULTS.maxDet);

  const linking = signal<{ ref: ImageRef; live: () => boolean } | null>(null);
  const failedLink = signal<{ ref: ImageRef; live: () => boolean } | null>(null);
  const activeImageRef = (peek: boolean): ImageRef | null => {
    const l = peek ? linking.peek() : linking.get(), f = peek ? failedLink.peek() : failedLink.get();
    return l?.live() ? l.ref : f?.live() ? f.ref : null;
  };
  let lookup: AbortController | null = null;
  const cancelLink = () => { lookup?.abort(); lookup = null; linking.set(null); failedLink.set(null); };

  function follow(ref: ImageRef) {
    lookup?.abort(); failedLink.set(null);
    const ctrl = (lookup = new AbortController()), link = { ref, live: k.choose() };
    linking.set(link);
    const settle = (show: () => void) => { if (ctrl.signal.aborted) return; lookup = null; linking.set(null); if (link.live()) show(); };
    findImage(ref, ctrl.signal).then(
      (found) => settle(() => found ? k.setSource({ kind: 'dataset', ...found }) : toast.info('The linked image was not found', 'It is no longer in its dataset. Pick another image.')),
      (e: unknown) => settle(() => {
        const gone = e instanceof ApiError && e.status === 404;
        if (!gone) failedLink.set(link);
        toast.info('The linked image could not be loaded', gone ? 'Its dataset may have been removed. Pick another image.' : 'Reload to try again, or pick another image.');
      }),
    );
  }
  onCleanup(() => lookup?.abort());

  let reuse: string | null = null;
  const incoming = takePlaygroundImage();
  const keptSrc = saved?.source ?? null;
  if (incoming) k.setFiles([incoming]);
  else if (keptSrc && (!url.image || (keptSrc.kind === 'dataset' && keptSrc.ds.id === url.image.dataset && keptSrc.img.id === url.image.image))) {
    const s = restore(keptSrc);
    k.setSource(s);
    if (saved?.pred) { k.pred.set(saved.pred); k.hidden.set(new Set(saved.hidden)); reuse = `${saved.pred.model_id}|${sourceKey(s)}|${saved.runOn}|${inferenceMetaKey(saved.pred.inference)}|${predPresetKey(saved.pred)}`; }
  } else if (url.image) follow(url.image);

  function apply(u: FromUrl, q: URLSearchParams, skipModel = false) {
    const extHandoff = consumeThresholdHandoff(u.model), extPcc = perClassFromUrl(q);
    if (!skipModel && u.model) k.pickModel(u.model);
    applyCompare(q, true);
    if (extHandoff && k.perClassConf) { applyHandoff(extHandoff, false); k.conf.set(extHandoff.globalConf); }
    else {
      keepExplicitConf = u.conf === DEFAULTS.conf; keepExplicitEmptyPcc = extPcc !== null && !Object.keys(extPcc).length;
      if (k.perClassConf) setPcc(extPcc ?? {}, u.model ? { modelId: u.model, classes: [] } : null, extPcc === null || !!u.model);
      k.conf.set(u.conf ?? DEFAULTS.conf);
    }
    const extPreset = presetFromUrl(q);
    if (k.inference?.preset) k.inference.preset.set(extPreset ?? DEFAULT_INFERENCE_PRESET);
    k.iou.set(u.iou ?? DEFAULTS.iou); k.iouOverridden?.set(u.iou !== null); k.maxDet.set(u.maxDet ?? DEFAULTS.maxDet);
    const ref = u.image;
    if (!ref) return cancelLink();
    const s = k.source.peek(), l = linking.peek();
    if (s?.kind === 'dataset' && s.ds.id === ref.dataset && s.img.id === ref.image) cancelLink();
    else if (!(l?.live() && l.ref.dataset === ref.dataset && l.ref.image === ref.image)) follow(ref);
  }

  let wrote: string | null = null, seen = String(router.route.query);
  const writeRoute = (path: string) => {
    const loc = router.location, qs = String(loc.query);
    if (loc.name !== 'playground' || `${loc.path}${qs ? `?${qs}` : ''}` === path) return;
    wrote = path; router.go(path, { replace: true });
  };
  const buildPath = (peek: boolean, modelOverride?: string) => {
    const read = <T,>(s: Signal<T>) => (peek ? s.peek() : s.get()), cmpOn = k.compare ? read(k.compare) : false;
    const o2o = k.o2o ? (peek ? untrack(() => k.o2o!()) : k.o2o()) : false;
    return playgroundPath({
      model: modelOverride !== undefined ? modelOverride : k.model(), source: read(k.source), imageRef: activeImageRef(peek),
      conf: read(k.conf), iou: read(k.iou), iouOverridden: k.iouOverridden && read(k.iouOverridden), o2o, maxDet: read(k.maxDet), preset: k.inference?.preset ? read(k.inference.preset) : undefined, perClassConf: k.perClassConf ? read(k.perClassConf) : undefined,
      explicitConf: keepExplicitConf, explicitPerClass: keepExplicitEmptyPcc, compare: cmpOn,
      modelB: cmpOn && k.modelB ? (peek ? untrack(() => k.modelB!()) : k.modelB()) : null,
      view: cmpOn && k.compareView ? read(k.compareView) : undefined,
    });
  };

  function syncFromRoute(skipModel = false) {
    const r = router.route, qs = String(r.query);
    if (r.name !== 'playground' || qs === seen) return;
    seen = qs;
    const own = `${r.path}${qs ? `?${qs}` : ''}` === wrote;
    wrote = null;
    if (!own) untrack(() => apply(fromUrl(r.query), r.query, skipModel));
  }
  k.onModelUrl?.((id) => { syncFromRoute(true); writeRoute(buildPath(true, id)); });
  effect(() => syncFromRoute());

  effect(() => {
    const pccFields = k.perClassConf ? (() => {
      const normPcc = normalizePerClassConf(k.perClassConf!.get());
      if (Object.keys(normPcc).length) keepExplicitEmptyPcc = false;
      const cls = k.classes ? [...k.classes()] : [], curModel = k.model();
      if (cls.length) perClassOrigin = { modelId: curModel, classes: cls };
      const keepOrigin = !cls.length && perClassOrigin !== null && (curModel === null || perClassOrigin.modelId === curModel);
      return { perClassConf: normPcc, perClassModelId: keepOrigin ? perClassOrigin!.modelId : curModel, perClassClasses: keepOrigin ? [...perClassOrigin!.classes] : cls };
    })() : {};
    const o2o = k.o2o?.() ?? false;
    session.set({
      source: keep(k.source.get()), pred: (k.predMatchesSource ? k.predMatchesSource() : true) ? k.pred.get() : null,
      runOn: k.runOn.get(), inference: k.inference?.config(), conf: k.conf.get(), iou: o2o ? DEFAULTS.iou : k.iou.get(), iouOverridden: k.iouOverridden ? k.iouOverridden.get() && !o2o : undefined, maxDet: k.maxDet.get(), ...pccFields,
      labels: k.labels.get(), scores: k.scores.get(), truth: k.truth.get(), hidden: [...k.hidden.get()],
    });
  });

  effect(() => {
    const liveLink = linking.get(), path = buildPath(false);
    if (liveLink?.live()) return;
    const timer = setTimeout(() => untrack(() => writeRoute(path)), URL_DELAY_MS);
    return () => clearTimeout(timer);
  });

  return (model, s, runOn, infKey = 'standard', pKey = DEFAULT_INFERENCE_PRESET) => { const r = reuse; reuse = null; return r !== null && r === `${model}|${sourceKey(s)}|${runOn}|${infKey}|${pKey}`; };
}
