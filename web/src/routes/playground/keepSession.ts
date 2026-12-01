// Wires Playground state to its tab session (./session) and bidirectional URL synchronization.
import { effect, onCleanup, signal, untrack, type Signal } from 'fw';
import { ApiError } from '$lib/api/client';
import type { Prediction } from '$lib/api/types';
import { inferenceMetaKey, type InferenceConfig } from '$lib/inference/browser';
import { router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import type { CompareViewMode } from './compare';
import { formatConfThreshold, normalizePerClassConf, type PerClassConfMap } from './perClassConf';
import { DEFAULTS } from './predict';
import {
  compareFromUrl,
  consumeThresholdHandoff,
  findImage,
  fromUrl,
  keep,
  perClassFromUrl,
  playgroundPath,
  restore,
  session,
  type FromUrl,
  type ImageRef,
  type ThresholdHandoff,
} from './session';
import type { Source } from './source';

export const URL_DELAY_MS = 300;

export interface Kept {
  source: Signal<Source | null>;
  pred: Signal<Prediction | null>;
  predMatchesSource?: () => boolean;
  runOn: Signal<string>;
  inference?: { config: () => InferenceConfig; restore: (cfg: InferenceConfig) => void };
  conf: Signal<number>;
  iou: Signal<number>;
  maxDet: Signal<number>;
  perClassConf?: Signal<PerClassConfMap>;
  classes?: () => string[];
  onRestorePerClassOrigin?: (origin: { modelId: string | null; classes: string[] }) => void;
  labels: Signal<boolean>;
  scores: Signal<boolean>;
  truth: Signal<boolean>;
  hidden: Signal<Set<number>>;
  compare?: Signal<boolean>;
  modelB?: () => string | null;
  pickModelB?: (id: string) => void;
  compareView?: Signal<CompareViewMode>;
  setSource: (s: Source) => void;
  choose: () => () => boolean;
  model: () => string | null;
  pickModel: (id: string) => void;
  onModelUrl?: (write: (id: string) => void) => void;
}

const sourceKey = (s: Source) => (s.kind === 'file' ? `file:${s.name}:${s.file.size}` : `ds:${s.ds.id}:${s.img.id}`);

/** Restores and persists Playground session/URL state; returns a one-shot `restored(...)` reuse check. */
export function keepSession(k: Kept): (model: string, s: Source, runOn: string, infKey?: string) => boolean {
  const saved = session.get();
  const url = fromUrl(router.route.query);
  const urlPcc = perClassFromUrl(router.route.query);
  const handoff = consumeThresholdHandoff(url.model);

  let perClassOrigin: { modelId: string | null; classes: string[] } | null = null;
  let keepExplicitConf = false;
  let keepExplicitEmptyPcc = false;

  const applyCompare = (q: URLSearchParams, live: boolean) => {
    if (!k.compare) return;
    const c = compareFromUrl(q);
    if (live) k.compare.set(c.compare);
    else if (c.compare) k.compare.set(true);
    if (c.modelB) k.pickModelB?.(c.modelB);
    if (live) k.compareView?.set(c.view ?? 'side-by-side');
    else if (c.view) k.compareView?.set(c.view);
  };

  const applyHandoff = (h: ThresholdHandoff, notify: boolean) => {
    const norm = normalizePerClassConf(h.perClassConf);
    perClassOrigin = { modelId: h.modelId, classes: [...h.classes] };
    keepExplicitConf = true;
    keepExplicitEmptyPcc = !Object.keys(norm).length;
    k.perClassConf?.set(norm);
    k.onRestorePerClassOrigin?.(perClassOrigin);
    if (notify) {
      const n = Object.keys(norm).length, from = h.modelName ? ` from ${h.modelName}` : '';
      const detail = n > 0
        ? `Global ${formatConfThreshold(h.globalConf)} and ${n} ${n === 1 ? 'class threshold' : 'class thresholds'}${from}.`
        : `Global confidence ${formatConfThreshold(h.globalConf)}${from}.`;
      toast.success('Calibrated thresholds applied', detail, undefined, { key: 'playground-thresholds' });
    }
  };

  applyCompare(router.route.query, false);
  if (saved) {
    k.labels.set(saved.labels); k.scores.set(saved.scores); k.truth.set(saved.truth); k.runOn.set(saved.runOn);
    if (saved.inference) k.inference?.restore(saved.inference);
  }

  keepExplicitConf = handoff !== null || url.conf === DEFAULTS.conf;
  keepExplicitEmptyPcc = (handoff !== null && !Object.keys(handoff.perClassConf).length) || (urlPcc !== null && !Object.keys(urlPcc).length);
  if (handoff && k.perClassConf) {
    applyHandoff(handoff, true);
  } else if (urlPcc !== null && k.perClassConf) {
    perClassOrigin = url.model ? { modelId: url.model, classes: [] } : null;
    k.perClassConf.set(normalizePerClassConf(urlPcc));
    if (perClassOrigin) k.onRestorePerClassOrigin?.(perClassOrigin);
  } else if (saved?.perClassConf && k.perClassConf) {
    perClassOrigin = { modelId: saved.perClassModelId ?? saved.pred?.model_id ?? null, classes: [...(saved.perClassClasses ?? [])] };
    k.perClassConf.set(normalizePerClassConf(saved.perClassConf));
    k.onRestorePerClassOrigin?.(perClassOrigin);
  }
  k.conf.set(handoff?.globalConf ?? url.conf ?? saved?.conf ?? DEFAULTS.conf);
  k.iou.set(url.iou ?? saved?.iou ?? DEFAULTS.iou);
  k.maxDet.set(url.maxDet ?? saved?.maxDet ?? DEFAULTS.maxDet);

  const linking = signal<{ ref: ImageRef; live: () => boolean } | null>(null);
  const failedLink = signal<{ ref: ImageRef; live: () => boolean } | null>(null);
  const activeImageRef = (peek: boolean): ImageRef | null => {
    const l = peek ? linking.peek() : linking.get();
    if (l?.live()) return l.ref;
    const f = peek ? failedLink.peek() : failedLink.get();
    return f?.live() ? f.ref : null;
  };
  let lookup: AbortController | null = null;
  const cancelLink = () => { lookup?.abort(); lookup = null; linking.set(null); failedLink.set(null); };

  function follow(ref: ImageRef) {
    lookup?.abort();
    failedLink.set(null);
    const ctrl = (lookup = new AbortController());
    const link = { ref, live: k.choose() };
    linking.set(link);
    const settle = (show: () => void) => {
      if (ctrl.signal.aborted) return;
      lookup = null;
      linking.set(null);
      if (link.live()) show();
    };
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
  const kept = saved?.source ?? null;
  const same = url.image && kept?.kind === 'dataset' && kept.ds.id === url.image.dataset && kept.img.id === url.image.image;
  if (kept && (!url.image || same)) {
    const s = restore(kept);
    k.setSource(s);
    if (saved?.pred) {
      k.pred.set(saved.pred);
      k.hidden.set(new Set(saved.hidden));
      reuse = `${saved.pred.model_id}|${sourceKey(s)}|${saved.runOn}|${inferenceMetaKey(saved.pred.inference)}`;
    }
  } else if (url.image) follow(url.image);

  function apply(u: FromUrl, q: URLSearchParams, skipModel = false) {
    const extHandoff = consumeThresholdHandoff(u.model), extPcc = perClassFromUrl(q);
    if (!skipModel && u.model) k.pickModel(u.model);
    applyCompare(q, true);
    if (extHandoff && k.perClassConf) {
      applyHandoff(extHandoff, false);
      k.conf.set(extHandoff.globalConf);
    } else {
      keepExplicitConf = u.conf === DEFAULTS.conf;
      keepExplicitEmptyPcc = extPcc !== null && !Object.keys(extPcc).length;
      if (k.perClassConf) {
        perClassOrigin = u.model ? { modelId: u.model, classes: [] } : null;
        if (extPcc !== null) { if (perClassOrigin) k.onRestorePerClassOrigin?.(perClassOrigin); k.perClassConf.set(normalizePerClassConf(extPcc)); }
        else { k.onRestorePerClassOrigin?.(perClassOrigin ?? { modelId: null, classes: [] }); k.perClassConf.set({}); }
      }
      k.conf.set(u.conf ?? DEFAULTS.conf);
    }
    k.iou.set(u.iou ?? DEFAULTS.iou);
    k.maxDet.set(u.maxDet ?? DEFAULTS.maxDet);
    const ref = u.image;
    if (!ref) return cancelLink();
    const s = k.source.peek(), l = linking.peek();
    const shown = s?.kind === 'dataset' && s.ds.id === ref.dataset && s.img.id === ref.image;
    const coming = l?.live() && l.ref.dataset === ref.dataset && l.ref.image === ref.image;
    if (shown) cancelLink();
    else if (!coming) follow(ref);
  }

  let wrote: string | null = null, seen = String(router.route.query);
  const writeRoute = (path: string) => {
    const loc = router.location, qs = String(loc.query);
    if (loc.name !== 'playground' || `${loc.path}${qs ? `?${qs}` : ''}` === path) return;
    wrote = path;
    router.go(path, { replace: true });
  };
  const buildPath = (peek: boolean, modelOverride?: string) => {
    const cmpOn = k.compare ? (peek ? k.compare.peek() : k.compare.get()) : false;
    return playgroundPath({
      model: modelOverride !== undefined ? modelOverride : k.model(),
      source: peek ? k.source.peek() : k.source.get(),
      imageRef: activeImageRef(peek),
      conf: peek ? k.conf.peek() : k.conf.get(),
      iou: peek ? k.iou.peek() : k.iou.get(),
      maxDet: peek ? k.maxDet.peek() : k.maxDet.get(),
      perClassConf: peek ? k.perClassConf?.peek() : k.perClassConf?.get(),
      explicitConf: keepExplicitConf,
      explicitPerClass: keepExplicitEmptyPcc,
      compare: cmpOn,
      modelB: cmpOn && k.modelB ? (peek ? untrack(() => k.modelB!()) : k.modelB()) : null,
      view: cmpOn && k.compareView ? (peek ? k.compareView.peek() : k.compareView.get()) : undefined,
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
    const pccFields = k.perClassConf
      ? (() => {
          const normPcc = normalizePerClassConf(k.perClassConf!.get());
          if (Object.keys(normPcc).length) keepExplicitEmptyPcc = false;
          const cls = k.classes ? [...k.classes()] : [], curModel = k.model();
          if (cls.length) perClassOrigin = { modelId: curModel, classes: cls };
          const keepOrigin = !cls.length && perClassOrigin !== null && (curModel === null || perClassOrigin.modelId === curModel);
          return { perClassConf: normPcc, perClassModelId: keepOrigin ? perClassOrigin!.modelId : curModel, perClassClasses: keepOrigin ? [...perClassOrigin!.classes] : cls };
        })()
      : {};
    session.set({
      source: keep(k.source.get()),
      pred: (k.predMatchesSource ? k.predMatchesSource() : true) ? k.pred.get() : null,
      runOn: k.runOn.get(),
      inference: k.inference?.config(),
      conf: k.conf.get(),
      iou: k.iou.get(),
      maxDet: k.maxDet.get(),
      ...pccFields,
      labels: k.labels.get(),
      scores: k.scores.get(),
      truth: k.truth.get(),
      hidden: [...k.hidden.get()],
    });
  });

  effect(() => {
    const liveLink = linking.get(), path = buildPath(false);
    if (liveLink?.live()) return;
    const timer = setTimeout(() => untrack(() => writeRoute(path)), URL_DELAY_MS);
    return () => clearTimeout(timer);
  });

  return (model, s, runOn, infKey = 'standard') => {
    const r = reuse;
    reuse = null;
    return r !== null && r === `${model}|${sourceKey(s)}|${runOn}|${infKey}`;
  };
}
