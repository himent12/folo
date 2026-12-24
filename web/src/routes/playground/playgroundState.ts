// Playground view-state helpers, image intake, source lifecycle, model catalog, WASM/weights probing, and selection/sheet hooks.
import { computed, effect, onCleanup, onWindow, signal, untrack, type MediaQuery, type ReadSignal, type Signal } from 'fw';
import { hub } from '$lib/api/index';
import { modelsResource, refreshOnModelsChange } from '$lib/api/models';
import { Resource } from '$lib/api/resource';
import {
  FEATURE_INFERENCE_PRESETS, FEATURE_INFERENCE_PROFILE, FEATURE_WORLD_MODELS,
  type Dataset, type DatasetImage as Img, type Model, type Prediction, type Run,
} from '$lib/api/types';
import { archFamily, archScaleRank } from '$lib/arch';
import { sentence } from '$lib/format';
import { hasWebGpu, inferenceShortTag, NO_WASM, probeWasm, servedBy, wasmFromFeatures, wasmFromSystem, type BrowserEngine } from '$lib/inference/browser';
import { router } from '$lib/router';
import { betterModel, modelChoices, scoreContext } from '$lib/scoreSummary';
import { watched } from '$lib/shell/runList';
import { toast } from '$lib/ui/toast';
import { noDatasetsYet, refreshOnDatasetChange } from '../firstStep';
import { isVideoFile } from './media';
import { hasPerClassConf, perClassConfForExport } from './perClassConf';
import { BACKEND_NAME, DEFAULTS, isEngineSuppressed, looksLikeFolo, playgroundEffective, sourceImageKey, type Det, type RunOn, type Source } from './predict';

export type { Det };
export type Seg = 'file' | 'dataset' | 'video' | 'webcam';
export interface BadWeightsFile { name: string; why: string | null }
export interface ConfidenceSummary { count: number; min: number; median: number; max: number; mean: number; high: number; mid: number; low: number }

export const FORMATS = 'JPEG, PNG, BMP or WebP';
export type Taken = { file: Blob; name: string; width: number; height: number; converted: boolean } | { error: string };

// --- Image intake ---

export function serverReads(head: Uint8Array): boolean {
  const at = (i: number, ...b: number[]) => b.every((x, k) => head[i + k] === x);
  return at(0, 0xff, 0xd8, 0xff) || at(0, 0x89, 0x50, 0x4e, 0x47) || at(0, 0x42, 0x4d) || (at(0, 0x52, 0x49, 0x46, 0x46) && at(8, 0x57, 0x45, 0x42, 0x50));
}

async function toPng(bmp: ImageBitmap): Promise<Blob> {
  const canvas = document.createElement('canvas');
  canvas.width = bmp.width; canvas.height = bmp.height;
  canvas.getContext('2d')!.drawImage(bmp, 0, 0);
  return new Promise((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('PNG encoding failed'))), 'image/png'));
}

export async function takeImage(file: Blob, name: string): Promise<Taken> {
  if (file.type && !file.type.startsWith('image/')) return { error: `${name} is not an image. Use a ${FORMATS} file.` };
  let bmp: ImageBitmap;
  try { bmp = await createImageBitmap(file); } catch {
    const head = new Uint8Array(await file.slice(0, 12).arrayBuffer().catch(() => new ArrayBuffer(0)));
    return { error: serverReads(head) ? `${name} could not be decoded: the file may be truncated or damaged.` : `${name} could not be opened as an image. Use a ${FORMATS} file.` };
  }
  try {
    const head = new Uint8Array(await file.slice(0, 12).arrayBuffer()), { width, height } = bmp;
    return serverReads(head) ? { file, name, width, height, converted: false } : { file: await toPng(bmp), name, width, height, converted: true };
  } catch { return { error: `${name} could not be converted for the server. Use a ${FORMATS} file.` }; } finally { bmp.close(); }
}

export function droppedImages(files: FileList | readonly File[] | undefined): File[] {
  const all = [...(files ?? [])], images = all.filter((f) => !f.type || f.type.startsWith('image/'));
  return images.length ? images : all.slice(0, 1);
}

// --- View-state, DOM focus/scroll, filter-export, and detection grouping helpers ---

export function smallerModelOf(model: Model | null, ranked: readonly Model[]): Model | null {
  if (!model) return null;
  const wantRank = archScaleRank(model.arch);
  if (wantRank <= 0) return null;
  const wantFamily = archFamily(model.arch), classesKey = model.classes.join('|');
  const candidates = ranked.filter((x) => { const r = archScaleRank(x.arch); return x.id !== model.id && r >= 0 && r < wantRank && x.classes.join('|') === classesKey; });
  return candidates.find((x) => archFamily(x.arch) === wantFamily) ?? candidates[0] ?? null;
}

export function whereLabel(pred: Prediction | null): string {
  const base = pred?.backend ? `browser · ${BACKEND_NAME[pred.backend]}` : 'server', tag = inferenceShortTag(pred?.inference);
  return tag ? `${base} · ${tag}` : base;
}

export const deviceLabel = (pred: Prediction | null, adapter?: string | null): string =>
  !pred ? '' : pred.backend ? `${BACKEND_NAME[pred.backend]}${pred.backend === 'webgpu' && adapter ? ` · ${adapter}` : ''}` : (pred.device ?? '');

export const sourceDims = (pred: Prediction | null, source: Source | null): { width: number; height: number } | null =>
  pred ? pred.image : source?.kind === 'file' ? { width: source.width, height: source.height } : source?.kind === 'dataset' ? { width: source.img.width, height: source.img.height } : null;

export const sourceFullName = (s: Source | null): string => (!s ? '' : s.kind === 'file' ? s.name : `${s.ds.name} / ${s.img.file}`);
export const sourceShortName = (s: Source | null): string => (!s ? '' : s.kind === 'file' ? s.name : (s.img.file.split('/').pop() ?? s.img.file));
export const visibleClasses = (classes: readonly string[], hidden: ReadonlySet<number>): Set<number> | null =>
  hidden.size ? new Set(classes.map((_, i) => i).filter((i) => !hidden.has(i))) : null;
export const visibleRows = (kept: readonly Det[], hidden: ReadonlySet<number>): { b: Det; i: number }[] =>
  kept.map((b, i) => ({ b, i })).filter((r) => !hidden.has(r.b.class));

export function classCounts(kept: readonly Det[]): [number, number][] {
  const m = new Map<number, number>();
  for (const b of kept) m.set(b.class, (m.get(b.class) ?? 0) + 1);
  return [...m.entries()].sort((a, b) => b[1] - a[1] || a[0] - b[0]);
}

export function detectionIndex(det: Det | null, kept: readonly Det[], hidden: ReadonlySet<number>): number | null {
  const i = det && !hidden.has(det.class) ? kept.indexOf(det) : -1;
  return i < 0 ? null : i;
}

export function nextRowIndex(key: string, current: number, length: number): number | null {
  if (length <= 0) return null;
  const to = key === 'ArrowDown' ? current + 1 : key === 'ArrowUp' ? current - 1 : key === 'Home' ? 0 : key === 'End' ? length - 1 : null;
  return to === null ? null : Math.max(0, Math.min(length - 1, to));
}

export function scrollRowIntoView(row: HTMLTableRowElement | null, narrow: boolean): void {
  if (!row) return;
  if (!narrow) return row.scrollIntoView({ block: 'nearest' });
  const box = row.closest<HTMLElement>('.scroll');
  if (!box) return;
  const head = box.querySelector('thead')?.offsetHeight ?? 0;
  if (row.offsetTop - head < box.scrollTop) box.scrollTop = row.offsetTop - head;
  else if (row.offsetTop + row.offsetHeight > box.scrollTop + box.clientHeight) box.scrollTop = row.offsetTop + row.offsetHeight - box.clientHeight;
}

export const areDefaultThresholds = (conf: number, iou: number, maxDet: number, o2o: boolean, perClassConf?: Readonly<Record<number, number>> | null): boolean =>
  conf === DEFAULTS.conf && (o2o || iou === DEFAULTS.iou) && maxDet === DEFAULTS.maxDet && !hasPerClassConf(perClassConf);

export function confidenceSummary(rows: readonly { b: Pick<Det, 'score'> }[]): ConfidenceSummary | null {
  const count = rows.length;
  if (!count) return null;
  const scores = rows.map((r) => r.b.score).sort((a, b) => a - b);
  let sum = 0, high = 0, mid = 0, low = 0;
  for (const s of scores) { sum += s; if (s >= 0.75) high++; else if (s >= 0.5) mid++; else low++; }
  const midIdx = Math.floor(count / 2);
  return { count, min: scores[0]!, median: count % 2 === 1 ? scores[midIdx]! : (scores[midIdx - 1]! + scores[midIdx]!) / 2, max: scores[count - 1]!, mean: sum / count, high, mid, low };
}

export function exportFilterJson(filter: { conf: number; iou: number; maxDet: number; o2o: boolean; hiddenClasses?: readonly string[]; perClassConf?: Readonly<Record<number, number>> | null }) {
  const perClass = perClassConfForExport(filter.perClassConf);
  return {
    ...(filter.o2o ? { conf: filter.conf, max_det: filter.maxDet } : { conf: filter.conf, iou: filter.iou, max_det: filter.maxDet }),
    ...(perClass ? { per_class_conf: perClass } : {}),
    ...(filter.hiddenClasses?.length ? { hidden_classes: [...filter.hiddenClasses] } : {}),
  };
}

export function predictionJson(pred: Prediction | null, hasResult: boolean, kept: readonly Det[], filter: Parameters<typeof exportFilterJson>[0]) {
  if (!pred || !hasResult) return null;
  return {
    model_id: pred.model_id, image: pred.image,
    boxes: kept.map((b) => ({ ...(b.track_id !== undefined ? { track_id: b.track_id } : {}), class: b.class, name: b.name, score: b.score, x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 })),
    timing: pred.timing, device: pred.device,
    ...(pred.inference ? { inference: pred.inference } : {}),
    ...(pred.effective ? { effective: playgroundEffective(pred, filter.iou, filter.o2o) } : {}),
    filter: exportFilterJson({ ...filter, iou: isEngineSuppressed(pred) ? pred.effective!.iou : filter.iou }),
  };
}

export const noticeHeading = (strip: HTMLElement): HTMLElement | null => strip.querySelector<HTMLElement>('.n-title, .title');

export function focusNotice(strip: HTMLElement): HTMLElement | null {
  const h = noticeHeading(strip);
  if (!h) return null;
  h.tabIndex = -1;
  h.focus({ preventScroll: true });
  const r = h.getBoundingClientRect();
  if (r.height > 0 && (r.top >= window.innerHeight || r.bottom <= 0)) h.scrollIntoView?.({ block: 'nearest' });
  return h;
}

export function holdNoticeFocus(strip: HTMLElement): () => void {
  let target = focusNotice(strip);
  const observer = new MutationObserver(() => {
    const a = document.activeElement;
    if (!strip.isConnected || (a !== null && a !== document.body && a.isConnected)) return;
    const h = noticeHeading(strip);
    if (!h) return;
    target = h; h.tabIndex = -1; h.focus({ preventScroll: true });
  });
  observer.observe(strip, { childList: true, subtree: true });
  const onFocus = (e: FocusEvent) => { if (e.target !== target) stop(); };
  document.addEventListener('focusin', onFocus);
  function stop() { observer.disconnect(); document.removeEventListener('focusin', onFocus); }
  return stop;
}

// --- Model catalog, vanished/missing model notifications, and empty-state samples ---

export const vanished = (prev: Model | null, next: Model | null, list: readonly Model[]): Model | null =>
  !prev || !next || prev.id === next.id || list.some((m) => m.id === prev.id) ? null : prev;
export const missing = (wanted: string | null, list: readonly Model[]): string | null =>
  wanted && list.length && !list.some((m) => m.id === wanted) ? wanted : null;

export function followVanished(model: () => Model | null, list: () => readonly Model[], wanted: () => string | null, adopt: (id: string) => void): void {
  let shown: Model | null = null;
  effect(() => {
    const next = model(), all = list(), asked = wanted();
    untrack(() => {
      const gone = vanished(shown, next, all);
      shown = next;
      if (!next) return;
      if (gone) toast.info(`${gone.name} no longer exists`, `Its run or file was deleted. Showing ${next.name} instead.`);
      else if (missing(asked, all)) toast.info('The linked model was not found', `It was deleted or the link is wrong. Showing ${next.name} instead.`);
      else return;
      adopt(next.id);
    });
  });
}

export function sampleImages(model: ReadSignal<Model | null>): ReadSignal<{ ds: Dataset; img: Img }[] | undefined> {
  const pool = new Resource(async (s) => {
    const list = await hub.api.datasets(s);
    return Promise.all(list.slice(0, 4).map((d) => hub.api.datasetImages(d.id, { split: d.splits.val ? 'val' : 'train', limit: 3 }, s).then((r) => r.images.map((img) => ({ ds: d, img }))).catch(() => [])));
  });
  return computed(() => {
    const groups = pool.data;
    if (!groups) return pool.error ? [] : undefined;
    const key = model.get()?.classes.join('|');
    return [...groups].sort((a, b) => Number(b[0]?.ds.classes.join('|') === key) - Number(a[0]?.ds.classes.join('|') === key)).flat().slice(0, 6);
  });
}

export function useModelCatalog(onSyncUrl: (id: string) => void) {
  const models = modelsResource();
  const runs = new Resource((s) => hub.api.runs(s), { startFrom: () => watched.source });
  refreshOnModelsChange(runs);
  const datasets = new Resource((s) => hub.api.datasets(s));
  const noDatasets = computed(() => noDatasetsYet(datasets.data));
  refreshOnDatasetChange(datasets);

  const choices = computed(() => {
    if (!models.data || (!runs.data && !runs.error) || (!datasets.data && !datasets.error)) return [];
    const runById = new Map<string, Run>((runs.data ?? []).map((r) => [r.id, r]));
    const dsById = new Map<string, Dataset>((datasets.data ?? []).map((d) => [d.id, d]));
    return modelChoices(models.data, (m) => scoreContext(m, runById, dsById));
  });
  const ranked = computed(() => choices.get().map((c) => c.model));
  const best = computed(() => [...ranked.get()].sort(betterModel)[0] ?? null);
  const queryModel = computed(() => router.route.query.get('model'));
  const pickedModel = signal<string | null>(null);
  const wanted = computed(() => pickedModel.get() ?? queryModel.get());
  const model = computed((): Model | null => ranked.get().find((m) => m.id === wanted.get()) ?? best.get());
  const modelId = computed(() => model.get()?.id ?? null);
  const o2o = computed(() => model.get()?.head === 'o2o');
  const pickedMeta = computed(() => choices.get().find((c) => c.model.id === modelId.get())?.meta ?? null);

  const chooseModel = (id: string) => { pickedModel.set(id); onSyncUrl(id); };
  followVanished(() => model.get(), () => ranked.get(), () => wanted.get(), chooseModel);
  return { models, noDatasets, choices, ranked, queryModel, pickedModel, model, modelId, o2o, pickedMeta, chooseModel };
}

// --- Browser WASM probing & local `.folo` weights picker ---

export function useWasmAvailability(runOn: Signal<RunOn>, needRealWasm?: () => boolean) {
  const webgpu = hasWebGpu(), system = new Resource((s) => hub.api.system(s)), probed = signal<boolean | null>(null);
  const servedHere = computed(() => hub.api.mock || servedBy(hub.serverUrl));
  const fromServer = computed(() => wasmFromSystem(system.data, servedHere.get()) ?? (hub.api.mock ? null : wasmFromFeatures(hub.features, servedHere.get())));

  effect(() => {
    if (hub.mode === 'connecting') return;
    if (hub.api.mock ? !needRealWasm?.() : fromServer.get() !== null || (servedHere.get() && system.loading)) return;
    let live = true;
    const askProbe = () => void probeWasm().then((v) => live && probed.set(v));
    askProbe();
    window.addEventListener('online', askProbe);
    return () => { live = false; window.removeEventListener('online', askProbe); };
  });

  const wasm = computed(() => fromServer.get() ?? (hub.api.mock ? (system.data ? false : null) : probed.get()));
  const browserOff = computed(() => (wasm.get() === false ? NO_WASM : null));
  const trackerBrowserOff = computed(() => browserOff.get() ?? (hub.api.mock && needRealWasm?.() && probed.get() !== true ? NO_WASM : null));
  effect(() => { if (browserOff.get() && untrack(() => runOn.get()) !== 'server') runOn.set('server'); });

  const runOnNote = computed(() => (!browserOff.get() && !webgpu ? 'No WebGPU in this browser' : null));
  const serverPredictOptions = computed(() => {
    if (hub.api.mock || hub.serverMock === true || hub.offline) return false;
    return hub.features !== null ? hub.features.includes('predict_options') : !!system.data?.features?.includes('predict_options');
  });
  const serverPresets = computed(() => {
    if (hub.offline) return false;
    const feats = hub.features ?? system.data?.features ?? null;
    return feats === null ? true : feats.includes(FEATURE_INFERENCE_PRESETS);
  });
  const serverProfile = computed(() => {
    if (hub.offline) return false;
    const feats = hub.features ?? system.data?.features ?? null;
    return feats === null ? true : feats.includes(FEATURE_INFERENCE_PROFILE);
  });
  const hasWorldModels = computed(() =>
    hub.features !== null
      ? hub.features.includes(FEATURE_WORLD_MODELS)
      : !!system.data?.features?.includes(FEATURE_WORLD_MODELS),
  );
  return { system, webgpu, browserOff, trackerBrowserOff, runOnNote, serverPredictOptions, serverPresets, serverProfile, hasWorldModels };
}

export function useLocalWeights(input: { modelAId: () => string | null; modelBId: () => string | null; isDestroyed: () => boolean }) {
  const localWeights = signal(new Map<string, File>()), weightsMissing = signal(false), weightsTarget = signal<'a' | 'b'>('a');
  const badFile = signal<BadWeightsFile | null>(null), badFileB = signal<BadWeightsFile | null>(null);
  const weightPickSeq = new Map<string, number>();

  async function pickWeights(e: Event & { currentTarget: HTMLInputElement }) {
    const f = e.currentTarget.files?.[0];
    e.currentTarget.value = '';
    const side = weightsTarget.peek(), id = side === 'b' ? input.modelBId() : input.modelAId();
    if (!f || !id) return;
    const seq = (weightPickSeq.get(id) ?? 0) + 1;
    weightPickSeq.set(id, seq);
    const valid = await looksLikeFolo(f);
    if (input.isDestroyed() || weightPickSeq.get(id) !== seq) return;
    const isSame = side === 'b' ? input.modelBId() === id : input.modelAId() === id;
    const targetBad = side === 'b' ? badFileB : badFile;
    if (!valid) { if (isSame) targetBad.set({ name: f.name, why: null }); return; }
    if (isSame) targetBad.set(null);
    localWeights.set(new Map(localWeights.peek()).set(id, f));
  }

  function dropLocal(id: string, f: File, e: unknown, targetBad: Signal<BadWeightsFile | null> = badFile) {
    const cur = localWeights.peek();
    if (cur.get(id) === f) { const next = new Map(cur); next.delete(id); localWeights.set(next); }
    targetBad.set({ name: f.name, why: e instanceof Error ? sentence(e.message) : null });
  }
  return { localWeights, weightsMissing, weightsTarget, badFile, badFileB, pickWeights, dropLocal };
}

// --- Image, video, and webcam source lifecycle ---

export interface UseSourceInput {
  engine: BrowserEngine; hasModels: () => boolean;
  onResetState: () => void; onClearExtra: () => void; onDropVideo: (file: File) => void;
  onOpenVideo: () => void; onStartWebcam: () => void; onSwitchAwayFromMedia: () => void;
  onClearBatch?: () => void; onLoadBatch?: (files: File[]) => void;
  onResetForBatchFrame?: (cached: Prediction | null, frameKey: string | null) => void;
  openFilePicker: () => void; pickerOpen: Signal<boolean>;
}

export function usePlaygroundSource(input: UseSourceInput) {
  const source = signal<Source | null>(null), src = signal<string | null>(null), seg = signal<Seg>('file');
  const dragging = signal(false), imageError = signal(false), imageRetry = signal(0);

  effect(() => {
    const s = source.get(), retry = imageRetry.get();
    untrack(() => imageError.set(false));
    if (!s) return src.set(null);
    if (s.kind === 'file') return src.set(s.url);
    let live = true;
    src.set(null);
    hub.api.imageUrl(s.ds.id, s.img.id).then(
      (u) => { if (live) src.set(retry > 0 && !/^(blob|data):/.test(u) ? `${u}${u.includes('?') ? '&' : '?'}retry=${retry}` : u); },
      () => { if (live) imageError.set(true); },
    );
    return () => { live = false; };
  });

  let decodeSeq = 0, destroyed = false;
  const choose = () => { const seq = ++decodeSeq; return () => seq === decodeSeq && !destroyed; };
  const revokeOwned = (s: Source | null) => { if (s?.kind === 'file' && !s.sharedUrl) URL.revokeObjectURL(s.url); };

  function replaceSource(next: Source | null, nextSeg: Seg, opts: { leaveMedia?: boolean; clearExtra?: boolean } = {}) {
    decodeSeq++; toast.clear('image'); input.onClearBatch?.();
    if (opts.leaveMedia) input.onSwitchAwayFromMedia();
    revokeOwned(source.peek()); input.engine.clearImageCache();
    source.set(next); imageRetry.set(0); seg.set(nextSeg); input.onResetState();
    if (opts.clearExtra) input.onClearExtra();
  }

  const setSource = (s: Source) => replaceSource(s, s.kind, { leaveMedia: true });
  const prepareMediaSource = (segKind: 'video' | 'webcam') => replaceSource(null, segKind);
  const clear = () => replaceSource(null, 'file', { leaveMedia: true, clearExtra: true });

  function setBatchFrame(s: Extract<Source, { kind: 'file' }>, cached: Prediction | null, bumpChoice = true) {
    if (bumpChoice) decodeSeq++;
    toast.clear('image'); revokeOwned(source.peek()); source.set(s); imageRetry.set(0); seg.set('file');
    input.onResetForBatchFrame?.(cached, cached ? sourceImageKey(s) : null);
  }

  function setLiveFrame(blob: Blob, name: string, width: number, height: number, segKind: 'video' | 'webcam') {
    toast.clear('image'); revokeOwned(source.peek());
    source.set({ kind: 'file', file: blob, name, url: URL.createObjectURL(blob), width, height });
    imageRetry.set(0); seg.set(segKind);
  }

  async function setFile(file: File | Blob, name = file instanceof File ? file.name : 'pasted image') {
    if (file instanceof File && isVideoFile(file)) return input.onDropVideo(file);
    const live = choose(), t = await takeImage(file, name);
    if (!live()) return;
    if ('error' in t) return void toast.error(new Error(t.error), 'Unsupported image', { key: 'image' });
    setSource({ kind: 'file', file: t.file, name, url: URL.createObjectURL(t.file), width: t.width, height: t.height });
  }

  function setFiles(files: readonly File[]) {
    if (!files.length) return;
    if (files.length === 1) return void setFile(files[0]!);
    const imageCandidates = files.filter((f) => !isVideoFile(f) && (!f.type || f.type.startsWith('image/')));
    if (!imageCandidates.length) {
      const videoFile = files.find(isVideoFile);
      if (videoFile) return input.onDropVideo(videoFile);
      const [first] = droppedImages(files);
      if (first) void setFile(first);
      return;
    }
    if (imageCandidates.length >= 2 && input.onLoadBatch) return input.onLoadBatch(imageCandidates);
    void setFile(imageCandidates[0]!);
  }

  onCleanup(() => { destroyed = true; decodeSeq++; revokeOwned(source.peek()); });

  return {
    source, src, seg, dragging, imageError, retryImage: () => imageRetry.set((n) => n + 1),
    choose, setSource, setBatchFrame, prepareMediaSource, setLiveFrame, setFile, setFiles, clear,
    onSeg: (v: Seg, activeMedia: 'none' | 'video' | 'webcam' = 'none') => {
      if (v === 'webcam') { seg.set('webcam'); return input.onStartWebcam(); }
      if (v === 'file') input.openFilePicker(); else if (v === 'dataset') input.pickerOpen.set(true); else input.onOpenVideo();
      seg.set(activeMedia !== 'none' ? activeMedia : (source.peek()?.kind ?? 'file'));
    },
    onpaste: (e: ClipboardEvent) => {
      if (document.querySelector('dialog[open]') || !input.hasModels()) return;
      const item = [...(e.clipboardData?.items ?? [])].find((i) => i.kind === 'file' && i.type.startsWith('image/'));
      const file = item?.getAsFile() ?? [...(e.clipboardData?.files ?? [])].find((f) => f.type.startsWith('image/'));
      if (!file) return;
      e.preventDefault(); void setFile(file, 'pasted image');
    },
    ondrop: (e: DragEvent) => { e.preventDefault(); dragging.set(false); setFiles([...(e.dataTransfer?.files ?? [])]); },
    ondragover: (e: DragEvent) => { if (!e.dataTransfer?.types.includes('Files')) return; e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; dragging.set(true); },
    ondragleave: (e: DragEvent) => { const next = e.relatedTarget as Node | null; if (!next || !(e.currentTarget as HTMLElement).contains(next)) dragging.set(false); },
    isDestroyed: () => destroyed,
  };
}

// --- Detection selection, table row focus navigation, and narrow sheet state ---

export function usePlaygroundSheet(narrow: MediaQuery, phone: MediaQuery, hasSource: () => boolean) {
  const tablet = computed(() => narrow.current && !phone.current);
  const moreOpen = signal(false), sheetEl = signal<HTMLElement>(), moreBtn = signal<HTMLElement>();
  const sheetShown = computed(() => moreOpen.get() && narrow.current && hasSource());
  const sheetTitle = computed(() => (tablet.get() ? 'More settings' : 'Thresholds'));

  effect(() => { if (sheetShown.get()) sheetEl.get()?.focus(); });
  effect(() => { if (!narrow.current) untrack(() => moreOpen.set(false)); });
  effect(() => {
    if (!sheetShown.get() || !tablet.get()) return;
    const away = (e: PointerEvent) => { const t = e.target as Node; if (!sheetEl.peek()?.contains(t) && !moreBtn.peek()?.contains(t)) moreOpen.set(false); };
    document.addEventListener('pointerdown', away);
    return () => document.removeEventListener('pointerdown', away);
  });

  function closeSheet() { moreOpen.set(false); moreBtn.peek()?.querySelector<HTMLElement>('button')?.focus({ preventScroll: true }); }
  return { tablet, moreOpen, sheetEl, moreBtn, sheetShown, sheetTitle, closeSheet };
}

export function usePlaygroundSelection(o: {
  compare: Signal<boolean>; inspectSide: Signal<'a' | 'b'>; tab: Signal<'detections' | 'classes' | 'json'>;
  tbody: Signal<HTMLTableSectionElement | undefined>; keptA: () => Det[]; keptB: () => Det[];
  pickedA: Signal<Det | null>; pickedB: Signal<Det | null>; rowsA: () => { b: Det; i: number }[]; rowsB: () => { b: Det; i: number }[];
  resultA: () => { boxes: Det[]; ms: number } | null; resultB: () => { boxes: Det[]; ms: number } | null;
  selectedIdxA: () => number | null; selectedIdxB: () => number | null; activeIdxA: () => number | null; activeIdxB: () => number | null;
  isNarrow: () => boolean; pickerOpen: Signal<boolean>; sheetShown: () => boolean; closeSheet: () => void; onpaste: (e: ClipboardEvent) => void;
}) {
  const showingB = computed(() => o.compare.get() && o.inspectSide.get() === 'b');
  const tableResult = computed(() => (showingB.get() ? o.resultB() : o.resultA()));
  const tableRows = computed(() => (showingB.get() ? o.rowsB() : o.rowsA()));
  const tableSelectedIdx = computed(() => (showingB.get() ? o.selectedIdxB() : o.selectedIdxA()));
  const tableActiveIdx = computed(() => (showingB.get() ? o.activeIdxB() : o.activeIdxA()));
  const tabRow = computed(() => tableSelectedIdx.get() ?? tableRows.get()[0]?.i ?? null);
  const rowEl = (i: number) => o.tbody.peek()?.querySelector<HTMLTableRowElement>(`tr[data-det="${i}"]`) ?? null;

  // The image and table share one inspection readout. Keep exactly one active selection.
  function setPicked(side: 'a' | 'b', box: Det | null) {
    o.pickedA.set(side === 'a' ? box : null);
    o.pickedB.set(side === 'b' ? box : null);
  }

  function pickFromSide(side: 'a' | 'b', i: number) {
    const b = (side === 'b' ? o.keptB : o.keptA)()[i];
    if (!b) return;
    const needSide = side === 'b' ? o.inspectSide.peek() !== 'b' : o.compare.peek() && o.inspectSide.peek() !== 'a';
    const switched = needSide || o.tab.peek() !== 'detections';
    if (needSide) o.inspectSide.set(side);
    const sig = side === 'b' ? o.pickedB : o.pickedA;
    const next = sig.peek() === b ? null : b;
    setPicked(side, next);
    if (!next) return;
    if (o.tab.peek() !== 'detections') o.tab.set('detections');
    if (switched) queueMicrotask(() => scrollRowIntoView(rowEl(i), o.isNarrow()));
    else scrollRowIntoView(rowEl(i), o.isNarrow());
  }

  function onrowkey(e: KeyboardEvent, k: number) {
    const list = tableRows.peek(), to = nextRowIndex(e.key, k, list.length);
    if (to === null) return;
    e.preventDefault();
    if (list[to]) rowEl(list[to]!.i)?.focus();
  }

  const clearPicked = () => { o.pickedA.set(null); o.pickedB.set(null); };
  onWindow('paste', o.onpaste);
  onWindow('keydown', (e: KeyboardEvent) => {
    if (e.defaultPrevented || e.key !== 'Escape' || o.pickerOpen.peek() || document.querySelector('dialog[open]')) return;
    if (o.sheetShown()) { e.preventDefault(); e.stopPropagation(); o.closeSheet(); }
    else if (o.pickedA.peek() || o.pickedB.peek()) clearPicked();
  });
  onWindow('pointerdown', (e: PointerEvent) => {
    if ((o.pickedA.peek() || o.pickedB.peek()) && !(e.target as Element | null)?.closest?.('[data-det], [data-box], .zoom-hud')) clearPicked();
  });

  return {
    showingB, tableResult, tableRows, tableSelectedIdx, tableActiveIdx, tabRow,
    pickFromTable: (box: Det | null) => setPicked(showingB.peek() ? 'b' : 'a', box),
    pickFromImage: (i: number) => pickFromSide('a', i), pickFromImageB: (i: number) => pickFromSide('b', i), onrowkey,
  };
}
