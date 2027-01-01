// Helpers and reactive ByteTrack controller for Playground live video & webcam tracking.
import { computed, effect, onCleanup, signal, untrack } from 'fw';
import { ApiError } from '$lib/api/client';
import type { PredictBox, Prediction } from '$lib/api/types';
import type { ViewBox } from '$lib/detect/DetectionView';
import { effectiveMinConf, filterDetections, thresholdForClass } from '$lib/detect/nms';
import { inferenceMetaKey } from '$lib/inference/browser';
import type { BrowserEngine, FoloTrackedBox, FoloTrackOptions, Tracker } from '$lib/inference/browser';
import type { CsvCell } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import { exportTracksCsv as downloadTracksCsv, exportTracksJson as downloadTracksJson } from './export';
import type { FrameMeta, MediaMode } from './media';
import { perClassConfKey, type PerClassConfMap } from './perClassConf';
import { filterIouFor, predPresetKey, score } from './predict';

interface TrackTrailPoint { x: number; y: number }
export interface TrackTrail { track_id: number; class: number; points: TrackTrailPoint[] }
export interface TrackObservation { frame: number; timestamp_ms: number; track_id: number; class_id: number; class_name: string; confidence: number; x1: number; y1: number; x2: number; y2: number }
/** `unique_tracks` are all IDs, `lasting_tracks` those that were seen for at least a second. */
interface TrackClassCount { class_id: number; class_name: string; unique_tracks: number; lasting_tracks: number; observations: number }
export interface TrackSessionSummary { active_tracks: number; unique_tracks: number; lasting_tracks: number; frames_recorded: number; observations_recorded: number; observations_dropped: number; truncated: boolean; by_class: TrackClassCount[] }
export interface TrackExportPayload { source: string; mode: 'video' | 'webcam'; model_id: string | null; model_name: string | null; summary: TrackSessionSummary; observations: TrackObservation[] }

const MAX_TRAIL_POINTS = 20;
export const MAX_TRACK_OBSERVATIONS = 10_000, MAX_TRACK_SUMMARIES = 5_000;
export const TRACK_CSV_HEADERS = ['frame', 'timestamp_ms', 'track_id', 'class_id', 'class_name', 'confidence', 'x1', 'y1', 'x2', 'y2'] as const;
export const EMPTY_TRACK_SUMMARY: TrackSessionSummary = { active_tracks: 0, unique_tracks: 0, lasting_tracks: 0, frames_recorded: 0, observations_recorded: 0, observations_dropped: 0, truncated: false, by_class: [] };

const fix = (v: number, digits: number) => (Number.isFinite(v) ? Number(v.toFixed(digits)) : 0);

/** Steps of the tracker per second. It moves and forgets objects by pictures of a 30 fps camera, not by results. */
const TRACK_FPS = 30;
/**
 * How long a hidden object is remembered, in those steps: about 2 s at up to 30 results per second. Each gap is rounded to
 * whole steps, so it is 1.5 s at 20 results per second and 2.4 s at 25.
 */
const TRACK_BUFFER = 60;

/** Without `countsSkipped`, the tracker counts results, and its default of 30 stays. */
export function trackerOptionsForConf(conf: number, countsSkipped = false): FoloTrackOptions {
  const high = Math.max(0, Math.min(1, Number.isFinite(conf) ? conf : 0.25));
  return { highThresh: high, lowThresh: Math.min(0.1, high), newTrackThresh: high, minHits: 1, classAware: true, ...(countsSkipped && { trackBuffer: TRACK_BUFFER }) };
}

/** Pictures of a 30 fps camera between two that were tracked. 0 if a time is missing or went back. */
export function skippedFrames(previousMs: number | null, currentMs: number | null): number {
  const steps = previousMs === null || currentMs === null ? 0 : Math.round((currentMs - previousMs) * TRACK_FPS / 1000);
  return Number.isFinite(steps) ? Math.max(0, steps - 1) : 0;
}

/** How much longer than the shortest delay a camera picture can take, in ms. Then the camera's time has stopped or jumped. */
const CAMERA_TOLERANCE_MS = 100;

/**
 * Counts the pictures of a 30 fps camera to skip before each tracked picture. Every picture gets one time on the clock: the
 * camera's own time plus the shortest delay so far, or the time when it was copied if the camera gave none. The tracker has its
 * own time, which each result moves by at least one step. When a slow camera shows a picture to several results, that time gets
 * ahead, and the next difference is shorter.
 */
class PictureClock {
  #delay = Infinity; #time: number | null = null;

  /** Pictures to skip before this one. 0 for the first one and without a time. */
  next(meta: FrameMeta | null): number {
    if (!meta) { this.clear(); return 0; }
    const { timestampMs: clock, cameraMs: camera = null } = meta; let time = clock;
    if (camera !== null) {
      const delay = clock - camera;
      if (delay < this.#delay || delay > this.#delay + CAMERA_TOLERANCE_MS) this.#delay = delay;
      time = camera + this.#delay;
    }
    const skipped = skippedFrames(this.#time, time);
    // Rounding puts the tracker at most half a step ahead of the clock. Repeats must not put it further.
    this.#time = camera === null || this.#time === null ? time : Math.min(this.#time + (skipped + 1) * 1000 / TRACK_FPS, clock + 500 / TRACK_FPS);
    return skipped;
  }

  clear(): void { this.#delay = Infinity; this.#time = null; }
}

export function formatBoxChipText(box: Pick<ViewBox, 'class' | 'score' | 'track_id'>, classes: readonly string[], showScore: boolean): string {
  const head = `${box.track_id !== undefined ? `#${box.track_id} ` : ''}${classes[box.class] ?? `class ${box.class}`}`;
  return showScore && box.score !== undefined ? `${head} ${score(box.score)}` : head;
}

export class TrackTrailHistory {
  #entries = new Map<number, { class: number; points: TrackTrailPoint[]; missed: number }>();
  constructor(readonly maxPoints = MAX_TRAIL_POINTS, readonly staleAfter = 3) {}

  update(boxes: readonly Pick<FoloTrackedBox, 'track_id' | 'class' | 'x1' | 'y1' | 'x2' | 'y2'>[]): TrackTrail[] {
    const seen = new Set<number>();
    for (const b of boxes) {
      seen.add(b.track_id);
      const pt = { x: (b.x1 + b.x2) / 2, y: (b.y1 + b.y2) / 2 }, prev = this.#entries.get(b.track_id);
      if (prev) { prev.class = b.class; prev.missed = 0; prev.points.push(pt); if (prev.points.length > this.maxPoints) prev.points.shift(); }
      else this.#entries.set(b.track_id, { class: b.class, points: [pt], missed: 0 });
    }
    for (const [id, entry] of this.#entries) if (!seen.has(id) && ++entry.missed > this.staleAfter) this.#entries.delete(id);
    const out: TrackTrail[] = [];
    for (const [track_id, entry] of this.#entries) if (entry.points.length >= 2) out.push({ track_id, class: entry.class, points: [...entry.points] });
    return out;
  }

  clear(): void { this.#entries.clear(); }
}

/** From its first to its last result, an ID has to be seen this long to count as lasting. Most shorter ones are an object that got a new ID. */
const LASTING_MS = 1000;

export class TrackHistoryRecorder {
  #observations: TrackObservation[] = [];
  #seenTracks = new Map<number, { class_id: number; class_name: string; observations: number; firstMs: number; lastMs: number }>();
  #framesRecorded = 0; #activeTracks = 0; #droppedObservations = 0; #trackSummaryCapped = false;
  constructor(readonly maxObservations = MAX_TRACK_OBSERVATIONS, readonly maxTrackSummaries = MAX_TRACK_SUMMARIES) {}

  /** Without a time (null), an ID is lasting at once. */
  record(frame: number, timestampMs: number | null, boxes: readonly Pick<FoloTrackedBox, 'track_id' | 'class' | 'name' | 'score' | 'x1' | 'y1' | 'x2' | 'y2'>[], classes: readonly string[]): TrackSessionSummary {
    const safeFrame = Number.isFinite(frame) ? Math.max(0, Math.round(frame)) : this.#framesRecorded + 1;
    const timed = timestampMs !== null && Number.isFinite(timestampMs), safeTs = timed ? Math.max(0, Math.round(timestampMs)) : 0, firstMs = timed ? safeTs : -Infinity;
    this.#framesRecorded++; this.#activeTracks = boxes.length;
    for (const b of boxes) {
      const className = classes[b.class] ?? b.name ?? `class ${b.class}`;
      this.#observations.push({ frame: safeFrame, timestamp_ms: safeTs, track_id: b.track_id, class_id: b.class, class_name: className, confidence: fix(b.score, 4), x1: fix(b.x1, 2), y1: fix(b.y1, 2), x2: fix(b.x2, 2), y2: fix(b.y2, 2) });
      const prev = this.#seenTracks.get(b.track_id);
      // A video can go back, so the earliest and the latest time count, not the first and the last result.
      if (prev) { prev.class_id = b.class; prev.class_name = className; prev.observations++; prev.firstMs = Math.min(prev.firstMs, firstMs); prev.lastMs = Math.max(prev.lastMs, safeTs); }
      else if (this.#seenTracks.size < this.maxTrackSummaries) this.#seenTracks.set(b.track_id, { class_id: b.class, class_name: className, observations: 1, firstMs, lastMs: safeTs });
      else this.#trackSummaryCapped = true;
    }
    if (this.#observations.length > this.maxObservations) { const excess = this.#observations.length - this.maxObservations; this.#observations.splice(0, excess); this.#droppedObservations += excess; }
    return this.summary();
  }
  observations(): TrackObservation[] { return this.#observations.slice(); }
  summary(): TrackSessionSummary {
    const byClass = new Map<number, TrackClassCount>(); let lasting = 0;
    for (const e of this.#seenTracks.values()) {
      const cur = byClass.get(e.class_id), lasts = e.lastMs - e.firstMs >= LASTING_MS ? 1 : 0;
      lasting += lasts;
      if (cur) { cur.unique_tracks++; cur.lasting_tracks += lasts; cur.observations += e.observations; }
      else byClass.set(e.class_id, { class_id: e.class_id, class_name: e.class_name, unique_tracks: 1, lasting_tracks: lasts, observations: e.observations });
    }
    return {
      active_tracks: this.#activeTracks, unique_tracks: this.#seenTracks.size, lasting_tracks: lasting, frames_recorded: this.#framesRecorded,
      observations_recorded: this.#observations.length, observations_dropped: this.#droppedObservations,
      truncated: this.#droppedObservations > 0 || this.#trackSummaryCapped,
      by_class: [...byClass.values()].sort((a, b) => b.unique_tracks - a.unique_tracks || b.observations - a.observations || a.class_id - b.class_id),
    };
  }
  clear(): void { this.#observations = []; this.#seenTracks.clear(); this.#framesRecorded = this.#activeTracks = this.#droppedObservations = 0; this.#trackSummaryCapped = false; }
}

export const buildTrackExportJson = (opts: {
  sourceName: string; mode: 'video' | 'webcam'; modelId: string | null; modelName: string | null;
  summary: TrackSessionSummary; observations: readonly TrackObservation[];
}): TrackExportPayload => ({ source: opts.sourceName || opts.mode, mode: opts.mode, model_id: opts.modelId, model_name: opts.modelName, summary: opts.summary, observations: [...opts.observations] });

export const buildTrackExportCsvRows = (observations: readonly TrackObservation[]): CsvCell[][] =>
  observations.map((o) => [o.frame, o.timestamp_ms, o.track_id, o.class_id, o.class_name, o.confidence, o.x1, o.y1, o.x2, o.y2]);

export interface UseTrackingInput {
  engine: BrowserEngine; browserOff: () => string | null; mediaMode: () => MediaMode; mediaKey: () => string | null;
  frameKey?: () => string | null; frameMeta?: () => FrameMeta | null;
  predMatchesFrame?: () => boolean; sourceName?: () => string; modelId: () => string | null; modelName?: () => string | null;
  classes: () => readonly string[]; pred: () => Prediction | null; conf: () => number; perClassConf?: () => PerClassConfMap;
  iou: () => number; maxDet: () => number; o2o: () => boolean; maxObservations?: number;
}

const NO_TRACKER_TIP = 'This folo-wasm build does not include FoloTracker. Rebuild folo-wasm to enable Track IDs.';
const NO_WASM_TIP = 'Track IDs requires the folo-wasm browser runtime.', TOAST_KEY = 'playground-tracking';
const safeFree = (t: Tracker | null | undefined) => { if (t) { try { t.free(); } catch {} } };

export function useTracking(input: UseTrackingInput) {
  const enabled = signal(false), loading = signal(false), loadError = signal<string | null>(null);
  const activeCount = signal(0), trails = signal<TrackTrail[]>([]), summary = signal<TrackSessionSummary>(EMPTY_TRACK_SUMMARY);
  const trackedFrame = signal<{ pred: Prediction; frameKey: string | null; threshKey: string; boxes: PredictBox[] } | null>(null), trackerReadyTick = signal(0);
  let tracker: Tracker | null = null, trackerConf: number | null = null, trackerThreshKey = '', trackerSeq = 0;
  let alive = true, lastProcessedPred: Prediction | null = null, lastProcessedFrameKey: string | null = null, fallbackFrame = 0;
  const activeTrackedClasses = new Set<number>(), trailHistory = new TrackTrailHistory(), pictures = new PictureClock();
  const trackHistory = new TrackHistoryRecorder(input.maxObservations ?? MAX_TRACK_OBSERVATIONS, MAX_TRACK_SUMMARIES);

  const curThreshKey = () => `${input.conf()}|${perClassConfKey(input.perClassConf?.())}`;
  const supported = computed(() => !input.browserOff() && !loadError.get() && input.engine.capabilities.tracker !== false);
  const disabledReason = computed(() => input.browserOff() ? NO_WASM_TIP : (loadError.get() ?? (input.engine.capabilities.tracker === false ? NO_TRACKER_TIP : null)));

  function clearOutputs(ignorePred: Prediction | null = null) {
    trailHistory.clear(); trackHistory.clear(); activeTrackedClasses.clear(); fallbackFrame = 0; pictures.clear();
    trails.set([]); activeCount.set(0); summary.set(EMPTY_TRACK_SUMMARY); trackedFrame.set(null);
    lastProcessedPred = ignorePred; lastProcessedFrameKey = null;
  }
  const freeTracker = () => { trackerSeq++; const prev = tracker; tracker = null; trackerConf = null; loading.set(false); safeFree(prev); };
  const reset = (ignorePred: Prediction | null = untrack(() => input.pred())) => { clearOutputs(ignorePred); if (tracker) { try { tracker.reset(); } catch { freeTracker(); } } };

  async function ensureTracker(wantConf: number) {
    if (!alive || (tracker && trackerConf !== null && Math.abs(trackerConf - wantConf) <= 1e-4)) return;
    const seq = ++trackerSeq, old = tracker;
    tracker = null; trackerConf = null; safeFree(old); loading.set(true);
    try {
      const created = await input.engine.createTracker((countsSkipped) => trackerOptionsForConf(wantConf, countsSkipped));
      if (!alive || seq !== trackerSeq || !enabled.peek() || input.mediaMode() === 'none') return safeFree(created);
      if (!created) { enabled.set(false); clearOutputs(); return void toast.info('Track IDs unavailable', NO_TRACKER_TIP, undefined, { key: TOAST_KEY }); }
      tracker = created; trackerConf = wantConf; trackerReadyTick.set((t) => t + 1);
    } catch (err) {
      if (!alive || seq !== trackerSeq) return;
      enabled.set(false); clearOutputs();
      if (err instanceof ApiError && err.code === 'wasm_not_built') { loadError.set(NO_WASM_TIP); toast.info('Track IDs unavailable', NO_WASM_TIP, undefined, { key: TOAST_KEY }); }
      else toast.error(err, 'Could not start Track IDs', { key: TOAST_KEY });
    } finally { if (alive && seq === trackerSeq) loading.set(false); }
  }

  function setEnabled(next: boolean) {
    if ((next && !supported.peek()) || enabled.peek() === next) return;
    enabled.set(next);
    if (!next) reset(); else { lastProcessedPred = null; lastProcessedFrameKey = null; }
  }

  let lastMediaKey: string | null = null, lastModelId: string | null = null;
  effect(() => {
    const mode = input.mediaMode(), key = input.mediaKey(), mid = input.modelId();
    untrack(() => {
      if (mode === 'none') { clearOutputs(); freeTracker(); lastMediaKey = null; return; }
      if (lastMediaKey !== null && key !== lastMediaKey) reset();
      if (lastModelId !== null && mid !== lastModelId) { const cur = input.pred(); reset(cur && cur.model_id === lastModelId ? cur : null); }
      lastMediaKey = key; lastModelId = mid;
    });
  });

  effect(() => {
    const on = enabled.get(), mode = input.mediaMode(), eff = effectiveMinConf(input.conf(), input.perClassConf?.()), tk = curThreshKey();
    if (!on || mode === 'none') return;
    untrack(() => {
      const confChanged = tracker && trackerConf !== null && Math.abs(trackerConf - eff) > 1e-4, threshChanged = tracker && tk !== trackerThreshKey;
      trackerThreshKey = tk;
      if (confChanged) clearOutputs();
      else if (threshChanged && tracker) { reset(null); trackerReadyTick.set((t) => t + 1); }
      void ensureTracker(eff);
    });
  });

  effect(() => {
    const on = enabled.get(), mode = input.mediaMode(), p = input.pred(), fk = input.frameKey ? input.frameKey() : null;
    const matchesFrame = input.predMatchesFrame ? input.predMatchesFrame() : true;
    void trackerReadyTick.get();
    if (!on || mode === 'none' || !p || !matchesFrame) return untrack(() => { if (!p) { trackedFrame.set(null); lastProcessedFrameKey = null; } });
    untrack(() => {
      if (!tracker || p === lastProcessedPred) return;
      const cur = trackedFrame.peek();
      if (fk !== null && fk === lastProcessedFrameKey && cur?.frameKey === fk && cur.threshKey === trackerThreshKey && cur.pred.model_id === p.model_id
        && predPresetKey(cur.pred) === predPresetKey(p) && inferenceMetaKey(cur.pred.inference) === inferenceMetaKey(p.inference)
        && (cur.pred.backend ?? 'server') === (p.backend ?? 'server')) {
        lastProcessedPred = p; return trackedFrame.set({ pred: p, frameKey: fk, threshKey: cur.threshKey, boxes: cur.boxes });
      }
      lastProcessedPred = p; lastProcessedFrameKey = fk;
      const c = input.conf(), pcc = input.perClassConf?.(), eff = effectiveMinConf(c, pcc), cls = input.classes();
      const eligible = p.boxes.filter((b) => { const t = thresholdForClass(b.class, c, pcc); return b.score >= t || (b.score >= Math.min(0.1, t) && b.score < eff && activeTrackedClasses.has(b.class)); });
      // After a reset, the picture on screen can be tracked again. The new tracker has then seen it, so its time counts.
      const meta = input.frameMeta?.() ?? null, skipped = pictures.next(meta);
      if (skipped > 0) tracker.skipFrames?.(skipped);
      const tracked = tracker.update(filterDetections(eligible, { conf: Math.min(0.1, eff), iou: filterIouFor(p, input.iou(), input.o2o()), maxDet: input.maxDet() }));
      for (const t of tracked) activeTrackedClasses.add(t.class);
      const boxes: PredictBox[] = tracked.map((t) => ({ class: t.class, name: cls[t.class] ?? t.name, score: t.score, x1: t.x1, y1: t.y1, x2: t.x2, y2: t.y2, track_id: t.track_id }));
      fallbackFrame++;
      trackedFrame.set({ pred: p, frameKey: fk, threshKey: curThreshKey(), boxes });
      trails.set(trailHistory.update(tracked)); activeCount.set(tracked.length);
      summary.set(trackHistory.record(meta ? meta.frame : fallbackFrame, meta ? meta.timestampMs : null, tracked, cls));
    });
  });

  onCleanup(() => { alive = false; clearOutputs(); freeTracker(); });

  const exportFilenameBase = () => {
    const mode = untrack(() => input.mediaMode());
    const stem = (untrack(() => input.sourceName?.() ?? '') || (mode === 'webcam' ? 'webcam' : 'video')).replace(/\.[^.]+$/, '') || 'tracks';
    const mName = untrack(() => input.modelName?.() ?? input.modelId() ?? '');
    return mName ? `${stem}-${mName}-tracks` : `${stem}-tracks`;
  };

  return {
    enabled, loading, supported, disabledReason, activeCount, trails, summary, setEnabled, reset, clearTracks: () => reset(),
    boxesFor: (p: Prediction | null): PredictBox[] | null => {
      if (!enabled.get() || !p) return null;
      const frame = trackedFrame.get();
      return frame && frame.pred === p && frame.threshKey === curThreshKey() ? frame.boxes : null;
    },
    getObservations: () => trackHistory.observations(),
    exportTracksJson: (): boolean => {
      const mode = untrack(() => input.mediaMode()), obs = trackHistory.observations();
      if (mode === 'none' || !obs.length) return false;
      return downloadTracksJson(exportFilenameBase(), buildTrackExportJson({
        sourceName: untrack(() => input.sourceName?.() ?? '') || mode, mode, modelId: untrack(() => input.modelId()),
        modelName: untrack(() => input.modelName?.() ?? null), summary: trackHistory.summary(), observations: obs,
      }));
    },
    exportTracksCsv: (): boolean => { const obs = trackHistory.observations(); return obs.length ? downloadTracksCsv(exportFilenameBase(), obs) : false; },
  };
}
export type TrackingController = ReturnType<typeof useTracking>;
