// Reactive ByteTrack controller for Playground live video & webcam sessions.
import { computed, effect, onCleanup, signal, untrack } from 'fw';
import { ApiError } from '$lib/api/client';
import type { PredictBox, Prediction } from '$lib/api/types';
import { effectiveMinConf, filterDetections, thresholdForClass } from '$lib/detect/nms';
import type { BrowserEngine, Tracker } from '$lib/inference/browser';
import { toast } from '$lib/ui/toast';
import { exportTracksCsv as downloadTracksCsv, exportTracksJson as downloadTracksJson } from './export';
import { perClassConfKey, type PerClassConfMap } from './perClassConf';
import {
  buildTrackExportJson,
  EMPTY_TRACK_SUMMARY,
  MAX_TRACK_OBSERVATIONS,
  MAX_TRACK_SUMMARIES,
  trackerOptionsForConf,
  TrackHistoryRecorder,
  TrackTrailHistory,
  type TrackSessionSummary,
  type TrackTrail,
} from './tracking';
import type { MediaMode } from './useMediaSession';

export interface UseTrackingInput {
  engine: BrowserEngine;
  browserOff: () => string | null;
  mediaMode: () => MediaMode;
  mediaKey: () => string | null;
  frameKey?: () => string | null;
  frameMeta?: () => { frame: number; timestampMs: number } | null;
  predMatchesFrame?: () => boolean;
  sourceName?: () => string;
  modelId: () => string | null;
  modelName?: () => string | null;
  classes: () => readonly string[];
  pred: () => Prediction | null;
  conf: () => number;
  perClassConf?: () => PerClassConfMap;
  iou: () => number;
  maxDet: () => number;
  o2o: () => boolean;
  maxObservations?: number;
}

const NO_TRACKER_TIP = 'This folo-wasm build does not include FoloTracker. Rebuild folo-wasm to enable Track IDs.';
const NO_WASM_TIP = 'Track IDs requires the folo-wasm browser runtime.';
const TOAST_KEY = 'playground-tracking';
const safeFree = (t: Tracker | null | undefined) => { if (t) { try { t.free(); } catch { /* already freed */ } } };

export function useTracking(input: UseTrackingInput) {
  const enabled = signal(false), loading = signal(false), loadError = signal<string | null>(null);
  const activeCount = signal(0), trails = signal<TrackTrail[]>([]), summary = signal<TrackSessionSummary>(EMPTY_TRACK_SUMMARY);
  const trackedFrame = signal<{ pred: Prediction; frameKey: string | null; threshKey: string; boxes: PredictBox[] } | null>(null);
  const trackerReadyTick = signal(0);

  let tracker: Tracker | null = null, trackerConf: number | null = null, trackerThreshKey = '', trackerSeq = 0;
  let alive = true, lastProcessedPred: Prediction | null = null, lastProcessedFrameKey: string | null = null, fallbackFrame = 0;
  const activeTrackedClasses = new Set<number>();
  const trailHistory = new TrackTrailHistory();
  const trackHistory = new TrackHistoryRecorder(input.maxObservations ?? MAX_TRACK_OBSERVATIONS, MAX_TRACK_SUMMARIES);

  const curThreshKey = () => `${input.conf()}|${perClassConfKey(input.perClassConf?.())}`;
  const supported = computed(() => !input.browserOff() && !loadError.get() && input.engine.capabilities.tracker !== false);
  const disabledReason = computed(() => input.browserOff() ? NO_WASM_TIP : (loadError.get() ?? (input.engine.capabilities.tracker === false ? NO_TRACKER_TIP : null)));

  function clearOutputs(ignorePred: Prediction | null = null) {
    trailHistory.clear();
    trackHistory.clear();
    activeTrackedClasses.clear();
    fallbackFrame = 0;
    trails.set([]);
    activeCount.set(0);
    summary.set(EMPTY_TRACK_SUMMARY);
    trackedFrame.set(null);
    lastProcessedPred = ignorePred;
    lastProcessedFrameKey = null;
  }

  function freeTracker() {
    trackerSeq++;
    const prev = tracker;
    tracker = null;
    trackerConf = null;
    loading.set(false);
    safeFree(prev);
  }

  function reset(ignorePred: Prediction | null = untrack(() => input.pred())) {
    clearOutputs(ignorePred);
    if (tracker) { try { tracker.reset(); } catch { freeTracker(); } }
  }

  async function ensureTracker(wantConf: number) {
    if (!alive || (tracker && trackerConf !== null && Math.abs(trackerConf - wantConf) <= 1e-4)) return;
    const seq = ++trackerSeq, old = tracker;
    tracker = null; trackerConf = null; safeFree(old);
    loading.set(true);
    try {
      const created = await input.engine.createTracker(trackerOptionsForConf(wantConf));
      if (!alive || seq !== trackerSeq || !enabled.peek() || input.mediaMode() === 'none') return safeFree(created);
      if (!created) { enabled.set(false); clearOutputs(); return void toast.info('Track IDs unavailable', NO_TRACKER_TIP, undefined, { key: TOAST_KEY }); }
      tracker = created; trackerConf = wantConf; trackerReadyTick.set((t) => t + 1);
    } catch (err) {
      if (!alive || seq !== trackerSeq) return;
      enabled.set(false); clearOutputs();
      if (err instanceof ApiError && err.code === 'wasm_not_built') { loadError.set(NO_WASM_TIP); toast.info('Track IDs unavailable', NO_WASM_TIP, undefined, { key: TOAST_KEY }); }
      else toast.error(err, 'Could not start Track IDs', { key: TOAST_KEY });
    } finally {
      if (alive && seq === trackerSeq) loading.set(false);
    }
  }

  function setEnabled(next: boolean) {
    if ((next && !supported.peek()) || enabled.peek() === next) return;
    enabled.set(next);
    if (!next) reset();
    else { lastProcessedPred = null; lastProcessedFrameKey = null; }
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
      const confChanged = tracker && trackerConf !== null && Math.abs(trackerConf - eff) > 1e-4;
      const threshChanged = tracker && tk !== trackerThreshKey;
      trackerThreshKey = tk;
      if (confChanged) clearOutputs();
      else if (threshChanged && tracker) { reset(null); trackerReadyTick.set((t) => t + 1); }
      void ensureTracker(eff);
    });
  });

  effect(() => {
    const on = enabled.get(), mode = input.mediaMode(), p = input.pred();
    const fk = input.frameKey ? input.frameKey() : null, matchesFrame = input.predMatchesFrame ? input.predMatchesFrame() : true;
    void trackerReadyTick.get();
    if (!on || mode === 'none' || !p || !matchesFrame) {
      return untrack(() => { if (!p) { trackedFrame.set(null); lastProcessedFrameKey = null; } });
    }
    untrack(() => {
      if (!tracker || p === lastProcessedPred) return;
      const cur = trackedFrame.peek();
      if (fk !== null && fk === lastProcessedFrameKey && cur?.frameKey === fk && cur.threshKey === trackerThreshKey && cur.pred.model_id === p.model_id && (cur.pred.backend ?? 'server') === (p.backend ?? 'server')) {
        lastProcessedPred = p;
        return trackedFrame.set({ pred: p, frameKey: fk, threshKey: cur.threshKey, boxes: cur.boxes });
      }
      lastProcessedPred = p; lastProcessedFrameKey = fk;
      const c = input.conf(), pcc = input.perClassConf?.(), eff = effectiveMinConf(c, pcc), cls = input.classes();
      const eligible = p.boxes.filter((b) => {
        const t = thresholdForClass(b.class, c, pcc);
        return b.score >= t || (b.score >= Math.min(0.1, t) && b.score < eff && activeTrackedClasses.has(b.class));
      });
      const tracked = tracker.update(filterDetections(eligible, { conf: Math.min(0.1, eff), iou: input.o2o() ? 1 : input.iou(), maxDet: input.maxDet() }));
      for (const t of tracked) activeTrackedClasses.add(t.class);
      const boxes: PredictBox[] = tracked.map((t) => ({ class: t.class, name: cls[t.class] ?? t.name, score: t.score, x1: t.x1, y1: t.y1, x2: t.x2, y2: t.y2, track_id: t.track_id }));
      const meta = input.frameMeta?.();
      fallbackFrame++;
      trackedFrame.set({ pred: p, frameKey: fk, threshKey: curThreshKey(), boxes });
      trails.set(trailHistory.update(tracked));
      activeCount.set(tracked.length);
      summary.set(trackHistory.record(meta ? meta.frame : fallbackFrame, meta ? meta.timestampMs : 0, tracked, cls));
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
    enabled, loading, supported, disabledReason, activeCount, trails, summary, setEnabled, reset,
    clearTracks: () => reset(),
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
