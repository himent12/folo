// Frame-consistent PNG and JSON export controller for Playground (Single & Compare A/B modes).
import { computed, signal, type Signal } from 'fw';
import type { DatasetImage as Img, Model, Prediction } from '$lib/api/types';
import { toast } from '$lib/ui/toast';
import type { CompareViewMode } from './compare';
import { compareBadgeText, exportComparePng, exportDetectionsJson, exportSinglePng, visibleTruthBoxes } from './export';
import { sourceImageKey, type Source } from './source';
import type { TrackTrail } from './tracking';
import type { Det } from './viewState';
import { viewportSplitToImagePct, type ZoomState } from './zoomState';

export interface UsePlaygroundExportInput {
  source: Signal<Source | null>;
  src: Signal<string | null>;
  dims: () => { width: number; height: number } | null;
  shortName: () => string;
  modelA: () => Model | null;
  modelB: () => Model | null;
  predA: Signal<Prediction | null>;
  predB: Signal<Prediction | null>;
  predSourceKeyA: Signal<string | null>;
  predSourceKeyB: Signal<string | null>;
  resultA: () => { boxes: Det[]; ms: number } | null;
  resultB: () => { boxes: Det[]; ms: number } | null;
  rowsA: () => { b: Det; i: number }[];
  rowsB: () => { b: Det; i: number }[];
  trailsA?: () => readonly TrackTrail[] | undefined;
  classesA: () => string[];
  classesB: () => string[];
  truthOnly: () => Set<number> | null;
  truthBoxes: () => Img['boxes'];
  labels: Signal<boolean>;
  scores: Signal<boolean>;
  predictingA: Signal<boolean>;
  predictingB: Signal<boolean>;
  errorA: Signal<unknown>;
  errorB: Signal<unknown>;
  weightsMissingA: Signal<boolean>;
  weightsMissingB: Signal<boolean>;
  compare: Signal<boolean>;
  compareView: Signal<CompareViewMode>;
  splitPct: Signal<number>;
  zoom: ZoomState;
  activeJson: () => unknown;
  isUnsyncedVideoPreview: () => boolean;
  isLiveStreaming: () => boolean;
}

const EXPORT_KEY = 'playground-export';

const buildExportBase = (shortName: string, compare: boolean, modelAName?: string, modelBName?: string) => {
  const stem = shortName.replace(/\.[^.]+$/, '') || 'playground';
  return compare ? `${stem}-${modelAName ?? 'a'}-vs-${modelBName ?? 'b'}` : `${stem}-${modelAName ?? 'detections'}`;
};

export function usePlaygroundExport(o: UsePlaygroundExportInput) {
  const exportingPng = signal(false);
  const curSourceKey = computed(() => { const s = o.source.get(); return s ? sourceImageKey(s) : null; });
  const predAMatches = computed(() => !!o.resultA() && curSourceKey.get() !== null && o.predSourceKeyA.get() === curSourceKey.get());
  const predBMatches = computed(() => !!o.resultB() && curSourceKey.get() !== null && o.predSourceKeyB.get() === curSourceKey.get());

  const canExport = computed(() => {
    if (!o.source.get() || !o.dims() || o.isLiveStreaming() || o.isUnsyncedVideoPreview() || o.predictingA.get()) return false;
    if (!o.compare.get()) return predAMatches.get();
    if (o.predictingB.get()) return false;
    const aOk = predAMatches.get() || (!o.resultA() && (!!o.errorA.get() || o.weightsMissingA.get()));
    const bOk = predBMatches.get() || (!o.resultB() && (!!o.errorB.get() || o.weightsMissingB.get()));
    return aOk && bOk && (predAMatches.get() || predBMatches.get());
  });

  async function exportPngWithView(compareViewOverride?: CompareViewMode) {
    const s = o.source.peek();
    const d = o.dims();
    if (!s || !d || exportingPng.peek() || !canExport.peek()) return;
    const key = sourceImageKey(s);
    const predA = o.predSourceKeyA.peek() === key ? o.predA.peek() : null;
    const predB = o.predSourceKeyB.peek() === key ? o.predB.peek() : null;
    const compare = o.compare.peek();
    const view = compareViewOverride ?? o.compareView.peek();
    const boxesA = predA ? o.rowsA().map((r) => r.b) : [];
    const boxesB = predB ? o.rowsB().map((r) => r.b) : [];
    const truth = visibleTruthBoxes(o.truthBoxes(), o.truthOnly());
    const labels = o.labels.peek();
    const scores = o.scores.peek();
    const filenameBase = buildExportBase(o.shortName(), compare, o.modelA()?.name, o.modelB()?.name);
    const splitPct = compare && view === 'split'
      ? viewportSplitToImagePct({ splitPct: o.splitPct.peek(), viewportW: o.zoom.viewportW.peek(), viewportH: o.zoom.viewportH.peek(), imgW: d.width, imgH: d.height, z: o.zoom.z.peek(), nx: o.zoom.nx.peek() })
      : o.splitPct.peek();
    exportingPng.set(true);
    try {
      const shared = { source: s, src: o.src.peek(), width: d.width, height: d.height, filenameBase };
      const ok = compare
        ? await exportComparePng({
            ...shared,
            view,
            splitPct,
            layerA: { boxes: boxesA, trails: predA ? o.trailsA?.() : undefined, truth, classes: o.classesA(), labels, scores, caption: compareBadgeText('A', o.modelA()?.name ?? 'Model A', predA ? boxesA.length : null, predA?.timing.total_ms ?? null) },
            layerB: { boxes: boxesB, truth, classes: o.classesB(), labels, scores, caption: compareBadgeText('B', o.modelB()?.name ?? 'Model B', predB ? boxesB.length : null, predB?.timing.total_ms ?? null) },
          })
        : await exportSinglePng({ ...shared, layer: { boxes: boxesA, trails: predA ? o.trailsA?.() : undefined, truth, classes: o.classesA(), labels, scores } });
      if (ok) toast.success('Annotated PNG exported', compare ? 'Saved Model A/B comparison image.' : 'Saved annotated detections image.', undefined, { key: EXPORT_KEY });
    } catch (err) {
      toast.error(err instanceof Error ? err : new Error('Could not export annotated PNG.'), 'Export failed', { key: EXPORT_KEY });
    } finally {
      exportingPng.set(false);
    }
  }

  return {
    exportingPng,
    predAMatches,
    predBMatches,
    canExport,
    onExportPng: () => exportPngWithView(),
    onExportCompareSideBySidePng: () => exportPngWithView('side-by-side'),
    onExportJson: () => {
      const payload = o.activeJson();
      if (!canExport.peek() || !payload) return;
      const compare = o.compare.peek();
      if (exportDetectionsJson(buildExportBase(o.shortName(), compare, o.modelA()?.name, o.modelB()?.name), payload)) {
        toast.success('JSON exported', compare ? 'Saved Model A/B comparison JSON.' : 'Saved detections JSON.', undefined, { key: EXPORT_KEY });
      }
    },
  };
}
