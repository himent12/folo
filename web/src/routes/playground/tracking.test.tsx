// @vitest-environment happy-dom
// Playground live ByteTrack (`FoloTracker`) lifecycle, trail rendering, graceful fallback without `FoloTracker`,
// `track_id` in ResultsPanel & JSON output, trajectory history/export, and `folo2` Browser Engine status badge tests.
import { flush as flushSync, signal, type Signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import type { Prediction } from '$lib/api/types';
import DetectionView from '$lib/detect/DetectionView';
import { BrowserEngine, detectorInfoBadge } from '$lib/inference/browser';
import { pendingBlobRevokeCount, revokePendingBlobUrls, toCsv } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import { drawAnnotations } from './export';
import MediaBar from './MediaBar';
import PlaygroundTiming from './PlaygroundTiming';
import ResultsPanel from './ResultsPanel';
import {
  cleanupPlayground,
  click,
  makeBox,
  makeDetectorInfo,
  makeFakeMediaSession,
  makeFakeWasm,
  makePred,
  makeTrackingInput,
  mockCanvas2d,
  mockDownloads,
  mountView,
} from './testHelpers';
import {
  buildTrackExportCsvRows,
  buildTrackExportJson,
  formatBoxChipText,
  TRACK_CSV_HEADERS,
  TrackHistoryRecorder,
  TrackTrailHistory,
  trackerOptionsForConf,
} from './tracking';
import type { MediaMode } from './useMediaSession';
import { useTracking } from './useTracking';
import { predictionJson } from './viewState';

const predFrame = (x: number, score = 0.9, modelId = 'm1'): Prediction =>
  makePred([makeBox(0, 'circle', score, x, 20, x + 40, 60)], { model_id: modelId, image: { width: 640, height: 360 }, device: 'cpu', backend: 'cpu' });

function mountTracker(
  engine: BrowserEngine,
  opts: {
    mediaMode?: Signal<MediaMode>;
    mediaKey?: Signal<string | null>;
    frameKey?: Signal<string | null>;
    frameMeta?: Signal<{ frame: number; timestampMs: number } | null>;
    predMatchesFrame?: Signal<boolean>;
    modelId?: Signal<string | null>;
    classes?: Signal<string[]>;
    pred?: Signal<Prediction | null>;
    iou?: Signal<number>;
    maxDet?: Signal<number>;
    maxObservations?: number;
    withMediaBar?: boolean;
    mediaBarOverrides?: Record<string, unknown>;
  } = {},
) {
  const mediaMode = opts.mediaMode ?? signal<MediaMode>('video');
  const mediaKey = opts.mediaKey ?? signal<string | null>('video:1');
  const modelId = opts.modelId ?? signal<string | null>('m1');
  const classes = opts.classes ?? signal<string[]>(['circle']);
  const pred = opts.pred ?? signal<Prediction | null>(null);
  const iou = opts.iou ?? signal(0.45);
  const maxDet = opts.maxDet ?? signal(300);
  const fakeMedia = opts.withMediaBar ? makeFakeMediaSession({ mode: mediaMode, ...opts.mediaBarOverrides }) : null;
  let ctrl!: ReturnType<typeof useTracking>;
  const view = mountView(() => {
    ctrl = useTracking(makeTrackingInput({
      engine, mediaMode: () => mediaMode.get(), mediaKey: () => mediaKey.get(),
      ...(opts.frameKey ? { frameKey: () => opts.frameKey!.get() } : {}),
      ...(opts.frameMeta ? { frameMeta: () => opts.frameMeta!.get() } : {}),
      ...(opts.predMatchesFrame ? { predMatchesFrame: () => opts.predMatchesFrame!.get() } : {}),
      sourceName: () => 'clip.mp4', modelId: () => modelId.get(), modelName: () => 'shapes-s',
      classes: () => classes.get(), pred: () => pred.get(), iou: () => iou.get(), maxDet: () => maxDet.get(),
      ...(opts.maxObservations !== undefined ? { maxObservations: opts.maxObservations } : {}),
    }));
    return fakeMedia ? <MediaBar media={fakeMedia} predicting={false} tracking={ctrl} /> : <div />;
  });
  return { ctrl, view, host: view.container, mediaKey, modelId, classes, pred, iou, maxDet };
}

afterEach(cleanupPlayground);

describe('BrowserEngine FoloTracker bridge, badge, and trail rendering', () => {
  it('creates FoloTracker when exported, falls back to null when missing, and formats folo2 badges', async () => {
    const withT = makeFakeWasm({ withTracker: true });
    const e1 = withT.makeEngine();
    const opts = trackerOptionsForConf(0.25);
    expect(opts.classes).toBeUndefined();
    const tr = await e1.createTracker(opts);
    expect(tr).not.toBeNull();
    expect(e1.capabilities.tracker).toBe(true);
    tr!.free();
    expect(withT.spy.frees).toBe(1);

    const e2 = makeFakeWasm({ withTracker: false }).makeEngine();
    expect(await e2.createTracker()).toBeNull();
    expect(e2.capabilities.tracker).toBe(false);

    expect(detectorInfoBadge(makeDetectorInfo({
      backend: 'webgpu', device: 'gpu:0', adapter: 'RTX 4080', arch: 'folo2-s', family: 'folo2', headMode: 'o2o', hasO2o: true, hasIouHead: true, precision: 'f16',
    }))).toBe('folo2-s · FOLO v2 · o2o · IoU head · f16');
  });

  it('accumulates bounded center points, prunes missing tracks, clears on reset, and draws trails + #id chips', () => {
    const hist = new TrackTrailHistory(3, 1);
    expect(hist.update([{ track_id: 1, class: 0, x1: 0, y1: 0, x2: 20, y2: 20 }])).toEqual([]);
    const t2 = hist.update([{ track_id: 1, class: 0, x1: 10, y1: 0, x2: 30, y2: 20 }]);
    expect(t2[0]!.points).toEqual([{ x: 10, y: 10 }, { x: 20, y: 10 }]);
    hist.update([{ track_id: 1, class: 0, x1: 20, y1: 0, x2: 40, y2: 20 }]);
    const t4 = hist.update([{ track_id: 1, class: 0, x1: 30, y1: 0, x2: 50, y2: 20 }]);
    expect(t4[0]!.points).toHaveLength(3);
    expect(hist.update([])).toHaveLength(1);
    expect(hist.update([])).toHaveLength(0);
    expect(formatBoxChipText({ class: 0, score: 0.91, track_id: 4 }, ['circle'], true)).toBe('#4 circle 0.91');

    const { ctx, texts, lines } = mockCanvas2d({ stubPrototype: false });
    drawAnnotations(
      ctx,
      { boxes: [{ class: 0, score: 0.91, x1: 30, y1: 0, x2: 50, y2: 20, track_id: 4 }], trails: t4, classes: ['circle'], labels: true, scores: true },
      { ox: 0, oy: 0, width: 320, height: 180 },
    );
    expect(lines.length).toBeGreaterThanOrEqual(2);
    expect(texts).toContain('#4 circle 0.91');
  });
});

describe('useTracking lifecycle: update, reset, free, fallback, and UI integration', () => {
  it('maintains one persistent FoloTracker across frames, resets on triggers, and frees on unmount', async () => {
    const wasm = makeFakeWasm({ withTracker: true });
    const { ctrl, view, mediaKey, modelId, pred } = mountTracker(wasm.makeEngine());

    ctrl.setEnabled(true);
    const f1 = predFrame(10);
    pred.set(f1);
    flushSync();
    await vi.waitFor(() => expect(ctrl.boxesFor(f1)?.[0]?.track_id).toBe(1));
    expect(wasm.spy.created).toHaveLength(1);
    expect(ctrl.activeCount.get()).toBe(1);

    const f2 = predFrame(24);
    pred.set(f2);
    flushSync();
    expect(ctrl.boxesFor(f2)?.[0]?.track_id).toBe(1);
    expect(ctrl.trails.get()).toHaveLength(1);
    expect(wasm.spy.updates).toHaveLength(2);

    for (const [i, trigger] of [
      () => ctrl.reset(),
      () => modelId.set('m2'),
      () => mediaKey.set('video:2'),
      () => ctrl.setEnabled(false),
    ].entries()) {
      trigger();
      flushSync();
      expect(wasm.spy.resets).toBe(i + 1);
      if (i === 0) expect([ctrl.trails.get(), ctrl.activeCount.get()]).toEqual([[], 0]);
    }
    view.unmount();
    expect(wasm.spy.frees).toBe(1);
  });

  it('disables Track IDs in MediaBar when FoloTracker is absent or wasm_not_built', async () => {
    const engine = makeFakeWasm({ withTracker: false }).makeEngine();
    await engine.createTracker();
    const { ctrl, host } = mountTracker(engine, {
      mediaMode: signal<MediaMode>('webcam'), mediaKey: signal<string | null>('webcam:1'),
      withMediaBar: true, mediaBarOverrides: { camActive: signal(true), videoUrl: signal(null), videoReady: signal(false), fps: signal(24), latencyMs: signal(12) },
    });
    const toggle = host.querySelector<HTMLInputElement>('[data-track-toggle] input[role="switch"]')!;
    expect(toggle.disabled).toBe(true);
    expect(ctrl.disabledReason.get()).toContain('FoloTracker');
    const descId = toggle.getAttribute('aria-describedby')!;
    expect(host.querySelector(`#${descId}`)?.textContent).toContain('FoloTracker');

    const failEngine = new BrowserEngine(async () => {
      throw new ApiError(0, 'wasm_not_built', 'not built');
    });
    const { ctrl: ctrl2 } = mountTracker(failEngine, { mediaMode: signal<MediaMode>('webcam'), mediaKey: signal<string | null>('webcam:1') });
    ctrl2.setEnabled(true);
    flushSync();
    await vi.waitFor(() => expect(ctrl2.disabledReason.get()).toContain('folo-wasm'));
    expect([ctrl2.enabled.get(), ctrl2.supported.get()]).toEqual([false, false]);
    failEngine.dispose();
  });

  it('does not leak class names on model switch, skips duplicate frameKey / slider drags, and keeps MediaBar toggle focus', async () => {
    const wasm = makeFakeWasm({ withTracker: true });
    const frameKey = signal<string | null>('video:1:1');
    const { ctrl, host, modelId, classes, pred, iou, maxDet } = mountTracker(wasm.makeEngine(), { frameKey, withMediaBar: true });

    const toggle = host.querySelector<HTMLInputElement>('[data-track-toggle] input[role="switch"]')!;
    toggle.focus();
    ctrl.setEnabled(true);
    const f1 = predFrame(10);
    pred.set(f1);
    flushSync();
    await vi.waitFor(() => expect(ctrl.boxesFor(f1)?.[0]?.track_id).toBe(1));
    expect(document.activeElement).toBe(toggle);
    expect(host.querySelector('[data-track-toggle] input[role="switch"]')).toBe(toggle);

    const f1Dup = predFrame(10);
    pred.set(f1Dup);
    iou.set(0.7);
    maxDet.set(10);
    flushSync();
    expect(wasm.spy.updates).toHaveLength(1);
    expect(ctrl.boxesFor(f1Dup)?.[0]?.track_id).toBe(1);

    pred.set(null);
    flushSync();
    const f1Retry = { ...predFrame(12), backend: 'webgpu' as const };
    pred.set(f1Retry);
    flushSync();
    expect(wasm.spy.updates).toHaveLength(2);
    expect(ctrl.boxesFor(f1Retry)?.[0]?.track_id).toBe(1);

    modelId.set('m2');
    classes.set(['bolt']);
    frameKey.set('video:1:2');
    const f2 = makePred([makeBox(0, 'bolt', 0.9, 20, 20, 60, 60)], { model_id: 'm2', image: { width: 640, height: 360 }, device: 'cpu', backend: 'cpu' });
    pred.set(f2);
    flushSync();
    expect(ctrl.boxesFor(f2)?.[0]?.name).toBe('bolt');
  });

  it('renders #track_id in ResultsPanel, SVG trails in DetectionView, preserves track_id in JSON, and guards folo2 engine badge by backend', () => {
    const pWebgpu: Prediction = { ...predFrame(20), backend: 'webgpu', device: 'gpu:0' };
    const trackedBox = { ...pWebgpu.boxes[0]!, track_id: 7 };
    const json = predictionJson(pWebgpu, true, [trackedBox], { conf: 0.25, iou: 0.45, maxDet: 300, o2o: false });
    expect(json?.boxes[0]).toMatchObject({ track_id: 7, class: 0, name: 'circle' });

    vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(640);
    vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(360);
    const info = makeDetectorInfo({ backend: 'webgpu', device: 'gpu:0', adapter: 'RTX 4080', arch: 'folo2-n', family: 'folo2', headMode: 'o2m', hasIouHead: true, precision: 'f16' });
    const predSig = signal<Prediction>(pWebgpu);
    const { container: host } = mountView(() => (
      <div>
        <DetectionView src="data:image/gif;base64,R0lGODlhAQABAAAAACw=" width={640} height={360} alt="tracked frame" boxes={[trackedBox]} trails={[{ track_id: 7, class: 0, points: [{ x: 10, y: 20 }, { x: 30, y: 40 }] }]} classes={['circle']} />
        <ResultsPanel result={{ boxes: [trackedBox], ms: 0.1 }} rows={[{ b: trackedBox, i: 0 }]} predicting={false} notice={null} json={json} pred={predSig.get()} hidden={new Set()} tabRow={0} activeIdx={null} selectedIdx={null} onrowkey={() => {}} />
        <PlaygroundTiming compare={false} narrow={false} modelA={null} modelB={null} predA={predSig.get()} predB={null} predictingA={false} predictingB={false} resultMsA={0.1} adapter="RTX 4080" engineInfo={info} />
      </div>
    ));

    expect(host.querySelector('.track-id')?.textContent).toBe('#7');
    expect(host.querySelector('tbody tr')?.getAttribute('aria-label')).toContain('track #7');
    expect(host.querySelector('svg.trails polyline')?.getAttribute('points')).toBe('10.0,20.0 30.0,40.0');
    expect(host.querySelector('[data-browser-engine-info]')?.textContent).toContain('folo2-n · FOLO v2 · o2m · IoU head · f16');

    predSig.set(predFrame(20));
    flushSync();
    expect(host.querySelector('[data-browser-engine-info]')).toBeNull();
  });
});

describe('TrackHistoryRecorder, trajectory CSV/JSON export, and MediaBar track summary strip', () => {
  it('records bounded observations, computes per-class unique IDs, drops oldest on cap, and formats formula-safe CSV/JSON', () => {
    const rec = new TrackHistoryRecorder(3, 100);
    const s1 = rec.record(1, 33, [
      { track_id: 1, class: 0, name: '=person', score: 0.91234, x1: 10.126, y1: 20, x2: 50, y2: 80 },
      { track_id: 2, class: 1, name: 'car', score: 0.85, x1: 100, y1: 40, x2: 200, y2: 120 },
    ], ['=person', 'car']);
    expect(s1).toMatchObject({ active_tracks: 2, unique_tracks: 2, frames_recorded: 1, observations_recorded: 2, truncated: false });
    expect(s1.by_class).toEqual([
      { class_id: 0, class_name: '=person', unique_tracks: 1, observations: 1 },
      { class_id: 1, class_name: 'car', unique_tracks: 1, observations: 1 },
    ]);

    const s2 = rec.record(2, 67, [
      { track_id: 1, class: 0, name: '=person', score: 0.93, x1: 14, y1: 22, x2: 54, y2: 82 },
      { track_id: 3, class: 0, name: '=person', score: 0.77, x1: 60, y1: 30, x2: 90, y2: 70 },
    ], ['=person', 'car']);
    expect(s2).toMatchObject({ active_tracks: 2, unique_tracks: 3, observations_recorded: 3, observations_dropped: 1, truncated: true });
    expect(s2.by_class[0]).toEqual({ class_id: 0, class_name: '=person', unique_tracks: 2, observations: 3 });

    const obs = rec.observations();
    expect(obs.map((o) => [o.frame, o.track_id])).toEqual([[1, 2], [2, 1], [2, 3]]);
    const csv = toCsv(TRACK_CSV_HEADERS, buildTrackExportCsvRows(obs));
    expect(csv).toContain('frame,timestamp_ms,track_id,class_id,class_name,confidence,x1,y1,x2,y2\r\n');
    expect(csv).toContain("2,67,1,0,'=person,0.93,14,22,54,82\r\n");

    const json = buildTrackExportJson({ sourceName: 'traffic.mp4', mode: 'video', modelId: 'm_1', modelName: 'folo-s', summary: s2, observations: obs });
    expect(json).toMatchObject({ source: 'traffic.mp4', summary: { unique_tracks: 3 } });
    expect(json.observations).toHaveLength(3);

    rec.clear();
    expect([rec.observations(), rec.summary().unique_tracks]).toEqual([[], 0]);
  });

  it('shows live track stats in MediaBar, exports tracks CSV/JSON, clears on Clear tracks, and guards stale frame boxes', async () => {
    const wasm = makeFakeWasm({ withTracker: true });
    const frameKey = signal<string | null>('video:1:1');
    const frameMeta = signal<{ frame: number; timestampMs: number } | null>({ frame: 1, timestampMs: 33 });
    const { ctrl, host, pred, view } = mountTracker(wasm.makeEngine(), { frameKey, frameMeta, classes: signal(['circle', 'square']), withMediaBar: true });

    expect(host.querySelector('[data-track-summary]')).toBeNull();
    ctrl.setEnabled(true);
    flushSync();
    expect(host.querySelector('[data-track-summary]')).not.toBeNull();
    const csvBtn = host.querySelector<HTMLButtonElement>('[data-export-tracks="csv"]')!;
    const jsonBtn = host.querySelector<HTMLButtonElement>('[data-export-tracks="json"]')!;
    expect([csvBtn.disabled, jsonBtn.disabled]).toEqual([true, true]);

    pred.set(predFrame(10));
    flushSync();
    await vi.waitFor(() => expect(ctrl.summary.get().observations_recorded).toBe(1));

    frameKey.set('video:1:2');
    frameMeta.set({ frame: 2, timestampMs: 67 });
    pred.set({ ...predFrame(20), boxes: [makeBox(0, 'circle', 0.9, 20, 20, 60, 60), makeBox(1, 'square', 0.88, 90, 30, 140, 80)] });
    flushSync();
    expect(ctrl.summary.get()).toMatchObject({ active_tracks: 2, unique_tracks: 2, observations_recorded: 3 });
    expect(host.querySelector('[data-track-unique]')?.textContent).toContain('2 active · 2 unique IDs');
    expect(host.querySelector('[data-track-classes]')?.textContent).toContain('circle 1');
    expect(host.querySelector('[data-track-classes]')?.textContent).toContain('square 1');

    const dl = mockDownloads('blob:track-');
    expect([csvBtn.disabled, jsonBtn.disabled]).toEqual([false, false]);
    csvBtn.click();
    jsonBtn.click();
    expect(dl.clickSpy).toHaveBeenCalledTimes(2);
    const csvText = await dl.blobs[0]!.text();
    expect(csvText).toContain('frame,timestamp_ms,track_id,class_id,class_name,confidence,x1,y1,x2,y2\r\n');
    expect(csvText).toContain('2,67,2,1,square,0.88,90,30,140,80\r\n');
    const jsonParsed = JSON.parse(await dl.blobs[1]!.text());
    expect(jsonParsed).toMatchObject({ source: 'clip.mp4', model_name: 'shapes-s' });
    expect(jsonParsed.observations).toHaveLength(3);
    expect(pendingBlobRevokeCount()).toBe(2);
    revokePendingBlobUrls();

    click(host.querySelector<HTMLButtonElement>('[data-clear-tracks]')!);
    expect(wasm.spy.resets).toBe(1);
    expect(ctrl.summary.get()).toMatchObject({ observations_recorded: 0, unique_tracks: 0 });
    expect([csvBtn.disabled, jsonBtn.disabled]).toEqual([true, true]);
    view.unmount();

    // Stale frame N-1 boxes never attach to frame N while inference is in flight; CSV toast reflects capped unique count.
    const wasm2 = makeFakeWasm({ withTracker: true });
    const fk2 = signal<string | null>('video:1:2');
    const fm2 = signal<{ frame: number; timestampMs: number } | null>({ frame: 2, timestampMs: 67 });
    const matches = signal(false);
    const p2 = signal<Prediction | null>(predFrame(10));
    const { ctrl: c2 } = mountTracker(wasm2.makeEngine(), { frameKey: fk2, frameMeta: fm2, predMatchesFrame: matches, classes: signal(['circle', 'square']), pred: p2, maxObservations: 1 });

    c2.setEnabled(true);
    flushSync();
    await vi.waitFor(() => expect(wasm2.spy.created).toHaveLength(1));
    flushSync();
    expect([wasm2.spy.updates.length, c2.getObservations()]).toEqual([0, []]);

    p2.set(predFrame(99));
    matches.set(true);
    flushSync();
    expect(c2.getObservations()).toEqual([expect.objectContaining({ frame: 2, timestamp_ms: 67, x1: 99, track_id: 1 })]);

    fk2.set('video:1:3');
    fm2.set({ frame: 3, timestampMs: 100 });
    p2.set({ ...predFrame(120), boxes: [makeBox(1, 'square', 0.9, 120, 20, 160, 60)] });
    flushSync();
    expect([c2.summary.get().unique_tracks, c2.getObservations().length]).toEqual([2, 1]);
    expect(c2.exportTracksCsv()).toBe(true);
    expect(toast.items.at(-1)?.detail).toBe('1 unique track · 1 row.');

    // Fallback frame counter advances on every processed frame so missing frameMeta continues 1, 2, 3 (not 1, 2, 1).
    const wasm3 = makeFakeWasm({ withTracker: true });
    const fk3 = signal<string | null>('video:1:1');
    const fm3 = signal<{ frame: number; timestampMs: number } | null>({ frame: 1, timestampMs: 33 });
    const p3 = signal<Prediction | null>(null);
    const { ctrl: c3 } = mountTracker(wasm3.makeEngine(), { frameKey: fk3, frameMeta: fm3, pred: p3 });
    c3.setEnabled(true);
    p3.set(predFrame(10));
    flushSync();
    await vi.waitFor(() => expect(c3.getObservations()).toHaveLength(1));
    fk3.set('video:1:2');
    fm3.set({ frame: 2, timestampMs: 67 });
    p3.set(predFrame(20));
    flushSync();
    fk3.set('video:1:3');
    fm3.set(null);
    p3.set(predFrame(30));
    flushSync();
    expect(c3.getObservations().map((o) => o.frame)).toEqual([1, 2, 3]);
  });
});
