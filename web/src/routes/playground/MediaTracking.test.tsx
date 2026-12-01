// @vitest-environment happy-dom
// Playground local video frame scrubber, live webcam streaming, and ByteTrack (FoloTracker) lifecycle,
// trail rendering, MediaBar integration, trajectory CSV/JSON export, and folo2 engine badge tests.
import { flush as flushSync, signal, type Signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import type { Prediction } from '$lib/api/types';
import DetectionView from '$lib/detect/DetectionView';
import { BrowserEngine, detectorInfoBadge } from '$lib/inference/browser';
import { pendingBlobRevokeCount, revokePendingBlobUrls, toCsv } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import Playground from '../Playground';
import { drawAnnotations } from './export';
import MediaBar from './MediaBar';
import { predictionJson } from './playgroundState';
import ResultsPanel from './ResultsPanel';
import {
  btn,
  cleanupPlayground,
  click,
  findBtn,
  makeBox,
  makeDeferred,
  makeDetectorInfo,
  makeFakeMediaSession,
  makeFakeWasm,
  makePred,
  makeTrackingInput,
  mockCanvas2d,
  mockDownloads,
  mockVideoMedia,
  mockWebcam,
  mountPlaygroundView,
  mountView,
  q,
  qa,
  selectFiles,
  setupVideoElement,
  sleep,
  until,
} from './testHelpers';
import { PlaygroundTiming } from './TimingBar';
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

const pg = () => <Playground />;
const mountPg = (opts: Parameters<typeof mountPlaygroundView>[1] = {}) =>
  mountPlaygroundView(pg, { path: '#/playground?model=m_hard_s', syncHistory: true, ...opts });
const predFrame = (x: number, score = 0.9, modelId = 'm1'): Prediction =>
  makePred([makeBox(0, 'circle', score, x, 20, x + 40, 60)], { model_id: modelId, image: { width: 640, height: 360 }, device: 'cpu', backend: 'cpu' });

// Minimal EBML/WebM container with 10 fps video SimpleBlocks (0, 100, 200 ms) and no DefaultDuration.
const WEBM_10FPS = new Uint8Array([
  0x1a, 0x45, 0xdf, 0xa3, 0x84, 0x42, 0x86, 0x81, 0x01, 0x18, 0x53, 0x80, 0x67, 0xff,
  0x15, 0x49, 0xa9, 0x66, 0x87, 0x2a, 0xd7, 0xb1, 0x83, 0x0f, 0x42, 0x40,
  0x16, 0x54, 0xae, 0x6b, 0x88, 0xae, 0x86, 0xd7, 0x81, 0x01, 0x83, 0x81, 0x01,
  0x1f, 0x43, 0xb6, 0x75, 0x99, 0xe7, 0x81, 0x00,
  0xa3, 0x85, 0x81, 0x00, 0x00, 0x80, 0x00, 0xa3, 0x85, 0x81, 0x00, 0x64, 0x80, 0x00, 0xa3, 0x85, 0x81, 0x00, 0xc8, 0x80, 0x00,
]);

async function loadLocalVideo(target: HTMLElement, file: File, videoOpts: { width?: number; height?: number; duration?: number } = {}) {
  await until(() => target.querySelector('input[accept*="video/mp4"]'), 'video file input');
  const videoInput = qa<HTMLInputElement>(target, 'input[type="file"]').find((i) => i.accept.startsWith('video/mp4'))!;
  selectFiles(videoInput, [file]);
  const bar = await until(() => target.querySelector<HTMLElement>('[data-media-bar="video"]'), 'video bar');
  const decoder = q<HTMLVideoElement>(target, 'video.media-decoder');
  const vid = setupVideoElement(decoder, { duration: 5, ...videoOpts });
  vid.fire('loadedmetadata');
  vid.fire('loadeddata');
  return { bar, decoder, videoInput, vid };
}

function mountTracker(engine: BrowserEngine, opts: {
  mediaMode?: Signal<MediaMode>; mediaKey?: Signal<string | null>; frameKey?: Signal<string | null>;
  frameMeta?: Signal<{ frame: number; timestampMs: number } | null>; predMatchesFrame?: Signal<boolean>;
  modelId?: Signal<string | null>; classes?: Signal<string[]>; pred?: Signal<Prediction | null>;
  iou?: Signal<number>; maxDet?: Signal<number>; maxObservations?: number; withMediaBar?: boolean; mediaBarOverrides?: Record<string, unknown>;
} = {}) {
  const mediaMode = opts.mediaMode ?? signal<MediaMode>('video'), mediaKey = opts.mediaKey ?? signal<string | null>('video:1');
  const modelId = opts.modelId ?? signal<string | null>('m1'), classes = opts.classes ?? signal<string[]>(['circle']);
  const pred = opts.pred ?? signal<Prediction | null>(null), iou = opts.iou ?? signal(0.45), maxDet = opts.maxDet ?? signal(300);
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

describe('Playground: Local Video Frame Scrubber & Live Webcam', () => {
  it('handles webcam permission denial, live pause/stop/unmount cleanup, play() errors, concurrent restarts, and auto-pause on failure', async () => {
    mockWebcam({ getUserMedia: async () => { throw Object.assign(new Error('Permission denied'), { name: 'NotAllowedError' }); } });
    const s0 = mountPg();
    click(await until(() => findBtn(s0.target, 'Live camera'), 'Live camera button'));
    const alert0 = await until(() => s0.target.querySelector('[data-live-media="webcam"] [role="alert"]'), 'camera error');
    expect(alert0.textContent).toContain('Camera permission was denied');
    click(btn(alert0, 'Back to Playground'));
    await until(() => s0.target.querySelector('button.sample'), 'DropZone restored');
    cleanupPlayground();

    const cam = mockWebcam();
    const s1 = mountPg();
    click(await until(() => findBtn(s1.target, 'Live camera'), 'Live camera button'));
    const hud = await until(() => s1.target.querySelector('[data-live-media="webcam"] .live-hud'), 'live webcam HUD');
    expect(hud.textContent).toContain('LIVE');
    expect(cam.playSpy).toHaveBeenCalled();
    click(btn(s1.target, /^Pause$/, '[data-media-bar="webcam"] button'));
    expect(hud.textContent).toContain('PAUSED');
    expect(cam.pauseSpy).toHaveBeenCalled();
    click(btn(s1.target, 'Stop camera', '[data-media-bar="webcam"] button'));
    expect([cam.stopTrack.mock.calls.length, cam.getAssignedSrc(), s1.target.querySelector('[data-media-bar="webcam"]')]).toEqual([1, null, null]);
    cleanupPlayground();

    const stopPending = vi.fn(), pending = makeDeferred<MediaStream>();
    mockWebcam({ getUserMedia: () => pending.promise });
    const s2 = mountPg();
    click(await until(() => findBtn(s2.target, 'Live camera'), 'Live camera button'));
    await until(() => s2.target.querySelector('[data-media-bar="webcam"]'), 'webcam bar');
    s2.view.unmount();
    pending.resolve({ getTracks: () => [{ stop: stopPending }] } as unknown as MediaStream);
    await sleep(10);
    expect(stopPending).toHaveBeenCalledTimes(1);
    cleanupPlayground();

    const stopFirst = vi.fn(), stopSecond = vi.fn(), play1 = makeDeferred<void>();
    const mkStream = (stop: () => void) => ({ getTracks: () => [{ stop, addEventListener: vi.fn(), removeEventListener: vi.fn() }] }) as unknown as MediaStream;
    let streamIdx = 0, playCall = 0;
    mockWebcam({
      getUserMedia: async () => (++streamIdx === 1 ? mkStream(stopFirst) : mkStream(stopSecond)),
      play: () => (++playCall === 1 ? play1.promise : Promise.reject(new Error('Autoplay blocked'))),
    });
    const s3 = mountPg();
    click(await until(() => findBtn(s3.target, 'Live camera'), 'Live camera button'));
    await until(() => playCall === 1, 'first play pending');
    click(qa<HTMLButtonElement>(s3.target, '[role="radio"]').find((b) => b.textContent?.includes('Camera') || b.getAttribute('aria-label') === 'Camera')!);
    expect((await until(() => s3.target.querySelector('[data-live-media="webcam"] [role="alert"]'), 'play error')).textContent).toContain('Autoplay blocked');
    expect(stopSecond).toHaveBeenCalledTimes(1);
    play1.reject(new Error('Stale play failure'));
    await sleep(10);
    expect([stopFirst.mock.calls.length > 0, stopSecond.mock.calls.length]).toEqual([true, 1]);
    cleanupPlayground();

    mockWebcam({ withCanvas: true });
    const api = new MockApi('normal', 0), origModels = api.models.bind(api);
    const modelsGate = makeDeferred<Awaited<ReturnType<typeof api.models>>>();
    api.models = () => modelsGate.promise;
    const predictSpy = vi.spyOn(api, 'predict').mockRejectedValue(new Error('server offline'));
    const s4 = mountPg({ api });
    click(await until(() => findBtn(s4.target, 'Live camera'), 'Live camera button'));
    setupVideoElement(q<HTMLVideoElement>(s4.target, 'video.media-decoder'), { width: 320, height: 240 });
    await until(() => s4.target.querySelector('[data-live-media="webcam"] .live-hud'), 'LIVE HUD while models load');
    expect(predictSpy).toHaveBeenCalledTimes(0);
    modelsGate.resolve(await origModels());
    await until(() => predictSpy.mock.calls.length === 1, 'first webcam prediction');
    const pausedHud = await until(() => {
      const el = s4.target.querySelector('[data-live-media="webcam"] .live-hud');
      return el?.textContent?.includes('PAUSED') ? el : null;
    }, 'webcam auto-paused');
    expect(pausedHud.textContent).toContain('PAUSED');
    await sleep(120);
    expect(predictSpy).toHaveBeenCalledTimes(1);
  });

  it('loads local video, gates exports while predicting, handles Auto-off previews/Space/Clear, and probes 10 fps WebM + focus restoration', async () => {
    const media = mockVideoMedia();
    const firstPred = makeDeferred<Awaited<ReturnType<MockApi['predict']>>>();
    const secondPred = makeDeferred<Awaited<ReturnType<MockApi['predict']>>>();
    let call = 0;
    const predOf = (modelId: string) => makePred([makeBox(0, 'circle', 0.91, 20, 20, 120, 120)], { model_id: modelId, image: { width: 640, height: 360 } });
    const s1 = mountPg({ predict: (_input, opts) => (++call === 1 ? firstPred.promise : call === 2 ? secondPred.promise : Promise.resolve(predOf(opts.model_id))) });
    const { bar, decoder, vid } = await loadLocalVideo(s1.target, new File(['video-bytes'], 'warehouse.mp4', { type: 'video/mp4' }), { width: 640, height: 360, duration: 10 });
    await until(() => s1.predictSpy.mock.calls.length === 1, 'initial video frame prediction');
    expect(bar.textContent).toContain('0:00.0 / 0:10.0');
    expect(s1.target.querySelector('button[aria-label="Export annotated PNG"]')).toBeNull();
    firstPred.resolve(predOf('m_hard_s'));
    await until(() => s1.target.querySelector('button[aria-label="Export annotated PNG"]'), 'Export PNG enabled');
    expect(s1.target.querySelector('button[aria-label="Export detections JSON"]')).not.toBeNull();

    const stepFwd = q<HTMLButtonElement>(bar, 'button[aria-label="Step forward 1 frame"]');
    click(stepFwd);
    vid.fire('seeked');
    await until(() => s1.predictSpy.mock.calls.length === 2, 'stepped video frame prediction');
    expect(decoder.currentTime).toBeGreaterThan(0);
    expect(s1.target.querySelector('button[aria-label="Export annotated PNG"]')).toBeNull();
    secondPred.resolve(predOf('m_hard_s'));
    await until(() => s1.target.querySelector('button[aria-label="Export annotated PNG"]'), 'Export PNG enabled after stepped frame');
    expect(s1.target.querySelector('button[aria-label="Export detections JSON"]')).not.toBeNull();

    const autoSwitch = q<HTMLInputElement>(bar, 'input[role="switch"]');
    const spaceEv = new KeyboardEvent('keydown', { key: ' ', bubbles: true, cancelable: true });
    autoSwitch.dispatchEvent(spaceEv);
    expect(spaceEv.defaultPrevented).toBe(false);
    click(autoSwitch);
    expect(autoSwitch.checked).toBe(false);
    click(stepFwd);
    vid.fire('seeked');
    flushSync();
    expect((await until(() => s1.target.querySelector('[data-live-media="video"] .live-hud'), 'video PREVIEW HUD')).textContent).toContain('PREVIEW');
    expect(s1.predictSpy).toHaveBeenCalledTimes(2);
    click(q<HTMLButtonElement>(s1.target, 'button[aria-label="Clear image"]'));
    expect(s1.target.querySelector('[data-media-bar="video"]')).toBeNull();
    expect(media.revokeSpy).toHaveBeenCalled();
    cleanupPlayground();

    mockVideoMedia();
    const emptyPred = makePred([], { model_id: 'm_hard_s', image: { width: 320, height: 180 }, device: 'cpu' });
    const s2 = mountPg({ predict: async () => emptyPred });
    const v2 = await loadLocalVideo(s2.target, new File([WEBM_10FPS], 'ten-fps.webm', { type: 'video/webm' }), { width: 320, height: 180, duration: 1.1 });
    await until(() => v2.bar.textContent?.includes('f 1 / 11'), '10 fps frame count f 1 / 11');
    click(q<HTMLInputElement>(v2.bar, 'input[role="switch"]'));
    const fwd = q<HTMLButtonElement>(v2.bar, 'button[aria-label="Step forward 1 frame"]');
    const back = q<HTMLButtonElement>(v2.bar, 'button[aria-label="Step back 1 frame"]');
    click(fwd);
    expect(v2.decoder.currentTime).toBeCloseTo(0.102, 3);
    v2.vid.fire('seeked'); flushSync();
    expect(v2.bar.textContent).toContain('f 2 / 11');
    click(back);
    expect(v2.decoder.currentTime).toBe(0);
    v2.vid.fire('seeked'); flushSync();
    expect(v2.bar.textContent).toContain('f 1 / 11');

    back.focus(); click(back);
    expect(back.disabled).toBe(false);
    document.body.focus();
    expect(document.activeElement).toBe(document.body);

    fwd.focus(); click(fwd);
    expect(fwd.disabled).toBe(true);
    document.body.focus();
    v2.vid.fire('seeked');
    await until(() => document.activeElement === fwd, 'focus restored to +1f');

    const detectGate = makeDeferred<Awaited<ReturnType<typeof s2.api.predict>>>();
    let detectStarted = false;
    vi.spyOn(s2.api, 'predict').mockImplementation(() => ((detectStarted = true), detectGate.promise));
    const detectBtn = q<HTMLButtonElement>(v2.bar, 'button[data-video-action="detect"]');
    detectBtn.focus(); detectBtn.click();
    await until(() => detectBtn.disabled && detectStarted, 'detect disabled while predicting');
    document.body.focus();
    detectGate.resolve(emptyPred);
    await until(() => document.activeElement === detectBtn, 'focus restored to Detect frame');

    fwd.focus(); click(fwd);
    document.body.focus();
    document.body.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));
    v2.vid.fire('seeked'); flushSync(); await Promise.resolve();
    expect(document.activeElement).toBe(document.body);

    back.focus(); click(back);
    expect(back.disabled).toBe(true);
    document.body.focus();
    selectFiles(v2.videoInput, [new File([WEBM_10FPS], 'ten-fps-2.webm', { type: 'video/webm' })]);
    v2.vid.fire('loadedmetadata'); v2.vid.fire('loadeddata'); flushSync(); await Promise.resolve();
    expect(document.activeElement).toBe(document.body);
  });

  it('hides stale Compare classDiff summary and Compare JSON copy after an Auto-off manual video seek', async () => {
    mockVideoMedia();
    const { target, predictSpy } = mountPg({
      path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n',
      predict: async (_input, opts) => {
        const id = opts?.model_id ?? 'm_hard_s';
        return makePred([makeBox(0, id === 'm_hard_s' ? 'circle' : 'square', 0.9, 10, 10, 60, 60)], { model_id: id, image: { width: 320, height: 180 } });
      },
    });
    const { bar, vid } = await loadLocalVideo(target, new File(['video-bytes'], 'compare-seek.mp4', { type: 'video/mp4' }), { width: 320, height: 180, duration: 5 });
    await until(() => predictSpy.mock.calls.length >= 2 && target.querySelector('[data-class-diff]'), 'initial compare');
    expect([!!target.querySelector('#pg-compare-summary'), !!target.querySelector('.copy-json')]).toEqual([true, true]);

    const autoSwitch = q<HTMLInputElement>(bar, 'input[role="switch"]');
    click(autoSwitch);
    expect(autoSwitch.checked).toBe(false);
    const callsBefore = predictSpy.mock.calls.length;
    const detectBtn = q<HTMLButtonElement>(bar, 'button[data-video-action="detect"]');
    click(q<HTMLButtonElement>(bar, 'button[aria-label="Step forward 1 frame"]'));
    expect([detectBtn.disabled, target.querySelector('#pg-panel .placeholder')?.textContent]).toEqual([true, 'Preview frame not yet detected.']);
    expect(target.querySelector('.vb-facts, .vfoot')?.textContent).toContain('Preview frame — not yet detected');

    vid.fire('seeked'); flushSync();
    expect([predictSpy.mock.calls.length, detectBtn.disabled]).toEqual([callsBefore, false]);
    expect([target.querySelector('[data-class-diff]'), target.querySelector('.copy-json'), target.querySelector('.tbar')]).toEqual([null, null, null]);
    expect(qa(target, '#pg-panel tbody tr')).toHaveLength(0);
    expect(target.querySelector('#pg-panel .placeholder')?.textContent).toContain('click Detect frame');
    const facts = target.querySelector('.vb-facts, .vfoot')?.textContent ?? '';
    expect(facts).toContain('Preview frame — not yet detected');
    expect(facts).not.toContain('shown');

    const classesTab = findBtn(target, 'Classes', '[role="tab"]');
    if (classesTab) {
      expect(classesTab.textContent?.trim()).toBe('Classes');
      click(classesTab);
      expect(target.querySelector('ul.counts')).toBeNull();
      expect(target.querySelector('#pg-panel .placeholder')?.textContent).toContain('click Detect frame');
    }
    click(btn(target, /^JSON$/, '[role="tab"]'));
    expect(qa(target, '#pg-panel tbody tr')).toHaveLength(0);
    expect(target.querySelector('#pg-panel .placeholder')?.textContent).toContain('click Detect frame');

    vid.fire('error'); flushSync();
    expect(target.querySelector('#pg-panel .placeholder')?.textContent ?? '').not.toContain('Detect frame');
    const errFacts = target.querySelector('.vb-facts, .vfoot')?.textContent ?? '';
    expect(errFacts).toContain('Video unavailable');
    expect(errFacts).not.toContain('Waiting for a model');
  });
});

describe('ByteTrack (FoloTracker) lifecycle, trails, MediaBar UI, and trajectory export', () => {
  it('bridges FoloTracker, formats folo2 badges, updates bounded trails & canvas annotations, and manages lifecycle/fallbacks', async () => {
    const withT = makeFakeWasm({ withTracker: true });
    const e1 = withT.makeEngine(), opts = trackerOptionsForConf(0.25);
    expect(opts.classes).toBeUndefined();
    const tr = await e1.createTracker(opts);
    expect([tr !== null, e1.capabilities.tracker]).toEqual([true, true]);
    tr!.free();
    expect(withT.spy.frees).toBe(1);

    const e2 = makeFakeWasm({ withTracker: false }).makeEngine();
    expect([await e2.createTracker(), e2.capabilities.tracker]).toEqual([null, false]);
    expect(detectorInfoBadge(makeDetectorInfo({
      backend: 'webgpu', device: 'gpu:0', adapter: 'RTX 4080', arch: 'folo2-s', family: 'folo2', headMode: 'o2o', hasO2o: true, hasIouHead: true, precision: 'f16',
    }))).toBe('folo2-s · FOLO v2 · o2o · IoU head · f16');

    const hist = new TrackTrailHistory(3, 1);
    expect(hist.update([{ track_id: 1, class: 0, x1: 0, y1: 0, x2: 20, y2: 20 }])).toEqual([]);
    expect(hist.update([{ track_id: 1, class: 0, x1: 10, y1: 0, x2: 30, y2: 20 }])[0]!.points).toEqual([{ x: 10, y: 10 }, { x: 20, y: 10 }]);
    hist.update([{ track_id: 1, class: 0, x1: 20, y1: 0, x2: 40, y2: 20 }]);
    const t4 = hist.update([{ track_id: 1, class: 0, x1: 30, y1: 0, x2: 50, y2: 20 }]);
    expect([t4[0]!.points.length, hist.update([]).length, hist.update([]).length]).toEqual([3, 1, 0]);
    expect(formatBoxChipText({ class: 0, score: 0.91, track_id: 4 }, ['circle'], true)).toBe('#4 circle 0.91');

    const { ctx, texts, lines } = mockCanvas2d({ stubPrototype: false });
    drawAnnotations(ctx, { boxes: [{ class: 0, score: 0.91, x1: 30, y1: 0, x2: 50, y2: 20, track_id: 4 }], trails: t4, classes: ['circle'], labels: true, scores: true }, { ox: 0, oy: 0, width: 320, height: 180 });
    expect(lines.length).toBeGreaterThanOrEqual(2);
    expect(texts).toContain('#4 circle 0.91');

    const wasm = makeFakeWasm({ withTracker: true });
    const { ctrl, view, mediaKey, modelId, pred } = mountTracker(wasm.makeEngine());
    ctrl.setEnabled(true);
    const f1 = predFrame(10); pred.set(f1); flushSync();
    await vi.waitFor(() => expect(ctrl.boxesFor(f1)?.[0]?.track_id).toBe(1));
    expect([wasm.spy.created.length, ctrl.activeCount.get()]).toEqual([1, 1]);
    const f2 = predFrame(24); pred.set(f2); flushSync();
    expect([ctrl.boxesFor(f2)?.[0]?.track_id, ctrl.trails.get().length, wasm.spy.updates.length]).toEqual([1, 1, 2]);
    for (const [i, trigger] of [() => ctrl.reset(), () => modelId.set('m2'), () => mediaKey.set('video:2'), () => ctrl.setEnabled(false)].entries()) {
      trigger(); flushSync();
      expect(wasm.spy.resets).toBe(i + 1);
      if (i === 0) expect([ctrl.trails.get(), ctrl.activeCount.get()]).toEqual([[], 0]);
    }
    view.unmount();
    expect(wasm.spy.frees).toBe(1);

    const { ctrl: cNo, host: hNo } = mountTracker(e2, {
      mediaMode: signal<MediaMode>('webcam'), mediaKey: signal<string | null>('webcam:1'),
      withMediaBar: true, mediaBarOverrides: { camActive: signal(true), videoUrl: signal(null), videoReady: signal(false), fps: signal(24), latencyMs: signal(12) },
    });
    const toggle = q<HTMLInputElement>(hNo, '[data-track-toggle] input[role="switch"]');
    expect(toggle.disabled).toBe(true);
    expect(cNo.disabledReason.get()).toContain('FoloTracker');
    expect(hNo.querySelector(`#${toggle.getAttribute('aria-describedby')!}`)?.textContent).toContain('FoloTracker');

    const failEngine = new BrowserEngine(async () => { throw new ApiError(0, 'wasm_not_built', 'not built'); });
    const { ctrl: cFail } = mountTracker(failEngine, { mediaMode: signal<MediaMode>('webcam'), mediaKey: signal<string | null>('webcam:1') });
    cFail.setEnabled(true); flushSync();
    await vi.waitFor(() => expect(cFail.disabledReason.get()).toContain('folo-wasm'));
    expect([cFail.enabled.get(), cFail.supported.get()]).toEqual([false, false]);
    failEngine.dispose();
  });

  it('guards duplicate frames, keeps toggle focus, renders #track_id/trails/folo2 badges, and exports bounded CSV/JSON trajectories', async () => {
    const wasm = makeFakeWasm({ withTracker: true });
    const frameKey = signal<string | null>('video:1:1');
    const frameMeta = signal<{ frame: number; timestampMs: number } | null>({ frame: 1, timestampMs: 33 });
    const { ctrl, host, modelId, classes, pred, iou, maxDet, view } = mountTracker(wasm.makeEngine(), {
      frameKey, frameMeta, classes: signal(['circle', 'square']), withMediaBar: true,
    });

    expect(host.querySelector('[data-track-summary]')).toBeNull();
    const toggle = q<HTMLInputElement>(host, '[data-track-toggle] input[role="switch"]');
    toggle.focus();
    ctrl.setEnabled(true); flushSync();
    expect(host.querySelector('[data-track-summary]')).not.toBeNull();
    const csvBtn = q<HTMLButtonElement>(host, '[data-export-tracks="csv"]');
    const jsonBtn = q<HTMLButtonElement>(host, '[data-export-tracks="json"]');
    expect([csvBtn.disabled, jsonBtn.disabled]).toEqual([true, true]);

    const f1 = predFrame(10); pred.set(f1); flushSync();
    await vi.waitFor(() => expect(ctrl.boxesFor(f1)?.[0]?.track_id).toBe(1));
    expect(document.activeElement).toBe(toggle);
    expect(host.querySelector('[data-track-toggle] input[role="switch"]')).toBe(toggle);

    const f1Dup = predFrame(10); pred.set(f1Dup); iou.set(0.7); maxDet.set(10); flushSync();
    expect([wasm.spy.updates.length, ctrl.boxesFor(f1Dup)?.[0]?.track_id]).toEqual([1, 1]);

    pred.set(null); flushSync();
    const f1Retry = { ...predFrame(12), backend: 'webgpu' as const }; pred.set(f1Retry); flushSync();
    expect([wasm.spy.updates.length, ctrl.boxesFor(f1Retry)?.[0]?.track_id]).toEqual([2, 1]);

    frameKey.set('video:1:2'); frameMeta.set({ frame: 2, timestampMs: 67 });
    pred.set({ ...predFrame(20), boxes: [makeBox(0, 'circle', 0.9, 20, 20, 60, 60), makeBox(1, 'square', 0.88, 90, 30, 140, 80)] });
    flushSync();
    expect(ctrl.summary.get()).toMatchObject({ active_tracks: 2, unique_tracks: 2, observations_recorded: 4 });
    expect(host.querySelector('[data-track-unique]')?.textContent).toContain('2 active · 2 unique IDs');
    expect(host.querySelector('[data-track-classes]')?.textContent).toContain('circle 1');
    expect(host.querySelector('[data-track-classes]')?.textContent).toContain('square 1');

    const dl = mockDownloads('blob:track-');
    expect([csvBtn.disabled, jsonBtn.disabled]).toEqual([false, false]);
    csvBtn.click(); jsonBtn.click();
    expect(dl.clickSpy).toHaveBeenCalledTimes(2);
    const csvText = await dl.blobs[0]!.text();
    expect(csvText).toContain('frame,timestamp_ms,track_id,class_id,class_name,confidence,x1,y1,x2,y2\r\n');
    expect(csvText).toContain('2,67,2,1,square,0.88,90,30,140,80\r\n');
    const jsonParsed = JSON.parse(await dl.blobs[1]!.text());
    expect([jsonParsed.source, jsonParsed.model_name, jsonParsed.observations.length]).toEqual(['clip.mp4', 'shapes-s', 4]);
    expect(pendingBlobRevokeCount()).toBe(2);
    revokePendingBlobUrls();

    click(q<HTMLButtonElement>(host, '[data-clear-tracks]'));
    expect(wasm.spy.resets).toBe(1);
    expect([ctrl.summary.get().observations_recorded, csvBtn.disabled, jsonBtn.disabled]).toEqual([0, true, true]);

    modelId.set('m2'); classes.set(['bolt']); frameKey.set('video:1:3');
    const f3 = makePred([makeBox(0, 'bolt', 0.9, 20, 20, 60, 60)], { model_id: 'm2', image: { width: 640, height: 360 }, device: 'cpu', backend: 'cpu' });
    pred.set(f3); flushSync();
    expect(ctrl.boxesFor(f3)?.[0]?.name).toBe('bolt');
    view.unmount();

    const pWebgpu: Prediction = { ...predFrame(20), backend: 'webgpu', device: 'gpu:0' };
    const trackedBox = { ...pWebgpu.boxes[0]!, track_id: 7 };
    const json = predictionJson(pWebgpu, true, [trackedBox], { conf: 0.25, iou: 0.45, maxDet: 300, o2o: false });
    expect(json?.boxes[0]).toMatchObject({ track_id: 7, class: 0, name: 'circle' });
    vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(640);
    vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(360);
    const info = makeDetectorInfo({ backend: 'webgpu', device: 'gpu:0', adapter: 'RTX 4080', arch: 'folo2-n', family: 'folo2', headMode: 'o2m', hasIouHead: true, precision: 'f16' });
    const predSig = signal<Prediction>(pWebgpu);
    const { container: uiHost } = mountView(() => (
      <div>
        <DetectionView src="data:image/gif;base64,R0lGODlhAQABAAAAACw=" width={640} height={360} alt="tracked frame" boxes={[trackedBox]} trails={[{ track_id: 7, class: 0, points: [{ x: 10, y: 20 }, { x: 30, y: 40 }] }]} classes={['circle']} />
        <ResultsPanel result={{ boxes: [trackedBox], ms: 0.1 }} rows={[{ b: trackedBox, i: 0 }]} predicting={false} notice={null} json={json} pred={predSig.get()} hidden={new Set()} tabRow={0} activeIdx={null} selectedIdx={null} onrowkey={() => {}} />
        <PlaygroundTiming compare={false} narrow={false} modelA={null} modelB={null} predA={predSig.get()} predB={null} predictingA={false} predictingB={false} resultMsA={0.1} adapter="RTX 4080" engineInfo={info} />
      </div>
    ));
    expect([uiHost.querySelector('.track-id')?.textContent, uiHost.querySelector('svg.trails polyline')?.getAttribute('points')]).toEqual(['#7', '10.0,20.0 30.0,40.0']);
    expect(uiHost.querySelector('tbody tr')?.getAttribute('aria-label')).toContain('track #7');
    expect(uiHost.querySelector('[data-browser-engine-info]')?.textContent).toContain('folo2-n · FOLO v2 · o2m · IoU head · f16');
    predSig.set(predFrame(20)); flushSync();
    expect(uiHost.querySelector('[data-browser-engine-info]')).toBeNull();

    const rec = new TrackHistoryRecorder(3, 100);
    const s1 = rec.record(1, 33, [{ track_id: 1, class: 0, name: '=person', score: 0.91234, x1: 10.126, y1: 20, x2: 50, y2: 80 }, { track_id: 2, class: 1, name: 'car', score: 0.85, x1: 100, y1: 40, x2: 200, y2: 120 }], ['=person', 'car']);
    expect(s1).toMatchObject({ active_tracks: 2, unique_tracks: 2, frames_recorded: 1, observations_recorded: 2, truncated: false });
    const s2 = rec.record(2, 67, [{ track_id: 1, class: 0, name: '=person', score: 0.93, x1: 14, y1: 22, x2: 54, y2: 82 }, { track_id: 3, class: 0, name: '=person', score: 0.77, x1: 60, y1: 30, x2: 90, y2: 70 }], ['=person', 'car']);
    expect(s2).toMatchObject({ active_tracks: 2, unique_tracks: 3, observations_recorded: 3, observations_dropped: 1, truncated: true });
    expect(s2.by_class[0]).toEqual({ class_id: 0, class_name: '=person', unique_tracks: 2, observations: 3 });
    const obs = rec.observations();
    expect(obs.map((o) => [o.frame, o.track_id])).toEqual([[1, 2], [2, 1], [2, 3]]);
    expect(toCsv(TRACK_CSV_HEADERS, buildTrackExportCsvRows(obs))).toContain("2,67,1,0,'=person,0.93,14,22,54,82\r\n");
    expect(buildTrackExportJson({ sourceName: 'traffic.mp4', mode: 'video', modelId: 'm_1', modelName: 'folo-s', summary: s2, observations: obs })).toMatchObject({ source: 'traffic.mp4', summary: { unique_tracks: 3 } });
    rec.clear();
    expect([rec.observations(), rec.summary().unique_tracks]).toEqual([[], 0]);

    // Stale frame N-1 boxes never attach to frame N; fallback frame counter advances 1, 2, 3 when frameMeta turns null.
    const wasm2 = makeFakeWasm({ withTracker: true }), fk2 = signal<string | null>('video:1:2');
    const fm2 = signal<{ frame: number; timestampMs: number } | null>({ frame: 2, timestampMs: 67 }), matches = signal(false), p2 = signal<Prediction | null>(predFrame(10));
    const { ctrl: c2 } = mountTracker(wasm2.makeEngine(), { frameKey: fk2, frameMeta: fm2, predMatchesFrame: matches, classes: signal(['circle', 'square']), pred: p2, maxObservations: 1 });
    c2.setEnabled(true); flushSync();
    await vi.waitFor(() => expect(wasm2.spy.created).toHaveLength(1));
    flushSync();
    expect([wasm2.spy.updates.length, c2.getObservations()]).toEqual([0, []]);
    p2.set(predFrame(99)); matches.set(true); flushSync();
    expect(c2.getObservations()).toEqual([expect.objectContaining({ frame: 2, timestamp_ms: 67, x1: 99, track_id: 1 })]);
    fk2.set('video:1:3'); fm2.set({ frame: 3, timestampMs: 100 }); p2.set({ ...predFrame(120), boxes: [makeBox(1, 'square', 0.9, 120, 20, 160, 60)] }); flushSync();
    expect([c2.summary.get().unique_tracks, c2.getObservations().length, c2.exportTracksCsv(), toast.items.at(-1)?.detail]).toEqual([2, 1, true, '1 unique track · 1 row.']);

    const wasm3 = makeFakeWasm({ withTracker: true }), fk3 = signal<string | null>('video:1:1');
    const fm3 = signal<{ frame: number; timestampMs: number } | null>({ frame: 1, timestampMs: 33 }), p3 = signal<Prediction | null>(null);
    const { ctrl: c3 } = mountTracker(wasm3.makeEngine(), { frameKey: fk3, frameMeta: fm3, pred: p3 });
    c3.setEnabled(true); p3.set(predFrame(10)); flushSync();
    await vi.waitFor(() => expect(c3.getObservations()).toHaveLength(1));
    fk3.set('video:1:2'); fm3.set({ frame: 2, timestampMs: 67 }); p3.set(predFrame(20)); flushSync();
    fk3.set('video:1:3'); fm3.set(null); p3.set(predFrame(30)); flushSync();
    expect(c3.getObservations().map((o) => o.frame)).toEqual([1, 2, 3]);
  });
});
