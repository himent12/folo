// @vitest-environment happy-dom
// Playground UI integration & playtest R26-R28 regression tests: JsonView, ImagePanel sheets/viewport, ZoomStage, confidence summary, deep-links, calibrated thresholds, BenchCompare exports, and video/webcam track guards.
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRoot, flush, signal, tick } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Bench, BenchCatalog, BenchEntry, BenchResult, Dataset, DatasetStats, Prediction } from '$lib/api/types';
import { resetWasmProbe } from '$lib/inference/browser';
import { parse, router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import { compareMarkdown } from '../bench/export';
import BenchCompare from '../BenchCompare';
import DatasetCurateCli from '../dataset/DatasetCurateCli';
import ModelPage from '../Model';
import Playground from '../Playground';
import ImagePanel from './ImagePanel';
import { captureVideoFrame, useMediaSession } from './media';
import { formatConfThreshold, type PerClassConfMap } from './perClassConf';
import { useWasmAvailability } from './playgroundState';
import type { RunOn } from './predict';
import { MoreBody, PerClassThresholds, RailThresholds, SidePanels } from './Rail';
import { ClassList, JsonView } from './ResultsPanel';
import { session } from './session';
import {
  btn, chooseRunOn, cleanupPlayground, clearToasts, click, clickTab, findBtn, firstDatasetImages, makeBox, makeDeferred,
  makeFakeWasm, makeImagePanelProps, makePred, makeTrackingInput, mockClipboard, mockDownloads, mockVideoMedia, mockWebcam,
  mountPlaygroundView, mountView, openPlaygroundSample, q, qa, setInput, setupVideoElement, setViewportWidth, sleep,
  until, waitUrlSettled,
} from './testHelpers';
import { useTracking } from './tracking';
import ZoomStage, { clampPan, zoomToward } from './ZoomStage';

const THREE_BOXES = [makeBox(0, 'circle', 0.92, 10, 10, 80, 80), makeBox(0, 'circle', 0.64, 100, 20, 180, 90), makeBox(1, 'square', 0.35, 200, 30, 260, 120)];
const mountJson = (value: unknown, props: { label?: string; filename?: string } = {}) => {
  const val = signal(value);
  return { host: mountView(() => <JsonView value={val.get()} label={props.label} filename={props.filename} />).container, val };
};

function mountImagePanel(over: { tablet?: boolean; phone?: boolean; sheetTitle: string; pred?: ReturnType<typeof makePred> | null; maxDet?: number; iou?: number; result?: { boxes: never[]; ms: number } | null }) {
  const moreOpen = signal(true), sheetEl = signal<HTMLElement | undefined>(undefined), moreBtn = signal<HTMLElement | undefined>(undefined);
  const outsideBtn = Object.assign(document.createElement('button'), { textContent: 'Outside' });
  const modal = Object.assign(document.createElement('dialog'), { open: true }), modalInput = document.createElement('input');
  modal.appendChild(modalInput); document.body.append(outsideBtn, modal);
  const view = mountView(() => (
    <ImagePanel
      {...makeImagePanelProps()} pred={over.pred ?? null} sheetShown={moreOpen.get()} tablet={over.tablet ?? false} phone={over.phone ?? false}
      iou={over.iou} result={over.result ?? null} maxDet={over.maxDet ?? 100} bind:moreBtn={moreBtn} closeSheet={() => moreOpen.set(false)}
      bind:moreOpen={moreOpen} sheetTitle={over.sheetTitle} bind:sheetEl={sheetEl}
      resetButton={() => <button type="button">Reset</button>} moreBody={() => <button type="button" id="inside-pop">Inside</button>}
    />
  ));
  return { target: view.container, moreOpen, outsideBtn, modalInput };
}

afterEach(() => { vi.useRealTimers(); cleanupPlayground(); vi.unstubAllGlobals(); document.body.innerHTML = ''; });

describe('JsonView & ImagePanel sheets/viewport', () => {
  it('renders syntax-highlighted JSON, copies with timer reset, downloads Blob, and tracks scroll overflow edges', async () => {
    vi.useFakeTimers();
    const writeText = mockClipboard(), dl = mockDownloads('blob:mock-json-');
    const { host, val } = mountJson({ ok: true, count: 3, name: 'cat', wide: 'x'.repeat(200) }, { label: 'Prediction as JSON', filename: 'sample.json' });
    expect([q(host, 'pre').getAttribute('aria-label'), ['.key', '.lit', '.num', '.str'].map((s) => host.querySelector(`code ${s}`)?.textContent)]).toEqual(['Prediction as JSON', ['"ok"', 'true', '3', '"cat"']]);
    const copyBtn = btn(host, 'Copy');
    copyBtn.click(); await Promise.resolve(); flush(); expect([writeText.mock.calls.length, copyBtn.textContent?.includes('Copied')]).toEqual([1, true]);
    vi.advanceTimersByTime(1200); copyBtn.click(); await Promise.resolve(); vi.advanceTimersByTime(600); flush(); expect(copyBtn.textContent).toContain('Copied');
    vi.advanceTimersByTime(1100); flush(); expect(copyBtn.textContent).not.toContain('Copied');

    q<HTMLButtonElement>(host, 'button[aria-label="Download JSON"]').click();
    expect([dl.blobs[0]!.type, dl.downloads[0]!.filename, dl.revokeUrl.mock.calls.length]).toEqual(['application/json', 'sample.json', 0]);
    vi.advanceTimersByTime(1000); expect(dl.revokeUrl).toHaveBeenCalledWith('blob:mock-json-1');

    const pre = q(host, 'pre');
    let m = { scrollLeft: 0, scrollWidth: 500, clientWidth: 200, scrollTop: 0, scrollHeight: 600, clientHeight: 200 };
    for (const k of Object.keys(m) as (keyof typeof m)[]) Object.defineProperty(pre, k, { get: () => m[k], configurable: true });
    const edges = () => ['moreX', 'moreXStart', 'moreY'].map((k) => k in pre.dataset);
    val.set({ empty: null, wide: 'y'.repeat(200) }); flush(); expect(edges()).toEqual([true, false, true]);
    m = { ...m, scrollLeft: 40, scrollTop: 400 }; pre.dispatchEvent(new Event('scroll')); expect(edges()).toEqual([true, true, false]);
    m = { scrollLeft: 0, scrollWidth: 180, clientWidth: 200, scrollTop: 0, scrollHeight: 100, clientHeight: 200 };
    val.set({ ok: 1 }); flush(); expect(edges()).toEqual([false, false, false]);
  });

  it.each([
    { name: 'tablet popover', tablet: true, phone: false, sheetTitle: 'More settings', selector: '#pg-more' },
    { name: 'phone sheet', tablet: false, phone: true, sheetTitle: 'Thresholds', selector: '#pg-more.sheet', pred: makePred([], { image: { width: 100, height: 100 }, device: 'cpu' }), maxDet: 1, iou: 0.65, result: { boxes: [], ms: 0.1 } },
  ])('keeps $name open for modal/trigger and closes on outside focusout without stealing focus', (cfg) => {
    const { target, moreOpen, outsideBtn, modalInput } = mountImagePanel(cfg);
    const panel = q(target, cfg.selector), trigger = q<HTMLButtonElement>(target, '.more-btn button');
    for (const relatedTarget of [modalInput, trigger]) { panel.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget })); flush(); expect(moreOpen.get()).toBe(true); }
    const focusSpy = vi.spyOn(trigger, 'focus');
    (cfg.tablet ? trigger : panel).dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: outsideBtn })); flush();
    expect([moreOpen.get(), focusSpy.mock.calls.length]).toEqual([false, 0]);
  });

  it('clears stale server boxes/timing/hidden classes on missing-weights switch and resets phone/tablet sheets across breakpoints', async () => {
    const api = new MockApi('normal', 0); api.imageUrl = async () => 'data:,';
    api.predictInPage = async () => { throw new ApiError(501, 'not_implemented', 'No weights.'); };
    const { target } = await openPlaygroundSample({ api, path: '#/playground?model=m_hard_s' });
    clickTab(target, 'Classes'); click(q<HTMLButtonElement>(target, '#pg-panel button[aria-pressed="true"]'));
    expect(target.querySelector('.vb-facts')?.textContent).toContain('1 class hidden');
    await chooseRunOn(target, 'CPU'); await until(() => target.textContent?.includes('Choose .folo file'), 'missing weights');
    expect([target.querySelector('#pg-panel tbody tr'), target.querySelector('section[aria-labelledby="pg-timing"]')?.textContent?.includes('Timing appears after a run.')]).toEqual([null, true]);
    const select = q<HTMLSelectElement>(target, 'select[aria-label="Model"]');
    setInput(select, [...select.options].find((o) => o.value && o.value !== 'm_hard_s')!.value, 'change');
    await chooseRunOn(target, 'Server'); await until(() => target.querySelector('#pg-panel button[aria-pressed]'), 'model B classes');
    expect(target.querySelector('.vb-facts')?.textContent).not.toContain('hidden');
  });

  it('keeps phone compare setup collapsible and resets sheets across breakpoints', async () => {
    setViewportWidth(390);
    const { target: t1, view: v1 } = mountPlaygroundView({ path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n' });
    const panel = () => q<HTMLElement>(t1, '#compare-models'), sample = await until(() => t1.querySelector<HTMLButtonElement>('button.sample'), 'sample');
    expect(panel().hidden).toBe(false); click(sample);
    const toggle = await until(() => t1.querySelector<HTMLButtonElement>('button[aria-controls="compare-models"]'), 'toggle');
    expect(panel().hidden).toBe(true); click(toggle); expect(panel().hidden).toBe(false);
    setViewportWidth(800); await until(() => !panel().hidden && !t1.querySelector('button[aria-controls="compare-models"]'), 'tablet');
    v1.unmount(); cleanupPlayground();

    setViewportWidth(390);
    const { target: t2 } = await openPlaygroundSample({ path: '#/playground?model=m_hard_s' });
    btn(t2, 'Thresholds', '.more-btn button').click();
    const sheet = await until(() => t2.querySelector<HTMLElement>('#pg-more.sheet'), 'phone sheet');
    setViewportWidth(800); const pop = await until(() => t2.querySelector<HTMLElement>('#pg-more.pop'), 'tablet pop');
    expect([pop !== sheet, document.activeElement === pop]).toEqual([true, true]);
    setViewportWidth(1280); await until(() => t2.querySelector('aside.rail') && !t2.querySelector('#pg-more'), 'desktop');
  });
});

describe('ZoomStage, confidence summary, quick JSON copy, and deep-link recovery', () => {
  it('clamps pan, anchors zoom, pans without clicking, and resets on dblclick & resetKey', () => {
    expect([clampPan(50, 400, 1), clampPan(500, 400, 2), zoomToward({ z: 1, tx: 0, ty: 0 }, 2, 300, 150, 400, 300)]).toEqual([0, 200, { z: 2, tx: -100, ty: 0 }]);
    const key = signal<string | null>('img-1'), clicked = vi.fn();
    const { container: target } = mountView(() => <ZoomStage resetKey={key.get()}><div class="inner-box" onclick={clicked}>Box</div></ZoomStage>);
    const stage = q(target, '.zoom-stage'), canvas = q(target, '.zoom-canvas'), box = q(target, '.inner-box');
    vi.spyOn(stage, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 400, height: 300, right: 400, bottom: 300, x: 0, y: 0, toJSON: () => ({}) });
    const pctBtn = q<HTMLButtonElement>(target, '.zoom-pct');
    click(q<HTMLButtonElement>(target, 'button[aria-label="Zoom in"]')); expect(pctBtn.textContent?.trim()).toBe('150%');
    stage.focus();
    const arrow = (k: string, shiftKey = false) => { const ev = new KeyboardEvent('keydown', { key: k, shiftKey, bubbles: true, cancelable: true }); stage.dispatchEvent(ev); flush(); return ev.defaultPrevented; };
    expect([arrow('ArrowRight'), arrow('ArrowDown', true), canvas.style.transform.includes('translate(-32px, -75px)'), arrow('Home')]).toEqual([true, true, true, true]);
    const ptr = (el: EventTarget, type: string, pointerId: number, clientX: number, clientY: number, buttons = 0) =>
      el.dispatchEvent(new PointerEvent(type, { bubbles: true, button: 0, buttons, pointerId, clientX, clientY }));
    ptr(box, 'pointerdown', 1, 100, 100); ptr(box, 'pointerup', 1, 101, 100); box.click(); expect(clicked).toHaveBeenCalledTimes(1);
    ptr(box, 'pointerdown', 2, 100, 100); ptr(box, 'pointermove', 2, 140, 120, 1); flush();
    expect(stage.classList.contains('panning')).toBe(true);
    ptr(box, 'pointerup', 2, 140, 120); click(box); expect(clicked).toHaveBeenCalledTimes(1);
    stage.dispatchEvent(new MouseEvent('dblclick', { bubbles: true, clientX: 200, clientY: 150 })); flush();
    expect([pctBtn.textContent?.trim(), stage.classList.contains('zoomed'), stage.classList.contains('clip')]).toEqual(['Fit', false, true]);
    stage.dispatchEvent(new MouseEvent('dblclick', { bubbles: true, clientX: 200, clientY: 150 })); flush();
    stage.dispatchEvent(new WheelEvent('wheel', { bubbles: true, cancelable: true, deltaY: -120, clientX: 200, clientY: 150 })); flush();
    expect(Number.parseInt(pctBtn.textContent ?? '0', 10)).toBeGreaterThan(200);
    key.set('img-2'); flush(); expect(pctBtn.textContent?.trim()).toBe('Fit');
  });

  it('shows confidence summary, preserves selection on zoom, copies filtered JSON, and announces clipboard failures', async () => {
    const writeText = mockClipboard();
    const { target } = await openPlaygroundSample({ path: '#/playground?model=m_shapes_s', predict: async (_, opts) => makePred(THREE_BOXES, { model_id: opts.model_id }) });
    await until(() => qa(target, '#pg-panel tbody tr').length === 3, '3 rows');
    const summary = q(target, '.conf-summary').textContent!;
    expect([summary.includes('3 detections'), summary.includes('0.64'), summary.includes('0.35–0.92')]).toEqual([true, true, true]);
    const firstRow = q<HTMLTableRowElement>(target, '#pg-panel tbody tr'); click(firstRow);
    const zoomIn = q<HTMLButtonElement>(target, '.zoom-hud button[aria-label="Zoom in"]');
    zoomIn.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, button: 0 })); click(zoomIn);
    expect(firstRow.getAttribute('aria-selected')).toBe('true');

    const getCopy = () => q<HTMLButtonElement>(target, 'button[aria-label="Copy detections JSON"], button[aria-label="Copied detections JSON"]');
    getCopy().click(); await vi.waitFor(() => (flush(), expect(writeText).toHaveBeenCalledTimes(1)));
    expect((JSON.parse(writeText.mock.calls[0]![0]) as { boxes: { score: number }[] }).boxes.map((b) => b.score)).toEqual([0.92, 0.64, 0.35]);
    click(q<HTMLButtonElement>(target, '#pg-classes')); click(btn(target, 'circle', '#pg-panel button'));
    writeText.mockClear(); getCopy().click(); await vi.waitFor(() => (flush(), expect(writeText).toHaveBeenCalledTimes(1)));
    expect(JSON.parse(writeText.mock.calls[0]![0])).toMatchObject({ boxes: [{ name: 'square' }], filter: { hidden_classes: ['circle'] } });
    writeText.mockRejectedValueOnce(new Error('blocked')); getCopy().click();
    await until(() => qa(target, '[role="status"]').find((el) => el.textContent?.includes('Could not copy detections JSON')), 'failure status');
  });

  it('recovers from Image unavailable errors, preserves deep links on model fallback, respects router.holdWhile, and handles 503/404 deep-link failures', async () => {
    let urlAttempt = 0;
    const s0 = await openPlaygroundSample({ path: '#/playground?model=m_shapes_s', waitForRows: false, imageUrl: async (_ds, _img, thumb) => (thumb !== undefined ? 'data:,' : ++urlAttempt === 1 ? Promise.reject(new Error('404')) : 'https://example.test/img.jpg') });
    const errOverlay = await until(() => s0.target.querySelector<HTMLElement>('.image-failed'), 'unavailable');
    q<HTMLButtonElement>(errOverlay, 'button').click();
    expect((await until(() => s0.target.querySelector<HTMLImageElement>('.stage img'), 'recovered')).getAttribute('src')).toBe('https://example.test/img.jpg?retry=1');
    s0.view.unmount();

    const api = new MockApi('normal', 0); api.imageUrl = async () => 'data:,';
    const { ds, images: [firstImg] } = await firstDatasetImages(api, 1), origDataset = api.dataset.bind(api), gate = makeDeferred();
    api.dataset = async (id: string) => (await gate.promise, origDataset(id));
    const s1 = mountPlaygroundView({ api, path: `#/playground?model=m_vanished&dataset=${ds.id}&image=${firstImg!.id}&split=val&at=0` });
    await until(() => router.route.query.get('model') && router.route.query.get('model') !== 'm_vanished', 'fallback');
    expect([router.route.query.get('dataset'), router.route.query.get('image')]).toEqual([ds.id, firstImg!.id]);
    gate.resolve(); await until(() => s1.target.querySelector('.stage img'), 'linked image');
    const release = router.holdWhile((to) => to.name === 'settings');
    try { router.go('/settings'); flush(); await waitUrlSettled(); expect(router.location.path).toBe('/settings'); } finally { release(); }
    s1.view.unmount();
  });

  it('handles 503/404 deep-link dataset image failures', async () => {
    const api2 = new MockApi('normal', 0); api2.imageUrl = async () => 'data:,';
    const { ds, images: [firstImg] } = await firstDatasetImages(api2, 1);
    const origImages = api2.datasetImages.bind(api2); let failKind: '503' | '404' = '503';
    api2.datasetImages = async (id, params) => params?.limit === 1 ? Promise.reject(new ApiError(failKind === '503' ? 503 : 404, 'err', 'boom')) : origImages(id, params);
    const deep = `/playground?model=m_hard_s&dataset=${ds.id}&image=${firstImg!.id}&split=val&at=0`;
    mountPlaygroundView({ api: api2, path: `#${deep}&conf=0.7` });
    await until(() => toast.items.some((t) => t.title.includes('could not be loaded')), '503 toast'); await waitUrlSettled();
    expect(router.location.query.get('image')).toBe(firstImg!.id);
    clearToasts(); failKind = '404'; router.go(deep, { replace: true });
    await until(() => toast.items.some((t) => t.title.includes('could not be loaded')), '404 toast'); await waitUrlSettled();
    expect([router.location.query.get('dataset'), router.location.query.get('image')]).toEqual([null, null]);
  });
});

function mountVideoTrackHarness(opts: { onToBlob?: (cb: BlobCallback) => void } = {}) {
  mockVideoMedia({ onToBlob: opts.onToBlob });
  const wasm = makeFakeWasm({ withTracker: true, trackerMode: 'passthrough' }), engine = wasm.makeEngine();
  const pred = signal<Prediction | null>(null), sourceKey = signal<string | null>(null), predSourceKey = signal<string | null>(null);
  let frameSeqCounter = 0, media!: ReturnType<typeof useMediaSession>, tracking!: ReturnType<typeof useTracking>;
  const fakeVideo = document.createElement('video'), vid = setupVideoElement(fakeVideo, { width: 320, height: 180, duration: 5 });
  mountView(() => {
    media = useMediaSession({
      onFrame: (f) => { const key = `frame:${++frameSeqCounter}:${f.name}`; sourceKey.set(key); predSourceKey.set(key); pred.set(makePred([makeBox(0, 'circle', 0.9)], { image: { width: f.width, height: f.height }, device: 'cpu' })); },
      isPredicting: () => false, isInferenceBlocked: () => false, hasValidResult: () => Boolean(pred.peek()), lastLatencyMs: () => 5, onTrackReset: () => tracking?.reset(),
    });
    media.videoEl.set(fakeVideo);
    tracking = useTracking(makeTrackingInput({
      engine, mediaMode: () => media.mode.get(), mediaKey: () => `${media.mode.get()}:${media.sessionSeq.get()}`,
      frameKey: () => (media.mode.get() === 'none' ? null : `${media.mode.get()}:${media.sessionSeq.get()}:${media.frameSeq.get()}`),
      frameMeta: () => media.lastFrameMeta.get(), pred: () => pred.get(),
      predMatchesFrame: () => { const s = sourceKey.get(); return Boolean(s && !(media.mode.get() === 'video' && !media.frameSynced.get()) && !media.seeking.get() && !media.awaitingCapture.get() && media.lastFrameMeta.get() && predSourceKey.get() === s); },
    }));
    return <div />;
  });
  return { media, tracking, pred, fakeVideo, vid, spy: wasm.spy, videoEv: { currentTarget: fakeVideo } as unknown as Event & { currentTarget: HTMLVideoElement }, getFrames: () => frameSeqCounter };
}

interface Shot { timestamp: number; rotation?: number; flip?: boolean; displayWidth?: number; displayHeight?: number }
function stubVideoFrame(shot: () => Shot) {
  const count = { opened: 0, closed: 0 };
  vi.stubGlobal('VideoFrame', class { displayWidth = 320; displayHeight = 180; constructor() { Object.assign(this, shot()); count.opened++; } close() { count.closed++; } });
  return count;
}

async function trackCamera() {
  mockWebcam(); const h = mountVideoTrackHarness(); let clock = 1000, last = 70_000, camera: number | null = last;
  vi.spyOn(performance, 'now').mockImplementation(() => clock);
  const count = stubVideoFrame(() => { if (camera === null) throw new Error('no picture'); return { timestamp: camera * 1000 }; });
  await h.media.startWebcam(); h.media.toggleCamPause(); h.tracking.setEnabled(true); await until(() => h.spy.updates.length === 1, 'first picture');
  const shoot = async (...steps: [clock: number, camera: number | null][]) => {
    const skips: number[] = [];
    for (const [clockStep, cameraStep] of steps) {
      const updates = h.spy.updates.length; clock += clockStep; last += cameraStep ?? clockStep; camera = cameraStep === null ? null : last;
      await h.media.detectCurrentFrame(); await until(() => h.spy.updates.length === updates + 1, 'next picture'); skips.push(h.spy.skips.splice(0)[0] ?? 0);
    }
    return skips;
  };
  return { h, count, shoot };
}

describe('Camera VideoFrame capture, skip pacing, and stale encode guards', () => {
  it('draws camera VideoFrame when valid and falls back to video element otherwise', async () => {
    const { ctx } = mockVideoMedia(), video = document.createElement('video'), draw = vi.mocked(ctx.drawImage) as ReturnType<typeof vi.fn>; setupVideoElement(video, { width: 320, height: 180 });
    const capture = async (camera = true) => { draw.mockClear(); const { cameraMs } = await captureVideoFrame(video, { camera }); return [draw.mock.lastCall![0] === video ? 'video' : 'frame', draw.mock.calls.length, cameraMs]; };
    vi.stubGlobal('VideoFrame', undefined); expect(await capture()).toEqual(['video', 1, null]);
    let shot = (): Shot => ({ timestamp: 0 }); const count = stubVideoFrame(() => shot());
    expect(await capture()).toEqual(['video', 1, null]);
    shot = () => ({ timestamp: 5_033_333, rotation: 0, flip: false }); expect(await capture()).toEqual(['frame', 1, 5033.333]);
    expect(await capture(false)).toEqual(['video', 1, null]);
    video.currentTime = 3.7; shot = () => ({ timestamp: 3 }); expect(await capture()).toEqual(['video', 1, null]);
    video.currentTime = 0;
    for (const odd of [{ rotation: 90 }, { flip: true }, { displayWidth: 180, displayHeight: 320 }, { timestamp: NaN }]) { shot = () => ({ timestamp: 1, ...odd }); expect(await capture()).toEqual(['video', 1, null]); }
    shot = () => ({ timestamp: 1 }); draw.mockImplementationOnce(() => { throw new Error('closed'); }); expect(await capture()).toEqual(['video', 2, null]);
    expect(count.closed).toBe(count.opened);
  });

  it.each<[string, [number, number | null][], number[]]>([
    ['camera timestamps & fallback', [[51, 33], [49, 67], [70, null], [30, 30], [100, -50], [100, 5000]], [0, 1, 1, 0, 2, 2]],
    ['15 fps / 30 Hz', [[33, 0], [34, 67], [33, 0], [33, 66]], [0, 0, 0, 0]],
    ['60 fps / 20 Hz', [[50, 50], [50, 50], [50, 50], [50, 50]], [1, 0, 1, 0]],
    ['stuck camera timestamp', [[40, 0], [40, 0], [40, 0], [500, 0]], [0, 0, 1, 14]],
    ['fast results then pause', [[16, 16], [17, 17], [17, 17], [16, 16], [17, 17], [17, 17], [210, 210]], [0, 0, 0, 0, 0, 0, 5]],
  ])('paces tracker by elapsed time: %s', async (_, steps, skips) => {
    const { h, count, shoot } = await trackCamera();
    expect(await shoot(...steps)).toEqual(skips);
    h.tracking.reset(); expect(await shoot([100, 100], [100, 67])).toEqual([0, 1]);
    expect(count.closed).toBe(count.opened);
  });

  it.each(['success', 'failure'])('keeps replacement encoder in flight after stale %s', async (outcome) => {
    const callbacks: BlobCallback[] = [], jpeg = new Blob(['jpg'], { type: 'image/jpeg' });
    const { media, videoEv, getFrames } = mountVideoTrackHarness({ onToBlob: (cb) => callbacks.push(cb) });
    media.loadVideo(new File(['v'], 'clip.mp4', { type: 'video/mp4' })); media.videoEvents.onloadeddata(videoEv);
    const stale = callbacks.shift()!, replacement = media.detectCurrentFrame(), current = callbacks.shift()!;
    stale(outcome === 'success' ? jpeg : null); await tick(); flush();
    media.seekTo(0, true); expect([callbacks.length, media.awaitingCapture.get(), media.videoErr.get()]).toEqual([0, true, null]);
    current(jpeg); expect(await replacement).toBe(true);
    await until(() => callbacks.length === 1, 'queued'); callbacks.shift()!(jpeg); await until(() => getFrames() === 2, 'last');
  });
});

describe('Playtest R26-R28 regressions', () => {
  it('R26-R27: DatasetCurateCli width, sub-0.01 ClassList, PerClassThresholds feedback, mock Track IDs probe, 3-decimal calibrated sliders & compareMarkdown NaN', async () => {
    const ds: Dataset = { id: 'ds_1', name: 'shapes-playtest', path: '/data/shapes', format: 'yolo', classes: ['circle', 'square'], created: '2026-11-27T00:00:00Z', splits: { train: 12, val: 6, test: 0 } };
    const stats: DatasetStats = { boxes: 40, empty_images: 0, broken_labels: 0, class_counts: [20, 20], box_size_hist: { edges: [0, 1], counts: [40] }, boxes_per_image_hist: { edges: [0, 2, 4], counts: [0, 18] } };
    const { container } = mountView(() => <DatasetCurateCli dataset={ds} stats={stats} activeSplit="val" />);
    click(btn(container, /^Export COCO$/, '[role="radio"]'));
    const src = readFileSync(resolve(dirname(fileURLToPath(import.meta.url)), '../dataset/DatasetCurateCli.tsx'), 'utf8');
    expect([src.includes('grid-template-columns: minmax(0, 1fr)'), Boolean(container.querySelector('[data-coco-export-options]'))]).toEqual([true, true]);
    expect([0.4, 0.25, 0, 0.005, 0.375, 0.0025].map(formatConfThreshold)).toEqual(['0.40', '0.25', '0.00', '0.005', '0.375', '0.0025']);
    const { container: c2 } = mountView(() => <ClassList result={{ boxes: [makeBox(0, 'circle', 0.0075, 0, 0, 10, 10)], ms: 0.1 }} counts={[[0, 1]]} pred={null} hidden={new Set()} classes={['circle']} maxCount={1} perClassConf={{ 0: 0.005 }} toggleClass={() => {}} />);
    expect(q(c2, '[data-class-conf-override="0"]').textContent?.trim()).toBe('≥0.005');

    const modelId = signal('m_shapes_a'), globalConf = signal(0.25), pcc = signal<PerClassConfMap>({});
    const { container: c3 } = mountView(() => (
      <PerClassThresholds modelId={modelId.get()} modelName="best.folo" classes={['circle', 'square']} globalConf={globalConf.get()} perClassConf={pcc.get()}
        onSetClassConf={(id, v) => pcc.set({ ...pcc.peek(), [id]: v })} onClearClassConf={(id) => { const n = { ...pcc.peek() }; delete n[id]; pcc.set(n); }}
        onResetAll={() => pcc.set({})} onImport={(res) => { if (res.globalConf !== null) globalConf.set(res.globalConf); pcc.set(res.perClassConf); }} />
    ));
    click(q<HTMLButtonElement>(c3, 'button.pc-toggle')); click(q<HTMLButtonElement>(c3, '[data-per-class-import-btn]'));
    setInput(q<HTMLTextAreaElement>(c3, '[data-per-class-import] textarea'), '{bad'); click(q<HTMLButtonElement>(c3, '[data-per-class-apply]'));
    expect(c3.querySelector('[data-per-class-error]')).not.toBeNull();
    setInput(q<HTMLInputElement>(c3, '[data-class-threshold-row="0"] input[type="range"]'), '0.5'); expect(c3.querySelector('[data-per-class-error]')).toBeNull();
    setInput(q<HTMLTextAreaElement>(c3, '[data-per-class-import] textarea'), JSON.stringify({ global: { best_conf: 0.3 }, per_class: [{ class: 0, best_conf: 0.8 }] }));
    click(q<HTMLButtonElement>(c3, '[data-per-class-apply]')); expect(c3.querySelector('[data-per-class-status]')?.textContent).toBe('Applied global 0.30, 1 class override.');
    modelId.set('m_shapes_b'); flush(); expect(c3.querySelector('[data-per-class-status]')).toBeNull();

    hub.api = new MockApi('normal', 0); hub.mode = 'mock';
    vi.stubGlobal('fetch', vi.fn(async () => new Response('<html></html>', { status: 200, headers: { 'content-type': 'text/html' } })));
    const runOn = signal<RunOn>('server'), inMedia = signal(false); let avail!: ReturnType<typeof useWasmAvailability>;
    const d1 = createRoot((d) => ((avail = useWasmAvailability(runOn, () => inMedia.get())), d));
    flush(); expect(globalThis.fetch).not.toHaveBeenCalled(); inMedia.set(true); flush();
    await vi.waitFor(() => expect(globalThis.fetch).toHaveBeenCalled()); expect([Boolean(avail.trackerBrowserOff.get()), avail.browserOff.get()]).toEqual([true, null]); d1();
    resetWasmProbe(); vi.stubGlobal('fetch', vi.fn(async (url: string) => new Response(null, { status: 200, headers: { 'content-type': String(url).endsWith('.wasm') ? 'application/wasm' : 'text/javascript' } })));
    let avail2!: ReturnType<typeof useWasmAvailability>; const d2 = createRoot((d) => ((avail2 = useWasmAvailability(runOn, () => true)), d));
    await vi.waitFor(() => (flush(), expect(avail2.trackerBrowserOff.get()).toBeNull())); d2();

    const conf = signal(0.453), iou = signal(0.7), maxDet = signal(300);
    const v1 = mountView(() => <RailThresholds bind:conf={conf} bind:iou={iou} bind:maxDet={maxDet} o2o={false} />);
    expect(v1.container.querySelector('output.val')?.textContent?.trim()).toBe('0.453'); v1.unmount();
    conf.set(0.384); const v2 = mountView(() => <MoreBody tablet={false} bind:conf={conf} bind:iou={iou} bind:maxDet={maxDet} toggles={() => <span />} />);
    expect(v2.container.querySelector('output.val')?.textContent?.trim()).toBe('0.384'); v2.unmount();
    conf.set(0.005); const v3 = mountView(() => <SidePanels source={null} result={null} counts={[]} pred={null} where="server" bind:conf={conf} resetButton={() => <span />} secondarySliders={() => <span />} displayToggles={() => <span />} showAllButton={() => <span />} classList={() => <span />} timingBody={() => <span />} />);
    expect(v3.container.querySelector('output.val')?.textContent?.trim()).toBe('0.005'); v3.unmount();

    vi.spyOn(router, 'go').mockImplementation((path) => (router.route = parse(`#${path}`)));
    const api = new MockApi('normal', 0), origVal = api.valModel!.bind(api);
    vi.spyOn(api, 'valModel').mockImplementation(async (body) => { const res = await origVal(body); return { ...res, thresholds: { ...res.thresholds!, global: { ...res.thresholds!.global, best_conf: 0.453 } } }; });
    const { target, view } = mountPlaygroundView(() => <ModelPage />, { api, path: '#/models/m_fast_n' });
    (await until(() => target.querySelector<HTMLButtonElement>('[data-calibrate-thresholds]'), 'calibrate')).click();
    await until(() => target.querySelector('[data-model-thresholds="calibrated"]'), 'calibrated'); click(q<HTMLButtonElement>(target, '[data-apply-playground]')); view.unmount();
    const { ds: ds1, images: [img] } = await firstDatasetImages(api, 1);
    session.set({ source: { kind: 'dataset', ds: ds1, img: img!, at: 0 }, pred: null, runOn: 'server', conf: 0.25, iou: 0.7, maxDet: 300, labels: true, scores: true, truth: false, hidden: [] });
    const { container: pgHost } = mountView(() => <Playground />);
    expect((await until(() => pgHost.querySelector('.qconf output.val'), 'pinned qconf')).textContent?.trim()).toBe('0.453');
    const bench = (await api.bench('bn_3c90')) as Bench, done = (await api.benchEntries('bn_3c90')).filter((e) => e.status === 'done' && e.score);
    expect(compareMarkdown(bench, [done[0] as BenchEntry, done[1] as BenchEntry], [{ key: 'score', label: 'Score', values: [70, 75], fmt: (v) => v.toFixed(1), d: 1 }], [false, false], () => new Set(), [], [{ key: 'blur', name: 'Motion blur', values: [0.8, Number.NaN] }])).toContain('| Motion blur | 80% | — | — |');
  });

  it('R28: gates BenchCompare exports/reconnect cache, webcam startup FPS, and pre-seek/mid-encode track recording', async () => {
    vi.spyOn(router, 'go').mockImplementation((path) => (router.route = parse(`#${path}`)));
    const stubResults = (api: MockApi) => {
      const orig = api.benchResult.bind(api), pending = new Map<string, ReturnType<typeof makeDeferred<BenchResult>>>();
      const spy = vi.spyOn(api, 'benchResult').mockImplementation((_b, id) => { const d = makeDeferred<BenchResult>(); pending.set(id, d); return d.promise; });
      return { orig, pending, spy };
    };
    const api = new MockApi('normal', 0), origCatalog = api.benchCatalog.bind(api), r = stubResults(api), catalogGate = makeDeferred<BenchCatalog>();
    vi.spyOn(api, 'benchCatalog').mockImplementation(() => catalogGate.promise);
    const dl = mockDownloads('blob:r28-cmp/');
    const { target, view } = mountPlaygroundView(() => <BenchCompare />, { api, path: '#/benchmarks/bn_5e12/compare?entries=be_5a21,be_5a20', syncHistory: true });
    const getMenu = (t = target) => t.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"][aria-label="Export comparison"]');
    await until(() => Boolean(getMenu()) && r.pending.has('be_5a21') && r.pending.has('be_5a20'), 'pending'); expect(getMenu()!.disabled).toBe(true);
    for (const id of ['be_5a21', 'be_5a20']) r.pending.get(id)!.resolve(await r.orig('bn_5e12', id));
    await tick(); flush(); expect(getMenu()!.disabled).toBe(true);
    catalogGate.resolve(await origCatalog()); await until(() => getMenu()?.disabled === false, 'enabled');
    click(getMenu()!); await tick(); btn(target, /^Export CSV$/, '[role="menuitem"]').click(); await until(() => dl.downloads.length === 1, 'CSV');
    expect((await dl.downloads[0]!.blob.text()).includes('Condition · ')).toBe(true);
    const api2 = new MockApi('normal', 0), r2 = stubResults(api2); hub.api = api2; hub.epoch += 1; flush();
    await until(() => r2.pending.has('be_5a21') && r2.pending.has('be_5a20'), 'conn 2'); expect(getMenu()!.disabled).toBe(true);
    for (const id of ['be_5a21', 'be_5a20']) r2.pending.get(id)!.resolve(await r2.orig('bn_5e12', id));
    await until(() => getMenu()?.disabled === false, 're-enabled'); view.unmount(); cleanupPlayground();

    mockWebcam({ withCanvas: true });
    const secondGate = makeDeferred(), fastPred = makePred([makeBox(0, 'circle', 0.9)], { model_id: 'm_hard_s', image: { width: 320, height: 240 } }); let calls = 0;
    const { target: tCam } = mountPlaygroundView({ path: '#/playground?model=m_hard_s', syncHistory: true, predict: async () => (++calls === 2 ? (await secondGate.promise, fastPred) : fastPred) });
    click(await until(() => findBtn(tCam, 'Live camera'), 'Live camera'));
    setupVideoElement(await until(() => tCam.querySelector<HTMLVideoElement>('video.media-decoder'), 'decoder'), { width: 320, height: 240 });
    await until(() => calls >= 2, 'second frame'); expect(tCam.querySelector('[data-webcam-fps]')).toBeNull();
    await sleep(30); secondGate.resolve();
    expect(await until(() => tCam.querySelector<HTMLElement>('[data-webcam-fps]')?.textContent?.match(/([\d.]+)\s*FPS/), 'FPS')).not.toBeNull();
    cleanupPlayground();

    let holdNextBlob = false, releaseBlob: (() => void) | null = null;
    const h = mountVideoTrackHarness({ onToBlob: (cb) => (holdNextBlob ? ((holdNextBlob = false), (releaseBlob = () => cb(new Blob(['jpg'], { type: 'image/jpeg' })))) : cb(new Blob(['jpg'], { type: 'image/jpeg' }))) });
    h.media.autoDetect.set(false); flush(); h.media.loadVideo(new File(['v'], 'clip.mp4', { type: 'video/mp4' }));
    h.media.videoEvents.onloadedmetadata(h.videoEv); h.media.videoEvents.onloadeddata(h.videoEv); h.tracking.setEnabled(true);
    await until(() => h.tracking.getObservations().length === 1, 'frame 1');
    h.media.seekTo(2.0, false); h.media.videoEvents.onseeked(h.videoEv); flush();
    expect([h.media.lastFrameMeta.get(), h.media.frameSynced.get(), h.tracking.getObservations().length]).toEqual([null, false, 0]);
    h.media.autoDetect.set(true); holdNextBlob = true; h.media.stepFrame(1); h.media.videoEvents.onseeked(h.videoEv);
    await until(() => releaseBlob !== null, 'encoding'); expect(h.media.awaitingCapture.get()).toBe(true);
    const midBlob = releaseBlob!; releaseBlob = null; const framesBefore = h.getFrames();
    h.media.autoDetect.set(false); flush(); midBlob(); await tick(); flush();
    expect([h.getFrames(), h.media.awaitingCapture.get(), h.media.frameSynced.get()]).toEqual([framesBefore, false, false]);
  });
});
