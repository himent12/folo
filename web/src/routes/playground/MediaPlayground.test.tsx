// @vitest-environment happy-dom
import { flush as flushSync } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { MockApi } from '$lib/api/mock';
import Playground from '../Playground';
import {
  btn,
  cleanupPlayground,
  click,
  findBtn,
  makeBox,
  makeDeferred,
  makePred,
  mockVideoMedia,
  mockWebcam,
  mountPlaygroundView,
  selectFiles,
  setupVideoElement,
  sleep,
  until,
} from './testHelpers';

const pg = () => <Playground />;
const mountPg = (opts: Parameters<typeof mountPlaygroundView>[1] = {}) =>
  mountPlaygroundView(pg, { path: '#/playground?model=m_hard_s', syncHistory: true, ...opts });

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
  const videoInput = [...target.querySelectorAll<HTMLInputElement>('input[type="file"]')].find((i) => i.accept.startsWith('video/mp4'))!;
  selectFiles(videoInput, [file]);
  const bar = await until(() => target.querySelector<HTMLElement>('[data-media-bar="video"]'), 'video bar');
  const decoder = target.querySelector<HTMLVideoElement>('video.media-decoder')!;
  const vid = setupVideoElement(decoder, { duration: 5, ...videoOpts });
  vid.fire('loadedmetadata');
  vid.fire('loadeddata');
  return { bar, decoder, videoInput, vid };
}

afterEach(cleanupPlayground);

describe('Playground: Local Video Frame Scrubber & Live Webcam', () => {
  it('shows inline error on camera permission denial, restores DropZone, and handles live stream Stop & unmount cleanup', async () => {
    mockWebcam({
      getUserMedia: async () => {
        throw Object.assign(new Error('Permission denied'), { name: 'NotAllowedError' });
      },
    });
    const s0 = mountPg();
    click(await until(() => findBtn(s0.target, 'Live camera'), 'Live camera button'));
    const alert = await until(() => s0.target.querySelector('[data-live-media="webcam"] [role="alert"]'), 'camera error');
    expect(alert.textContent).toContain('Camera permission was denied');
    click(btn(alert, 'Back to Playground'));
    await until(() => s0.target.querySelector('button.sample'), 'DropZone restored');
    cleanupPlayground();

    const cam = mockWebcam();
    const { target } = mountPg();
    click(await until(() => findBtn(target, 'Live camera'), 'Live camera button'));
    const hud = await until(() => target.querySelector('[data-live-media="webcam"] .live-hud'), 'live webcam HUD');
    expect(hud.textContent).toContain('LIVE');
    expect(cam.playSpy).toHaveBeenCalled();

    click(btn(target, /^Pause$/, '[data-media-bar="webcam"] button'));
    expect(hud.textContent).toContain('PAUSED');
    expect(cam.pauseSpy).toHaveBeenCalled();

    click(btn(target, 'Stop camera', '[data-media-bar="webcam"] button'));
    expect(cam.stopTrack).toHaveBeenCalledTimes(1);
    expect(cam.getAssignedSrc()).toBeNull();
    expect(target.querySelector('[data-media-bar="webcam"]')).toBeNull();
    cleanupPlayground();

    const stopPending = vi.fn();
    const pending = makeDeferred<MediaStream>();
    mockWebcam({ getUserMedia: () => pending.promise });
    const s2 = mountPg();
    click(await until(() => findBtn(s2.target, 'Live camera'), 'Live camera button'));
    await until(() => s2.target.querySelector('[data-media-bar="webcam"]'), 'webcam bar');
    s2.view.unmount();
    pending.resolve({ getTracks: () => [{ stop: stopPending }] } as unknown as MediaStream);
    await sleep(10);
    expect(stopPending).toHaveBeenCalledTimes(1);
  });

  it('surfaces video.play() errors instead of swallowing them and isolates concurrent webcam restarts', async () => {
    const stopFirst = vi.fn();
    const stopSecond = vi.fn();
    const mkStream = (stop: () => void) =>
      ({ getTracks: () => [{ stop, addEventListener: vi.fn(), removeEventListener: vi.fn() }] }) as unknown as MediaStream;
    let streamIdx = 0;
    const play1 = makeDeferred<void>();
    let playCall = 0;
    mockWebcam({
      getUserMedia: async () => (++streamIdx === 1 ? mkStream(stopFirst) : mkStream(stopSecond)),
      play: () => (++playCall === 1 ? play1.promise : Promise.reject(new Error('Autoplay blocked'))),
    });

    const { target } = mountPg();
    click(await until(() => findBtn(target, 'Live camera'), 'Live camera button'));
    await until(() => playCall === 1, 'first play pending');

    click([...target.querySelectorAll<HTMLButtonElement>('[role="radio"]')].find(
      (b) => b.textContent?.includes('Camera') || b.getAttribute('aria-label') === 'Camera',
    )!);

    const alert = await until(() => target.querySelector('[data-live-media="webcam"] [role="alert"]'), 'play error');
    expect(alert.textContent).toContain('Autoplay blocked');
    expect(stopSecond).toHaveBeenCalledTimes(1);

    play1.reject(new Error('Stale play failure'));
    await sleep(10);
    expect(stopFirst).toHaveBeenCalled();
    expect(stopSecond).toHaveBeenCalledTimes(1);
  });

  it('auto-pauses live webcam on inference failure without retrying and starts streaming once models finish loading', async () => {
    mockWebcam({ withCanvas: true });
    const api = new MockApi('normal', 0);
    const origModels = api.models.bind(api);
    const modelsGate = makeDeferred<Awaited<ReturnType<typeof api.models>>>();
    api.models = () => modelsGate.promise;
    const predictSpy = vi.spyOn(api, 'predict').mockRejectedValue(new Error('server offline'));

    const { target } = mountPg({ api });
    click(await until(() => findBtn(target, 'Live camera'), 'Live camera button'));
    setupVideoElement(target.querySelector<HTMLVideoElement>('video.media-decoder')!, { width: 320, height: 240 });
    await until(() => target.querySelector('[data-live-media="webcam"] .live-hud'), 'LIVE HUD while models load');
    expect(predictSpy).toHaveBeenCalledTimes(0);

    modelsGate.resolve(await origModels());
    await until(() => predictSpy.mock.calls.length === 1, 'first webcam prediction');
    const hud = await until(() => {
      const el = target.querySelector('[data-live-media="webcam"] .live-hud');
      return el?.textContent?.includes('PAUSED') ? el : null;
    }, 'webcam auto-paused');
    expect(hud.textContent).toContain('PAUSED');
    await sleep(120);
    expect(predictSpy).toHaveBeenCalledTimes(1);
  });

  it('loads a local video file, steps frames, gates exports while predicting, previews Auto-off scrubs without hijacking Space, and revokes URLs on Clear', async () => {
    const media = mockVideoMedia();
    const firstPred = makeDeferred<Awaited<ReturnType<MockApi['predict']>>>();
    const secondPred = makeDeferred<Awaited<ReturnType<MockApi['predict']>>>();
    let call = 0;
    const predOf = (modelId: string) => makePred([makeBox(0, 'circle', 0.91, 20, 20, 120, 120)], { model_id: modelId, image: { width: 640, height: 360 } });
    const { target, predictSpy } = mountPg({
      predict: (_input, opts) => (++call === 1 ? firstPred.promise : call === 2 ? secondPred.promise : Promise.resolve(predOf(opts.model_id))),
    });

    const { bar, decoder, vid } = await loadLocalVideo(target, new File(['video-bytes'], 'warehouse.mp4', { type: 'video/mp4' }), { width: 640, height: 360, duration: 10 });
    await until(() => predictSpy.mock.calls.length === 1, 'initial video frame prediction');
    expect(bar.textContent).toContain('0:00.0 / 0:10.0');
    expect(target.querySelector('button[aria-label="Export annotated PNG"]')).toBeNull();

    firstPred.resolve(predOf('m_hard_s'));
    await until(() => target.querySelector('button[aria-label="Export annotated PNG"]'), 'Export PNG enabled');
    expect(target.querySelector('button[aria-label="Export detections JSON"]')).not.toBeNull();

    const stepFwd = bar.querySelector<HTMLButtonElement>('button[aria-label="Step forward 1 frame"]')!;
    click(stepFwd);
    vid.fire('seeked');
    await until(() => predictSpy.mock.calls.length === 2, 'stepped video frame prediction');
    expect(decoder.currentTime).toBeGreaterThan(0);
    expect(target.querySelector('button[aria-label="Export annotated PNG"]')).toBeNull();

    secondPred.resolve(predOf('m_hard_s'));
    await until(() => target.querySelector('button[aria-label="Export annotated PNG"]'), 'Export PNG enabled after stepped frame');
    expect(target.querySelector('button[aria-label="Export detections JSON"]')).not.toBeNull();

    const autoSwitch = bar.querySelector<HTMLInputElement>('input[role="switch"]')!;
    const spaceEv = new KeyboardEvent('keydown', { key: ' ', bubbles: true, cancelable: true });
    autoSwitch.dispatchEvent(spaceEv);
    expect(spaceEv.defaultPrevented).toBe(false);
    click(autoSwitch);
    expect(autoSwitch.checked).toBe(false);

    click(stepFwd);
    vid.fire('seeked');
    flushSync();
    const hud = await until(() => target.querySelector('[data-live-media="video"] .live-hud'), 'video PREVIEW HUD');
    expect(hud.textContent).toContain('PREVIEW');
    expect(predictSpy).toHaveBeenCalledTimes(2);

    click(target.querySelector<HTMLButtonElement>('button[aria-label="Clear image"]')!);
    expect(target.querySelector('[data-media-bar="video"]')).toBeNull();
    expect(media.revokeSpy).toHaveBeenCalled();
  });

  it('probes 10 fps WebM frame timing, restores focus after seek/detect, and cancels focus restoration on background click or clip replace', async () => {
    mockVideoMedia();
    const emptyPred = makePred([], { model_id: 'm_hard_s', image: { width: 320, height: 180 }, device: 'cpu' });
    const { target, api } = mountPg({ predict: async () => emptyPred });
    const { bar, decoder, videoInput, vid } = await loadLocalVideo(target, new File([WEBM_10FPS], 'ten-fps.webm', { type: 'video/webm' }), { width: 320, height: 180, duration: 1.1 });
    await until(() => bar.textContent?.includes('f 1 / 11'), '10 fps frame count f 1 / 11');

    click(bar.querySelector<HTMLInputElement>('input[role="switch"]')!);
    const stepFwdBtn = bar.querySelector<HTMLButtonElement>('button[aria-label="Step forward 1 frame"]')!;
    const stepBackBtn = bar.querySelector<HTMLButtonElement>('button[aria-label="Step back 1 frame"]')!;
    click(stepFwdBtn);
    expect(decoder.currentTime).toBeCloseTo(0.102, 3);
    vid.fire('seeked');
    flushSync();
    expect(bar.textContent).toContain('f 2 / 11');

    click(stepBackBtn);
    expect(decoder.currentTime).toBe(0);
    vid.fire('seeked');
    flushSync();
    expect(bar.textContent).toContain('f 1 / 11');

    // Boundary no-op -1f at t=0 does not arm focus restoration.
    stepBackBtn.focus();
    click(stepBackBtn);
    expect(stepBackBtn.disabled).toBe(false);
    document.body.focus();
    expect(document.activeElement).toBe(document.body);

    // +1f and Detect frame restore focus after seeked / predict settle.
    stepFwdBtn.focus();
    click(stepFwdBtn);
    expect(stepFwdBtn.disabled).toBe(true);
    document.body.focus();
    vid.fire('seeked');
    await until(() => document.activeElement === stepFwdBtn, 'focus restored to +1f');

    const detectGate = makeDeferred<Awaited<ReturnType<typeof api.predict>>>();
    let detectStarted = false;
    vi.spyOn(api, 'predict').mockImplementation(() => ((detectStarted = true), detectGate.promise));
    const detectBtn = bar.querySelector<HTMLButtonElement>('button[data-video-action="detect"]')!;
    detectBtn.focus();
    detectBtn.click();
    await until(() => detectBtn.disabled && detectStarted, 'detect disabled while predicting');
    document.body.focus();
    detectGate.resolve(emptyPred);
    await until(() => document.activeElement === detectBtn, 'focus restored to Detect frame');

    // Background click or clip replacement cancels pending focus restoration.
    stepFwdBtn.focus();
    click(stepFwdBtn);
    document.body.focus();
    document.body.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));
    vid.fire('seeked');
    flushSync();
    await Promise.resolve();
    expect(document.activeElement).toBe(document.body);

    stepBackBtn.focus();
    click(stepBackBtn);
    expect(stepBackBtn.disabled).toBe(true);
    document.body.focus();
    selectFiles(videoInput, [new File([WEBM_10FPS], 'ten-fps-2.webm', { type: 'video/webm' })]);
    vid.fire('loadedmetadata');
    vid.fire('loadeddata');
    flushSync();
    await Promise.resolve();
    expect(document.activeElement).toBe(document.body);
  });

  it('hides stale Compare classDiff summary and Compare JSON copy after an Auto-off manual video seek', async () => {
    mockVideoMedia();
    const { target, predictSpy } = mountPg({
      path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n',
      predict: async (_input, opts) => {
        const modelId = opts?.model_id ?? 'm_hard_s';
        return makePred([makeBox(0, modelId === 'm_hard_s' ? 'circle' : 'square', 0.9, 10, 10, 60, 60)], { model_id: modelId, image: { width: 320, height: 180 } });
      },
    });
    const { bar, vid } = await loadLocalVideo(target, new File(['video-bytes'], 'compare-seek.mp4', { type: 'video/mp4' }), { width: 320, height: 180, duration: 5 });
    await until(() => predictSpy.mock.calls.length >= 2 && target.querySelector('[data-class-diff]'), 'initial compare');
    expect(target.querySelector('#pg-compare-summary')).not.toBeNull();
    expect(target.querySelector('.copy-json')).not.toBeNull();

    const autoSwitch = bar.querySelector<HTMLInputElement>('input[role="switch"]')!;
    click(autoSwitch);
    expect(autoSwitch.checked).toBe(false);

    const callsBefore = predictSpy.mock.calls.length;
    const detectBtn = bar.querySelector<HTMLButtonElement>('button[data-video-action="detect"]')!;
    click(bar.querySelector<HTMLButtonElement>('button[aria-label="Step forward 1 frame"]')!);
    expect(detectBtn.disabled).toBe(true);
    expect(target.querySelector('#pg-panel .placeholder')?.textContent).toBe('Preview frame not yet detected.');
    expect(target.querySelector('.vb-facts, .vfoot')?.textContent).toContain('Preview frame — not yet detected');

    vid.fire('seeked');
    flushSync();
    expect([predictSpy.mock.calls.length, detectBtn.disabled]).toEqual([callsBefore, false]);
    expect([target.querySelector('[data-class-diff]'), target.querySelector('.copy-json'), target.querySelector('.tbar')]).toEqual([null, null, null]);
    expect(target.querySelectorAll('#pg-panel tbody tr')).toHaveLength(0);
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
    expect(target.querySelectorAll('#pg-panel tbody tr')).toHaveLength(0);
    expect(target.querySelector('#pg-panel .placeholder')?.textContent).toContain('click Detect frame');

    vid.fire('error');
    flushSync();
    expect(target.querySelector('#pg-panel .placeholder')?.textContent ?? '').not.toContain('Detect frame');
    const errFacts = target.querySelector('.vb-facts, .vfoot')?.textContent ?? '';
    expect(errFacts).toContain('Video unavailable');
    expect(errFacts).not.toContain('Waiting for a model');
  });
});
