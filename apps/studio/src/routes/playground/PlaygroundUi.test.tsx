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
import PerClassThresholds from './PerClassThresholds';
import { useWasmAvailability } from './playgroundState';
import type { RunOn } from './predict';
import { MoreBody, RailThresholds, SidePanels } from './Rail';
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

const pg = () => <Playground />;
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
      {...makeImagePanelProps()} pred={over.pred ?? null}
      sheetShown={moreOpen.get()} tablet={over.tablet ?? false} phone={over.phone ?? false}
      iou={over.iou} result={over.result ?? null} maxDet={over.maxDet ?? 100}
      bind:moreBtn={moreBtn} closeSheet={() => moreOpen.set(false)} bind:moreOpen={moreOpen}
      sheetTitle={over.sheetTitle} bind:sheetEl={sheetEl}
      resetButton={() => <button type="button">Reset</button>} moreBody={() => <button type="button" id="inside-pop">Inside</button>}
    />
  ));
  return { target: view.container, moreOpen, outsideBtn, modalInput };
}

afterEach(() => { vi.useRealTimers(); cleanupPlayground(); vi.unstubAllGlobals(); document.body.innerHTML = ''; });

describe('JsonView', () => {
  it('renders syntax-highlighted lines via DocumentFragment and updates on value change', () => {
    const { host, val } = mountJson({ ok: true, count: 3, name: 'cat', detections: [{ class: 'cat', score: 0.9 }, { class: 'dog', score: 0.8 }] }, { label: 'Prediction as JSON' });
    expect([q(host, 'pre').getAttribute('aria-label'), qa(host, 'code .ln').length > 1, ['.key', '.lit', '.num', '.str'].map((s) => host.querySelector(`code ${s}`)?.textContent)]).toEqual(['Prediction as JSON', true, ['"ok"', 'true', '3', '"cat"']]);
    val.set({ empty: null }); flush();
    expect([['.key', '.lit'].map((s) => host.querySelector(`code ${s}`)?.textContent), host.querySelector('code .str')]).toEqual([['"empty"', 'null'], null]);
  });

  it('copies formatted JSON with timer reset on re-click, downloads Blob with delayed revoke, and tracks scroll overflow edges', async () => {
    vi.useFakeTimers();
    const writeText = mockClipboard(), dl = mockDownloads('blob:mock-json-');
    const { host, val } = mountJson({ a: 1, wide: 'x'.repeat(200) }, { filename: 'sample.json' });
    const copyBtn = btn(host, 'Copy');
    copyBtn.click(); await Promise.resolve(); flush();
    expect([writeText.mock.calls.length, (writeText.mock.calls[0]![0] as string).includes('"a": 1'), copyBtn.textContent?.includes('Copied')]).toEqual([1, true, true]);

    vi.advanceTimersByTime(1200); copyBtn.click(); await Promise.resolve(); vi.advanceTimersByTime(600); flush();
    expect(copyBtn.textContent).toContain('Copied');
    vi.advanceTimersByTime(1100); flush();
    expect([copyBtn.textContent?.includes('Copy'), copyBtn.textContent?.includes('Copied')]).toEqual([true, false]);

    q<HTMLButtonElement>(host, 'button[aria-label="Download JSON"]').click();
    expect([dl.createUrl.mock.calls.length, dl.blobs[0] instanceof Blob, dl.blobs[0]!.type, dl.revokeUrl.mock.calls.length]).toEqual([1, true, 'application/json', 0]);
    expect(dl.downloads[0]).toMatchObject({ href: expect.stringContaining('blob:mock-json-1'), filename: 'sample.json' });
    vi.advanceTimersByTime(1000); expect(dl.revokeUrl).toHaveBeenCalledWith('blob:mock-json-1');

    const pre = q(host, 'pre');
    let m = { scrollLeft: 0, scrollWidth: 500, clientWidth: 200, scrollTop: 0, scrollHeight: 600, clientHeight: 200 };
    for (const k of Object.keys(m) as (keyof typeof m)[]) Object.defineProperty(pre, k, { get: () => m[k], configurable: true });
    const edges = () => ['moreX', 'moreXStart', 'moreY'].map((k) => k in pre.dataset);

    val.set({ wide: 'y'.repeat(200) }); flush(); expect(edges()).toEqual([true, false, true]);
    m = { ...m, scrollLeft: 40, scrollTop: 400 }; pre.dispatchEvent(new Event('scroll')); expect(edges()).toEqual([true, true, false]);
    m = { ...m, scrollLeft: 300 }; pre.dispatchEvent(new Event('scroll')); expect(edges()).toEqual([false, true, false]);
    m = { scrollLeft: 0, scrollWidth: 180, clientWidth: 200, scrollTop: 0, scrollHeight: 100, clientHeight: 200 };
    val.set({ ok: 1 }); flush(); expect(edges()).toEqual([false, false, false]);
  });
});

describe('ImagePanel sheet focus, backend switches, and viewport transitions', () => {
  it.each([
    { name: 'tablet popover', tablet: true, phone: false, sheetTitle: 'More settings', selector: '#pg-more', checkTap: false },
    { name: 'phone Thresholds sheet', tablet: false, phone: true, sheetTitle: 'Thresholds', selector: '#pg-more.sheet', checkTap: true, pred: makePred([], { image: { width: 100, height: 100 }, device: 'cpu' }), maxDet: 1, iou: 0.65, result: { boxes: [], ms: 0.1 } },
  ])('keeps $name open for modal dialog & trigger, closes on outside Tab without stealing focus', (cfg) => {
    const { target, moreOpen, outsideBtn, modalInput } = mountImagePanel(cfg);
    const panel = q(target, cfg.selector), trigger = q<HTMLButtonElement>(target, '.more-btn button');
    expect(panel).not.toBeNull();
    if (cfg.checkTap) expect(target.querySelector('.vfoot .tap')).toBeNull();
    for (const relatedTarget of [modalInput, trigger]) { panel.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget })); flush(); expect(moreOpen.get()).toBe(true); }
    const focusSpy = vi.spyOn(trigger, 'focus');
    (cfg.tablet ? trigger : panel).dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: outsideBtn })); flush();
    expect([moreOpen.get(), focusSpy.mock.calls.length]).toEqual([false, 0]);
    if (cfg.tablet) { moreOpen.set(true); flush(); q(target, '#pg-more').dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: outsideBtn })); flush(); expect(moreOpen.get()).toBe(false); }
  });

  it('clears stale server boxes, timing, and hidden class filters across missing-weights backend and model switches', async () => {
    const api = new MockApi('normal', 0); api.imageUrl = async () => 'data:,';
    api.predictInPage = async () => { throw new ApiError(501, 'not_implemented', 'This server cannot send weights.'); };
    const { target } = await openPlaygroundSample(pg, { api, path: '#/playground?model=m_hard_s' });
    clickTab(target, 'Classes'); click(q<HTMLButtonElement>(target, '#pg-panel button[aria-pressed="true"]'));
    expect(target.querySelector('.vb-facts')?.textContent).toContain('1 class hidden');

    await chooseRunOn(target, 'CPU'); await until(() => target.textContent?.includes('Choose .folo file'), 'weights missing notice');
    expect([target.querySelector('#pg-panel tbody tr'), target.querySelector('.vb-facts, .vfoot')?.textContent?.includes('Waiting for the model file'), target.querySelector('section[aria-labelledby="pg-timing"]')?.textContent?.includes('Timing appears after a run.')]).toEqual([null, true, true]);

    const select = q<HTMLSelectElement>(target, 'select[aria-label="Model"]');
    setInput(select, [...select.options].find((o) => o.value && o.value !== 'm_hard_s')!.value, 'change');
    await chooseRunOn(target, 'Server'); await until(() => target.querySelector('#pg-panel button[aria-pressed]'), 'model B classes');
    expect(target.querySelector('.vb-facts')?.textContent).not.toContain('hidden');
  });

  it('keeps phone model setup available without putting it ahead of every A/B result and resets narrow sheets across breakpoints', async () => {
    const { target, view } = mountPlaygroundView(pg, { path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n' });
    setViewportWidth(390);
    const panel = () => q<HTMLElement>(target, '#compare-models'), sample = await until(() => target.querySelector<HTMLButtonElement>('button.sample'), 'sample');
    expect(panel().hidden).toBe(false); click(sample);
    const toggle = await until(() => target.querySelector<HTMLButtonElement>('button[aria-controls="compare-models"]'), 'comparison setup');
    expect([panel().hidden, toggle.getAttribute('aria-expanded')]).toEqual([true, 'false']);
    click(toggle); expect([panel().hidden, toggle.getAttribute('aria-expanded')]).toEqual([false, 'true']);
    const names = () => [...target.querySelectorAll('.pane-model')].map((el) => el.textContent), before = names();
    expect(before).toHaveLength(2);
    click(q<HTMLButtonElement>(panel(), 'button[aria-label="Swap Model A and Model B"]')); expect(names()).toEqual(before.reverse());
    click(toggle); expect(panel().hidden).toBe(true);
    await until(() => target.querySelector('#pg-panel tbody tr'), 'updated detections');
    setViewportWidth(800); await until(() => !panel().hidden, 'tablet pickers');
    expect(target.querySelector('button[aria-controls="compare-models"]')).toBeNull();
    view.unmount(); cleanupPlayground();

    setViewportWidth(1280);
    const { target: t2 } = mountPlaygroundView(pg, { path: '#/playground?model=m_hard_s' });
    await until(() => t2.querySelector('aside.rail'), 'initial desktop rail');
    setViewportWidth(390); await until(() => !t2.querySelector('aside.rail'), 'phone layout');
    (await until(() => t2.querySelector<HTMLButtonElement>('button.sample'), 'sample')).click();
    await until(() => t2.querySelector('#pg-panel tbody tr'), 'detections');
    btn(t2, 'Thresholds', '.more-btn button').click();
    const sheet = await until(() => t2.querySelector<HTMLElement>('#pg-more.sheet'), 'phone sheet open');
    const closeBtn = q<HTMLButtonElement>(sheet, 'button[aria-label="Close thresholds"]');
    closeBtn.focus(); expect(document.activeElement).toBe(closeBtn);

    setViewportWidth(800);
    const pop = await until(() => t2.querySelector<HTMLElement>('#pg-more.pop'), 'tablet popover');
    expect([pop !== sheet, document.activeElement === pop]).toEqual([true, true]);
    setViewportWidth(390);
    const sheetAgain = await until(() => t2.querySelector<HTMLElement>('#pg-more.sheet'), 'phone sheet again');
    expect([sheetAgain !== pop, document.activeElement === sheetAgain]).toEqual([true, true]);
    setViewportWidth(1280); await until(() => t2.querySelector('aside.rail'), 'desktop rail'); expect(t2.querySelector('#pg-more')).toBeNull();
    setViewportWidth(390); await until(() => !t2.querySelector('aside.rail'), 'phone layout again'); expect(t2.querySelector('#pg-more')).toBeNull();
  });
});

describe('ZoomStage, confidence summary, quick JSON copy, and deep-link recovery', () => {
  it('clamps pan, anchors zoom around cursor, pans without triggering clicks, and resets on dblclick & resetKey change', () => {
    expect([clampPan(50, 400, 1), clampPan(500, 400, 2), clampPan(-500, 400, 2)]).toEqual([0, 200, -200]);
    const z2 = zoomToward({ z: 1, tx: 0, ty: 0 }, 2, 300, 150, 400, 300);
    expect([z2, zoomToward(z2, 0.5, 200, 150, 400, 300)]).toEqual([{ z: 2, tx: -100, ty: 0 }, { z: 1, tx: 0, ty: 0 }]);
    expect(zoomToward({ z: 2, tx: 400, ty: 0 }, 1.5, 200, 150, 400, 300)).toMatchObject({ z: 3, tx: 300 });

    const key = signal<string | null>('img-1'), clicked = vi.fn();
    const { container: target } = mountView(() => <ZoomStage resetKey={key.get()}><div class="inner-box" onclick={clicked}>Box</div></ZoomStage>);
    const stage = q(target, '.zoom-stage'), canvas = q(target, '.zoom-canvas'), box = q(target, '.inner-box');
    vi.spyOn(stage, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 400, height: 300, right: 400, bottom: 300, x: 0, y: 0, toJSON: () => ({}) });
    const zoomIn = q<HTMLButtonElement>(target, 'button[aria-label="Zoom in"]'), resetBtn = q<HTMLButtonElement>(target, 'button[aria-label="Reset zoom"]'), pctBtn = q<HTMLButtonElement>(target, '.zoom-pct');
    expect([pctBtn.textContent?.trim(), resetBtn.disabled]).toEqual(['Fit', true]);

    click(zoomIn);
    expect([pctBtn.textContent?.trim(), resetBtn.disabled, stage.classList.contains('zoomed'), canvas.style.transform.includes('scale(1.5)')]).toEqual(['150%', false, true, true]);
    stage.focus();
    const arrow = (k: string, shiftKey = false) => { const ev = new KeyboardEvent('keydown', { key: k, shiftKey, bubbles: true, cancelable: true }); stage.dispatchEvent(ev); flush(); return ev.defaultPrevented; };
    expect([stage.tabIndex, arrow('ArrowRight'), arrow('ArrowDown', true), canvas.style.transform.includes('translate(-32px, -75px)'), arrow('Home'), canvas.style.transform.includes('translate(0px, 0px)')]).toEqual([0, true, true, true, true, true]);

    const ptr = (el: EventTarget, type: string, pointerId: number, clientX: number, clientY: number, buttons = 0) =>
      el.dispatchEvent(new PointerEvent(type, { bubbles: true, button: 0, buttons, pointerId, clientX, clientY }));
    ptr(box, 'pointerdown', 1, 100, 100); ptr(box, 'pointerup', 1, 101, 100); box.click(); expect(clicked).toHaveBeenCalledTimes(1);

    ptr(box, 'pointerdown', 2, 100, 100); ptr(box, 'pointermove', 2, 140, 120, 1); flush();
    expect([stage.classList.contains('panning'), canvas.style.transform.includes('translate(40px, 20px)')]).toEqual([true, true]);
    ptr(box, 'pointerup', 2, 140, 120); click(box); expect(clicked).toHaveBeenCalledTimes(1);

    ptr(stage, 'pointerdown', 3, 100, 100); ptr(window, 'pointerup', 3, 500, 500); ptr(stage, 'pointermove', 3, 160, 160, 0); flush();
    expect(stage.classList.contains('panning')).toBe(false);

    stage.dispatchEvent(new MouseEvent('dblclick', { bubbles: true, clientX: 200, clientY: 150 })); flush();
    expect([pctBtn.textContent?.trim(), stage.classList.contains('zoomed'), stage.classList.contains('clip'), canvas.style.transform, arrow('ArrowRight'), stage.hasAttribute('tabindex')]).toEqual(['Fit', false, true, '', false, false]);
    canvas.dispatchEvent(Object.defineProperty(new Event('transitionend', { bubbles: true }), 'propertyName', { value: 'transform' })); flush();
    expect(stage.classList.contains('clip')).toBe(false);

    stage.dispatchEvent(new MouseEvent('dblclick', { bubbles: true, clientX: 200, clientY: 150 })); flush(); expect(pctBtn.textContent?.trim()).toBe('200%');
    stage.dispatchEvent(new WheelEvent('wheel', { bubbles: true, cancelable: true, deltaY: -120, clientX: 200, clientY: 150 })); flush();
    expect(Number.parseInt(pctBtn.textContent ?? '0', 10)).toBeGreaterThan(200);
    key.set('img-2'); flush();
    expect([pctBtn.textContent?.trim(), stage.classList.contains('zoomed'), stage.classList.contains('clip')]).toEqual(['Fit', false, false]);
  });

  it('shows confidence summary, preserves selection on zoom, copies filtered/unfiltered JSON, and announces clipboard failures', async () => {
    const writeText = mockClipboard();
    const { target } = await openPlaygroundSample(pg, { path: '#/playground?model=m_shapes_s', predict: async (_input, opts) => makePred(THREE_BOXES, { model_id: opts.model_id }) });
    await until(() => qa(target, '#pg-panel tbody tr').length === 3, 'three detections');
    const summary = q(target, '.conf-summary').textContent!;
    expect([summary.includes('3 detections'), summary.includes('0.64'), summary.includes('0.35–0.92'), Boolean(target.querySelector('.zoom-stage + .zoom-tools .zoom-hud'))]).toEqual([true, true, true, true]);

    const firstRow = q<HTMLTableRowElement>(target, '#pg-panel tbody tr'); click(firstRow); expect(firstRow.getAttribute('aria-selected')).toBe('true');
    const zoomIn = q<HTMLButtonElement>(target, '.zoom-hud button[aria-label="Zoom in"]');
    zoomIn.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, button: 0 })); click(zoomIn);
    expect(firstRow.getAttribute('aria-selected')).toBe('true');

    const copyBtn = q<HTMLButtonElement>(target, 'button[aria-label="Copy detections JSON"]');
    expect([copyBtn.classList.contains('square'), copyBtn.querySelector('.label')]).toEqual([true, null]);
    copyBtn.click(); await vi.waitFor(() => (flush(), expect(writeText).toHaveBeenCalledTimes(1)));
    const parsed = JSON.parse(writeText.mock.calls[0]![0]) as { model_id: string; boxes: { score: number }[] };
    expect([parsed.model_id, parsed.boxes.map((b) => b.score)]).toEqual(['m_shapes_s', [0.92, 0.64, 0.35]]);
    const status = await until(() => qa(target, '[role="status"]').find((el) => el.textContent?.includes('Copied 3 detections as JSON')), 'aria-live copy status');
    expect([status.getAttribute('aria-live'), Boolean(target.querySelector('button[aria-label="Copied detections JSON"]'))]).toEqual(['polite', true]);

    click(q<HTMLButtonElement>(target, '#pg-classes')); click(btn(target, 'circle', '#pg-panel button')); click(q<HTMLButtonElement>(target, '#pg-json'));
    const jsonText = target.querySelector('#pg-panel pre, #pg-panel code')?.textContent ?? '';
    expect([jsonText.includes('"hidden_classes"'), jsonText.includes('"square"'), jsonText.includes('"name": "circle"')]).toEqual([true, true, false]);

    writeText.mockClear();
    const getCopy = () => q<HTMLButtonElement>(target, 'button[aria-label="Copy detections JSON"], button[aria-label="Copied detections JSON"]');
    getCopy().click(); await vi.waitFor(() => (flush(), expect(writeText).toHaveBeenCalledTimes(1)));
    const filtered = JSON.parse(writeText.mock.calls[0]![0]) as { boxes: { name: string }[]; filter: { hidden_classes?: string[] } };
    expect([filtered.boxes.map((b) => b.name), filtered.filter.hidden_classes]).toEqual([['square'], ['circle']]);
    await until(() => qa(target, '[role="status"]').find((el) => el.textContent?.includes('Copied 1 detection as JSON')), 'filtered copy status');

    writeText.mockRejectedValueOnce(new Error('blocked')); getCopy().click();
    await until(() => qa(target, '[role="status"]').find((el) => el.textContent?.includes('Could not copy detections JSON')), 'clipboard failure status');
  });

  it('recovers from Image unavailable errors, preserves deep links on model fallback, respects router.holdWhile, and handles 503/404 deep-link failures', async () => {
    let urlAttempt = 0;
    const s0 = await openPlaygroundSample(pg, {
      path: '#/playground?model=m_shapes_s', waitForRows: false,
      imageUrl: async (_ds, _img, thumb) => (thumb !== undefined ? 'data:,' : ++urlAttempt === 1 ? Promise.reject(new Error('404 not found')) : 'https://example.test/img.jpg'),
    });
    const errOverlay = await until(() => s0.target.querySelector<HTMLElement>('.image-failed'), 'image unavailable');
    expect([errOverlay.textContent?.includes('Image unavailable'), qa(s0.target, '[data-box]').length, s0.target.querySelector('.zoom-stage, .zoom-hud')]).toEqual([true, 0, null]);
    q<HTMLButtonElement>(errOverlay, 'button').click();
    const img = await until(() => s0.target.querySelector<HTMLImageElement>('.stage img'), 'recovered img');
    expect([img.getAttribute('src'), s0.target.querySelector('.image-failed')]).toEqual(['https://example.test/img.jpg?retry=1', null]);
    img.dispatchEvent(new Event('error'));
    q<HTMLButtonElement>(await until(() => s0.target.querySelector<HTMLElement>('.image-failed'), 'img error overlay'), 'button').click();
    expect((await until(() => s0.target.querySelector<HTMLImageElement>('.stage img'), 'retry 2')).getAttribute('src')).toBe('https://example.test/img.jpg?retry=2');
    s0.view.unmount();

    const api = new MockApi('normal', 0); api.imageUrl = async () => 'data:,';
    const { ds, images: [firstImg, secondImg] } = await firstDatasetImages(api, 2), origDataset = api.dataset.bind(api);
    let gate = makeDeferred(); api.dataset = async (id: string) => (await gate.promise, origDataset(id));

    const s1 = mountPlaygroundView(pg, { api, path: `#/playground?model=m_vanished&dataset=${ds.id}&image=${firstImg!.id}&split=val&at=0` });
    await until(() => router.route.query.get('model') && router.route.query.get('model') !== 'm_vanished', 'fallback 1');
    expect([router.route.query.get('dataset'), router.route.query.get('image')]).toEqual([ds.id, firstImg!.id]);
    gate.resolve(); await until(() => s1.target.querySelector('.stage img'), 'linked image loaded');

    gate = makeDeferred();
    router.go(`/playground?model=m_vanished_2&dataset=${ds.id}&image=${secondImg!.id}&split=val&at=1&conf=0.6`, { replace: true });
    await until(() => router.route.query.get('model') && router.route.query.get('model') !== 'm_vanished_2', 'fallback 2');
    expect([router.route.query.get('dataset'), router.route.query.get('image'), router.route.query.get('conf')]).toEqual([ds.id, secondImg!.id, '0.6']);
    gate.resolve(); await until(() => s1.target.querySelector('.stage img')?.getAttribute('alt')?.includes(secondImg!.file), 'second linked image');

    setInput(await until(() => s1.target.querySelector<HTMLInputElement>('.slider input[type="range"]'), 'slider'), '0.30');
    const release = router.holdWhile((to) => to.name === 'settings');
    try { router.go('/settings'); flush(); expect([router.location.path, router.route.name]).toEqual(['/settings', 'playground']); await waitUrlSettled(); expect(router.location.path).toBe('/settings'); }
    finally { release(); }
    s1.view.unmount();

    const api2 = new MockApi('normal', 0); api2.imageUrl = async () => 'data:,';
    const origImages = api2.datasetImages.bind(api2); let failKind: '503' | '404' | null = '503';
    api2.datasetImages = async (id, params) => {
      if (params?.limit === 1 && failKind === '503') throw new ApiError(503, 'unavailable', 'server busy');
      if (params?.limit === 1 && failKind === '404') throw new ApiError(404, 'not_found', 'missing dataset');
      return origImages(id, params);
    };
    const deep = `/playground?model=m_hard_s&dataset=${ds.id}&image=${firstImg!.id}&split=val&at=0`;
    mountPlaygroundView(pg, { api: api2, path: `#${deep}&conf=0.7` });
    await until(() => toast.items.some((t) => t.title.includes('could not be loaded')), '503 toast'); await waitUrlSettled();
    expect(Object.fromEntries(router.location.query)).toMatchObject({ dataset: ds.id, image: firstImg!.id, split: 'val', at: '0', conf: '0.7' });

    router.go('/playground?model=m_hard_s', { replace: true }); await waitUrlSettled();
    expect([router.location.query.get('dataset'), router.location.query.get('image')]).toEqual([null, null]);

    clearToasts(); failKind = '404'; router.go(deep, { replace: true });
    await until(() => toast.items.some((t) => t.title.includes('could not be loaded')), '404 toast'); await waitUrlSettled();
    expect([router.location.query.get('dataset'), router.location.query.get('image')]).toEqual([null, null]);

    clearToasts();
    const late = makeDeferred<Awaited<ReturnType<MockApi['datasetImages']>>>(); let started = false;
    api2.datasetImages = (id, params) => (params?.limit === 1 ? ((started = true), late.promise) : origImages(id, params));
    router.go(deep, { replace: true }); await until(() => started, 'pending lookup');
    router.go('/playground?model=m_hard_s', { replace: true }); flush();
    late.reject(new ApiError(503, 'unavailable', 'late 503')); await waitUrlSettled();
    expect([router.location.query.get('dataset'), router.location.query.get('image'), toast.items]).toEqual([null, null, []]);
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
      isPredicting: () => false, isInferenceBlocked: () => false, hasValidResult: () => !!pred.peek(), lastLatencyMs: () => 5, onTrackReset: () => tracking?.reset(),
    });
    media.videoEl.set(fakeVideo);
    const isUnsynced = () => media.mode.get() === 'video' && !media.frameSynced.get();
    tracking = useTracking(makeTrackingInput({
      engine, mediaMode: () => media.mode.get(), mediaKey: () => `${media.mode.get()}:${media.sessionSeq.get()}`,
      frameKey: () => (media.mode.get() === 'none' ? null : `${media.mode.get()}:${media.sessionSeq.get()}:${media.frameSeq.get()}`),
      frameMeta: () => media.lastFrameMeta.get(), pred: () => pred.get(),
      predMatchesFrame: () => { const s = sourceKey.get(); return !!s && !isUnsynced() && !media.seeking.get() && !media.awaitingCapture.get() && !!media.lastFrameMeta.get() && predSourceKey.get() === s; },
    }));
    return <div />;
  });
  return { media, tracking, pred, fakeVideo, vid, spy: wasm.spy, videoEv: { currentTarget: fakeVideo } as unknown as Event & { currentTarget: HTMLVideoElement }, getFrames: () => frameSeqCounter };
}

interface Shot { timestamp: number; rotation?: number; flip?: boolean; displayWidth?: number; displayHeight?: number }
/** A browser whose camera pictures carry `shot()`'s values. It throws where `shot()` does. */
function stubVideoFrame(shot: () => Shot) {
  const count = { opened: 0, closed: 0 };
  vi.stubGlobal('VideoFrame', class { displayWidth = 320; displayHeight = 180; constructor() { Object.assign(this, shot()); count.opened++; } close() { count.closed++; } });
  return count;
}

it('draws the camera picture that it has the time of, and the video when the browser has none that fits', async () => {
  const { ctx } = mockVideoMedia(), video = document.createElement('video'), draw = vi.mocked(ctx.drawImage) as ReturnType<typeof vi.fn>; setupVideoElement(video, { width: 320, height: 180 });
  const capture = async (camera = true) => { draw.mockClear(); const { cameraMs } = await captureVideoFrame(video, { camera }); return [draw.mock.lastCall![0] === video ? 'video' : 'frame', draw.mock.calls.length, cameraMs]; };
  vi.stubGlobal('VideoFrame', undefined); expect(await capture()).toEqual(['video', 1, null]);
  let shot = (): Shot => ({ timestamp: 0 }); const count = stubVideoFrame(() => shot());
  expect(await capture()).toEqual(['video', 1, null]); // No time yet, or Firefox in the first second.
  shot = () => ({ timestamp: 5_033_333, rotation: 0, flip: false }); expect(await capture()).toEqual(['frame', 1, 5033.333]);
  expect([await capture(false), count]).toEqual([['video', 1, null], { opened: 2, closed: 2 }]); // A video file has its own time.
  video.currentTime = 3.7; shot = () => ({ timestamp: 3 }); expect(await capture()).toEqual(['video', 1, null]); // Firefox gives whole seconds as microseconds.
  shot = () => ({ timestamp: 4 }); expect(await capture()).toEqual(['frame', 1, 0.004]); video.currentTime = 0;
  for (const odd of [{ rotation: 90 }, { flip: true }, { displayWidth: 180, displayHeight: 320 }, { timestamp: NaN }]) { shot = () => ({ timestamp: 1, ...odd }); expect([odd, await capture()]).toEqual([odd, ['video', 1, null]]); }
  expect(count).toEqual({ opened: 8, closed: 8 });
  shot = () => { throw new Error('no picture yet'); }; expect(await capture()).toEqual(['video', 1, null]);
  shot = () => ({ timestamp: 1 }); draw.mockImplementationOnce(() => { throw new Error('closed'); }); expect(await capture()).toEqual(['video', 2, null]);
  expect(count).toEqual({ opened: 9, closed: 9 });
});

/** A camera with Track IDs on and its first picture tracked. `shoot` takes the next one, so many ms later by the clock and by the camera, and returns the skipped pictures. */
async function trackCamera() {
  mockWebcam(); const h = mountVideoTrackHarness(); let clock = 1000, last = 70_000, camera: number | null = last;
  vi.spyOn(performance, 'now').mockImplementation(() => clock);
  const count = stubVideoFrame(() => { if (camera === null) throw new Error('no picture'); return { timestamp: camera * 1000 }; });
  await h.media.startWebcam(); h.media.toggleCamPause(); h.tracking.setEnabled(true); await until(() => h.spy.updates.length === 1, 'first picture tracked');
  const shoot = async (...steps: [clock: number, camera: number | null][]) => {
    const skips: number[] = [];
    for (const [clockStep, cameraStep] of steps) {
      const updates = h.spy.updates.length; clock += clockStep; last += cameraStep ?? clockStep; camera = cameraStep === null ? null : last;
      await h.media.detectCurrentFrame(); await until(() => h.spy.updates.length === updates + 1, 'next picture tracked'); skips.push(h.spy.skips.splice(0)[0] ?? 0);
    }
    return skips;
  };
  return { h, count, shoot };
}

it('counts skipped camera pictures by their own times, and by the clock where a picture has none or it does not fit', async () => {
  const { h, count, shoot } = await trackCamera();
  // Copied after 51 and 49 ms, but one and two pictures later. Then one without a camera time, and one that has it again.
  expect(await shoot([51, 33], [49, 67], [70, null], [30, 30])).toEqual([0, 1, 1, 0]);
  // The camera's time goes back, jumps ahead, starts again at 0 and goes on from there.
  expect(await shoot([100, -50], [100, 5000], [100, -75_000], [100, 67], [100, 100])).toEqual([2, 2, 2, 1, 2]);
  h.tracking.reset(); expect(await shoot([100, 100], [100, 67])).toEqual([0, 1]);
  expect(h.tracking.getObservations().map((o) => o.timestamp_ms)).toEqual([800, 900]); // Exports keep the clock since the camera's start.
  expect(count.closed).toBe(count.opened);
});

it.each<[string, [number, number | null][], number[]]>([
  ['15 pictures, 30 results per second', [[33, 0], [34, 67], [33, 0], [33, 66]], [0, 0, 0, 0]],
  ['15 pictures, 25 results per second', [[40, 0], [40, 67], [40, 67]], [0, 0, 1]],
  ['10 pictures, 30 results per second', [[33, 0], [33, 0], [34, 100], [100, 100]], [0, 0, 0, 2]],
  ['7.5 pictures, 29 results per second', [[34, 0], [35, 0], [34, 0], [35, 133]], [0, 0, 0, 0]],
  ['20 pictures, 30 results per second', [[33, 0], [34, 50], [33, 50], [33, 0], [34, 50], [33, 50]], [0, 0, 0, 0, 0, 0]],
  ['60 pictures, 20 results per second', [[50, 50], [50, 50], [50, 50], [50, 50]], [1, 0, 1, 0]],
  ['a repeat without a camera time', [[33, null], [34, -33], [33, 100]], [0, 0, 0]],
  ['25 pictures per second without a camera time', [[40, null], [40, null], [40, null], [40, null], [40, null], [40, null]], [0, 0, 0, 0, 0, 0]],
  ['a camera time that never changes', [[40, 0], [40, 0], [40, 0], [500, 0]], [0, 0, 1, 14]],
  ['results faster than steps, then a pause', [[16, 16], [17, 17], [17, 17], [16, 16], [17, 17], [17, 17], [210, 210]], [0, 0, 0, 0, 0, 0, 5]],
])('moves the tracker by the time that passed, not by results or pictures: %s', async (_, steps, skips) => {
  const { h, shoot } = await trackCamera();
  expect(await shoot(...steps)).toEqual(skips);
  // A reset forgets how far the tracker was ahead.
  await shoot([33, 0]); h.tracking.reset(); expect(await shoot([100, 100], [100, 100])).toEqual([0, 2]);
});

it.each(['success', 'failure'])('keeps the replacement encoder in flight after a stale %s', async (outcome) => {
  const callbacks: BlobCallback[] = [], jpeg = new Blob(['jpg'], { type: 'image/jpeg' });
  const { media, videoEv, getFrames } = mountVideoTrackHarness({ onToBlob: (cb) => callbacks.push(cb) });
  media.loadVideo(new File(['v'], 'clip.mp4', { type: 'video/mp4' })); media.videoEvents.onloadeddata(videoEv);
  const stale = callbacks.shift()!, replacement = media.detectCurrentFrame(), current = callbacks.shift()!;
  stale(outcome === 'success' ? jpeg : null); await tick(); flush();
  media.seekTo(0, true); // Request the same frame again while the replacement is encoding.
  expect([callbacks.length, media.awaitingCapture.get(), media.videoErr.get()]).toEqual([0, true, null]);
  current(jpeg); expect(await replacement).toBe(true);
  await until(() => callbacks.length === 1, 'queued same-frame capture'); expect(getFrames()).toBe(1);
  callbacks.shift()!(jpeg); await until(() => getFrames() === 2, 'last capture');
});

describe('Playtest R26-R28 regressions', () => {
  it('R26-R27: DatasetCurateCli width, sub-0.01 ClassList, PerClassThresholds feedback, mock Track IDs probe, 3-decimal calibrated sliders & compareMarkdown NaN', async () => {
    const ds: Dataset = { id: 'ds_1', name: 'shapes-playtest', path: 'D:/folo-build/test-tmp/playtest-r26/datasets/shapes-playtest', format: 'yolo', classes: ['circle', 'square'], created: '2026-11-27T00:00:00Z', splits: { train: 12, val: 6, test: 0 } };
    const stats: DatasetStats = { boxes: 40, empty_images: 0, broken_labels: 0, class_counts: [20, 20], box_size_hist: { edges: [0, 1], counts: [40] }, boxes_per_image_hist: { edges: [0, 2, 4], counts: [0, 18] } };
    const { container } = mountView(() => <DatasetCurateCli dataset={ds} stats={stats} activeSplit="val" />);
    click(btn(container, /^Export COCO$/, '[role="radio"]'));
    const src = readFileSync(resolve(dirname(fileURLToPath(import.meta.url)), '../dataset/DatasetCurateCli.tsx'), 'utf8');
    expect([src.includes('grid-template-columns: minmax(0, 1fr)'), src.includes('max-width: 100%'), !!container.querySelector('[data-coco-export-options]'), !!container.querySelector('button[aria-label="Copy command"]')]).toEqual([true, true, true, true]);
    expect([0.4, 0.25, 0, 0.005, 0.375, 0.0025].map(formatConfThreshold)).toEqual(['0.40', '0.25', '0.00', '0.005', '0.375', '0.0025']);
    const { container: c2 } = mountView(() => <ClassList result={{ boxes: [makeBox(0, 'circle', 0.0075, 0, 0, 10, 10)], ms: 0.1 }} counts={[[0, 1]]} pred={null} hidden={new Set()} classes={['circle']} maxCount={1} perClassConf={{ 0: 0.005 }} toggleClass={() => {}} />);
    const badge = q(c2, '[data-class-conf-override="0"]'); expect([badge.textContent?.trim(), badge.getAttribute('title')]).toEqual(['≥0.005', 'Custom confidence threshold 0.005']);

    const modelId = signal('m_shapes_a'), globalConf = signal(0.25), pcc = signal<PerClassConfMap>({});
    const { container: c3 } = mountView(() => (
      <PerClassThresholds modelId={modelId.get()} modelName="best.folo" classes={['circle', 'square', 'triangle']} globalConf={globalConf.get()} perClassConf={pcc.get()}
        onSetClassConf={(id, v) => pcc.set({ ...pcc.peek(), [id]: v })} onClearClassConf={(id) => { const n = { ...pcc.peek() }; delete n[id]; pcc.set(n); }}
        onResetAll={() => pcc.set({})} onImport={(res) => { if (res.globalConf !== null) globalConf.set(res.globalConf); pcc.set(res.perClassConf); }} />
    ));
    const hiddenFile = q<HTMLInputElement>(c3, 'input[type="file"]'); expect([hiddenFile.getAttribute('tabindex'), hiddenFile.getAttribute('aria-hidden')]).toEqual(['-1', 'true']);
    click(q<HTMLButtonElement>(c3, 'button.pc-toggle')); click(q<HTMLButtonElement>(c3, '[data-per-class-import-btn]'));
    const apply = (val: string) => { setInput(q<HTMLTextAreaElement>(c3, '[data-per-class-import] textarea'), val); click(q<HTMLButtonElement>(c3, '[data-per-class-apply]')); };
    apply('{not valid json'); expect(c3.querySelector('[data-per-class-error]')).not.toBeNull();
    setInput(q<HTMLInputElement>(c3, '[data-class-threshold-row="0"] input[type="range"]'), '0.5'); expect(c3.querySelector('[data-per-class-error]')).toBeNull();
    apply(JSON.stringify({ global: { best_conf: 0.3 }, per_class: [{ class: 0, best_conf: 0.8 }, { class: 1, best_conf: 0.4 }] }));
    expect(c3.querySelector('[data-per-class-status]')?.textContent).toBe('Applied global 0.30, 2 class overrides.');
    globalConf.set(0.45); flush(); expect(c3.querySelector('[data-per-class-status]')).toBeNull();
    click(q<HTMLButtonElement>(c3, '[data-per-class-import-btn]')); apply(JSON.stringify({ global: { best_conf: 0.3 }, per_class: [{ class: 0, best_conf: 0.8 }] }));
    expect(c3.querySelector('[data-per-class-status]')).not.toBeNull(); modelId.set('m_shapes_b'); flush(); expect(c3.querySelector('[data-per-class-status]')).toBeNull();

    hub.api = new MockApi('normal', 0); hub.mode = 'mock';
    vi.stubGlobal('fetch', vi.fn(async () => new Response('<html></html>', { status: 200, headers: { 'content-type': 'text/html' } })));
    const runOn = signal<RunOn>('server'), inMedia = signal(false); let avail!: ReturnType<typeof useWasmAvailability>;
    const d1 = createRoot((d) => ((avail = useWasmAvailability(runOn, () => inMedia.get())), d));
    flush(); expect(globalThis.fetch).not.toHaveBeenCalled(); inMedia.set(true); flush(); expect(avail.trackerBrowserOff.get()).toBeTruthy();
    await vi.waitFor(() => expect(globalThis.fetch).toHaveBeenCalled()); flush(); expect([Boolean(avail.trackerBrowserOff.get()), avail.browserOff.get()]).toEqual([true, null]); d1();
    resetWasmProbe(); vi.stubGlobal('fetch', vi.fn(async (url: string) => new Response(null, { status: 200, headers: { 'content-type': String(url).endsWith('.wasm') ? 'application/wasm' : 'text/javascript' } })));
    let avail2!: ReturnType<typeof useWasmAvailability>; const d2 = createRoot((d) => ((avail2 = useWasmAvailability(runOn, () => true)), d));
    await vi.waitFor(() => (flush(), expect(avail2.trackerBrowserOff.get()).toBeNull())); d2();

    const conf = signal(0.453), iou = signal(0.7), maxDet = signal(300);
    const check = (c: HTMLElement, expected: string) => expect([c.querySelector('output.val')?.textContent?.trim(), c.querySelector('input[type="range"]')?.getAttribute('aria-valuetext')]).toEqual([expected, expected]);
    const v1 = mountView(() => <RailThresholds bind:conf={conf} bind:iou={iou} bind:maxDet={maxDet} o2o={false} />);
    check(v1.container, '0.453'); conf.set(0.4); flush(); expect(v1.container.querySelector('output.val')?.textContent?.trim()).toBe('0.40'); v1.unmount();
    conf.set(0.384); const v2 = mountView(() => <MoreBody tablet={false} bind:conf={conf} bind:iou={iou} bind:maxDet={maxDet} toggles={() => <span />} />); check(v2.container, '0.384'); v2.unmount();
    conf.set(0.005); const v3 = mountView(() => <SidePanels source={null} result={null} counts={[]} pred={null} where="server" bind:conf={conf} resetButton={() => <span />} secondarySliders={() => <span />} displayToggles={() => <span />} showAllButton={() => <span />} classList={() => <span />} timingBody={() => <span />} />); check(v3.container, '0.005'); v3.unmount();

    vi.spyOn(router, 'go').mockImplementation((path) => (router.route = parse(`#${path}`)));
    const api = new MockApi('normal', 0), origVal = api.valModel!.bind(api);
    vi.spyOn(api, 'valModel').mockImplementation(async (body) => { const res = await origVal(body); return { ...res, thresholds: { ...res.thresholds!, global: { ...res.thresholds!.global, best_conf: 0.453 } } }; });
    const { target, view } = mountPlaygroundView(() => <ModelPage />, { api, path: '#/models/m_fast_n' });
    (await until(() => target.querySelector<HTMLButtonElement>('[data-calibrate-thresholds]'), 'calibrate')).click();
    await until(() => target.querySelector('[data-model-thresholds="calibrated"]'), 'calibrated'); click(q<HTMLButtonElement>(target, '[data-apply-playground]')); view.unmount();
    const { ds: ds1, images: [img] } = await firstDatasetImages(api, 1);
    session.set({ source: { kind: 'dataset', ds: ds1, img: img!, at: 0 }, pred: null, runOn: 'server', conf: 0.25, iou: 0.7, maxDet: 300, labels: true, scores: true, truth: false, hidden: [] });
    const { container: pgHost } = mountView(() => <Playground />);
    const qconfOut = await until(() => pgHost.querySelector('.qconf output.val'), 'pinned qconf');
    expect([qconfOut.textContent?.trim(), pgHost.querySelector('.qconf input[type="range"]')?.getAttribute('aria-valuetext')]).toEqual(['0.453', '0.453']);
    expect(qa(pgHost, 'output.val').filter((el) => el.textContent?.trim() === '0.453').length).toBeGreaterThanOrEqual(2);

    const m2 = mountPlaygroundView(() => <ModelPage />, { path: '#/models/m_fast_n' });
    (await until(() => m2.target.querySelector<HTMLButtonElement>('[data-calibrate-thresholds]'), 'calibrate')).click();
    await until(() => m2.target.querySelector('[data-model-thresholds="calibrated"]'), 'calibrated');
    hub.epoch += 1; await until(() => m2.target.querySelector('[data-model-thresholds="operating-point"]'), 'reset to operating-point');
    const bench = (await m2.api.bench('bn_3c90')) as Bench, done = (await m2.api.benchEntries('bn_3c90')).filter((e) => e.status === 'done' && e.score);
    expect(compareMarkdown(bench, [done[0] as BenchEntry, done[1] as BenchEntry], [{ key: 'score', label: 'Score', values: [70, 75], fmt: (v) => v.toFixed(1), d: 1 }], [false, false], () => new Set(), [], [{ key: 'blur', name: 'Motion blur', values: [0.8, Number.NaN] }])).toContain('| Motion blur | 80% | — | — |');
  });

  it('R28: gates BenchCompare exports/reconnect cache, webcam startup FPS, and pre-seek/mid-encode track recording', async () => {
    vi.spyOn(router, 'go').mockImplementation((path) => (router.route = parse(`#${path}`)));
    const stubResults = (api: MockApi, onFail?: () => string | null, clearFail?: () => void) => {
      const orig = api.benchResult.bind(api), pending = new Map<string, ReturnType<typeof makeDeferred<BenchResult>>>();
      const spy = vi.spyOn(api, 'benchResult').mockImplementation((_b, id) => onFail?.() === id ? (clearFail?.(), Promise.reject(new Error('transient result error'))) : (() => { const d = makeDeferred<BenchResult>(); pending.set(id, d); return d.promise; })());
      return { orig, pending, spy };
    };
    const api = new MockApi('normal', 0), origCatalog = api.benchCatalog.bind(api); let failOnceId: string | null = null;
    const r = stubResults(api, () => failOnceId, () => (failOnceId = null)), catalogGate = makeDeferred<BenchCatalog>();
    vi.spyOn(api, 'benchCatalog').mockImplementation(() => catalogGate.promise);
    const dl = mockDownloads('blob:r28-cmp/');
    const { target, view } = mountPlaygroundView(() => <BenchCompare />, { api, path: '#/benchmarks/bn_5e12/compare?entries=be_5a21,be_5a20', syncHistory: true });
    const getMenu = (t = target) => t.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"][aria-label="Export comparison"]');
    const allDisabled = (v: boolean) => [getMenu()?.disabled, target.querySelector<HTMLButtonElement>('[data-compare-copy-md]')?.disabled, target.querySelector<HTMLButtonElement>('[data-compare-download-csv]')?.disabled].every((d) => d === v);
    await until(() => !!getMenu() && !!target.querySelector('[data-compare-copy-md]') && !!target.querySelector('[data-compare-download-csv]'), 'Export controls mounted'); expect(allDisabled(true)).toBe(true);
    await until(() => r.pending.has('be_5a21') && r.pending.has('be_5a20'), 'both benchResult requests');
    for (const id of ['be_5a21', 'be_5a20']) r.pending.get(id)!.resolve(await r.orig('bn_5e12', id));
    r.pending.clear(); await tick(); flush(); expect(allDisabled(true)).toBe(true);
    catalogGate.resolve(await origCatalog()); await until(() => allDisabled(false), 'export controls enabled');
    click(getMenu()!); await tick(); btn(target, /^Export CSV$/, '[role="menuitem"]').click(); await until(() => dl.downloads.length === 1, 'CSV download');
    const csvText = await dl.downloads[0]!.blob.text();
    expect([dl.downloads[0]!.filename, csvText.includes('Score,'), csvText.includes('Condition · '), csvText.trim().split(/\r?\n/).length > 10]).toEqual(['benchmark-shapes-val-compare.csv', true, true, true]);
    const adder = q<HTMLSelectElement>(target, 'select[aria-label="Add an entry to the comparison"]'), thirdId = adder.options[1]!.value;
    failOnceId = thirdId; setInput(adder, thirdId, 'change'); await until(() => allDisabled(true), 'disabled on 3rd entry error');
    click(await until(() => findBtn(target, /Try again|Retry/), 'Retry button')); await until(() => r.pending.has(thirdId), 'retried 3rd entry');
    r.pending.get(thirdId)!.resolve(await r.orig('bn_5e12', thirdId)); await until(() => allDisabled(false), 're-enabled after 3rd entry loads'); view.unmount();

    const api1 = new MockApi('normal', 0), r1 = stubResults(api1);
    const s2 = mountPlaygroundView(() => <BenchCompare />, { api: api1, path: '#/benchmarks/bn_5e12/compare?entries=be_5a21,be_5a20', syncHistory: true });
    await until(() => r1.pending.has('be_5a21') && r1.pending.has('be_5a20'), 'conn 1 requests'); expect(getMenu(s2.target)!.disabled).toBe(true);
    const api2 = new MockApi('normal', 0), r2 = stubResults(api2); hub.api = api2; hub.epoch += 1; flush();
    await until(() => r2.pending.has('be_5a21') && r2.pending.has('be_5a20'), 'conn 2 requests'); expect([r2.spy.mock.calls.length, getMenu(s2.target)!.disabled]).toEqual([2, true]);
    for (const id of ['be_5a21', 'be_5a20']) r1.pending.get(id)!.resolve(await r1.orig('bn_5e12', id));
    await tick(); flush(); expect(getMenu(s2.target)!.disabled).toBe(true);
    for (const id of ['be_5a21', 'be_5a20']) r2.pending.get(id)!.resolve(await r2.orig('bn_5e12', id));
    await until(() => getMenu(s2.target)?.disabled === false, 'exports enabled on conn 2');
    cleanupPlayground();

    mockWebcam({ withCanvas: true });
    const secondGate = makeDeferred(), fastPred = makePred([makeBox(0, 'circle', 0.9)], { model_id: 'm_hard_s', image: { width: 320, height: 240 } }); let calls = 0;
    const { target: tCam } = mountPlaygroundView(() => <Playground />, { path: '#/playground?model=m_hard_s', syncHistory: true, predict: async () => (++calls === 2 ? (await secondGate.promise, fastPred) : fastPred) });
    click(await until(() => findBtn(tCam, 'Live camera'), 'Live camera'));
    setupVideoElement(await until(() => tCam.querySelector<HTMLVideoElement>('video.media-decoder'), 'decoder'), { width: 320, height: 240 });
    await until(() => calls >= 2, 'second frame started'); expect(tCam.querySelector('[data-webcam-fps]')).toBeNull();
    await sleep(40); secondGate.resolve();
    const m = (await until(() => tCam.querySelector<HTMLElement>('[data-webcam-fps]'), 'measured FPS')).textContent?.match(/([\d.]+)\s*FPS\s*·\s*(\d+)\s*ms/);
    expect([m !== null, Number(m![1]) > 0, Number(m![1]) < 60, Number(m![2])]).toEqual([true, true, true, 6]);
    cleanupPlayground();

    const h1 = mountVideoTrackHarness();
    h1.media.autoDetect.set(false); flush(); // Auto was already off before loading this clip.
    h1.media.loadVideo(new File(['v'], 'clip.mp4', { type: 'video/mp4' }));
    h1.media.videoEvents.onloadedmetadata(h1.videoEv); h1.media.videoEvents.onloadeddata(h1.videoEv); h1.tracking.setEnabled(true);
    await until(() => h1.tracking.getObservations().length === 1, 'frame 1 tracked');
    h1.media.stepFrame(1); h1.media.videoEvents.onseeked(h1.videoEv); await h1.media.detectCurrentFrame();
    await until(() => h1.tracking.getObservations().length === 2, 'frame 2 tracked'); expect(h1.tracking.getObservations().map((o) => o.frame)).toEqual([1, 2]);
    h1.media.seekTo(2.0, false); h1.media.videoEvents.onseeked(h1.videoEv); flush();
    expect(h1.media.awaitingCapture.get()).toBe(false);
    expect([h1.media.lastFrameMeta.get(), h1.media.frameSynced.get(), h1.tracking.getObservations().length]).toEqual([null, false, 0]);
    h1.tracking.setEnabled(false); flush(); h1.tracking.setEnabled(true); await tick(); flush(); expect(h1.tracking.getObservations()).toHaveLength(0);
    await h1.media.detectCurrentFrame(); await until(() => h1.tracking.getObservations().length === 1, 'post-seek frame 1');
    expect(h1.tracking.getObservations()[0]).toMatchObject({ frame: 1, timestamp_ms: 2000 });
    cleanupPlayground();

    let holdNextBlob = false, releaseBlob: (() => void) | null = null;
    const h2 = mountVideoTrackHarness({ onToBlob: (cb) => (holdNextBlob ? ((holdNextBlob = false), (releaseBlob = () => cb(new Blob(['stepped-jpg'], { type: 'image/jpeg' })))) : cb(new Blob(['jpg'], { type: 'image/jpeg' }))) });
    h2.media.autoDetect.set(true); h2.media.loadVideo(new File(['v'], 'step.mp4', { type: 'video/mp4' }));
    h2.media.videoEvents.onloadedmetadata(h2.videoEv); h2.media.videoEvents.onloadeddata(h2.videoEv); await until(() => !!h2.pred.get(), 'initial frame 0');
    expect(h2.media.awaitingCapture.get()).toBe(false); holdNextBlob = true; h2.media.stepFrame(1); expect(h2.media.awaitingCapture.get()).toBe(true);
    h2.media.videoEvents.onseeked(h2.videoEv); await until(() => releaseBlob !== null, 'stepped frame encoding');
    expect([h2.media.seeking.get(), h2.media.awaitingCapture.get()]).toEqual([false, true]);
    h2.tracking.setEnabled(true); await tick(); flush(); expect(h2.tracking.getObservations()).toHaveLength(0);
    releaseBlob!(); releaseBlob = null; await until(() => h2.tracking.getObservations().length === 1, 'stepped frame tracked');
    expect(h2.tracking.getObservations()[0]!.timestamp_ms).toBeGreaterThan(0);
    h2.vid.setTime(5); holdNextBlob = true; h2.media.videoEvents.onended(); await until(() => releaseBlob !== null, 'end-of-clip encode');
    const endBlob = releaseBlob!; releaseBlob = null; const framesBeforeRewind = h2.getFrames();
    Object.defineProperty(h2.fakeVideo, 'paused', { configurable: true, value: true }); vi.spyOn(h2.fakeVideo, 'play').mockResolvedValue(undefined);
    h2.media.togglePlay(); expect(h2.media.awaitingCapture.get()).toBe(true); endBlob(); await tick(); flush();
    expect([h2.getFrames(), h2.media.awaitingCapture.get()]).toEqual([framesBeforeRewind, true]);
    h2.vid.setTime(2.0); h2.media.playing.set(true); holdNextBlob = true; void h2.media.detectCurrentFrame();
    await until(() => releaseBlob !== null, 'in-flight playback encode'); const midBlob = releaseBlob!; releaseBlob = null; const framesBeforeAutoOff = h2.getFrames();
    h2.media.autoDetect.set(false); flush(); expect(h2.media.frameSynced.get()).toBe(false); midBlob(); await tick(); flush();
    expect(h2.media.awaitingCapture.get()).toBe(false);
    expect([h2.getFrames(), h2.media.frameSynced.get()]).toEqual([framesBeforeAutoOff, false]);
  });
});
