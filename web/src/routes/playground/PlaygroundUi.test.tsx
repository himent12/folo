// @vitest-environment happy-dom
// Playground UI integration tests: JsonView rendering/copy/download/overflow, ImagePanel tablet/phone sheet focusout
// & backend/viewport cleanup, ZoomStage pan/zoom/reset, confidence summary, quick JSON copy, and deep-link recovery.
import { flush, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import type { BrowserEngine } from '$lib/inference/browser';
import { router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import Playground from '../Playground';
import ImagePanel from './ImagePanel';
import JsonView from './JsonView';
import {
  btn,
  chooseRunOn,
  cleanupPlayground,
  clearToasts,
  click,
  clickTab,
  firstDatasetImages,
  makeBox,
  makeDeferred,
  makePred,
  mockClipboard,
  mockDownloads,
  mountPlaygroundView,
  mountView,
  openPlaygroundSample,
  q,
  qa,
  setInput,
  setViewportWidth,
  until,
  waitUrlSettled,
} from './testHelpers';
import ZoomStage, { clampPan, zoomToward } from './ZoomStage';

const pg = () => <Playground />;
const THREE_BOXES = [
  makeBox(0, 'circle', 0.92, 10, 10, 80, 80),
  makeBox(0, 'circle', 0.64, 100, 20, 180, 90),
  makeBox(1, 'square', 0.35, 200, 30, 260, 120),
];

function mountJson(value: unknown, props: { label?: string; filename?: string } = {}) {
  const val = signal(value);
  const { container: host } = mountView(() => <JsonView value={val.get()} label={props.label} filename={props.filename} />);
  return { host, val };
}

function mountImagePanel(over: { tablet?: boolean; phone?: boolean; sheetTitle: string; pred?: ReturnType<typeof makePred> | null; maxDet?: number; iou?: number; result?: { boxes: never[]; ms: number } | null }) {
  const moreOpen = signal(true), sheetEl = signal<HTMLElement | undefined>(undefined), moreBtn = signal<HTMLElement | undefined>(undefined);
  const outsideBtn = Object.assign(document.createElement('button'), { textContent: 'Outside' });
  const modal = Object.assign(document.createElement('dialog'), { open: true });
  const modalInput = document.createElement('input');
  modal.appendChild(modalInput);
  document.body.append(outsideBtn, modal);
  const view = mountView(() => (
    <ImagePanel
      notice={null} badFile={null} model={null} chooseWeights={() => {}} browse={() => {}}
      error={null} oom={false} browserOff={null} smaller={null} localBackend="cpu" chooseModel={() => {}}
      ondragover={() => {}} ondragleave={() => {}} ondrop={() => {}}
      source={{ kind: 'file', file: new File([], 'a.jpg'), name: 'a.jpg', url: 'blob:a', width: 100, height: 100 }}
      onSeg={() => {}} runOnNote={null} sourceName="a.jpg" shortName="a.jpg" dims={{ width: 100, height: 100 }}
      clear={() => {}} dragging={false} samples={undefined} setSource={() => {}} src="blob:a"
      pred={over.pred ?? null} kept={[]} truthBoxes={[]} classes={[]} labels={true} scores={true}
      only={null} activeIdx={null} selectedIdx={null} pickFromImage={() => {}} predicting={false}
      engine={{ phase: 'idle' } as unknown as BrowserEngine}
      sheetShown={moreOpen.get()} tablet={over.tablet ?? false} phone={over.phone ?? false} rail={false}
      iou={over.iou} result={over.result ?? null} rows={[]} hidden={new Set()} maxDet={over.maxDet ?? 100}
      weightsMissing={false} bind:moreBtn={moreBtn} closeSheet={() => moreOpen.set(false)} bind:moreOpen={moreOpen}
      sheetTitle={over.sheetTitle} bind:sheetEl={sheetEl}
      resetButton={() => <button type="button">Reset</button>}
      moreBody={() => <button type="button" id="inside-pop">Inside</button>}
    />
  ));
  return { target: view.container, moreOpen, outsideBtn, modalInput };
}

afterEach(() => {
  vi.useRealTimers();
  cleanupPlayground();
  document.body.innerHTML = '';
});

describe('JsonView', () => {
  it('renders syntax-highlighted lines via DocumentFragment and updates on value change', () => {
    const { host, val } = mountJson(
      { ok: true, count: 3, name: 'cat', detections: [{ class: 'cat', score: 0.9 }, { class: 'dog', score: 0.8 }] },
      { label: 'Prediction as JSON' },
    );
    expect(q(host, 'pre').getAttribute('aria-label')).toBe('Prediction as JSON');
    expect(qa(host, 'code .ln').length).toBeGreaterThan(1);
    expect(['.key', '.lit', '.num', '.str'].map((s) => host.querySelector(`code ${s}`)?.textContent)).toEqual(['"ok"', 'true', '3', '"cat"']);

    val.set({ empty: null });
    flush();
    expect(['.key', '.lit'].map((s) => host.querySelector(`code ${s}`)?.textContent)).toEqual(['"empty"', 'null']);
    expect(host.querySelector('code .str')).toBeNull();
  });

  it('copies formatted JSON with timer reset on re-click, downloads Blob with delayed revoke, and tracks scroll overflow edges', async () => {
    vi.useFakeTimers();
    const writeText = mockClipboard();
    const dl = mockDownloads('blob:mock-json-');
    const { host, val } = mountJson({ a: 1, wide: 'x'.repeat(200) }, { filename: 'sample.json' });
    const copyBtn = btn(host, 'Copy');
    copyBtn.click();
    await Promise.resolve();
    flush();
    expect(writeText).toHaveBeenCalledTimes(1);
    expect(writeText.mock.calls[0]![0]).toContain('"a": 1');
    expect(copyBtn.textContent).toContain('Copied');

    vi.advanceTimersByTime(1200);
    copyBtn.click();
    await Promise.resolve();
    vi.advanceTimersByTime(600);
    flush();
    expect(copyBtn.textContent).toContain('Copied');
    vi.advanceTimersByTime(1100);
    flush();
    expect(copyBtn.textContent).toContain('Copy');
    expect(copyBtn.textContent).not.toContain('Copied');

    q<HTMLButtonElement>(host, 'button[aria-label="Download JSON"]').click();
    expect(dl.createUrl).toHaveBeenCalledOnce();
    expect(dl.blobs[0]).toBeInstanceOf(Blob);
    expect(dl.blobs[0]!.type).toBe('application/json');
    expect(dl.downloads[0]).toMatchObject({ href: expect.stringContaining('blob:mock-json-1'), filename: 'sample.json' });
    expect(dl.revokeUrl).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1000);
    expect(dl.revokeUrl).toHaveBeenCalledWith('blob:mock-json-1');

    const pre = q(host, 'pre');
    let m = { scrollLeft: 0, scrollWidth: 500, clientWidth: 200, scrollTop: 0, scrollHeight: 600, clientHeight: 200 };
    for (const k of Object.keys(m) as (keyof typeof m)[]) Object.defineProperty(pre, k, { get: () => m[k], configurable: true });
    const edges = () => ['moreX', 'moreXStart', 'moreY'].map((k) => k in pre.dataset);

    val.set({ wide: 'y'.repeat(200) });
    flush();
    expect(edges()).toEqual([true, false, true]);
    m = { ...m, scrollLeft: 40, scrollTop: 400 };
    pre.dispatchEvent(new Event('scroll'));
    expect(edges()).toEqual([true, true, false]);
    m = { ...m, scrollLeft: 300 };
    pre.dispatchEvent(new Event('scroll'));
    expect(edges()).toEqual([false, true, false]);
    m = { scrollLeft: 0, scrollWidth: 180, clientWidth: 200, scrollTop: 0, scrollHeight: 100, clientHeight: 200 };
    val.set({ ok: 1 });
    flush();
    expect(edges()).toEqual([false, false, false]);
  });
});

describe('ImagePanel sheet focus, backend switches, and viewport transitions', () => {
  it.each([
    { name: 'tablet popover', tablet: true, phone: false, sheetTitle: 'More settings', selector: '#pg-more', checkTap: false },
    {
      name: 'phone Thresholds sheet', tablet: false, phone: true, sheetTitle: 'Thresholds', selector: '#pg-more.sheet', checkTap: true,
      pred: makePred([], { image: { width: 100, height: 100 }, device: 'cpu' }), maxDet: 1, iou: 0.65, result: { boxes: [], ms: 0.1 },
    },
  ])('keeps $name open for modal dialog & trigger, closes on outside Tab without stealing focus', (cfg) => {
    const { target, moreOpen, outsideBtn, modalInput } = mountImagePanel(cfg);
    const panel = q(target, cfg.selector), trigger = q<HTMLButtonElement>(target, '.more-btn button');
    expect(panel).not.toBeNull();
    if (cfg.checkTap) expect(target.querySelector('.vfoot .tap')).toBeNull();

    for (const relatedTarget of [modalInput, trigger]) {
      panel.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget }));
      flush();
      expect(moreOpen.get()).toBe(true);
    }
    const focusSpy = vi.spyOn(trigger, 'focus');
    (cfg.tablet ? trigger : panel).dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: outsideBtn }));
    flush();
    expect(moreOpen.get()).toBe(false);
    expect(focusSpy).not.toHaveBeenCalled();

    if (cfg.tablet) {
      moreOpen.set(true);
      flush();
      q(target, '#pg-more').dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: outsideBtn }));
      flush();
      expect(moreOpen.get()).toBe(false);
    }
  });

  const noWeightsApi = () => {
    const api = new MockApi('normal', 0);
    api.imageUrl = async () => 'data:,';
    api.predictInPage = async () => { throw new ApiError(501, 'not_implemented', 'This server cannot send weights.'); };
    return api;
  };

  it('clears stale server boxes, timing, and hidden class filters across missing-weights backend and model switches', async () => {
    const { target } = await openPlaygroundSample(pg, { api: noWeightsApi(), path: '#/playground?model=m_hard_s' });
    clickTab(target, 'Classes');
    click(q<HTMLButtonElement>(target, '#pg-panel button[aria-pressed="true"]'));
    expect(target.querySelector('.vb-facts')?.textContent).toContain('1 class hidden');

    await chooseRunOn(target, 'CPU');
    await until(() => target.textContent?.includes('Choose .folo file'), 'weights missing notice');
    expect(target.querySelector('#pg-panel tbody tr')).toBeNull();
    expect(target.querySelector('.vb-facts, .vfoot')?.textContent).toContain('Waiting for the model file');
    expect(target.querySelector('section[aria-labelledby="pg-timing"]')?.textContent).toContain('Timing appears after a run.');

    const select = q<HTMLSelectElement>(target, 'select[aria-label="Model"]');
    setInput(select, [...select.options].find((o) => o.value && o.value !== 'm_hard_s')!.value, 'change');
    await chooseRunOn(target, 'Server');
    await until(() => target.querySelector('#pg-panel button[aria-pressed]'), 'model B classes');
    expect(target.querySelector('.vb-facts')?.textContent).not.toContain('hidden');
  });

  it('keeps phone model setup available without putting it ahead of every A/B result', async () => {
    const { target } = mountPlaygroundView(pg, { path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n' });
    setViewportWidth(390);
    const panel = () => q<HTMLElement>(target, '#compare-models');
    const sample = await until(() => target.querySelector<HTMLButtonElement>('button.sample'), 'sample');
    expect(panel().hidden).toBe(false);
    click(sample);
    const toggle = await until(() => target.querySelector<HTMLButtonElement>('button[aria-controls="compare-models"]'), 'comparison setup');
    expect(panel().hidden).toBe(true);
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    click(toggle);
    expect(panel().hidden).toBe(false);
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    const names = () => [...target.querySelectorAll('.pane-model')].map((el) => el.textContent);
    const before = names();
    expect(before).toHaveLength(2);
    click(q<HTMLButtonElement>(panel(), 'button[aria-label="Swap Model A and Model B"]'));
    expect(names()).toEqual(before.reverse());
    click(toggle);
    expect(panel().hidden).toBe(true);
    await until(() => target.querySelector('#pg-panel tbody tr'), 'updated detections');
    setViewportWidth(800);
    await until(() => !panel().hidden, 'tablet pickers');
    expect(target.querySelector('button[aria-controls="compare-models"]')).toBeNull();
  });

  it('closes narrow sheet on widen to desktop and remounts/refocuses #pg-more across phone <-> tablet', async () => {
    const { target } = mountPlaygroundView(pg, { path: '#/playground?model=m_hard_s' });
    await until(() => target.querySelector('aside.rail'), 'initial desktop rail');
    setViewportWidth(390);
    await until(() => !target.querySelector('aside.rail'), 'phone layout');

    (await until(() => target.querySelector<HTMLButtonElement>('button.sample'), 'sample')).click();
    await until(() => target.querySelector('#pg-panel tbody tr'), 'detections');
    btn(target, 'Thresholds', '.more-btn button').click();
    const sheet = await until(() => target.querySelector<HTMLElement>('#pg-more.sheet'), 'phone sheet open');
    const closeBtn = q<HTMLButtonElement>(sheet, 'button[aria-label="Close thresholds"]');
    closeBtn.focus();
    expect(document.activeElement).toBe(closeBtn);

    setViewportWidth(800);
    const pop = await until(() => target.querySelector<HTMLElement>('#pg-more.pop'), 'tablet popover');
    expect(pop).not.toBe(sheet);
    expect(document.activeElement).toBe(pop);

    setViewportWidth(390);
    const sheetAgain = await until(() => target.querySelector<HTMLElement>('#pg-more.sheet'), 'phone sheet again');
    expect(sheetAgain).not.toBe(pop);
    expect(document.activeElement).toBe(sheetAgain);

    setViewportWidth(1280);
    await until(() => target.querySelector('aside.rail'), 'desktop rail');
    expect(target.querySelector('#pg-more')).toBeNull();
    setViewportWidth(390);
    await until(() => !target.querySelector('aside.rail'), 'phone layout again');
    expect(target.querySelector('#pg-more')).toBeNull();
  });
});

describe('ZoomStage, confidence summary, quick JSON copy, and deep-link recovery', () => {
  it('clamps pan, anchors zoom around cursor, pans without triggering clicks, and resets on dblclick & resetKey change', () => {
    expect([clampPan(50, 400, 1), clampPan(500, 400, 2), clampPan(-500, 400, 2)]).toEqual([0, 200, -200]);
    const z2 = zoomToward({ z: 1, tx: 0, ty: 0 }, 2, 300, 150, 400, 300);
    expect(z2).toEqual({ z: 2, tx: -100, ty: 0 });
    expect(zoomToward(z2, 0.5, 200, 150, 400, 300)).toEqual({ z: 1, tx: 0, ty: 0 });
    expect(zoomToward({ z: 2, tx: 400, ty: 0 }, 1.5, 200, 150, 400, 300)).toMatchObject({ z: 3, tx: 300 });

    const key = signal<string | null>('img-1'), clicked = vi.fn();
    const { container: target } = mountView(() => <ZoomStage resetKey={key.get()}><div class="inner-box" onclick={clicked}>Box</div></ZoomStage>);
    const stage = q(target, '.zoom-stage'), canvas = q(target, '.zoom-canvas'), box = q(target, '.inner-box');
    vi.spyOn(stage, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 400, height: 300, right: 400, bottom: 300, x: 0, y: 0, toJSON: () => ({}) });
    const zoomIn = q<HTMLButtonElement>(target, 'button[aria-label="Zoom in"]');
    const resetBtn = q<HTMLButtonElement>(target, 'button[aria-label="Reset zoom"]');
    const pctBtn = q<HTMLButtonElement>(target, '.zoom-pct');
    expect([pctBtn.textContent?.trim(), resetBtn.disabled]).toEqual(['Fit', true]);

    click(zoomIn);
    expect([pctBtn.textContent?.trim(), resetBtn.disabled, stage.classList.contains('zoomed')]).toEqual(['150%', false, true]);
    expect(canvas.style.transform).toContain('scale(1.5)');
    stage.focus();
    const arrow = (key: string, shiftKey = false) => {
      const event = new KeyboardEvent('keydown', { key, shiftKey, bubbles: true, cancelable: true });
      stage.dispatchEvent(event); flush(); return event.defaultPrevented;
    };
    expect(stage.tabIndex).toBe(0);
    expect(arrow('ArrowRight')).toBe(true);
    expect(arrow('ArrowDown', true)).toBe(true);
    expect(canvas.style.transform).toContain('translate(-32px, -75px)');
    expect(arrow('Home')).toBe(true);
    expect(canvas.style.transform).toContain('translate(0px, 0px)');

    const ptr = (el: EventTarget, type: string, pointerId: number, clientX: number, clientY: number, buttons = 0) =>
      el.dispatchEvent(new PointerEvent(type, { bubbles: true, button: 0, buttons, pointerId, clientX, clientY }));
    ptr(box, 'pointerdown', 1, 100, 100);
    ptr(box, 'pointerup', 1, 101, 100);
    box.click();
    expect(clicked).toHaveBeenCalledTimes(1);

    ptr(box, 'pointerdown', 2, 100, 100);
    ptr(box, 'pointermove', 2, 140, 120, 1);
    flush();
    expect(stage.classList.contains('panning')).toBe(true);
    expect(canvas.style.transform).toContain('translate(40px, 20px)');
    ptr(box, 'pointerup', 2, 140, 120);
    click(box);
    expect(clicked).toHaveBeenCalledTimes(1);

    ptr(stage, 'pointerdown', 3, 100, 100);
    ptr(window, 'pointerup', 3, 500, 500);
    ptr(stage, 'pointermove', 3, 160, 160, 0);
    flush();
    expect(stage.classList.contains('panning')).toBe(false);

    stage.dispatchEvent(new MouseEvent('dblclick', { bubbles: true, clientX: 200, clientY: 150 }));
    flush();
    expect([pctBtn.textContent?.trim(), stage.classList.contains('zoomed'), stage.classList.contains('clip'), canvas.style.transform]).toEqual(['Fit', false, true, '']);
    expect(arrow('ArrowRight')).toBe(false);
    expect(stage.hasAttribute('tabindex')).toBe(false);
    canvas.dispatchEvent(Object.defineProperty(new Event('transitionend', { bubbles: true }), 'propertyName', { value: 'transform' }));
    flush();
    expect(stage.classList.contains('clip')).toBe(false);

    stage.dispatchEvent(new MouseEvent('dblclick', { bubbles: true, clientX: 200, clientY: 150 }));
    flush();
    expect(pctBtn.textContent?.trim()).toBe('200%');
    stage.dispatchEvent(new WheelEvent('wheel', { bubbles: true, cancelable: true, deltaY: -120, clientX: 200, clientY: 150 }));
    flush();
    expect(Number.parseInt(pctBtn.textContent ?? '0', 10)).toBeGreaterThan(200);
    key.set('img-2');
    flush();
    expect([pctBtn.textContent?.trim(), stage.classList.contains('zoomed'), stage.classList.contains('clip')]).toEqual(['Fit', false, false]);
  });

  it('shows confidence summary, preserves selection on zoom, copies filtered/unfiltered JSON, and announces clipboard failures', async () => {
    const writeText = mockClipboard();
    const { target } = await openPlaygroundSample(pg, {
      path: '#/playground?model=m_shapes_s',
      predict: async (_input, opts) => makePred(THREE_BOXES, { model_id: opts.model_id }),
    });
    await until(() => qa(target, '#pg-panel tbody tr').length === 3, 'three detections');

    const summary = q(target, '.conf-summary').textContent!;
    expect(summary).toContain('3 detections');
    expect(summary).toContain('0.64');
    expect(summary).toContain('0.35–0.92');

    expect(target.querySelector('.zoom-stage + .zoom-tools .zoom-hud')).not.toBeNull();
    const firstRow = q<HTMLTableRowElement>(target, '#pg-panel tbody tr');
    click(firstRow);
    expect(firstRow.getAttribute('aria-selected')).toBe('true');
    const zoomIn = q<HTMLButtonElement>(target, '.zoom-hud button[aria-label="Zoom in"]');
    zoomIn.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, button: 0 }));
    click(zoomIn);
    expect(firstRow.getAttribute('aria-selected')).toBe('true');

    const copyBtn = q<HTMLButtonElement>(target, 'button[aria-label="Copy detections JSON"]');
    expect([copyBtn.classList.contains('square'), copyBtn.querySelector('.label')]).toEqual([true, null]);
    copyBtn.click();
    await vi.waitFor(() => (flush(), expect(writeText).toHaveBeenCalledTimes(1)));
    const parsed = JSON.parse(writeText.mock.calls[0]![0]) as { model_id: string; boxes: { score: number }[] };
    expect([parsed.model_id, parsed.boxes.map((b) => b.score)]).toEqual(['m_shapes_s', [0.92, 0.64, 0.35]]);
    const status = await until(() => qa(target, '[role="status"]').find((el) => el.textContent?.includes('Copied 3 detections as JSON')), 'aria-live copy status');
    expect(status.getAttribute('aria-live')).toBe('polite');
    expect(target.querySelector('button[aria-label="Copied detections JSON"]')).not.toBeNull();

    click(q<HTMLButtonElement>(target, '#pg-classes'));
    click(btn(target, 'circle', '#pg-panel button'));
    click(q<HTMLButtonElement>(target, '#pg-json'));
    const jsonText = target.querySelector('#pg-panel pre, #pg-panel code')?.textContent ?? '';
    expect(jsonText).toContain('"hidden_classes"');
    expect(jsonText).toContain('"square"');
    expect(jsonText).not.toContain('"name": "circle"');

    writeText.mockClear();
    const getCopy = () => q<HTMLButtonElement>(target, 'button[aria-label="Copy detections JSON"], button[aria-label="Copied detections JSON"]');
    getCopy().click();
    await vi.waitFor(() => (flush(), expect(writeText).toHaveBeenCalledTimes(1)));
    const filtered = JSON.parse(writeText.mock.calls[0]![0]) as { boxes: { name: string }[]; filter: { hidden_classes?: string[] } };
    expect([filtered.boxes.map((b) => b.name), filtered.filter.hidden_classes]).toEqual([['square'], ['circle']]);
    await until(() => qa(target, '[role="status"]').find((el) => el.textContent?.includes('Copied 1 detection as JSON')), 'filtered copy status');

    writeText.mockRejectedValueOnce(new Error('blocked'));
    getCopy().click();
    await until(() => qa(target, '[role="status"]').find((el) => el.textContent?.includes('Could not copy detections JSON')), 'clipboard failure status');
  });

  it('recovers from Image unavailable errors, preserves deep links on model fallback, respects router.holdWhile, and handles 503/404 deep-link failures', async () => {
    let urlAttempt = 0;
    const s0 = await openPlaygroundSample(pg, {
      path: '#/playground?model=m_shapes_s', waitForRows: false,
      imageUrl: async (_ds, _img, thumb) => (thumb !== undefined ? 'data:,' : ++urlAttempt === 1 ? Promise.reject(new Error('404 not found')) : 'https://example.test/img.jpg'),
    });
    const errOverlay = await until(() => s0.target.querySelector<HTMLElement>('.image-failed'), 'image unavailable');
    expect(errOverlay.textContent).toContain('Image unavailable');
    expect([qa(s0.target, '[data-box]').length, s0.target.querySelector('.zoom-stage, .zoom-hud')]).toEqual([0, null]);
    q<HTMLButtonElement>(errOverlay, 'button').click();
    const img = await until(() => s0.target.querySelector<HTMLImageElement>('.stage img'), 'recovered img');
    expect([img.getAttribute('src'), s0.target.querySelector('.image-failed')]).toEqual(['https://example.test/img.jpg?retry=1', null]);
    img.dispatchEvent(new Event('error'));
    q<HTMLButtonElement>(await until(() => s0.target.querySelector<HTMLElement>('.image-failed'), 'img error overlay'), 'button').click();
    expect((await until(() => s0.target.querySelector<HTMLImageElement>('.stage img'), 'retry 2')).getAttribute('src')).toBe('https://example.test/img.jpg?retry=2');
    s0.view.unmount();

    const api = new MockApi('normal', 0);
    api.imageUrl = async () => 'data:,';
    const { ds, images: [firstImg, secondImg] } = await firstDatasetImages(api, 2);
    const origDataset = api.dataset.bind(api);
    let gate = makeDeferred();
    api.dataset = async (id: string) => (await gate.promise, origDataset(id));

    const s1 = mountPlaygroundView(pg, { api, path: `#/playground?model=m_vanished&dataset=${ds.id}&image=${firstImg!.id}&split=val&at=0` });
    await until(() => router.route.query.get('model') && router.route.query.get('model') !== 'm_vanished', 'fallback 1');
    expect([router.route.query.get('dataset'), router.route.query.get('image')]).toEqual([ds.id, firstImg!.id]);
    gate.resolve();
    await until(() => s1.target.querySelector('.stage img'), 'linked image loaded');

    gate = makeDeferred();
    router.go(`/playground?model=m_vanished_2&dataset=${ds.id}&image=${secondImg!.id}&split=val&at=1&conf=0.6`, { replace: true });
    await until(() => router.route.query.get('model') && router.route.query.get('model') !== 'm_vanished_2', 'fallback 2');
    expect([router.route.query.get('dataset'), router.route.query.get('image'), router.route.query.get('conf')]).toEqual([ds.id, secondImg!.id, '0.6']);
    gate.resolve();
    await until(() => s1.target.querySelector('.stage img')?.getAttribute('alt')?.includes(secondImg!.file), 'second linked image');

    setInput(await until(() => s1.target.querySelector<HTMLInputElement>('.slider input[type="range"]'), 'slider'), '0.30');
    const release = router.holdWhile((to) => to.name === 'settings');
    try {
      router.go('/settings');
      flush();
      expect([router.location.path, router.route.name]).toEqual(['/settings', 'playground']);
      await waitUrlSettled();
      expect(router.location.path).toBe('/settings');
    } finally { release(); }
    s1.view.unmount();

    const api2 = new MockApi('normal', 0);
    api2.imageUrl = async () => 'data:,';
    const origImages = api2.datasetImages.bind(api2);
    let failKind: '503' | '404' | null = '503';
    api2.datasetImages = async (id, params) => {
      if (params?.limit === 1 && failKind === '503') throw new ApiError(503, 'unavailable', 'server busy');
      if (params?.limit === 1 && failKind === '404') throw new ApiError(404, 'not_found', 'missing dataset');
      return origImages(id, params);
    };
    const deep = `/playground?model=m_hard_s&dataset=${ds.id}&image=${firstImg!.id}&split=val&at=0`;
    mountPlaygroundView(pg, { api: api2, path: `#${deep}&conf=0.7` });
    await until(() => toast.items.some((t) => t.title.includes('could not be loaded')), '503 toast');
    await waitUrlSettled();
    expect(Object.fromEntries(router.location.query)).toMatchObject({ dataset: ds.id, image: firstImg!.id, split: 'val', at: '0', conf: '0.7' });

    router.go('/playground?model=m_hard_s', { replace: true });
    await waitUrlSettled();
    expect([router.location.query.get('dataset'), router.location.query.get('image')]).toEqual([null, null]);

    clearToasts();
    failKind = '404';
    router.go(deep, { replace: true });
    await until(() => toast.items.some((t) => t.title.includes('could not be loaded')), '404 toast');
    await waitUrlSettled();
    expect([router.location.query.get('dataset'), router.location.query.get('image')]).toEqual([null, null]);

    clearToasts();
    const late = makeDeferred<Awaited<ReturnType<MockApi['datasetImages']>>>();
    let started = false;
    api2.datasetImages = (id, params) => (params?.limit === 1 ? ((started = true), late.promise) : origImages(id, params));
    router.go(deep, { replace: true });
    await until(() => started, 'pending lookup');
    router.go('/playground?model=m_hard_s', { replace: true });
    flush();
    late.reject(new ApiError(503, 'unavailable', 'late 503'));
    await waitUrlSettled();
    expect([router.location.query.get('dataset'), router.location.query.get('image'), toast.items]).toEqual([null, null, []]);
  });
});
