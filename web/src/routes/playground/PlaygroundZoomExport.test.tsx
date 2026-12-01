// @vitest-environment happy-dom
import { flush as flushSync, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import { router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import Playground from '../Playground';
import {
  btn,
  cleanupPlayground,
  clearToasts,
  click,
  firstDatasetImages,
  makeBox,
  makeDeferred,
  makePred,
  mockClipboard,
  mountPlaygroundView,
  mountView,
  openPlaygroundSample,
  setInput,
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

async function openWithPredictions() {
  const { target } = await openPlaygroundSample(pg, {
    path: '#/playground?model=m_shapes_s',
    predict: async (_input, opts) => makePred(THREE_BOXES, { model_id: opts.model_id }),
  });
  await until(() => target.querySelectorAll('#pg-panel tbody tr').length === 3, 'three detections');
  return target;
}

afterEach(cleanupPlayground);

describe('ZoomStage', () => {
  it('clamps pan offsets and anchors zoom around cursor (including stale pan after resize)', () => {
    expect([clampPan(50, 400, 1), clampPan(500, 400, 2), clampPan(-500, 400, 2)]).toEqual([0, 200, -200]);
    const z2 = zoomToward({ z: 1, tx: 0, ty: 0 }, 2, 300, 150, 400, 300);
    expect(z2).toEqual({ z: 2, tx: -100, ty: 0 });
    expect(zoomToward(z2, 0.5, 200, 150, 400, 300)).toEqual({ z: 1, tx: 0, ty: 0 });
    expect(zoomToward({ z: 2, tx: 400, ty: 0 }, 1.5, 200, 150, 400, 300)).toMatchObject({ z: 3, tx: 300 });
  });

  it('zooms in, pans by drag without triggering child clicks, resets on double-click, and resets on source change', () => {
    const key = signal<string | null>('img-1');
    const clicked = vi.fn();
    const { container: target } = mountView(() => (
      <ZoomStage resetKey={key.get()}>
        <div class="inner-box" onclick={clicked}>Box</div>
      </ZoomStage>
    ));

    const stage = target.querySelector<HTMLElement>('.zoom-stage')!;
    const canvas = target.querySelector<HTMLElement>('.zoom-canvas')!;
    const box = target.querySelector<HTMLElement>('.inner-box')!;
    vi.spyOn(stage, 'getBoundingClientRect').mockReturnValue({
      left: 0, top: 0, width: 400, height: 300, right: 400, bottom: 300, x: 0, y: 0, toJSON: () => ({}),
    });

    const zoomIn = stage.querySelector<HTMLButtonElement>('button[aria-label="Zoom in"]')!;
    const resetBtn = stage.querySelector<HTMLButtonElement>('button[aria-label="Reset zoom"]')!;
    const pctBtn = stage.querySelector<HTMLButtonElement>('.zoom-pct')!;
    expect(pctBtn.textContent?.trim()).toBe('Fit');
    expect(resetBtn.disabled).toBe(true);

    click(zoomIn);
    expect(pctBtn.textContent?.trim()).toBe('150%');
    expect(resetBtn.disabled).toBe(false);
    expect(stage.classList.contains('zoomed')).toBe(true);
    expect(canvas.style.transform).toContain('scale(1.5)');

    const ptr = (el: EventTarget, type: string, pointerId: number, clientX: number, clientY: number, buttons = 0) =>
      el.dispatchEvent(new PointerEvent(type, { bubbles: true, button: 0, buttons, pointerId, clientX, clientY }));

    ptr(box, 'pointerdown', 1, 100, 100);
    ptr(box, 'pointerup', 1, 101, 100);
    box.click();
    expect(clicked).toHaveBeenCalledTimes(1);

    ptr(box, 'pointerdown', 2, 100, 100);
    ptr(box, 'pointermove', 2, 140, 120, 1);
    flushSync();
    expect(stage.classList.contains('panning')).toBe(true);
    expect(canvas.style.transform).toContain('translate(40px, 20px)');
    ptr(box, 'pointerup', 2, 140, 120);
    click(box);
    expect(clicked).toHaveBeenCalledTimes(1);

    ptr(stage, 'pointerdown', 3, 100, 100);
    ptr(window, 'pointerup', 3, 500, 500);
    ptr(stage, 'pointermove', 3, 160, 160, 0);
    flushSync();
    expect(stage.classList.contains('panning')).toBe(false);

    stage.dispatchEvent(new MouseEvent('dblclick', { bubbles: true, clientX: 200, clientY: 150 }));
    flushSync();
    expect(pctBtn.textContent?.trim()).toBe('Fit');
    expect(stage.classList.contains('zoomed')).toBe(false);
    expect(stage.classList.contains('clip')).toBe(true);
    expect(canvas.style.transform).toBe('');
    const te = Object.defineProperty(new Event('transitionend', { bubbles: true }), 'propertyName', { value: 'transform' });
    canvas.dispatchEvent(te);
    flushSync();
    expect(stage.classList.contains('clip')).toBe(false);

    stage.dispatchEvent(new MouseEvent('dblclick', { bubbles: true, clientX: 200, clientY: 150 }));
    flushSync();
    expect(pctBtn.textContent?.trim()).toBe('200%');
    stage.dispatchEvent(new WheelEvent('wheel', { bubbles: true, cancelable: true, deltaY: -120, clientX: 200, clientY: 150 }));
    flushSync();
    expect(Number.parseInt(pctBtn.textContent ?? '0', 10)).toBeGreaterThan(200);
    key.set('img-2');
    flushSync();
    expect(pctBtn.textContent?.trim()).toBe('Fit');
    expect(stage.classList.contains('zoomed')).toBe(false);
    expect(stage.classList.contains('clip')).toBe(false);
  });
});

describe('Playground: confidence summary, quick JSON copy, and deep-link error recovery', () => {
  it('shows live confidence summary, preserves selection on zoom, copies JSON (filtered & unfiltered), and announces clipboard failures', async () => {
    const writeText = mockClipboard();
    const target = await openWithPredictions();

    const summary = target.querySelector('.conf-summary')!;
    expect(summary.textContent).toContain('3 detections');
    expect(summary.textContent).toContain('0.64');
    expect(summary.textContent).toContain('0.35–0.92');

    expect(target.querySelector('.zoom-stage .zoom-hud')).not.toBeNull();
    const firstRow = target.querySelector<HTMLTableRowElement>('#pg-panel tbody tr')!;
    click(firstRow);
    expect(firstRow.getAttribute('aria-selected')).toBe('true');
    const zoomIn = target.querySelector<HTMLButtonElement>('.zoom-hud button[aria-label="Zoom in"]')!;
    zoomIn.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, button: 0 }));
    click(zoomIn);
    expect(firstRow.getAttribute('aria-selected')).toBe('true');

    const copyBtn = target.querySelector<HTMLButtonElement>('button[aria-label="Copy detections JSON"]')!;
    expect(copyBtn.classList.contains('square')).toBe(true);
    expect(copyBtn.querySelector('.label')).toBeNull();
    copyBtn.click();
    await vi.waitFor(() => (flushSync(), expect(writeText).toHaveBeenCalledTimes(1)));
    const parsed = JSON.parse(writeText.mock.calls[0]![0]) as { model_id: string; boxes: { score: number }[] };
    expect(parsed.model_id).toBe('m_shapes_s');
    expect(parsed.boxes.map((b) => b.score)).toEqual([0.92, 0.64, 0.35]);

    const status = await until(
      () => [...target.querySelectorAll('[role="status"]')].find((el) => el.textContent?.includes('Copied 3 detections as JSON')),
      'aria-live copy status',
    );
    expect(status.getAttribute('aria-live')).toBe('polite');
    expect(target.querySelector('button[aria-label="Copied detections JSON"]')).not.toBeNull();

    // Hide `circle` -> JSON tab and Copy JSON exclude hidden boxes and include filter.hidden_classes.
    click(target.querySelector<HTMLButtonElement>('#pg-classes')!);
    click(btn(target, 'circle', '#pg-panel button'));
    click(target.querySelector<HTMLButtonElement>('#pg-json')!);
    const jsonTextContent = target.querySelector('#pg-panel pre, #pg-panel code')?.textContent ?? '';
    expect(jsonTextContent).toContain('"hidden_classes"');
    expect(jsonTextContent).toContain('"square"');
    expect(jsonTextContent).not.toContain('"name": "circle"');

    writeText.mockClear();
    const getCopyBtn = () =>
      target.querySelector<HTMLButtonElement>('button[aria-label="Copy detections JSON"], button[aria-label="Copied detections JSON"]')!;
    getCopyBtn().click();
    await vi.waitFor(() => (flushSync(), expect(writeText).toHaveBeenCalledTimes(1)));
    const filtered = JSON.parse(writeText.mock.calls[0]![0]) as { boxes: { name: string }[]; filter: { hidden_classes?: string[] } };
    expect(filtered.boxes.map((b) => b.name)).toEqual(['square']);
    expect(filtered.filter.hidden_classes).toEqual(['circle']);
    await until(
      () => [...target.querySelectorAll('[role="status"]')].find((el) => el.textContent?.includes('Copied 1 detection as JSON')),
      'filtered copy status',
    );

    // Clipboard failure announces cleanly without crashing.
    writeText.mockRejectedValueOnce(new Error('blocked'));
    getCopyBtn().click();
    await until(
      () => [...target.querySelectorAll('[role="status"]')].find((el) => el.textContent?.includes('Could not copy detections JSON')),
      'clipboard failure status',
    );
  });

  it('shows Image unavailable with Retry when imageUrl fails or img errors, hides boxes, and recovers on Retry', async () => {
    let urlAttempt = 0;
    const { target } = await openPlaygroundSample(pg, {
      path: '#/playground?model=m_shapes_s',
      waitForRows: false,
      imageUrl: async (_ds, _img, thumb) => {
        if (thumb !== undefined) return 'data:,';
        if (++urlAttempt === 1) throw new Error('404 not found');
        return 'https://example.test/img.jpg';
      },
    });
    const errOverlay = await until(() => target.querySelector<HTMLElement>('.image-failed'), 'image unavailable');
    expect(errOverlay.textContent).toContain('Image unavailable');
    expect(target.querySelectorAll('[data-box]').length).toBe(0);
    expect(target.querySelector('.zoom-stage, .zoom-hud')).toBeNull();

    errOverlay.querySelector<HTMLButtonElement>('button')!.click();
    const img = await until(() => target.querySelector<HTMLImageElement>('.stage img'), 'recovered img');
    expect(img.getAttribute('src')).toBe('https://example.test/img.jpg?retry=1');
    expect(target.querySelector('.image-failed')).toBeNull();

    img.dispatchEvent(new Event('error'));
    (await until(() => target.querySelector<HTMLElement>('.image-failed'), 'img error overlay'))
      .querySelector<HTMLButtonElement>('button')!
      .click();
    expect((await until(() => target.querySelector<HTMLImageElement>('.stage img'), 'retry 2')).getAttribute('src')).toBe(
      'https://example.test/img.jpg?retry=2',
    );
  });

  it('preserves a deep-linked dataset image in the URL when a vanished model falls back before findImage settles', async () => {
    const api = new MockApi('normal', 0);
    api.imageUrl = async () => 'data:,';
    const { ds, images: [firstImg, secondImg] } = await firstDatasetImages(api, 2);
    const origDataset = api.dataset.bind(api);
    let gate = makeDeferred();
    api.dataset = async (id: string) => (await gate.promise, origDataset(id));

    const { target } = mountPlaygroundView(pg, {
      api, path: `#/playground?model=m_vanished&dataset=${ds.id}&image=${firstImg!.id}&split=val&at=0`,
    });
    await until(() => router.route.query.get('model') && router.route.query.get('model') !== 'm_vanished', 'fallback 1');
    expect([router.route.query.get('dataset'), router.route.query.get('image')]).toEqual([ds.id, firstImg!.id]);
    gate.resolve();
    await until(() => target.querySelector('.stage img'), 'linked image loaded');

    gate = makeDeferred();
    router.go(`/playground?model=m_vanished_2&dataset=${ds.id}&image=${secondImg!.id}&split=val&at=1&conf=0.6`, { replace: true });
    await until(() => router.route.query.get('model') && router.route.query.get('model') !== 'm_vanished_2', 'fallback 2');
    expect([router.route.query.get('dataset'), router.route.query.get('image'), router.route.query.get('conf')]).toEqual([ds.id, secondImg!.id, '0.6']);
    gate.resolve();
    await until(() => target.querySelector('.stage img')?.getAttribute('alt')?.includes(secondImg!.file), 'second linked image');
  });

  it('does not cancel navigation to another route during router.holdWhile and handles 503/404 deep-link failures', async () => {
    const { target, view } = mountPlaygroundView(pg, { path: '#/playground?model=m_shapes_s' });
    setInput(await until(() => target.querySelector<HTMLInputElement>('.slider input[type="range"]'), 'slider'), '0.30');

    const release = router.holdWhile((to) => to.name === 'settings');
    try {
      router.go('/settings');
      flushSync();
      expect(router.location.path).toBe('/settings');
      expect(router.route.name).toBe('playground');
      await waitUrlSettled();
      expect(router.location.path).toBe('/settings');
    } finally {
      release();
    }
    view.unmount();

    const api = new MockApi('normal', 0);
    api.imageUrl = async () => 'data:,';
    const { ds, images: [firstImg] } = await firstDatasetImages(api, 1);
    const origImages = api.datasetImages.bind(api);
    let failKind: '503' | '404' | null = '503';
    api.datasetImages = async (id, params) => {
      if (params?.limit === 1 && failKind === '503') throw new ApiError(503, 'unavailable', 'server busy');
      if (params?.limit === 1 && failKind === '404') throw new ApiError(404, 'not_found', 'missing dataset');
      return origImages(id, params);
    };
    const deep = `/playground?model=m_hard_s&dataset=${ds.id}&image=${firstImg!.id}&split=val&at=0`;
    mountPlaygroundView(pg, { api, path: `#${deep}&conf=0.7` });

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
    api.datasetImages = (id, params) => (params?.limit === 1 ? ((started = true), late.promise) : origImages(id, params));
    router.go(deep, { replace: true });
    await until(() => started, 'pending lookup');
    router.go('/playground?model=m_hard_s', { replace: true });
    flushSync();
    late.reject(new ApiError(503, 'unavailable', 'late 503'));
    await waitUrlSettled();
    expect([router.location.query.get('dataset'), router.location.query.get('image')]).toEqual([null, null]);
    expect(toast.items).toEqual([]);
  });
});
