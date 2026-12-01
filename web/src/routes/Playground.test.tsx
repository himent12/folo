// @vitest-environment happy-dom
import { flush as flushSync } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import { resetWasmProbe } from '$lib/inference/browser';
import { prefs } from '$lib/prefs';
import { parse, router } from '$lib/router';
import { betterModel } from '$lib/scoreSummary';
import { toast } from '$lib/ui/toast';
import Playground from './Playground';
import { session } from './playground/session';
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
  mountPlaygroundView,
  openPlaygroundSample,
  setInput,
  setViewportWidth,
  sleep,
  textOf,
  until,
  waitUrlSettled,
  type MountOpts,
} from './playground/testHelpers';

const pg = () => <Playground />;
const mountPg = (opts: MountOpts = {}) => mountPlaygroundView(pg, opts);
const runSample = (scenario: Scenario, model: string, waitForRows = true) =>
  openPlaygroundSample(pg, { scenario, path: `#/playground?model=${model}`, waitForRows });
const rowsOf = (root: ParentNode) => [...root.querySelectorAll<HTMLTableRowElement>('#pg-panel tbody tr')];
const setConf = (root: ParentNode, v: number) =>
  setInput(root.querySelector<HTMLInputElement>('.slider input[type="range"]')!, String(v));

afterEach(cleanupPlayground);

describe('Playground: a failed prediction', () => {
  it('shows the error once, above the image, and moves focus to it', async () => {
    const { target } = await runSample('oom', 'm_shapes_s', false);
    const notice = await until(() => target.querySelector('.notice'), 'the notice');
    expect(target.querySelector('.stage .notice, .stage [role="alert"]')).toBeNull();
    expect(notice.nextElementSibling?.classList.contains('stage')).toBe(true);
    expect(notice.previousElementSibling?.classList.contains('vbar')).toBe(true);
    const title = notice.querySelector<HTMLElement>('.title')!;
    expect(title.textContent).toBe('Prediction failed');
    expect(document.activeElement).toBe(title);
    const foot = textOf(target.querySelector('.vfoot, .vb-facts'));
    expect(foot).not.toContain('Prediction failed');
    expect(foot).not.toContain('out of GPU memory');
    expect(foot).toContain('shapes-s-best on the server');
    expect(foot).not.toContain('Waiting');
    expect(target.querySelector('#pg-panel .placeholder')).not.toBeNull();
    expect(
      [...notice.querySelectorAll('button')].map((b) => b.textContent?.trim()).filter((t) => t !== 'Technical details'),
    ).toEqual(['Run in this browser', 'Use shapes-n-best', 'Retry']);
  });
});

describe('Playground on phones and tablets', () => {
  it('opens Thresholds as a sheet on phones (3 sliders for o2m, 2 + no-nms note for o2o)', async () => {
    setViewportWidth(390);
    const { target, view } = await runSample('normal', 'm_hard_s');
    btn(target, 'Thresholds', '.more-btn button').click();
    const sheet = await until(() => target.querySelector('#pg-more'), 'the sheet');
    expect(sheet.classList.contains('pop')).toBe(false);
    expect(sheet.querySelector('.slider input')).not.toBeNull();
    expect(sheet.querySelectorAll('.slider').length).toBe(3);
    view.unmount();
    session.set(null);

    const { target: t2 } = await runSample('normal', 'm_shapes_s');
    expect(t2.querySelector('.vfoot')?.textContent).not.toContain('IoU');
    btn(t2, 'Thresholds', '.more-btn button').click();
    const sheet2 = await until(() => t2.querySelector('#pg-more'), 'the o2o sheet');
    expect(sheet2.querySelectorAll('.slider').length).toBe(2);
    expect(sheet2.querySelector('.no-nms')?.textContent).toContain('Not used · end-to-end model');
  });

  it('opens More settings as an anchored popover on tablets, restores focus on Escape, and hides IoU for o2o', async () => {
    setViewportWidth(820);
    const { target, view } = await runSample('normal', 'm_hard_s');
    expect(target.querySelector('.qconf .qiou')).not.toBeNull();
    const moreBtn = btn(target, 'More settings', '.more-btn button');
    moreBtn.click();
    const pop = await until(() => target.querySelector<HTMLElement>('#pg-more'), 'the popover');
    expect(pop.classList.contains('pop')).toBe(true);
    expect(pop.querySelector('.sheet-handle')).toBeNull();
    await until(() => document.activeElement === pop, 'focus in the popover');
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    flushSync();
    expect(target.querySelector('#pg-more')).toBeNull();
    expect(document.activeElement).toBe(moreBtn);
    view.unmount();
    session.set(null);

    const { target: t2 } = await runSample('normal', 'm_shapes_s');
    const qconf = t2.querySelector('.qconf')!;
    expect(qconf.classList.contains('single')).toBe(true);
    expect(qconf.querySelector('.qiou')).toBeNull();
    expect(qconf.querySelectorAll('.slider').length).toBe(1);
    expect(t2.querySelector('.vfoot')?.textContent).not.toContain('IoU');
    btn(t2, 'More settings', '.more-btn button').click();
    const pop2 = await until(() => t2.querySelector<HTMLElement>('#pg-more'), 'the o2o popover');
    expect(pop2.querySelector('.no-nms')?.textContent).toContain('Not used · end-to-end model');
  });
});

describe('Playground: detections, browser runtime, and o2o vs o2m', () => {
  it('picks a row with aria-selected, its score the same in the table and the picked line', async () => {
    const { target } = await runSample('normal', 'm_hard_s');
    await until(() => rowsOf(target).length > 1, 'multiple detections');
    const rows = rowsOf(target);
    expect(rows.some((r) => r.hasAttribute('aria-selected'))).toBe(false);
    const cell = rows[1]!.querySelector('.score .num')!.textContent!;
    click(rows[1]!);
    expect(rows.map((r) => r.getAttribute('aria-selected'))).toEqual(rows.map((_, i) => (i === 1 ? 'true' : null)));
    expect(rows[1]!.getAttribute('aria-label')).toContain(`score ${cell},`);
    expect(target.querySelector('.pick-line')?.textContent).toContain(cell);
  });

  it('hides browser runtime when absent, offers CPU when present, and probes own files when remote server lists web_wasm', async () => {
    const { target: t1, view: v1 } = mountPg({ scenario: 'no-wasm', path: '#/playground?model=m_shapes_s' });
    await until(() => t1.querySelector('.model-pick'), 'model picker');
    await until(() => !t1.querySelector('.runon'), 'Run on hidden');
    expect(t1.textContent).not.toContain('in-browser runtime');
    v1.unmount();

    const { target: t2, view: v2 } = mountPg({ scenario: 'normal', path: '#/playground?model=m_shapes_s' });
    const g = await until(() => t2.querySelector('[role="radiogroup"][aria-label="Run the model on"]'), 'Run on');
    await until(() => !btn(g, /^CPU$/).disabled, 'CPU offered');
    expect(t2.querySelector('#runon-note')?.textContent ?? '').not.toContain('runtime');
    v2.unmount();

    const prevUrl = prefs.serverUrl;
    prefs.serverUrl = 'http://gpu-box:7878';
    resetWasmProbe();
    const fetchSpy = vi.fn(async () => new Response(null, { status: 404 }));
    vi.stubGlobal('fetch', fetchSpy);
    try {
      const api = new MockApi('normal', 0);
      Object.defineProperty(api, 'mock', { value: false });
      const { target } = mountPg({ api, mode: 'live', path: '#/playground?model=m_shapes_s' });
      await until(() => target.querySelector('.model-pick'), 'model picker');
      expect((await api.system()).features).toContain('web_wasm');
      await until(() => !target.querySelector('.runon'), 'Run on hidden');
      expect(fetchSpy).toHaveBeenCalledWith(expect.stringContaining('folo-wasm/folo_wasm_bg.wasm'), { method: 'HEAD' });
    } finally {
      prefs.serverUrl = prevUrl;
    }
  });

  it.each([
    { model: 'm_shapes_s', head: 'o2o', expectedRows: 2, label: 'keeps overlapping same-class boxes for o2o' },
    { model: 'm_shapes_n', head: 'o2m', expectedRows: 1, label: 'suppresses overlapping same-class boxes for o2m' },
  ])('$label', async ({ model, head, expectedRows }) => {
    const { target, api } = await openPlaygroundSample(pg, {
      path: `#/playground?model=${model}`,
      predict: async (_input, opts) =>
        makePred([makeBox(0, 'circle', 0.9, 0, 0, 100, 100), makeBox(0, 'circle', 0.8, 5, 0, 105, 100)], {
          model_id: opts.model_id,
          image: { width: 640, height: 640 },
        }),
    });
    expect((await api.model(model)).head).toBe(head);
    expect(rowsOf(target)).toHaveLength(expectedRows);
  });
});

describe('Playground: a busy image (more candidates than the first answer holds)', () => {
  const first = (floor: number) =>
    Array.from({ length: 1000 }, (_, i) => makeBox(0, 'circle', 0.9 - ((0.9 - floor) * i) / 999, (i % 3) * 200, 0, (i % 3) * 200 + 100, 100));
  const all = (floor: number) => [
    ...first(floor),
    ...[1, 2, 3, 4, 5].map((k) => makeBox(0, 'circle', 0.15, 600 + k * 200, 0, 700 + k * 200, 100)),
  ];

  async function openBusy(floor: number, firstAll: 'answer' | 'hang' | 'fail' = 'answer') {
    const asked: number[] = [];
    const res = await openPlaygroundSample(pg, {
      path: '#/playground?model=m_shapes_n',
      predict: async (_input, opts) => {
        asked.push(opts.max_det ?? 300);
        if ((opts.max_det ?? 300) > 1000 && asked.filter((n) => n > 1000).length === 1) {
          if (firstAll === 'hang') await new Promise(() => {});
          if (firstAll === 'fail') throw new ApiError(503, 'busy', 'The GPU is busy.');
        }
        return makePred((opts.max_det ?? 300) > 1000 ? all(floor) : first(floor), {
          model_id: opts.model_id,
          image: { width: 2000, height: 640 },
        });
      },
    });
    return { ...res, asked };
  }

  it('asks once for every candidate when confidence goes under the cut, and keeps the first answer above its cut', async () => {
    const { target, asked } = await openBusy(0.2);
    expect(rowsOf(target)).toHaveLength(3);
    expect(asked).toEqual([1000]);
    expect(textOf(target.querySelector('.vfoot, .vb-facts'))).toContain('of 1,000+ candidates');

    setConf(target, 0.5);
    setConf(target, 0.21);
    await sleep();
    expect(asked).toEqual([1000]);

    setConf(target, 0.1);
    await until(() => rowsOf(target).length === 8, 'all candidates boxes');
    expect(asked).toEqual([1000, 30_000]);
    expect(textOf(target.querySelector('.vfoot, .vb-facts'))).toContain('of 1,005 candidates');

    setConf(target, 0.05);
    setConf(target, 0.01);
    await sleep();
    expect(asked).toEqual([1000, 30_000]);
  });

  it('asks again for a kept answer when reopened, and does not complete an answer replaced by another backend', async () => {
    const { target, api, view, asked } = await openBusy(0.2, 'hang');
    setConf(target, 0.1);
    await until(() => asked.length === 2, 'request for every candidate');
    view.unmount();

    const { target: t2, view: v2 } = mountPg({ api, path: '#/playground?model=m_shapes_n' });
    await until(() => rowsOf(t2).length === 8, 'every candidate requested again');
    expect(asked).toEqual([1000, 30_000, 30_000]);
    v2.unmount();
    session.set(null);

    const b2 = await openBusy(0.2);
    const inPage: number[] = [];
    b2.api.predictInPage = (_input, opts) => (inPage.push(opts.max_det ?? 300), new Promise(() => {}));
    await chooseRunOn(b2.target, 'CPU');
    await until(() => inPage.length === 1, 'CPU prediction');
    setConf(b2.target, 0.1);
    await sleep();
    flushSync();
    expect(inPage).toEqual([1000]);
    expect(b2.asked).toEqual([1000]);
  });

  it('asks for the model file when the browser cannot get every candidate from server weights', async () => {
    const api = new MockApi('normal', 0);
    api.imageUrl = async () => 'data:,';
    api.predictInPage = async (_input, opts) => {
      if ((opts.max_det ?? 300) > 1000) throw new ApiError(501, 'not_implemented', 'This server cannot send weights.');
      return makePred(first(0.2), { model_id: opts.model_id, image: { width: 2000, height: 640 }, device: 'cpu' });
    };
    const { target } = mountPg({ api, path: '#/playground?model=m_shapes_n' });
    await chooseRunOn(target, 'CPU');
    (await until(() => target.querySelector<HTMLButtonElement>('button.sample'), 'sample')).click();
    await until(() => rowsOf(target).length === 3, 'first answer');
    setConf(target, 0.1);
    await until(() => target.textContent?.includes('Choose .folo file'), 'request for model file');
  });

  it('says when every candidate could not be loaded, Retry asks again, and clears failure on clear/unmount', async () => {
    const shown = vi.spyOn(toast, 'show');
    const { target, asked, view } = await openBusy(0.2, 'fail');
    setConf(target, 0.1);
    const t = await until(() => shown.mock.calls.map((c) => c[0]).find((x) => x.title === 'Could not load every candidate'), 'error toast');
    expect(t.detail).toContain('below 0.20 may be missing');
    expect(rowsOf(target)).toHaveLength(3);
    expect(textOf(target.querySelector('.vfoot, .vb-facts'))).toContain('1,000+ candidates');
    t.action!.run();
    await until(() => rowsOf(target).length === 8, 'every candidate after Retry');
    expect(asked).toEqual([1000, 30_000, 30_000]);
    view.unmount();
    session.set(null);

    const live = () => toast.items.filter((x) => x.title === 'Could not load every candidate').length;
    const { target: t2, view: v2 } = await openBusy(0.2, 'fail');
    setConf(t2, 0.1);
    await until(() => live() === 1, 'error shown');
    t2.querySelector<HTMLButtonElement>('button[aria-label="Clear image"]')!.click();
    await until(() => live() === 0, 'error cleared with image');
    v2.unmount();
    session.set(null);

    const { target: t3, view: v3 } = await openBusy(0.2, 'fail');
    setConf(t3, 0.1);
    await until(() => live() === 1, 'error again');
    v3.unmount();
    expect(live()).toBe(0);
  });
});

describe('Playground: the session', () => {
  const link = (ds: string, img: string, at: number, rest: string) =>
    parse(`#/playground?${rest}&dataset=${ds}&image=${encodeURIComponent(img)}&split=val&at=${at}`);

  it('keeps the image, result and thresholds across unmount/remount, and opens linked dataset images', async () => {
    const { target, api, view, predictSpy } = await runSample('normal', 'm_hard_s');
    setConf(target, 0.5);
    const count = rowsOf(target).length;
    view.unmount();

    predictSpy.mockClear();
    const { target: t2, view: v2 } = mountPg({ api, path: '#/playground' });
    await until(() => rowsOf(t2).length === count, 'same detections');
    expect(t2.querySelector<HTMLInputElement>('.slider input[type="range"]')!.value).toBe('0.5');
    expect(t2.querySelector('button.sample')).toBeNull();
    expect(predictSpy).not.toHaveBeenCalled();
    v2.unmount();
    session.set(null);

    const { ds, images } = await firstDatasetImages(api, 3);
    const img = images[2]!;
    const { target: t3 } = mountPg({
      api,
      path: `#/playground?model=m_hard_s&dataset=${ds.id}&image=${encodeURIComponent(img.id)}&split=val&conf=0.4`,
    });
    await until(() => t3.querySelector('#pg-panel tbody tr'), 'detections');
    expect(session.get()?.source).toMatchObject({ kind: 'dataset', img: { id: img.id }, at: 2 });
    expect(t3.querySelector<HTMLInputElement>('.slider input[type="range"]')!.value).toBe('0.4');
  });

  it('follows a URL changed while it is open', async () => {
    const api = new MockApi('normal', 0);
    api.imageUrl = async () => 'data:,';
    const { ds, images: [, a, b] } = await firstDatasetImages(api, 3);
    const { target, predictSpy } = mountPg({
      api,
      path: `#/playground?model=m_hard_s&conf=0.4&dataset=${ds.id}&image=${encodeURIComponent(a!.id)}&split=val&at=1`,
    });
    const last = () => predictSpy.mock.calls.at(-1);
    await until(() => target.querySelector('#pg-panel tbody tr') && last()?.[1].model_id === 'm_hard_s', "A's detections");

    setInput(target.querySelector<HTMLSelectElement>('.model-pick select')!, 'm_shapes_n', 'change');
    await until(() => last()?.[1].model_id === 'm_shapes_n', 'picked model');

    const to = link(ds.id, b!.id, 2, 'model=m_hard_s&conf=0.8');
    location.hash = `#${to.path}?${to.query}`;
    await until(() => router.route.query.get('image') === b!.id, 'route updated');
    const onB = () =>
      (last()?.[0] as { image_id?: string } | undefined)?.image_id === b!.id && last()?.[1].model_id === 'm_hard_s';
    await until(() => onB() && session.get()?.pred?.model_id === 'm_hard_s', "B's detections");
    expect(session.get()?.source).toMatchObject({ img: { id: b!.id } });
    expect(target.querySelector<HTMLInputElement>('.slider input[type="range"]')!.value).toBe('0.8');
    await waitUrlSettled();
    expect(Object.fromEntries(router.route.query)).toMatchObject({ model: 'm_hard_s', image: b!.id, conf: '0.8' });
    expect(session.get()?.source).toMatchObject({ img: { id: b!.id } });
  });

  it('takes the defaults from a followed URL that names no thresholds, on Back and Forward', async () => {
    const api = new MockApi('normal', 0);
    api.imageUrl = async () => 'data:,';
    const { ds, images: [, a] } = await firstDatasetImages(api, 2);
    const plain = link(ds.id, a!.id, 1, 'model=m_hard_s');
    const tuned = link(ds.id, a!.id, 1, 'model=m_hard_s&conf=0.8&iou=0.9&max=20');
    location.hash = `#${plain.path}?${plain.query}`;
    const { target } = mountPg({ api, path: `#${plain.path}?${plain.query}` });
    await until(() => target.querySelector('#pg-panel tbody tr'), "A's detections");

    const thresholds = () => [session.get()!.conf, session.get()!.iou, session.get()!.maxDet];
    const written = () => ['conf', 'iou', 'max'].map((p) => router.route.query.get(p));
    expect(thresholds()).toEqual([0.25, 0.7, 300]);

    location.hash = `#${tuned.path}?${tuned.query}`;
    await until(() => router.route.query.get('conf') === '0.8' && thresholds()[0] === 0.8, 'tuned');
    expect(thresholds()).toEqual([0.8, 0.9, 20]);
    await waitUrlSettled();
    expect(written()).toEqual(['0.8', '0.9', '20']);

    history.back();
    await until(() => router.route.query.get('conf') === null && thresholds()[0] === 0.25, 'defaults on Back');
    expect(thresholds()).toEqual([0.25, 0.7, 300]);
    expect(target.querySelector<HTMLInputElement>('.slider input[type="range"]')!.value).toBe('0.25');
    await waitUrlSettled();
    expect(written()).toEqual([null, null, null]);

    history.forward();
    await until(() => router.route.query.get('conf') === '0.8' && thresholds()[0] === 0.8, 'tuned on Forward');
    expect(thresholds()).toEqual([0.8, 0.9, 20]);
    await waitUrlSettled();
    expect(written()).toEqual(['0.8', '0.9', '20']);
  });

  it('keeps an image chosen while a linked one loads', async () => {
    const api = new MockApi('normal', 0);
    api.imageUrl = async () => 'data:,';
    const slow = makeDeferred();
    const origDataset = api.dataset.bind(api);
    api.dataset = async (id) => (await slow.promise, origDataset(id));
    const { ds, images } = await firstDatasetImages(api, 6);
    const linked = images[5]!;
    await openPlaygroundSample(pg, {
      api,
      path: `#/playground?model=m_hard_s&dataset=${ds.id}&image=${encodeURIComponent(linked.id)}&split=val&at=5`,
    });

    const chosen = (session.get()?.source as { img: { id: string } }).img.id;
    expect(chosen).not.toBe(linked.id);
    slow.resolve();
    await waitUrlSettled();
    expect(session.get()?.source).toMatchObject({ img: { id: chosen } });
    expect(router.route.query.get('image')).toBe(chosen);
  });
});

describe('Playground: errors, cold note, model caption, and initial model selection', () => {
  it('shows failed prediction in place with no toast, and shows cold note only on first call', async () => {
    const { target: t1, view: v1 } = await openPlaygroundSample(pg, {
      path: '#/playground?model=m_hard_s',
      waitForRows: false,
      predict: async () => {
        throw new ApiError(422, 'image_decode_failed', 'not an image', 'send a JPEG, PNG, BMP or WebP file');
      },
    });
    await until(() => t1.querySelector('.notice'), 'the notice');
    expect(t1.querySelector('.notice .title')?.textContent).toBe('Prediction failed');
    expect(toast.items).toEqual([]);
    v1.unmount();
    session.set(null);

    const { target, api } = await runSample('normal', 'm_hard_s', false);
    const note = await until(() => target.querySelector('p.cold'), 'the cold note');
    expect(note.textContent).toBe('Includes loading the model: the next image runs faster.');
    expect(note.parentElement!.querySelector('.rate')).toBeNull();
    const { ds, images } = await firstDatasetImages(api, 2);
    const p = await api.predict({ kind: 'dataset', dataset_id: ds.id, image_id: images[1]!.id }, { model_id: 'm_hard_s' });
    expect(p.cold).toBeUndefined();
  });

  it('keeps model caption without score, picks best model, notifies on vanished link, and clears image toast on next image', async () => {
    const api = new MockApi('normal', 0);
    const models = api.models.bind(api);
    api.models = async () =>
      (await models()).map((m) =>
        m.id === 'm_hard_s'
          ? { ...m, metrics: null }
          : m.name.startsWith('fasteners') && m.metrics
            ? { ...m, metrics: { ...m.metrics, map50_95: 0 } }
            : m,
      );

    const { target: t1, view: v1 } = mountPg({ api, path: '#/playground?model=m_hard_s' });
    expect((await until(() => t1.querySelector('#model-meta'), 'caption')).textContent).toBe('Not evaluated');
    v1.unmount();

    const best = [...(await api.models())].sort(betterModel)[0]!;
    expect(best.name).not.toMatch(/^fasteners/);
    const { target: t2, view: v2 } = mountPg({ api, path: '#/playground' });
    expect(await until(() => t2.querySelector<HTMLSelectElement>('select')?.value, 'best model')).toBe(best.id);
    v2.unmount();

    const { target: t3, view: v3 } = mountPg({ path: '#/playground?model=m_gone&conf=0.4' });
    const shown = await until(() => t3.querySelector<HTMLSelectElement>('select')?.value, 'fallback model');
    const name = (await hub.api.models()).find((m) => m.id === shown)!.name;
    await until(() => toast.items.length, 'vanished toast');
    expect(toast.items.map((t) => [t.title, t.detail])).toEqual([
      ['The linked model was not found', `It was deleted or the link is wrong. Showing ${name} instead.`],
    ]);
    v3.unmount();
    clearToasts();

    toast.error(new Error('fake.jpg could not be opened'), 'Unsupported image', { key: 'image' });
    toast.info('Something else');
    await runSample('normal', 'm_shapes_s', false);
    expect(toast.items.map((t) => t.title)).toEqual(['Something else']);
  });
});

describe('Playground: the rail (from 1024 px)', () => {
  it('renders rail controls, selected coordinates, class toggles, narrow-viewport fallback, and o2o note', async () => {
    const { target, view } = await runSample('normal', 'm_hard_s');
    await until(() => rowsOf(target).length > 1, 'detections');
    const rail = target.querySelector('aside.rail')!;
    expect(rail.getAttribute('aria-label')).toBe('Model and results');
    expect(target.querySelector('.page header select')).toBeNull();
    expect(rail.querySelector('select')).not.toBeNull();
    expect(rail.querySelectorAll('.slider').length).toBe(3);
    expect(textOf(rail.querySelector('#pg-thresholds'))).toBe('Thresholds');
    expect(rail.querySelector('[role="group"][aria-label="Show on the image"]')).not.toBeNull();
    expect(rail.querySelector('#pg-panel')).not.toBeNull();
    expect(textOf(rail.querySelector('#pg-timing'))).toContain('Timing');
    expect(btn(target, 'Open image', '.page header button')).toBeDefined();
    expect(target.querySelector('.vfoot')).toBeNull();
    const facts = [...target.querySelectorAll('.vb-facts .fi')].map(textOf);
    expect(facts[0]).toMatch(/^\d+ shown of [\d,]+\+? candidates$/);
    expect(facts.at(-1)).toMatch(/^[\d.]+ ms$/);

    expect([...target.querySelectorAll('#pg-panel thead th')].map(textOf)).toEqual(['Class', 'Size (px)', 'Confidence']);
    expect(textOf(target.querySelector('.sel-line'))).toBe('Select a box for its coordinates');
    click(rowsOf(target)[1]!);
    expect(textOf(target.querySelector('.sel-line'))).toMatch(/^Box x1 \d+ · y1 \d+ · x2 \d+ · y2 \d+$/);

    const initial = rowsOf(target).length;
    clickTab(target, 'Classes');
    const toggles = [...target.querySelectorAll<HTMLButtonElement>('#pg-panel ul.counts button[aria-pressed]')];
    expect(toggles.length).toBeGreaterThan(1);
    click(toggles[0]!);
    expect(textOf(target.querySelector('.vb-facts'))).toContain('1 class hidden');
    clickTab(target, 'Detections');
    expect(rowsOf(target).length).toBeLessThan(initial);

    clickTab(target, 'Classes');
    setViewportWidth(820);
    await until(() => !target.querySelector('aside.rail'), 'panels under image');
    const tabs = [...target.querySelectorAll<HTMLElement>('[role="tablist"][aria-label="Result views"] [role="tab"]')];
    expect(tabs.map((t) => t.textContent?.replace(/\d+/g, '').trim())).toEqual(['Detections', 'JSON']);
    expect(tabs.map((t) => t.getAttribute('aria-selected'))).toEqual(['true', 'false']);
    expect(tabs.map((t) => t.getAttribute('tabindex'))).toEqual(['0', '-1']);
    view.unmount();
    session.set(null);

    setViewportWidth(1280);
    const { target: t2 } = await runSample('normal', 'm_shapes_s');
    const rail2 = t2.querySelector('aside.rail')!;
    expect([...rail2.querySelectorAll('.no-nms span')].map(textOf)).toEqual(['Overlap (IoU)', 'Not used · end-to-end model']);
    expect(rail2.querySelectorAll('.slider').length).toBe(2);
  });

  it('clears predicting state on mid-flight clear and clears stale error when active model disappears', async () => {
    const pending = makeDeferred<Awaited<ReturnType<MockApi['predict']>>>();
    const { target, view } = await openPlaygroundSample(pg, {
      path: '#/playground?model=m_hard_s',
      waitForRows: false,
      predict: () => pending.promise,
    });
    await until(() => target.querySelector('.t-sk'), 'predicting skeleton');
    click(target.querySelector<HTMLButtonElement>('button[aria-label="Clear image"]')!);
    expect(target.querySelector('.t-sk')).toBeNull();
    expect(textOf(target.querySelector('section[aria-labelledby="pg-timing"]'))).toContain('Timing appears after a run.');

    pending.resolve(makePred([], { model_id: 'm_hard_s', device: 'cpu', cold: false }));
    await sleep(0);
    flushSync();
    expect(target.querySelector('.t-sk')).toBeNull();
    expect(textOf(target.querySelector('section[aria-labelledby="pg-timing"]'))).toContain('Timing appears after a run.');
    view.unmount();
    session.set(null);

    const { target: t2 } = await runSample('oom', 'm_shapes_s', false);
    await until(() => t2.querySelector('.notice .title')?.textContent === 'Prediction failed', 'oom notice');
    const emptyApi = new MockApi('empty', 0);
    const predictSpy = vi.spyOn(emptyApi, 'predict');
    hub.api = emptyApi;
    router.route = parse('#/playground');
    hub.epoch++;
    await until(() => t2.querySelector('.notice') === null, 'stale notice cleared');
    expect(predictSpy).not.toHaveBeenCalled();
  });

  it('offers Show all classes instead of Lower the threshold when every class is hidden or maxDet is saturated, and keeps focus across transitions', async () => {
    const { target, view } = await runSample('normal', 'm_shapes_s');
    const initial = rowsOf(target).length;
    expect(initial).toBeGreaterThan(0);

    clickTab(target, 'Classes');
    for (const b of target.querySelectorAll<HTMLButtonElement>('#pg-panel ul.counts button[aria-pressed]')) b.click();
    flushSync();
    clickTab(target, 'Detections');
    const ph = target.querySelector<HTMLElement>('#pg-panel p.placeholder')!;
    expect(textOf(ph)).toContain('hidden by the class filter');
    expect(textOf(ph)).not.toContain('Lower the threshold');
    click(btn(ph, /^Show all classes$/));
    expect(rowsOf(target)).toHaveLength(initial);
    view.unmount();
    session.set(null);

    // maxDet=1 saturated by hidden circle (0.90) suppresses Lower the threshold.
    const twoBoxes = (circleScore: number) =>
      makePred([makeBox(0, 'circle', circleScore, 10, 10, 100, 100), makeBox(1, 'square', 0.15, 120, 120, 200, 200)], {
        model_id: 'm_shapes_s',
        image: { width: 640, height: 640 },
        device: 'cpu',
        cold: false,
      });
    const { target: t2, view: v2 } = await openPlaygroundSample(pg, {
      path: '#/playground?model=m_shapes_s&conf=0.25&max=1',
      predict: async () => twoBoxes(0.9),
    });
    expect(rowsOf(t2)).toHaveLength(1);
    clickTab(t2, 'Classes');
    click(t2.querySelector<HTMLButtonElement>('#pg-panel ul.counts button[aria-pressed]')!);
    clickTab(t2, 'Detections');
    const ph2 = t2.querySelector<HTMLElement>('#pg-panel p.placeholder')!;
    expect(textOf(ph2)).toContain('1 detection is hidden by the class filter');
    expect(textOf(ph2)).not.toContain('Lower the threshold');
    click(btn(ph2, /^Show all classes$/));
    expect(rowsOf(t2)).toHaveLength(1);
    v2.unmount();
    session.set(null);

    // Keyboard focus stays on Lower the threshold across 0.80 -> 0.40 -> 0.20 (admits hidden circle) -> 0.10 (shows square).
    const { target: t3 } = await openPlaygroundSample(pg, {
      path: '#/playground?model=m_shapes_s&conf=0.25',
      predict: async () => twoBoxes(0.3),
    });
    clickTab(t3, 'Classes');
    click(t3.querySelector<HTMLButtonElement>('#pg-panel ul.counts button[aria-pressed]')!);
    setConf(t3, 0.8);
    clickTab(t3, 'Detections');

    const lowerBtn = () => btn(t3, /^Lower the threshold$/, '#pg-panel p.placeholder button');
    const lb = lowerBtn();
    lb.focus();
    expect(document.activeElement).toBe(lb);

    click(lb);
    expect(textOf(t3.querySelector('#pg-panel p.placeholder'))).toContain('0.40');
    expect(lowerBtn()).toBe(lb);
    expect(document.activeElement).toBe(lb);

    click(lb);
    const ph3 = textOf(t3.querySelector('#pg-panel p.placeholder'));
    expect(ph3).toContain('1 detection is hidden by the class filter');
    expect(ph3).toContain('Show all classes');
    expect(lowerBtn()).toBe(lb);
    expect(document.activeElement).toBe(lb);

    click(lb);
    expect(rowsOf(t3)).toHaveLength(1);
  });
});
