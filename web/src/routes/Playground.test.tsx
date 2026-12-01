// @vitest-environment happy-dom
// Playground integration tests: failure notice & focus, phone/tablet sheets, row selection, browser runtime probing,
// o2o/o2m NMS, busy-image candidate expansion, URL/history session sync, cold notes, and rail/filter focus transitions.
import { flush as flushSync } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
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
import { q, qa, resetSubcase, saveRouteState, teardownRoute } from './routeTestHarness.testing';

const pg = () => <Playground />;
const mountPg = (opts: MountOpts = {}) => mountPlaygroundView(pg, opts);
const runSample = (scenario: Scenario, model: string, waitForRows = true) =>
  openPlaygroundSample(pg, { scenario, path: `#/playground?model=${model}`, waitForRows });
const rowsOf = (root: ParentNode) => qa<HTMLTableRowElement>('#pg-panel tbody tr', root);
const setConf = (root: ParentNode, v: number) => setInput(q<HTMLInputElement>('.slider input[type="range"]', root)!, String(v));
const drop = (v: { unmount(): void }, clear = true) => { v.unmount(); if (clear) session.set(null); };

beforeEach(saveRouteState);
afterEach(() => {
  try {
    cleanupPlayground();
  } finally {
    teardownRoute();
  }
});

describe('Playground: errors, responsive sheets, selection, runtime probe, and o2o vs o2m', () => {
  it('shows a failed prediction notice once above the stage, focuses its title, and opens phone/tablet threshold controls', async () => {
    const { target, view } = await runSample('oom', 'm_shapes_s', false);
    const notice = await until(() => q('.notice', target), 'the notice');
    const title = q<HTMLElement>('.title', notice);
    expect(title).not.toBeNull();
    const foot = textOf(q('.vfoot, .vb-facts', target));
    expect([
      q('.stage .notice, .stage [role="alert"]', target),
      notice.nextElementSibling?.classList.contains('stage'),
      notice.previousElementSibling?.classList.contains('vbar'),
      title!.textContent,
      foot.includes('shapes-s-best on the server'),
      Boolean(q('#pg-panel .placeholder', target)),
      qa('button', notice).map((b) => b.textContent?.trim()).filter((t) => t !== 'Technical details'),
    ]).toEqual([null, true, true, 'Prediction failed', true, true, ['Run in this browser', 'Use shapes-n-best', 'Retry']]);
    expect(document.activeElement).toBe(title);
    for (const s of ['Prediction failed', 'out of GPU memory', 'Waiting']) expect(foot).not.toContain(s);
    drop(view);

    // Phone Thresholds sheet (o2m vs o2o) and tablet popover with Escape focus return.
    setViewportWidth(390);
    const { target: t1, view: v1 } = await runSample('normal', 'm_hard_s');
    btn(t1, 'Thresholds', '.more-btn button').click();
    const sheet = await until(() => q('#pg-more', t1), 'phone sheet');
    expect([sheet.classList.contains('pop'), Boolean(q('.slider input', sheet)), qa('.slider', sheet).length]).toEqual([false, true, 3]);
    drop(v1);

    const { target: t2, view: v2 } = await runSample('normal', 'm_shapes_s');
    expect(q('.vfoot', t2)?.textContent).not.toContain('IoU');
    btn(t2, 'Thresholds', '.more-btn button').click();
    const sheet2 = await until(() => q('#pg-more', t2), 'o2o sheet');
    expect([qa('.slider', sheet2).length, q('.no-nms', sheet2)?.textContent?.includes('Not used · end-to-end model')]).toEqual([2, true]);
    drop(v2);

    setViewportWidth(820);
    const { target: t3, view: v3 } = await runSample('normal', 'm_hard_s');
    expect(q('.qconf .qiou', t3)).not.toBeNull();
    const moreBtn = btn(t3, 'More settings', '.more-btn button');
    moreBtn.click();
    const pop = await until(() => q<HTMLElement>('#pg-more', t3), 'popover');
    expect([pop.classList.contains('pop'), q('.sheet-handle', pop)]).toEqual([true, null]);
    await until(() => document.activeElement === pop, 'focus in popover');
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    flushSync();
    expect(q('#pg-more', t3)).toBeNull();
    expect(document.activeElement).toBe(moreBtn);
    drop(v3);

    const { target: t4 } = await runSample('normal', 'm_shapes_s');
    const qconf = q('.qconf', t4)!;
    expect([qconf.classList.contains('single'), q('.qiou', qconf), qa('.slider', qconf).length, q('.vfoot', t4)?.textContent?.includes('IoU')]).toEqual([true, null, 1, false]);
    btn(t4, 'More settings', '.more-btn button').click();
    expect(q('.no-nms', await until(() => q<HTMLElement>('#pg-more', t4), 'o2o pop'))?.textContent).toContain('Not used · end-to-end model');
  });

  it('picks a row with aria-selected, probes browser runtime cleanly, and separates o2o vs o2m NMS', async () => {
    const { target, view } = await runSample('normal', 'm_hard_s');
    await until(() => rowsOf(target).length > 1, 'multiple detections');
    const rows = rowsOf(target);
    expect(rows.some((r) => r.hasAttribute('aria-selected'))).toBe(false);
    const cell = q('.score .num', rows[1]!)!.textContent!;
    click(rows[1]!);
    expect([
      rows.map((r) => r.getAttribute('aria-selected')),
      rows[1]!.getAttribute('aria-label')?.includes(`score ${cell},`),
      q('.pick-line', target)?.textContent?.includes(cell),
    ]).toEqual([rows.map((_, i) => (i === 1 ? 'true' : null)), true, true]);
    drop(view);

    // Browser runtime visibility: absent -> hidden; present -> CPU; remote web_wasm -> HEAD probe.
    const { target: tNo, view: vNo } = mountPg({ scenario: 'no-wasm', path: '#/playground?model=m_shapes_s' });
    await until(() => q('.model-pick', tNo) && !q('.runon', tNo), 'Run on hidden');
    expect(tNo.textContent).not.toContain('in-browser runtime');
    drop(vNo, false);

    const { target: tCpu, view: vCpu } = mountPg({ scenario: 'normal', path: '#/playground?model=m_shapes_s' });
    const g = await until(() => q('[role="radiogroup"][aria-label="Run the model on"]', tCpu), 'Run on');
    await until(() => !btn(g, /^CPU$/).disabled, 'CPU offered');
    expect(q('#runon-note', tCpu)?.textContent ?? '').not.toContain('runtime');
    drop(vCpu, false);

    const prevServerUrl = prefs.serverUrl;
    prefs.serverUrl = 'http://gpu-box:7878';
    resetWasmProbe();
    const fetchSpy = vi.fn(async () => new Response(null, { status: 404 }));
    vi.stubGlobal('fetch', fetchSpy);
    const liveApi = new MockApi('normal', 0);
    Object.defineProperty(liveApi, 'mock', { value: false });
    const { target: tRem, view: vRem } = mountPg({ api: liveApi, mode: 'live', path: '#/playground?model=m_shapes_s' });
    await until(() => q('.model-pick', tRem) && !q('.runon', tRem), 'remote Run on hidden');
    expect((await liveApi.system()).features).toContain('web_wasm');
    expect(fetchSpy).toHaveBeenCalledWith(expect.stringContaining('folo-wasm/folo_wasm_bg.wasm'), { method: 'HEAD' });
    drop(vRem, false);
    prefs.serverUrl = prevServerUrl;
    resetWasmProbe();
    resetSubcase();

    for (const [model, head, expectedRows] of [['m_shapes_s', 'o2o', 2], ['m_shapes_n', 'o2m', 1]] as const) {
      session.set(null);
      const { target: tM, api, view: vM } = await openPlaygroundSample(pg, {
        path: `#/playground?model=${model}`,
        predict: async (_input, opts) =>
          makePred([makeBox(0, 'circle', 0.9, 0, 0, 100, 100), makeBox(0, 'circle', 0.8, 5, 0, 105, 100)], { model_id: opts.model_id, image: { width: 640, height: 640 } }),
      });
      expect([(await api.model(model)).head, rowsOf(tM).length]).toEqual([head, expectedRows]);
      drop(vM, false);
    }
  });
});

describe('Playground: busy image (>1000 candidates)', () => {
  const first = (floor: number) => Array.from({ length: 1000 }, (_, i) => makeBox(0, 'circle', 0.9 - ((0.9 - floor) * i) / 999, (i % 3) * 200, 0, (i % 3) * 200 + 100, 100));
  const all = (floor: number) => [...first(floor), ...[1, 2, 3, 4, 5].map((k) => makeBox(0, 'circle', 0.15, 600 + k * 200, 0, 700 + k * 200, 100))];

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
        return makePred((opts.max_det ?? 300) > 1000 ? all(floor) : first(floor), { model_id: opts.model_id, image: { width: 2000, height: 640 } });
      },
    });
    return { ...res, asked };
  }

  it('expands once below cut, re-requests across reopen, ignores superseded backend, prompts for .folo on 501, and handles failure toasts', async () => {
    const { target, asked, view } = await openBusy(0.2);
    expect([rowsOf(target).length, asked, textOf(q('.vfoot, .vb-facts', target)).includes('of 1,000+ candidates')]).toEqual([3, [1000], true]);
    setConf(target, 0.5); setConf(target, 0.21); await sleep();
    expect(asked).toEqual([1000]);
    setConf(target, 0.1);
    await until(() => rowsOf(target).length === 8, 'all candidates');
    expect([asked, textOf(q('.vfoot, .vb-facts', target)).includes('of 1,005 candidates')]).toEqual([[1000, 30_000], true]);
    setConf(target, 0.05); setConf(target, 0.01); await sleep();
    expect(asked).toEqual([1000, 30_000]);
    drop(view);

    const b1 = await openBusy(0.2, 'hang');
    setConf(b1.target, 0.1);
    await until(() => b1.asked.length === 2, 'request all');
    drop(b1.view, false);
    const { target: t2, view: v2 } = mountPg({ api: b1.api, path: '#/playground?model=m_shapes_n' });
    await until(() => rowsOf(t2).length === 8, 're-requested');
    expect(b1.asked).toEqual([1000, 30_000, 30_000]);
    drop(v2);

    const b2 = await openBusy(0.2);
    const inPage: number[] = [];
    b2.api.predictInPage = (_i, opts) => (inPage.push(opts.max_det ?? 300), new Promise(() => {}));
    await chooseRunOn(b2.target, 'CPU');
    await until(() => inPage.length === 1, 'CPU pred');
    setConf(b2.target, 0.1); await sleep(); flushSync();
    expect([inPage, b2.asked]).toEqual([[1000], [1000]]);
    drop(b2.view);

    const api = new MockApi('normal', 0);
    api.imageUrl = async () => 'data:,';
    api.predictInPage = async (_i, opts) => {
      if ((opts.max_det ?? 300) > 1000) throw new ApiError(501, 'not_implemented', 'This server cannot send weights.');
      return makePred(first(0.2), { model_id: opts.model_id, image: { width: 2000, height: 640 }, device: 'cpu' });
    };
    const { target: t3, view: v3 } = mountPg({ api, path: '#/playground?model=m_shapes_n' });
    await chooseRunOn(t3, 'CPU');
    (await until(() => q<HTMLButtonElement>('button.sample', t3), 'sample')).click();
    await until(() => rowsOf(t3).length === 3, 'first answer');
    setConf(t3, 0.1);
    await until(() => t3.textContent?.includes('Choose .folo file'), 'model file prompt');
    drop(v3);

    // Expansion failure toast with Retry, cleared on Clear image or unmount.
    const shown = vi.spyOn(toast, 'show');
    const bFail = await openBusy(0.2, 'fail');
    setConf(bFail.target, 0.1);
    const t = await until(() => shown.mock.calls.map((c) => c[0]).find((x) => x.title === 'Could not load every candidate'), 'error toast');
    expect([t.detail?.includes('below 0.20 may be missing'), rowsOf(bFail.target).length, textOf(q('.vfoot, .vb-facts', bFail.target)).includes('1,000+ candidates')]).toEqual([true, 3, true]);
    t.action!.run();
    await until(() => rowsOf(bFail.target).length === 8, 'after Retry');
    expect(bFail.asked).toEqual([1000, 30_000, 30_000]);
    drop(bFail.view);

    const live = () => toast.items.filter((x) => x.title === 'Could not load every candidate').length;
    const bClr = await openBusy(0.2, 'fail');
    setConf(bClr.target, 0.1);
    await until(() => live() === 1, 'error shown');
    q<HTMLButtonElement>('button[aria-label="Clear image"]', bClr.target)!.click();
    await until(() => live() === 0, 'cleared with image');
    drop(bClr.view);

    const bUnm = await openBusy(0.2, 'fail');
    setConf(bUnm.target, 0.1);
    await until(() => live() === 1, 'error again');
    bUnm.view.unmount();
    expect(live()).toBe(0);
  });
});

describe('Playground: session, URL/history sync, cold note, and initial model selection', () => {
  const link = (ds: string, img: string, at: number, rest: string) =>
    parse(`#/playground?${rest}&dataset=${ds}&image=${encodeURIComponent(img)}&split=val&at=${at}`);

  it('persists session across remount, opens deep links, follows live URL changes, and restores defaults on Back/Forward', async () => {
    const { target, api, view, predictSpy } = await runSample('normal', 'm_hard_s');
    setConf(target, 0.5);
    const count = rowsOf(target).length;
    drop(view, false);

    predictSpy.mockClear();
    const { target: t2, view: v2 } = mountPg({ api, path: '#/playground' });
    await until(() => rowsOf(t2).length === count, 'same detections');
    expect([q<HTMLInputElement>('.slider input[type="range"]', t2)!.value, q('button.sample', t2), predictSpy.mock.calls.length]).toEqual(['0.5', null, 0]);
    drop(v2);

    const { ds, images } = await firstDatasetImages(api, 3);
    const img = images[2]!;
    const { target: t3, view: v3 } = mountPg({ api, path: `#/playground?model=m_hard_s&dataset=${ds.id}&image=${encodeURIComponent(img.id)}&split=val&conf=0.4` });
    await until(() => q('#pg-panel tbody tr', t3), 'linked detections');
    expect(session.get()?.source).toMatchObject({ kind: 'dataset', img: { id: img.id }, at: 2 });
    expect(q<HTMLInputElement>('.slider input[type="range"]', t3)!.value).toBe('0.4');
    drop(v3);

    const [, a, b] = images;
    const { target: t4, predictSpy: spy4, view: v4 } = mountPg({
      api, path: `#/playground?model=m_hard_s&conf=0.4&dataset=${ds.id}&image=${encodeURIComponent(a!.id)}&split=val&at=1`,
    });
    const last = () => spy4.mock.calls.at(-1);
    await until(() => q('#pg-panel tbody tr', t4) && last()?.[1].model_id === 'm_hard_s', "A's detections");
    setInput(q<HTMLSelectElement>('.model-pick select', t4)!, 'm_shapes_n', 'change');
    await until(() => last()?.[1].model_id === 'm_shapes_n', 'picked model');
    const to = link(ds.id, b!.id, 2, 'model=m_hard_s&conf=0.8');
    location.hash = `#${to.path}?${to.query}`;
    await until(() => router.route.query.get('image') === b!.id, 'route updated');
    await until(() => (last()?.[0] as { image_id?: string } | undefined)?.image_id === b!.id && last()?.[1].model_id === 'm_hard_s' && session.get()?.pred?.model_id === 'm_hard_s', "B's detections");
    expect([session.get()?.source, q<HTMLInputElement>('.slider input[type="range"]', t4)!.value]).toEqual([expect.objectContaining({ img: expect.objectContaining({ id: b!.id }) }), '0.8']);
    await waitUrlSettled();
    expect(session.get()?.source).toMatchObject({ img: { id: b!.id } });
    expect(Object.fromEntries(router.route.query)).toMatchObject({ model: 'm_hard_s', image: b!.id, conf: '0.8' });
    drop(v4);

    const plain = link(ds.id, a!.id, 1, 'model=m_hard_s');
    const tuned = link(ds.id, a!.id, 1, 'model=m_hard_s&conf=0.8&iou=0.9&max=20');
    location.hash = `#${plain.path}?${plain.query}`;
    const { target: t5 } = mountPg({ api, path: `#${plain.path}?${plain.query}` });
    await until(() => q('#pg-panel tbody tr', t5), 'plain detections');
    const ths = () => [session.get()!.conf, session.get()!.iou, session.get()!.maxDet];
    const written = () => ['conf', 'iou', 'max'].map((p) => router.route.query.get(p));
    expect(ths()).toEqual([0.25, 0.7, 300]);

    location.hash = `#${tuned.path}?${tuned.query}`;
    await until(() => router.route.query.get('conf') === '0.8' && ths()[0] === 0.8, 'tuned');
    expect(ths()).toEqual([0.8, 0.9, 20]);
    await waitUrlSettled();
    expect(written()).toEqual(['0.8', '0.9', '20']);

    history.back();
    await until(() => router.route.query.get('conf') === null && ths()[0] === 0.25, 'Back defaults');
    expect([ths(), q<HTMLInputElement>('.slider input[type="range"]', t5)!.value]).toEqual([[0.25, 0.7, 300], '0.25']);
    await waitUrlSettled();
    expect(written()).toEqual([null, null, null]);

    history.forward();
    await until(() => router.route.query.get('conf') === '0.8' && ths()[0] === 0.8, 'Forward tuned');
    expect(ths()).toEqual([0.8, 0.9, 20]);
    await waitUrlSettled();
    expect(written()).toEqual(['0.8', '0.9', '20']);
  });

  it('keeps an image chosen while a linked one loads, handles 422/cold note, and selects/falls back models cleanly', async () => {
    const api = new MockApi('normal', 0);
    api.imageUrl = async () => 'data:,';
    const slow = makeDeferred();
    const origDs = api.dataset.bind(api);
    api.dataset = async (id) => (await slow.promise, origDs(id));
    const { ds, images } = await firstDatasetImages(api, 6);
    const linked = images[5]!;
    const s1 = await openPlaygroundSample(pg, { api, path: `#/playground?model=m_hard_s&dataset=${ds.id}&image=${encodeURIComponent(linked.id)}&split=val&at=5` });
    const chosen = (session.get()?.source as { img: { id: string } }).img.id;
    expect(chosen).not.toBe(linked.id);
    slow.resolve();
    await waitUrlSettled();
    expect([session.get()?.source, router.route.query.get('image')]).toEqual([expect.objectContaining({ img: expect.objectContaining({ id: chosen }) }), chosen]);
    drop(s1.view);

    // 422 inline notice with no toast; cold note only on first predict.
    const { target: tErr, view: vErr } = await openPlaygroundSample(pg, {
      path: '#/playground?model=m_hard_s', waitForRows: false,
      predict: async () => { throw new ApiError(422, 'image_decode_failed', 'not an image', 'send a JPEG, PNG, BMP or WebP file'); },
    });
    await until(() => q('.notice', tErr), 'notice');
    expect([q('.notice .title', tErr)?.textContent, toast.items]).toEqual(['Prediction failed', []]);
    drop(vErr);

    const { target: tCold, api: cApi, view: vCold } = await runSample('normal', 'm_hard_s', false);
    const note = await until(() => q('p.cold', tCold), 'cold note');
    expect([note.textContent, q('.rate', note.parentElement!)]).toEqual(['Includes loading the model: the next image runs faster.', null]);
    const cDs = await firstDatasetImages(cApi, 2);
    expect((await cApi.predict({ kind: 'dataset', dataset_id: cDs.ds.id, image_id: cDs.images[1]!.id }, { model_id: 'm_hard_s' })).cold).toBeUndefined();
    drop(vCold);

    // Caption without score, best model pick, vanished link toast, and image-key toast dismissal.
    const mApi = new MockApi('normal', 0);
    const origM = mApi.models.bind(mApi);
    mApi.models = async () =>
      (await origM()).map((m) => (m.id === 'm_hard_s' ? { ...m, metrics: null } : m.name.startsWith('fasteners') && m.metrics ? { ...m, metrics: { ...m.metrics, map50_95: 0 } } : m));
    const { target: tCap, view: vCap } = mountPg({ api: mApi, path: '#/playground?model=m_hard_s' });
    expect((await until(() => q('#model-meta', tCap), 'caption')).textContent).toBe('Not evaluated');
    drop(vCap, false);

    const best = [...(await mApi.models())].sort(betterModel)[0]!;
    expect(best.name).not.toMatch(/^fasteners/);
    const { target: tBest, view: vBest } = mountPg({ api: mApi, path: '#/playground' });
    expect(await until(() => q<HTMLSelectElement>('select', tBest)?.value, 'best model')).toBe(best.id);
    drop(vBest, false);

    const { target: tGone, view: vGone } = mountPg({ path: '#/playground?model=m_gone&conf=0.4' });
    const shown = await until(() => q<HTMLSelectElement>('select', tGone)?.value, 'fallback');
    const name = (await hub.api.models()).find((m) => m.id === shown)!.name;
    await until(() => toast.items.length, 'vanished toast');
    expect(toast.items.map((t) => [t.title, t.detail])).toEqual([['The linked model was not found', `It was deleted or the link is wrong. Showing ${name} instead.`]]);
    drop(vGone, false);
    clearToasts();

    toast.error(new Error('fake.jpg could not be opened'), 'Unsupported image', { key: 'image' });
    toast.info('Something else');
    await runSample('normal', 'm_shapes_s', false);
    expect(toast.items.map((t) => t.title)).toEqual(['Something else']);
  });
});

describe('Playground: rail, mid-flight clear, and hidden-class / maxDet focus transitions', () => {
  it('renders rail controls, coordinates, class toggles, narrow fallback, o2o note, and mid-flight/stale-error clearing', async () => {
    const { target, view } = await runSample('normal', 'm_hard_s');
    await until(() => rowsOf(target).length > 1, 'detections');
    const rail = q('aside.rail', target)!;
    const facts = qa('.vb-facts .fi', target).map(textOf);
    expect([
      rail.getAttribute('aria-label'), q('.page header select', target), Boolean(q('select', rail)), qa('.slider', rail).length,
      textOf(q('#pg-thresholds', rail)), Boolean(q('[role="group"][aria-label="Show on the image"]', rail)), Boolean(q('#pg-panel', rail)),
      q('.vfoot', target), textOf(q('#pg-timing', rail)).includes('Timing'), Boolean(btn(target, 'Open image', '.page header button')),
      qa('#pg-panel thead th', target).map(textOf), textOf(q('.sel-line', target)),
    ]).toEqual([
      'Model and results', null, true, 3, 'Thresholds', true, true, null, true, true,
      ['Class', 'Size (px)', 'Confidence'], 'Select a box for its coordinates',
    ]);
    expect(facts[0]).toMatch(/^\d+ shown of [\d,]+\+? candidates$/);
    expect(facts.at(-1)).toMatch(/^[\d.]+ ms$/);
    click(rowsOf(target)[1]!);
    expect(textOf(q('.sel-line', target))).toMatch(/^Box x1 \d+ · y1 \d+ · x2 \d+ · y2 \d+$/);

    const initial = rowsOf(target).length;
    clickTab(target, 'Classes');
    const toggles = qa<HTMLButtonElement>('#pg-panel ul.counts button[aria-pressed]', target);
    expect(toggles.length).toBeGreaterThan(1);
    click(toggles[0]!);
    expect(textOf(q('.vb-facts', target))).toContain('1 class hidden');
    clickTab(target, 'Detections');
    expect(rowsOf(target).length).toBeLessThan(initial);

    clickTab(target, 'Classes');
    setViewportWidth(820);
    await until(() => !q('aside.rail', target), 'narrow');
    const tabs = qa<HTMLElement>('[role="tablist"][aria-label="Result views"] [role="tab"]', target);
    expect([tabs.map((t) => t.textContent?.replace(/\d+/g, '').trim()), tabs.map((t) => t.getAttribute('aria-selected')), tabs.map((t) => t.getAttribute('tabindex'))]).toEqual([
      ['Detections', 'JSON'], ['true', 'false'], ['0', '-1'],
    ]);
    drop(view);

    setViewportWidth(1280);
    const { target: t2, view: v2 } = await runSample('normal', 'm_shapes_s');
    const rail2 = q('aside.rail', t2)!;
    expect([qa('.no-nms span', rail2).map(textOf), qa('.slider', rail2).length]).toEqual([['Overlap (IoU)', 'Not used · end-to-end model'], 2]);
    drop(v2);

    const pending = makeDeferred<Awaited<ReturnType<MockApi['predict']>>>();
    const { target: t3, view: v3 } = await openPlaygroundSample(pg, { path: '#/playground?model=m_hard_s', waitForRows: false, predict: () => pending.promise });
    await until(() => q('.t-sk', t3), 'skeleton');
    click(q<HTMLButtonElement>('button[aria-label="Clear image"]', t3)!);
    expect([q('.t-sk', t3), textOf(q('section[aria-labelledby="pg-timing"]', t3)).includes('Timing appears after a run.')]).toEqual([null, true]);
    pending.resolve(makePred([], { model_id: 'm_hard_s', device: 'cpu', cold: false }));
    await sleep(0); flushSync();
    expect([q('.t-sk', t3), textOf(q('section[aria-labelledby="pg-timing"]', t3)).includes('Timing appears after a run.')]).toEqual([null, true]);
    drop(v3);

    const { target: t4 } = await runSample('oom', 'm_shapes_s', false);
    await until(() => q('.notice .title', t4)?.textContent === 'Prediction failed', 'oom notice');
    const emptyApi = new MockApi('empty', 0);
    const spyEmpty = vi.spyOn(emptyApi, 'predict');
    hub.api = emptyApi; router.route = parse('#/playground'); hub.epoch++;
    await until(() => q('.notice', t4) === null, 'notice cleared');
    expect(spyEmpty).not.toHaveBeenCalled();
  });

  it('offers Show all classes instead of Lower the threshold when all classes are hidden or maxDet is saturated, and keeps focus across transitions', async () => {
    const { target, view } = await runSample('normal', 'm_shapes_s');
    const initial = rowsOf(target).length;
    expect(initial).toBeGreaterThan(0);
    clickTab(target, 'Classes');
    for (const b of qa<HTMLButtonElement>('#pg-panel ul.counts button[aria-pressed]', target)) b.click();
    flushSync();
    clickTab(target, 'Detections');
    const ph = q<HTMLElement>('#pg-panel p.placeholder', target)!;
    expect([textOf(ph).includes('hidden by the class filter'), textOf(ph).includes('Lower the threshold')]).toEqual([true, false]);
    click(btn(ph, /^Show all classes$/));
    expect(rowsOf(target)).toHaveLength(initial);
    drop(view);

    const twoBoxes = (circleScore: number) =>
      makePred([makeBox(0, 'circle', circleScore, 10, 10, 100, 100), makeBox(1, 'square', 0.15, 120, 120, 200, 200)], { model_id: 'm_shapes_s', image: { width: 640, height: 640 }, device: 'cpu', cold: false });
    const { target: t2, view: v2 } = await openPlaygroundSample(pg, { path: '#/playground?model=m_shapes_s&conf=0.25&max=1', predict: async () => twoBoxes(0.9) });
    expect(rowsOf(t2)).toHaveLength(1);
    clickTab(t2, 'Classes');
    click(q<HTMLButtonElement>('#pg-panel ul.counts button[aria-pressed]', t2)!);
    clickTab(t2, 'Detections');
    const ph2 = q<HTMLElement>('#pg-panel p.placeholder', t2)!;
    expect([textOf(ph2).includes('1 detection is hidden by the class filter'), textOf(ph2).includes('Lower the threshold')]).toEqual([true, false]);
    click(btn(ph2, /^Show all classes$/));
    expect(rowsOf(t2)).toHaveLength(1);
    drop(v2);

    const { target: t3 } = await openPlaygroundSample(pg, { path: '#/playground?model=m_shapes_s&conf=0.25', predict: async () => twoBoxes(0.3) });
    clickTab(t3, 'Classes');
    click(q<HTMLButtonElement>('#pg-panel ul.counts button[aria-pressed]', t3)!);
    setConf(t3, 0.8);
    clickTab(t3, 'Detections');
    const lowerBtn = () => btn(t3, /^Lower the threshold$/, '#pg-panel p.placeholder button');
    const lb = lowerBtn();
    lb.focus();
    expect(document.activeElement).toBe(lb);
    click(lb);
    expect(textOf(q('#pg-panel p.placeholder', t3))).toContain('0.40');
    expect(lowerBtn()).toBe(lb);
    expect(document.activeElement).toBe(lb);
    click(lb);
    const ph3 = textOf(q('#pg-panel p.placeholder', t3));
    expect([ph3.includes('1 detection is hidden by the class filter'), ph3.includes('Show all classes')]).toEqual([true, true]);
    expect(lowerBtn()).toBe(lb);
    expect(document.activeElement).toBe(lb);
    click(lb);
    expect(rowsOf(t3)).toHaveLength(1);
  });
});
