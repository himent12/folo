// @vitest-environment happy-dom
// Playground integration tests: failure notice & focus, phone/tablet sheets, row selection, runtime probing, o2o/o2m NMS, busy-image expansion, URL/history sync, and rail/filter focus transitions.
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
import { session } from './playground/session';
import {
  btn, chooseRunOn, cleanupPlayground, clearToasts, click, clickTab, firstDatasetImages,
  makeBox, makeDeferred, makeLiveApi, makePred, mountPlaygroundView, openPlaygroundSample, setInput,
  setViewportWidth, sleep, textOf, until, waitUrlSettled, type MountOpts,
} from './playground/testHelpers';
import { q, qa, resetSubcase, saveRouteState, teardownRoute } from './routeTestHarness.testing';

const mountPg = (opts: MountOpts = {}) => mountPlaygroundView(opts);
const runSample = (scenario: Scenario, model: string, waitForRows = true) => openPlaygroundSample({ scenario, path: `#/playground?model=${model}`, waitForRows });
const rowsOf = (root: ParentNode) => qa<HTMLTableRowElement>('#pg-panel tbody tr', root);
const setConf = (root: ParentNode, v: number) => setInput(q<HTMLInputElement>('.slider input[type="range"]', root)!, String(v));
const drop = (v: { unmount(): void }, clear = true) => { v.unmount(); if (clear) session.set(null); };

beforeEach(saveRouteState);
afterEach(() => { try { cleanupPlayground(); } finally { teardownRoute(); } });

describe('Playground: errors, sheets, selection, runtime probe, and o2o vs o2m', () => {
  it('focuses OOM failure notice above stage and opens phone/tablet threshold controls', async () => {
    const { target, view } = await runSample('oom', 'm_shapes_s', false);
    const notice = await until(() => q('.notice', target), 'notice'), title = q<HTMLElement>('.title', notice);
    expect([
      notice.nextElementSibling?.classList.contains('stage'), title!.textContent, document.activeElement === title,
      qa('button', notice).map((b) => b.textContent?.trim()).filter((t) => t !== 'Technical details'),
    ]).toEqual([true, 'Prediction failed', true, ['Run in this browser', 'Use shapes-n-best', 'Retry']]);
    drop(view);

    setViewportWidth(390);
    const { target: t1, view: v1 } = await runSample('normal', 'm_hard_s');
    btn(t1, 'Thresholds', '.more-btn button').click();
    expect(qa('.slider', await until(() => q('#pg-more', t1), 'phone sheet')).length).toBe(3); drop(v1);
  });

  it('opens tablet More settings popover with Escape restore and hides NMS for o2o models', async () => {
    setViewportWidth(820);
    const { target: t3, view: v3 } = await runSample('normal', 'm_hard_s'), moreBtn = btn(t3, 'More settings', '.more-btn button');
    moreBtn.click(); const pop = await until(() => q<HTMLElement>('#pg-more', t3), 'popover');
    await until(() => document.activeElement === pop, 'focus in popover');
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })); flushSync();
    expect([q('#pg-more', t3), document.activeElement]).toEqual([null, moreBtn]); drop(v3);

    const { target: t4 } = await runSample('normal', 'm_shapes_s');
    expect([q('.qconf', t4)?.classList.contains('single'), q('.qiou', t4)]).toEqual([true, null]);
    btn(t4, 'More settings', '.more-btn button').click();
    expect(q('.no-nms', await until(() => q<HTMLElement>('#pg-more', t4), 'o2o pop'))?.textContent).toContain('Not used · end-to-end model');
  });

  it('selects rows, probes remote browser runtime, and separates o2o vs o2m NMS', async () => {
    const { target, view } = await runSample('normal', 'm_hard_s');
    await until(() => rowsOf(target).length > 1, 'detections');
    const rows = rowsOf(target); click(rows[1]!);
    expect(rows.map((r) => r.getAttribute('aria-selected'))).toEqual(rows.map((_, i) => (i === 1 ? 'true' : null))); drop(view);

    const { target: tNo, view: vNo } = mountPg({ scenario: 'no-wasm', path: '#/playground?model=m_shapes_s' });
    await until(() => q('.model-pick', tNo) && !q('.runon', tNo), 'Run on hidden'); drop(vNo, false);

    const prevServerUrl = prefs.serverUrl; prefs.serverUrl = 'http://gpu-box:7878'; resetWasmProbe();
    const liveApi = makeLiveApi(), { target: tRem, view: vRem } = mountPg({ api: liveApi, mode: 'live', path: '#/playground?model=m_shapes_s' });
    await until(() => q('.model-pick', tRem) && !q('.runon', tRem), 'remote Run on hidden');
    expect(vi.mocked(fetch)).toHaveBeenCalledWith(expect.stringContaining('folo-wasm/folo_wasm_bg.wasm'), { method: 'HEAD' });
    drop(vRem, false); prefs.serverUrl = prevServerUrl; resetWasmProbe(); resetSubcase();

    for (const [model, head, expectedRows] of [['m_shapes_s', 'o2o', 2], ['m_shapes_n', 'o2m', 1]] as const) {
      session.set(null);
      const { target: tM, api, view: vM } = await openPlaygroundSample({ path: `#/playground?model=${model}`, predict: async (_i, o) => makePred([makeBox(0, 'circle', 0.9, 0, 0, 100, 100), makeBox(0, 'circle', 0.8, 5, 0, 105, 100)], { model_id: o.model_id, image: { width: 640, height: 640 } }) });
      expect([(await api.model(model)).head, rowsOf(tM).length]).toEqual([head, expectedRows]); drop(vM, false);
    }
  });
});

describe('Playground: busy image (>1000 candidates) & session/URL sync', () => {
  const first = (floor: number) => Array.from({ length: 1000 }, (_, i) => makeBox(0, 'circle', 0.9 - ((0.9 - floor) * i) / 999, (i % 3) * 200, 0, (i % 3) * 200 + 100, 100));
  const all = (floor: number) => [...first(floor), ...[1, 2, 3, 4, 5].map((k) => makeBox(0, 'circle', 0.15, 600 + k * 200, 0, 700 + k * 200, 100))];
  async function openBusy(floor: number, firstAll: 'answer' | 'hang' | 'fail' = 'answer') {
    const asked: number[] = [];
    const res = await openPlaygroundSample({
      path: '#/playground?model=m_shapes_n',
      predict: async (_i, o) => {
        asked.push(o.max_det ?? 300);
        if ((o.max_det ?? 300) > 1000 && asked.filter((n) => n > 1000).length === 1) {
          if (firstAll === 'hang') await new Promise(() => {});
          if (firstAll === 'fail') throw new ApiError(503, 'busy', 'The GPU is busy.');
        }
        return makePred((o.max_det ?? 300) > 1000 ? all(floor) : first(floor), { model_id: o.model_id, image: { width: 2000, height: 640 } });
      },
    });
    return { ...res, asked };
  }

  it('expands once below cut, re-requests across reopen, prompts .folo on 501, and handles failure toast retry/clear', async () => {
    const { target, asked, view } = await openBusy(0.2);
    expect([rowsOf(target).length, asked]).toEqual([3, [1000]]);
    setConf(target, 0.1); await until(() => rowsOf(target).length === 8, 'all candidates');
    expect([asked, textOf(q('.vfoot, .vb-facts', target)).includes('of 1,005 candidates')]).toEqual([[1000, 30_000], true]); drop(view);

    const b1 = await openBusy(0.2, 'hang'); setConf(b1.target, 0.1); await until(() => b1.asked.length === 2, 'request all'); drop(b1.view, false);
    const { target: t2, view: v2 } = mountPg({ api: b1.api, path: '#/playground?model=m_shapes_n' });
    await until(() => rowsOf(t2).length === 8, 're-requested'); expect(b1.asked).toEqual([1000, 30_000, 30_000]); drop(v2);

    const api = new MockApi('normal', 0); api.imageUrl = async () => 'data:,';
    api.predictInPage = async (_i, o) => { if ((o.max_det ?? 300) > 1000) throw new ApiError(501, 'not_implemented', 'no weights'); return makePred(first(0.2), { model_id: o.model_id, image: { width: 2000, height: 640 }, device: 'cpu' }); };
    const { target: t3, view: v3 } = mountPg({ api, path: '#/playground?model=m_shapes_n' });
    await chooseRunOn(t3, 'CPU'); (await until(() => q<HTMLButtonElement>('button.sample', t3), 'sample')).click();
    await until(() => rowsOf(t3).length === 3, 'first answer'); setConf(t3, 0.1);
    await until(() => t3.textContent?.includes('Choose .folo file'), 'model file prompt'); drop(v3);

    const shown = vi.spyOn(toast, 'show'), bFail = await openBusy(0.2, 'fail');
    setConf(bFail.target, 0.1);
    const t = await until(() => shown.mock.calls.map((c) => c[0]).find((x) => x.title === 'Could not load every candidate'), 'error toast');
    t.action!.run(); await until(() => rowsOf(bFail.target).length === 8, 'after Retry'); drop(bFail.view);

    const bClr = await openBusy(0.2, 'fail'); setConf(bClr.target, 0.1);
    await until(() => toast.items.some((x) => x.title === 'Could not load every candidate'), 'toast');
    q<HTMLButtonElement>('button[aria-label="Clear image"]', bClr.target)!.click();
    await until(() => !toast.items.some((x) => x.title === 'Could not load every candidate'), 'cleared'); drop(bClr.view);
  });

  it('persists session across remount, syncs deep links & Back/Forward, and handles cold notes & vanished models', async () => {
    const { target, api, view, predictSpy } = await runSample('normal', 'm_hard_s');
    setConf(target, 0.5); const count = rowsOf(target).length; drop(view, false); predictSpy.mockClear();
    const { target: t2, view: v2 } = mountPg({ api, path: '#/playground' });
    await until(() => rowsOf(t2).length === count, 'restored'); expect(predictSpy).not.toHaveBeenCalled(); drop(v2);

    const { ds, images: [, a] } = await firstDatasetImages(api, 3);
    const plain = `#/playground?model=m_hard_s&dataset=${ds.id}&image=${encodeURIComponent(a!.id)}&split=val&at=1`;
    const tuned = `${plain}&conf=0.8&iou=0.9&max=20`;
    location.hash = plain; const { target: t5, view: v5 } = mountPg({ api, path: plain });
    await until(() => q('#pg-panel tbody tr', t5), 'plain');
    location.hash = tuned; await until(() => router.route.query.get('conf') === '0.8' && session.get()!.conf === 0.8, 'tuned');
    history.back(); await until(() => router.route.query.get('conf') === null && session.get()!.conf === 0.25, 'Back');
    history.forward(); await until(() => router.route.query.get('conf') === '0.8' && session.get()!.conf === 0.8, 'Forward');
    await waitUrlSettled(); drop(v5);

    const mApi = new MockApi('normal', 0), origM = mApi.models.bind(mApi);
    mApi.models = async () => (await origM()).map((m) => (m.id === 'm_hard_s' ? { ...m, metrics: null } : m.name.startsWith('fasteners') && m.metrics ? { ...m, metrics: { ...m.metrics, map50_95: 0 } } : m));
    const best = [...(await mApi.models())].sort(betterModel)[0]!;
    const { target: tBest, view: vBest } = mountPg({ api: mApi, path: '#/playground' });
    expect(await until(() => q<HTMLSelectElement>('select', tBest)?.value, 'best model')).toBe(best.id); drop(vBest, false);

    const { target: tGone, view: vGone } = mountPg({ path: '#/playground?model=m_gone&conf=0.4' });
    await until(() => q<HTMLSelectElement>('select', tGone)?.value && toast.items.length, 'vanished toast');
    expect(toast.items[0]?.title).toBe('The linked model was not found'); drop(vGone, false); clearToasts();

    const { target: tCold } = await runSample('normal', 'm_hard_s', false);
    expect((await until(() => q('p.cold', tCold), 'cold note')).textContent).toBe('Includes loading the model: the next image runs faster.');
  });
});

describe('Playground: rail, mid-flight clear, and hidden-class / maxDet focus transitions', () => {
  it('renders rail controls, class toggles, narrow fallback, mid-flight clear, and Show all classes focus preservation', async () => {
    const { target, view } = await runSample('normal', 'm_hard_s');
    await until(() => rowsOf(target).length > 1, 'detections');
    click(rowsOf(target)[1]!); expect(textOf(q('.sel-line', target))).toMatch(/^Box x1 \d+ · y1 \d+ · x2 \d+ · y2 \d+$/);
    const initial = rowsOf(target).length; clickTab(target, 'Classes');
    click(qa<HTMLButtonElement>('#pg-panel ul.counts button[aria-pressed]', target)[0]!);
    expect(textOf(q('.vb-facts', target))).toContain('1 class hidden');
    clickTab(target, 'Detections'); expect(rowsOf(target).length).toBeLessThan(initial);
    clickTab(target, 'Classes'); setViewportWidth(820); await until(() => !q('aside.rail', target), 'narrow');
    expect(qa<HTMLElement>('[role="tablist"][aria-label="Result views"] [role="tab"]', target).map((t) => t.getAttribute('aria-selected'))).toEqual(['true', 'false']); drop(view);

    setViewportWidth(1280);
    const pending = makeDeferred<Awaited<ReturnType<MockApi['predict']>>>();
    const { target: t3, view: v3 } = await openPlaygroundSample({ path: '#/playground?model=m_hard_s', waitForRows: false, predict: () => pending.promise });
    await until(() => q('.t-sk', t3), 'skeleton');
    click(q<HTMLButtonElement>('button[aria-label="Clear image"]', t3)!);
    pending.resolve(makePred([], { model_id: 'm_hard_s', device: 'cpu', cold: false })); await sleep(0); flushSync();
    expect([q('.t-sk', t3), textOf(q('section[aria-labelledby="pg-timing"]', t3)).includes('Timing appears after a run.')]).toEqual([null, true]); drop(v3);

    const twoBoxes = (s: number) => makePred([makeBox(0, 'circle', s, 10, 10, 100, 100), makeBox(1, 'square', 0.15, 120, 120, 200, 200)], { model_id: 'm_shapes_s', image: { width: 640, height: 640 }, device: 'cpu', cold: false });
    const { target: t4 } = await openPlaygroundSample({ path: '#/playground?model=m_shapes_s&conf=0.25', predict: async () => twoBoxes(0.3) });
    clickTab(t4, 'Classes'); click(q<HTMLButtonElement>('#pg-panel ul.counts button[aria-pressed]', t4)!);
    setConf(t4, 0.8); clickTab(t4, 'Detections');
    const lowerBtn = () => btn(t4, /^Lower the threshold$/, '#pg-panel p.placeholder button'), lb = lowerBtn(); lb.focus();
    click(lb); expect([textOf(q('#pg-panel p.placeholder', t4)).includes('0.40'), document.activeElement === lb]).toEqual([true, true]);
    click(lb); expect([textOf(q('#pg-panel p.placeholder', t4)).includes('Show all classes'), document.activeElement === lb]).toEqual([true, true]);
    click(lb); expect(rowsOf(t4)).toHaveLength(1);
  });
});
