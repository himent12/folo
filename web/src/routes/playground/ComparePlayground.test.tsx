// @vitest-environment happy-dom
import { createRoot, flush as flushSync, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { MockApi } from '$lib/api/mock';
import { BrowserEngine } from '$lib/inference/browser';
import { router } from '$lib/router';
import { pendingBlobRevokeCount, revokePendingBlobUrls } from '$lib/tableExport';
import Playground from '../Playground';
import * as exportMod from './export';
import { sourceImageKey, type Source } from './source';
import {
  btn,
  cleanupPlayground,
  click,
  clickTab,
  findBtn,
  makeBox,
  makeCompareInput,
  makeDeferred,
  makeFileSource,
  makePred,
  mockDownloads,
  mockWebcam,
  mountPlaygroundView,
  openPlaygroundSample,
  PNG_1X1,
  setInput,
  sleep,
  textOf,
  until,
  type MountOpts,
} from './testHelpers';
import { createCompareController } from './useCompare';

const pg = () => <Playground />;
const openCompare = (opts: MountOpts & { waitForRows?: boolean } = {}) =>
  openPlaygroundSample(pg, { path: '#/playground?model=m_hard_s', syncHistory: true, ...opts });

afterEach(cleanupPlayground);

describe('Playground: Compare A/B and Export', () => {
  it('makes zero extra prediction calls while Compare A/B is off, then runs Model B when toggled on', async () => {
    const { target, predictSpy } = await openCompare();
    expect(predictSpy).toHaveBeenCalledTimes(1);
    expect(target.querySelector('[data-compare-view]')).toBeNull();

    const cmpBtn = btn(target, 'Compare A/B');
    expect(cmpBtn.getAttribute('aria-pressed')).toBe('false');
    click(cmpBtn);
    expect(cmpBtn.getAttribute('aria-pressed')).toBe('true');

    await until(() => target.querySelector('[data-compare-view="side-by-side"]'), 'side-by-side stage');
    await until(() => predictSpy.mock.calls.length === 2, 'Model B prediction');
    expect(target.querySelector('#pg-compare-summary')?.textContent).toContain('A/B Summary');
    expect(target.querySelector('[data-compare-side="a"]')).not.toBeNull();
    expect(target.querySelector('[data-compare-side="b"]')).not.toBeNull();

    click(btn(target, /^Split$/, '[role="radio"]'));
    const divider = await until(() => target.querySelector<HTMLElement>('.split-divider[role="slider"]'), 'split divider');
    expect(divider.getAttribute('aria-valuenow')).toBe('50');
    divider.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', shiftKey: true, bubbles: true }));
    flushSync();
    expect(divider.getAttribute('aria-valuenow')).toBe('60');

    click(target.querySelector<HTMLButtonElement>('[data-zoom="in"]')!);
    expect(target.querySelector('.zoom-pct')?.textContent).toBe('150%');

    const dl = mockDownloads('blob:compare-json-');
    click(target.querySelector<HTMLButtonElement>('button[aria-label="Export detections JSON"]')!);
    expect(dl.createUrl).toHaveBeenCalledTimes(1);
    expect(dl.clickSpy).toHaveBeenCalledTimes(1);
  });

  it('swaps Model A and Model B cleanly, keeps picker focus, keeps CompareStage mounted, and resets shared zoom on image switch', async () => {
    const { target, predictSpy } = await openCompare({ path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n' });
    const stage = await until(() => target.querySelector('[data-compare-view="side-by-side"]'), 'compare stage');
    await until(() => predictSpy.mock.calls.length >= 2, 'both models run');

    const selects = () => [...target.querySelectorAll<HTMLSelectElement>('aside.rail select')];
    expect(selects().map((s) => s.value)).toEqual(['m_hard_s', 'm_shapes_n']);

    const callsBeforeSwap = predictSpy.mock.calls.length;
    click(target.querySelector<HTMLButtonElement>('button[aria-label="Swap Model A and Model B"]')!);
    expect(selects().map((s) => s.value)).toEqual(['m_shapes_n', 'm_hard_s']);
    expect([router.route.query.get('model'), router.route.query.get('modelB')]).toEqual(['m_shapes_n', 'm_hard_s']);
    await sleep();
    expect(predictSpy.mock.calls.length).toBe(callsBeforeSwap);

    // Zoom in, change both model pickers keeping focus + mounted CompareStage, then switch image -> zoom resets to Fit.
    click(target.querySelector<HTMLButtonElement>('[data-zoom="in"]')!);
    expect(target.querySelector('.zoom-pct')?.textContent).toBe('150%');
    for (const sel of selects()) {
      sel.focus();
      const next = [...sel.options].find((o) => o.value !== sel.value)!.value;
      setInput(sel, next, 'change');
      expect(document.activeElement).toBe(sel);
    }
    await sleep();
    flushSync();
    expect(target.querySelector('[data-compare-view="side-by-side"]')).toBe(stage);

    click(target.querySelector<HTMLButtonElement>('button[aria-label="Clear image"]')!);
    (await until(() => target.querySelector<HTMLButtonElement>('button.sample'), 'sample after clear')).click();
    await until(() => target.querySelector('[data-compare-view="side-by-side"]'), 'compare stage on new image');
    expect(target.querySelector('.zoom-pct')?.textContent).toBe('Fit');

    click(btn(target, 'Compare A/B'));
    expect(target.querySelector('[data-compare-view]')).toBeNull();
    expect(target.querySelector('#pg-compare-summary')).toBeNull();
  });

  it('shows unavailable summary and Retry B without fabricating zero counts when Model B fails', async () => {
    const api = new MockApi('normal', 0);
    api.imageUrl = async () => PNG_1X1;
    const origPredict = api.predict.bind(api);
    let failB = true;
    api.predict = async (input, opts) => {
      if (opts.model_id === 'm_shapes_n' && failB) throw new Error('Model B offline');
      return origPredict(input, opts);
    };
    const { target } = await openCompare({
      api, path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n', waitForRows: false,
    });
    const retryB = await until(() => findBtn(target, 'Retry B'), 'Retry B button');
    expect(target.querySelector('.ab-sum .delta')).toBeNull();

    click(btn(target, 'Model B', '[role="radio"]'));
    click(target.querySelector<HTMLButtonElement>('#pg-json')!);
    await until(() => target.querySelector('#pg-panel pre'), 'compare JSON while B failed');

    failB = false;
    retryB.click();
    await until(() => target.querySelector('.ab-sum .delta') !== null, 'delta restored after Retry B');
  });

  it('stops a pending camera MediaStream on Stop camera and degrades cleanly without getUserMedia', async () => {
    const { target: t1, view } = mountPlaygroundView(pg, { path: '#/playground', syncHistory: true });
    click(await until(() => findBtn(t1, 'Live camera'), 'live camera button'));
    const alert = await until(() => t1.querySelector('[data-live-media="webcam"] [role="alert"]'), 'inline camera error');
    expect(alert.textContent).toContain('Camera access is unavailable');
    view.unmount();

    const stop = vi.fn();
    const pending = makeDeferred<MediaStream>();
    mockWebcam({ getUserMedia: () => pending.promise });
    const { target: t2 } = mountPlaygroundView(pg, { path: '#/playground', syncHistory: true });
    click(await until(() => findBtn(t2, 'Live camera'), 'live camera button'));
    const bar = await until(() => t2.querySelector('[data-media-bar="webcam"]'), 'webcam bar');
    click(btn(bar, 'Stop camera'));

    pending.resolve({ getTracks: () => [{ stop }] } as unknown as MediaStream);
    await sleep(10);
    expect(stop).toHaveBeenCalledTimes(1);
  });

  it('hides a B-only class without affecting unrelated classes in Model A', async () => {
    const api = new MockApi('normal', 0);
    api.imageUrl = async () => PNG_1X1;
    const origModels = api.models.bind(api);
    const classOverrides: Record<string, string[]> = {
      m_hard_s: ['circle', 'square'], m_shapes_s: ['circle', 'star'], m_shapes_n: ['car', 'truck'],
    };
    api.models = async () => (await origModels()).map((m) => (classOverrides[m.id] ? { ...m, classes: classOverrides[m.id]! } : m));
    api.predict = async (_input, opts) =>
      makePred(
        opts.model_id === 'm_shapes_n'
          ? [makeBox(0, 'car', 0.9, 20, 20, 80, 80), makeBox(1, 'truck', 0.85, 90, 20, 140, 80)]
          : [makeBox(0, 'circle', 0.9)],
        { model_id: opts.model_id },
      );

    const { target } = await openCompare({
      api, path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n', waitForRows: false,
    });
    await until(() => target.querySelector('.ab-sum .delta') !== null, 'both predictions loaded');

    click(btn(target, 'Model B', '[role="radio"]'));
    clickTab(target, 'Classes');
    click(await until(() => findBtn(target, 'car', '#pg-panel ul.counts button'), 'car toggle'));

    const detKpi = target.querySelector('.ab-sum .k-vals')!;
    const readKpi = () => [...detKpi.querySelectorAll(':scope > span')].map(textOf);
    expect(readKpi()).toEqual(['A 1', 'vs', 'B 1', 'Δ 0']);

    const selectA = target.querySelectorAll<HTMLSelectElement>('aside.rail select')[0]!;
    selectA.focus();
    setInput(selectA, 'm_shapes_s', 'change');
    expect(document.activeElement).toBe(selectA);
    await until(() => readKpi()[0] === 'A 1' && readKpi()[2] === 'B 1', 'B car stayed hidden');

    setInput(selectA, 'm_shapes_n', 'change');
    expect(document.activeElement).toBe(selectA);
    await until(() => readKpi()[2] === 'B 2', 'B car unhidden when Model A includes car');
  });

  it('shows Both / Only A / Only B class-diff breakdown and one-click Compare JSON & side-by-side PNG exports', async () => {
    const { target } = await openCompare({
      path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n&view=split',
      waitForRows: false,
      predict: async (_input, opts) =>
        makePred(
          opts.model_id === 'm_hard_s'
            ? [makeBox(0, 'circle', 0.92, 10, 10, 60, 60), makeBox(1, 'square', 0.86, 70, 10, 120, 60)]
            : [makeBox(0, 'circle', 0.95, 12, 12, 62, 62), makeBox(2, 'triangle', 0.88, 140, 20, 190, 70)],
          { model_id: opts.model_id },
        ),
    });
    const diffStrip = await until(() => target.querySelector<HTMLElement>('[data-class-diff]'), 'class diff strip');
    const pills = [...diffStrip.querySelectorAll<HTMLButtonElement>('button.diff-pill')];
    expect(pills.map(textOf)).toEqual(['Both 1', 'Only A 1', 'Only B 1']);

    const clsNames = () => [...target.querySelectorAll('.cls-table tbody td.lead .truncate')].map(textOf);
    click(pills[1]!);
    expect(clsNames()).toEqual(['square']);
    click(pills[1]!);
    expect(clsNames().sort()).toEqual(['circle', 'square', 'triangle']);

    const pngSpy = vi.spyOn(exportMod, 'exportComparePng').mockResolvedValue(true);
    const pngBtn = btn(target, 'Side-by-side PNG', '[data-compare-export] button');
    expect(pngBtn.getAttribute('aria-label')).toBeNull();
    pngBtn.click();
    await vi.waitFor(() => expect(pngSpy).toHaveBeenCalledTimes(1));
    expect(pngSpy.mock.calls[0]![0].view).toBe('side-by-side');

    const dl = mockDownloads('blob:cmp-summary/');
    const jsonBtn = btn(target, 'Compare JSON', '[data-compare-export] button');
    expect(jsonBtn.getAttribute('aria-label')).toBeNull();
    click(jsonBtn);
    expect(dl.blobs).toHaveLength(1);
    const parsed = JSON.parse(await dl.blobs[0]!.text());
    expect(parsed.mode).toBe('compare');
    expect(parsed.comparison.class_diff).toEqual({ both: ['circle'], only_a: ['square'], only_b: ['triangle'] });
    expect(pendingBlobRevokeCount()).toBe(1);
    revokePendingBlobUrls();
    expect(pendingBlobRevokeCount()).toBe(0);
    expect(dl.revokedUrls).toEqual(['blob:cmp-summary/1']);

    click(pills[1]!);
    expect(pills[1]!.getAttribute('aria-pressed')).toBe('true');
    clickTab(target, 'Classes');
    click(await until(() => findBtn(target, 'square', '#pg-panel ul.counts button'), 'square toggle'));
    expect(pills[1]!.disabled).toBe(true);
    expect(pills[1]!.getAttribute('aria-pressed')).toBe('false');
    expect(clsNames().sort()).toEqual(['circle', 'triangle']);
  });

  it('never fabricates cross-frame classDiff or summary deltas when Model B is stale or video preview is unsynced', async () => {
    let holdSecondB: (() => void) | null = null;
    let bCalls = 0;
    const { target } = mountPlaygroundView(pg, {
      path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n',
      syncHistory: true,
      predict: async (_input, opts) => {
        if (opts.model_id === 'm_shapes_n') {
          if (++bCalls === 2) await new Promise<void>((res) => (holdSecondB = res));
          return makePred([makeBox(0, 'triangle', 0.9, 20, 20, 80, 80)], { model_id: opts.model_id });
        }
        return makePred([makeBox(0, 'circle', 0.92)], { model_id: opts.model_id });
      },
    });
    const getSamples = () => {
      const list = [...target.querySelectorAll<HTMLButtonElement>('button.sample')];
      return list.length >= 2 ? list : null;
    };
    (await until(getSamples, 'two samples'))[0]!.click();
    await until(() => target.querySelector('[data-class-diff]'), 'frame 1 class diff');

    click(target.querySelector<HTMLButtonElement>('button[aria-label="Clear image"]')!);
    (await until(getSamples, 'samples after clear'))[1]!.click();
    await until(() => holdSecondB !== null, 'Model B second request in flight');
    await sleep();
    flushSync();
    expect(target.querySelector('[data-class-diff]')).toBeNull();
    holdSecondB!();
    await until(() => target.querySelector('[data-class-diff]'), 'frame 2 class diff');

    // Manual video seek desyncs preview -> summary & compareJson clear to null.
    const unsynced = signal(false);
    const predA = signal(makePred([makeBox(0, 'circle', 0.9)], { model_id: 'm_a' }));
    const src = signal<Source | null>(makeFileSource('frame.jpg', { url: 'blob:video-frame-1', width: 640, height: 480 }));
    const engine = new BrowserEngine();
    const srcKey = sourceImageKey(src.get()!);
    let dispose!: () => void;
    try {
      const ctrl = createRoot((d) => {
        dispose = d;
        const c = createCompareController(makeCompareInput({
          engine, predA: predA as never, predSourceKeyA: signal<string | null>(srcKey),
          resultA: () => ({ boxes: [...predA.get().boxes], ms: 1 }), rowsA: () => predA.get().boxes.map((b, i) => ({ b, i })),
          source: src, isUnsyncedVideoPreview: () => unsynced.get(),
        }));
        c.predB.set(makePred([makeBox(0, 'circle', 0.85, 12, 12, 52, 52)], { model_id: 'm_b' }));
        c.predBSourceKey.set(srcKey);
        return c;
      });
      expect(ctrl.summary.get().classDiff).toEqual({ both: ['circle'], onlyA: [], onlyB: [] });
      expect(ctrl.compareJson.get()).not.toBeNull();
      unsynced.set(true);
      flushSync();
      expect(ctrl.summary.get()).toMatchObject({ classDiff: null, countA: null, countB: null });
      expect(ctrl.compareJson.get()).toBeNull();
    } finally {
      dispose?.();
      engine.dispose();
    }
  });
});
