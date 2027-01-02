// @vitest-environment happy-dom
// Component and end-to-end route tests for `#/world` (World Models & Interactive World Playground).
import { signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, type Api, type WorldEventHandlers } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import { BrowserWorldEngine } from '$lib/inference/worldBrowser';
import { FEATURE_WORLD_MODELS, FEATURE_WORLD_RL, RL_FEATURE, type WorldExportResult, type WorldRlExperiment, type WorldStepResponse } from '$lib/api/types';
import recording from '../../../../design/rl-example.json';
import {
  btn, chooseOpt, click, deferred, fireKey, inp, openRoute, pressKey, q, qa, sel, stubDialogEnv, submitForm, teardownRoute, textOf, typeIn, until, withClientWidth,
} from './routeTestHarness.testing';
import { makeRect, tapAt } from '../../framework/testing';
import Playground from './Playground';
import Rl from './Rl';
import World from './World';
import { RlResults } from './world/RlLab';
import { DEFAULT_RL, signed } from './world/rlSession';
import { actionKeys, keyToDiscreteAction } from './world/worldCanvas';

afterEach(teardownRoute);

const pause = (ms = 20) => new Promise((r) => setTimeout(r, ms));
const stepVal = (t: HTMLElement) => textOf(qa('[aria-label="Live rollout telemetry"] .stat .value', t)[0]);
const waitActions = (t: HTMLElement) => until(() => q('[aria-label="Discrete actions"] button:not([disabled])', t), 'enabled actions');
const waitDlg = (t: HTMLElement) => until(() => q('dialog[open]', t), 'open dialog');
const dialogApi = () => (stubDialogEnv(), new MockApi('normal', 0));
const openWorld = (api: MockApi, path = '/world', features?: readonly string[] | null) => openRoute(path, () => <World />, { api, features }).target;
const worldRow = (t: HTMLElement, name: string) => qa('tbody tr', t).find((tr) => textOf(tr).includes(name))!;
const runDetail = (t: HTMLElement) => textOf(q('[data-world-run-detail]', t));
const waitDetail = (t: HTMLElement, value: string, what: string) => until(() => runDetail(t).includes(value), what);
const newRunDialog = (t: HTMLElement) => (click(btn(t, 'New world run')), waitDlg(t));

describe('World Models route (#/world)', () => {
  it('maps action-pad hints, gates unsupported servers, links Playground phone nav, and validates seeds', async () => {
    const names = ['fire', 'north', 'west', 'steer_right', 'brake', 'jump', 'up', 'test', 'duck', 'dash'];
    const keys = actionKeys(names);
    expect(keys.map((k) => k.hint)).toEqual(['Space', 'W', 'A', 'D', 'S', '6', '7', '8', '9', '']);
    for (const k of keys) if (k.hint) expect(keyToDiscreteAction(k.hint === 'Space' ? ' ' : k.hint, names)).toBe(k.index);
    const arena = ['noop', 'up', 'down', 'left', 'right', 'up_left', 'up_right', 'down_left', 'down_right'];
    const pad = actionKeys(arena);
    expect([pad.map((k) => k.row), pad.map((k) => k.index), pad[4]!.name]).toEqual([[1, 1, 1, 2, 2, 2, 3, 3, 3], [5, 1, 6, 3, 0, 4, 7, 2, 8], 'No-op']);

    const { target: tNo } = openRoute('/world', () => <World />, { api: 'no-world' });
    await until(() => textOf(tNo).includes('World models are not enabled on this server'), 'unsupported');
    expect(q('[role="tablist"]', tNo)).toBeNull();

    const links = (t: HTMLElement) => qa<HTMLAnchorElement>('nav[aria-label="Playground sections"] a', t).map((a) => [a.hash, a.getAttribute('aria-current')]);
    for (const features of [[], [FEATURE_WORLD_MODELS], [RL_FEATURE], [FEATURE_WORLD_MODELS, RL_FEATURE]]) {
      const expected: (string | null)[][] = features.length ? [['#/playground', 'page']] : [];
      if (features.includes(FEATURE_WORLD_MODELS)) expected.push(['#/world', null]);
      if (features.includes(RL_FEATURE)) expected.push(['#/rl', null]);
      expect(links(openRoute('/playground', () => <Playground />, { api: 'normal', features }).target)).toEqual(expected);
    }
    expect(links(openRoute('/rl', () => <Rl />, { api: 'normal', features: [RL_FEATURE] }).target)).toEqual([['#/playground', null], ['#/rl', 'page']]);

    const api = dialogApi(), reset = vi.spyOn(api, 'resetWorldSession'), target = openWorld(api, '/world', null);
    await waitActions(target);
    expect(links(target)).toEqual([['#/playground', null], ['#/world', 'page'], ['#/rl', null]]);
    const input = q<HTMLInputElement>('input[aria-label="Seed"]', target)!;
    for (const bad of ['1.5', '-1', '', '9007199254740992']) {
      typeIn(input, bad);
      expect([input.getAttribute('aria-invalid'), btn(target, 'Apply').disabled, btn(target, 'Reset').disabled]).toEqual(['true', true, true]);
    }
    expect(reset).not.toHaveBeenCalled();
    typeIn(input, '0'); click(btn(target, 'Apply'));
    await until(() => reset.mock.calls.length === 1, 'reset call');
    expect(reset.mock.calls[0]![1]?.seed).toBe(0);
  });

  it('reports drawn step, retries failed frame without stepping, and discards pixels across reset', async () => {
    const images: HTMLImageElement[] = [], drawImage = vi.fn(), clearRect = vi.fn();
    vi.stubGlobal('Image', class extends Image { constructor() { super(); images.push(this); } override set src(_src: string) {} });
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (this: HTMLCanvasElement) {
      return this.classList.contains('pixel-canvas') ? ({ drawImage, clearRect } as unknown as CanvasRenderingContext2D) : null;
    });
    const api = new MockApi('normal', 0), steps = vi.spyOn(api, 'stepWorldSession'), target = openWorld(api, '/world', null);
    const frame = () => q('canvas.pixel-canvas', target)?.getAttribute('aria-label');
    const complete = async (n: number, ev: 'load' | 'error') => { await until(() => images[n]?.onload, `frame ${n}`); images[n]!.dispatchEvent(new Event(ev)); await Promise.resolve(); };
    await complete(0, 'load'); await until(() => frame() === 'World frame at step 0', 'step 0');
    const move = () => click(q<HTMLButtonElement>('.act-btn[data-slot=right]', target)!);
    move(); await complete(1, 'error');
    await until(() => textOf(target).includes('Could not display step 1. Showing step 0.'), 'previous-frame warning');
    click(btn(target, 'Retry frame')); await complete(2, 'load');
    await until(() => frame() === 'World frame at step 1', 'retried pixels');
    expect([steps.mock.calls.length, document.activeElement === q('.canvas-well', target)]).toEqual([1, true]);
    move(); await until(() => images[3]?.onload, 'slow frame');
    click(btn(target, 'Reset')); await complete(4, 'error');
    await until(() => frame() === 'Frame unavailable', 'reset unavailable');
    images[3]!.dispatchEvent(new Event('load'));
    expect([frame(), drawImage.mock.calls.length, clearRect.mock.invocationCallOrder.at(-1)! > drawImage.mock.invocationCallOrder.at(-1)!]).toEqual(['Frame unavailable', 2, true]);
  });

  it.each([['/world', false, 'Generate dataset', '#synth-name'], ['/world?tab=models', true, 'New world run', '#wrun-name'], ['/world?tab=runs', false, 'Generate dataset', '#synth-name']] as const)(
    'opens next setup step from %s when no models exist', async (path, hasData, action, field) => {
      const api = dialogApi();
      vi.spyOn(api, 'worldModels').mockResolvedValue([]); vi.spyOn(api, 'worldRuns').mockResolvedValue([]);
      if (!hasData) vi.spyOn(api, 'worldDatasets').mockResolvedValue([]);
      const target = openWorld(api, path), next = await until(() => q<HTMLButtonElement>('.empty .actions button', target), 'setup button');
      expect(textOf(next)).toBe(action);
      click(next); await until(() => q(`dialog[open] ${field}`, target), 'setup form');
    });

  it('Playground tab: steps discrete/keyboard/continuous actions, compares counterfactuals, guards errors, and cleans up superseded sessions', async () => {
    const target = openWorld(dialogApi());
    await until(() => q('[data-world-tab="playground"] canvas', target), 'canvas'); await waitActions(target);
    expect(qa<HTMLButtonElement>('[role="radio"]', target).find((b) => textOf(b) === 'WebGPU')?.disabled).toBe(true);
    btn(target, 'Reset').focus(); fireKey(btn(target, 'Reset'), ' '); await pause(); expect(stepVal(target)).toBe('0');

    const rightBtn = qa<HTMLButtonElement>('[aria-label="Discrete actions"] button', target).find((b) => textOf(b).startsWith('right'))!;
    click(rightBtn); await until(() => stepVal(target) === '1', 'step 1');
    const frame = q<HTMLElement>('.canvas-well', target)!;
    for (const [el, key] of [[window, 'ArrowUp'], [document.body, ' '], [rightBtn, 'w'], [frame, 'ArrowLeft']] as const) expect(fireKey(el, key).defaultPrevented).toBe(false);
    frame.focus(); expect(fireKey(frame, 'ArrowUp').defaultPrevented).toBe(true); await until(() => stepVal(target) === '2', 'step 2');
    expect([fireKey(frame, 'Escape').defaultPrevented, document.activeElement === q('#world-keyboard-controls', target)]).toEqual([true, true]);
    click(inp('input[role="switch"]', target)); expect([q('[aria-label="Discrete actions"] kbd', target), frame.tabIndex]).toEqual([null, -1]);

    click(btn(target, /Compare branches/));
    await until(() => qa('[data-counterfactual-branches] .cf-branch', target).length >= 2, 'cf branches');
    expect([stepVal(target), textOf(target).includes('From step 2')]).toEqual(['2', true]);
    click(btn(target, 'Reset')); await until(() => stepVal(target) === '0', 'reset'); expect(textOf(target)).not.toContain('From step 2');

    chooseOpt(sel('#world-model-select', target), 'wm_drive_n');
    await until(() => qa('input[type="range"]', target).length >= 2 && !btn(target, 'Step action').disabled, 'continuous sliders');
    click(btn(target, 'Step action')); await until(() => stepVal(target) === '1', 'continuous step 1');

    const errApi = new MockApi('normal', 0); errApi.worldModels = async () => { throw new ApiError(500, 'internal', 'World catalog unavailable'); };
    const tErr = openWorld(errApi); await until(() => textOf(tErr).includes('Could not load world models'), 'models error');
    expect([textOf(tErr).includes('No world models available'), Boolean(btn(tErr, 'Retry'))]).toEqual([false, true]);

    const raceApi = new MockApi('normal', 0);
    const [oCreate, oFrame, oStep, oDel] = [raceApi.createWorldSession.bind(raceApi), raceApi.worldFrameUrl.bind(raceApi), raceApi.stepWorldSession.bind(raceApi), raceApi.deleteWorldSession.bind(raceApi)];
    const createdIds: string[] = [], deletedIds: string[] = [], firstFrameGate = deferred<void>(), stepGate = deferred<WorldStepResponse>();
    let gatedFirst = false;
    raceApi.createWorldSession = async (b) => { const s = await oCreate(b); createdIds.push(s.id); return s; };
    raceApi.worldFrameUrl = async (u) => { const r = await oFrame(u); if (!gatedFirst) { gatedFirst = true; await firstFrameGate.promise; } return r; };
    raceApi.deleteWorldSession = async (id) => (deletedIds.push(id), oDel(id));
    raceApi.stepWorldSession = async (id, b) => { const res = await oStep(id, b); return stepGate.promise.then(() => res); };

    const tRace = openWorld(raceApi);
    await until(() => createdIds.length === 1 && gatedFirst, 'session 1 pending');
    const mSel = sel('#world-model-select', tRace); chooseOpt(mSel, 'wm_breakout_n');
    await until(() => createdIds.length === 2 && !q<HTMLButtonElement>('[aria-label="Discrete actions"] button', tRace)?.disabled, 'session 2');
    firstFrameGate.resolve(); await until(() => deletedIds.includes(createdIds[0]!), 'session 1 deleted');
    click(qa<HTMLButtonElement>('[aria-label="Discrete actions"] button', tRace)[0]!);
    chooseOpt(mSel, 'wm_arena_s');
    await until(() => createdIds.length === 3 && !q<HTMLButtonElement>('[aria-label="Discrete actions"] button', tRace)?.disabled, 'session 3');
    stepGate.resolve({ session_id: createdIds[1]!, step: 99, frame: { index: 99, width: 64, height: 64, url: '' }, reward: 1, done: false, latency_ms: 10 });
    await pause();
    expect([stepVal(tRace), deletedIds.includes(createdIds[0]!), deletedIds.includes(createdIds[1]!)]).toEqual(['0', true, true]);
  });

  it('Datasets tab: scrubs transitions/terminal rewards, retries failed frames & pages, paginates >40, validates bounds, and generates a synthetic dataset', async () => {
    const api = dialogApi(), readEp = api.worldEpisode.bind(api);
    let failFrame = true;
    vi.spyOn(api, 'worldEpisode').mockImplementation(async (ds, id) =>
      ds === 'wds_arena' ? { ...await readEp(ds, id), frames: 3, actions: [0, 1], rewards: [0.25, -2], dones: [false, true], frame_urls: ['a', 'b', 'c'] } : readEp(ds, id));
    const loadFrame = vi.spyOn(api, 'worldFrameUrl').mockImplementation(async (raw) => {
      if (raw === 'c' && failFrame) { failFrame = false; throw new Error('unreachable'); }
      return 'data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22/%3E';
    });

    const target = openWorld(api, '/world?tab=datasets'), inspector = await until(() => q<HTMLElement>('[data-episode-inspector]', target), 'inspector');
    const fields = () => qa('dd', inspector).map(textOf);
    expect([fields(), textOf(inspector).includes('Return -1.75')]).toEqual([['Initial frame', '—', '—'], true]);
    click(q<HTMLButtonElement>('button[aria-label="Next frame"]', inspector)!); expect(fields().slice(1)).toEqual(['0.250', 'No']);
    click(q<HTMLButtonElement>('button[aria-label="Next frame"]', inspector)!);
    await until(() => textOf(inspector).includes('Retry frame'), 'frame error'); expect(fields().slice(1)).toEqual(['-2.000', 'Yes']);
    click(btn(inspector, 'Retry frame'));
    await until(() => q<HTMLImageElement>('img', inspector)?.alt.endsWith('frame 2'), 'recovered');
    expect([document.activeElement === q('input[type="range"]', inspector), loadFrame.mock.calls.slice(-2).map(([u]) => u)]).toEqual([true, ['c', 'c']]);

    click(worldRow(target, 'breakout-64'));
    await until(() => textOf(target).includes('1–40 / 60') && q('[data-episode-inspector]', target), 'first page');
    const pages = vi.spyOn(api, 'worldDatasetEpisodes').mockRejectedValueOnce(new Error('page down'));
    vi.spyOn(api, 'worldEpisode').mockRejectedValueOnce(new Error('detail down'));
    click(q<HTMLButtonElement>('button[aria-label="Next episode page"]', target)!);
    await until(() => textOf(target).includes('Could not load episode page'), 'page error');
    expect(q('#world-ep-select', target)).toBeNull();
    click(btn(target, 'Retry')); await until(() => textOf(target).includes('Could not load episode'), 'detail error');
    click(btn(target, 'Retry')); await until(() => q('[data-episode-inspector]', target) && textOf(target).includes('41–60 / 60'), 'page 2 recovered');
    expect(pages.mock.calls.map(([, q]) => q?.offset)).toEqual([40, 40]);

    const createSpy = vi.spyOn(api, 'createSyntheticWorldDataset');
    click(btn(target, 'Generate dataset')); const dlg = await waitDlg(target);
    typeIn(inp('#synth-res', dlg), '16'); await submitForm(dlg);
    expect([textOf(dlg).includes('multiple of 8 between 32 and 512'), createSpy.mock.calls.length]).toEqual([true, 0]);
    const setSize = (r: number, e: number, s: number) => { typeIn(inp('#synth-res', dlg), r); typeIn(inp('#synth-eps', dlg), e); typeIn(inp('#synth-steps', dlg), s); };
    setSize(512, 500, 100); await submitForm(dlg);
    expect([textOf(q('[role="alert"]', dlg)).includes('128 MiB'), createSpy.mock.calls.length]).toEqual([true, 0]);
    typeIn(inp('#synth-name', dlg), 'qa-breakout'); setSize(64, 16, 16); await submitForm(dlg);
    await until(() => textOf(target).includes('qa-breakout'), 'created dataset');
  });

  it('handles null PSNR rollout gaps on Runs and Models curves without NaN/Infinity', async () => {
    const api = new MockApi('normal', 0), [epoch] = (await api.worldRunMetrics('wrun_arena_done')).epochs, metric = epoch!.rollout[0]!;
    api.worldRunEvents = () => () => {};
    api.worldRunMetrics = async () => ({
      steps: [],
      epochs: Array.from({ length: 10_000 }, (_, i) => ({ ...epoch!, epoch: i + 1, rollout: i === 500 ? [] : [{ ...metric, horizon: 1, psnr: i >= 3500 && i < 5900 ? null : 20 + i / 1000 }] })),
    });
    await withClientWidth(600, async () => {
      const target = openWorld(api, '/world?tab=runs'), path = () => q('svg[aria-label^="Per-horizon"] .line', target)?.getAttribute('d');
      const psnr = await until(path, 'rollout curve');
      expect([psnr.match(/M/g)?.length, psnr.match(/[ML]/g)!.length < 800]).toEqual([2, true]);
      click(btn(q('[aria-label="Rollout decay metric"]', target)!, 'SSIM'));
      expect(path()!.match(/M/g)).toHaveLength(1);
    });
    teardownRoute();

    const api2 = new MockApi('normal', 0), models = await api2.worldModels(), rollout = models[0]!.eval!.rollout;
    rollout[1]!.psnr = null; api2.worldModels = async () => models;
    await withClientWidth(600, async () => {
      const target = openWorld(api2, '/world?tab=models'), svg = await until(() => q<SVGSVGElement>('svg[aria-label="PSNR by rollout horizon"]', target), 'eval curve');
      expect(q('.line', svg)!.getAttribute('d')!.match(/M/g)).toHaveLength(2);
      svg.getBoundingClientRect = () => makeRect(0, 0, 600, 160);
      const axis = q('.axis', svg)!, [x1, x2] = [Number(axis.getAttribute('x1')), Number(axis.getAttribute('x2'))];
      const [h0, hGap, hLast] = [rollout[0]!.horizon, rollout[1]!.horizon, rollout.at(-1)!.horizon];
      tapAt(svg, x1 + ((hGap - h0) / (hLast - h0)) * (x2 - x1));
      expect([Boolean(q('.cursor.pinned', svg)), textOf(q('.curve .legend .at', target)), textOf(q('.curve .legend .val', target)), svg.innerHTML.includes('NaN')])
        .toEqual([true, `${hGap}-step`, '—', false]);
      pressKey(svg, 'Home'); pressKey(svg, 'ArrowRight');
      expect(textOf(q('.curve .legend .at', target))).toBe(`${rollout[2]!.horizon}-step`);
    });
  });

  it('Models tab: evaluates with PSNR/SSIM toggle, badges W×H/mem/latent, isolates export dialog, disables mock download, and opens in Playground', async () => {
    const api = dialogApi(), origModels = api.worldModels.bind(api), exportA = deferred<WorldExportResult>();
    api.worldModels = async () => {
      const list = await origModels();
      if (list[0]) list[0] = { ...list[0], latent_space: true, eval: list[0].eval ? { ...list[0].eval, copy_last_delta_psnr: -1.23 } : list[0].eval };
      return list;
    };
    api.exportWorldModel = async (id, body) => (id === 'wm_arena_s' ? exportA.promise : { path: `D:/folo/exports/${id}-${body.format}.folo`, bytes: 1234, format: body.format ?? 'folo-f16' });

    const target = openWorld(api, '/world?tab=models');
    await until(() => q('[data-world-eval-report]', target), 'eval report');
    const txt = textOf(target);
    for (const tok of ['arena-world-s-best', '128×72', 'mem 32ch', 'Latent', '-1.23 dB vs copy-last']) expect(txt).toContain(tok);
    expect(q<HTMLButtonElement>('button[aria-label="Download arena-world-s-best weights"]', target)!.disabled).toBe(true);

    click(btn(target, 'Evaluate'));
    await until(() => !btn(target, 'Evaluate').disabled && textOf(q('[data-world-eval-report]', target)).includes('16-step'), 'eval done');
    click(btn(q('[aria-label="Evaluation metric"]', target)!, 'SSIM'));
    await until(() => textOf(target).includes('SSIM by rollout horizon'), 'SSIM chart');

    click(q<HTMLButtonElement>('button[aria-label="Export arena-world-s-best"]', target)!);
    click(btn(await waitDlg(target), 'Export')); click(btn(q('dialog[open]', target)!, 'Close'));
    click(q<HTMLButtonElement>('button[aria-label="Export breakout-world-n"]', target)!);
    await until(() => textOf(q('dialog[open] h3', target)) === 'breakout-world-n', 'export B');
    exportA.resolve({ path: 'D:/folo/exports/STALE-MODEL-A.folo', bytes: 9999, format: 'folo-f16' });
    await pause(); expect(textOf(q('dialog[open]', target))).not.toContain('STALE-MODEL-A.folo');
    click(btn(q('dialog[open]', target)!, 'Export')); await until(() => textOf(q('dialog[open]', target)).includes('folo-f16'), 'export B done');
    click(btn(q('dialog[open]', target)!, 'Close'));

    click(btn(worldRow(target, 'breakout-world-n'), 'Playground'));
    await until(() => q('[data-world-tab="playground"] canvas', target), 'playground');
    expect(sel('#world-model-select', target).value).toBe('wm_breakout_n');
  });

  it('Runs tab: live SSE, error retry/isolation, stop/delete, mid-run Playground, and cloud checkpoint guard', async () => {
    const api = dialogApi(), [oRuns, oEvents, oMetrics, oSamples] = [api.worldRuns.bind(api), api.worldRunEvents.bind(api), api.worldRunMetrics.bind(api), api.worldRunSamples.bind(api)];
    let holdRefresh = false, failDrive = true;
    const refreshGate = deferred<void>(), handlersByRun = new Map<string, WorldEventHandlers>(), createSessSpy = vi.spyOn(api, 'createWorldSession');

    api.worldRuns = async () => {
      if (holdRefresh) await refreshGate.promise;
      const list = await oRuns(), base = list.find((r) => r.id === 'wrun_arena_live')!;
      return [
        base,
        {
          ...base, id: 'wrun_cloud_live', name: 'cloud-world-n-live', status: 'running', epoch: 1, step: 24, best: null, model_id: null, has_checkpoint: false, has_best: false,
          config: { ...base.config, name: 'cloud-world-n-live', compute: { connection_id: 'conn_runpod', offer_id: 'rtx4090', max_hours: 4 } },
          cloud: { connection_id: 'conn_runpod', provider: 'runpod', instance_id: 'pod_123', phase: 'training', offer: { id: 'rtx4090', gpu: 'RTX 4090', gpu_count: 1, vram_bytes: 24 * 1024 ** 3, price_per_hour: 0.44, region: null, detail: null, availability: 'high' }, progress: null, max_hours: 4, deadline: null, cost_usd: 0.02, synced: null },
        },
        ...list.filter((r) => r.id !== 'wrun_arena_live').map((r) => (r.id === 'wrun_drive_done' ? { ...r, config: { ...r.config, solver: 'unipc2' as const, denoise_steps: 1 } } : r)),
      ];
    };
    api.worldRunEvents = (id, h) => (handlersByRun.set(id, h), id === 'wrun_cloud_live' ? () => {} : oEvents(id, h));
    api.worldRunMetrics = async (id) => {
      if (id === 'wrun_drive_done' && failDrive) throw new ApiError(500, 'metrics_err', 'Drive metrics failed');
      return id === 'wrun_cloud_live' ? { steps: [], epochs: [] } : oMetrics(id);
    };
    api.worldRunSamples = async (id) => (id === 'wrun_cloud_live' ? { epoch: 0, samples: [] } : oSamples(id));

    const target = openWorld(api, '/world?tab=runs'), detail = await until(() => q('[data-world-run-detail]', target), 'run detail');
    await until(() => textOf(detail).includes('Per-horizon rollout PSNR decay by epoch'), 'PSNR chart');
    click(btn(q('[aria-label="Rollout decay metric"]', detail)!, 'SSIM'));
    await until(() => textOf(detail).includes('Per-horizon rollout SSIM decay by epoch'), 'SSIM chart');

    const playArea = () => q('[data-world-run-playground]', target)!;
    click(btn(playArea(), 'last')); click(worldRow(target, 'arena-world-s')); await waitDetail(target, 'arena-world-s', 'arena-world-s');
    expect(btn(playArea(), 'best').getAttribute('aria-checked')).toBe('true');

    click(worldRow(target, 'cloud-world-n-live')); await waitDetail(target, 'cloud-world-n-live', 'cloud run');
    expect(q('[data-world-run-playground]', target)).toBeNull();
    handlersByRun.get('wrun_cloud_live')?.epoch?.({ epoch: 2, train_loss: { flow: 0.14, reward: 0.02, done: 0, total: 0.16 }, val_psnr_1step: 25.4, val_ssim_1step: 0.88, copy_last_delta_psnr: 2.1, acs_acc: 0.81, acs_div: 0.04, rollout: [{ horizon: 1, psnr: 25.4, ssim: 0.88, mse: 0.0029, delta_l1: 0.036 }], duration_s: 15.1 });
    await waitDetail(target, '2 / 40', 'cloud epoch'); expect(q('[data-world-run-playground]', target)).toBeNull();

    click(worldRow(target, 'drive-world-n')); await until(() => textOf(target).includes('Could not load run metrics'), 'metrics error');
    expect(textOf(q('[data-world-run-detail] .sampler', target))).toBe('UniPC-2 · 1 step');
    failDrive = false;
    click(btn(q('[data-world-run-detail]', target)!, 'Retry'));
    await until(() => !textOf(target).includes('Could not load run metrics') && /Per-horizon rollout (PSNR|SSIM)/.test(textOf(q('[data-world-run-detail]', target))), 'metrics recovered');

    holdRefresh = true;
    const dlg = await newRunDialog(target); typeIn(inp('#wrun-name', dlg), 'sse-early-run'); await submitForm(dlg);
    const existing = new Set(['wrun_arena_live', 'wrun_arena_done', 'wrun_drive_done', 'wrun_cloud_live']);
    const createdId = await until(() => [...handlersByRun.keys()].find((id) => !existing.has(id)), 'new run SSE');
    handlersByRun.get(createdId)?.step?.({ epoch: 3, step: 48, lr: 0.0003, loss: { flow: 0.12, reward: 0.02, done: 0, total: 0.14 }, samples_per_s: 190, eta_s: 60, steps_per_epoch: 16, epochs: 40 });
    await waitDetail(target, '3 / 40', 'early SSE epoch');
    refreshGate.resolve();
    click(await until(() => q<HTMLButtonElement>('button[aria-label="Stop sse-early-run"]', target), 'stop button'));
    await until(() => q('button[aria-label="Delete sse-early-run"]', target), 'stopped -> delete');

    click(worldRow(target, 'arena-world-n-live')); await waitDetail(target, 'arena-world-n-live', 'live run again');
    click(btn(playArea(), 'last')); click(btn(playArea(), 'Test in Playground'));
    await until(() => q('[data-playground-run-target]', target), 'run checkpoint banner'); await waitActions(target);
    expect([textOf(q('[data-playground-run-target]', target)).includes('last checkpoint'), createSessSpy.mock.calls.at(-1)?.[0]]).toEqual([true, expect.objectContaining({ run_id: 'wrun_arena_live', checkpoint: 'last' })]);
    click(qa<HTMLButtonElement>('[aria-label="Discrete actions"] button', target)[1]!); await until(() => stepVal(target) === '1', 'mid-run step 1');
  });

  it('New world run dialog: submits W×H preset, SOTA recipe, VAE filtering, and cloud vs local compute', async () => {
    const api = dialogApi(), origModels = api.worldModels.bind(api);
    api.worldModels = async () => {
      const list = await origModels();
      return [...list, { ...list[0]!, id: 'wm_latent_world', name: 'arena-latent-world', width: 128, height: 72, imgsz: 128, latent_space: true }, { ...list[0]!, id: 'wvae_f8', name: 'arena-vae-f8', width: 128, height: 72, imgsz: 128, latent_space: false }];
    };
    const createSpy = vi.spyOn(api, 'createWorldRun'), target = openWorld(api, '/world?tab=runs');
    await until(() => q('[data-world-run-detail]', target), 'runs ready');

    const dlg = await newRunDialog(target);
    typeIn(inp('#wrun-width', dlg), '70'); await submitForm(dlg);
    expect([textOf(dlg).includes('multiple of 8'), createSpy.mock.calls.length]).toEqual([true, 0]);
    click(btn(dlg, '128×72')); typeIn(inp('#wrun-name', dlg), 'sota-cloud-run');
    const vaeOpts = qa<HTMLOptionElement>('#wrun-vae-options option', dlg).map((o) => o.value);
    expect([vaeOpts.includes('wvae_f8'), vaeOpts.includes('wm_latent_world')]).toEqual([true, false]);
    click(btn(q('[aria-label="Recurrent spatial memory channels"]', dlg)!, '32 ch'));
    for (const [id, val] of [['#wrun-bptt', '4'], ['#wrun-sf', '0.25'], ['#wrun-term', '4'], ['#wrun-vae', 'wvae_f8']] as const) typeIn(inp(id, dlg), val);
    for (const sw of qa<HTMLInputElement>('details.advanced input[role="switch"]', dlg)) click(sw);
    await until(() => (q<HTMLSelectElement>('#wrun-runon', dlg)?.options.length ?? 0) >= 2, 'cloud connections');
    const runOnSel = sel('#wrun-runon', dlg), cloudConnId = runOnSel.options[1]!.value;
    chooseOpt(runOnSel, cloudConnId);
    await until(() => { const o = q<HTMLSelectElement>('#wrun-offer', dlg); return !!o && !o.disabled && o.value !== ''; }, 'offers');
    expect(inp('#wrun-vae', dlg).disabled).toBe(true);
    await submitForm(dlg); await until(() => createSpy.mock.calls.length === 1, 'cloud run created');
    expect(createSpy.mock.calls[0]![0]).toMatchObject({ width: 128, height: 72, memory_channels: 32, bptt_steps: 4, self_forcing_prob: 0.25, terminal_oversample: 4, cache_ram: true, flip_augment: true, compute: expect.objectContaining({ connection_id: cloudConnId }) });
    expect(createSpy.mock.calls[0]![0].vae_id).toBeUndefined();

    const dlg2 = await newRunDialog(target);
    chooseOpt(sel('#wrun-runon', dlg2), 'local'); typeIn(inp('#wrun-name', dlg2), 'sota-local-vae'); typeIn(inp('#wrun-vae', dlg2), 'wvae_f8');
    await submitForm(dlg2); await until(() => createSpy.mock.calls.length === 2, 'local run created');
    expect([createSpy.mock.calls[1]![0].vae_id, createSpy.mock.calls[1]![0].compute]).toEqual(['wvae_f8', undefined]);
  });

  it('Playground mid-run URL defers until loaded, preserves settings across polls/Reset, and re-enters split-canvas browser mode cleanly', async () => {
    const api = new MockApi('normal', 0), [oRuns, oEnvs, oDs] = [api.worldRuns.bind(api), api.worldEnvs.bind(api), api.worldDatasets.bind(api)];
    const [runsGate, envsGate, dsGate] = [deferred<void>(), deferred<void>(), deferred<void>()];
    api.worldRuns = async () => (await runsGate.promise, oRuns());
    api.worldEnvs = async () => (await envsGate.promise, oEnvs());
    api.worldDatasets = async () => (await dsGate.promise, oDs());
    const createSpy = vi.spyOn(api, 'createWorldSession'), tDef = openWorld(api, '/world?tab=playground&run=wrun_drive_done&checkpoint=last');
    await pause(); expect(createSpy).not.toHaveBeenCalled();
    runsGate.resolve(); dsGate.resolve(); envsGate.resolve();
    await until(() => createSpy.mock.calls.length === 1 && qa('input[type="range"]', tDef).length >= 2, 'drive session');
    expect(createSpy).toHaveBeenCalledWith(expect.objectContaining({ run_id: 'wrun_drive_done', checkpoint: 'last', solver: 'heun', denoise_steps: 4 }));
    teardownRoute();

    const api2 = new MockApi('normal', 0), oRuns2 = api2.worldRuns.bind(api2); let polls = 0;
    api2.worldRuns = async () => (polls++, (await oRuns2()).map((r) => (r.id === 'wrun_arena_live' ? { ...r, step: r.step + polls * 10 } : r)));
    const resetSpy = vi.spyOn(api2, 'resetWorldSession'), pollCbs: (() => void)[] = [], origSetInt = globalThis.setInterval;
    const intSpy = vi.spyOn(globalThis, 'setInterval').mockImplementation(((fn: TimerHandler, ms?: number, ...a: unknown[]) => {
      if (ms === 10_000 && typeof fn === 'function') pollCbs.push(fn as () => void);
      return origSetInt(fn, ms, ...a);
    }) as typeof setInterval);
    try {
      const target = openWorld(api2, '/world?tab=playground&run=wrun_arena_live&checkpoint=last'); await waitActions(target);
      const solverG = q('[aria-label="ODE integrator"]', target)!, denoiseG = q('[aria-label="Denoising steps per frame"]', target)!;
      const envSel = sel('#world-env-select', target), chips = qa<HTMLButtonElement>('.cf-chip', target);
      const state = () => [btn(solverG, 'Heun').getAttribute('aria-checked'), btn(denoiseG, '8').getAttribute('aria-checked'), envSel.value, chips[0]!.getAttribute('aria-pressed')];
      click(btn(solverG, 'Heun')); click(btn(denoiseG, '8')); chooseOpt(envSel, 'breakout'); click(chips[0]!);
      const before = polls; for (const cb of pollCbs) cb(); await until(() => polls > before, 'poll done');
      expect(state()).toEqual(['true', 'true', 'breakout', 'false']);
      click(btn(target, 'Reset')); await until(() => resetSpy.mock.calls.length === 1 && !btn(target, 'Reset').disabled, 'reset done');
      expect(state()).toEqual(['true', 'true', 'breakout', 'false']);
    } finally { intSpy.mockRestore(); }
    teardownRoute();

    const neverFetch = new Promise<Response>(() => {}), origFetch = globalThis.fetch, origImageData = globalThis.ImageData;
    vi.stubGlobal('fetch', ((input: RequestInfo | URL, init?: RequestInit) => init?.method === 'HEAD' && String(input).includes('folo-wasm') ? neverFetch : origFetch(input, init)) as typeof fetch);
    const painted: HTMLCanvasElement[] = [];
    (globalThis as Record<string, unknown>).ImageData = class { constructor(public data: Uint8ClampedArray, public width: number, public height: number) {} };
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (this: HTMLCanvasElement) {
      return { imageSmoothingEnabled: true, clearRect: () => {}, drawImage: () => {}, putImageData: () => { painted.push(this); } } as unknown as CanvasRenderingContext2D;
    });
    vi.spyOn(BrowserWorldEngine.prototype, 'load').mockResolvedValue({ arch: 'dit', width: 64, height: 64, memoryChannels: 0, latentSpace: false, actionSpace: { kind: 'discrete', names: ['noop', 'up', 'down', 'left', 'right'] } } as never);
    vi.spyOn(BrowserWorldEngine.prototype, 'resetEnv').mockReturnValue(new Uint8Array(64 * 64 * 4).fill(128));
    vi.spyOn(BrowserWorldEngine.prototype, 'dispose').mockImplementation(() => {});
    try {
      const { target: pg } = openRoute('/world?tab=playground', () => <World />, { api: new MockApi('normal', 0), mode: 'live' });
      const runOnG = await until(() => q('[aria-label="Where to run world model inference"]', pg), 'run-on');
      click(btn(runOnG, 'CPU'));
      await until(() => qa('.canvas-well.split canvas.pixel-canvas', pg).length === 2 && painted.length >= 2, 'split 1');
      const firstReal = qa<HTMLCanvasElement>('.canvas-well.split canvas.pixel-canvas', pg)[0]!;
      click(btn(runOnG, 'Server')); await until(() => q('.canvas-well.split', pg) === null, 'single');
      painted.length = 0; click(btn(runOnG, 'CPU'));
      await until(() => qa('.canvas-well.split canvas.pixel-canvas', pg).length === 2 && painted.length >= 2, 'split 2');
      expect([firstReal.isConnected, painted.includes(firstReal), painted.every((c) => c.isConnected)]).toEqual([false, false, true]);
    } finally { (globalThis as Record<string, unknown>).ImageData = origImageData; }
  });
});

describe('RL Lab', () => {
  const snapshot = (phase: 'collecting' | 'cancelled'): WorldRlExperiment =>
    ({ id: 'demo-request', config: DEFAULT_RL, phase, progress: 0, world_losses: [], curve: [], report: null, error: null });

  it('renders recorded run transport, resets playback on replacement, preserves metric focus, and starts/stops server experiments', async () => {
    const api = new MockApi('normal', 0), start = vi.spyOn(api, 'startWorldRl'), target = openWorld(api, '/world?tab=rl');
    const report = await until(() => q<HTMLElement>('[data-rl-report]', target), 'recording'), frames = recording.report.replay;
    const change = recording.report.trained_return - recording.report.baseline_return;
    expect([textOf(target).includes('Recorded example'), textOf(target).includes('Start experiment'), textOf(report).includes(change ? `${signed(change)} vs. start` : 'No change')]).toEqual([true, false, true]);
    const image = () => q<HTMLImageElement>('img', report)!, slider = q<HTMLInputElement>('input[type="range"]', report)!;
    click(q<HTMLButtonElement>('[aria-label="Next step"]', report)!); expect(image().alt).toContain('step 2,');
    typeIn(slider, frames.length); expect([image().alt.includes(`step ${frames.length},`), textOf(report).includes('Replay')]).toEqual([true, true]);
    click(btn(report, 'Next reward')); expect(image().alt).toContain(`step ${frames.findIndex((f) => f.reward !== 0) + 1},`);
    expect(start).not.toHaveBeenCalled();
    teardownRoute();

    const data = signal<WorldRlExperiment>({ ...recording as WorldRlExperiment, phase: 'evaluating', report: null });
    const { target: tRes } = openRoute('/world?tab=rl', () => <RlResults run={data.get()} />);
    const metric = await until(() => q<HTMLSelectElement>('[aria-label="Training metric"]', tRes), 'learning curve');
    metric.focus(); chooseOpt(metric, 'entropy'); data.set(recording as WorldRlExperiment);
    await until(() => q('[data-rl-report]', tRes), 'measured results');
    expect([document.activeElement === metric, metric.value]).toEqual([true, 'entropy']);
    const sl2 = () => q<HTMLInputElement>('input[type="range"]', tRes); typeIn(sl2()!, 3); click(btn(tRes, 'Play'));
    data.set({ ...data.peek(), report: { ...recording.report, replay: recording.report.replay.slice(0, 2) } });
    await until(() => sl2()?.value === '1', 'new replay');
    expect(textOf(tRes)).not.toContain('Pause');
    teardownRoute();

    const api2: Api = new MockApi('normal', 0), features = [FEATURE_WORLD_MODELS, FEATURE_WORLD_RL];
    vi.spyOn(api2, 'system').mockResolvedValue({ ...await api2.system(), features });
    const start2 = vi.spyOn(api2, 'startWorldRl').mockResolvedValue(snapshot('collecting'));
    const stop2 = vi.spyOn(api2, 'cancelWorldRl').mockResolvedValue(snapshot('cancelled'));
    const { target: tLive } = openRoute('/world?tab=rl', () => <World />, { api: api2, mode: 'live', features });
    const input = await until(() => q<HTMLInputElement>('#rl-seed', tLive), 'seed');
    typeIn(input, '4294967296'); expect(btn(tLive, 'Start experiment').disabled).toBe(true);
    typeIn(input, '42'); click(btn(tLive, 'Start experiment'));
    await until(() => textOf(tLive).includes('Stop experiment'), 'stop control');
    expect([start2.mock.calls[0]?.[0], input.disabled]).toEqual([DEFAULT_RL, true]);
    click(btn(tLive, 'Stop experiment')); await until(() => textOf(tLive).includes('Stopped'), 'cancelled');
    expect(stop2).toHaveBeenCalledWith('demo-request');
  });
});
