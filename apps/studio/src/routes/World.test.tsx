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
import RlResults from './world/RlResults';
import { DEFAULT_RL, signed } from './world/rlSession';
import { actionKeys, keyToDiscreteAction } from './world/worldCanvas';

afterEach(teardownRoute);

const pause = (ms = 20) => new Promise((r) => setTimeout(r, ms));
const stepVal = (t: HTMLElement) => textOf(qa('[aria-label="Live rollout telemetry"] .stat .value', t)[0]);
const waitActions = (t: HTMLElement) => until(() => q('[aria-label="Discrete actions"] button:not([disabled])', t), 'enabled actions');
const waitDlg = (t: HTMLElement) => until(() => q('dialog[open]', t), 'open dialog');
const dialogApi = () => (stubDialogEnv(), new MockApi('normal', 0));
const openWorld = (api: MockApi, path = '/world', features?: readonly string[] | null) => openRoute(path, () => <World />, { api, features }).target;
const worldRow = (target: HTMLElement, name: string) => qa('tbody tr', target).find((tr) => textOf(tr).includes(name))!;
const runDetail = (target: HTMLElement) => textOf(q('[data-world-run-detail]', target));
const waitDetail = (target: HTMLElement, value: string, what: string) => until(() => runDetail(target).includes(value), what);
const newRunDialog = (target: HTMLElement) => (click(btn(target, 'New world run')), waitDlg(target));

describe('World Models route (#/world)', () => {
  it('maps action-pad hints and 9-direction Arena layouts while preserving custom actions', () => {
    const names = ['fire', 'north', 'west', 'steer_right', 'brake', 'jump', 'up', 'test', 'duck', 'dash'];
    const keys = actionKeys(names);
    expect(keys.map((k) => k.hint)).toEqual(['Space', 'W', 'A', 'D', 'S', '6', '7', '8', '9', '']);
    for (const k of keys) if (k.hint) expect(keyToDiscreteAction(k.hint === 'Space' ? ' ' : k.hint, names)).toBe(k.index);
    expect(actionKeys(['noop', 'left', 'right']).map((k) => k.row)).toEqual([1, 1, 1]);

    const arena = ['noop', 'up', 'down', 'left', 'right', 'up_left', 'up_right', 'down_left', 'down_right'];
    const pad = actionKeys(arena);
    expect([pad.map((k) => k.row), pad.map((k) => k.index), pad[4]!.name]).toEqual([[1, 1, 1, 2, 2, 2, 3, 3, 3], [5, 1, 6, 3, 0, 4, 7, 2, 8], 'No-op']);
    for (const k of pad.filter((k) => k.index >= 5)) expect([k.slot, keyToDiscreteAction(k.hint, arena)]).toEqual([arena[k.index], k.index]);
    const custom = actionKeys([...arena, 'up_left', 'jump_high']);
    expect([custom[9]!.slot, custom[10]!.name]).toEqual([undefined, 'jump_high']);
  });

  it('reports drawn step, retries without stepping, and discards pixels across reset', async () => {
    const images: HTMLImageElement[] = [], drawImage = vi.fn(), clearRect = vi.fn();
    vi.stubGlobal('Image', class extends Image { constructor() { super(); images.push(this); } override set src(_src: string) {} });
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (this: HTMLCanvasElement) {
      return this.classList.contains('pixel-canvas') ? ({ drawImage, clearRect } as unknown as CanvasRenderingContext2D) : null;
    });
    const api = new MockApi('normal', 0), steps = vi.spyOn(api, 'stepWorldSession'), target = openWorld(api, '/world', null);
    const frame = () => q('canvas.pixel-canvas', target)?.getAttribute('aria-label');
    const complete = async (n: number, ev: 'load' | 'error') => { await until(() => images[n]?.onload, `frame ${n}`); images[n]!.dispatchEvent(new Event(ev)); await Promise.resolve(); };
    await complete(0, 'load');
    await until(() => frame() === 'World frame at step 0', 'step 0');
    expect(qa<HTMLElement>('.action-grid button', target).map((el) => el.dataset.slot)).toEqual(['up', 'left', 'center', 'right', 'down']);
    const move = () => click(q<HTMLButtonElement>('.act-btn[data-slot=right]', target)!);
    move(); await complete(1, 'error');
    await until(() => textOf(target).includes('Could not display step 1. Showing step 0.'), 'previous-frame warning');
    expect([frame(), textOf(target).includes('Previous frame')]).toEqual(['World frame at step 0', true]);
    click(btn(target, 'Retry frame')); await complete(2, 'load');
    await until(() => frame() === 'World frame at step 1', 'retried pixels');
    expect([steps.mock.calls.length, document.activeElement === q('.canvas-well', target), textOf(target).includes('Retry frame')]).toEqual([1, true, false]);
    move(); await until(() => images[3]?.onload, 'slow frame');
    click(btn(target, 'Reset')); await complete(4, 'error');
    await until(() => frame() === 'Frame unavailable', 'reset unavailable');
    images[3]!.dispatchEvent(new Event('load'));
    expect([frame(), drawImage.mock.calls.length]).toEqual(['Frame unavailable', 2]);
    expect(clearRect.mock.invocationCallOrder.at(-1)).toBeGreaterThan(drawImage.mock.invocationCallOrder.at(-1)!);
  });

  it('links the Playground phone destinations in both directions and gates each feature separately', async () => {
    const links = (t: HTMLElement) => qa<HTMLAnchorElement>('nav[aria-label="Playground sections"] a', t).map((a) => [a.hash, a.getAttribute('aria-current')]);
    for (const features of [[], [FEATURE_WORLD_MODELS], [RL_FEATURE], [FEATURE_WORLD_MODELS, RL_FEATURE]]) {
      const { target } = openRoute('/playground', () => <Playground />, { api: 'normal', features });
      const expected: (string | null)[][] = features.length ? [['#/playground', 'page']] : [];
      if (features.includes(FEATURE_WORLD_MODELS)) expected.push(['#/world', null]);
      if (features.includes(RL_FEATURE)) expected.push(['#/rl', null]);
      expect(links(target)).toEqual(expected);
    }
    const world = openWorld(new MockApi('normal', 0), '/world', null);
    await until(() => links(world).length === 3, 'world links from system capabilities');
    expect(links(world)).toEqual([['#/playground', null], ['#/world', 'page'], ['#/rl', null]]);
    expect(links(openRoute('/rl', () => <Rl />, { api: 'normal', features: [RL_FEATURE] }).target)).toEqual([['#/playground', null], ['#/rl', 'page']]);
  });

  it('gates unsupported servers and validates seeds', async () => {
    const { target: tNo } = openRoute('/world', () => <World />, { api: 'no-world' });
    await until(() => textOf(tNo).includes('World models are not enabled on this server'), 'unsupported');
    expect(q('[role="tablist"]', tNo)).toBeNull();

    const api = dialogApi(), reset = vi.spyOn(api, 'resetWorldSession'), target = openWorld(api, '/world', null);
    await waitActions(target);
    const input = q<HTMLInputElement>('input[aria-label="Seed"]', target)!;
    for (const bad of ['1.5', '-1', '', '9007199254740992']) {
      typeIn(input, bad);
      expect([input.getAttribute('aria-invalid'), btn(target, 'Apply').disabled, btn(target, 'Reset').disabled]).toEqual(['true', true, true]);
    }
    expect(reset).not.toHaveBeenCalled();
    typeIn(input, '0'); expect(input.hasAttribute('aria-invalid')).toBe(false);
    click(btn(target, 'Apply'));
    await until(() => reset.mock.calls.length === 1, 'reset call');
    expect(reset.mock.calls[0]![1]?.seed).toBe(0);
  });

  it.each([['/world', false, 'Generate dataset', '#synth-name'], ['/world?tab=models', true, 'New world run', '#wrun-name'], ['/world?tab=runs', false, 'Generate dataset', '#synth-name']] as const)(
    'opens the next setup step from %s when no models exist', async (path, hasData, action, field) => {
      const api = dialogApi();
      vi.spyOn(api, 'worldModels').mockResolvedValue([]); vi.spyOn(api, 'worldRuns').mockResolvedValue([]);
      if (!hasData) vi.spyOn(api, 'worldDatasets').mockResolvedValue([]);
      const target = openWorld(api, path);
      const next = await until(() => q<HTMLButtonElement>('.empty .actions button', target), 'setup button');
      expect(textOf(next)).toBe(action);
      click(next); await until(() => q(`dialog[open] ${field}`, target), 'setup form');
    });

  it('Playground tab: steps discrete/keyboard/continuous actions, compares counterfactuals, guards Space/errors, and cleans up superseded sessions', async () => {
    const target = openWorld(dialogApi());
    await until(() => q('[data-world-tab="playground"] canvas', target), 'canvas');
    await waitActions(target);

    expect(qa<HTMLButtonElement>('[role="radio"]', target).find((b) => textOf(b) === 'WebGPU')?.disabled).toBe(true);
    const chips = qa<HTMLButtonElement>('.cf-chip', target), resetBtn = btn(target, 'Reset');
    expect([chips.length, chips.filter((c) => c.getAttribute('aria-pressed') === 'true').length]).toEqual([5, 3]);
    resetBtn.focus(); fireKey(resetBtn, ' '); await pause(); expect(stepVal(target)).toBe('0');

    const rightBtn = qa<HTMLButtonElement>('[aria-label="Discrete actions"] button', target).find((b) => textOf(b).startsWith('right'))!;
    expect([rightBtn.dataset.slot, textOf(q('kbd', rightBtn))]).toEqual(['right', 'D']);
    click(rightBtn); await until(() => stepVal(target) === '1', 'step 1');

    const frame = q<HTMLElement>('.canvas-well', target)!;
    for (const [el, key] of [[window, 'ArrowUp'], [document.body, ' '], [rightBtn, 'w'], [frame, 'ArrowLeft']] as const) expect(fireKey(el, key).defaultPrevented).toBe(false);
    frame.focus(); expect(fireKey(frame, 'ArrowUp').defaultPrevented).toBe(true);
    await until(() => stepVal(target) === '2', 'step 2');
    expect([fireKey(frame, 'Escape').defaultPrevented, document.activeElement === q('#world-keyboard-controls', target), fireKey(frame, 'ArrowDown').defaultPrevented]).toEqual([true, true, false]);

    const kbdSwitch = inp('input[role="switch"]', target); click(kbdSwitch);
    expect([kbdSwitch.checked, q('[aria-label="Discrete actions"] kbd', target), frame.tabIndex]).toEqual([false, null, -1]);
    frame.focus(); expect([fireKey(frame, 'ArrowRight').defaultPrevented, stepVal(target)]).toEqual([false, '2']);

    click(btn(target, /Compare branches/));
    await until(() => qa('[data-counterfactual-branches] .cf-branch', target).length >= 2, 'cf branches');
    expect([stepVal(target), textOf(target).includes('From step 2')]).toEqual(['2', true]);
    for (const b of qa('.cf-branch', target)) expect(qa('figcaption', b).map(textOf)).toEqual(['t+1', 't+2', 't+3', 't+4']);
    click(rightBtn); await until(() => stepVal(target) === '3', 'step 3'); expect(textOf(target)).toContain('From step 2');
    click(btn(target, 'Reset')); await until(() => stepVal(target) === '0', 'reset'); expect(textOf(target)).not.toContain('From step 2');

    chooseOpt(sel('#world-model-select', target), 'wm_drive_n');
    await until(() => qa('input[type="range"]', target).length >= 2 && !btn(target, 'Step action').disabled, 'continuous sliders');
    click(btn(target, 'Step action')); await until(() => stepVal(target) === '1', 'continuous step 1');

    const errApi = new MockApi('normal', 0);
    errApi.worldModels = async () => { throw new ApiError(500, 'internal', 'World catalog unavailable'); };
    const tErr = openWorld(errApi);
    await until(() => textOf(tErr).includes('Could not load world models'), 'models error');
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
    await until(() => createdIds.length === 1 && gatedFirst, 'session 1 pending frame');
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

  it('shows the transition into a frame, including terminal reward, and retries the same missing frame', async () => {
    const api = new MockApi('normal', 0), read = api.worldEpisode.bind(api);
    api.worldEpisode = async (dataset, id) => ({ ...await read(dataset, id), frames: 3, actions: [0, 1], rewards: [0.25, -2], dones: [false, true], frame_urls: ['a', 'b', 'c'] });
    let fail = true;
    const load = vi.spyOn(api, 'worldFrameUrl').mockImplementation(async (raw) => {
      if (raw === 'c' && fail) { fail = false; throw new Error('unreachable'); }
      return 'data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22/%3E';
    });
    const target = openWorld(api, '/world?tab=datasets'), inspector = await until(() => q<HTMLElement>('[data-episode-inspector]', target), 'inspector');
    const fields = () => qa('dd', inspector).map((el) => textOf(el));
    expect([fields(), textOf(inspector).includes('Return -1.75')]).toEqual([['Initial frame', '—', '—'], true]);
    const step = () => click(q<HTMLButtonElement>('button[aria-label="Next frame"]', inspector)!);
    step(); expect(fields().slice(1)).toEqual(['0.250', 'No']);
    step(); await until(() => textOf(inspector).includes('Retry frame'), 'frame error');
    expect(fields().slice(1)).toEqual(['-2.000', 'Yes']);
    btn(inspector, 'Retry frame').focus(); click(btn(inspector, 'Retry frame'));
    await until(() => q<HTMLImageElement>('img', inspector)?.alt.endsWith('frame 2'), 'recovered');
    expect([document.activeElement === q('input[type="range"]', inspector), load.mock.calls.slice(-2).map(([u]) => u), q<HTMLButtonElement>('button[aria-label="Next frame"]', inspector)?.disabled]).toEqual([true, ['c', 'c'], true]);
  });

  it('clears old episode choices on a failed second page and retries only the failed request', async () => {
    const api = new MockApi('normal', 0), target = openWorld(api, '/world?tab=datasets');
    await until(() => q('[data-episode-inspector]', target), 'arena inspector');
    click(worldRow(target, 'breakout-64'));
    await until(() => textOf(target).includes('1–40 / 60') && q('[data-episode-inspector]', target), 'first page');
    const pages = vi.spyOn(api, 'worldDatasetEpisodes').mockRejectedValueOnce(new Error('page unavailable'));
    const details = vi.spyOn(api, 'worldEpisode').mockRejectedValueOnce(new Error('detail unavailable'));
    click(q<HTMLButtonElement>('button[aria-label="Next episode page"]', target)!);
    await until(() => textOf(target).includes('Could not load episode page'), 'page error');
    expect([q('#world-ep-select', target), details.mock.calls.length]).toEqual([null, 0]);
    click(btn(target, 'Retry'));
    await until(() => details.mock.calls.length && textOf(target).includes('Could not load episode'), 'detail error');
    expect(qa('#world-ep-select option', target)).toHaveLength(20);
    click(btn(target, 'Retry'));
    await until(() => q('[data-episode-inspector]', target), 'recovered');
    expect([pages.mock.calls.map(([, q]) => q?.offset), details.mock.calls[1]]).toEqual([[40, 40], details.mock.calls[0]]);
  });

  it('Datasets tab: scrubs episodes, switches without stale errors, paginates >40, validates bounds, and generates a synthetic dataset', async () => {
    const api = dialogApi(), origEpisode = api.worldEpisode.bind(api);
    let failFirst = true;
    api.worldEpisode = async (dsId, epId) => { if (failFirst && dsId === 'wds_arena') { failFirst = false; throw new ApiError(500, 'ep_boom', 'Transient failure'); } return origEpisode(dsId, epId); };
    const target = openWorld(api, '/world?tab=datasets');
    await until(() => textOf(target).includes('Could not load episode'), 'episode error');
    click(worldRow(target, 'breakout-64'));
    await until(() => q('[data-episode-inspector]', target), 'breakout episode');
    expect(textOf(target)).not.toContain('Could not load episode');
    click(q<HTMLButtonElement>('button[aria-label="Next frame"]', target)!);
    await until(() => textOf(q('[data-episode-inspector]', target)).includes('1 /'), 'frame 1');

    const nextPage = q<HTMLButtonElement>('button[aria-label="Next episode page"]', target)!;
    expect(nextPage.disabled).toBe(false); click(nextPage);
    await until(() => textOf(target).includes('41–60 / 60'), 'page 2');

    const createSpy = vi.spyOn(api, 'createSyntheticWorldDataset');
    click(btn(target, 'Generate dataset'));
    const dlg = await waitDlg(target);
    typeIn(q<HTMLInputElement>('#synth-res', dlg)!, '16'); await submitForm(dlg);
    expect([textOf(dlg).includes('multiple of 8 between 32 and 512'), createSpy.mock.calls.length]).toEqual([true, 0]);
    const setSize = (res: number, eps: number, steps: number) => {
      typeIn(q<HTMLInputElement>('#synth-res', dlg)!, res); typeIn(q<HTMLInputElement>('#synth-eps', dlg)!, eps); typeIn(q<HTMLInputElement>('#synth-steps', dlg)!, steps);
    };
    setSize(512, 500, 100); expect(textOf(q('.budget.over', dlg))).toContain('50,500 frames');
    await submitForm(dlg);
    expect([textOf(q('[role="alert"]', dlg)).includes('128 MiB'), createSpy.mock.calls.length]).toEqual([true, 0]);

    typeIn(q<HTMLInputElement>('#synth-name', dlg)!, 'qa-breakout'); setSize(64, 16, 16); await submitForm(dlg);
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
      const target = openWorld(api2, '/world?tab=models');
      const svg = await until(() => q<SVGSVGElement>('svg[aria-label="PSNR by rollout horizon"]', target), 'evaluation curve');
      expect(q('.line', svg)!.getAttribute('d')!.match(/M/g)).toHaveLength(2);
      svg.getBoundingClientRect = () => makeRect(0, 0, 600, 160);
      const axis = q('.axis', svg)!, [x1, x2] = [Number(axis.getAttribute('x1')), Number(axis.getAttribute('x2'))];
      const [h0, hGap, hLast] = [rollout[0]!.horizon, rollout[1]!.horizon, rollout.at(-1)!.horizon];
      tapAt(svg, x1 + ((hGap - h0) / (hLast - h0)) * (x2 - x1));
      expect([Boolean(q('.cursor.pinned', svg)), textOf(q('.curve .legend .at', target)), textOf(q('.curve .legend .val', target)), qa('.dot', svg).length, svg.innerHTML.includes('NaN') || svg.innerHTML.includes('Infinity')])
        .toEqual([true, `${hGap}-step`, '—', 0, false]);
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
    expect(txt).not.toContain('+-1.23');

    const dlBtn = q<HTMLButtonElement>('button[aria-label="Download arena-world-s-best weights"]', target)!;
    expect([dlBtn.tagName, dlBtn.disabled, q('a[aria-label="Download arena-world-s-best weights"]', target)]).toEqual(['BUTTON', true, null]);

    click(btn(target, 'Evaluate'));
    await until(() => !btn(target, 'Evaluate').disabled && textOf(q('[data-world-eval-report]', target)).includes('16-step'), 'eval done');
    const horizon = q('[aria-label="Evaluation rollout horizon decay"]', target)!, firstRow = textOf(q('tbody tr', horizon));
    click(btn(q('[aria-label="Evaluation metric"]', target)!, 'SSIM'));
    await until(() => textOf(target).includes('SSIM by rollout horizon'), 'SSIM chart');
    expect([textOf(q('tbody tr', horizon)), qa('tbody tr:first-child td', horizon).length]).toEqual([firstRow, 5]);

    click(q<HTMLButtonElement>('button[aria-label="Export arena-world-s-best"]', target)!);
    const dlgA = await waitDlg(target);
    click(btn(dlgA, 'Export')); click(btn(dlgA, 'Close'));
    click(q<HTMLButtonElement>('button[aria-label="Export breakout-world-n"]', target)!);
    await until(() => textOf(q('dialog[open] h3', target)) === 'breakout-world-n', 'export B');
    exportA.resolve({ path: 'D:/folo/exports/STALE-MODEL-A.folo', bytes: 9999, format: 'folo-f16' });
    await new Promise((r) => setTimeout(r, 20));
    expect(textOf(q('dialog[open]', target))).not.toContain('STALE-MODEL-A.folo');
    click(btn(q('dialog[open]', target)!, 'Export'));
    await until(() => textOf(q('dialog[open]', target)).includes('folo-f16'), 'export result B');
    click(btn(q('dialog[open]', target)!, 'Close'));

    click(btn(worldRow(target, 'breakout-world-n'), 'Playground'));
    await until(() => q('[data-world-tab="playground"] canvas', target), 'playground');
    expect(q<HTMLSelectElement>('#world-model-select', target)?.value).toBe('wm_breakout_n');
  });

  it('Runs tab: live SSE before refresh, error clearing, stop/delete, rollout/ACS charts, mid-run Playground, and cloud checkpoint guard', async () => {
    const api = dialogApi(), [oRuns, oEvents, oMetrics, oSamples] = [api.worldRuns.bind(api), api.worldRunEvents.bind(api), api.worldRunMetrics.bind(api), api.worldRunSamples.bind(api)];
    let holdRefresh = false;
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
        ...list.filter((r) => r.id !== 'wrun_arena_live'),
      ];
    };
    api.worldRunEvents = (id, h) => (handlersByRun.set(id, h), id === 'wrun_cloud_live' ? () => {} : oEvents(id, h));
    api.worldRunMetrics = async (id) => {
      if (id === 'wrun_drive_done') throw new ApiError(500, 'metrics_err', 'Drive metrics failed');
      return id === 'wrun_cloud_live' ? { steps: [], epochs: [] } : oMetrics(id);
    };
    api.worldRunSamples = async (id) => (id === 'wrun_cloud_live' ? { epoch: 0, samples: [] } : oSamples(id));

    const target = openWorld(api, '/world?tab=runs'), detail = await until(() => q('[data-world-run-detail]', target), 'run detail');
    await until(() => textOf(detail).includes('Per-horizon rollout PSNR decay by epoch'), 'PSNR chart');
    for (const s of ['arena-world-n-live', '1-step', '16-step', 'Rollout horizon decay', 'Action sensitivity (ACS)']) expect(textOf(detail)).toContain(s);
    click(btn(q('[aria-label="Rollout decay metric"]', detail)!, 'SSIM'));
    await until(() => textOf(detail).includes('Per-horizon rollout SSIM decay by epoch'), 'SSIM chart');

    const playArea = () => q('[data-world-run-playground]', target)!;
    click(btn(playArea(), 'last')); expect(btn(playArea(), 'last').getAttribute('aria-checked')).toBe('true');
    click(worldRow(target, 'arena-world-s')); await waitDetail(target, 'arena-world-s', 'arena-world-s');
    expect(btn(playArea(), 'best').getAttribute('aria-checked')).toBe('true');

    click(worldRow(target, 'cloud-world-n-live')); await waitDetail(target, 'cloud-world-n-live', 'cloud run');
    expect(q('[data-world-run-playground]', target)).toBeNull();
    handlersByRun.get('wrun_cloud_live')?.epoch?.({ epoch: 2, train_loss: { flow: 0.14, reward: 0.02, done: 0, total: 0.16 }, val_psnr_1step: 25.4, val_ssim_1step: 0.88, copy_last_delta_psnr: 2.1, acs_acc: 0.81, acs_div: 0.04, rollout: [{ horizon: 1, psnr: 25.4, ssim: 0.88, mse: 0.0029, delta_l1: 0.036 }], duration_s: 15.1 });
    await waitDetail(target, '2 / 40', 'cloud epoch');
    expect(q('[data-world-run-playground]', target)).toBeNull();

    click(worldRow(target, 'drive-world-n')); await until(() => textOf(target).includes('Could not load run metrics'), 'metrics error');
    click(worldRow(target, 'arena-world-n-live')); await until(() => !textOf(target).includes('Could not load run metrics'), 'error cleared');

    holdRefresh = true;
    const dlg = await newRunDialog(target);
    typeIn(q<HTMLInputElement>('#wrun-name', dlg)!, 'sse-early-run'); await submitForm(dlg);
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
    expect(textOf(q('[data-playground-run-target]', target))).toContain('last checkpoint');
    expect(createSessSpy).toHaveBeenCalledWith(expect.objectContaining({ run_id: 'wrun_arena_live', checkpoint: 'last' }));
    click(qa<HTMLButtonElement>('[aria-label="Discrete actions"] button', target)[1]!);
    await until(() => stepVal(target) === '1', 'mid-run step 1');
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
    click(btn(dlg, '128×72')); expect([inp('#wrun-width', dlg).value, inp('#wrun-height', dlg).value]).toEqual(['128', '72']);
    typeIn(inp('#wrun-width', dlg), '70'); await submitForm(dlg);
    expect([textOf(dlg).includes('multiple of 8'), createSpy.mock.calls.length]).toEqual([true, 0]);

    click(btn(dlg, '128×72')); typeIn(inp('#wrun-name', dlg), 'sota-cloud-run');
    const vaeOpts = qa<HTMLOptionElement>('#wrun-vae-options option', dlg).map((o) => o.value);
    expect([vaeOpts.includes('wvae_f8'), vaeOpts.includes('wm_latent_world')]).toEqual([true, false]);

    click(btn(q('[aria-label="Recurrent spatial memory channels"]', dlg)!, '32 ch'));
    for (const [id, val] of [['#wrun-bptt', '4'], ['#wrun-sf', '0.25'], ['#wrun-term', '4'], ['#wrun-vae', 'wvae_f8']] as const) typeIn(inp(id, dlg), val);
    const advSwitches = qa<HTMLInputElement>('details.advanced input[role="switch"]', dlg);
    click(advSwitches[0]!); click(advSwitches[1]!);

    await until(() => (q<HTMLSelectElement>('#wrun-runon', dlg)?.options.length ?? 0) >= 2, 'cloud connections');
    const runOnSel = sel('#wrun-runon', dlg), cloudConnId = runOnSel.options[1]!.value;
    chooseOpt(runOnSel, cloudConnId);
    await until(() => { const o = q<HTMLSelectElement>('#wrun-offer', dlg); return !!o && !o.disabled && o.value !== ''; }, 'offers');
    expect(inp('#wrun-vae', dlg).disabled).toBe(true);
    await submitForm(dlg); await until(() => createSpy.mock.calls.length === 1, 'cloud run created');
    const sentCloud = createSpy.mock.calls[0]![0];
    expect(sentCloud).toMatchObject({ width: 128, height: 72, memory_channels: 32, bptt_steps: 4, self_forcing_prob: 0.25, terminal_oversample: 4, cache_ram: true, flip_augment: true, compute: expect.objectContaining({ connection_id: cloudConnId }) });
    expect(sentCloud.vae_id).toBeUndefined();
    await waitDetail(target, 'sota-cloud-run', 'cloud detail');
    for (const tok of ['128×72', 'mem 32ch', 'Cloud']) expect(runDetail(target)).toContain(tok);

    const dlg2 = await newRunDialog(target);
    chooseOpt(sel('#wrun-runon', dlg2), 'local'); typeIn(inp('#wrun-name', dlg2), 'sota-local-vae');
    expect(inp('#wrun-vae', dlg2).disabled).toBe(false);
    typeIn(inp('#wrun-vae', dlg2), 'wvae_f8'); await submitForm(dlg2);
    await until(() => createSpy.mock.calls.length === 2, 'local run created');
    expect([createSpy.mock.calls[1]![0].vae_id, createSpy.mock.calls[1]![0].compute]).toEqual(['wvae_f8', undefined]);
    await waitDetail(target, 'sota-local-vae', 'local detail'); expect(runDetail(target)).toContain('Latent');
  });

  it('Playground mid-run URL: defers session until resources load, preserves user settings across polls and Reset', async () => {
    const api = new MockApi('normal', 0), [oRuns, oEnvs, oDs] = [api.worldRuns.bind(api), api.worldEnvs.bind(api), api.worldDatasets.bind(api)];
    const [runsGate, envsGate, dsGate] = [deferred<void>(), deferred<void>(), deferred<void>()];
    api.worldRuns = async () => (await runsGate.promise, oRuns());
    api.worldEnvs = async () => (await envsGate.promise, oEnvs());
    api.worldDatasets = async () => (await dsGate.promise, oDs());
    const createSpy = vi.spyOn(api, 'createWorldSession'), tDef = openWorld(api, '/world?tab=playground&run=wrun_drive_done&checkpoint=last');
    await pause(); expect(createSpy).not.toHaveBeenCalled();
    runsGate.resolve(); dsGate.resolve(); await pause(15); expect(createSpy).not.toHaveBeenCalled();
    envsGate.resolve();
    await until(() => createSpy.mock.calls.length === 1 && qa('input[type="range"]', tDef).length >= 2, 'drive session');
    expect(createSpy).toHaveBeenCalledWith(expect.objectContaining({ run_id: 'wrun_drive_done', checkpoint: 'last', init: expect.objectContaining({ kind: 'env_seed', env: 'drive' }), solver: 'heun', denoise_steps: 4 }));
    expect(sel('#world-env-select', tDef).value).toBe('drive');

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
      const settingsState = () => [btn(solverG, 'Heun').getAttribute('aria-checked'), btn(denoiseG, '8').getAttribute('aria-checked'), envSel.value, chips[0]!.getAttribute('aria-pressed')];
      click(btn(solverG, 'Heun')); click(btn(denoiseG, '8')); chooseOpt(envSel, 'breakout'); click(chips[0]!);
      click(btn(target, /Compare branches/));
      await until(() => qa('[data-counterfactual-branches] .cf-branch', target).length >= 2, 'cf branches');
      const countBefore = qa('[data-counterfactual-branches] .cf-branch', target).length, before = polls;
      for (const cb of pollCbs) cb();
      await until(() => polls > before, 'poll done'); await pause();
      expect([...settingsState(), qa('[data-counterfactual-branches] .cf-branch', target).length]).toEqual(['true', 'true', 'breakout', 'false', countBefore]);

      click(btn(target, 'Reset'));
      await until(() => resetSpy.mock.calls.length === 1 && !btn(target, 'Reset').disabled, 'reset done'); await pause();
      expect(resetSpy).toHaveBeenCalledWith(expect.any(String), expect.objectContaining({ init: expect.objectContaining({ kind: 'env_seed', env: 'breakout' }) }));
      expect(settingsState()).toEqual(['true', 'true', 'breakout', 'false']);
    } finally { intSpy.mockRestore(); }
  });

  it('retries failed World run metrics in place, isolates stale retries, formats solver labels, and re-enters split-canvas browser mode cleanly', async () => {
    const api = new MockApi('normal', 0), [oRuns, oMetrics] = [api.worldRuns.bind(api), api.worldRunMetrics.bind(api)];
    let failOnce = true;
    api.worldRuns = async () => (await oRuns()).map((r) => (r.id === 'wrun_drive_done' ? { ...r, config: { ...r.config, solver: 'unipc2', denoise_steps: 1 } } : r));
    api.worldRunMetrics = async (id) => {
      if (id === 'wrun_drive_done' && failOnce) { failOnce = false; throw new ApiError(500, 'metrics_err', 'Temporary failure'); }
      return oMetrics(id);
    };
    const target = openWorld(api, '/world?tab=runs');
    await until(() => q('[data-world-run-detail]', target), 'initial run detail');
    click(worldRow(target, 'drive-world-n'));
    await until(() => textOf(target).includes('Could not load run metrics'), 'metrics error shown');
    expect(textOf(q('[data-world-run-detail] .sampler', target))).toBe('UniPC-2 · 1 step');
    click(btn(q('[data-world-run-detail]', target)!, 'Retry'));
    await until(() => !textOf(target).includes('Could not load run metrics') && textOf(q('[data-world-run-detail]', target)).includes('Per-horizon rollout PSNR'), 'metrics recovered via Retry');
    click(btn(q('[data-world-run-playground]', target)!, 'Test in Playground'));
    await until(() => q('[data-world-tab="playground"] .model-facts', target), 'playground facts');
    click(btn(q('[aria-label="ODE integrator"]', target)!, 'UniPC-2'));
    click(btn(q('[aria-label="Denoising steps per frame"]', target)!, '1'));
    expect(textOf(q('[data-world-tab="playground"] .model-facts', target))).toContain('UniPC-2 · 1 step');
    teardownRoute();

    const api2 = new MockApi('normal', 0), oMetrics2 = api2.worldRunMetrics.bind(api2);
    const retryGate = deferred<Awaited<ReturnType<typeof api2.worldRunMetrics>>>();
    let driveCalls = 0;
    api2.worldRunMetrics = async (id) => id === 'wrun_drive_done' ? (++driveCalls === 1 ? Promise.reject(new ApiError(500, 'metrics_err', 'Initial failure')) : retryGate.promise) : oMetrics2(id);
    const t2 = openWorld(api2, '/world?tab=runs');
    await until(() => q('[data-world-run-detail]', t2), 'initial run detail');
    click(worldRow(t2, 'drive-world-n')); await until(() => textOf(t2).includes('Could not load run metrics'), 'drive error shown');
    click(btn(q('[data-world-run-detail]', t2)!, 'Retry')); await until(() => driveCalls === 2, 'retry in flight');
    click(worldRow(t2, 'arena-world-n-live')); await waitDetail(t2, 'arena-world-n-live', 'switched to arena run');
    retryGate.reject(new ApiError(500, 'stale_retry', 'Stale drive retry error'));
    await new Promise((r) => setTimeout(r, 20));
    expect([textOf(t2).includes('Could not load run metrics'), textOf(t2).includes('Stale drive retry error')]).toEqual([false, false]);

    // Mounted PlaygroundTab split-canvas test: Server -> CPU (split) -> Server (single) -> CPU (split again).
    const neverFetch = new Promise<Response>(() => {}), origFetch = globalThis.fetch, origImageData = globalThis.ImageData;
    vi.stubGlobal('fetch', ((input: RequestInfo | URL, init?: RequestInit) => init?.method === 'HEAD' && String(input).includes('folo-wasm') ? neverFetch : origFetch(input, init)) as typeof fetch);
    const paintedCanvases: HTMLCanvasElement[] = [], sawFailedWarning: boolean[] = [];
    (globalThis as Record<string, unknown>).ImageData = class { constructor(public data: Uint8ClampedArray, public width: number, public height: number) {} };
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (this: HTMLCanvasElement) {
      return { imageSmoothingEnabled: true, clearRect: () => {}, drawImage: () => {}, putImageData: () => { paintedCanvases.push(this); } } as unknown as CanvasRenderingContext2D;
    });
    vi.spyOn(BrowserWorldEngine.prototype, 'load').mockResolvedValue({ arch: 'dit', width: 64, height: 64, memoryChannels: 0, latentSpace: false, actionSpace: { kind: 'discrete', names: ['noop', 'up', 'down', 'left', 'right'] } } as never);
    vi.spyOn(BrowserWorldEngine.prototype, 'resetEnv').mockReturnValue(new Uint8Array(64 * 64 * 4).fill(128));
    vi.spyOn(BrowserWorldEngine.prototype, 'dispose').mockImplementation(() => {});
    try {
      const { target: pgTarget } = openRoute('/world?tab=playground', () => <World />, { api: new MockApi('normal', 0), mode: 'live' });
      const runOnGroup = await until(() => q('[aria-label="Where to run world model inference"]', pgTarget), 'run-on picker');
      click(btn(runOnGroup, 'CPU'));
      await until(() => qa('.canvas-well.split canvas.pixel-canvas', pgTarget).length === 2 && paintedCanvases.length >= 2, 'first split draw');
      sawFailedWarning.push(textOf(pgTarget).includes('Could not display step'));
      const firstReal = qa<HTMLCanvasElement>('.canvas-well.split canvas.pixel-canvas', pgTarget)[0]!;
      expect(paintedCanvases.every((c) => c.isConnected)).toBe(true);

      click(btn(runOnGroup, 'Server'));
      await until(() => q('.canvas-well.split', pgTarget) === null, 'back to server single canvas');
      expect(firstReal.isConnected).toBe(false);

      paintedCanvases.length = 0; click(btn(runOnGroup, 'CPU'));
      await until(() => qa('.canvas-well.split canvas.pixel-canvas', pgTarget).length === 2 && paintedCanvases.length >= 2, 'second split draw');
      sawFailedWarning.push(textOf(pgTarget).includes('Could not display step'));
      expect([sawFailedWarning, paintedCanvases.includes(firstReal), paintedCanvases.every((c) => c.isConnected)]).toEqual([[false, false], false, true]);
    } finally { (globalThis as Record<string, unknown>).ImageData = origImageData; }
  });
});

describe('RL Lab', () => {
  const snapshot = (phase: 'collecting' | 'cancelled'): WorldRlExperiment =>
    ({ id: 'demo-request', config: DEFAULT_RL, phase, progress: 0, world_losses: [], curve: [], report: null, error: null });

  it('labels the recorded simulator run and exposes transport controls without a training endpoint', async () => {
    const api = new MockApi('normal', 0), start = vi.spyOn(api, 'startWorldRl');
    const target = openWorld(api, '/world?tab=rl');
    const report = await until(() => q<HTMLElement>('[data-rl-report]', target), 'recording');
    const change = recording.report.trained_return - recording.report.baseline_return;
    const frames = recording.report.replay, moves = new Set(frames.map((f) => f.action)).size;
    expect([textOf(target).includes('Recorded example'), textOf(target).includes('Start experiment')]).toEqual([true, false]);
    for (const s of ['Simulator returns', 'Imagined return', change ? `${signed(change)} vs. start` : 'No change',
      'Model estimate with a curiosity bonus and critic values.', moves === 1 ? 'One move only' : `${moves} unique moves`]) {
      expect(textOf(report)).toContain(s);
    }
    const total = () => [...report.querySelectorAll('dt')].find((dt) => dt.textContent === 'Total')?.nextElementSibling?.textContent;
    expect([frames.length > 1, total(), recording.curve.length]).toEqual([true, signed(frames[0]!.reward), recording.config.iterations]);
    const image = () => q<HTMLImageElement>('img', report)!;
    expect(image().alt).toContain('step 1,');
    click(q<HTMLButtonElement>('[aria-label="Next step"]', report)!);
    expect(image().alt).toContain('step 2,');
    const slider = q<HTMLInputElement>('input[type="range"]', report)!;
    typeIn(slider, frames.length);
    expect([image().alt.includes(`step ${frames.length},`), textOf(report).includes('Replay'), total()])
      .toEqual([true, true, signed(frames.reduce((sum, f) => sum + f.reward, 0))]);
    const reward = btn(report, 'Next reward'), first = frames.findIndex((f) => f.reward !== 0);
    expect(first).toBeGreaterThanOrEqual(0);
    click(reward);
    expect(image().alt).toContain(`step ${first + 1},`);
    const gap = frames.findIndex((f, i) => !f.reward && frames.slice(i + 1).some((x) => x.reward));
    expect(gap).toBeGreaterThan(0);
    typeIn(slider, gap + 1);
    click(reward);
    expect(image().alt).toContain(`step ${frames.findIndex((f, i) => i > gap && f.reward !== 0) + 1},`);
    expect(start).not.toHaveBeenCalled();
  });

  it('stops playback and returns to the first frame when a report is replaced directly', async () => {
    const data = signal(recording as WorldRlExperiment);
    const { target } = openRoute('/world?tab=rl', () => <RlResults run={data.get()} />);
    const slider = () => q<HTMLInputElement>('input[type="range"]', target);
    await until(slider, 'replay controls');
    typeIn(slider()!, 3);
    click(btn(target, 'Play'));
    expect(textOf(target)).toContain('Pause');
    data.set({ ...data.peek(), report: { ...recording.report, replay: recording.report.replay.slice(0, 2) } });
    await until(() => slider()?.value === '1', 'new replay');
    expect([textOf(target).includes('Pause'), q<HTMLImageElement>('img', target)?.alt.includes('step 1,')]).toEqual([false, true]);
  });

  it('keeps the selected policy metric and keyboard focus when measured returns arrive', async () => {
    const run = signal<WorldRlExperiment>({ ...recording as WorldRlExperiment, phase: 'evaluating', report: null });
    const { target } = openRoute('/world?tab=rl', () => <RlResults run={run.get()} />);
    const metric = await until(() => q<HTMLSelectElement>('[aria-label="Training metric"]', target), 'learning curve');
    metric.focus(); chooseOpt(metric, 'entropy');
    expect(q('[data-rl-report]', target)).toBeNull();
    run.set(recording as WorldRlExperiment);
    await until(() => q('[data-rl-report]', target), 'measured results');
    expect([document.activeElement === metric, metric.value, textOf(target).includes('Higher entropy means less predictable actions.')]).toEqual([true, 'entropy', true]);
  });

  it('validates the seed and starts and stops the right server experiment', async () => {
    const api: Api = new MockApi('normal', 0), features = [FEATURE_WORLD_MODELS, FEATURE_WORLD_RL];
    vi.spyOn(api, 'system').mockResolvedValue({ ...await api.system(), features });
    const start = vi.spyOn(api, 'startWorldRl').mockResolvedValue(snapshot('collecting'));
    const stop = vi.spyOn(api, 'cancelWorldRl').mockResolvedValue(snapshot('cancelled'));
    const { target } = openRoute('/world?tab=rl', () => <World />, { api, mode: 'live', features });
    const input = await until(() => q<HTMLInputElement>('#rl-seed', target), 'seed input');
    typeIn(input, '4294967296');
    expect(btn(target, 'Start experiment').disabled).toBe(true);
    typeIn(input, '42');
    const control = btn(target, 'Start experiment');
    control.focus(); click(control);
    await until(() => textOf(target).includes('Stop experiment'), 'stop control');
    expect(start).toHaveBeenCalledWith(DEFAULT_RL, expect.stringMatching(/^[0-9a-f]{32}$/));
    expect([document.activeElement === btn(target, 'Stop experiment'), q('[data-rl-report]', target), input.disabled]).toEqual([true, null, true]);
    click(btn(target, 'Stop experiment'));
    await until(() => textOf(target).includes('Stopped'), 'cancellation');
    expect(stop).toHaveBeenCalledWith('demo-request');
    expect([document.activeElement === btn(target, 'Start experiment'), btn(target, 'Start experiment').disabled]).toEqual([true, false]);
  });
});
