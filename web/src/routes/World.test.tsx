// @vitest-environment happy-dom
// Component and end-to-end route tests for `#/world` (World Models & Interactive World Playground).
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, type WorldEventHandlers } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import { FEATURE_WORLD_MODELS, type WorldExportResult, type WorldStepResponse } from '$lib/api/types';
import {
  btn, chooseOpt, click, fireKey, openRoute, q, qa, stubDialogEnv, submitForm, teardownRoute, textOf, typeIn, until,
} from './routeTestHarness.testing';
import Playground from './Playground';
import World from './World';
import { actionKeys, keyToDiscreteAction } from './world/worldCanvas';

function deferred<T>() {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

afterEach(teardownRoute);

describe('World Models route (#/world)', () => {
  it('maps action-pad hints back to their actual action, including aliases and unmapped actions', () => {
    const names = ['fire', 'north', 'west', 'steer_right', 'brake', 'jump', 'up', 'test', 'duck', 'dash'];
    const keys = actionKeys(names);
    expect(keys.map((k) => k.hint)).toEqual(['Space', 'W', 'A', 'D', 'S', '6', '7', '8', '9', '']);
    for (const k of keys) {
      if (k.hint) expect(keyToDiscreteAction(k.hint === 'Space' ? ' ' : k.hint, names)).toBe(k.index);
    }
    expect(actionKeys(['noop', 'left', 'right']).map((k) => k.row)).toEqual([1, 1, 1]);
  });

  it('lays out nine Arena directions with the original numeric shortcuts and preserves custom actions', () => {
    const names = ['noop', 'up', 'down', 'left', 'right', 'up_left', 'up_right', 'down_left', 'down_right'];
    const pad = actionKeys(names);
    expect(pad.map((k) => k.row)).toEqual([1, 1, 1, 2, 2, 2, 3, 3, 3]);
    expect(pad.map((k) => k.index)).toEqual([5, 1, 6, 3, 0, 4, 7, 2, 8]);
    expect(pad[4]!.name).toBe('No-op');
    for (const k of pad.filter((k) => k.index >= 5)) {
      expect(k.slot).toBe(names[k.index]);
      expect(keyToDiscreteAction(k.hint, names)).toBe(k.index);
    }
    const custom = actionKeys([...names, 'up_left', 'jump_high']);
    expect(custom[9]!.slot).toBeUndefined();
    expect(custom[10]!.name).toBe('jump_high');
  });

  it('reports the step actually drawn, retries without stepping, and discards pixels across reset', async () => {
    const images: HTMLImageElement[] = [];
    vi.stubGlobal('Image', class extends Image {
      constructor() { super(); images.push(this); }
      override set src(_src: string) { /* Complete each decode explicitly. */ }
    });
    const drawImage = vi.fn(), clearRect = vi.fn();
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (this: HTMLCanvasElement) {
      return this.classList.contains('pixel-canvas') ? { drawImage, clearRect } as unknown as CanvasRenderingContext2D : null;
    });
    const api = new MockApi('normal', 0);
    const steps = vi.spyOn(api, 'stepWorldSession');
    const { target } = openRoute('/world', () => <World />, { api });
    const frame = () => q('canvas.pixel-canvas', target)?.getAttribute('aria-label');
    const complete = async (n: number, result: 'load' | 'error') => {
      await until(() => images[n]?.onload, 'requested frame ' + n);
      images[n]!.dispatchEvent(new Event(result));
      await Promise.resolve();
    };
    await complete(0, 'load');
    await until(() => frame() === 'World frame at step 0', 'initial pixels');
    expect(qa<HTMLElement>('.action-grid button', target).map((el) => el.dataset.slot)).toEqual(['up', 'left', 'center', 'right', 'down']);
    const move = () => click(q<HTMLButtonElement>('.act-btn[data-slot=right]', target)!);
    move();
    await complete(1, 'error');
    await until(() => textOf(target).includes('Could not display step 1. Showing step 0.'), 'previous-frame warning');
    expect(frame()).toBe('World frame at step 0');
    expect(textOf(target)).toContain('Previous frame');
    click(btn(target, 'Retry frame'));
    await complete(2, 'load');
    await until(() => frame() === 'World frame at step 1', 'retried pixels');
    expect(steps).toHaveBeenCalledTimes(1);
    expect(document.activeElement).toBe(q('.canvas-well', target));
    expect(textOf(target)).not.toContain('Retry frame');
    move();
    await until(() => images[3]?.onload, 'slow frame');
    click(btn(target, 'Reset'));
    await complete(4, 'error');
    await until(() => frame() === 'Frame unavailable', 'reset has no previous frame');
    images[3]!.dispatchEvent(new Event('load'));
    expect(frame()).toBe('Frame unavailable');
    expect(drawImage).toHaveBeenCalledTimes(2);
    expect(clearRect.mock.invocationCallOrder.at(-1)).toBeGreaterThan(drawImage.mock.invocationCallOrder.at(-1)!);
  });

  it('renders clean feature-gated empty state when server lacks world_models', async () => {
    const { target } = openRoute('/world', () => <World />, { api: 'no-world' });
    await until(() => textOf(target).includes('World models are not enabled on this server'), 'unsupported state');
    expect(q('[role="tablist"]', target)).toBeNull();
  });

  it.each([
    ['/world', false, 'Generate dataset', '#synth-name'],
    ['/world?tab=models', true, 'New world run', '#wrun-name'],
    ['/world?tab=runs', false, 'Generate dataset', '#synth-name'],
  ] as const)('opens the next setup step from %s when no models exist', async (path, hasData, action, field) => {
    stubDialogEnv();
    const api = new MockApi('normal', 0);
    vi.spyOn(api, 'worldModels').mockResolvedValue([]);
    vi.spyOn(api, 'worldRuns').mockResolvedValue([]);
    if (!hasData) vi.spyOn(api, 'worldDatasets').mockResolvedValue([]);
    const { target } = openRoute(path, () => <World />, { api });
    const next = await until(() => q<HTMLButtonElement>('.empty .actions button', target), 'next setup step');
    expect(textOf(next)).toBe(action);
    click(next);
    await until(() => q('dialog[open] ' + field, target), 'setup form');
  });

  it('keeps invalid seeds out of reset requests and accepts zero', async () => {
    stubDialogEnv();
    const api = new MockApi('normal', 0);
    const reset = vi.spyOn(api, 'resetWorldSession');
    const { target } = openRoute('/world', () => <World />, { api });
    await until(() => q('[aria-label="Discrete actions"] button:not([disabled])', target), 'enabled action pad');
    const input = q<HTMLInputElement>('input[aria-label="Seed"]', target)!;
    for (const bad of ['1.5', '-1', '', '9007199254740992']) {
      typeIn(input, bad);
      expect(input.getAttribute('aria-invalid')).toBe('true');
      expect(btn(target, 'Apply').disabled).toBe(true);
      expect(btn(target, 'Reset').disabled).toBe(true);
    }
    expect(reset).not.toHaveBeenCalled();
    typeIn(input, '0');
    expect(input.hasAttribute('aria-invalid')).toBe(false);
    click(btn(target, 'Apply'));
    await until(() => reset.mock.calls.length === 1, 'reset call');
    expect(reset.mock.calls[0]![1]?.seed).toBe(0);
  });

  it('Playground tab: steps discrete actions, responds to keyboard when enabled, resets, and compares counterfactuals without mutating live step', async () => {
    stubDialogEnv();
    const { target } = openRoute('/world', () => <World />, { api: 'normal' });
    await until(() => q('[data-world-tab="playground"] canvas', target), 'playground canvas');
    await until(() => q('[aria-label="Discrete actions"] button:not([disabled])', target), 'enabled discrete action pad');

    const stepVal = () => textOf(qa('[aria-label="Live rollout telemetry"] .stat .value', target)[0]);

    // Verify browser WebGPU/CPU buttons are disabled cleanly in mock mode
    const webgpuRadio = qa<HTMLButtonElement>('[role="radio"]', target).find((b) => textOf(b) === 'WebGPU');
    expect(webgpuRadio?.disabled).toBe(true);

    // Step once via clickable discrete action button
    const rightBtn = qa<HTMLButtonElement>('[aria-label="Discrete actions"] button', target).find((b) => textOf(b).startsWith('right'))!;
    expect(rightBtn.dataset.slot).toBe('right');
    expect(textOf(q('kbd', rightBtn))).toBe('D');
    click(rightBtn);
    await until(() => stepVal() === '1', 'step 1');

    const frame = q<HTMLElement>('.canvas-well', target)!;
    expect(fireKey(window, 'ArrowUp').defaultPrevented).toBe(false);
    expect(fireKey(document.body, ' ').defaultPrevented).toBe(false);
    expect(fireKey(rightBtn, 'w').defaultPrevented).toBe(false);
    expect(fireKey(frame, 'ArrowLeft').defaultPrevented).toBe(false);
    frame.focus();
    expect(fireKey(frame, 'ArrowUp').defaultPrevented).toBe(true);
    await until(() => stepVal() === '2', 'step 2 via keyboard');

    expect(fireKey(frame, 'Escape').defaultPrevented).toBe(true);
    expect(document.activeElement).toBe(q('#world-keyboard-controls', target));
    expect(fireKey(frame, 'ArrowDown').defaultPrevented).toBe(false);

    // Disable keyboard controls altogether, including when a frame is clicked.
    const kbdSwitch = q<HTMLInputElement>('input[role="switch"]', target)!;
    click(kbdSwitch);
    expect(kbdSwitch.checked).toBe(false);
    expect(q('[aria-label="Discrete actions"] kbd', target)).toBeNull();
    expect(frame.tabIndex).toBe(-1);
    frame.focus();
    expect(fireKey(frame, 'ArrowRight').defaultPrevented).toBe(false);
    expect(stepVal()).toBe('2');

    // Compare branches renders side-by-side branches WITHOUT advancing live step beyond 2
    click(btn(target, /Compare branches/));
    await until(() => qa('[data-counterfactual-branches] .cf-branch', target).length >= 2, 'counterfactual branches');
    expect(stepVal()).toBe('2');

    expect(textOf(target)).toContain('From step 2');
    for (const branch of qa('.cf-branch', target)) {
      expect(qa('figcaption', branch).map((el) => textOf(el))).toEqual(['t+1', 't+2', 't+3', 't+4']);
    }
    click(rightBtn);
    await until(() => stepVal() === '3', 'advance after comparing');
    expect(textOf(target)).toContain('From step 2');

    // Reset returns step to 0
    click(btn(target, 'Reset'));
    await until(() => stepVal() === '0', 'reset to step 0');

    expect(textOf(target)).not.toContain('From step 2');
    // Switch to continuous model (drive-world-n-best) and verify continuous sliders + Step action button
    const modelSel = q<HTMLSelectElement>('#world-model-select', target)!;
    chooseOpt(modelSel, 'wm_drive_n');
    await until(() => qa('input[type="range"]', target).length >= 2 && !btn(target, 'Step action').disabled, 'continuous sliders ready');
    click(btn(target, 'Step action'));
    await until(() => stepVal() === '1', 'continuous step 1');
  });

  it('Datasets tab: scrubs episodes and generates a synthetic world dataset', async () => {
    stubDialogEnv();
    const { target } = openRoute('/world?tab=datasets', () => <World />, { api: 'normal' });
    await until(() => q('[data-episode-inspector]', target), 'episode inspector');
    expect(textOf(target)).toContain('arena-64');

    // Scrub forward one frame
    click(q<HTMLButtonElement>('button[aria-label="Next frame"]', target)!);
    await until(() => textOf(q('[data-episode-inspector]', target)).includes('1 /'), 'frame 1');

    // Open Generate dataset dialog and create a new dataset
    click(btn(target, 'Generate dataset'));
    await until(() => q('dialog[open]', target), 'synthetic dialog');
    typeIn(q<HTMLInputElement>('#synth-name', target)!, 'qa-breakout');
    await submitForm(q('dialog[open]', target)!);
    await until(() => textOf(target).includes('qa-breakout'), 'new synthetic dataset');
  });

  it('Runs tab: shows live SSE run detail, launches a new world run, and stops an active run', async () => {
    stubDialogEnv();
    const { target } = openRoute('/world?tab=runs', () => <World />, { api: 'normal' });
    await until(() => q('[data-world-run-detail]', target), 'run detail');
    expect(textOf(target)).toContain('arena-world-n-live');
    expect(textOf(q('[data-world-run-detail]', target))).toContain('1-step');

    // Launch a new world training run
    click(btn(target, 'New world run'));
    await until(() => q('dialog[open]', target), 'new world run dialog');
    typeIn(q<HTMLInputElement>('#wrun-name', target)!, 'arena-ci-run');
    await submitForm(q('dialog[open]', target)!);
    await until(() => textOf(target).includes('arena-ci-run'), 'created world run');

    // Stop the newly launched active run
    const stopBtn = await until(() => q<HTMLButtonElement>('button[aria-label="Stop arena-ci-run"]', target), 'stop button for created run');
    click(stopBtn);
    await until(() => q('button[aria-label="Delete arena-ci-run"]', target), 'stopped run shows delete');
  });

  it('Models tab: evaluates model with horizon decay table, exports weights, and opens in Playground', async () => {
    stubDialogEnv();
    const { target } = openRoute('/world?tab=models', () => <World />, { api: 'normal' });
    await until(() => q('[data-world-eval-report]', target), 'model eval report');
    expect(textOf(target)).toContain('arena-world-s-best');

    // Evaluate model
    click(btn(target, 'Evaluate'));
    await until(() => !btn(target, 'Evaluate').disabled && textOf(q('[data-world-eval-report]', target)).includes('16-step'), 'evaluation completed');

    const horizon = q('[aria-label="Evaluation rollout horizon decay"]', target)!;
    const first = textOf(q('tbody tr', horizon));
    const metric = q('[aria-label="Evaluation metric"]', target)!;
    click(btn(metric, 'SSIM'));
    await until(() => textOf(target).includes('SSIM by rollout horizon'), 'SSIM rollout chart');
    expect(textOf(q('tbody tr', horizon))).toBe(first);
    expect(qa('tbody tr:first-child td', horizon)).toHaveLength(5);

    // Open Export dialog and export f16
    click(q<HTMLButtonElement>('button[aria-label="Export arena-world-s-best"]', target)!);
    await until(() => q('dialog[open]', target), 'export dialog');
    click(btn(q('dialog[open]', target)!, 'Export'));
    await until(() => textOf(q('dialog[open]', target)).includes('folo-f16'), 'export result');
    click(btn(q('dialog[open]', target)!, 'Close'));

    // Open breakout model in Playground
    const breakoutRow = qa('tbody tr', target).find((tr) => textOf(tr).includes('breakout-world-n'))!;
    click(btn(breakoutRow, 'Playground'));
    await until(() => q('[data-world-tab="playground"] canvas', target), 'switched to playground');
    expect(q<HTMLSelectElement>('#world-model-select', target)?.value).toBe('wm_breakout_n');
  });

  it('Playground tab: deletes superseded server session during worldFrameUrl and ignores stale step results', async () => {
    const api = new MockApi('normal', 0);
    const origCreate = api.createWorldSession.bind(api);
    const origFrameUrl = api.worldFrameUrl.bind(api);
    const origStep = api.stepWorldSession.bind(api);
    const origDelete = api.deleteWorldSession.bind(api);

    const createdIds: string[] = [];
    const deletedIds: string[] = [];
    const firstFrameGate = deferred<void>();
    let gatedFirstFrame = false;
    const stepGate = deferred<WorldStepResponse>();

    api.createWorldSession = async (body) => {
      const s = await origCreate(body);
      createdIds.push(s.id);
      return s;
    };
    api.worldFrameUrl = async (url) => {
      const resolved = await origFrameUrl(url);
      if (!gatedFirstFrame) {
        gatedFirstFrame = true;
        await firstFrameGate.promise;
      }
      return resolved;
    };
    api.deleteWorldSession = async (id) => {
      deletedIds.push(id);
      return origDelete(id);
    };
    api.stepWorldSession = async (id, body) => {
      const res = await origStep(id, body);
      return stepGate.promise.then(() => res);
    };

    const { target } = openRoute('/world', () => <World />, { api });
    await until(() => createdIds.length === 1 && gatedFirstFrame, 'initial session created while worldFrameUrl pending');
    const firstSessionId = createdIds[0]!;

    // Switch model BEFORE first session's worldFrameUrl resolves -> resolving it MUST delete firstSessionId, not leak it
    const modelSel = q<HTMLSelectElement>('#world-model-select', target)!;
    chooseOpt(modelSel, 'wm_breakout_n');
    await until(() => createdIds.length === 2 && !q<HTMLButtonElement>('[aria-label="Discrete actions"] button', target)?.disabled, 'second session ready');
    firstFrameGate.resolve();
    await until(() => deletedIds.includes(firstSessionId), 'superseded first session deleted after pending worldFrameUrl');

    // Start a slow step on session 2, then switch to session 3 before it settles
    const actionBtn = qa<HTMLButtonElement>('[aria-label="Discrete actions"] button', target)[0]!;
    click(actionBtn);
    chooseOpt(modelSel, 'wm_arena_s');
    await until(() => createdIds.length === 3 && !q<HTMLButtonElement>('[aria-label="Discrete actions"] button', target)?.disabled, 'third session ready');

    // Resolve stale step from session 2: step counter on session 3 MUST remain 0
    stepGate.resolve({
      session_id: createdIds[1]!, step: 99, frame: { index: 99, width: 64, height: 64, url: '' },
      reward: 1, done: false, latency_ms: 10,
    });
    await new Promise((r) => setTimeout(r, 20));
    const stepVal = () => textOf(qa('[aria-label="Live rollout telemetry"] .stat .value', target)[0]);
    expect(stepVal()).toBe('0');
    expect(deletedIds).toContain(firstSessionId);
    expect(deletedIds).toContain(createdIds[1]!);
  });

  it('Playground tab: does not hijack Space on focused interactive buttons, shows all discrete CF choices, and renders ErrorState on models load failure', async () => {
    const api = new MockApi('normal', 0);
    const { target } = openRoute('/world', () => <World />, { api });
    await until(() => q('[aria-label="Discrete actions"] button:not([disabled])', target), 'playground ready');

    // All 5 arena discrete actions appear in the counterfactual picker (default 3 selected)
    const chips = qa<HTMLButtonElement>('.cf-chip', target);
    expect(chips.length).toBe(5);
    expect(chips.filter((c) => c.getAttribute('aria-pressed') === 'true').length).toBe(3);

    // Space key targeted at a focused button MUST NOT fire a world step
    const stepVal = () => textOf(qa('[aria-label="Live rollout telemetry"] .stat .value', target)[0]);
    const resetBtn = btn(target, 'Reset');
    resetBtn.focus();
    fireKey(resetBtn, ' ');
    await new Promise((r) => setTimeout(r, 30));
    expect(stepVal()).toBe('0');

    // Failed GET /api/world/models shows ErrorState with Retry instead of EmptyState
    const errApi = new MockApi('normal', 0);
    errApi.worldModels = async () => { throw new ApiError(500, 'internal', 'World catalog unavailable'); };
    const { target: errTarget } = openRoute('/world', () => <World />, { api: errApi });
    await until(() => textOf(errTarget).includes('Could not load world models'), 'models error state');
    expect(textOf(errTarget)).not.toContain('No world models available');
    expect(btn(errTarget, 'Retry')).toBeTruthy();
  });

  it('Runs tab: newly created run receives live SSE before list refresh and switching runs clears stale errors/samples', async () => {
    stubDialogEnv();
    const api = new MockApi('normal', 0);
    const origRuns = api.worldRuns.bind(api);
    const origEvents = api.worldRunEvents.bind(api);
    const origMetrics = api.worldRunMetrics.bind(api);

    let holdRefresh = false;
    const refreshGate = deferred<void>();
    const handlersByRun = new Map<string, WorldEventHandlers>();

    api.worldRuns = async () => {
      if (holdRefresh) await refreshGate.promise;
      return origRuns();
    };
    api.worldRunEvents = (id, h) => {
      handlersByRun.set(id, h);
      return origEvents(id, h);
    };
    api.worldRunMetrics = async (id) => {
      if (id === 'wrun_drive_done') throw new ApiError(500, 'metrics_err', 'Drive metrics failed');
      return origMetrics(id);
    };

    const { target } = openRoute('/world?tab=runs', () => <World />, { api });
    await until(() => q('[data-world-run-detail]', target), 'initial run detail');

    // Switch to drive run (triggers metrics error), then switch back -> error clears immediately
    const driveRow = qa('tbody tr', target).find((tr) => textOf(tr).includes('drive-world-n'))!;
    click(driveRow);
    await until(() => textOf(target).includes('Could not load run metrics'), 'metrics error shown');
    const liveRow = qa('tbody tr', target).find((tr) => textOf(tr).includes('arena-world-n-live'))!;
    click(liveRow);
    await until(() => !textOf(target).includes('Could not load run metrics'), 'metrics error cleared on switch');

    // Create a new run while worldRuns() refresh is held back -> live SSE still updates activeRun!
    holdRefresh = true;
    click(btn(target, 'New world run'));
    await until(() => q('dialog[open]', target), 'create dialog');
    typeIn(q<HTMLInputElement>('#wrun-name', target)!, 'sse-early-run');
    await submitForm(q('dialog[open]', target)!);

    let createdId = '';
    await until(() => {
      for (const id of handlersByRun.keys()) {
        if (!['wrun_arena_live', 'wrun_arena_done', 'wrun_drive_done'].includes(id)) { createdId = id; return true; }
      }
      return false;
    }, 'SSE subscribed for newly created run');

    handlersByRun.get(createdId)?.step?.({
      epoch: 3, step: 48, lr: 0.0003, loss: { flow: 0.12, reward: 0.02, done: 0, total: 0.14 },
      samples_per_s: 190, eta_s: 60, steps_per_epoch: 16, epochs: 40,
    });
    await until(() => textOf(q('[data-world-run-detail]', target)).includes('3 / 40'), 'live SSE updated epoch before list refresh');
    refreshGate.resolve();
  });

  it('Datasets tab: switches datasets without stale episode 404, validates synthetic bounds, and paginates >40 episodes', async () => {
    stubDialogEnv();
    const api = new MockApi('normal', 0);
    const origEpisode = api.worldEpisode.bind(api);
    const requestedPairs: string[] = [];
    let failFirstEp = true;
    api.worldEpisode = async (dsId, epId) => {
      requestedPairs.push(`${dsId}:${epId}`);
      if (failFirstEp && dsId === 'wds_arena') {
        failFirstEp = false;
        throw new ApiError(500, 'ep_boom', 'Transient episode load failure');
      }
      return origEpisode(dsId, epId);
    };

    const { target } = openRoute('/world?tab=datasets', () => <World />, { api });
    await until(() => textOf(target).includes('Could not load episode'), 'initial episode error');

    // Switch to breakout dataset: previous error MUST clear and no stale arena episode requested for breakout
    const breakoutRow = qa('tbody tr', target).find((tr) => textOf(tr).includes('breakout-64'))!;
    click(breakoutRow);
    await until(() => q('[data-episode-inspector]', target), 'breakout episode loaded');
    expect(textOf(target)).not.toContain('Could not load episode');

    // Episode pagination controls appear because mock dataset has 60 episodes (> 40 page size)
    const nextPageBtn = q<HTMLButtonElement>('button[aria-label="Next episode page"]', target)!;
    expect(nextPageBtn).toBeTruthy();
    expect(nextPageBtn.disabled).toBe(false);
    click(nextPageBtn);
    await until(() => textOf(target).includes('41–60 / 60'), 'second episode page');

    // Synthetic dataset validation rejects < 32 px resolution and > 128 MiB budget without calling API
    const createSpy = vi.spyOn(api, 'createSyntheticWorldDataset');
    click(btn(target, 'Generate dataset'));
    await until(() => q('dialog[open]', target), 'synth dialog');
    typeIn(q<HTMLInputElement>('#synth-res', target)!, '16');
    await submitForm(q('dialog[open]', target)!);
    expect(textOf(q('dialog[open]', target))).toContain('multiple of 8 between 32 and 512');
    expect(createSpy).not.toHaveBeenCalled();

    typeIn(q<HTMLInputElement>('#synth-res', target)!, '512');
    typeIn(q<HTMLInputElement>('#synth-eps', target)!, '500');
    typeIn(q<HTMLInputElement>('#synth-steps', target)!, '100');
    expect(textOf(q('.budget.over', target))).toContain('50,500 frames');
    await submitForm(q('dialog[open]', target)!);
    expect(textOf(q('dialog[open] [role="alert"]', target))).toContain('128 MiB');
    expect(createSpy).not.toHaveBeenCalled();
  });

  it('Models tab: disables weights download in mock mode, isolates export dialog across model switches, and formats negative delta PSNR', async () => {
    stubDialogEnv();
    const api = new MockApi('normal', 0);
    const origModels = api.worldModels.bind(api);
    const exportA = deferred<WorldExportResult>();
    api.worldModels = async () => {
      const list = await origModels();
      if (list[0]?.eval) list[0].eval.copy_last_delta_psnr = -1.23;
      return list;
    };
    api.exportWorldModel = async (id, body) => {
      if (id === 'wm_arena_s') return exportA.promise;
      return { path: `D:/folo/exports/${id}-${body.format}.folo`, bytes: 1234, format: body.format ?? 'folo-f16' };
    };

    const { target } = openRoute('/world?tab=models', () => <World />, { api });
    await until(() => q('[data-world-eval-report]', target), 'eval report');

    // Negative copy_last_delta_psnr must not render "+-1.23 dB"
    const reportText = textOf(q('[data-world-eval-report]', target));
    expect(reportText).toContain('-1.23 dB vs copy-last');
    expect(reportText).not.toContain('+-1.23');

    // Weights download renders as disabled <button> (not <a href>) in mock mode
    const dlBtn = q<HTMLButtonElement>('button[aria-label="Download arena-world-s-best weights"]', target)!;
    expect(dlBtn).toBeTruthy();
    expect(dlBtn.tagName).toBe('BUTTON');
    expect(dlBtn.disabled).toBe(true);
    expect(q('a[aria-label="Download arena-world-s-best weights"]', target)).toBeNull();

    // Start export for Model A, close and switch export dialog to Model B -> Model A's result MUST NOT appear under Model B
    click(q<HTMLButtonElement>('button[aria-label="Export arena-world-s-best"]', target)!);
    await until(() => q('dialog[open]', target), 'export dialog A');
    click(btn(q('dialog[open]', target)!, 'Export'));
    click(btn(q('dialog[open]', target)!, 'Close'));

    click(q<HTMLButtonElement>('button[aria-label="Export breakout-world-n"]', target)!);
    await until(() => textOf(q('dialog[open] h3', target)) === 'breakout-world-n', 'export dialog B');

    exportA.resolve({ path: 'D:/folo/exports/STALE-MODEL-A.folo', bytes: 9999, format: 'folo-f16' });
    await new Promise((r) => setTimeout(r, 20));
    expect(textOf(q('dialog[open]', target))).not.toContain('STALE-MODEL-A.folo');
  });

  it('Playground route renders PhoneSections link to #/world when world_models feature is active and omits it otherwise', async () => {
    const { target } = openRoute('/playground', () => <Playground />, { api: 'normal', features: [FEATURE_WORLD_MODELS] });
    await until(() => q('nav[aria-label="Playground and world models"]', target), 'phone sections shown on Playground');
    expect(q('nav[aria-label="Playground and world models"] a[href="#/world"]', target)).toBeTruthy();

    const { target: noWorldTarget } = openRoute('/playground', () => <Playground />, { api: 'no-world', features: [] });
    await new Promise((r) => setTimeout(r, 30));
    expect(q('nav[aria-label="Playground and world models"]', noWorldTarget)).toBeNull();
  });

  it('New world run dialog: submits rectangular WxH preset, SOTA recipe fields, VAE ID input (excluding latent world models), and cloud compute', async () => {
    stubDialogEnv();
    const api = new MockApi('normal', 0);
    const origModels = api.worldModels.bind(api);
    api.worldModels = async () => {
      const list = await origModels();
      return [
        ...list,
        {
          ...list[0]!,
          id: 'wm_latent_world',
          name: 'arena-latent-world',
          width: 128,
          height: 72,
          imgsz: 128,
          latent_space: true,
        },
        {
          ...list[0]!,
          id: 'wvae_f8',
          name: 'arena-vae-f8',
          width: 128,
          height: 72,
          imgsz: 128,
          latent_space: false,
        },
      ];
    };
    const createSpy = vi.spyOn(api, 'createWorldRun');

    const { target } = openRoute('/world?tab=runs', () => <World />, { api });
    await until(() => q('[data-world-run-detail]', target), 'run detail loaded');

    click(btn(target, 'New world run'));
    await until(() => q('dialog[open]', target), 'new world run dialog');
    const dlg = q('dialog[open]', target)!;

    // Pick rectangular 128×72 preset
    click(btn(dlg, '128×72'));
    expect(q<HTMLInputElement>('#wrun-width', dlg)?.value).toBe('128');
    expect(q<HTMLInputElement>('#wrun-height', dlg)?.value).toBe('72');

    // Invalid custom width (not multiple of 8) is refused client-side
    typeIn(q<HTMLInputElement>('#wrun-width', dlg)!, '70');
    await submitForm(dlg);
    expect(textOf(dlg)).toContain('multiple of 8');
    expect(createSpy).not.toHaveBeenCalled();

    // Restore 128×72 preset and name the run
    click(btn(dlg, '128×72'));
    typeIn(q<HTMLInputElement>('#wrun-name', dlg)!, 'sota-cloud-run');

    // Spatial VAE datalist MUST offer explicit wvae_* codecs and MUST NOT mislabel wm_* latent world models as VAEs
    const vaeOptValues = qa<HTMLOptionElement>('#wrun-vae-options option', dlg).map((o) => o.value);
    expect(vaeOptValues).toContain('wvae_f8');
    expect(vaeOptValues).not.toContain('wm_latent_world');

    // Configure Advanced / SOTA recipe controls + local Spatial VAE
    const memGroup = q('[aria-label="Recurrent spatial memory channels"]', dlg)!;
    click(btn(memGroup, '32 ch'));
    typeIn(q<HTMLInputElement>('#wrun-bptt', dlg)!, '4');
    typeIn(q<HTMLInputElement>('#wrun-sf', dlg)!, '0.25');
    typeIn(q<HTMLInputElement>('#wrun-term', dlg)!, '4');
    typeIn(q<HTMLInputElement>('#wrun-vae', dlg)!, 'wvae_f8');
    const advSwitches = qa<HTMLInputElement>('details.advanced input[role="switch"]', dlg);
    click(advSwitches[0]!); // cache_ram
    click(advSwitches[1]!); // flip_augment

    // Selecting a cloud GPU disables Spatial VAE (server enforces local-only VAE) and omits vae_id on submit
    await until(() => (q<HTMLSelectElement>('#wrun-runon', dlg)?.options.length ?? 0) >= 2, 'cloud connections loaded');
    const runOnSel = q<HTMLSelectElement>('#wrun-runon', dlg)!;
    const cloudConnId = runOnSel.options[1]!.value;
    chooseOpt(runOnSel, cloudConnId);
    await until(() => {
      const offerSel = q<HTMLSelectElement>('#wrun-offer', dlg);
      return !!offerSel && !offerSel.disabled && offerSel.value !== '';
    }, 'cloud GPU offers loaded');
    expect(q<HTMLInputElement>('#wrun-vae', dlg)?.disabled).toBe(true);

    await submitForm(dlg);
    await until(() => createSpy.mock.calls.length === 1, 'createWorldRun called');
    const sent = createSpy.mock.calls[0]![0];
    expect(sent.width).toBe(128);
    expect(sent.height).toBe(72);
    expect(sent.memory_channels).toBe(32);
    expect(sent.bptt_steps).toBe(4);
    expect(sent.self_forcing_prob).toBe(0.25);
    expect(sent.terminal_oversample).toBe(4);
    expect(sent.cache_ram).toBe(true);
    expect(sent.flip_augment).toBe(true);
    expect(sent.vae_id).toBeUndefined();
    expect(sent.compute?.connection_id).toBe(cloudConnId);
    expect(sent.compute?.offer_id).toBeTruthy();

    // Created cloud run detail renders rectangular W×H, memory, and cloud badges
    await until(() => textOf(q('[data-world-run-detail]', target)).includes('sota-cloud-run'), 'new run selected');
    const detailText = textOf(q('[data-world-run-detail]', target));
    expect(detailText).toContain('128×72');
    expect(detailText).toContain('mem 32ch');
    expect(detailText).toContain('Cloud');

    // Re-open dialog on This machine -> Spatial VAE is enabled again and submits vae_id without compute
    click(btn(target, 'New world run'));
    await until(() => q('dialog[open]', target), 'reopen new world run dialog');
    const dlg2 = q('dialog[open]', target)!;
    chooseOpt(q<HTMLSelectElement>('#wrun-runon', dlg2)!, 'local');
    typeIn(q<HTMLInputElement>('#wrun-name', dlg2)!, 'sota-local-vae');
    expect(q<HTMLInputElement>('#wrun-vae', dlg2)?.disabled).toBe(false);
    typeIn(q<HTMLInputElement>('#wrun-vae', dlg2)!, 'wvae_f8');
    await submitForm(dlg2);
    await until(() => createSpy.mock.calls.length === 2, 'second createWorldRun called');
    const sentLocal = createSpy.mock.calls[1]![0];
    expect(sentLocal.vae_id).toBe('wvae_f8');
    expect(sentLocal.compute).toBeUndefined();
    await until(() => textOf(q('[data-world-run-detail]', target)).includes('sota-local-vae'), 'local vae run selected');
    expect(textOf(q('[data-world-run-detail]', target))).toContain('Latent');
  });

  it('Runs detail: renders per-horizon rollout PSNR/SSIM decay chart, ACS chart, and opens mid-run Playground via run_id + checkpoint', async () => {
    const api = new MockApi('normal', 0);
    const createSessSpy = vi.spyOn(api, 'createWorldSession');

    const { target } = openRoute('/world?tab=runs', () => <World />, { api });
    await until(() => q('[data-world-run-detail]', target), 'run detail');

    // Verify Rollout horizon decay (PSNR/SSIM toggle) and Action sensitivity (ACS) charts render
    const detail = q('[data-world-run-detail]', target)!;
    await until(() => textOf(detail).includes('Per-horizon rollout PSNR decay by epoch'), 'rollout PSNR chart');
    expect(textOf(detail)).toContain('Rollout horizon decay');
    expect(textOf(detail)).toContain('Action sensitivity (ACS)');
    expect(textOf(detail)).toContain('Action-conditioning sensitivity accuracy over epochs');
    expect(textOf(detail)).toContain('16-step');

    // Toggle Rollout horizon decay chart from PSNR to SSIM
    const metricToggle = q('[aria-label="Rollout decay metric"]', detail)!;
    click(btn(metricToggle, 'SSIM'));
    await until(() => textOf(detail).includes('Per-horizon rollout SSIM decay by epoch'), 'rollout SSIM chart');

    // Select 'last' checkpoint on running run (`wrun_arena_live`) and click Test in Playground
    const playArea = q('[data-world-run-playground]', detail)!;
    click(btn(playArea, 'last'));
    click(btn(playArea, 'Test in Playground'));

    // Playground opens directly via run_id + checkpoint='last' and steps interactively
    await until(() => q('[data-playground-run-target]', target), 'playground run checkpoint banner');
    await until(() => q('[aria-label="Discrete actions"] button:not([disabled])', target), 'playground actions ready');
    expect(textOf(q('[data-playground-run-target]', target))).toContain('last checkpoint');
    expect(createSessSpy).toHaveBeenCalledWith(expect.objectContaining({
      run_id: 'wrun_arena_live',
      checkpoint: 'last',
    }));

    const stepVal = () => textOf(qa('[aria-label="Live rollout telemetry"] .stat .value', target)[0]);
    click(qa<HTMLButtonElement>('[aria-label="Discrete actions"] button', target)[1]!);
    await until(() => stepVal() === '1', 'mid-run playground step 1');
  });

  it('Models tab: displays rectangular WxH, memory channels, and latent badges', async () => {
    const api = new MockApi('normal', 0);
    const origModels = api.worldModels.bind(api);
    api.worldModels = async () => {
      const list = await origModels();
      list[0] = { ...list[0]!, latent_space: true };
      return list;
    };

    const { target } = openRoute('/world?tab=models', () => <World />, { api });
    await until(() => q('[data-world-eval-report]', target), 'models tab ready');
    const txt = textOf(target);
    expect(txt).toContain('128×72');
    expect(txt).toContain('mem 32ch');
    expect(txt).toContain('Latent');
  });

  it('Playground tab: refreshing runs and clicking Reset in a mid-run session preserves solver, denoiseSteps, envId, and cfBranches', async () => {
    const api = new MockApi('normal', 0);
    const origRuns = api.worldRuns.bind(api);
    let runsPollCount = 0;
    api.worldRuns = async () => {
      runsPollCount++;
      const list = await origRuns();
      return list.map((r) => (r.id === 'wrun_arena_live' ? { ...r, step: r.step + runsPollCount * 10 } : r));
    };
    const resetSpy = vi.spyOn(api, 'resetWorldSession');

    const pollCallbacks: (() => void)[] = [];
    const origSetInterval = globalThis.setInterval;
    const intervalSpy = vi.spyOn(globalThis, 'setInterval').mockImplementation(((fn: TimerHandler, ms?: number, ...args: unknown[]) => {
      if (ms === 10_000 && typeof fn === 'function') pollCallbacks.push(fn as () => void);
      return origSetInterval(fn, ms, ...args);
    }) as typeof setInterval);

    try {
      const { target } = openRoute('/world?tab=playground&run=wrun_arena_live&checkpoint=last', () => <World />, { api });
      await until(() => q('[aria-label="Discrete actions"] button:not([disabled])', target), 'mid-run playground ready');
      expect(pollCallbacks.length).toBeGreaterThan(0);

      // Change solver (euler -> heun), denoiseSteps (4 -> 8), envId (arena -> breakout), and CF chip selection
      const solverGroup = q('[aria-label="ODE integrator"]', target)!;
      click(btn(solverGroup, 'Heun'));
      const denoiseGroup = q('[aria-label="Denoising steps per frame"]', target)!;
      click(btn(denoiseGroup, '8'));
      const envSel = q<HTMLSelectElement>('#world-env-select', target)!;
      chooseOpt(envSel, 'breakout');
      const chips = qa<HTMLButtonElement>('.cf-chip', target);
      click(chips[0]!); // toggle first chip off so selection differs from default

      // Run counterfactuals so cfBranches is populated
      click(btn(target, /Compare branches/));
      await until(() => qa('[data-counterfactual-branches] .cf-branch', target).length >= 2, 'cf branches populated');
      const branchCountBefore = qa('[data-counterfactual-branches] .cf-branch', target).length;

      // Trigger the 10s runs poll (returns new WorldRun objects with advanced step)
      const callsBefore = runsPollCount;
      for (const cb of pollCallbacks) cb();
      await until(() => runsPollCount > callsBefore, 'runs poll completed');
      await new Promise((r) => setTimeout(r, 20));

      // All user-selected controls and counterfactual branches MUST survive runs polling
      expect(btn(solverGroup, 'Heun').getAttribute('aria-checked')).toBe('true');
      expect(btn(denoiseGroup, '8').getAttribute('aria-checked')).toBe('true');
      expect(envSel.value).toBe('breakout');
      expect(chips[0]!.getAttribute('aria-pressed')).toBe('false');
      expect(qa('[data-counterfactual-branches] .cf-branch', target).length).toBe(branchCountBefore);

      // Clicking Reset calls resetWorldSession -> session.set(next) and MUST preserve user-selected solver, denoiseSteps, envId, and cfSelected
      click(btn(target, 'Reset'));
      await until(() => resetSpy.mock.calls.length === 1 && !btn(target, 'Reset').disabled, 'reset completed');
      await new Promise((r) => setTimeout(r, 20));

      expect(resetSpy).toHaveBeenCalledWith(
        expect.any(String),
        expect.objectContaining({ init: expect.objectContaining({ kind: 'env_seed', env: 'breakout' }) }),
      );
      expect(btn(solverGroup, 'Heun').getAttribute('aria-checked')).toBe('true');
      expect(btn(denoiseGroup, '8').getAttribute('aria-checked')).toBe('true');
      expect(envSel.value).toBe('breakout');
      expect(chips[0]!.getAttribute('aria-pressed')).toBe('false');
    } finally {
      intervalSpy.mockRestore();
    }
  });

  it('Playground tab: direct URL load #/world?tab=playground&run=...&checkpoint=last defers startSession until runs/envs/datasets load and seeds with the run env', async () => {
    const api = new MockApi('normal', 0);
    const origRuns = api.worldRuns.bind(api);
    const origEnvs = api.worldEnvs.bind(api);
    const origDatasets = api.worldDatasets.bind(api);
    const runsGate = deferred<void>();
    const envsGate = deferred<void>();
    const datasetsGate = deferred<void>();

    api.worldRuns = async () => { await runsGate.promise; return origRuns(); };
    api.worldEnvs = async () => { await envsGate.promise; return origEnvs(); };
    api.worldDatasets = async () => { await datasetsGate.promise; return origDatasets(); };
    const createSessSpy = vi.spyOn(api, 'createWorldSession');

    const { target } = openRoute('/world?tab=playground&run=wrun_drive_done&checkpoint=last', () => <World />, { api });
    await new Promise((r) => setTimeout(r, 25));

    // Must NOT fire POST /api/world/sessions with hardcoded 'arena' before runs/envs/datasets resolve
    expect(createSessSpy).not.toHaveBeenCalled();

    // Resolve runs and datasets first, then envs
    runsGate.resolve();
    datasetsGate.resolve();
    await new Promise((r) => setTimeout(r, 15));
    expect(createSessSpy).not.toHaveBeenCalled();

    envsGate.resolve();
    await until(() => createSessSpy.mock.calls.length === 1, 'session created after runs/envs/datasets ready');
    await until(() => qa('input[type="range"]', target).length >= 2, 'continuous drive sliders rendered');

    expect(createSessSpy).toHaveBeenCalledTimes(1);
    expect(createSessSpy).toHaveBeenCalledWith(expect.objectContaining({
      run_id: 'wrun_drive_done',
      checkpoint: 'last',
      init: expect.objectContaining({ kind: 'env_seed', env: 'drive' }),
      solver: 'heun',
      denoise_steps: 4,
    }));
    expect(q<HTMLSelectElement>('#world-env-select', target)?.value).toBe('drive');
  });

  it('Runs tab: SSE epoch on a cloud run does not falsely enable Test in Playground before local checkpoints exist, and switching runs resets checkpoint selection', async () => {
    const api = new MockApi('normal', 0);
    const origRuns = api.worldRuns.bind(api);
    const origEvents = api.worldRunEvents.bind(api);
    const origMetrics = api.worldRunMetrics.bind(api);
    const origSamples = api.worldRunSamples.bind(api);
    const handlersByRun = new Map<string, WorldEventHandlers>();

    api.worldRuns = async () => {
      const list = await origRuns();
      const base = list.find((r) => r.id === 'wrun_arena_live')!;
      return [
        base,
        {
          ...base,
          id: 'wrun_cloud_live',
          name: 'cloud-world-n-live',
          status: 'running',
          epoch: 1,
          step: 24,
          best: null,
          model_id: null,
          has_checkpoint: false,
          has_best: false,
          config: {
            ...base.config,
            name: 'cloud-world-n-live',
            compute: { connection_id: 'conn_runpod', offer_id: 'rtx4090', max_hours: 4 },
          },
          cloud: {
            connection_id: 'conn_runpod',
            provider: 'runpod',
            instance_id: 'pod_123',
            phase: 'training',
            offer: { id: 'rtx4090', gpu: 'RTX 4090', gpu_count: 1, vram_bytes: 24 * 1024 ** 3, price_per_hour: 0.44, region: null, detail: null, availability: 'high' },
            progress: null,
            max_hours: 4,
            deadline: null,
            cost_usd: 0.02,
            synced: null,
          },
        },
        ...list.filter((r) => r.id !== 'wrun_arena_live'),
      ];
    };
    api.worldRunEvents = (id, h) => {
      handlersByRun.set(id, h);
      if (id === 'wrun_cloud_live') return () => {};
      return origEvents(id, h);
    };
    api.worldRunMetrics = async (id) => (id === 'wrun_cloud_live' ? { steps: [], epochs: [] } : origMetrics(id));
    api.worldRunSamples = async (id) => (id === 'wrun_cloud_live' ? { epoch: 0, samples: [] } : origSamples(id));

    const { target } = openRoute('/world?tab=runs', () => <World />, { api });
    await until(() => q('[data-world-run-playground]', target), 'initial run playground controls');

    // Select 'last' on wrun_arena_live, then switch to wrun_arena_done -> checkpoint resets back to 'best'
    const playArea = () => q('[data-world-run-playground]', target)!;
    click(btn(playArea(), 'last'));
    expect(btn(playArea(), 'last').getAttribute('aria-checked')).toBe('true');

    const doneRow = qa('tbody tr', target).find((tr) => textOf(tr).includes('arena-world-s'))!;
    click(doneRow);
    await until(() => textOf(q('[data-world-run-detail]', target)).includes('arena-world-s'), 'switched to arena-world-s');
    expect(btn(playArea(), 'best').getAttribute('aria-checked')).toBe('true');

    // Switch to cloud run with no local checkpoints yet -> Test in Playground MUST NOT appear
    const cloudRow = qa('tbody tr', target).find((tr) => textOf(tr).includes('cloud-world-n-live'))!;
    click(cloudRow);
    await until(() => textOf(q('[data-world-run-detail]', target)).includes('cloud-world-n-live'), 'switched to cloud run');
    expect(q('[data-world-run-playground]', target)).toBeNull();

    // Emit SSE epoch on the cloud run: metrics update, but Test in Playground MUST stay hidden until server reports local weights
    handlersByRun.get('wrun_cloud_live')?.epoch?.({
      epoch: 2,
      train_loss: { flow: 0.14, reward: 0.02, done: 0, total: 0.16 },
      val_psnr_1step: 25.4,
      val_ssim_1step: 0.88,
      copy_last_delta_psnr: 2.1,
      acs_acc: 0.81,
      acs_div: 0.04,
      rollout: [{ horizon: 1, psnr: 25.4, ssim: 0.88, mse: 0.0029, delta_l1: 0.036 }],
      duration_s: 15.1,
    });
    await until(() => textOf(q('[data-world-run-detail]', target)).includes('2 / 40'), 'cloud run epoch updated via SSE');
    expect(q('[data-world-run-playground]', target)).toBeNull();
  });
});
