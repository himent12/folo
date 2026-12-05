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

function deferred<T>() {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

afterEach(teardownRoute);

describe('World Models route (#/world)', () => {
  it('renders clean feature-gated empty state when server lacks world_models', async () => {
    const { target } = openRoute('/world', () => <World />, { api: 'no-world' });
    await until(() => textOf(target).includes('World models are not enabled on this server'), 'unsupported state');
    expect(q('[role="tablist"]', target)).toBeNull();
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
    click(rightBtn);
    await until(() => stepVal() === '1', 'step 1');

    // Keyboard shortcut (ArrowUp / w) triggers another step when keyboard capture is on
    fireKey(window, 'ArrowUp');
    await until(() => stepVal() === '2', 'step 2 via keyboard');

    // Toggle keyboard capture off: ArrowRight should NOT advance step
    const kbdSwitch = q<HTMLInputElement>('input[role="switch"]', target)!;
    click(kbdSwitch);
    expect(kbdSwitch.checked).toBe(false);
    fireKey(window, 'ArrowRight');
    await new Promise((r) => setTimeout(r, 30));
    expect(stepVal()).toBe('2');

    // Compare Counterfactuals renders side-by-side branches WITHOUT advancing live step beyond 2
    click(btn(target, /Compare Counterfactuals/));
    await until(() => qa('[data-counterfactual-branches] .cf-branch', target).length >= 2, 'counterfactual branches');
    expect(stepVal()).toBe('2');

    // Reset returns step to 0
    click(btn(target, 'Reset'));
    await until(() => stepVal() === '0', 'reset to step 0');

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

    // Open Generate Synthetic dialog and create a new dataset
    click(btn(target, 'Generate Synthetic'));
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
    click(btn(target, 'New World Run'));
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

    // Run Evaluate
    click(btn(target, 'Run Evaluate'));
    await until(() => textOf(q('[data-world-eval-report]', target)).includes('16-step'), 'horizon decay 16-step');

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
    click(btn(target, 'New World Run'));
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
    click(btn(target, 'Generate Synthetic'));
    await until(() => q('dialog[open]', target), 'synth dialog');
    typeIn(q<HTMLInputElement>('#synth-res', target)!, '16');
    await submitForm(q('dialog[open]', target)!);
    expect(textOf(q('dialog[open]', target))).toContain('multiple of 8 between 32 and 512');
    expect(createSpy).not.toHaveBeenCalled();

    typeIn(q<HTMLInputElement>('#synth-res', target)!, '512');
    typeIn(q<HTMLInputElement>('#synth-eps', target)!, '500');
    typeIn(q<HTMLInputElement>('#synth-steps', target)!, '100');
    await submitForm(q('dialog[open]', target)!);
    expect(textOf(q('dialog[open]', target))).toContain('128 MiB');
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
    await until(() => textOf(q('dialog[open]', target)).includes('Export breakout-world-n'), 'export dialog B');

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

  it('New World Run dialog: submits rectangular WxH preset, SOTA recipe fields, VAE picker, and cloud compute', async () => {
    stubDialogEnv();
    const api = new MockApi('normal', 0);
    const origModels = api.worldModels.bind(api);
    api.worldModels = async () => {
      const list = await origModels();
      return [
        ...list,
        {
          ...list[0]!,
          id: 'wm_vae_f8',
          name: 'arena-vae-f8',
          width: 128,
          height: 72,
          imgsz: 128,
          latent_space: true,
        },
      ];
    };
    const createSpy = vi.spyOn(api, 'createWorldRun');

    const { target } = openRoute('/world?tab=runs', () => <World />, { api });
    await until(() => q('[data-world-run-detail]', target), 'run detail loaded');

    click(btn(target, 'New World Run'));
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

    // Select configured cloud connection and wait for GPU offers
    await until(() => (q<HTMLSelectElement>('#wrun-runon', dlg)?.options.length ?? 0) >= 2, 'cloud connections loaded');
    const runOnSel = q<HTMLSelectElement>('#wrun-runon', dlg)!;
    const cloudConnId = runOnSel.options[1]!.value;
    chooseOpt(runOnSel, cloudConnId);
    await until(() => {
      const offerSel = q<HTMLSelectElement>('#wrun-offer', dlg);
      return !!offerSel && !offerSel.disabled && offerSel.value !== '';
    }, 'cloud GPU offers loaded');

    // Configure Advanced / SOTA recipe controls
    const memGroup = q('[aria-label="Recurrent spatial memory channels"]', dlg)!;
    click(btn(memGroup, '32 ch'));
    typeIn(q<HTMLInputElement>('#wrun-bptt', dlg)!, '4');
    typeIn(q<HTMLInputElement>('#wrun-sf', dlg)!, '0.25');
    typeIn(q<HTMLInputElement>('#wrun-term', dlg)!, '4');
    chooseOpt(q<HTMLSelectElement>('#wrun-vae', dlg)!, 'wm_vae_f8');
    const advSwitches = qa<HTMLInputElement>('details.advanced input[role="switch"]', dlg);
    click(advSwitches[0]!); // cache_ram
    click(advSwitches[1]!); // flip_augment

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
    expect(sent.vae_id).toBe('wm_vae_f8');
    expect(sent.compute?.connection_id).toBe(cloudConnId);
    expect(sent.compute?.offer_id).toBeTruthy();

    // Created run detail renders rectangular W×H, memory, latent, and cloud badges
    await until(() => textOf(q('[data-world-run-detail]', target)).includes('sota-cloud-run'), 'new run selected');
    const detailText = textOf(q('[data-world-run-detail]', target));
    expect(detailText).toContain('128×72');
    expect(detailText).toContain('mem 32ch');
    expect(detailText).toContain('Latent');
    expect(detailText).toContain('Cloud');
  });

  it('Runs detail: renders per-horizon rollout PSNR/SSIM decay chart, ACS chart, and opens mid-run Playground via run_id + checkpoint', async () => {
    const api = new MockApi('normal', 0);
    const createSessSpy = vi.spyOn(api, 'createWorldSession');

    const { target } = openRoute('/world?tab=runs', () => <World />, { api });
    await until(() => q('[data-world-run-detail]', target), 'run detail');

    // Verify Rollout Horizon Decay (PSNR/SSIM toggle) and Action Sensitivity (ACS) charts render
    const detail = q('[data-world-run-detail]', target)!;
    await until(() => textOf(detail).includes('Per-horizon rollout PSNR decay by epoch'), 'rollout PSNR chart');
    expect(textOf(detail)).toContain('Rollout Horizon Decay');
    expect(textOf(detail)).toContain('Action Sensitivity (ACS)');
    expect(textOf(detail)).toContain('Action-conditioning sensitivity accuracy over epochs');
    expect(textOf(detail)).toContain('16-step');

    // Toggle Rollout Horizon Decay chart from PSNR to SSIM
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
});
