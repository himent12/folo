// Unit tests for `/api/world/*` MockApi endpoints, non-mutating counterfactual rollouts, and BrowserWorldEngine.
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '../client';
import { MockApi } from './index';
import { FEATURE_WORLD_MODELS } from '../types';
import { BrowserWorldEngine, hasBrowserWorld, type FoloWorldHandle, type WorldInfo, type WorldWasmModule } from '$lib/inference/worldBrowser';

describe('MockApi world models', () => {
  it('advertises world_models in /api/system features and omits it under no-world', async () => {
    const api = new MockApi('normal', 0);
    const sys = await api.system();
    expect(sys.features).toContain(FEATURE_WORLD_MODELS);

    const off = new MockApi('no-world', 0);
    const sysOff = await off.system();
    expect(sysOff.features).not.toContain(FEATURE_WORLD_MODELS);
    await expect(off.worldModels()).rejects.toMatchObject({ status: 501, code: 'not_implemented' });
  });

  it('lists environments and supports synthetic dataset creation, episode inspection, and deletion', async () => {
    const api = new MockApi('normal', 0);
    const envs = await api.worldEnvs();
    expect(envs.map((e) => e.id)).toEqual(['arena', 'breakout', 'drive']);

    const initial = await api.worldDatasets();
    expect(initial.length).toBeGreaterThanOrEqual(3);

    const created = await api.createSyntheticWorldDataset({ name: 'test-arena', env: 'arena', episodes: 12, steps: 20, resolution: 64, seed: 7 });
    expect(created.name).toBe('test-arena');
    expect(created.episodes).toBe(12);
    expect(created.stats?.episodes).toBe(12);

    const page = await api.worldDatasetEpisodes(created.id, { limit: 10 });
    expect(page.total).toBe(12);
    expect(page.episodes.length).toBe(10);

    const detail = await api.worldEpisode(created.id, page.episodes[0]!.id);
    expect(detail.frames).toBeGreaterThan(1);
    expect(detail.frame_urls.length).toBe(detail.frames);
    expect(detail.actions.length).toBe(detail.frames - 1);

    const resolvedUrl = await api.worldFrameUrl(detail.frame_urls[0]!);
    expect(resolvedUrl.startsWith('data:image/')).toBe(true);

    await api.deleteWorldDataset(created.id);
    const after = await api.worldDatasets();
    expect(after.some((d) => d.id === created.id)).toBe(false);
  });

  it('manages world runs, metrics, filmstrip samples, SSE events, and stop/delete lifecycle', async () => {
    const api = new MockApi('normal', 0);
    const runs = await api.worldRuns();
    expect(runs.length).toBeGreaterThanOrEqual(3);

    const created = await api.createWorldRun({ dataset_id: 'wds_arena', name: 'arena-test-n', arch: 'folo-world-n', epochs: 12, solver: 'midpoint', denoise_steps: 2 });
    expect(created.status).toBe('running');
    expect(created.config.arch).toBe('folo-world-n');

    const metrics = await api.worldRunMetrics(created.id);
    expect(metrics.steps.length).toBeGreaterThan(0);
    expect(metrics.epochs.length).toBeGreaterThan(0);

    const samples = await api.worldRunSamples(created.id);
    expect(samples.samples.length).toBeGreaterThan(0);
    const stripUrl = await api.worldFrameUrl(samples.samples[0]!.filmstrip_url);
    expect(stripUrl.startsWith('data:image/')).toBe(true);

    // Active run cannot be deleted until stopped
    await expect(api.deleteWorldRun(created.id)).rejects.toMatchObject({ status: 409, code: 'world_run_active' });

    const statuses: string[] = [];
    const unsub = api.worldRunEvents(created.id, { status: (s) => statuses.push(s.status) });
    const stopped = await api.stopWorldRun(created.id);
    expect(stopped.status).toBe('stopped');
    expect(statuses).toContain('stopped');
    unsub();

    await api.deleteWorldRun(created.id);
    expect((await api.worldRuns()).some((r) => r.id === created.id)).toBe(false);
  });

  it('evaluates and exports world models and refuses ONNX with 501', async () => {
    const api = new MockApi('normal', 0);
    const models = await api.worldModels();
    expect(models.length).toBeGreaterThanOrEqual(3);

    const report = await api.evalWorldModel(models[0]!.id, { solver: 'heun', denoise_steps: 4, rollout_horizon: 16 });
    expect(report.psnr_1step).toBeGreaterThan(20);
    expect(report.rollout.map((h) => h.horizon)).toEqual([1, 2, 4, 8, 16]);
    expect(report.fps).toBeGreaterThan(0);

    const exp = await api.exportWorldModel(models[0]!.id, { format: 'folo-f16' });
    expect(exp.format).toBe('folo-f16');
    expect(exp.bytes).toBeGreaterThan(0);

    await expect(api.exportWorldModel(models[0]!.id, { format: 'onnx' })).rejects.toMatchObject({ status: 501, code: 'not_implemented' });
  });

  it('steps, resets, and branches interactive sessions without mutating live session state', async () => {
    const api = new MockApi('normal', 0);
    const sess = await api.createWorldSession({ model_id: 'wm_arena_s', init: { kind: 'env_seed', env: 'arena', seed: 42 }, solver: 'midpoint', denoise_steps: 2 });
    expect(sess.step).toBe(0);
    expect(sess.frame.url).toBeTruthy();

    const s1 = await api.stepWorldSession(sess.id, { action: 4, steps: 1 });
    expect(s1.step).toBe(1);
    expect(s1.latency_ms).toBeGreaterThan(0);

    const s2 = await api.stepWorldSession(sess.id, { action: 2, steps: 1 });
    expect(s2.step).toBe(2);
    const liveDataUrlBefore = await api.worldFrameUrl(s2.frame.url!);

    // Counterfactual rollout MUST NOT advance the live session OR replace the live session's current frame
    const rollout = await api.rolloutWorldSession(sess.id, { branches: [[1, 1, 1], [3, 3, 3], [4, 4, 4]] });
    expect(rollout.start_step).toBe(2);
    expect(rollout.branches.length).toBe(3);
    expect(rollout.branches[0]!.frames.length).toBe(3);

    const after = await api.worldSession(sess.id);
    expect(after.step).toBe(2);
    expect(after.frame.index).toBe(s2.frame.index);
    expect(after.frame.url).toBe(s2.frame.url);
    expect(await api.worldFrameUrl(after.frame.url!)).toBe(liveDataUrlBefore);

    const reset = await api.resetWorldSession(sess.id, { seed: 99 });
    expect(reset.step).toBe(0);

    await api.deleteWorldSession(sess.id);
    await expect(api.worldSession(sess.id)).rejects.toBeInstanceOf(ApiError);
  });

  it('publishes a WorldModel into the mock catalog when a simulated run completes', async () => {
    const api = new MockApi('normal', 0);
    const created = await api.createWorldRun({ dataset_id: 'wds_arena', name: 'finish-fast', arch: 'folo-world-n', epochs: 1 });
    expect(created.status).toBe('completed');
    expect(created.model_id).toBeTruthy();

    const models = await api.worldModels();
    const published = models.find((m) => m.id === created.model_id);
    expect(published).toBeDefined();
    expect(published?.run_id).toBe(created.id);
    expect(published?.name).toBe('finish-fast-best');
  });

  it('supports rectangular WxH, SOTA recipe fields, cloud compute, and mid-run checkpoint sessions via run_id', async () => {
    const api = new MockApi('normal', 0);
    const conns = await api.cloudConnections();
    expect(conns.length).toBeGreaterThan(0);
    const offers = await api.cloudOffers(conns[0]!.id);
    const offer = offers.offers.find((o) => o.availability !== 'none')!;

    const created = await api.createWorldRun({
      dataset_id: 'wds_arena',
      name: 'sota-rect-cloud',
      arch: 'folo-world-s',
      epochs: 20,
      width: 128,
      height: 72,
      memory_channels: 32,
      bptt_steps: 4,
      self_forcing_prob: 0.25,
      terminal_oversample: 4,
      cache_ram: true,
      flip_augment: true,
      vae_id: 'vae_arena_f8',
      compute: { connection_id: conns[0]!.id, offer_id: offer.id, max_hours: 6 },
    });

    expect(created.config.width).toBe(128);
    expect(created.config.height).toBe(72);
    expect(created.config.imgsz).toBe(128);
    expect(created.config.memory_channels).toBe(32);
    expect(created.config.bptt_steps).toBe(4);
    expect(created.config.self_forcing_prob).toBe(0.25);
    expect(created.config.terminal_oversample).toBe(4);
    expect(created.config.cache_ram).toBe(true);
    expect(created.config.flip_augment).toBe(true);
    expect(created.config.vae_id).toBe('vae_arena_f8');
    expect(created.cloud?.connection_id).toBe(conns[0]!.id);
    expect(created.cloud?.offer.id).toBe(offer.id);

    // Seeded running run exposes has_best & has_checkpoint and can open sessions via run_id + checkpoint
    const runs = await api.worldRuns();
    const live = runs.find((r) => r.id === 'wrun_arena_live')!;
    expect(live.has_best).toBe(true);
    expect(live.has_checkpoint).toBe(true);

    // Open rectangular completed run checkpoint (`wrun_drive_done` is 128x72) via run_id + checkpoint='last'
    const runSess = await api.createWorldSession({
      run_id: 'wrun_drive_done',
      checkpoint: 'last',
      init: { kind: 'env_seed', env: 'drive', seed: 3 },
    });
    expect(runSess.width).toBe(128);
    expect(runSess.height).toBe(72);
    expect(runSess.frame.width).toBe(128);
    expect(runSess.frame.height).toBe(72);
    expect(runSess.model_id).toContain('_last');

    const stepped = await api.stepWorldSession(runSess.id, { action: [0.1, 0.5] });
    expect(stepped.frame.width).toBe(128);
    expect(stepped.frame.height).toBe(72);

    // Validation matches server contract for model_id / run_id / checkpoint
    await expect(api.createWorldSession({ init: { kind: 'env_seed', env: 'arena' } })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    await expect(api.createWorldSession({ model_id: 'wm_arena_s', run_id: 'wrun_arena_live', init: { kind: 'env_seed', env: 'arena' } })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    await expect(api.createWorldSession({ model_id: 'wm_arena_s', checkpoint: 'best', init: { kind: 'env_seed', env: 'arena' } })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
  });
});

describe('BrowserWorldEngine', () => {
  function fakeWasm(): { mod: WorldWasmModule; calls: string[] } {
    const calls: string[] = [];
    let step = 0;
    const snapshots = new Map<number, number>();
    let nextSnap = 1;
    const info: WorldInfo = {
      arch: 'folo-world-n', width: 4, height: 4, contextFrames: 4, defaultSolver: 'euler', defaultDenoiseSteps: 2,
      actionSpace: { kind: 'discrete', names: ['noop', 'up', 'down'] }, predictReward: true, predictDone: false,
      params: 1_000_000, backend: 'cpu', precision: 'f32', device: 'cpu', adapter: null, fallback: null,
      precisionFallback: null, simd128: true, threads: 1, shadowEnv: 'arena',
    };
    const handle: FoloWorldHandle = {
      backend: () => 'cpu',
      info: () => info,
      resetEnv: (envId, seed) => { calls.push(`resetEnv:${envId}:${seed}`); step = 0; return new Uint8Array(4 * 4 * 4); },
      resetRgba: () => { calls.push('resetRgba'); step = 0; },
      step: async (action) => {
        step++;
        calls.push(`step:${JSON.stringify(action)}:${step}`);
        return { step, width: 4, height: 4, rgba: new Uint8Array(4 * 4 * 4), reward: 0.5, done: false, latencyMs: 8.2, realRgba: new Uint8Array(4 * 4 * 4), realReward: 0.5, realDone: false };
      },
      fork: () => { const id = nextSnap++; snapshots.set(id, step); calls.push(`fork:${id}@${step}`); return id; },
      restore: (id) => { step = snapshots.get(id) ?? 0; calls.push(`restore:${id}@${step}`); },
      dropSnapshot: (id) => { snapshots.delete(id); calls.push(`drop:${id}`); },
      setSampleConfig: (o) => { calls.push(`cfg:${o.solver}:${o.denoiseSteps}`); },
      free: () => { calls.push('free'); },
    };
    const mod: WorldWasmModule = {
      default: vi.fn(async () => {}),
      FoloWorld: { load: vi.fn(async () => handle) },
    };
    return { mod, calls };
  }

  it('detects FoloWorld export and runs fork/restore counterfactual rollouts without mutating live step', async () => {
    const { mod, calls } = fakeWasm();
    expect(await hasBrowserWorld(async () => mod)).toBe(true);
    expect(await hasBrowserWorld(async () => ({ default: async () => {} }))).toBe(false);

    const engine = new BrowserWorldEngine(async () => mod);
    await engine.load({ modelId: 'wm_1', download: async () => new ArrayBuffer(16), backend: 'cpu', solver: 'midpoint', denoiseSteps: 2 });
    expect(engine.phase).toBe('ready');
    expect(engine.info?.arch).toBe('folo-world-n');

    engine.resetEnv('arena', 7);
    const s1 = await engine.step(1);
    expect(s1.step).toBe(1);
    expect(s1.realRgba).toBeInstanceOf(Uint8Array);

    const out = await engine.rollout([[1, 1], [2, 2]]);
    expect(out.branches.length).toBe(2);
    expect(out.branches[0]!.frames.length).toBe(2);
    // Verifies fork, restore before each branch, final restore back to live step 1, and dropSnapshot
    expect(calls).toContain('fork:1@1');
    expect(calls.filter((c) => c === 'restore:1@1').length).toBe(3);
    expect(calls).toContain('drop:1');

    // Subsequent live step resumes from step 2 (not step 5)
    const s2 = await engine.step(2);
    expect(s2.step).toBe(2);

    engine.dispose();
    expect(calls).toContain('free');
  });
});
