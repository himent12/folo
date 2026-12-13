// Unit tests for `/api/world/*` MockApi endpoints and non-mutating counterfactual rollouts.
import { describe, expect, it } from 'vitest';
import { ApiError } from '../client';
import { MockApi } from './index';
import { FEATURE_WORLD_MODELS } from '../types';

describe('MockApi world models', () => {
  it('gates world_models feature, manages datasets/episodes, runs/SSE, eval/export, and rectangular cloud runs', async () => {
    const api = new MockApi('normal', 0);
    expect((await api.system()).features).toContain(FEATURE_WORLD_MODELS);
    const off = new MockApi('no-world', 0);
    expect((await off.system()).features).not.toContain(FEATURE_WORLD_MODELS);
    await expect(off.worldModels()).rejects.toMatchObject({ status: 501, code: 'not_implemented' });

    expect((await api.worldEnvs()).map((e) => e.id)).toEqual(['arena', 'breakout', 'drive']);
    const ds = await api.createSyntheticWorldDataset({ name: 'test-arena', env: 'arena', episodes: 12, steps: 20, resolution: 64, seed: 7 });
    const page = await api.worldDatasetEpisodes(ds.id, { limit: 10 });
    const detail = await api.worldEpisode(ds.id, page.episodes[0]!.id);
    expect([ds.episodes, page.total, page.episodes.length, detail.frame_urls.length, (await api.worldFrameUrl(detail.frame_urls[0]!)).startsWith('data:image/')]).toEqual([12, 12, 10, detail.frames, true]);
    await api.deleteWorldDataset(ds.id);
    expect((await api.worldDatasets()).some((d) => d.id === ds.id)).toBe(false);

    const run = await api.createWorldRun({ dataset_id: 'wds_arena', name: 'arena-test-n', arch: 'folo-world-n', epochs: 12, solver: 'midpoint', denoise_steps: 2 });
    const [metrics, samples] = [await api.worldRunMetrics(run.id), await api.worldRunSamples(run.id)];
    expect([run.status, metrics.steps.length > 0, (await api.worldFrameUrl(samples.samples[0]!.filmstrip_url)).startsWith('data:image/')]).toEqual(['running', true, true]);
    await expect(api.deleteWorldRun(run.id)).rejects.toMatchObject({ status: 409, code: 'world_run_active' });
    const statuses: string[] = [];
    const unsub = api.worldRunEvents(run.id, { status: (s) => statuses.push(s.status) });
    expect((await api.stopWorldRun(run.id)).status).toBe('stopped'); unsub();
    expect(statuses).toContain('stopped');
    await api.deleteWorldRun(run.id);

    // 1-epoch run completes and publishes model; rectangular cloud run preserves SOTA fields.
    const fast = await api.createWorldRun({ dataset_id: 'wds_arena', name: 'finish-fast', arch: 'folo-world-n', epochs: 1 });
    expect((await api.worldModels()).find((m) => m.id === fast.model_id)?.name).toBe('finish-fast-best');

    const [conn] = await api.cloudConnections(), offer = (await api.cloudOffers(conn!.id)).offers.find((o) => o.availability !== 'none')!;
    const sota = await api.createWorldRun({
      dataset_id: 'wds_arena', name: 'sota-rect', arch: 'folo-world-s', epochs: 20, width: 128, height: 72,
      memory_channels: 32, bptt_steps: 4, self_forcing_prob: 0.25, terminal_oversample: 4, cache_ram: true, flip_augment: true, vae_id: 'vae_arena_f8',
      compute: { connection_id: conn!.id, offer_id: offer.id, max_hours: 6 },
    });
    expect(sota.config).toMatchObject({ width: 128, height: 72, memory_channels: 32, bptt_steps: 4, vae_id: 'vae_arena_f8' });
    expect(sota.cloud?.offer.id).toBe(offer.id);
    const blankDev = await api.createWorldRun({
      dataset_id: 'wds_arena', name: 'blank-dev', arch: 'folo-world-n', epochs: 1, device: '',
      compute: { connection_id: conn!.id, offer_id: offer.id, max_hours: 2 },
    });
    expect(blankDev.cloud?.offer.id).toBe(offer.id);

    const models = await api.worldModels();
    const report = await api.evalWorldModel(models[0]!.id, { solver: 'heun', denoise_steps: 4, rollout_horizon: 16 });
    expect([(report.psnr_1step ?? 0) > 20, report.rollout.map((h) => h.horizon)]).toEqual([true, [1, 2, 4, 8, 16]]);
    expect((await api.exportWorldModel(models[0]!.id, { format: 'folo-f16' })).format).toBe('folo-f16');
    await expect(api.exportWorldModel(models[0]!.id, { format: 'onnx' })).rejects.toMatchObject({ status: 501, code: 'not_implemented' });
  });

  it('steps, resets, validates, and branches interactive sessions without mutating live session state', async () => {
    const api = new MockApi('normal', 0);
    const sess = await api.createWorldSession({ model_id: 'wm_arena_s', init: { kind: 'env_seed', env: 'arena', seed: 42 }, solver: 'midpoint', denoise_steps: 2 });
    await api.stepWorldSession(sess.id, { action: 4, steps: 1 });
    const s2 = await api.stepWorldSession(sess.id, { action: 2, steps: 1 });
    const urlBefore = await api.worldFrameUrl(s2.frame.url!);

    const rollout = await api.rolloutWorldSession(sess.id, { branches: [[1, 1, 1], [3, 3, 3], [4, 4, 4]] });
    const after = await api.worldSession(sess.id);
    expect([rollout.start_step, rollout.branches.length, after.step, after.frame.index, await api.worldFrameUrl(after.frame.url!)]).toEqual([2, 3, 2, s2.frame.index, urlBefore]);
    expect((await api.resetWorldSession(sess.id, { seed: 99 })).step).toBe(0);
    await api.deleteWorldSession(sess.id);
    await expect(api.worldSession(sess.id)).rejects.toBeInstanceOf(ApiError);

    const runSess = await api.createWorldSession({ run_id: 'wrun_drive_done', checkpoint: 'last', init: { kind: 'env_seed', env: 'drive', seed: 3 } });
    expect([runSess.width, runSess.height, runSess.model_id.includes('-last')]).toEqual([128, 72, true]);
    expect((await api.stepWorldSession(runSess.id, { action: [0.1, 0.5] })).frame).toMatchObject({ width: 128, height: 72 });
    for (const body of [{ init: { kind: 'env_seed' as const, env: 'arena' } }, { model_id: 'wm_arena_s', run_id: 'wrun_arena_live', init: { kind: 'env_seed' as const, env: 'arena' } }, { model_id: 'wm_arena_s', checkpoint: 'best' as const, init: { kind: 'env_seed' as const, env: 'arena' } }])
      await expect(api.createWorldSession(body)).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
  });
});
