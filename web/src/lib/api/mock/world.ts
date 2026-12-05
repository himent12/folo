// Deterministic in-browser mock for `/api/world/*`: datasets, episodes, runs + SSE, models, and interactive sessions.
import { ApiError, type WorldEventHandlers } from '../client';
import type { RunCloud, Split } from '../types';
import type {
  CreateWorldRun, CreateWorldSession, RegisterWorldDataset, SyntheticWorldDataset, WorldAction,
  WorldActionSpace, WorldArch, WorldDataset, WorldEnvInfo, WorldEpoch, WorldEpisodeDetail, WorldEpisodePage,
  WorldEpisodeSummary, WorldEvalReport, WorldEvalRequest, WorldExportResult, WorldExportSpec, WorldHorizonMetric,
  WorldModel, WorldOdeSolver, WorldResetRequest, WorldRolloutBranch, WorldRolloutRequest, WorldRolloutResponse,
  WorldRun, WorldRunMetrics, WorldRunSamples, WorldSample, WorldSession, WorldSessionInit, WorldStep,
  WorldStepFormat, WorldStepFrame, WorldStepRequest, WorldStepResponse, WorldTrainConfig,
} from '../worldTypes';
import { hash, rng } from './rng';
import { clamp, DAY, EventHub, HOUR, iso, MIN, pageSlice, r1, r2, r3, r4, shortId } from './util';
import { initSim, renderFilmstripDataUrl, renderSimFrameDataUrl, stepSim, WORLD_ENVS, type SimState } from './worldRender';

export { WORLD_ENVS };

const ARCH_SPECS: Record<WorldArch, { params: number; stepMs: number; psnrBase: number }> = {
  'folo-world-n': { params: 4_820_000, stepMs: 13.8, psnrBase: 27.6 },
  'folo-world-s': { params: 14_650_000, stepMs: 20.7, psnrBase: 29.4 },
  'folo-world-m': { params: 34_100_000, stepMs: 31.5, psnrBase: 30.8 },
};
const SOLVER_COST: Record<WorldOdeSolver, number> = { euler: 1.0, midpoint: 1.45, heun: 1.6 };

interface MockWorldDataset { record: WorldDataset; env: string; stepsPerEpisode: number; seed: number; }
interface MockWorldRun {
  id: string; name: string; config: WorldTrainConfig; datasetName: string; env: string;
  createdAt: number; startedAt: number | null; epochMs: number; stepsPerEpoch: number;
  modelId: string; device: string; cloud?: RunCloud | null;
  terminal?: { status: 'completed' | 'stopped' | 'failed'; atEpoch: number; at: number; error?: string };
  modelPublished?: boolean;
  liveSeedEpoch: number; lastEmittedStep: number; lastEmittedEpoch: number;
}
interface MockWorldSession {
  id: string; model: WorldModel; env: string; init: WorldSessionInit;
  denoiseSteps: number; solver: WorldOdeSolver; seed: number; created: string;
  state: SimState; step: number; frameIndex: number;
  currentFrameIndex: number; currentFrameDataUrl: string;
  frames: Map<number, string>;
}

const envById = (id: string) => WORLD_ENVS.find((e) => e.id === id);
const modelSize = (m: Pick<WorldModel, 'imgsz' | 'width' | 'height'>): [number, number] => [m.width ?? m.imgsz, m.height ?? m.imgsz];
const configSize = (c: Pick<WorldTrainConfig, 'imgsz' | 'width' | 'height'>): [number, number] => [c.width ?? c.imgsz, c.height ?? c.imgsz];

function makeRolloutMetrics(basePsnr: number, horizon: number): WorldHorizonMetric[] {
  return [1, 2, 4, 8, 16].filter((h) => h <= Math.max(4, horizon)).map((h) => {
    const decay = Math.log2(h) * 1.45;
    const psnr = r2(Math.max(15.5, basePsnr - decay));
    return { horizon: h, psnr, ssim: r3(clamp(0.95 - decay * 0.025, 0.55, 0.99)), mse: r4(Math.pow(10, -psnr / 10)), delta_l1: r4(0.032 + h * 0.004) };
  });
}

function makeEvalReport(arch: WorldArch, solver: WorldOdeSolver, denoiseSteps: number, predictReward: boolean, predictDone: boolean, seed: number, horizon = 16): WorldEvalReport {
  const spec = ARCH_SPECS[arch];
  const jitter = ((hash(`eval:${arch}:${solver}:${denoiseSteps}:${seed}`) % 17) - 8) * 0.08;
  const solverBonus = solver === 'euler' ? 0 : solver === 'midpoint' ? 0.55 : 0.72;
  const psnr = r2(spec.psnrBase + solverBonus + Math.min(1.1, Math.log2(Math.max(1, denoiseSteps)) * 0.45) + jitter);
  const stepMs = r2(spec.stepMs * SOLVER_COST[solver] * (denoiseSteps / 4));
  return {
    psnr_1step: psnr, ssim_1step: r3(clamp(0.84 + (psnr - 24) * 0.018, 0.7, 0.985)),
    copy_last_delta_psnr: r2(3.4 + (psnr - 26) * 0.35), acs_acc: r3(clamp(0.82 + (psnr - 25) * 0.024, 0.65, 0.99)),
    acs_div: r4(0.052 + (psnr - 26) * 0.003), rollout: makeRolloutMetrics(psnr, horizon),
    step_ms: stepMs, fps: r1(1000 / Math.max(1, stepMs)),
    reward_mae: predictReward ? r3(0.042 + Math.abs(jitter) * 0.02) : null,
    done_f1: predictDone ? r3(0.918 - Math.abs(jitter) * 0.03) : null,
  };
}

function runEpochAt(r: MockWorldRun, e: number): WorldEpoch {
  const frac = 1 - Math.exp(-e / Math.max(4, r.config.epochs * 0.28));
  const psnr = r2(19.2 + (ARCH_SPECS[r.config.arch].psnrBase - 19.2) * frac);
  const flow = r4(0.32 * Math.exp(-e / Math.max(5, r.config.epochs * 0.32)) + 0.024);
  const reward = r.config.predict_reward ? r4(0.08 * Math.exp(-e / 12) + 0.008) : 0;
  const done = r.config.predict_done ? r4(0.05 * Math.exp(-e / 10) + 0.004) : 0;
  return {
    epoch: e, train_loss: { flow, reward, done, total: r4(flow + reward + done) },
    val_psnr_1step: psnr, val_ssim_1step: r3(clamp(0.68 + 0.27 * frac, 0.5, 0.99)),
    copy_last_delta_psnr: r2(0.4 + 4.1 * frac), acs_acc: r3(clamp(0.56 + 0.38 * frac, 0.5, 0.99)),
    acs_div: r4(0.018 + 0.048 * frac), rollout: makeRolloutMetrics(psnr, r.config.rollout_horizon),
    duration_s: r1(14.2 + (e % 3) * 0.6),
  };
}

function runStepsUpTo(r: MockWorldRun, doneEpochs: number, currentStepInEpoch: number): WorldStep[] {
  const out: WorldStep[] = [];
  const totalSteps = doneEpochs * r.stepsPerEpoch + currentStepInEpoch;
  const stride = Math.max(1, Math.floor(totalSteps / 60));
  for (let s = 1; s <= totalSteps; s += stride) {
    const ep = Math.min(r.config.epochs, Math.floor((s - 1) / r.stepsPerEpoch) + 1);
    const prog = s / Math.max(1, r.config.epochs * r.stepsPerEpoch);
    const flow = r4(0.34 * Math.exp(-prog * 3.1) + 0.022 + Math.sin(s * 0.7) * 0.004);
    const reward = r.config.predict_reward ? r4(0.08 * Math.exp(-prog * 2.5) + 0.008) : 0;
    const done = r.config.predict_done ? r4(0.05 * Math.exp(-prog * 2.5) + 0.004) : 0;
    out.push({
      epoch: ep, step: s, lr: r4(r.config.lr0 * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * prog)))),
      loss: { flow, reward, done, total: r4(flow + reward + done) },
      samples_per_s: r1(185 + Math.sin(s * 0.3) * 12),
      eta_s: Math.max(0, Math.round((r.config.epochs * r.stepsPerEpoch - s) * 0.18)),
      steps_per_epoch: r.stepsPerEpoch, epochs: r.config.epochs,
    });
  }
  return out;
}

export class MockWorld {
  #t0: number;
  #nextId = 1;
  #datasets: MockWorldDataset[] = [];
  #runs: MockWorldRun[] = [];
  #models: WorldModel[] = [];
  #sessions = new Map<string, MockWorldSession>();
  #hub = new EventHub<WorldEventHandlers>();

  constructor(t0: number, empty = false) {
    this.#t0 = t0;
    if (!empty) this.#seed();
  }

  #seed() {
    this.#datasets = [
      this.#makeDataset('wds_arena', 'arena-64', 'arena', 120, 64, 64, 0.2, 42, this.#t0 - 3 * DAY),
      this.#makeDataset('wds_breakout', 'breakout-64', 'breakout', 80, 96, 64, 0.2, 7, this.#t0 - 2 * DAY),
      this.#makeDataset('wds_drive', 'drive-64', 'drive', 60, 80, 64, 0.2, 19, this.#t0 - 18 * HOUR),
    ];
    const arenaCfg: WorldTrainConfig = {
      name: 'arena-world-s', dataset_id: 'wds_arena', arch: 'folo-world-s', epochs: 50, batch: 16, imgsz: 64,
      width: 64, height: 64, memory_channels: 32, bptt_steps: 4, cache_ram: true,
      context_frames: 4, rollout_horizon: 16, denoise_steps: 4, solver: 'midpoint', lr0: 0.0003,
      optimizer: 'adamw', device: 'gpu:0', amp: false, seed: 42, predict_reward: true, predict_done: true,
    };
    const liveCfg: WorldTrainConfig = {
      name: 'arena-world-n-live', dataset_id: 'wds_arena', arch: 'folo-world-n', epochs: 40, batch: 16, imgsz: 64,
      width: 64, height: 64, memory_channels: 16, bptt_steps: 2,
      context_frames: 4, rollout_horizon: 16, denoise_steps: 4, solver: 'euler', lr0: 0.0003,
      optimizer: 'adamw', device: 'gpu:0', amp: false, seed: 11, predict_reward: true, predict_done: false,
    };
    const driveCfg: WorldTrainConfig = {
      name: 'drive-world-n', dataset_id: 'wds_drive', arch: 'folo-world-n', epochs: 40, batch: 16, imgsz: 128,
      width: 128, height: 72,
      context_frames: 4, rollout_horizon: 8, denoise_steps: 4, solver: 'heun', lr0: 0.0003,
      optimizer: 'adamw', device: 'gpu:0', amp: false, seed: 19, predict_reward: true, predict_done: false,
    };
    this.#runs = [
      {
        id: 'wrun_arena_live', name: liveCfg.name, config: liveCfg, datasetName: 'arena-64', env: 'arena',
        createdAt: this.#t0 - 14 * MIN, startedAt: this.#t0 - 13 * MIN, epochMs: 12_000, stepsPerEpoch: 24,
        modelId: 'wm_arena_live', device: 'NVIDIA GeForce RTX 4080 SUPER (vulkan)', liveSeedEpoch: 18,
        lastEmittedStep: 18 * 24, lastEmittedEpoch: 18,
      },
      {
        id: 'wrun_arena_done', name: arenaCfg.name, config: arenaCfg, datasetName: 'arena-64', env: 'arena',
        createdAt: this.#t0 - 6 * HOUR, startedAt: this.#t0 - 6 * HOUR, epochMs: 15_000, stepsPerEpoch: 24,
        modelId: 'wm_arena_s', device: 'NVIDIA GeForce RTX 4080 SUPER (vulkan)',
        terminal: { status: 'completed', atEpoch: 50, at: this.#t0 - 5 * HOUR },
        modelPublished: true, liveSeedEpoch: 50, lastEmittedStep: 50 * 24, lastEmittedEpoch: 50,
      },
      {
        id: 'wrun_drive_done', name: driveCfg.name, config: driveCfg, datasetName: 'drive-64', env: 'drive',
        createdAt: this.#t0 - 14 * HOUR, startedAt: this.#t0 - 14 * HOUR, epochMs: 14_000, stepsPerEpoch: 18,
        modelId: 'wm_drive_n', device: 'NVIDIA GeForce RTX 4080 SUPER (vulkan)',
        terminal: { status: 'completed', atEpoch: 40, at: this.#t0 - 13 * HOUR },
        modelPublished: true, liveSeedEpoch: 40, lastEmittedStep: 40 * 18, lastEmittedEpoch: 40,
      },
    ];
    this.#models = [
      {
        id: 'wm_arena_s', name: 'arena-world-s-best', arch: 'folo-world-s', imgsz: 64, width: 64, height: 64,
        memory_channels: 32, latent_space: false, context_frames: 4,
        denoise_steps: 4, solver: 'midpoint', action_space: WORLD_ENVS[0]!.action_space,
        predict_reward: true, predict_done: true, params: ARCH_SPECS['folo-world-s'].params,
        bytes: Math.round(ARCH_SPECS['folo-world-s'].params * 2.04), created: iso(this.#t0 - 5 * HOUR),
        run_id: 'wrun_arena_done', dataset_id: 'wds_arena', precision: 'f16',
        eval: makeEvalReport('folo-world-s', 'midpoint', 4, true, true, 42, 16),
      },
      {
        id: 'wm_breakout_n', name: 'breakout-world-n', arch: 'folo-world-n', imgsz: 64, width: 64, height: 64,
        memory_channels: 0, latent_space: false, context_frames: 4,
        denoise_steps: 4, solver: 'euler', action_space: WORLD_ENVS[1]!.action_space,
        predict_reward: true, predict_done: true, params: ARCH_SPECS['folo-world-n'].params,
        bytes: Math.round(ARCH_SPECS['folo-world-n'].params * 4.02), created: iso(this.#t0 - 1 * DAY),
        run_id: null, dataset_id: 'wds_breakout', precision: 'f32',
        eval: makeEvalReport('folo-world-n', 'euler', 4, true, true, 7, 16),
      },
      {
        id: 'wm_drive_n', name: 'drive-world-n-best', arch: 'folo-world-n', imgsz: 128, width: 128, height: 72,
        memory_channels: 0, latent_space: false, context_frames: 4,
        denoise_steps: 4, solver: 'heun', action_space: WORLD_ENVS[2]!.action_space,
        predict_reward: true, predict_done: false, params: ARCH_SPECS['folo-world-n'].params,
        bytes: Math.round(ARCH_SPECS['folo-world-n'].params * 4.02), created: iso(this.#t0 - 13 * HOUR),
        run_id: 'wrun_drive_done', dataset_id: 'wds_drive', precision: 'f32',
        eval: makeEvalReport('folo-world-n', 'heun', 4, true, false, 19, 16),
      },
    ];
  }

  #makeDataset(id: string, name: string, envId: string, episodes: number, steps: number, resolution: number, valFrac: number, seed: number, createdMs: number): MockWorldDataset {
    const env = envById(envId);
    if (!env) throw new ApiError(404, 'world_env_not_found', `Unknown world environment '${envId}'.`);
    const val = Math.max(1, Math.round(episodes * valFrac));
    const train = Math.max(1, episodes - val);
    const totalFrames = episodes * (steps + 1);
    const space = env.action_space;
    const actionCounts = space.kind === 'discrete'
      ? space.names.map((_, i) => Math.round((episodes * steps) / space.names.length) + (i === 0 ? 12 : -3))
      : [];
    const record: WorldDataset = {
      id, name, path: `mock://${name}`, format: 'packed', env: env.id, resolution, fps: env.fps,
      action_space: structuredClone(space), episodes, frames: totalFrames,
      splits: { train, val, test: 0 }, has_rewards: true, has_dones: true, created: iso(createdMs),
      stats: {
        episodes, frames: totalFrames, min_episode_len: steps + 1, max_episode_len: steps + 1,
        mean_episode_len: steps + 1, action_counts: actionCounts, bytes: totalFrames * resolution * resolution * 2,
      },
    };
    return { record, env: env.id, stepsPerEpisode: steps, seed };
  }

  #progress(r: MockWorldRun, now: number): { status: WorldRun['status']; epoch: number; step: number; stepInEpoch: number; eta_s: number | null } {
    if (r.terminal) return { status: r.terminal.status, epoch: r.terminal.atEpoch, step: r.terminal.atEpoch * r.stepsPerEpoch, stepInEpoch: 0, eta_s: null };
    const totalEp = Math.min(r.config.epochs, r.liveSeedEpoch + Math.max(0, now - this.#t0) / r.epochMs);
    const done = Math.floor(totalEp);
    if (done >= r.config.epochs) return { status: 'completed', epoch: r.config.epochs, step: r.config.epochs * r.stepsPerEpoch, stepInEpoch: 0, eta_s: null };
    const stepInEpoch = Math.floor((totalEp - done) * r.stepsPerEpoch);
    return { status: 'running', epoch: Math.max(1, done + 1), step: done * r.stepsPerEpoch + stepInEpoch, stepInEpoch, eta_s: Math.round(((r.config.epochs - totalEp) * r.epochMs) / 1000) };
  }

  #modelFromRun(r: MockWorldRun, now: number, modelId = r.modelId, suffix = 'best'): WorldModel {
    const ds = this.#datasets.find((d) => d.record.id === r.config.dataset_id);
    const env = envById(r.env);
    const actionSpace = ds?.record.action_space ?? env?.action_space ?? WORLD_ENVS[0]!.action_space;
    const spec = ARCH_SPECS[r.config.arch];
    const done = r.terminal?.atEpoch ?? r.config.epochs;
    const [width, height] = configSize(r.config);
    return {
      id: modelId,
      name: `${r.name}-${suffix}`,
      arch: r.config.arch,
      imgsz: Math.max(width, height),
      width,
      height,
      memory_channels: r.config.memory_channels ?? 0,
      latent_space: Boolean(r.config.vae_id),
      context_frames: r.config.context_frames,
      denoise_steps: r.config.denoise_steps,
      solver: r.config.solver,
      action_space: structuredClone(actionSpace),
      predict_reward: r.config.predict_reward,
      predict_done: r.config.predict_done,
      params: spec.params,
      bytes: Math.round(spec.params * 4.02),
      created: iso(r.terminal?.at ?? now),
      run_id: r.id,
      dataset_id: r.config.dataset_id,
      precision: 'f32',
      eval: makeEvalReport(
        r.config.arch, r.config.solver, r.config.denoise_steps,
        r.config.predict_reward, r.config.predict_done, r.config.seed + done, r.config.rollout_horizon,
      ),
    };
  }

  #publishRunModel(r: MockWorldRun, now: number): void {
    if (r.modelPublished) return;
    r.modelPublished = true;
    if (this.#models.some((m) => m.id === r.modelId)) return;
    this.#models.unshift(this.#modelFromRun(r, now));
  }

  #syncCompletion(r: MockWorldRun, now: number) {
    const p = this.#progress(r, now);
    if (p.status === 'completed') {
      if (!r.terminal) r.terminal = { status: 'completed', atEpoch: r.config.epochs, at: now };
      this.#publishRunModel(r, now);
    }
    return p;
  }

  #toRun(r: MockWorldRun, now: number): WorldRun {
    const p = this.#syncCompletion(r, now);
    const doneEpochs = p.status === 'completed' ? r.config.epochs : Math.max(0, p.epoch - (p.status === 'running' ? 1 : 0));
    const bestEpoch = doneEpochs > 0 ? runEpochAt(r, doneEpochs) : null;
    const hasBest = bestEpoch !== null;
    const hasCheckpoint = hasBest || p.status === 'completed' || (p.status === 'stopped' && p.epoch > 0);
    return {
      id: r.id, name: r.name, status: p.status, config: structuredClone(r.config), created: iso(r.createdAt),
      started: r.startedAt ? iso(r.startedAt) : null, finished: r.terminal ? iso(r.terminal.at) : p.status === 'completed' ? iso(now) : null,
      epoch: p.epoch, epochs: r.config.epochs, step: p.step, steps_per_epoch: r.stepsPerEpoch, eta_s: p.eta_s,
      best: bestEpoch ? { epoch: bestEpoch.epoch, val_psnr_1step: bestEpoch.val_psnr_1step, val_ssim_1step: bestEpoch.val_ssim_1step, acs_acc: bestEpoch.acs_acc } : null,
      device: r.device, model_id: p.status === 'completed' && this.#models.some((m) => m.id === r.modelId) ? r.modelId : null,
      error: r.terminal?.error ?? null, queue_position: null, dataset_name: r.datasetName,
      ...(r.cloud ? { cloud: structuredClone(r.cloud) } : {}),
      has_checkpoint: hasCheckpoint,
      has_best: hasBest,
    };
  }

  #findDataset(id: string) { const ds = this.#datasets.find((d) => d.record.id === id); if (!ds) throw new ApiError(404, 'world_dataset_not_found', `No world dataset '${id}'.`); return ds; }
  #findRun(id: string) { const r = this.#runs.find((x) => x.id === id); if (!r) throw new ApiError(404, 'world_run_not_found', `No world run '${id}'.`); return r; }
  #findModel(id: string) { const m = this.#models.find((x) => x.id === id); if (!m) throw new ApiError(404, 'world_model_not_found', `No world model '${id}'.`); return m; }
  #findSession(id: string) { const s = this.#sessions.get(id); if (!s) throw new ApiError(404, 'world_session_not_found', `No world session '${id}'.`); return s; }

  envs(): WorldEnvInfo[] { return structuredClone([...WORLD_ENVS]); }

  datasets(): WorldDataset[] {
    return this.#datasets.map(({ record }) => { const { stats: _s, ...rest } = record; return structuredClone(rest); });
  }
  dataset(id: string): WorldDataset { return structuredClone(this.#findDataset(id).record); }

  registerDataset(body: RegisterWorldDataset): WorldDataset {
    const path = body.path.trim();
    if (!path) throw new ApiError(400, 'invalid_body', 'Dataset path is required.');
    const existing = this.#datasets.find((d) => d.record.path === path);
    if (existing) return structuredClone(existing.record);
    throw new ApiError(400, 'world_dataset_not_found_on_disk', `No world dataset found at ${path}.`, 'In demo mode, generate a synthetic world dataset instead.');
  }

  createSyntheticDataset(body: SyntheticWorldDataset): WorldDataset {
    const name = body.name.trim();
    if (!name) throw new ApiError(400, 'invalid_body', 'Dataset name is required.');
    const id = shortId('wds', `${name}:${body.env}:${this.#nextId++}`);
    const ds = this.#makeDataset(id, name, body.env, body.episodes ?? 100, body.steps ?? 64, body.resolution ?? 64, body.val_fraction ?? 0.2, body.seed ?? 0, Date.now());
    this.#datasets.push(ds);
    return structuredClone(ds.record);
  }

  deleteDataset(id: string): void { this.#findDataset(id); this.#datasets = this.#datasets.filter((d) => d.record.id !== id); }

  #episodeInfo(ds: MockWorldDataset, idx: number) {
    const split: Split = idx < ds.record.splits.train ? 'train' : 'val';
    const epId = `ep_${String(idx).padStart(4, '0')}`;
    const r = rng(hash(`${ds.record.id}:${epId}:${ds.seed}`));
    let cur = initSim(ds.env, ds.seed + idx * 17);
    const frames: SimState[] = [cur], actions: WorldAction[] = [], rewards: number[] = [], dones: boolean[] = [];
    const space = ds.record.action_space;
    for (let t = 0; t < Math.min(ds.stepsPerEpisode, 32); t++) {
      const action: WorldAction = space.kind === 'discrete'
        ? Math.floor(r() * space.names.length)
        : space.kind === 'continuous'
          ? space.low.map((lo, k) => r2(lo + r() * (space.high[k]! - lo)))
          : 0;
      const res = stepSim(cur, action);
      actions.push(action); rewards.push(res.reward); dones.push(res.done); frames.push(res.next);
      cur = res.next;
    }
    return { id: epId, split, actions, rewards, dones, frames };
  }

  datasetEpisodes(id: string, q: { split?: Split; offset?: number; limit?: number } = {}): WorldEpisodePage {
    const ds = this.#findDataset(id);
    const all: WorldEpisodeSummary[] = [];
    for (let i = 0; i < Math.min(ds.record.episodes, 60); i++) {
      const split: Split = i < ds.record.splits.train ? 'train' : 'val';
      if (q.split && split !== q.split) continue;
      const ep = this.#episodeInfo(ds, i);
      all.push({
        id: ep.id, split, frames: ep.frames.length, total_reward: r2(ep.rewards.reduce((a, b) => a + b, 0)),
        terminated: ep.dones.some(Boolean),
        thumb_url: `/api/world/datasets/${encodeURIComponent(id)}/episodes/${encodeURIComponent(ep.id)}/frames/0`,
      });
    }
    return { total: all.length, episodes: pageSlice(all, q.offset, q.limit, 100) };
  }

  episode(datasetId: string, episodeId: string): WorldEpisodeDetail {
    const ds = this.#findDataset(datasetId);
    const m = /^ep_(\d+)$/.exec(episodeId);
    const idx = m ? Number(m[1]) : -1;
    if (idx < 0 || idx >= ds.record.episodes) throw new ApiError(404, 'world_episode_not_found', `No episode '${episodeId}'.`);
    const ep = this.#episodeInfo(ds, idx);
    return {
      id: ep.id, dataset_id: datasetId, split: ep.split, frames: ep.frames.length, resolution: ds.record.resolution,
      actions: ep.actions, rewards: ep.rewards, dones: ep.dones,
      frame_urls: ep.frames.map((_, i) => `/api/world/datasets/${encodeURIComponent(datasetId)}/episodes/${encodeURIComponent(ep.id)}/frames/${i}`),
    };
  }

  frameUrl(url: string): string {
    if (url.startsWith('data:') || url.startsWith('blob:')) return url;
    const sessMatch = /^\/api\/world\/sessions\/([^/]+)\/frames\/(\d+)$/.exec(url);
    if (sessMatch) {
      const sess = this.#sessions.get(decodeURIComponent(sessMatch[1]!));
      const idx = Number(sessMatch[2]);
      if (sess) {
        if (idx === sess.currentFrameIndex && sess.currentFrameDataUrl) return sess.currentFrameDataUrl;
        const hit = sess.frames.get(idx);
        if (hit) return hit;
      }
    }
    const epMatch = /^\/api\/world\/datasets\/([^/]+)\/episodes\/([^/]+)\/frames\/(\d+)$/.exec(url);
    if (epMatch) {
      const ds = this.#datasets.find((d) => d.record.id === decodeURIComponent(epMatch[1]!));
      const em = /^ep_(\d+)$/.exec(decodeURIComponent(epMatch[2]!));
      if (ds && em) {
        const ep = this.#episodeInfo(ds, Number(em[1]));
        return renderSimFrameDataUrl(ep.frames[clamp(Number(epMatch[3]), 0, ep.frames.length - 1)]!, ds.record.resolution);
      }
    }
    const sampMatch = /^\/api\/world\/runs\/([^/]+)\/samples\/([^/]+)\.png$/.exec(url);
    if (sampMatch) {
      const run = this.#runs.find((r) => r.id === decodeURIComponent(sampMatch[1]!));
      return renderFilmstripDataUrl(run?.env ?? 'arena', hash(sampMatch[2]!), Math.min(6, run?.config.rollout_horizon ?? 6));
    }
    return renderSimFrameDataUrl(initSim('arena', hash(url)), 64);
  }

  runs(now: number): WorldRun[] { return this.#runs.map((r) => this.#toRun(r, now)).sort((a, b) => b.created.localeCompare(a.created)); }
  run(id: string, now: number): WorldRun { return this.#toRun(this.#findRun(id), now); }

  createRun(body: CreateWorldRun, now: number, cloud?: RunCloud | null): WorldRun {
    const ds = this.#findDataset(body.dataset_id);
    const arch: WorldArch = body.arch ?? 'folo-world-n';
    const name = body.name?.trim() || `${ds.record.name}-${arch.replace('folo-world-', '')}`;
    const baseImgsz = body.imgsz ?? ds.record.resolution;
    const width = body.width ?? baseImgsz;
    const height = body.height ?? baseImgsz;
    for (const [k, v] of [['width', width], ['height', height]] as const) {
      if (!Number.isInteger(v) || v < 8 || v > 512 || v % 8 !== 0) {
        throw new ApiError(400, 'invalid_config', `${k}: must be a multiple of 8 in 8..=512.`);
      }
    }
    const memoryChannels = body.memory_channels ?? 0;
    if (!Number.isInteger(memoryChannels) || memoryChannels < 0 || memoryChannels > 512 || (memoryChannels > 0 && memoryChannels % 4 !== 0)) {
      throw new ApiError(400, 'invalid_config', 'memory_channels: must be 0 or a multiple of 4 in 4..=512.');
    }
    const bpttSteps = body.bptt_steps ?? 1;
    if (!Number.isInteger(bpttSteps) || bpttSteps < 1 || bpttSteps > 64) {
      throw new ApiError(400, 'invalid_config', 'bptt_steps: must be in 1..=64.');
    }
    if (body.self_forcing_prob !== undefined && body.self_forcing_prob !== null) {
      if (!Number.isFinite(body.self_forcing_prob) || body.self_forcing_prob < 0 || body.self_forcing_prob > 1) {
        throw new ApiError(400, 'invalid_config', 'self_forcing_prob: must be finite and in [0, 1].');
      }
    }
    if (body.terminal_oversample !== undefined && body.terminal_oversample !== null) {
      if (!Number.isInteger(body.terminal_oversample) || body.terminal_oversample < 1 || body.terminal_oversample > 64) {
        throw new ApiError(400, 'invalid_config', 'terminal_oversample: must be in 1..=64.');
      }
    }
    const vaeId = body.vae_id?.trim() || null;
    const config: WorldTrainConfig = {
      name, dataset_id: ds.record.id, arch, epochs: body.epochs ?? 50, batch: body.batch ?? 16,
      imgsz: Math.max(width, height),
      width,
      height,
      ...(memoryChannels > 0 ? { memory_channels: memoryChannels } : {}),
      ...(bpttSteps > 1 ? { bptt_steps: bpttSteps } : {}),
      ...(body.self_forcing_prob !== undefined && body.self_forcing_prob !== null ? { self_forcing_prob: body.self_forcing_prob } : {}),
      ...(body.terminal_oversample !== undefined && body.terminal_oversample !== null ? { terminal_oversample: body.terminal_oversample } : {}),
      ...(body.cache_ram ? { cache_ram: true } : {}),
      ...(body.flip_augment ? { flip_augment: true } : {}),
      ...(vaeId ? { vae_id: vaeId } : {}),
      ...(body.compute ? { compute: structuredClone(body.compute) } : {}),
      context_frames: body.context_frames ?? 4,
      rollout_horizon: body.rollout_horizon ?? 8, denoise_steps: body.denoise_steps ?? 4,
      solver: body.solver ?? 'euler', lr0: body.lr0 ?? 0.0003, optimizer: body.optimizer ?? 'adamw',
      device: body.compute ? 'auto' : (body.device ?? 'auto'), amp: body.amp ?? false, seed: body.seed ?? 0,
      predict_reward: body.predict_reward ?? true, predict_done: body.predict_done ?? false,
    };
    const id = shortId('wrun', `${name}:${now}:${this.#nextId++}`);
    const run: MockWorldRun = {
      id, name, config, datasetName: ds.record.name, env: ds.env, createdAt: now, startedAt: now,
      epochMs: 8_000, stepsPerEpoch: 16, modelId: `wm_${id.slice(5)}`,
      device: cloud ? `${cloud.offer.gpu} (${cloud.provider})` : config.device === 'cpu' ? 'cpu (AMD Ryzen 9 7950X)' : 'NVIDIA GeForce RTX 4080 SUPER (vulkan)',
      ...(cloud ? { cloud: structuredClone(cloud) } : {}),
      liveSeedEpoch: 1, lastEmittedStep: 16, lastEmittedEpoch: 1,
    };
    this.#runs.unshift(run);
    return this.#toRun(run, now);
  }

  stopRun(id: string, now: number): WorldRun {
    const r = this.#findRun(id), p = this.#progress(r, now);
    if (p.status !== 'running' && p.status !== 'queued') throw new ApiError(409, 'world_run_not_active', `World run '${r.name}' is already ${p.status}.`);
    r.terminal = { status: 'stopped', atEpoch: p.epoch, at: now };
    this.#hub.emit(id, (h) => h.status?.({ status: 'stopped', error: null }));
    return this.#toRun(r, now);
  }

  deleteRun(id: string, now: number): void {
    const r = this.#findRun(id), p = this.#progress(r, now);
    if (p.status === 'running' || p.status === 'queued' || p.status === 'stopping') throw new ApiError(409, 'world_run_active', `World run '${r.name}' is ${p.status}.`, 'Stop it first.');
    this.#runs = this.#runs.filter((x) => x.id !== id);
  }

  runMetrics(id: string, now: number): WorldRunMetrics {
    const r = this.#findRun(id), p = this.#progress(r, now);
    const done = p.status === 'completed' ? r.config.epochs : Math.max(1, p.epoch - (p.status === 'running' ? 1 : 0));
    const epochs: WorldEpoch[] = [];
    for (let e = 1; e <= done; e++) epochs.push(runEpochAt(r, e));
    return { steps: runStepsUpTo(r, done, p.stepInEpoch), epochs };
  }

  runSamples(id: string, now: number): WorldRunSamples {
    const r = this.#findRun(id), p = this.#progress(r, now);
    const ep = Math.max(1, p.status === 'completed' ? r.config.epochs : p.epoch);
    const basePsnr = runEpochAt(r, ep).val_psnr_1step ?? 25;
    const horizon = Math.min(6, r.config.rollout_horizon);
    const samples: WorldSample[] = [0, 1].map((i) => ({
      epoch: ep, sample_id: `samp_e${ep}_${i}`, episode_id: `ep_${String(i).padStart(4, '0')}`,
      start_frame: 4 + i * 6, horizon,
      psnr_per_step: Array.from({ length: horizon }, (_, k) => r2(Math.max(16, basePsnr - k * 0.85 - i * 0.4))),
      filmstrip_url: `/api/world/runs/${encodeURIComponent(id)}/samples/samp_e${ep}_${i}.png`,
    }));
    return { epoch: ep, samples };
  }

  subscribeRun(id: string, h: WorldEventHandlers): () => void { return this.#hub.subscribe(id, h); }

  tickRun(id: string, now: number): void {
    const r = this.#runs.find((x) => x.id === id);
    if (!r) return;
    const p = this.#progress(r, now);
    if (p.status === 'running' && p.step > r.lastEmittedStep) {
      r.lastEmittedStep = p.step;
      const steps = runStepsUpTo(r, Math.max(0, p.epoch - 1), p.stepInEpoch);
      const last = steps[steps.length - 1];
      if (last) this.#hub.emit(id, (h) => h.step?.(last));
    }
    const done = p.status === 'completed' ? r.config.epochs : Math.max(0, p.epoch - 1);
    while (r.lastEmittedEpoch < done) {
      r.lastEmittedEpoch++;
      const e = runEpochAt(r, r.lastEmittedEpoch);
      this.#hub.emit(id, (h) => h.epoch?.(e));
      const samp = this.runSamples(id, now).samples[0];
      if (samp) this.#hub.emit(id, (h) => h.sample?.(samp));
    }
    if (p.status === 'completed' && !r.terminal) {
      r.terminal = { status: 'completed', atEpoch: r.config.epochs, at: now };
      this.#publishRunModel(r, now);
      this.#hub.emit(id, (h) => h.status?.({ status: 'completed', error: null }));
    }
  }

  models(now = Date.now()): WorldModel[] {
    for (const r of this.#runs) this.#syncCompletion(r, now);
    return structuredClone(this.#models).sort((a, b) => b.created.localeCompare(a.created));
  }
  model(id: string, now = Date.now()): WorldModel {
    for (const r of this.#runs) this.#syncCompletion(r, now);
    return structuredClone(this.#findModel(id));
  }

  evalModel(id: string, body: WorldEvalRequest = {}): WorldEvalReport {
    const m = this.#findModel(id);
    const report = makeEvalReport(m.arch, body.solver ?? m.solver, body.denoise_steps ?? m.denoise_steps, m.predict_reward, m.predict_done, body.seed ?? 0, body.rollout_horizon ?? 16);
    m.eval = report;
    return structuredClone(report);
  }

  exportModel(id: string, body: WorldExportSpec): WorldExportResult {
    const m = this.#findModel(id);
    const format = body.format ?? 'folo-f16';
    if (format === 'onnx') throw new ApiError(501, 'not_implemented', 'ONNX export for world models is not implemented yet.', 'Use folo-f16 or folo-f32.');
    return { path: `D:/folo/exports/${m.name}-${format}.folo`, bytes: Math.round(m.params * (format === 'folo-f16' ? 2.04 : 4.02)), format };
  }

  deleteModel(id: string, now: number): void {
    const m = this.#findModel(id);
    const r = m.run_id ? this.#runs.find((x) => x.id === m.run_id) : undefined;
    if (r) {
      const st = this.#progress(r, now).status;
      if (st === 'running' || st === 'queued' || st === 'stopping') throw new ApiError(409, 'world_run_active', `Owning world run '${r.name}' is still ${st}.`, 'Stop the run before deleting its model.');
    }
    this.#models = this.#models.filter((x) => x.id !== id);
  }

  #envForModel(m: WorldModel, init: WorldSessionInit): { env: string; state: SimState } {
    if (init.kind === 'env_seed') {
      if (!envById(init.env)) throw new ApiError(404, 'world_env_not_found', `Unknown world environment '${init.env}'.`);
      return { env: init.env, state: initSim(init.env, init.seed ?? 0) };
    }
    if (init.kind === 'dataset_frame') {
      const ds = this.#findDataset(init.dataset_id);
      const em = /^ep_(\d+)$/.exec(init.episode_id);
      const ep = this.#episodeInfo(ds, em ? Number(em[1]) : 0);
      return { env: ds.env, state: ep.frames[clamp(init.frame ?? 0, 0, ep.frames.length - 1)]! };
    }
    const space = m.action_space;
    const fallbackEnv = space.kind === 'continuous' ? 'drive' : space.kind === 'discrete' && space.names.length === 3 ? 'breakout' : 'arena';
    return { env: fallbackEnv, state: initSim(fallbackEnv, 0) };
  }

  #buildFrame(sess: MockWorldSession, state: SimState, format: WorldStepFormat, live: boolean): WorldStepFrame {
    const idx = sess.frameIndex++;
    const [width, height] = modelSize(sess.model);
    const dataUrl = renderSimFrameDataUrl(state, width, height);
    if (live) {
      sess.currentFrameIndex = idx;
      sess.currentFrameDataUrl = dataUrl;
    }
    sess.frames.set(idx, dataUrl);
    if (sess.frames.size > 96) {
      for (const oldest of sess.frames.keys()) {
        if (oldest !== sess.currentFrameIndex) {
          sess.frames.delete(oldest);
          break;
        }
      }
    }
    const base: WorldStepFrame = { index: idx, width, height };
    if (format === 'none') return base;
    if (format === 'base64') { const c = dataUrl.indexOf(','); return { ...base, png_base64: c >= 0 ? dataUrl.slice(c + 1) : dataUrl }; }
    return { ...base, url: `/api/world/sessions/${encodeURIComponent(sess.id)}/frames/${idx}` };
  }

  #validateAction(space: WorldActionSpace, action: WorldAction): void {
    if (space.kind === 'discrete') {
      if (typeof action !== 'number' || !Number.isInteger(action) || action < 0 || action >= space.names.length) {
        throw new ApiError(400, 'invalid_action', `Discrete action must be an integer in 0..${space.names.length - 1}.`);
      }
    } else if (space.kind === 'continuous') {
      if (!Array.isArray(action) || action.length !== space.dim || action.some((v) => !Number.isFinite(v))) {
        throw new ApiError(400, 'invalid_action', `Continuous action must be ${space.dim} finite floats.`);
      }
    }
  }

  #sessionToApi(s: MockWorldSession, frame: WorldStepFrame): WorldSession {
    const [width, height] = modelSize(s.model);
    return {
      id: s.id,
      model_id: s.model.id,
      arch: s.model.arch,
      resolution: Math.max(width, height),
      width,
      height,
      memory_channels: s.model.memory_channels ?? 0,
      latent_space: Boolean(s.model.latent_space),
      action_space: structuredClone(s.model.action_space),
      denoise_steps: s.denoiseSteps,
      solver: s.solver,
      step: s.step,
      created: s.created,
      frame,
    };
  }

  createSession(body: CreateWorldSession, now: number): WorldSession {
    const modelId = body.model_id?.trim() ?? '';
    const runId = body.run_id?.trim() ?? '';
    if (!modelId && !runId) {
      throw new ApiError(400, 'invalid_body', 'Specify either `model_id` or `run_id`.');
    }
    if (modelId && runId) {
      throw new ApiError(400, 'invalid_body', 'Specify either `model_id` or `run_id`, not both.');
    }
    if (!runId && body.checkpoint !== undefined && body.checkpoint !== null) {
      throw new ApiError(400, 'invalid_body', '`checkpoint` is only valid when `run_id` is specified.');
    }
    if (body.checkpoint !== undefined && body.checkpoint !== null && body.checkpoint !== 'best' && body.checkpoint !== 'last') {
      throw new ApiError(400, 'invalid_config', `checkpoint must be 'best' or 'last', got '${String(body.checkpoint)}'.`);
    }
    let m: WorldModel;
    if (runId) {
      const r = this.#findRun(runId);
      const wr = this.#toRun(r, now);
      const ckpt = body.checkpoint ?? (wr.has_best ? 'best' : 'last');
      if ((ckpt === 'best' && !wr.has_best) || !wr.has_checkpoint) {
        throw new ApiError(404, 'world_model_not_found', `World run '${runId}' has no ${ckpt} checkpoint saved yet.`);
      }
      const runModelId = ckpt === 'last' ? `${r.modelId}_last` : r.modelId;
      m = this.#modelFromRun(r, now, runModelId, ckpt);
    } else {
      m = this.#findModel(modelId);
    }
    const { env, state } = this.#envForModel(m, body.init);
    const id = shortId('ws', `${m.id}:${env}:${now}:${this.#nextId++}`);
    const sess: MockWorldSession = {
      id, model: m, env, init: structuredClone(body.init), denoiseSteps: body.denoise_steps ?? m.denoise_steps,
      solver: body.solver ?? m.solver, seed: body.seed ?? 0, created: iso(now), state, step: 0, frameIndex: 0,
      currentFrameIndex: 0, currentFrameDataUrl: '', frames: new Map(),
    };
    this.#sessions.set(id, sess);
    return this.#sessionToApi(sess, this.#buildFrame(sess, state, body.format ?? 'url', true));
  }

  session(id: string): WorldSession {
    const s = this.#findSession(id);
    const [width, height] = modelSize(s.model);
    return this.#sessionToApi(s, {
      index: s.currentFrameIndex,
      width,
      height,
      url: `/api/world/sessions/${encodeURIComponent(s.id)}/frames/${s.currentFrameIndex}`,
    });
  }

  stepSession(id: string, body: WorldStepRequest): WorldStepResponse {
    const s = this.#findSession(id);
    this.#validateAction(s.model.action_space, body.action);
    const steps = Math.max(1, Math.min(32, body.steps ?? 1));
    s.solver = body.solver ?? s.solver;
    s.denoiseSteps = body.denoise_steps ?? s.denoiseSteps;
    let reward = 0, done = false;
    for (let i = 0; i < steps; i++) {
      const res = stepSim(s.state, body.action);
      s.state = res.next; s.step++; reward = res.reward; done = res.done;
    }
    const baseMs = ARCH_SPECS[s.model.arch].stepMs * SOLVER_COST[s.solver] * (s.denoiseSteps / 4);
    const jitter = 0.92 + ((hash(`${id}:${s.step}`) % 17) / 100);
    return {
      session_id: s.id, step: s.step, frame: this.#buildFrame(s, s.state, body.format ?? 'url', true),
      reward: s.model.predict_reward ? reward : null, done: s.model.predict_done ? done : null,
      latency_ms: r2(baseMs * steps * jitter),
    };
  }

  resetSession(id: string, body: WorldResetRequest = {}): WorldSession {
    const s = this.#findSession(id);
    const nextInit = body.init ?? (body.seed !== undefined && body.seed !== null && s.init.kind === 'env_seed' ? { ...s.init, seed: body.seed } : s.init);
    const { env, state } = this.#envForModel(s.model, nextInit);
    s.env = env; s.init = structuredClone(nextInit); s.state = state; s.step = 0;
    if (body.seed !== undefined && body.seed !== null) s.seed = body.seed;
    return this.#sessionToApi(s, this.#buildFrame(s, state, body.format ?? 'url', true));
  }

  rolloutSession(id: string, body: WorldRolloutRequest): WorldRolloutResponse {
    const s = this.#findSession(id);
    const solver = body.solver ?? s.solver, denoiseSteps = body.denoise_steps ?? s.denoiseSteps, format = body.format ?? 'url';
    let totalActions = 0;
    const branches: WorldRolloutBranch[] = body.branches.map((actions, idx) => {
      let branchState: SimState = { ...s.state };
      const frames: WorldStepFrame[] = [], rewards: number[] = [], dones: boolean[] = [];
      for (const act of actions) {
        this.#validateAction(s.model.action_space, act);
        const res = stepSim(branchState, act);
        branchState = res.next;
        frames.push(this.#buildFrame(s, branchState, format, false));
        rewards.push(res.reward); dones.push(res.done); totalActions++;
      }
      return { index: idx, frames, ...(s.model.predict_reward ? { rewards } : {}), ...(s.model.predict_done ? { dones } : {}) };
    });
    const perStep = ARCH_SPECS[s.model.arch].stepMs * SOLVER_COST[solver] * (denoiseSteps / 4);
    return { session_id: s.id, start_step: s.step, branches, latency_ms: r2(Math.max(1, totalActions) * perStep) };
  }

  deleteSession(id: string): void { this.#findSession(id); this.#sessions.delete(id); }
}
