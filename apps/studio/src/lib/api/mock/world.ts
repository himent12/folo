// Deterministic in-browser mock for `/api/world/*`: datasets, episodes, runs + SSE, models, sessions, and procedural frame rendering.
import { ApiError, type WorldEventHandlers } from '../client';
import type { CreateWorldRun, CreateWorldSession, RegisterWorldDataset, RunCloud, Split, SyntheticWorldDataset, WorldAction, WorldActionSpace, WorldArch, WorldDataset, WorldEnvInfo, WorldEpoch, WorldEpisodeDetail, WorldEpisodePage, WorldEpisodeSummary, WorldEvalReport, WorldEvalRequest, WorldExportResult, WorldExportSpec, WorldHorizonMetric, WorldModel, WorldOdeSolver, WorldResetRequest, WorldRolloutBranch, WorldRolloutRequest, WorldRolloutResponse, WorldRun, WorldRunMetrics, WorldRunSamples, WorldSession, WorldSessionInit, WorldStep, WorldStepFormat, WorldStepFrame, WorldStepRequest, WorldStepResponse, WorldTrainConfig } from '../types';
import { isActiveRunStatus } from '../progress';
import { hash, rng } from './rng';
import { badBody, badConfig, byCreatedDesc, checkInt, clamp, conflict, DAY, EventHub, HOUR, iso, MIN, mustFind, notImpl, pageSlice, r1, r2, r3, r4, shortId } from './util';

export const WORLD_ENVS: readonly WorldEnvInfo[] = [
  { id: 'arena', name: 'Arena', description: 'Top-down 2D navigation arena with controllable agent, target orbs, and boundary walls.', default_resolution: 64, fps: 20, action_space: { kind: 'discrete', names: ['noop', 'up', 'down', 'left', 'right'] }, default_steps: 64 },
  { id: 'breakout', name: 'Breakout', description: 'Classic paddle-and-ball brick breaker testing object persistence and bounce physics.', default_resolution: 64, fps: 20, action_space: { kind: 'discrete', names: ['noop', 'left', 'right'] }, default_steps: 96 },
  { id: 'drive', name: 'Drive', description: 'Continuous-control road track with steering, throttle, lane markers, and scrolling pylons.', default_resolution: 64, fps: 20, action_space: { kind: 'continuous', dim: 2, names: ['steer', 'throttle'], low: [-1, -1], high: [1, 1] }, default_steps: 80 },
];

type SimState =
  | { env: 'arena'; x: number; y: number; tx: number; ty: number; score: number; step: number; seed: number }
  | { env: 'breakout'; px: number; bx: number; by: number; vx: number; vy: number; bricks: number; score: number; step: number; seed: number }
  | { env: 'drive'; lane: number; heading: number; speed: number; dist: number; curve: number; step: number; seed: number };

function initSim(env: string, seed = 0): SimState {
  const r = rng(hash(`${env}:init:${seed}`));
  if (env === 'breakout') return { env: 'breakout', px: 0.5, bx: 0.35 + r() * 0.3, by: 0.55, vx: r() < 0.5 ? -0.045 : 0.045, vy: -0.055, bricks: 0xfff, score: 0, step: 0, seed };
  if (env === 'drive') return { env: 'drive', lane: (r() - 0.5) * 0.3, heading: 0, speed: 0.45, dist: 0, curve: (r() - 0.5) * 0.25, step: 0, seed };
  return { env: 'arena', x: 0.28 + r() * 0.44, y: 0.28 + r() * 0.44, tx: 0.2 + r() * 0.6, ty: 0.2 + r() * 0.6, score: 0, step: 0, seed };
}
function stepSim(prev: SimState, action: WorldAction): { next: SimState; reward: number; done: boolean } {
  if (prev.env === 'arena') {
    const a = typeof action === 'number' ? Math.round(action) : 0, x = clamp(prev.x + (a === 3 ? -0.08 : a === 4 ? 0.08 : 0), 0.1, 0.9), y = clamp(prev.y + (a === 1 ? -0.08 : a === 2 ? 0.08 : 0), 0.1, 0.9);
    const dist = Math.hypot(x - prev.tx, y - prev.ty), hit = dist < 0.14, r = rng(hash(`arena:${prev.seed}:${prev.step + 1}`));
    const [tx, ty] = hit ? [0.16 + r() * 0.68, 0.16 + r() * 0.68] : [prev.tx, prev.ty];
    return { next: { ...prev, x, y, tx, ty, score: prev.score + (hit ? 1 : 0), step: prev.step + 1 }, reward: hit ? 1.0 : r3(-0.01 - dist * 0.02), done: false };
  }
  if (prev.env === 'breakout') {
    const a = typeof action === 'number' ? Math.round(action) : 0, px = clamp(prev.px + (a === 1 ? -0.09 : a === 2 ? 0.09 : 0), 0.14, 0.86);
    let [bx, by, vx, vy, bricks, reward] = [prev.bx + prev.vx, prev.by + prev.vy, prev.vx, prev.vy, prev.bricks, 0];
    if (bx < 0.07 || bx > 0.93) { vx = -vx; bx = clamp(bx, 0.07, 0.93); }
    if (by < 0.08) { vy = Math.abs(vy); by = 0.08; }
    if (by < 0.34 && vy < 0) { const bit = 1 << ((by < 0.2 ? 0 : 1) * 6 + clamp(Math.floor(bx * 6), 0, 5)); if (bricks & bit) { bricks &= ~bit; vy = Math.abs(vy); reward = 1.0; } }
    if (by >= 0.84 && by <= 0.92 && vy > 0 && Math.abs(bx - px) <= 0.16) { vy = -Math.abs(vy); vx = clamp(vx + (bx - px) * 0.18, -0.075, 0.075); by = 0.83; reward = Math.max(reward, 0.1); }
    const missed = by > 0.96; if (missed) { bx = 0.5; by = 0.55; vy = -0.055; reward = -1.0; }
    return { next: { ...prev, px, bx, by, vx, vy, bricks: bricks || 0xfff, score: prev.score + (reward >= 1 ? 1 : 0), step: prev.step + 1 }, reward: r2(reward), done: missed };
  }
  const [steer, throttle] = Array.isArray(action) ? [clamp(action[0] ?? 0, -1, 1), clamp(action[1] ?? 0, -1, 1)] : [0, 0];
  const speed = clamp(prev.speed + throttle * 0.12, 0.1, 1.0), dist = prev.dist + speed * 0.45, curve = Math.sin(dist * 0.5 + prev.seed * 0.7) * 0.3;
  const heading = clamp(prev.heading * 0.7 + steer * 0.35, -0.8, 0.8), lane = clamp(prev.lane + heading * speed * 0.22 - curve * 0.06, -0.95, 0.95);
  return { next: { ...prev, lane, heading, speed, dist, curve, step: prev.step + 1 }, reward: r3(Math.abs(lane) > 0.72 ? -0.35 : speed * (1 - Math.abs(lane) * 0.6)), done: Math.abs(lane) > 0.92 };
}
function try2dCanvas(w: number, h: number) {
  if (typeof document === 'undefined') return null;
  try { const canvas = Object.assign(document.createElement('canvas'), { width: w, height: h }), ctx = canvas.getContext('2d'); return ctx ? { canvas, ctx } : null; } catch { return null; }
}
function drawSim2d(ctx: CanvasRenderingContext2D, s: SimState, w: number, h: number) {
  const rect = (c: string, x: number, y: number, rw: number, rh: number) => { ctx.fillStyle = c; ctx.fillRect(x, y, rw, rh); };
  const dot = (c: string, x: number, y: number, rad: number) => { ctx.fillStyle = c; ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2); ctx.fill(); };
  if (s.env === 'arena') {
    rect('#0e141b', 0, 0, w, h); ctx.strokeStyle = '#1f2b38'; ctx.lineWidth = 1;
    for (let g = 8; g < w; g += 8) { ctx.beginPath(); ctx.moveTo(g, 0); ctx.lineTo(g, h); ctx.moveTo(0, g); ctx.lineTo(w, g); ctx.stroke(); }
    ctx.strokeStyle = '#394b5e'; ctx.lineWidth = 2; ctx.strokeRect(2, 2, w - 4, h - 4);
    dot('#ffb703', s.tx * w, s.ty * h, Math.max(3, w * 0.065)); dot('#b9f34c', s.x * w, s.y * h, Math.max(4, w * 0.08));
    return rect('#11161c', Math.round(s.x * w - 1), Math.round(s.y * h - 1), 2, 2);
  }
  if (s.env === 'breakout') {
    rect('#101218', 0, 0, w, h);
    const colors = ['#f72585', '#ff7b39', '#ffb703', '#80ed99', '#4cc9f0', '#9d7cff'], [bw, bh] = [(w - 8) / 6, Math.max(4, Math.floor(h * 0.08))];
    for (let row = 0; row < 2; row++) for (let col = 0; col < 6; col++) if (s.bricks & (1 << (row * 6 + col))) rect(colors[(col + row * 2) % 6]!, 4 + col * bw + 1, 6 + row * (bh + 2), bw - 2, bh);
    rect('#f2f5f7', Math.round(s.bx * w - 2), Math.round(s.by * h - 2), 4, 4);
    const pw = Math.max(12, Math.round(w * 0.24));
    return rect('#4cc9f0', Math.round(s.px * w - pw / 2), Math.round(h * 0.86), pw, Math.max(3, Math.round(h * 0.055)));
  }
  const hy = Math.round(h * 0.34), [topCx, botCx] = [w * (0.5 + s.curve * 0.35 - s.lane * 0.15), w * (0.5 - s.lane * 0.35)];
  rect('#162030', 0, 0, w, hy); rect('#1c3326', 0, hy, w, h - hy);
  ctx.fillStyle = '#2b303a'; ctx.beginPath(); ctx.moveTo(topCx - w * 0.09, hy); ctx.lineTo(topCx + w * 0.09, hy); ctx.lineTo(botCx + w * 0.38, h); ctx.lineTo(botCx - w * 0.38, h); ctx.closePath(); ctx.fill();
  ctx.strokeStyle = '#ffd166'; ctx.lineWidth = 1.5;
  for (let i = 0, phase = (s.dist * 6) % 1; i < 4; i++) { const t0 = clamp((i + phase) / 4, 0, 1), t1 = clamp(t0 + 0.12, 0, 1); ctx.beginPath(); ctx.moveTo(topCx + (botCx - topCx) * t0, hy + (h - hy) * t0); ctx.lineTo(topCx + (botCx - topCx) * t1, hy + (h - hy) * t1); ctx.stroke(); }
  const [carW, carH] = [Math.max(8, Math.round(w * 0.18)), Math.max(6, Math.round(h * 0.12))], carX = Math.round(w * 0.5 - carW / 2 + s.heading * 4);
  rect('#f72585', carX, Math.round(h * 0.78), carW, carH); rect('#90e0ef', carX + 2, Math.round(h * 0.78) + 1, carW - 4, Math.max(2, Math.floor(carH * 0.35)));
}
const renderSvgFallback = (s: SimState, w: number, h: number): string => {
  const body = s.env === 'arena'
    ? `<rect width="${w}" height="${h}" fill="#0e141b"/><rect x="2" y="2" width="${w - 4}" height="${h - 4}" fill="none" stroke="#394b5e" stroke-width="2"/><circle cx="${r1(s.tx * w)}" cy="${r1(s.ty * h)}" r="4" fill="#ffb703"/><circle cx="${r1(s.x * w)}" cy="${r1(s.y * h)}" r="5" fill="#b9f34c"/>`
    : s.env === 'breakout'
      ? `<rect width="${w}" height="${h}" fill="#101218"/><rect x="4" y="6" width="${w - 8}" height="8" fill="#f72585"/><rect x="${r1(s.bx * w - 2)}" y="${r1(s.by * h - 2)}" width="4" height="4" fill="#f2f5f7"/><rect x="${r1(s.px * w - 8)}" y="${Math.round(h * 0.86)}" width="16" height="4" fill="#4cc9f0"/>`
      : `<rect width="${w}" height="${h}" fill="#1c3326"/><rect width="${w}" height="${Math.round(h * 0.34)}" fill="#162030"/><polygon points="${w * 0.42},${Math.round(h * 0.34)} ${w * 0.58},${Math.round(h * 0.34)} ${w * 0.88},${h} ${w * 0.12},${h}" fill="#2b303a"/><rect x="${r1(w * (0.5 - s.lane * 0.25)) - 6}" y="${Math.round(h * 0.78)}" width="12" height="8" fill="#f72585"/>`;
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${body}</svg>`)}`;
};
const toPngOrSvg = (c: { canvas: HTMLCanvasElement }, fallback: SimState, w: number, h: number) => { try { return c.canvas.toDataURL('image/png'); } catch { return renderSvgFallback(fallback, w, h); } };
const renderSimFrameDataUrl = (s: SimState, width = 64, height = width): string => { const c = try2dCanvas(width, height); if (!c) return renderSvgFallback(s, width, height); drawSim2d(c.ctx, s, width, height); return toPngOrSvg(c, s, width, height); };
function renderFilmstripDataUrl(env: string, seed: number, horizon = 6): string {
  const cols = clamp(horizon, 2, 8), cell = 48, w = cols * cell, h = cell * 2, c = try2dCanvas(w, h);
  let gt = initSim(env, seed), pr = initSim(env, seed);
  if (!c) return renderSvgFallback(gt, w, h);
  const r = rng(hash(`strip:${env}:${seed}`));
  for (let i = 0; i < cols; i++) {
    const a: WorldAction = env === 'drive' ? [r2((r() - 0.5) * 1.4), r2(0.4 + r() * 0.5)] : env === 'breakout' ? Math.floor(r() * 3) : Math.floor(r() * 5);
    gt = stepSim(gt, a).next; pr = stepSim(pr, a).next;
    c.ctx.save(); c.ctx.translate(i * cell, 0); drawSim2d(c.ctx, gt, cell, cell); c.ctx.restore();
    c.ctx.save(); c.ctx.translate(i * cell, cell); drawSim2d(c.ctx, pr, cell, cell); c.ctx.fillStyle = 'rgba(76, 201, 240, 0.08)'; c.ctx.fillRect(0, 0, cell, cell); c.ctx.restore();
  }
  c.ctx.strokeStyle = '#394b5e'; c.ctx.beginPath(); c.ctx.moveTo(0, cell); c.ctx.lineTo(w, cell); c.ctx.stroke();
  return toPngOrSvg(c, gt, w, h);
}

const ARCH_SPECS: Record<WorldArch, { params: number; stepMs: number; psnrBase: number }> = { 'folo-world-n': { params: 4_820_000, stepMs: 13.8, psnrBase: 27.6 }, 'folo-world-s': { params: 14_650_000, stepMs: 20.7, psnrBase: 29.4 }, 'folo-world-m': { params: 34_100_000, stepMs: 31.5, psnrBase: 30.8 } };
const SOLVER_COST: Record<WorldOdeSolver, number> = { euler: 1.0, midpoint: 1.45, heun: 1.6, unipc2: 1.02 };
interface MockWorldDataset { record: WorldDataset; env: string; stepsPerEpisode: number; seed: number; }
interface MockWorldRun { id: string; name: string; config: WorldTrainConfig; datasetName: string; env: string; createdAt: number; startedAt: number | null; epochMs: number; stepsPerEpoch: number; modelId: string; device: string; cloud?: RunCloud | null; terminal?: { status: 'completed' | 'stopped' | 'failed'; atEpoch: number; at: number; error?: string }; modelPublished?: boolean; liveSeedEpoch: number; lastEmittedStep: number; lastEmittedEpoch: number; }
interface MockWorldSession { id: string; model: WorldModel; env: string; init: WorldSessionInit; denoiseSteps: number; solver: WorldOdeSolver; seed: number; created: string; state: SimState; step: number; frameIndex: number; currentFrameIndex: number; currentFrameDataUrl: string; frames: Map<number, string>; }

const envById = (id: string) => WORLD_ENVS.find((e) => e.id === id);
const dims = (x: { imgsz: number; width?: number | null; height?: number | null }): [number, number] => [x.width ?? x.imgsz, x.height ?? x.imgsz];
const stepMsOf = (arch: WorldArch, solver: WorldOdeSolver, denoiseSteps: number) => ARCH_SPECS[arch].stepMs * SOLVER_COST[solver] * (denoiseSteps / 4);
const modelBytes = (params: number, f16: boolean) => Math.round(params * (f16 ? 2.04 : 4.02));
const epFrameUrl = (dsId: string, epId: string, frame: number) => `/api/world/datasets/${encodeURIComponent(dsId)}/episodes/${encodeURIComponent(epId)}/frames/${frame}`;
const sessFrameUrl = (id: string, idx: number) => `/api/world/sessions/${encodeURIComponent(id)}/frames/${idx}`;
const GPU_DEV = 'NVIDIA GeForce RTX 4080 SUPER (vulkan)';

const makeRolloutMetrics = (basePsnr: number, horizon: number): WorldHorizonMetric[] =>
  [1, 2, 4, 8, 16].filter((h) => h <= Math.max(4, horizon)).map((h) => { const decay = Math.log2(h) * 1.45, psnr = r2(Math.max(15.5, basePsnr - decay)); return { horizon: h, psnr, ssim: r3(clamp(0.95 - decay * 0.025, 0.55, 0.99)), mse: r4(Math.pow(10, -psnr / 10)), delta_l1: r4(0.032 + h * 0.004) }; });

function makeEvalReport(arch: WorldArch, solver: WorldOdeSolver, denoiseSteps: number, predictReward: boolean, predictDone: boolean, seed: number, horizon = 16): WorldEvalReport {
  const spec = ARCH_SPECS[arch], jitter = ((hash(`eval:${arch}:${solver}:${denoiseSteps}:${seed}`) % 17) - 8) * 0.08;
  const psnr = r2(spec.psnrBase + (solver === 'euler' ? 0 : solver === 'midpoint' ? 0.55 : 0.72) + Math.min(1.1, Math.log2(Math.max(1, denoiseSteps)) * 0.45) + jitter), stepMs = r2(stepMsOf(arch, solver, denoiseSteps));
  return { psnr_1step: psnr, ssim_1step: r3(clamp(0.84 + (psnr - 24) * 0.018, 0.7, 0.985)), copy_last_delta_psnr: r2(3.4 + (psnr - 26) * 0.35), acs_acc: r3(clamp(0.82 + (psnr - 25) * 0.024, 0.65, 0.99)), acs_div: r4(0.052 + (psnr - 26) * 0.003), rollout: makeRolloutMetrics(psnr, horizon), step_ms: stepMs, fps: r1(1000 / Math.max(1, stepMs)), reward_mae: predictReward ? r3(0.042 + Math.abs(jitter) * 0.02) : null, done_f1: predictDone ? r3(0.918 - Math.abs(jitter) * 0.03) : null };
}
function runEpochAt(r: MockWorldRun, e: number): WorldEpoch {
  const frac = 1 - Math.exp(-e / Math.max(4, r.config.epochs * 0.28)), psnr = r2(19.2 + (ARCH_SPECS[r.config.arch].psnrBase - 19.2) * frac);
  const flow = r4(0.32 * Math.exp(-e / Math.max(5, r.config.epochs * 0.32)) + 0.024), reward = r.config.predict_reward ? r4(0.08 * Math.exp(-e / 12) + 0.008) : 0, done = r.config.predict_done ? r4(0.05 * Math.exp(-e / 10) + 0.004) : 0;
  return { epoch: e, train_loss: { flow, reward, done, total: r4(flow + reward + done) }, val_psnr_1step: psnr, val_ssim_1step: r3(clamp(0.68 + 0.27 * frac, 0.5, 0.99)), copy_last_delta_psnr: r2(0.4 + 4.1 * frac), acs_acc: r3(clamp(0.56 + 0.38 * frac, 0.5, 0.99)), acs_div: r4(0.018 + 0.048 * frac), rollout: makeRolloutMetrics(psnr, r.config.rollout_horizon), duration_s: r1(14.2 + (e % 3) * 0.6) };
}
function runStepsUpTo(r: MockWorldRun, doneEpochs: number, currentStepInEpoch: number): WorldStep[] {
  const out: WorldStep[] = [], totalSteps = doneEpochs * r.stepsPerEpoch + currentStepInEpoch, stride = Math.max(1, Math.floor(totalSteps / 60));
  for (let s = 1; s <= totalSteps; s += stride) {
    const ep = Math.min(r.config.epochs, Math.floor((s - 1) / r.stepsPerEpoch) + 1), prog = s / Math.max(1, r.config.epochs * r.stepsPerEpoch);
    const flow = r4(0.34 * Math.exp(-prog * 3.1) + 0.022 + Math.sin(s * 0.7) * 0.004), reward = r.config.predict_reward ? r4(0.08 * Math.exp(-prog * 2.5) + 0.008) : 0, done = r.config.predict_done ? r4(0.05 * Math.exp(-prog * 2.5) + 0.004) : 0;
    out.push({ epoch: ep, step: s, lr: r4(r.config.lr0 * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * prog)))), loss: { flow, reward, done, total: r4(flow + reward + done) }, samples_per_s: r1(185 + Math.sin(s * 0.3) * 12), eta_s: Math.max(0, Math.round((r.config.epochs * r.stepsPerEpoch - s) * 0.18)), steps_per_epoch: r.stepsPerEpoch, epochs: r.config.epochs });
  }
  return out;
}

export class MockWorld {
  #t0: number; #nextId = 1; #datasets: MockWorldDataset[] = []; #runs: MockWorldRun[] = []; #models: WorldModel[] = [];
  #sessions = new Map<string, MockWorldSession>(); #hub = new EventHub<WorldEventHandlers>();
  constructor(t0: number, empty = false) { this.#t0 = t0; if (!empty) this.#seed(); }

  #seed() {
    this.#datasets = [this.#makeDataset('wds_arena', 'arena-64', 'arena', 120, 64, 64, 0.2, 42, this.#t0 - 3 * DAY), this.#makeDataset('wds_breakout', 'breakout-64', 'breakout', 80, 96, 64, 0.2, 7, this.#t0 - 2 * DAY), this.#makeDataset('wds_drive', 'drive-64', 'drive', 60, 80, 64, 0.2, 19, this.#t0 - 18 * HOUR)];
    const mkCfg = (o: Partial<WorldTrainConfig> & Pick<WorldTrainConfig, 'name' | 'dataset_id' | 'arch'>): WorldTrainConfig => ({ epochs: 40, batch: 16, imgsz: 64, width: 64, height: 64, context_frames: 4, rollout_horizon: 16, denoise_steps: 4, solver: 'euler', lr0: 0.0003, optimizer: 'adamw', device: 'gpu:0', amp: false, seed: 11, predict_reward: true, predict_done: false, ...o });
    const mkRun = (id: string, config: WorldTrainConfig, datasetName: string, env: string, createdAt: number, epochMs: number, stepsPerEpoch: number, modelId: string, ep: number, doneAt?: number): MockWorldRun => ({ id, name: config.name, config, datasetName, env, createdAt, startedAt: doneAt !== undefined ? createdAt : createdAt + MIN, epochMs, stepsPerEpoch, modelId, device: GPU_DEV, ...(doneAt !== undefined ? { terminal: { status: 'completed', atEpoch: ep, at: doneAt }, modelPublished: true } : {}), liveSeedEpoch: ep, lastEmittedStep: ep * stepsPerEpoch, lastEmittedEpoch: ep });
    this.#runs = [
      mkRun('wrun_arena_live', mkCfg({ name: 'arena-world-n-live', dataset_id: 'wds_arena', arch: 'folo-world-n', memory_channels: 16, bptt_steps: 2 }), 'arena-64', 'arena', this.#t0 - 14 * MIN, 12_000, 24, 'wm_arena_live', 18),
      mkRun('wrun_arena_done', mkCfg({ name: 'arena-world-s', dataset_id: 'wds_arena', arch: 'folo-world-s', epochs: 50, memory_channels: 32, bptt_steps: 4, cache_ram: true, solver: 'midpoint', seed: 42, predict_done: true }), 'arena-64', 'arena', this.#t0 - 6 * HOUR, 15_000, 24, 'wm_arena_s', 50, this.#t0 - 5 * HOUR),
      mkRun('wrun_drive_done', mkCfg({ name: 'drive-world-n', dataset_id: 'wds_drive', arch: 'folo-world-n', imgsz: 128, width: 128, height: 72, rollout_horizon: 8, solver: 'heun', seed: 19 }), 'drive-64', 'drive', this.#t0 - 14 * HOUR, 14_000, 18, 'wm_drive_n', 40, this.#t0 - 13 * HOUR),
    ];
    const mkModel = (id: string, name: string, arch: WorldArch, envIdx: number, solver: WorldOdeSolver, seed: number, createdMs: number, o: Partial<WorldModel> = {}): WorldModel => {
      const precision = o.precision ?? 'f32', predictDone = o.predict_done ?? true, params = ARCH_SPECS[arch].params;
      return { id, name, arch, imgsz: 64, width: 64, height: 64, memory_channels: 0, latent_space: false, context_frames: 4, denoise_steps: 4, solver, action_space: WORLD_ENVS[envIdx]!.action_space, predict_reward: true, predict_done: predictDone, params, bytes: modelBytes(params, precision === 'f16'), created: iso(createdMs), run_id: null, dataset_id: null, precision, eval: makeEvalReport(arch, solver, 4, true, predictDone, seed, 16), ...o };
    };
    this.#models = [
      mkModel('wm_arena_s', 'arena-world-s-best', 'folo-world-s', 0, 'midpoint', 42, this.#t0 - 5 * HOUR, { memory_channels: 32, run_id: 'wrun_arena_done', dataset_id: 'wds_arena', precision: 'f16' }),
      mkModel('wm_breakout_n', 'breakout-world-n', 'folo-world-n', 1, 'euler', 7, this.#t0 - DAY, { dataset_id: 'wds_breakout' }),
      mkModel('wm_drive_n', 'drive-world-n-best', 'folo-world-n', 2, 'heun', 19, this.#t0 - 13 * HOUR, { imgsz: 128, width: 128, height: 72, predict_done: false, run_id: 'wrun_drive_done', dataset_id: 'wds_drive' }),
    ];
  }
  #makeDataset(id: string, name: string, envId: string, episodes: number, steps: number, resolution: number, valFrac: number, seed: number, createdMs: number): MockWorldDataset {
    const env = envById(envId); if (!env) throw new ApiError(404, 'world_env_not_found', `Unknown world environment '${envId}'.`);
    const val = Math.max(1, Math.round(episodes * valFrac)), train = Math.max(1, episodes - val), totalFrames = episodes * (steps + 1), space = env.action_space;
    const actionCounts = space.kind === 'discrete' ? space.names.map((_, i) => Math.round((episodes * steps) / space.names.length) + (i === 0 ? 12 : -3)) : [];
    return { record: { id, name, path: `mock://${name}`, format: 'packed', env: env.id, resolution, fps: env.fps, action_space: structuredClone(space), episodes, frames: totalFrames, splits: { train, val, test: 0 }, has_rewards: true, has_dones: true, created: iso(createdMs), stats: { episodes, frames: totalFrames, min_episode_len: steps + 1, max_episode_len: steps + 1, mean_episode_len: steps + 1, action_counts: actionCounts, bytes: totalFrames * resolution * resolution * 2 } }, env: env.id, stepsPerEpisode: steps, seed };
  }
  #progress(r: MockWorldRun, now: number): { status: WorldRun['status']; epoch: number; step: number; stepInEpoch: number; eta_s: number | null } {
    if (r.terminal) return { status: r.terminal.status, epoch: r.terminal.atEpoch, step: r.terminal.atEpoch * r.stepsPerEpoch, stepInEpoch: 0, eta_s: null };
    const totalEp = Math.min(r.config.epochs, r.liveSeedEpoch + Math.max(0, now - this.#t0) / r.epochMs), done = Math.floor(totalEp);
    if (done >= r.config.epochs) return { status: 'completed', epoch: r.config.epochs, step: r.config.epochs * r.stepsPerEpoch, stepInEpoch: 0, eta_s: null };
    const stepInEpoch = Math.floor((totalEp - done) * r.stepsPerEpoch);
    return { status: 'running', epoch: Math.max(1, done + 1), step: done * r.stepsPerEpoch + stepInEpoch, stepInEpoch, eta_s: Math.round(((r.config.epochs - totalEp) * r.epochMs) / 1000) };
  }
  #modelFromRun(r: MockWorldRun, now: number, modelId = r.modelId, suffix = 'best'): WorldModel {
    const actionSpace = this.#datasets.find((d) => d.record.id === r.config.dataset_id)?.record.action_space ?? envById(r.env)?.action_space ?? WORLD_ENVS[0]!.action_space;
    const spec = ARCH_SPECS[r.config.arch], done = r.terminal?.atEpoch ?? r.config.epochs, [width, height] = dims(r.config);
    return { id: modelId, name: `${r.name}-${suffix}`, arch: r.config.arch, imgsz: Math.max(width, height), width, height, memory_channels: r.config.memory_channels ?? 0, latent_space: Boolean(r.config.vae_id), context_frames: r.config.context_frames, denoise_steps: r.config.denoise_steps, solver: r.config.solver, action_space: structuredClone(actionSpace), predict_reward: r.config.predict_reward, predict_done: r.config.predict_done, params: spec.params, bytes: modelBytes(spec.params, false), created: iso(r.terminal?.at ?? now), run_id: r.id, dataset_id: r.config.dataset_id, precision: 'f32', eval: makeEvalReport(r.config.arch, r.config.solver, r.config.denoise_steps, r.config.predict_reward, r.config.predict_done, r.config.seed + done, r.config.rollout_horizon) };
  }
  #publishRunModel(r: MockWorldRun, now: number): void { if (!r.modelPublished) { r.modelPublished = true; if (!this.#models.some((m) => m.id === r.modelId)) this.#models.unshift(this.#modelFromRun(r, now)); } }
  #syncCompletion(r: MockWorldRun, now: number) { const p = this.#progress(r, now); if (p.status === 'completed') { if (!r.terminal) r.terminal = { status: 'completed', atEpoch: r.config.epochs, at: now }; this.#publishRunModel(r, now); } return p; }
  #toRun(r: MockWorldRun, now: number): WorldRun {
    const p = this.#syncCompletion(r, now), doneEpochs = p.status === 'completed' ? r.config.epochs : Math.max(0, p.epoch - (p.status === 'running' ? 1 : 0)), bestEpoch = doneEpochs > 0 ? runEpochAt(r, doneEpochs) : null, hasBest = bestEpoch !== null;
    return { id: r.id, name: r.name, status: p.status, config: structuredClone(r.config), created: iso(r.createdAt), started: r.startedAt ? iso(r.startedAt) : null, finished: r.terminal ? iso(r.terminal.at) : p.status === 'completed' ? iso(now) : null, epoch: p.epoch, epochs: r.config.epochs, step: p.step, steps_per_epoch: r.stepsPerEpoch, eta_s: p.eta_s, best: bestEpoch ? { epoch: bestEpoch.epoch, val_psnr_1step: bestEpoch.val_psnr_1step, val_ssim_1step: bestEpoch.val_ssim_1step, acs_acc: bestEpoch.acs_acc } : null, device: r.device, model_id: p.status === 'completed' && this.#models.some((m) => m.id === r.modelId) ? r.modelId : null, error: r.terminal?.error ?? null, queue_position: null, dataset_name: r.datasetName, ...(r.cloud ? { cloud: structuredClone(r.cloud) } : {}), has_checkpoint: hasBest || p.status === 'completed' || (p.status === 'stopped' && p.epoch > 0), has_best: hasBest };
  }
  #findDataset = (id: string) => mustFind(this.#datasets, (d) => d.record.id === id, 'world_dataset_not_found', `No world dataset '${id}'.`);
  #findRun = (id: string) => mustFind(this.#runs, (x) => x.id === id, 'world_run_not_found', `No world run '${id}'.`);
  #findModel = (id: string) => mustFind(this.#models, (x) => x.id === id, 'world_model_not_found', `No world model '${id}'.`);
  #findSession = (id: string) => { const s = this.#sessions.get(id); if (!s) throw new ApiError(404, 'world_session_not_found', `No world session '${id}'.`); return s; };
  #syncAll = (now: number) => { for (const r of this.#runs) this.#syncCompletion(r, now); };

  envs = (): WorldEnvInfo[] => structuredClone([...WORLD_ENVS]);
  datasets = (): WorldDataset[] => this.#datasets.map(({ record: { stats: _s, ...rest } }) => structuredClone(rest));
  dataset = (id: string): WorldDataset => structuredClone(this.#findDataset(id).record);
  registerDataset(body: RegisterWorldDataset): WorldDataset {
    const path = body.path.trim(); if (!path) throw badBody('Dataset path is required.');
    const existing = this.#datasets.find((d) => d.record.path === path); if (existing) return structuredClone(existing.record);
    throw new ApiError(400, 'world_dataset_not_found_on_disk', `No world dataset found at ${path}.`, 'In demo mode, generate a synthetic world dataset instead.');
  }
  createSyntheticDataset(body: SyntheticWorldDataset): WorldDataset {
    const name = body.name.trim(); if (!name) throw badBody('Dataset name is required.');
    const ds = this.#makeDataset(shortId('wds', `${name}:${body.env}:${this.#nextId++}`), name, body.env, body.episodes ?? 100, body.steps ?? 64, body.resolution ?? 64, body.val_fraction ?? 0.2, body.seed ?? 0, Date.now());
    this.#datasets.push(ds); return structuredClone(ds.record);
  }
  deleteDataset(id: string): void { this.#findDataset(id); this.#datasets = this.#datasets.filter((d) => d.record.id !== id); }
  #episodeInfo(ds: MockWorldDataset, idx: number) {
    const split: Split = idx < ds.record.splits.train ? 'train' : 'val', epId = `ep_${String(idx).padStart(4, '0')}`, r = rng(hash(`${ds.record.id}:${epId}:${ds.seed}`)), space = ds.record.action_space;
    let cur = initSim(ds.env, ds.seed + idx * 17); const frames: SimState[] = [cur], actions: WorldAction[] = [], rewards: number[] = [], dones: boolean[] = [];
    for (let t = 0; t < Math.min(ds.stepsPerEpisode, 32); t++) {
      const action: WorldAction = space.kind === 'discrete' ? Math.floor(r() * space.names.length) : space.kind === 'continuous' ? space.low.map((lo, k) => r2(lo + r() * (space.high[k]! - lo))) : 0;
      const res = stepSim(cur, action); actions.push(action); rewards.push(res.reward); dones.push(res.done); frames.push(res.next); cur = res.next;
    }
    return { id: epId, split, actions, rewards, dones, frames };
  }
  datasetEpisodes(id: string, q: { split?: Split; offset?: number; limit?: number } = {}): WorldEpisodePage {
    const ds = this.#findDataset(id), all: WorldEpisodeSummary[] = [];
    for (let i = 0; i < Math.min(ds.record.episodes, 60); i++) {
      const split: Split = i < ds.record.splits.train ? 'train' : 'val'; if (q.split && split !== q.split) continue;
      const ep = this.#episodeInfo(ds, i); all.push({ id: ep.id, split, frames: ep.frames.length, total_reward: r2(ep.rewards.reduce((a, b) => a + b, 0)), terminated: ep.dones.some(Boolean), thumb_url: epFrameUrl(id, ep.id, 0) });
    }
    return { total: all.length, episodes: pageSlice(all, q.offset, q.limit, 100) };
  }
  episode(datasetId: string, episodeId: string): WorldEpisodeDetail {
    const ds = this.#findDataset(datasetId), m = /^ep_(\d+)$/.exec(episodeId), idx = m ? Number(m[1]) : -1;
    if (idx < 0 || idx >= ds.record.episodes) throw new ApiError(404, 'world_episode_not_found', `No episode '${episodeId}'.`);
    const ep = this.#episodeInfo(ds, idx);
    return { id: ep.id, dataset_id: datasetId, split: ep.split, frames: ep.frames.length, resolution: ds.record.resolution, actions: ep.actions, rewards: ep.rewards, dones: ep.dones, frame_urls: ep.frames.map((_, i) => epFrameUrl(datasetId, ep.id, i)) };
  }
  frameUrl(url: string): string {
    if (url.startsWith('data:') || url.startsWith('blob:')) return url;
    const sessMatch = /^\/api\/world\/sessions\/([^/]+)\/frames\/(\d+)$/.exec(url);
    if (sessMatch) { const sess = this.#sessions.get(decodeURIComponent(sessMatch[1]!)), idx = Number(sessMatch[2]), hit = sess && (idx === sess.currentFrameIndex && sess.currentFrameDataUrl ? sess.currentFrameDataUrl : sess.frames.get(idx)); if (hit) return hit; }
    const epMatch = /^\/api\/world\/datasets\/([^/]+)\/episodes\/([^/]+)\/frames\/(\d+)$/.exec(url);
    if (epMatch) { const ds = this.#datasets.find((d) => d.record.id === decodeURIComponent(epMatch[1]!)), em = /^ep_(\d+)$/.exec(decodeURIComponent(epMatch[2]!)); if (ds && em) { const ep = this.#episodeInfo(ds, Number(em[1])); return renderSimFrameDataUrl(ep.frames[clamp(Number(epMatch[3]), 0, ep.frames.length - 1)]!, ds.record.resolution); } }
    const sampMatch = /^\/api\/world\/runs\/([^/]+)\/samples\/([^/]+)\.png$/.exec(url);
    if (sampMatch) { const run = this.#runs.find((r) => r.id === decodeURIComponent(sampMatch[1]!)); return renderFilmstripDataUrl(run?.env ?? 'arena', hash(sampMatch[2]!), Math.min(6, run?.config.rollout_horizon ?? 6)); }
    return renderSimFrameDataUrl(initSim('arena', hash(url)), 64);
  }
  runs = (now: number): WorldRun[] => this.#runs.map((r) => this.#toRun(r, now)).sort(byCreatedDesc);
  run = (id: string, now: number): WorldRun => this.#toRun(this.#findRun(id), now);
  createRun(body: CreateWorldRun, now: number, cloud?: RunCloud | null): WorldRun {
    const ds = this.#findDataset(body.dataset_id), arch: WorldArch = body.arch ?? 'folo-world-n', name = body.name?.trim() || `${ds.record.name}-${arch.replace('folo-world-', '')}`;
    const baseImgsz = body.imgsz ?? ds.record.resolution, width = body.width ?? baseImgsz, height = body.height ?? baseImgsz, memoryChannels = body.memory_channels ?? 0, bpttSteps = body.bptt_steps ?? 1;
    for (const [k, v] of [['width', width], ['height', height]] as const) { checkInt(v, 8, 512, `${k}: must be a multiple of 8 in 8..=512.`, badConfig); if (v % 8 !== 0) throw badConfig(`${k}: must be a multiple of 8 in 8..=512.`); }
    checkInt(memoryChannels, 0, 512, 'memory_channels: must be 0 or a multiple of 4 in 4..=512.', badConfig);
    if (memoryChannels > 0 && memoryChannels % 4 !== 0) throw badConfig('memory_channels: must be 0 or a multiple of 4 in 4..=512.');
    checkInt(bpttSteps, 1, 64, 'bptt_steps: must be in 1..=64.', badConfig);
    if (body.self_forcing_prob != null && (!Number.isFinite(body.self_forcing_prob) || body.self_forcing_prob < 0 || body.self_forcing_prob > 1)) throw badConfig('self_forcing_prob: must be finite and in [0, 1].');
    if (body.terminal_oversample != null) checkInt(body.terminal_oversample, 1, 64, 'terminal_oversample: must be in 1..=64.', badConfig);
    const vaeId = body.vae_id?.trim() || null;
    const config: WorldTrainConfig = {
      name, dataset_id: ds.record.id, arch, epochs: body.epochs ?? 50, batch: body.batch ?? 16, imgsz: Math.max(width, height), width, height,
      ...(memoryChannels > 0 ? { memory_channels: memoryChannels } : {}), ...(bpttSteps > 1 ? { bptt_steps: bpttSteps } : {}), ...(body.self_forcing_prob != null ? { self_forcing_prob: body.self_forcing_prob } : {}),
      ...(body.terminal_oversample != null ? { terminal_oversample: body.terminal_oversample } : {}), ...(body.cache_ram ? { cache_ram: true } : {}), ...(body.flip_augment ? { flip_augment: true } : {}),
      ...(vaeId ? { vae_id: vaeId } : {}), ...(body.compute ? { compute: structuredClone(body.compute) } : {}),
      context_frames: body.context_frames ?? 4, rollout_horizon: body.rollout_horizon ?? 8, denoise_steps: body.denoise_steps ?? 4, solver: body.solver ?? 'euler',
      lr0: body.lr0 ?? 0.0003, optimizer: body.optimizer ?? 'adamw', device: body.compute ? 'auto' : (body.device ?? 'auto'), amp: body.amp ?? false, seed: body.seed ?? 0, predict_reward: body.predict_reward ?? true, predict_done: body.predict_done ?? false,
    };
    const id = shortId('wrun', `${name}:${now}:${this.#nextId++}`);
    const run: MockWorldRun = { id, name, config, datasetName: ds.record.name, env: ds.env, createdAt: now, startedAt: now, epochMs: 8_000, stepsPerEpoch: 16, modelId: `wm_${id.slice(5)}`, device: cloud ? `${cloud.offer.gpu} (${cloud.provider})` : config.device === 'cpu' ? 'cpu (AMD Ryzen 9 7950X)' : GPU_DEV, ...(cloud ? { cloud: structuredClone(cloud) } : {}), liveSeedEpoch: 1, lastEmittedStep: 16, lastEmittedEpoch: 1 };
    this.#runs.unshift(run); return this.#toRun(run, now);
  }
  stopRun(id: string, now: number): WorldRun {
    const r = this.#findRun(id), p = this.#progress(r, now);
    if (p.status !== 'running' && p.status !== 'queued') throw conflict('world_run_not_active', `World run '${r.name}' is already ${p.status}.`);
    r.terminal = { status: 'stopped', atEpoch: p.epoch, at: now }; this.#hub.emit(id, (h) => h.status?.({ status: 'stopped', error: null })); return this.#toRun(r, now);
  }
  deleteRun(id: string, now: number): void { const r = this.#findRun(id), st = this.#progress(r, now).status; if (isActiveRunStatus(st)) throw conflict('world_run_active', `World run '${r.name}' is ${st}.`, 'Stop it first.'); this.#runs = this.#runs.filter((x) => x.id !== id); }
  runMetrics(id: string, now: number): WorldRunMetrics { const r = this.#findRun(id), p = this.#progress(r, now), done = p.status === 'completed' ? r.config.epochs : Math.max(1, p.epoch - (p.status === 'running' ? 1 : 0)); return { steps: runStepsUpTo(r, done, p.stepInEpoch), epochs: Array.from({ length: done }, (_, i) => runEpochAt(r, i + 1)) }; }
  runSamples(id: string, now: number): WorldRunSamples {
    const r = this.#findRun(id), p = this.#progress(r, now), ep = Math.max(1, p.status === 'completed' ? r.config.epochs : p.epoch), basePsnr = runEpochAt(r, ep).val_psnr_1step ?? 25, horizon = Math.min(6, r.config.rollout_horizon);
    return { epoch: ep, samples: [0, 1].map((i) => ({ epoch: ep, sample_id: `samp_e${ep}_${i}`, episode_id: `ep_${String(i).padStart(4, '0')}`, start_frame: 4 + i * 6, horizon, psnr_per_step: Array.from({ length: horizon }, (_, k) => r2(Math.max(16, basePsnr - k * 0.85 - i * 0.4))), filmstrip_url: `/api/world/runs/${encodeURIComponent(id)}/samples/samp_e${ep}_${i}.png` })) };
  }
  subscribeRun = (id: string, h: WorldEventHandlers): (() => void) => this.#hub.subscribe(id, h);
  tickRun(id: string, now: number): void {
    const r = this.#runs.find((x) => x.id === id); if (!r) return;
    const p = this.#progress(r, now);
    if (p.status === 'running' && p.step > r.lastEmittedStep) { r.lastEmittedStep = p.step; const last = runStepsUpTo(r, Math.max(0, p.epoch - 1), p.stepInEpoch).at(-1); if (last) this.#hub.emit(id, (h) => h.step?.(last)); }
    const done = p.status === 'completed' ? r.config.epochs : Math.max(0, p.epoch - 1);
    while (r.lastEmittedEpoch < done) { r.lastEmittedEpoch++; const e = runEpochAt(r, r.lastEmittedEpoch), samp = this.runSamples(id, now).samples[0]; this.#hub.emit(id, (h) => h.epoch?.(e)); if (samp) this.#hub.emit(id, (h) => h.sample?.(samp)); }
    if (p.status === 'completed' && !r.terminal) { r.terminal = { status: 'completed', atEpoch: r.config.epochs, at: now }; this.#publishRunModel(r, now); this.#hub.emit(id, (h) => h.status?.({ status: 'completed', error: null })); }
  }
  models = (now = Date.now()): WorldModel[] => (this.#syncAll(now), structuredClone(this.#models).sort(byCreatedDesc));
  model = (id: string, now = Date.now()): WorldModel => (this.#syncAll(now), structuredClone(this.#findModel(id)));
  evalModel(id: string, body: WorldEvalRequest = {}): WorldEvalReport { const m = this.#findModel(id); return structuredClone((m.eval = makeEvalReport(m.arch, body.solver ?? m.solver, body.denoise_steps ?? m.denoise_steps, m.predict_reward, m.predict_done, body.seed ?? 0, body.rollout_horizon ?? 16))); }
  exportModel(id: string, body: WorldExportSpec): WorldExportResult { const m = this.#findModel(id), format = body.format ?? 'folo-f16'; if (format === 'onnx') throw notImpl('ONNX export for world models is not implemented yet.', 'Use folo-f16 or folo-f32.'); return { path: `D:/folo/exports/${m.name}-${format}.folo`, bytes: modelBytes(m.params, format === 'folo-f16'), format }; }
  deleteModel(id: string, now: number): void { const m = this.#findModel(id), r = m.run_id ? this.#runs.find((x) => x.id === m.run_id) : undefined; if (r) { const st = this.#progress(r, now).status; if (isActiveRunStatus(st)) throw conflict('world_run_active', `Owning world run '${r.name}' is still ${st}.`, 'Stop the run before deleting its model.'); } this.#models = this.#models.filter((x) => x.id !== id); }

  #envForModel(m: WorldModel, init: WorldSessionInit): { env: string; state: SimState } {
    if (init.kind === 'env_seed') { if (!envById(init.env)) throw new ApiError(404, 'world_env_not_found', `Unknown world environment '${init.env}'.`); return { env: init.env, state: initSim(init.env, init.seed ?? 0) }; }
    if (init.kind === 'dataset_frame') { const ds = this.#findDataset(init.dataset_id), em = /^ep_(\d+)$/.exec(init.episode_id), ep = this.#episodeInfo(ds, em ? Number(em[1]) : 0); return { env: ds.env, state: ep.frames[clamp(init.frame ?? 0, 0, ep.frames.length - 1)]! }; }
    const s = m.action_space, fallbackEnv = s.kind === 'continuous' ? 'drive' : s.kind === 'discrete' && s.names.length === 3 ? 'breakout' : 'arena';
    return { env: fallbackEnv, state: initSim(fallbackEnv, 0) };
  }
  #buildFrame(sess: MockWorldSession, state: SimState, format: WorldStepFormat, live: boolean): WorldStepFrame {
    const idx = sess.frameIndex++, [width, height] = dims(sess.model), dataUrl = renderSimFrameDataUrl(state, width, height);
    if (live) { sess.currentFrameIndex = idx; sess.currentFrameDataUrl = dataUrl; }
    sess.frames.set(idx, dataUrl);
    if (sess.frames.size > 96) for (const oldest of sess.frames.keys()) if (oldest !== sess.currentFrameIndex) { sess.frames.delete(oldest); break; }
    const base: WorldStepFrame = { index: idx, width, height };
    if (format === 'none') return base;
    if (format === 'base64') { const c = dataUrl.indexOf(','); return { ...base, png_base64: c >= 0 ? dataUrl.slice(c + 1) : dataUrl }; }
    return { ...base, url: sessFrameUrl(sess.id, idx) };
  }
  #validateAction(space: WorldActionSpace, action: WorldAction): void {
    if (space.kind === 'discrete' && (typeof action !== 'number' || !Number.isInteger(action) || action < 0 || action >= space.names.length)) throw new ApiError(400, 'invalid_action', `Discrete action must be an integer in 0..${space.names.length - 1}.`);
    if (space.kind === 'continuous' && (!Array.isArray(action) || action.length !== space.dim || action.some((v) => !Number.isFinite(v)))) throw new ApiError(400, 'invalid_action', `Continuous action must be ${space.dim} finite floats.`);
  }
  #sessionToApi(s: MockWorldSession, frame: WorldStepFrame): WorldSession {
    const [width, height] = dims(s.model);
    return { id: s.id, model_id: s.model.id, arch: s.model.arch, resolution: Math.max(width, height), width, height, memory_channels: s.model.memory_channels ?? 0, latent_space: Boolean(s.model.latent_space), action_space: structuredClone(s.model.action_space), denoise_steps: s.denoiseSteps, solver: s.solver, step: s.step, created: s.created, frame };
  }
  createSession(body: CreateWorldSession, now: number): WorldSession {
    const modelId = body.model_id?.trim() ?? '', runId = body.run_id?.trim() ?? '';
    if ((!modelId && !runId) || (modelId && runId)) throw badBody(!modelId ? 'Specify either `model_id` or `run_id`.' : 'Specify either `model_id` or `run_id`, not both.');
    if (!runId && body.checkpoint != null) throw badBody('`checkpoint` is only valid when `run_id` is specified.');
    if (body.checkpoint != null && body.checkpoint !== 'best' && body.checkpoint !== 'last') throw badConfig(`checkpoint must be 'best' or 'last', got '${String(body.checkpoint)}'.`);
    let m: WorldModel;
    if (runId) {
      const r = this.#findRun(runId), wr = this.#toRun(r, now), ckpt = body.checkpoint ?? (wr.has_best ? 'best' : 'last');
      if ((ckpt === 'best' && !wr.has_best) || !wr.has_checkpoint) throw new ApiError(404, 'world_model_not_found', `World run '${runId}' has no ${ckpt} checkpoint saved yet.`);
      m = this.#modelFromRun(r, now, ckpt === 'last' ? `${r.modelId}-last` : r.modelId, ckpt);
    } else m = this.#findModel(modelId);
    const { env, state } = this.#envForModel(m, body.init), id = shortId('ws', `${m.id}:${env}:${now}:${this.#nextId++}`);
    const sess: MockWorldSession = { id, model: m, env, init: structuredClone(body.init), denoiseSteps: body.denoise_steps ?? m.denoise_steps, solver: body.solver ?? m.solver, seed: body.seed ?? 0, created: iso(now), state, step: 0, frameIndex: 0, currentFrameIndex: 0, currentFrameDataUrl: '', frames: new Map() };
    this.#sessions.set(id, sess); return this.#sessionToApi(sess, this.#buildFrame(sess, state, body.format ?? 'url', true));
  }
  session(id: string): WorldSession { const s = this.#findSession(id), [width, height] = dims(s.model); return this.#sessionToApi(s, { index: s.currentFrameIndex, width, height, url: sessFrameUrl(s.id, s.currentFrameIndex) }); }
  stepSession(id: string, body: WorldStepRequest): WorldStepResponse {
    const s = this.#findSession(id); this.#validateAction(s.model.action_space, body.action);
    const steps = clamp(body.steps ?? 1, 1, 32); s.solver = body.solver ?? s.solver; s.denoiseSteps = body.denoise_steps ?? s.denoiseSteps;
    let reward = 0, done = false;
    for (let i = 0; i < steps; i++) { const res = stepSim(s.state, body.action); s.state = res.next; s.step++; reward = res.reward; done = res.done; }
    const jitter = 0.92 + ((hash(`${id}:${s.step}`) % 17) / 100);
    return { session_id: s.id, step: s.step, frame: this.#buildFrame(s, s.state, body.format ?? 'url', true), reward: s.model.predict_reward ? reward : null, done: s.model.predict_done ? done : null, latency_ms: r2(stepMsOf(s.model.arch, s.solver, s.denoiseSteps) * steps * jitter) };
  }
  resetSession(id: string, body: WorldResetRequest = {}): WorldSession {
    const s = this.#findSession(id), nextInit = body.init ?? (body.seed != null && s.init.kind === 'env_seed' ? { ...s.init, seed: body.seed } : s.init), { env, state } = this.#envForModel(s.model, nextInit);
    s.env = env; s.init = structuredClone(nextInit); s.state = state; s.step = 0; if (body.seed != null) s.seed = body.seed;
    return this.#sessionToApi(s, this.#buildFrame(s, state, body.format ?? 'url', true));
  }
  rolloutSession(id: string, body: WorldRolloutRequest): WorldRolloutResponse {
    const s = this.#findSession(id), solver = body.solver ?? s.solver, denoiseSteps = body.denoise_steps ?? s.denoiseSteps, format = body.format ?? 'url'; let totalActions = 0;
    const branches: WorldRolloutBranch[] = body.branches.map((actions, idx) => {
      let branchState: SimState = { ...s.state }; const frames: WorldStepFrame[] = [], rewards: number[] = [], dones: boolean[] = [];
      for (const act of actions) { this.#validateAction(s.model.action_space, act); const res = stepSim(branchState, act); branchState = res.next; frames.push(this.#buildFrame(s, branchState, format, false)); rewards.push(res.reward); dones.push(res.done); totalActions++; }
      return { index: idx, frames, ...(s.model.predict_reward ? { rewards } : {}), ...(s.model.predict_done ? { dones } : {}) };
    });
    return { session_id: s.id, start_step: s.step, branches, latency_ms: r2(Math.max(1, totalActions) * stepMsOf(s.model.arch, solver, denoiseSteps)) };
  }
  deleteSession(id: string): void { this.#findSession(id); this.#sessions.delete(id); }
}
