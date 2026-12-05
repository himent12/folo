// Deterministic mock physics and procedural pixel-art frame / filmstrip rendering for Arena, Breakout, and Drive.
import type { WorldAction, WorldEnvInfo } from '../worldTypes';
import { hash, rng } from './rng';
import { clamp, r1, r2, r3 } from './util';

export const WORLD_ENVS: readonly WorldEnvInfo[] = [
  {
    id: 'arena',
    name: 'Arena',
    description: 'Top-down 2D navigation arena with controllable agent, target orbs, and boundary walls.',
    default_resolution: 64,
    fps: 20,
    action_space: { kind: 'discrete', names: ['noop', 'up', 'down', 'left', 'right'] },
    default_steps: 64,
  },
  {
    id: 'breakout',
    name: 'Breakout',
    description: 'Classic paddle-and-ball brick breaker testing object persistence and bounce physics.',
    default_resolution: 64,
    fps: 20,
    action_space: { kind: 'discrete', names: ['noop', 'left', 'right'] },
    default_steps: 96,
  },
  {
    id: 'drive',
    name: 'Drive',
    description: 'Continuous-control road track with steering, throttle, lane markers, and scrolling pylons.',
    default_resolution: 64,
    fps: 20,
    action_space: { kind: 'continuous', dim: 2, names: ['steer', 'throttle'], low: [-1, -1], high: [1, 1] },
    default_steps: 80,
  },
];

export type SimState =
  | { env: 'arena'; x: number; y: number; tx: number; ty: number; score: number; step: number; seed: number }
  | { env: 'breakout'; px: number; bx: number; by: number; vx: number; vy: number; bricks: number; score: number; step: number; seed: number }
  | { env: 'drive'; lane: number; heading: number; speed: number; dist: number; curve: number; step: number; seed: number };

export function initSim(env: string, seed = 0): SimState {
  const r = rng(hash(`${env}:init:${seed}`));
  if (env === 'breakout') {
    return { env: 'breakout', px: 0.5, bx: 0.35 + r() * 0.3, by: 0.55, vx: r() < 0.5 ? -0.045 : 0.045, vy: -0.055, bricks: 0b111111111111, score: 0, step: 0, seed };
  }
  if (env === 'drive') {
    return { env: 'drive', lane: (r() - 0.5) * 0.3, heading: 0, speed: 0.45, dist: 0, curve: (r() - 0.5) * 0.25, step: 0, seed };
  }
  return { env: 'arena', x: 0.28 + r() * 0.44, y: 0.28 + r() * 0.44, tx: 0.2 + r() * 0.6, ty: 0.2 + r() * 0.6, score: 0, step: 0, seed };
}

export function stepSim(prev: SimState, action: WorldAction): { next: SimState; reward: number; done: boolean } {
  if (prev.env === 'arena') {
    const a = typeof action === 'number' ? Math.round(action) : 0;
    const dx = a === 3 ? -0.08 : a === 4 ? 0.08 : 0;
    const dy = a === 1 ? -0.08 : a === 2 ? 0.08 : 0;
    const x = clamp(prev.x + dx, 0.1, 0.9);
    const y = clamp(prev.y + dy, 0.1, 0.9);
    const dist = Math.hypot(x - prev.tx, y - prev.ty);
    const hit = dist < 0.14;
    const r = rng(hash(`arena:${prev.seed}:${prev.step + 1}`));
    const tx = hit ? 0.16 + r() * 0.68 : prev.tx;
    const ty = hit ? 0.16 + r() * 0.68 : prev.ty;
    const reward = hit ? 1.0 : r3(-0.01 - dist * 0.02);
    return { next: { ...prev, x, y, tx, ty, score: prev.score + (hit ? 1 : 0), step: prev.step + 1 }, reward, done: false };
  }
  if (prev.env === 'breakout') {
    const a = typeof action === 'number' ? Math.round(action) : 0;
    const px = clamp(prev.px + (a === 1 ? -0.09 : a === 2 ? 0.09 : 0), 0.14, 0.86);
    let bx = prev.bx + prev.vx, by = prev.by + prev.vy, vx = prev.vx, vy = prev.vy;
    if (bx < 0.07 || bx > 0.93) { vx = -vx; bx = clamp(bx, 0.07, 0.93); }
    if (by < 0.08) { vy = Math.abs(vy); by = 0.08; }
    let bricks = prev.bricks, reward = 0;
    if (by < 0.34 && vy < 0) {
      const col = clamp(Math.floor(bx * 6), 0, 5), row = by < 0.2 ? 0 : 1, bit = 1 << (row * 6 + col);
      if (bricks & bit) { bricks &= ~bit; vy = Math.abs(vy); reward = 1.0; }
    }
    if (by >= 0.84 && by <= 0.92 && vy > 0 && Math.abs(bx - px) <= 0.16) {
      vy = -Math.abs(vy);
      vx = clamp(vx + (bx - px) * 0.18, -0.075, 0.075);
      by = 0.83;
      reward = Math.max(reward, 0.1);
    }
    const missed = by > 0.96;
    if (missed) { bx = 0.5; by = 0.55; vy = -0.055; reward = -1.0; }
    if (bricks === 0) bricks = 0b111111111111;
    return { next: { ...prev, px, bx, by, vx, vy, bricks, score: prev.score + (reward >= 1 ? 1 : 0), step: prev.step + 1 }, reward: r2(reward), done: missed };
  }
  const vec = Array.isArray(action) ? action : [0, 0];
  const steer = clamp(vec[0] ?? 0, -1, 1), throttle = clamp(vec[1] ?? 0, -1, 1);
  const speed = clamp(prev.speed + throttle * 0.12, 0.1, 1.0);
  const dist = prev.dist + speed * 0.45;
  const curve = Math.sin(dist * 0.5 + prev.seed * 0.7) * 0.3;
  const heading = clamp(prev.heading * 0.7 + steer * 0.35, -0.8, 0.8);
  const lane = clamp(prev.lane + heading * speed * 0.22 - curve * 0.06, -0.95, 0.95);
  const reward = r3(Math.abs(lane) > 0.72 ? -0.35 : speed * (1 - Math.abs(lane) * 0.6));
  return { next: { ...prev, lane, heading, speed, dist, curve, step: prev.step + 1 }, reward, done: Math.abs(lane) > 0.92 };
}

function try2dCanvas(w: number, h: number): { canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D } | null {
  if (typeof document === 'undefined') return null;
  try {
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    return ctx ? { canvas, ctx } : null;
  } catch {
    return null;
  }
}

function drawSim2d(ctx: CanvasRenderingContext2D, s: SimState, w: number, h: number) {
  if (s.env === 'arena') {
    ctx.fillStyle = '#0e141b';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = '#1f2b38';
    ctx.lineWidth = 1;
    for (let g = 8; g < w; g += 8) {
      ctx.beginPath(); ctx.moveTo(g, 0); ctx.lineTo(g, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, g); ctx.lineTo(w, g); ctx.stroke();
    }
    ctx.strokeStyle = '#394b5e';
    ctx.lineWidth = 2;
    ctx.strokeRect(2, 2, w - 4, h - 4);
    ctx.fillStyle = '#ffb703';
    ctx.beginPath(); ctx.arc(s.tx * w, s.ty * h, Math.max(3, w * 0.065), 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#b9f34c';
    ctx.beginPath(); ctx.arc(s.x * w, s.y * h, Math.max(4, w * 0.08), 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#11161c';
    ctx.fillRect(Math.round(s.x * w - 1), Math.round(s.y * h - 1), 2, 2);
    return;
  }
  if (s.env === 'breakout') {
    ctx.fillStyle = '#101218';
    ctx.fillRect(0, 0, w, h);
    const colors = ['#f72585', '#ff7b39', '#ffb703', '#80ed99', '#4cc9f0', '#9d7cff'];
    const bw = (w - 8) / 6, bh = Math.max(4, Math.floor(h * 0.08));
    for (let row = 0; row < 2; row++) {
      for (let col = 0; col < 6; col++) {
        if (!(s.bricks & (1 << (row * 6 + col)))) continue;
        ctx.fillStyle = colors[(col + row * 2) % colors.length]!;
        ctx.fillRect(4 + col * bw + 1, 6 + row * (bh + 2), bw - 2, bh);
      }
    }
    ctx.fillStyle = '#f2f5f7';
    ctx.fillRect(Math.round(s.bx * w - 2), Math.round(s.by * h - 2), 4, 4);
    const pw = Math.max(12, Math.round(w * 0.24));
    ctx.fillStyle = '#4cc9f0';
    ctx.fillRect(Math.round(s.px * w - pw / 2), Math.round(h * 0.86), pw, Math.max(3, Math.round(h * 0.055)));
    return;
  }
  const hy = Math.round(h * 0.34);
  ctx.fillStyle = '#162030';
  ctx.fillRect(0, 0, w, hy);
  ctx.fillStyle = '#1c3326';
  ctx.fillRect(0, hy, w, h - hy);
  const topCx = w * (0.5 + s.curve * 0.35 - s.lane * 0.15);
  const botCx = w * (0.5 - s.lane * 0.35);
  ctx.fillStyle = '#2b303a';
  ctx.beginPath();
  ctx.moveTo(topCx - w * 0.09, hy); ctx.lineTo(topCx + w * 0.09, hy);
  ctx.lineTo(botCx + w * 0.38, h); ctx.lineTo(botCx - w * 0.38, h);
  ctx.closePath(); ctx.fill();
  ctx.strokeStyle = '#ffd166';
  ctx.lineWidth = 1.5;
  const phase = (s.dist * 6) % 1;
  for (let i = 0; i < 4; i++) {
    const t0 = clamp((i + phase) / 4, 0, 1), t1 = clamp(t0 + 0.12, 0, 1);
    ctx.beginPath();
    ctx.moveTo(topCx + (botCx - topCx) * t0, hy + (h - hy) * t0);
    ctx.lineTo(topCx + (botCx - topCx) * t1, hy + (h - hy) * t1);
    ctx.stroke();
  }
  const carW = Math.max(8, Math.round(w * 0.18)), carH = Math.max(6, Math.round(h * 0.12));
  const carX = Math.round(w * 0.5 - carW / 2 + s.heading * 4);
  ctx.fillStyle = '#f72585';
  ctx.fillRect(carX, Math.round(h * 0.78), carW, carH);
  ctx.fillStyle = '#90e0ef';
  ctx.fillRect(carX + 2, Math.round(h * 0.78) + 1, carW - 4, Math.max(2, Math.floor(carH * 0.35)));
}

function renderSvgFallback(s: SimState, w: number, h: number): string {
  let body = '';
  if (s.env === 'arena') {
    body = `<rect width="${w}" height="${h}" fill="#0e141b"/><rect x="2" y="2" width="${w - 4}" height="${h - 4}" fill="none" stroke="#394b5e" stroke-width="2"/><circle cx="${r1(s.tx * w)}" cy="${r1(s.ty * h)}" r="4" fill="#ffb703"/><circle cx="${r1(s.x * w)}" cy="${r1(s.y * h)}" r="5" fill="#b9f34c"/>`;
  } else if (s.env === 'breakout') {
    body = `<rect width="${w}" height="${h}" fill="#101218"/><rect x="4" y="6" width="${w - 8}" height="8" fill="#f72585"/><rect x="${r1(s.bx * w - 2)}" y="${r1(s.by * h - 2)}" width="4" height="4" fill="#f2f5f7"/><rect x="${r1(s.px * w - 8)}" y="${Math.round(h * 0.86)}" width="16" height="4" fill="#4cc9f0"/>`;
  } else {
    const cx = r1(w * (0.5 - s.lane * 0.25));
    body = `<rect width="${w}" height="${h}" fill="#1c3326"/><rect width="${w}" height="${Math.round(h * 0.34)}" fill="#162030"/><polygon points="${w * 0.42},${Math.round(h * 0.34)} ${w * 0.58},${Math.round(h * 0.34)} ${w * 0.88},${h} ${w * 0.12},${h}" fill="#2b303a"/><rect x="${cx - 6}" y="${Math.round(h * 0.78)}" width="12" height="8" fill="#f72585"/>`;
  }
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${body}</svg>`)}`;
}

export function renderSimFrameDataUrl(s: SimState, width = 64, height = width): string {
  const c = try2dCanvas(width, height);
  if (!c) return renderSvgFallback(s, width, height);
  drawSim2d(c.ctx, s, width, height);
  try { return c.canvas.toDataURL('image/png'); } catch { return renderSvgFallback(s, width, height); }
}

export function renderFilmstripDataUrl(env: string, seed: number, horizon = 6): string {
  const cols = Math.max(2, Math.min(8, horizon)), cell = 48, w = cols * cell, h = cell * 2;
  const c = try2dCanvas(w, h);
  let gt = initSim(env, seed), pr = initSim(env, seed);
  if (!c) return renderSvgFallback(gt, w, h);
  const r = rng(hash(`strip:${env}:${seed}`));
  for (let i = 0; i < cols; i++) {
    const a: WorldAction = env === 'drive' ? [r2((r() - 0.5) * 1.4), r2(0.4 + r() * 0.5)] : env === 'breakout' ? Math.floor(r() * 3) : Math.floor(r() * 5);
    gt = stepSim(gt, a).next;
    pr = stepSim(pr, a).next;
    c.ctx.save(); c.ctx.translate(i * cell, 0); drawSim2d(c.ctx, gt, cell, cell); c.ctx.restore();
    c.ctx.save(); c.ctx.translate(i * cell, cell); drawSim2d(c.ctx, pr, cell, cell);
    c.ctx.fillStyle = 'rgba(76, 201, 240, 0.08)'; c.ctx.fillRect(0, 0, cell, cell); c.ctx.restore();
  }
  c.ctx.strokeStyle = '#394b5e';
  c.ctx.beginPath(); c.ctx.moveTo(0, cell); c.ctx.lineTo(w, cell); c.ctx.stroke();
  try { return c.canvas.toDataURL('image/png'); } catch { return renderSvgFallback(gt, w, h); }
}
