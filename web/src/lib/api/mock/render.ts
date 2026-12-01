// Procedural canvas renderer for mock dataset images (shapes, fasteners, pond) and benchmark stress conditions.
import type { Box, DatasetImage } from '../types';
import { seedOf, type MockDatasetSpec } from './datasets';
import { hash, range, rng } from './rng';
import { clamp, encodeJpeg, makeCanvas, r1, type Ctx2D } from './util';

const TAU = Math.PI * 2;
const fillEllipse = (ctx: Ctx2D, x: number, y: number, rx: number, ry: number, rot = 0) => { ctx.beginPath(); ctx.ellipse(x, y, rx, ry, rot, 0, TAU); ctx.fill(); };
const fillCircle = (ctx: Ctx2D, x: number, y: number, rad: number) => { ctx.beginPath(); ctx.arc(x, y, rad, 0, TAU); ctx.fill(); };
const polyPath = (ctx: Ctx2D, n: number, pt: (i: number) => [number, number]) => {
  for (let i = 0; i < n; i++) { const [x, y] = pt(i); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }
  ctx.closePath();
};
const fillStops = (ctx: Ctx2D, g: CanvasGradient, stops: [number, string][], x: number, y: number, w: number, h: number) => {
  for (const [o, c] of stops) g.addColorStop(o, c);
  ctx.fillStyle = g;
  ctx.fillRect(x, y, w, h);
};
const shadow = (ctx: Ctx2D, color: string, blur: number, ox = 0, oy = 0) => { ctx.shadowColor = color; ctx.shadowBlur = blur; ctx.shadowOffsetX = ox; ctx.shadowOffsetY = oy; };
const vignette = (ctx: Ctx2D, W: number, H: number, k: number) =>
  fillStops(ctx, ctx.createRadialGradient(W / 2, H / 2, Math.min(W, H) * 0.35, W / 2, H / 2, Math.max(W, H) * 0.75), [[0, 'rgba(0,0,0,0)'], [1, `rgba(0,0,0,${k})`]], 0, 0, W, H);

/** Renders a mock dataset image to a JPEG blob; `maxSide` downsizes (thumbnails). */
export async function renderImage(spec: MockDatasetSpec, img: DatasetImage, index: number, maxSide?: number): Promise<Blob> {
  const scale = maxSide ? Math.min(1, maxSide / Math.max(img.width, img.height)) : 1;
  const { canvas, ctx } = makeCanvas(Math.max(1, Math.round(img.width * scale)), Math.max(1, Math.round(img.height * scale)));
  ctx.scale(scale, scale);
  const r = rng(seedOf(spec) ^ Math.imul(index + 7, 40503));
  if (spec.style === 'fasteners') drawConveyor(ctx, img, r);
  else if (spec.style === 'pond') drawPond(ctx, img, r);
  else drawBackdrop(ctx, img, r, spec.id === 'ds_shapes_hard');
  for (const b of img.boxes) {
    const cls = spec.classes[b.class] ?? '';
    if (spec.style === 'fasteners') drawFastener(ctx, cls, b, r);
    else if (spec.style === 'pond') drawCreature(ctx, cls, b, r);
    else drawShape(ctx, spec.renderShapes?.[b.class] ?? cls.toLowerCase(), b, r);
  }
  if (spec.style === 'fasteners') vignette(ctx, img.width, img.height, 0.55);
  if (spec.style === 'pond') { ctx.fillStyle = 'rgba(40, 92, 70, 0.14)'; ctx.fillRect(0, 0, img.width, img.height); vignette(ctx, img.width, img.height, 0.4); }
  return encodeJpeg(canvas, 0.86);
}

// ---------- Shapes ----------
function drawBackdrop(ctx: Ctx2D, { width: W, height: H }: DatasetImage, r: () => number, hard: boolean) {
  const hue = range(r, 0, 360);
  fillStops(ctx, ctx.createLinearGradient(0, 0, W * range(r, 0.3, 1), H), [
    [0, `hsl(${hue} ${range(r, 12, 30)}% ${range(r, 70, 86)}%)`],
    [1, `hsl(${(hue + range(r, 30, 90)) % 360} ${range(r, 10, 26)}% ${range(r, 46, 66)}%)`],
  ], 0, 0, W, H);
  for (let i = 0; i < 6; i++) {
    const [x, y] = [range(r, 0, W), range(r, 0, H)];
    fillStops(ctx, ctx.createRadialGradient(x, y, 0, x, y, range(r, W * 0.15, W * 0.5)), [
      [0, `hsla(${(hue + range(r, -60, 60) + 360) % 360} 40% ${range(r, 50, 90)}% / 0.35)`], [1, 'hsla(0 0% 50% / 0)'],
    ], 0, 0, W, H);
  }
  if (hard) {
    ctx.lineWidth = 1.5;
    for (let i = 0; i < 40; i++) {
      ctx.strokeStyle = `hsla(${range(r, 0, 360)} 30% ${range(r, 30, 70)}% / 0.35)`;
      ctx.beginPath();
      const [x, y] = [range(r, 0, W), range(r, 0, H)];
      ctx.moveTo(x, y);
      ctx.quadraticCurveTo(x + range(r, -80, 80), y + range(r, -80, 80), x + range(r, -120, 120), y + range(r, -120, 120));
      ctx.stroke();
    }
  }
}

function shapePath(ctx: Ctx2D, cls: string, b: Box) {
  const [w, h] = [b.x2 - b.x1, b.y2 - b.y1];
  const [cx, cy] = [b.x1 + w / 2, b.y1 + h / 2];
  ctx.beginPath();
  if (cls === 'circle') ctx.ellipse(cx, cy, w / 2, h / 2, 0, 0, TAU);
  else if (cls === 'square') ctx.roundRect(b.x1, b.y1, w, h, Math.min(w, h) * 0.08);
  else if (cls === 'triangle') { ctx.moveTo(cx, b.y1); ctx.lineTo(b.x2, b.y2); ctx.lineTo(b.x1, b.y2); ctx.closePath(); }
  else if (cls === 'star') polyPath(ctx, 10, (i) => { const a = -Math.PI / 2 + (i * Math.PI) / 5; const rad = i % 2 === 0 ? 1 : 0.42; return [cx + Math.cos(a) * (w / 2) * rad, cy + Math.sin(a) * (h / 2) * rad + h * 0.05]; });
  else if (cls === 'ring') { ctx.ellipse(cx, cy, w / 2, h / 2, 0, 0, TAU); ctx.moveTo(cx + (w / 2) * 0.52, cy); ctx.ellipse(cx, cy, (w / 2) * 0.52, (h / 2) * 0.52, 0, 0, TAU, true); }
  else if (cls === 'heart') { ctx.moveTo(cx, b.y2); ctx.bezierCurveTo(b.x1 - w * 0.05, b.y1 + h * 0.62, b.x1, b.y1 + h * 0.06, cx, b.y1 + h * 0.3); ctx.bezierCurveTo(b.x2, b.y1 + h * 0.06, b.x2 + w * 0.05, b.y1 + h * 0.62, cx, b.y2); ctx.closePath(); }
  else if (cls === 'hexagon') polyPath(ctx, 6, (i) => [cx + Math.cos((i * Math.PI) / 3) * (w / 2), cy + Math.sin((i * Math.PI) / 3) * (h / 2)]);
  else { ctx.rect(b.x1, cy - h * 0.16, w, h * 0.32); ctx.rect(cx - w * 0.16, b.y1, w * 0.32, h); }
}

function drawShape(ctx: Ctx2D, cls: string, b: Box, r: () => number) {
  const fillRule: CanvasFillRule = cls === 'ring' ? 'evenodd' : 'nonzero';
  const hue = range(r, 0, 360);
  const g = ctx.createLinearGradient(b.x1, b.y1, b.x2, b.y2);
  g.addColorStop(0, `hsl(${hue} ${range(r, 55, 85)}% ${range(r, 55, 66)}%)`);
  g.addColorStop(1, `hsl(${(hue + 20) % 360} ${range(r, 55, 85)}% ${range(r, 32, 44)}%)`);
  ctx.save();
  shadow(ctx, 'rgba(0,0,0,0.28)', Math.min(b.x2 - b.x1, 40) * 0.25, 0, Math.min(b.y2 - b.y1, 40) * 0.08);
  ctx.fillStyle = g;
  shapePath(ctx, cls, b);
  ctx.fill(fillRule);
  ctx.restore();
  ctx.save();
  shapePath(ctx, cls, b);
  ctx.clip(fillRule);
  fillStops(ctx, ctx.createRadialGradient(b.x1 + (b.x2 - b.x1) * 0.3, b.y1 + (b.y2 - b.y1) * 0.25, 0, b.x1, b.y1, (b.x2 - b.x1) * 0.9), [[0, 'rgba(255,255,255,0.35)'], [1, 'rgba(255,255,255,0)']], b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
  ctx.restore();
}

// ---------- Fasteners ----------
function drawConveyor(ctx: Ctx2D, { width: W, height: H }: DatasetImage, r: () => number) {
  ctx.fillStyle = `hsl(210 8% ${range(r, 16, 24)}%)`;
  ctx.fillRect(0, 0, W, H);
  ctx.globalAlpha = 0.07;
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 1;
  for (let x = -H; x < W; x += 6) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x + H, H); ctx.stroke(); }
  ctx.globalAlpha = 1;
  ctx.fillStyle = 'rgba(0,0,0,0.25)';
  ctx.fillRect(range(r, 0, W), 0, 3, H);
  fillStops(ctx, ctx.createRadialGradient(W * range(r, 0.3, 0.7), H * 0.35, 0, W * 0.5, H * 0.5, W * 0.75), [[0, 'rgba(255,248,235,0.16)'], [1, 'rgba(255,255,255,0)']], 0, 0, W, H);
}

function metal(ctx: Ctx2D, x1: number, y1: number, x2: number, y2: number, brass: boolean) {
  const g = ctx.createLinearGradient(x1, y1, x2, y2);
  for (const [o, c] of (brass ? [[0, '#f3d98b'], [0.45, '#c79a3c'], [1, '#6e5320']] : [[0, '#eef1f4'], [0.4, '#a9b1ba'], [0.7, '#7b848e'], [1, '#4a5058']]) as [number, string][]) g.addColorStop(o, c);
  return g;
}

function drawFastener(ctx: Ctx2D, cls: string, b: Box, r: () => number) {
  const [w, h, brass] = [b.x2 - b.x1, b.y2 - b.y1, r() < 0.18];
  ctx.save();
  shadow(ctx, 'rgba(0,0,0,0.55)', Math.min(w, h) * 0.18, Math.min(w, h) * 0.06, Math.min(w, h) * 0.1);
  const fill = metal(ctx, b.x1, b.y1, b.x2, b.y2, brass);
  ctx.fillStyle = fill;
  ctx.strokeStyle = 'rgba(0,0,0,0.35)';
  ctx.lineWidth = Math.max(1, Math.min(w, h) * 0.02);
  const horizontal = w >= h;
  const [L, T] = horizontal ? [w, h] : [h, w];
  ctx.translate(b.x1 + w / 2, b.y1 + h / 2);
  if (!horizontal) ctx.rotate(Math.PI / 2);
  const ring = (rx1: number, ry1: number, rx2: number, ry2: number) => { ctx.beginPath(); ctx.ellipse(0, 0, rx1, ry1, 0, 0, TAU); ctx.ellipse(0, 0, rx2, ry2, 0, 0, TAU, true); ctx.fill('evenodd'); };
  if (cls === 'bolt') {
    const head = L * 0.22;
    ctx.beginPath(); ctx.roundRect(-L / 2, -T / 2, head, T, T * 0.08); ctx.fill();
    ctx.beginPath(); ctx.roundRect(-L / 2 + head, -T * 0.26, L - head, T * 0.52, T * 0.1); ctx.fill();
    ctx.shadowColor = 'transparent'; ctx.strokeStyle = 'rgba(0,0,0,0.3)';
    for (let x = -L / 2 + head + T * 0.25; x < L / 2 - 2; x += Math.max(2, T * 0.14)) { ctx.beginPath(); ctx.moveTo(x, -T * 0.26); ctx.lineTo(x + T * 0.08, T * 0.26); ctx.stroke(); }
  } else if (cls === 'screw') {
    fillEllipse(ctx, -L / 2 + T / 2, 0, T / 2, T / 2);
    ctx.beginPath(); ctx.moveTo(-L / 2 + T / 2, -T * 0.2); ctx.lineTo(L / 2 - T * 0.4, -T * 0.16); ctx.lineTo(L / 2, 0); ctx.lineTo(L / 2 - T * 0.4, T * 0.16); ctx.lineTo(-L / 2 + T / 2, T * 0.2); ctx.closePath(); ctx.fill();
    ctx.shadowColor = 'transparent'; ctx.strokeStyle = 'rgba(0,0,0,0.45)'; ctx.lineWidth = Math.max(1, T * 0.08);
    ctx.beginPath(); ctx.moveTo(-L / 2 + T * 0.25, 0); ctx.lineTo(-L / 2 + T * 0.75, 0); ctx.moveTo(-L / 2 + T / 2, -T * 0.25); ctx.lineTo(-L / 2 + T / 2, T * 0.25); ctx.stroke();
  } else if (cls === 'spring') {
    ctx.shadowColor = 'rgba(0,0,0,0.4)'; ctx.strokeStyle = fill; ctx.lineWidth = Math.max(1.5, T * 0.14); ctx.lineCap = 'round'; ctx.beginPath();
    const turns = Math.max(4, Math.round(L / T) * 2);
    for (let i = 0; i <= turns; i++) {
      const [x, y] = [-L / 2 + T * 0.1 + ((L - T * 0.2) * i) / turns, (i % 2 === 0 ? -1 : 1) * (T / 2 - ctx.lineWidth / 2)];
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  } else if (cls === 'pin') {
    ctx.beginPath(); ctx.roundRect(-L / 2, -T * 0.32, L, T * 0.64, T * 0.32); ctx.fill();
    ctx.shadowColor = 'transparent'; ctx.fillStyle = 'rgba(0,0,0,0.5)'; fillCircle(ctx, L / 2 - T * 0.6, 0, T * 0.12);
  } else if (cls === 'nut') {
    ctx.beginPath(); polyPath(ctx, 6, (i) => { const a = (i * Math.PI) / 3 + Math.PI / 6; return [Math.cos(a) * (L / 2), Math.sin(a) * (T / 2)]; }); ctx.arc(0, 0, Math.min(L, T) * 0.24, 0, TAU, true); ctx.fill('evenodd');
  } else if (cls === 'washer') {
    ring(L / 2, T / 2, L * 0.22, T * 0.22);
  } else if (cls === 'rivet') {
    fillEllipse(ctx, 0, 0, L / 2, T / 2); ctx.shadowColor = 'transparent';
    const hl = ctx.createRadialGradient(-L * 0.15, -T * 0.15, 0, 0, 0, L / 2);
    hl.addColorStop(0, 'rgba(255,255,255,0.55)'); hl.addColorStop(1, 'rgba(255,255,255,0)'); ctx.fillStyle = hl; ctx.fill();
  } else {
    ring(L / 2, T / 2, L * 0.18, T * 0.18); ctx.shadowColor = 'transparent'; ctx.fillStyle = 'rgba(20,22,26,0.85)'; ring(L * 0.38, T * 0.38, L * 0.26, T * 0.26);
    ctx.fillStyle = metal(ctx, -L / 2, -T / 2, L / 2, T / 2, false);
    for (let i = 0; i < 9; i++) { const a = (i / 9) * TAU; fillCircle(ctx, Math.cos(a) * L * 0.32, Math.sin(a) * T * 0.32, Math.min(L, T) * 0.05); }
  }
  ctx.restore();
}

// ---------- Pond ----------
function drawPond(ctx: Ctx2D, { width: W, height: H }: DatasetImage, r: () => number) {
  fillStops(ctx, ctx.createLinearGradient(0, 0, W * range(r, 0.2, 0.8), H), [[0, `hsl(${range(r, 150, 165)} 32% ${range(r, 26, 32)}%)`], [1, `hsl(${range(r, 165, 180)} 38% ${range(r, 12, 17)}%)`]], 0, 0, W, H);
  for (let i = 0; i < 14; i++) { const [x, y, rad] = [range(r, 0, W), range(r, 0, H), range(r, W * 0.02, W * 0.07)]; ctx.fillStyle = `hsla(${range(r, 30, 60)} 12% ${range(r, 20, 34)}% / 0.55)`; fillEllipse(ctx, x, y, rad, rad * range(r, 0.55, 0.9), range(r, 0, Math.PI)); }
  for (let i = 0; i < 7; i++) { const [x, y] = [range(r, 0, W), range(r, 0, H)]; fillStops(ctx, ctx.createRadialGradient(x, y, 0, x, y, range(r, W * 0.08, W * 0.3)), [[0, `hsla(${range(r, 70, 110)} 40% 70% / 0.16)`], [1, 'hsla(90 40% 70% / 0)']], 0, 0, W, H); }
  for (let i = 0; i < 4; i++) { const [x, y, rad, a] = [range(r, 0, W), range(r, 0, H), range(r, W * 0.04, W * 0.08), range(r, 0, TAU)]; ctx.fillStyle = `hsl(${range(r, 95, 120)} 38% ${range(r, 24, 32)}%)`; ctx.beginPath(); ctx.moveTo(x, y); ctx.arc(x, y, rad, a + 0.35, a + TAU - 0.05); ctx.closePath(); ctx.fill(); }
}

function drawCreature(ctx: Ctx2D, cls: string, b: Box, r: () => number) {
  const [w, h] = [b.x2 - b.x1, b.y2 - b.y1];
  ctx.save();
  ctx.translate(b.x1 + w / 2, b.y1 + h / 2);
  if (cls === 'frog') {
    ctx.scale(1, r() < 0.5 ? 1 : -1);
    const skin = `hsl(${range(r, 85, 110)} ${range(r, 38, 55)}% ${range(r, 32, 42)}%)`;
    shadow(ctx, 'rgba(0,0,0,0.4)', Math.min(w, h) * 0.15); ctx.fillStyle = skin;
    for (const sx of [-1, 1]) fillEllipse(ctx, (sx * w) / 3, h * 0.22, w * 0.2, h * 0.24, sx * 0.6);
    fillEllipse(ctx, 0, 0, w * 0.32, h * 0.42);
    ctx.shadowColor = 'transparent'; ctx.fillStyle = 'hsl(60 30% 70% / 0.5)'; fillEllipse(ctx, 0, h * 0.02, w * 0.16, h * 0.26);
    for (const sx of [-1, 1]) { ctx.fillStyle = skin; fillCircle(ctx, sx * w * 0.15, -h * 0.33, Math.min(w, h) * 0.11); ctx.fillStyle = '#14160f'; fillCircle(ctx, sx * w * 0.15, -h * 0.35, Math.min(w, h) * 0.05); }
    return void ctx.restore();
  }
  const horizontal = w >= h;
  if (!horizontal) ctx.rotate(Math.PI / 2);
  const [L, T] = horizontal ? [w, h] : [h, w];
  if (r() < 0.5) ctx.scale(-1, 1);
  const koi = cls === 'koi';
  shadow(ctx, 'rgba(0,0,0,0.45)', T * 0.3, 0, T * 0.12);
  ctx.fillStyle = koi ? `hsl(${range(r, 30, 45)} 30% ${range(r, 86, 92)}%)` : `hsl(${range(r, 26, 38)} 92% ${range(r, 52, 60)}%)`;
  ctx.beginPath(); ctx.moveTo(L * 0.22, 0); ctx.quadraticCurveTo(L * 0.42, -T * 0.55, L * 0.5, -T * 0.48); ctx.quadraticCurveTo(L * 0.4, 0, L * 0.5, T * 0.48); ctx.quadraticCurveTo(L * 0.42, T * 0.55, L * 0.22, 0); ctx.fill();
  fillEllipse(ctx, -L * 0.08, 0, L * 0.38, T * 0.3);
  for (const sy of [-1, 1]) fillEllipse(ctx, -L * 0.18, sy * T * 0.3, L * 0.08, T * 0.12, sy * 0.7);
  ctx.shadowColor = 'transparent';
  ctx.save();
  ctx.beginPath(); ctx.ellipse(-L * 0.08, 0, L * 0.38, T * 0.3, 0, 0, TAU); ctx.clip();
  if (koi) {
    for (let i = 0; i < 3; i++) { ctx.fillStyle = `hsl(${range(r, 4, 18)} 85% ${range(r, 46, 54)}%)`; fillEllipse(ctx, -L * range(r, 0.3, -0.1), T * range(r, -0.15, 0.15), L * range(r, 0.08, 0.16), T * range(r, 0.14, 0.24), range(r, 0, Math.PI)); }
    if (r() < 0.6) { ctx.fillStyle = 'rgba(20,20,22,0.8)'; fillEllipse(ctx, -L * range(r, 0.2, 0), T * range(r, -0.1, 0.1), L * 0.04, T * 0.07); }
  }
  fillStops(ctx, ctx.createLinearGradient(0, -T * 0.3, 0, T * 0.3), [[0, 'rgba(255,255,255,0.28)'], [0.5, 'rgba(255,255,255,0)'], [1, 'rgba(0,0,0,0.18)']], -L / 2, -T / 2, L, T);
  ctx.restore();
  ctx.fillStyle = '#101214';
  for (const sy of [-1, 1]) fillCircle(ctx, -L * 0.38, sy * T * 0.12, Math.max(1, T * 0.05));
  ctx.restore();
}

// ---------- Benchmark stress-condition geometry & rendering ----------
export const distanceScale = (severity: number) => 1 - 0.12 * clamp(severity, 1, 5);

export function conditionBoxes(boxes: readonly Box[], width: number, height: number, condition: string | undefined, severity: number | undefined): Box[] {
  if (condition !== 'distance' || !severity) return boxes.map((b) => ({ ...b }));
  const [k, cx, cy] = [distanceScale(severity), width / 2, height / 2];
  return boxes.map((b) => ({ class: b.class, x1: r1(cx + (b.x1 - cx) * k), y1: r1(cy + (b.y1 - cy) * k), x2: r1(cx + (b.x2 - cx) * k), y2: r1(cy + (b.y2 - cy) * k) }));
}

export interface Patch { x: number; y: number; w: number; h: number; round: boolean; }
export function occlusionPatches(boxes: readonly Box[], severity: number, seed: string): Patch[] {
  const [share, r] = [0.12 * clamp(severity, 1, 5), rng(hash(`occlusion:${seed}`))];
  return boxes.map((b) => {
    const [w, h, side, along] = [b.x2 - b.x1, b.y2 - b.y1, Math.floor(r() * 4), range(r, 0.85, 1.15)];
    if (side < 2) { const pw = Math.min(w, w * share * along); return { x: side === 0 ? b.x1 - w * 0.04 : b.x2 - pw + w * 0.04, y: b.y1 - h * 0.06, w: pw, h: h * 1.12, round: r() < 0.5 }; }
    const ph = Math.min(h, h * share * along);
    return { x: b.x1 - w * 0.06, y: side === 2 ? b.y1 - h * 0.04 : b.y2 - ph + h * 0.04, w: w * 1.12, h: ph, round: r() < 0.5 };
  });
}

function addNoise(ctx: Ctx2D, w: number, h: number, sigma: number, seed: number, chroma = 0.35) {
  const img = ctx.getImageData(0, 0, w, h);
  const [d, r] = [img.data, rng(seed)];
  const g = () => (r() + r() + r() - 1.5) * 2;
  for (let i = 0; i < d.length; i += 4) { const l = g() * sigma; d[i]! += l + g() * sigma * chroma; d[i + 1]! += l + g() * sigma * chroma; d[i + 2]! += l + g() * sigma * chroma; }
  ctx.putImageData(img, 0, 0);
}

export interface ConditionRender { condition: string; severity: number; boxes: readonly Box[]; fullWidth: number; seed: string; }

export async function renderCondition(base: Blob, o: ConditionRender): Promise<Blob> {
  const bmp = await createImageBitmap(base);
  const [W, H, s] = [bmp.width, bmp.height, clamp(o.severity, 1, 5)];
  const { canvas, ctx } = makeCanvas(W, H);
  const [k, short, seed] = [W / o.fullWidth, Math.min(W, H), hash(`${o.seed}:${o.condition}:${s}`)];
  let quality = 0.95;
  const drawFiltered = (filter: string) => { ctx.filter = filter; ctx.drawImage(bmp, 0, 0); ctx.filter = 'none'; };
  switch (o.condition) {
    case 'low_light': drawFiltered(`brightness(${1 - 0.16 * s}) contrast(${1 - 0.05 * s}) saturate(${1 - 0.1 * s})`); addNoise(ctx, W, H, 2 + 1.6 * s, seed, 0.6); break;
    case 'overexposure': drawFiltered(`brightness(${1 + 0.24 * s}) contrast(${1 - 0.07 * s}) saturate(${1 - 0.1 * s})`); break;
    case 'low_contrast': drawFiltered(`contrast(${1 - 0.16 * s}) saturate(${1 - 0.08 * s})`); break;
    case 'defocus': drawFiltered(`blur(${(0.0045 * s * short).toFixed(2)}px)`); break;
    case 'motion_blur': { const len = 0.012 * s * W; for (let i = 0; i < 14; i++) { ctx.globalAlpha = 1 / (i + 1); ctx.drawImage(bmp, -len / 2 + (len * i) / 13, 0); } ctx.globalAlpha = 1; break; }
    case 'sensor_noise': ctx.drawImage(bmp, 0, 0); addNoise(ctx, W, H, 5 * s, seed); break;
    case 'haze': drawFiltered(`blur(${(0.0008 * s * short).toFixed(2)}px) contrast(${1 - 0.06 * s})`); ctx.fillStyle = `rgba(206, 212, 214, ${0.135 * s})`; ctx.fillRect(0, 0, W, H); break;
    case 'color_cast':
      ctx.drawImage(bmp, 0, 0); ctx.globalCompositeOperation = 'multiply'; ctx.fillStyle = `rgb(${Math.round(255 - 30 * s)}, ${Math.round(255 - 4 * s)}, ${Math.round(255 - 34 * s)})`; ctx.fillRect(0, 0, W, H);
      ctx.globalCompositeOperation = 'source-over'; ctx.fillStyle = `rgba(52, 120, 64, ${0.045 * s})`; ctx.fillRect(0, 0, W, H); break;
    case 'jpeg': ctx.drawImage(bmp, 0, 0); quality = [0.32, 0.18, 0.1, 0.05, 0.02][s - 1]!; break;
    case 'low_resolution': {
      const f = 1 / (1 + 0.75 * s);
      const small = makeCanvas(Math.max(1, Math.round(W * f)), Math.max(1, Math.round(H * f)));
      small.ctx.drawImage(bmp, 0, 0, small.canvas.width, small.canvas.height);
      ctx.imageSmoothingEnabled = false; ctx.drawImage(small.canvas, 0, 0, W, H); ctx.imageSmoothingEnabled = true; break;
    }
    case 'distance': {
      const f = distanceScale(s);
      ctx.filter = `blur(${(0.02 * short).toFixed(1)}px) brightness(0.82) saturate(0.8)`; ctx.drawImage(bmp, -W * 0.05, -H * 0.05, W * 1.1, H * 1.1);
      ctx.filter = 'none'; ctx.drawImage(bmp, (W * (1 - f)) / 2, (H * (1 - f)) / 2, W * f, H * f); break;
    }
    case 'occlusion': {
      ctx.drawImage(bmp, 0, 0);
      const r = rng(seed);
      for (const p of occlusionPatches(o.boxes, s, o.seed)) {
        const [x, y, w, h] = [p.x * k, p.y * k, p.w * k, p.h * k];
        ctx.save(); shadow(ctx, 'rgba(0,0,0,0.45)', Math.min(w, h) * 0.25, 0, Math.min(w, h) * 0.06);
        if (p.round) {
          const g = ctx.createLinearGradient(x, y, x + w, y + h); g.addColorStop(0, 'hsl(118 34% 38%)'); g.addColorStop(1, 'hsl(128 40% 20%)');
          ctx.fillStyle = g; ctx.beginPath(); ctx.ellipse(x + w / 2, y + h / 2, w / 2, h / 2, (r() - 0.5) * 0.6, 0, TAU);
        } else { ctx.fillStyle = `hsl(28 ${12 + r() * 10}% ${26 + r() * 12}%)`; ctx.beginPath(); ctx.roundRect(x, y, w, h, Math.min(w, h) * 0.18); }
        ctx.fill(); ctx.restore();
      }
      break;
    }
    default: ctx.drawImage(bmp, 0, 0);
  }
  bmp.close();
  return encodeJpeg(canvas, quality);
}
