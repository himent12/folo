// Stress-condition geometry (`distance`, `occlusion`) and canvas pixel rendering for mock vision benchmarks.

import type { Box } from '../types';
import { hash, range, rng } from './rng';
import { clamp, encodeJpeg, makeCanvas, r1, type Ctx2D } from './util';

export const distanceScale = (severity: number) => 1 - 0.12 * clamp(severity, 1, 5);

/** True boxes under a condition: `distance` shrinks them toward the image centre; others preserve them. */
export function conditionBoxes(boxes: readonly Box[], width: number, height: number, condition: string | undefined, severity: number | undefined): Box[] {
  if (condition !== 'distance' || !severity) return boxes.map((b) => ({ ...b }));
  const k = distanceScale(severity);
  const cx = width / 2;
  const cy = height / 2;
  return boxes.map((b) => ({ class: b.class, x1: r1(cx + (b.x1 - cx) * k), y1: r1(cy + (b.y1 - cy) * k), x2: r1(cx + (b.x2 - cx) * k), y2: r1(cy + (b.y2 - cy) * k) }));
}

export interface Patch {
  x: number;
  y: number;
  w: number;
  h: number;
  round: boolean;
}

export function occlusionPatches(boxes: readonly Box[], severity: number, seed: string): Patch[] {
  const share = 0.12 * clamp(severity, 1, 5);
  const r = rng(hash(`occlusion:${seed}`));
  return boxes.map((b) => {
    const w = b.x2 - b.x1;
    const h = b.y2 - b.y1;
    const side = Math.floor(r() * 4);
    const along = range(r, 0.85, 1.15);
    if (side < 2) {
      const pw = Math.min(w, w * share * along);
      return { x: side === 0 ? b.x1 - w * 0.04 : b.x2 - pw + w * 0.04, y: b.y1 - h * 0.06, w: pw, h: h * 1.12, round: r() < 0.5 };
    }
    const ph = Math.min(h, h * share * along);
    return { x: b.x1 - w * 0.06, y: side === 2 ? b.y1 - h * 0.04 : b.y2 - ph + h * 0.04, w: w * 1.12, h: ph, round: r() < 0.5 };
  });
}

function addNoise(ctx: Ctx2D, w: number, h: number, sigma: number, seed: number, chroma = 0.35) {
  const img = ctx.getImageData(0, 0, w, h);
  const d = img.data;
  const r = rng(seed);
  const g = () => (r() + r() + r() - 1.5) * 2;
  for (let i = 0; i < d.length; i += 4) {
    const l = g() * sigma;
    d[i] = d[i]! + l + g() * sigma * chroma;
    d[i + 1] = d[i + 1]! + l + g() * sigma * chroma;
    d[i + 2] = d[i + 2]! + l + g() * sigma * chroma;
  }
  ctx.putImageData(img, 0, 0);
}

export interface ConditionRender {
  condition: string;
  severity: number;
  boxes: readonly Box[];
  fullWidth: number;
  seed: string;
}

/** Applies a benchmark stress condition to `base` and returns the JPEG blob. */
export async function renderCondition(base: Blob, o: ConditionRender): Promise<Blob> {
  const bmp = await createImageBitmap(base);
  const W = bmp.width;
  const H = bmp.height;
  const { canvas, ctx } = makeCanvas(W, H);
  const s = clamp(o.severity, 1, 5);
  const k = W / o.fullWidth;
  const short = Math.min(W, H);
  const seed = hash(`${o.seed}:${o.condition}:${s}`);
  let quality = 0.95;
  const drawFiltered = (filter: string) => {
    ctx.filter = filter;
    ctx.drawImage(bmp, 0, 0);
    ctx.filter = 'none';
  };
  switch (o.condition) {
    case 'low_light':
      drawFiltered(`brightness(${1 - 0.16 * s}) contrast(${1 - 0.05 * s}) saturate(${1 - 0.1 * s})`);
      addNoise(ctx, W, H, 2 + 1.6 * s, seed, 0.6);
      break;
    case 'overexposure':
      drawFiltered(`brightness(${1 + 0.24 * s}) contrast(${1 - 0.07 * s}) saturate(${1 - 0.1 * s})`);
      break;
    case 'low_contrast':
      drawFiltered(`contrast(${1 - 0.16 * s}) saturate(${1 - 0.08 * s})`);
      break;
    case 'defocus':
      drawFiltered(`blur(${(0.0045 * s * short).toFixed(2)}px)`);
      break;
    case 'motion_blur': {
      const len = 0.012 * s * W;
      for (let i = 0; i < 14; i++) {
        ctx.globalAlpha = 1 / (i + 1);
        ctx.drawImage(bmp, -len / 2 + (len * i) / 13, 0);
      }
      ctx.globalAlpha = 1;
      break;
    }
    case 'sensor_noise':
      ctx.drawImage(bmp, 0, 0);
      addNoise(ctx, W, H, 5 * s, seed);
      break;
    case 'haze':
      drawFiltered(`blur(${(0.0008 * s * short).toFixed(2)}px) contrast(${1 - 0.06 * s})`);
      ctx.fillStyle = `rgba(206, 212, 214, ${0.135 * s})`;
      ctx.fillRect(0, 0, W, H);
      break;
    case 'color_cast':
      ctx.drawImage(bmp, 0, 0);
      ctx.globalCompositeOperation = 'multiply';
      ctx.fillStyle = `rgb(${Math.round(255 - 30 * s)}, ${Math.round(255 - 4 * s)}, ${Math.round(255 - 34 * s)})`;
      ctx.fillRect(0, 0, W, H);
      ctx.globalCompositeOperation = 'source-over';
      ctx.fillStyle = `rgba(52, 120, 64, ${0.045 * s})`;
      ctx.fillRect(0, 0, W, H);
      break;
    case 'jpeg':
      ctx.drawImage(bmp, 0, 0);
      quality = [0.32, 0.18, 0.1, 0.05, 0.02][s - 1]!;
      break;
    case 'low_resolution': {
      const f = 1 / (1 + 0.75 * s);
      const small = makeCanvas(Math.max(1, Math.round(W * f)), Math.max(1, Math.round(H * f)));
      small.ctx.drawImage(bmp, 0, 0, small.canvas.width, small.canvas.height);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(small.canvas, 0, 0, W, H);
      ctx.imageSmoothingEnabled = true;
      break;
    }
    case 'distance': {
      const f = distanceScale(s);
      ctx.filter = `blur(${(0.02 * short).toFixed(1)}px) brightness(0.82) saturate(0.8)`;
      ctx.drawImage(bmp, -W * 0.05, -H * 0.05, W * 1.1, H * 1.1);
      ctx.filter = 'none';
      ctx.drawImage(bmp, (W * (1 - f)) / 2, (H * (1 - f)) / 2, W * f, H * f);
      break;
    }
    case 'occlusion': {
      ctx.drawImage(bmp, 0, 0);
      const r = rng(seed);
      for (const p of occlusionPatches(o.boxes, s, o.seed)) {
        const [x, y, w, h] = [p.x * k, p.y * k, p.w * k, p.h * k];
        ctx.save();
        ctx.shadowColor = 'rgba(0,0,0,0.45)';
        ctx.shadowBlur = Math.min(w, h) * 0.25;
        ctx.shadowOffsetY = Math.min(w, h) * 0.06;
        if (p.round) {
          const g = ctx.createLinearGradient(x, y, x + w, y + h);
          g.addColorStop(0, 'hsl(118 34% 38%)');
          g.addColorStop(1, 'hsl(128 40% 20%)');
          ctx.fillStyle = g;
          ctx.beginPath();
          ctx.ellipse(x + w / 2, y + h / 2, w / 2, h / 2, (r() - 0.5) * 0.6, 0, Math.PI * 2);
        } else {
          ctx.fillStyle = `hsl(28 ${12 + r() * 10}% ${26 + r() * 12}%)`;
          ctx.beginPath();
          ctx.roundRect(x, y, w, h, Math.min(w, h) * 0.18);
        }
        ctx.fill();
        ctx.restore();
      }
      break;
    }
    default:
      ctx.drawImage(bmp, 0, 0);
  }
  bmp.close();
  return encodeJpeg(canvas, quality);
}
