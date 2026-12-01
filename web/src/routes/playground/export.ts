// Playground annotated PNG, structured JSON, and ByteTrack trajectory export helpers (Single & Compare A/B).
import type { DatasetImage as Img } from '$lib/api/types';
import type { ViewBox } from '$lib/detect/DetectionView';
import { classChipText, classColor, classHalo } from '$lib/design/tokens';
import { ms } from '$lib/format';
import { downloadBlob as downloadBlobShared, downloadText, exportTableCsv, exportTableJson, safeFilename, toJson } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import type { CompareViewMode } from './compare';
import { imageBlob, type Source } from './source';
import { buildTrackExportCsvRows, formatBoxChipText, TRACK_CSV_HEADERS, type TrackExportPayload, type TrackObservation, type TrackTrail } from './tracking';

export interface AnnotatedLayer { boxes: readonly ViewBox[]; truth?: readonly ViewBox[]; trails?: readonly TrackTrail[]; classes: readonly string[]; labels: boolean; scores: boolean; caption?: string }
export interface ExportSinglePngOptions { source: Source; src: string | null; width: number; height: number; layer: AnnotatedLayer; filenameBase: string }
export interface ExportComparePngOptions { source: Source; src: string | null; width: number; height: number; view: CompareViewMode; splitPct: number; layerA: AnnotatedLayer; layerB: AnnotatedLayer; filenameBase: string }

const EXPORT_KEY = 'playground-export';
const canvasFont = (weight: number, sizePx: number) => `${weight} ${Math.max(12, Math.round(sizePx))}px ui-sans-serif, system-ui, -apple-system, sans-serif`;
const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

export function exportFilename(base: string, ext: 'png' | 'json'): string {
  const jsonName = safeFilename(base, 'json');
  return ext === 'json' ? jsonName : `${jsonName.slice(0, -5)}.png`;
}

export const downloadBlob = (blob: Blob, filename: string): boolean => downloadBlobShared(blob, filename, EXPORT_KEY, 'Export failed');

export function exportDetectionsJson(filenameBase: string, payload: unknown): boolean {
  if (!payload) return false;
  let content: string;
  try { content = toJson(payload); } catch (err) {
    toast.error(err instanceof Error ? err : new Error('Could not serialize export JSON.'), 'Export failed', { key: EXPORT_KEY });
    return false;
  }
  return downloadText(content, exportFilename(filenameBase, 'json'), 'application/json;charset=utf-8', EXPORT_KEY);
}

function finishTrackExport(ok: boolean, title: string, observations: readonly TrackObservation[], unit: string): boolean {
  if (ok) {
    const u = new Set(observations.map((o) => o.track_id)).size;
    toast.success(title, `${plural(u, 'unique track')} · ${plural(observations.length, unit)}.`, undefined, { key: EXPORT_KEY });
  }
  return ok;
}

export const exportTracksJson = (filenameBase: string, payload: TrackExportPayload): boolean =>
  payload.observations.length > 0 && finishTrackExport(exportTableJson(filenameBase, payload, EXPORT_KEY), 'Tracks JSON exported', payload.observations, 'observation');

export const exportTracksCsv = (filenameBase: string, observations: readonly TrackObservation[]): boolean =>
  observations.length > 0 && finishTrackExport(exportTableCsv(filenameBase, TRACK_CSV_HEADERS, buildTrackExportCsvRows(observations), EXPORT_KEY), 'Tracks CSV exported', observations, 'row');

export function drawAnnotations(ctx: CanvasRenderingContext2D, layer: AnnotatedLayer, bounds: { ox: number; oy: number; width: number; height: number }): void {
  const { ox, oy, width, height } = bounds;
  const scale = Math.max(1, Math.min(width, height) / 640);
  const strokeW = Math.max(2, Math.round(2 * scale)), haloW = strokeW + Math.max(2, Math.round(2 * scale));
  const fontPx = Math.max(12, Math.round(12 * scale)), padX = Math.max(5, Math.round(5 * scale)), chipH = Math.round(fontPx * 1.45);

  ctx.save();
  ctx.beginPath();
  ctx.rect(ox, oy, width, height);
  ctx.clip();

  if (layer.truth?.length) {
    ctx.save();
    ctx.setLineDash([Math.max(4, Math.round(5 * scale)), Math.max(3, Math.round(4 * scale))]);
    ctx.lineWidth = Math.max(2, Math.round(1.5 * scale));
    for (const b of layer.truth) {
      ctx.strokeStyle = classColor(b.class);
      ctx.strokeRect(ox + b.x1, oy + b.y1, Math.max(1, b.x2 - b.x1), Math.max(1, b.y2 - b.y1));
    }
    ctx.restore();
  }

  if (layer.trails?.length) {
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    for (const trail of layer.trails) {
      const pts = trail.points;
      if (pts.length < 2) continue;
      const color = classColor(trail.class);
      for (let i = 1; i < pts.length; i++) {
        ctx.globalAlpha = 0.2 + 0.65 * (i / (pts.length - 1));
        ctx.beginPath();
        ctx.moveTo(ox + pts[i - 1]!.x, oy + pts[i - 1]!.y);
        ctx.lineTo(ox + pts[i]!.x, oy + pts[i]!.y);
        ctx.lineWidth = haloW; ctx.strokeStyle = classHalo; ctx.stroke();
        ctx.lineWidth = Math.max(1.5, strokeW * 0.9); ctx.strokeStyle = color; ctx.stroke();
      }
      const head = pts[pts.length - 1]!;
      ctx.globalAlpha = 0.95;
      ctx.beginPath();
      ctx.arc(ox + head.x, oy + head.y, Math.max(2.5, strokeW * 1.25), 0, Math.PI * 2);
      ctx.fillStyle = color; ctx.fill();
    }
    ctx.restore();
  }

  for (const b of layer.boxes) {
    const x = ox + b.x1, y = oy + b.y1, bw = Math.max(1, b.x2 - b.x1), bh = Math.max(1, b.y2 - b.y1);
    ctx.lineWidth = haloW; ctx.strokeStyle = classHalo; ctx.strokeRect(x, y, bw, bh);
    ctx.lineWidth = strokeW; ctx.strokeStyle = classColor(b.class); ctx.strokeRect(x, y, bw, bh);
  }

  if (layer.labels) {
    ctx.font = canvasFont(600, fontPx);
    ctx.textBaseline = 'middle';
    const placed: { x: number; y: number; w: number; h: number }[] = [];
    for (const b of layer.boxes) {
      const text = formatBoxChipText(b, layer.classes, layer.scores);
      const cw = Math.ceil(ctx.measureText(text).width + padX * 2);
      const cx = Math.max(ox + 2, Math.min(ox + width - cw - 2, ox + b.x1));
      let cy = oy + b.y1 - chipH - 2;
      if (cy < oy + 2) cy = Math.min(oy + height - chipH - 2, oy + b.y1 + 2);
      for (let tries = 0; tries < 4; tries++) {
        const hit = placed.find((r) => cx < r.x + r.w + 2 && cx + cw + 2 > r.x && cy < r.y + r.h + 2 && cy + chipH + 2 > r.y);
        if (!hit || hit.y + hit.h + 2 + chipH > oy + height - 2) break;
        cy = hit.y + hit.h + 2;
      }
      placed.push({ x: cx, y: cy, w: cw, h: chipH });
      ctx.fillStyle = classHalo; ctx.fillRect(cx - 1, cy - 1, cw + 2, chipH + 2);
      ctx.fillStyle = classColor(b.class); ctx.fillRect(cx, cy, cw, chipH);
      ctx.fillStyle = classChipText; ctx.fillText(text, cx + padX, cy + chipH / 2 + 0.5);
    }
  }
  ctx.restore();
}

function drawBadge(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, align: 'left' | 'right', scale: number, maxWidth: number): void {
  const fontPx = Math.max(12, Math.round(13 * scale)), padX = Math.max(8, Math.round(10 * scale)), h = Math.round(fontPx * 1.8);
  ctx.save();
  ctx.font = canvasFont(600, fontPx);
  ctx.textBaseline = 'middle';
  const availText = Math.max(16, maxWidth - padX * 2);
  let label = text;
  if (ctx.measureText(label).width > availText) {
    while (label.length > 1 && ctx.measureText(`${label}…`).width > availText) label = label.slice(0, -1);
    label = `${label}…`;
  }
  const w = Math.min(maxWidth, Math.ceil(ctx.measureText(label).width + padX * 2)), left = align === 'right' ? x - w : x;
  ctx.fillStyle = 'rgba(10, 12, 16, 0.86)'; ctx.fillRect(left, y, w, h);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.22)'; ctx.lineWidth = Math.max(1, Math.round(scale)); ctx.strokeRect(left, y, w, h);
  ctx.fillStyle = '#EDEFF2'; ctx.fillText(label, left + padX, y + h / 2 + 0.5, availText);
  ctx.restore();
}

async function loadDrawable(source: Source, src: string | null): Promise<{ img: CanvasImageSource; width: number; height: number; close: () => void }> {
  if (typeof createImageBitmap === 'function') {
    try {
      const bmp = await createImageBitmap(await imageBlob(source, new AbortController().signal));
      return { img: bmp, width: bmp.width, height: bmp.height, close: () => bmp.close() };
    } catch { /* fall back to HTMLImageElement */ }
  }
  if (!src) throw new Error('Image is not loaded yet.');
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = 'anonymous';
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Could not decode image for PNG export.'));
    el.src = src;
  });
  return { img, width: img.naturalWidth || img.width, height: img.naturalHeight || img.height, close: () => {} };
}

async function renderAndDownloadPng(
  source: Source, src: string | null, width: number, height: number, filenameBase: string,
  render: (ctx: CanvasRenderingContext2D, canvas: HTMLCanvasElement, img: CanvasImageSource, w: number, h: number) => void,
): Promise<boolean> {
  const loaded = await loadDrawable(source, src);
  try {
    const canvas = document.createElement('canvas'), ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D canvas is unavailable in this browser.');
    render(ctx, canvas, loaded.img, width || loaded.width, height || loaded.height);
    const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('PNG encoding failed.'))), 'image/png'));
    return downloadBlob(blob, exportFilename(filenameBase, 'png'));
  } finally { loaded.close(); }
}

export function compareBadgeText(side: 'A' | 'B', modelName: string, count: number | null, totalMs: number | null): string {
  if (count === null) return `${side} · ${modelName} · unavailable`;
  const det = `${count} ${count === 1 ? 'det' : 'dets'}`;
  return totalMs !== null ? `${side} · ${modelName} · ${det} · ${ms(totalMs)}` : `${side} · ${modelName} · ${det}`;
}

export const visibleTruthBoxes = (truthBoxes: readonly Img['boxes'][number][], truthOnly: ReadonlySet<number> | null): Img['boxes'][number][] =>
  truthOnly ? truthBoxes.filter((b) => truthOnly.has(b.class)) : [...truthBoxes];

export const exportSinglePng = (opts: ExportSinglePngOptions): Promise<boolean> =>
  renderAndDownloadPng(opts.source, opts.src, opts.width, opts.height, opts.filenameBase, (ctx, canvas, img, w, h) => {
    canvas.width = w; canvas.height = h;
    ctx.drawImage(img, 0, 0, w, h);
    drawAnnotations(ctx, opts.layer, { ox: 0, oy: 0, width: w, height: h });
  });

export const exportComparePng = (opts: ExportComparePngOptions): Promise<boolean> =>
  renderAndDownloadPng(opts.source, opts.src, opts.width, opts.height, opts.filenameBase, (ctx, canvas, img, w, h) => {
    const scale = Math.max(1, Math.min(w, h) / 640);
    if (opts.view === 'side-by-side') {
      const gap = Math.max(4, Math.round(4 * scale)), headH = Math.max(28, Math.round(32 * scale)), pad = Math.max(10, Math.round(12 * scale));
      canvas.width = w * 2 + gap; canvas.height = h + headH;
      ctx.fillStyle = '#0E1013'; ctx.fillRect(0, 0, canvas.width, canvas.height);
      for (const [ox, layer] of [[0, opts.layerA], [w + gap, opts.layerB]] as const) {
        ctx.drawImage(img, ox, headH, w, h);
        drawAnnotations(ctx, layer, { ox, oy: headH, width: w, height: h });
      }
      ctx.font = canvasFont(600, Math.max(12, Math.round(13 * scale)));
      ctx.textBaseline = 'middle'; ctx.fillStyle = '#EDEFF2';
      if (opts.layerA.caption) ctx.fillText(opts.layerA.caption, pad, headH / 2 + 0.5, w - pad * 2);
      if (opts.layerB.caption) ctx.fillText(opts.layerB.caption, w + gap + pad, headH / 2 + 0.5, w - pad * 2);
      return;
    }
    const cutX = Math.round((w * Math.max(0, Math.min(100, opts.splitPct))) / 100);
    canvas.width = w; canvas.height = h;
    for (const [x, rw, layer] of [[cutX, w - cutX, opts.layerB], [0, cutX, opts.layerA]] as const) {
      ctx.save(); ctx.beginPath(); ctx.rect(x, 0, rw, h); ctx.clip();
      ctx.drawImage(img, 0, 0, w, h);
      drawAnnotations(ctx, layer, { ox: 0, oy: 0, width: w, height: h });
      ctx.restore();
    }
    const lineW = Math.max(2, Math.round(2 * scale)), inset = Math.max(4, Math.round(10 * scale)), availHalf = Math.floor((w - inset * 3) / 2);
    ctx.fillStyle = '#C5F82A'; ctx.fillRect(Math.max(0, cutX - Math.floor(lineW / 2)), 0, lineW, h);
    if (availHalf >= 64) {
      if (opts.layerA.caption) drawBadge(ctx, opts.layerA.caption, inset, inset, 'left', scale, availHalf);
      if (opts.layerB.caption) drawBadge(ctx, opts.layerB.caption, w - inset, inset, 'right', scale, availHalf);
    } else if (w >= 96) {
      const fullW = Math.max(32, w - inset * 2), pillH = Math.round(Math.max(12, Math.round(13 * scale)) * 1.8);
      if (opts.layerA.caption) drawBadge(ctx, opts.layerA.caption, inset, inset, 'left', scale, fullW);
      if (opts.layerB.caption) drawBadge(ctx, opts.layerB.caption, inset, inset + pillH + 4, 'left', scale, fullW);
    }
  });
