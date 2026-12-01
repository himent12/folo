// View-state, DOM focus/scroll, filter-export, and detection grouping helpers for Playground.
import type { Model, Prediction } from '$lib/api/types';
import { archFamily, archScaleRank } from '$lib/arch';
import { inferenceShortTag } from '$lib/inference/browser';
import { hasPerClassConf, perClassConfForExport } from './perClassConf';
import { BACKEND_NAME, DEFAULTS } from './predict';
import type { Source } from './source';

export type Det = Prediction['boxes'][number];

export interface ConfidenceSummary {
  count: number;
  min: number;
  median: number;
  max: number;
  mean: number;
  high: number;
  mid: number;
  low: number;
}

/** Model sizes, smallest first: a smaller model of the same classes may fit where this one does not. */
export const ARCH_ORDER = ['folo-n', 'folo-s', 'folo-m', 'folo-l', 'folo-x'];

/** Finds a smaller model with the same class list when the current model runs out of GPU memory. */
export function smallerModelOf(model: Model | null, ranked: readonly Model[]): Model | null {
  if (!model) return null;
  const wantRank = archScaleRank(model.arch);
  if (wantRank <= 0) return null;
  const wantFamily = archFamily(model.arch);
  const classesKey = model.classes.join('|');
  const candidates = ranked.filter((x) => {
    const r = archScaleRank(x.arch);
    return x.id !== model.id && r >= 0 && r < wantRank && x.classes.join('|') === classesKey;
  });
  return candidates.find((x) => archFamily(x.arch) === wantFamily) ?? candidates[0] ?? null;
}

/** Label for where the latest prediction ran ("server", "browser · WebGPU", or with active SAHI/TTA tag). */
export function whereLabel(pred: Prediction | null): string {
  const base = pred?.backend ? `browser · ${BACKEND_NAME[pred.backend]}` : 'server';
  const tag = inferenceShortTag(pred?.inference);
  return tag ? `${base} · ${tag}` : base;
}

/** Label for the device that ran the latest prediction. */
export function deviceLabel(pred: Prediction | null, adapter?: string | null): string {
  if (!pred) return '';
  return pred.backend ? `${BACKEND_NAME[pred.backend]}${pred.backend === 'webgpu' && adapter ? ` · ${adapter}` : ''}` : (pred.device ?? '');
}

/** Pixel dimensions of the active image, preferring the prediction payload when available. */
export function sourceDims(pred: Prediction | null, source: Source | null): { width: number; height: number } | null {
  if (pred) return pred.image;
  if (source?.kind === 'file') return { width: source.width, height: source.height };
  return source?.kind === 'dataset' ? { width: source.img.width, height: source.img.height } : null;
}

export const sourceFullName = (source: Source | null): string =>
  !source ? '' : source.kind === 'file' ? source.name : `${source.ds.name} / ${source.img.file}`;

export const sourceShortName = (source: Source | null): string =>
  !source ? '' : source.kind === 'file' ? source.name : (source.img.file.split('/').pop() ?? source.img.file);

export const visibleClasses = (classes: readonly string[], hidden: ReadonlySet<number>): Set<number> | null =>
  hidden.size ? new Set(classes.map((_, i) => i).filter((i) => !hidden.has(i))) : null;

export const visibleRows = (kept: readonly Det[], hidden: ReadonlySet<number>): { b: Det; i: number }[] =>
  kept.map((b, i) => ({ b, i })).filter((r) => !hidden.has(r.b.class));

export function classCounts(kept: readonly Det[]): [number, number][] {
  const m = new Map<number, number>();
  for (const b of kept) m.set(b.class, (m.get(b.class) ?? 0) + 1);
  return [...m.entries()].sort((a, b) => b[1] - a[1] || a[0] - b[0]);
}

export function detectionIndex(det: Det | null, kept: readonly Det[], hidden: ReadonlySet<number>): number | null {
  const i = det && !hidden.has(det.class) ? kept.indexOf(det) : -1;
  return i < 0 ? null : i;
}

export function nextRowIndex(key: string, current: number, length: number): number | null {
  if (length <= 0) return null;
  const to = key === 'ArrowDown' ? current + 1 : key === 'ArrowUp' ? current - 1 : key === 'Home' ? 0 : key === 'End' ? length - 1 : null;
  return to === null ? null : Math.max(0, Math.min(length - 1, to));
}

export function scrollRowIntoView(row: HTMLTableRowElement | null, narrow: boolean): void {
  if (!row) return;
  if (!narrow) return row.scrollIntoView({ block: 'nearest' });
  const box = row.closest<HTMLElement>('.scroll');
  if (!box) return;
  const head = box.querySelector('thead')?.offsetHeight ?? 0;
  if (row.offsetTop - head < box.scrollTop) box.scrollTop = row.offsetTop - head;
  else if (row.offsetTop + row.offsetHeight > box.scrollTop + box.clientHeight) box.scrollTop = row.offsetTop + row.offsetHeight - box.clientHeight;
}

export const areDefaultThresholds = (
  conf: number,
  iou: number,
  maxDet: number,
  o2o: boolean,
  perClassConf?: Readonly<Record<number, number>> | null,
): boolean => conf === DEFAULTS.conf && (o2o || iou === DEFAULTS.iou) && maxDet === DEFAULTS.maxDet && !hasPerClassConf(perClassConf);

/** Computes live confidence distribution stats for currently visible detections, or null when empty. */
export function confidenceSummary(rows: readonly { b: Pick<Det, 'score'> }[]): ConfidenceSummary | null {
  const count = rows.length;
  if (!count) return null;
  const scores = rows.map((r) => r.b.score).sort((a, b) => a - b);
  let sum = 0;
  let high = 0;
  let mid = 0;
  let low = 0;
  for (const s of scores) {
    sum += s;
    if (s >= 0.75) high++;
    else if (s >= 0.5) mid++;
    else low++;
  }
  const midIdx = Math.floor(count / 2);
  return {
    count,
    min: scores[0]!,
    median: count % 2 === 1 ? scores[midIdx]! : (scores[midIdx - 1]! + scores[midIdx]!) / 2,
    max: scores[count - 1]!,
    mean: sum / count,
    high,
    mid,
    low,
  };
}

/** Shared serialized filter object for single, compare, and batch JSON exports. */
export function exportFilterJson(filter: {
  conf: number;
  iou: number;
  maxDet: number;
  o2o: boolean;
  hiddenClasses?: readonly string[];
  perClassConf?: Readonly<Record<number, number>> | null;
}) {
  const perClass = perClassConfForExport(filter.perClassConf);
  return {
    ...(filter.o2o ? { conf: filter.conf, max_det: filter.maxDet } : { conf: filter.conf, iou: filter.iou, max_det: filter.maxDet }),
    ...(perClass ? { per_class_conf: perClass } : {}),
    ...(filter.hiddenClasses?.length ? { hidden_classes: [...filter.hiddenClasses] } : {}),
  };
}

/** Structured payload shown in the Playground's JSON tab and copied via Copy JSON. */
export function predictionJson(
  pred: Prediction | null,
  hasResult: boolean,
  kept: readonly Det[],
  filter: Parameters<typeof exportFilterJson>[0],
) {
  if (!pred || !hasResult) return null;
  return {
    model_id: pred.model_id,
    image: pred.image,
    boxes: kept.map((b) => ({
      ...(b.track_id !== undefined ? { track_id: b.track_id } : {}),
      class: b.class,
      name: b.name,
      score: b.score,
      x1: b.x1,
      y1: b.y1,
      x2: b.x2,
      y2: b.y2,
    })),
    timing: pred.timing,
    device: pred.device,
    ...(pred.inference ? { inference: pred.inference } : {}),
    filter: exportFilterJson(filter),
  };
}

/** The notice strip's heading (`.n-title` or ErrorState's `.title`). */
export const noticeHeading = (strip: HTMLElement): HTMLElement | null => strip.querySelector<HTMLElement>('.n-title, .title');

/** Focuses the notice heading without scrolling; scrolls into view only when fully off screen. */
export function focusNotice(strip: HTMLElement): HTMLElement | null {
  const h = noticeHeading(strip);
  if (!h) return null;
  h.tabIndex = -1;
  h.focus({ preventScroll: true });
  const r = h.getBoundingClientRect();
  if (r.height > 0 && (r.top >= window.innerHeight || r.bottom <= 0)) h.scrollIntoView?.({ block: 'nearest' });
  return h;
}

/** Focuses and holds focus on the notice heading while the strip stays mounted. Returns cleanup. */
export function holdNoticeFocus(strip: HTMLElement): () => void {
  let target = focusNotice(strip);
  const observer = new MutationObserver(() => {
    const a = document.activeElement;
    if (!strip.isConnected || (a !== null && a !== document.body && a.isConnected)) return;
    const h = noticeHeading(strip);
    if (!h) return;
    target = h;
    h.tabIndex = -1;
    h.focus({ preventScroll: true });
  });
  observer.observe(strip, { childList: true, subtree: true });
  const onFocus = (e: FocusEvent) => { if (e.target !== target) stop(); };
  document.addEventListener('focusin', onFocus);
  function stop() {
    observer.disconnect();
    document.removeEventListener('focusin', onFocus);
  }
  return stop;
}
