// Dataset health checks, class/quality insights, histogram labels, and shared swatch/path helpers.
import type { Dataset, DatasetStats, Histogram, IssueCounts, IssueKind, IssueSeverity, Split } from '$lib/api/types';
import { classInk, classStroke } from '$lib/design/classInk';
import { TRAINED_ON } from '$lib/evaluated';
import { count, num } from '$lib/format';

export type Severity = 'danger' | 'warning' | 'info' | 'ok';
export type InsightTone = 'danger' | 'warning' | 'ok';

export interface HealthItem {
  id: string;
  severity: Severity;
  title: string;
  short: string;
  tiny: string;
  detail: string;
  action?: { label: string; path: string };
  issues?: IssueSeverity;
  kinds?: IssueKind[];
  files?: number;
}

export interface ClassStat {
  cls: number;
  name: string;
  count: number;
  sharePct: number;
}

export interface SplitShare {
  split: Split;
  count: number;
  pct: number;
}

export interface DatasetInsightsData {
  totalImages: number;
  totalBoxes: number;
  boxesPerImage: number | null;
  presentClasses: ClassStat[];
  missingClasses: { cls: number; name: string }[];
  mostCommon: ClassStat | null;
  rarest: ClassStat | null;
  underrepresented: ClassStat[];
  imbalanceRatio: number | null;
  imbalanced: boolean;
  balanceTone: InsightTone;
  emptyImages: number;
  emptyPct: number;
  emptyWarn: boolean;
  brokenLabels: number;
  imageErrors: number;
  tinyBoxPct: number;
  tinyWarn: boolean;
  checkErrors: number;
  checkWarnings: number;
  duplicateImages: number;
  duplicateLabels: number;
  otherCheckWarnings: number;
  qualityTone: InsightTone;
  splits: SplitShare[];
  noVal: boolean;
  noTrain: boolean;
}

export const TINY_IMGSZ = 960;
export const IMBALANCE_WARN = 5;
export const TINY_SIZE = 0.05;
export const TINY_WARN = 0.1;
export const EMPTY_WARN = 0.1;
export const FEW_BOXES = 100;

const SPLITS: readonly Split[] = ['train', 'val', 'test'];
const RANK: Record<Severity, number> = { danger: 0, warning: 1, ok: 2, info: 3 };
const int = (x: number) => Math.round(x).toLocaleString('en-US');
const plural = (n: number, one: string, many = `${one}s`) => `${int(n)} ${n === 1 ? one : many}`;
const share = (x: number) => `${(x * 100).toFixed(x < 0.1 ? 1 : 0)}%`;

/** Basename of an image path. */
export const stem = (f: string) => f.split('/').pop() ?? f;

/** Inline swatch style for class `i` (absent classes use a 40% fill with a 1px stroke outline). */
export function swatchStyle(i: number, absent: boolean): string {
  return absent
    ? `background: color-mix(in srgb, ${classInk(i)} 40%, transparent); box-shadow: inset 0 0 0 1px ${classStroke(i)}`
    : `background: ${classInk(i)}`;
}

/** Count of non-`ok` health findings. */
export const findingCount = (items: readonly HealthItem[]) => items.filter((h) => h.severity !== 'ok').length;

/** Formats a positive finding count ("4 findings"), or undefined when zero. */
export const findingLabel = (n: number): string | undefined => (n > 0 ? plural(n, 'finding') : undefined);

/** Total images across train, val, and test splits. */
export const imageCount = (d: Pick<Dataset, 'splits'>) => d.splits.train + d.splits.val + d.splits.test;

/** Explains why a dataset cannot train (no train images), or null when trainable. */
export function noTraining(d: Pick<Dataset, 'splits'>): { reason: string; where: string } | null {
  if (d.splits.train > 0) return null;
  const n = imageCount(d);
  const parts = (['val', 'test'] as const).filter((s) => d.splits[s] > 0);
  const where =
    n === 0
      ? 'it has no images'
      : parts.length === 1
        ? `${n === 1 ? 'its 1 image is' : `all ${num(n)} images are`} in the ${parts[0]} split`
        : `its ${num(n)} images are in the val and test splits`;
  return { reason: 'No training images in this dataset', where };
}

/** Fraction of histogram mass in bins whose upper edge is at or below `limit`. */
export function shareBelow(h: Histogram, limit: number): number {
  let below = 0;
  let total = 0;
  h.counts.forEach((c, i) => {
    total += c;
    if ((h.edges[i + 1] ?? Infinity) <= limit + 1e-12) below += c;
  });
  return total ? below / total : 0;
}

/** Health findings ordered most severe first; includes a single `ok` item when no danger/warning findings exist. */
export function healthChecks(d: Dataset, s: DatasetStats, counts?: IssueCounts): HealthItem[] {
  const out: HealthItem[] = [];
  const images = imageCount(d);
  const id = encodeURIComponent(d.id);
  const showClass = (i: number) => ({ label: `Show ${d.classes[i] ?? `class ${i}`} images`, path: `/datasets/${id}?class=${i}` });

  if (s.broken_labels > 0) {
    out.push({
      id: 'broken', severity: 'danger',
      title: `${int(s.broken_labels)} broken ${s.broken_labels === 1 ? 'label' : 'labels'}`,
      short: `${int(s.broken_labels)} broken ${s.broken_labels === 1 ? 'label' : 'labels'}`,
      tiny: `${int(s.broken_labels)} broken`,
      detail: 'These labels could not be parsed, so training leaves them out (a broken label file leaves out its whole image). Fix or delete them: this page updates by itself when the files change.',
      issues: 'error', kinds: ['broken_label', 'class_overflow', 'out_of_range_box'], files: s.broken_labels,
    });
    const other = counts ? (counts.by_kind.corrupt_image ?? 0) + (counts.by_kind.missing_image ?? 0) : 0;
    if (other > 0) {
      out.push({
        id: 'check-errors', severity: 'danger',
        title: `${int(other)} unreadable or missing ${other === 1 ? 'image' : 'images'}`,
        short: `${int(other)} unreadable ${other === 1 ? 'image' : 'images'}`,
        tiny: `${int(other)} unreadable`,
        detail: 'Images that cannot be read are left out of training. Fix or remove them: this page updates by itself.',
        issues: 'error', kinds: ['corrupt_image', 'missing_image'], files: other,
      });
    }
  } else if (counts && counts.error > 0) {
    out.push({
      id: 'check-errors', severity: 'danger',
      title: `${int(counts.error)} file ${counts.error === 1 ? 'error' : 'errors'} from the dataset check`,
      short: `${int(counts.error)} file ${counts.error === 1 ? 'error' : 'errors'}`,
      tiny: plural(counts.error, 'error'),
      detail: 'Images that cannot be read and labels that cannot be parsed are left out of training. Fix or remove them.',
      issues: 'error', files: counts.error,
    });
  }

  if (counts && counts.warning > 0) {
    out.push({
      id: 'check-warnings', severity: 'warning',
      title: `${plural(counts.warning, 'warning')} from the dataset check`,
      short: `${int(counts.warning)} check ${counts.warning === 1 ? 'warning' : 'warnings'}`,
      tiny: plural(counts.warning, 'warning'),
      detail: 'Training still uses these files: boxes past the image edge, duplicate labels or images. Each says what a cleanup would do.',
      issues: 'warning', files: counts.warning,
    });
  }

  const missing = d.classes.filter((_, i) => (s.class_counts[i] ?? 0) === 0);
  if (missing.length) {
    const clsWord = missing.length === 1 ? 'class' : 'classes';
    out.push({
      id: 'missing', severity: 'danger',
      title: `${missing.length === 1 ? 'Class' : 'Classes'} without boxes: ${missing.join(', ')}`,
      short: `${missing.length} ${clsWord} without boxes`,
      tiny: `${missing.length} ${clsWord} unboxed`,
      detail: 'The model can never learn a class it has not seen. Label some examples or remove the class.',
    });
  }

  const present = s.class_counts.map((c, i) => ({ c, i })).filter((x) => x.c > 0);
  if (present.length >= 2) {
    const hi = present.reduce((a, b) => (b.c > a.c ? b : a));
    const lo = present.reduce((a, b) => (b.c < a.c ? b : a));
    const ratio = Math.round((hi.c / lo.c) * 10) / 10;
    if (ratio > IMBALANCE_WARN) {
      out.push({
        id: 'imbalance', severity: 'warning',
        title: `Class imbalance ${ratio.toFixed(1)}×`,
        short: `${ratio.toFixed(1)}× class imbalance`,
        tiny: `${ratio.toFixed(1)}× imbalance`,
        detail: `${d.classes[hi.i]} has ${int(hi.c)} boxes, ${d.classes[lo.i]} only ${int(lo.c)}. Rare classes usually score lower; add examples or oversample them.`,
        action: showClass(lo.i),
      });
    }
  }

  const few = present.filter((x) => x.c < FEW_BOXES);
  if (few.length) {
    const clsWord = few.length === 1 ? 'class' : 'classes';
    out.push({
      id: 'few', severity: 'warning',
      title: `${few.length === 1 ? 'A class has' : `${few.length} classes have`} fewer than ${FEW_BOXES} boxes`,
      short: `${few.length} ${clsWord} under ${FEW_BOXES} boxes`,
      tiny: `${few.length} rare ${clsWord}`,
      detail: `${few.map((x) => `${d.classes[x.i]} (${int(x.c)})`).join(', ')}. Aim for a few hundred boxes per class or more.`,
      ...(few.length === 1 ? { action: showClass(few[0]!.i) } : {}),
    });
  }

  const tiny = shareBelow(s.box_size_hist, TINY_SIZE);
  if (tiny > TINY_WARN) {
    out.push({
      id: 'tiny', severity: 'warning',
      title: `${share(tiny)} of boxes are tiny`,
      short: `${share(tiny)} tiny boxes`,
      tiny: `${share(tiny)} tiny`,
      detail: 'They are under 5% of the image side (about 32 px at 640). Train at a larger image size or tile large images.',
      action: { label: `Train at ${TINY_IMGSZ} px`, path: `/runs/new?dataset=${id}&imgsz=${TINY_IMGSZ}` },
    });
  }

  if (d.splits.val === 0) {
    out.push({
      id: 'no-val', severity: 'warning',
      title: 'No validation split', short: 'no validation split', tiny: 'no val split',
      detail: `Training and evaluation use the training split instead, so mAP is measured ${TRAINED_ON}. Move 10–20% of the images into a val split.`,
    });
  }

  const notes = counts?.info ?? 0;
  if (images > 0 && s.empty_images > 0) {
    const e = s.empty_images / images;
    const emptyText = `${int(s.empty_images)} empty ${s.empty_images === 1 ? 'image' : 'images'} (${share(e)})`;
    out.push({
      id: 'empty', severity: e > EMPTY_WARN ? 'warning' : 'info',
      title: emptyText, short: emptyText, tiny: `${int(s.empty_images)} empty`,
      detail:
        e > EMPTY_WARN
          ? 'Background images reduce false positives, but above ~10% they slow learning. Check that labels were not lost.'
          : 'Images without boxes act as background examples and reduce false positives. Up to ~10% is healthy.',
      ...(notes > 0 ? { issues: 'info' as const, files: notes } : {}),
    });
  } else if (notes > 0) {
    out.push({
      id: 'check-notes', severity: 'info',
      title: `${plural(notes, 'note')} from the dataset check`,
      short: `${int(notes)} check ${notes === 1 ? 'note' : 'notes'}`,
      tiny: plural(notes, 'note'),
      detail: 'Images without boxes. Nothing to fix: they act as background examples.',
      issues: 'info', files: notes,
    });
  }

  if (images > 0 && images < 200) {
    out.push({
      id: 'small', severity: 'info',
      title: `Small dataset (${count(images, 'image')})`,
      short: `only ${count(images, 'image')}`,
      tiny: count(images, 'image'),
      detail: 'Expect overfitting; keep augmentation on and start from pretrained weights.',
    });
  }

  if (!out.some((x) => x.severity === 'danger' || x.severity === 'warning')) {
    out.unshift({
      id: 'ok', severity: 'ok', title: 'No problems found', short: 'no problems found', tiny: 'no problems',
      detail: 'Labels parse, every class is represented and the class balance is within 5×.',
    });
  }

  return out.sort((a, b) => RANK[a.severity] - RANK[b.severity]);
}

/** Computes structured class-balance, annotation-quality, and split insights from dataset metadata. */
export function computeDatasetInsights(dataset: Dataset, stats: DatasetStats, counts?: IssueCounts): DatasetInsightsData {
  const totalImages = imageCount(dataset);
  const totalBoxes = Math.max(0, stats.boxes);
  const boxesPerImage = totalImages > 0 ? totalBoxes / totalImages : null;

  const classTotal = Math.max(dataset.classes.length, stats.class_counts.length);
  const presentClasses: ClassStat[] = [];
  const missingClasses: { cls: number; name: string }[] = [];
  for (let i = 0; i < classTotal; i++) {
    const c = Math.max(0, stats.class_counts[i] ?? 0);
    const name = dataset.classes[i] ?? `class ${i}`;
    if (c > 0) presentClasses.push({ cls: i, name, count: c, sharePct: totalBoxes > 0 ? (c / totalBoxes) * 100 : 0 });
    else if (i < dataset.classes.length) missingClasses.push({ cls: i, name });
  }
  presentClasses.sort((a, b) => b.count - a.count || a.cls - b.cls);
  const mostCommon = presentClasses[0] ?? null;
  const rarest = presentClasses.length >= 2 ? presentClasses.at(-1)! : null;
  const imbalanceRatio = mostCommon && rarest ? Math.round((mostCommon.count / rarest.count) * 10) / 10 : null;
  const imbalanced = imbalanceRatio !== null && imbalanceRatio > IMBALANCE_WARN;
  const underrepresented = presentClasses
    .filter((c) => c.count < FEW_BOXES || (imbalanced && mostCommon !== null && Math.round((mostCommon.count / c.count) * 10) / 10 > IMBALANCE_WARN))
    .sort((a, b) => a.count - b.count || a.cls - b.cls);
  const balanceTone: InsightTone = missingClasses.length > 0
    ? 'danger'
    : imbalanced || underrepresented.length > 0 || (totalBoxes === 0 && dataset.classes.length > 0)
      ? 'warning'
      : 'ok';

  const emptyImages = Math.max(0, stats.empty_images);
  const emptyShare = totalImages > 0 ? emptyImages / totalImages : 0;
  const emptyWarn = totalImages > 0 && emptyShare > EMPTY_WARN;
  const brokenLabels = Math.max(0, stats.broken_labels);
  const imageErrors = counts ? Math.max(0, (counts.by_kind.corrupt_image ?? 0) + (counts.by_kind.missing_image ?? 0)) : 0;
  const tinyShare = shareBelow(stats.box_size_hist, TINY_SIZE);
  const tinyWarn = tinyShare > TINY_WARN;
  const checkErrors = Math.max(0, counts?.error ?? 0);
  const checkWarnings = Math.max(0, counts?.warning ?? 0);
  const duplicateImages = Math.max(0, counts?.by_kind.duplicate_image ?? 0);
  const duplicateLabels = Math.max(0, counts?.by_kind.duplicate_label ?? 0);
  const otherCheckWarnings = Math.max(0, checkWarnings - duplicateImages - duplicateLabels);
  const qualityTone: InsightTone = brokenLabels > 0 || imageErrors > 0 || checkErrors > 0
    ? 'danger'
    : emptyWarn || tinyWarn || checkWarnings > 0 || duplicateImages > 0 || duplicateLabels > 0
      ? 'warning'
      : 'ok';

  const splits: SplitShare[] = SPLITS.map((split) => {
    const n = Math.max(0, dataset.splits[split] ?? 0);
    return { split, count: n, pct: totalImages > 0 ? (n / totalImages) * 100 : 0 };
  });

  return {
    totalImages, totalBoxes, boxesPerImage, presentClasses, missingClasses, mostCommon, rarest,
    underrepresented, imbalanceRatio, imbalanced, balanceTone,
    emptyImages, emptyPct: emptyShare * 100, emptyWarn, brokenLabels, imageErrors,
    tinyBoxPct: tinyShare * 100, tinyWarn, checkErrors, checkWarnings,
    duplicateImages, duplicateLabels, otherCheckWarnings, qualityTone, splits,
    noVal: (dataset.splits.val ?? 0) === 0,
    noTrain: (dataset.splits.train ?? 0) === 0,
  };
}

const pctNum = (x: number) => {
  const p = x * 100;
  return String(Number(p.toFixed(p < 1 ? 2 : p < 10 ? 1 : 0)));
};

/** Box-size bin label in % of image side: "<2%", "10–15%", "≥50%". */
export function sizeBinLabel(lo: number, hi: number): string {
  return lo <= 0 ? `<${pctNum(hi)}%` : hi >= 1 ? `≥${pctNum(lo)}%` : `${pctNum(lo)}–${pctNum(hi)}%`;
}

/** Boxes-per-image bin label for integer bins [lo, hi): "0", "2–3", "32+". */
export function countBinLabel(lo: number, hi: number, last: boolean): string {
  return last ? `${lo}+` : hi - lo <= 1 ? String(lo) : `${lo}–${hi - 1}`;
}
