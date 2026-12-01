// Vision benchmark constants, naming, ordering, and validation rules shared by screens, forms, and mock.
import type { BenchAxis, BenchConditionGroup, BenchEntry, BenchEntryStatus, BenchLoop, BenchLoopStatus, BenchSource } from '../api/types';

/** Feature flag advertised in `/api/system` when `/api/bench` endpoints are enabled. */
export const BENCH_FEATURE = 'vision_bench';
/** Feature advertised when `POST /api/bench/benchmarks` supports `source: { kind: "generated", ... }`. */
export const BENCH_GENERATED_FEATURE = 'bench_generated_source';
/** Synthetic `dataset_id` persisted in `Bench.source` for generated-scene benchmarks. */
export const GENERATED_SOURCE_ID = 'generated';
/** Defaults and bounds for generated-scene benchmarks (`crates/folo-bench/src/source.rs`). */
export const GENERATED_IMAGES_DEFAULT = 64;
export const GENERATED_IMGSZ_DEFAULT = 640;
export const GENERATED_IMGSZ_MIN = 32;
export const GENERATED_IMGSZ_MAX = 4096;
export const GENERATED_CLASSES_MAX = 8;
export const GENERATED_CLASSES_DEFAULT = ['circle', 'square', 'triangle'] as const;
/** Built-in shape names in `folo-data::synthetic::SHAPES`; colliding case variants are rejected. */
export const GENERATED_SHAPES = ['circle', 'square', 'triangle', 'star', 'ring', 'cross', 'hexagon', 'heart'] as const;
export type GeneratedShape = (typeof GENERATED_SHAPES)[number];

const shapeIndex = (raw: string) => (GENERATED_SHAPES as readonly string[]).indexOf(raw.trim().toLowerCase());

/** First duplicate built-in shape name if two classes claim the same shape (case-insensitive), else null. */
export function generatedShapeCollision(classes: readonly string[]): string | null {
  const seen = new Set<string>();
  for (const raw of classes) {
    const k = shapeIndex(raw);
    if (k < 0) continue;
    const name = GENERATED_SHAPES[k]!;
    if (seen.has(name)) return name;
    seen.add(name);
  }
  return null;
}

/** Resolves each class name to its deterministic rendered shape matching `folo_data::synthetic::shapes_for`. */
export function resolveGeneratedShapes(classes: readonly string[]): GeneratedShape[] {
  const taken = new Array<boolean>(GENERATED_SHAPES.length).fill(false);
  for (const raw of classes) { const k = shapeIndex(raw); if (k >= 0) taken[k] = true; }
  return classes.map((raw) => {
    let k = shapeIndex(raw);
    if (k < 0) {
      k = taken.findIndex((used) => !used);
      if (k < 0) k = 0; else taken[k] = true;
    }
    return GENERATED_SHAPES[k]!;
  });
}

/** True when a persisted `Bench.source` came from deterministic generated scenes. */
export const isGeneratedBenchSource = (s: BenchSource) => s.kind === 'dataset' && s.dataset_id === GENERATED_SOURCE_ID && s.split == null;

/** Human-readable `source_name` matching `folo_bench::GeneratedSourceSpec::display_name`. */
export const generatedSourceName = (spec: { images: number; imgsz: number; seed: number; vary_aspect?: boolean }) =>
  `generated (${spec.images}×${spec.imgsz}px${spec.vary_aspect ? ', varied aspect' : ''}, seed ${spec.seed})`;

/** Severities run from 1 (barely visible) to 5 (severe, still solvable by a person). */
export const MAX_SEVERITY = 5;
export const SEVERITIES = [1, 2, 3, 4, 5] as const;
export const BENCH_NAME_MAX = 100;
export const DESCRIPTION_MAX = 4000;
export const IMAGES_MAX = 5000;
export const IMAGES_DEFAULT = 500;
export const WEIGHT_MAX = 10;
export const AGENT_IMAGES = 48;
export const TARGET_PRECISION = 0.9;
export const GENERATIONS_MAX = 5;
export const DESIGN_NOTE_MAX = 2000;
export const IMAGES_PAGE_MAX = 1000;

/** Score axes in display order with weights, labels, and one-line questions (docs/BENCH.md). */
export const AXES: readonly BenchAxis[] = ['accuracy', 'robustness', 'self_labeling', 'calibration', 'localization'];
export const AXIS_WEIGHT: Record<BenchAxis, number> = { accuracy: 0.35, robustness: 0.25, self_labeling: 0.2, calibration: 0.1, localization: 0.1 };
export const AXIS_NAME: Record<BenchAxis, string> = { accuracy: 'Accuracy', robustness: 'Robustness', self_labeling: 'Self-labeling', calibration: 'Calibration', localization: 'Localization' };
export const AXIS_ASKS: Record<BenchAxis, string> = {
  accuracy: 'Does it find the objects, with tight boxes?',
  robustness: 'How much of that survives hard conditions?',
  self_labeling: 'Could its own labels train a model?',
  calibration: 'Can you trust its confidence?',
  localization: 'How tight are its correct boxes?',
};

/** Condition groups in display order with display names. */
export const GROUPS: readonly BenchConditionGroup[] = ['light', 'blur', 'noise', 'medium', 'digital', 'geometry'];
export const GROUP_NAME: Record<BenchConditionGroup, string> = { light: 'Light', blur: 'Blur', noise: 'Noise', medium: 'Medium', digital: 'Digital', geometry: 'Geometry' };

const ACTIVE_ENTRY: readonly BenchEntryStatus[] = ['queued', 'running', 'stopping'];
const ACTIVE_LOOP: readonly BenchLoopStatus[] = ['running', 'stopping'];

/** True while an entry waits or runs. */
export const isEntryActive = (e: Pick<BenchEntry, 'status'>) => ACTIVE_ENTRY.includes(e.status);
/** True while a loop runs. */
export const isLoopActive = (l: Pick<BenchLoop, 'status'>) => ACTIVE_LOOP.includes(l.status);

const ranked = (e: BenchEntry) => e.status === 'done' && !!e.score;

/** Leaderboard order: complete scored entries by score, then partial scored, then others newest first. */
export function rankEntries(entries: readonly BenchEntry[]): BenchEntry[] {
  const byScore = (a: BenchEntry, b: BenchEntry) => (b.score?.total ?? 0) - (a.score?.total ?? 0) || a.created.localeCompare(b.created) || a.id.localeCompare(b.id);
  return [
    ...entries.filter((e) => ranked(e) && !e.score!.partial).sort(byScore),
    ...entries.filter((e) => ranked(e) && e.score!.partial).sort(byScore),
    ...entries.filter((e) => !ranked(e)).sort((a, b) => b.created.localeCompare(a.created) || b.id.localeCompare(a.id)),
  ];
}

/** Validation error for a benchmark name, or null. */
export function benchNameError(name: string): string | null {
  const n = name.trim();
  return !n ? 'A benchmark needs a name.' : n.length > BENCH_NAME_MAX ? `At most ${BENCH_NAME_MAX} characters.` : null;
}

/** Validation error for a benchmark description, or null. */
export const descriptionError = (text: string): string | null =>
  text.length > DESCRIPTION_MAX ? `At most ${DESCRIPTION_MAX.toLocaleString('en-US')} characters (now ${text.length.toLocaleString('en-US')}).` : null;

/** True when an entry in this state freezes its benchmark's plan (done or active). */
export const planFreezes = (status: BenchEntryStatus) => status === 'done' || ACTIVE_ENTRY.includes(status);

/** True when a benchmark's plan can still be edited (no finished or active entry). */
export const planEditable = (entries: readonly Pick<BenchEntry, 'status'>[]) => !entries.some((e) => planFreezes(e.status));
