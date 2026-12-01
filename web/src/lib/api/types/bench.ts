// Vision benchmarks: plans, entries, results, and self-improvement loops (docs/API.md; feature `vision_bench`).
import type { Box, Split } from './datasets';
import type { LabelAgentId, LabelEffort, LabelUsage } from './label';
import type { Arch } from './models';
import type { Time } from './time';

/** Category of a stress condition. */
export type BenchConditionGroup = 'light' | 'blur' | 'noise' | 'medium' | 'digital' | 'geometry';
/** Stress condition definition at severities 1..=5. */
export interface BenchCondition { id: string; name: string; group: BenchConditionGroup; description: string; }
/** Axis of the composite benchmark score. */
export type BenchAxis = 'accuracy' | 'robustness' | 'self_labeling' | 'calibration' | 'localization';
/** Axis metadata and score weight in the catalog. */
export interface BenchAxisInfo { axis: BenchAxis; name: string; weight: number; description: string; }
/** `GET /api/bench/catalog`. */
export interface BenchCatalog { conditions: BenchCondition[]; severities: number; default_plan: BenchPlan; axes: BenchAxisInfo[]; }
/** One condition entry in a `BenchPlan` (`severities` ascending in 1..=5, `0 < weight <= 10`). */
export interface BenchPlanCondition { condition: string; severities: number[]; weight: number; why?: string | null; }
/** Agent that proposed a designed `BenchPlan`. */
export interface BenchDesigner { agent: LabelAgentId; model: string | null; }
/** Plan of stress conditions to run on a benchmark. */
export interface BenchPlan { conditions: BenchPlanCondition[]; rationale?: string | null; designed_by?: BenchDesigner | null; }
/** Image source for a benchmark (default split `val`) or loop pool (default split `train`). */
export type BenchSource = { kind: 'dataset'; dataset_id: string; split?: Split | null } | { kind: 'label_job'; job_id: string };
/** Procedural shape scene source (`POST /api/bench/benchmarks`, feature `bench_generated_source`). */
export interface GeneratedBenchSource { kind: 'generated'; images?: number; classes?: string[]; imgsz?: number; seed?: number; vary_aspect?: boolean; }
/** Source accepted by `CreateBench.source`. */
export type CreateBenchSource = BenchSource | GeneratedBenchSource;
/** Leading finished entry summary on a `Bench`. */
export interface BenchBest { entry_id: string; name: string; score: number; partial: boolean; }

/** Frozen vision benchmark with true boxes and condition plan. */
export interface Bench {
  id: string; name: string; description: string; classes: string[]; created: Time;
  source: BenchSource; source_name: string; images: number; boxes: number; class_boxes: number[];
  plan: BenchPlan; seed: number; fingerprint: string; entries: number; best: BenchBest | null; active: boolean;
}

/** `POST /api/bench/benchmarks` body. */
export interface CreateBench { name: string; description?: string; source: CreateBenchSource; max_images?: number | null; seed?: number; plan?: BenchPlan | null; }
/** `PUT /api/bench/benchmarks/{id}` body (`plan` rejected `409 bench_frozen` once entries exist). */
export interface UpdateBench { name?: string; description?: string; plan?: BenchPlan; }
/** `POST /api/bench/benchmarks/{id}/design` body. */
export interface DesignBench { agent: LabelAgentId; model?: string | null; effort?: LabelEffort | null; note?: string; }
/** Proposed plan and token usage returned by `POST …/design`. */
export interface BenchDesign { plan: BenchPlan; usage: LabelUsage; }
/** Benchmark image with pixel xyxy ground-truth boxes. */
export interface BenchImage { id: string; file: string; width: number; height: number; boxes: Box[]; }
/** `GET /api/bench/benchmarks/{id}/images` query. */
export interface BenchImagesQuery { offset?: number; limit?: number; condition?: string; severity?: number; }
/** Paginated benchmark images response. */
export interface BenchImagePage { total: number; images: BenchImage[]; }
/** Options for `benchImageUrl`. */
export interface BenchImageOptions { condition?: string; severity?: number; thumb?: number; }
/** Detection box with confidence in `0..=1`. */
export interface BenchDetection extends Box { score: number; }
/** External contestant predictions for one image/condition. */
export interface BenchPrediction { image: string; condition?: string | null; severity?: number | null; boxes: (Box & { score?: number })[]; }

/** Contestant specification for `StartBenchEntry.contestant`. */
export type BenchContestantSpec =
  | { kind: 'model'; model_id: string }
  | { kind: 'agent'; agent: LabelAgentId; model?: string | null; effort?: LabelEffort | null }
  | { kind: 'external'; scored?: boolean; open?: boolean; predictions?: BenchPrediction[] };

/** `POST /api/bench/benchmarks/{id}/entries/{entry_id}/predictions` body. */
export interface BenchPredictions { predictions: BenchPrediction[]; }
/** `POST /api/bench/benchmarks/{id}/entries` body. */
export interface StartBenchEntry { contestant: BenchContestantSpec; name?: string | null; max_images?: number | null; conditions?: boolean | null; }
/** Resolved contestant identity on a `BenchEntry`. */
export type BenchContestant =
  | { kind: 'model'; model_id: string; arch: Arch; params: number; imgsz: number }
  | { kind: 'agent'; agent: LabelAgentId; model: string | null; effort: LabelEffort }
  | { kind: 'external' };

/** Lifecycle status of a `BenchEntry`. */
export type BenchEntryStatus = 'queued' | 'running' | 'stopping' | 'done' | 'failed' | 'stopped';
/** Progress counters for a running or open external `BenchEntry`. */
export interface BenchProgress { done: number; total: number; condition: string | null; severity: number | null; }
/** Unchanged-image inference throughput for a finished model entry. */
export interface BenchSpeed { device: string; ms_per_image: number; }
/** Score and weight of one axis in `BenchScore`. */
export interface BenchAxisScore { axis: BenchAxis; value: number | null; weight: number; }
/** Composite 0..=100 score and per-axis breakdown. */
export interface BenchScore { total: number; partial: boolean; axes: BenchAxisScore[]; }

/** Contestant entry on a benchmark leaderboard. */
export interface BenchEntry {
  id: string; bench_id: string; name: string; contestant: BenchContestant; status: BenchEntryStatus;
  created: Time; finished: Time | null; progress: BenchProgress; images: number; conditions: boolean;
  scored: boolean; fingerprint: string; missing_classes: string[]; score: BenchScore | null;
  map50_95: number | null; ci95: [number, number] | null; conditions_run: number;
  speed?: BenchSpeed | null; usage?: LabelUsage | null; error: string | null; hint?: string | null;
}

/** Per-class accuracy row in `BenchAccuracy`. */
export interface BenchClassAccuracy { class: number; truths: number; map50: number; map50_95: number; }
/** Unchanged-image accuracy metrics and bootstrap 95% CI. */
export interface BenchAccuracy {
  map50_95: number; ci95: [number, number]; map50: number; map75: number;
  precision: number; recall: number; f1: number; best_conf: number;
  map_small: number | null; map_medium: number | null; map_large: number | null; per_class: BenchClassAccuracy[];
}

/** Accuracy and retention at one severity (`1..=5`) of a condition. */
export interface BenchSeverityPoint { severity: number; map50_95: number; map50: number; retention: number; }
/** Aggregated retention and severity curve for one stress condition. */
export interface BenchConditionResult { condition: string; weight: number; retention: number; points: BenchSeverityPoint[]; }
/** Weighted robustness across all executed stress conditions. */
export interface BenchRobustness { retention: number; conditions: BenchConditionResult[]; }
/** Single confidence bin of a reliability diagram. */
export interface BenchCalibrationBin { lo: number; hi: number; count: number; confidence: number | null; precision: number | null; }
/** Confidence calibration (ECE and 10 reliability bins). */
export interface BenchCalibration { ece: number; detections: number; bins: BenchCalibrationBin[]; }
/** Matched-detection IoU quality and 10-bin histogram over `[0.5, 1]`. */
export interface BenchLocalization { mean_iou: number | null; matches: number; histogram: number[]; }
/** Self-labeling readiness tier. */
export type BenchReadiness = 'ready' | 'partial' | 'not_ready';
/** Operating point on `BenchSelfLabeling.curve`. */
export interface BenchLabelPoint { confidence: number; precision: number | null; recall: number; labels: number; }

/** Self-labeling evaluation at `target_precision` (0.9) and full threshold curve. */
export interface BenchSelfLabeling {
  target_precision: number; threshold: number | null; precision: number; recall: number;
  mean_iou: number | null; labels_per_image: number; labels: number; readiness: BenchReadiness; curve: BenchLabelPoint[];
}

/** Full result payload from `GET …/entries/{id}/result`. */
export interface BenchResult {
  entry: BenchEntry; accuracy: BenchAccuracy; robustness: BenchRobustness | null;
  calibration: BenchCalibration | null; localization: BenchLocalization; self_labeling: BenchSelfLabeling;
}

/** Per-image truth, detections, and error counts for a finished entry. */
export interface BenchEntryImage { image: BenchImage; detections: BenchDetection[]; missed: number; wrong: number; }
/** `GET …/entries/{id}/images` query (`sort: 'order' | 'worst'`). */
export interface BenchEntryImagesQuery { sort?: 'order' | 'worst'; offset?: number; limit?: number; }
/** Paginated per-image detections response (`conf` is the threshold used). */
export interface BenchEntryImagePage { total: number; conf?: number | null; images: BenchEntryImage[]; }
/** Student training overrides for a self-improvement loop. */
export interface BenchStudent { arch?: Arch | null; epochs?: number | null; imgsz?: number | null; batch?: number | null; device?: string | null; weights?: string | null; seed?: number; }
/** `POST /api/bench/benchmarks/{id}/loops` body. */
export interface StartBenchLoop { name?: string | null; teacher: string; pool: BenchSource; generations?: number | null; min_confidence?: number | null; student?: BenchStudent; }
/** Lifecycle status of a `BenchLoop`. */
export type BenchLoopStatus = 'running' | 'stopping' | 'done' | 'failed' | 'stopped';
/** Active phase of a running `BenchLoop`. */
export type BenchLoopPhase = 'benchmarking' | 'labeling' | 'training';
/** Final generation comparison against generation 0's 95% mAP CI. */
export type BenchLoopVerdict = 'improved' | 'held' | 'regressed';
/** Pseudo-labeling stats for one loop generation. */
export interface BenchLabels { threshold: number; images: number; labeled_images: number; boxes: number; excluded: number; dataset_id: string; }

/** One generation of a `BenchLoop` (0 is the initial teacher). */
export interface BenchGeneration {
  generation: number; labels: BenchLabels | null; run_id: string | null; model_id: string | null;
  model_name: string | null; entry_id: string | null; score: number | null; map50_95: number | null; ci95: [number, number] | null;
}

/** Self-improvement loop state and generation history. */
export interface BenchLoop {
  id: string; bench_id: string; name: string; status: BenchLoopStatus; phase: BenchLoopPhase | null;
  created: Time; finished: Time | null; config: StartBenchLoop; generations: BenchGeneration[];
  verdict: BenchLoopVerdict | null; error: string | null; hint?: string | null;
}

/** SSE events on `GET /api/bench/benchmarks/{id}/events`. */
export interface BenchEventMap { bench: Bench; entry: BenchEntry; loop: BenchLoop; removed: { id: string }; }
