// Types for the FOLO Studio HTTP API (mirrors docs/API.md; change both together).
import type { InferenceMeta, ServerTilePayload, ServerTtaPayload } from '$lib/inference/options';

/** RFC 3339 timestamp. */
export type Time = string;

// ---------- System ----------
export interface Health { status: 'ok'; version: string; api: string; mock: boolean; features?: string[]; }
export type GpuBackend = 'vulkan' | 'dx12' | 'metal';
export interface Gpu { ordinal: number; name: string; backend: GpuBackend; memory_bytes: number; util: number | null; }
export interface CpuSimd { avx2: boolean; avx_vnni: boolean; avx512_vnni: boolean; neon: boolean; int8_fast: boolean; int8_kernel: string; }
export interface GpuPool { device: string; live_bytes: number; cached_bytes: number; peak_live_bytes: number; }
export interface Capabilities { device: string; shader_f16: boolean; tensor_cores: { available: boolean; enabled: boolean; reason: string | null }; amp: { available: boolean; reason: string | null }; }
export interface SystemInfo { cpu: { name: string; threads: number; util: number }; memory: { used_bytes: number; total_bytes: number }; gpus: Gpu[]; data_dir?: string; features?: string[]; capabilities?: Capabilities; gpu_pool?: GpuPool; cpu_simd?: CpuSimd; }

// ---------- Datasets ----------
export type DatasetFormat = 'yolo' | 'coco';
export type Split = 'train' | 'val' | 'test';
export interface Histogram { edges: number[]; counts: number[]; }
export interface DatasetStats { boxes: number; empty_images: number; broken_labels: number; class_counts: number[]; box_size_hist: Histogram; boxes_per_image_hist: Histogram; }
export interface Dataset { id: string; name: string; path: string; format: DatasetFormat; classes: string[]; created: Time; splits: Record<Split, number>; stats?: DatasetStats; revision?: string; }
export interface CreateDataset { name?: string; path: string; format: 'auto' | DatasetFormat; }
export interface CreateSyntheticDataset { name: string; images: number; classes: string[]; imgsz: number; seed: number; }
export interface Box { class: number; x1: number; y1: number; x2: number; y2: number; }
export interface ScoredBox extends Box { name: string; score: number; }
export interface DatasetImage { id: string; file: string; split: Split; width: number; height: number; boxes: Box[]; }
export interface DatasetImagesQuery { split?: Split; offset?: number; limit?: number; class?: number; }
export interface DatasetImages { total: number; images: DatasetImage[]; }
export type IssueKind = 'broken_label' | 'class_overflow' | 'out_of_range_box' | 'clipped_box' | 'zero_size_box' | 'duplicate_label' | 'corrupt_image' | 'missing_image' | 'duplicate_image' | 'empty_image' | 'other';
export type IssueSeverity = 'error' | 'warning' | 'info';
export interface DatasetIssue { kind: IssueKind; severity: IssueSeverity; file: string; line: number | null; message: string; fix?: string; }
export interface DatasetIssuesQuery { kind?: IssueKind; severity?: IssueSeverity; offset?: number; limit?: number; }
export interface IssueCounts { error: number; warning: number; info: number; by_kind: Partial<Record<IssueKind, number>>; }
export interface DatasetIssues { total: number; issues: DatasetIssue[]; counts?: IssueCounts; }

// ---------- Models ----------
export type ArchFamily = 'folo' | 'folo2';
export type ArchScale = 'n' | 's' | 'm' | 'l' | 'x';
export type Arch = 'folo-n' | 'folo-s' | 'folo-m' | 'folo-l' | 'folo-x' | 'folo2-n' | 'folo2-s' | 'folo2-m' | 'folo2-l' | 'folo2-x';
export interface ModelMetrics { map50: number; map50_95: number; precision: number; recall: number; best_f1_conf?: number | null; }
export interface TrainedWith { amp: boolean; imgsz: number; epochs: number; }
export interface ModelV2Config {
  spec: number; plus: boolean; iou_head: boolean; spd_stem: boolean; fullpad: boolean;
  mal_bias_prior?: boolean; fdr_loops?: number; mhc_neck?: boolean; wide_p5?: boolean;
  spatial_pe?: boolean; area_attn?: boolean; aifi_layers?: number; fdr_cls_ctx?: boolean;
  fdr_edge_sample?: boolean; vit_backbone?: string; convnext_backbone?: string; sta_rich?: boolean;
  sparse_refine_k?: number; sparse_refine_layers?: number; sparse_refine_iter?: boolean;
}
export interface Model {
  id: string; name: string; arch: Arch; imgsz: number; classes: string[]; params: number; flops_g: number; bytes: number;
  created: Time; run_id: string | null; metrics: ModelMetrics | null; head?: 'o2m' | 'o2o';
  trained_with?: TrainedWith | null; precision?: 'f32' | 'f16'; fused?: boolean; path?: string; source?: 'run' | 'file' | 'published'; about?: string;
  v2?: ModelV2Config; task?: string;
}
export type ExportFormat = 'folo-f16' | 'onnx';
export interface OnnxSwitches { decode?: boolean; dynamic?: boolean; dynamic_batch?: boolean; dynamic_hw?: boolean; half?: boolean; }
export interface PrCurve { class: number; recall: number[]; precision: number[]; ap50: number; }
export interface SplitFallback { requested: Split; reason: string; message: string; }
export interface ModelEval {
  pr: PrCurve[]; confusion: number[][]; per_class: ClassMetrics[]; images: number; best_f1_conf?: number | null;
  dataset_id?: string | null; dataset_name?: string | null; split?: Split | null; split_fallback?: SplitFallback | null;
  confusion_conf?: number | null; confusion_iou?: number | null;
}
export interface ExportResult { path: string; bytes: number; }

// ---------- Training runs ----------
export type RunStatus = 'queued' | 'running' | 'stopping' | 'stopped' | 'completed' | 'failed';
export type Device = 'auto' | 'cpu' | `gpu:${number}`;
export type Optimizer = 'auto' | 'sgd' | 'adamw' | 'musgd';
export interface Augment { mosaic: number; mixup: number; hsv: [number, number, number]; fliplr: number; scale: number; translate: number; close_mosaic: number; }
export interface TrainConfig {
  name: string; dataset_id: string; arch: Arch; epochs: number; batch: number; imgsz: number;
  device: Device; optimizer: Optimizer; lr0: number; weights: string | null; augment: Augment; seed: number;
  amp?: boolean; head?: 'o2m' | 'o2o'; compute?: Compute | null;
}
export interface Run {
  id: string; name: string; status: RunStatus; config: TrainConfig; created: Time; started: Time | null; finished: Time | null;
  paused_s?: number; epoch: number; epochs: number; step: number; steps_per_epoch: number; eta_s: number | null;
  best: { epoch: number; map50_95: number } | null; device: string; model_id: string | null; error: string | null; error_code?: string;
  resolved?: ResolvedTrain | null; queue_position?: number | null; cloud?: RunCloud;
  cloud_preemption?: CloudPreemptionStatus; dataset?: { name: string; classes: string[] };
}
export interface CreateRunOptions { max_preempt_retries?: number; }
export interface ResolvedTrain {
  optimizer: 'sgd' | 'adamw' | 'musgd'; lr0: number; lrf: number; cos_lr: boolean; momentum: number; betas: [number, number] | null;
  weight_decay: number; batch: number; accumulate: number; nbs: number; optimizer_steps_per_epoch: number;
  warmup_iters: number; warmup_epochs: number; warmup_momentum: number; warmup_bias_lr: number;
  close_mosaic?: number; ema_decay?: number; ema_tau?: number; musgd?: { muon: number; sgd: number; cls_lr: number };
}
export interface CliCommand { cli: string; argv: string[]; warning?: string; }
export type QueueRequest = { action: 'top' | 'up' | 'down' | 'bottom' | 'start' } | { position: number };
export interface QueueEvent { position: number; waiting: number; }
export interface Loss { box: number; cls: number; dfl: number; total: number; }
export interface Step { epoch: number; step: number; lr: number; loss: Loss; imgs_per_s: number; eta_s: number; steps_per_epoch?: number; epochs?: number; }
export interface ClassMetrics { class: number; map50: number; map50_95: number; precision: number; recall: number; }
export interface Epoch { epoch: number; train_loss: Loss; val: ModelMetrics & { per_class: ClassMetrics[] }; duration_s: number; }
export interface RunMetrics { steps: Step[]; epochs: Epoch[]; }
export interface Sample { image_id: string; dataset_id: string; width: number; height: number; truth: Box[]; pred: ScoredBox[]; }
export interface RunSamples { epoch: number; samples: Sample[]; }
export type LogLevel = 'debug' | 'info' | 'warn' | 'error';
export interface LogLine { t: Time; level: LogLevel; message: string; }
export interface RunLogs { lines: LogLine[]; total?: number; }
export interface RunEventMap {
  status: { status: RunStatus; error: string | null; steps_per_epoch?: number; epochs?: number; error_code?: string; stopped_reason?: string };
  step: Step; epoch: Epoch; log: LogLine; queue: QueueEvent; cloud: RunCloud;
}

// ---------- Inference & validation ----------
export const FEATURE_INFERENCE_PRESETS = 'inference_presets';
export const FEATURE_INFERENCE_PROFILE = 'inference_profile';
export type InferencePreset = 'fast' | 'balanced' | 'accurate';
export type InferenceTask = 'predict' | 'val';
export type BoxFusion = 'none' | 'vote' | 'dfl' | 'sebf' | 'w2';
export type ScoreRule = 'none' | 'consensus' | 'elc' | 'dfl-consensus' | 'dfl-repulse' | 'dfl-cgr' | 'dfl-cgr-diou' | 'dfl-loop' | 'dfl-rank';
export type NmsKind = 'standard' | 'diou' | 'soft_linear' | 'soft_gaussian' | 'matrix_linear' | 'matrix_gaussian';
export interface EffectiveInference {
  preset?: InferencePreset | null; task: InferenceTask; imgsz: number; rect: boolean; conf: number; iou: number; max_det: number;
  multi_label: boolean; head: 'o2m' | 'o2o' | (string & {}); fusion: BoxFusion | (string & {}); fusion_iou: number;
  score: ScoreRule | (string & {}); nms_kind: NmsKind | (string & {}); nms_sigma?: number | null; iou_alpha: number; refine_edges: boolean;
  checkpoint_profile: string; overrides?: string[]; notes?: string[];
}
export interface PresetProfileEntry {
  preset: InferencePreset; effective: EffectiveInference; median_ms: number; p90_ms: number; p95_ms: number; min_ms: number; max_ms: number;
  preprocess_ms: number; inference_ms: number; postprocess_ms: number; mean_detections: number; meets_budget?: boolean | null;
}
export interface InferenceProfileRequest {
  budget_ms?: number | null; override_preset?: InferencePreset | null; task?: InferenceTask; imgsz?: number; rect?: boolean;
  conf?: number; max_det?: number; warmup?: number; repeats?: number; dataset_id?: string; image_id?: string;
}
export interface InferenceProfileReport {
  model_id?: string | null; arch: string; device: string; precision: string; task: InferenceTask;
  probe_size: { width: number; height: number }; probe_source: string; warmup: number; repeats: number;
  budget_ms?: number | null; presets: PresetProfileEntry[]; recommended: InferencePreset; selected: InferencePreset;
  overridden: boolean; meets_budget?: boolean | null; reason: string; backend?: 'webgpu' | 'cpu';
}
export interface PredictBox extends ScoredBox { track_id?: number; }
export interface Timing { preprocess_ms: number; inference_ms: number; postprocess_ms: number; total_ms: number; }
export interface Prediction { model_id: string; image: { width: number; height: number }; boxes: PredictBox[]; timing: Timing; device: string; backend?: 'webgpu' | 'cpu'; cold?: boolean; inference?: InferenceMeta; effective?: EffectiveInference; }
export interface PredictOptions {
  model_id: string; preset?: InferencePreset; conf?: number; iou?: number; max_det?: number;
  rect?: boolean; fusion?: BoxFusion; fusion_iou?: number; score?: ScoreRule;
  nms_kind?: NmsKind; iou_alpha?: number; refine_edges?: boolean; tile?: ServerTilePayload; tta?: ServerTtaPayload;
}
export type PredictInput = { kind: 'file'; file: Blob } | { kind: 'dataset'; dataset_id: string; image_id: string };
export interface ValRequest {
  model_id: string; dataset_id: string; split?: Split; imgsz?: number | null; preset?: InferencePreset; conf?: number; iou?: number;
  max_det?: number; rect?: boolean; fusion?: BoxFusion; fusion_iou?: number; score?: ScoreRule;
  nms_kind?: NmsKind; iou_alpha?: number; refine_edges?: boolean;
}
export interface ThresholdOperatingPoint { best_conf: number; best_f1: number; precision: number; recall: number; }
export interface ClassThreshold { class: number; name?: string; best_conf: number; best_f1: number; precision: number; recall: number; truths: number; preds: number; }
export interface ThresholdCalibration { global: ThresholdOperatingPoint; macro_f1: number; per_class: ClassThreshold[]; }
export interface ValReport { model_id: string; dataset_id: string; dataset_name?: string | null; dataset_revision?: string | null; split: Split; imgsz: number; images: number; val: Epoch['val']; timing: { total_s: number; per_image_ms: number }; thresholds?: ThresholdCalibration; effective?: EffectiveInference; }

// ---------- Throughput & estimates ----------
export type ThroughputSource = 'measured' | 'reference';
export type Confidence = 'high' | 'medium' | 'low';
export interface Rate { imgs_per_s: number; low: number; high: number; samples: number; }
export interface TrainThroughput {
  device: string; measured_on: string; arch: Arch; imgsz: number; batch: number; amp: boolean;
  imgs_per_s: number; mosaic: Rate | null; close_mosaic: Rate | null; val: Rate | null;
  startup_s: number | null; peak_vram_bytes: number | null; source: ThroughputSource;
  samples: number; probes: number; updated: Time | null; note: string | null;
}
export interface InferThroughput {
  device: string; measured_on: string; arch: Arch; imgsz: number; batch: number;
  precision: 'f32' | 'f16'; tensor_cores: boolean; latency_ms: number; latency_ms_low: number; latency_ms_high: number;
  inference_ms: number | null; imgs_per_s: number; source: ThroughputSource; samples: number; updated: Time | null; note: string | null;
}
export interface ThroughputTable { device: string; device_name: string; training: TrainThroughput[]; inference: InferThroughput[]; }
export interface EstimatePhase { phase: 'mosaic' | 'close_mosaic'; epochs: number; train_imgs_per_s: number; train_s: number; val_s: number; epoch_s: number; }
export interface EstimateBasis {
  source: ThroughputSource; arch: Arch; imgsz: number; batch: number; amp: boolean;
  measured_on: string; samples: number; updated: Time | null; exact: boolean; note: string;
}
export interface RunEstimate {
  device: string; device_name: string; train_images: number; val_images: number; batches_per_epoch: number; epochs: number;
  phases: EstimatePhase[]; val_imgs_per_s: number; startup_s: number; est_epoch_s: number;
  est_total_s: number; est_total_s_low: number; est_total_s_high: number;
  source: ThroughputSource; confidence: Confidence; basis: EstimateBasis; val_source: ThroughputSource;
  est_peak_vram_bytes: number | null; vram_source: ThroughputSource | null;
  close_mosaic?: number; cli?: string | null; cost?: CostEstimate;
}
export interface BenchmarkRequest { arch?: Arch; imgsz?: number; batch?: number; amp?: boolean; budget_s?: number; }
export interface BenchmarkReport {
  device: string; device_name: string; train_imgs_per_s: number; train_batches: number;
  latency_ms: number; predictions: number; elapsed_s: number; training: TrainThroughput; inference: InferThroughput;
}

// ---------- Cloud compute ----------
export interface CloudField { key: string; label: string; secret: boolean; required: boolean; placeholder: string | null; help: string | null; }
export interface CloudProvider { id: string; name: string; about: string; docs_url: string | null; fields: CloudField[]; provisions: boolean; self_terminates: boolean; }
export interface ConnectCloud { provider: string; name?: string; values: Record<string, string>; }
export type CloudConnectionStatus = 'ok' | 'error';
export interface CloudConnection {
  id: string; provider: string; name: string; created: Time; status: CloudConnectionStatus;
  account: string | null; balance_usd: number | null; error: string | null; note: string | null; checked: Time | null; values: Record<string, string>;
}
export type CloudAvailability = 'high' | 'medium' | 'low' | 'none' | 'unknown';
export interface CloudOffer { id: string; gpu: string; gpu_count: number; vram_bytes: number; price_per_hour: number | null; region: string | null; detail: string | null; availability: CloudAvailability; }
export interface CloudOfferList { offers: CloudOffer[]; fetched: Time; }
export type CloudInstanceStatus = 'launching' | 'starting' | 'running' | 'terminating' | 'terminated' | 'lost';
export interface CloudInstance {
  id: string; connection_id: string; provider: string; provider_ref: string | null; name: string; run_id: string | null;
  offer: CloudOffer; status: CloudInstanceStatus; created: Time; ended: Time | null; deadline: Time | null; cost_usd: number | null; error: string | null;
}
export interface Compute { connection_id: string; offer_id: string; max_hours?: number; disk_gb?: number; swarm_size?: number; }
export type CloudPhase = 'provisioning' | 'booting' | 'syncing' | 'training' | 'collecting' | 'releasing' | 'released';
export interface TransferProgress { done_bytes: number; total_bytes: number; }
export interface RunCloud {
  connection_id: string; provider: string; offer: CloudOffer; instance_id: string | null;
  phase: CloudPhase | (string & {}); progress: TransferProgress | null; max_hours: number;
  deadline: Time | null; cost_usd: number | null; synced: Time | null;
  ended_in?: CloudPhase | (string & {}) | null; unanswered_since?: Time | null;
}
export interface CostEstimate { price_per_hour: number; est_usd: number; est_usd_low: number; est_usd_high: number; max_usd: number; }
export interface CloudPreemptionStatus { retries: number; max_retries: number; recovering: boolean; preempted_instances?: string[]; }

// ---------- Agent labeling ----------
export type LabelAgentId = 'claude' | 'codex' | 'antigravity';
export interface LabelModel { id: string; label: string; fast?: boolean; }
export type LabelEffort = 'low' | 'medium' | 'high';
export type LabelOutcome = 'completed' | 'stopped' | 'failed';
export type LabelJobStatus = 'idle' | 'running' | 'stopping';
export type LabelImageStatus = 'pending' | 'labeling' | 'labeled' | 'failed';
export type LabelSource = 'agent' | 'manual' | 'model';
export type LabelScope = 'unlabeled' | 'all';
export type LabelSelectionReason = 'uncertain' | 'disappeared' | 'disagreement' | 'empty_frame' | 'representative_holdout';
export type LabelSplitStrategy = 'random' | 'temporal_blocks';
export interface LabelImageProvenance {
  clip: string; timestamp_ms?: number | null; frame_index?: number | null;
  model_id?: string | null; model_name?: string | null; compare_model_id?: string | null; compare_model_name?: string | null;
  reasons?: (LabelSelectionReason | (string & {}))[]; detail?: string | null; score?: number | null;
  dhash?: string | null; proposed_boxes?: number | null; split_hint?: Split | null;
}
export interface UploadImageMeta { file?: string | null; provenance?: LabelImageProvenance | null; boxes?: Box[] | null; }
export interface LabelSplitSummary {
  strategy: LabelSplitStrategy; reviewed_only: boolean; total_images: number; eligible_images: number;
  train_images: number; val_images: number; test_images: number;
  excluded_unreviewed: number; excluded_unlabeled: number; excluded_guard_gap: number; excluded_near_duplicates: number;
  guard_gap_s?: number | null; dedup_dhash_distance?: number | null;
  train_clips?: string[]; val_clips?: string[]; test_clips?: string[];
  min_cross_split_gap_s?: number | null; min_cross_split_dhash_distance?: number | null; warnings?: string[];
}
export interface LabelAgent {
  id: LabelAgentId; name: string; available: boolean; version: string | null;
  models: LabelModel[]; default_model: string | null; default_effort: LabelEffort; fast?: boolean; hint: string | null;
}
export interface LabelCounts { images: number; pending: number; labeled: number; failed: number; boxes: number; }
export interface LabelUsage { calls: number; input_tokens: number; cached_input_tokens: number; output_tokens: number; cost_usd: number | null; }
export interface LabelRun {
  id?: string; agent: LabelAgentId; model: string | null; effort: LabelEffort; fast?: boolean;
  started: Time; finished: Time | null; total: number; done: number; failed: number;
  outcome: LabelOutcome | null; error: string | null; hint?: string | null; usage: LabelUsage;
}
export interface LabelJob {
  id: string; name: string; classes: string[]; instructions: string; created: Time;
  status: LabelJobStatus; counts: LabelCounts; run: LabelRun | null; usage: LabelUsage; dataset_id: string | null;
  last_export?: LabelSplitSummary | null;
}
export interface LabelImage {
  id: string; file: string; width: number; height: number; status: LabelImageStatus;
  boxes: Box[]; source: LabelSource | null; error: string | null; reviewed?: boolean;
  provenance?: LabelImageProvenance | null;
}
export interface CreateLabelJob { name: string; classes: string[]; instructions?: string; path?: string; }
export type LabelJobFields = Partial<Pick<LabelJob, 'name' | 'classes' | 'instructions'>>;
export interface UpdateLabelJob extends LabelJobFields { expect?: LabelJobFields; }
export interface SkippedImage { file: string; reason: string; }
export interface LabelImagesAdded { added: LabelImage[]; skipped: SkippedImage[]; job: LabelJob; }
export interface LabelImagesQuery { status?: LabelImageStatus; reviewed?: boolean; offset?: number; limit?: number; ids?: readonly string[]; }
export interface LabelImagePage { total: number; images: LabelImage[]; }
export interface StartLabeling {
  agent: LabelAgentId; model?: string | null; effort?: LabelEffort | null; fast?: boolean;
  scope?: LabelScope; image_ids?: string[] | null; note?: string; batch?: number | null; parallel?: number | null;
}
export interface LabelDatasetRequest {
  name?: string | null; val_fraction?: number; seed?: number; reviewed_only?: boolean;
  split_strategy?: LabelSplitStrategy; guard_gap_s?: number | null;
  dedup_dhash_distance?: number | null; dedup_local_luma?: boolean | null;
  val_clips?: string[]; test_clips?: string[]; refuse_discarding_test_holdout?: boolean;
}
export interface LabelEventMap { job: LabelJob; image: LabelImage; removed: { id: string }; reload: Record<string, never>; log: LogLine; }

// ---------- Vision benchmarks ----------
export type BenchConditionGroup = 'light' | 'blur' | 'noise' | 'medium' | 'digital' | 'geometry';
export interface BenchCondition { id: string; name: string; group: BenchConditionGroup; description: string; }
export type BenchAxis = 'accuracy' | 'robustness' | 'self_labeling' | 'calibration' | 'localization';
export interface BenchAxisInfo { axis: BenchAxis; name: string; weight: number; description: string; }
export interface BenchCatalog { conditions: BenchCondition[]; severities: number; default_plan: BenchPlan; axes: BenchAxisInfo[]; }
export interface BenchPlanCondition { condition: string; severities: number[]; weight: number; why?: string | null; }
export interface BenchDesigner { agent: LabelAgentId; model: string | null; }
export interface BenchPlan { conditions: BenchPlanCondition[]; rationale?: string | null; designed_by?: BenchDesigner | null; }
export type BenchSource = { kind: 'dataset'; dataset_id: string; split?: Split | null } | { kind: 'label_job'; job_id: string };
export interface GeneratedBenchSource { kind: 'generated'; images?: number; classes?: string[]; imgsz?: number; seed?: number; vary_aspect?: boolean; }
export type CreateBenchSource = BenchSource | GeneratedBenchSource;
export interface BenchBest { entry_id: string; name: string; score: number; partial: boolean; }
export interface Bench {
  id: string; name: string; description: string; classes: string[]; created: Time;
  source: BenchSource; source_name: string; images: number; boxes: number; class_boxes: number[];
  plan: BenchPlan; seed: number; fingerprint: string; entries: number; best: BenchBest | null; active: boolean;
}
export interface CreateBench { name: string; description?: string; source: CreateBenchSource; max_images?: number | null; seed?: number; plan?: BenchPlan | null; }
export interface UpdateBench { name?: string; description?: string; plan?: BenchPlan; }
export interface DesignBench { agent: LabelAgentId; model?: string | null; effort?: LabelEffort | null; note?: string; }
export interface BenchDesign { plan: BenchPlan; usage: LabelUsage; }
export interface BenchImage { id: string; file: string; width: number; height: number; boxes: Box[]; }
export interface BenchImagesQuery { offset?: number; limit?: number; condition?: string; severity?: number; }
export interface BenchImagePage { total: number; images: BenchImage[]; }
export interface BenchImageOptions { condition?: string; severity?: number; thumb?: number; }
export interface BenchDetection extends Box { score: number; }
export interface BenchPrediction { image: string; condition?: string | null; severity?: number | null; boxes: (Box & { score?: number })[]; }
export type BenchContestantSpec =
  | { kind: 'model'; model_id: string }
  | { kind: 'agent'; agent: LabelAgentId; model?: string | null; effort?: LabelEffort | null }
  | { kind: 'external'; scored?: boolean; open?: boolean; predictions?: BenchPrediction[] };
export interface StartBenchEntry { contestant: BenchContestantSpec; name?: string | null; max_images?: number | null; conditions?: boolean | null; }
export type BenchContestant =
  | { kind: 'model'; model_id: string; arch: Arch; params: number; imgsz: number }
  | { kind: 'agent'; agent: LabelAgentId; model: string | null; effort: LabelEffort }
  | { kind: 'external' };
export type BenchEntryStatus = 'queued' | 'running' | 'stopping' | 'done' | 'failed' | 'stopped';
export interface BenchProgress { done: number; total: number; condition: string | null; severity: number | null; }
export interface BenchSpeed { device: string; ms_per_image: number; }
export interface BenchAxisScore { axis: BenchAxis; value: number | null; weight: number; }
export interface BenchScore { total: number; partial: boolean; axes: BenchAxisScore[]; }
export interface BenchEntry {
  id: string; bench_id: string; name: string; contestant: BenchContestant; status: BenchEntryStatus;
  created: Time; finished: Time | null; progress: BenchProgress; images: number; conditions: boolean;
  scored: boolean; fingerprint: string; missing_classes: string[]; score: BenchScore | null;
  map50_95: number | null; ci95: [number, number] | null; conditions_run: number;
  speed?: BenchSpeed | null; usage?: LabelUsage | null; error: string | null; hint?: string | null;
}
export interface BenchClassAccuracy { class: number; truths: number; map50: number; map50_95: number; }
export interface BenchAccuracy {
  map50_95: number; ci95: [number, number]; map50: number; map75: number;
  precision: number; recall: number; f1: number; best_conf: number;
  map_small: number | null; map_medium: number | null; map_large: number | null; per_class: BenchClassAccuracy[];
}
export interface BenchSeverityPoint { severity: number; map50_95: number; map50: number; retention: number; }
export interface BenchConditionResult { condition: string; weight: number; retention: number; points: BenchSeverityPoint[]; }
export interface BenchRobustness { retention: number; conditions: BenchConditionResult[]; }
export interface BenchCalibrationBin { lo: number; hi: number; count: number; confidence: number | null; precision: number | null; }
export interface BenchCalibration { ece: number; detections: number; bins: BenchCalibrationBin[]; }
export interface BenchLocalization { mean_iou: number | null; matches: number; histogram: number[]; }
export type BenchReadiness = 'ready' | 'partial' | 'not_ready';
export interface BenchLabelPoint { confidence: number; precision: number | null; recall: number; labels: number; }
export interface BenchSelfLabeling {
  target_precision: number; threshold: number | null; precision: number; recall: number;
  mean_iou: number | null; labels_per_image: number; labels: number; readiness: BenchReadiness; curve: BenchLabelPoint[];
}
export interface BenchResult {
  entry: BenchEntry; accuracy: BenchAccuracy; robustness: BenchRobustness | null;
  calibration: BenchCalibration | null; localization: BenchLocalization; self_labeling: BenchSelfLabeling;
}
export interface BenchEntryImage { image: BenchImage; detections: BenchDetection[]; missed: number; wrong: number; }
export interface BenchEntryImagesQuery { sort?: 'order' | 'worst'; offset?: number; limit?: number; }
export interface BenchEntryImagePage { total: number; conf?: number | null; images: BenchEntryImage[]; }
export interface BenchStudent { arch?: Arch | null; epochs?: number | null; imgsz?: number | null; batch?: number | null; device?: string | null; weights?: string | null; seed?: number; }
export interface StartBenchLoop { name?: string | null; teacher: string; pool: BenchSource; generations?: number | null; min_confidence?: number | null; student?: BenchStudent; }
export type BenchLoopStatus = 'running' | 'stopping' | 'done' | 'failed' | 'stopped';
export type BenchLoopPhase = 'benchmarking' | 'labeling' | 'training';
export type BenchLoopVerdict = 'improved' | 'held' | 'regressed';
export interface BenchLabels { threshold: number; images: number; labeled_images: number; boxes: number; excluded: number; dataset_id: string; }
export interface BenchGeneration {
  generation: number; labels: BenchLabels | null; run_id: string | null; model_id: string | null;
  model_name: string | null; entry_id: string | null; score: number | null; map50_95: number | null; ci95: [number, number] | null;
}
export interface BenchLoop {
  id: string; bench_id: string; name: string; status: BenchLoopStatus; phase: BenchLoopPhase | null;
  created: Time; finished: Time | null; config: StartBenchLoop; generations: BenchGeneration[];
  verdict: BenchLoopVerdict | null; error: string | null; hint?: string | null;
}
export interface BenchEventMap { bench: Bench; entry: BenchEntry; loop: BenchLoop; removed: { id: string }; }

export * from './worldTypes';
export * from './rlTypes';
