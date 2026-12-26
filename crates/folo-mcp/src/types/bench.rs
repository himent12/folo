//! Results and arguments of the vision-benchmark operations (docs/BENCH.md, docs/MCP.md).
//! Output schemas are rendered with `terse_output` (descriptions stripped), so only input `*Args` carry field docs.

use folo_api::{
    BenchAxis, BenchBest, BenchEntryStatus, BenchPlan, BenchPlanCondition, BenchReadiness, BenchSource, Split,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Whether a stress condition was run by both entries or only one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BenchConditionMatch {
    Shared,
    BaselineOnly,
    CandidateOnly,
}

dto_structs! {
    /// The catalog: the conditions a plan can name, the default plan and the axes of the score.
    BenchCatalogResult { conditions: Vec<BenchConditionInfo>, severities: u8, default_plan: Vec<BenchPlanRow>, axes: Vec<BenchAxisWeight> }
    /// One condition of the catalog.
    BenchConditionInfo { id: String, group: String, description: String }
    /// An axis and its share of the score.
    BenchAxisWeight { axis: BenchAxis, weight: f32 }
    /// One condition of a plan.
    BenchPlanRow { condition: String, severities: Vec<u8>, weight: f32 }
    /// A benchmark in a list.
    BenchSummary {
        id: String, name: String, source_name: String, images: u64, num_classes: usize,
        conditions: usize, entries: u64, best: Option<BenchBest>, active: bool,
    }
    /// A benchmark with its plan and its leaderboard.
    BenchDetail {
        id: String, name: String, description: String, @map source: BenchSource, source_name: String,
        classes: Vec<String>, images: u64, boxes: u64, plan: Vec<BenchPlanRow>, seed: u64,
        fingerprint: String, active: bool, leaderboard: Vec<BenchEntryRow>,
    }
    /// One entry of a leaderboard.
    BenchEntryRow {
        id: String, name: String, kind: String, status: BenchEntryStatus,
        /// Images assigned to this entry, which may cover only a prefix of the benchmark.
        images: u64,
        score: Option<f32>, partial: bool, map50_95: Option<f32>, ci95: Option<[f32; 2]>, stale: bool,
    }
    /// An entry: where it stands and, once done, its score.
    BenchEntryState {
        benchmark_id: String, entry_id: String, name: String, status: BenchEntryStatus, done: u64, total: u64,
        @opt condition: Option<String>, @opt severity: Option<u8>, images: u64, conditions: bool,
        @vec missing_classes: Vec<String>, @opt error: Option<String>, @opt hint: Option<String>,
        @opt_map result: Option<BenchScoreResult>, #[serde(skip)] @crate summary_score: Option<f32>,
    }
    /// A finished entry's score, the numbers behind each axis, and one row per condition.
    BenchScoreResult {
        score: f32, partial: bool, axes: Vec<BenchAxisValue>, accuracy: BenchAccuracySummary,
        conditions: Vec<BenchConditionRow>, ece: Option<f32>, mean_iou: Option<f32>,
        self_labeling: BenchSelfLabelingSummary, @opt ms_per_image: Option<f32>,
    }
    /// One axis of a score.
    BenchAxisValue { axis: BenchAxis, value: Option<f32>, weight: f32 }
    /// Accuracy on the unchanged images.
    BenchAccuracySummary { map50_95: f32, ci95: [f32; 2], map50: f32, map75: f32, precision: f32, recall: f32, best_conf: f32 }
    /// One condition of a result.
    BenchConditionRow { condition: String, weight: f32, retention: f32, points: Vec<[f32; 3]> }
    /// The self-labeling axis's numbers.
    BenchSelfLabelingSummary { threshold: Option<f32>, precision: f32, recall: f32, readiness: BenchReadiness }
    /// `start_bench_entry` and `stop_bench_entry` result: where the entry stands (`bench_entry` has the rest).
    BenchEntryBrief {
        benchmark_id: String, entry_id: String, name: String, status: BenchEntryStatus,
        done: u64, total: u64, @opt score: Option<f32>,
    }
    /// `delete_benchmark` result.
    BenchDeleted { benchmark_id: String, deleted: bool }
    /// One side (baseline or candidate) of a [`BenchCompareResult`].
    BenchCompareSide {
        entry_id: String, name: String, kind: String, score: f32, partial: bool, images: u64,
        conditions: bool, stale: bool, map50_95: f32, ci95: [f32; 2], @opt ms_per_image: Option<f32>,
    }
    /// Accuracy deltas on the unchanged images (`candidate - baseline`).
    BenchAccuracyDelta {
        baseline_map50_95: f32, candidate_map50_95: f32, map50_95_delta: f32, ci_overlap: bool,
        map50_delta: f32, map75_delta: f32, precision_delta: f32, recall_delta: f32,
    }
    /// One axis of a head-to-head comparison (`candidate - baseline`).
    BenchAxisDelta { axis: BenchAxis, weight: f32, baseline: Option<f32>, candidate: Option<f32>, delta: Option<f32> }
    /// Speed comparison for entries that measured wall time per image.
    BenchSpeedDelta {
        baseline_ms_per_image: Option<f32>, candidate_ms_per_image: Option<f32>,
        delta_ms_per_image: Option<f32>, speedup: Option<f32>,
        @opt baseline_device: Option<String>, @opt candidate_device: Option<String>,
    }
    /// One severity level of a condition comparison (`candidate - baseline`).
    BenchSeverityDelta {
        severity: u8, baseline_map50_95: Option<f32>, candidate_map50_95: Option<f32>, map50_95_delta: Option<f32>,
        baseline_retention: Option<f32>, candidate_retention: Option<f32>, retention_delta: Option<f32>,
    }
    /// One stress condition in a head-to-head comparison.
    BenchConditionDelta {
        condition: String, weight: f32, match_kind: BenchConditionMatch, baseline_retention: Option<f32>,
        candidate_retention: Option<f32>, retention_delta: Option<f32>, severities: Vec<BenchSeverityDelta>,
    }
    /// Head-to-head comparison of two finished benchmark entries (`candidate - baseline`).
    BenchCompareResult {
        benchmark_id: String, benchmark_name: String, @map baseline: BenchCompareSide, @map candidate: BenchCompareSide,
        score_delta: f32, @map accuracy: BenchAccuracyDelta, @map_vec axes: Vec<BenchAxisDelta>,
        ece_delta: Option<f32>, mean_iou_delta: Option<f32>, self_labeling_recall_delta: f32,
        @opt_map speed: Option<BenchSpeedDelta>, @map_vec conditions: Vec<BenchConditionDelta>, @vec warnings: Vec<String>,
    }
}

impl From<BenchEntryState> for BenchEntryBrief {
    fn from(s: BenchEntryState) -> BenchEntryBrief {
        let score = s.result.map(|r| r.score).or(s.summary_score);
        map_fields!(s => BenchEntryBrief { benchmark_id, entry_id, name, status, done, total; score: score })
    }
}

id_args! {
    /// `get_benchmark` and `delete_benchmark`.
    BenchmarkIdArgs { benchmark_id => "Benchmark id, e.g. `bn_3f9a0c1e5b7d`." }
}

mcp_args! {
    /// `stop_bench_entry`.
    BenchEntryIdArgs {
        benchmark_id: String => "Benchmark id.",
        entry_id: String => "Entry id, e.g. `be_91c2`.",
    }
    /// `bench_entry`.
    BenchEntryArgs {
        benchmark_id: String => "Benchmark id.",
        entry_id: String => "Entry id.",
        #[serde(default)] #[schemars(range(max = 50))] wait: u32 => "Seconds to wait for a running entry to end before answering (0 to 50).",
    }
    /// Deterministic generated-image benchmark source (procedural shapes via `folo-data`, no dataset required).
    #[serde(deny_unknown_fields)]
    GeneratedBenchSourceArgs {
        #[serde(default)] #[schemars(range(min = 1, max = 5000))] images: Option<u32> => "Scenes (1..=5000, default 64).",
        #[serde(default)] classes: Option<Vec<String>> => "Class names (1..=8, default circle/square/triangle).",
        #[serde(default)] #[schemars(range(min = 32, max = 4096))] imgsz: Option<u32> => "Long side in px (32..=4096, default 640).",
        #[serde(default)] vary_aspect: bool => "Mix aspect ratios instead of square.",
    }
    /// `create_benchmark`: from a dataset split, a labeling job's labeled images, or deterministic generated scenes.
    CreateBenchmarkArgs {
        name: String => "Name.",
        #[serde(default)] dataset_id: Option<String> => "A dataset (with split, default val).",
        #[serde(default)] split: Option<Split> => "The dataset's split.",
        #[serde(default)] label_job_id: Option<String> => "Or a labeling job's labeled images.",
        #[serde(default)] generated: Option<GeneratedBenchSourceArgs> => "Or deterministic generated scenes.",
        #[serde(default)] description: String => "What it stands for (camera, hard cases).",
        #[serde(default)] max_images: Option<u32> => "At most this many images (1 to 5000, default 500; for `generated`, default 64).",
        #[serde(default)] seed: u64 => "Seed of the sample, generated scenes, and conditions.",
        #[serde(default)] plan: Option<BenchPlanArgs> => "The plan (default: bench_catalog's default_plan).",
    }
    /// A plan: the conditions to run (bench_catalog lists them).
    #[serde(deny_unknown_fields)]
    BenchPlanArgs {
        conditions: Vec<BenchPlanConditionArgs> => "Each at most once; [] runs the unchanged images only.",
    }
    /// One condition of a plan.
    #[serde(deny_unknown_fields)]
    BenchPlanConditionArgs {
        condition: String => "Condition id.",
        severities: Vec<u8> => "1 to 5 distinct severities in 1..=5, ascending.",
        #[serde(default)] weight: Option<f32> => "Weight in the robustness axis (0 to 10, default 1).",
    }
    /// `start_bench_entry`: a model of the store, or a file of predictions made elsewhere.
    StartBenchEntryArgs {
        benchmark_id: String => "Benchmark id.",
        #[serde(default)] model_id: Option<String> => "A model (list_models).",
        #[serde(default)] predictions_file: Option<String> => "Or a JSON Lines file of {image, condition?, severity?, boxes: [{class, score, x1, y1, x2, y2}]}.",
        #[serde(default)] name: Option<String> => "Leaderboard name (required with predictions_file).",
        #[serde(default)] max_images: Option<u32> => "model_id: the first this many images only.",
        #[serde(default)] conditions: Option<bool> => "model_id: run the plan's conditions (default true).",
        #[serde(default)] scored: Option<bool> => "predictions_file: false without confidences (default true).",
    }
    /// `compare_bench_entries`: head-to-head comparison of two finished entries of one benchmark.
    CompareBenchEntriesArgs {
        benchmark_id: String => "Benchmark id.",
        baseline_entry_id: String => "Baseline entry id (reference, e.g. `be_91c2`).",
        candidate_entry_id: String => "Candidate entry id (compared against baseline; deltas are `candidate - baseline`, where higher is better\nfor score/accuracy/robustness/IoU and lower is better for `ece_delta` and `delta_ms_per_image`).",
    }
}

impl From<BenchPlanArgs> for BenchPlan {
    fn from(p: BenchPlanArgs) -> BenchPlan {
        let conditions = p
            .conditions
            .into_iter()
            .map(|c| BenchPlanCondition {
                condition: c.condition,
                severities: c.severities,
                weight: c.weight.unwrap_or(1.0),
                why: None,
            })
            .collect();
        BenchPlan { conditions, rationale: None, designed_by: None }
    }
}
