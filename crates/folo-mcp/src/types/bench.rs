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
    BenchCatalogResult {
        pub conditions: Vec<BenchConditionInfo>, pub severities: u8,
        pub default_plan: Vec<BenchPlanRow>, pub axes: Vec<BenchAxisWeight>,
    }
    /// One condition of the catalog.
    BenchConditionInfo { pub id: String, pub group: String, pub description: String }
    /// An axis and its share of the score.
    BenchAxisWeight { pub axis: BenchAxis, pub weight: f32 }
    /// One condition of a plan.
    BenchPlanRow { pub condition: String, pub severities: Vec<u8>, pub weight: f32 }
    /// A benchmark in a list.
    BenchSummary {
        pub id: String, pub name: String, pub source_name: String, pub images: u64,
        pub num_classes: usize, pub conditions: usize, pub entries: u64,
        pub best: Option<BenchBest>, pub active: bool,
    }
    /// A benchmark with its plan and its leaderboard.
    BenchDetail {
        pub id: String, pub name: String, pub description: String,
        #[schemars(with = "Map<String, Value>")] pub source: BenchSource,
        pub source_name: String, pub classes: Vec<String>, pub images: u64, pub boxes: u64,
        pub plan: Vec<BenchPlanRow>, pub seed: u64, pub fingerprint: String,
        pub active: bool, pub leaderboard: Vec<BenchEntryRow>,
    }
    /// One entry of a leaderboard.
    BenchEntryRow {
        pub id: String, pub name: String, pub kind: String, pub status: BenchEntryStatus,
        pub score: Option<f32>, pub partial: bool, pub map50_95: Option<f32>,
        pub ci95: Option<[f32; 2]>, pub stale: bool,
    }
    /// An entry: where it stands and, once done, its score.
    BenchEntryState {
        pub benchmark_id: String, pub entry_id: String, pub name: String,
        pub status: BenchEntryStatus, pub done: u64, pub total: u64,
        #[serde(skip_serializing_if = "Option::is_none")] pub condition: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub severity: Option<u8>,
        pub images: u64, pub conditions: bool,
        #[serde(skip_serializing_if = "Vec::is_empty")] pub missing_classes: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub error: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub hint: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(with = "Option<Map<String, Value>>")] pub result: Option<BenchScoreResult>,
        #[serde(skip)] pub(crate) summary_score: Option<f32>,
    }
    /// A finished entry's score, the numbers behind each axis, and one row per condition.
    BenchScoreResult {
        pub score: f32, pub partial: bool, pub axes: Vec<BenchAxisValue>,
        pub accuracy: BenchAccuracySummary, pub conditions: Vec<BenchConditionRow>,
        pub ece: Option<f32>, pub mean_iou: Option<f32>, pub self_labeling: BenchSelfLabelingSummary,
        #[serde(skip_serializing_if = "Option::is_none")] pub ms_per_image: Option<f32>,
    }
    /// One axis of a score.
    BenchAxisValue { pub axis: BenchAxis, pub value: Option<f32>, pub weight: f32 }
    /// Accuracy on the unchanged images.
    BenchAccuracySummary {
        pub map50_95: f32, pub ci95: [f32; 2], pub map50: f32, pub map75: f32,
        pub precision: f32, pub recall: f32, pub best_conf: f32,
    }
    /// One condition of a result.
    BenchConditionRow { pub condition: String, pub weight: f32, pub retention: f32, pub points: Vec<[f32; 3]> }
    /// The self-labeling axis's numbers.
    BenchSelfLabelingSummary {
        pub threshold: Option<f32>, pub precision: f32, pub recall: f32, pub readiness: BenchReadiness,
    }
    /// `start_bench_entry` and `stop_bench_entry` result: where the entry stands (`bench_entry` has the rest).
    BenchEntryBrief {
        pub benchmark_id: String, pub entry_id: String, pub name: String,
        pub status: BenchEntryStatus, pub done: u64, pub total: u64,
        #[serde(skip_serializing_if = "Option::is_none")] pub score: Option<f32>,
    }
    /// `delete_benchmark` result.
    BenchDeleted { pub benchmark_id: String, pub deleted: bool }
    /// One side (baseline or candidate) of a [`BenchCompareResult`].
    BenchCompareSide {
        pub entry_id: String, pub name: String, pub kind: String, pub score: f32, pub partial: bool,
        pub images: u64, pub conditions: bool, pub stale: bool, pub map50_95: f32, pub ci95: [f32; 2],
        #[serde(skip_serializing_if = "Option::is_none")] pub ms_per_image: Option<f32>,
    }
    /// Accuracy deltas on the unchanged images (`candidate - baseline`).
    BenchAccuracyDelta {
        pub baseline_map50_95: f32, pub candidate_map50_95: f32, pub map50_95_delta: f32,
        pub ci_overlap: bool, pub map50_delta: f32, pub map75_delta: f32,
        pub precision_delta: f32, pub recall_delta: f32,
    }
    /// One axis of a head-to-head comparison (`candidate - baseline`).
    BenchAxisDelta {
        pub axis: BenchAxis, pub weight: f32,
        pub baseline: Option<f32>, pub candidate: Option<f32>, pub delta: Option<f32>,
    }
    /// Speed comparison for entries that measured wall time per image.
    BenchSpeedDelta {
        pub baseline_ms_per_image: Option<f32>, pub candidate_ms_per_image: Option<f32>,
        pub delta_ms_per_image: Option<f32>, pub speedup: Option<f32>,
        #[serde(skip_serializing_if = "Option::is_none")] pub baseline_device: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub candidate_device: Option<String>,
    }
    /// One severity level of a condition comparison (`candidate - baseline`).
    BenchSeverityDelta {
        pub severity: u8,
        pub baseline_map50_95: Option<f32>, pub candidate_map50_95: Option<f32>, pub map50_95_delta: Option<f32>,
        pub baseline_retention: Option<f32>, pub candidate_retention: Option<f32>, pub retention_delta: Option<f32>,
    }
    /// One stress condition in a head-to-head comparison.
    BenchConditionDelta {
        pub condition: String, pub weight: f32, pub match_kind: BenchConditionMatch,
        pub baseline_retention: Option<f32>, pub candidate_retention: Option<f32>,
        pub retention_delta: Option<f32>, pub severities: Vec<BenchSeverityDelta>,
    }
    /// Head-to-head comparison of two finished benchmark entries (`candidate - baseline`).
    BenchCompareResult {
        pub benchmark_id: String, pub benchmark_name: String,
        #[schemars(with = "Map<String, Value>")] pub baseline: BenchCompareSide,
        #[schemars(with = "Map<String, Value>")] pub candidate: BenchCompareSide,
        pub score_delta: f32,
        #[schemars(with = "Map<String, Value>")] pub accuracy: BenchAccuracyDelta,
        #[schemars(with = "Vec<Map<String, Value>>")] pub axes: Vec<BenchAxisDelta>,
        pub ece_delta: Option<f32>, pub mean_iou_delta: Option<f32>, pub self_labeling_recall_delta: f32,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(with = "Option<Map<String, Value>>")] pub speed: Option<BenchSpeedDelta>,
        #[schemars(with = "Vec<Map<String, Value>>")] pub conditions: Vec<BenchConditionDelta>,
        #[serde(skip_serializing_if = "Vec::is_empty")] pub warnings: Vec<String>,
    }
}

impl From<BenchEntryState> for BenchEntryBrief {
    fn from(s: BenchEntryState) -> BenchEntryBrief {
        BenchEntryBrief {
            benchmark_id: s.benchmark_id,
            entry_id: s.entry_id,
            name: s.name,
            status: s.status,
            done: s.done,
            total: s.total,
            score: s.result.map(|r| r.score).or(s.summary_score),
        }
    }
}

id_args! { /// `get_benchmark` and `delete_benchmark`.
BenchmarkIdArgs { /// Benchmark id, e.g. `bn_3f9a0c1e5b7d`.
    benchmark_id } }

args_structs! {
    /// `stop_bench_entry`.
    BenchEntryIdArgs {
        /// Benchmark id.
        pub benchmark_id: String,
        /// Entry id, e.g. `be_91c2`.
        pub entry_id: String,
    }
    /// `bench_entry`.
    BenchEntryArgs {
        /// Benchmark id.
        pub benchmark_id: String,
        /// Entry id.
        pub entry_id: String,
        /// Seconds to wait for a running entry to end before answering (0 to 50).
        #[serde(default)] #[schemars(range(max = 50))] pub wait: u32,
    }
    /// Deterministic generated-image benchmark source (procedural shapes via `folo-data`, no dataset required).
    #[serde(deny_unknown_fields)]
    GeneratedBenchSourceArgs {
        /// Scenes (1..=5000, default 64).
        #[serde(default)] #[schemars(range(min = 1, max = 5000))] pub images: Option<u32>,
        /// Class names (1..=8, default circle/square/triangle).
        #[serde(default)] pub classes: Option<Vec<String>>,
        /// Long side in px (32..=4096, default 640).
        #[serde(default)] #[schemars(range(min = 32, max = 4096))] pub imgsz: Option<u32>,
        /// Mix aspect ratios instead of square.
        #[serde(default)] pub vary_aspect: bool,
    }
    /// `create_benchmark`: from a dataset split, a labeling job's labeled images, or deterministic generated scenes.
    CreateBenchmarkArgs {
        /// Name.
        pub name: String,
        /// A dataset (with split, default val).
        #[serde(default)] pub dataset_id: Option<String>,
        /// The dataset's split.
        #[serde(default)] pub split: Option<Split>,
        /// Or a labeling job's labeled images.
        #[serde(default)] pub label_job_id: Option<String>,
        /// Or deterministic generated scenes.
        #[serde(default)] pub generated: Option<GeneratedBenchSourceArgs>,
        /// What it stands for (camera, hard cases).
        #[serde(default)] pub description: String,
        /// At most this many images (1 to 5000, default 500; for `generated`, default 64).
        #[serde(default)] pub max_images: Option<u32>,
        /// Seed of the sample, generated scenes, and conditions.
        #[serde(default)] pub seed: u64,
        /// The plan (default: bench_catalog's default_plan).
        #[serde(default)] pub plan: Option<BenchPlanArgs>,
    }
    /// A plan: the conditions to run (bench_catalog lists them).
    #[serde(deny_unknown_fields)]
    BenchPlanArgs {
        /// Each at most once; [] runs the unchanged images only.
        pub conditions: Vec<BenchPlanConditionArgs>,
    }
    /// One condition of a plan.
    #[serde(deny_unknown_fields)]
    BenchPlanConditionArgs {
        /// Condition id.
        pub condition: String,
        /// 1 to 5 distinct severities in 1..=5, ascending.
        pub severities: Vec<u8>,
        /// Weight in the robustness axis (0 to 10, default 1).
        #[serde(default)] pub weight: Option<f32>,
    }
    /// `start_bench_entry`: a model of the store, or a file of predictions made elsewhere.
    StartBenchEntryArgs {
        /// Benchmark id.
        pub benchmark_id: String,
        /// A model (list_models).
        #[serde(default)] pub model_id: Option<String>,
        /// Or a JSON Lines file of {image, condition?, severity?, boxes: [{class, score, x1, y1, x2, y2}]}.
        #[serde(default)] pub predictions_file: Option<String>,
        /// Leaderboard name (required with predictions_file).
        #[serde(default)] pub name: Option<String>,
        /// model_id: the first this many images only.
        #[serde(default)] pub max_images: Option<u32>,
        /// model_id: run the plan's conditions (default true).
        #[serde(default)] pub conditions: Option<bool>,
        /// predictions_file: false without confidences (default true).
        #[serde(default)] pub scored: Option<bool>,
    }
    /// `compare_bench_entries`: head-to-head comparison of two finished entries of one benchmark.
    CompareBenchEntriesArgs {
        /// Benchmark id.
        pub benchmark_id: String,
        /// Baseline entry id (reference, e.g. `be_91c2`).
        pub baseline_entry_id: String,
        /// Candidate entry id (compared against baseline; deltas are `candidate - baseline`, where higher is better
        /// for score/accuracy/robustness/IoU and lower is better for `ece_delta` and `delta_ms_per_image`).
        pub candidate_entry_id: String,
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
