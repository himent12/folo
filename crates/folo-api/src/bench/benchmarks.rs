//! Benchmarks: their plans, sources and images, and the requests that make, change and design them.

use serde::{Deserialize, Serialize};

use crate::{BBox, LabelAgentId, LabelEffort, LabelUsage, Split};
#[cfg(doc)]
use crate::{BenchCatalog, BenchCondition};

/// Where a set of images comes from: a benchmark's images with their truth, or a self-improvement loop's pool
/// (whose labels, if it has any, are never read).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BenchSource {
    /// A split of a registered dataset.
    Dataset {
        /// The dataset.
        dataset_id: String,
        /// The split (a benchmark defaults to `val`, a pool to `train`).
        #[serde(default)]
        split: Option<Split>,
    },
    /// The images of a labeling job (docs/LABELING.md). A benchmark takes its labeled images, boxes included.
    LabelJob {
        /// The job.
        job_id: String,
    },
}

api_structs! {
    /// Which conditions a benchmark runs, how hard and how much each counts.
    [Default]
    BenchPlan {
        pub conditions: Vec<BenchPlanCondition> => "The conditions, each at most once. An empty plan runs the unchanged images only (no robustness axis).",
        #[serde(default)] pub rationale: Option<String> => "Why this plan fits the benchmark, when someone said (an agent's design does).",
        #[serde(default)] pub designed_by: Option<BenchDesigner> => "The agent that proposed the plan; `null` for the default plan and for one written by hand.",
    }
    /// One condition of a [`BenchPlan`].
    BenchPlanCondition {
        pub condition: String => "A [`BenchCondition::id`].",
        pub severities: Vec<u8> => "The severities to run: 1 to 5 distinct values in `1..=5`, ascending.",
        #[serde(default = "crate::default_one_f32")] pub weight: f32 => "How much the condition counts in the robustness axis, relative to the others (`0 < weight <= 10`).",
        #[serde(default)] pub why: Option<String> => "Why it is in the plan, when someone said.",
    }
    /// The agent behind a designed [`BenchPlan`].
    [Eq]
    BenchDesigner {
        pub agent: LabelAgentId => "The agent.",
        pub model: Option<String> => "The model it was asked for; `null` means the CLI's default.",
    }
    /// `GET /api/bench/benchmarks`.
    BenchList { pub benchmarks: Vec<Bench> => "Benchmarks, newest first." }
    /// A benchmark: images with their true boxes, copied in and frozen, and the plan of conditions to run them under. Its images and truth never change; its plan can change only while it has no `done` and no active entry.
    Bench {
        pub id: String => "Opaque id, e.g. `bn_3f9a0c1e5b7d` (random, never reused).",
        pub name: String => "Display name.",
        pub description: String => "What the benchmark stands for, in the user's words: where the camera is, what makes the job hard (may be empty). An agent that designs the plan reads it.",
        pub classes: Vec<String> => "Class names; a box's `class` indexes this list.",
        pub created: String => "RFC 3339 creation time.",
        pub source: BenchSource => "Where the images came from.",
        pub source_name: String => "The source's display name when the benchmark was made (the dataset's or the labeling job's).",
        pub images: u64 => "Images.", pub boxes: u64 => "True boxes over all images.",
        pub class_boxes: Vec<u64> => "True boxes per class, aligned with `classes`.",
        pub plan: BenchPlan => "The conditions to run.",
        pub seed: u64 => "Seed of everything random in the benchmark (which images were sampled, where noise falls); at most 2^53 − 1.",
        pub fingerprint: String => "Identifies the benchmark's content: a hash of its images, truth, plan and seed and of the engine that grades (`folo_bench::ENGINE_VERSION`), as hex. Two entries are comparable when their fingerprints agree.",
        pub entries: u64 => "Entries, whatever their status.",
        pub best: Option<BenchBest> => "The leaderboard's first entry when it is finished and has this fingerprint: the complete entry with the highest score (the older one of equal scores), else the partial one; `null` before the first.",
        #[serde(default)] pub active: bool =>
            "True while an entry of the benchmark is queued, running or stopping, or a loop of it is running or stopping (deleting it is then `409 bench_active`). A `bench` event is sent when it changes.",
    }
    /// The leading entry of a [`Bench`].
    BenchBest {
        pub entry_id: String => "The entry.", pub name: String => "Its name.", pub score: f32 => "Its score, `0..=100`.",
        #[serde(default)] pub partial: bool => "Its `score.partial`: the score compares only loosely with complete entries.",
    }
    /// `POST /api/bench/benchmarks`: a new benchmark.
    CreateBench {
        pub name: String => "Display name.",
        #[serde(default)] pub description: String => "What the benchmark stands for (see [`Bench::description`]).",
        pub source: BenchSource => "The images and their truth.",
        #[serde(default)] pub max_images: Option<u32> => "At most this many images (1 to 5000, default 500), sampled with `seed` when the source has more.",
        #[serde(default)] pub seed: u64 => "Seed (default 0), at most 2^53 − 1 (the largest integer a browser holds exactly).",
        #[serde(default)] pub plan: Option<BenchPlan> => "The plan; absent uses [`BenchCatalog::default_plan`].",
    }
    /// `PUT /api/bench/benchmarks/{id}`: the fields to change (absent ones stay).
    [Default]
    UpdateBench {
        #[serde(default)] pub name: Option<String> => "New display name.",
        #[serde(default)] pub description: Option<String> => "New description.",
        #[serde(default)] pub plan: Option<BenchPlan> =>
            "New plan. Only while the benchmark has no `done` and no active entry (`409 bench_frozen` otherwise; failed and stopped entries do not count).",
    }
    /// `POST /api/bench/benchmarks/{id}/design`: ask a coding agent to propose the plan.
    DesignBench {
        pub agent: LabelAgentId => "The agent to ask.",
        #[serde(default)] pub model: Option<String> => "Its model; absent or `null` uses the agent's default.",
        #[serde(default)] pub effort: Option<LabelEffort> => "Reasoning effort; absent or `null` uses the agent's default.",
        #[serde(default)] pub note: String => "Anything to add to the benchmark's description for this request.",
    }
    /// Answer of `POST /api/bench/benchmarks/{id}/design`: a proposal, not saved until it is `PUT`.
    BenchDesign {
        pub plan: BenchPlan => "The proposed plan, valid as it is (`designed_by` and `rationale` set).",
        pub usage: LabelUsage => "What the call used.",
    }
    /// One image of a [`Bench`] with its truth.
    BenchImage {
        pub id: String => "Opaque id, unique within the benchmark.",
        pub file: String => "File name, unique within the benchmark.",
        pub width: u32 => "Width in pixels (after EXIF orientation); the same under every condition.",
        pub height: u32 => "Height in pixels.",
        pub boxes: Vec<BBox> => "The true boxes, pixel `xyxy`, under the condition asked for (a geometric condition moves them).",
    }
    /// `GET /api/bench/benchmarks/{id}/images`.
    BenchImagePage {
        pub total: u64 => "All images of the benchmark (before `offset` / `limit`).",
        pub images: Vec<BenchImage> => "This page, in the benchmark's order.",
    }
}
