//! Entries: who runs a benchmark (a model, a coding agent or external predictions), how far an entry is, and
//! its score.

use serde::{Deserialize, Serialize};

#[cfg(doc)]
use crate::BenchImage;
use crate::{BenchAxis, LabelAgentId, LabelEffort, LabelUsage};

/// Who a new entry is ([`StartBenchEntry::contestant`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BenchContestantSpec {
    /// A model of this server (`GET /api/models`), run by FOLO.
    Model {
        /// The model.
        model_id: String,
    },
    /// A coding agent on the server's machine (`GET /api/label/agents`), asked for boxes as agent labeling asks.
    Agent {
        /// The agent.
        agent: LabelAgentId,
        /// Its model; absent or `null` uses the agent's default.
        #[serde(default)]
        model: Option<String>,
        /// Reasoning effort; absent or `null` uses the agent's default.
        #[serde(default)]
        effort: Option<LabelEffort>,
    },
    /// Any other vision model: its predictions on the benchmark's images, made wherever it runs.
    External {
        /// False when the model gives no confidences (every `score` is then taken as 1 and the axes that need
        /// confidences are not measured). Default true.
        #[serde(default = "crate::default_true")]
        scored: bool,
        /// False (the default): `predictions` is the whole entry, scored in the request. True: the entry is
        /// created `running` to be filled in parts (`POST …/entries/{entry_id}/predictions`) and scored by
        /// `POST …/entries/{entry_id}/finish`; `predictions` here, if any, is its first part.
        #[serde(default)]
        open: bool,
        /// One record per image and condition it ran (at most 1000 boxes each). Every unchanged image must be
        /// answered for (an image with nothing found has an empty `boxes`); a condition of the plan is either
        /// answered for every image at every planned severity or left out entirely.
        #[serde(default)]
        predictions: Vec<BenchPrediction>,
    },
}

/// Who an entry is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BenchContestant {
    /// A model of this server.
    Model {
        /// The model (it may have been deleted since).
        model_id: String,
        /// Its architecture, e.g. `folo-n`.
        arch: String,
        /// Its parameter count.
        params: u64,
        /// Its inference size in pixels.
        imgsz: u32,
    },
    /// A coding agent.
    Agent {
        /// The agent.
        agent: LabelAgentId,
        /// The model it was asked for; `null` means the CLI's default.
        model: Option<String>,
        /// Reasoning effort.
        effort: LabelEffort,
    },
    /// Predictions made elsewhere.
    External,
}

api_enums! {
    /// Where a [`BenchEntry`] stands.
    #[serde(rename_all = "lowercase")]
    [Hash]
    BenchEntryStatus {
        Queued = "queued" => "Waiting for the entries ahead of it.", Running = "running" => "Running the benchmark.",
        Stopping = "stopping" => "A stop was requested.", Done = "done" => "Finished and scored.",
        Failed = "failed" => "Ended on an error; `error` says why.", Stopped = "stopped" => "Stopped on request; nothing was scored.",
    }
}

impl BenchEntryStatus {
    /// True while the entry waits or runs.
    pub fn is_active(self) -> bool {
        matches!(self, BenchEntryStatus::Queued | BenchEntryStatus::Running | BenchEntryStatus::Stopping)
    }
}

api_structs! {
    /// A detection: a box, its class and how sure the contestant is.
    [Copy]
    BenchDetection {
        pub class: u32 => "Class index into the benchmark's classes.",
        #[serde(default = "crate::default_one_f32")] pub score: f32 => "Confidence in `0..=1`; 1 when absent, and for a contestant that gives none.",
        pub x1: f32 => "Left.", pub y1: f32 => "Top.", pub x2: f32 => "Right.", pub y2: f32 => "Bottom.",
    }
    /// The detections of one image under one condition, as an external contestant submits them.
    BenchPrediction {
        pub image: String => "A [`BenchImage::id`].",
        #[serde(default)] pub condition: Option<String> => "The condition the image was fetched under; absent or `null` for the unchanged image.",
        #[serde(default)] pub severity: Option<u8> => "Its severity (required with `condition`).",
        pub boxes: Vec<BenchDetection> => "What the model found, in pixels of the image as it was served.",
    }
    /// `POST /api/bench/benchmarks/{id}/entries/{entry_id}/predictions`: a part of an open external entry.
    BenchPredictions { pub predictions: Vec<BenchPrediction> => "Records not sent before, in any order (see [`BenchContestantSpec::External`])." }
    /// `POST /api/bench/benchmarks/{id}/entries`: run a contestant on the benchmark.
    StartBenchEntry {
        pub contestant: BenchContestantSpec => "Who runs.",
        #[serde(default)] pub name: Option<String> => "The entry's name on the leaderboard; absent uses the model's name, or the agent's and its model's. Required for an external contestant.",
        #[serde(default)] pub max_images: Option<u32> =>
            "Run only the first this many images of the benchmark (its order is a seeded shuffle, so a prefix is a fair sample). Absent: every image for a model, 48 for an agent. Not for an external contestant.",
        #[serde(default)] pub conditions: Option<bool> =>
            "Whether to run the plan's conditions, not only the unchanged images. Absent: true for a model, false for an agent (every condition is another call per image). Not for an external contestant.",
    }
    /// How far a running entry is.
    [Default, Eq]
    BenchProgress {
        pub done: u64 => "Images answered so far, over all conditions.",
        pub total: u64 => "Images to answer: the entry's images times one plus its conditions' severities.",
        pub condition: Option<String> => "The condition being run; `null` for the unchanged images.",
        pub severity: Option<u8> => "Its severity.",
    }
    /// A contestant's run of a benchmark, on its leaderboard.
    BenchEntry {
        pub id: String => "Opaque id, e.g. `be_91c2`.", pub bench_id: String => "The benchmark.",
        pub name: String => "Name on the leaderboard.", pub contestant: BenchContestant => "Who ran.",
        pub status: BenchEntryStatus => "Where it stands.",
        pub created: String => "RFC 3339 time it was created, to the millisecond (`2026-11-10T07:22:50.123Z`) and later than every entry the benchmark already had: sorting by it is the order the entries were made in.",
        pub finished: Option<String> => "RFC 3339 time it finished, failed or was stopped; `null` until then.",
        pub progress: BenchProgress => "How far it is.",
        pub images: u64 => "Images it runs: all of the benchmark's, or a prefix ([`StartBenchEntry::max_images`]).",
        pub conditions: bool => "Whether it runs the plan's conditions.",
        pub scored: bool => "Whether the contestant gives confidences.",
        pub fingerprint: String => "The benchmark's fingerprint when the entry ran.",
        pub missing_classes: Vec<String> => "Classes of the benchmark the contestant does not know (a model matched by class name); its AP on them is 0.",
        pub score: Option<BenchScore> => "The score; `null` until `done`.",
        pub map50_95: Option<f32> => "mAP@0.5:0.95 on the unchanged images, repeated here for lists; `null` until `done`.",
        #[serde(default)] pub ci95: Option<[f32; 2]> => "The 95% interval of `map50_95` (`BenchResult.accuracy.ci95`), repeated here for lists; `null` until `done`.",
        #[serde(default)] pub conditions_run: u32 =>
            "How many of the plan's conditions the entry ran completely (every planned severity, every image it runs; for an external entry, the conditions its predictions answered); 0 when none, and until `done`.",
        #[serde(default)] pub speed: Option<BenchSpeed> => "How fast the model ran (a model contestant, once `done`).",
        #[serde(default)] pub usage: Option<LabelUsage> => "What the agent's calls used (an agent contestant).",
        pub error: Option<String> => "Why it failed (`status: failed`), else `null`.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub hint: Option<String> => "How to fix `error`, when there is something useful to say.",
    }
    /// How fast a model contestant ran on the server. Not part of the score: it depends on the machine.
    BenchSpeed {
        pub device: String => "The device, e.g. `gpu:0`.",
        pub ms_per_image: f32 => "Wall time per image on the unchanged images, decode to boxes, in milliseconds, in batches and without the first one (which pays for loading the model): a throughput, not the latency of a single image.",
    }
    /// The score of an entry: one number and what it is made of.
    BenchScore {
        pub total: f32 => "`0..=100`: the weighted mean of the measured axes, times 100.",
        pub partial: bool => "True when an axis was not measured (no confidences, conditions not run) or the entry ran a part of the images: the total is then over what was measured and compares loosely with complete entries.",
        pub axes: Vec<BenchAxisScore> => "Every axis in [`BenchAxis::ALL`] order.",
    }
    /// One axis of a [`BenchScore`].
    [Copy]
    BenchAxisScore {
        pub axis: BenchAxis => "The axis.",
        pub value: Option<f32> => "`0..=1`; `null` when it was not measured.",
        pub weight: f32 => "Its share of the score.",
    }
    /// `GET /api/bench/benchmarks/{id}/entries`.
    BenchEntryList {
        pub entries: Vec<BenchEntry> =>
            "The leaderboard: finished complete entries with the benchmark's fingerprint by score, highest first; then finished partial ones by score; then finished entries with another fingerprint by score; equal scores keep the older entry first; then the unfinished ones (and failed and stopped), newest first.",
    }
}
