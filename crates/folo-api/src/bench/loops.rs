//! Self-improvement loops: a model labels a pool, a student trains on those labels, the benchmark grades it.

use serde::{Deserialize, Serialize};

#[cfg(doc)]
use crate::BenchSelfLabeling;
use crate::BenchSource;

api_enums! {
    /// Where a [`BenchLoop`] stands.
    #[serde(rename_all = "lowercase")]
    [Hash]
    BenchLoopStatus {
        Running => "Working through its generations.", Stopping => "A stop was requested.",
        Done => "Every generation ran.", Failed => "Ended on an error; `error` says why.",
        Stopped => "Stopped on request.",
    }
    /// What a running loop is doing.
    #[serde(rename_all = "lowercase")]
    [Hash]
    BenchLoopPhase {
        Benchmarking => "Running the benchmark on the generation's model.",
        Labeling => "The teacher is labeling the pool.",
        Training => "The student is training on those labels.",
    }
    /// How a loop came out: the last generation against the first teacher, on mAP@0.5:0.95 of the unchanged images.
    #[serde(rename_all = "lowercase")]
    [Hash]
    BenchLoopVerdict {
        Improved => "Above the teacher's 95% interval: the model's own labels made a better model.",
        Held => "Inside it: no measurable change.", Regressed => "Below it.",
    }
}

impl BenchLoopStatus {
    /// True while the loop runs.
    pub fn is_active(self) -> bool {
        matches!(self, BenchLoopStatus::Running | BenchLoopStatus::Stopping)
    }
}

api_structs! {
    /// `POST /api/bench/benchmarks/{id}/loops`: test whether a model can teach its successor. Each generation, the current model labels the pool by itself, a student trains on those labels alone, and the benchmark grades the student, which becomes the next generation's teacher. No true label enters training or model selection.
    StartBenchLoop {
        #[serde(default)] pub name: Option<String> => "Display name; absent names it after the teacher.",
        pub teacher: String => "The first teacher: a model of this server.",
        pub pool: BenchSource => "The unlabeled images the teachers label. Its own labels are never read; images that are also in the benchmark are left out.",
        #[serde(default)] pub generations: Option<u32> => "Generations to run, 1 to 5 (default 1).",
        #[serde(default)] pub min_confidence: Option<f32> => "Keep a teacher's detections from this confidence up; absent uses the threshold its own benchmark entry found ([`BenchSelfLabeling::threshold`]). A teacher whose entry has none ends the loop before labeling: a loop never guesses a confidence.",
        #[serde(default)] pub student: BenchStudent => "How the students train.",
    }
    /// How the students of a loop train: the fields of `TrainConfig` a loop lets you choose.
    [Default]
    BenchStudent {
        #[serde(default)] pub arch: Option<String> => "Architecture, e.g. `folo-s`; absent uses the first teacher's. A larger one is \"the next bigger model\".",
        #[serde(default)] pub epochs: Option<u32> => "Epochs per generation (default 30).",
        #[serde(default)] pub imgsz: Option<u32> => "Image size (default: the first teacher's).",
        #[serde(default)] pub batch: Option<u32> => "Batch size (default: `TrainConfig`'s).",
        #[serde(default)] pub device: Option<String> => "Device (default `auto`).",
        #[serde(default)] pub weights: Option<String> => "Starting weights as `TrainConfig.weights` takes them; absent trains from scratch.",
        #[serde(default)] pub seed: u64 => "Seed (default 0), at most 2^53 − 1.",
    }
    /// A self-improvement loop of a benchmark.
    BenchLoop {
        pub id: String => "Opaque id, e.g. `bl_07d1`.", pub bench_id: String => "The benchmark.",
        pub name: String => "Display name.", pub status: BenchLoopStatus => "Where it stands.",
        pub phase: Option<BenchLoopPhase> => "What it is doing; `null` once it has ended.",
        pub created: String => "RFC 3339 time it was started.",
        pub finished: Option<String> => "RFC 3339 time it ended; `null` while it runs.",
        pub config: StartBenchLoop => "The request, defaults filled in.",
        pub generations: Vec<BenchGeneration> => "Generation 0 (the first teacher), then one per student, as far as the loop has come.",
        pub verdict: Option<BenchLoopVerdict> => "How it came out; `null` until `done`.",
        pub error: Option<String> => "Why it failed (`status: failed`), else `null`.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub hint: Option<String> => "How to fix `error`, when there is something useful to say.",
    }
    /// One generation of a [`BenchLoop`].
    BenchGeneration {
        pub generation: u32 => "0 for the first teacher, then 1, 2, ...",
        pub labels: Option<BenchLabels> => "The labels its teacher made for it; `null` for generation 0 and until they are made.",
        pub run_id: Option<String> => "The training run of this generation's model; `null` for generation 0 and until it starts.",
        pub model_id: Option<String> => "The generation's model; `null` until its training has finished.",
        pub model_name: Option<String> => "The model's name.",
        pub entry_id: Option<String> => "Its benchmark entry; `null` until it is started.",
        pub score: Option<f32> => "Its score; `null` until the entry is done.",
        pub map50_95: Option<f32> => "Its mAP@0.5:0.95 on the unchanged images.",
        pub ci95: Option<[f32; 2]> => "That number's 95% interval.",
    }
    /// The labels a teacher made of a loop's pool.
    BenchLabels {
        pub threshold: f32 => "The confidence from which detections were kept.",
        pub images: u64 => "Images of the pool the teacher looked at.",
        pub labeled_images: u64 => "Of those, images it kept at least one box on: the student's dataset. An image it kept nothing on is left out (its silence is not a label).",
        pub boxes: u64 => "Boxes kept.",
        pub excluded: u64 => "Pool images left out because the benchmark has them.",
        pub dataset_id: String => "The dataset written from them (train and val both from the pool, both with the teacher's labels).",
    }
    /// `GET /api/bench/benchmarks/{id}/loops`.
    BenchLoopList { pub loops: Vec<BenchLoop> => "Loops, newest first." }
}
