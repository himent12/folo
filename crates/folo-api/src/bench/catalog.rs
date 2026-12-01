//! The catalog of `GET /api/bench/catalog`: the stress conditions and the axes of the score.

use serde::{Deserialize, Serialize};

use crate::BenchPlan;
#[cfg(doc)]
use crate::{BENCH_SEVERITIES, BenchPlanCondition};

api_enums! {
    /// What kind of trouble a [`BenchCondition`] is.
    #[serde(rename_all = "lowercase")]
    [Hash]
    BenchConditionGroup {
        Light => "Too little or too much light, flat contrast.",
        Blur => "Defocus and motion.",
        Noise => "Sensor noise.",
        Medium => "What is between the camera and the scene: haze, fog, murky water, a colour cast.",
        Digital => "What the pipeline does to the image: compression, low resolution.",
        Geometry => "Where the objects are: far away, partly hidden.",
    }
    /// An axis of the score. docs/BENCH.md defines each one.
    #[serde(rename_all = "snake_case")]
    [Hash]
    BenchAxis {
        Accuracy => "mAP@0.5:0.95 on the unchanged images.",
        Robustness => "The share of that accuracy kept under the plan's conditions.",
        SelfLabeling => "The share of all objects the contestant labels by itself while at least 9 in 10 of its labels are right.",
        Calibration => "How well confidence predicts being right (1 − expected calibration error).",
        Localization => "How tight the boxes of correct detections are.",
    }
}

enum_str!(BenchAxis [ALL] {
    Accuracy => "accuracy", Robustness => "robustness", SelfLabeling => "self_labeling",
    Calibration => "calibration", Localization => "localization",
});

impl BenchAxis {
    /// The axis's share of the score when every axis is measured; the five sum to 1.
    pub fn weight(self) -> f32 {
        match self {
            BenchAxis::Accuracy => 0.35,
            BenchAxis::Robustness => 0.25,
            BenchAxis::SelfLabeling => 0.20,
            BenchAxis::Calibration | BenchAxis::Localization => 0.10,
        }
    }
}

api_structs! {
    /// `GET /api/bench/catalog`: what a benchmark can be made of and how it is scored.
    BenchCatalog {
        pub conditions: Vec<BenchCondition> => "Every stress condition, in display order.",
        pub severities: u8 => "The highest severity ([`BENCH_SEVERITIES`]).",
        pub default_plan: BenchPlan => "The plan a benchmark gets when it names none.",
        pub axes: Vec<BenchAxisInfo> => "The axes of the score, in display order, with their weights.",
    }
    /// One stress condition: a deterministic change to an image that keeps its size, at severities 1 to [`BENCH_SEVERITIES`].
    [Eq]
    BenchCondition {
        pub id: String => "Stable id, e.g. `haze`; what a [`BenchPlanCondition`] names.",
        pub name: String => "Display name, e.g. `Haze`.",
        pub group: BenchConditionGroup => "Its group.",
        pub description: String => "What it does to an image and what it stands for, in a sentence.",
    }
    /// An axis as the catalog lists it.
    BenchAxisInfo {
        pub axis: BenchAxis => "The axis.", pub name: String => "Display name, e.g. `Self-labeling`.",
        pub weight: f32 => "Its share of the score ([`BenchAxis::weight`]).",
        pub description: String => "What it measures, in a sentence.",
    }
}
