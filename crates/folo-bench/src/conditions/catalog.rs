//! What each condition is: its id, name, group, description and parameters, and the docs table of them.

use folo_api::{BenchCondition, BenchConditionGroup};

use super::{
    CAST_RED, Condition, DEFOCUS_SIGMA, DISTANCE_SCALE, HAZE_SIGMA, HAZE_TRANSMISSION, JPEG_QUALITY,
    LOW_CONTRAST_KEEP, LOW_LIGHT_GAIN, LOW_LIGHT_NOISE, LOW_RESOLUTION_FACTOR, MOTION_LENGTH, OCCLUSION_AREA,
    OVEREXPOSURE_GAIN, SENSOR_NOISE_SIGMA,
};

impl Condition {
    /// The stable id, e.g. `low_light` ([`folo_api::BenchCondition::id`]).
    pub fn id(self) -> &'static str {
        self.meta().0
    }

    /// The condition with this id (exact, case-sensitive); `None` for anything else.
    pub fn parse(id: &str) -> Option<Condition> {
        Condition::ALL.into_iter().find(|c| c.id() == id)
    }

    /// The display name, e.g. `Low light`.
    pub fn name(self) -> &'static str {
        self.meta().1
    }

    /// What kind of trouble it is.
    pub fn group(self) -> BenchConditionGroup {
        self.meta().2
    }

    /// What it does to an image and what it stands for, in a sentence, for users.
    pub fn description(self) -> &'static str {
        self.meta().3
    }

    /// The condition as the catalog lists it.
    pub fn info(self) -> BenchCondition {
        let (id, name, group, description) = self.meta();
        BenchCondition { id: id.into(), name: name.into(), group, description: description.into() }
    }

    /// Whether the condition moves the true boxes (only [`Condition::Distance`] does).
    pub fn moves_boxes(self) -> bool {
        self == Condition::Distance
    }

    /// The parameter the tables set, as docs/BENCH.md names it, and its value at each severity.
    fn parameters(self) -> (&'static str, [String; 5]) {
        let plain = |v: f32| format!("{v}");
        let mul = |v: f32| format!("×{v}");
        match self {
            Condition::LowLight => (
                "gain in linear light, noise `n` (σ = n·√(signal + 0.004))",
                std::array::from_fn(|i| format!("×{} n {}", LOW_LIGHT_GAIN[i], LOW_LIGHT_NOISE[i])),
            ),
            Condition::Overexposure => ("gain in linear light, clipped", OVEREXPOSURE_GAIN.map(mul)),
            Condition::LowContrast => {
                ("share of the deviation from the mean kept", LOW_CONTRAST_KEEP.map(plain))
            }
            Condition::Defocus => ("Gaussian σ, px at 640", DEFOCUS_SIGMA.map(plain)),
            Condition::MotionBlur => ("length, px at 640", MOTION_LENGTH.map(plain)),
            Condition::SensorNoise => ("σ, of 255", SENSOR_NOISE_SIGMA.map(plain)),
            Condition::Haze => (
                "transmission `t`, blur σ px at 640",
                std::array::from_fn(|i| format!("t {} σ {}", HAZE_TRANSMISSION[i], HAZE_SIGMA[i])),
            ),
            Condition::ColorCast => ("red kept in linear light", CAST_RED.map(mul)),
            Condition::Jpeg => ("quality", JPEG_QUALITY.map(|q| q.to_string())),
            Condition::LowResolution => {
                ("downscale factor at 640 (at least 1)", LOW_RESOLUTION_FACTOR.map(|v| format!("{v}×")))
            }
            Condition::Distance => ("scale of the scene", DISTANCE_SCALE.map(mul)),
            Condition::Occlusion => {
                ("share of each box covered", OCCLUSION_AREA.map(|v| format!("{}%", (v * 100.0).round())))
            }
        }
    }
}

/// The conditions table of docs/BENCH.md (between its `conditions:begin` / `conditions:end` markers), rendered
/// from the parameter tables.
pub fn markdown_table() -> String {
    let mut s = String::from(
        "| id | Name | Group | What it does | Parameter | 1 | 2 | 3 | 4 | 5 |\n\
         |---|---|---|---|---|---|---|---|---|---|\n",
    );
    for c in Condition::ALL {
        let (param, values) = c.parameters();
        let group = c.group().as_str();
        s.push_str(&format!("| `{}` | {} | {group} | {} | {param} |", c.id(), c.name(), c.description()));
        for v in values {
            s.push_str(&format!(" {v} |"));
        }
        s.push('\n');
    }
    s
}
