//! Unified 8-capability Real-World Readiness Scorecard wire types for `folo-bench::omni::readiness`
//! and `folo omni readiness`.
//!
//! Strictly additive and `wasm32`-clean: every floating-point field enforces strict finiteness on
//! both serialization and deserialization so `NaN` / `±inf` can never cross the wire.

use serde::{Deserialize, Deserializer, Serialize, Serializer, de, ser};

/// Engine version of the Omni real-world readiness evaluator (`folo-bench::omni::readiness`).
///
/// Embedded in [`OmniRealWorldScorecard::engine_version`] and its deterministic 128-bit fingerprint.
/// Bump whenever probe definitions, lighting shifts, occlusion spans, or grading thresholds change.
pub const OMNI_READINESS_ENGINE_VERSION: u32 = 1;

#[inline]
fn canonical_finite(v: f64, label: &str) -> Result<f64, String> {
    if v.is_finite() {
        Ok(if v == 0.0 { 0.0 } else { v })
    } else {
        Err(format!("{label} must be finite, got {v}"))
    }
}

mod finite_f64 {
    use super::*;
    pub fn serialize<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64(canonical_finite(*v, "readiness metric").map_err(ser::Error::custom)?)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        canonical_finite(f64::deserialize(d)?, "readiness metric").map_err(de::Error::custom)
    }
}

mod finite_opt_f64 {
    use super::*;
    pub fn serialize<S: Serializer>(v: &Option<f64>, s: S) -> Result<S::Ok, S::Error> {
        match v {
            Some(x) => s.serialize_some(
                &canonical_finite(*x, "optional readiness metric").map_err(ser::Error::custom)?,
            ),
            None => s.serialize_none(),
        }
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
        Option::<f64>::deserialize(d)?
            .map(|x| canonical_finite(x, "optional readiness metric").map_err(de::Error::custom))
            .transpose()
    }
}

fn check_gap((gap, map50): (u32, f64)) -> Result<(u32, f64), String> {
    Ok((gap, canonical_finite(map50, &format!("sustained occlusion metric for gap {gap}"))?))
}

fn check_res((res, map50, detect_ms): ([u32; 2], f64, f64)) -> Result<([u32; 2], f64, f64), String> {
    if !map50.is_finite() || !detect_ms.is_finite() {
        return Err(format!(
            "resolution scaling metrics for {res:?} must be finite, got map50={map50}, detect_ms={detect_ms}"
        ));
    }
    Ok((res, canonical_finite(map50, "")?, canonical_finite(detect_ms, "")?))
}

macro_rules! finite_vec_serde {
    ($mod_name:ident, $item:ty, $check:ident) => {
        mod $mod_name {
            use super::*;
            use serde::ser::SerializeSeq;
            pub fn serialize<S: Serializer>(values: &[$item], s: S) -> Result<S::Ok, S::Error> {
                let mut seq = s.serialize_seq(Some(values.len()))?;
                for &item in values {
                    seq.serialize_element(&$check(item).map_err(ser::Error::custom)?)?;
                }
                seq.end()
            }
            pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<$item>, D::Error> {
                Vec::<$item>::deserialize(d)?
                    .into_iter()
                    .map(|it| $check(it).map_err(de::Error::custom))
                    .collect()
            }
        }
    };
}
finite_vec_serde!(finite_gap_vec, (u32, f64), check_gap);
finite_vec_serde!(finite_res_vec, ([u32; 2], f64, f64), check_res);

api_enums! {
    /// Qualitative readiness tier assigned to each evaluated real-world capability.
    #[serde(rename_all = "snake_case")]
    [Default, Hash]
    ReadinessGrade(ALL, parse) {
        Ready = "ready" => "Meets the configured synthetic probe threshold for this capability.",
        Partial = "partial" => "Shows usable signal on the synthetic probe but falls short of the Ready threshold.",
        Weak = "weak" => "Fails the synthetic capability probe or underperforms the reference baseline.",
        #[default]
        NotEvaluated = "not_evaluated" => "Capability was skipped or had insufficient samples/resolutions to grade.",
    }
}

api_structs! {
    /// Score and readiness verdict for one real-world capability question.
    CapabilityScore {
        pub capability: String => "Stable snake_case capability identifier.",
        pub question: String => "Human-readable real-world readiness question answered by this probe.",
        pub grade: ReadinessGrade => "Assigned readiness tier (`ready`, `partial`, `weak`, or `not_evaluated`).",
        @fin pub primary_metric: f64 => "Primary deterministic metric for this capability.",
        @fin_opt pub baseline_metric: Option<f64> => "Reference baseline metric when a paired baseline was measured.",
        @fin_opt pub delta: Option<f64> => "Signed difference relative to the baseline (`primary - baseline`), when defined.",
        @def pub notes: String => "Short deterministic summary of how this capability performed.",
    }
    /// Unified 8-capability real-world readiness scorecard produced by `folo-bench::omni::readiness`.
    OmniRealWorldScorecard {
        pub engine_version: u32 => "Readiness evaluator engine version (`OMNI_READINESS_ENGINE_VERSION`).",
        pub entry_name: String => "Name of the evaluated model or baseline entry.",
        @def pub capabilities: Vec<CapabilityScore> => "Graded capability verdicts across the real-world readiness probes.",
        @fin pub unseen_lighting_retention: f64 => "Shifted-vs-clean `mAP@0.50` retention ratio under unseen lighting and palette shifts.",
        @def_ser("finite_gap_vec::serialize", "finite_gap_vec::deserialize") pub sustained_occlusion_map50: Vec<(u32, f64)> => "Sustained blackout occlusion `mAP@0.50` keyed by consecutive blackout gap length (e.g. `[1, 4, 8, 16]`).",
        @fin pub passive_action_free_map50: f64 => "Action-free passive observation and neutral-action forecast `mAP@0.50`.",
        @fin pub scene_cut_drop_map50: f64 => "Single-frame `mAP@0.50` drop immediately after a mid-stream scene cut (`0.0` = clean recovery).",
        @def_ser("finite_res_vec::serialize", "finite_res_vec::deserialize") pub resolution_scaling: Vec<([u32; 2], f64, f64)> => "Per-resolution `([width, height], map50, detect_ms)` scaling results.",
        @fin pub vs_tracker_delta_map50: f64 => "Sustained-occlusion `mAP@0.50` delta against the constant-velocity Kalman detector+tracker baseline.",
        pub fingerprint: String => "Deterministic 128-bit lowercase hexadecimal fingerprint (excluding wall-clock `detect_ms`).",
    }
}

impl CapabilityScore {
    /// Returns `true` if every floating-point field in this capability score is finite.
    pub fn is_finite(&self) -> bool {
        self.primary_metric.is_finite()
            && self.baseline_metric.is_none_or(f64::is_finite)
            && self.delta.is_none_or(f64::is_finite)
    }
}

impl OmniRealWorldScorecard {
    /// Returns `true` if every floating-point field in this scorecard is finite.
    pub fn is_finite(&self) -> bool {
        self.capabilities.iter().all(CapabilityScore::is_finite)
            && self.unseen_lighting_retention.is_finite()
            && self.sustained_occlusion_map50.iter().all(|(_, m)| m.is_finite())
            && self.passive_action_free_map50.is_finite()
            && self.scene_cut_drop_map50.is_finite()
            && self.resolution_scaling.iter().all(|(_, m, ms)| m.is_finite() && ms.is_finite())
            && self.vs_tracker_delta_map50.is_finite()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::test_util::{assert_roundtrip, check_wire_enums};

    fn sample_scorecard() -> OmniRealWorldScorecard {
        serde_json::from_value(json!({
            "engine_version": OMNI_READINESS_ENGINE_VERSION, "entry_name": "detector-kalman-tracker",
            "capabilities": [{"capability": "sustained_occlusion", "question": "Maintains boxes?", "grade": "partial",
                "primary_metric": 0.62, "baseline_metric": 0.0, "delta": 0.62, "notes": "gap1=0.95 gap16=0.25"}],
            "unseen_lighting_retention": 1.0, "sustained_occlusion_map50": [[1, 0.95], [4, 0.72], [8, 0.56], [16, 0.25]],
            "passive_action_free_map50": 0.75, "scene_cut_drop_map50": 0.12,
            "resolution_scaling": [[[64, 64], 1.0, 0.12], [[128, 128], 1.0, 0.34]],
            "vs_tracker_delta_map50": 0.0, "fingerprint": "0123456789abcdef0123456789abcdef"
        }))
        .unwrap()
    }

    #[test]
    fn readiness_grade_wire_names_and_scorecard_roundtrip() {
        assert_eq!(ReadinessGrade::default(), ReadinessGrade::NotEvaluated);
        check_wire_enums! { ReadinessGrade => [(Ready, "ready"), (Partial, "partial"), (Weak, "weak"), (NotEvaluated, "not_evaluated")]; }
        assert!(
            ReadinessGrade::parse("unknown").is_none()
                && serde_json::from_value::<ReadinessGrade>(json!("unknown")).is_err()
        );
        let sc = sample_scorecard();
        assert!(sc.is_finite());
        assert_roundtrip(&sc);
    }

    #[test]
    fn strict_finite_serde_rejects_non_finite_floats() {
        let mutators: &[fn(&mut OmniRealWorldScorecard, f64)] = &[
            |s, v| s.unseen_lighting_retention = v,
            |s, v| s.capabilities[0].primary_metric = v,
            |s, v| s.capabilities[0].baseline_metric = Some(v),
            |s, v| s.capabilities[0].delta = Some(v),
            |s, v| s.sustained_occlusion_map50[0].1 = v,
            |s, v| s.resolution_scaling[0].1 = v,
            |s, v| s.resolution_scaling[0].2 = v,
            |s, v| s.passive_action_free_map50 = v,
            |s, v| s.scene_cut_drop_map50 = v,
            |s, v| s.vs_tracker_delta_map50 = v,
        ];
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for mutate in mutators {
                let mut sc = sample_scorecard();
                mutate(&mut sc, bad);
                assert!(!sc.is_finite() && serde_json::to_string(&sc).is_err());
            }
        }
        let mut neg_zero = sample_scorecard();
        neg_zero.vs_tracker_delta_map50 = -0.0;
        let back: OmniRealWorldScorecard =
            serde_json::from_str(&serde_json::to_string(&neg_zero).unwrap()).unwrap();
        assert_eq!(back.vs_tracker_delta_map50.to_bits(), 0.0f64.to_bits());

        let raw = serde_json::to_string(&sample_scorecard()).unwrap();
        let lit_json = raw
            .replace("\"vs_tracker_delta_map50\":0.0", "\"vs_tracker_delta_map50\":-0.0")
            .replace("\"baseline_metric\":0.0", "\"baseline_metric\":-0.0");
        let parsed_neg: OmniRealWorldScorecard = serde_json::from_str(&lit_json).unwrap();
        assert_eq!(
            (
                parsed_neg.vs_tracker_delta_map50.to_bits(),
                parsed_neg.capabilities[0].baseline_metric.unwrap().to_bits()
            ),
            (0.0f64.to_bits(), 0.0f64.to_bits())
        );

        for (from, to) in [
            ("\"unseen_lighting_retention\":1.0", "\"unseen_lighting_retention\":\"NaN\""),
            ("[1,0.95]", "[1,\"inf\"]"),
        ] {
            assert!(serde_json::from_str::<OmniRealWorldScorecard>(&raw.replace(from, to)).is_err());
        }
    }

    #[cfg(feature = "schema")]
    #[test]
    fn omni_readiness_schemas_generate() {
        use crate::test_util::schema_json as s;
        let (grade, cap, card) =
            (s::<ReadinessGrade>(), s::<CapabilityScore>(), s::<OmniRealWorldScorecard>());
        assert!(grade.contains("\"ready\"") && grade.contains("\"not_evaluated\""));
        assert!(cap.contains("primary_metric") && card.contains("sustained_occlusion_map50"));
    }
}
