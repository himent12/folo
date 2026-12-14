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
fn canonical_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn serialize_finite_f64<S: Serializer>(value: &f64, s: S) -> Result<S::Ok, S::Error> {
    if !value.is_finite() {
        return Err(ser::Error::custom(format!("readiness metric must be finite, got {value}")));
    }
    s.serialize_f64(canonical_zero(*value))
}

fn deserialize_finite_f64<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
    let v = f64::deserialize(d)?;
    if !v.is_finite() {
        return Err(de::Error::custom(format!("readiness metric must be finite, got {v}")));
    }
    Ok(canonical_zero(v))
}

fn serialize_finite_opt_f64<S: Serializer>(value: &Option<f64>, s: S) -> Result<S::Ok, S::Error> {
    match value {
        Some(v) if !v.is_finite() => {
            Err(ser::Error::custom(format!("optional readiness metric must be finite, got {v}")))
        }
        Some(v) => s.serialize_some(&canonical_zero(*v)),
        None => s.serialize_none(),
    }
}

fn deserialize_finite_opt_f64<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
    let v = Option::<f64>::deserialize(d)?;
    match v {
        Some(x) if !x.is_finite() => {
            Err(de::Error::custom(format!("optional readiness metric must be finite, got {x}")))
        }
        Some(x) => Ok(Some(canonical_zero(x))),
        None => Ok(None),
    }
}

fn serialize_finite_gap_vec<S: Serializer>(values: &[(u32, f64)], s: S) -> Result<S::Ok, S::Error> {
    use serde::ser::SerializeSeq;
    let mut seq = s.serialize_seq(Some(values.len()))?;
    for &(gap, map50) in values {
        if !map50.is_finite() {
            return Err(ser::Error::custom(format!(
                "sustained occlusion metric for gap {gap} must be finite, got {map50}"
            )));
        }
        seq.serialize_element(&(gap, canonical_zero(map50)))?;
    }
    seq.end()
}

fn deserialize_finite_gap_vec<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<(u32, f64)>, D::Error> {
    let raw = Vec::<(u32, f64)>::deserialize(d)?;
    let mut out = Vec::with_capacity(raw.len());
    for (gap, map50) in raw {
        if !map50.is_finite() {
            return Err(de::Error::custom(format!(
                "sustained occlusion metric for gap {gap} must be finite, got {map50}"
            )));
        }
        out.push((gap, canonical_zero(map50)));
    }
    Ok(out)
}

/// Per-resolution scaling result tuple `([width, height], map50, detect_ms)`.
type ResolutionScalingEntry = ([u32; 2], f64, f64);

fn serialize_finite_res_vec<S: Serializer>(
    values: &[ResolutionScalingEntry],
    s: S,
) -> Result<S::Ok, S::Error> {
    use serde::ser::SerializeSeq;
    let mut seq = s.serialize_seq(Some(values.len()))?;
    for &(res, map50, detect_ms) in values {
        if !map50.is_finite() || !detect_ms.is_finite() {
            return Err(ser::Error::custom(format!(
                "resolution scaling metrics for {res:?} must be finite, got map50={map50}, detect_ms={detect_ms}"
            )));
        }
        seq.serialize_element(&(res, canonical_zero(map50), canonical_zero(detect_ms)))?;
    }
    seq.end()
}

fn deserialize_finite_res_vec<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<Vec<ResolutionScalingEntry>, D::Error> {
    let raw = Vec::<ResolutionScalingEntry>::deserialize(d)?;
    let mut out = Vec::with_capacity(raw.len());
    for (res, map50, detect_ms) in raw {
        if !map50.is_finite() || !detect_ms.is_finite() {
            return Err(de::Error::custom(format!(
                "resolution scaling metrics for {res:?} must be finite, got map50={map50}, detect_ms={detect_ms}"
            )));
        }
        out.push((res, canonical_zero(map50), canonical_zero(detect_ms)));
    }
    Ok(out)
}

api_enums! {
    /// Qualitative readiness tier assigned to each evaluated real-world capability.
    #[serde(rename_all = "snake_case")]
    [Default, Hash]
    ReadinessGrade {
        Ready => "Meets the configured synthetic probe threshold for this capability.",
        Partial => "Shows usable signal on the synthetic probe but falls short of the Ready threshold.",
        Weak => "Fails the synthetic capability probe or underperforms the reference baseline.",
        #[default]
        NotEvaluated => "Capability was skipped or had insufficient samples/resolutions to grade.",
    }
}

enum_str!(ReadinessGrade [ALL, parse] {
    Ready => "ready",
    Partial => "partial",
    Weak => "weak",
    NotEvaluated => "not_evaluated",
});

api_structs! {
    /// Score and readiness verdict for one real-world capability question.
    CapabilityScore {
        pub capability: String => "Stable snake_case capability identifier.",
        pub question: String => "Human-readable real-world readiness question answered by this probe.",
        pub grade: ReadinessGrade => "Assigned readiness tier (`ready`, `partial`, `weak`, or `not_evaluated`).",
        #[serde(serialize_with = "serialize_finite_f64", deserialize_with = "deserialize_finite_f64")]
        pub primary_metric: f64 => "Primary deterministic metric for this capability.",
        #[serde(default, serialize_with = "serialize_finite_opt_f64", deserialize_with = "deserialize_finite_opt_f64")]
        pub baseline_metric: Option<f64> => "Reference baseline metric when a paired baseline was measured.",
        #[serde(default, serialize_with = "serialize_finite_opt_f64", deserialize_with = "deserialize_finite_opt_f64")]
        pub delta: Option<f64> => "Signed difference relative to the baseline (`primary - baseline`), when defined.",
        #[serde(default)]
        pub notes: String => "Short deterministic summary of how this capability performed.",
    }

    /// Unified 8-capability real-world readiness scorecard produced by `folo-bench::omni::readiness`.
    OmniRealWorldScorecard {
        pub engine_version: u32 => "Readiness evaluator engine version (`OMNI_READINESS_ENGINE_VERSION`).",
        pub entry_name: String => "Name of the evaluated model or baseline entry.",
        #[serde(default)]
        pub capabilities: Vec<CapabilityScore> => "Graded capability verdicts across the real-world readiness probes.",
        #[serde(serialize_with = "serialize_finite_f64", deserialize_with = "deserialize_finite_f64")]
        pub unseen_lighting_retention: f64 => "Shifted-vs-clean `mAP@0.50` retention ratio under unseen lighting and palette shifts.",
        #[serde(default, serialize_with = "serialize_finite_gap_vec", deserialize_with = "deserialize_finite_gap_vec")]
        pub sustained_occlusion_map50: Vec<(u32, f64)> => "Sustained blackout occlusion `mAP@0.50` keyed by consecutive blackout gap length (e.g. `[1, 4, 8, 16]`).",
        #[serde(serialize_with = "serialize_finite_f64", deserialize_with = "deserialize_finite_f64")]
        pub passive_action_free_map50: f64 => "Action-free passive observation and neutral-action forecast `mAP@0.50`.",
        #[serde(serialize_with = "serialize_finite_f64", deserialize_with = "deserialize_finite_f64")]
        pub scene_cut_drop_map50: f64 => "Single-frame `mAP@0.50` drop immediately after a mid-stream scene cut (`0.0` = clean recovery).",
        #[serde(default, serialize_with = "serialize_finite_res_vec", deserialize_with = "deserialize_finite_res_vec")]
        pub resolution_scaling: Vec<([u32; 2], f64, f64)> => "Per-resolution `([width, height], map50, detect_ms)` scaling results.",
        #[serde(serialize_with = "serialize_finite_f64", deserialize_with = "deserialize_finite_f64")]
        pub vs_tracker_delta_map50: f64 => "Sustained-occlusion `mAP@0.50` delta against the constant-velocity Kalman detector+tracker baseline.",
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

    fn sample_scorecard() -> OmniRealWorldScorecard {
        OmniRealWorldScorecard {
            engine_version: OMNI_READINESS_ENGINE_VERSION,
            entry_name: "detector-kalman-tracker".into(),
            capabilities: vec![CapabilityScore {
                capability: "sustained_occlusion".into(),
                question: "Maintains boxes across multi-frame blackouts?".into(),
                grade: ReadinessGrade::Partial,
                primary_metric: 0.62,
                baseline_metric: Some(0.0),
                delta: Some(0.62),
                notes: "gap1=0.95 gap16=0.25".into(),
            }],
            unseen_lighting_retention: 1.0,
            sustained_occlusion_map50: vec![(1, 0.95), (4, 0.72), (8, 0.56), (16, 0.25)],
            passive_action_free_map50: 0.75,
            scene_cut_drop_map50: 0.12,
            resolution_scaling: vec![([64, 64], 1.0, 0.12), ([128, 128], 1.0, 0.34)],
            vs_tracker_delta_map50: 0.0,
            fingerprint: "0123456789abcdef0123456789abcdef".into(),
        }
    }

    #[test]
    fn readiness_grade_wire_names_and_scorecard_roundtrip() {
        assert_eq!(ReadinessGrade::default(), ReadinessGrade::NotEvaluated);
        let grades = [
            (ReadinessGrade::Ready, "ready"),
            (ReadinessGrade::Partial, "partial"),
            (ReadinessGrade::Weak, "weak"),
            (ReadinessGrade::NotEvaluated, "not_evaluated"),
        ];
        assert_eq!(grades.len(), ReadinessGrade::ALL.len());
        for (g, wire) in grades {
            assert_eq!((g.as_str(), ReadinessGrade::parse(wire)), (wire, Some(g)));
            assert_eq!(serde_json::to_value(g).unwrap(), json!(wire));
            assert_eq!(serde_json::from_value::<ReadinessGrade>(json!(wire)).unwrap(), g);
        }
        assert!(ReadinessGrade::parse("unknown").is_none());
        assert!(serde_json::from_value::<ReadinessGrade>(json!("unknown")).is_err());

        let sc = sample_scorecard();
        assert!(sc.is_finite());
        let raw = serde_json::to_string(&sc).unwrap();
        let back: OmniRealWorldScorecard = serde_json::from_str(&raw).unwrap();
        assert_eq!(back, sc);
    }

    #[test]
    fn strict_finite_serde_rejects_non_finite_floats() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut sc = sample_scorecard();
            sc.unseen_lighting_retention = bad;
            assert!(!sc.is_finite());
            assert!(serde_json::to_string(&sc).is_err());

            let mut sc = sample_scorecard();
            sc.capabilities[0].primary_metric = bad;
            assert!(!sc.is_finite());
            assert!(serde_json::to_string(&sc).is_err());

            let mut sc = sample_scorecard();
            sc.capabilities[0].baseline_metric = Some(bad);
            assert!(!sc.is_finite());
            assert!(serde_json::to_string(&sc).is_err());

            let mut sc = sample_scorecard();
            sc.capabilities[0].delta = Some(bad);
            assert!(!sc.is_finite());
            assert!(serde_json::to_string(&sc).is_err());

            let mut sc = sample_scorecard();
            sc.sustained_occlusion_map50[0].1 = bad;
            assert!(!sc.is_finite());
            assert!(serde_json::to_string(&sc).is_err());

            let mut sc = sample_scorecard();
            sc.resolution_scaling[0].1 = bad;
            assert!(!sc.is_finite());
            assert!(serde_json::to_string(&sc).is_err());

            let mut sc = sample_scorecard();
            sc.resolution_scaling[0].2 = bad;
            assert!(!sc.is_finite());
            assert!(serde_json::to_string(&sc).is_err());

            let mut sc = sample_scorecard();
            sc.passive_action_free_map50 = bad;
            assert!(serde_json::to_string(&sc).is_err());

            let mut sc = sample_scorecard();
            sc.scene_cut_drop_map50 = bad;
            assert!(serde_json::to_string(&sc).is_err());

            let mut sc = sample_scorecard();
            sc.vs_tracker_delta_map50 = bad;
            assert!(serde_json::to_string(&sc).is_err());
        }

        // Canonicalizes literal `-0.0` in deserialized JSON cleanly to `+0.0`.
        let mut neg_zero = sample_scorecard();
        neg_zero.vs_tracker_delta_map50 = -0.0;
        let back: OmniRealWorldScorecard =
            serde_json::from_str(&serde_json::to_string(&neg_zero).unwrap()).unwrap();
        assert_eq!(back.vs_tracker_delta_map50.to_bits(), 0.0f64.to_bits());

        let lit_json = serde_json::to_string(&sample_scorecard())
            .unwrap()
            .replace("\"vs_tracker_delta_map50\":0.0", "\"vs_tracker_delta_map50\":-0.0")
            .replace("\"baseline_metric\":0.0", "\"baseline_metric\":-0.0");
        let parsed_neg: OmniRealWorldScorecard = serde_json::from_str(&lit_json).unwrap();
        assert_eq!(parsed_neg.vs_tracker_delta_map50.to_bits(), 0.0f64.to_bits());
        assert_eq!(parsed_neg.capabilities[0].baseline_metric.unwrap().to_bits(), 0.0f64.to_bits());

        // Rejects invalid / non-numeric scalar and tuple metrics on deserialization.
        let bad_scalar = serde_json::to_string(&sample_scorecard())
            .unwrap()
            .replace("\"unseen_lighting_retention\":1.0", "\"unseen_lighting_retention\":\"NaN\"");
        assert!(serde_json::from_str::<OmniRealWorldScorecard>(&bad_scalar).is_err());
        let bad_tuple =
            serde_json::to_string(&sample_scorecard()).unwrap().replace("[1,0.95]", "[1,\"inf\"]");
        assert!(serde_json::from_str::<OmniRealWorldScorecard>(&bad_tuple).is_err());
    }

    #[cfg(feature = "schema")]
    #[test]
    fn omni_readiness_schemas_generate() {
        let grade = serde_json::to_value(schemars::schema_for!(ReadinessGrade)).unwrap().to_string();
        let cap = serde_json::to_value(schemars::schema_for!(CapabilityScore)).unwrap().to_string();
        let card = serde_json::to_value(schemars::schema_for!(OmniRealWorldScorecard)).unwrap().to_string();
        assert!(grade.contains("\"ready\"") && grade.contains("\"not_evaluated\""));
        assert!(cap.contains("primary_metric") && card.contains("sustained_occlusion_map50"));
    }
}
