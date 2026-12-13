//! Head-to-head comparison of two finished benchmark entries (`folo bench compare` and MCP
//! `compare_bench_entries`).

use std::collections::{BTreeMap, BTreeSet};

use folo_api::{
    Bench, BenchAxis, BenchConditionResult, BenchEntry, BenchEntryStatus, BenchResult, BenchScore,
};
use http::StatusCode;

use super::Benchmarks;
use super::ops::kind_word;
use crate::errors::Error;
use crate::types::bench::{
    BenchAccuracyDelta, BenchAxisDelta, BenchCompareResult, BenchCompareSide, BenchConditionDelta,
    BenchConditionMatch, BenchSeverityDelta, BenchSpeedDelta,
};

impl Benchmarks {
    /// Compares two finished, scored entries (`candidate - baseline`) of benchmark `bench_id`.
    /// Fails with `409 bench_entry_not_done` if either entry is not `done` or lacks a score.
    pub fn compare(
        &self,
        bench_id: &str,
        baseline_id: &str,
        candidate_id: &str,
    ) -> Result<BenchCompareResult, Error> {
        let bench = self.get(bench_id)?;
        let base_e = self.entry(bench_id, baseline_id)?;
        ensure_done("baseline", &base_e)?;
        let same = candidate_id == baseline_id;
        let cand_e = if same {
            base_e.clone()
        } else {
            let e = self.entry(bench_id, candidate_id)?;
            ensure_done("candidate", &e)?;
            e
        };
        let base_r = self.result(bench_id, baseline_id)?;
        let cand_r = if same { base_r.clone() } else { self.result(bench_id, candidate_id)? };
        build_compare(&bench, &base_e, &base_r, &cand_e, &cand_r)
    }
}

fn opt_delta(base: Option<f32>, cand: Option<f32>) -> Option<f32> {
    Some(cand? - base?)
}

fn no_score_err(role: &str, entry: &BenchEntry) -> Error {
    Error::new(
        StatusCode::CONFLICT,
        "bench_entry_not_done",
        format!("{role} entry '{}' ({}) has no score to compare", entry.id, entry.name),
    )
    .hint(super::hints::COMPARE_TERMINAL_HINT)
}

fn ensure_done(role: &str, entry: &BenchEntry) -> Result<(), Error> {
    if entry.status != BenchEntryStatus::Done {
        let (word, terminal) = match entry.status {
            BenchEntryStatus::Queued => ("queued", false),
            BenchEntryStatus::Running => ("running", false),
            BenchEntryStatus::Stopping => ("stopping", false),
            BenchEntryStatus::Done => ("done", false),
            BenchEntryStatus::Failed => ("failed", true),
            BenchEntryStatus::Stopped => ("stopped", true),
        };
        let suffix = if terminal { "" } else { " yet" };
        let detail = entry.error.as_deref().map_or_else(String::new, |e| format!(": {e}"));
        let err = Error::new(
            StatusCode::CONFLICT,
            "bench_entry_not_done",
            format!(
                "{role} entry '{}' ({}) is {word} and cannot be compared{suffix}{detail}",
                entry.id, entry.name
            ),
        );
        return Err(if terminal { err.hint(super::hints::COMPARE_TERMINAL_HINT) } else { err });
    }
    entry.score.as_ref().map(|_| ()).ok_or_else(|| no_score_err(role, entry))
}

fn side_of(bench: &Bench, entry: &BenchEntry, score: &BenchScore, res: &BenchResult) -> BenchCompareSide {
    BenchCompareSide {
        entry_id: entry.id.clone(),
        name: entry.name.clone(),
        kind: kind_word(&entry.contestant).into(),
        score: score.total,
        partial: score.partial,
        images: entry.images,
        conditions: entry.conditions,
        stale: entry.fingerprint != bench.fingerprint,
        map50_95: res.accuracy.map50_95,
        ci95: res.accuracy.ci95,
        ms_per_image: entry.speed.as_ref().map(|s| s.ms_per_image),
    }
}

fn score_of<'a>(role: &str, e: &'a BenchEntry, r: &'a BenchResult) -> Result<&'a BenchScore, Error> {
    e.score.as_ref().or(r.entry.score.as_ref()).ok_or_else(|| no_score_err(role, e))
}

fn build_compare(
    bench: &Bench,
    base_e: &BenchEntry,
    base_r: &BenchResult,
    cand_e: &BenchEntry,
    cand_r: &BenchResult,
) -> Result<BenchCompareResult, Error> {
    let (base_s, cand_s) = (score_of("baseline", base_e, base_r)?, score_of("candidate", cand_e, cand_r)?);
    let (baseline, candidate) =
        (side_of(bench, base_e, base_s, base_r), side_of(bench, cand_e, cand_s, cand_r));
    let (ba, ca) = (&base_r.accuracy, &cand_r.accuracy);
    let accuracy = BenchAccuracyDelta {
        baseline_map50_95: ba.map50_95,
        candidate_map50_95: ca.map50_95,
        map50_95_delta: ca.map50_95 - ba.map50_95,
        ci_overlap: ba.ci95[0] <= ca.ci95[1] && ca.ci95[0] <= ba.ci95[1],
        map50_delta: ca.map50 - ba.map50,
        map75_delta: ca.map75 - ba.map75,
        precision_delta: ca.precision - ba.precision,
        recall_delta: ca.recall - ba.recall,
    };
    let axes = BenchAxis::ALL
        .iter()
        .map(|&axis| {
            let (b_a, c_a) =
                (base_s.axes.iter().find(|a| a.axis == axis), cand_s.axes.iter().find(|a| a.axis == axis));
            let (b_val, c_val) = (b_a.and_then(|a| a.value), c_a.and_then(|a| a.value));
            BenchAxisDelta {
                axis,
                weight: c_a.or(b_a).map_or_else(|| axis.weight(), |a| a.weight),
                baseline: b_val,
                candidate: c_val,
                delta: opt_delta(b_val, c_val),
            }
        })
        .collect();
    let speed = match (&base_e.speed, &cand_e.speed) {
        (None, None) => None,
        (b, c) => {
            let (b_ms, c_ms) = (b.as_ref().map(|s| s.ms_per_image), c.as_ref().map(|s| s.ms_per_image));
            Some(BenchSpeedDelta {
                baseline_ms_per_image: b_ms,
                candidate_ms_per_image: c_ms,
                delta_ms_per_image: opt_delta(b_ms, c_ms),
                speedup: b_ms
                    .zip(c_ms)
                    .and_then(|(bm, cm)| (bm > 0.0 && cm > 0.0).then_some(bm / cm))
                    .filter(|v| v.is_finite()),
                baseline_device: b.as_ref().map(|s| s.device.clone()),
                candidate_device: c.as_ref().map(|s| s.device.clone()),
            })
        }
    };
    let conditions = compare_conditions(
        bench,
        base_r.robustness.as_ref().map_or(&[], |r| r.conditions.as_slice()),
        cand_r.robustness.as_ref().map_or(&[], |r| r.conditions.as_slice()),
    );
    let unmatched = conditions.iter().filter(|c| c.match_kind != BenchConditionMatch::Shared).count();
    let warnings = [
        (baseline.entry_id == candidate.entry_id)
            .then(|| "baseline and candidate refer to the same entry".into()),
        (base_e.fingerprint != cand_e.fingerprint)
            .then(|| "entries were graded against different benchmark versions (fingerprints differ)".into()),
        baseline.stale.then(|| {
            format!("baseline {} was graded on an older version of this benchmark", baseline.entry_id)
        }),
        (candidate.stale && candidate.entry_id != baseline.entry_id).then(|| {
            format!("candidate {} was graded on an older version of this benchmark", candidate.entry_id)
        }),
        (baseline.partial || candidate.partial).then(|| {
            "at least one entry has a partial score (missing axes or subset of images); compare totals cautiously"
                .into()
        }),
        (baseline.images != candidate.images).then(|| {
            format!(
                "image counts differ: baseline ran {} images, candidate ran {} images",
                baseline.images, candidate.images
            )
        }),
        (unmatched > 0).then(|| {
            format!("{unmatched} stress condition(s) were run by only one entry and have no retention delta")
        }),
        base_e.speed.as_ref().zip(cand_e.speed.as_ref()).filter(|(b, c)| b.device != c.device).map(|(b, c)| {
            format!(
                "speed was measured on different devices: baseline on {}, candidate on {}",
                b.device, c.device
            )
        }),
    ]
    .into_iter()
    .flatten()
    .collect();
    Ok(BenchCompareResult {
        benchmark_id: bench.id.clone(),
        benchmark_name: bench.name.clone(),
        score_delta: candidate.score - baseline.score,
        baseline,
        candidate,
        accuracy,
        axes,
        ece_delta: opt_delta(
            base_r.calibration.as_ref().map(|c| c.ece),
            cand_r.calibration.as_ref().map(|c| c.ece),
        ),
        mean_iou_delta: opt_delta(base_r.localization.mean_iou, cand_r.localization.mean_iou),
        self_labeling_recall_delta: cand_r.self_labeling.recall - base_r.self_labeling.recall,
        speed,
        conditions,
        warnings,
    })
}

fn compare_conditions(
    bench: &Bench,
    baseline: &[BenchConditionResult],
    candidate: &[BenchConditionResult],
) -> Vec<BenchConditionDelta> {
    let base_map: BTreeMap<&str, &BenchConditionResult> =
        baseline.iter().map(|c| (c.condition.as_str(), c)).collect();
    let cand_map: BTreeMap<&str, &BenchConditionResult> =
        candidate.iter().map(|c| (c.condition.as_str(), c)).collect();
    let mut seen = BTreeSet::new();
    let order: Vec<&str> = bench
        .plan
        .conditions
        .iter()
        .map(|c| c.condition.as_str())
        .filter(|id| base_map.contains_key(id) || cand_map.contains_key(id))
        .chain(base_map.keys().copied())
        .chain(cand_map.keys().copied())
        .filter(|id| seen.insert(*id))
        .collect();
    order
        .into_iter()
        .map(|id| {
            let (b, c) = (base_map.get(id).copied(), cand_map.get(id).copied());
            let (match_kind, weight) = match (b, c) {
                (Some(_), Some(c)) => (BenchConditionMatch::Shared, c.weight),
                (Some(b), None) => (BenchConditionMatch::BaselineOnly, b.weight),
                (None, Some(c)) => (BenchConditionMatch::CandidateOnly, c.weight),
                (None, None) => unreachable!("order only holds keys present in base_map or cand_map"),
            };
            let (baseline_retention, candidate_retention) = (b.map(|x| x.retention), c.map(|x| x.retention));
            let severities = [b, c]
                .into_iter()
                .flatten()
                .flat_map(|x| x.points.iter().map(|p| p.severity))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(|severity| {
                    let bp = b.and_then(|x| x.points.iter().find(|p| p.severity == severity));
                    let cp = c.and_then(|x| x.points.iter().find(|p| p.severity == severity));
                    let (bm, cm) = (bp.map(|p| p.map50_95), cp.map(|p| p.map50_95));
                    let (br, cr) = (bp.map(|p| p.retention), cp.map(|p| p.retention));
                    BenchSeverityDelta {
                        severity,
                        baseline_map50_95: bm,
                        candidate_map50_95: cm,
                        map50_95_delta: opt_delta(bm, cm),
                        baseline_retention: br,
                        candidate_retention: cr,
                        retention_delta: opt_delta(br, cr),
                    }
                })
                .collect();
            BenchConditionDelta {
                condition: id.to_string(),
                weight,
                match_kind,
                baseline_retention,
                candidate_retention,
                retention_delta: opt_delta(baseline_retention, candidate_retention),
                severities,
            }
        })
        .collect()
}
