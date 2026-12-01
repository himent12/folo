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
        let baseline_entry = self.entry(bench_id, baseline_id)?;
        ensure_done("baseline", &baseline_entry)?;
        let candidate_entry = if candidate_id == baseline_id {
            baseline_entry.clone()
        } else {
            let e = self.entry(bench_id, candidate_id)?;
            ensure_done("candidate", &e)?;
            e
        };
        let baseline_result = self.result(bench_id, baseline_id)?;
        let candidate_result = if candidate_id == baseline_id {
            baseline_result.clone()
        } else {
            self.result(bench_id, candidate_id)?
        };
        build_compare(&bench, &baseline_entry, &baseline_result, &candidate_entry, &candidate_result)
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
        let terminal = matches!(entry.status, BenchEntryStatus::Failed | BenchEntryStatus::Stopped);
        let word = match entry.status {
            BenchEntryStatus::Queued => "queued",
            BenchEntryStatus::Running => "running",
            BenchEntryStatus::Stopping => "stopping",
            BenchEntryStatus::Done => "done",
            BenchEntryStatus::Failed => "failed",
            BenchEntryStatus::Stopped => "stopped",
        };
        let suffix = if terminal { "" } else { " yet" };
        let mut msg =
            format!("{role} entry '{}' ({}) is {word} and cannot be compared{suffix}", entry.id, entry.name);
        if let Some(err) = &entry.error {
            msg.push_str(&format!(": {err}"));
        }
        let err = Error::new(StatusCode::CONFLICT, "bench_entry_not_done", msg);
        return Err(if terminal { err.hint(super::hints::COMPARE_TERMINAL_HINT) } else { err });
    }
    if entry.score.is_none() {
        return Err(no_score_err(role, entry));
    }
    Ok(())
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

fn build_compare(
    bench: &Bench,
    base_e: &BenchEntry,
    base_r: &BenchResult,
    cand_e: &BenchEntry,
    cand_r: &BenchResult,
) -> Result<BenchCompareResult, Error> {
    let base_s = base_e
        .score
        .as_ref()
        .or(base_r.entry.score.as_ref())
        .ok_or_else(|| no_score_err("baseline", base_e))?;
    let cand_s = cand_e
        .score
        .as_ref()
        .or(cand_r.entry.score.as_ref())
        .ok_or_else(|| no_score_err("candidate", cand_e))?;
    let baseline = side_of(bench, base_e, base_s, base_r);
    let candidate = side_of(bench, cand_e, cand_s, cand_r);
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
            let b_a = base_s.axes.iter().find(|a| a.axis == axis);
            let c_a = cand_s.axes.iter().find(|a| a.axis == axis);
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
            let speedup = b_ms
                .zip(c_ms)
                .and_then(|(bm, cm)| (bm > 0.0 && cm > 0.0).then_some(bm / cm))
                .filter(|v| v.is_finite());
            Some(BenchSpeedDelta {
                baseline_ms_per_image: b_ms,
                candidate_ms_per_image: c_ms,
                delta_ms_per_image: opt_delta(b_ms, c_ms),
                speedup,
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
    let mut warnings = Vec::new();
    if baseline.entry_id == candidate.entry_id {
        warnings.push("baseline and candidate refer to the same entry".into());
    }
    if base_e.fingerprint != cand_e.fingerprint {
        warnings
            .push("entries were graded against different benchmark versions (fingerprints differ)".into());
    }
    if baseline.stale {
        warnings
            .push(format!("baseline {} was graded on an older version of this benchmark", baseline.entry_id));
    }
    if candidate.stale && candidate.entry_id != baseline.entry_id {
        warnings.push(format!(
            "candidate {} was graded on an older version of this benchmark",
            candidate.entry_id
        ));
    }
    if baseline.partial || candidate.partial {
        warnings.push("at least one entry has a partial score (missing axes or subset of images); compare totals cautiously".into());
    }
    if baseline.images != candidate.images {
        warnings.push(format!(
            "image counts differ: baseline ran {} images, candidate ran {} images",
            baseline.images, candidate.images
        ));
    }
    let unmatched = conditions.iter().filter(|c| c.match_kind != BenchConditionMatch::Shared).count();
    if unmatched > 0 {
        warnings.push(format!(
            "{unmatched} stress condition(s) were run by only one entry and have no retention delta"
        ));
    }
    if let (Some(bs), Some(cs)) = (&base_e.speed, &cand_e.speed)
        && bs.device != cs.device
    {
        warnings.push(format!(
            "speed was measured on different devices: baseline on {}, candidate on {}",
            bs.device, cs.device
        ));
    }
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
    let mut order: Vec<String> = bench
        .plan
        .conditions
        .iter()
        .map(|c| c.condition.as_str())
        .filter(|id| (base_map.contains_key(id) || cand_map.contains_key(id)) && seen.insert(*id))
        .map(str::to_string)
        .collect();
    order.extend(
        base_map.keys().chain(cand_map.keys()).copied().filter(|id| seen.insert(*id)).map(str::to_string),
    );
    order
        .into_iter()
        .map(|condition| {
            let (b, c) =
                (base_map.get(condition.as_str()).copied(), cand_map.get(condition.as_str()).copied());
            let (match_kind, weight) = match (b, c) {
                (Some(_), Some(c)) => (BenchConditionMatch::Shared, c.weight),
                (Some(b), None) => (BenchConditionMatch::BaselineOnly, b.weight),
                (None, Some(c)) => (BenchConditionMatch::CandidateOnly, c.weight),
                (None, None) => unreachable!("order only holds keys present in base_map or cand_map"),
            };
            let (baseline_retention, candidate_retention) = (b.map(|x| x.retention), c.map(|x| x.retention));
            let sev_set: BTreeSet<u8> =
                [b, c].into_iter().flatten().flat_map(|x| x.points.iter().map(|p| p.severity)).collect();
            let severities = sev_set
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
                condition,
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
