//! Greedy Validation-Guided Model Soup (Wortsman et al., ICML 2022) for `folo weights soup --greedy-data`.
//!
//! 1. Stage A scores every candidate checkpoint individually on `--greedy-data`'s `val` split (honoring
//!    `--ema` / `--no-ema` and optional `--recalibrate-data` + `--half`) and ranks candidates descending by
//!    `mAP50-95` with deterministic original-index tie-breaking.
//! 2. Stage B starts from the single highest-scoring candidate and greedily appends each subsequent candidate
//!    to an equal-weight average if and only if the trial soup strictly improves validation `mAP50-95` by
//!    more than `--greedy-min-delta`. With `--top-k`, it averages exactly the K best candidates instead.
//! 3. Stage C applies optional `--fuse-bn` to the cached winning `F32` detector, records `folo.soup`
//!    provenance (including `"greedy"` and optional `"bn_recalibrate"`), and writes atomically to `--output`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use folo_api::json;
use folo_core::{DType, Device};
use folo_data::{Dataset, Split};
use folo_nn::io::{FoloFile, Metadata, SoupOptions, SoupSummary, Source, validate_soup_inputs};
use folo_vision::Detector;
use folo_vision::predict::f16_unavailable;
use folo_vision::train::{BnRecalReport, default_workers};
use folo_vision::val::{ValConfig, validate_detector};
use serde_json::{Value, json};

use super::{
    RecalInfo, RecalProvenance, check_soup_imgsz, empty_split_err, finalize_and_save_detector,
    open_non_empty_split, precheck_detectors, recalibrate_on_device, soup_nn_err, soup_to_detector,
};
use crate::bench::rt_err;
use crate::cli::FormatArg;
use crate::engine::{engine_error, open_dataset_splits_path};
use crate::output::CliError;

pub(super) struct GreedyRecalConfig {
    pub(super) data: PathBuf,
    pub(super) batches: usize,
    pub(super) seed: u64,
}

pub(super) struct GreedyOutcome {
    pub(super) selected_paths: Vec<PathBuf>,
    pub(super) summary: SoupSummary,
    pub(super) recal: Option<RecalInfo>,
    pub(super) report: GreedyReport,
    pub(super) elapsed: f64,
}

pub(super) struct GreedyConfig<'a> {
    pub(super) output: &'a Path,
    pub(super) use_ema: bool,
    pub(super) fuse_bn: bool,
    pub(super) greedy_data: &'a Path,
    pub(super) min_delta: f64,
    pub(super) top_k: Option<usize>,
    pub(super) half: bool,
    pub(super) format: FormatArg,
    pub(super) batch: u32,
    pub(super) explicit_imgsz: Option<u32>,
    pub(super) device_spec: &'a str,
    pub(super) workers: Option<usize>,
    pub(super) recal: Option<&'a GreedyRecalConfig>,
}

pub(super) struct GreedyCandidate {
    pub(super) index: usize,
    pub(super) path: PathBuf,
    pub(super) source: Source,
    pub(super) map50_95: f64,
    pub(super) map50: f64,
    pub(super) rank: usize,
}

pub(super) struct GreedyTrial {
    pub(super) step: usize,
    pub(super) candidate_index: usize,
    pub(super) path: PathBuf,
    pub(super) soup_size: usize,
    pub(super) map50_95: f64,
    pub(super) map50: f64,
    pub(super) delta_map50_95: f64,
    pub(super) accepted: bool,
}

pub(super) struct GreedyReport {
    pub(super) greedy_data: PathBuf,
    pub(super) min_delta: f64,
    pub(super) top_k: Option<usize>,
    pub(super) imgsz: u32,
    pub(super) batch: u32,
    pub(super) eval_dtype: &'static str,
    pub(super) device: String,
    pub(super) val_images: usize,
    pub(super) candidates: Vec<GreedyCandidate>,
    pub(super) trials: Vec<GreedyTrial>,
    pub(super) selected_paths: Vec<PathBuf>,
    pub(super) selected_indices: Vec<usize>,
    pub(super) best_single_map50_95: f64,
    pub(super) final_map50_95: f64,
    pub(super) delta_map50_95: f64,
}

fn file_label(path: &Path) -> String {
    path.file_name().unwrap_or(path.as_os_str()).to_string_lossy().into_owned()
}

fn json_metric(v: f64) -> Value {
    if v.is_finite() { json!(v) } else { Value::Null }
}

fn sort_key(ap: f64) -> f64 {
    if ap.is_finite() { ap } else { f64::NEG_INFINITY }
}

/// Rank by descending mAP50-95, treating non-finite scores as negative infinity.
/// Break ties by ascending input index.
fn rank_candidates(scores: &[f64]) -> Vec<usize> {
    let mut r: Vec<usize> = (0..scores.len()).collect();
    r.sort_by(|&a, &b| sort_key(scores[b]).total_cmp(&sort_key(scores[a])).then_with(|| a.cmp(&b)));
    r
}

/// Strict improvement gate: `trial_ap` must be finite and strictly exceed `best_ap + min_delta`.
fn should_accept_trial(trial_ap: f64, best_ap: f64, min_delta: f64) -> bool {
    trial_ap.is_finite() && best_ap.is_finite() && trial_ap > best_ap + min_delta
}

impl GreedyReport {
    /// Structured JSON for `--json` stdout output (normalized forward-slash paths).
    pub(super) fn to_json(&self) -> Value {
        self.serialize(false)
    }

    /// Compact provenance stored inside the output `.folo` header's `folo.soup.greedy` (basenames only).
    fn to_provenance_json(&self) -> Value {
        self.serialize(true)
    }

    fn serialize(&self, provenance: bool) -> Value {
        let fmt_path = |p: &Path| if provenance { file_label(p) } else { json::path(p) };
        let (cand_key, trial_key) = if provenance { ("name", "candidate") } else { ("path", "path") };
        let candidates: Vec<Value> = self
            .candidates
            .iter()
            .map(|c| {
                json!({
                    "index": c.index, cand_key: fmt_path(&c.path), "source": c.source.as_str(),
                    "map50_95": json_metric(c.map50_95), "map50": json_metric(c.map50), "rank": c.rank,
                })
            })
            .collect();
        let trials: Vec<Value> = self
            .trials
            .iter()
            .map(|t| {
                json!({
                    "step": t.step, "candidate_index": t.candidate_index, trial_key: fmt_path(&t.path),
                    "soup_size": t.soup_size, "map50_95": json_metric(t.map50_95), "map50": json_metric(t.map50),
                    "delta_map50_95": json_metric(t.delta_map50_95), "accepted": t.accepted,
                })
            })
            .collect();
        let selected: Vec<String> = self.selected_paths.iter().map(|p| fmt_path(p)).collect();
        let (rule, value) = match self.top_k {
            Some(k) => ("top_k", json!(k)),
            None => ("min_delta", json!(self.min_delta)),
        };
        let mut doc = json!({
            rule: value, "imgsz": self.imgsz, "batch": self.batch,
            "eval_dtype": self.eval_dtype, "val_images": self.val_images, "candidates": candidates,
            "trials": trials, "selected": selected, "selected_indices": self.selected_indices,
            "best_single_map50_95": self.best_single_map50_95, "final_map50_95": self.final_map50_95,
            "delta_map50_95": self.delta_map50_95,
        });
        if !provenance {
            doc["data"] = json!(json::path(&self.greedy_data));
            doc["total_candidates"] = json!(self.candidates.len());
        }
        doc
    }
}

struct RecalRuntime {
    train_ds: Arc<dyn Dataset>,
    batches: usize,
    seed: u64,
}

struct BuiltWinner {
    /// Cached on CPU in `F32` (unfused unless inputs were already fused) so GPU VRAM holds only one active model.
    detector: Detector,
    meta: Metadata,
    summary: SoupSummary,
    recal_report: Option<BnRecalReport>,
}

struct EvalCtx<'a> {
    resolved: &'a [PathBuf],
    use_ema: bool,
    device: Device,
    eval_dtype: DType,
    eval_imgsz: u32,
    batch: u32,
    workers: usize,
    val_ds: Arc<dyn Dataset>,
    val_cfg: ValConfig,
    recal: Option<RecalRuntime>,
}

impl EvalCtx<'_> {
    fn score_subset(&self, indices: &[usize]) -> Result<(BuiltWinner, f64, f64), CliError> {
        let subset: Vec<(PathBuf, f32)> = indices.iter().map(|&i| (self.resolved[i].clone(), 1.0)).collect();
        let (mut detector, meta, summary) = soup_to_detector(&subset, self.use_ema, true, false)?;

        let recal_report = match &self.recal {
            Some(rc) => Some(recalibrate_on_device(
                &mut detector,
                self.device,
                Arc::clone(&rc.train_ds),
                self.eval_imgsz,
                self.batch,
                self.workers,
                rc.seed,
                rc.batches,
                true,
            )?),
            None => None,
        };

        // Fuse and cast on a detached CPU F32 clone before uploading so the cached winning detector keeps
        // pristine F32 weights (and original unfused form when `--fuse-bn` is not requested).
        let mut eval_det = detector.fused_eval_clone().map_err(soup_nn_err)?;
        if self.eval_dtype != DType::F32 {
            eval_det.to_dtype(self.eval_dtype).map_err(soup_nn_err)?;
        }
        if !self.device.is_cpu() {
            eval_det.to_device(self.device).map_err(|e| engine_error("weights soup", e.into()))?;
        }

        let val_res = validate_detector(&eval_det, Arc::clone(&self.val_ds), &self.val_cfg)
            .map_err(|e| engine_error("weights soup", e))?;
        drop(eval_det);

        Ok((
            BuiltWinner { detector, meta, summary, recal_report },
            f64::from(val_res.report.map50_95),
            f64::from(val_res.report.map50),
        ))
    }
}

pub(super) fn run_greedy(resolved: &[PathBuf], cfg: &GreedyConfig<'_>) -> Result<GreedyOutcome, CliError> {
    // 1. Precheck all candidate files upfront (unpacked, unquantized, detection, full soup compatibility)
    //    before opening datasets or initializing the GPU.
    let require_unfused = cfg.recal.is_some();
    let mode_flag = if require_unfused { "--recalibrate-data" } else { "--greedy-data" };
    let stored_imgszs = precheck_detectors(resolved, require_unfused, mode_flag)?;
    validate_soup_inputs(resolved, &SoupOptions { use_ema: cfg.use_ema, fuse_bn: false })
        .map_err(soup_nn_err)?;

    let eval_imgsz = match cfg.explicit_imgsz {
        Some(sz) => sz,
        None => {
            for (path, &sz) in resolved.iter().zip(&stored_imgszs) {
                let from = format!("{}'s stored imgsz (pass --imgsz)", json::path(path));
                check_soup_imgsz(sz, require_unfused, &from)?;
            }
            stored_imgszs[0]
        }
    };

    let model_num_classes = {
        let f = FoloFile::open(&resolved[0]).map_err(|e| soup_nn_err(e.in_file(&resolved[0])))?;
        f.as_detect_metadata().expect("prechecked detection model").config.num_classes
    };

    // 2. Open validation (and optional recalibration train) splits ONCE.
    let fmt = crate::dataset::format_of(cfg.format);
    let (val_part, train_part) = match cfg.recal {
        Some(rc) if rc.data == cfg.greedy_data => {
            let (ds, _) = open_dataset_splits_path(cfg.greedy_data, fmt, &[Split::Train, Split::Val])?;
            let has_issues = !ds.report.issues.is_empty();
            if ds.val.is_empty() {
                return Err(empty_split_err(cfg.greedy_data, "val", "greedy model soup", has_issues));
            }
            if ds.train.is_empty() {
                return Err(empty_split_err(&rc.data, "train", "BatchNorm recalibration", has_issues));
            }
            (ds.val, Some(ds.train))
        }
        Some(rc) => (
            open_non_empty_split(cfg.greedy_data, fmt, Split::Val, "greedy model soup")?,
            Some(open_non_empty_split(&rc.data, fmt, Split::Train, "BatchNorm recalibration")?),
        ),
        None => (open_non_empty_split(cfg.greedy_data, fmt, Split::Val, "greedy model soup")?, None),
    };

    let val_classes = val_part.class_names().len();
    if val_classes > model_num_classes {
        return Err(engine_error(
            "weights soup",
            folo_vision::Error::Dataset(format!(
                "the dataset has {val_classes} classes but the model only {model_num_classes}"
            )),
        ));
    }

    let val_images = val_part.len();
    let device = crate::world::resolve_world_device("weights soup", cfg.device_spec)?;
    let half_fallback = cfg.half.then(|| f16_unavailable(device)).flatten();
    if let Some(why) = &half_fallback {
        eprintln!("note: --half: {why}");
    }
    let eval_dtype = if cfg.half && half_fallback.is_none() { DType::F16 } else { DType::F32 };
    let eval_dtype_str = if eval_dtype == DType::F16 { "f16" } else { "f32" };
    let workers = cfg.workers.unwrap_or_else(default_workers);
    let ctx = EvalCtx {
        resolved,
        use_ema: cfg.use_ema,
        device,
        eval_dtype,
        eval_imgsz,
        batch: cfg.batch,
        workers,
        val_ds: Arc::new(val_part),
        val_cfg: ValConfig { samples: 0, workers, ..ValConfig::new(eval_imgsz, cfg.batch as usize) },
        recal: match (cfg.recal, train_part) {
            (Some(rc), Some(train)) => {
                Some(RecalRuntime { train_ds: Arc::new(train), batches: rc.batches, seed: rc.seed })
            }
            _ => None,
        },
    };

    let started = Instant::now();

    // 4. Stage A — Score each candidate individually and cache only the single highest-ranked winner.
    let mut raw = Vec::with_capacity(resolved.len());
    let mut best_stage_a: Option<(usize, f64, BuiltWinner)> = None;

    for i in 0..resolved.len() {
        let (built, map50_95, map50) = ctx.score_subset(&[i])?;
        raw.push((built.summary.sources[0], map50_95, map50));

        let take = best_stage_a.as_ref().is_none_or(|(best_idx, best_ap, _)| {
            sort_key(map50_95).total_cmp(&sort_key(*best_ap)).then_with(|| best_idx.cmp(&i)).is_gt()
        });
        if take {
            best_stage_a = Some((i, map50_95, built));
        }
    }

    let scores: Vec<f64> = raw.iter().map(|r| r.1).collect();
    let ranked = rank_candidates(&scores);
    let (best_idx, best_single_ap, mut winner) = best_stage_a.expect("resolved has >= 2 inputs");
    debug_assert_eq!(best_idx, ranked[0]);
    if !best_single_ap.is_finite() {
        return Err(rt_err(
            "invalid_weights",
            "all greedy soup candidates produced non-finite validation mAP50-95; output was not written",
        ));
    }

    let candidates: Vec<GreedyCandidate> = ranked
        .iter()
        .enumerate()
        .map(|(pos, &idx)| GreedyCandidate {
            index: idx,
            path: resolved[idx].clone(),
            source: raw[idx].0,
            map50_95: raw[idx].1,
            map50: raw[idx].2,
            rank: pos + 1,
        })
        .collect();

    // 5. Stage B — Fixed top-K or greedy forward selection over equal-weight soups.
    let mut selected = vec![ranked[0]];
    let mut best_ap = best_single_ap;
    let mut trials = Vec::with_capacity(ranked.len().saturating_sub(1));

    if let Some(k) = cfg.top_k {
        selected = ranked[..k].to_vec();
        if !scores[selected[k - 1]].is_finite() {
            return Err(rt_err("invalid_weights", format!("--top-k requires {k} finite candidate scores")));
        }
        if k > 1 {
            (winner, best_ap, _) = ctx.score_subset(&selected)?;
            if !best_ap.is_finite() {
                return Err(rt_err("invalid_weights", "top-K soup produced non-finite validation mAP50-95"));
            }
        }
    } else {
        for (step_idx, &cand_idx) in ranked.iter().skip(1).enumerate() {
            let mut trial_indices = selected.clone();
            trial_indices.push(cand_idx);
            let (trial_winner, trial_ap, trial_map50) = ctx.score_subset(&trial_indices)?;
            let delta = trial_ap - best_ap;
            let accepted = should_accept_trial(trial_ap, best_ap, cfg.min_delta);
            trials.push(GreedyTrial {
                step: step_idx + 1,
                candidate_index: cand_idx,
                path: resolved[cand_idx].clone(),
                soup_size: trial_indices.len(),
                map50_95: trial_ap,
                map50: trial_map50,
                delta_map50_95: delta,
                accepted,
            });
            if accepted {
                selected = trial_indices;
                best_ap = trial_ap;
                winner = trial_winner;
            }
        }
    }

    // 6. Stage C — Finalize (optional `--fuse-bn`), embed provenance, and save atomically.
    let selected_paths: Vec<PathBuf> = selected.iter().map(|&i| resolved[i].clone()).collect();
    let greedy_report = GreedyReport {
        greedy_data: cfg.greedy_data.to_path_buf(),
        min_delta: cfg.min_delta,
        top_k: cfg.top_k,
        imgsz: eval_imgsz,
        batch: cfg.batch,
        eval_dtype: eval_dtype_str,
        device: device.to_string(),
        val_images,
        candidates,
        trials,
        selected_paths: selected_paths.clone(),
        selected_indices: selected,
        best_single_map50_95: best_single_ap,
        final_map50_95: best_ap,
        delta_map50_95: best_ap - best_single_ap,
    };

    let greedy_prov = greedy_report.to_provenance_json();
    let recal_prov = match (winner.recal_report, cfg.recal) {
        (Some(report), Some(rc)) => {
            Some(RecalProvenance { report, imgsz: eval_imgsz, batch: cfg.batch, seed: rc.seed })
        }
        _ => None,
    };

    finalize_and_save_detector(
        &mut winner.detector,
        &mut winner.meta,
        &mut winner.summary,
        cfg.output,
        cfg.fuse_bn,
        recal_prov.as_ref(),
        Some(&greedy_prov),
        "greedy model soup",
    )?;

    let elapsed = started.elapsed().as_secs_f64();
    let recal_info = winner.recal_report.map(|r| RecalInfo::from_report(r, eval_imgsz, device));
    Ok(GreedyOutcome {
        selected_paths,
        summary: winner.summary,
        recal: recal_info,
        report: greedy_report,
        elapsed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_candidates_is_descending_with_deterministic_ties_and_nan_last() {
        let ranked = rank_candidates(&[0.42, f64::NAN, 0.55, 0.42, f64::INFINITY, 0.55]);
        // Non-finite (NaN, +Inf) are treated as -inf and sorted after all finite values by original index.
        assert_eq!(ranked, vec![2, 5, 0, 3, 1, 4]);
    }

    #[test]
    fn should_accept_trial_requires_strict_improvement_above_min_delta() {
        assert!(!should_accept_trial(0.50, 0.50, 0.0));
        assert!(should_accept_trial(0.500001, 0.50, 0.0));
        assert!(!should_accept_trial(0.51, 0.50, 0.01));
        assert!(should_accept_trial(0.5101, 0.50, 0.01));
        assert!(!should_accept_trial(1.0, 0.0, 1.0));
        assert!(!should_accept_trial(f64::NAN, 0.50, 0.0));
        assert!(!should_accept_trial(f64::INFINITY, 0.50, 0.0));
    }
}
