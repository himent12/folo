//! Greedy Validation-Guided Model Soup (Wortsman et al., ICML 2022) for `folo weights soup --greedy-data`.
//!
//! 1. Stage A scores every candidate checkpoint individually on `--greedy-data`'s `val` split (honoring
//!    `--ema` / `--no-ema` and optional `--recalibrate-data` + `--half`) and ranks candidates descending by
//!    `mAP50-95` with deterministic original-index tie-breaking.
//! 2. Stage B starts from the single highest-scoring candidate and greedily appends each subsequent candidate
//!    to an equal-weight average if and only if the trial soup strictly improves validation `mAP50-95` by
//!    more than `--greedy-min-delta`.
//! 3. Stage C applies optional `--fuse-bn` to the cached winning `F32` detector, records `folo.soup`
//!    provenance (including `"greedy"` and optional `"bn_recalibrate"`), and writes atomically to `--output`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use folo_api::json;
use folo_core::{DType, Device};
use folo_data::{Dataset, Split};
use folo_nn::io::{
    FoloFile, Metadata, ModelFile, Purpose, SoupOptions, SoupSummary, Source, soup_to_bytes_allow_single,
    validate_soup_inputs,
};
use folo_vision::Detector;
use folo_vision::predict::f16_unavailable;
use folo_vision::train::{BnRecalReport, can_place, default_workers, recalibrate_bn_stats, resolve_device};
use folo_vision::val::{ValConfig, validate_detector};
use serde_json::{Value, json};

use super::{
    RecalInfo, RecalProvenance, check_greedy_imgsz, check_recal_imgsz, check_recal_report,
    finalize_and_save_detector, precheck_detectors, soup_nn_err,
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

impl GreedyReport {
    /// Structured JSON for `--json` stdout output (normalized forward-slash paths).
    pub(super) fn to_json(&self) -> Value {
        let candidates: Vec<Value> = self
            .candidates
            .iter()
            .map(|c| {
                json!({
                    "index": c.index,
                    "path": json::path(&c.path),
                    "source": c.source.as_str(),
                    "map50_95": json_metric(c.map50_95),
                    "map50": json_metric(c.map50),
                    "rank": c.rank,
                })
            })
            .collect();
        let trials: Vec<Value> = self
            .trials
            .iter()
            .map(|t| {
                json!({
                    "step": t.step,
                    "candidate_index": t.candidate_index,
                    "path": json::path(&t.path),
                    "soup_size": t.soup_size,
                    "map50_95": json_metric(t.map50_95),
                    "map50": json_metric(t.map50),
                    "delta_map50_95": json_metric(t.delta_map50_95),
                    "accepted": t.accepted,
                })
            })
            .collect();
        let selected: Vec<String> = self.selected_paths.iter().map(json::path).collect();
        json!({
            "data": json::path(&self.greedy_data),
            "min_delta": self.min_delta,
            "imgsz": self.imgsz,
            "batch": self.batch,
            "eval_dtype": self.eval_dtype,
            "val_images": self.val_images,
            "total_candidates": self.candidates.len(),
            "candidates": candidates,
            "trials": trials,
            "selected": selected,
            "selected_indices": self.selected_indices,
            "best_single_map50_95": self.best_single_map50_95,
            "final_map50_95": self.final_map50_95,
            "delta_map50_95": self.delta_map50_95,
        })
    }

    /// Compact provenance stored inside the output `.folo` header's `folo.soup.greedy` (basenames only).
    fn to_provenance_json(&self) -> Value {
        let candidates: Vec<Value> = self
            .candidates
            .iter()
            .map(|c| {
                json!({
                    "index": c.index,
                    "name": file_label(&c.path),
                    "source": c.source.as_str(),
                    "map50_95": json_metric(c.map50_95),
                    "map50": json_metric(c.map50),
                    "rank": c.rank,
                })
            })
            .collect();
        let trials: Vec<Value> = self
            .trials
            .iter()
            .map(|t| {
                json!({
                    "step": t.step,
                    "candidate_index": t.candidate_index,
                    "candidate": file_label(&t.path),
                    "soup_size": t.soup_size,
                    "map50_95": json_metric(t.map50_95),
                    "map50": json_metric(t.map50),
                    "delta_map50_95": json_metric(t.delta_map50_95),
                    "accepted": t.accepted,
                })
            })
            .collect();
        let selected: Vec<String> = self.selected_paths.iter().map(|p| file_label(p)).collect();
        json!({
            "min_delta": self.min_delta,
            "imgsz": self.imgsz,
            "batch": self.batch,
            "eval_dtype": self.eval_dtype,
            "val_images": self.val_images,
            "candidates": candidates,
            "trials": trials,
            "selected": selected,
            "selected_indices": self.selected_indices,
            "best_single_map50_95": self.best_single_map50_95,
            "final_map50_95": self.final_map50_95,
            "delta_map50_95": self.delta_map50_95,
        })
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

fn sort_key(ap: f64) -> f64 {
    if ap.is_finite() { ap } else { f64::NEG_INFINITY }
}

/// Deterministic ranking: descending `mAP50-95` (`total_cmp`, non-finite treated as `-inf`),
/// breaking ties by ascending original CLI input index.
fn rank_candidates(scores: &[f64]) -> Vec<usize> {
    let mut ranked: Vec<usize> = (0..scores.len()).collect();
    ranked.sort_by(|&a, &b| sort_key(scores[b]).total_cmp(&sort_key(scores[a])).then_with(|| a.cmp(&b)));
    ranked
}

/// Strict improvement gate: `trial_ap` must be finite and strictly exceed `best_ap + min_delta`.
fn should_accept_trial(trial_ap: f64, best_ap: f64, min_delta: f64) -> bool {
    trial_ap.is_finite() && best_ap.is_finite() && trial_ap > best_ap + min_delta
}

fn empty_split_err(data: &Path, split_name: &str, purpose: &str, has_issues: bool) -> CliError {
    let hint = if has_issues {
        json::cli_command(
            "run `folo dataset check {data}` to inspect missing/corrupt images or malformed labels",
            &[("data", data)],
        )
    } else {
        format!("pass a dataset with a non-empty `{split_name}` split")
    };
    rt_err("invalid_dataset", format!("{} has no {split_name} images for {purpose}", json::path(data)))
        .hint(hint)
}

#[allow(clippy::too_many_arguments)]
fn build_and_score_subset(
    resolved: &[PathBuf],
    indices: &[usize],
    use_ema: bool,
    device: Device,
    eval_dtype: DType,
    eval_imgsz: u32,
    batch: u32,
    workers: usize,
    val_ds: &Arc<dyn Dataset>,
    val_cfg: &ValConfig,
    recal: Option<&RecalRuntime>,
) -> Result<(BuiltWinner, f64, f64), CliError> {
    let subset: Vec<(PathBuf, f32)> = indices.iter().map(|&i| (resolved[i].clone(), 1.0)).collect();
    let unfused_opts = SoupOptions { use_ema, fuse_bn: false };
    let (bytes, summary) = soup_to_bytes_allow_single(&subset, &unfused_opts).map_err(soup_nn_err)?;

    let file = ModelFile::from_bytes(bytes).map_err(soup_nn_err)?;
    let meta = file.metadata().clone();
    let (mut detector, _) = Detector::from_file(&file, Purpose::Inference).map_err(soup_nn_err)?;
    drop(file);

    let recal_report = if let Some(rc) = recal {
        if detector.is_fused() {
            return Err(rt_err(
                "invalid_weights",
                "cannot recalibrate BatchNorm on a fused detector: Conv+BN layers are already folded",
            ));
        }
        if !device.is_cpu() {
            detector.to_device(device).map_err(|e| engine_error("weights soup", e.into()))?;
        }
        let report = recalibrate_bn_stats(
            &detector,
            Arc::clone(&rc.train_ds),
            eval_imgsz,
            batch as usize,
            workers,
            rc.seed,
            rc.batches,
        )
        .map_err(|e| engine_error("weights soup", e))?;
        check_recal_report(&report)?;
        if !device.is_cpu() {
            detector.to_device(Device::Cpu).map_err(|e| engine_error("weights soup", e.into()))?;
        }
        Some(report)
    } else {
        None
    };

    // Fuse and cast on a detached CPU F32 clone before uploading so the cached winning detector keeps
    // pristine F32 weights (and original unfused form when `--fuse-bn` is not requested).
    let mut eval_det = detector.fused_eval_clone().map_err(soup_nn_err)?;
    if eval_dtype != DType::F32 {
        eval_det.to_dtype(eval_dtype).map_err(soup_nn_err)?;
    }
    if !device.is_cpu() {
        eval_det.to_device(device).map_err(|e| engine_error("weights soup", e.into()))?;
    }

    let val_res = validate_detector(&eval_det, Arc::clone(val_ds), val_cfg)
        .map_err(|e| engine_error("weights soup", e))?;
    drop(eval_det);

    let map50_95 = f64::from(val_res.report.map50_95);
    let map50 = f64::from(val_res.report.map50);
    Ok((BuiltWinner { detector, meta, summary, recal_report }, map50_95, map50))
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
                if require_unfused {
                    check_recal_imgsz(sz, &from)?;
                } else {
                    check_greedy_imgsz(sz, &from)?;
                }
            }
            stored_imgszs[0]
        }
    };

    let model_num_classes = {
        let f = FoloFile::open(&resolved[0]).map_err(soup_nn_err)?;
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
        Some(rc) => {
            let (val_ds, _) = open_dataset_splits_path(cfg.greedy_data, fmt, &[Split::Val])?;
            if val_ds.val.is_empty() {
                return Err(empty_split_err(
                    cfg.greedy_data,
                    "val",
                    "greedy model soup",
                    !val_ds.report.issues.is_empty(),
                ));
            }
            let (train_ds, _) = open_dataset_splits_path(&rc.data, fmt, &[Split::Train])?;
            if train_ds.train.is_empty() {
                return Err(empty_split_err(
                    &rc.data,
                    "train",
                    "BatchNorm recalibration",
                    !train_ds.report.issues.is_empty(),
                ));
            }
            (val_ds.val, Some(train_ds.train))
        }
        None => {
            let (val_ds, _) = open_dataset_splits_path(cfg.greedy_data, fmt, &[Split::Val])?;
            if val_ds.val.is_empty() {
                return Err(empty_split_err(
                    cfg.greedy_data,
                    "val",
                    "greedy model soup",
                    !val_ds.report.issues.is_empty(),
                ));
            }
            (val_ds.val, None)
        }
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
    let val_ds: Arc<dyn Dataset> = Arc::new(val_part);
    let recal_runtime = match (cfg.recal, train_part) {
        (Some(rc), Some(train)) => {
            Some(RecalRuntime { train_ds: Arc::new(train), batches: rc.batches, seed: rc.seed })
        }
        _ => None,
    };

    // 3. Initialize device and evaluation precision (`--half` applies only to GPU validation; recalibration
    //    and saved weights always stay F32).
    crate::engine::init_device(cfg.device_spec);
    let device = resolve_device(cfg.device_spec).map_err(|e| engine_error("weights soup", e))?;
    can_place(device).map_err(|e| engine_error("weights soup", e))?;
    let half_fallback = cfg.half.then(|| f16_unavailable(device)).flatten();
    if let Some(why) = &half_fallback {
        eprintln!("note: --half: {why}");
    }
    let eval_dtype = if cfg.half && half_fallback.is_none() { DType::F16 } else { DType::F32 };
    let eval_dtype_str = if eval_dtype == DType::F16 { "f16" } else { "f32" };
    let workers = cfg.workers.unwrap_or_else(default_workers);
    let val_cfg = ValConfig { samples: 0, workers, ..ValConfig::new(eval_imgsz, cfg.batch as usize) };

    let started = Instant::now();

    // 4. Stage A — Score each candidate individually and cache only the single highest-ranked winner.
    let mut raw_scores = Vec::with_capacity(resolved.len());
    let mut raw_map50 = Vec::with_capacity(resolved.len());
    let mut raw_sources = Vec::with_capacity(resolved.len());
    let mut best_stage_a: Option<(usize, f64, BuiltWinner)> = None;

    for i in 0..resolved.len() {
        let (built, map50_95, map50) = build_and_score_subset(
            resolved,
            &[i],
            cfg.use_ema,
            device,
            eval_dtype,
            eval_imgsz,
            cfg.batch,
            workers,
            &val_ds,
            &val_cfg,
            recal_runtime.as_ref(),
        )?;
        let src = built.summary.sources[0];
        raw_scores.push(map50_95);
        raw_map50.push(map50);
        raw_sources.push(src);

        let take = match &best_stage_a {
            None => true,
            Some((best_idx, best_ap, _)) => {
                sort_key(map50_95).total_cmp(&sort_key(*best_ap)).then_with(|| best_idx.cmp(&i)).is_gt()
            }
        };
        if take {
            best_stage_a = Some((i, map50_95, built));
        }
    }

    let ranked = rank_candidates(&raw_scores);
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
            source: raw_sources[idx],
            map50_95: raw_scores[idx],
            map50: raw_map50[idx],
            rank: pos + 1,
        })
        .collect();

    // 5. Stage B — Greedy forward selection over equal-weight soups.
    let mut selected = vec![ranked[0]];
    let mut best_ap = best_single_ap;
    let mut trials = Vec::with_capacity(ranked.len().saturating_sub(1));

    for (step_idx, &cand_idx) in ranked.iter().skip(1).enumerate() {
        let mut trial_indices = selected.clone();
        trial_indices.push(cand_idx);
        let (trial_winner, trial_ap, trial_map50) = build_and_score_subset(
            resolved,
            &trial_indices,
            cfg.use_ema,
            device,
            eval_dtype,
            eval_imgsz,
            cfg.batch,
            workers,
            &val_ds,
            &val_cfg,
            recal_runtime.as_ref(),
        )?;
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

    // 6. Stage C — Finalize (optional `--fuse-bn`), embed provenance, and save atomically.
    let selected_paths: Vec<PathBuf> = selected.iter().map(|&i| resolved[i].clone()).collect();
    let greedy_report = GreedyReport {
        greedy_data: cfg.greedy_data.to_path_buf(),
        min_delta: cfg.min_delta,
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
    let recal_info = winner.recal_report.map(|r| RecalInfo {
        layers: r.layers,
        batches: r.batches,
        images: r.images,
        imgsz: eval_imgsz,
        device: device.to_string(),
    });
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
