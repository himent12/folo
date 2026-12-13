//! Pure state, curve extraction, and hyperparameter diff logic for Multi-Run Compare (`Route::RunCompare`).

use std::collections::HashSet;
use std::sync::Arc;

use super::fmt_optimizer_name;
use crate::api::{Optimizer, Run, RunStatus};
use crate::store::RunData;

/// Cache key identifying a set of transformed loss curves on `Route::RunCompare` so hover-only
/// repaints reuse the exact `Arc<Vec<(f32, f32)>>` instances and hit the chart EMA memo cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LossSeriesCacheKey {
    pub runs: Vec<(String, usize, u64, u32, u64)>,
    pub loss_part: usize,
    pub x_axis: CompareXAxis,
}

pub type CachedLossSeries = (LossSeriesCacheKey, Vec<Arc<Vec<(f32, f32)>>>);

/// Maximum number of runs compared side by side.
pub const RUN_COMPARE_MAX: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CompareMapMetric {
    #[default]
    Map50_95,
    Map50,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CompareXAxis {
    #[default]
    Epochs,
    Progress,
}

/// Persistent client state for the Multi-Run Compare workflow.
#[derive(Clone, Debug)]
pub struct RunCompareState {
    pub ids: Vec<String>,
    pub(crate) styles: crate::charts::ComparisonSlots,
    pub seeded: bool,
    pub select_mode: bool,
    pub pinned_run: Option<String>,
    pub map_metric: CompareMapMetric,
    pub loss_part: usize,
    pub loss_smooth: bool,
    pub loss_log_y: bool,
    pub x_axis: CompareXAxis,
    pub show_identical: bool,
    pub hover: Option<f32>,
    pub hover_on: Option<&'static str>,
    pub loss_cache: Option<CachedLossSeries>,
}

impl Default for RunCompareState {
    fn default() -> Self {
        Self {
            ids: Vec::new(),
            styles: Default::default(),
            seeded: false,
            select_mode: false,
            pinned_run: None,
            map_metric: CompareMapMetric::Map50_95,
            loss_part: 3,
            loss_smooth: true,
            loss_log_y: true,
            x_axis: CompareXAxis::Epochs,
            show_identical: false,
            hover: None,
            hover_on: None,
            loss_cache: None,
        }
    }
}

impl RunCompareState {
    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HyperparamRow {
    pub label: &'static str,
    pub values: Vec<String>,
    pub differs: bool,
    pub off_base: Vec<bool>,
}

/// Picks up to `RUN_COMPARE_MAX` sensible default runs to compare, starting with `preferred` if
/// provided. Prefers runs that have recorded epochs/metrics and share the baseline run's dataset.
pub fn default_compare_runs(runs: &[Run], preferred: Option<&str>) -> Vec<String> {
    let baseline = preferred
        .and_then(|id| runs.iter().find(|r| r.id == id))
        .or_else(|| {
            runs.iter()
                .find(|r| r.best.is_some() && matches!(r.status, RunStatus::Completed | RunStatus::Running))
        })
        .or_else(|| runs.iter().find(|r| r.epoch > 0 || r.best.is_some()))
        .or_else(|| runs.first());
    let Some(base) = baseline else { return Vec::new() };
    let base_ds = base.config.dataset_id.as_str();
    let mut rest: Vec<&Run> = runs.iter().filter(|r| r.id != base.id).collect();
    let score =
        |r: &Run| r.best.as_ref().map_or(-1.0f32, |x| if x.map50_95.is_finite() { x.map50_95 } else { -1.0 });
    rest.sort_by(|a, b| {
        (b.config.dataset_id == base_ds)
            .cmp(&(a.config.dataset_id == base_ds))
            .then((b.best.is_some() || b.epoch > 0).cmp(&(a.best.is_some() || a.epoch > 0)))
            .then(score(b).total_cmp(&score(a)))
    });
    let mut out = vec![base.id.clone()];
    out.extend(rest.into_iter().take(3.min(RUN_COMPARE_MAX) - 1).map(|r| r.id.clone()));
    out
}

/// Deduplicates `ids`, drops runs no longer present in `runs`, and enforces `RUN_COMPARE_MAX`.
pub fn reconcile_compare_runs(ids: &[String], runs: &[Run]) -> Vec<String> {
    let known: HashSet<&str> = runs.iter().map(|r| r.id.as_str()).collect();
    let mut seen = HashSet::new();
    ids.iter()
        .filter(|id| known.contains(id.as_str()) && seen.insert(id.as_str()))
        .take(RUN_COMPARE_MAX)
        .cloned()
        .collect()
}

/// True when all compared runs trained on the same dataset (or fewer than 2 runs are compared).
pub fn same_dataset(runs: &[Run]) -> bool {
    runs.first().is_none_or(|f| runs.iter().all(|r| r.config.dataset_id == f.config.dataset_id))
}

pub fn map_x(x: f32, planned_epochs: u32, x_axis: CompareXAxis) -> f32 {
    match x_axis {
        CompareXAxis::Epochs => x,
        CompareXAxis::Progress => (x / planned_epochs.max(1) as f32 * 100.0).clamp(0.0, 100.0),
    }
}

fn project_points(src: &[(f32, f32)], planned_epochs: u32, x_axis: CompareXAxis) -> Vec<(f32, f32)> {
    src.iter()
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|&(x, y)| (map_x(x, planned_epochs, x_axis), y))
        .collect()
}

pub fn build_map_points(
    run: &Run,
    data: &RunData,
    metric: CompareMapMetric,
    x_axis: CompareXAxis,
) -> Vec<(f32, f32)> {
    let d = data.derived();
    let src = match metric {
        CompareMapMetric::Map50_95 => &d.map50_95,
        CompareMapMetric::Map50 => &d.map50,
    };
    project_points(src, run.epochs, x_axis)
}

pub fn build_loss_points(run: &Run, data: &RunData, part: usize, x_axis: CompareXAxis) -> Vec<(f32, f32)> {
    project_points(&data.derived().loss[part.min(3)], run.epochs, x_axis)
}

pub fn shared_x_max<S: AsRef<Vec<(f32, f32)>>>(runs: &[Run], series: &[S], x_axis: CompareXAxis) -> f32 {
    match x_axis {
        CompareXAxis::Progress => 100.0,
        CompareXAxis::Epochs => {
            let from_series = series
                .iter()
                .flat_map(|pts| pts.as_ref().iter())
                .map(|p| p.0)
                .filter(|v| v.is_finite())
                .fold(0.0f32, f32::max);
            let from_runs = runs.iter().map(|r| r.epoch.max(1) as f32).fold(0.0f32, f32::max);
            from_series.max(from_runs).max(1.0)
        }
    }
}

/// Marks which runs hold the highest `best.map50_95` within their dataset group (at 3-decimal
/// display precision). A dataset with only one run in the comparison gets no winner badge.
pub fn best_map_winners(runs: &[Run]) -> Vec<bool> {
    let mut winners = vec![false; runs.len()];
    let mut seen = HashSet::new();
    for ds in runs.iter().map(|r| r.config.dataset_id.as_str()).filter(|ds| seen.insert(*ds)) {
        let idxs: Vec<usize> =
            runs.iter().enumerate().filter(|(_, r)| r.config.dataset_id == ds).map(|(i, _)| i).collect();
        if idxs.len() < 2 {
            continue;
        }
        let max_v = idxs
            .iter()
            .filter_map(|&i| runs[i].best.as_ref().map(|b| b.map50_95).filter(|v| v.is_finite()))
            .fold(f32::NEG_INFINITY, f32::max);
        if !max_v.is_finite() {
            continue;
        }
        let max_key = format!("{max_v:.3}");
        for i in idxs {
            if runs[i]
                .best
                .as_ref()
                .is_some_and(|b| b.map50_95.is_finite() && format!("{:.3}", b.map50_95) == max_key)
            {
                winners[i] = true;
            }
        }
    }
    winners
}

/// Builds the full hyperparameter diff table rows across `runs`.
pub fn hyperparam_rows_with_arch(
    runs: &[Run],
    dataset_name: impl Fn(&Run) -> String,
    model_name: impl Fn(&str) -> String,
    arch_of: impl Fn(&Run) -> crate::arch::ModelArch,
) -> Vec<HyperparamRow> {
    let make = |label: &'static str, f: &dyn Fn(&Run) -> (String, String)| -> HyperparamRow {
        let pairs: Vec<(String, String)> = runs.iter().map(f).collect();
        let base_key = pairs.first().map_or("", |p| p.0.as_str());
        let off_base = pairs.iter().enumerate().map(|(i, (k, _))| i > 0 && k != base_key).collect();
        let differs = pairs.iter().any(|(k, _)| k != base_key);
        HyperparamRow { label, values: pairs.into_iter().map(|(_, v)| v).collect(), differs, off_base }
    };
    vec![
        make("Dataset", &|r| (r.config.dataset_id.clone(), dataset_name(r))),
        make("Model", &|r| {
            let a = arch_of(r).as_str().to_string();
            (a.clone(), a)
        }),
        make("Start from", &|r| {
            (
                r.config.weights.clone().unwrap_or_default(),
                r.config.weights.as_deref().map_or_else(|| "From scratch".into(), &model_name),
            )
        }),
        make("Batch", &|r| {
            let batch = r.resolved.as_ref().map_or(r.config.batch, |s| s.batch).to_string();
            (batch.clone(), batch)
        }),
        make("Effective batch", &|r| {
            let Some(s) = &r.resolved else { return (String::new(), "—".into()) };
            let batch = u64::from(s.batch) * u64::from(s.accumulate);
            let text = if s.accumulate > 1 {
                format!("{batch} ({} × {})", s.accumulate, s.batch)
            } else {
                batch.to_string()
            };
            (text.clone(), text)
        }),
        make("Image size", &|r| (r.config.imgsz.to_string(), format!("{} px", r.config.imgsz))),
        make("Optimizer", &|r| {
            let key = match (r.config.optimizer, r.resolved.as_ref().map(|s| s.optimizer)) {
                (Optimizer::Auto, None) => "Auto:pending".into(),
                (Optimizer::Auto, Some(opt)) => format!("Auto:{opt:?}"),
                (Optimizer::Sgd, _) => "Sgd".into(),
                (Optimizer::Adamw, _) => "Adamw".into(),
                (Optimizer::Musgd, _) => "Musgd".into(),
                (other, resolved) => format!("{other:?}:{resolved:?}"),
            };
            (key, fmt_optimizer_name(r))
        }),
        make("LR", &|r| {
            let lr0 = r.resolved.as_ref().map_or(r.config.lr0 as f64, |s| s.lr0);
            let requested = r.config.lr0;
            let value = if lr0 as f32 == requested {
                requested.to_string()
            } else {
                format!("{lr0} (requested {requested})")
            };
            (value.clone(), value)
        }),
        make("Warmup", &|r| {
            let Some(s) = &r.resolved else { return (String::new(), "—".into()) };
            let steps = s.warmup_iters;
            let text = if steps == 0 {
                "None".into()
            } else {
                let epochs = steps as f64 / s.optimizer_steps_per_epoch.max(1) as f64;
                let rounded = if epochs < 10. { (epochs * 10.).round() / 10. } else { epochs.round() };
                let step = if steps == 1 { "step" } else { "steps" };
                let epoch = if rounded == 1. { "epoch" } else { "epochs" };
                format!("{steps} optimizer {step} ({rounded} {epoch})")
            };
            (text.clone(), text)
        }),
        make("EMA", &|r| {
            let text = crate::ui::fmt_ema_window(r.resolved.as_ref().and_then(|s| s.ema_decay))
                .unwrap_or_else(|| "—".into());
            (text.clone(), text)
        }),
        make("Mosaic / mixup", &|r| {
            let a = &r.config.augment;
            (format!("{}:{}", a.mosaic.to_bits(), a.mixup.to_bits()), format!("{} / {}", a.mosaic, a.mixup))
        }),
        make("Close mosaic", &|r| {
            let requested = r.config.augment.close_mosaic;
            let actual = r
                .resolved
                .as_ref()
                .and_then(|s| s.close_mosaic)
                .unwrap_or_else(|| crate::api::capped_close_mosaic(requested, r.config.epochs));
            let mut text = match actual {
                0 => "never".to_string(),
                1 => "last 1 epoch".to_string(),
                n => format!("last {n} epochs"),
            };
            if actual != requested {
                text.push_str(&format!(" (requested {requested})"));
            }
            (text.clone(), text)
        }),
        make("Precision", &|r| {
            (r.config.amp.to_string(), if r.config.amp { "Mixed precision (f16)" } else { "f32" }.into())
        }),
        make("Head", &|r| {
            (
                format!("{:?}", r.config.head),
                if r.config.head == crate::api::Head::O2o {
                    "End-to-end (no NMS)"
                } else {
                    "NMS (one-to-many)"
                }
                .into(),
            )
        }),
        make("Seed", &|r| (r.config.seed.to_string(), r.config.seed.to_string())),
        make("Device", &|r| {
            let d = if r.device.is_empty() { r.config.device.clone() } else { r.device.clone() };
            let display = if let Some(name) = d.strip_suffix(" (cpu)") {
                format!(
                    "{} (CPU)",
                    name.strip_prefix("Intel(R) ").or_else(|| name.strip_prefix("AMD ")).unwrap_or(name)
                )
            } else {
                crate::ui::device_label(&d)
            };
            (d, display)
        }),
    ]
}

#[cfg(test)]
pub fn hyperparam_rows(
    runs: &[Run],
    dataset_name: impl Fn(&Run) -> String,
    model_name: impl Fn(&str) -> String,
) -> Vec<HyperparamRow> {
    hyperparam_rows_with_arch(runs, dataset_name, model_name, |r| crate::arch::ModelArch::v1(r.config.arch))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Backend, mock::MockBackend};

    #[test]
    fn compare_selection_hyperparams_and_curves() {
        let api = MockBackend::new(4200, true);
        let runs = api.runs().unwrap();
        let by_id = |id: &str| runs.iter().find(|r| r.id == id).unwrap().clone();
        let picked = default_compare_runs(&runs, Some("run_52e8"));
        assert!(picked.len() >= 2 && picked.len() <= RUN_COMPARE_MAX && picked[0] == "run_52e8");
        assert_eq!(by_id("run_52e8").config.dataset_id, by_id(&picked[1]).config.dataset_id);
        assert_eq!(
            reconcile_compare_runs(
                &["run_52e8", "missing", "run_52e8", "run_a19f", "run_7d1e", "run_1a2b", "run_c9f1"]
                    .map(str::to_string),
                &runs
            ),
            ["run_52e8", "run_a19f", "run_7d1e", "run_1a2b"]
        );

        let (r_s, r_m, r_other) = (by_id("run_52e8"), by_id("run_a19f"), by_id("run_7d1e"));
        let pair = vec![r_s.clone(), r_m];
        let rows = hyperparam_rows(&pair, |r| r.config.dataset_id.clone(), str::to_string);
        let find = |name: &str| rows.iter().find(|row| row.label == name).unwrap();
        assert!(
            same_dataset(&pair)
                && !find("Dataset").differs
                && find("Model").differs
                && find("Model").off_base == [false, true]
                && find("Precision").values == ["Mixed precision (f16)", "f32"]
        );
        assert!(
            !same_dataset(&[r_s.clone(), r_other.clone()])
                && best_map_winners(&[r_s.clone(), r_other]) == [false, false]
                && best_map_winners(&pair).iter().any(|&w| w)
        );

        // Automatic optimization can produce the same effective rate for distinct requests.
        let mut different_request = r_s.clone();
        different_request.config.lr0 += 0.01;
        let rates = hyperparam_rows(
            &[r_s.clone(), different_request],
            |r| r.config.dataset_id.clone(),
            str::to_string,
        );
        let rate = rates.iter().find(|row| row.label == "LR").unwrap();
        assert!(rate.differs && rate.off_base == [false, true] && rate.values[0] != rate.values[1]);

        let mut unresolved = r_s.clone();
        unresolved.resolved = None;
        let mut resolved = r_s.clone();
        let s = resolved.resolved.as_mut().expect("mock training settings");
        s.batch = 8;
        s.accumulate = 4;
        s.warmup_iters = 3;
        s.optimizer_steps_per_epoch = 2;
        s.ema_decay = Some(0.9999);
        s.close_mosaic = Some(1);
        resolved.config.augment.close_mosaic = 10;
        let settings =
            hyperparam_rows(&[unresolved, resolved], |r| r.config.dataset_id.clone(), str::to_string);
        for (label, expected) in [
            ("Effective batch", "32 (4 × 8)"),
            ("Warmup", "3 optimizer steps (1.5 epochs)"),
            ("EMA", "window 10000 steps"),
            ("Close mosaic", "last 1 epoch (requested 10)"),
        ] {
            let values = &settings.iter().find(|row| row.label == label).unwrap().values;
            assert_eq!(values[1], expected);
            if label != "Close mosaic" {
                assert_eq!(values[0], "—");
            }
        }

        let data = RunData::new(api.metrics(&r_s.id).unwrap(), r_s.steps_per_epoch);
        let (ep, pct) = (
            build_map_points(&r_s, &data, CompareMapMetric::Map50_95, CompareXAxis::Epochs),
            build_map_points(&r_s, &data, CompareMapMetric::Map50_95, CompareXAxis::Progress),
        );
        assert!(!ep.is_empty() && ep.len() == pct.len() && (pct.last().unwrap().0 - 100.0).abs() < 1e-3);
        let loss = build_loss_points(&r_s, &data, 3, CompareXAxis::Epochs);
        assert!(!loss.is_empty() && loss.iter().all(|(x, y)| x.is_finite() && y.is_finite()));
    }
}
