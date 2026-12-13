//! Models: the model list and a model's evaluation (PR curves, confusion matrix, per-class
//! metrics) with export.

mod class_table;
mod compare;
mod confusion;
mod confusion_ink;
mod detail;
mod details;
pub(crate) mod export_builder;
mod groups;
mod list;
mod pr;

pub(crate) use compare::ModelCompareState;
pub(crate) use export_builder::{MODEL_CLI_CONF, MODEL_CLI_IOU, ModelCliState};
#[cfg(test)]
pub(crate) use groups::group_models;
#[cfg(test)]
pub(crate) use list::filter_models;

use folo_ui::{Div, SharedString, Styled};

use crate::api::{Model, ModelEval};
use crate::arch::ModelArch;
use crate::screens::kit;
use crate::store::Store;
use crate::theme::Theme;
use crate::ui::{Tone, badge, panel};

pub(super) use kit::{
    ScreenDivExt, ScreenDivExt as ModelDivExt, ScreenUi as ModelCtx, class_name, cmp_opt_f64, fit_prefix,
    fixed_cols_width, hover_bg, hstack as row, sm, sm_tnum, sm_wrap, vstack as col,
};

/// Use the same operating point for the chart caption and Playground handoff.
/// A sweep with no correct predictions can report a cutoff of one, tied at zero F1.
pub(crate) fn recommended_conf(m: &Model, ev: Option<&ModelEval>) -> Option<f32> {
    if let Some(ev) = ev {
        if !ev.per_class.iter().any(|c| c.precision > 0. && c.recall > 0.) {
            return None;
        }
        if let Some(conf) = ev.best_f1_conf {
            return (0.0..=1.0).contains(&conf).then_some(conf);
        }
    }
    detail::run_metrics(m)
        .and_then(|mm| crate::ui::operating_conf(mm.best_f1_conf, mm.precision, mm.recall))
        .filter(|c| (0.0..=1.0).contains(c))
}

/// A calibration must have measured a useful point before we offer it for inference.
pub(crate) fn useful_calibration(cal: &folo_vision::ThresholdCalibration) -> bool {
    (0.0..=1.0).contains(&cal.global.best_conf)
        && (0.0..=1.0).contains(&cal.global.best_f1)
        && cal.global.best_f1 > 0.
        && crate::screens::playground::calibrated_classes(cal).next().is_some()
}

pub(super) fn wrap_row(gap: f32) -> Div {
    row(gap).flex_wrap()
}
pub(super) fn wrap_between(gap: f32) -> Div {
    wrap_row(gap).justify_between()
}
pub(super) fn panel_col(t: &Theme) -> Div {
    panel(t).col()
}
pub(super) fn row_rule(t: &Theme, gap: f32) -> Div {
    row(gap).px(folo_ui::px(16.)).rule_b(t)
}
pub(super) fn muted(t: &Theme, s: impl Into<SharedString>) -> Div {
    sm(t.text_tertiary, s)
}
pub(super) fn muted_wrap(t: &Theme, s: impl Into<SharedString>) -> Div {
    sm_wrap(t.text_tertiary, s)
}
pub(super) fn arch_badge(t: &Theme, ma: ModelArch) -> Div {
    badge(t, ma.as_str(), if ma.is_v2() { Tone::Accent } else { Tone::Neutral })
}

/// Ready evaluation report for model `id`, if loaded.
pub(super) fn model_eval<'a>(store: &'a Store, id: &str) -> Option<&'a ModelEval> {
    store.evals.get(id)?.ready()
}

/// `(dataset_name, split)` directly recorded on an evaluation report, if present.
pub(super) fn eval_dataset_split(ev: &ModelEval) -> Option<(String, &'static str)> {
    ev.dataset_name.clone().zip(ev.split.map(|s| s.as_str()))
}

/// Joins a `(value, unit)` pair from `count_si` or `bytes` with a space.
pub(super) fn fmt_pair((v, u): (String, &str)) -> String {
    format!("{v} {u}")
}

/// `(dataset_id, dataset_name, split)` inferred from `m`'s source run, if both exist in `store`.
pub(super) fn run_dataset_split(store: &Store, m: &Model) -> Option<(String, String, &'static str)> {
    let r = store.run(m.run_id.as_deref()?)?;
    let d = store.dataset_summary(&r.config.dataset_id)?;
    Some((d.id.clone(), d.name.clone(), if d.splits.val == 0 { "train" } else { "val" }))
}

impl crate::app::FoloApp {
    pub(super) fn mctx<'a, 'w, 'c, 'cx>(
        &'a self,
        w: &'w folo_ui::Window,
        cx: &'c mut folo_ui::Context<'cx, Self>,
    ) -> ModelCtx<'a, 'w, 'c, 'cx> {
        self.kit(w, cx)
    }
}
