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

use std::cmp::Ordering;
use std::rc::Rc;

use folo_ui::{
    Context, Div, FontWeight, Hsla, ParentElement, SharedString, Stateful, StatefulInteractiveElement,
    Styled, Window, div, px,
};

use crate::api::{Model, ModelEval};
use crate::app::{FoloApp, act};
use crate::arch::ModelArch;
use crate::controls::{Btn, tip};
use crate::store::Store;
use crate::theme::{Theme, radius, ty};
use crate::ui::{StyledExt, Tone, badge, panel, text};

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

/// Concise zero-wrapper layout/border shorthands over `folo_ui::Styled`.
pub(super) trait ModelDivExt: Styled {
    fn pad_xy(self, x: f32, y: f32) -> Self {
        self.px(px(x)).py(px(y))
    }
    fn rule_b(self, t: &Theme) -> Self {
        self.border_b_1().border_color(t.line_subtle)
    }
    fn w_fix(self, w: f32) -> Self {
        self.w(px(w)).flex_none()
    }
    fn grow_min0(self) -> Self {
        self.flex_1().min_w_0()
    }
    fn full_min0(self) -> Self {
        self.w_full().min_w_0()
    }
    fn med(self) -> Self {
        self.font_weight(FontWeight::MEDIUM)
    }
    fn surface(self, bg: Hsla, border: Hsla, r: f32) -> Self {
        self.rounded(px(r)).bg(bg).border_1().border_color(border)
    }
}
impl<T: Styled> ModelDivExt for T {}

pub(super) fn col(gap: f32) -> Div {
    div().flex().flex_col().gap(px(gap))
}
pub(super) fn row(gap: f32) -> Div {
    div().flex().items_center().gap(px(gap))
}
pub(super) fn wrap_row(gap: f32) -> Div {
    row(gap).flex_wrap()
}
pub(super) fn wrap_between(gap: f32) -> Div {
    wrap_row(gap).justify_between()
}
pub(super) fn panel_col(t: &Theme) -> Div {
    panel(t).flex().flex_col()
}
pub(super) fn row_rule(t: &Theme, gap: f32) -> Div {
    row(gap).px(px(16.)).rule_b(t)
}
pub(super) fn hover_bg<E: StatefulInteractiveElement + Styled>(t: &Theme, el: E) -> E {
    el.rounded(px(radius::SM)).cursor_pointer().hover(|s| s.bg(t.bg_hover)).active(|s| s.bg(t.bg_active))
}
pub(super) fn sm(ink: Hsla, s: impl Into<SharedString>) -> Div {
    text(ty::SM, ink).child(s.into())
}
pub(super) fn sm_tnum(ink: Hsla, s: impl Into<SharedString>) -> Div {
    text(ty::SM, ink).tnum().child(s.into())
}
pub(super) fn sm_wrap(ink: Hsla, s: impl Into<SharedString>) -> Div {
    text(ty::SM, ink).whitespace_normal().child(s.into())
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

/// Compares optional finite numeric sort keys so `None` / non-finite always sort last.
pub(super) fn cmp_opt_f64(a: Option<f64>, b: Option<f64>, desc: bool) -> Ordering {
    match (a.filter(|v| v.is_finite()), b.filter(|v| v.is_finite())) {
        (Some(va), Some(vb)) => {
            let o = va.total_cmp(&vb);
            if desc { o.reverse() } else { o }
        }
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

/// Ready evaluation report for model `id`, if loaded.
pub(super) fn model_eval<'a>(store: &'a Store, id: &str) -> Option<&'a ModelEval> {
    store.evals.get(id)?.ready()
}

/// `(dataset_name, split)` directly recorded on an evaluation report, if present.
pub(super) fn eval_dataset_split(ev: &ModelEval) -> Option<(String, &'static str)> {
    ev.dataset_name.clone().zip(ev.split.map(|s| s.as_str()))
}

/// Display name for class index `c`, falling back to `"class {c}"`.
pub(super) fn class_name(classes: &[String], c: usize) -> String {
    classes.get(c).cloned().unwrap_or_else(|| format!("class {c}"))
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

/// Short-lived control builder binding `(app, window, cx)` so repeated buttons/segments/chips stay
/// concise without allocating static labels or adding wrapper divs.
pub(super) struct ModelCtx<'a, 'w, 'c, 'cx> {
    pub app: &'a FoloApp,
    pub w: &'w Window,
    pub cx: &'c mut Context<'cx, FoloApp>,
}

impl ModelCtx<'_, '_, '_, '_> {
    pub fn btn(
        &mut self,
        k: &str,
        lbl: impl Into<SharedString>,
        kind: Btn,
        ic: Option<&'static str>,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> Stateful<Div> {
        self.app.button(k, lbl, kind, ic, self.w, self.cx, act(f))
    }

    pub fn sec(
        &mut self,
        k: &str,
        lbl: impl Into<SharedString>,
        ic: Option<&'static str>,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> Stateful<Div> {
        self.btn(k, lbl, Btn::Secondary, ic, f)
    }

    pub fn dis(
        &mut self,
        k: &str,
        lbl: impl Into<SharedString>,
        kind: Btn,
        ic: Option<&'static str>,
        why: &'static str,
    ) -> Stateful<Div> {
        self.app.button_disabled(k, lbl, kind, ic, why, self.w, self.cx)
    }

    pub fn ico(
        &mut self,
        k: &str,
        ic: &'static str,
        tip_text: &'static str,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> Stateful<Div> {
        self.app.icon_button(k, ic, tip_text, self.w, self.cx, act(f))
    }

    pub fn seg(
        &mut self,
        k: &str,
        opts: &[&str],
        sel: usize,
        f: impl Fn(&mut FoloApp, usize, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> Stateful<Div> {
        self.app.segmented(k, opts, sel, self.w, self.cx, Rc::new(f))
    }

    pub fn enum_seg<T: Copy + PartialEq + 'static>(
        &mut self,
        k: &str,
        all: &'static [T],
        labels: &[&str],
        cur: T,
        f: impl Fn(&mut FoloApp, T) + 'static,
    ) -> Stateful<Div> {
        let sel = all.iter().position(|v| *v == cur).unwrap_or(0);
        self.seg(k, labels, sel, move |this, i, _, cx| {
            f(this, all[i.min(all.len() - 1)]);
            cx.notify();
        })
    }

    pub fn count_seg<T: Copy + PartialEq + 'static>(
        &mut self,
        k: &str,
        items: &[(T, &str, usize)],
        cur: T,
        f: impl Fn(&mut FoloApp, T) + 'static,
    ) -> Stateful<Div> {
        let labels: Vec<String> = items.iter().map(|(_, n, c)| format!("{n}\u{a0}{c}")).collect();
        let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
        let vals: Vec<T> = items.iter().map(|(v, _, _)| *v).collect();
        let sel = vals.iter().position(|v| *v == cur).unwrap_or(0);
        self.seg(k, &refs, sel, move |this, i, _, cx| {
            f(this, vals[i]);
            cx.notify();
        })
    }

    pub fn chip_tip(
        &mut self,
        k: &str,
        lbl: impl Into<SharedString>,
        on: bool,
        tip_text: impl Into<SharedString>,
        f: impl Fn(&mut FoloApp) + 'static,
    ) -> Stateful<Div> {
        self.app
            .chip(
                k,
                lbl,
                on,
                None,
                None,
                self.w,
                self.cx,
                act(move |this, _, cx| {
                    f(this);
                    cx.notify();
                }),
            )
            .tooltip(tip(tip_text, None))
    }

    pub fn bind_sm(
        &mut self,
        el: Stateful<Div>,
        k: &str,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> Stateful<Div> {
        self.app.bind(el, k, radius::SM, self.w, self.cx, act(f))
    }
}

impl FoloApp {
    pub(super) fn mctx<'a, 'w, 'c, 'cx>(
        &'a self,
        w: &'w Window,
        cx: &'c mut Context<'cx, Self>,
    ) -> ModelCtx<'a, 'w, 'c, 'cx> {
        ModelCtx { app: self, w, cx }
    }
}
