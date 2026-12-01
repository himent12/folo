//! Dataset Class-Balance & Annotation Quality Strip: computes exact max-to-min class imbalance
//! ratios, rarest-class and zero-box class indicators, and empty/unlabeled image stats strictly
//! from loaded `Dataset` / `DatasetStats`, with one-click filter jumps into the dataset gallery.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, StatefulInteractiveElement, Styled,
    Window, div, px,
};

use super::{ScreenDivExt, UNDERREPRESENTED_BOXES, fmt_share, hwrap, sm, sm_tnum, tip0};
use crate::api::{Dataset, DatasetStats, SplitsExt};
use crate::app::{DsTab, FoloApp};
use crate::theme::{Theme, theme};
use crate::ui::*;

const SKEW_WARN: f64 = 5.0;
const SKEW_SEVERE: f64 = 20.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BalanceSeverity {
    SingleOrEmpty,
    Balanced,
    Skewed,
    Severe,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClassCountSummary {
    pub index: u32,
    pub name: String,
    pub count: u64,
    pub share: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClassBalanceSummary {
    pub total_images: u64,
    pub total_boxes: u64,
    pub empty_images: u64,
    pub empty_share: f64,
    pub dominant: Option<ClassCountSummary>,
    pub rarest_present: Option<ClassCountSummary>,
    pub zero_classes: Vec<(u32, String)>,
    pub underrepresented_count: usize,
    pub imbalance_ratio: Option<f64>,
    pub severity: BalanceSeverity,
}

impl ClassBalanceSummary {
    /// Computes exact class-balance and annotation-quality metrics from `ds` and `s`.
    pub fn compute(ds: &Dataset, s: &DatasetStats) -> Self {
        let total_images = ds.splits.total();
        let empty_images = s.empty_images;
        let empty_share = if total_images > 0 { empty_images as f64 / total_images as f64 } else { 0.0 };

        let (mut total_boxes, mut present, mut zero_classes) = (0u64, Vec::new(), Vec::new());
        for (i, name) in ds.classes.iter().enumerate() {
            let count = s.class_counts.get(i).copied().unwrap_or(0);
            total_boxes = total_boxes.saturating_add(count);
            if count == 0 {
                zero_classes.push((i as u32, name.clone()));
            } else {
                present.push((i as u32, name.as_str(), count));
            }
        }
        let denom = total_boxes.max(1) as f64;
        let mk = |&(index, name, count): &(u32, &str, u64)| ClassCountSummary {
            index,
            name: name.to_string(),
            count,
            share: count as f64 / denom,
        };
        let dominant = present.iter().max_by(|a, b| a.2.cmp(&b.2).then_with(|| b.0.cmp(&a.0))).map(mk);
        let rarest_present = present.iter().min_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0))).map(mk);
        let underrepresented_count = present.iter().filter(|&&(_, _, c)| c < UNDERREPRESENTED_BOXES).count();

        let imbalance_ratio = match (&dominant, &rarest_present) {
            (Some(hi), Some(lo)) if present.len() >= 2 && lo.count > 0 => {
                Some(((hi.count as f64 / lo.count as f64) * 10.0).round() / 10.0)
            }
            _ => None,
        };
        let severity = if !zero_classes.is_empty() && !present.is_empty() {
            BalanceSeverity::Severe
        } else if let Some(ratio) = imbalance_ratio {
            if ratio >= SKEW_SEVERE {
                BalanceSeverity::Severe
            } else if ratio > SKEW_WARN {
                BalanceSeverity::Skewed
            } else {
                BalanceSeverity::Balanced
            }
        } else {
            BalanceSeverity::SingleOrEmpty
        };

        Self {
            total_images,
            total_boxes,
            empty_images,
            empty_share,
            dominant,
            rarest_present,
            zero_classes,
            underrepresented_count,
            imbalance_ratio,
            severity,
        }
    }

    pub fn ratio_badge(&self) -> Option<(String, Tone)> {
        let r = self.imbalance_ratio?;
        if r >= SKEW_SEVERE {
            Some((format!("{r:.1}× severe skew"), Tone::Danger))
        } else if r > SKEW_WARN {
            Some((format!("{r:.1}× skew"), Tone::Warning))
        } else {
            Some((format!("{r:.1}× balanced"), Tone::Success))
        }
    }

    pub fn unlabeled_classes_badge(&self) -> Option<(String, Tone)> {
        if self.zero_classes.is_empty() || self.dominant.is_none() {
            return None;
        }
        let n = self.zero_classes.len();
        Some((format!("{n} unlabeled {}", if n == 1 { "class" } else { "classes" }), Tone::Danger))
    }

    fn multi_class_rarest(&self, ds: &Dataset) -> Option<&ClassCountSummary> {
        (ds.classes.len() >= 2).then_some(self.rarest_present.as_ref()).flatten()
    }
}

fn trunc_name(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() { format!("{head}…") } else { head }
}

impl FoloApp {
    fn clear_hidden_gallery_filters(&mut self, ds_id: &str, cx: &mut Context<Self>) {
        self.ds_split = None;
        if self.ds_img_dataset.as_deref() == Some(ds_id) && !self.ds_img_query.is_empty() {
            self.ds_img_query.clear();
            self.ds_img_search.update(cx, |i, cx| i.set_text("", cx));
        }
    }

    /// Jumps straight to the Images tab filtered to `class_idx` on dataset `ds_id`.
    pub fn jump_dataset_class(
        &mut self,
        ds_id: String,
        class_idx: u32,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.clear_hidden_gallery_filters(&ds_id, cx);
        self.clear_empty_for(&ds_id);
        self.ds_class = Some((ds_id, class_idx));
        self.focus_images_tab("ds-class", window, cx);
    }

    /// Jumps straight to the Images tab filtered to empty (unlabeled) images on dataset `ds_id`.
    pub fn jump_dataset_empty(&mut self, ds_id: String, window: &mut Window, cx: &mut Context<Self>) {
        self.clear_hidden_gallery_filters(&ds_id, cx);
        self.clear_class_for(&ds_id);
        self.ds_empty_of = Some(ds_id);
        self.focus_images_tab("ds-empty-chip", window, cx);
    }

    fn on_unfiltered_images(&self, ds_id: &str) -> bool {
        self.ds_tab == DsTab::Images && self.ds_split.is_none() && self.img_query(ds_id).trim().is_empty()
    }

    /// Compact inline quality & balance indicators placed on the right side of the Dataset Detail tab bar.
    pub(super) fn dataset_balance_quick_pills(
        &self,
        ds: &Dataset,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let s = ds.stats.as_ref()?;
        if self.content_width(window) < 880. {
            return None;
        }
        let summary = ClassBalanceSummary::compute(ds, s);
        let t = theme(cx);
        let (ratio, unlabeled) = (summary.ratio_badge(), summary.unlabeled_classes_badge());
        let on_images = self.on_unfiltered_images(&ds.id);
        let mut ui = self.kit(window, cx);
        let rarest_pill = summary.multi_class_rarest(ds).map(|r| {
            let (did, idx) = (ds.id.clone(), r.index);
            ui.chip(
                "ds-balance-rarest-pill",
                format!("Rarest: {}", trunc_name(&r.name, 16)),
                on_images && self.class_filter(&ds.id) == Some(idx),
                Some(idx),
                Some(r.count),
                move |this, w, cx| {
                    if this.on_unfiltered_images(&did) && this.class_filter(&did) == Some(idx) {
                        this.ds_class = None;
                        this.reset_grid_scroll();
                        cx.notify();
                    } else {
                        this.jump_dataset_class(did.clone(), idx, w, cx);
                    }
                },
            )
            .tooltip(tip0(format!(
                "Rarest class: {} ({}, {} of boxes) · click to filter all splits",
                r.name,
                counted(r.count, "box", "boxes"),
                fmt_share(r.share),
            )))
        });
        let empty_pill = (summary.empty_images > 0).then(|| {
            let did = ds.id.clone();
            ui.chip(
                "ds-balance-empty-pill",
                "Empty",
                on_images && self.empty_only(&ds.id),
                None,
                Some(summary.empty_images),
                move |this, w, cx| {
                    if this.on_unfiltered_images(&did) && this.empty_only(&did) {
                        this.ds_empty_of = None;
                        this.reset_grid_scroll();
                        cx.notify();
                    } else {
                        this.jump_dataset_empty(did.clone(), w, cx);
                    }
                },
            )
            .tooltip(tip0(format!(
                "{} ({}) without boxes · click to inspect across all splits",
                counted(summary.empty_images, "empty image", "empty images"),
                fmt_share(summary.empty_share),
            )))
        });
        if ratio.is_none() && unlabeled.is_none() && rarest_pill.is_none() && empty_pill.is_none() {
            return None;
        }
        Some(
            hwrap(8.)
                .min_w_0()
                .justify_end()
                .when_some(ratio, |d, (label, tone)| d.child(badge(&t, label, tone)))
                .when_some(unlabeled, |d, (label, tone)| d.child(badge(&t, label, tone)))
                .children(rarest_pill)
                .children(empty_pill)
                .into_any_element(),
        )
    }

    /// Full Class-Balance & Annotation Quality Strip at the top of the Class balance panel.
    pub(super) fn dataset_balance_strip(
        &self,
        t: &Theme,
        ds: &Dataset,
        s: &DatasetStats,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let summary = ClassBalanceSummary::compute(ds, s);
        let ratio_el = match summary.ratio_badge() {
            Some((label, tone)) => {
                let detail = match (&summary.dominant, &summary.rarest_present) {
                    (Some(hi), Some(lo)) if hi.index != lo.index => format!(
                        "{} ({}) vs {} ({})",
                        trunc_name(&hi.name, 18),
                        int(hi.count),
                        trunc_name(&lo.name, 18),
                        int(lo.count)
                    ),
                    _ => "max : min class boxes".into(),
                };
                hwrap(8.)
                    .min_w_0()
                    .child(badge(t, label, tone))
                    .child(sm_tnum(t.text_tertiary, detail).min_w_0())
            }
            None => div().child(sm(t.text_tertiary, "Single-class or unannotated dataset")),
        };

        let mut ui = self.kit(window, cx);
        let rarest_el = summary.multi_class_rarest(ds).map(|r| {
            let (did, idx) = (ds.id.clone(), r.index);
            let btn = ui.sec(
                "ds-balance-rarest",
                "Inspect rarest",
                Some("icons/list-filter.svg"),
                move |this, w, cx| this.jump_dataset_class(did.clone(), idx, w, cx),
            );
            hwrap(8.)
                .min_w_0()
                .child(sm(t.text_tertiary, "Rarest"))
                .child(class_swatch(t, r.index, 8.))
                .child(sm(t.text_primary, trunc_name(&r.name, 22)).med().max_w(px(180.)).ellipsis())
                .child(sm_tnum(
                    t.text_tertiary,
                    format!("{} ({})", counted(r.count, "box", "boxes"), fmt_share(r.share)),
                ))
                .child(btn)
        });

        let (empty_label, empty_tone) = if summary.total_images == 0 {
            ("no images".into(), Tone::Neutral)
        } else if summary.empty_images > 0 {
            (
                format!(
                    "{} ({})",
                    counted(summary.empty_images, "empty image", "empty images"),
                    fmt_share(summary.empty_share)
                ),
                if summary.empty_share > 0.10 { Tone::Warning } else { Tone::Neutral },
            )
        } else {
            ("0 empty images".into(), Tone::Success)
        };
        let empty_btn = (summary.empty_images > 0).then(|| {
            let did = ds.id.clone();
            ui.sec("ds-balance-empty", "Inspect empty", Some("icons/image.svg"), move |this, w, cx| {
                this.jump_dataset_empty(did.clone(), w, cx)
            })
        });
        let zero_note = (!summary.zero_classes.is_empty()).then(|| {
            let names: Vec<String> =
                summary.zero_classes.iter().take(2).map(|(_, n)| trunc_name(n, 16)).collect();
            let extra = summary.zero_classes.len().saturating_sub(2);
            let suffix = if extra > 0 { format!(" +{extra} more") } else { String::new() };
            let full_tip =
                summary.zero_classes.iter().map(|(_, n)| n.as_str()).collect::<Vec<_>>().join(", ");
            div()
                .id("ds-balance-zero-note")
                .tooltip(tip0(format!("Classes with 0 boxes: {full_tip}")))
                .child(badge(t, format!("0 boxes: {}{suffix}", names.join(", ")), Tone::Danger))
        });
        let few_note = (summary.underrepresented_count > 0).then(|| {
            let cls = counted(summary.underrepresented_count as u64, "class", "classes");
            badge(t, format!("{cls} under {UNDERREPRESENTED_BOXES} boxes"), Tone::Warning)
        });

        hwrap(12.)
            .pad_xy(16., 10.)
            .bg(t.bg_inset)
            .rule_b(t)
            .justify_between()
            .child(hwrap(10.).min_w_0().child(ratio_el).children(zero_note).children(few_note))
            .child(
                hwrap(12.)
                    .min_w_0()
                    .children(rarest_el)
                    .child(hwrap(8.).child(badge(t, empty_label, empty_tone)).children(empty_btn)),
            )
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Backend, mock::MockBackend};

    fn mock_ds(
        classes: &[&str],
        splits: (u64, u64, u64),
        counts: &[u64],
        empty: u64,
    ) -> (Dataset, DatasetStats) {
        let mut ds = MockBackend::new(4200, true).dataset("ds_3b91").unwrap();
        let mut s = ds.stats.clone().unwrap();
        ds.classes = classes.iter().map(|c| (*c).into()).collect();
        (ds.splits.train, ds.splits.val, ds.splits.test) = splits;
        (s.class_counts, s.empty_images) = (counts.to_vec(), empty);
        (ds, s)
    }

    #[test]
    fn computes_imbalance_ratio_rarest_zero_classes_and_empty_share() {
        let (ds, mut s) = mock_ds(&["circle", "square", "triangle"], (80, 20, 0), &[400, 300, 200], 5);
        let b = ClassBalanceSummary::compute(&ds, &s);
        assert_eq!(
            (b.imbalance_ratio, b.severity, b.empty_images, b.underrepresented_count),
            (Some(2.0), BalanceSeverity::Balanced, 5, 0)
        );
        assert_eq!(b.dominant.as_ref().unwrap().name, "circle");
        assert_eq!(
            (b.rarest_present.as_ref().unwrap().name.as_str(), b.rarest_present.as_ref().unwrap().index),
            ("triangle", 2)
        );
        assert!((b.empty_share - 0.05).abs() < 1e-6);
        assert_eq!(
            (b.ratio_badge(), b.unlabeled_classes_badge()),
            (Some(("2.0× balanced".into(), Tone::Success)), None)
        );

        s.class_counts = vec![500, 250, 50];
        let sk = ClassBalanceSummary::compute(&ds, &s);
        assert_eq!(
            (sk.imbalance_ratio, sk.severity, sk.underrepresented_count, sk.ratio_badge()),
            (Some(10.0), BalanceSeverity::Skewed, 1, Some(("10.0× skew".into(), Tone::Warning)))
        );

        s.class_counts = vec![1000, 200, 40];
        let sev = ClassBalanceSummary::compute(&ds, &s);
        assert_eq!(
            (sev.imbalance_ratio, sev.severity, sev.ratio_badge()),
            (Some(25.0), BalanceSeverity::Severe, Some(("25.0× severe skew".into(), Tone::Danger)))
        );

        s.class_counts = vec![300, 300, 0];
        let zero = ClassBalanceSummary::compute(&ds, &s);
        assert_eq!(
            (zero.zero_classes.clone(), zero.severity, zero.rarest_present.as_ref().unwrap().index),
            (vec![(2, "triangle".into())], BalanceSeverity::Severe, 0)
        );
        assert_eq!(
            (zero.ratio_badge(), zero.unlabeled_classes_badge()),
            (Some(("1.0× balanced".into(), Tone::Success)), Some(("1 unlabeled class".into(), Tone::Danger)))
        );
    }

    #[test]
    fn single_class_and_empty_dataset_handle_without_panicking() {
        let (ds, s) = mock_ds(&["only"], (0, 0, 0), &[0], 0);
        let b = ClassBalanceSummary::compute(&ds, &s);
        assert_eq!(
            (b.imbalance_ratio, b.severity, b.rarest_present.is_none(), b.empty_share),
            (None, BalanceSeverity::SingleOrEmpty, true, 0.0)
        );
        assert_eq!((b.ratio_badge(), b.unlabeled_classes_badge()), (None, None));
    }

    #[test]
    fn trunc_name_bounds_long_class_names_cleanly() {
        assert_eq!(trunc_name("short", 16), "short");
        assert_eq!(trunc_name("a-very-long-class-name-for-testing", 10), "a-very-lon…");
    }
}
