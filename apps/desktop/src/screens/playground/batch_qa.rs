//! Playground Batch QA filter (`All` / `With detections` / `Empty` / `By class`) with live match
//! counts, filtered previous/next stepping, and compact chip strip UI.

use std::collections::{BTreeMap, BTreeSet};

use folo_ui::{AnyElement, Context, IntoElement, ParentElement, Styled, Window, div, px};

use super::batch::{BatchItemStatus, PlayBatchState};
use super::thresholds::{effective_conf, filter_detections_with_per_class};
use super::{muted_wrap, section_bar, wrap_row};
use crate::app::{FoloApp, act};
use crate::theme::Theme;

/// Maximum per-class QA filter chips displayed in the filmstrip before truncating (any actively
/// selected class chip is always kept visible).
const MAX_QA_CLASS_CHIPS: usize = 8;

/// Active QA filter on the Playground batch filmstrip and Batch Summary CSV export.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BatchQaFilter {
    #[default]
    All,
    /// Completed fresh images with at least one detection above the active confidence/class filter.
    WithDetections,
    /// Completed fresh images with zero detections above the active confidence/class filter.
    Empty,
    /// Completed fresh images containing at least one detection of `class_id` above `conf`.
    ByClass(u32),
}

/// Live match counts for the Playground batch QA filter strip.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BatchQaCounts {
    pub all: usize,
    pub with_detections: usize,
    pub empty: usize,
    /// `(class_id, class_name, matching_image_count)` sorted by `matching_image_count DESC, class_id ASC`.
    pub by_class: Vec<(u32, String, usize)>,
}

impl PlayBatchState {
    /// Unified effective class filter for batch matching, filmstrip counts, and Summary CSV.
    pub fn effective_class(&self, play_class: Option<u32>) -> Option<u32> {
        match self.qa_filter {
            BatchQaFilter::ByClass(cid) => Some(cid),
            _ => play_class,
        }
    }

    /// True when batch item `idx` matches `filter` under the current Playground settings.
    #[allow(clippy::too_many_arguments)]
    pub fn item_matches_qa(
        &self,
        idx: usize,
        filter: BatchQaFilter,
        model_id: Option<&str>,
        iou: f32,
        target: Option<crate::local::Target>,
        conf: f32,
        per_class: &BTreeMap<u32, f32>,
        play_class: Option<u32>,
        e2e: bool,
    ) -> bool {
        if filter == BatchQaFilter::All {
            return idx < self.items.len();
        }
        let Some(res) =
            model_id.and_then(|mid| self.fresh_result(idx, mid, iou, target, conf, per_class, e2e))
        else {
            return false;
        };
        match filter {
            BatchQaFilter::All => true,
            BatchQaFilter::WithDetections => {
                !filter_detections_with_per_class(&res.pred.boxes, conf, per_class, play_class).is_empty()
            }
            BatchQaFilter::Empty => {
                filter_detections_with_per_class(&res.pred.boxes, conf, per_class, play_class).is_empty()
            }
            BatchQaFilter::ByClass(cid) => {
                !filter_detections_with_per_class(&res.pred.boxes, conf, per_class, Some(cid)).is_empty()
            }
        }
    }

    /// Indices into `self.items` matching `self.qa_filter` under the current Playground settings.
    #[allow(clippy::too_many_arguments)]
    pub fn filtered_indices(
        &self,
        model_id: Option<&str>,
        iou: f32,
        target: Option<crate::local::Target>,
        conf: f32,
        per_class: &BTreeMap<u32, f32>,
        play_class: Option<u32>,
        e2e: bool,
    ) -> Vec<usize> {
        (0..self.items.len())
            .filter(|&i| {
                self.item_matches_qa(
                    i,
                    self.qa_filter,
                    model_id,
                    iou,
                    target,
                    conf,
                    per_class,
                    play_class,
                    e2e,
                )
            })
            .collect()
    }

    /// Computes live match counts for `All`, `With detections`, `Empty`, and each detected class
    /// across fresh completed batch items.
    #[allow(clippy::too_many_arguments)]
    pub fn qa_counts(
        &self,
        model_id: Option<&str>,
        iou: f32,
        target: Option<crate::local::Target>,
        conf: f32,
        per_class: &BTreeMap<u32, f32>,
        play_class: Option<u32>,
        e2e: bool,
        model_classes: &[String],
    ) -> BatchQaCounts {
        let mut counts = BatchQaCounts { all: self.items.len(), ..Default::default() };
        let mut class_imgs: BTreeMap<u32, (String, usize)> = BTreeMap::new();
        let fallback =
            |cid: u32| model_classes.get(cid as usize).cloned().unwrap_or_else(|| format!("class {cid}"));
        for item in &self.items {
            let BatchItemStatus::Done(res) = &item.status else { continue };
            if !model_id.is_some_and(|m| res.matches_current(m, iou, target, conf, per_class, e2e)) {
                continue;
            }
            if filter_detections_with_per_class(&res.pred.boxes, conf, per_class, play_class).is_empty() {
                counts.empty += 1;
            } else {
                counts.with_detections += 1;
            }
            let mut seen = BTreeSet::new();
            for b in res.pred.boxes.iter().filter(|b| b.score >= effective_conf(conf, per_class, b.class)) {
                if seen.insert(b.class) {
                    let name = if b.name.trim().is_empty() { fallback(b.class) } else { b.name.clone() };
                    class_imgs.entry(b.class).and_modify(|(_, c)| *c += 1).or_insert((name, 1));
                }
            }
        }
        if let BatchQaFilter::ByClass(cid) = self.qa_filter {
            class_imgs.entry(cid).or_insert_with(|| (fallback(cid), 0));
        }
        counts.by_class = class_imgs.into_iter().map(|(cid, (name, n))| (cid, name, n)).collect();
        counts.by_class.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        counts
    }

    /// Computes the next item index in `filtered` when stepping by `delta` (`-1` or `+1`).
    pub fn next_filtered_index(&self, filtered: &[usize], delta: i32) -> Option<usize> {
        if filtered.is_empty() {
            return None;
        }
        if let Some(pos) = filtered.iter().position(|&i| i == self.active) {
            return (filtered.len() > 1)
                .then(|| filtered[((pos as i32 + delta).rem_euclid(filtered.len() as i32)) as usize]);
        }
        if delta >= 0 {
            filtered.iter().copied().find(|&i| i > self.active).or_else(|| filtered.first().copied())
        } else {
            filtered.iter().copied().rev().find(|&i| i < self.active).or_else(|| filtered.last().copied())
        }
    }
}

impl FoloApp {
    /// Updates the Single-mode class filter (or clears both `play_class` and any active
    /// `BatchQaFilter::ByClass`), clears stale hover state, and reconciles the staged batch item.
    pub(crate) fn set_play_single_class(&mut self, class: Option<u32>, cx: &mut Context<Self>) {
        self.play_class = class;
        if matches!(self.play_batch.qa_filter, BatchQaFilter::ByClass(_)) {
            self.play_batch.qa_filter = BatchQaFilter::All;
        }
        self.clear_play_hover();
        self.play_compare.clear_hover();
        self.reconcile_play_batch_active(cx);
        cx.notify();
    }

    /// Returns the currently filtered Playground batch indices under `play_batch.qa_filter`.
    pub(crate) fn play_batch_filtered_indices(&self) -> Vec<usize> {
        self.play_batch.filtered_indices(
            self.play_model.as_deref(),
            self.play_iou,
            self.play_target,
            self.play_conf,
            &self.play_thresholds.per_class,
            self.play_class,
            self.play_e2e(),
        )
    }

    /// Compact QA filter chip row rendered inside the Playground batch filmstrip.
    pub(super) fn play_batch_qa_filter_row(
        &self,
        _t: &Theme,
        counts: &BatchQaCounts,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let cur = self.play_batch.qa_filter;
        let mut shown: Vec<(u32, String, usize)> =
            counts.by_class.iter().take(MAX_QA_CLASS_CHIPS).cloned().collect();
        if let BatchQaFilter::ByClass(active_cid) = cur
            && !shown.iter().any(|(cid, _, _)| *cid == active_cid)
            && let Some(found) = counts.by_class.iter().find(|(cid, _, _)| *cid == active_cid)
        {
            shown.push(found.clone());
        }
        let unmounting = self.focus.borrow().iter().any(|(k, fh)| {
            k.as_ref()
                .strip_prefix("play-batch-qa-cls-")
                .and_then(|s| s.parse::<u32>().ok())
                .is_some_and(|cid| fh.is_focused(window) && !shown.iter().any(|(sc, _, _)| *sc == cid))
        });
        if unmounting {
            window.focus(&self.fh("play-batch-qa-all", cx));
        }

        let mut chips: Vec<AnyElement> = Vec::with_capacity(3 + shown.len());
        for (key, label, target, count) in [
            ("play-batch-qa-all", "All", BatchQaFilter::All, counts.all),
            ("play-batch-qa-det", "With detections", BatchQaFilter::WithDetections, counts.with_detections),
            ("play-batch-qa-empty", "Empty", BatchQaFilter::Empty, counts.empty),
        ] {
            chips.push(
                self.chip(
                    key,
                    label,
                    cur == target,
                    None,
                    Some(count as u64),
                    window,
                    cx,
                    act(move |this, _, cx| {
                        let next = if target != BatchQaFilter::All && this.play_batch.qa_filter == target {
                            BatchQaFilter::All
                        } else {
                            target
                        };
                        this.set_play_batch_qa_filter(next, cx);
                    }),
                )
                .into_any_element(),
            );
        }
        for (idx, (cid, cname, n)) in shown.into_iter().enumerate() {
            let unmount = n == 0 || idx >= MAX_QA_CLASS_CHIPS;
            chips.push(
                self.chip(
                    &format!("play-batch-qa-cls-{cid}"),
                    cname,
                    cur == BatchQaFilter::ByClass(cid),
                    Some(cid),
                    Some(n as u64),
                    window,
                    cx,
                    act(move |this, w, cx| {
                        let clearing = this.play_batch.qa_filter == BatchQaFilter::ByClass(cid);
                        this.set_play_batch_qa_filter(
                            if clearing { BatchQaFilter::All } else { BatchQaFilter::ByClass(cid) },
                            cx,
                        );
                        if clearing && unmount {
                            this.focus_key("play-batch-qa-all", w, cx);
                        }
                    }),
                )
                .into_any_element(),
            );
        }
        wrap_row(4.).children(chips).into_any_element()
    }

    /// Side-rail body shown when an active batch QA filter excludes the staged frame, keeping batch
    /// exports reachable and transferring focus away from unmounting detection-rail controls.
    pub(super) fn play_batch_qa_excluded_rail(
        &self,
        t: &Theme,
        title: &'static str,
        zero_match: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        const RAIL_KEYS: &[&str] = &[
            "play-boxes",
            "play-labels",
            "play-class-all",
            "play-class-clear",
            "play-cmp-class-clear",
            "play-export-png",
            "play-export-png-disabled",
            "play-export-json",
            "play-export-json-disabled",
            "play-copy-json",
            "play-copy-json-disabled",
        ];
        if self.focus.borrow().iter().any(|(k, fh)| {
            let s = k.as_ref();
            fh.is_focused(window)
                && (RAIL_KEYS.contains(&s) || s.starts_with("play-class-") || s.starts_with("det-"))
        }) {
            window.focus(&self.fh("play-batch-qa-all", cx));
        }
        let (badge_text, body_text) = if zero_match {
            (
                "0 matching",
                "No batch images match the active QA filter. Lower confidence or choose Show all in the filmstrip.",
            )
        } else if self.is_play_image_loading() {
            ("Loading…", "Loading the next batch image that matches the active QA filter…")
        } else {
            (
                "Unavailable",
                "The matching batch image could not be loaded. Use Retry or Next image on the stage.",
            )
        };
        div()
            .flex()
            .flex_col()
            .flex_none()
            .child(
                crate::ui::panel_header(t, title)
                    .h(px(32.))
                    .child(crate::ui::text(crate::theme::ty::SM, t.text_tertiary).child(badge_text)),
            )
            .child(section_bar(t, 8.).child(self.play_batch_export_row(window, cx)))
            .child(div().p(px(12.)).child(muted_wrap(t, body_text)))
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::{batch_done, sbox, sbox_rect};
    use super::*;
    use crate::screens::playground::{PlayBatchItem, PlayBatchSource};

    #[test]
    fn qa_filter_counts_indices_and_stepping_behave_accurately() {
        let mut st = PlayBatchState {
            items: vec![
                batch_done("a.jpg", vec![sbox(0, "circle", 0.9)]),
                batch_done("b.jpg", vec![]),
                batch_done(
                    "c.jpg",
                    vec![sbox(0, "circle", 0.85), sbox_rect(1, "square", 0.75, [60., 10., 100., 50.])],
                ),
                PlayBatchItem {
                    name: "d.jpg".into(),
                    source: PlayBatchSource::Dataset { dataset_id: "ds".into(), image_id: "d".into() },
                    status: BatchItemStatus::Pending,
                },
            ],
            ..Default::default()
        };
        let (classes, empty) = (vec!["circle".into(), "square".into()], BTreeMap::new());
        let counts = st.qa_counts(Some("m_1"), 0.7, None, 0.25, &empty, None, false, &classes);
        assert_eq!((counts.all, counts.with_detections, counts.empty), (4, 2, 1));
        assert_eq!(counts.by_class, vec![(0, "circle".into(), 2), (1, "square".into(), 1)]);

        st.qa_filter = BatchQaFilter::WithDetections;
        let dets = st.filtered_indices(Some("m_1"), 0.7, None, 0.25, &empty, None, false);
        assert_eq!(dets, vec![0, 2]);
        assert_eq!((st.next_filtered_index(&dets, 1), st.next_filtered_index(&dets, -1)), (Some(2), Some(2)));
        st.active = 1;
        assert_eq!((st.next_filtered_index(&dets, 1), st.next_filtered_index(&dets, -1)), (Some(2), Some(0)));

        st.qa_filter = BatchQaFilter::Empty;
        assert_eq!(st.filtered_indices(Some("m_1"), 0.7, None, 0.25, &empty, None, false), vec![1]);
        st.qa_filter = BatchQaFilter::ByClass(1);
        assert_eq!(st.filtered_indices(Some("m_1"), 0.7, None, 0.25, &empty, None, false), vec![2]);
    }
}
