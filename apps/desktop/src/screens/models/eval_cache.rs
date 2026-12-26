//! Per-`ModelEval` derived cache for the Model Detail screen.
//!
//! Avoids rebuilding PR curves (`Arc<Vec<(f32, f32)>>`), mean curves, sorted per-class row order,
//! confusion-matrix row sums, rankings, and shared class labels on every frame. Keeping stable
//! `Arc` pointers for PR curves also lets `charts::series::memo` hit across redraws.

use std::sync::Arc;

use folo_ui::SharedString;

use super::class_table::sort_per_class;
use super::confusion_ink::{
    Entry, Kind, MIN_ROW, RANK_MAX, empty_rank_summary, missed_overall, rank_confusions,
};
use super::pr::{mean_curve, trim_tail};
use crate::api::{ClassMetrics, ModelEval};
use crate::charts::Points;
use crate::screens::kit::class_name;

/// Immutable derived evaluation data cached per [`ModelEval`] allocation.
pub(super) struct PreparedEval {
    source: Arc<ModelEval>,
    pub pr_curves: Vec<(u32, Points)>,
    pub pr_mean: Points,
    pub cm_valid: bool,
    pub cm_row_sums: Vec<u64>,
    pub cm_top_confused: Vec<Entry>,
    pub cm_top_missed: Vec<Entry>,
    pub cm_has_ranked: bool,
    pub cm_empty_summary: &'static str,
    pub cm_missed_overall: Option<f32>,
}

impl PreparedEval {
    fn build(source: Arc<ModelEval>) -> Self {
        let pr_curves: Vec<(u32, Points)> = source
            .pr
            .iter()
            .map(|c| {
                (
                    c.class,
                    Arc::new(trim_tail(c.recall.iter().copied().zip(c.precision.iter().copied()).collect())),
                )
            })
            .collect();
        let pr_mean = Arc::new(mean_curve(&source.pr));

        let n = source.confusion.len();
        let cm_valid = n >= 2 && source.confusion.iter().all(|r| r.len() == n);
        let (cm_row_sums, cm_top_confused, cm_top_missed, cm_has_ranked, cm_empty_summary, cm_missed_overall) =
            if cm_valid {
                let row_sums: Vec<u64> =
                    source.confusion.iter().map(|r| r.iter().copied().map(u64::from).sum()).collect();
                let all = rank_confusions(&source.confusion, usize::MAX, MIN_ROW);
                let has_ranked = !all.is_empty();
                let top_confused: Vec<Entry> =
                    all.iter().filter(|e| e.kind == Kind::Confused).take(RANK_MAX).copied().collect();
                let top_missed: Vec<Entry> =
                    all.iter().filter(|e| e.kind == Kind::Missed).take(RANK_MAX).copied().collect();
                let empty_summary = if has_ranked { "" } else { empty_rank_summary(&source.confusion) };
                let missed = missed_overall(&source.confusion);
                (row_sums, top_confused, top_missed, has_ranked, empty_summary, missed)
            } else {
                (Vec::new(), Vec::new(), Vec::new(), false, "", None)
            };

        Self {
            source,
            pr_curves,
            pr_mean,
            cm_valid,
            cm_row_sums,
            cm_top_confused,
            cm_top_missed,
            cm_has_ranked,
            cm_empty_summary,
            cm_missed_overall,
        }
    }

    pub(super) fn matches(&self, ev: &Arc<ModelEval>) -> bool {
        Arc::ptr_eq(&self.source, ev)
    }
}

type SortedKey = (Arc<ModelEval>, Option<(&'static str, bool)>, Vec<String>);

/// Cached derived data for the currently viewed Model Detail screen.
#[derive(Default)]
pub(crate) struct ModelEvalCache {
    prepared: Option<Arc<PreparedEval>>,
    sorted_key: Option<SortedKey>,
    sorted_indices: Vec<usize>,
    labels_key: Option<(Vec<String>, usize)>,
    cm_labels: Vec<SharedString>,
    #[cfg(test)]
    pub(crate) build_count: usize,
    #[cfg(test)]
    pub(crate) sort_count: usize,
}

impl ModelEvalCache {
    /// Returns the cached [`PreparedEval`] for `ev`, building it once per `Arc<ModelEval>`.
    pub(super) fn get_or_build(&mut self, ev: &Arc<ModelEval>) -> Arc<PreparedEval> {
        if let Some(cached) = &self.prepared
            && cached.matches(ev)
        {
            return cached.clone();
        }
        let built = Arc::new(PreparedEval::build(ev.clone()));
        self.prepared = Some(built.clone());
        #[cfg(test)]
        {
            self.build_count += 1;
        }
        built
    }

    /// Returns cached row indices into `ev.per_class` ordered by `sort`.
    pub(super) fn sorted_per_class(
        &mut self,
        ev: &Arc<ModelEval>,
        classes: &[String],
        sort: Option<(&'static str, bool)>,
    ) -> &[usize] {
        let hit = self
            .sorted_key
            .as_ref()
            .is_some_and(|(src, s, cls)| Arc::ptr_eq(src, ev) && *s == sort && cls.as_slice() == classes);
        if !hit {
            let mut refs: Vec<&ClassMetrics> = ev.per_class.iter().collect();
            sort_per_class(&mut refs, classes, sort);
            // Map sorted references back to their exact index in `ev.per_class` by pointer offset.
            let base = ev.per_class.as_ptr() as usize;
            let stride = std::mem::size_of::<ClassMetrics>().max(1);
            self.sorted_indices =
                refs.into_iter().map(|c| (c as *const ClassMetrics as usize - base) / stride).collect();
            self.sorted_key = Some((ev.clone(), sort, classes.to_vec()));
            #[cfg(test)]
            {
                self.sort_count += 1;
            }
        }
        &self.sorted_indices
    }

    /// Returns cached `SharedString` labels for `0..classes_len` plus trailing `"Missed"`.
    pub(super) fn confusion_labels(&mut self, classes: &[String], classes_len: usize) -> &[SharedString] {
        let hit =
            self.labels_key.as_ref().is_some_and(|(cls, n)| *n == classes_len && cls.as_slice() == classes);
        if !hit {
            let mut labels: Vec<SharedString> =
                (0..classes_len).map(|i| SharedString::from(class_name(classes, i))).collect();
            labels.push(SharedString::from("Missed"));
            self.cm_labels = labels;
            self.labels_key = Some((classes.to_vec(), classes_len));
        }
        &self.cm_labels
    }

    /// Drops cached entries when model evaluations are cleared or replaced.
    pub(crate) fn clear(&mut self) {
        self.prepared = None;
        self.sorted_key = None;
        self.sorted_indices.clear();
        self.labels_key = None;
        self.cm_labels.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Backend, mock::MockBackend};

    #[test]
    fn prepared_eval_caches_by_arc_and_invalidates_on_replacement_or_clear() {
        let api = MockBackend::new(4200, true);
        let model = api.models().unwrap().into_iter().find(|m| m.run_id.is_some()).unwrap();
        let ev1 = Arc::new(api.model_eval(&model.id).unwrap());
        let ev2 = Arc::new((*ev1).clone());

        let mut cache = ModelEvalCache::default();
        let p1 = cache.get_or_build(&ev1);
        let p1_again = cache.get_or_build(&ev1);
        assert_eq!(cache.build_count, 1);
        assert!(Arc::ptr_eq(&p1, &p1_again));
        assert!(Arc::ptr_eq(&p1.pr_mean, &p1_again.pr_mean));
        assert!(Arc::ptr_eq(&p1.pr_curves[0].1, &p1_again.pr_curves[0].1));
        assert_eq!(p1.cm_missed_overall, missed_overall(&ev1.confusion));
        assert_eq!(p1.cm_row_sums.len(), ev1.confusion.len());

        // Replacing with a new Arc<ModelEval> (e.g., refreshed checkpoint) rebuilds the cache.
        let p2 = cache.get_or_build(&ev2);
        assert_eq!(cache.build_count, 2);
        assert!(!Arc::ptr_eq(&p1, &p2));

        // Explicit clear forces rebuild even for the same Arc.
        cache.clear();
        let p2_rebuilt = cache.get_or_build(&ev2);
        assert_eq!(cache.build_count, 3);
        assert!(!Arc::ptr_eq(&p2, &p2_rebuilt));
    }

    #[test]
    fn sorted_per_class_and_confusion_labels_cache_and_invalidate() {
        let api = MockBackend::new(4200, true);
        let model = api.models().unwrap().into_iter().find(|m| m.run_id.is_some()).unwrap();
        let ev1 = Arc::new(api.model_eval(&model.id).unwrap());
        let ev2 = Arc::new((*ev1).clone());
        let classes = model.classes.clone();
        let mut renamed = classes.clone();
        renamed[0] = "renamed_class".into();

        let mut cache = ModelEvalCache::default();
        let idx1 = cache.sorted_per_class(&ev1, &classes, Some(("map50", true))).to_vec();
        let idx1_hit = cache.sorted_per_class(&ev1, &classes, Some(("map50", true))).to_vec();
        assert_eq!((cache.sort_count, idx1.as_slice()), (1, idx1_hit.as_slice()));

        // Changing sort key, classes, or eval Arc each invalidate the cached order.
        let _ = cache.sorted_per_class(&ev1, &classes, Some(("map50", false)));
        assert_eq!(cache.sort_count, 2);
        let _ = cache.sorted_per_class(&ev1, &renamed, Some(("map50", false)));
        assert_eq!(cache.sort_count, 3);
        let _ = cache.sorted_per_class(&ev2, &renamed, Some(("map50", false)));
        assert_eq!(cache.sort_count, 4);

        let labels = cache.confusion_labels(&classes, classes.len()).to_vec();
        assert_eq!(labels.len(), classes.len() + 1);
        assert_eq!(labels.last().map(SharedString::as_ref), Some("Missed"));
        let labels2 = cache.confusion_labels(&renamed, renamed.len()).to_vec();
        assert_eq!(labels2[0].as_ref(), "renamed_class");
    }
}
