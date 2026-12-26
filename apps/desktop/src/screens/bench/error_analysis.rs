//! Benchmark entry image error analysis: greedy IoU-0.50 TP/FP/FN classification matching
//! `folo-bench` semantics (coordinate validation, `f64` IoU, `>=` tie-breaking), per-image
//! localization IoU, filter chips, and error-focused sorting.

use std::cmp::Reverse;

use crate::api::{BBox, BenchDetection, BenchEntryImage, ScoredBox};

pub(crate) trait DetBox {
    fn class(&self) -> u32;
    fn score(&self) -> f32;
    fn rect(&self) -> (f32, f32, f32, f32);
}

impl DetBox for BenchDetection {
    fn class(&self) -> u32 {
        self.class
    }
    fn score(&self) -> f32 {
        self.score
    }
    fn rect(&self) -> (f32, f32, f32, f32) {
        (self.x1, self.y1, self.x2, self.y2)
    }
}

impl DetBox for ScoredBox {
    fn class(&self) -> u32 {
        self.class
    }
    fn score(&self) -> f32 {
        self.score
    }
    fn rect(&self) -> (f32, f32, f32, f32) {
        (self.x1, self.y1, self.x2, self.y2)
    }
}

/// IoU threshold used for matching predictions to ground truth (matches `folo-bench` outcome rules).
pub const MATCH_IOU_THRESHOLD: f64 = 0.50;

/// Filter chip for a benchmark entry's Images panel.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum EntryImageFilter {
    #[default]
    All,
    /// Images with at least one missed ground-truth box (FN > 0).
    MissedGt,
    /// Images with at least one false-positive detection (FP > 0).
    FalsePositives,
    /// Images with any error (FN > 0 or FP > 0).
    HasErrors,
}

impl EntryImageFilter {
    fn matches(self, st: &ImageErrorStats) -> bool {
        match self {
            Self::All => true,
            Self::MissedGt => st.fn_count > 0,
            Self::FalsePositives => st.fp > 0,
            Self::HasErrors => st.has_errors(),
        }
    }
}

/// Sort mode for a benchmark entry's Images panel.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum EntryImageOrder {
    /// Most total errors (`missed + wrong`) first (backed by server `worst` sort).
    #[default]
    MostErrors,
    /// Most missed ground-truth boxes (FN) first (within loaded images).
    MostFn,
    /// Most false-positive detections (FP) first (within loaded images).
    MostFp,
    /// Lowest mean matched IoU first (within loaded images).
    LowestIou,
    /// Original benchmark order (backed by server `order` sort).
    InOrder,
}

impl EntryImageOrder {
    /// Server-side sort parameter to request for this ordering.
    pub fn server_sort(self) -> crate::bench::ImageSort {
        match self {
            Self::InOrder => crate::bench::ImageSort::Order,
            _ => crate::bench::ImageSort::Worst,
        }
    }

    /// True when this order re-sorts only the loaded prefix client-side.
    pub fn is_client_subsort(self) -> bool {
        matches!(self, Self::MostFn | Self::MostFp | Self::LowestIou)
    }
}

/// Per-detection classification after greedy same-class IoU ≥ 0.50 matching.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DetMatch {
    Tp { gt_index: usize, iou: f32 },
    Fp { best_same_class_iou: f32 },
}

impl DetMatch {
    pub fn is_tp(self) -> bool {
        matches!(self, Self::Tp { .. })
    }
}

/// Per-image TP / FP / FN counts, mean matched IoU, and per-box match status.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageErrorStats {
    pub tp: u32,
    pub fp: u32,
    pub fn_count: u32,
    pub mean_iou: Option<f32>,
    /// Match status indexed by the image's `detections` slice order.
    pub det_matches: Vec<DetMatch>,
    /// Whether each ground-truth box (indexed by `image.boxes`) was matched by a detection.
    pub gt_matched: Vec<bool>,
}

impl ImageErrorStats {
    pub fn total_errors(&self) -> u32 {
        self.fp.saturating_add(self.fn_count)
    }
    pub fn has_errors(&self) -> bool {
        self.fp > 0 || self.fn_count > 0
    }
}

/// Counts of loaded images matching each filter chip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FilterCounts {
    pub all: usize,
    pub missed_gt: usize,
    pub false_positives: usize,
    pub has_errors: usize,
}

impl FilterCounts {
    fn record(&mut self, st: &ImageErrorStats) {
        self.all += 1;
        self.missed_gt += usize::from(st.fn_count > 0);
        self.false_positives += usize::from(st.fp > 0);
        self.has_errors += usize::from(st.has_errors());
    }
}

#[inline]
fn valid_box(x1: f32, y1: f32, x2: f32, y2: f32) -> bool {
    x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite() && x2 > x1 && y2 > y1
}

/// Axis-aligned Intersection-over-Union in `f64` matching `folo-bench::score::iou_with_areas`.
/// Returns `0.0` if any coordinate is non-finite or either box has non-positive area.
pub fn box_iou(a: (f32, f32, f32, f32), b: (f32, f32, f32, f32)) -> f64 {
    if !valid_box(a.0, a.1, a.2, a.3) || !valid_box(b.0, b.1, b.2, b.3) {
        return 0.0;
    }
    let w = (a.2 as f64).min(b.2 as f64) - (a.0 as f64).max(b.0 as f64);
    let h = (a.3 as f64).min(b.3 as f64) - (a.1 as f64).max(b.1 as f64);
    if w <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let inter = w * h;
    let union = (a.2 as f64 - a.0 as f64) * (a.3 as f64 - a.1 as f64)
        + (b.2 as f64 - b.0 as f64) * (b.3 as f64 - b.1 as f64)
        - inter;
    if union <= 0.0 || !union.is_finite() { 0.0 } else { (inter / union).clamp(0.0, 1.0) }
}

/// Classifies every detection (TP/FP) and ground-truth box (matched/FN) using greedy
/// highest-confidence same-class matching at IoU ≥ 0.50 (`f64` IoU, `>=` tie-break).
/// When `min_conf` is `Some`, detections below `min_conf` or with non-finite scores are excluded.
pub(crate) fn analyze_boxes<D: DetBox>(
    truth: &[BBox],
    detections: &[D],
    min_conf: Option<f32>,
) -> ImageErrorStats {
    let (n_gt, n_det) = (truth.len(), detections.len());
    let mut gt_matched = vec![false; n_gt];
    let mut det_matches = vec![DetMatch::Fp { best_same_class_iou: 0.0 }; n_det];
    let gt_valid: Vec<bool> = truth.iter().map(|g| valid_box(g.x1, g.y1, g.x2, g.y2)).collect();

    let norm = |s: f32| {
        if !s.is_finite() {
            -1.0f32
        } else if s == 0.0 {
            0.0f32
        } else {
            s
        }
    };
    let mut order: Vec<usize> = match min_conf {
        Some(mc) => detections
            .iter()
            .enumerate()
            .filter(|(_, p)| p.score().is_finite() && p.score() >= mc)
            .map(|(i, _)| i)
            .collect(),
        None => (0..n_det).collect(),
    };
    let considered = order.len() as u32;
    order.sort_by(|&a, &b| {
        norm(detections[b].score()).total_cmp(&norm(detections[a].score())).then_with(|| a.cmp(&b))
    });

    let (mut tp, mut iou_sum) = (0u32, 0.0f64);
    for det_idx in order {
        let d = &detections[det_idx];
        let dr = d.rect();
        if !d.score().is_finite() || !valid_box(dr.0, dr.1, dr.2, dr.3) {
            continue;
        }
        let (mut best_unmatched, mut best_thr, mut best_any) = (None, MATCH_IOU_THRESHOLD, 0.0f64);
        for (gt_idx, gt) in truth.iter().enumerate() {
            if !gt_valid[gt_idx] || gt.class != d.class() {
                continue;
            }
            let iou = box_iou(dr, (gt.x1, gt.y1, gt.x2, gt.y2));
            best_any = best_any.max(iou);
            if !gt_matched[gt_idx] && iou >= best_thr {
                (best_thr, best_unmatched) = (iou, Some((gt_idx, iou)));
            }
        }
        if let Some((gt_idx, iou)) = best_unmatched {
            gt_matched[gt_idx] = true;
            det_matches[det_idx] = DetMatch::Tp { gt_index: gt_idx, iou: iou as f32 };
            tp += 1;
            iou_sum += iou;
        } else {
            det_matches[det_idx] = DetMatch::Fp { best_same_class_iou: best_any as f32 };
        }
    }
    let valid_gt = gt_valid.iter().filter(|&&v| v).count() as u32;
    ImageErrorStats {
        tp,
        fp: considered.saturating_sub(tp),
        fn_count: valid_gt.saturating_sub(tp),
        mean_iou: (tp > 0).then_some((iou_sum / tp as f64) as f32),
        det_matches,
        gt_matched,
    }
}

/// Classifies every detection (TP/FP) and ground-truth box (matched/FN) in `im` using `folo-bench`'s
/// exact greedy highest-confidence same-class matching at IoU ≥ 0.50 (`f64` IoU, `>=` tie-break).
pub fn analyze_entry_image(im: &BenchEntryImage) -> ImageErrorStats {
    analyze_boxes(&im.image.boxes, &im.detections, None)
}

/// Returns whether an entry image matches `filter` (shared by rendering and `Esc` handling).
pub fn entry_image_matches_filter(im: &BenchEntryImage, filter: EntryImageFilter) -> bool {
    filter == EntryImageFilter::All || filter.matches(&analyze_entry_image(im))
}

/// Counts how many loaded images match each error-analysis filter chip.
#[cfg(test)]
pub fn count_filter_matches(images: &[BenchEntryImage]) -> FilterCounts {
    let mut counts = FilterCounts::default();
    for im in images {
        counts.record(&analyze_entry_image(im));
    }
    counts
}

/// Filters and sorts already-analyzed entry images according to `filter` and `order`.
pub fn filter_and_sort_analyzed(
    analyzed: Vec<(usize, &BenchEntryImage, ImageErrorStats)>,
    filter: EntryImageFilter,
    order: EntryImageOrder,
) -> Vec<(usize, &BenchEntryImage, ImageErrorStats)> {
    let mut out: Vec<_> = analyzed.into_iter().filter(|(_, _, st)| filter.matches(st)).collect();
    match order {
        EntryImageOrder::InOrder => {}
        EntryImageOrder::MostErrors => {
            out.sort_by_key(|a| (Reverse(a.2.total_errors()), Reverse(a.2.fn_count), a.0))
        }
        EntryImageOrder::MostFn => {
            out.sort_by_key(|a| (Reverse(a.2.fn_count), Reverse(a.2.total_errors()), a.0))
        }
        EntryImageOrder::MostFp => out.sort_by_key(|a| (Reverse(a.2.fp), Reverse(a.2.total_errors()), a.0)),
        EntryImageOrder::LowestIou => {
            let key = |st: &ImageErrorStats| st.mean_iou.unwrap_or(if st.has_errors() { 0.0 } else { 2.0 });
            out.sort_by(|a, b| {
                key(&a.2)
                    .total_cmp(&key(&b.2))
                    .then_with(|| b.2.total_errors().cmp(&a.2.total_errors()))
                    .then_with(|| a.0.cmp(&b.0))
            });
        }
    }
    out
}

/// Counts how many already-analyzed images match each error-analysis filter chip.
pub fn count_analyzed_filters(analyzed: &[(usize, &BenchEntryImage, ImageErrorStats)]) -> FilterCounts {
    let mut counts = FilterCounts::default();
    for (_, _, st) in analyzed {
        counts.record(st);
    }
    counts
}

/// Filters and sorts loaded entry images according to `filter` and `order`.
#[cfg(test)]
pub fn filter_and_sort_entry_images(
    images: &[BenchEntryImage],
    filter: EntryImageFilter,
    order: EntryImageOrder,
) -> Vec<(usize, &BenchEntryImage, ImageErrorStats)> {
    let analyzed = images.iter().enumerate().map(|(i, im)| (i, im, analyze_entry_image(im))).collect();
    filter_and_sort_analyzed(analyzed, filter, order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{BBox, BenchDetection, BenchImage};

    fn gt(class: u32, x1: f32, y1: f32, x2: f32, y2: f32) -> BBox {
        BBox { class, x1, y1, x2, y2 }
    }
    fn det(class: u32, score: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> BenchDetection {
        BenchDetection { class, score, x1, y1, x2, y2 }
    }
    fn entry_img(id: &str, boxes: Vec<BBox>, detections: Vec<BenchDetection>) -> BenchEntryImage {
        let mut im = BenchEntryImage {
            image: BenchImage { id: id.into(), file: format!("{id}.jpg"), width: 640, height: 480, boxes },
            detections,
            missed: 0,
            wrong: 0,
        };
        let st = analyze_entry_image(&im);
        (im.missed, im.wrong) = (st.fn_count, st.fp);
        im
    }

    #[test]
    fn matching_edges_filtering_and_ordering() {
        let st = analyze_entry_image(&entry_img(
            "img_1",
            vec![gt(0, 0., 0., 100., 100.), gt(1, 200., 200., 300., 300.)],
            vec![
                det(0, 0.95, 0., 0., 100., 100.),
                det(0, 0.80, 0., 0., 100., 100.),
                det(0, 0.70, 200., 200., 300., 300.),
            ],
        ));
        assert_eq!((st.tp, st.fp, st.fn_count, st.gt_matched), (1, 2, 1, vec![true, false]));
        assert!(matches!(st.det_matches[0], DetMatch::Tp { gt_index: 0, iou } if (iou - 1.0).abs() < 1e-5));
        assert!(
            matches!(st.det_matches[1], DetMatch::Fp { best_same_class_iou } if best_same_class_iou > 0.99)
        );
        assert!(
            matches!(st.det_matches[2], DetMatch::Fp { best_same_class_iou } if best_same_class_iou == 0.0)
        );
        assert_eq!(
            (
                box_iou((f32::NAN, 0., 100., 100.), (0., 0., 200., 100.)),
                box_iou((0., 0., 0., 100.), (0., 0., 100., 100.))
            ),
            (0.0, 0.0)
        );
        for d in [det(0, 0.9, f32::NAN, 0., 100., 100.), det(0, f32::NAN, 0., 0., 100., 100.)] {
            let s = analyze_entry_image(&entry_img("nan", vec![gt(0, 0., 0., 100., 100.)], vec![d]));
            assert_eq!((s.tp, s.fp, s.fn_count), (0, 1, 1));
        }
        let tie = analyze_entry_image(&entry_img(
            "tie",
            vec![gt(0, 0., 0., 100., 100.), gt(0, 50., 0., 150., 100.)],
            vec![det(0, 0.9, 0., 0., 150., 100.), det(0, 0.8, 0., 0., 100., 100.)],
        ));
        assert_eq!((tie.tp, tie.fp, tie.fn_count), (2, 0, 0));

        let all = vec![
            entry_img("clean", vec![gt(0, 0., 0., 100., 100.)], vec![det(0, 0.9, 0., 0., 100., 100.)]),
            entry_img("low_iou", vec![gt(0, 0., 0., 100., 100.)], vec![det(0, 0.9, 25., 0., 125., 100.)]),
            entry_img("only_fn", vec![gt(0, 0., 0., 50., 50.), gt(0, 100., 100., 150., 150.)], vec![]),
            entry_img(
                "only_fp",
                vec![],
                vec![
                    det(0, 0.9, 0., 0., 50., 50.),
                    det(0, 0.8, 60., 60., 110., 110.),
                    det(0, 0.7, 120., 120., 170., 170.),
                ],
            ),
        ];
        assert_eq!(
            count_filter_matches(&all),
            FilterCounts { all: 4, missed_gt: 1, false_positives: 1, has_errors: 2 }
        );
        let ids = |f, o| {
            filter_and_sort_entry_images(&all, f, o)
                .into_iter()
                .map(|x| x.1.image.id.as_str())
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(EntryImageFilter::MissedGt, EntryImageOrder::MostErrors), ["only_fn"]);
        assert_eq!(ids(EntryImageFilter::FalsePositives, EntryImageOrder::MostFp), ["only_fp"]);
        assert_eq!(
            ids(EntryImageFilter::All, EntryImageOrder::MostErrors),
            ["only_fp", "only_fn", "clean", "low_iou"]
        );
        assert_eq!(ids(EntryImageFilter::All, EntryImageOrder::MostFn)[0], "only_fn");
        assert_eq!(
            ids(EntryImageFilter::All, EntryImageOrder::LowestIou),
            ["only_fp", "only_fn", "low_iou", "clean"]
        );
    }
}
