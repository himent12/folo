//! Run Detail Per-Image Validation Error Explorer: greedy IoU-0.50 TP/FP/FN matching on loaded
//! `Sample` ground-truth vs predicted boxes at the current confidence threshold, plus filter pills
//! (`All`, `FP`, `FN`, `TP`) and worst-error sorting.

use crate::api::Sample;
use crate::screens::bench::{MATCH_IOU_THRESHOLD, box_iou};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum SampleErrorFilter {
    #[default]
    All,
    Fp,
    Fn,
    Tp,
}

impl SampleErrorFilter {
    pub fn matches(self, st: &SampleErrorStats) -> bool {
        match self {
            Self::All => true,
            Self::Fp => st.fp > 0,
            Self::Fn => st.fn_count > 0,
            Self::Tp => st.tp > 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum SampleSort {
    #[default]
    Default,
    WorstErrors,
    MostFp,
    MostFn,
}

impl SampleSort {
    pub const ALL: [Self; 4] = [Self::Default, Self::WorstErrors, Self::MostFp, Self::MostFn];

    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "Order",
            Self::WorstErrors => "Worst",
            Self::MostFp => "Most FP",
            Self::MostFn => "Most FN",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleErrorStats {
    pub tp: u32,
    pub fp: u32,
    pub fn_count: u32,
    pub mean_iou: Option<f32>,
}

impl SampleErrorStats {
    pub fn total_errors(&self) -> u32 {
        self.fp.saturating_add(self.fn_count)
    }

    pub fn has_errors(&self) -> bool {
        self.fp > 0 || self.fn_count > 0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SampleFilterCounts {
    pub all: usize,
    pub fp: usize,
    pub fn_count: usize,
    pub tp: usize,
}

#[inline]
fn valid_box(x1: f32, y1: f32, x2: f32, y2: f32) -> bool {
    x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite() && x2 > x1 && y2 > y1
}

/// Classifies a validation sample's predictions (`score >= min_conf`) against its ground truth
/// using greedy highest-confidence same-class matching at IoU ≥ 0.50.
pub fn analyze_sample(sample: &Sample, min_conf: f32) -> SampleErrorStats {
    let gt_valid: Vec<bool> = sample.truth.iter().map(|g| valid_box(g.x1, g.y1, g.x2, g.y2)).collect();
    let mut gt_matched = vec![false; sample.truth.len()];
    let mut kept: Vec<usize> = sample
        .pred
        .iter()
        .enumerate()
        .filter(|(_, p)| p.score.is_finite() && p.score >= min_conf)
        .map(|(i, _)| i)
        .collect();
    let norm = |s: f32| if s == 0.0 { 0.0f32 } else { s };
    kept.sort_by(|&a, &b| {
        norm(sample.pred[b].score).total_cmp(&norm(sample.pred[a].score)).then_with(|| a.cmp(&b))
    });

    let (mut tp, mut iou_sum) = (0u32, 0.0f64);
    for &pred_idx in &kept {
        let p = &sample.pred[pred_idx];
        let pr = (p.x1, p.y1, p.x2, p.y2);
        if !valid_box(pr.0, pr.1, pr.2, pr.3) {
            continue;
        }
        let mut best: Option<(usize, f64)> = None;
        let mut thresh = MATCH_IOU_THRESHOLD;
        for (gt_idx, gt) in sample.truth.iter().enumerate() {
            if !gt_valid[gt_idx] || gt.class != p.class || gt_matched[gt_idx] {
                continue;
            }
            let iou = box_iou(pr, (gt.x1, gt.y1, gt.x2, gt.y2));
            if iou >= thresh {
                thresh = iou;
                best = Some((gt_idx, iou));
            }
        }
        if let Some((gt_idx, iou)) = best {
            gt_matched[gt_idx] = true;
            tp += 1;
            iou_sum += iou;
        }
    }
    let valid_gt = gt_valid.iter().filter(|&&v| v).count() as u32;
    SampleErrorStats {
        tp,
        fp: (kept.len() as u32).saturating_sub(tp),
        fn_count: valid_gt.saturating_sub(tp),
        mean_iou: (tp > 0).then(|| (iou_sum / tp as f64) as f32),
    }
}

pub fn count_sample_filters(analyzed: &[(usize, &Sample, SampleErrorStats)]) -> SampleFilterCounts {
    let mut c = SampleFilterCounts { all: analyzed.len(), ..Default::default() };
    for (_, _, st) in analyzed {
        c.fp += usize::from(st.fp > 0);
        c.fn_count += usize::from(st.fn_count > 0);
        c.tp += usize::from(st.tp > 0);
    }
    c
}

pub fn filter_and_sort_samples(
    analyzed: Vec<(usize, &Sample, SampleErrorStats)>,
    filter: SampleErrorFilter,
    sort: SampleSort,
) -> Vec<(usize, &Sample, SampleErrorStats)> {
    let mut out: Vec<_> = analyzed.into_iter().filter(|(_, _, st)| filter.matches(st)).collect();
    let iou_key = |st: &SampleErrorStats| st.mean_iou.unwrap_or(if st.has_errors() { 0.0 } else { 2.0 });
    match sort {
        SampleSort::Default => {}
        SampleSort::WorstErrors => out.sort_by(|a, b| {
            b.2.total_errors()
                .cmp(&a.2.total_errors())
                .then_with(|| b.2.fn_count.cmp(&a.2.fn_count))
                .then_with(|| b.2.fp.cmp(&a.2.fp))
                .then_with(|| iou_key(&a.2).total_cmp(&iou_key(&b.2)))
                .then_with(|| a.0.cmp(&b.0))
        }),
        SampleSort::MostFp => out.sort_by(|a, b| {
            b.2.fp
                .cmp(&a.2.fp)
                .then_with(|| b.2.total_errors().cmp(&a.2.total_errors()))
                .then_with(|| a.0.cmp(&b.0))
        }),
        SampleSort::MostFn => out.sort_by(|a, b| {
            b.2.fn_count
                .cmp(&a.2.fn_count)
                .then_with(|| b.2.total_errors().cmp(&a.2.total_errors()))
                .then_with(|| a.0.cmp(&b.0))
        }),
    }
    out
}

pub fn ordered_filtered_samples(
    samples: &[Sample],
    min_conf: f32,
    filter: SampleErrorFilter,
    sort: SampleSort,
) -> Vec<Sample> {
    let analyzed = samples.iter().enumerate().map(|(i, s)| (i, s, analyze_sample(s, min_conf))).collect();
    filter_and_sort_samples(analyzed, filter, sort).into_iter().map(|(_, s, _)| s.clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{BBox, ScoredBox};

    fn gt(class: u32, x1: f32, y1: f32, x2: f32, y2: f32) -> BBox {
        BBox { class, x1, y1, x2, y2 }
    }

    fn pred(class: u32, score: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> ScoredBox {
        ScoredBox { class, name: format!("c{class}"), score, x1, y1, x2, y2 }
    }

    fn sample(id: &str, truth: Vec<BBox>, pred: Vec<ScoredBox>) -> Sample {
        Sample { image_id: id.into(), dataset_id: "ds_1".into(), width: 640, height: 480, truth, pred }
    }

    #[test]
    fn analyzes_tp_fp_fn_confidence_threshold_and_nan_boxes() {
        let s = sample(
            "img_a",
            vec![gt(0, 0., 0., 100., 100.), gt(1, 200., 200., 300., 300.)],
            vec![
                pred(0, 0.60, 0., 0., 100., 100.),
                pred(0, 0.50, 0., 0., 100., 100.),
                pred(0, 0.90, 200., 200., 300., 300.),
            ],
        );
        let st_low = analyze_sample(&s, 0.25);
        assert_eq!((st_low.tp, st_low.fp, st_low.fn_count), (1, 2, 1));
        assert!((st_low.mean_iou.unwrap() - 1.0).abs() < 1e-5);
        let st_high = analyze_sample(&s, 0.80);
        assert_eq!((st_high.tp, st_high.fp, st_high.fn_count), (0, 1, 2));
        assert!(st_high.mean_iou.is_none());

        let nan_s = sample(
            "nan",
            vec![gt(0, 0., 0., 100., 100.)],
            vec![
                pred(0, 0.9, f32::NAN, 0., 100., 100.),
                pred(0, f32::NAN, 0., 0., 100., 100.),
                pred(0, 0.8, 50., 50., 50., 100.),
            ],
        );
        let st = analyze_sample(&nan_s, 0.25);
        assert_eq!((st.tp, st.fp, st.fn_count), (0, 2, 1));
    }

    #[test]
    fn filters_and_sorts_samples_by_error_modes() {
        let all = [
            sample("clean", vec![gt(0, 0., 0., 100., 100.)], vec![pred(0, 0.9, 0., 0., 100., 100.)]),
            sample("only_fn", vec![gt(0, 0., 0., 50., 50.), gt(0, 100., 100., 150., 150.)], vec![]),
            sample(
                "only_fp",
                vec![],
                vec![
                    pred(0, 0.9, 0., 0., 50., 50.),
                    pred(0, 0.8, 60., 60., 110., 110.),
                    pred(0, 0.7, 120., 120., 170., 170.),
                ],
            ),
            sample(
                "mixed",
                vec![gt(0, 0., 0., 100., 100.), gt(1, 200., 200., 300., 300.)],
                vec![pred(0, 0.9, 0., 0., 100., 100.), pred(0, 0.7, 400., 400., 450., 450.)],
            ),
        ];
        let analyzed =
            || all.iter().enumerate().map(|(i, s)| (i, s, analyze_sample(s, 0.25))).collect::<Vec<_>>();
        assert_eq!(
            count_sample_filters(&analyzed()),
            SampleFilterCounts { all: 4, fp: 2, fn_count: 2, tp: 2 }
        );

        for (filter, sort, want) in [
            (SampleErrorFilter::All, SampleSort::WorstErrors, vec!["only_fp", "only_fn", "mixed", "clean"]),
            (SampleErrorFilter::Fp, SampleSort::MostFp, vec!["only_fp", "mixed"]),
            (SampleErrorFilter::Fn, SampleSort::MostFn, vec!["only_fn", "mixed"]),
            (SampleErrorFilter::Tp, SampleSort::Default, vec!["clean", "mixed"]),
        ] {
            let ids: Vec<&str> = filter_and_sort_samples(analyzed(), filter, sort)
                .into_iter()
                .map(|(_, s, _)| s.image_id.as_str())
                .collect();
            assert_eq!(ids, want);
        }
    }
}
