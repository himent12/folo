//! Non-maximum suppression and detector post-processing.

use crate::boxes::Xyxy;
use crate::fusion::{
    BoxFusion, ScoreRule, consensus_scores, dfl_consensus_scores, dfl_repulse_scores_with, elc_scores,
    fuse_boxes, fuse_boxes_sebf, fuse_boxes_w2, fuse_sebf_and_dfl_rank,
};
use crate::model::HeadMode;
use rayon::prelude::*;

mod config;
mod kernel;
mod matrix;
mod radix;
mod soft;
mod topk;
pub use config::{CALIBRATED_PRE_CONF, DEFAULT_SOFT_NMS_SIGMA, Detection, NmsConfig, NmsKind};
pub use kernel::{
    batched_nms, batched_nms_with_kind, diou_nms_sorted, diou_nms_sorted_with_owner, nms_sorted,
    nms_sorted_with_owner,
};
pub use matrix::matrix_nms_sorted;
pub(crate) use radix::sort_by_int_key;
pub use soft::soft_nms_sorted;
pub use topk::{topk_candidates, topk_detections};

/// Anchor-row count above which candidate extraction runs in parallel.
const PAR_ROWS: usize = 4096;

#[derive(Clone, Copy, Debug)]
struct Cand {
    score: f32,
    idx: u32,
    class: u32,
}

/// Per-side precisions ([`crate::decode::side_precision`]) by source index for [`BoxFusion::Dfl`] / [`BoxFusion::Sebf`].
pub type Precisions<'a> = Option<&'a [[f32; 4]]>;

/// Optional per-source DFL and anchor metadata passed to post-processing, indexed by source position.
#[derive(Clone, Copy, Debug, Default)]
pub struct DflInputs<'a> {
    /// Per-side DFL precisions ([`crate::decode::side_precision`]) for [`BoxFusion::Dfl`] / [`BoxFusion::Sebf`].
    pub precision: Precisions<'a>,
    /// Scale-free per-side DFL bin precisions ([`crate::decode::bin_precision`]) for [`ScoreRule::DflConsensus`].
    pub bin_precision: Precisions<'a>,
    /// Mean 4-side DFL Shannon entropy in nats ([`crate::decode::dfl_entropy`]).
    pub entropy: Option<&'a [f32]>,
    /// Anchor stride in input pixels for cross-scale consensus.
    pub strides: Option<&'a [f32]>,
    /// Optional raw localization-quality logits (`iou_raw`, pre-sigmoid) for post-rescoring
    /// IoU logit calibration ([`NmsConfig::iou_rank_blend`]).
    pub iou_logits: Option<&'a [f32]>,
}

impl DflInputs<'_> {
    fn assert_len(&self, n: usize, ctx: &str) {
        assert!(self.precision.is_none_or(|p| p.len() == n), "{ctx}: precision length mismatch");
        assert!(self.bin_precision.is_none_or(|p| p.len() == n), "{ctx}: bin_precision length mismatch");
        assert!(self.entropy.is_none_or(|e| e.len() == n), "{ctx}: entropy length mismatch");
        assert!(self.strides.is_none_or(|s| s.len() == n), "{ctx}: strides length mismatch");
        assert!(self.iou_logits.is_none_or(|v| v.len() == n), "{ctx}: iou_logits length mismatch");
    }
}

fn self_owners(len: usize, kept: &[usize]) -> Vec<u32> {
    let mut own = vec![u32::MAX; len];
    for (kp, &k) in kept.iter().enumerate() {
        own[k] = kp as u32;
    }
    own
}

fn class_local_diou_owners(
    kept: &[usize],
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    thr: f32,
) -> Vec<u32> {
    let mut own = self_owners(boxes.len(), kept);
    for (kp, &k) in kept.iter().enumerate() {
        let bk = boxes[k];
        if !bk.is_finite() {
            continue;
        }
        let (sk, ck) = (kernel::nan_last(scores[k]), classes[k]);
        for j in 0..boxes.len() {
            if own[j] != u32::MAX || classes[j] != ck || !boxes[j].is_finite() {
                continue;
            }
            let sj = kernel::nan_last(scores[j]);
            let lower = sj.total_cmp(&sk).is_lt() || (sj.total_cmp(&sk).is_eq() && j > k);
            if lower && crate::boxes::iou(&bk, &boxes[j], crate::boxes::IouKind::Diou) > thr {
                own[j] = kp as u32;
            }
        }
    }
    own
}

/// Keep the `max` best-scoring items in their order, which ascends by anchor and class and so also ranks equal scores.
fn cap_candidates<T>(items: &mut Vec<T>, max: usize, cand_of: impl Fn(&T) -> Cand) {
    debug_assert!(items.is_sorted_by_key(|t| (cand_of(t).idx, cand_of(t).class)));
    if items.len() <= max {
        return;
    }
    if max == 0 {
        items.clear();
        return;
    }
    let rank = |t: &T| kernel::score_rank(cand_of(t).score);
    let mut ranks: Vec<u32> = items.iter().map(rank).collect();
    let (better, &mut last, _) = ranks.select_nth_unstable(max - 1);
    // Of the items that tie with the last one to keep, the first ones stay.
    let mut ties = 1 + better.iter().filter(|&&r| r == last).count();
    items.retain(|t| {
        let r = rank(t);
        let tie = r == last && ties > 0;
        ties -= usize::from(tie);
        r < last || tie
    });
}

fn by_cand<'a, T: Copy>(slice: Option<&'a [T]>, cs: &'a [Cand]) -> Option<impl Fn(usize) -> T + 'a> {
    slice.map(|s| move |k: usize| s[cs[k].idx as usize])
}

/// A score rule changes the order of what NMS keeps and can drop some of it. It sees at least this many boxes, so that
/// a small [`NmsConfig::max_det`] gives the first boxes of the default result.
const MIN_RESCORED: usize = 300;

fn finish(
    mut cands: Vec<Cand>,
    cfg: &NmsConfig,
    bbox_of: impl Fn(u32) -> Xyxy,
    dfl: DflInputs<'_>,
) -> Vec<Detection> {
    let use_score_rule = cfg.score != ScoreRule::None && !cfg.nms_kind.is_soft();
    let calibrated = use_score_rule && cfg.score.is_calibrated();
    let keep = if use_score_rule { cfg.max_det.max(MIN_RESCORED) } else { cfg.max_det };
    let (cands, boxes): (Vec<Cand>, Vec<Xyxy>) = if calibrated {
        let mut valid: Vec<(Cand, Xyxy)> = cands
            .into_iter()
            .filter_map(|c| {
                let bx = c.score.is_finite().then(|| bbox_of(c.idx))?;
                bx.is_finite().then_some((c, bx))
            })
            .collect();
        cap_candidates(&mut valid, cfg.max_candidates, |&(c, _)| c);
        valid.into_iter().unzip()
    } else {
        if cfg.nms_kind.is_soft() {
            cands.retain(|c| c.score.is_finite());
        }
        cap_candidates(&mut cands, cfg.max_candidates, |&c| c);
        let boxes = cands.iter().map(|c| bbox_of(c.idx)).collect();
        (cands, boxes)
    };
    if cands.is_empty() {
        return Vec::new();
    }
    let scores: Vec<f32> = cands.iter().map(|c| c.score).collect();
    let classes: Vec<u32> = cands.iter().map(|c| c.class).collect();
    let want_owner = cfg.fusion.wants_owner() || (!cfg.agnostic && calibrated);
    let (kept, kept_scores, owner) = if !cfg.nms_kind.is_soft() {
        let (kept, owner) = kernel::batched_nms_inner(
            &boxes,
            &scores,
            &classes,
            cfg.iou,
            keep,
            cfg.agnostic,
            want_owner,
            cfg.nms_kind == NmsKind::Diou,
        );
        let ks = kept.iter().map(|&k| scores[k]).collect();
        (kept, ks, owner)
    } else {
        let thr_for = |c: u32| cfg.conf_for_class(c);
        let (kept, ks): (Vec<usize>, Vec<f32>) = soft::batched_soft_dispatch(
            &boxes,
            &scores,
            &classes,
            cfg.iou,
            &thr_for,
            cfg.conf_inclusive,
            cfg.max_det,
            cfg.agnostic,
            cfg.nms_kind,
        )
        .into_iter()
        .unzip();
        let self_own = cfg.fusion.wants_owner().then(|| self_owners(boxes.len(), &kept));
        (kept, ks, self_own)
    };

    let cs = cands.as_slice();
    let build_dets = |fused: Option<&[Xyxy]>| -> Vec<Detection> {
        kept.iter()
            .enumerate()
            .map(|(i, &k)| Detection {
                bbox: fused.map_or(boxes[k], |f| f[i]),
                score: kept_scores[i],
                class: classes[k],
            })
            .collect()
    };
    let (mut dets, new_scores) = if !cfg.agnostic
        && use_score_rule
        && cfg.fusion == BoxFusion::Sebf
        && cfg.score == ScoreRule::DflRank
    {
        let (fused, new_scores) = fuse_sebf_and_dfl_rank(
            &kept,
            &boxes,
            &scores,
            &classes,
            cfg.fusion_iou,
            owner.as_deref(),
            cfg.iou,
            by_cand(dfl.precision, cs),
            by_cand(dfl.entropy, cs),
            by_cand(dfl.strides, cs),
            cfg.rank_table.as_deref(),
            by_cand(dfl.iou_logits, cs),
        );
        (build_dets(Some(&fused)), Some(new_scores))
    } else {
        let prec_fn = by_cand(dfl.precision, cs);
        let prec_ref = prec_fn.as_ref().map(|f| f as &dyn Fn(usize) -> [f32; 4]);
        let fused = match cfg.fusion {
            BoxFusion::None => None,
            BoxFusion::Vote | BoxFusion::Dfl => Some(fuse_boxes(
                &kept,
                &boxes,
                &scores,
                &classes,
                cfg.agnostic,
                cfg.fusion_iou,
                (cfg.fusion == BoxFusion::Dfl).then_some(prec_ref).flatten(),
            )),
            BoxFusion::Sebf | BoxFusion::W2 => {
                Some((if cfg.fusion == BoxFusion::W2 { fuse_boxes_w2 } else { fuse_boxes_sebf })(
                    &kept,
                    &boxes,
                    &scores,
                    &classes,
                    cfg.agnostic,
                    cfg.fusion_iou,
                    owner.as_deref(),
                    cfg.iou,
                    prec_ref,
                ))
            }
        };
        let dets = build_dets(fused.as_deref());

        let diou_own = (cfg.agnostic && calibrated && cfg.nms_kind == NmsKind::Diou)
            .then(|| class_local_diou_owners(&kept, &boxes, &scores, &classes, cfg.iou));
        let score_owner = if cfg.agnostic { diou_own.as_deref() } else { owner.as_deref() };
        let new_scores = use_score_rule.then(|| match cfg.score {
            ScoreRule::None => unreachable!(),
            ScoreRule::Consensus => consensus_scores(&kept, &boxes, &scores, &classes),
            ScoreRule::Elc => elc_scores(&kept, &boxes, &scores, &classes, score_owner, cfg.iou),
            ScoreRule::DflConsensus => {
                let bp = by_cand(dfl.bin_precision, cs);
                let bp = bp.as_ref().map(|f| f as &dyn Fn(usize) -> [f32; 4]);
                dfl_consensus_scores(&kept, &boxes, &scores, &classes, score_owner, cfg.iou, bp)
            }
            ScoreRule::DflRepulse
            | ScoreRule::DflCgr
            | ScoreRule::DflCgrDiou
            | ScoreRule::DflLoop
            | ScoreRule::DflRank => {
                let owned_repulse;
                let repulse: &[Xyxy] = match fused.as_deref() {
                    Some(f) => f,
                    None => {
                        owned_repulse = dets.iter().map(|d| d.bbox).collect::<Vec<_>>();
                        &owned_repulse
                    }
                };
                dfl_repulse_scores_with(
                    &kept,
                    &boxes,
                    repulse,
                    &scores,
                    &classes,
                    score_owner,
                    cfg.iou,
                    by_cand(dfl.entropy, cs),
                    by_cand(dfl.strides, cs),
                    cfg.score,
                    (cfg.score == ScoreRule::DflRank).then_some(cfg.rank_table.as_deref()).flatten(),
                    (cfg.score == ScoreRule::DflRank).then(|| by_cand(dfl.iou_logits, cs)).flatten(),
                )
            }
        });
        (dets, new_scores)
    };
    if let Some(mut new_scores) = new_scores {
        if cfg.iou_rank_blend.is_finite()
            && cfg.iou_rank_blend > 0.0
            && let Some(iou_logits) = dfl.iou_logits
        {
            for (i, &k) in kept.iter().enumerate() {
                let z_iou = iou_logits[cs[k].idx as usize];
                new_scores[i] = crate::model::v2::blend_rank_iou_score(
                    new_scores[i],
                    scores[k],
                    z_iou,
                    cfg.iou_rank_blend,
                );
            }
        }
        for (d, s) in dets.iter_mut().zip(new_scores) {
            d.score = s;
        }
        dets.sort_by(|a, b| b.score.total_cmp(&a.score));
        if cfg.post_filter_score() {
            dets.retain(|d| {
                !cfg.post_filter_score_for_class(d.class)
                    || cfg.score_passes(d.score, cfg.conf_for_class(d.class))
            });
        }
        dets.truncate(cfg.max_det);
    }
    dets
}

pub(crate) fn class_allowed(cfg: &NmsConfig, c: u32) -> bool {
    cfg.classes.as_ref().is_none_or(|cs| cs.contains(&c))
}

fn cand_allowed(cfg: &NmsConfig, score: f32, class: u32) -> bool {
    cfg.score_passes(score, cfg.candidate_conf_for_class(class)) && class_allowed(cfg, class)
}

/// Apply confidence/class filter, candidate cap and batched NMS to a list of detections.
pub fn nms_detections(dets: &[Detection], cfg: &NmsConfig) -> Vec<Detection> {
    assert!(dets.len() <= u32::MAX as usize, "nms_detections: too many detections");
    let cands = dets
        .iter()
        .enumerate()
        .filter(|(_, d)| cand_allowed(cfg, d.score, d.class))
        .map(|(i, d)| Cand { score: d.score, idx: i as u32, class: d.class })
        .collect();
    finish(cands, cfg, |i| dets[i as usize].bbox, DflInputs::default())
}

macro_rules! dfl_wrappers {
    (
        $base:ident, $with:ident, $with_dfl:ident => $target:ident;
        doc_base = $db:literal; doc_with = $dw:literal; doc_dfl = $dd:literal;
        head($($hp:ident : $ht:ty),*);
        tail($($tp:ident : $tt:ty),*);
    ) => {
        #[doc = $db]
        pub fn $base($($hp: $ht,)* $($tp: $tt),*) -> Vec<Detection> {
            $target($($hp,)* DflInputs::default(), $($tp),*)
        }
        #[doc = $dw]
        pub fn $with($($hp: $ht,)* precision: Precisions, $($tp: $tt),*) -> Vec<Detection> {
            $target($($hp,)* DflInputs { precision, ..Default::default() }, $($tp),*)
        }
        #[doc = $dd]
        pub fn $with_dfl($($hp: $ht,)* precision: Precisions, bin_precision: Precisions, $($tp: $tt),*) -> Vec<Detection> {
            $target($($hp,)* DflInputs { precision, bin_precision, ..Default::default() }, $($tp),*)
        }
    };
}

dfl_wrappers! {
    non_max_suppression, non_max_suppression_with, non_max_suppression_with_dfl => non_max_suppression_with_inputs;
    doc_base = "Detector post-process for one image from decoded `boxes` `[A]` and post-sigmoid `scores` `[A, num_classes]`.";
    doc_with = "[`non_max_suppression`] with per-anchor side precisions (`[A]`) for [`BoxFusion::Dfl`].";
    doc_dfl = "[`non_max_suppression_with`] also accepting scale-free DFL bin precisions (`[A]`).";
    head(boxes: &[Xyxy], scores: &[f32]);
    tail(num_classes: usize, cfg: &NmsConfig);
}

/// [`non_max_suppression`] accepting all optional per-anchor [`DflInputs`] (`[A]`).
pub fn non_max_suppression_with_inputs(
    boxes: &[Xyxy],
    scores: &[f32],
    dfl: DflInputs<'_>,
    num_classes: usize,
    cfg: &NmsConfig,
) -> Vec<Detection> {
    let a = boxes.len();
    dfl.assert_len(a, "non_max_suppression");
    assert_eq!(scores.len(), a * num_classes, "non_max_suppression: scores must be [A, num_classes]");
    assert!(a <= u32::MAX as usize, "non_max_suppression: too many anchors");
    if num_classes == 0 || a == 0 {
        return Vec::new();
    }
    finish(extract_candidates(scores, a, num_classes, num_classes, 0, cfg), cfg, |i| boxes[i as usize], dfl)
}

dfl_wrappers! {
    non_max_suppression_rows, non_max_suppression_rows_with, non_max_suppression_rows_with_dfl => non_max_suppression_rows_with_inputs;
    doc_base = "[`non_max_suppression`] on interleaved `[A, 4 + num_classes]` rows (`x1, y1, x2, y2, scores...`).";
    doc_with = "[`non_max_suppression_rows`] with per-anchor side precisions (`[A]`).";
    doc_dfl = "[`non_max_suppression_rows_with`] also accepting scale-free DFL bin precisions (`[A]`).";
    head(rows: &[f32]);
    tail(num_classes: usize, cfg: &NmsConfig);
}

/// [`non_max_suppression_rows`] accepting all optional per-anchor [`DflInputs`] (`[A]`).
pub fn non_max_suppression_rows_with_inputs(
    rows: &[f32],
    dfl: DflInputs<'_>,
    num_classes: usize,
    cfg: &NmsConfig,
) -> Vec<Detection> {
    let w = 4 + num_classes;
    assert!(rows.len().is_multiple_of(w), "non_max_suppression_rows: rows must be [A, 4 + num_classes]");
    let a = rows.len() / w;
    assert!(a <= u32::MAX as usize, "non_max_suppression_rows: too many anchors");
    if num_classes == 0 || a == 0 {
        return Vec::new();
    }
    dfl.assert_len(a, "non_max_suppression_rows");
    let cands = extract_candidates(rows, a, num_classes, w, 4, cfg);
    finish(
        cands,
        cfg,
        |i| {
            let r = &rows[i as usize * w..];
            Xyxy::new(r[0], r[1], r[2], r[3])
        },
        dfl,
    )
}

dfl_wrappers! {
    non_max_suppression_pairs, non_max_suppression_pairs_with, non_max_suppression_pairs_with_dfl => non_max_suppression_pairs_with_inputs;
    doc_base = "Multi-label NMS from pre-filtered `(anchor, class, score)` pairs.";
    doc_with = "[`non_max_suppression_pairs`] with per-anchor side precisions.";
    doc_dfl = "[`non_max_suppression_pairs_with`] also accepting scale-free DFL bin precisions.";
    head(pairs: Vec<(u32, u32, f32)>, bbox_of: impl Fn(u32) -> Xyxy);
    tail(cfg: &NmsConfig);
}

/// [`non_max_suppression_pairs`] accepting all optional per-anchor [`DflInputs`].
///
/// The pairs may come in any order, but each `(anchor, class)` is expected at most once, as a head gives one score
/// per anchor and class. Repeats are not merged: each is its own candidate, and equal scores rank in input order.
pub fn non_max_suppression_pairs_with_inputs(
    mut pairs: Vec<(u32, u32, f32)>,
    bbox_of: impl Fn(u32) -> Xyxy,
    dfl: DflInputs<'_>,
    cfg: &NmsConfig,
) -> Vec<Detection> {
    if !pairs.is_sorted_by_key(|&(a, c, _)| (a, c)) {
        // The GPU appends pairs in whatever order its workgroups reach them.
        let (anchors, classes) = pairs.iter().fold((0, 0), |(aa, cc), &(a, c, _)| (aa | a, cc | c));
        let [anchor_bits, class_bits] = [anchors, classes].map(|v| u32::BITS - v.leading_zeros());
        let key = |&(a, c, _): &(u32, u32, f32)| (u64::from(a) << class_bits) | u64::from(c);
        sort_by_int_key(&mut pairs, anchor_bits + class_bits, key);
    }
    nms_sorted_pairs(pairs, bbox_of, dfl, cfg)
}

/// Apply the ordinary filters and caps to pairs already ordered by anchor, then class.
pub(crate) fn nms_sorted_pairs(
    pairs: Vec<(u32, u32, f32)>,
    bbox_of: impl Fn(u32) -> Xyxy,
    dfl: DflInputs<'_>,
    cfg: &NmsConfig,
) -> Vec<Detection> {
    debug_assert!(cfg.multi_label, "non_max_suppression_pairs is the multi-label path");
    debug_assert!(pairs.is_sorted_by_key(|&(i, c, _)| (i, c)));
    let cands = pairs
        .into_iter()
        .filter(|&(_, c, s)| cand_allowed(cfg, s, c))
        .map(|(idx, class, score)| Cand { score, idx, class })
        .collect();
    finish(cands, cfg, bbox_of, dfl)
}

/// Highest score, ignoring NaN, and negative infinity without any. Lane-wise maxima, because a plain float reduction
/// does not vectorise.
#[inline]
fn highest(scores: &[f32]) -> f32 {
    let max = |a: f32, b: f32| if b > a { b } else { a };
    let (groups, tail) = scores.as_chunks::<8>();
    let mut lanes = [f32::NEG_INFINITY; 8];
    for group in groups {
        for (lane, &s) in lanes.iter_mut().zip(group) {
            *lane = max(*lane, s);
        }
    }
    lanes.iter().chain(tail).fold(f32::NEG_INFINITY, |m, &s| max(m, s))
}

/// Position of the first score equal to `value`, or the length without one.
#[inline]
fn first_equal(scores: &[f32], value: f32) -> usize {
    let (groups, _) = scores.as_chunks::<16>();
    let skip = groups.iter().take_while(|g| !g.iter().fold(false, |hit, &s| hit | (s == value))).count() * 16;
    skip + scores[skip..].iter().take_while(|&&s| s != value).count()
}

/// The first class with the highest score of a row. `None` when no score reaches `floor`, as in nearly every row of a
/// dense output, or when the row starts with NaN, which no later score replaces.
#[inline]
fn best_class(row: &[f32], floor: f32) -> Option<(usize, f32)> {
    let best = highest(row);
    (best >= floor && row.first().is_some_and(|s| !s.is_nan())).then(|| {
        let c = first_equal(row, best);
        (c, row[c])
    })
}

/// Whether any score reaches `floor`. Nearly every row of a dense output holds no candidate, and this is all the
/// extraction does for such a row. Each group is reduced without an early exit so that the loop vectorises.
#[inline]
fn any_reaches(scores: &[f32], floor: f32) -> bool {
    let (groups, tail) = scores.as_chunks::<16>();
    groups.iter().any(|g| g.iter().fold(false, |hit, &s| hit | (s >= floor)))
        || tail.iter().any(|&s| s >= floor)
}

fn extract_candidates(
    data: &[f32],
    anchors: usize,
    num_classes: usize,
    stride: usize,
    offset: usize,
    cfg: &NmsConfig,
) -> Vec<Cand> {
    let class_thrs: Option<Vec<f32>> = cfg
        .per_class_conf
        .is_some()
        .then(|| (0..num_classes).map(|c| cfg.candidate_conf_for_class(c as u32)).collect());
    let (scalar_conf, finite_only) = (cfg.candidate_conf_for_class(0), cfg.nms_kind.is_soft());
    let passes = |s: f32, c: usize| cfg.score_passes(s, class_thrs.as_ref().map_or(scalar_conf, |v| v[c]));
    // No score below the lowest class threshold passes, with `>` or `>=`. A NaN threshold passes nothing.
    let floor = class_thrs.as_ref().map_or(scalar_conf, |v| v.iter().copied().fold(f32::NAN, f32::min));

    let rows = |lo: usize, hi: usize, out: &mut Vec<Cand>| {
        for a in lo..hi {
            let row = &data[a * stride + offset..][..num_classes];
            if cfg.multi_label {
                for (g, group) in row.chunks(16).enumerate().filter(|(_, group)| any_reaches(group, floor)) {
                    for (c, &s) in (g * 16..).zip(group) {
                        if (!finite_only || s.is_finite()) && passes(s, c) && class_allowed(cfg, c as u32) {
                            out.push(Cand { score: s, idx: a as u32, class: c as u32 });
                        }
                    }
                }
                continue;
            }
            let best = if finite_only {
                let finite = row.iter().copied().enumerate().filter(|(_, s)| s.is_finite());
                finite.reduce(|best, next| if next.1 > best.1 { next } else { best })
            } else {
                best_class(row, floor)
            };
            if let Some((best, bs)) = best
                && passes(bs, best)
                && class_allowed(cfg, best as u32)
            {
                out.push(Cand { score: bs, idx: a as u32, class: best as u32 });
            }
        }
    };
    if anchors >= PAR_ROWS {
        const ROWS: usize = 1024;
        (0..anchors.div_ceil(ROWS))
            .into_par_iter()
            .map(|ci| {
                let mut out = Vec::new();
                rows(ci * ROWS, ((ci + 1) * ROWS).min(anchors), &mut out);
                out
            })
            .collect::<Vec<_>>()
            .concat()
    } else {
        let mut out = Vec::new();
        rows(0, anchors, &mut out);
        out
    }
}

/// An anchor's best class above the confidence threshold, with its decoded box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    /// Anchor index.
    pub anchor: u32,
    /// Its best class (first maximum).
    pub class: u32,
    /// That class's score.
    pub score: f32,
    /// The decoded box, `xyxy`.
    pub bbox: Xyxy,
}

dfl_wrappers! {
    nms_candidates, nms_candidates_with, nms_candidates_with_dfl => nms_candidates_with_inputs;
    doc_base = "Single-label NMS from pre-extracted [`Candidate`]s sorted by anchor.";
    doc_with = "[`nms_candidates`] with per-candidate side precisions.";
    doc_dfl = "[`nms_candidates_with`] also accepting scale-free DFL bin precisions.";
    head(cands: &[Candidate]);
    tail(cfg: &NmsConfig);
}

/// [`nms_candidates`] accepting all optional per-candidate [`DflInputs`].
pub fn nms_candidates_with_inputs(
    cands: &[Candidate],
    dfl: DflInputs<'_>,
    cfg: &NmsConfig,
) -> Vec<Detection> {
    assert!(cands.len() <= u32::MAX as usize, "nms_candidates: too many candidates");
    dfl.assert_len(cands.len(), "nms_candidates");
    debug_assert!(cands.windows(2).all(|w| w[0].anchor < w[1].anchor), "nms_candidates: unsorted");
    let list = cands
        .iter()
        .enumerate()
        .filter(|(_, c)| cand_allowed(cfg, c.score, c.class))
        .map(|(i, c)| Cand { score: c.score, idx: i as u32, class: c.class })
        .collect();
    finish(list, cfg, |i| cands[i as usize].bbox, dfl)
}

dfl_wrappers! {
    postprocess, postprocess_with, postprocess_with_dfl => postprocess_with_inputs;
    doc_base = "Post-process decoded outputs using [`non_max_suppression`] (`o2m`) or [`topk_detections`] (`o2o`).";
    doc_with = "[`postprocess`] with per-anchor side precisions (unused by `o2o`).";
    doc_dfl = "[`postprocess_with`] also accepting scale-free DFL bin precisions.";
    head(boxes: &[Xyxy], scores: &[f32]);
    tail(num_classes: usize, cfg: &NmsConfig, mode: HeadMode);
}

/// [`postprocess`] accepting all optional per-anchor [`DflInputs`] (`[A]`, unused by `o2o`).
pub fn postprocess_with_inputs(
    boxes: &[Xyxy],
    scores: &[f32],
    dfl: DflInputs<'_>,
    num_classes: usize,
    cfg: &NmsConfig,
    mode: HeadMode,
) -> Vec<Detection> {
    match mode {
        HeadMode::O2m => non_max_suppression_with_inputs(boxes, scores, dfl, num_classes, cfg),
        HeadMode::O2o => topk_detections(boxes, scores, num_classes, cfg),
    }
}

#[cfg(test)]
mod tests;
