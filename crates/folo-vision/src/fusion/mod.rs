//! Cluster box fusion and score recalibration after NMS (`docs/MODEL.md` §9.4).

use std::borrow::Cow;

use serde::{Deserialize, Serialize};

use crate::boxes::Xyxy;

/// `ε` of [`crate::decode::side_precision`], in bins²: the floor of a side's excess variance.
pub const DFL_FUSION_EPS: f32 = 0.1;
/// Default cluster IoU of [`crate::nms::NmsConfig::fusion_iou`].
pub const FUSION_IOU: f32 = 0.75;
/// Cluster IoU `τ` of [`ScoreRule::Consensus`].
pub const CONSENSUS_IOU: f32 = 0.75;
/// Support cap `R` of [`ScoreRule::Consensus`].
pub const CONSENSUS_CAP: f64 = 10.0;
/// Cluster IoU `τ` of [`ScoreRule::Elc`], [`ScoreRule::DflConsensus`], [`ScoreRule::DflRepulse`], and [`ScoreRule::DflCgr`].
pub const ELC_IOU: f32 = 0.75;
/// Cluster support cap `R` of calibrated score rules.
pub const ELC_CAP: f64 = 10.0;
/// Log-support slope `α` of [`ScoreRule::Elc`] and [`ScoreRule::DflConsensus`].
pub const ELC_ALPHA: f64 = 0.65;
/// Scale-preserving support reference `R_ref` of [`ScoreRule::Elc`] and [`ScoreRule::DflConsensus`].
pub const ELC_R_REF: f64 = 4.0;
/// DFL excess-std slope `β` of [`ScoreRule::DflConsensus`].
pub const DFL_CONSENSUS_BETA: f64 = 0.60;
/// Scale-preserving DFL excess-std reference `σ_ref` (bins) of [`ScoreRule::DflConsensus`].
pub const DFL_CONSENSUS_SIG_REF: f64 = 0.50;
const DFL_CONSENSUS_SIG_MIN: f64 = 0.1;
/// Power exponent `q` on cluster scores in [`ScoreRule::DflRepulse`] and [`ScoreRule::DflCgr`].
pub const DFL_REPULSE_Q: f64 = 1.5;
/// Log-support slope `α` of [`ScoreRule::DflRepulse`] and [`ScoreRule::DflCgr`].
pub const DFL_REPULSE_ALPHA: f64 = 0.70;
/// Scale-preserving power-weighted support reference `R_ref` of [`ScoreRule::DflRepulse`] and [`ScoreRule::DflCgr`].
pub const DFL_REPULSE_R_REF: f64 = 3.0;
/// DFL Shannon-entropy slope `β` (nats⁻¹) of [`ScoreRule::DflRepulse`] and [`ScoreRule::DflCgr`].
pub const DFL_REPULSE_BETA: f64 = 0.55;
/// Scale-preserving mean 4-side DFL entropy reference `H_ref` (nats).
pub const DFL_REPULSE_ENT_REF: f64 = 1.5;
/// Cross-stride support weight `λ` of [`ScoreRule::DflRepulse`] and [`ScoreRule::DflCgr`].
pub const DFL_REPULSE_STRIDE_W: f64 = 0.30;
/// Log-survival soft-repulsion strength `γ` of [`ScoreRule::DflRepulse`].
pub const DFL_REPULSE_GAMMA: f64 = 2.5;
/// Log-survival soft-repulsion strength `γ` of [`ScoreRule::DflCgr`].
pub const DFL_CGR_GAMMA: f64 = 3.0;
/// Suppressor confidence-gating exponent `ψ` of [`ScoreRule::DflCgr`].
pub const DFL_CGR_PSI: f64 = 0.25;
/// IoU-affinity exponent `ρ` of [`BoxFusion::Sebf`].
pub const SEBF_RHO: f64 = 4.0;
/// Student-t degrees of freedom `ν` of [`BoxFusion::Sebf`].
pub const SEBF_NU: f64 = 3.0;
/// Relative box-span scale floor `c_rel` of [`BoxFusion::Sebf`].
pub const SEBF_C_REL: f64 = 0.03;
/// Overlap power `p` in `ln(max(1 − IoU^p, ε_r))` of [`ScoreRule::DflRepulse`] and [`ScoreRule::DflCgr`].
pub const DFL_REPULSE_POW: f64 = 4.0;
const DFL_REPULSE_FLOOR: f64 = 1e-4;
const ELC_PROB_EPS: f64 = 1e-6;

/// How the boxes NMS keeps are scored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScoreRule {
    /// Raw class score (default).
    #[default]
    None,
    /// Class score scaled by cluster score mass ([`consensus_scores`]).
    Consensus,
    /// Exclusive Logit-Space Consensus ([`elc_scores`]).
    Elc,
    /// Scale-Free Exclusive Logit-Consensus with fused DFL precision ([`dfl_consensus_scores`]).
    #[serde(rename = "dfl-consensus")]
    DflConsensus,
    /// Power-weighted ELC with DFL entropy, cross-stride agreement, and log-survival repulsion ([`dfl_repulse_scores`]).
    #[serde(rename = "dfl-repulse")]
    DflRepulse,
    /// Confidence-Gated DFL Repulsion ([`dfl_cgr_scores`]).
    #[serde(rename = "dfl-cgr")]
    DflCgr,
    /// Center-distance-aware Confidence-Gated DFL Repulsion using `max(0, DIoU)` ([`dfl_cgr_diou_scores`]).
    #[serde(rename = "dfl-cgr-diou")]
    DflCgrDiou,
    /// Four synchronous rounds of support and duplicate competition ([`dfl_loop_scores`]).
    #[serde(rename = "dfl-loop")]
    DflLoop,
    /// Learned, class-independent localization readout of the feedback loop ([`dfl_rank_scores`]).
    #[serde(rename = "dfl-rank")]
    DflRank,
}

impl ScoreRule {
    /// CLI/JSON name of the score rule.
    pub fn as_str(self) -> &'static str {
        match self {
            ScoreRule::None => "none",
            ScoreRule::Consensus => "consensus",
            ScoreRule::Elc => "elc",
            ScoreRule::DflConsensus => "dfl-consensus",
            ScoreRule::DflRepulse => "dfl-repulse",
            ScoreRule::DflCgr => "dfl-cgr",
            ScoreRule::DflCgrDiou => "dfl-cgr-diou",
            ScoreRule::DflLoop => "dfl-loop",
            ScoreRule::DflRank => "dfl-rank",
        }
    }

    /// Whether this rule uses exclusive NMS suppressor ownership and centered logit-space calibration.
    #[inline]
    pub fn is_calibrated(self) -> bool {
        matches!(
            self,
            ScoreRule::Elc
                | ScoreRule::DflConsensus
                | ScoreRule::DflRepulse
                | ScoreRule::DflCgr
                | ScoreRule::DflCgrDiou
                | ScoreRule::DflLoop
                | ScoreRule::DflRank
        )
    }

    /// Whether this rule uses per-anchor scale-free DFL bin precisions.
    #[inline]
    pub fn wants_bin_precisions(self) -> bool {
        self == ScoreRule::DflConsensus
    }

    /// Whether this rule uses per-anchor mean 4-side DFL Shannon entropy.
    #[inline]
    pub fn wants_dfl_entropy(self) -> bool {
        matches!(
            self,
            ScoreRule::DflRepulse
                | ScoreRule::DflCgr
                | ScoreRule::DflCgrDiou
                | ScoreRule::DflLoop
                | ScoreRule::DflRank
        )
    }

    /// Whether this rule uses per-anchor stride for cross-scale consensus.
    #[inline]
    pub fn wants_strides(self) -> bool {
        self.wants_dfl_entropy()
    }
}

mod feedback;
mod prefilter;
mod rank;
pub mod wasserstein;
use prefilter::{Bands, Buckets, Members};
pub use rank::{LoadedRankTable, RankTable};
pub use wasserstein::{
    GaussianBox, fuse_boxes_w2, w2_barycenter, w2_barycenter_precision, w2_distance, w2_squared_distance,
};

#[inline]
fn overlap(b: &Xyxy, ba: f32, c: &Xyxy) -> f32 {
    if !b.is_finite() || !c.is_finite() {
        return 0.0;
    }
    let inter = (b.x2.min(c.x2) - b.x1.max(c.x1)).max(0.0) * (b.y2.min(c.y2) - b.y1.max(c.y1)).max(0.0);
    let union = ba + c.area() - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// Positive DIoU `max(0, IoU - rho^2 / c^2)` in `f64`: equals `IoU` for concentric boxes and decays for offset
/// centers so crowded same-class objects receive less false repulsion than same-object duplicates.
#[inline]
fn diou_pos(b: &Xyxy, ba: f32, c: &Xyxy) -> f64 {
    let o = overlap(b, ba, c) as f64;
    if !o.is_finite() || o <= 0.0 {
        return 0.0;
    }
    let dx = 0.5 * ((b.x1 as f64 + b.x2 as f64) - (c.x1 as f64 + c.x2 as f64));
    let dy = 0.5 * ((b.y1 as f64 + b.y2 as f64) - (c.y1 as f64 + c.y2 as f64));
    let cw = b.x2.max(c.x2) as f64 - b.x1.min(c.x1) as f64;
    let ch = b.y2.max(c.y2) as f64 - b.y1.min(c.y1) as f64;
    let c2 = cw * cw + ch * ch;
    let penalty = if c2 > 0.0 { (dx * dx + dy * dy) / c2 } else { 0.0 };
    (o - penalty).max(0.0)
}

#[inline]
fn branch_safe_sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

#[inline]
fn logit_clamped(s: f64) -> f64 {
    let sc = s.clamp(ELC_PROB_EPS, 1.0 - ELC_PROB_EPS);
    (sc / (1.0 - sc)).ln()
}

#[allow(clippy::too_many_arguments)]
fn resolve_owners<'a>(
    ctx: &str,
    kept: &[usize],
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    agnostic: bool,
    owner: Option<&'a [u32]>,
    nms_iou: f32,
    skip_non_finite: bool,
) -> Cow<'a, [u32]> {
    if let Some(o) = owner {
        assert_eq!(o.len(), boxes.len(), "{ctx}: owner length mismatch");
        return Cow::Borrowed(o);
    }
    let mut buckets = Buckets::new(kept, boxes, classes, agnostic, nms_iou);
    let score_key = |s: f32| if s.is_nan() { f32::NEG_INFINITY } else { s };
    let mut own = vec![u32::MAX; boxes.len()];
    for (kp, &k) in kept.iter().enumerate() {
        own[k] = kp as u32;
    }
    for (kp, &k) in kept.iter().enumerate() {
        let b = boxes[k];
        if skip_non_finite && !b.is_finite() {
            continue;
        }
        let (sk, ba) = (score_key(scores[k]), b.area());
        for &j in buckets.of(k) {
            let sj = score_key(scores[j]);
            let lower = sj.total_cmp(&sk).is_lt() || (sj.total_cmp(&sk).is_eq() && j > k);
            if own[j] == u32::MAX
                && lower
                && (!skip_non_finite || boxes[j].is_finite())
                && overlap(&b, ba, &boxes[j]) > nms_iou
            {
                own[j] = kp as u32;
            }
        }
    }
    Cow::Owned(own)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn for_exclusive_members(
    kp: usize,
    k: usize,
    boxes: &[Xyxy],
    scores: &[f32],
    members: &Members,
    mut f: impl FnMut(usize, f64),
) {
    let b = boxes[k];
    if !b.is_finite() {
        f(k, scores[k] as f64);
        return;
    }
    let ba = b.area();
    members.for_each(kp, k, |j| {
        let c = &boxes[j];
        let member = j == k || (c.is_finite() && overlap(&b, ba, c) >= ELC_IOU);
        if member && scores[j].is_finite() && scores[j] > 0.0 {
            f(j, scores[j] as f64);
        }
    });
}

/// Consensus scores of `kept` (`s'_k = s_k · min(M_k / s_k, R)^0.5 / R^0.5`).
pub fn consensus_scores(kept: &[usize], boxes: &[Xyxy], scores: &[f32], classes: &[u32]) -> Vec<f32> {
    let mut buckets = Buckets::new(kept, boxes, classes, false, CONSENSUS_IOU);
    kept.iter()
        .map(|&k| {
            if scores[k].is_nan() || scores[k] <= 0.0 {
                return scores[k];
            }
            let (b, s) = (boxes[k], scores[k] as f64);
            let mass = if b.is_finite() {
                let ba = b.area();
                buckets
                    .of(k)
                    .iter()
                    .filter_map(|&j| {
                        let member =
                            j == k || (overlap(&b, ba, &boxes[j]) >= CONSENSUS_IOU && boxes[j].is_finite());
                        (member && scores[j] > 0.0).then_some(scores[j] as f64)
                    })
                    .sum()
            } else {
                s
            };
            (s * (mass / s).min(CONSENSUS_CAP).sqrt() / CONSENSUS_CAP.sqrt()) as f32
        })
        .collect()
}

/// Exclusive Logit-Space Consensus scores of `kept` (docs/MODEL.md §9.4).
pub fn elc_scores(
    kept: &[usize],
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    owner: Option<&[u32]>,
    nms_iou: f32,
) -> Vec<f32> {
    dfl_consensus_scores(kept, boxes, scores, classes, owner, nms_iou, None)
}

/// Scale-Free Exclusive Logit-Consensus with fused DFL precision (docs/MODEL.md §9.4).
pub fn dfl_consensus_scores(
    kept: &[usize],
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    owner: Option<&[u32]>,
    nms_iou: f32,
    bin_precision: Option<&dyn Fn(usize) -> [f32; 4]>,
) -> Vec<f32> {
    let owners =
        resolve_owners("dfl_consensus_scores", kept, boxes, scores, classes, false, owner, nms_iou, true);
    let grouped = Members::new(kept, classes, false, &owners);
    kept.iter()
        .enumerate()
        .map(|(kp, &k)| {
            if !scores[k].is_finite() || scores[k] <= 0.0 {
                return scores[k];
            }
            let s = scores[k] as f64;
            let (mut mass, mut prec_sum, mut prec_mass) = (0f64, [0f64; 4], [0f64; 4]);
            for_exclusive_members(kp, k, boxes, scores, &grouped, |j, sj| {
                mass += sj;
                if let Some(bp_fn) = bin_precision {
                    for (e, &p) in bp_fn(j).iter().enumerate() {
                        let p = p as f64;
                        if p.is_finite() && p > 0.0 {
                            prec_sum[e] += sj * p;
                            prec_mass[e] += sj;
                        }
                    }
                }
            });
            let mut z = logit_clamped(s) + ELC_ALPHA * ((mass / s).clamp(1.0, ELC_CAP) / ELC_R_REF).ln();
            if bin_precision.is_some() && prec_mass.iter().all(|&m| m > 0.0) {
                let sum_std: f64 =
                    (0..4).map(|e| (prec_sum[e] / prec_mass[e]).max(1e-12).sqrt().recip()).sum();
                let sig_bin = (0.25 * sum_std).max(DFL_CONSENSUS_SIG_MIN);
                z -= DFL_CONSENSUS_BETA * (sig_bin / DFL_CONSENSUS_SIG_REF).ln();
            }
            branch_safe_sigmoid(z) as f32
        })
        .collect()
}

macro_rules! def_repulse_scores {
    ($($(#[$meta:meta])* pub fn $name:ident => $rule:ident;)*) => {
        $(
            $(#[$meta])*
            #[allow(clippy::too_many_arguments)]
            pub fn $name(
                kept: &[usize],
                boxes: &[Xyxy],
                repulse_boxes: &[Xyxy],
                scores: &[f32],
                classes: &[u32],
                owner: Option<&[u32]>,
                nms_iou: f32,
                entropy: Option<&dyn Fn(usize) -> f32>,
                stride: Option<&dyn Fn(usize) -> f32>,
            ) -> Vec<f32> {
                dfl_repulse_scores_impl(
                    (kept, boxes, repulse_boxes, scores, classes, owner, nms_iou, entropy, stride),
                    ScoreRule::$rule,
                )
            }
        )*
    };
}

def_repulse_scores! {
    /// Power-weighted ELC with DFL Shannon entropy, cross-stride agreement, and log-survival soft repulsion.
    pub fn dfl_repulse_scores => DflRepulse;
    /// Confidence-Gated DFL Repulsion (`ScoreRule::DflCgr`, docs/MODEL.md §9.4).
    pub fn dfl_cgr_scores => DflCgr;
    /// Center-distance-aware Confidence-Gated DFL Repulsion (`ScoreRule::DflCgrDiou`): identical to
    /// [`dfl_cgr_scores`] for concentric duplicate boxes, while replacing raw `IoU` with `max(0, DIoU)` in the
    /// sequential repulsion term to preserve adjacent overlapping objects in dense same-class clusters.
    pub fn dfl_cgr_diou_scores => DflCgrDiou;
    /// Recurrent score decoder. Each retained hypothesis exchanges support and inhibition with up to
    /// eight same-class neighbors on the final boxes. Ownership and DFL calibration use the original boxes.
    pub fn dfl_loop_scores => DflLoop;
    /// Refine the frozen feedback scores with DFL, localization and scene evidence.
    /// With no entropy or stride metadata this returns [`dfl_loop_scores`] unchanged.
    pub fn dfl_rank_scores => DflRank;
}

type RepulseArgs<'a> = (
    &'a [usize],
    &'a [Xyxy],
    &'a [Xyxy],
    &'a [f32],
    &'a [u32],
    Option<&'a [u32]>,
    f32,
    Option<&'a dyn Fn(usize) -> f32>,
    Option<&'a dyn Fn(usize) -> f32>,
);

fn dfl_repulse_scores_impl(
    (kept, boxes, repulse_boxes, scores, classes, owner, nms_iou, entropy, stride): RepulseArgs<'_>,
    rule: ScoreRule,
) -> Vec<f32> {
    dfl_repulse_scores_with(
        kept,
        boxes,
        repulse_boxes,
        scores,
        classes,
        owner,
        nms_iou,
        entropy,
        stride,
        rule,
        None,
        None::<fn(usize) -> f32>,
    )
}

/// Accumulate DFL-Repulse/Loop prior logit `z[kp]` (in exact `f64` order) and, when `rank_stats` is `Some`,
/// the eight `ClusterStats` fields for `ScoreRule::DflRank` in one pass over the kept box's exclusive cluster.
#[allow(clippy::too_many_arguments)]
#[inline]
fn accumulate_cluster_prior<E, S>(
    k: usize,
    boxes: &[Xyxy],
    fused_box: &Xyxy,
    scores: &[f32],
    entropy: Option<&E>,
    stride: Option<&S>,
    visit: impl FnOnce(&mut dyn FnMut(usize, f64)),
    mut rank_stats: Option<&mut rank::ClusterStats>,
) -> f64
where
    E: Fn(usize) -> f32,
    S: Fn(usize) -> f32,
{
    let s_f32 = scores[k];
    let s = s_f32 as f64;
    let st_k = stride.map_or(0.0, |f| f(k));
    let (sq, st_k_valid) = (s * s.sqrt(), st_k.is_finite() && st_k > 0.0);
    let (mut mass_q, mut ent_sum, mut ent_mass, mut cross_mass, mut stride_mass) =
        (0f64, 0f64, 0f64, 0f64, 0f64);

    let rank_eligible = if rank_stats.is_some()
        && let (Some(ent_fn), Some(_)) = (entropy, stride)
    {
        let h_k = ent_fn(k);
        s_f32 > 0. && s_f32 <= 1. && h_k.is_finite() && h_k >= 0. && st_k_valid && rank::usable(fused_box)
    } else {
        false
    };
    let fused_area = if rank_eligible { fused_box.area() } else { 0.0 };
    if let Some(cs) = rank_stats.as_deref_mut() {
        cs.valid = rank_eligible;
    }

    let mut step = |j: usize, sj: f64| {
        mass_q += sj * sj.sqrt();
        let h_j = entropy.map(|f| f(j));
        if let Some(h) = h_j {
            let h64 = h as f64;
            if h64.is_finite() && h64 >= 0.0 {
                ent_sum += sj * h64;
                ent_mass += sj;
            }
        }
        let st_j = stride.map(|f| f(j));
        if let Some(st) = st_j
            && st.is_finite()
            && st > 0.0
        {
            if st_k_valid && st != st_k {
                cross_mass += sj;
            }
            stride_mass += sj;
        }
        if rank_eligible
            && let Some(cs) = rank_stats.as_deref_mut()
            && let (Some(uncertainty), Some(st)) = (h_j, st_j)
        {
            if !(st > 0. && st.is_finite() && uncertainty >= 0. && uncertainty.is_finite()) {
                cs.valid = false;
            } else {
                let r = sj as f32 / s_f32;
                cs.mass += r;
                cs.power += r * r.sqrt();
                cs.square += r * r;
                cs.entropy += r * uncertainty;
                if st != st_k {
                    cs.other += r;
                    cs.octave += r * (st / st_k).log2();
                }
                cs.scatter += r * (1. - overlap(fused_box, fused_area, &boxes[j]));
            }
        }
    };
    visit(&mut step);

    let ratio = if sq > 0.0 { (mass_q / sq).clamp(1.0, ELC_CAP) } else { 1.0 };
    let mut zk = logit_clamped(s) + DFL_REPULSE_ALPHA * (ratio / DFL_REPULSE_R_REF).ln();
    if ent_mass > 0.0 {
        zk -= DFL_REPULSE_BETA * (ent_sum / ent_mass - DFL_REPULSE_ENT_REF);
    }
    if st_k_valid && stride_mass > 0.0 {
        zk += DFL_REPULSE_STRIDE_W * (cross_mass / stride_mass);
    }
    zk
}

/// Finish class-grouped feedback/repulsion and optional `DflRank` readout from precomputed `z`, `valid`, and `stats`.
#[allow(clippy::too_many_arguments)]
fn finish_repulse_scores<E, S>(
    kept: &[usize],
    boxes: &[Xyxy],
    repulse_boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    valid: &[bool],
    mut z: Vec<f64>,
    stats: Option<&[rank::ClusterStats]>,
    entropy: Option<E>,
    stride: Option<S>,
    rule: ScoreRule,
    rank_table: Option<&LoadedRankTable>,
    iou_features: Option<&[[f32; 2]]>,
) -> Vec<f32>
where
    E: Fn(usize) -> f32,
    S: Fn(usize) -> f32,
{
    let n_kept = kept.len();
    if n_kept > 1 {
        let mut order: Vec<usize> =
            (0..n_kept).filter(|&kp| valid[kp] && repulse_boxes[kp].is_finite()).collect();
        order.sort_by_key(|&kp| classes[kept[kp]]);
        let mut feedback = feedback::Feedback::default();
        for grp in order.chunk_by(|&a, &b| classes[kept[a]] == classes[kept[b]]) {
            if grp.len() <= 1 {
                continue;
            }
            match rule {
                ScoreRule::DflLoop | ScoreRule::DflRank => feedback.update(grp, repulse_boxes, &mut z),
                ScoreRule::DflRepulse => {
                    repulse_group(grp, repulse_boxes, &mut z, DFL_REPULSE_GAMMA, 0.0, false)
                }
                ScoreRule::DflCgr | ScoreRule::DflCgrDiou => repulse_group(
                    grp,
                    repulse_boxes,
                    &mut z,
                    DFL_CGR_GAMMA,
                    DFL_CGR_PSI,
                    rule == ScoreRule::DflCgrDiou,
                ),
                _ => unreachable!("not a DFL repulsion rule"),
            }
        }
    }

    let mut probabilities: Vec<_> = (0..n_kept)
        .map(|kp| if valid[kp] { branch_safe_sigmoid(z[kp]) as f32 } else { scores[kept[kp]] })
        .collect();
    if rule == ScoreRule::DflRank
        && let (Some(stats), Some(ent_fn), Some(st_fn)) = (stats, entropy, stride)
    {
        rank::refine_precomputed(
            kept,
            boxes,
            repulse_boxes,
            scores,
            classes,
            stats,
            ent_fn,
            st_fn,
            rank_table,
            iou_features,
            &mut probabilities,
        );
    }
    probabilities
}

/// Generic (vtable-free) DFL-Repulse / CGR / Loop / Rank scorer merging Pass 2 and Pass 3 into one cluster scan.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dfl_repulse_scores_with<E, S, I>(
    kept: &[usize],
    boxes: &[Xyxy],
    repulse_boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    owner: Option<&[u32]>,
    nms_iou: f32,
    entropy: Option<E>,
    stride: Option<S>,
    rule: ScoreRule,
    rank_table: Option<&LoadedRankTable>,
    iou_logits: Option<I>,
) -> Vec<f32>
where
    E: Fn(usize) -> f32,
    S: Fn(usize) -> f32,
    I: Fn(usize) -> f32,
{
    assert_eq!(repulse_boxes.len(), kept.len(), "dfl_repulse_scores: repulse_boxes length mismatch");
    assert_eq!(scores.len(), boxes.len(), "dfl_repulse_scores: boxes/scores length mismatch");
    assert_eq!(classes.len(), boxes.len(), "dfl_repulse_scores: boxes/classes length mismatch");
    let owners =
        resolve_owners("dfl_repulse_scores", kept, boxes, scores, classes, false, owner, nms_iou, true);
    let grouped = Members::new(kept, classes, false, &owners);
    let n_kept = kept.len();
    let want_rank = rule == ScoreRule::DflRank && entropy.is_some() && stride.is_some();
    let iou_features = (want_rank && rank_table.is_some_and(LoadedRankTable::is_iou_aware))
        .then(|| iou_logits.map(|f| rank::collect_cluster_iou_features(kept, &grouped, f)))
        .flatten();
    let (mut z, mut valid) = (vec![0.0f64; n_kept], vec![false; n_kept]);
    let mut stats = want_rank.then(|| vec![rank::ClusterStats::default(); n_kept]);
    for (kp, &k) in kept.iter().enumerate() {
        if !scores[k].is_finite() || scores[k] <= 0.0 {
            continue;
        }
        valid[kp] = true;
        z[kp] = accumulate_cluster_prior(
            k,
            boxes,
            &repulse_boxes[kp],
            scores,
            entropy.as_ref(),
            stride.as_ref(),
            |step| for_exclusive_members(kp, k, boxes, scores, &grouped, step),
            stats.as_mut().map(|v| &mut v[kp]),
        );
    }
    finish_repulse_scores(
        kept,
        boxes,
        repulse_boxes,
        scores,
        classes,
        &valid,
        z,
        stats.as_deref(),
        entropy,
        stride,
        rule,
        rank_table,
        iou_features.as_deref(),
    )
}

/// Fused single-`Members` SEBF box fusion + `ScoreRule::DflRank` scoring (non-agnostic hard NMS fast path).
/// Shares one `Members` table, avoids the redundant `repulse` box copy, uses concrete closures (no `&dyn Fn`),
/// and reuses SEBF's cluster member list for both `z[kp]` and `ClusterStats[kp]` when `fusion_iou == ELC_IOU`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fuse_sebf_and_dfl_rank<P, E, S, I>(
    kept: &[usize],
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    fusion_iou: f32,
    owner: Option<&[u32]>,
    nms_iou: f32,
    precision: Option<P>,
    entropy: Option<E>,
    stride: Option<S>,
    rank_table: Option<&LoadedRankTable>,
    iou_logits: Option<I>,
) -> (Vec<Xyxy>, Vec<f32>)
where
    P: Fn(usize) -> [f32; 4],
    E: Fn(usize) -> f32,
    S: Fn(usize) -> f32,
    I: Fn(usize) -> f32,
{
    let owners = resolve_owners("fuse_boxes_sebf", kept, boxes, scores, classes, false, owner, nms_iou, true);
    let grouped = Members::new(kept, classes, false, &owners);
    let n_kept = kept.len();
    let want_rank = entropy.is_some() && stride.is_some();
    let iou_features = (want_rank && rank_table.is_some_and(LoadedRankTable::is_iou_aware))
        .then(|| iou_logits.map(|f| rank::collect_cluster_iou_features(kept, &grouped, f)))
        .flatten();
    let reuse_members = fusion_iou == ELC_IOU;
    let mut fused = Vec::with_capacity(n_kept);
    let (mut z, mut valid) = (vec![0.0f64; n_kept], vec![false; n_kept]);
    let mut stats = want_rank.then(|| vec![rank::ClusterStats::default(); n_kept]);
    let mut members: Vec<(usize, f32, [f32; 4])> = Vec::new();
    for (kp, &k) in kept.iter().enumerate() {
        let fused_box =
            sebf_one_box(kp, k, boxes, scores, fusion_iou, &grouped, precision.as_ref(), &mut members);
        fused.push(fused_box);
        if !scores[k].is_finite() || scores[k] <= 0.0 {
            continue;
        }
        valid[kp] = true;
        z[kp] = accumulate_cluster_prior(
            k,
            boxes,
            &fused_box,
            scores,
            entropy.as_ref(),
            stride.as_ref(),
            |step| {
                if reuse_members && boxes[k].is_finite() {
                    for &(j, _, _) in &members {
                        step(j, scores[j] as f64);
                    }
                } else {
                    for_exclusive_members(kp, k, boxes, scores, &grouped, step);
                }
            },
            stats.as_mut().map(|v| &mut v[kp]),
        );
    }
    let probabilities = finish_repulse_scores(
        kept,
        boxes,
        &fused,
        scores,
        classes,
        &valid,
        z,
        stats.as_deref(),
        entropy,
        stride,
        ScoreRule::DflRank,
        rank_table,
        iou_features.as_deref(),
    );
    (fused, probabilities)
}

/// Greedy repulsion visits one winner at a time. A block keeps its best
/// active position until that position is removed or its score changes.
fn repulse_group(group: &[usize], boxes: &[Xyxy], z: &mut [f64], gamma: f64, psi: f64, use_diou: bool) {
    const DIRTY: usize = usize::MAX;
    let m = group.len();
    let masks = (m >= 96).then(|| Bands::new(group, boxes, 0.));
    let mut active: Vec<_> = group.chunks(64).map(|slice| (u64::MAX >> (64 - slice.len()), DIRTY)).collect();
    let better = |i: usize, j: usize, z: &[f64]| {
        j == DIRTY || z[group[i]].total_cmp(&z[group[j]]).then(j.cmp(&i)).is_gt()
    };
    for _ in 1..m {
        let mut winner = DIRTY;
        for (word, &mut (mut bits, ref mut leader)) in active.iter_mut().enumerate() {
            if bits == 0 {
                continue;
            }
            if *leader == DIRTY {
                while bits != 0 {
                    let pos = 64 * word + bits.trailing_zeros() as usize;
                    if better(pos, *leader, z) {
                        *leader = pos;
                    }
                    bits &= bits - 1;
                }
            }
            if better(*leader, winner, z) {
                winner = *leader;
            }
        }
        active[winner / 64].0 &= !(1 << (winner % 64));
        active[winner / 64].1 = DIRTY;
        let best = group[winner];
        let gate = if psi > 0.0 { branch_safe_sigmoid(z[best]).powf(psi) } else { 1.0 };
        let (bb, ba) = (boxes[best], boxes[best].area());
        let inside = masks.as_ref().map(|grid| grid.query(bb));
        for (word, (active, leader)) in active.iter_mut().enumerate() {
            let mut bits = *active & inside.as_ref().map_or(u64::MAX, |mask| mask(word));
            while bits != 0 {
                let pos = word * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let kp = group[pos];
                let cb = &boxes[kp];
                if bb.x2 <= cb.x1 || cb.x2 <= bb.x1 || bb.y2 <= cb.y1 || cb.y2 <= bb.y1 {
                    continue;
                }
                let o = if use_diou { diou_pos(&bb, ba, cb) } else { overlap(&bb, ba, cb) as f64 };
                if o > 0.0 {
                    let o2 = o * o;
                    z[kp] += gamma * (1.0 - gate * (o2 * o2)).max(DFL_REPULSE_FLOOR).ln();
                    // A penalty cannot raise another box above an unchanged leader.
                    if *leader == pos {
                        *leader = DIRTY;
                    }
                }
            }
        }
    }
}

/// How kept boxes are refined from their NMS cluster.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BoxFusion {
    /// Unchanged NMS boxes (default).
    #[default]
    None,
    /// Score-weighted box voting.
    Vote,
    /// DFL evidence fusion: score times per-side precision.
    Dfl,
    /// Student-t Exclusive Box Fusion ([`fuse_boxes_sebf`], docs/MODEL.md §9.4).
    Sebf,
    /// Exact closed-form 2-Wasserstein Gaussian Box Barycenter Fusion ([`fuse_boxes_w2`]).
    W2,
}

impl BoxFusion {
    /// CLI/JSON name (`none`, `vote`, `dfl`, `sebf`, `w2`).
    pub fn as_str(self) -> &'static str {
        match self {
            BoxFusion::None => "none",
            BoxFusion::Vote => "vote",
            BoxFusion::Dfl => "dfl",
            BoxFusion::Sebf => "sebf",
            BoxFusion::W2 => "w2",
        }
    }

    /// Whether this fusion rule uses per-side DFL precisions.
    #[inline]
    pub fn wants_side_precision(self) -> bool {
        matches!(self, BoxFusion::Dfl | BoxFusion::Sebf | BoxFusion::W2)
    }

    /// Whether this fusion rule uses exclusive NMS suppressor ownership.
    #[inline]
    pub fn wants_owner(self) -> bool {
        matches!(self, BoxFusion::Sebf | BoxFusion::W2)
    }
}

#[allow(clippy::too_many_arguments)]
fn sebf_one_box<P>(
    kp: usize,
    k: usize,
    boxes: &[Xyxy],
    scores: &[f32],
    iou: f32,
    grouped: &Members,
    precision: Option<&P>,
    members: &mut Vec<(usize, f32, [f32; 4])>,
) -> Xyxy
where
    P: Fn(usize) -> [f32; 4],
{
    let b = boxes[k];
    if !b.is_finite() {
        return b;
    }
    let ba = b.area();
    members.clear();
    grouped.for_each(kp, k, |j| {
        if !scores[j].is_finite() || scores[j] <= 0.0 {
            return;
        }
        if j == k {
            members.push((j, 1.0, precision.map_or([1.0; 4], |f| f(j))));
        } else if boxes[j].is_finite() {
            let o = overlap(&b, ba, &boxes[j]);
            if !o.is_nan() && o >= iou {
                members.push((j, o, precision.map_or([1.0; 4], |f| f(j))));
            }
        }
    });
    if members.len() <= 1 {
        return b;
    }
    fn weighted_avg(
        members: &[(usize, f32, [f32; 4])],
        boxes: &[Xyxy],
        fallback: [f64; 4],
        mut weights: impl FnMut(usize, f32, [f32; 4], [f32; 4]) -> [f64; 4],
    ) -> [f64; 4] {
        let (mut acc, mut sum) = ([0f64; 4], [0f64; 4]);
        for &(j, o0, p) in members {
            let x = boxes[j].to_array();
            for (e, wt) in weights(j, o0, p, x).into_iter().enumerate() {
                if wt > 0.0 {
                    acc[e] += wt * x[e] as f64;
                    sum[e] += wt;
                }
            }
        }
        std::array::from_fn(|e| if sum[e] > 0.0 { acc[e] / sum[e] } else { fallback[e] })
    }
    let b1 = weighted_avg(members, boxes, b.to_array().map(|v| v as f64), |j, o0, p, _| {
        let o2 = (o0 as f64) * (o0 as f64);
        let base = scores[j] as f64 * (o2 * o2);
        p.map(|pe| {
            let pe = pe as f64;
            if pe.is_finite() && pe > 0.0 { base * pe } else { 0.0 }
        })
    });
    if !(b1[2] >= b1[0] && b1[3] >= b1[1]) {
        return b;
    }
    let b1_xyxy = Xyxy::from_array(b1.map(|v| v as f32));
    let b1_area = b1_xyxy.area();
    let (cw, ch) = (SEBF_C_REL * (b1[2] - b1[0]).max(1.0), SEBF_C_REL * (b1[3] - b1[1]).max(1.0));
    let c2 = [cw * cw, ch * ch, cw * cw, ch * ch];
    let has_prec = precision.is_some();
    let b2 = weighted_avg(members, boxes, b1, |j, _, p, x| {
        let o1 = if j == k { 1.0 } else { overlap(&b1_xyxy, b1_area, &boxes[j]) as f64 };
        let o1_2 = o1 * o1;
        let base = scores[j] as f64 * (o1_2 * o1_2);
        std::array::from_fn(|e| {
            let pe = p[e] as f64;
            if !pe.is_finite() || pe <= 0.0 {
                return 0.0;
            }
            let v_tilde = if has_prec { (1.0 / pe).max(c2[e]) } else { c2[e] };
            let diff = x[e] as f64 - b1[e];
            base * pe * ((SEBF_NU + 1.0) / (SEBF_NU + (diff * diff) / v_tilde))
        })
    });
    if b2[2] >= b2[0] && b2[3] >= b2[1] { Xyxy::from_array(b2.map(|v| v as f32)) } else { b1_xyxy }
}

/// Student-t Exclusive Box Fusion (`BoxFusion::Sebf`, docs/MODEL.md §9.4).
#[allow(clippy::too_many_arguments)]
pub fn fuse_boxes_sebf(
    kept: &[usize],
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    agnostic: bool,
    iou: f32,
    owner: Option<&[u32]>,
    nms_iou: f32,
    precision: Option<&dyn Fn(usize) -> [f32; 4]>,
) -> Vec<Xyxy> {
    let owners =
        resolve_owners("fuse_boxes_sebf", kept, boxes, scores, classes, agnostic, owner, nms_iou, false);
    let grouped = Members::new(kept, classes, agnostic, &owners);
    let mut members: Vec<(usize, f32, [f32; 4])> = Vec::new();
    kept.iter()
        .enumerate()
        .map(|(kp, &k)| sebf_one_box(kp, k, boxes, scores, iou, &grouped, precision.as_ref(), &mut members))
        .collect()
}

/// Fused boxes of `kept`: member `j` weighs `scores[j] · precision(j)[side]` (`precision = None` is box voting).
pub fn fuse_boxes(
    kept: &[usize],
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    agnostic: bool,
    iou: f32,
    precision: Option<&dyn Fn(usize) -> [f32; 4]>,
) -> Vec<Xyxy> {
    let mut buckets = Buckets::new(kept, boxes, classes, agnostic, iou);
    kept.iter()
        .map(|&k| {
            let (b, ba) = (boxes[k], boxes[k].area());
            let (mut acc, mut sum) = ([0f64; 4], [0f64; 4]);
            for &j in buckets.of(k) {
                let o = overlap(&b, ba, &boxes[j]);
                if o.is_nan() || o < iou {
                    continue;
                }
                let (s, p, x) = (scores[j] as f64, precision.map_or([1.0; 4], |f| f(j)), boxes[j].to_array());
                for e in 0..4 {
                    let wt = s * p[e] as f64;
                    if wt.is_finite() && wt > 0.0 && x[e].is_finite() {
                        acc[e] += wt * x[e] as f64;
                        sum[e] += wt;
                    }
                }
            }
            let old = b.to_array();
            let e = |i: usize| {
                if sum[i] > 0.0 && sum[i].is_finite() && acc[i].is_finite() {
                    (acc[i] / sum[i]) as f32
                } else {
                    old[i]
                }
            };
            Xyxy::new(e(0), e(1), e(2), e(3))
        })
        .collect()
}

#[cfg(test)]
mod tests;
