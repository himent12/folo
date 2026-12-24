//! Opt-in `LazyAlignHead` localization-quality (`iou_out`) training loss and inference score fusion.
//!
//! - [`iou_quality_loss`]: supervises `iou_raw [B, 1, A]` on foreground anchors with BCE-with-logits against the
//!   detached predicted-vs-ground-truth plain IoU, weighted by `asg.score` and normalized by `target_score_sum`
//!   (scaled by `B * gain` to match `detection_loss`).
//! - [`fuse_cls_iou_scores`]: fuses per-anchor class probabilities `p_cls` with `p_iou = sigmoid(iou_logit)` via
//!   `p_cls^(1 - alpha) * p_iou^alpha` (geometric mean at [`DEFAULT_IOU_FUSION_ALPHA`] = `0.5`).

use folo_core::{DType, Error, Result, Tensor, no_grad};

use crate::decode::Anchors;
use crate::loss::BatchAssignment;

const OP: &str = "iou_quality_loss";

/// Default localization-quality fusion exponent `alpha = 0.5` (geometric mean `sqrt(p_cls * p_iou)`).
pub const DEFAULT_IOU_FUSION_ALPHA: f32 = 0.5;

fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidArgument { op: OP, msg: msg.into() }
}

fn as_f32(t: &Tensor) -> Result<Tensor> {
    if t.dtype() == DType::F32 { Ok(t.clone()) } else { t.to_dtype(DType::F32) }
}

/// Differentiable BCE-with-logits loss for `LazyAlignHead`'s opt-in `iou_out` branch (`[B, 1, A]`).
///
/// On every foreground anchor `k` in `asg`, decodes the predicted box from `box_raw` under `no_grad()`,
/// computes its detached plain IoU with `asg.target[k]` in `[0, 1]`, and forms:
///
/// ```text
/// L_iou = B * gain * sum_fg(t_k * BCEWithLogits(iou_raw_k, detach(IoU_k))) / max(sum_fg t_k, 1.0)
/// ```
///
/// When `asg.num_fg() == 0` or `gain == 0.0`, returns a scalar zero connected to `iou_raw` on the same device
/// so `backward()` runs cleanly with zero gradients.
pub fn iou_quality_loss(
    iou_raw: &Tensor,
    box_raw: &Tensor,
    anchors: &Anchors,
    asg: &BatchAssignment,
    reg_max: usize,
    gain: f32,
) -> Result<Tensor> {
    macro_rules! check {
        ($cond:expr, $($msg:tt)+) => {
            if !($cond) {
                return Err(invalid(format!($($msg)+)));
            }
        };
    }
    check!(gain.is_finite() && gain >= 0.0, "gain must be finite and >= 0, got {gain}");
    check!(reg_max >= 2, "reg_max must be at least 2, got {reg_max}");
    let (b, c_iou, a) =
        iou_raw.dims3().map_err(|_| invalid(format!("iou_raw {:?} must be [B, 1, A]", iou_raw.dims())))?;
    check!(c_iou == 1, "iou_raw {:?} must have 1 channel", iou_raw.dims());
    let (b2, c_box, a2) = box_raw
        .dims3()
        .map_err(|_| invalid(format!("box_raw {:?} must be [B, 4 * reg_max, A]", box_raw.dims())))?;
    check!(
        (b2, a2) == (b, a) && c_box == 4 * reg_max,
        "box_raw {:?} does not match iou_raw [{b}, 1, {a}] with reg_max {reg_max}",
        box_raw.dims()
    );
    check!(
        anchors.points.len() == a && anchors.strides.len() == a,
        "anchors (points {}, strides {}) do not match A = {a}",
        anchors.points.len(),
        anchors.strides.len()
    );
    check!(
        asg.batch == b && asg.num_anchors == a,
        "assignment ({}, {}) does not match batch {b}, anchors {a}",
        asg.batch,
        asg.num_anchors
    );
    check!(iou_raw.device() == box_raw.device(), "iou_raw and box_raw must be on the same device");

    let (dev, iou_f32, n_fg) = (iou_raw.device(), as_f32(iou_raw)?, asg.num_fg());
    check!(
        asg.image.len() == n_fg && asg.target.len() == n_fg && asg.score.len() == n_fg,
        "assignment foreground arrays have inconsistent lengths"
    );
    if n_fg == 0 || gain == 0.0 {
        // Graph-connected zero without reducing `iou_f32` values so NaN/Inf logits cannot poison a disabled loss.
        let out = Tensor::zeros_with([], DType::F32, dev)?;
        let shape = iou_f32.shape().clone();
        return Tensor::custom_op("iou_quality_zero", &[&iou_f32], out, move |_| {
            Ok(vec![Some(Tensor::zeros_with(&shape, DType::F32, dev)?)])
        });
    }

    let box_total = b.checked_mul(c_box).and_then(|v| v.checked_mul(a));
    let flat_box_ok = box_total.is_some_and(|n| n <= u32::MAX as usize);
    let mut idx_buf = Vec::with_capacity(if flat_box_ok { n_fg * (1 + c_box) } else { n_fg });
    // Single packed F32 upload in contiguous SoA layout:
    // `[px, py, gt_x1, gt_y1, gt_x2, gt_y2, area_gt, weight]` (8 * n_fg) + `bins` (reg_max).
    let mut packed = vec![0.0f32; 8 * n_fg + reg_max];
    for k in 0..n_fg {
        let img = asg.image[k] as usize;
        let an = asg.anchor[k] as usize;
        if img >= b || an >= a {
            return Err(invalid(format!(
                "assignment entry {k}: (image {img}, anchor {an}) out of bounds ({b}, {a})"
            )));
        }
        let s = anchors.strides[an];
        if !s.is_finite() || s <= 0.0 {
            return Err(invalid(format!("anchor {an} has invalid stride {s} (must be finite and > 0)")));
        }
        idx_buf.push((img * a + an) as u32);
        let [px, py] = anchors.points[an];
        let gt = asg.target[k];
        let (gx1, gy1, gx2, gy2) = (gt.x1 / s, gt.y1 / s, gt.x2 / s, gt.y2 / s);
        let vals = [px, py, gx1, gy1, gx2, gy2, (gx2 - gx1).max(0.0) * (gy2 - gy1).max(0.0), asg.score[k]];
        vals.into_iter().enumerate().for_each(|(row, v)| packed[row * n_fg + k] = v);
    }
    for r in 0..reg_max {
        packed[8 * n_fg + r] = r as f32;
    }
    if flat_box_ok {
        // Gather `[4, n_fg, reg_max]` directly from `[B, 4 * reg_max, A]` without transposing the full tensor.
        for side in 0..4 {
            for k in 0..n_fg {
                let img = asg.image[k] as usize;
                let an = asg.anchor[k] as usize;
                let base = img * c_box * a + side * reg_max * a + an;
                for r in 0..reg_max {
                    idx_buf.push((base + r * a) as u32);
                }
            }
        }
    }

    let idx_len = idx_buf.len();
    let all_idx = Tensor::from_vec(idx_buf, [idx_len])?.to_device(dev)?;
    let packed_t = Tensor::from_vec(packed, [8 * n_fg + reg_max])?.to_device(dev)?;
    let iou_idx = all_idx.narrow(0, 0, n_fg)?;
    let iou_logits = iou_f32.reshape([b * a])?.index_select(0, &iou_idx)?;

    // Detached predicted-vs-GT plain IoU in grid units (device-agnostic, zero host sync).
    let target_iou = {
        let _g = no_grad();
        let bins = packed_t.narrow(0, 8 * n_fg, reg_max)?.reshape([1, 1, reg_max])?;
        let ltrb = if flat_box_ok {
            let box_idx = all_idx.narrow(0, n_fg, n_fg * c_box)?;
            let gathered = box_raw
                .contiguous()?
                .reshape([b * c_box * a])?
                .index_select(0, &box_idx)?
                .reshape([4, n_fg, reg_max])?;
            let fg_box = as_f32(&gathered)?;
            fg_box.softmax(-1)?.mul(&bins)?.sum(2, false)? // [4, n_fg]
        } else {
            let fg_box = as_f32(box_raw)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape([b * a, c_box])?
                .index_select(0, &iou_idx)?
                .reshape([n_fg, 4, reg_max])?;
            fg_box.softmax(-1)?.mul(&bins)?.sum(2, false)?.transpose(0, 1)?.contiguous()?
        };
        let row = |r: usize| packed_t.narrow(0, r * n_fg, n_fg);
        let side = |s: usize| ltrb.narrow(0, s, 1)?.squeeze(0);
        let (px, py) = (row(0)?, row(1)?);
        let (gt_x1, gt_y1, gt_x2, gt_y2, area_gt) = (row(2)?, row(3)?, row(4)?, row(5)?, row(6)?);
        let (pd_x1, pd_y1) = (px.sub(&side(0)?)?, py.sub(&side(1)?)?);
        let (pd_x2, pd_y2) = (px.add(&side(2)?)?, py.add(&side(3)?)?);
        let iw = pd_x2.minimum(&gt_x2)?.sub(&pd_x1.maximum(&gt_x1)?)?.relu()?;
        let ih = pd_y2.minimum(&gt_y2)?.sub(&pd_y1.maximum(&gt_y1)?)?.relu()?;
        let inter = iw.mul(&ih)?;
        let area_pd = pd_x2.sub(&pd_x1)?.relu()?.mul(&pd_y2.sub(&pd_y1)?.relu()?)?;
        let union = area_pd.add(&area_gt)?.sub(&inter)?.relu()?.add_scalar(1e-7)?;
        inter.div(&union)?.clamp(0.0, 1.0)?
    };

    // Numerically stable BCEWithLogits(z, t) = softplus(z) - z * t.
    let bce = iou_logits.softplus()?.sub(&iou_logits.mul(&target_iou)?)?;
    let weights = packed_t.narrow(0, 7 * n_fg, n_fg)?;
    let tss = asg.target_score_sum().max(1.0) as f32;
    bce.mul(&weights)?.sum_all()?.mul_scalar((b as f32) * gain / tss)
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline(always)]
fn clamp01(s: f32) -> f32 {
    if s.is_nan() { f32::NAN } else { s.clamp(0.0, 1.0) }
}

/// Fuse a single class probability `p_cls` with a raw localization-quality logit `iou_logit` using
/// the exact formula of [`fuse_cls_iou_scores`], returning `(fused_score, p_iou)`.
#[inline]
pub(crate) fn fuse_one_cls_iou(p_cls: f32, iou_logit: f32, alpha: f32) -> (f32, f32) {
    let p_iou = sigmoid_f32(iou_logit);
    if alpha == 0.0 {
        return (p_cls, p_iou);
    }
    let s = clamp01(p_cls);
    let fused = if alpha == 1.0 {
        p_iou
    } else if alpha == 0.5 {
        (s * p_iou).sqrt()
    } else {
        s.powf(1.0 - alpha) * p_iou.powf(alpha)
    };
    (fused, p_iou)
}

/// Calibrate a post-rescoring probability `p_rank` (e.g. from `DFL-Rank` or `DFL-Loop` evaluated on
/// unshifted `p_cls`) in logit space using the winning anchor's raw `iou_logit`:
///
/// ```text
/// z' = logit(p_rank) + beta * (logit(sigmoid(iou_logit)) - logit(p_cls))
/// s' = sigmoid(z')
/// ```
///
/// Leaves `p_rank` unchanged when `beta == 0.0` or any input is non-finite / out of `(0, 1)`.
#[inline]
pub fn blend_rank_iou_score(p_rank: f32, p_cls: f32, iou_logit: f32, beta: f32) -> f32 {
    if !(beta.is_finite()
        && beta > 0.0
        && p_rank.is_finite()
        && p_cls.is_finite()
        && iou_logit.is_finite()
        && p_rank > 0.0
        && p_rank < 1.0
        && p_cls > 0.0
        && p_cls < 1.0)
    {
        return p_rank;
    }
    const EPS: f64 = 1e-6;
    let logit = |p: f64| {
        let q = p.clamp(EPS, 1.0 - EPS);
        (q / (1.0 - q)).ln()
    };
    let p_iou = f64::from(sigmoid_f32(iou_logit));
    let z = logit(f64::from(p_rank)) + f64::from(beta) * (logit(p_iou) - logit(f64::from(p_cls)));
    let s = if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    };
    s as f32
}

/// Conservative pre-fusion class probability threshold such that every anchor whose fused score
/// `p_cls^(1 - alpha) * sigmoid(iou_logit)^alpha` can exceed `cand_conf` satisfies `p_cls > pre_conf`.
///
/// Since `sigmoid(iou_logit) <= 1.0`, `p_cls^(1 - alpha) * p_iou^alpha > cand_conf` requires
/// `p_cls > cand_conf^(1 / (1 - alpha))` (with a small downward rounding guard).
#[inline]
pub(super) fn iou_pre_conf(cand_conf: f32, alpha: f32) -> f32 {
    if !cand_conf.is_finite() || cand_conf <= 0.0 || cand_conf >= 1.0 || alpha <= 0.0 {
        return cand_conf;
    }
    if alpha >= 1.0 {
        return -f32::MIN_POSITIVE;
    }
    let bound = (f64::from(cand_conf)).powf(1.0 / (1.0 - f64::from(alpha))) as f32;
    (bound * (1.0 - 1e-5)).min(bound.next_down()).max(0.0)
}

/// Fuse per-anchor class probabilities `cls_scores` (`[A, num_classes]`, row-major) with `LazyAlignHead`'s
/// raw IoU quality logits `iou_logits` (`[A]`) in place:
///
/// ```text
/// s'_{a, c} = clamp(s_{a, c}, 0, 1)^(1 - alpha) * sigmoid(iou_logits[a])^alpha
/// ```
///
/// - `alpha == 0.0`: exact no-op.
/// - `alpha == 0.5` ([`DEFAULT_IOU_FUSION_ALPHA`]): geometric mean `sqrt(p_cls * p_iou)`.
/// - `alpha == 1.0`: pure localization quality `p_iou`.
///
/// # Panics
/// If `alpha` is not finite or not in `0..=1`, `num_classes == 0`, or
/// `cls_scores.len() != iou_logits.len() * num_classes`.
pub fn fuse_cls_iou_scores(cls_scores: &mut [f32], iou_logits: &[f32], num_classes: usize, alpha: f32) {
    assert!(
        alpha.is_finite() && (0.0..=1.0).contains(&alpha),
        "fuse_cls_iou_scores: alpha must be in 0..=1, got {alpha}"
    );
    assert!(num_classes > 0, "fuse_cls_iou_scores: num_classes must be positive");
    assert_eq!(
        cls_scores.len(),
        iou_logits.len() * num_classes,
        "fuse_cls_iou_scores: cls_scores length {} != {} * {}",
        cls_scores.len(),
        iou_logits.len(),
        num_classes
    );
    if alpha == 0.0 {
        return;
    }
    let cls_exp = 1.0 - alpha;
    for (row, &z) in cls_scores.chunks_exact_mut(num_classes).zip(iou_logits) {
        let p_iou = sigmoid_f32(z);
        if alpha == 1.0 {
            row.fill(p_iou);
        } else if alpha == 0.5 {
            row.iter_mut().for_each(|s| *s = (clamp01(*s) * p_iou).sqrt());
        } else {
            let iou_fac = p_iou.powf(alpha);
            row.iter_mut().for_each(|s| *s = clamp01(*s).powf(cls_exp) * iou_fac);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::Xyxy;
    use crate::decode::make_anchors;
    use folo_core::rng::Rng;
    use folo_core::testing::{GradCheck, grad_check_with};

    fn scalar_reference_iou_quality_loss(
        iou_raw: &[f32],
        box_raw: &[f32],
        anchors: &Anchors,
        asg: &BatchAssignment,
        reg_max: usize,
        gain: f32,
    ) -> (f32, Vec<f32>) {
        let (b, a) = (asg.batch, asg.num_anchors);
        let tss = asg.target_score_sum().max(1.0) as f32;
        let scale = (b as f32) * gain / tss;
        let mut total = 0.0f32;
        let mut grad = vec![0.0f32; b * a];
        for k in 0..asg.num_fg() {
            let (img, an) = (asg.image[k] as usize, asg.anchor[k] as usize);
            let s = anchors.strides[an];
            let [px, py] = anchors.points[an];
            let gt = asg.target[k];
            let (gx1, gy1, gx2, gy2) = (gt.x1 / s, gt.y1 / s, gt.x2 / s, gt.y2 / s);
            let mut ltrb = [0.0f32; 4];
            for side in 0..4 {
                let mut m = f32::NEG_INFINITY;
                for r in 0..reg_max {
                    m = m.max(box_raw[(img * 4 * reg_max + side * reg_max + r) * a + an]);
                }
                let mut z = 0.0f32;
                let mut e = 0.0f32;
                for r in 0..reg_max {
                    let p = (box_raw[(img * 4 * reg_max + side * reg_max + r) * a + an] - m).exp();
                    z += p;
                    e += p * r as f32;
                }
                ltrb[side] = e / z;
            }
            let (pd_x1, pd_y1, pd_x2, pd_y2) = (px - ltrb[0], py - ltrb[1], px + ltrb[2], py + ltrb[3]);
            let iw = (pd_x2.min(gx2) - pd_x1.max(gx1)).max(0.0);
            let ih = (pd_y2.min(gy2) - pd_y1.max(gy1)).max(0.0);
            let inter = iw * ih;
            let area_pd = (pd_x2 - pd_x1).max(0.0) * (pd_y2 - pd_y1).max(0.0);
            let area_gt = (gx2 - gx1).max(0.0) * (gy2 - gy1).max(0.0);
            let union = (area_pd + area_gt - inter).max(0.0) + 1e-7;
            let target_iou = (inter / union).clamp(0.0, 1.0);
            let z = iou_raw[img * a + an];
            let sp = if z > 0.0 { z + (-z).exp().ln_1p() } else { z.exp().ln_1p() };
            let w = asg.score[k];
            total += scale * w * (sp - z * target_iou);
            grad[img * a + an] += scale * w * (sigmoid_f32(z) - target_iou);
        }
        (total, grad)
    }

    #[test]
    fn iou_quality_loss_matches_scalar_reference_grad_check_and_gpu() {
        let anchors = make_anchors(64, 64, &[8, 16, 32], 0.5);
        let (b, a, rm) = (2, anchors.len(), 16);
        let mut rng = Rng::seed(505);
        let iou_t = Tensor::randn([b, 1, a], 0.0, 1.2, &mut rng);
        let box_t = Tensor::randn([b, 4 * rm, a], 0.0, 1.0, &mut rng);
        let asg = BatchAssignment {
            batch: b,
            num_anchors: a,
            num_classes: 3,
            image: vec![0, 0, 1, 1, 1],
            anchor: vec![3, 27, 10, 65, a as u32 - 1],
            label: vec![0, 1, 2, 0, 1],
            score: vec![0.8, 0.45, 0.9, 0.3, 0.65],
            target: vec![
                Xyxy::new(4.0, 4.0, 36.0, 32.0),
                Xyxy::new(10.0, 12.0, 48.0, 50.0),
                Xyxy::new(8.0, 6.0, 44.0, 40.0),
                Xyxy::new(0.0, 8.0, 56.0, 60.0),
                Xyxy::new(12.0, 16.0, 60.0, 62.0),
            ],
            inputs_finite: true,
        };
        let gain = 1.25f32;
        let (ref_val, ref_grad) = scalar_reference_iou_quality_loss(
            &iou_t.to_vec::<f32>().unwrap(),
            &box_t.to_vec::<f32>().unwrap(),
            &anchors,
            &asg,
            rm,
            gain,
        );

        let iou_leaf = iou_t.detach().requires_grad_();
        let loss = iou_quality_loss(&iou_leaf, &box_t, &anchors, &asg, rm, gain).unwrap();
        let val = loss.item::<f32>().unwrap();
        assert!((val - ref_val).abs() < 1e-5, "val={val} ref={ref_val}");
        let g = loss.backward().unwrap().get(&iou_leaf).unwrap().to_vec::<f32>().unwrap();
        let max_g = g.iter().zip(&ref_grad).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_g < 1e-6, "cpu grad diff={max_g}");

        grad_check_with(
            |v| iou_quality_loss(&v[0], &box_t, &anchors, &asg, rm, gain),
            std::slice::from_ref(&iou_t),
            &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 20, seed: 11 },
        )
        .unwrap();

        if let Ok(ctx) = folo_gpu::GpuContext::shared()
            && ctx.summary().device_type != "Cpu"
            && let Ok(dev) = folo_gpu::init()
        {
            let gi = iou_t.to_device(dev).unwrap().detach().requires_grad_();
            let gb = box_t.to_device(dev).unwrap();
            let gl = iou_quality_loss(&gi, &gb, &anchors, &asg, rm, gain).unwrap();
            let gval = gl.item::<f32>().unwrap();
            assert!((gval - ref_val).abs() < 1e-4, "gpu val={gval} ref={ref_val}");
            let gg = gl.backward().unwrap().get(&gi).unwrap().to_vec::<f32>().unwrap();
            let max_gg = gg.iter().zip(&ref_grad).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(max_gg < 1e-5, "gpu grad diff={max_gg}");

            if ctx.caps().shader_f16 {
                let gi16 = iou_t.to_device(dev).unwrap().detach().requires_grad_();
                let gb16 = box_t.to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
                let gl16 = iou_quality_loss(&gi16, &gb16, &anchors, &asg, rm, gain).unwrap();
                assert!((gl16.item::<f32>().unwrap() - ref_val).abs() < 2e-2);
            }
        }
    }

    #[test]
    fn iou_alpha_zero_matches_stripped_iou_head_bit_for_bit_and_validates_bounds() {
        use std::collections::HashMap;
        use std::sync::Arc;

        use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
        use folo_data::{Dataset, Image, Split};

        use crate::fusion::{BoxFusion, ScoreRule};
        use crate::model::v2::{FoloV2Config, FoloV2Model};
        use crate::nms::NmsConfig;
        use crate::predict::{PredictConfig, Predictor};
        use crate::val::{ValConfig, validate_v2};

        let mut cfg_iou = FoloV2Config::new("n", 2).unwrap();
        cfg_iou.iou_head = true;
        let mut with_iou = FoloV2Model::new(cfg_iou).unwrap();
        with_iou.set_imgsz(64);
        {
            let _g = no_grad();
            for (li, lv) in with_iou.head.levels.iter().enumerate() {
                if let Some(iou_out) = &lv.box_branch.iou_out
                    && let Some(bias) = &iou_out.bias
                {
                    let val = if li % 2 == 0 { 3.5f32 } else { -3.5f32 };
                    bias.copy_from(&Tensor::from_vec(vec![val], [1]).unwrap()).unwrap();
                }
            }
        }
        let mut cfg_stripped = FoloV2Config::new("n", 2).unwrap();
        cfg_stripped.iou_head = false;
        let mut stripped = FoloV2Model::new(cfg_stripped).unwrap();
        stripped.set_imgsz(64);
        {
            let _g = no_grad();
            let src: HashMap<String, Tensor> = with_iou.state().into_iter().collect();
            for (name, dst) in stripped.state() {
                if let Some(s) = src.get(&name) {
                    dst.copy_from(s).unwrap();
                }
            }
        }
        let with_iou_eval = with_iou.fused_eval_clone().unwrap();
        let stripped_eval = stripped.fused_eval_clone().unwrap();

        let mut rng = Rng::seed(77);
        let x = Tensor::randn([2, 3, 64, 64], 0.5, 0.25, &mut rng).clamp(0.0, 1.0).unwrap();
        let out_iou = {
            let _g = no_grad();
            with_iou_eval.forward(&x).unwrap()
        };
        let out_stripped = {
            let _g = no_grad();
            stripped_eval.forward(&x).unwrap()
        };

        // 1. HeadOutputV2::detections with iou_alpha = 0.0 matches stripped model bit-for-bit across NMS & DFL-Rank.
        for nms in [
            NmsConfig { conf: 0.05, max_det: 20, ..NmsConfig::val() },
            NmsConfig {
                conf: 0.05,
                iou: 0.78,
                max_det: 20,
                fusion: BoxFusion::Sebf,
                score: ScoreRule::DflRank,
                ..NmsConfig::val()
            },
        ] {
            let d_iou = out_iou.detections(&nms, 0.0).unwrap();
            let d_strip = out_stripped.detections(&nms, 0.0).unwrap();
            assert_eq!(d_iou.len(), d_strip.len());
            for (a, b) in d_iou.iter().zip(&d_strip) {
                assert_eq!(a.len(), b.len());
                for (da, db) in a.iter().zip(b) {
                    assert_eq!(da.class, db.class);
                    assert_eq!(da.score.to_bits(), db.score.to_bits());
                    assert_eq!(da.bbox, db.bbox);
                }
            }
        }

        // 2. 0.0 < iou_alpha <= 1.0 works on HeadOutputV2::decode_images / detections, and invalid values fail.
        let (_, scores_a0) = &out_iou.decode_images(0.0).unwrap()[0];
        let (_, scores_a5) = &out_iou.decode_images(0.5).unwrap()[0];
        let (_, scores_a1) = &out_iou.decode_images(1.0).unwrap()[0];
        let iou_vec = out_iou.iou_raw.as_ref().unwrap().to_vec::<f32>().unwrap();
        let a = out_iou.num_anchors();
        for j in 0..a.min(16) {
            let p_iou = sigmoid_f32(iou_vec[j]);
            assert!((scores_a1[j * 2] - p_iou).abs() < 1e-6);
            assert!((scores_a5[j * 2] - (scores_a0[j * 2] * p_iou).sqrt()).abs() < 1e-5);
        }
        let nms_plain = NmsConfig { conf: 0.05, max_det: 10, ..NmsConfig::val() };
        for bad in [-0.01, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(out_iou.decode_images(bad).is_err(), "decode_images({bad}) should fail");
            assert!(out_iou.detections(&nms_plain, bad).is_err(), "detections({bad}) should fail");
        }
        for bad_blend in [-0.01, 1.01, f32::NAN, f32::INFINITY] {
            let bad_nms = NmsConfig { iou_rank_blend: bad_blend, ..nms_plain.clone() };
            assert!(out_iou.detections(&bad_nms, 0.0).is_err(), "blend={bad_blend} should fail");
            let bad_pcfg = PredictConfig {
                imgsz: 64,
                iou_alpha: 0.0,
                iou_rank_blend: bad_blend,
                ..PredictConfig::default()
            };
            assert!(bad_pcfg.validate().is_err(), "PredictConfig blend={bad_blend} should fail");
        }
        // Combining `iou_rank_blend > 0` with `iou_alpha > 0` must fail across every entry point
        // (including `DetectorOutput::detections` when `iou_raw.is_none()`).
        {
            use crate::model::DetectorOutput;
            use crate::preset::{PresetOverrides, resolve_inference};

            let blend_nms = NmsConfig { iou_rank_blend: 0.25, ..nms_plain.clone() };
            assert!(out_iou.detections(&blend_nms, 0.5).is_err());
            assert!(out_stripped.detections(&blend_nms, 0.5).is_err());
            assert!(DetectorOutput::from_v2(out_iou.clone()).detections(&blend_nms, 0.5).is_err());
            assert!(DetectorOutput::from_v2(out_stripped.clone()).detections(&blend_nms, 0.5).is_err());
            let bad_pcfg =
                PredictConfig { imgsz: 64, iou_alpha: 0.5, iou_rank_blend: 0.25, ..PredictConfig::default() };
            assert!(bad_pcfg.validate().is_err());
            let bad_vcfg = ValConfig::new(64, 1).with_iou_rank_blend(0.25);
            let tiny_ds: Arc<dyn Dataset> = Arc::new(
                SyntheticDataset::new(
                    SyntheticConfig {
                        images: 1,
                        classes: vec!["circle".into(), "square".into()],
                        imgsz: 64,
                        seed: 13,
                        val_fraction: 0.0,
                        ..SyntheticConfig::default()
                    },
                    Split::Train,
                )
                .unwrap(),
            );
            assert!(validate_v2(&with_iou_eval, tiny_ds, &bad_vcfg).is_err());
            let det = crate::model::Detector::from(with_iou.fused_eval_clone().unwrap());
            let profile = det.checkpoint_profile();
            assert!(
                resolve_inference(
                    &profile,
                    None,
                    folo_api::InferenceTask::Val,
                    &PresetOverrides {
                        iou_alpha: Some(0.5),
                        iou_rank_blend: Some(0.25),
                        ..Default::default()
                    },
                )
                .is_err()
            );
        }

        // 3. Predictor and validate_v2 with iou_alpha = 0.0 match stripped model bit-for-bit.
        let img = Image::new(64, 64, [120, 90, 60]);
        let pcfg = PredictConfig {
            imgsz: 64,
            conf: 0.01,
            max_det: 20,
            iou_alpha: 0.0,
            fusion: BoxFusion::Sebf,
            score: ScoreRule::DflRank,
            ..PredictConfig::default()
        };
        let p_iou = Predictor::new_v2(with_iou.fused_eval_clone().unwrap(), pcfg.clone())
            .unwrap()
            .predict(&img)
            .unwrap();
        let p_strip =
            Predictor::new_v2(stripped.fused_eval_clone().unwrap(), pcfg).unwrap().predict(&img).unwrap();
        assert_eq!(p_iou.detections.len(), p_strip.detections.len());
        for (a, b) in p_iou.detections.iter().zip(&p_strip.detections) {
            assert_eq!((a.class, a.score.to_bits(), a.bbox), (b.class, b.score.to_bits(), b.bbox));
        }

        let ds: Arc<dyn Dataset> = Arc::new(
            SyntheticDataset::new(
                SyntheticConfig {
                    images: 2,
                    classes: vec!["circle".into(), "square".into()],
                    imgsz: 64,
                    seed: 13,
                    val_fraction: 0.0,
                    ..SyntheticConfig::default()
                },
                Split::Train,
            )
            .unwrap(),
        );
        let vcfg = ValConfig {
            nms: NmsConfig {
                conf: 0.01,
                iou: 0.78,
                max_det: 20,
                fusion: BoxFusion::Sebf,
                score: ScoreRule::DflRank,
                ..NmsConfig::val()
            },
            keep_detections: true,
            iou_alpha: 0.0,
            ..ValConfig::new(64, 2)
        };
        let r_iou = validate_v2(&with_iou_eval, ds.clone(), &vcfg).unwrap();
        let r_strip = validate_v2(&stripped_eval, ds, &vcfg).unwrap();
        assert_eq!(r_iou.detections.len(), r_strip.detections.len());
        for (a, b) in r_iou.detections.iter().zip(&r_strip.detections) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.len(), b.1.len());
            for (da, db) in a.1.iter().zip(&b.1) {
                assert_eq!((da.class, da.score.to_bits(), da.bbox), (db.class, db.score.to_bits(), db.bbox));
            }
        }
    }

    #[test]
    fn blend_rank_iou_score_and_post_rank_calibration_are_monotonic_and_preserve_boxes() {
        use std::sync::Arc;

        use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
        use folo_data::{Dataset, Image, Split};

        use crate::fusion::{BoxFusion, ScoreRule};
        use crate::model::v2::{FoloV2Config, FoloV2Model};
        use crate::nms::NmsConfig;
        use crate::predict::{PredictConfig, Predictor};
        use crate::val::{ValConfig, validate_v2};

        // Direct math checks on blend_rank_iou_score.
        assert_eq!(blend_rank_iou_score(0.42, 0.35, 2.0, 0.0), 0.42);
        assert_eq!(blend_rank_iou_score(0.42, 0.35, f32::NAN, 0.5), 0.42);
        assert_eq!(blend_rank_iou_score(0.0, 0.35, 2.0, 0.5), 0.0);
        // When p_iou == p_cls (iou_logit = logit(p_cls)), blend is a no-op.
        let p_cls = 0.25f32;
        let same_logit = (p_cls / (1.0 - p_cls)).ln();
        assert!((blend_rank_iou_score(0.60, p_cls, same_logit, 0.5) - 0.60).abs() < 1e-6);
        // Positive iou_logit > logit(p_cls) increases score monotonically with beta.
        let b0 = blend_rank_iou_score(0.50, 0.30, 3.0, 0.0);
        let b25 = blend_rank_iou_score(0.50, 0.30, 3.0, 0.25);
        let b50 = blend_rank_iou_score(0.50, 0.30, 3.0, 0.50);
        assert!(b0 < b25 && b25 < b50, "expected b0={b0} < b25={b25} < b50={b50}");
        // Negative iou_logit < logit(p_cls) decreases score monotonically with beta.
        let d25 = blend_rank_iou_score(0.50, 0.60, -3.0, 0.25);
        let d50 = blend_rank_iou_score(0.50, 0.60, -3.0, 0.50);
        assert!(b0 > d25 && d25 > d50, "expected b0={b0} > d25={d25} > d50={d50}");

        // End-to-end Predictor & validate_v2 with iou_alpha = 0.0 + DFL-Rank + iou_rank_blend.
        let mut cfg = FoloV2Config::new("n", 2).unwrap();
        cfg.iou_head = true;
        let mut model = FoloV2Model::new(cfg).unwrap();
        model.set_imgsz(64);
        {
            let _g = no_grad();
            for lv in &model.head.levels {
                if let Some(iou_out) = &lv.box_branch.iou_out
                    && let Some(bias) = &iou_out.bias
                {
                    bias.copy_from(&Tensor::from_vec(vec![4.0f32], [1]).unwrap()).unwrap();
                }
            }
        }
        let eval_model = model.fused_eval_clone().unwrap();
        let img = Image::new(64, 64, [130, 80, 50]);
        let run_pred = |blend: f32| {
            let pcfg = PredictConfig {
                imgsz: 64,
                conf: 0.0,
                max_det: 10,
                iou_alpha: 0.0,
                iou_rank_blend: blend,
                fusion: BoxFusion::Sebf,
                score: ScoreRule::DflRank,
                ..PredictConfig::default()
            };
            Predictor::new_v2(model.fused_eval_clone().unwrap(), pcfg)
                .unwrap()
                .predict(&img)
                .unwrap()
                .detections
        };
        let d0 = run_pred(0.0);
        let d25 = run_pred(0.25);
        let d50 = run_pred(0.50);
        assert!(!d0.is_empty() && d0.len() == d25.len() && d25.len() == d50.len());
        assert!(
            d0[0].score < d25[0].score && d25[0].score < d50[0].score,
            "expected post-rank IoU boost: {} < {} < {}",
            d0[0].score,
            d25[0].score,
            d50[0].score
        );

        let ds: Arc<dyn Dataset> = Arc::new(
            SyntheticDataset::new(
                SyntheticConfig {
                    images: 1,
                    classes: vec!["circle".into(), "square".into()],
                    imgsz: 64,
                    seed: 19,
                    val_fraction: 0.0,
                    ..SyntheticConfig::default()
                },
                Split::Train,
            )
            .unwrap(),
        );
        let run_val = |m: &FoloV2Model, blend: f32| {
            let vcfg = ValConfig {
                nms: NmsConfig {
                    conf: 0.0,
                    iou: 0.78,
                    max_det: 10,
                    fusion: BoxFusion::Sebf,
                    score: ScoreRule::DflRank,
                    iou_rank_blend: blend,
                    ..NmsConfig::val()
                },
                keep_detections: true,
                iou_alpha: 0.0,
                ..ValConfig::new(64, 1)
            };
            validate_v2(m, ds.clone(), &vcfg).unwrap().detections
        };
        let v0 = run_val(&eval_model, 0.0);
        let v50 = run_val(&eval_model, 0.5);
        assert!(!v0[0].1.is_empty() && v0[0].1[0].score < v50[0].1[0].score);

        // GPU parity check for iou_alpha = 0.0 + iou_rank_blend = 0.5 when a non-software GPU is present.
        if let Ok(ctx) = folo_gpu::GpuContext::shared()
            && ctx.summary().device_type != "Cpu"
            && let Ok(dev) = folo_gpu::init()
        {
            let mut gpu_model = model.fused_eval_clone().unwrap();
            gpu_model.to_device(dev).unwrap();
            let vg0 = run_val(&gpu_model, 0.0);
            let vg50 = run_val(&gpu_model, 0.5);
            assert!((vg0[0].1[0].score - v0[0].1[0].score).abs() < 1e-3);
            assert!((vg50[0].1[0].score - v50[0].1[0].score).abs() < 1e-3);
        }
    }
}
