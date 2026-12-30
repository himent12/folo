//! One training pass for both assignment branches of [`LazyAlignHead`].
//!
//! During training the one-to-one branch reads the box branch on detached features, or needs its own refinement
//! context, so it cannot reuse the one-to-many box logits. Its convolutions still see the same input values and
//! the same weights, so only the gradients differ. The operations here therefore run forward once and hand each
//! branch its own output; backward adds up the two gradients before the weight gradient, the most expensive
//! part, and sends each branch's input gradient its own way.

use folo_core::backend::{Conv2dParams, computes_f16};
use folo_core::{DType, Error as CoreError, Tensor, autocast_dtype, is_grad_enabled, with_no_grad};
use folo_nn::{Conv2d, Forward, Module, Result, is_bn_stats_update_enabled};

use super::super::blocks::{CONV3X3_S1_P1, WsQARepConv3x3};
use super::super::fdr::multi_out::{add_opt, bias_grad, conv_input_grad, conv_weight_grad, multi_output};
use super::{BoxBranchV2, CrossHeadAuxOutputs, CrossKdFeatures, LazyAlignHead};

/// Raw one-to-one outputs `(box_raw, cls_raw, iou_raw)`.
pub type O2oRawOutputs = (Tensor, Tensor, Option<Tensor>);

/// One feature map as each branch sees it: equal values, separate gradients.
pub(super) struct Paired {
    pub(super) o2m: Tensor,
    pub(super) o2o: Tensor,
}

/// Box branch outputs for both branches.
struct PairedBox {
    /// Features after `conv0`, for CrossKD.
    mid: Tensor,
    feat: Paired,
    boxes: Paired,
    iou_o2m: Option<Tensor>,
    iou_o2o: Option<Tensor>,
}

fn weight_as(w: &Tensor, dt: DType) -> folo_core::Result<Tensor> {
    if dt == DType::F16 { w.to_f16_cached() } else { Ok(w.detach()) }
}

/// Whether a convolution of `x` with `w` returns `x`'s dtype and trains an `F32` weight, as the shared backward
/// assumes.
fn keeps_dtype(x: &Tensor, w: &Tensor) -> bool {
    let amp = autocast_dtype() == Some(DType::F16) && computes_f16(x.device());
    w.dtype() == DType::F32 && x.dtype() == if amp { DType::F16 } else { DType::F32 }
}

/// Both branches' gradients as one gradient `g` and a factor `k`, their sum being `k · g`. Two `F16` gradients can
/// each fit and their sum overflow, which two separate passes would never see: they add up `F32` parameter
/// gradients. So an `F16` sum is stored halved, and [`times`] doubles the `F32` gradients computed from it.
fn branch_sum(m: Option<Tensor>, o: Option<Tensor>) -> folo_core::Result<(Option<Tensor>, f32)> {
    match (m, o) {
        (Some(m), Some(o)) if m.dtype() == DType::F16 => {
            let half = match folo_gpu::try_fdr_half_sum(&m, &o)? {
                Some(half) => half,
                None => m.mul_scalar(0.5)?.add(&o.mul_scalar(0.5)?)?,
            };
            Ok((Some(half), 2.0))
        }
        (m, o) => Ok((add_opt(m, o)?, 1.0)),
    }
}

/// `k · t` for the factor of a [`branch_sum`].
fn times(t: Tensor, k: f32) -> folo_core::Result<Tensor> {
    if k == 1.0 { Ok(t) } else { t.mul_scalar(k) }
}

/// `act(BN(conv3x3(x, W_eff)))` for both branches. The running statistics advance once.
fn paired_rep_conv(rep: &WsQARepConv3x3, x: &Paired) -> Result<Paired> {
    let separately = || -> Result<Paired> {
        let o2m = rep.forward(&x.o2m)?;
        let _once = folo_nn::no_bn_stats_update();
        Ok(Paired { o2m, o2o: rep.forward(&x.o2o)? })
    };
    let (Some(bn), Some(act)) = (&rep.bn, rep.act.unary_op()) else { return separately() };
    if !bn.is_training() || rep.is_fused() || x.o2m.numel() <= x.o2m.dims()[1] {
        return separately();
    }
    let w = rep.effective_weight()?;
    if !keeps_dtype(&x.o2m, &w) {
        return separately();
    }
    let input = x.o2m.detach();
    let z = with_no_grad(|| input.conv2d_with(&w, None, &CONV3X3_S1_P1))?;
    let dt = z.dtype();
    debug_assert_eq!(dt, input.dtype());
    let running = is_bn_stats_update_enabled().then_some((&bn.running_mean, &bn.running_var, bn.momentum));
    let Some(out) =
        with_no_grad(|| z.batch_norm_act_train(&bn.weight, &bn.bias, bn.eps, Some(act), running))?
    else {
        return separately();
    };
    let inputs = [&x.o2m, &x.o2o, &w, &bn.weight, &bn.bias];
    let need = inputs.map(Tensor::requires_grad);
    let (w_in, w_shape) = (with_no_grad(|| weight_as(&w, dt))?, w.shape().clone());
    let (scale, shift) = (bn.weight.detach(), bn.bias.detach());
    let (mean, invstd) = (out.mean, out.invstd);
    let [o2m, o2o] =
        multi_output("box_rep_conv", &inputs, &inputs, [out.y.clone(), out.y], move |[gm, go]| {
            // With no input gradient to keep apart, one pass over the summed gradient is enough.
            let (streams, k) = if need[0] || need[1] {
                ([gm, go], 1.0)
            } else {
                let (g, k) = branch_sum(gm, go)?;
                ([g, None], k)
            };
            let mut grads: Vec<Option<Tensor>> = vec![None; 5];
            let mut dzs = [None, None];
            for (i, g) in streams.into_iter().enumerate() {
                let Some(g) = g else { continue };
                let (dz, dw, db) = z
                    .batch_norm_act_train_backward(&g, &scale, &shift, &mean, &invstd, Some(act))?
                    .ok_or(CoreError::NotSupported { op: "batch_norm_act_train_backward", backend: "?" })?;
                if need[i] {
                    grads[i] = Some(conv_input_grad(&dz, &w_in, &input, &CONV3X3_S1_P1)?);
                }
                grads[3] = add_opt(grads[3].take(), Some(times(dw, k)?))?;
                grads[4] = add_opt(grads[4].take(), Some(times(db, k)?))?;
                dzs[i] = Some(dz);
            }
            if need[2] {
                let [m, o] = dzs;
                if let (Some(dz), k_dz) = branch_sum(m, o)? {
                    let dw = conv_weight_grad(&input, &dz, w_shape.clone(), &CONV3X3_S1_P1)?;
                    grads[2] = Some(times(dw, k * k_dz)?);
                }
            }
            Ok(grads)
        })?;
    Ok(Paired { o2m, o2o })
}

/// `conv(x)` for both branches.
pub(super) fn paired_conv(conv: &Conv2d, x: &Paired) -> Result<Paired> {
    let p: Conv2dParams = conv.config().params();
    if !keeps_dtype(&x.o2m, &conv.weight) || p.groups != 1 || x.o2m.numel() == 0 {
        return Ok(Paired { o2m: conv.forward(&x.o2m)?, o2o: conv.forward(&x.o2o)? });
    }
    let input = x.o2m.detach();
    let y = with_no_grad(|| conv.forward(&input))?;
    let dt = y.dtype();
    debug_assert_eq!(dt, input.dtype());
    let mut inputs = vec![&x.o2m, &x.o2o, &conv.weight];
    inputs.extend(&conv.bias);
    let need: Vec<bool> = inputs.iter().map(|t| t.requires_grad()).collect();
    let (w_in, w_shape) = (weight_as(&conv.weight, dt)?, conv.weight.shape().clone());
    let [o2m, o2o] = multi_output("box_out_conv", &inputs, &inputs, [y.clone(), y], move |gs| {
        let mut grads: Vec<Option<Tensor>> = vec![None; need.len()];
        for (i, g) in gs.iter().enumerate().filter(|&(i, _)| need[i]) {
            grads[i] = g.as_ref().map(|g| conv_input_grad(g, &w_in, &input, &p)).transpose()?;
        }
        if !need[2..].contains(&true) {
            return Ok(grads);
        }
        let [gm, go] = gs;
        if let (Some(g), k) = branch_sum(gm, go)? {
            if need[2] {
                grads[2] = Some(times(conv_weight_grad(&input, &g, w_shape.clone(), &p)?, k)?);
            }
            if need.get(3) == Some(&true) {
                grads[3] = Some(times(bias_grad(&g)?, k)?);
            }
        }
        Ok(grads)
    })?;
    Ok(Paired { o2m, o2o })
}

fn paired_box(b: &BoxBranchV2, x: &Paired, o2o_iou: bool) -> Result<PairedBox> {
    let mid = paired_rep_conv(&b.conv0, x)?;
    let feat = paired_rep_conv(&b.conv1, &mid)?;
    let boxes = paired_conv(&b.out, &feat)?;
    let (iou_o2m, iou_o2o) = match &b.iou_out {
        None => (None, None),
        Some(conv) if o2o_iou => {
            let Paired { o2m, o2o } = paired_conv(conv, &feat)?;
            (Some(o2m), Some(o2o))
        }
        Some(conv) => (Some(conv.forward(&feat.o2m)?), None),
    };
    Ok(PairedBox { mid: mid.o2m, feat, boxes, iou_o2m, iou_o2o })
}

impl LazyAlignHead {
    /// Both assignment branches of a training step: [`LazyAlignHead::forward_with_aux`] followed by
    /// [`LazyAlignHead::forward_o2o`] on its box output, with the box branch evaluated once where the backend can.
    #[allow(clippy::type_complexity)]
    pub fn forward_train(
        &self,
        feats: [&Tensor; 3],
        record_aux: bool,
    ) -> Result<((Tensor, Tensor, Option<Tensor>, Vec<Tensor>), Option<O2oRawOutputs>)> {
        if let Some(((bx, cx, ix, aux, _), o2o)) = self.forward_paired(feats, record_aux)? {
            return Ok(((bx, cx, ix, aux), Some(o2o)));
        }
        let o2m = self.forward_with_aux(feats, record_aux)?;
        let o2o = self.forward_o2o(feats, Some(&o2m.0))?;
        Ok((o2m, o2o))
    }

    /// [`LazyAlignHead::forward_train`] that also returns the [`CrossKdFeatures`].
    pub fn forward_train_with_cross_features(
        &self,
        feats: [&Tensor; 3],
        record_aux: bool,
    ) -> Result<(CrossHeadAuxOutputs, Option<O2oRawOutputs>)> {
        if let Some((o2m, o2o)) = self.forward_paired(feats, record_aux)? {
            return Ok((o2m, Some(o2o)));
        }
        let o2m = self.forward_with_cross_features_and_aux(feats, record_aux)?;
        let o2o = self.forward_o2o(feats, Some(&o2m.0))?;
        Ok((o2m, o2o))
    }

    /// Both branches with one box branch pass, or `None` when they share nothing beyond the box logits, or run
    /// without gradients or on the CPU.
    fn forward_paired(
        &self,
        feats: [&Tensor; 3],
        record_aux: bool,
    ) -> Result<Option<(CrossHeadAuxOutputs, O2oRawOutputs)>> {
        let Some(o2o_levels) = &self.o2o_cls else { return Ok(None) };
        let cls_ctx = self.fdr.as_ref().is_some_and(|f| f.cls_proj.is_some());
        if !is_grad_enabled() || feats.iter().any(|x| x.device().is_cpu()) || !(self.o2o_detach || cls_ctx) {
            return Ok(None);
        }
        let o2o_iou = self.has_iou_head && self.sparse.is_some() && cls_ctx;
        let (mut o2m, mut o2o_box, mut o2o_cls) = (Vec::new(), Vec::new(), Vec::new());
        let (mut box_mids, mut cls_aligned) = (Vec::new(), Vec::new());
        for (i, x) in feats.into_iter().enumerate() {
            let (b, _, h, w) = x.dims4()?;
            let x = Paired { o2m: x.clone(), o2o: if self.o2o_detach { x.detach() } else { x.clone() } };
            let bx = paired_box(&self.levels[i].box_branch, &x, o2o_iou)?;
            let (cx_m, aligned, feat_cls_m) =
                self.levels[i].cls_branch.forward_with_cross_and_cls_feat(&x.o2m)?;
            let (cx_o, feat_cls_o) = if cls_ctx {
                let (logits, feat) = o2o_levels[i].forward_o2o_cls_with_feat(&x.o2o)?;
                (logits, Some(feat))
            } else {
                (o2o_levels[i].forward_o2o_cls(&x.o2o)?, None)
            };
            let PairedBox { mid, feat, boxes, iou_o2m, iou_o2o } = bx;
            let (refined_m, (bx_o, iou_o)) = match &self.fdr {
                Some(fdr) => {
                    let edges = fdr.edge_in.as_ref().map(|conv| paired_conv(conv, &feat)).transpose()?;
                    let (edge_m, edge_o) = edges.map(|e| (e.o2m, e.o2o)).unzip();
                    let (b_m, c_m, i_m, aux) = fdr.refine_from_edges(
                        &feat.o2m,
                        edge_m.as_ref(),
                        Some(&feat_cls_m),
                        (boxes.o2m, Some(cx_m), iou_o2m),
                        record_aux,
                    )?;
                    let (b_o, _, i_o, _) = fdr.refine_from_edges(
                        &feat.o2o,
                        edge_o.as_ref(),
                        feat_cls_o.as_ref(),
                        (boxes.o2o, None, iou_o2o),
                        false,
                    )?;
                    ((b_m, c_m.expect("class logits supplied"), i_m, aux), (b_o, i_o))
                }
                None => ((boxes.o2m, cx_m, iou_o2m, Vec::new()), (boxes.o2o, iou_o2o)),
            };
            let (b_m, c_m, i_m, aux) = refined_m;
            o2m.push(self.flatten_refined_level((b, h, w), b_m, c_m, i_m, aux)?);
            o2o_box.push((
                Self::flatten_4d(&bx_o, [b, 4 * self.reg_max, h, w], "box_logits")?,
                iou_o.map(|t| Self::flatten_4d(&t, [b, 1, h, w], "iou_logits")).transpose()?,
            ));
            o2o_cls.push(cx_o.reshape([b, self.num_classes, h * w])?);
            box_mids.push(mid);
            cls_aligned.push(aligned);
        }
        let n_aux = if record_aux { self.fdr.as_ref().map_or(0, |f| f.loops) } else { 0 };
        let (bx, cx, ix, aux) = self.cat_refined_levels(o2m, n_aux)?;
        let cross = CrossKdFeatures {
            box_feats: box_mids.try_into().expect("3 box levels"),
            cls_feats: cls_aligned.try_into().expect("3 cls levels"),
        };
        let (bx_o, ix_o) = self.cat_box_iou(o2o_box, o2o_iou)?;
        Ok(Some(((bx, cx, ix, aux, cross), (bx_o, Tensor::cat(&o2o_cls, 2)?, ix_o))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::HeadMode;
    use crate::model::blocks::Init;
    use crate::model::v2::{FoloV2Config, FoloV2Model};
    use crate::test_util::{copy_uniform, f32v, private_gpu_context};
    use folo_core::rng::Rng;
    use folo_core::testing::{GradCheck, grad_check_with};
    use folo_core::{Device, Grads, with_autocast};
    use folo_nn::Conv2dConfig;

    #[derive(Clone, Copy, Debug)]
    struct Setup {
        fdr: bool,
        cls_ctx: bool,
        detach: bool,
        iou: bool,
        /// The sparse refiner makes the one-to-one branch predict IoU too.
        sparse: bool,
        /// Ask for the CrossKD features and train through them.
        cross: bool,
    }

    const FULL: Setup =
        Setup { fdr: true, cls_ctx: true, detach: true, iou: true, sparse: false, cross: false };

    fn head(dev: Device, s: Setup) -> LazyAlignHead {
        let mut rng = Rng::seed(2931);
        let mut cfg = FoloV2Config::new("n", 3).unwrap().with_head(HeadMode::O2o).with_iou_head(s.iou);
        if s.fdr {
            cfg = cfg.with_fdr_loops(2).with_fdr_cls_ctx(s.cls_ctx).with_fdr_edge_sample(true);
        }
        if s.sparse {
            cfg = cfg.with_sparse_refine_k(16).with_sparse_refine_layers(1);
        }
        let mut head = FoloV2Model::with_rng(cfg, &mut rng).unwrap().head;
        for (_, p) in head.named_parameters().iter().filter(|(name, _)| name.starts_with("fdr.")) {
            copy_uniform(p, -0.15, 0.15, &mut rng);
        }
        head.o2o_detach = s.detach;
        head.to_device(dev).unwrap();
        head.train();
        head
    }

    struct Pass {
        outs: Vec<Tensor>,
        grads: Grads,
        feats: [Tensor; 3],
        head: LazyAlignHead,
        convs: usize,
    }

    /// One training pass over a fresh head: `forward_train`, or branch by branch.
    fn pass(dev: Device, ctx: &folo_gpu::GpuContext, s: Setup, amp: bool, together: bool) -> Pass {
        let head = head(dev, s);
        let mut rng = Rng::seed(2932);
        let dt = if amp { DType::F16 } else { DType::F32 };
        let feats: [Tensor; 3] = std::array::from_fn(|i| {
            let (c, hw) = (head.levels[i].box_branch.conv0.in_channels, 12 >> i);
            let t = Tensor::rand_uniform([2, c, hw, hw], -1.0, 1.0, &mut rng);
            t.to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_()
        });
        let f = feats.each_ref();
        ctx.trace_begin();
        let outs = with_autocast(amp, || {
            let ((bx, cx, ix, aux), cross, o2o) = match (together, s.cross) {
                (true, false) => {
                    let (o2m, o2o) = head.forward_train(f, true).unwrap();
                    (o2m, None, o2o)
                }
                (true, true) => {
                    let ((b, c, i, aux, x), o2o) = head.forward_train_with_cross_features(f, true).unwrap();
                    ((b, c, i, aux), Some(x), o2o)
                }
                (false, false) => {
                    let o2m = head.forward_with_aux(f, true).unwrap();
                    let o2o = head.forward_o2o(f, Some(&o2m.0)).unwrap();
                    (o2m, None, o2o)
                }
                (false, true) => {
                    let (b, c, i, aux, x) = head.forward_with_cross_features_and_aux(f, true).unwrap();
                    let o2o = head.forward_o2o(f, Some(&b)).unwrap();
                    ((b, c, i, aux), Some(x), o2o)
                }
            };
            let (bo, co, io) = o2o.unwrap();
            assert_eq!(io.is_some(), s.sparse && s.iou && s.cls_ctx, "{s:?}: one-to-one IoU");
            let cross = cross.into_iter().flat_map(|x| x.box_feats.into_iter().chain(x.cls_feats));
            [bx, cx, bo, co].into_iter().chain(ix).chain(io).chain(aux).chain(cross).collect::<Vec<_>>()
        });
        let mut loss = Tensor::zeros([1]).to_device(dev).unwrap();
        for y in &outs {
            let g = Tensor::rand_uniform(y.shape().clone(), -0.1, 0.1, &mut rng);
            let g = g.to_device(dev).unwrap().to_dtype(y.dtype()).unwrap();
            let t = y.mul(&g).unwrap().sum_all().unwrap().to_dtype(DType::F32).unwrap();
            loss = loss.add(&t.reshape([1]).unwrap()).unwrap();
        }
        let grads = loss.sum_all().unwrap().backward().unwrap();
        let ops = ctx.trace_end();
        let convs = ops.iter().filter(|o| o.name.contains("conv") || o.name.contains("gemm")).count();
        Pass { outs, grads, feats, head, convs }
    }

    #[track_caller]
    fn assert_near(got: &Tensor, want: &Tensor, tol: f32, tag: &str) {
        let (g, w) = (f32v(got), f32v(want));
        assert_eq!(g.len(), w.len(), "{tag}: length");
        let peak = w.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-2);
        for (i, (a, b)) in g.iter().zip(&w).enumerate() {
            assert!((a - b).abs() <= tol * peak, "{tag}[{i}]: {a} vs {b} (peak {peak})");
        }
    }

    /// Values, every gradient and the running statistics equal those of two separate branch passes.
    #[test]
    fn one_box_pass_matches_two() {
        let Some((dev, ctx)) = private_gpu_context() else { return };
        let modes: &[bool] = if ctx.caps().shader_f16 { &[false, true] } else { &[false] };
        for s in [
            FULL,
            Setup { detach: false, ..FULL },
            Setup { cls_ctx: false, iou: false, ..FULL },
            Setup { fdr: false, cls_ctx: false, ..FULL },
            Setup { sparse: true, ..FULL },
            Setup { cross: true, ..FULL },
            Setup { sparse: true, cross: true, detach: false, ..FULL },
        ] {
            for &amp in modes {
                let tag = format!("{s:?} amp={amp}");
                let (one, two) = (pass(dev, &ctx, s, amp, true), pass(dev, &ctx, s, amp, false));
                assert!(one.convs < two.convs, "{tag}: {} convolutions vs {}", one.convs, two.convs);
                let (tol, gtol) = if amp { (2e-3, 2e-2) } else { (1e-5, 2e-4) };
                assert_eq!(one.outs.len(), two.outs.len());
                for (i, (a, b)) in one.outs.iter().zip(&two.outs).enumerate() {
                    assert_near(a, b, tol, &format!("{tag} out {i}"));
                }
                for (i, (a, b)) in one.feats.iter().zip(&two.feats).enumerate() {
                    let (a, b) = (one.grads.get(a).unwrap(), two.grads.get(b).unwrap());
                    assert_near(a, b, gtol, &format!("{tag} d_feat {i}"));
                }
                let params = two.head.named_parameters();
                for ((name, a), (_, b)) in one.head.named_parameters().iter().zip(&params) {
                    match (one.grads.get(a), two.grads.get(b)) {
                        (Some(a), Some(b)) => assert_near(a, b, gtol, &format!("{tag} {name}")),
                        (a, b) => assert_eq!(a.is_some(), b.is_some(), "{tag} {name}: presence"),
                    }
                }
                let buffers = two.head.named_tensors();
                for (a, b) in one.head.named_tensors().iter().zip(&buffers) {
                    if a.name.contains("running_") {
                        assert_near(&a.tensor, &b.tensor, tol, &format!("{tag} {}", a.name));
                    }
                }
            }
        }
    }

    /// Checks `op`'s shared backward against central differences, with a different random gradient into each branch.
    /// The differences always run in `F32`. With `amp` the backward runs in `F16`, where it adds the branches as
    /// half sums. `x` is an input as well, or frozen, which sums the branches before the first gradient instead of
    /// before the weight's.
    fn check_shared_gradients(
        dev: Device,
        params: &[Tensor],
        (amp, train_x, scale): (bool, bool, f32),
        op: impl Fn(&Paired, Vec<Tensor>) -> Result<Paired>,
    ) {
        let mut inputs = vec![Tensor::rand_uniform([2, 4, 6, 6], -1.0, 1.0, &mut Rng::seed(2936))];
        let frozen = (!train_x).then(|| inputs.remove(0));
        inputs.extend_from_slice(params);
        let eval = |v: &[Tensor]| -> Result<Tensor> {
            // `grad_check_with` probes without gradients.
            let amp = amp && is_grad_enabled();
            let (x, p) = match &frozen {
                Some(x) => (x, v),
                None => (&v[0], &v[1..]),
            };
            let x = x.to_device(dev)?.to_dtype(if amp { DType::F16 } else { DType::F32 })?;
            let p = p.iter().map(|t| t.to_device(dev)).collect::<folo_core::Result<_>>()?;
            let y = with_autocast(amp, || op(&Paired { o2m: x.clone(), o2o: x }, p))?;
            assert!(y.o2m.same_storage(&y.o2o), "the branches ran separately");
            let y = Tensor::cat(&[y.o2m, y.o2o], 0)?.to_dtype(DType::F32)?;
            Ok(y.mul_scalar(scale)?.to_device(Device::Cpu)?)
        };
        let (atol, rtol) = if amp { (5e-3, 2e-2) } else { (2e-3, 1e-2) };
        let opts = GradCheck { eps: 1e-2, atol: atol * f64::from(scale), rtol, max_checks: 16, seed: 2937 };
        grad_check_with(|v| eval(v).map_err(|e| CoreError::Autograd(e.to_string())), &inputs, &opts)
            .unwrap_or_else(|e| panic!("amp={amp} train_x={train_x} scale={scale}: {e}"));
    }

    /// `(amp, train_x, scale)`: at 40000 the gradients of both branches fit `F16`, but some of their sums do not.
    fn gradient_cases(ctx: &folo_gpu::GpuContext) -> Vec<(bool, bool, f32)> {
        let mut cases = vec![(false, true, 1.0), (false, false, 1.0)];
        if ctx.caps().shader_f16 {
            cases.extend([(true, true, 1.0), (true, false, 1.0), (true, false, 40000.0)]);
        }
        cases
    }

    #[test]
    fn paired_conv_passes_finite_differences() {
        let Some((dev, ctx)) = private_gpu_context() else { return };
        let mut rng = Rng::seed(2938);
        let params = [vec![5, 4, 1, 1], vec![5]].map(|d| Tensor::rand_uniform(d, -0.8, 0.8, &mut rng));
        for case in gradient_cases(&ctx) {
            check_shared_gradients(dev, &params, case, |x, p| {
                let mut conv = Conv2d::new(Conv2dConfig::new(4, 5, 1), &mut Rng::seed(0));
                let [w, b] = p.try_into().expect("weight and bias");
                (conv.weight, conv.bias) = (w, Some(b));
                paired_conv(&conv, x)
            });
        }
    }

    #[test]
    fn paired_rep_conv_passes_finite_differences() {
        let Some((dev, ctx)) = private_gpu_context() else { return };
        let mut rng = Rng::seed(2939);
        let weights = [[3, 3], [1, 3], [3, 1], [1, 1]]
            .map(|[h, w]| Tensor::rand_uniform([4, 4, h, w], -0.3, 0.3, &mut rng));
        let vectors =
            [(0.6, 1.4), (0.6, 1.4), (-0.5, 0.5)].map(|(lo, hi)| Tensor::rand_uniform([4], lo, hi, &mut rng));
        let params = [weights.as_slice(), &vectors].concat();
        for case in gradient_cases(&ctx) {
            check_shared_gradients(dev, &params, case, |x, p| {
                let mut rep = WsQARepConv3x3::new(4, 4, &mut Init::new(&mut Rng::seed(0)));
                rep.to_device(dev)?;
                rep.train();
                let [w3x3, w1x3, w3x1, w1x1, gamma, scale, shift] = p.try_into().expect("7 parameters");
                let b = rep.branches.as_mut().expect("training branches");
                (b.w3x3, b.w1x3, b.w3x1, b.w1x1, b.gamma_id) = (w3x3, w1x3, w3x1, w1x1, Some(gamma));
                let bn = rep.bn.as_mut().expect("training BatchNorm");
                (bn.weight, bn.bias) = (scale, shift);
                paired_rep_conv(&rep, x)
            });
        }
    }

    /// `(name, gradient)` of every parameter that got one.
    fn param_grads(m: &dyn Module, g: &Grads) -> Vec<(String, Vec<f32>)> {
        m.named_parameters().into_iter().filter_map(|(n, p)| Some((n, f32v(g.get(&p)?)))).collect()
    }

    /// `Σ 40000·(o2m + o2o)`: each branch's gradient fits `F16`, their sum does not.
    #[test]
    fn a_convolution_adds_branch_gradients_beyond_the_f16_range() {
        let Some((dev, ctx)) = private_gpu_context() else { return };
        if !ctx.caps().shader_f16 {
            return;
        }
        let mut conv = Conv2d::new(Conv2dConfig::new(1, 1, 1), &mut Rng::seed(2933));
        with_no_grad(|| conv.weight.fill_assign(1.0)).unwrap();
        conv.to_device(dev).unwrap();
        let x =
            Tensor::full([1, 1, 1, 1], 0.5).to_device(dev).unwrap().to_dtype(DType::F16).unwrap().detach();
        for x in [x.detach(), x.detach().requires_grad_()] {
            let pair = Paired { o2m: x.clone(), o2o: x.detach() };
            let y = with_autocast(true, || paired_conv(&conv, &pair)).unwrap();
            let part = |t: &Tensor| t.to_dtype(DType::F32).unwrap().mul_scalar(40000.0).unwrap();
            let g = part(&y.o2m).add(&part(&y.o2o)).unwrap().sum_all().unwrap().backward().unwrap();
            assert_eq!(f32v(g.get(&conv.weight).unwrap()), [40000.0]);
            assert_eq!(f32v(g.get(conv.bias.as_ref().unwrap()).unwrap()), [80000.0]);
            assert_eq!(g.get(&x).map(f32v), x.requires_grad().then(|| vec![40000.0]));
        }
    }

    /// Whatever gradient scale two separate passes survive in `F16`, the shared pass survives as well.
    #[test]
    fn a_rep_conv_adds_branch_gradients_beyond_the_f16_range() {
        let Some((dev, ctx)) = private_gpu_context() else { return };
        if !ctx.caps().shader_f16 {
            return;
        }
        let mut rng = Rng::seed(2934);
        let mut rep = WsQARepConv3x3::new(4, 8, &mut Init::new(&mut rng));
        rep.to_device(dev).unwrap();
        rep.train();
        let mut unif = |dims: [usize; 4]| {
            let t = Tensor::rand_uniform(dims, -1.0, 1.0, &mut rng).to_device(dev).unwrap();
            t.to_dtype(DType::F16).unwrap().detach()
        };
        let (x, dir) = (unif([2, 4, 6, 6]), unif([2, 8, 6, 6]).to_dtype(DType::F32).unwrap());
        for x in [x.detach(), x.detach().requires_grad_()] {
            let mut survived = 0;
            for scale in (6..16).map(|e| 2f32.powi(e)) {
                let part = |t: &Tensor| {
                    t.to_dtype(DType::F32).unwrap().mul(&dir).unwrap().mul_scalar(scale).unwrap().sum_all()
                };
                let (alone, both) = with_autocast(true, || {
                    let pair = Paired { o2m: x.clone(), o2o: x.detach() };
                    (rep.forward(&x).unwrap(), paired_rep_conv(&rep, &pair).unwrap())
                });
                let alone = param_grads(&rep, &part(&alone).unwrap().backward().unwrap());
                if alone.iter().flat_map(|(_, g)| g).any(|v| !v.is_finite()) {
                    break;
                }
                survived += 1;
                let loss = part(&both.o2m).unwrap().add(&part(&both.o2o).unwrap()).unwrap();
                for ((n, got), (_, want)) in param_grads(&rep, &loss.backward().unwrap()).iter().zip(&alone) {
                    let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    for (a, b) in got.iter().zip(want) {
                        assert!((a - 2.0 * b).abs() <= 1e-2 * peak, "scale {scale} {n}: {a} vs {}", 2.0 * b);
                    }
                }
            }
            assert!((3..10).contains(&survived), "the scales must cross the F16 limit, {survived} survived");
        }
    }

    /// A root gradient may be wider than the output it seeds.
    #[test]
    fn an_f32_root_gradient_equals_the_same_f16_one() {
        let Some((dev, ctx)) = private_gpu_context() else { return };
        if !ctx.caps().shader_f16 {
            return;
        }
        let mut rng = Rng::seed(2935);
        let mut rep = WsQARepConv3x3::new(4, 8, &mut Init::new(&mut rng));
        let mut conv = Conv2d::new(Conv2dConfig::new(4, 8, 1), &mut rng);
        rep.to_device(dev).unwrap();
        rep.train();
        conv.to_device(dev).unwrap();
        let x = Tensor::rand_uniform([2, 4, 6, 6], -1.0, 1.0, &mut rng).to_device(dev).unwrap();
        let x = x.to_dtype(DType::F16).unwrap().detach().requires_grad_();
        let pair = Paired { o2m: x.clone(), o2o: x.detach() };
        let (a, b) = with_autocast(true, || {
            (paired_rep_conv(&rep, &pair).unwrap(), paired_conv(&conv, &pair).unwrap())
        });
        for (m, y) in [(&rep as &dyn Module, &a.o2m), (&rep, &a.o2o), (&conv, &b.o2m), (&conv, &b.o2o)] {
            let seeded = |dt: DType| {
                let ones = Tensor::ones(y.shape().clone()).to_device(dev).unwrap().to_dtype(dt).unwrap();
                let g = y.backward_with(&ones).unwrap();
                (param_grads(m, &g), g.get(&x).map(f32v))
            };
            assert_eq!(seeded(DType::F32), seeded(DType::F16));
        }
    }

    /// A detached one-to-one branch still trains the shared weights, and never reaches the features.
    #[test]
    fn one_to_one_gradient_stops_at_detached_features() {
        let Some((dev, _ctx)) = private_gpu_context() else { return };
        let head = head(dev, FULL);
        let feats: [Tensor; 3] = std::array::from_fn(|i| {
            let (c, hw) = (head.levels[i].box_branch.conv0.in_channels, 8 >> i);
            Tensor::ones([2, c, hw, hw]).to_device(dev).unwrap().requires_grad_()
        });
        let (o2m, o2o) = head.forward_train(feats.each_ref(), true).unwrap();
        let sum = |t: &Tensor| t.square().unwrap().sum_all().unwrap();
        let g = sum(&o2o.unwrap().0).backward().unwrap();
        let w = &head.levels[0].box_branch.conv0.branches.as_ref().unwrap().w3x3;
        assert!(feats.iter().all(|x| g.get(x).is_none()) && g.get(w).is_some());
        // The one-to-many branch alone, over the same graph.
        let g = sum(&o2m.0).backward().unwrap();
        assert!(feats.iter().all(|x| g.get(x).is_some()) && g.get(w).is_some());
    }

    #[test]
    fn inference_and_cpu_keep_the_separate_passes() {
        let head_cpu = head(Device::Cpu, FULL);
        let feats: [Tensor; 3] = std::array::from_fn(|i| {
            let (c, hw) = (head_cpu.levels[i].box_branch.conv0.in_channels, 8 >> i);
            Tensor::ones([2, c, hw, hw])
        });
        assert!(head_cpu.forward_paired(feats.each_ref(), true).unwrap().is_none());
        assert!(head_cpu.forward_train(feats.each_ref(), true).unwrap().1.is_some());
        let Some((dev, _ctx)) = private_gpu_context() else { return };
        let (head, on) = (head(dev, FULL), feats.map(|t| t.to_device(dev).unwrap()));
        assert!(with_no_grad(|| head.forward_paired(on.each_ref(), true)).unwrap().is_none());
    }
}
