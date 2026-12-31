//! One refinement step of [`LoopedFdrHead`] with edge sampling as a single operation on the GPU.
//!
//! The separate ops write 16 full-resolution maps per step, and the backward reads most of them back and adds up
//! gradients that meet at a map. Here a step writes six: the summary with its edge samples, the hidden map
//! before and after the depthwise block, and the three refined logits. The projections that end in a sum
//! (`in_proj` and `edge_proj`, and the backward of the three output heads) run as one convolution over
//! concatenated channels, so those sums happen in registers.

use std::sync::{Arc, Mutex};

use folo_core::{
    DType, Device, Tensor, TensorId, autocast_dtype, is_grad_enabled, with_autocast, with_no_grad,
};
use folo_nn::{Conv2d, Result};

use super::LoopedFdrHead;
use super::multi_out::{CONV1X1, bias_grad, conv_input_grad, conv_weight_grad, multi_output};

/// Channels of the localization summary.
const SUMMARY: usize = 8;

/// `(identity, version)` of every parameter a [`FusedWeights`] was built from.
type WeightKey = (Device, DType, Vec<(TensorId, u64)>);

/// Parameters of a step in the layouts the fused convolutions read. Built once per optimizer step and shared by
/// all pyramid levels, both assignment branches and every loop.
pub(super) struct FusedWeights {
    key: WeightKey,
    /// `[C, C + 8 + 4·C_e, 1, 1]`: `in_proj | edge_proj`.
    w_in: Tensor,
    b_in: Tensor,
    /// Depthwise and FiLM table of each step.
    tables: Vec<Tensor>,
    backward: Mutex<BackwardWeights>,
}

/// Layouts only the backward needs, built when it first runs.
#[derive(Default)]
struct BackwardWeights {
    /// The columns of `w_in` for `feat_box`, and the rest.
    split: Option<(Tensor, Tensor)>,
    /// Transposed output heads side by side, by which of box, class and IoU are present.
    heads: [Option<Tensor>; 8],
}

/// Logits entering or leaving one step.
pub(super) struct StepLogits {
    pub(super) boxes: Tensor,
    pub(super) cls: Option<Tensor>,
    pub(super) iou: Option<Tensor>,
}

/// Feature maps one pyramid level feeds to every step.
#[derive(Clone, Copy)]
pub(super) struct StepFeats<'a> {
    pub(super) feat_box: &'a Tensor,
    pub(super) edge: &'a Tensor,
    pub(super) cls_ctx: Option<&'a Tensor>,
}

fn as_dtype(t: &Tensor, dt: DType) -> folo_core::Result<Tensor> {
    if dt == DType::F16 { t.to_f16_cached() } else { t.detach().to_dtype(dt) }
}

impl FusedWeights {
    /// Transposed weights of the output heads in `heads` (bit `i` set for `convs[i]`), concatenated.
    fn heads(&self, convs: &[Option<Tensor>; 3], bits: usize) -> folo_core::Result<Tensor> {
        let mut cache = self.backward.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(w) = &cache.heads[bits] {
            return Ok(w.clone());
        }
        let parts: Vec<Tensor> = convs
            .iter()
            .enumerate()
            .filter(|(i, _)| bits & (1 << i) != 0)
            .map(|(_, w)| w.as_ref().expect("output head").transpose(0, 1))
            .collect::<folo_core::Result<_>>()?;
        let w = Tensor::cat(&parts, 1)?.to_dtype(self.key.1)?;
        cache.heads[bits] = Some(w.clone());
        Ok(w)
    }

    /// `w_in` split into the `feat_box` columns and the summary and edge columns.
    fn split(&self, c: usize) -> folo_core::Result<(Tensor, Tensor)> {
        let mut cache = self.backward.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = &cache.split {
            return Ok(s.clone());
        }
        let rest = self.w_in.dims()[1] - c;
        let s = (self.w_in.narrow(1, 0, c)?.contiguous()?, self.w_in.narrow(1, c, rest)?.contiguous()?);
        cache.split = Some(s.clone());
        Ok(s)
    }
}

impl LoopedFdrHead {
    /// Dtype of the activations if a fused step can take them, or `None` to use the separate ops.
    fn fused_dtype(&self, f: StepFeats<'_>, boxes: &Tensor, others: [Option<&Tensor>; 2]) -> Option<DType> {
        #[cfg(test)]
        if tests::SEPARATE_OPS.get() {
            return None;
        }
        self.edge_proj.as_ref()?;
        let (dev, dt) = (f.feat_box.device(), f.feat_box.dtype());
        let Ok((b, c, h, w)) = f.feat_box.dims4() else { return None };
        let map = |t: &Tensor, ch: usize| t.device() == dev && t.dtype() == dt && t.dims() == [b, ch, h, w];
        let [cls, iou] = others;
        if dev.is_cpu()
            || c != self.c_box
            || !map(boxes, 4 * self.reg_max)
            || !map(f.edge, self.c_edge)
            || !f.cls_ctx.is_none_or(|t| map(t, c))
            || !cls.is_none_or(|t| map(t, self.num_classes))
            || !iou.is_none_or(|t| map(t, 1))
        {
            return None;
        }
        // Under autocast, F32 parameters serve F16 activations; otherwise everything shares one dtype.
        let want = match autocast_dtype() {
            Some(amp) if amp == dt => DType::F32,
            Some(_) => return None,
            None => dt,
        };
        if is_grad_enabled() && want != DType::F32 {
            return None;
        }
        (self.fused_params(dev, want)
            && folo_gpu::fdr_refine_supported(dev, dt, [b, c, h, w], self.reg_max, self.c_edge))
        .then_some(dt)
    }

    /// Whether every parameter sits on `dev` in dtype `want`, with the biases a fused step expects.
    fn fused_params(&self, dev: Device, want: DType) -> bool {
        let Some(edge_proj) = &self.edge_proj else { return false };
        let convs = [Some(&self.in_proj), Some(edge_proj), Some(&self.dw_conv), Some(&self.box_delta)];
        let heads = [Some(&self.cls_delta), self.iou_delta.as_ref()];
        let ok = |t: &Tensor| t.device() == dev && t.dtype() == want;
        convs.into_iter().chain(heads).flatten().all(|c| ok(&c.weight) && c.bias.as_ref().is_none_or(ok))
            && self.steps.items().iter().all(|s| ok(&s.step_gamma) && ok(&s.bias))
            && [&self.in_proj, &self.dw_conv].iter().all(|c| c.bias.is_some())
            && edge_proj.bias.is_none()
    }

    /// Every cached tensor inference in `dt` may read, built now: [`folo_gpu::ForwardPlans`] refuses to record a
    /// pass that reads a cache it was not told about.
    pub(crate) fn plan_tensors(&self, dev: Device, dt: DType) -> Result<Vec<Tensor>> {
        let mut out = vec![self.bins_on(dev)?];
        for k in 0..self.loops {
            out.extend(self.folded_dw(k, dev, dt)?.into_iter().flat_map(|(w, b)| [w, b]));
        }
        let shape = [1, self.c_box, 1, 1];
        if !dev.is_cpu()
            && self.fused_params(dev, dt)
            && folo_gpu::fdr_refine_supported(dev, dt, shape, self.reg_max, self.c_edge)
        {
            let w = with_no_grad(|| with_autocast(false, || self.fused_weights(dt)))?;
            out.extend([w.w_in.clone(), w.b_in.clone()]);
            out.extend(w.tables.iter().cloned());
        }
        Ok(out)
    }

    fn fused_weights(&self, dt: DType) -> Result<Arc<FusedWeights>> {
        let edge_proj = self.edge_proj.as_ref().expect("checked by fused_dtype");
        let (b_in, b_dw) = (self.in_proj.bias.as_ref(), self.dw_conv.bias.as_ref());
        let (b_in, b_dw) = (b_in.expect("checked by fused_dtype"), b_dw.expect("checked by fused_dtype"));
        let steps = self.steps.items();
        let mut ps = vec![&self.in_proj.weight, b_in, &edge_proj.weight, &self.dw_conv.weight, b_dw];
        ps.extend([&self.box_delta.weight, &self.cls_delta.weight]);
        ps.extend(self.iou_delta.as_ref().map(|c| &c.weight));
        ps.extend(steps.iter().flat_map(|s| [&s.step_gamma, &s.bias]));
        let key: WeightKey = (b_in.device(), dt, ps.iter().map(|t| (t.id(), t.storage_version())).collect());
        if let Some(w) = self.fused_cache.read().expect("fused_cache lock").as_ref()
            && w.key == key
        {
            return Ok(w.clone());
        }
        let w = Arc::new(FusedWeights {
            w_in: Tensor::cat(&[&self.in_proj.weight.detach(), &edge_proj.weight.detach()], 1)?
                .to_dtype(dt)?,
            b_in: as_dtype(b_in, dt)?,
            tables: steps
                .iter()
                .map(|s| folo_gpu::fdr_dwfilm_table(&self.dw_conv.weight, b_dw, &s.step_gamma, &s.bias))
                .collect::<folo_core::Result<_>>()?,
            backward: Mutex::default(),
            key,
        });
        *self.fused_cache.write().expect("fused_cache lock") = Some(w.clone());
        Ok(w)
    }

    /// Step `k`'s hidden map without recording gradients, or `None` when the separate ops must run.
    pub(super) fn fused_hidden(&self, k: usize, f: StepFeats<'_>, boxes: &Tensor) -> Result<Option<Tensor>> {
        let Some(dt) = self.fused_dtype(f, boxes, [None, None]) else { return Ok(None) };
        with_autocast(false, || {
            let w = self.fused_weights(dt)?;
            let (edges, _) = folo_gpu::fdr_edge_summary(boxes, f.edge, false)?;
            let pre = Tensor::conv2d_act_cat(&[f.feat_box, &edges], &w.w_in, Some(&w.b_in), &CONV1X1, None)?;
            drop(edges);
            Ok(Some(folo_gpu::fdr_dwfilm(&pre, f.cls_ctx, &w.tables[k])?))
        })
    }

    /// Step `k` as one operation, differentiable when gradients are recorded. `Err(logits)` hands the logits
    /// back when the separate ops must run.
    pub(super) fn fused_step(
        &self,
        k: usize,
        f: StepFeats<'_>,
        x: StepLogits,
    ) -> Result<std::result::Result<StepLogits, StepLogits>> {
        let iou_delta = self.iou_delta.as_ref().filter(|_| x.iou.is_some());
        let Some(dt) = self.fused_dtype(f, &x.boxes, [x.cls.as_ref(), x.iou.as_ref()]) else {
            return Ok(Err(x));
        };
        let record = is_grad_enabled();
        let edge_grad = record && f.edge.requires_grad();
        let forward = || -> Result<(Option<StepTape>, StepLogits)> {
            let w = self.fused_weights(dt)?;
            let (edges, dist) = folo_gpu::fdr_edge_summary(&x.boxes, f.edge, edge_grad)?;
            let pre = Tensor::conv2d_act_cat(&[f.feat_box, &edges], &w.w_in, Some(&w.b_in), &CONV1X1, None)?;
            // Without a backward each map returns to the pool before the next one is allocated.
            let edges = record.then_some(edges);
            let h = folo_gpu::fdr_dwfilm(&pre, f.cls_ctx, &w.tables[k])?;
            let tape = edges.map(|edges| StepTape { w, edges, dist, pre, h: h.clone() });
            let add = |conv: &Conv2d, base: &Tensor| -> Result<Tensor> {
                let bias = conv.bias.as_ref().map(|b| as_dtype(b, dt)).transpose()?;
                Ok(h.conv2d_add(&as_dtype(&conv.weight, dt)?, bias.as_ref(), base, &CONV1X1)?)
            };
            let out = StepLogits {
                boxes: add(&self.box_delta, &x.boxes)?,
                cls: x.cls.as_ref().map(|t| add(&self.cls_delta, t)).transpose()?,
                iou: match (&x.iou, iou_delta) {
                    (Some(t), Some(conv)) => Some(add(conv, t)?),
                    (t, _) => t.clone(),
                },
            };
            Ok((tape, out))
        };
        let (tape, out) = with_no_grad(|| with_autocast(false, forward))?;
        match tape {
            Some(tape) => self.record_step(k, f, x, out, iou_delta, tape).map(Ok),
            None => Ok(Ok(out)),
        }
    }

    fn record_step(
        &self,
        k: usize,
        f: StepFeats<'_>,
        x: StepLogits,
        out: StepLogits,
        iou_delta: Option<&Conv2d>,
        tape: StepTape,
    ) -> Result<StepLogits> {
        let (c, reg_max, step) = (self.c_box, self.reg_max, &self.steps.items()[k]);
        let edge_proj = self.edge_proj.as_ref().expect("checked by fused_dtype");
        let cls_delta = x.cls.as_ref().map(|_| &self.cls_delta);
        // Inputs in the order the backward returns their gradients.
        let mut inputs = Inputs::default();
        let (i_feat, i_edge) = (inputs.push(f.feat_box), inputs.push(f.edge));
        let i_ctx = f.cls_ctx.map(|t| inputs.push(t));
        let iou_in = x.iou.as_ref().filter(|_| iou_delta.is_some());
        let logits = [Some(&x.boxes), x.cls.as_ref(), iou_in].map(|t| t.map(|t| inputs.push(t)));
        let i_in = (inputs.push(&self.in_proj.weight), self.in_proj.bias.as_ref().map(|b| inputs.push(b)));
        let i_edge_proj = inputs.push(&edge_proj.weight);
        let i_film = [
            Some(&self.dw_conv.weight),
            self.dw_conv.bias.as_ref(),
            Some(&step.step_gamma),
            Some(&step.bias),
        ]
        .map(|t| inputs.push(t.expect("checked by fused_dtype")));
        let heads = [Some(&self.box_delta), cls_delta, iou_delta];
        let i_heads =
            heads.map(|m| m.map(|m| (inputs.push(&m.weight), m.bias.as_ref().map(|b| inputs.push(b)))));
        let head_w = heads.map(|m| m.map(|m| m.weight.detach()));
        let edge_ch = edge_proj.weight.dims()[1];

        let need: Vec<bool> = inputs.0.iter().map(|t| t.requires_grad()).collect();
        let any = |ids: &[usize]| ids.iter().any(|&i| need[i]);
        let below_pre = any(&[i_feat, i_edge, i_in.0, i_edge_proj]) || logits[0].is_some_and(|i| need[i]);
        let need_edges = any(&[i_edge]) || logits[0].is_some_and(|i| need[i]);
        let need_dz = below_pre || i_in.1.is_some_and(|i| need[i]) || i_ctx.is_some_and(|i| need[i]);
        let need_h = need_dz || any(&i_film);
        let (feat, edge, boxes) = (f.feat_box.detach(), f.edge.detach(), x.boxes.detach());
        let ctx = f.cls_ctx.map(Tensor::detach);

        let outs = [Some(&out.boxes), out.cls.as_ref(), out.iou.as_ref().filter(|_| iou_delta.is_some())];
        let present: Vec<Tensor> = outs.iter().flatten().map(|t| (*t).clone()).collect();
        // `multi_output` takes a fixed count; absent logits repeat the box output and never receive a gradient.
        let slots: [Tensor; 3] = std::array::from_fn(|i| outs[i].unwrap_or(&present[0]).clone());
        let n_inputs = need.len();
        let [boxes_y, cls_y, iou_y] =
            multi_output("fdr_refine_step", &inputs.0, &inputs.0, slots, move |gs: [Option<Tensor>; 3]| {
                with_autocast(false, || {
                    let mut grads: Vec<Option<Tensor>> = vec![None; n_inputs];
                    let mut bits = 0;
                    for (i, g) in gs.iter().enumerate() {
                        let (Some(g), Some((iw, ib))) = (g, i_heads[i]) else { continue };
                        bits |= 1 << i;
                        if need[iw] {
                            let w = head_w[i].as_ref().expect("output head");
                            grads[iw] = Some(conv_weight_grad(&tape.h, g, w.shape().clone(), &CONV1X1)?);
                        }
                        if let Some(ib) = ib.filter(|&ib| need[ib]) {
                            grads[ib] = Some(bias_grad(g)?);
                        }
                        if i > 0 {
                            grads[logits[i].expect("residual logits")] = Some(g.clone());
                        }
                    }
                    let i_box = logits[0].expect("box logits");
                    if bits == 0 || !need_h {
                        grads[i_box] = gs[0].clone();
                        return Ok(grads);
                    }
                    let parts: Vec<&Tensor> = gs.iter().flatten().collect();
                    let dh =
                        Tensor::conv2d_act_cat(&parts, &tape.w.heads(&head_w, bits)?, None, &CONV1X1, None)?;
                    let table = &tape.w.tables[k];
                    let (dz, film) = folo_gpu::fdr_dwfilm_backward(&tape.pre, ctx.as_ref(), &dh, table)?;
                    drop(dh);
                    for (i, g) in i_film.into_iter().zip(film) {
                        grads[i] = Some(g);
                    }
                    if let Some(i) = i_ctx.filter(|&i| need[i]) {
                        grads[i] = Some(dz.clone());
                    }
                    if let Some(i) = i_in.1.filter(|&i| need[i]) {
                        grads[i] = Some(bias_grad(&dz)?);
                    }
                    if need[i_in.0] || need[i_edge_proj] {
                        let rest = [c, SUMMARY + edge_ch, 1, 1];
                        let d_rest = conv_weight_grad(&tape.edges, &dz, rest, &CONV1X1)?;
                        if need[i_in.0] {
                            let d_feat = conv_weight_grad(&feat, &dz, [c, c, 1, 1], &CONV1X1)?;
                            grads[i_in.0] = Some(Tensor::cat(&[&d_feat, &d_rest.narrow(1, 0, SUMMARY)?], 1)?);
                        }
                        if need[i_edge_proj] {
                            grads[i_edge_proj] = Some(d_rest.narrow(1, SUMMARY, edge_ch)?.contiguous()?);
                        }
                    }
                    if !need[i_feat] && !need_edges {
                        return Ok(grads);
                    }
                    let (w_feat, w_rest) = tape.w.split(c)?;
                    if need[i_feat] {
                        grads[i_feat] = Some(conv_input_grad(&dz, &w_feat, &feat, &CONV1X1)?);
                    }
                    if need_edges {
                        let d_edges = conv_input_grad(&dz, &w_rest, &tape.edges, &CONV1X1)?;
                        drop(dz);
                        if need[i_box] {
                            let res = match &gs[0] {
                                Some(g) => g.clone(),
                                None => Tensor::zeros_like(&boxes)?,
                            };
                            grads[i_box] =
                                Some(folo_gpu::fdr_edge_summary_backward(&boxes, &edge, &d_edges, &res)?);
                        }
                        if let (true, Some(dist)) = (need[i_edge], &tape.dist) {
                            grads[i_edge] = Some(folo_gpu::fdr_edge_feat_backward(dist, &d_edges, reg_max)?);
                        }
                    }
                    Ok(grads)
                })
            })?;
        Ok(StepLogits {
            boxes: boxes_y,
            cls: out.cls.map(|_| cls_y),
            iou: if iou_delta.is_some() { Some(iou_y) } else { out.iou.and(x.iou) },
        })
    }
}

/// Maps a recorded step keeps for its backward.
struct StepTape {
    w: Arc<FusedWeights>,
    /// Summary and edge samples `[B, 8 + 4·C_e, H, W]`.
    edges: Tensor,
    /// Unrounded edge distances, kept when the edge features need a gradient.
    dist: Option<Tensor>,
    /// Sum of the input projections `[B, C, H, W]`.
    pre: Tensor,
    /// Hidden map the output heads read.
    h: Tensor,
}

/// Operation inputs, addressed by position.
#[derive(Default)]
struct Inputs<'a>(Vec<&'a Tensor>);

impl<'a> Inputs<'a> {
    fn push(&mut self, t: &'a Tensor) -> usize {
        self.0.push(t);
        self.0.len() - 1
    }
}

#[cfg(test)]
mod tests {
    use super::super::randomize_fdr;
    use super::*;
    use crate::model::blocks::Init;
    use crate::model::v2::{FoloV2Config, FoloV2Model};
    use crate::test_util::{copy_uniform, f32v, private_gpu_context};
    use folo_core::rng::Rng;
    use folo_core::testing::{GradCheck, grad_check_with};
    use folo_core::{Error as CoreError, Grads};
    use folo_gpu::{GpuContext, GpuOptions};
    use folo_nn::{GradScaler, Module, ScaleUpdate, unscale_};
    use std::cell::Cell;

    thread_local! {
        /// Makes this thread refine with the separate ops, the reference for the fused step.
        pub(super) static SEPARATE_OPS: Cell<bool> = const { Cell::new(false) };
    }

    const DIMS: [usize; 3] = [2, 18, 13];

    fn head(dev: Device, cls_ctx: bool, iou: bool) -> LoopedFdrHead {
        let mut rng = Rng::seed(2921);
        let mut fdr =
            LoopedFdrHead::new_with_options(16, 12, 16, 5, 2, iou, cls_ctx, true, &mut Init::new(&mut rng))
                .unwrap();
        randomize_fdr(&fdr, 0.2, 0.6, 0.25, &mut rng);
        fdr.to_device(dev).unwrap();
        fdr
    }

    /// `[feat_box, feat_cls, box, class, IoU]` values shared by every device and dtype.
    fn values(spread: f32) -> [Tensor; 5] {
        let mut rng = Rng::seed(2922);
        let [b, h, w] = DIMS;
        [(16, 1.0), (12, 1.0), (64, spread), (5, 1.0), (1, 1.0)]
            .map(|(c, a)| Tensor::rand_uniform([b, c, h, w], -a, a, &mut rng))
    }

    /// Which outputs exist, and which contribute to the loss.
    #[derive(Clone, Copy, Debug)]
    struct Mode {
        cls_ctx: bool,
        iou: bool,
        cls: bool,
        final_loss: bool,
    }

    struct Pass {
        outs: Vec<Tensor>,
        grads: Grads,
        leaves: [Tensor; 5],
        fdr: LoopedFdrHead,
    }

    fn pass(dev: Device, amp: bool, scale: f32, m: Mode, vals: &[Tensor; 5]) -> Pass {
        let fdr = head(dev, m.cls_ctx, m.iou);
        let dt = if amp { DType::F16 } else { DType::F32 };
        let on = |t: &Tensor| t.to_device(dev).unwrap().to_dtype(dt).unwrap().detach();
        let leaves = vals.each_ref().map(|t| on(t).requires_grad_());
        let [fb, fc, bx, cx, ix] = leaves.clone();
        let outs = with_autocast(amp, || {
            let (b, c, i, aux) =
                fdr.refine_loop(&fb, Some(&fc), bx, m.cls.then_some(cx), m.iou.then_some(ix), true).unwrap();
            let last = m.final_loss.then_some(b).into_iter().chain(c).chain(i).filter(|_| m.final_loss);
            aux.into_iter().chain(last).collect::<Vec<_>>()
        });
        let mut rng = Rng::seed(2923);
        let mut loss: Option<Tensor> = None;
        for y in &outs {
            let g = on(&Tensor::rand_uniform(y.shape().clone(), -0.1, 0.1, &mut rng));
            let t = y.mul(&g).unwrap().sum_all().unwrap().to_dtype(DType::F32).unwrap();
            loss = Some(match loss {
                Some(l) => l.add(&t).unwrap(),
                None => t,
            });
        }
        let grads = loss.unwrap().mul_scalar(scale).unwrap().backward().unwrap();
        Pass { outs, grads, leaves, fdr }
    }

    #[track_caller]
    fn assert_near(got: &Tensor, want: &Tensor, scale: f32, tol: f32, tag: &str) {
        let (g, w) = (f32v(got), f32v(want));
        assert_eq!(g.len(), w.len(), "{tag}: length");
        let peak = w.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(0.1);
        for (i, (a, b)) in g.iter().zip(&w).enumerate() {
            assert!((a / scale - b).abs() <= tol * peak, "{tag}[{i}]: {} vs {b} (peak {peak})", a / scale);
        }
    }

    fn check(got: &Pass, want: &Pass, scale: f32, (tol, gtol): (f32, f32), tag: &str) {
        for (i, (g, w)) in got.outs.iter().zip(&want.outs).enumerate() {
            assert_near(g, w, 1.0, tol, &format!("{tag} out {i}"));
        }
        let pair = |g: Option<&Tensor>, w: Option<&Tensor>, name: &str| match (g, w) {
            (Some(g), Some(w)) => assert_near(g, w, scale, gtol, &format!("{tag} d_{name}")),
            (g, w) => assert_eq!(g.is_some(), w.is_some(), "{tag} d_{name}: presence"),
        };
        for (i, (g, w)) in got.leaves.iter().zip(&want.leaves).enumerate() {
            pair(got.grads.get(g), want.grads.get(w), &format!("input {i}"));
        }
        let want_params = want.fdr.named_parameters();
        for ((name, g), (_, w)) in got.fdr.named_parameters().iter().zip(&want_params) {
            pair(got.grads.get(g), want.grads.get(w), name);
        }
    }

    /// Largest and root-mean-square error of `got / scale`, relative to the peak of `want`.
    fn errors(got: &Tensor, want: &Tensor, scale: f32) -> [f32; 2] {
        let (g, w) = (f32v(got), f32v(want));
        let peak = w.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(0.1);
        let e: Vec<f32> = g.iter().zip(&w).map(|(a, b)| (a / scale - b).abs() / peak).collect();
        let rms = (e.iter().map(|e| e * e).sum::<f32>() / e.len() as f32).sqrt();
        [e.iter().fold(0.0, |m, &e| if e >= m { e } else { m }), rms]
    }

    /// F16 rounding moves edge samples across pixel centres, where their gradient jumps, so the fused step is
    /// held to the error the separate ops make in F16 against the same F32 reference.
    fn check_f16(got: &Pass, separate: &Pass, want: &Pass, scale: f32, tag: &str) {
        let near = |g: &Tensor, s: &Tensor, w: &Tensor, k: f32, floor: f32, name: &str| {
            let ([gm, gr], [sm, sr]) = (errors(g, w, k), errors(s, w, k));
            assert!(gm.is_finite() && gm <= (1.5 * sm).max(floor), "{tag} {name}: max {gm} vs {sm}");
            assert!(gr <= (1.25 * sr).max(floor / 4.0), "{tag} {name}: rms {gr} vs {sr}");
        };
        for (i, ((g, s), w)) in got.outs.iter().zip(&separate.outs).zip(&want.outs).enumerate() {
            near(g, s, w, 1.0, 2e-3, &format!("out {i}"));
        }
        let trip = |g: Option<&Tensor>, s: Option<&Tensor>, w: Option<&Tensor>, name: &str| match (g, s, w) {
            (Some(g), Some(s), Some(w)) => near(g, s, w, scale, 4e-3, &format!("d_{name}")),
            (g, s, w) => assert!(g.is_none() && s.is_none() && w.is_none(), "{tag} d_{name}: presence"),
        };
        for i in 0..got.leaves.len() {
            let grad = |p: &Pass| p.grads.get(&p.leaves[i]).cloned();
            trip(grad(got).as_ref(), grad(separate).as_ref(), grad(want).as_ref(), &format!("input {i}"));
        }
        let (gp, sp, wp) =
            (got.fdr.named_parameters(), separate.fdr.named_parameters(), want.fdr.named_parameters());
        for (((name, g), (_, s)), (_, w)) in gp.iter().zip(&sp).zip(&wp) {
            trip(got.grads.get(g), separate.grads.get(s), want.grads.get(w), name);
        }
    }

    const MODES: [Mode; 5] = [
        Mode { cls_ctx: true, iou: true, cls: true, final_loss: true },
        Mode { cls_ctx: true, iou: true, cls: false, final_loss: true },
        Mode { cls_ctx: false, iou: false, cls: false, final_loss: true },
        Mode { cls_ctx: false, iou: true, cls: true, final_loss: true },
        // Only the intermediate boxes reach the loss, so the last step gets no gradient at all.
        Mode { cls_ctx: true, iou: true, cls: true, final_loss: false },
    ];

    /// The CPU has no fused step, so it checks values and every gradient independently.
    #[test]
    fn fused_step_matches_separate_ops_on_the_cpu() {
        let Some((dev, ctx)) = private_gpu_context() else { return };
        if ctx.caps().max_storage_buffers < 7 {
            return;
        }
        for spread in [1.0, 6.0] {
            let vals = values(spread);
            for m in MODES {
                let want = pass(Device::Cpu, false, 1.0, m, &vals);
                let got = pass(dev, false, 1.0, m, &vals);
                check(&got, &want, 1.0, (2e-5, 1e-4), &format!("F32 spread={spread} {m:?}"));
                if ctx.caps().shader_f16 {
                    let got = pass(dev, true, 256.0, m, &vals);
                    SEPARATE_OPS.set(true);
                    let separate = pass(dev, true, 256.0, m, &vals);
                    SEPARATE_OPS.set(false);
                    check_f16(&got, &separate, &want, 256.0, &format!("AMP spread={spread} {m:?}"));
                }
            }
        }
        assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
    }

    /// Overflow in the fused step's F16 gradients must reach the leaves, where a `GradScaler` looks for it, and
    /// must not start at a lower scale than with the separate ops. At the scale both accept, gradients are right.
    #[test]
    fn grad_scaler_backs_off_no_further_than_with_separate_ops() {
        let Some((dev, ctx)) = private_gpu_context() else { return };
        if ctx.caps().max_storage_buffers < 7 || !ctx.caps().shader_f16 {
            return;
        }
        let run = |separate: bool, scale: f64, m: Mode, vals: &[Tensor; 5]| {
            SEPARATE_OPS.set(separate);
            let p = pass(dev, true, scale as f32, m, vals);
            SEPARATE_OPS.set(false);
            p
        };
        for (spread, m) in [(1.0, MODES[0]), (6.0, MODES[3])] {
            let vals = values(spread);
            let settle = |separate: bool| {
                let mut scaler = GradScaler::with_options(2f64.powi(24), 2.0, 0.5, 2000).unwrap();
                loop {
                    let p = run(separate, scaler.scale(), m, &vals);
                    let params = p.fdr.parameters();
                    let all = p.leaves.iter().chain(&params).filter_map(|t| p.grads.get(t));
                    let grads: Vec<Tensor> = all.map(|g| g.to_dtype(DType::F32).unwrap()).collect();
                    let grads: Vec<&Tensor> = grads.iter().collect();
                    let finite = unscale_(&grads, scaler.inv_scale()).unwrap();
                    if scaler.update(!finite) == ScaleUpdate::Kept {
                        return (scaler.scale(), scaler.skipped_steps());
                    }
                }
            };
            let ((fused, skipped), (separate, _)) = (settle(false), settle(true));
            assert!(skipped > 0, "a loss scale of 2^24 must overflow F16");
            assert!(fused >= separate, "{m:?}: settled at {fused}, separate ops at {separate}");
            let want = pass(Device::Cpu, false, 1.0, m, &vals);
            let at = |s: bool| run(s, separate, m, &vals);
            check_f16(&at(false), &at(true), &want, separate as f32, &format!("scale {separate} {m:?}"));
        }
    }

    /// A root gradient may be wider than the output it seeds. Its values count, not its bytes.
    #[test]
    fn an_f32_root_gradient_equals_the_same_f16_one() {
        let Some((dev, ctx)) = private_gpu_context() else { return };
        if ctx.caps().max_storage_buffers < 7 || !ctx.caps().shader_f16 {
            return;
        }
        let fdr = head(dev, true, true);
        let [fb, fc, bx, cx, ix] =
            values(1.0).map(|t| t.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().detach());
        let (b, c, i, _) =
            with_autocast(true, || fdr.refine_loop(&fb, Some(&fc), bx, Some(cx), Some(ix), false).unwrap());
        for (name, y) in [("box", b), ("class", c.unwrap()), ("IoU", i.unwrap())] {
            assert_eq!(y.dtype(), DType::F16);
            let seeded = |dt: DType| {
                let ones = Tensor::ones(y.shape().clone()).to_device(dev).unwrap().to_dtype(dt).unwrap();
                y.backward_with(&ones).unwrap()
            };
            let (wide, narrow) = (seeded(DType::F32), seeded(DType::F16));
            for (p_name, p) in fdr.named_parameters() {
                assert_eq!(wide.get(&p).map(f32v), narrow.get(&p).map(f32v), "{name} output: d_{p_name}");
            }
        }
    }

    #[test]
    fn fused_step_runs_without_shader_f16() {
        let opts = GpuOptions { enable_f16: false, tensor_cores: Some(false), ..GpuOptions::from_env() };
        let Ok(ctx) = GpuContext::with_options(&opts) else { return };
        if ctx.summary().device_type == "Cpu" || ctx.caps().max_storage_buffers < 7 {
            return;
        }
        let dev = Device::Gpu(61);
        folo_gpu::register(ctx.clone(), dev).unwrap();
        let (vals, m) = (values(2.0), MODES[0]);
        let got = pass(dev, false, 1.0, m, &vals);
        check(&got, &pass(Device::Cpu, false, 1.0, m, &vals), 1.0, (2e-5, 1e-4), "no shader-f16");
        assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
        ctx.release_memory().unwrap();
    }

    #[test]
    fn fused_step_passes_finite_differences() {
        let Some((dev, ctx)) = private_gpu_context() else { return };
        if ctx.caps().max_storage_buffers < 7 {
            return;
        }
        let mut rng = Rng::seed(2924);
        let mut fdr =
            LoopedFdrHead::new_with_options(4, 6, 4, 3, 2, true, true, true, &mut Init::new(&mut rng))
                .unwrap();
        randomize_fdr(&fdr, 0.35, 0.4, 0.2, &mut rng);
        fdr.to_device(dev).unwrap();
        let inputs = [(4, 0.8), (6, 0.8), (16, 1.2), (3, 1.0), (1, 0.8)]
            .map(|(c, a)| Tensor::rand_uniform([1, c, 5, 5], -a, a, &mut rng));
        grad_check_with(
            |v| {
                let v: Vec<Tensor> = v.iter().map(|t| t.to_device(dev)).collect::<folo_core::Result<_>>()?;
                let (b, c, i, _) = fdr
                    .refine_loop(
                        &v[0],
                        Some(&v[1]),
                        v[2].clone(),
                        Some(v[3].clone()),
                        Some(v[4].clone()),
                        false,
                    )
                    .map_err(|e| CoreError::Autograd(e.to_string()))?;
                Tensor::cat(&[b, c.unwrap(), i.unwrap()], 1)?.to_device(Device::Cpu)
            },
            &inputs,
            // Edge samples have kinks at pixel centres, so a small step and few of them.
            &GradCheck { eps: 4e-3, atol: 6e-3, rtol: 3e-2, max_checks: 24, seed: 2925 },
        )
        .unwrap();
    }

    #[test]
    fn frozen_parts_cost_nothing_and_in_place_writes_are_caught() {
        let Some((dev, ctx)) = private_gpu_context() else { return };
        if ctx.caps().max_storage_buffers < 7 {
            return;
        }
        let fdr = head(dev, true, true);
        let vals = values(1.0).map(|t| t.to_device(dev).unwrap());
        let run = |vals: &[Tensor; 5]| {
            let [fb, fc, bx, cx, ix] = vals.clone();
            let (b, ..) = fdr.refine_loop(&fb, Some(&fc), bx, Some(cx), Some(ix), false).unwrap();
            b.square().unwrap().sum_all().unwrap()
        };
        let names = |loss: &Tensor| {
            ctx.trace_begin();
            let g = loss.backward().unwrap();
            (g, ctx.trace_end().into_iter().map(|o| o.name).collect::<Vec<_>>())
        };
        // Inputs without gradients: the first step stops at its own parameters.
        let (g, ops) = names(&run(&vals));
        let count = |ops: &[&str], n: &str| ops.iter().filter(|&&o| o == n).count();
        assert_eq!(count(&ops, "fdr_dwfilm_bwd"), 2);
        assert_eq!(count(&ops, "fdr_edge_summary_bwd"), 1, "only the second step's boxes need a gradient");
        assert!(g.get(&fdr.in_proj.weight).is_some());
        // Only the box output head trains: no hidden gradient in the last step.
        for (name, p) in fdr.named_parameters() {
            p.set_requires_grad(name.starts_with("box_delta"));
        }
        let (g, _) = names(&run(&vals));
        assert!(g.get(&fdr.box_delta.weight).is_some() && g.get(&fdr.in_proj.weight).is_none());
        for p in fdr.parameters() {
            p.set_requires_grad(true);
        }
        for p in [&fdr.in_proj.weight, &fdr.dw_conv.weight, &fdr.steps.items()[0].step_gamma, &vals[0]] {
            let loss = run(&vals);
            with_no_grad(|| p.copy_from(&p.add_scalar(0.5).unwrap())).unwrap();
            assert!(matches!(loss.backward(), Err(CoreError::ModifiedInPlace { .. })));
        }
    }

    /// Without gradients the fused hidden map serves native F16 and F32, and follows every weight update.
    #[test]
    fn fused_inference_tracks_weights_in_every_dtype() {
        let Some((dev, ctx)) = private_gpu_context() else { return };
        if ctx.caps().max_storage_buffers < 7 {
            return;
        }
        let vals = values(2.0);
        let mut rng = Rng::seed(2926);
        let dtypes: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
        for &dt in dtypes {
            let (cpu, mut fdr) = (head(Device::Cpu, true, true), head(dev, true, true));
            fdr.to_dtype(dt).unwrap();
            let on = vals.each_ref().map(|t| t.to_device(dev).unwrap().to_dtype(dt).unwrap());
            let refine = |f: &LoopedFdrHead, v: &[Tensor; 5]| {
                let [fb, fc, bx, cx, ix] = v.clone();
                with_no_grad(|| f.refine_loop(&fb, Some(&fc), bx, Some(cx), Some(ix), false).unwrap())
            };
            let targets = [
                |f: &LoopedFdrHead| f.dw_conv.weight.clone(),
                |f: &LoopedFdrHead| f.steps.items()[1].step_gamma.clone(),
                |f: &LoopedFdrHead| f.edge_proj.as_ref().unwrap().weight.clone(),
                |f: &LoopedFdrHead| f.in_proj.bias.clone().unwrap(),
            ];
            for pick in targets {
                copy_uniform(&pick(&cpu), -0.4, 0.4, &mut rng);
                with_no_grad(|| {
                    let src = pick(&cpu).to_device(dev).unwrap().to_dtype(dt).unwrap();
                    pick(&fdr).copy_from(&src).unwrap();
                });
                let (want, got) = (refine(&cpu, &vals), refine(&fdr, &on));
                let tol = if dt == DType::F32 { 3e-5 } else { 6e-3 };
                assert_near(&got.0, &want.0, 1.0, tol, &format!("{dt:?} boxes"));
                assert_near(&got.1.unwrap(), &want.1.unwrap(), 1.0, tol, &format!("{dt:?} classes"));
                assert_near(&got.2.unwrap(), &want.2.unwrap(), 1.0, tol, &format!("{dt:?} IoU"));
            }
            let edge = fdr.project_edge_feat(&on[0]).unwrap().unwrap();
            let feats = StepFeats { feat_box: &on[0], edge: &edge, cls_ctx: None };
            assert!(with_no_grad(|| fdr.fused_hidden(0, feats, &on[2])).unwrap().is_some());
        }
    }

    /// A recorded forward replays with the fused weights it read, and records again after an update.
    #[test]
    fn forward_plans_replay_the_fused_step() {
        let Some((dev, ctx)) = private_gpu_context() else { return };
        if ctx.caps().max_storage_buffers < 7 {
            return;
        }
        let mut rng = Rng::seed(2927);
        let cfg = FoloV2Config::new("n", 3).unwrap().with_iou_head(true).with_fdr_loops(2);
        let cfg = cfg.with_fdr_cls_ctx(true).with_fdr_edge_sample(true);
        let mut m = FoloV2Model::with_rng(cfg, &mut rng).unwrap();
        randomize_fdr(m.head.fdr.as_ref().unwrap(), 0.2, 0.6, 0.25, &mut rng);
        m.eval();
        m.fuse().unwrap();
        m.to_device(dev).unwrap();
        let x = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        let run = |m: &FoloV2Model| with_no_grad(|| f32v(&m.forward(&x).unwrap().box_raw));
        let mut last = Vec::new();
        for round in 0..2 {
            m.set_forward_plans(false);
            ctx.trace_begin();
            let want = run(&m);
            let ops = ctx.trace_end();
            assert_eq!(
                ops.iter().filter(|o| o.name == "fdr_edge_summary_fwd").count(),
                6,
                "3 levels x 2 loops"
            );
            assert_ne!(want, last);
            m.set_forward_plans(true);
            let before = m.plans.replays();
            for _ in 0..4 {
                assert_eq!(run(&m), want, "round {round}");
            }
            assert_eq!(m.plans.refusal(), None);
            assert!(m.plans.replays() >= before + 2, "round {round}: {} replays", m.plans.replays() - before);
            last = want;
            let gamma = &m.head.fdr.as_ref().unwrap().steps.items()[0].step_gamma;
            with_no_grad(|| gamma.copy_from(&gamma.add_scalar(0.5).unwrap())).unwrap();
        }
    }
}
