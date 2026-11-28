//! Fused kernels behind the optional `Backend` hooks: Conv2d + bias + activation for inference, train-mode
//! BatchNorm + activation (forward and backward), and in-place optimizer updates. A backend without them
//! returns `NotSupported`; [`Tensor::conv2d_act`] then composes ordinary ops, and the other entry points
//! return `Ok(None)` / `Ok(false)` so the caller (folo-nn) can use its own path.

use smallvec::SmallVec;

use super::{with_views, with_views_dyn};
use crate::autograd::is_grad_enabled;
use crate::backend::{Conv2dParams, OptimStep, RunningUpdate, UnaryOp};
use crate::{DType, Error, Result, Shape, Tensor, no_grad};

/// What [`Tensor::batch_norm_act_train`] returns: the output and the per-channel statistics its backward needs.
#[derive(Debug, Clone)]
pub struct BatchNormTrain {
    /// `act((x − mean) · invstd · weight + bias)`, `[N, C, H, W]`.
    pub y: Tensor,
    /// Batch mean, `[C]`.
    pub mean: Tensor,
    /// `1 / sqrt(biased batch variance + eps)`, `[C]`.
    pub invstd: Tensor,
}

fn unsupported(e: &Error) -> bool {
    matches!(e, Error::NotSupported { .. })
}

/// The output shape of a valid conv2d, or `None` (the composite path then reports the exact error).
fn conv_out_shape(x: &Tensor, w: &Tensor, bias: Option<&Tensor>, p: &Conv2dParams) -> Option<Shape> {
    conv_out_shape_dims(x.dims4().ok()?, w, bias, p)
}

fn conv_out_shape_dims(
    (n, c, h, wi): (usize, usize, usize, usize),
    w: &Tensor,
    bias: Option<&Tensor>,
    p: &Conv2dParams,
) -> Option<Shape> {
    let (o, cg, kh, kw) = w.dims4().ok()?;
    let ok = p.groups > 0
        && !p.stride.contains(&0)
        && !p.dilation.contains(&0)
        && cg * p.groups == c
        && o % p.groups == 0
        && kh > 0
        && kw > 0
        && bias.is_none_or(|b| b.dims() == [o]);
    let [oh, ow] = if ok { p.output_hw(h, wi, kh, kw)? } else { return None };
    [o, oh, ow].iter().try_fold(n, |a, &b| a.checked_mul(b))?;
    Some(Shape::new(&[n, o, oh, ow]))
}

/// Whether a non-recording `conv2d_act` / `conv2d_act_cat` call should cast its `F32` operands to `F16`
/// under [`crate::autocast`] (matching [`Tensor::conv2d_with`]'s `casts(x) || casts(weight)` semantics).
fn can_autocast_conv2d(xs: &[&Tensor], weight: &Tensor, bias: Option<&Tensor>) -> bool {
    if crate::autocast::autocast_dtype() != Some(DType::F16) {
        return false;
    }
    let Some(&first) = xs.first() else { return false };
    let dev = first.device();
    if dev.is_cpu() || !first.backend().is_ok_and(|b| b.computes_f16()) {
        return false;
    }
    if !weight.dtype().is_float() || weight.device() != dev {
        return false;
    }
    if !xs.iter().all(|x| x.device() == dev && x.dtype().is_float()) {
        return false;
    }
    if !bias.is_none_or(|b| b.device() == dev && b.dtype().is_float()) {
        return false;
    }
    xs.iter().any(|x| x.dtype() == DType::F32)
        || weight.dtype() == DType::F32
        || bias.is_some_and(|b| b.dtype() == DType::F32)
}

impl Tensor {
    /// `act(conv2d(self, weight) + bias)` (`act = None` is the identity), the inference form of a fused
    /// Conv + BN + activation block. When nothing is being recorded (grad mode off, or no operand requires
    /// grad) and the backend has a fused kernel ([`crate::backend::Backend::conv2d_act`]), this is one kernel
    /// with bias and activation in the epilogue (under [`crate::autocast`] on an `F16`-capable backend, `F32`
    /// operands are cast to `F16` first so frozen/eval convs stay in `F16`); otherwise it is
    /// [`Tensor::conv2d_with`] then [`Tensor::unary`], with autograd.
    pub fn conv2d_act(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
    ) -> Result<Tensor> {
        let records = is_grad_enabled()
            && (self.requires_grad() || weight.requires_grad() || bias.is_some_and(Tensor::requires_grad));
        if !records && can_autocast_conv2d(&[self], weight, bias) {
            return self.conv2d_act_autocast(weight, bias, p, act);
        }
        let (dev, dt) = (self.device(), self.dtype());
        let uniform = weight.device() == dev
            && bias.is_none_or(|b| b.device() == dev && b.dtype() == dt)
            && weight.dtype() == dt
            && self.check_float("conv2d_act").is_ok();
        if !records
            && uniform
            && let Some(shape) = conv_out_shape(self, weight, bias, p)
        {
            let b = self.backend()?;
            let r = match bias {
                Some(bt) => {
                    with_views([self, weight, bt], [self.layout(), weight.layout(), bt.layout()], |v| {
                        b.conv2d_act(v[0], v[1], Some(v[2]), p, act)
                    })
                }
                None => with_views([self, weight], [self.layout(), weight.layout()], |v| {
                    b.conv2d_act(v[0], v[1], None, p, act)
                }),
            };
            match r {
                Ok(s) => return Tensor::wrap(s, shape, "conv2d_act"),
                Err(e) if unsupported(&e) => {}
                Err(e) => return Err(e),
            }
        }
        let y = self.conv2d_with(weight, bias, p)?;
        match act {
            Some(op) => y.unary(op),
            None => Ok(y),
        }
    }

    /// Non-recording autocast `conv2d_act`: casts the input to `F16`, uses the version-keyed `F16` shadow cache
    /// for `weight` and `bias`, and runs the fused `F16` `conv2d_act` kernel.
    fn conv2d_act_autocast(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
    ) -> Result<Tensor> {
        self.check_float("conv2d_act")?;
        weight.check_float("conv2d_act")?;
        if let Some(b) = bias {
            b.check_float("conv2d_act")?;
        }
        let _g = no_grad();
        let x16 = self.to_dtype(DType::F16)?;
        let w16 = weight.to_f16_cached()?;
        let b16 = bias.map(Tensor::to_f16_cached).transpose()?;
        x16.conv2d_act(&w16, b16.as_ref(), p, act)
    }

    /// [`Tensor::conv2d_act`] of `Tensor::cat(xs, 1)`. When nothing is being recorded and the backend has the
    /// kernel ([`crate::backend::Backend::conv2d_act_cat`]: the CPU, and the GPU for 1×1 convs), the conv reads
    /// each part in place and the concatenation is never written (under [`crate::autocast`] on an `F16`-capable
    /// backend, `F32` operands are cast to `F16` first so frozen/eval convs stay in `F16`); otherwise this is
    /// `cat` then [`Tensor::conv2d_act`], with autograd.
    pub fn conv2d_act_cat(
        xs: &[&Tensor],
        weight: &Tensor,
        bias: Option<&Tensor>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
    ) -> Result<Tensor> {
        let first = *xs.first().ok_or_else(|| Error::invalid_arg("conv2d_act_cat", "no inputs given"))?;
        if xs.len() == 1 {
            return first.conv2d_act(weight, bias, p, act);
        }
        let records = is_grad_enabled()
            && (xs.iter().any(|x| x.requires_grad())
                || weight.requires_grad()
                || bias.is_some_and(Tensor::requires_grad));
        if !records && can_autocast_conv2d(xs, weight, bias) {
            return Self::conv2d_act_cat_autocast(xs, weight, bias, p, act);
        }
        let (dev, dt) = (first.device(), first.dtype());
        let uniform = xs.iter().all(|x| x.device() == dev && x.dtype() == dt)
            && weight.device() == dev
            && weight.dtype() == dt
            && bias.is_none_or(|b| b.device() == dev && b.dtype() == dt)
            && first.check_float("conv2d_act_cat").is_ok();
        // Every part NCHW with the first one's N, H, W; the channel counts add up.
        let cat_dims = first.dims4().ok().and_then(|(n, mut c, h, w)| {
            for &x in &xs[1..] {
                let (n2, c2, h2, w2) = x.dims4().ok()?;
                if (n2, h2, w2) != (n, h, w) {
                    return None;
                }
                c = c.checked_add(c2)?;
            }
            Some((n, c, h, w))
        });
        if !records
            && uniform
            && let Some(shape) = cat_dims.and_then(|d| conv_out_shape_dims(d, weight, bias, p))
        {
            let b = first.backend()?;
            let mut ts: SmallVec<[&Tensor; 8]> = SmallVec::with_capacity(xs.len() + 2);
            ts.extend_from_slice(xs);
            ts.push(weight);
            ts.extend(bias);
            let r = with_views_dyn(&ts, |v| {
                let k = xs.len();
                b.conv2d_act_cat(&v[..k], v[k], v.get(k + 1).copied(), p, act)
            });
            match r {
                Ok(s) => return Tensor::wrap(s, shape, "conv2d_act_cat"),
                Err(e) if unsupported(&e) => {}
                Err(e) => return Err(e),
            }
        }
        Tensor::cat(xs, 1)?.conv2d_act(weight, bias, p, act)
    }

    /// Non-recording autocast `conv2d_act_cat`: casts inputs to `F16`, uses the version-keyed `F16` shadow cache
    /// for `weight` and `bias`, and runs the fused `F16` `conv2d_act_cat` kernel.
    fn conv2d_act_cat_autocast(
        xs: &[&Tensor],
        weight: &Tensor,
        bias: Option<&Tensor>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
    ) -> Result<Tensor> {
        for &x in xs {
            x.check_float("conv2d_act_cat")?;
        }
        weight.check_float("conv2d_act_cat")?;
        if let Some(b) = bias {
            b.check_float("conv2d_act_cat")?;
        }
        let _g = no_grad();
        let xs16: SmallVec<[Tensor; 8]> = xs.iter().map(|x| x.to_dtype(DType::F16)).collect::<Result<_>>()?;
        let refs: SmallVec<[&Tensor; 8]> = xs16.iter().collect();
        let w16 = weight.to_f16_cached()?;
        let b16 = bias.map(Tensor::to_f16_cached).transpose()?;
        Self::conv2d_act_cat(&refs, &w16, b16.as_ref(), p, act)
    }

    /// [`Tensor::conv2d_act`] where only the output sites `at` are needed: `at` is a `U32` vector on the same
    /// device of flat output indices `n · OH·OW + oy · OW + ox` (any order, repeats allowed). The result has the
    /// full output shape `[N, O, OH, OW]`, and **every other element is unspecified** (a backend may compute
    /// neighbours of the sites, leave garbage, or compute everything).
    ///
    /// A site's output depends **only** on `self` within its kernel's own receptive field (e.g., 3×3 window for
    /// a 3×3 conv, 1×1 column for a 1×1 conv), so `self` needs its true values there and nowhere else — garbage
    /// (even `NaN` or huge values) outside a site's receptive field never affects that site's output. On the CPU
    /// ([`crate::backend::Backend::conv2d_act_at`]):
    /// - Pointwise convs depend only on the sites' own columns.
    /// - Dense 3×3 stride-1 convs use Winograd F(2×2, 3×3) (never F(4×4)), where each output depends only on its
    ///   own 3×3 receptive field of the tile's 4×4 patch. On shapes where dense [`Tensor::conv2d_act`] uses
    ///   Winograd F(4×4), `conv2d_act_at` stays on F(2×2) to preserve strict 3×3 receptive-field isolation (use
    ///   [`Tensor::conv2d_act_at_tiles`] when full 6×6 tile patches are populated and bit-for-bit parity with
    ///   dense F(4×4) is needed); on all other shapes it matches dense [`Tensor::conv2d_act`] bit for bit.
    ///
    /// For image-contiguous CPU inputs (the common case, including channel slices), the sparse kernels do not read
    /// elements outside each site's tile/column at all; a non-contiguous view is copied to a contiguous buffer
    /// before kernel dispatch, though elements outside each site's receptive field still never affect that site.
    /// A backend without the kernel computes the dense [`Tensor::conv2d_act`]. Never recorded: call it under
    /// `no_grad` or on tensors that do not require grad.
    pub fn conv2d_act_at(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
        at: &Tensor,
    ) -> Result<Tensor> {
        self.conv2d_act_at_impl(weight, bias, p, act, at, false)
    }

    /// Tile-patched variant of [`Tensor::conv2d_act_at`] that permits Winograd F(4×4, 3×3) on the CPU
    /// ([`crate::backend::Backend::conv2d_act_at_tiles`]), matching dense [`Tensor::conv2d_act`] bit for bit at
    /// every site of `at` across all shapes.
    ///
    /// When CPU Winograd F(4×4, 3×3) applies (dense 3×3 stride-1 with `OH, OW >= 24`, `C >= 16`, `O >= 8`,
    /// `C + O <= 2048`, and `tiles >= 56 && C · O >= 2048` or `tiles >= 200`), its transforms combine inputs
    /// across each requested 4×4 tile's full 6×6 patch (`4·ty − pad_h .. 4·ty − pad_h + 6` by
    /// `4·tx − pad_w .. 4·tx − pad_w + 6`), so callers (such as candidate-first detection heads) must populate
    /// valid values across that 6×6 patch; elements outside those patches still never affect the requested sites.
    /// Never recorded: call it under `no_grad` or on tensors that do not require grad.
    pub fn conv2d_act_at_tiles(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
        at: &Tensor,
    ) -> Result<Tensor> {
        self.conv2d_act_at_impl(weight, bias, p, act, at, true)
    }

    fn conv2d_act_at_impl(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
        at: &Tensor,
        tiled: bool,
    ) -> Result<Tensor> {
        let op = if tiled { "conv2d_act_at_tiles" } else { "conv2d_act_at" };
        if is_grad_enabled()
            && (self.requires_grad() || weight.requires_grad() || bias.is_some_and(Tensor::requires_grad))
        {
            return Err(Error::invalid_arg(op, "not differentiable: call it under no_grad"));
        }
        if at.rank() != 1 || at.dtype() != DType::U32 {
            return Err(Error::invalid_shape(op, at.shape(), "sites must be a U32 vector"));
        }
        self.check_same_device(at, op)?;
        let (dev, dt) = (self.device(), self.dtype());
        let uniform = weight.device() == dev
            && bias.is_none_or(|b| b.device() == dev && b.dtype() == dt)
            && weight.dtype() == dt
            && self.check_float(op).is_ok();
        if uniform && let Some(shape) = conv_out_shape(self, weight, bias, p) {
            let b = self.backend()?;
            let mut ts: SmallVec<[&Tensor; 4]> = smallvec::smallvec![self, weight, at];
            ts.extend(bias);
            let r = with_views_dyn(&ts, |v| {
                if tiled {
                    b.conv2d_act_at_tiles(v[0], v[1], v.get(3).copied(), p, act, v[2])
                } else {
                    b.conv2d_act_at(v[0], v[1], v.get(3).copied(), p, act, v[2])
                }
            });
            match r {
                Ok(s) => return Tensor::wrap(s, shape, op),
                Err(e) if unsupported(&e) => {}
                Err(e) => return Err(e),
            }
        }
        self.conv2d_act(weight, bias, p, act)
    }

    /// [`Tensor::conv2d_act`] at the output pixels `sites` (`U32 [N, 1 + cap]` on the same device: per image a
    /// count, then up to `cap` pixels `oy·OW + ox`, as [`Tensor::detect_class_sites`] lists them), on backends
    /// with the kernel ([`crate::backend::Backend::conv2d_act_sites`]): `[N, O, cap]`, column `j` of image `n`
    /// (for `j < min(count, cap)`) bit for bit the dense conv's value at that image's `j`-th pixel on this batch;
    /// with `to_map`, the full `[N, O, OH, OW]` output holding those sites. Everything else is unspecified.
    /// `Ok(None)` on the other backends. Inference only: fails while recording gradients for an input.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_act_sites(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
        sites: &Tensor,
        to_map: bool,
    ) -> Result<Option<Tensor>> {
        const OP: &str = "conv2d_act_sites";
        if is_grad_enabled()
            && (self.requires_grad() || weight.requires_grad() || bias.is_some_and(Tensor::requires_grad))
        {
            return Err(Error::invalid_arg(OP, "not differentiable: call it under no_grad"));
        }
        let n = self.dims().first().copied().unwrap_or(0);
        let [sn, w] = *sites.dims() else {
            return Err(Error::invalid_shape(OP, sites.shape(), "sites must be [N, 1 + cap]"));
        };
        if sites.dtype() != DType::U32 || sn != n || w == 0 {
            return Err(Error::invalid_shape(OP, sites.shape(), "sites must be U32 [N, 1 + cap]"));
        }
        self.check_same_device(sites, OP)?;
        let (dev, dt) = (self.device(), self.dtype());
        let uniform = weight.device() == dev
            && bias.is_none_or(|b| b.device() == dev && b.dtype() == dt)
            && weight.dtype() == dt
            && self.check_float(OP).is_ok();
        let Some(shape) = conv_out_shape(self, weight, bias, p).filter(|_| uniform) else { return Ok(None) };
        let shape = if to_map { shape } else { Shape::new(&[n, shape.dims()[1], w - 1]) };
        let b = self.backend()?;
        let mut ts: SmallVec<[&Tensor; 4]> = smallvec::smallvec![self, weight, sites];
        ts.extend(bias);
        let r =
            with_views_dyn(&ts, |v| b.conv2d_act_sites(v[0], v[1], v.get(3).copied(), p, act, v[2], to_map));
        match r {
            Ok(s) => Ok(Some(Tensor::wrap(s, shape, OP)?)),
            Err(e) if unsupported(&e) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Fused train-mode BatchNorm over the channels of `self` (`[N, C, H, W]`, statistics over `N·H·W`)
    /// followed by `act` (`None` is the identity), on backends that have the kernels
    /// ([`crate::backend::Backend::batch_norm_act`]); `Ok(None)` on the others.
    ///
    /// `y = act((x − mean) · invstd · weight + bias)` with the batch mean and the biased variance. `running`
    /// is `(running_mean, running_var, momentum)`: both `[C]`, contiguous, updated in place (their storage
    /// version is bumped) with PyTorch's rule and the unbiased variance. The result is **not** recorded by
    /// autograd: wrap it with [`Tensor::custom_op`] and [`Tensor::batch_norm_act_train_backward`]. `self` (and `y`)
    /// may be `F16` on a backend that computes in it (mixed precision); the parameters, the running statistics and
    /// the returned `mean` / `invstd` are `F32`.
    pub fn batch_norm_act_train(
        &self,
        weight: &Tensor,
        bias: &Tensor,
        eps: f64,
        act: Option<UnaryOp>,
        running: Option<(&Tensor, &Tensor, f64)>,
    ) -> Result<Option<BatchNormTrain>> {
        const OP: &str = "batch_norm_act_train";
        let (n, c, h, w) =
            self.dims4().map_err(|_| Error::invalid_shape(OP, self.shape(), "input must be NCHW"))?;
        if n * h * w == 0 {
            return Err(Error::invalid_shape(OP, self.shape(), "needs at least one value per channel"));
        }
        // The data may be `F16` where the backend computes in it (mixed precision); parameters and statistics are
        // always `F32`.
        self.check_float(OP)?;
        let mut params: SmallVec<[&Tensor; 4]> = smallvec::smallvec![weight, bias];
        if let Some((rm, rv, _)) = running {
            params.extend([rm, rv]);
        }
        for t in &params {
            t.check_f32(OP)?;
            self.check_same_device(t, OP)?;
            if t.dims() != [c] {
                return Err(Error::ShapeMismatch {
                    op: OP,
                    lhs: self.shape().clone(),
                    rhs: t.shape().clone(),
                });
            }
        }
        let b = self.backend()?;
        let r = with_views([self, weight, bias], [self.layout(), weight.layout(), bias.layout()], |v| {
            let Some((rm, rv, momentum)) = running else {
                return b.batch_norm_act(v[0], v[1], v[2], eps as f32, act, None);
            };
            for t in [rm, rv] {
                if t.layout().contiguous_range() != Some(0..c) {
                    return Err(Error::invalid_shape(OP, t.shape(), "running statistics must be contiguous"));
                }
                if [self, weight, bias].iter().any(|o| o.same_storage(t)) {
                    return Err(Error::invalid_arg(OP, "running statistics share storage with an input"));
                }
            }
            if rm.same_storage(rv) {
                return Err(Error::invalid_arg(OP, "running mean and variance share a storage"));
            }
            // Versions are bumped only if the backend may have written (not on `NotSupported`), so a
            // fallback leaves graphs that saved the running statistics intact.
            let (mut gm, mut gv) = (rm.cell().write_unversioned(), rv.cell().write_unversioned());
            let up = RunningUpdate { mean: &mut gm, var: &mut gv, momentum: momentum as f32 };
            let r = b.batch_norm_act(v[0], v[1], v[2], eps as f32, act, Some(up));
            if !matches!(&r, Err(e) if unsupported(e)) {
                rm.cell().mark_modified();
                rv.cell().mark_modified();
            }
            r
        });
        let (y, mean, invstd) = match r {
            Ok(s) => s,
            Err(e) if unsupported(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
        Ok(Some(BatchNormTrain {
            y: Tensor::wrap(y, self.shape().clone(), OP)?,
            mean: Tensor::wrap(mean, Shape::new(&[c]), OP)?,
            invstd: Tensor::wrap(invstd, Shape::new(&[c]), OP)?,
        }))
    }

    /// The backward of [`Tensor::batch_norm_act_train`] for input `self`: `(dx, dweight, dbias)` from the
    /// output gradient `grad` and the forward's `mean` / `invstd`, or `Ok(None)` without a fused kernel.
    /// Not recorded by autograd (call it inside a `custom_op` backward).
    #[allow(clippy::too_many_arguments)]
    pub fn batch_norm_act_train_backward(
        &self,
        grad: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        mean: &Tensor,
        invstd: &Tensor,
        act: Option<UnaryOp>,
    ) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        const OP: &str = "batch_norm_act_train_backward";
        let (_, c, _, _) =
            self.dims4().map_err(|_| Error::invalid_shape(OP, self.shape(), "input must be NCHW"))?;
        if grad.shape() != self.shape() {
            return Err(Error::ShapeMismatch {
                op: OP,
                lhs: self.shape().clone(),
                rhs: grad.shape().clone(),
            });
        }
        self.check_float(OP)?;
        grad.check_float_like(self, OP)?;
        for t in [weight, bias, mean, invstd] {
            t.check_f32(OP)?;
        }
        for t in [grad, weight, bias, mean, invstd] {
            self.check_same_device(t, OP)?;
        }
        for t in [weight, bias, mean, invstd] {
            if t.dims() != [c] {
                return Err(Error::ShapeMismatch {
                    op: OP,
                    lhs: self.shape().clone(),
                    rhs: t.shape().clone(),
                });
            }
        }
        let b = self.backend()?;
        let ts = [self, grad, weight, bias, mean, invstd];
        let r = with_views(ts, ts.map(Tensor::layout), |v| {
            b.batch_norm_act_backward(v[0], v[1], v[2], v[3], v[4], v[5], act)
        });
        let (dx, dw, db) = match r {
            Ok(s) => s,
            Err(e) if unsupported(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
        let cs = Shape::new(&[c]);
        Ok(Some((
            Tensor::wrap(dx, self.shape().clone(), OP)?,
            Tensor::wrap(dw, cs.clone(), OP)?,
            Tensor::wrap(db, cs, OP)?,
        )))
    }

    /// One in-place optimizer update of this parameter from `grad` with a fused kernel
    /// ([`crate::backend::Backend::optimizer_step`]); `state` is the momentum buffer (SGD with momentum),
    /// `[exp_avg, exp_avg_sq]` (AdamW) or empty (`Axpby`). Returns `Ok(false)`, touching nothing, when the
    /// backend has no such kernel or the tensors do not fit it (not all `F32` on one device, a tensor not
    /// contiguous from the start of its storage, or two of them sharing a storage); the caller then uses
    /// tensor ops. Like the other in-place updates it refuses a tensor that requires grad outside `no_grad`
    /// and bumps the storage versions it writes.
    pub fn optimizer_step_(&self, grad: &Tensor, state: &[&Tensor], step: &OptimStep) -> Result<bool> {
        const OP: &str = "optimizer_step_";
        if is_grad_enabled() && (self.requires_grad() || state.iter().any(|t| t.requires_grad())) {
            return Err(Error::Autograd(format!(
                "{OP}: in-place update of a tensor that requires grad; run it under no_grad()"
            )));
        }
        let want = match step {
            OptimStep::Sgd { .. } | OptimStep::SgdDecoupled { .. } => state.len() <= 1,
            OptimStep::AdamW { .. } => state.len() == 2,
            OptimStep::Axpby { .. } => state.is_empty(),
        };
        if !want {
            return Err(Error::invalid_arg(OP, format!("{} state tensors do not fit {step:?}", state.len())));
        }
        let n = self.numel();
        let dev = self.device();
        let fits = |t: &Tensor| {
            t.dtype() == DType::F32
                && t.device() == dev
                && t.shape() == self.shape()
                && t.layout().contiguous_range() == Some(0..n)
        };
        if grad.shape() != self.shape()
            || grad.dtype() != DType::F32
            || grad.device() != dev
            || !fits(self)
            || !state.iter().all(|t| fits(t))
        {
            return Ok(false);
        }
        let mut all: SmallVec<[&Tensor; 4]> = smallvec::smallvec![self, grad];
        all.extend_from_slice(state);
        for (i, a) in all.iter().enumerate() {
            if all[..i].iter().any(|b| a.same_storage(b)) {
                return Ok(false);
            }
        }
        let b = self.backend()?;
        let r = {
            let gr = grad.cell().read();
            let mut pw = self.cell().write_unversioned();
            let mut sw: SmallVec<[_; 2]> = state.iter().map(|t| t.cell().write_unversioned()).collect();
            let mut sm: SmallVec<[&mut crate::Storage; 2]> = sw.iter_mut().map(|g| &mut **g).collect();
            let r = b.optimizer_step(&mut pw, crate::backend::View::new(&gr, grad.layout()), &mut sm, step);
            // Bump versions only if the backend may have written, so a fallback keeps existing graphs valid.
            if !matches!(&r, Err(e) if unsupported(e)) {
                for t in std::iter::once(self).chain(state.iter().copied()) {
                    t.cell().mark_modified();
                }
            }
            r
        };
        match r {
            Ok(()) => Ok(true),
            Err(e) if unsupported(&e) => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Mixed precision: `self *= factor` in place with one fused kernel
    /// ([`crate::backend::Backend::unscale_check`]), setting `flag` (a one-element `U32` tensor on the same
    /// device) to a nonzero value if any result is not finite; `flag` is never cleared, so one flag can collect
    /// several tensors. Returns `Ok(false)`, touching nothing, when the backend has no such kernel or the tensors
    /// do not fit it (`self` not `F32` or not contiguous from the start of its storage, `flag` not a contiguous
    /// one-element `U32`, the two sharing a storage); the caller then uses tensor ops. Like the other in-place
    /// updates it refuses a tensor that requires grad outside `no_grad` and bumps the versions it writes.
    pub fn unscale_check_(&self, factor: f32, flag: &Tensor) -> Result<bool> {
        const OP: &str = "unscale_check_";
        if is_grad_enabled() && (self.requires_grad() || flag.requires_grad()) {
            return Err(Error::Autograd(format!(
                "{OP}: in-place update of a tensor that requires grad; run it under no_grad()"
            )));
        }
        let fits = self.dtype() == DType::F32
            && self.layout().contiguous_range() == Some(0..self.numel())
            && flag.dtype() == DType::U32
            && flag.numel() == 1
            && flag.layout().contiguous_range() == Some(0..1)
            && flag.device() == self.device()
            && !self.same_storage(flag);
        if !fits {
            return Ok(false);
        }
        let b = self.backend()?;
        let r = {
            let mut xw = self.cell().write_unversioned();
            let mut fw = flag.cell().write_unversioned();
            let r = b.unscale_check(&mut xw, self.numel(), factor, &mut fw);
            if !matches!(&r, Err(e) if unsupported(e)) {
                self.cell().mark_modified();
                flag.cell().mark_modified();
            }
            r
        };
        match r {
            Ok(()) => Ok(true),
            Err(e) if unsupported(&e) => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// [`Tensor::optimizer_step_`] for many parameters with one update: `params[i]` from `grads[i]` with the state
    /// tensors `states[i]`, through the backend's multi-tensor kernel
    /// ([`crate::backend::Backend::optimizer_step_many`]; the GPU updates 16 tensors per dispatch). The arithmetic
    /// per element is that of `optimizer_step_`. Returns `Ok(false)`, touching nothing, when the backend has no
    /// such kernel or any tensor does not fit one (as for `optimizer_step_`, and every tensor on one device, no
    /// written storage used twice and no gradient on a written storage; gradients, only read, may share one, as the
    /// views of one batched result do); the caller then updates them one by one.
    pub fn optimizer_step_many_(
        params: &[&Tensor],
        grads: &[&Tensor],
        states: &[Vec<&Tensor>],
        step: &OptimStep,
    ) -> Result<bool> {
        const OP: &str = "optimizer_step_many_";
        if params.len() != grads.len() || params.len() != states.len() {
            return Err(Error::invalid_arg(
                OP,
                format!("{} parameters, {} gradients, {} states", params.len(), grads.len(), states.len()),
            ));
        }
        let Some(first) = params.first() else { return Ok(true) };
        let mutated = params.iter().copied().chain(states.iter().flatten().copied());
        if is_grad_enabled() && mutated.clone().any(|t| t.requires_grad()) {
            return Err(Error::Autograd(format!(
                "{OP}: in-place update of a tensor that requires grad; run it under no_grad()"
            )));
        }
        for s in states {
            let want = match step {
                OptimStep::Sgd { .. } | OptimStep::SgdDecoupled { .. } => s.len() <= 1,
                OptimStep::AdamW { .. } => s.len() == 2,
                OptimStep::Axpby { .. } => s.is_empty(),
            };
            if !want || s.len() != states[0].len() {
                return Err(Error::invalid_arg(OP, format!("{} state tensors do not fit {step:?}", s.len())));
            }
        }
        let dev = first.device();
        for ((p, g), s) in params.iter().zip(grads).zip(states) {
            let n = p.numel();
            let fits = |t: &Tensor| {
                t.dtype() == DType::F32
                    && t.device() == dev
                    && t.shape() == p.shape()
                    && t.layout().contiguous_range() == Some(0..n)
            };
            if g.shape() != p.shape() || g.dtype() != DType::F32 || g.device() != dev || !fits(p) {
                return Ok(false);
            }
            if !s.iter().all(|t| fits(t)) {
                return Ok(false);
            }
        }
        let mut seen = std::collections::HashSet::new();
        if !mutated.clone().all(|t| seen.insert(std::sync::Arc::as_ptr(t.cell())))
            || grads.iter().any(|g| seen.contains(&std::sync::Arc::as_ptr(g.cell())))
        {
            return Ok(false);
        }
        let b = first.backend()?;
        let r = {
            // One read guard per gradient storage (taking a lock twice on one thread can deadlock).
            let mut slot = std::collections::HashMap::new();
            let mut gr = Vec::new();
            let gi: Vec<usize> = grads
                .iter()
                .map(|g| {
                    *slot.entry(std::sync::Arc::as_ptr(g.cell())).or_insert_with(|| {
                        gr.push(g.cell().read());
                        gr.len() - 1
                    })
                })
                .collect();
            let mut pw: Vec<_> = params.iter().map(|p| p.cell().write_unversioned()).collect();
            let mut sw: Vec<Vec<_>> =
                states.iter().map(|s| s.iter().map(|t| t.cell().write_unversioned()).collect()).collect();
            let mut items: Vec<crate::backend::OptimItem<'_>> = pw
                .iter_mut()
                .zip(&gi)
                .zip(grads)
                .zip(sw.iter_mut())
                .map(|(((p, &k), g), s)| crate::backend::OptimItem {
                    param: p,
                    grad: crate::backend::View::new(&gr[k], g.layout()),
                    state: s.iter_mut().map(|t| &mut **t).collect(),
                })
                .collect();
            let r = b.optimizer_step_many(&mut items, step);
            // Bump versions only if the backend may have written, so a fallback keeps existing graphs valid.
            if !matches!(&r, Err(e) if unsupported(e)) {
                for t in mutated {
                    t.cell().mark_modified();
                }
            }
            r
        };
        match r {
            Ok(()) => Ok(true),
            Err(e) if unsupported(&e) => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// [`Tensor::unscale_check_`] for many tensors into one flag, through the backend's multi-tensor kernel
    /// ([`crate::backend::Backend::unscale_check_many`]). Returns `Ok(false)`, touching nothing, when the backend
    /// has no such kernel or any tensor does not fit (as for `unscale_check_`, every tensor on the flag's device
    /// and no storage used twice); the caller then takes them one by one.
    pub fn unscale_check_many_(xs: &[&Tensor], factor: f32, flag: &Tensor) -> Result<bool> {
        const OP: &str = "unscale_check_many_";
        if is_grad_enabled() && (flag.requires_grad() || xs.iter().any(|t| t.requires_grad())) {
            return Err(Error::Autograd(format!(
                "{OP}: in-place update of a tensor that requires grad; run it under no_grad()"
            )));
        }
        let fits = flag.dtype() == DType::U32
            && flag.numel() == 1
            && flag.layout().contiguous_range() == Some(0..1)
            && xs.iter().all(|t| {
                t.dtype() == DType::F32
                    && t.device() == flag.device()
                    && t.layout().contiguous_range() == Some(0..t.numel())
            });
        let mut seen = std::collections::HashSet::new();
        if !fits || !xs.iter().copied().chain([flag]).all(|t| seen.insert(std::sync::Arc::as_ptr(t.cell()))) {
            return Ok(false);
        }
        if xs.is_empty() {
            return Ok(true);
        }
        let b = flag.backend()?;
        let r = {
            let mut xw: Vec<_> = xs.iter().map(|t| t.cell().write_unversioned()).collect();
            let mut fw = flag.cell().write_unversioned();
            let mut xm: Vec<&mut crate::Storage> = xw.iter_mut().map(|g| &mut **g).collect();
            let ns: Vec<usize> = xs.iter().map(|t| t.numel()).collect();
            let r = b.unscale_check_many(&mut xm, &ns, factor, &mut fw);
            if !matches!(&r, Err(e) if unsupported(e)) {
                for t in xs.iter().copied().chain([flag]) {
                    t.cell().mark_modified();
                }
            }
            r
        };
        match r {
            Ok(()) => Ok(true),
            Err(e) if unsupported(&e) => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Global-norm clipping's reductions over many tensors in one backend call
    /// ([`crate::backend::Backend::norm_partials_many`]; the GPU takes 16 tensors per dispatch): a 1-D `F32`
    /// tensor of partials, one per 256 elements of each tensor, whose maximum is the largest `|x|` (NaN propagating,
    /// as `max_all`) or whose sum is the sum of `((x * h) * h)^2`, every term rounded as
    /// `x.mul(h).mul(h).square()` would round it. Each partial is reduced in a fixed order, so the result is
    /// deterministic, but the summation order differs from per-tensor `sum_all`s. `Ok(None)` when the backend has
    /// no such kernel or a tensor does not fit (every tensor `F32`, contiguous from the start of its storage, on
    /// one device; `h` one `F32` element there); the caller then uses tensor ops.
    pub fn norm_partials_many(
        xs: &[&Tensor],
        op: crate::backend::NormReduce,
        h: Option<&Tensor>,
    ) -> Result<Option<Tensor>> {
        let Some(first) = xs.first() else { return Ok(None) };
        let dev = first.device();
        let dense = |t: &Tensor| {
            t.dtype() == DType::F32
                && t.device() == dev
                && t.layout().contiguous_range() == Some(0..t.numel())
        };
        if !xs.iter().all(|t| dense(t)) || !h.is_none_or(|h| dense(h) && h.numel() == 1) {
            return Ok(None);
        }
        let b = first.backend()?;
        let guards: Vec<_> = xs.iter().map(|t| t.cell().read()).collect();
        let hg = h.map(|h| h.cell().read());
        let views: Vec<crate::backend::View<'_>> =
            guards.iter().zip(xs).map(|(g, t)| crate::backend::View::new(g, t.layout())).collect();
        let hv = hg.as_ref().zip(h).map(|(g, t)| crate::backend::View::new(g, t.layout()));
        match b.norm_partials_many(&views, op, hv) {
            Ok(s) => {
                let n = xs.iter().map(|t| t.numel().div_ceil(256)).sum::<usize>();
                Ok(Some(Tensor::wrap(s, Shape::new(&[n]), "norm_partials_many")?))
            }
            Err(e) if unsupported(&e) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// `x = (x * f1) * f2` in place for every tensor of `xs`, with one-element `F32` factor tensors on the same
    /// device, through the backend's multi-tensor kernel ([`crate::backend::Backend::scale_many`]): the same
    /// values as `x.mul_assign(f1)` followed by `x.mul_assign(f2)`. Returns `Ok(false)`, touching nothing, when
    /// the backend has no such kernel or a tensor does not fit (as [`Tensor::unscale_check_many_`]; the factors
    /// one dense `F32` element each, no storage used twice); the caller then uses tensor ops.
    pub fn scale_many_(xs: &[&Tensor], f1: &Tensor, f2: &Tensor) -> Result<bool> {
        const OP: &str = "scale_many_";
        if is_grad_enabled() && xs.iter().any(|t| t.requires_grad()) {
            return Err(Error::Autograd(format!(
                "{OP}: in-place update of a tensor that requires grad; run it under no_grad()"
            )));
        }
        let dev = f1.device();
        let dense = |t: &Tensor| {
            t.dtype() == DType::F32
                && t.device() == dev
                && t.layout().contiguous_range() == Some(0..t.numel())
        };
        let fits = xs.iter().all(|t| dense(t)) && [f1, f2].iter().all(|f| dense(f) && f.numel() == 1);
        let mut seen = std::collections::HashSet::new();
        if !fits || !xs.iter().copied().chain([f1, f2]).all(|t| seen.insert(std::sync::Arc::as_ptr(t.cell())))
        {
            return Ok(false);
        }
        if xs.is_empty() {
            return Ok(true);
        }
        let b = f1.backend()?;
        let r = {
            let (g1, g2) = (f1.cell().read(), f2.cell().read());
            let mut xw: Vec<_> = xs.iter().map(|t| t.cell().write_unversioned()).collect();
            let mut xm: Vec<&mut crate::Storage> = xw.iter_mut().map(|g| &mut **g).collect();
            let ns: Vec<usize> = xs.iter().map(|t| t.numel()).collect();
            let v1 = crate::backend::View::new(&g1, f1.layout());
            let v2 = crate::backend::View::new(&g2, f2.layout());
            let r = b.scale_many(&mut xm, &ns, v1, v2);
            if !matches!(&r, Err(e) if unsupported(e)) {
                for t in xs {
                    t.cell().mark_modified();
                }
            }
            r
        };
        match r {
            Ok(()) => Ok(true),
            Err(e) if unsupported(&e) => Ok(false),
            Err(e) => Err(e),
        }
    }
}
