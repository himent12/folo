//! The device-kernel interface and runtime backend registry.
//!
//! Tensor ops validate arguments and record autograd in folo-core, then dispatch to the [`Backend`] for the
//! tensor's device. [`crate::cpu::CpuBackend`] is built in; GPU backends register via [`register_backend`].
//! Inputs arrive as [`View`]s (possibly strided or broadcast); outputs are fresh contiguous storages unless
//! stated otherwise. Compute ops take `F32` (and `F16` when [`Backend::computes_f16`] is true); indices are
//! `I64` or `U32`. Optional compute/fused/detector methods default to [`Error::NotSupported`].

mod types;

pub use types::*;

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, RwLock};

use crate::{CpuStorage, DType, Device, Error, Layout, Result, Shape, Storage};

/// Generates optional [`Backend`] trait methods whose default returns [`Error::NotSupported`].
macro_rules! unsupported_methods {
    ($($doc:literal fn $name:ident(&self $(, $arg:ident : $ty:ty)* $(,)?) -> Result<$ret:ty>;)*) => {
        $(#[doc = $doc] fn $name(&self $(, $arg: $ty)*) -> Result<$ret> {
            Err(Error::NotSupported { op: stringify!($name), backend: self.name() })
        })*
    };
}

/// Kernels for one kind of device. See the [module docs](self) for the contract.
#[allow(unused_variables, clippy::too_many_arguments)]
pub trait Backend: Send + Sync + 'static {
    /// Short name used in errors (`"cpu"`, `"wgpu"`).
    fn name(&self) -> &'static str;
    crate::short_fns! {
        fn synchronize(&self) -> Result<()> => Ok(()) => "Wait for all queued work on this backend and surface any asynchronous error.";
        fn computes_f16(&self) -> bool => false => "Whether compute ops accept `F16` data (CPU keeps `F16` for storage only).";
    }

    // ----- Memory (required) -----

    /// Contiguous buffer of `len` elements of `dtype` filled with `value`.
    fn full(&self, device: Device, dtype: DType, len: usize, value: f64) -> Result<Storage>;
    /// Contiguous buffer of `len` elements of `dtype` with unspecified contents; defaults to zeros.
    fn alloc_uninit(&self, device: Device, dtype: DType, len: usize) -> Result<Storage> {
        self.full(device, dtype, len, 0.0)
    }
    /// Copy host data to `device`.
    fn upload(&self, device: Device, data: &CpuStorage) -> Result<Storage>;
    /// Copy elements of `src` (in logical row-major order) to host memory.
    fn download(&self, src: View<'_>) -> Result<CpuStorage>;
    /// Contiguous copy of `src`, same dtype and device.
    fn copy_strided(&self, src: View<'_>) -> Result<Storage>;
    /// Write `src` into `dst` at `dst_layout` (same shape, non-broadcast).
    fn copy_into(&self, dst: &mut Storage, dst_layout: &Layout, src: View<'_>) -> Result<()>;
    /// Contiguous copy of `src` converted to `dtype` (floats to ints truncate toward zero and saturate).
    fn cast(&self, src: View<'_>, dtype: DType) -> Result<Storage>;
    /// Batch-convert `F32` views to contiguous `F16` storages in fewer kernel launches; defaults to per-view [`Backend::cast`].
    fn cast_many_f32_to_f16(&self, srcs: &[View<'_>]) -> Result<Vec<Storage>> {
        for v in srcs {
            if v.storage.dtype() != DType::F32 {
                return Err(Error::DTypeMismatch {
                    op: "cast_many_f32_to_f16",
                    expected: DType::F32,
                    got: v.storage.dtype(),
                });
            }
        }
        srcs.iter().map(|&v| self.cast(v, DType::F16)).collect()
    }

    // ----- Compute, fused, and detector ops (optional; default NotSupported) -----

    unsupported_methods! {
        "`op(x)` elementwise." fn unary(&self, op: UnaryOp, x: View<'_>) -> Result<Storage>;
        "Input gradient `grad * op'(x)` of a unary op." fn unary_backward(&self, op: UnaryOp, x: View<'_>, grad: View<'_>) -> Result<Storage>;
        "`op(a, b)` elementwise on already-broadcast views." fn binary(&self, op: BinaryOp, a: View<'_>, b: View<'_>) -> Result<Storage>;
        "`cond != 0 ? a : b` elementwise on already-broadcast views (`cond` is `F32` or `U8`)." fn where_cond(&self, cond: View<'_>, a: View<'_>, b: View<'_>) -> Result<Storage>;
        "Reduce `dim` (output keeps `dim` as size 1; `I64` for arg-reductions)." fn reduce(&self, op: ReduceOp, x: View<'_>, dim: usize) -> Result<Storage>;
        "Variance over `dim` (biased or Bessel-corrected; callers fall back to composite ops)." fn reduce_var(&self, x: View<'_>, dim: usize, unbiased: bool) -> Result<Storage>;
        "Numerically stable softmax (or log-softmax if `log`) along `dim`." fn softmax(&self, x: View<'_>, dim: usize, log: bool) -> Result<Storage>;
        "Gradient of [`Backend::softmax`] from forward output `y` (callers fall back to composite ops)." fn softmax_backward(&self, y: View<'_>, grad: View<'_>, dim: usize, log: bool) -> Result<Storage>;
        "Layer norm over last dim; returns `(y, mean [outer], rstd [outer])`." fn layer_norm(&self, x: View<'_>, weight: Option<View<'_>>, bias: Option<View<'_>>, eps: f32) -> Result<(Storage, Storage, Storage)>;
        "Gradient of [`Backend::layer_norm`]; returns `(dx, dweight, dbias)`." fn layer_norm_backward(&self, x: View<'_>, grad: View<'_>, weight: Option<View<'_>>, mean: View<'_>, rstd: View<'_>, need_weight: bool, need_bias: bool) -> Result<(Storage, Option<Storage>, Option<Storage>)>;
        "RMS norm over last dim; returns `(y, rstd [outer])`." fn rms_norm(&self, x: View<'_>, weight: Option<View<'_>>, eps: f32) -> Result<(Storage, Storage)>;
        "Gradient of [`Backend::rms_norm`]; returns `(dx, dweight)`." fn rms_norm_backward(&self, x: View<'_>, grad: View<'_>, weight: Option<View<'_>>, rstd: View<'_>, need_weight: bool) -> Result<(Storage, Option<Storage>)>;
        "Group norm over NCHW `[N, C, H, W]`; returns `(y, stats [N*G, 3])` where each row stores `(mean, rstd_scaled, scale)` with `rstd = rstd_scaled * scale`." fn group_norm(&self, x: View<'_>, num_groups: usize, weight: Option<View<'_>>, bias: Option<View<'_>>, eps: f32) -> Result<(Storage, Storage)>;
        "Gradient of [`Backend::group_norm`]; returns `(dx, dweight, dbias)` according to `(need_x, need_weight, need_bias)`." fn group_norm_backward(&self, x: View<'_>, grad: View<'_>, num_groups: usize, weight: Option<View<'_>>, stats: View<'_>, need_x: bool, need_weight: bool, need_bias: bool) -> Result<(Option<Storage>, Option<Storage>, Option<Storage>)>;
        "Fused GroupNorm + optional per-`(n, c)` FiLM `(1 + scale) * y + shift` + activation over NCHW `[N, C, H, W]`; returns `(y, stats [N*G, 3])`." fn group_norm_film_act(&self, x: View<'_>, num_groups: usize, weight: Option<View<'_>>, bias: Option<View<'_>>, film_scale: Option<View<'_>>, film_shift: Option<View<'_>>, eps: f32, act: NormAct) -> Result<(Storage, Storage)>;
        "Gradient of [`Backend::group_norm_film_act`]; returns `[dx, dweight, dbias, dfilm_scale, dfilm_shift]` according to `need`." fn group_norm_film_act_backward(&self, x: View<'_>, grad: View<'_>, num_groups: usize, weight: Option<View<'_>>, bias: Option<View<'_>>, film_scale: Option<View<'_>>, film_shift: Option<View<'_>>, stats: View<'_>, act: NormAct, need: [bool; 5]) -> Result<[Option<Storage>; 5]>;
        "Fused LayerNorm + per-batch AdaLN `(1 + scale) * y + shift` over `[B, ..., D]`; returns `(y, stats [outer, 2])` storing `(mean, rstd)`." fn layer_norm_adaln(&self, x: View<'_>, weight: Option<View<'_>>, bias: Option<View<'_>>, scale: Option<View<'_>>, shift: Option<View<'_>>, eps: f32) -> Result<(Storage, Storage)>;
        "Gradient of [`Backend::layer_norm_adaln`]; returns `[dx, dweight, dbias, dscale, dshift]` according to `need`." fn layer_norm_adaln_backward(&self, x: View<'_>, grad: View<'_>, weight: Option<View<'_>>, bias: Option<View<'_>>, scale: Option<View<'_>>, shift: Option<View<'_>>, stats: View<'_>, need: [bool; 5]) -> Result<[Option<Storage>; 5]>;
        "Fused SwiGLU `silu(gate) * up` on matching shapes." fn swiglu(&self, gate: View<'_>, up: View<'_>) -> Result<Storage>;
        "Gradient of [`Backend::swiglu`]; returns `(dgate, dup)` according to `(need_gate, need_up)`." fn swiglu_backward(&self, gate: View<'_>, up: View<'_>, grad: View<'_>, need_gate: bool, need_up: bool) -> Result<(Option<Storage>, Option<Storage>)>;
        "Fused SwiGLU over packed `[..., 2*H]` (`silu(x[..., :H]) * x[..., H:] -> [..., H]`)." fn swiglu_split(&self, gate_up: View<'_>) -> Result<Storage>;
        "Gradient of [`Backend::swiglu_split`]; returns `dgate_up [..., 2*H]`." fn swiglu_split_backward(&self, gate_up: View<'_>, grad: View<'_>) -> Result<Storage>;
        "Fused 2-D spatial rotary positional embedding over `[B, H, h * w, 4 * q]` (`cos_h`/`sin_h` `[h, q]`, `cos_w`/`sin_w` `[w, q]`; `inverse` rotates by `-sin`)." fn rope2d(&self, x: View<'_>, cos_h: View<'_>, sin_h: View<'_>, cos_w: View<'_>, sin_w: View<'_>, inverse: bool) -> Result<Storage>;
        "Fused QKV split + optional QK-RMSNorm + optional 2-D RoPE over `[B, N, 3*D]`; returns `(Q, K, V, Option<rstd_qk>)`." fn qkv_qk_norm_rope2d(&self, qkv: View<'_>, p: &QkvNormRopeParams<'_>) -> Result<(Storage, Storage, Storage, Option<Storage>)>;
        "Backward of [`Backend::qkv_qk_norm_rope2d`]; returns `(d_qkv, dw_q, dw_k)` according to `need`." fn qkv_qk_norm_rope2d_backward(&self, qkv: View<'_>, dq: Option<View<'_>>, dk: Option<View<'_>>, dv: Option<View<'_>>, rstd_qk: Option<View<'_>>, p: &QkvNormRopeParams<'_>, need: [bool; 3]) -> Result<(Option<Storage>, Option<Storage>, Option<Storage>)>;
        "Fused online-softmax FlashAttention over `[B, H, N, hd]` `(Q, K, V)`; returns `(O, Option<L>)`." fn flash_attn(&self, q: View<'_>, k: View<'_>, v: View<'_>, p: &FlashAttnParams) -> Result<(Storage, Option<Storage>)>;
        "Backward of [`Backend::flash_attn`]; returns `[dQ, dK, dV]` according to `need`." fn flash_attn_backward(&self, q: View<'_>, k: View<'_>, v: View<'_>, o: View<'_>, grad: View<'_>, lse: View<'_>, p: &FlashAttnParams, need: [bool; 3]) -> Result<[Option<Storage>; 3]>;
        "Batched matrix product `[B.., m, k] @ [B.., k, n] -> [B.., m, n]` (already broadcast)." fn matmul(&self, a: View<'_>, b: View<'_>) -> Result<Storage>;
        "2-D convolution of NCHW `x` with OIHW `w` and optional `[O]` `bias`." fn conv2d(&self, x: View<'_>, w: View<'_>, bias: Option<View<'_>>, p: &Conv2dParams) -> Result<Storage>;
        "Input gradient of conv2d for `input_shape`." fn conv2d_backward_input(&self, grad: View<'_>, w: View<'_>, input_shape: &Shape, p: &Conv2dParams) -> Result<Storage>;
        "Weight gradient of conv2d for `weight_shape`." fn conv2d_backward_weight(&self, x: View<'_>, grad: View<'_>, weight_shape: &Shape, p: &Conv2dParams) -> Result<Storage>;
        "Max pooling of NCHW; returns `(values, flat I64 indices h*W+w)`." fn max_pool2d(&self, x: View<'_>, p: &Pool2dParams) -> Result<(Storage, Storage)>;
        "Gradient of [`Backend::max_pool2d`] for `input_shape`." fn max_pool2d_backward(&self, grad: View<'_>, indices: View<'_>, input_shape: &Shape, p: &Pool2dParams) -> Result<Storage>;
        "Average pooling (padding zeros count in divisor)." fn avg_pool2d(&self, x: View<'_>, p: &Pool2dParams) -> Result<Storage>;
        "Gradient of [`Backend::avg_pool2d`]." fn avg_pool2d_backward(&self, grad: View<'_>, input_shape: &Shape, p: &Pool2dParams) -> Result<Storage>;
        "Adaptive average pooling to `out_hw`." fn adaptive_avg_pool2d(&self, x: View<'_>, out_hw: [usize; 2]) -> Result<Storage>;
        "Gradient of [`Backend::adaptive_avg_pool2d`]." fn adaptive_avg_pool2d_backward(&self, grad: View<'_>, input_shape: &Shape) -> Result<Storage>;
        "Nearest-neighbour upsampling of NCHW by `scale`." fn upsample_nearest2d(&self, x: View<'_>, scale: [usize; 2]) -> Result<Storage>;
        "Gradient of [`Backend::upsample_nearest2d`]." fn upsample_nearest2d_backward(&self, grad: View<'_>, scale: [usize; 2]) -> Result<Storage>;
        "Lossless 2x2 space-to-depth on NCHW `[B, C, 2*oh, 2*ow] -> [B, 4*C, oh, ow]` (ONNX `SpaceToDepth(2)` phase-major `[4, C]` order)." fn space_to_depth_2x2(&self, x: View<'_>) -> Result<Storage>;
        "Select 1-D `idx` entries along `dim` (any dtype)." fn index_select(&self, x: View<'_>, dim: usize, idx: View<'_>) -> Result<Storage>;
        "Copy of `x` with `src` slices added at 1-D `idx` along `dim`." fn index_add(&self, x: View<'_>, dim: usize, idx: View<'_>, src: View<'_>) -> Result<Storage>;
        "Gather `x` along `dim` at `idx` (output has `idx`'s shape)." fn gather(&self, x: View<'_>, dim: usize, idx: View<'_>) -> Result<Storage>;
        "Copy of `x` with `src` scatter-added along `dim` at `idx`." fn scatter_add(&self, x: View<'_>, dim: usize, idx: View<'_>, src: View<'_>) -> Result<Storage>;
        "`k` largest (or smallest) sorted entries along last dim as `(values, I64 indices)`." fn topk(&self, x: View<'_>, k: usize, largest: bool) -> Result<(Storage, Storage)>;
        "Inference `act(conv2d(x, w) + bias)` in one kernel." fn conv2d_act(&self, x: View<'_>, w: View<'_>, bias: Option<View<'_>>, p: &Conv2dParams, act: Option<UnaryOp>) -> Result<Storage>;
        "Fused `conv2d(x, w, bias, p) + res` adding `res` in F32 registers before store." fn conv2d_add(&self, x: View<'_>, w: View<'_>, bias: Option<View<'_>>, res: View<'_>, p: &Conv2dParams) -> Result<Storage>;
        "Algebraically exact 4-quadrant `Conv3x3(Upsample2x(x), w, bias)` (stride=1, pad=1, dilation=1, groups=1)." fn conv2d_up2x(&self, x: View<'_>, w: View<'_>, bias: Option<View<'_>>) -> Result<Storage>;
        "Input gradient of [`Backend::conv2d_up2x`] for coarse `input_shape`." fn conv2d_up2x_backward_input(&self, grad: View<'_>, w: View<'_>, input_shape: &Shape) -> Result<Storage>;
        "Weight gradient of [`Backend::conv2d_up2x`] for `weight_shape` stored as `out`." fn conv2d_up2x_backward_weight_as(&self, x: View<'_>, grad: View<'_>, weight_shape: &Shape, out: DType) -> Result<Storage>;
        "[`Backend::conv2d_act`] over channel concatenation of `xs` without materialising the cat." fn conv2d_act_cat(&self, xs: &[View<'_>], w: View<'_>, bias: Option<View<'_>>, p: &Conv2dParams, act: Option<UnaryOp>) -> Result<Storage>;
        "Sparse [`Backend::conv2d_act`] computing only output sites `at` (`U32 [S]`)." fn conv2d_act_at(&self, x: View<'_>, w: View<'_>, bias: Option<View<'_>>, p: &Conv2dParams, act: Option<UnaryOp>, at: View<'_>) -> Result<Storage>;
        "Sparse [`Backend::conv2d_act`] at per-image pixel list `sites` (`U32 [N, 1 + cap]`)." fn conv2d_act_sites(&self, x: View<'_>, w: View<'_>, bias: Option<View<'_>>, p: &Conv2dParams, act: Option<UnaryOp>, sites: View<'_>, to_map: bool) -> Result<Storage>;
        "Fused train-mode BatchNorm + optional activation; returns `(y, mean [C], invstd [C])`." fn batch_norm_act(&self, x: View<'_>, weight: View<'_>, bias: View<'_>, eps: f32, act: Option<UnaryOp>, running: Option<RunningUpdate<'_>>) -> Result<(Storage, Storage, Storage)>;
        "Gradient `(dx, dweight, dbias)` of [`Backend::batch_norm_act`]." fn batch_norm_act_backward(&self, x: View<'_>, grad: View<'_>, weight: View<'_>, bias: View<'_>, mean: View<'_>, invstd: View<'_>, act: Option<UnaryOp>) -> Result<(Storage, Storage, Storage)>;
        "In-place optimizer update of `param` from `grad` and `state`." fn optimizer_step(&self, param: &mut Storage, grad: View<'_>, state: &mut [&mut Storage], step: &OptimStep) -> Result<()>;
        "Batched [`Backend::optimizer_step`] over non-aliasing `items`." fn optimizer_step_many(&self, items: &mut [OptimItem<'_>], step: &OptimStep) -> Result<()>;
        "Batched [`Backend::optimizer_step`] over non-aliasing `items` with per-item `steps` (heterogeneous LLRD packing)." fn optimizer_step_many_hetero(&self, items: &mut [OptimItem<'_>], steps: &[OptimStep]) -> Result<()>;
        "In-place `x *= factor` over first `n` `F32` elements, setting `U32` `flag` nonzero on non-finite." fn unscale_check(&self, x: &mut Storage, n: usize, factor: f32, flag: &mut Storage) -> Result<()>;
        "Batched [`Backend::unscale_check`] over `xs` into one `flag`." fn unscale_check_many(&self, xs: &mut [&mut Storage], ns: &[usize], factor: f32, flag: &mut Storage) -> Result<()>;
        "Single-pass fused unscale (`x *= factor` when `factor != 1.0`) + scaled L2-norm + clip factors `(finite_scalar, f1, f2)`." fn unscale_norm_clip_prepare(&self, xs: &mut [&mut Storage], ns: &[usize], factor: f32, max_norm: f32) -> Result<(Storage, Storage, Storage)>;
        "Single-pass read-only scaled L2-norm returning `[2]` `F32` `(scale, sum_sq)`." fn scaled_norm_many(&self, xs: &[View<'_>]) -> Result<Storage>;
        "Global-norm partial reductions (1 per 256 elements) across `xs`." fn norm_partials_many(&self, xs: &[View<'_>], op: NormReduce, h: Option<View<'_>>) -> Result<Storage>;
        "In-place `x = (x * f1) * f2` over first `ns[i]` `F32` elements of each `xs[i]`." fn scale_many(&self, xs: &mut [&mut Storage], ns: &[usize], f1: View<'_>, f2: View<'_>) -> Result<()>;
        "Fused MuSGD Muon update over `items`." fn muon_step_many(&self, items: &mut [MuonItem<'_>], settings: &MuonSettings) -> Result<()>;
        "Convert `U8` `input` to `out_dtype` (`F32`/`F16`) multiplied by `scale`." fn u8_to_float_scale(&self, input: View<'_>, scale: f32, out_dtype: DType) -> Result<Storage>;
        "Letterbox `U8` RGB images onto `[B, 3, OH, OW]` canvas of `dtype`." fn letterbox_rgb8(&self, images: &[View<'_>], taps: View<'_>, geoms: &[LetterboxImage], out_hw: [usize; 2], pad_value: u8, scale: f32, dtype: DType) -> Result<Storage>;
        "Decode anchor-free detection head into `U32 [B, 1 + 7*A]` candidate records, with optional fused IoU quality logits." fn detect_candidates_with_iou(&self, box_raw: View<'_>, cls_raw: View<'_>, iou_raw: Option<View<'_>>, anchors: View<'_>, p: &DetectDecode, iou_alpha: f32) -> Result<Storage>;
        "Fused 3x3 peak-preserving lateral suppression `cls - softplus(alpha_raw) * sigmoid(gate_logit) * (max_pool2d(cls, 3, 1, 1) - cls)`." fn peak_suppress(&self, cls: View<'_>, alpha_raw: View<'_>, gate_logit: View<'_>) -> Result<Storage>;
        "Gradient of [`Backend::peak_suppress`]; returns `[d_cls, d_alpha_raw (F32), d_gate_logit]` according to `need`." fn peak_suppress_backward(&self, cls: View<'_>, alpha_raw: View<'_>, gate_logit: View<'_>, grad: View<'_>, need: [bool; 3]) -> Result<[Option<Storage>; 3]>;
        "Candidate-first class pass returning `(sites, recs, field)` `U32` tensors." fn detect_class_sites(&self, cls: View<'_>, p: &ClassSites) -> Result<(Storage, Storage, Storage)>;
        "Decode per-level box logits at candidate slots into `U32 [B, 2 + 7*sum(cap)]`." fn detect_decode_sites(&self, levels: &[SiteLevel<'_>], reg_max: usize) -> Result<Storage>;
        "Deterministic Philox-4x32-10 uniform samples in `[lo, hi)` of `dtype` on `device`." fn rand_uniform_philox(&self, device: Device, dtype: DType, len: usize, lo: f32, hi: f32, key: u64, offset: u64) -> Result<Storage>;
        "Deterministic Philox-4x32-10 normal samples `(mean, std)` of `dtype` on `device`." fn rand_normal_philox(&self, device: Device, dtype: DType, len: usize, mean: f32, std: f32, key: u64, offset: u64) -> Result<Storage>;
    }

    /// [`Backend::reduce`] storing the result as `out` (accumulating `F16` inputs in `F32` without
    /// materializing a full `F32` copy); defaults to widening before reducing for `F16 -> F32`, or
    /// reducing then casting. For `ArgMax` / `ArgMin`, `out` must be `I64`.
    fn reduce_as(&self, op: ReduceOp, x: View<'_>, dim: usize, out: DType) -> Result<Storage> {
        if matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) {
            if out != DType::I64 {
                return Err(Error::DTypeMismatch { op: "reduce_as", expected: DType::I64, got: out });
            }
            return self.reduce(op, x, dim);
        }
        if x.storage.dtype() == out && (out != DType::F16 || self.computes_f16()) {
            return self.reduce(op, x, dim);
        }
        let s = if x.storage.dtype() == DType::F16 && (out == DType::F32 || !self.computes_f16()) {
            let wide = self.cast(x, DType::F32)?;
            self.reduce(op, View::new(&wide, &Layout::contiguous(x.shape().clone())), dim)?
        } else {
            self.reduce(op, x, dim)?
        };
        cast_if_needed(self, s, || x.shape().with_dim(dim, 1), out)
    }

    /// Scaled [`Backend::matmul`] `alpha * (a @ b)` storing the result as `out` (`F16 x F16 -> F32`
    /// accumulates in `F32` directly without casting operands); defaults to `matmul`, scaling, then casting.
    fn matmul_as(&self, a: View<'_>, b: View<'_>, alpha: f32, out: DType) -> Result<Storage> {
        let r = a.layout.rank();
        let mut out_dims: crate::shape::DimVec = a.layout.dims()[..r - 2].iter().copied().collect();
        out_dims.extend([a.layout.dims()[r - 2], b.layout.dims()[r - 1]]);
        let out_shape = Shape::from(out_dims);
        let mut s = if a.storage.dtype() == DType::F16 && (out == DType::F32 || !self.computes_f16()) {
            let (a32, b32) = (self.cast(a, DType::F32)?, self.cast(b, DType::F32)?);
            self.matmul(
                View::new(&a32, &Layout::contiguous(a.shape().clone())),
                View::new(&b32, &Layout::contiguous(b.shape().clone())),
            )?
        } else {
            self.matmul(a, b)?
        };
        if alpha != 1.0 && out_shape.numel() > 0 {
            let l = Layout::contiguous(out_shape.clone());
            let sc = self.full(s.device(), s.dtype(), 1, alpha as f64)?;
            let sl = Layout::new(out_shape.clone(), crate::shape::DimVec::from_elem(0, out_shape.rank()), 0);
            s = self.binary(BinaryOp::Mul, View::new(&s, &l), View::new(&sc, &sl))?;
        }
        cast_if_needed(self, s, || out_shape, out)
    }

    /// [`Backend::conv2d_backward_weight`] stored as `out`; defaults to computing then casting.
    fn conv2d_backward_weight_as(
        &self,
        x: View<'_>,
        grad: View<'_>,
        weight_shape: &Shape,
        p: &Conv2dParams,
        out: DType,
    ) -> Result<Storage> {
        cast_if_needed(
            self,
            self.conv2d_backward_weight(x, grad, weight_shape, p)?,
            || weight_shape.clone(),
            out,
        )
    }
    /// [`Backend::max_pool2d`] values alone (may skip index allocation); defaults to dropping indices.
    fn max_pool2d_values(&self, x: View<'_>, p: &Pool2dParams) -> Result<Storage> {
        self.max_pool2d(x, p).map(|(v, _)| v)
    }
    /// Gradient of [`Backend::index_select`]; defaults to `index_add` into zeros.
    fn index_select_backward(
        &self,
        grad: View<'_>,
        dim: usize,
        idx: View<'_>,
        input_shape: &Shape,
    ) -> Result<Storage> {
        let z = self.full(grad.storage.device(), DType::F32, input_shape.numel(), 0.0)?;
        self.index_add(View::new(&z, &Layout::contiguous(input_shape.clone())), dim, idx, grad)
    }
    /// Gradient of [`Backend::gather`]; defaults to `scatter_add` into zeros.
    fn gather_backward(
        &self,
        grad: View<'_>,
        dim: usize,
        idx: View<'_>,
        input_shape: &Shape,
    ) -> Result<Storage> {
        let z = self.full(grad.storage.device(), DType::F32, input_shape.numel(), 0.0)?;
        self.scatter_add(View::new(&z, &Layout::contiguous(input_shape.clone())), dim, idx, grad)
    }
    /// Decode anchor-free detection head into `U32 [B, 1 + 7*A]` candidate records without IoU fusion;
    /// defaults to [`Backend::detect_candidates_with_iou`] with `iou_raw = None, iou_alpha = 0.0`.
    fn detect_candidates(
        &self,
        box_raw: View<'_>,
        cls_raw: View<'_>,
        anchors: View<'_>,
        p: &DetectDecode,
    ) -> Result<Storage> {
        self.detect_candidates_with_iou(box_raw, cls_raw, None, anchors, p, 0.0)
    }
    /// Tile-patched [`Backend::conv2d_act_at`] permitting tiled algorithms (e.g. Winograd F(4x4)); defaults to `conv2d_act_at`.
    fn conv2d_act_at_tiles(
        &self,
        x: View<'_>,
        w: View<'_>,
        bias: Option<View<'_>>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
        at: View<'_>,
    ) -> Result<Storage> {
        self.conv2d_act_at(x, w, bias, p, act, at)
    }
}

fn cast_if_needed<B: Backend + ?Sized>(
    b: &B,
    s: Storage,
    shape: impl FnOnce() -> Shape,
    out: DType,
) -> Result<Storage> {
    if s.dtype() == out { Ok(s) } else { b.cast(View::new(&s, &Layout::contiguous(shape())), out) }
}

static GPU_BACKENDS: RwLock<Vec<Option<Arc<dyn Backend>>>> = RwLock::new(Vec::new());
static CPU: LazyLock<Arc<dyn Backend>> = LazyLock::new(|| Arc::new(crate::cpu::CpuBackend));
static GPU_COMPUTES_F16: AtomicU64 = AtomicU64::new(0);
static BACKEND_EPOCH: AtomicU64 = AtomicU64::new(1);

const TLS_BACKEND_SLOTS: usize = 8;

struct LocalBackendCache {
    epoch: u64,
    slots: [Option<Arc<dyn Backend>>; TLS_BACKEND_SLOTS],
}

thread_local! {
    static LOCAL_GPU_BACKENDS: RefCell<LocalBackendCache> = const {
        RefCell::new(LocalBackendCache { epoch: 0, slots: [const { None }; TLS_BACKEND_SLOTS] })
    };
}

/// Register the backend serving a [`Device::Gpu`] ordinal (replaces any previous one; CPU is built in).
pub fn register_backend(device: Device, backend: Arc<dyn Backend>) -> Result<()> {
    let Device::Gpu(i) = device else {
        return Err(Error::invalid_arg("register_backend", "the CPU backend is built in"));
    };
    let f16 = backend.computes_f16();
    let mut reg = GPU_BACKENDS.write().unwrap_or_else(|e| e.into_inner());
    if reg.len() <= i {
        reg.resize(i + 1, None);
    }
    reg[i] = Some(backend);
    if i < u64::BITS as usize {
        let bit = 1u64 << i;
        if f16 {
            GPU_COMPUTES_F16.fetch_or(bit, Ordering::Release);
        } else {
            GPU_COMPUTES_F16.fetch_and(!bit, Ordering::Release);
        }
    }
    BACKEND_EPOCH.fetch_add(1, Ordering::Release);
    Ok(())
}

/// The backend serving `device`.
pub fn backend(device: Device) -> Result<Arc<dyn Backend>> {
    let Device::Gpu(i) = device else { return Ok(CPU.clone()) };
    let epoch = BACKEND_EPOCH.load(Ordering::Acquire);
    if i < TLS_BACKEND_SLOTS
        && let Some(b) = LOCAL_GPU_BACKENDS.with(|c| {
            let c = c.borrow();
            (c.epoch == epoch).then(|| c.slots[i].clone()).flatten()
        })
    {
        return Ok(b);
    }
    let (found, cur_epoch) = {
        let reg = GPU_BACKENDS.read().unwrap_or_else(|e| e.into_inner());
        (reg.get(i).cloned().flatten(), BACKEND_EPOCH.load(Ordering::Acquire))
    };
    let b = found.ok_or(Error::BackendNotRegistered(device))?;
    if i < TLS_BACKEND_SLOTS {
        LOCAL_GPU_BACKENDS.with(|c| {
            let mut c = c.borrow_mut();
            if c.epoch != cur_epoch {
                c.slots = [const { None }; TLS_BACKEND_SLOTS];
                c.epoch = cur_epoch;
            }
            c.slots[i] = Some(b.clone());
        });
    }
    Ok(b)
}

/// Whether `device`'s backend computes in `F16` ([`Backend::computes_f16`]); `false` if unregistered.
#[inline]
pub fn computes_f16(device: Device) -> bool {
    match device {
        Device::Cpu => false,
        Device::Gpu(i) if i < u64::BITS as usize => {
            (GPU_COMPUTES_F16.load(Ordering::Relaxed) & (1u64 << i)) != 0
        }
        Device::Gpu(_) => backend(device).is_ok_and(|b| b.computes_f16()),
    }
}
/// Global monotonic counter bumped on every in-place storage write across all tensors.
#[inline]
pub fn storage_write_epoch() -> u64 {
    crate::storage::write_epoch()
}
/// Wait for all queued work on `device` to finish (see [`Backend::synchronize`]).
pub fn synchronize(device: Device) -> Result<()> {
    backend(device)?.synchronize()
}
/// Every device with a backend: `Cpu` first, then registered GPUs.
pub fn available_devices() -> Vec<Device> {
    let reg = GPU_BACKENDS.read().unwrap_or_else(|e| e.into_inner());
    std::iter::once(Device::Cpu)
        .chain(reg.iter().enumerate().filter(|(_, b)| b.is_some()).map(|(i, _)| Device::Gpu(i)))
        .collect()
}
