//! [`GpuTensor`]: dense row-major GPU tensor handle over pooled buffers and kernel entry points.

use std::sync::Arc;

use crate::context::GpuContext;
use crate::dtype::DType;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::conv::{self, Conv2dDesc};
use crate::kernels::elementwise::{self, BinaryOp, UnaryOp};
use crate::kernels::gemm::{self, BatchStrides, GemmBias, GemmDesc};
use crate::kernels::layout;
use crate::kernels::pooling::{self, Window2d};
use crate::kernels::reduce::{self, ReduceOp};
use crate::kernels::vision::{self, AdagnAct, AdagnActConfig, AdagnFilmBuf, QkRmsNormRope2dConfig};
use crate::kernels::{prod, shape_numel};
use crate::pool::GpuBuffer;

/// A dense, row-major tensor in GPU memory (cheap to clone via `Arc<GpuBuffer>`).
#[derive(Clone)]
pub struct GpuTensor {
    ctx: GpuContext,
    buf: Arc<GpuBuffer>,
    shape: Vec<usize>,
    dtype: DType,
}

impl std::fmt::Debug for GpuTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuTensor").field("shape", &self.shape).field("dtype", &self.dtype).finish()
    }
}

pub(crate) fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn decode_f16(bytes: &[u8]) -> impl Iterator<Item = half::f16> + '_ {
    bytes.as_chunks::<2>().0.iter().map(|&c| half::f16::from_le_bytes(c))
}

impl GpuTensor {
    /// Wraps an existing buffer, failing if it is too small for `shape` and `dtype`.
    pub fn from_buffer(ctx: &GpuContext, buf: Arc<GpuBuffer>, shape: &[usize], dtype: DType) -> Result<Self> {
        if buf.size() < dtype.bytes(shape_numel(shape)?) {
            return Err(shape_err(format!(
                "buffer of {} bytes is too small for {shape:?} {dtype:?}",
                buf.size()
            )));
        }
        Ok(Self { ctx: ctx.clone(), buf, shape: shape.to_vec(), dtype })
    }

    /// Allocates a tensor with unspecified contents.
    pub fn empty(ctx: &GpuContext, shape: &[usize], dtype: DType) -> Result<Self> {
        let buf = ctx.alloc(dtype.bytes(shape_numel(shape)?))?;
        Ok(Self { ctx: ctx.clone(), buf: Arc::new(buf), shape: shape.to_vec(), dtype })
    }

    /// Allocates a zero-filled tensor.
    pub fn zeros(ctx: &GpuContext, shape: &[usize], dtype: DType) -> Result<Self> {
        let t = Self::empty(ctx, shape, dtype)?;
        ctx.clear(t.raw(), dtype.bytes(t.numel()));
        Ok(t)
    }

    fn upload_typed<T: bytemuck::Pod>(
        ctx: &GpuContext,
        data: &[T],
        shape: &[usize],
        dtype: DType,
    ) -> Result<Self> {
        if data.len() != shape_numel(shape)? {
            return Err(shape_err(format!("{} values for shape {shape:?}", data.len())));
        }
        let buf = ctx.upload(bytemuck::cast_slice(data))?;
        Ok(Self { ctx: ctx.clone(), buf: Arc::new(buf), shape: shape.to_vec(), dtype })
    }

    /// Uploads f32 data.
    pub fn from_slice(ctx: &GpuContext, data: &[f32], shape: &[usize]) -> Result<Self> {
        Self::upload_typed(ctx, data, shape, DType::F32)
    }

    /// Uploads f16 data.
    pub fn from_f16(ctx: &GpuContext, data: &[half::f16], shape: &[usize]) -> Result<Self> {
        Self::upload_typed(ctx, data, shape, DType::F16)
    }

    /// Downloads as f32 (f16 tensors are widened on the host).
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        let bytes = self.ctx.read(self.raw(), 0, (self.numel() * self.dtype.size()) as u64)?;
        Ok(match self.dtype {
            DType::F32 => bytemuck::pod_collect_to_vec(&bytes),
            DType::F16 => decode_f16(&bytes).map(half::f16::to_f32).collect(),
        })
    }

    /// Downloads an f16 tensor without widening.
    pub fn to_f16_vec(&self) -> Result<Vec<half::f16>> {
        self.require(DType::F16, "to_f16_vec")?;
        let bytes = self.ctx.read(self.raw(), 0, (self.numel() * 2) as u64)?;
        Ok(decode_f16(&bytes).collect())
    }

    /// Context this tensor lives on.
    pub fn context(&self) -> &GpuContext {
        &self.ctx
    }

    /// Tensor shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Element type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        numel(&self.shape)
    }

    /// Pooled buffer handle.
    pub fn buffer(&self) -> &Arc<GpuBuffer> {
        &self.buf
    }

    /// Raw wgpu buffer (dense row-major from byte 0).
    pub fn raw(&self) -> &wgpu::Buffer {
        self.buf.raw()
    }

    /// Same data with a new shape (no copy; at most one dimension may be `usize::MAX` to infer).
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        let mut shape = shape.to_vec();
        let known = prod(&shape.iter().copied().filter(|&d| d != usize::MAX).collect::<Vec<_>>())?;
        let infer = shape.iter().filter(|&&d| d == usize::MAX).count();
        if infer > 1 {
            return Err(shape_err("reshape: at most one inferred dimension"));
        }
        if infer == 1 {
            if known == 0 || !self.numel().is_multiple_of(known) {
                return Err(shape_err(format!("reshape {:?} -> {shape:?}", self.shape)));
            }
            let d = self.numel() / known;
            shape.iter_mut().filter(|d| **d == usize::MAX).for_each(|x| *x = d);
        }
        if shape_numel(&shape)? != self.numel() {
            return Err(shape_err(format!("reshape {:?} -> {shape:?}", self.shape)));
        }
        Ok(Self { ctx: self.ctx.clone(), buf: self.buf.clone(), shape, dtype: self.dtype })
    }

    pub(crate) fn require(&self, dtype: DType, op: &'static str) -> Result<()> {
        if self.dtype != dtype {
            return Err(GpuError::DType { op, dtype: self.dtype });
        }
        Ok(())
    }

    pub(crate) fn same_ctx(&self, other: &GpuTensor) -> Result<()> {
        if !self.ctx.same_device(&other.ctx) {
            return Err(shape_err("tensors live on different GPU contexts"));
        }
        Ok(())
    }

    fn with_out<T>(
        &self,
        shape: &[usize],
        dtype: DType,
        f: impl FnOnce(&wgpu::Buffer) -> Result<T>,
    ) -> Result<Self> {
        let out = Self::empty(&self.ctx, shape, dtype)?;
        f(out.raw())?;
        Ok(out)
    }

    /// Elementwise unary op (f32).
    pub fn unary(&self, op: UnaryOp) -> Result<Self> {
        self.require(DType::F32, "unary")?;
        self.with_out(&self.shape, DType::F32, |out| {
            elementwise::unary(&self.ctx, op, self.raw(), out, self.numel())
        })
    }

    /// Elementwise binary op with NumPy broadcasting (f32).
    pub fn binary(&self, op: BinaryOp, rhs: &GpuTensor) -> Result<Self> {
        self.require(DType::F32, "binary")?;
        rhs.require(DType::F32, "binary")?;
        self.same_ctx(rhs)?;
        let shape = elementwise::broadcast_shape(&self.shape, &rhs.shape)?;
        self.with_out(&shape, DType::F32, |out| {
            elementwise::binary(&self.ctx, op, self.raw(), &self.shape, rhs.raw(), &rhs.shape, out)
        })
    }

    /// `self + rhs` (broadcasting).
    pub fn add(&self, rhs: &GpuTensor) -> Result<Self> {
        self.binary(BinaryOp::Add, rhs)
    }

    /// `self - rhs` (broadcasting).
    pub fn sub(&self, rhs: &GpuTensor) -> Result<Self> {
        self.binary(BinaryOp::Sub, rhs)
    }

    /// `self * rhs` (broadcasting).
    pub fn mul(&self, rhs: &GpuTensor) -> Result<Self> {
        self.binary(BinaryOp::Mul, rhs)
    }

    /// `self / rhs` (broadcasting).
    pub fn div(&self, rhs: &GpuTensor) -> Result<Self> {
        self.binary(BinaryOp::Div, rhs)
    }

    /// Fused `act(self + bias)` with optional `[C]` bias broadcast along `dim`.
    pub fn bias_act(&self, bias: Option<&GpuTensor>, dim: usize, act: UnaryOp) -> Result<Self> {
        self.require(DType::F32, "bias_act")?;
        let (channels, inner) = if let Some(b) = bias {
            b.require(DType::F32, "bias_act")?;
            self.same_ctx(b)?;
            if dim >= self.rank() || b.numel() != self.shape[dim] {
                return Err(shape_err(format!(
                    "bias {:?} does not match dim {dim} of {:?}",
                    b.shape, self.shape
                )));
            }
            (self.shape[dim], numel(&self.shape[dim + 1..]))
        } else {
            (1, 1)
        };
        self.with_out(&self.shape, DType::F32, |out| {
            elementwise::bias_act(
                &self.ctx,
                self.raw(),
                bias.map(GpuTensor::raw),
                out,
                self.numel(),
                channels,
                inner,
                act,
            )
        })
    }

    /// Matrix product over the last two dims: `[.., M, K] · [.., K, N] -> [.., M, N]`.
    pub fn matmul(&self, rhs: &GpuTensor) -> Result<Self> {
        self.matmul_t(rhs, false, false)
    }

    /// [`GpuTensor::matmul`] with optional transposition of either operand's last two dims.
    pub fn matmul_t(&self, rhs: &GpuTensor, trans_a: bool, trans_b: bool) -> Result<Self> {
        self.gemm_impl(rhs, trans_a, trans_b, None, GemmBias::None, UnaryOp::Identity)
    }

    /// `act(self · weightᵀ + bias)` for `self: [.., in]`, `weight: [out, in]`, `bias: [out]`.
    pub fn linear(&self, weight: &GpuTensor, bias: Option<&GpuTensor>, act: UnaryOp) -> Result<Self> {
        if self.rank() < 1 || weight.rank() != 2 {
            return Err(shape_err(format!("linear: input {:?}, weight {:?}", self.shape, weight.shape)));
        }
        let rows = numel(&self.shape[..self.rank() - 1]);
        let x = self.reshape(&[rows, self.shape[self.rank() - 1]])?;
        let kind = if bias.is_some() { GemmBias::Col } else { GemmBias::None };
        let y = x.gemm_impl(weight, false, true, bias, kind, act)?;
        let mut shape = self.shape.clone();
        *shape.last_mut().expect("rank >= 1") = weight.shape[0];
        y.reshape(&shape)
    }

    fn gemm_impl(
        &self,
        rhs: &GpuTensor,
        trans_a: bool,
        trans_b: bool,
        bias: Option<&GpuTensor>,
        bias_kind: GemmBias,
        act: UnaryOp,
    ) -> Result<Self> {
        self.same_ctx(rhs)?;
        if self.dtype != rhs.dtype {
            return Err(GpuError::DType { op: "matmul (mixed dtypes)", dtype: rhs.dtype });
        }
        if self.rank() < 2 || rhs.rank() < 2 {
            return Err(shape_err(format!(
                "matmul needs rank >= 2, got {:?} and {:?}",
                self.shape, rhs.shape
            )));
        }
        let (ra, rb) = (self.rank(), rhs.rank());
        let (m, ka) = if trans_a {
            (self.shape[ra - 1], self.shape[ra - 2])
        } else {
            (self.shape[ra - 2], self.shape[ra - 1])
        };
        let (kb, n) = if trans_b {
            (rhs.shape[rb - 1], rhs.shape[rb - 2])
        } else {
            (rhs.shape[rb - 2], rhs.shape[rb - 1])
        };
        if ka != kb {
            let (ta, tb) = (if trans_a { "^T" } else { "" }, if trans_b { "^T" } else { "" });
            return Err(shape_err(format!(
                "matmul: inner dims differ ({:?}{ta} x {:?}{tb})",
                self.shape, rhs.shape
            )));
        }
        let (bat_a, bat_b) = (&self.shape[..ra - 2], &rhs.shape[..rb - 2]);
        let (na, nb) = (numel(bat_a), numel(bat_b));
        let mut shape: Vec<usize> = if bat_a == bat_b || nb == 1 {
            bat_a.to_vec()
        } else if na == 1 {
            bat_b.to_vec()
        } else {
            return Err(shape_err(format!("matmul: batch dims {bat_a:?} and {bat_b:?} do not match")));
        };
        if let Some(b) = bias {
            self.same_ctx(b)?;
            let want = if bias_kind == GemmBias::Row { m } else { n };
            if b.numel() != want || b.dtype != self.dtype {
                return Err(shape_err(format!("matmul bias {:?} {:?} does not match", b.shape, b.dtype)));
            }
        }
        let mut d = GemmDesc::new(m, n, ka, trans_a, trans_b, numel(&shape));
        d.a = if na == 1 { BatchStrides::default() } else { BatchStrides::packed(m * ka) };
        d.b = if nb == 1 { BatchStrides::default() } else { BatchStrides::packed(ka * n) };
        d.dtype = self.dtype;
        d.bias = bias_kind;
        d.act = act;
        shape.extend([m, n]);
        self.with_out(&shape, self.dtype, |out| {
            gemm::gemm(&self.ctx, &d, self.raw(), rhs.raw(), bias.map(GpuTensor::raw), out)
        })
    }

    /// Reduces `dim` (f32); with `keepdim`, `dim` stays size 1.
    pub fn reduce(&self, op: ReduceOp, dim: usize, keepdim: bool) -> Result<Self> {
        self.require(DType::F32, "reduce")?;
        let (outer, r, inner) = reduce::split_dim(&self.shape, dim)?;
        let mut shape = self.shape.clone();
        if keepdim {
            shape[dim] = 1;
        } else {
            shape.remove(dim);
        }
        self.with_out(&shape, DType::F32, |out| {
            reduce::reduce_split(&self.ctx, op, self.raw(), out, outer, r, inner, DType::F32)
        })
    }

    /// Sum over `dim`.
    pub fn sum(&self, dim: usize, keepdim: bool) -> Result<Self> {
        self.reduce(ReduceOp::Sum, dim, keepdim)
    }

    /// Maximum over `dim`.
    pub fn max(&self, dim: usize, keepdim: bool) -> Result<Self> {
        self.reduce(ReduceOp::Max, dim, keepdim)
    }

    /// Mean over `dim`.
    pub fn mean(&self, dim: usize, keepdim: bool) -> Result<Self> {
        self.reduce(ReduceOp::Mean, dim, keepdim)
    }

    /// Softmax over the last dim (f32).
    pub fn softmax(&self) -> Result<Self> {
        self.softmax_impl(false)
    }

    /// Log-softmax over the last dim (f32).
    pub fn log_softmax(&self) -> Result<Self> {
        self.softmax_impl(true)
    }

    fn softmax_impl(&self, log: bool) -> Result<Self> {
        self.require(DType::F32, "softmax")?;
        let n = *self.shape.last().ok_or_else(|| shape_err("softmax of a scalar"))?;
        let rows = self.numel().checked_div(n).unwrap_or(0);
        self.with_out(&self.shape, DType::F32, |out| {
            reduce::softmax(&self.ctx, self.raw(), out, rows, n, log)
        })
    }

    /// `act(conv2d(self, weight) + bias)` for NCHW `self` and `[C_out, C_in/groups, KH, KW]` weights.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d(
        &self,
        weight: &GpuTensor,
        bias: Option<&GpuTensor>,
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        groups: usize,
        act: UnaryOp,
    ) -> Result<Self> {
        self.same_ctx(weight)?;
        if weight.dtype != self.dtype || bias.is_some_and(|b| b.dtype != self.dtype) {
            return Err(GpuError::DType { op: "conv2d (mixed dtypes)", dtype: weight.dtype });
        }
        let ([n, c_in, h, w], [c_out, cin_g, kh, kw]) = (self.nchw("conv2d")?, weight.nchw("conv2d")?);
        if groups == 0 || cin_g * groups != c_in {
            return Err(shape_err(format!(
                "conv2d: weight {:?} with {groups} groups for {c_in} input channels",
                weight.shape
            )));
        }
        if let Some(b) = bias {
            self.same_ctx(b)?;
            if b.numel() != c_out {
                return Err(shape_err(format!("conv2d: bias {:?} for {c_out} output channels", b.shape)));
            }
        }
        let d = Conv2dDesc {
            n,
            c_in,
            h,
            w,
            c_out,
            groups,
            win: Window2d { kernel: (kh, kw), stride, padding, dilation },
            act,
            dtype: self.dtype,
        };
        let (oh, ow) = d.output()?;
        self.with_out(&[n, c_out, oh, ow], self.dtype, |out| {
            conv::conv2d(&self.ctx, &d, self.raw(), weight.raw(), bias.map(GpuTensor::raw), out)
        })
    }

    /// `max_pool2d` on NCHW (floor mode, -inf padding).
    pub fn max_pool2d(&self, win: Window2d) -> Result<Self> {
        let [n, c, h, w] = self.nchw("max_pool2d")?;
        let (oh, ow) = win.output(h, w)?;
        self.with_out(&[n, c, oh, ow], self.dtype, |out| {
            pooling::max_pool2d(&self.ctx, self.raw(), out, n * c, h, w, &win, self.dtype)
        })
    }

    /// Nearest-neighbour upsampling of NCHW to `(oh, ow)`.
    pub fn upsample_nearest2d(&self, oh: usize, ow: usize) -> Result<Self> {
        let [n, c, h, w] = self.nchw("upsample_nearest2d")?;
        self.with_out(&[n, c, oh, ow], self.dtype, |out| {
            layout::upsample_nearest2d(&self.ctx, self.raw(), out, n * c, h, w, oh, ow, self.dtype)
        })
    }

    fn nchw(&self, op: &str) -> Result<[usize; 4]> {
        if self.rank() != 4 {
            return Err(shape_err(format!("{op} expects NCHW, got {:?}", self.shape)));
        }
        Ok([self.shape[0], self.shape[1], self.shape[2], self.shape[3]])
    }

    /// Concatenates along `dim` (matching shapes outside `dim` and matching dtypes).
    pub fn concat(parts: &[&GpuTensor], dim: usize) -> Result<Self> {
        let first = parts.first().ok_or_else(|| shape_err("concat of nothing"))?;
        if dim >= first.rank() {
            return Err(shape_err(format!("concat dim {dim} out of range for {:?}", first.shape)));
        }
        let mut shape = first.shape.clone();
        shape[dim] = 0;
        for p in parts {
            first.same_ctx(p)?;
            let same_rest = p.rank() == first.rank()
                && p.shape.iter().zip(&first.shape).enumerate().all(|(i, (a, b))| i == dim || a == b);
            if !same_rest || p.dtype != first.dtype {
                return Err(shape_err(format!(
                    "concat: {:?} does not match {:?} outside dim {dim}",
                    p.shape, first.shape
                )));
            }
            shape[dim] += p.shape[dim];
        }
        let (outer, inner) = (numel(&shape[..dim]), numel(&shape[dim + 1..]));
        let out = Self::empty(&first.ctx, &shape, first.dtype)?;
        let mut off = 0;
        for p in parts {
            let row = p.shape[dim] * inner;
            layout::copy_rows(
                &first.ctx,
                p.raw(),
                out.raw(),
                outer,
                row,
                shape[dim] * inner,
                off,
                first.dtype,
            )?;
            off += row;
        }
        Ok(out)
    }

    /// Materialises `self.permute(perm)` densely.
    pub fn permute(&self, perm: &[usize]) -> Result<Self> {
        layout::coalesce_permute(&self.shape, perm)?;
        let shape: Vec<usize> = perm.iter().map(|&p| self.shape[p]).collect();
        self.with_out(&shape, self.dtype, |out| {
            layout::permute(&self.ctx, self.raw(), out, &self.shape, perm, self.dtype)
        })
    }

    /// Swaps two dims (materialised).
    pub fn transpose(&self, d0: usize, d1: usize) -> Result<Self> {
        if d0 >= self.rank() || d1 >= self.rank() {
            return Err(shape_err(format!("transpose({d0}, {d1}) of {:?}", self.shape)));
        }
        let mut perm: Vec<usize> = (0..self.rank()).collect();
        perm.swap(d0, d1);
        self.permute(&perm)
    }

    /// Converts to `dtype` (f32 <-> f16; cheap clone if already `dtype`).
    pub fn to_dtype(&self, dtype: DType) -> Result<Self> {
        if dtype == self.dtype {
            return Ok(self.clone());
        }
        self.with_out(&self.shape, dtype, |out| {
            layout::cast(&self.ctx, self.raw(), out, self.numel(), dtype == DType::F16)
        })
    }

    /// Single-dispatch, WebGPU-portable fused `GroupNorm + optional AdaGN/FiLM + optional GELU/SiLU`
    /// over NCHW `[B, C, H, W]`:
    ///
    /// `y = act(((x - mean) * rsqrt(var + eps) * gamma + beta) * (1 + film_scale) + film_shift)`
    ///
    /// Computes statistics and epilogue in `F32` for both `F32` and `F16` storage. `gamma`/`beta` have
    /// shape `[C]`; `film_scale`/`film_shift` have shape `[B, C]` or `[B, C, 1, 1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_film_act(
        &self,
        num_groups: usize,
        gamma: Option<&GpuTensor>,
        beta: Option<&GpuTensor>,
        film_scale: Option<&GpuTensor>,
        film_shift: Option<&GpuTensor>,
        eps: f32,
        act: AdagnAct,
    ) -> Result<Self> {
        let [batch, channels, height, width] = self.nchw("group_norm_film_act")?;
        for (lbl, p) in [("gamma", gamma), ("beta", beta)] {
            if let Some(t) = p {
                self.same_ctx(t)?;
                if t.shape != [channels] {
                    return Err(shape_err(format!(
                        "group_norm_film_act: {lbl} {:?} does not match [{channels}]",
                        t.shape
                    )));
                }
            }
        }
        for (lbl, f) in [("film_scale", film_scale), ("film_shift", film_shift)] {
            if let Some(t) = f {
                self.same_ctx(t)?;
                if t.shape != [batch, channels] && t.shape != [batch, channels, 1, 1] {
                    return Err(shape_err(format!(
                        "group_norm_film_act: {lbl} {:?} does not match [{batch}, {channels}]",
                        t.shape
                    )));
                }
            }
        }
        let cfg = AdagnActConfig { batch, channels, height, width, num_groups, eps, act, dtype: self.dtype };
        self.with_out(&self.shape, self.dtype, |out| {
            vision::group_norm_film_act(
                &self.ctx,
                self.raw(),
                gamma.map(|t| (t.raw(), t.dtype)),
                beta.map(|t| (t.raw(), t.dtype)),
                film_scale.map(|t| AdagnFilmBuf::dense(t.raw(), t.dtype, channels)),
                film_shift.map(|t| AdagnFilmBuf::dense(t.raw(), t.dtype, channels)),
                out,
                cfg,
            )
        })
    }

    /// Single-dispatch, WebGPU-portable fused `QK-RMSNorm + 2-D spatial RoPE` over
    /// `[B, H, grid_h * grid_w, D]` (`D >= 4` divisible by 4).
    ///
    /// Matches `folo_nn::RmsNorm` (`weight: Option<[D]>`, `eps`) followed by `folo_nn::RoPE2d`
    /// (`cos_h`/`sin_h`: `[>= grid_h, D/4]`, `cos_w`/`sin_w`: `[>= grid_w, D/4]`).
    #[allow(clippy::too_many_arguments)]
    pub fn qk_rmsnorm_rope2d(
        &self,
        weight: Option<&GpuTensor>,
        cos_h: &GpuTensor,
        sin_h: &GpuTensor,
        cos_w: &GpuTensor,
        sin_w: &GpuTensor,
        grid_h: usize,
        grid_w: usize,
        eps: f32,
    ) -> Result<Self> {
        let [batch, heads, seq_len, head_dim] = match self.shape.as_slice() {
            &[b, h, t, d] => [b, h, t, d],
            other => {
                return Err(shape_err(format!("qk_rmsnorm_rope2d expects [B, H, T, D], got {other:?}")));
            }
        };
        if head_dim < 4 || !head_dim.is_multiple_of(4) {
            return Err(shape_err(format!(
                "qk_rmsnorm_rope2d: head_dim must be >= 4 and divisible by 4, got {head_dim}"
            )));
        }
        if grid_h.checked_mul(grid_w) != Some(seq_len) {
            return Err(shape_err(format!(
                "qk_rmsnorm_rope2d: seq_len {seq_len} != grid_h * grid_w ({grid_h} * {grid_w})"
            )));
        }
        let q = head_dim / 4;
        if let Some(w) = weight {
            self.same_ctx(w)?;
            if w.shape != [head_dim] {
                return Err(shape_err(format!(
                    "qk_rmsnorm_rope2d: weight {:?} does not match [{head_dim}]",
                    w.shape
                )));
            }
        }
        let table_dtype = cos_h.dtype;
        for (lbl, t, min_rows) in [
            ("cos_h", cos_h, grid_h),
            ("sin_h", sin_h, grid_h),
            ("cos_w", cos_w, grid_w),
            ("sin_w", sin_w, grid_w),
        ] {
            self.same_ctx(t)?;
            if t.dtype != table_dtype {
                return Err(GpuError::DType {
                    op: "qk_rmsnorm_rope2d (table dtype mismatch)",
                    dtype: t.dtype,
                });
            }
            if t.rank() != 2 || t.shape[0] < min_rows || t.shape[1] != q {
                return Err(shape_err(format!(
                    "qk_rmsnorm_rope2d: {lbl} {:?} must be [>={min_rows}, {q}]",
                    t.shape
                )));
            }
        }
        let cfg = QkRmsNormRope2dConfig {
            batch,
            heads,
            grid_h,
            grid_w,
            head_dim,
            eps,
            x_dtype: self.dtype,
            w_dtype: weight.map_or(DType::F32, |w| w.dtype),
            table_dtype,
        };
        self.with_out(&self.shape, self.dtype, |out| {
            vision::qk_rmsnorm_rope2d(
                &self.ctx,
                self.raw(),
                weight.map(GpuTensor::raw),
                cos_h.raw(),
                sin_h.raw(),
                cos_w.raw(),
                sin_w.raw(),
                out,
                cfg,
            )
        })
    }
}
