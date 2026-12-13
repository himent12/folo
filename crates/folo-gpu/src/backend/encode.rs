//! Shared kernel dispatch helpers for [`GpuBackend`]: elementwise, conv/BN descriptions, batch splitting,
//! strided matmul, index backwards, and vision preprocessing.

use folo_core::backend::{Backend, Conv2dParams, LetterboxImage, Pool2dParams, UnaryOp, View};
use folo_core::{DType as CoreDType, Error, Layout, Result, Shape, Storage};

use super::convert::{Core, bn_act, elem, kdt, nchw, pool2d, split3, strided_of};
use super::{BACKEND_NAME, GpuBackend, core_err};
use crate::error::GpuError;
use crate::kernels::conv::{Conv2dDesc, ConvInput};
use crate::kernels::coop;
use crate::kernels::elementwise::UnaryOp as GpuUnary;
use crate::kernels::ew::{self, EwInput, EwOp};
use crate::kernels::gemm::{self, BatchStrides, GemmDesc};
use crate::kernels::norm::BnDesc;
use crate::kernels::pool_grad;
use crate::kernels::pooling::Window2d;
use crate::kernels::strided::{self, Elem, Indices, Strided};
use crate::kernels::vision::{self, LetterboxDesc};
use crate::profile;

/// `(transposed, leading dimension)` of a `rows × cols` matrix with strides `(rs, cs)` if GEMM-addressable.
fn mat_operand(rows: usize, cols: usize, rs: usize, cs: usize) -> Option<(bool, usize)> {
    let (rs1, cs1) = (if rows == 1 { cols } else { rs }, if cols == 1 { 1 } else { cs });
    if cs1 == 1 && rs1 >= cols {
        return Some((false, rs1));
    }
    let (rs2, cs2) = (if rows == 1 { 1 } else { rs }, if cols == 1 { rows } else { cs });
    (rs2 == 1 && cs2 >= rows).then_some((true, cs2))
}

/// Returns [`ConvInput`] if `v` is an NCHW view with contiguous `C·H·W` images separated by at least `C·H·W`.
pub(crate) fn conv_input(v: &View<'_>) -> Option<ConvInput> {
    let (d, s) = (v.layout.dims(), v.layout.strides());
    if d.len() != 4 || !v.layout.fits(v.storage.len()) {
        return None;
    }
    let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
    let image = c * h * w;
    let inner = (w <= 1 || s[3] == 1) && (h <= 1 || s[2] == w) && (c <= 1 || s[1] == h * w);
    let n_stride = if n <= 1 { image } else { s[0] };
    (inner && n_stride >= image).then_some(ConvInput { offset: v.layout.offset(), n_stride })
}

fn encode_gemm_f16_out_f32(
    ctx: &crate::context::GpuContext,
    d: &GemmDesc,
    a: &wgpu::Buffer,
    b: &wgpu::Buffer,
    c: &wgpu::Buffer,
) -> Result<()> {
    gemm::check_dtype(ctx, crate::DType::F16, "matmul_as").core()?;
    let Some(bias_buf) =
        gemm::validate_gemm_buffers(ctx, d, crate::DType::F16, crate::DType::F32, a, b, None, c).core()?
    else {
        return Ok(());
    };
    if d.k > 0
        && ctx.tensor_cores()
        && coop::encode_gemm(ctx, d, crate::DType::F32, a, b, bias_buf, c, None).core()?
    {
        return Ok(());
    }
    let cfg = gemm::pick_config(ctx, d);
    gemm::check_config(ctx, cfg).core()?;
    let spec = gemm::matmul_spec(gemm::base_spec(d, cfg), d, (cfg.bm, cfg.bn, cfg.bk), gemm::vec_flags(d), 0)
        .bool("OUT_F32", true);
    let k = ctx.kernel(&gemm::GEMM, spec).core()?;
    let batch = d
        .batch
        .0
        .checked_mul(d.batch.1)
        .ok_or_else(|| core_err(GpuError::Limit("gemm batch too large".into())))?;
    ctx.dispatch(
        &k,
        &[a, b, bias_buf, c],
        &gemm::gemm_params(d).core()?,
        gemm::grid_mn(d.m, d.n, cfg.bm, cfg.bn, batch, u32::MAX as usize).core()?,
    )
    .core()
}

impl GpuBackend {
    pub(super) fn bn_desc(&self, x: &View<'_>, act: Option<UnaryOp>, op: &'static str) -> Result<BnDesc> {
        let act = bn_act(act).ok_or(Error::NotSupported { op, backend: BACKEND_NAME })?;
        let (n, c, h, w) = nchw(x.shape());
        Ok(BnDesc { n, c, hw: h * w, act, dtype: kdt(x.storage.dtype()) })
    }

    pub(super) fn via_f32(
        &self,
        x: View<'_>,
        f: impl FnOnce(View<'_>) -> Result<Storage>,
    ) -> Result<Storage> {
        if x.storage.dtype() != CoreDType::F16 {
            return f(x);
        }
        let tmp = self.cast(x, CoreDType::F32)?;
        let out = f(View::new(&tmp, &Layout::contiguous(x.shape().clone())))?;
        let whole = Layout::contiguous(Shape::new(&[out.len()]));
        self.cast(View::new(&out, &whole), CoreDType::F16)
    }

    pub(super) fn run_scatter(
        &self,
        op: &'static str,
        x: View<'_>,
        dim: usize,
        idx: View<'_>,
        src: View<'_>,
        di: Option<usize>,
    ) -> Result<Storage> {
        let dims = split3(x.shape().dims(), dim);
        let out = self.copy_strided(x)?;
        let ((id, i64), sd) = (self.indices(&idx, op)?, self.dense(&src)?);
        let (ix, ob) = (Indices { buf: id.raw(), i64, len: idx.layout.numel() }, self.storage_buf(&out)?);
        match di {
            None => strided::index_add(&self.ctx, ob, dims, ix, sd.raw()).core()?,
            Some(di) => strided::scatter_add(&self.ctx, ob, dims, ix, di, sd.raw()).core()?,
        }
        Ok(out)
    }

    pub(super) fn run_gather(
        &self,
        op: &'static str,
        x: View<'_>,
        dim: usize,
        idx: View<'_>,
        di: Option<usize>,
    ) -> Result<Storage> {
        let (dtype, dims, l) = (x.storage.dtype(), split3(x.shape().dims(), dim), idx.layout.numel());
        let len = if di.is_some() { l } else { dims.0 * l * dims.2 };
        self.alloc_wrap(dtype, len, |out| {
            let ((id, i64), xd) = (self.indices(&idx, op)?, self.dense(&x)?);
            let ix = Indices { buf: id.raw(), i64, len: l };
            match di {
                None => strided::index_select(&self.ctx, elem(dtype), xd.raw(), dims, ix, out).core(),
                Some(di) => strided::gather(&self.ctx, elem(dtype), xd.raw(), dims, ix, di, out).core(),
            }
        })
    }

    pub(super) fn pool_setup(
        &self,
        x: &View<'_>,
        p: &Pool2dParams,
    ) -> Result<((usize, usize, usize), pool_grad::Pool2d, usize)> {
        let (n, c, h, w) = nchw(x.shape());
        let win = pool2d(p);
        let (oh, ow) = win.output(h, w).core()?;
        let len = crate::kernels::prod(&[n, c, oh, ow]).core()?;
        Ok(((n * c, h, w), win, len))
    }

    pub(super) fn ew(&self, op: EwOp, out_shape: &Shape, inputs: &[View<'_>]) -> Result<Storage> {
        let n = out_shape.numel();
        let _p = profile::scope(|| format!("ew {op:?} {:?}", out_shape.dims()));
        let value = if matches!(op, EwOp::Where { .. }) { &inputs[1] } else { &inputs[0] };
        let dtype = value.storage.dtype();
        let out = self.alloc(dtype, n)?;
        let views: Vec<Strided> = inputs.iter().map(|v| strided_of(v.layout)).collect();
        let bufs = inputs.iter().map(|v| self.buf(v)).collect::<Result<Vec<_>>>()?;
        let ins: Vec<EwInput<'_>> =
            bufs.iter().zip(&views).map(|(b, v)| EwInput { buf: b, view: v }).collect();
        ew::elementwise(&self.ctx, op, out_shape.dims(), &ins, out.raw(), kdt(dtype)).core()?;
        Ok(self.wrap(dtype, n, out))
    }

    pub(super) fn conv_desc(&self, x: &Shape, w: &Shape, p: &Conv2dParams, dtype: CoreDType) -> Conv2dDesc {
        let (n, c_in, h, wi) = nchw(x);
        let (c_out, _, kh, kw) = nchw(w);
        Conv2dDesc {
            n,
            c_in,
            h,
            w: wi,
            c_out,
            groups: p.groups,
            win: Window2d {
                kernel: (kh, kw),
                stride: (p.stride[0], p.stride[1]),
                padding: (p.padding[0], p.padding[1]),
                dilation: (p.dilation[0], p.dilation[1]),
            },
            act: GpuUnary::Identity,
            dtype: kdt(dtype),
        }
    }

    /// Runs `f(d, x, out)` in batch slices when `N · groups` exceeds 65535 workgroup z-layers.
    pub(super) fn conv_by_batch(
        &self,
        d: &Conv2dDesc,
        (x, x_per): (&wgpu::Buffer, usize),
        (out, out_per): (&wgpu::Buffer, usize),
        f: impl Fn(&Conv2dDesc, &wgpu::Buffer, &wgpu::Buffer) -> std::result::Result<(), GpuError>,
    ) -> Result<()> {
        let piece = match 65535 / d.groups.max(1) {
            p @ 0..=1 => p,
            p => p & !1,
        };
        if d.n * d.groups <= 65535 || piece == 0 {
            return f(d, x, out).core();
        }
        let el = if d.dtype == crate::DType::F16 { Elem::F16 } else { Elem::F32 };
        let eb = d.dtype.size() as u64;
        for n0 in (0..d.n).step_by(piece) {
            let pd = Conv2dDesc { n: piece.min(d.n - n0), ..d.clone() };
            let (tx, to) = (
                self.ctx.alloc(((pd.n * x_per) as u64 * eb).next_multiple_of(4)).core()?,
                self.ctx.alloc(((pd.n * out_per) as u64 * eb).next_multiple_of(4)).core()?,
            );
            let (xv, ov) = (Strided::dense(&[pd.n * x_per]), Strided::dense(&[pd.n * out_per]));
            strided::gather_strided(&self.ctx, el, x, &Strided { offset: n0 * x_per, ..xv }, tx.raw())
                .core()?;
            f(&pd, tx.raw(), to.raw()).core()?;
            let dst = Strided { offset: n0 * out_per, ..ov.clone() };
            strided::scatter_strided(&self.ctx, el, to.raw(), &ov, out, &dst).core()?;
        }
        Ok(())
    }

    /// Encodes `a @ b` for strided views, returning `None` if an operand layout is not GEMM-addressable.
    pub(super) fn try_matmul(&self, a: &View<'_>, b: &View<'_>, out: &wgpu::Buffer) -> Result<Option<()>> {
        self.try_matmul_as(a, b, 1.0, a.storage.dtype(), out)
    }

    /// Encodes `alpha * (a @ b)` into `out` (`out_dtype` matches `a` or is `F32` for `F16` inputs).
    pub(super) fn try_matmul_as(
        &self,
        a: &View<'_>,
        b: &View<'_>,
        alpha: f32,
        out_dtype: CoreDType,
        out: &wgpu::Buffer,
    ) -> Result<Option<()>> {
        let (la, lb) = (a.layout, b.layout);
        let r = la.rank();
        let (m, k, n) = (la.dims()[r - 2], la.dims()[r - 1], lb.dims()[r - 1]);
        let Some((ta, lda)) = mat_operand(m, k, la.strides()[r - 2], la.strides()[r - 1]) else {
            return Ok(None);
        };
        let Some((tb, ldb)) = mat_operand(k, n, lb.strides()[r - 2], lb.strides()[r - 1]) else {
            return Ok(None);
        };
        let bdims = &la.dims()[..r - 2];
        let mut sc = vec![m * n; bdims.len()];
        for i in (0..bdims.len().saturating_sub(1)).rev() {
            sc[i] = sc[i + 1] * bdims[i + 1];
        }
        let (cd, cs) = strided::coalesce(bdims, &[&la.strides()[..r - 2], &lb.strides()[..r - 2], &sc]);
        if cd.len() > 2 {
            return Ok(None);
        }
        let get = |v: &Vec<usize>, i: usize| v.get(i).copied().unwrap_or(0);
        let (outer, inner) = (cd.first().copied().unwrap_or(1), cd.get(1).copied().unwrap_or(1));
        let mut g = GemmDesc::new(m, n, k, ta, tb, outer);
        g.dtype = kdt(a.storage.dtype());
        g.alpha = alpha;
        g.lda = lda;
        g.ldb = ldb;
        g.ldc = n;
        g.batch = (outer, inner);
        g.a = BatchStrides { offset: la.offset(), outer: get(&cs[0], 0), inner: get(&cs[0], 1) };
        g.b = BatchStrides { offset: lb.offset(), outer: get(&cs[1], 0), inner: get(&cs[1], 1) };
        g.c = BatchStrides { offset: 0, outer: get(&cs[2], 0), inner: get(&cs[2], 1) };
        // A shared B and contiguous-row batch A fold into one taller GEMM.
        if cd.len() == 1 && g.b.outer == 0 && !ta && g.a.outer == m * lda {
            g.m = outer * m;
            g.batch = (1, 1);
            g.a.outer = 0;
            g.c.outer = 0;
        }
        let (outer, inner) = g.batch;
        let (step_i, step_o) = (inner.min(65535), (65535 / inner).max(1));
        let (ba, bb) = (self.buf(a)?, self.buf(b)?);
        let f16_to_f32 = a.storage.dtype() == CoreDType::F16 && out_dtype == CoreDType::F32;
        for o in (0..outer).step_by(step_o) {
            for i in (0..inner).step_by(step_i) {
                let mut p = g.clone();
                p.batch = (step_o.min(outer - o), step_i.min(inner - i));
                for (s, base) in [(&mut p.a, &g.a), (&mut p.b, &g.b), (&mut p.c, &g.c)] {
                    s.offset = base.offset + o * base.outer + i * base.inner;
                }
                if f16_to_f32 {
                    encode_gemm_f16_out_f32(&self.ctx, &p, ba, bb, out)?;
                } else {
                    gemm::gemm(&self.ctx, &p, ba, bb, None, out).core()?;
                }
            }
        }
        Ok(Some(()))
    }

    pub(super) fn run_matmul_as(
        &self,
        a: View<'_>,
        b: View<'_>,
        alpha: f32,
        out_dtype: CoreDType,
    ) -> Result<Storage> {
        const OP: &str = "matmul_as";
        let in_dtype = a.storage.dtype();
        if !matches!(in_dtype, CoreDType::F32 | CoreDType::F16) {
            return Err(Error::UnsupportedDType { op: OP, dtype: in_dtype });
        }
        if b.storage.dtype() != in_dtype {
            return Err(Error::DTypeMismatch { op: OP, expected: in_dtype, got: b.storage.dtype() });
        }
        if !matches!(out_dtype, CoreDType::F32 | CoreDType::F16) {
            return Err(Error::UnsupportedDType { op: OP, dtype: out_dtype });
        }
        if !self.computes_f16() && in_dtype == CoreDType::F16 {
            let a32 = self.cast(a, CoreDType::F32)?;
            let b32 = self.cast(b, CoreDType::F32)?;
            let tmp = self.run_matmul_as(
                View::new(&a32, &Layout::contiguous(a.shape().clone())),
                View::new(&b32, &Layout::contiguous(b.shape().clone())),
                alpha,
                CoreDType::F32,
            )?;
            return if out_dtype == CoreDType::F32 {
                Ok(tmp)
            } else {
                let whole = Layout::contiguous(Shape::new(&[tmp.len()]));
                self.cast(View::new(&tmp, &whole), CoreDType::F16)
            };
        }
        if in_dtype == CoreDType::F32 && out_dtype == CoreDType::F16 {
            let tmp = self.run_matmul_as(a, b, alpha, CoreDType::F32)?;
            let whole = Layout::contiguous(Shape::new(&[tmp.len()]));
            return self.cast(View::new(&tmp, &whole), CoreDType::F16);
        }
        let r = a.layout.rank();
        let (m, k, n) = (a.layout.dims()[r - 2], a.layout.dims()[r - 1], b.layout.dims()[r - 1]);
        let batch: usize = a.layout.dims()[..r - 2].iter().product();
        let _p = profile::scope(|| format!("matmul_as {in_dtype}->{out_dtype} {batch}x{m}x{k}x{n}"));
        let len = batch * m * n;
        self.alloc_wrap_nonempty(out_dtype, len, |out| {
            if k == 0 {
                self.ctx.clear(out, elem(out_dtype).buffer_bytes(len).core()?);
                return Ok(());
            }
            self.check_fits(&a, OP)?;
            self.check_fits(&b, OP)?;
            if self.try_matmul_as(&a, &b, alpha, out_dtype, out)?.is_none() {
                let (sa, sb) = (self.copy_strided(a)?, self.copy_strided(b)?);
                let (la, lb) = (Layout::contiguous(a.shape().clone()), Layout::contiguous(b.shape().clone()));
                self.try_matmul_as(&View::new(&sa, &la), &View::new(&sb, &lb), alpha, out_dtype, out)?
                    .ok_or_else(|| {
                        core_err(GpuError::Limit("matmul batch does not fit one dispatch".into()))
                    })?;
            }
            Ok(())
        })
    }

    /// Direct zero-cleared `index_select` or `gather` backward (`F32` and `F16`).
    ///
    /// For `F16` gradients (on both `shader_f16` and non-`shader_f16` adapters), casts `grad` to
    /// `F32`, accumulates via atomic `F32` scatter/index-add into an `F32` buffer, and casts the
    /// result back to `F16`.
    pub(super) fn run_index_backward(
        &self,
        grad: View<'_>,
        dim: usize,
        idx: View<'_>,
        input_shape: &Shape,
        is_gather: bool,
    ) -> Result<Storage> {
        let op = if is_gather { "gather_backward" } else { "index_select_backward" };
        let dtype = grad.storage.dtype();
        if !matches!(dtype, CoreDType::F32 | CoreDType::F16) {
            return Err(Error::UnsupportedDType { op, dtype });
        }
        if !matches!(idx.storage.dtype(), CoreDType::I64 | CoreDType::U32) {
            return Err(Error::UnsupportedDType { op, dtype: idx.storage.dtype() });
        }
        self.check_fits(&grad, op)?;
        self.check_fits(&idx, op)?;
        self.buf(&grad)?;
        self.buf(&idx)?;
        if dim >= input_shape.rank() {
            return Err(Error::DimOutOfRange { op, dim: dim as isize, rank: input_shape.rank() });
        }
        if is_gather {
            if idx.shape().rank() != input_shape.rank()
                || idx.shape().dims().iter().enumerate().any(|(i, &s)| i != dim && s != input_shape.dims()[i])
            {
                return Err(Error::ShapeMismatch { op, lhs: input_shape.clone(), rhs: idx.shape().clone() });
            }
            if grad.shape() != idx.shape() {
                return Err(Error::ShapeMismatch { op, lhs: idx.shape().clone(), rhs: grad.shape().clone() });
            }
        } else {
            if idx.shape().rank() != 1 {
                return Err(Error::InvalidShape {
                    op,
                    shape: idx.shape().clone(),
                    msg: "index must be 1-D".into(),
                });
            }
            let mut exp_dims = input_shape.dims().to_vec();
            exp_dims[dim] = idx.layout.numel();
            let expected_grad = Shape::from(exp_dims);
            if grad.shape() != &expected_grad {
                return Err(Error::ShapeMismatch { op, lhs: expected_grad, rhs: grad.shape().clone() });
            }
        }
        let dims = split3(input_shape.dims(), dim);
        let len = input_shape.numel();
        if dtype == CoreDType::F32 {
            return self.alloc_wrap_nonempty(CoreDType::F32, len, |out| {
                self.ctx.clear(out, Elem::F32.buffer_bytes(len).core()?);
                if grad.layout.numel() == 0 {
                    return Ok(());
                }
                let ((id, i64), gd) = (self.indices(&idx, op)?, self.dense(&grad)?);
                let ix = Indices { buf: id.raw(), i64, len: idx.layout.numel() };
                if is_gather {
                    strided::scatter_add(&self.ctx, out, dims, ix, idx.shape().dims()[dim], gd.raw()).core()
                } else {
                    strided::index_add(&self.ctx, out, dims, ix, gd.raw()).core()
                }
            });
        }
        // CoreDType::F16: accumulate in F32 via atomic float add, then cast back to F16.
        if len == 0 || grad.layout.numel() == 0 {
            return self.alloc_wrap_nonempty(CoreDType::F16, len, |out| {
                self.ctx.clear(out, Elem::F16.buffer_bytes(len).core()?);
                Ok(())
            });
        }
        let acc = self.alloc(CoreDType::F32, len)?;
        self.ctx.clear(acc.raw(), Elem::F32.buffer_bytes(len).core()?);
        {
            let grad_f32 = self.cast(grad, CoreDType::F32)?;
            let ((id, i64), gd) = (self.indices(&idx, op)?, self.storage_buf(&grad_f32)?);
            let ix = Indices { buf: id.raw(), i64, len: idx.layout.numel() };
            if is_gather {
                strided::scatter_add(&self.ctx, acc.raw(), dims, ix, idx.shape().dims()[dim], gd).core()?;
            } else {
                strided::index_add(&self.ctx, acc.raw(), dims, ix, gd).core()?;
            }
        }
        self.alloc_wrap(CoreDType::F16, len, |out| {
            strided::cast(&self.ctx, acc.raw(), Elem::F32, 0, out, Elem::F16, len).core()
        })
    }

    pub(super) fn run_u8_to_float_scale(
        &self,
        input: View<'_>,
        scale: f32,
        out_dtype: CoreDType,
    ) -> Result<Storage> {
        let op = "u8_to_float_scale";
        self.check_fits(&input, op)?;
        if input.storage.dtype() != CoreDType::U8 {
            return Err(Error::DTypeMismatch { op, expected: CoreDType::U8, got: input.storage.dtype() });
        }
        if !(out_dtype == CoreDType::F32 || out_dtype == CoreDType::F16 && self.ctx.caps().shader_f16) {
            return Err(Error::UnsupportedDType { op, dtype: out_dtype });
        }
        let n = input.layout.numel();
        let _p = profile::scope(|| format!("u8_scale {out_dtype} {n}"));
        self.alloc_wrap_nonempty(out_dtype, n, |out| {
            let (src, src_offset) = self.contiguous_or_dense(&input)?;
            vision::u8_to_float_scale(&self.ctx, src.raw(), out, n, src_offset, 0, scale, kdt(out_dtype))
                .core()
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_letterbox_rgb8(
        &self,
        images: &[View<'_>],
        taps: View<'_>,
        geoms: &[LetterboxImage],
        out_hw: [usize; 2],
        pad_value: u8,
        scale: f32,
        dtype: CoreDType,
    ) -> Result<Storage> {
        let [oh, ow] = out_hw;
        let per = 3 * oh * ow;
        if geoms.iter().any(|g| !vision::prefilter_fits(g.prefilter[0], g.prefilter[1])) {
            return Err(Error::NotSupported { op: "letterbox_rgb8", backend: BACKEND_NAME });
        }
        self.alloc_wrap(dtype, images.len() * per, |out| {
            let td = self.dense(&taps)?;
            for (i, (im, g)) in images.iter().zip(geoms).enumerate() {
                let (src, elem_off) = self.contiguous_or_dense(im)?;
                let d = LetterboxDesc {
                    out: [ow, oh],
                    src: g.src,
                    src_offset: elem_off * im.storage.dtype().size_in_bytes(),
                    pad: g.pad,
                    resized: g.resized,
                    prefilter: g.prefilter,
                    pad_value,
                    scale,
                    out_offset: i * per,
                    taps: g.taps,
                };
                vision::letterbox_rgb8(&self.ctx, src.raw(), td.raw(), out, &d, kdt(dtype)).core()?;
            }
            Ok(())
        })
    }
}
