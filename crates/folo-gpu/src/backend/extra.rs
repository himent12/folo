//! Extra [`GpuBackend`] op helpers (Philox-4x32-10 PRNG, mixed-dtype reductions, fused RoPE2d, fused
//! QKV+QK-RMSNorm+RoPE2d, FlashAttention, Muon, detection decode) kept outside `ops.rs`.

use folo_core::backend::{
    Backend, DetectDecode, FlashAttnParams, MuonItem, MuonSettings, QkvNormRopeParams, ReduceOp, View,
};
use folo_core::{DType as CoreDType, Error, Layout, Result, Shape, Storage};

use super::convert::{Core, kdt, split3};
use super::norm::check_norm_float;
use super::storage::Dense;
use super::{BACKEND_NAME, GpuBackend};
use crate::kernels::cast_many::{self, CastPair};
use crate::kernels::flash_attn::{self, FlashAttnConfig, FlashAttnGradOut};
use crate::kernels::reduce::{self, ReduceOp as GpuReduce};
use crate::kernels::rope::{self, QkvGradIn, QkvGradOut, QkvNormRopeConfig, Rope2dBufs};
use crate::kernels::{muon, rng, strided, vision};
use crate::profile;

enum RopeTab<'a> {
    Cast(Storage),
    Dense(Dense<'a>),
}

impl GpuBackend {
    fn rope_tab<'a>(&self, v: &View<'a>, table_dt: CoreDType) -> Result<RopeTab<'a>> {
        if v.storage.dtype() == table_dt {
            Ok(RopeTab::Dense(self.dense(v)?))
        } else {
            Ok(RopeTab::Cast(self.cast(*v, table_dt)?))
        }
    }

    fn rope_tab_buf<'a>(&self, tab: &'a RopeTab<'a>) -> Result<&'a wgpu::Buffer> {
        match tab {
            RopeTab::Cast(st) => self.storage_buf(st),
            RopeTab::Dense(d) => Ok(d.raw()),
        }
    }

    pub(super) fn run_reduce_as(
        &self,
        op: ReduceOp,
        x: View<'_>,
        dim: usize,
        out_dtype: CoreDType,
    ) -> Result<Storage> {
        const OP: &str = "reduce_as";
        if dim >= x.shape().rank() {
            return Err(Error::DimOutOfRange { op: OP, dim: dim as isize, rank: x.shape().rank() });
        }
        self.check_fits(&x, OP)?;
        if matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) {
            if out_dtype != CoreDType::I64 {
                return Err(Error::DTypeMismatch { op: OP, expected: CoreDType::I64, got: out_dtype });
            }
            return self.reduce(op, x, dim);
        }
        let xdt = x.storage.dtype();
        if !matches!(xdt, CoreDType::F32 | CoreDType::F16) {
            return Err(Error::UnsupportedDType { op: OP, dtype: xdt });
        }
        if !matches!(out_dtype, CoreDType::F32 | CoreDType::F16) {
            return Err(Error::UnsupportedDType { op: OP, dtype: out_dtype });
        }
        if !self.computes_f16() && (xdt == CoreDType::F16 || out_dtype == CoreDType::F16) {
            let s = if xdt == CoreDType::F16 {
                let wide = self.cast(x, CoreDType::F32)?;
                self.reduce(op, View::new(&wide, &Layout::contiguous(x.shape().clone())), dim)?
            } else {
                self.reduce(op, x, dim)?
            };
            return if out_dtype == CoreDType::F32 {
                Ok(s)
            } else {
                let whole = Layout::contiguous(Shape::new(&[s.len()]));
                self.cast(View::new(&s, &whole), CoreDType::F16)
            };
        }
        if out_dtype == xdt {
            return self.reduce(op, x, dim);
        }
        let (outer, r, inner) = split3(x.shape().dims(), dim);
        let _p = profile::scope(|| {
            format!("reduce_as {op:?} {xdt}->{out_dtype} {:?} dim {dim}", x.shape().dims())
        });
        self.alloc_wrap_nonempty(out_dtype, outer * inner, |out| {
            let xd = self.dense(&x)?;
            let gop = match op {
                ReduceOp::Sum => GpuReduce::Sum,
                ReduceOp::Max => GpuReduce::Max,
                ReduceOp::Min => GpuReduce::Min,
                ReduceOp::ArgMax | ReduceOp::ArgMin => unreachable!(),
            };
            reduce::reduce_split_as(
                &self.ctx,
                gop,
                (xd.raw(), kdt(xdt)),
                (out, kdt(out_dtype)),
                outer,
                r,
                inner,
            )
            .core()
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_rope2d(
        &self,
        x: View<'_>,
        cos_h: View<'_>,
        sin_h: View<'_>,
        cos_w: View<'_>,
        sin_w: View<'_>,
        inverse: bool,
    ) -> Result<Storage> {
        const OP: &str = "rope2d";
        if self.ctx.caps().max_storage_buffers < 6 {
            return Err(Error::NotSupported { op: OP, backend: BACKEND_NAME });
        }
        for v in [&x, &cos_h, &sin_h, &cos_w, &sin_w] {
            self.buf(v)?;
            self.check_fits(v, OP)?;
        }
        let x_dt = check_norm_float(self, &x, OP)?;
        let t_dts = [
            check_norm_float(self, &cos_h, OP)?,
            check_norm_float(self, &sin_h, OP)?,
            check_norm_float(self, &cos_w, OP)?,
            check_norm_float(self, &sin_w, OP)?,
        ];
        if x.shape().rank() != 4 {
            return Err(Error::InvalidShape {
                op: OP,
                shape: x.shape().clone(),
                msg: "expected [B, H, h * w, D]".into(),
            });
        }
        let xd = x.shape().dims();
        let (b, heads, n, d) = (xd[0], xd[1], xd[2], xd[3]);
        if d < 4 || !d.is_multiple_of(4) {
            return Err(Error::InvalidShape {
                op: OP,
                shape: x.shape().clone(),
                msg: format!("head_dim must be >= 4 and divisible by 4 (got {d})"),
            });
        }
        let q = d / 4;
        if cos_h.shape().rank() != 2 || cos_w.shape().rank() != 2 {
            let bad = if cos_h.shape().rank() != 2 { cos_h.shape() } else { cos_w.shape() };
            return Err(Error::InvalidShape {
                op: OP,
                shape: bad.clone(),
                msg: "cos/sin tables must be rank 2".into(),
            });
        }
        let (h, w) = (cos_h.shape().dims()[0], cos_w.shape().dims()[0]);
        for (tab, exp) in [(&cos_h, [h, q]), (&sin_h, [h, q]), (&cos_w, [w, q]), (&sin_w, [w, q])] {
            if tab.shape().dims() != exp {
                return Err(Error::ShapeMismatch { op: OP, lhs: Shape::new(&exp), rhs: tab.shape().clone() });
            }
        }
        if h.checked_mul(w) != Some(n) {
            return Err(Error::InvalidShape {
                op: OP,
                shape: x.shape().clone(),
                msg: format!("sequence length {n} != h * w ({h} * {w})"),
            });
        }
        let table_dt = if t_dts.iter().all(|&dt| dt == t_dts[0]) { t_dts[0] } else { CoreDType::F32 };
        let _p = profile::scope(|| {
            format!(
                "rope2d{} {b}x{heads}x{h}x{w}x{d} {x_dt:?}/{table_dt:?}",
                if inverse { "_bwd" } else { "" }
            )
        });
        let len = x.layout.numel();
        self.alloc_wrap_nonempty(x_dt, len, |out| {
            let x_dense = self.dense(&x)?;
            let ch = self.rope_tab(&cos_h, table_dt)?;
            let sh = self.rope_tab(&sin_h, table_dt)?;
            let cw = self.rope_tab(&cos_w, table_dt)?;
            let sw = self.rope_tab(&sin_w, table_dt)?;
            rope::rope2d(
                &self.ctx,
                x_dense.raw(),
                self.rope_tab_buf(&ch)?,
                self.rope_tab_buf(&sh)?,
                self.rope_tab_buf(&cw)?,
                self.rope_tab_buf(&sw)?,
                out,
                b * heads,
                h,
                w,
                q,
                kdt(x_dt),
                kdt(table_dt),
                inverse,
            )
            .core()
        })
    }

    pub(super) fn run_rand_uniform_philox(
        &self,
        dtype: CoreDType,
        len: usize,
        lo: f32,
        hi: f32,
        key: u64,
        offset: u64,
    ) -> Result<Storage> {
        let _p = profile::scope(|| format!("philox_uniform {len}"));
        let clamp = folo_core::rng::philox::uniform_clamp_bounds(dtype, lo, hi)?;
        match dtype {
            CoreDType::F32 => self.alloc_wrap(dtype, len, |out| {
                rng::rand_uniform_philox_clamped(&self.ctx, out, len, lo, hi, clamp, key, offset, kdt(dtype))
                    .core()
            }),
            CoreDType::F16 if self.ctx.caps().shader_f16 => self.alloc_wrap(dtype, len, |out| {
                rng::rand_uniform_philox_clamped(&self.ctx, out, len, lo, hi, clamp, key, offset, kdt(dtype))
                    .core()
            }),
            CoreDType::F16 => {
                let tmp = self.alloc_wrap(CoreDType::F32, len, |out| {
                    rng::rand_uniform_philox_clamped(
                        &self.ctx,
                        out,
                        len,
                        lo,
                        hi,
                        clamp,
                        key,
                        offset,
                        kdt(CoreDType::F32),
                    )
                    .core()
                })?;
                self.cast(View::new(&tmp, &Layout::contiguous(Shape::new(&[len]))), CoreDType::F16)
            }
            _ => Err(Error::UnsupportedDType { op: "rand_uniform_philox", dtype }),
        }
    }

    pub(super) fn run_rand_normal_philox(
        &self,
        dtype: CoreDType,
        len: usize,
        mean: f32,
        std: f32,
        key: u64,
        offset: u64,
    ) -> Result<Storage> {
        let _p = profile::scope(|| format!("philox_normal {len}"));
        match dtype {
            CoreDType::F32 => self.alloc_wrap(dtype, len, |out| {
                rng::rand_normal_philox(&self.ctx, out, len, mean, std, key, offset, kdt(dtype)).core()
            }),
            CoreDType::F16 if self.ctx.caps().shader_f16 => self.alloc_wrap(dtype, len, |out| {
                rng::rand_normal_philox(&self.ctx, out, len, mean, std, key, offset, kdt(dtype)).core()
            }),
            CoreDType::F16 => {
                let tmp = self.run_rand_normal_philox(CoreDType::F32, len, mean, std, key, offset)?;
                self.cast(View::new(&tmp, &Layout::contiguous(Shape::new(&[len]))), CoreDType::F16)
            }
            _ => Err(Error::UnsupportedDType { op: "rand_normal_philox", dtype }),
        }
    }

    pub(super) fn run_cast_many_f32_to_f16(&self, srcs: &[View<'_>]) -> Result<Vec<Storage>> {
        const OP: &str = "cast_many_f32_to_f16";
        if srcs.is_empty() {
            return Ok(Vec::new());
        }
        for v in srcs {
            self.buf(v)?;
            self.check_fits(v, OP)?;
            if v.storage.dtype() != CoreDType::F32 {
                return Err(Error::DTypeMismatch {
                    op: OP,
                    expected: CoreDType::F32,
                    got: v.storage.dtype(),
                });
            }
        }
        let _p = profile::scope(|| format!("cast_many_f16 n={}", srcs.len()));
        let dense: Vec<Dense<'_>> = srcs.iter().map(|v| self.dense(v)).collect::<Result<Vec<_>>>()?;
        let mut dsts = Vec::with_capacity(srcs.len());
        for v in srcs {
            dsts.push((v.layout.numel(), self.alloc(CoreDType::F16, v.layout.numel())?));
        }
        let pairs: Vec<CastPair<'_>> = dense
            .iter()
            .zip(&dsts)
            .filter(|(_, (n, _))| *n > 0)
            .map(|(src, (n, dst))| CastPair { src: src.raw(), dst: dst.raw(), n: *n })
            .collect();
        if !pairs.is_empty() {
            cast_many::cast_many_f32_to_f16(&self.ctx, &pairs).core()?;
        }
        Ok(dsts.into_iter().map(|(n, buf)| self.wrap(CoreDType::F16, n, buf)).collect())
    }

    pub(super) fn run_muon_step_many(&self, items: &mut [MuonItem<'_>], s: &MuonSettings) -> Result<()> {
        let _p = profile::scope(|| "muon_many".to_string());
        let dense = items
            .iter()
            .map(|it| Ok((self.dense(&it.momentum)?, self.dense(&it.grad)?)))
            .collect::<Result<Vec<_>>>()?;
        let mats = items
            .iter()
            .zip(&dense)
            .map(|(it, (m, g))| -> Result<_> {
                Ok(muon::MuonMatrix {
                    p: self.storage_buf(it.param)?,
                    m: m.raw(),
                    g: g.raw(),
                    rows: it.rows,
                    cols: it.cols,
                    scale: it.scale,
                    depthwise: it.depthwise,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let settings = muon::MuonSettings {
            momentum: s.momentum,
            nesterov: s.nesterov,
            step_coeffs: s.step_coeffs,
            cs9_coeffs: s.cs9_coeffs,
            cs9: s.cs9,
            steps: s.steps,
            schatten4: s.schatten4,
            eps: s.eps,
            lr: s.lr,
        };
        if muon::muon_step_many(&self.ctx, &mats, &settings).core()? {
            Ok(())
        } else {
            Err(Error::NotSupported { op: "muon_step_many", backend: BACKEND_NAME })
        }
    }

    pub(super) fn run_detect_candidates(
        &self,
        box_raw: View<'_>,
        cls_raw: View<'_>,
        anchors: View<'_>,
        p: &DetectDecode,
    ) -> Result<Storage> {
        let d = box_raw.shape().dims();
        let (b, a) = (d[0], d[2]);
        self.alloc_wrap(CoreDType::U32, b * (1 + vision::RECORD_WORDS * a), |out| {
            let (bd, cd, ad) = (self.dense(&box_raw)?, self.dense(&cls_raw)?, self.dense(&anchors)?);
            vision::detect_candidates(
                &self.ctx,
                bd.raw(),
                cd.raw(),
                ad.raw(),
                out,
                b,
                a,
                p.num_classes,
                p.reg_max,
                p.conf,
                kdt(box_raw.storage.dtype()),
            )
            .core()
        })
    }

    fn validate_qkv_cfg(
        &self,
        qkv: &View<'_>,
        p: &QkvNormRopeParams<'_>,
        op: &'static str,
    ) -> Result<(QkvNormRopeConfig, Option<CoreDType>)> {
        self.buf(qkv)?;
        self.check_fits(qkv, op)?;
        let x_dt = check_norm_float(self, qkv, op)?;
        if qkv.shape().rank() != 3 {
            return Err(Error::InvalidShape {
                op,
                shape: qkv.shape().clone(),
                msg: "expected [B, N, 3*D]".into(),
            });
        }
        let qd = qkv.shape().dims();
        let (b, n, three_d) = (qd[0], qd[1], qd[2]);
        let Some(denom) = p.num_heads.checked_mul(3).filter(|&v| v > 0) else {
            return Err(Error::InvalidShape {
                op,
                shape: qkv.shape().clone(),
                msg: format!("num_heads ({}) must be positive without 3 * num_heads overflow", p.num_heads),
            });
        };
        if three_d == 0 || !three_d.is_multiple_of(denom) {
            return Err(Error::InvalidShape {
                op,
                shape: qkv.shape().clone(),
                msg: format!("last dim {three_d} must be positive and divisible by 3 * num_heads ({denom})"),
            });
        }
        let head_dim = three_d / denom;
        let check_w = |w: Option<View<'_>>| -> Result<Option<CoreDType>> {
            let Some(wv) = w else { return Ok(None) };
            self.buf(&wv)?;
            self.check_fits(&wv, op)?;
            let dt = check_norm_float(self, &wv, op)?;
            if wv.shape().dims() != [head_dim] {
                return Err(Error::ShapeMismatch {
                    op,
                    lhs: Shape::new(&[head_dim]),
                    rhs: wv.shape().clone(),
                });
            }
            Ok(Some(dt))
        };
        let (wq_dt, wk_dt) = (check_w(p.w_q)?, check_w(p.w_k)?);
        let r_dt = if let Some(r) = &p.rope2d {
            let mut dts = [CoreDType::F32; 4];
            for (i, v) in [&r.cos_h, &r.sin_h, &r.cos_w, &r.sin_w].into_iter().enumerate() {
                self.buf(v)?;
                self.check_fits(v, op)?;
                dts[i] = check_norm_float(self, v, op)?;
            }
            if head_dim < 4 || !head_dim.is_multiple_of(4) || r.grid_h.checked_mul(r.grid_w) != Some(n) {
                return Err(Error::InvalidShape {
                    op,
                    shape: qkv.shape().clone(),
                    msg: format!("invalid rope2d grid {}x{} for n={n}, hd={head_dim}", r.grid_h, r.grid_w),
                });
            }
            let qd4 = head_dim / 4;
            for (tab, exp) in [
                (&r.cos_h, [r.grid_h, qd4]),
                (&r.sin_h, [r.grid_h, qd4]),
                (&r.cos_w, [r.grid_w, qd4]),
                (&r.sin_w, [r.grid_w, qd4]),
            ] {
                if tab.shape().dims() != exp {
                    return Err(Error::ShapeMismatch { op, lhs: Shape::new(&exp), rhs: tab.shape().clone() });
                }
            }
            Some(if dts.iter().all(|&d| d == dts[0]) { dts[0] } else { CoreDType::F32 })
        } else {
            None
        };
        Ok((
            QkvNormRopeConfig {
                b,
                n,
                heads: p.num_heads,
                head_dim,
                qk_norm: p.qk_norm,
                eps_q: p.eps_q,
                eps_k: p.eps_k,
                x_dtype: kdt(x_dt),
                wq_dtype: wq_dt.map(kdt),
                wk_dtype: wk_dt.map(kdt),
            },
            r_dt,
        ))
    }

    pub(super) fn run_qkv_qk_norm_rope2d(
        &self,
        qkv: View<'_>,
        p: &QkvNormRopeParams<'_>,
    ) -> Result<(Storage, Storage, Storage, Option<Storage>)> {
        const OP: &str = "qkv_qk_norm_rope2d";
        let need_bufs = match (p.rope2d.is_some(), p.qk_norm && p.save_rstd) {
            (false, false) => 6,
            (false, true) => 7,
            (true, false) => 10,
            (true, true) => 11,
        };
        if self.ctx.caps().max_storage_buffers < need_bufs {
            return Err(Error::NotSupported { op: OP, backend: BACKEND_NAME });
        }
        let (cfg, r_dt) = self.validate_qkv_cfg(&qkv, p, OP)?;
        let x_dt = qkv.storage.dtype();
        let part_elems = qkv.layout.numel() / 3;
        let _p = profile::scope(|| {
            format!(
                "qkv_norm_rope {}x{}x{}x{} norm={} rope={} {x_dt:?}",
                cfg.b,
                cfg.heads,
                cfg.n,
                cfg.head_dim,
                cfg.qk_norm as u8,
                p.rope2d.is_some() as u8
            )
        });
        let q_buf = self.alloc(x_dt, part_elems)?;
        let k_buf = self.alloc(x_dt, part_elems)?;
        let v_buf = self.alloc(x_dt, part_elems)?;
        let rstd_elems = if cfg.b == 0 || cfg.n == 0 {
            0
        } else {
            cfg.b
                .checked_mul(cfg.heads)
                .and_then(|bh| bh.checked_mul(cfg.n))
                .and_then(|m| m.checked_mul(2))
                .ok_or_else(|| Error::InvalidShape {
                op: OP,
                shape: qkv.shape().clone(),
                msg: "rstd size overflow".into(),
            })?
        };
        let rstd_buf =
            (cfg.qk_norm && p.save_rstd).then(|| self.alloc(CoreDType::F32, rstd_elems)).transpose()?;
        if part_elems > 0 {
            let qkv_d = self.dense(&qkv)?;
            let wq_d = p.w_q.as_ref().map(|v| self.dense(v)).transpose()?;
            let wk_d = p.w_k.as_ref().map(|v| self.dense(v)).transpose()?;
            let rope_tabs = match (&p.rope2d, r_dt) {
                (Some(r), Some(dt)) => Some((
                    self.rope_tab(&r.cos_h, dt)?,
                    self.rope_tab(&r.sin_h, dt)?,
                    self.rope_tab(&r.cos_w, dt)?,
                    self.rope_tab(&r.sin_w, dt)?,
                    r.grid_h,
                    r.grid_w,
                    dt,
                )),
                _ => None,
            };
            let rope_arg = match &rope_tabs {
                Some((ch, sh, cw, sw, gh, gw, dt)) => Some(Rope2dBufs {
                    cos_h: self.rope_tab_buf(ch)?,
                    sin_h: self.rope_tab_buf(sh)?,
                    cos_w: self.rope_tab_buf(cw)?,
                    sin_w: self.rope_tab_buf(sw)?,
                    grid_h: *gh,
                    grid_w: *gw,
                    dtype: kdt(*dt),
                }),
                None => None,
            };
            rope::qkv_qk_norm_rope2d_fwd(
                &self.ctx,
                qkv_d.raw(),
                wq_d.as_ref().map(Dense::raw),
                wk_d.as_ref().map(Dense::raw),
                rope_arg.as_ref(),
                q_buf.raw(),
                k_buf.raw(),
                v_buf.raw(),
                rstd_buf.as_ref().map(|b| b.raw()),
                cfg,
            )
            .core()?;
        } else if rstd_elems > 0
            && let Some(r) = &rstd_buf
        {
            strided::fill_words(&self.ctx, r.raw(), rstd_elems, 0, 0).core()?;
        }
        Ok((
            self.wrap(x_dt, part_elems, q_buf),
            self.wrap(x_dt, part_elems, k_buf),
            self.wrap(x_dt, part_elems, v_buf),
            rstd_buf.map(|b| self.wrap(CoreDType::F32, rstd_elems, b)),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_qkv_qk_norm_rope2d_backward(
        &self,
        qkv: View<'_>,
        dq: Option<View<'_>>,
        dk: Option<View<'_>>,
        dv: Option<View<'_>>,
        rstd_qk: Option<View<'_>>,
        p: &QkvNormRopeParams<'_>,
        need: [bool; 3],
    ) -> Result<(Option<Storage>, Option<Storage>, Option<Storage>)> {
        const OP: &str = "qkv_qk_norm_rope2d_backward";
        let need_bufs = if p.rope2d.is_some() { 12 } else { 8 };
        if self.ctx.caps().max_storage_buffers < need_bufs {
            return Err(Error::NotSupported { op: OP, backend: BACKEND_NAME });
        }
        let (cfg, r_dt) = self.validate_qkv_cfg(&qkv, p, OP)?;
        let x_dt = qkv.storage.dtype();
        let exp_g = [cfg.b, cfg.heads, cfg.n, cfg.head_dim];
        for g in [dq, dk, dv].into_iter().flatten() {
            self.buf(&g)?;
            self.check_fits(&g, OP)?;
            if g.storage.dtype() != x_dt {
                return Err(Error::DTypeMismatch { op: OP, expected: x_dt, got: g.storage.dtype() });
            }
            if g.shape().dims() != exp_g {
                return Err(Error::ShapeMismatch { op: OP, lhs: Shape::new(&exp_g), rhs: g.shape().clone() });
            }
        }
        if cfg.qk_norm && rstd_qk.is_none() {
            return Err(Error::InvalidArgument { op: OP, msg: "missing rstd_qk".into() });
        }
        if let Some(r) = &rstd_qk {
            self.buf(r)?;
            self.check_fits(r, OP)?;
            if r.storage.dtype() != CoreDType::F32 {
                return Err(Error::DTypeMismatch {
                    op: OP,
                    expected: CoreDType::F32,
                    got: r.storage.dtype(),
                });
            }
            let exp_r = [2, cfg.b, cfg.heads, cfg.n];
            if r.shape().dims() != exp_r {
                return Err(Error::ShapeMismatch { op: OP, lhs: Shape::new(&exp_r), rhs: r.shape().clone() });
            }
        }
        let qkv_elems = qkv.layout.numel();
        let dqkv_buf = need[0].then(|| self.alloc(x_dt, qkv_elems)).transpose()?;
        let dwq_buf = (need[1] && cfg.qk_norm && p.w_q.is_some() && dq.is_some())
            .then(|| self.alloc(CoreDType::F32, cfg.head_dim))
            .transpose()?;
        let dwk_buf = (need[2] && cfg.qk_norm && p.w_k.is_some() && dk.is_some())
            .then(|| self.alloc(CoreDType::F32, cfg.head_dim))
            .transpose()?;
        if qkv_elems > 0 {
            let qkv_d = self.dense(&qkv)?;
            let dq_d = dq.as_ref().map(|v| self.dense(v)).transpose()?;
            let dk_d = dk.as_ref().map(|v| self.dense(v)).transpose()?;
            let dv_d = dv.as_ref().map(|v| self.dense(v)).transpose()?;
            let r_d = rstd_qk.as_ref().map(|v| self.dense(v)).transpose()?;
            let wq_d = p.w_q.as_ref().map(|v| self.dense(v)).transpose()?;
            let wk_d = p.w_k.as_ref().map(|v| self.dense(v)).transpose()?;
            let rope_tabs = match (&p.rope2d, r_dt) {
                (Some(r), Some(dt)) => Some((
                    self.rope_tab(&r.cos_h, dt)?,
                    self.rope_tab(&r.sin_h, dt)?,
                    self.rope_tab(&r.cos_w, dt)?,
                    self.rope_tab(&r.sin_w, dt)?,
                    r.grid_h,
                    r.grid_w,
                    dt,
                )),
                _ => None,
            };
            let rope_arg = match &rope_tabs {
                Some((ch, sh, cw, sw, gh, gw, dt)) => Some(Rope2dBufs {
                    cos_h: self.rope_tab_buf(ch)?,
                    sin_h: self.rope_tab_buf(sh)?,
                    cos_w: self.rope_tab_buf(cw)?,
                    sin_w: self.rope_tab_buf(sw)?,
                    grid_h: *gh,
                    grid_w: *gw,
                    dtype: kdt(*dt),
                }),
                None => None,
            };
            rope::qkv_qk_norm_rope2d_bwd(
                &self.ctx,
                qkv_d.raw(),
                QkvGradIn {
                    dq: dq_d.as_ref().map(Dense::raw),
                    dk: dk_d.as_ref().map(Dense::raw),
                    dv: dv_d.as_ref().map(Dense::raw),
                },
                r_d.as_ref().map(Dense::raw),
                wq_d.as_ref().map(Dense::raw),
                wk_d.as_ref().map(Dense::raw),
                rope_arg.as_ref(),
                QkvGradOut {
                    dqkv: dqkv_buf.as_ref().map(|b| b.raw()),
                    dw_q: dwq_buf.as_ref().map(|b| b.raw()),
                    dw_k: dwk_buf.as_ref().map(|b| b.raw()),
                },
                cfg,
            )
            .core()?;
        } else if cfg.head_dim > 0 {
            for buf in [dwq_buf.as_ref(), dwk_buf.as_ref()].into_iter().flatten() {
                strided::fill_words(&self.ctx, buf.raw(), cfg.head_dim, 0, 0).core()?;
            }
        }
        Ok((
            dqkv_buf.map(|b| self.wrap(x_dt, qkv_elems, b)),
            dwq_buf.map(|b| self.wrap(CoreDType::F32, cfg.head_dim, b)),
            dwk_buf.map(|b| self.wrap(CoreDType::F32, cfg.head_dim, b)),
        ))
    }

    fn flash_attn_cfg(
        &self,
        q: &View<'_>,
        k: &View<'_>,
        v: &View<'_>,
        p: &FlashAttnParams,
        op: &'static str,
    ) -> Result<(FlashAttnConfig, CoreDType)> {
        for view in [q, k, v] {
            self.buf(view)?;
            self.check_fits(view, op)?;
        }
        let dt = check_norm_float(self, q, op)?;
        if k.storage.dtype() != dt {
            return Err(Error::DTypeMismatch { op, expected: dt, got: k.storage.dtype() });
        }
        if v.storage.dtype() != dt {
            return Err(Error::DTypeMismatch { op, expected: dt, got: v.storage.dtype() });
        }
        for view in [q, k, v] {
            if view.shape().rank() != 4 {
                return Err(Error::InvalidShape {
                    op,
                    shape: view.shape().clone(),
                    msg: "expected rank-4".into(),
                });
            }
        }
        let (qd, kd, vd) = (q.shape().dims(), k.shape().dims(), v.shape().dims());
        if (kd[0], kd[1], kd[3]) != (qd[0], qd[1], qd[3]) {
            return Err(Error::ShapeMismatch {
                op,
                lhs: Shape::new(&[qd[0], qd[1], kd[2], qd[3]]),
                rhs: k.shape().clone(),
            });
        }
        if vd != kd {
            return Err(Error::ShapeMismatch { op, lhs: k.shape().clone(), rhs: v.shape().clone() });
        }
        let (b, heads, n_q, head_dim, n_kv) = (qd[0], qd[1], qd[2], qd[3], kd[2]);
        let lim = self.ctx.caps().max_workgroups_per_dim as usize;
        if head_dim == 0
            || head_dim > flash_attn::GEN_MAX_HD
            || b.checked_mul(heads).is_none_or(|bh| bh > lim)
            || n_q > lim
            || n_kv > lim
        {
            return Err(Error::NotSupported { op, backend: BACKEND_NAME });
        }
        Ok((
            FlashAttnConfig {
                b,
                heads,
                n_q,
                n_kv,
                head_dim,
                scale: p.scale,
                causal: p.causal,
                past_len: p.past_len,
                out_bnhd: p.out_bnhd,
                dtype: kdt(dt),
            },
            dt,
        ))
    }

    pub(super) fn run_flash_attn(
        &self,
        q: View<'_>,
        k: View<'_>,
        v: View<'_>,
        p: &FlashAttnParams,
    ) -> Result<(Storage, Option<Storage>)> {
        const OP: &str = "flash_attn";
        let need_bufs = if p.save_lse { 5 } else { 4 };
        if self.ctx.caps().max_storage_buffers < need_bufs {
            return Err(Error::NotSupported { op: OP, backend: BACKEND_NAME });
        }
        let (cfg, dt) = self.flash_attn_cfg(&q, &k, &v, p, OP)?;
        let q_elems = q.layout.numel();
        let lse_elems = q_elems / cfg.head_dim;
        let _p = profile::scope(|| {
            format!(
                "flash_attn {}x{}x{}x{}x{} causal={} bnhd={} {dt:?}",
                cfg.b, cfg.heads, cfg.n_q, cfg.n_kv, cfg.head_dim, cfg.causal as u8, cfg.out_bnhd as u8
            )
        });
        let o_buf = self.alloc(dt, q_elems)?;
        let lse_buf = p.save_lse.then(|| self.alloc(CoreDType::F32, lse_elems)).transpose()?;
        if q_elems > 0 && cfg.n_kv > 0 {
            let (qd, kd, vd) = (self.dense(&q)?, self.dense(&k)?, self.dense(&v)?);
            flash_attn::flash_attn_forward(
                &self.ctx,
                qd.raw(),
                kd.raw(),
                vd.raw(),
                o_buf.raw(),
                lse_buf.as_ref().map(|b| b.raw()),
                cfg,
            )
            .core()?;
        } else if q_elems > 0 {
            strided::fill_words(&self.ctx, o_buf.raw(), (q_elems * kdt(dt).size()).div_ceil(4), 0, 0)
                .core()?;
            if let Some(l) = &lse_buf {
                let ni = f32::NEG_INFINITY.to_bits();
                strided::fill_words(&self.ctx, l.raw(), lse_elems, ni, ni).core()?;
            }
        }
        Ok((self.wrap(dt, q_elems, o_buf), lse_buf.map(|b| self.wrap(CoreDType::F32, lse_elems, b))))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_flash_attn_backward(
        &self,
        q: View<'_>,
        k: View<'_>,
        v: View<'_>,
        o: View<'_>,
        grad: View<'_>,
        lse: View<'_>,
        p: &FlashAttnParams,
        need: [bool; 3],
    ) -> Result<[Option<Storage>; 3]> {
        const OP: &str = "flash_attn_backward";
        let need_bufs = if need[1] || need[2] {
            8
        } else if need[0] {
            7
        } else {
            0
        };
        if self.ctx.caps().max_storage_buffers < need_bufs {
            return Err(Error::NotSupported { op: OP, backend: BACKEND_NAME });
        }
        let (cfg, dt) = self.flash_attn_cfg(&q, &k, &v, p, OP)?;
        for view in [&o, &grad, &lse] {
            self.buf(view)?;
            self.check_fits(view, OP)?;
        }
        if o.storage.dtype() != dt {
            return Err(Error::DTypeMismatch { op: OP, expected: dt, got: o.storage.dtype() });
        }
        if grad.storage.dtype() != dt {
            return Err(Error::DTypeMismatch { op: OP, expected: dt, got: grad.storage.dtype() });
        }
        if lse.storage.dtype() != CoreDType::F32 {
            return Err(Error::DTypeMismatch { op: OP, expected: CoreDType::F32, got: lse.storage.dtype() });
        }
        let exp_o = if cfg.out_bnhd {
            [cfg.b, cfg.n_q, cfg.heads, cfg.head_dim]
        } else {
            [cfg.b, cfg.heads, cfg.n_q, cfg.head_dim]
        };
        if o.shape().dims() != exp_o {
            return Err(Error::ShapeMismatch { op: OP, lhs: Shape::new(&exp_o), rhs: o.shape().clone() });
        }
        if grad.shape().dims() != exp_o {
            return Err(Error::ShapeMismatch { op: OP, lhs: Shape::new(&exp_o), rhs: grad.shape().clone() });
        }
        let exp_lse = [cfg.b, cfg.heads, cfg.n_q];
        if lse.shape().dims() != exp_lse {
            return Err(Error::ShapeMismatch { op: OP, lhs: Shape::new(&exp_lse), rhs: lse.shape().clone() });
        }
        let q_elems = q.layout.numel();
        let kv_elems = k.layout.numel();
        let _p = profile::scope(|| {
            format!(
                "flash_attn_bwd {}x{}x{}x{}x{} causal={} {dt:?}",
                cfg.b, cfg.heads, cfg.n_q, cfg.n_kv, cfg.head_dim, cfg.causal as u8
            )
        });
        let dq_buf = need[0].then(|| self.alloc(dt, q_elems)).transpose()?;
        let dk_buf = need[1].then(|| self.alloc(dt, kv_elems)).transpose()?;
        let dv_buf = need[2].then(|| self.alloc(dt, kv_elems)).transpose()?;
        if q_elems > 0 && kv_elems > 0 && need.iter().any(|&x| x) {
            let (qd, kd, vd) = (self.dense(&q)?, self.dense(&k)?, self.dense(&v)?);
            let (od, gd, ld) = (self.dense(&o)?, self.dense(&grad)?, self.dense(&lse)?);
            flash_attn::flash_attn_backward(
                &self.ctx,
                qd.raw(),
                kd.raw(),
                vd.raw(),
                od.raw(),
                gd.raw(),
                ld.raw(),
                FlashAttnGradOut {
                    dq: dq_buf.as_ref().map(|b| b.raw()),
                    dk: dk_buf.as_ref().map(|b| b.raw()),
                    dv: dv_buf.as_ref().map(|b| b.raw()),
                },
                cfg,
            )
            .core()?;
        } else {
            let esz = kdt(dt).size();
            if q_elems > 0
                && let Some(dq) = &dq_buf
            {
                strided::fill_words(&self.ctx, dq.raw(), (q_elems * esz).div_ceil(4), 0, 0).core()?;
            }
            if kv_elems > 0 {
                let kv_words = (kv_elems * esz).div_ceil(4);
                if let Some(dk) = &dk_buf {
                    strided::fill_words(&self.ctx, dk.raw(), kv_words, 0, 0).core()?;
                }
                if let Some(dv) = &dv_buf {
                    strided::fill_words(&self.ctx, dv.raw(), kv_words, 0, 0).core()?;
                }
            }
        }
        Ok([
            dq_buf.map(|b| self.wrap(dt, q_elems, b)),
            dk_buf.map(|b| self.wrap(dt, kv_elems, b)),
            dv_buf.map(|b| self.wrap(dt, kv_elems, b)),
        ])
    }
}
