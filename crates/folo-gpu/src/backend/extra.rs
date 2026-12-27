//! Extra [`GpuBackend`] op helpers (Philox-4x32-10 PRNG, mixed-dtype reductions, fused RoPE2d, fused
//! QKV+QK-RMSNorm+RoPE2d, FlashAttention, Muon) kept outside `ops.rs`.

use folo_core::backend::{
    Backend, FlashAttnParams, MuonItem, MuonSettings, QkvNormRopeParams, ReduceOp, View,
};
use folo_core::{DType as CoreDType, Error, Layout, Result, Shape, Storage};

use super::GpuBackend;
use super::convert::{Core, kdt, reduce_op, split3};
use super::storage::Dense;
use super::validate::{
    check_dim_in_range, check_dtype_eq, check_float_dt, check_min_storage_buffers, check_same_shape,
    check_shape_eq, inv_arg, inv_shape, not_supported,
};
use crate::error::GpuError;
use crate::kernels::cast_many::{self, CastPair};
use crate::kernels::flash_attn::{self, FlashAttnConfig, FlashAttnGradOut};
use crate::kernels::reduce;
use crate::kernels::rope::{self, QkvGradIn, QkvGradOut, QkvNormRopeConfig, Rope2dBufs};
use crate::kernels::{muon, rng, strided};
use crate::profile;

enum RopeTab<'a> {
    Cast(Storage),
    Dense(Dense<'a>),
}

struct PreparedRope<'a> {
    tabs: [RopeTab<'a>; 4],
    gh: usize,
    gw: usize,
    dt: CoreDType,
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

    fn check_rope_tables(
        &self,
        tabs: [&View<'_>; 4],
        gh: usize,
        gw: usize,
        q: usize,
        op: &'static str,
    ) -> Result<()> {
        for (tab, exp) in tabs.into_iter().zip([[gh, q], [gh, q], [gw, q], [gw, q]]) {
            check_shape_eq(op, &exp, tab.shape())?;
        }
        Ok(())
    }

    fn prepare_rope_tabs<'a>(&self, tabs: [&View<'a>; 4], dt: CoreDType) -> Result<[RopeTab<'a>; 4]> {
        Ok([
            self.rope_tab(tabs[0], dt)?,
            self.rope_tab(tabs[1], dt)?,
            self.rope_tab(tabs[2], dt)?,
            self.rope_tab(tabs[3], dt)?,
        ])
    }

    fn prepare_rope<'a>(
        &self,
        rope: &Option<folo_core::backend::Rope2dViews<'a>>,
        r_dt: Option<CoreDType>,
    ) -> Result<Option<PreparedRope<'a>>> {
        let (Some(r), Some(dt)) = (rope, r_dt) else { return Ok(None) };
        let tabs = self.prepare_rope_tabs([&r.cos_h, &r.sin_h, &r.cos_w, &r.sin_w], dt)?;
        Ok(Some(PreparedRope { tabs, gh: r.grid_h, gw: r.grid_w, dt }))
    }

    fn rope_bufs<'a>(&self, prep: &'a Option<PreparedRope<'a>>) -> Result<Option<Rope2dBufs<'a>>> {
        let Some(p) = prep else { return Ok(None) };
        Ok(Some(Rope2dBufs {
            cos_h: self.rope_tab_buf(&p.tabs[0])?,
            sin_h: self.rope_tab_buf(&p.tabs[1])?,
            cos_w: self.rope_tab_buf(&p.tabs[2])?,
            sin_w: self.rope_tab_buf(&p.tabs[3])?,
            grid_h: p.gh,
            grid_w: p.gw,
            dtype: kdt(p.dt),
        }))
    }

    fn alloc_float_or_f16_via_f32(
        &self,
        op: &'static str,
        dtype: CoreDType,
        len: usize,
        f: impl FnOnce(&wgpu::Buffer, crate::DType) -> std::result::Result<(), GpuError>,
    ) -> Result<Storage> {
        match dtype {
            CoreDType::F32 => self.alloc_wrap(dtype, len, |out| f(out, crate::DType::F32).core()),
            CoreDType::F16 if self.computes_f16() => {
                self.alloc_wrap(dtype, len, |out| f(out, crate::DType::F16).core())
            }
            CoreDType::F16 => {
                let tmp = self.alloc_wrap(CoreDType::F32, len, |out| f(out, crate::DType::F32).core())?;
                self.cast_whole(&tmp, CoreDType::F16)
            }
            _ => Err(Error::UnsupportedDType { op, dtype }),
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
        check_dim_in_range(OP, dim, x.shape().rank())?;
        self.check_fits(&x, OP)?;
        let Some(gop) = reduce_op(op) else {
            check_dtype_eq(OP, CoreDType::I64, out_dtype)?;
            return self.reduce(op, x, dim);
        };
        let xdt = x.storage.dtype();
        check_float_dt(OP, xdt)?;
        check_float_dt(OP, out_dtype)?;
        if !self.computes_f16() && (xdt == CoreDType::F16 || out_dtype == CoreDType::F16) {
            let s = if xdt == CoreDType::F16 {
                let wide = self.cast(x, CoreDType::F32)?;
                self.reduce(op, View::new(&wide, &Layout::contiguous(x.shape().clone())), dim)?
            } else {
                self.reduce(op, x, dim)?
            };
            return if out_dtype == CoreDType::F32 { Ok(s) } else { self.cast_whole(&s, CoreDType::F16) };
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
        check_min_storage_buffers(&self.ctx, 6, OP)?;
        let tabs = [&cos_h, &sin_h, &cos_w, &sin_w];
        self.check_views([&x, &cos_h, &sin_h, &cos_w, &sin_w], OP)?;
        let x_dt = self.check_float(&x, OP)?;
        let t_dts = [
            self.check_float(&cos_h, OP)?,
            self.check_float(&sin_h, OP)?,
            self.check_float(&cos_w, OP)?,
            self.check_float(&sin_w, OP)?,
        ];
        let [b, heads, n, d] = *x.shape().dims() else {
            return Err(inv_shape(OP, x.shape(), "expected [B, H, h * w, D]"));
        };
        if d < 4 || !d.is_multiple_of(4) {
            return Err(inv_shape(
                OP,
                x.shape(),
                format!("head_dim must be >= 4 and divisible by 4 (got {d})"),
            ));
        }
        if cos_h.shape().rank() != 2 || cos_w.shape().rank() != 2 {
            let bad = if cos_h.shape().rank() != 2 { cos_h.shape() } else { cos_w.shape() };
            return Err(inv_shape(OP, bad, "cos/sin tables must be rank 2"));
        }
        let (q, h, w) = (d / 4, cos_h.shape().dims()[0], cos_w.shape().dims()[0]);
        self.check_rope_tables(tabs, h, w, q, OP)?;
        if h.checked_mul(w) != Some(n) {
            return Err(inv_shape(OP, x.shape(), format!("sequence length {n} != h * w ({h} * {w})")));
        }
        let table_dt = if t_dts.iter().all(|&dt| dt == t_dts[0]) { t_dts[0] } else { CoreDType::F32 };
        let _p = profile::scope(|| {
            format!(
                "rope2d{} {b}x{heads}x{h}x{w}x{d} {x_dt:?}/{table_dt:?}",
                if inverse { "_bwd" } else { "" }
            )
        });
        self.alloc_wrap_nonempty(x_dt, x.layout.numel(), |out| {
            let (xd, p) = (self.dense(&x)?, self.prepare_rope_tabs(tabs, table_dt)?);
            rope::rope2d(
                &self.ctx,
                xd.raw(),
                self.rope_tab_buf(&p[0])?,
                self.rope_tab_buf(&p[1])?,
                self.rope_tab_buf(&p[2])?,
                self.rope_tab_buf(&p[3])?,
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
        self.alloc_float_or_f16_via_f32("rand_uniform_philox", dtype, len, |out, dt| {
            rng::rand_uniform_philox_clamped(&self.ctx, out, len, lo, hi, clamp, key, offset, dt)
        })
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
        self.alloc_float_or_f16_via_f32("rand_normal_philox", dtype, len, |out, dt| {
            rng::rand_normal_philox(&self.ctx, out, len, mean, std, key, offset, dt)
        })
    }

    pub(super) fn run_cast_many_f32_to_f16(&self, srcs: &[View<'_>]) -> Result<Vec<Storage>> {
        const OP: &str = "cast_many_f32_to_f16";
        if srcs.is_empty() {
            return Ok(Vec::new());
        }
        for v in srcs {
            self.check_views([v], OP)?;
            check_dtype_eq(OP, CoreDType::F32, v.storage.dtype())?;
        }
        let _p = profile::scope(|| format!("cast_many_f16 n={}", srcs.len()));
        let dense = srcs.iter().map(|v| self.dense(v)).collect::<Result<Vec<_>>>()?;
        let mut dsts = Vec::with_capacity(srcs.len());
        for v in srcs {
            let len = v.layout.numel();
            dsts.push((len, self.alloc(CoreDType::F16, len)?));
        }
        let pairs: Vec<_> = dense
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
                    v: it.normuon_v.as_deref().map(|v| self.storage_buf(v)).transpose()?,
                    rows: it.rows,
                    cols: it.cols,
                    scale: it.scale,
                    lr: (it.lr.to_bits() != s.lr.to_bits()).then_some(it.lr),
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
            normuon_beta2: s.normuon_beta2,
            normuon_eps: s.normuon_eps,
            cautious: s.cautious,
        };
        muon::muon_step_many(&self.ctx, &mats, &settings)
            .core()?
            .then_some(())
            .ok_or_else(|| not_supported("muon_step_many"))
    }

    fn validate_qkv_cfg(
        &self,
        qkv: &View<'_>,
        p: &QkvNormRopeParams<'_>,
        op: &'static str,
    ) -> Result<(QkvNormRopeConfig, Option<CoreDType>)> {
        self.check_views([qkv], op)?;
        let x_dt = self.check_float(qkv, op)?;
        let [b, n, three_d] = *qkv.shape().dims() else {
            return Err(inv_shape(op, qkv.shape(), "expected [B, N, 3*D]"));
        };
        let Some(denom) = p.num_heads.checked_mul(3).filter(|&v| v > 0) else {
            return Err(inv_shape(
                op,
                qkv.shape(),
                format!("num_heads ({}) must be positive without 3 * num_heads overflow", p.num_heads),
            ));
        };
        if three_d == 0 || !three_d.is_multiple_of(denom) {
            return Err(inv_shape(
                op,
                qkv.shape(),
                format!("last dim {three_d} must be positive and divisible by 3 * num_heads ({denom})"),
            ));
        }
        let head_dim = three_d / denom;
        let check_w = |w: Option<View<'_>>| -> Result<Option<CoreDType>> {
            let Some(wv) = w else { return Ok(None) };
            self.check_views([&wv], op)?;
            let dt = self.check_float(&wv, op)?;
            check_shape_eq(op, &[head_dim], wv.shape())?;
            Ok(Some(dt))
        };
        let (wq_dt, wk_dt) = (check_w(p.w_q)?, check_w(p.w_k)?);
        let r_dt = if let Some(r) = &p.rope2d {
            let tabs = [&r.cos_h, &r.sin_h, &r.cos_w, &r.sin_w];
            let mut dts = [CoreDType::F32; 4];
            for (slot, v) in dts.iter_mut().zip(tabs) {
                self.check_views([v], op)?;
                *slot = self.check_float(v, op)?;
            }
            if head_dim < 4 || !head_dim.is_multiple_of(4) || r.grid_h.checked_mul(r.grid_w) != Some(n) {
                return Err(inv_shape(
                    op,
                    qkv.shape(),
                    format!("invalid rope2d grid {}x{} for n={n}, hd={head_dim}", r.grid_h, r.grid_w),
                ));
            }
            self.check_rope_tables(tabs, r.grid_h, r.grid_w, head_dim / 4, op)?;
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
        let need_bufs = 6 + if p.rope2d.is_some() { 4 } else { 0 } + u32::from(p.qk_norm && p.save_rstd);
        check_min_storage_buffers(&self.ctx, need_bufs, OP)?;
        let (cfg, r_dt) = self.validate_qkv_cfg(&qkv, p, OP)?;
        let (x_dt, part_elems) = (qkv.storage.dtype(), qkv.layout.numel() / 3);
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
        let (q_buf, k_buf, v_buf) =
            (self.alloc(x_dt, part_elems)?, self.alloc(x_dt, part_elems)?, self.alloc(x_dt, part_elems)?);
        let rstd_elems = if cfg.b == 0 || cfg.n == 0 {
            0
        } else {
            cfg.b
                .checked_mul(cfg.heads)
                .and_then(|bh| bh.checked_mul(cfg.n))
                .and_then(|m| m.checked_mul(2))
                .ok_or_else(|| inv_shape(OP, qkv.shape(), "rstd size overflow"))?
        };
        let rstd_buf = self.alloc_opt(cfg.qk_norm && p.save_rstd, CoreDType::F32, rstd_elems)?;
        if part_elems > 0 {
            let (qkv_d, wq_d, wk_d) = (self.dense(&qkv)?, self.dense_opt(&p.w_q)?, self.dense_opt(&p.w_k)?);
            let rope_tabs = self.prepare_rope(&p.rope2d, r_dt)?;
            let rope_arg = self.rope_bufs(&rope_tabs)?;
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
            self.zero_buf(r.raw(), CoreDType::F32, rstd_elems)?;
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
        check_min_storage_buffers(&self.ctx, if p.rope2d.is_some() { 12 } else { 8 }, OP)?;
        let (cfg, r_dt) = self.validate_qkv_cfg(&qkv, p, OP)?;
        let x_dt = qkv.storage.dtype();
        for g in [dq, dk, dv].into_iter().flatten() {
            self.check_view_dt_shape(&g, x_dt, &[cfg.b, cfg.heads, cfg.n, cfg.head_dim], OP)?;
        }
        if cfg.qk_norm && rstd_qk.is_none() {
            return Err(inv_arg(OP, "missing rstd_qk"));
        }
        if let Some(r) = &rstd_qk {
            self.check_view_dt_shape(r, CoreDType::F32, &[2, cfg.b, cfg.heads, cfg.n], OP)?;
        }
        let qkv_elems = qkv.layout.numel();
        let [dqkv, dwq, dwk] = self.alloc_outs([
            (need[0], x_dt, qkv_elems),
            (need[1] && cfg.qk_norm && p.w_q.is_some() && dq.is_some(), CoreDType::F32, cfg.head_dim),
            (need[2] && cfg.qk_norm && p.w_k.is_some() && dk.is_some(), CoreDType::F32, cfg.head_dim),
        ])?;
        if qkv_elems > 0 {
            let (qkv_d, dq_d, dk_d, dv_d, r_d, wq_d, wk_d) = (
                self.dense(&qkv)?,
                self.dense_opt(&dq)?,
                self.dense_opt(&dk)?,
                self.dense_opt(&dv)?,
                self.dense_opt(&rstd_qk)?,
                self.dense_opt(&p.w_q)?,
                self.dense_opt(&p.w_k)?,
            );
            let rope_tabs = self.prepare_rope(&p.rope2d, r_dt)?;
            let rope_arg = self.rope_bufs(&rope_tabs)?;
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
                QkvGradOut { dqkv: dqkv.raw(), dw_q: dwq.raw(), dw_k: dwk.raw() },
                cfg,
            )
            .core()?;
        } else {
            self.zero_opt_bufs(&[&dwq, &dwk])?;
        }
        let [dqkv, dwq, dwk] = self.wrap_outs([dqkv, dwq, dwk]);
        Ok((dqkv, dwq, dwk))
    }

    fn flash_attn_cfg(
        &self,
        q: &View<'_>,
        k: &View<'_>,
        v: &View<'_>,
        p: &FlashAttnParams,
        op: &'static str,
    ) -> Result<(FlashAttnConfig, CoreDType)> {
        self.check_views([q, k, v], op)?;
        let dt = self.check_float(q, op)?;
        check_dtype_eq(op, dt, k.storage.dtype())?;
        check_dtype_eq(op, dt, v.storage.dtype())?;
        for view in [q, k, v] {
            if view.shape().rank() != 4 {
                return Err(inv_shape(op, view.shape(), "expected rank-4"));
            }
        }
        let (qd, kd) = (q.shape().dims(), k.shape().dims());
        if (kd[0], kd[1], kd[3]) != (qd[0], qd[1], qd[3]) {
            return Err(Error::ShapeMismatch {
                op,
                lhs: Shape::new(&[qd[0], qd[1], kd[2], qd[3]]),
                rhs: k.shape().clone(),
            });
        }
        check_same_shape(op, k.shape(), v.shape())?;
        let (b, heads, n_q, head_dim, n_kv) = (qd[0], qd[1], qd[2], qd[3], kd[2]);
        let lim = self.ctx.caps().max_workgroups_per_dim as usize;
        if head_dim == 0
            || head_dim > flash_attn::GEN_MAX_HD
            || b.checked_mul(heads).is_none_or(|bh| bh > lim)
            || n_q > lim
            || n_kv > lim
        {
            return Err(not_supported(op));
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
        check_min_storage_buffers(&self.ctx, if p.save_lse { 5 } else { 4 }, OP)?;
        let (cfg, dt) = self.flash_attn_cfg(&q, &k, &v, p, OP)?;
        let (q_elems, lse_elems) = (q.layout.numel(), q.layout.numel() / cfg.head_dim);
        let _p = profile::scope(|| {
            format!(
                "flash_attn {}x{}x{}x{}x{} causal={} bnhd={} {dt:?}",
                cfg.b, cfg.heads, cfg.n_q, cfg.n_kv, cfg.head_dim, cfg.causal as u8, cfg.out_bnhd as u8
            )
        });
        let (o_buf, lse_buf) =
            (self.alloc(dt, q_elems)?, self.alloc_opt(p.save_lse, CoreDType::F32, lse_elems)?);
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
            self.zero_buf(o_buf.raw(), dt, q_elems)?;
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
        check_min_storage_buffers(&self.ctx, need_bufs, OP)?;
        let (cfg, dt) = self.flash_attn_cfg(&q, &k, &v, p, OP)?;
        let exp_o = if cfg.out_bnhd {
            [cfg.b, cfg.n_q, cfg.heads, cfg.head_dim]
        } else {
            [cfg.b, cfg.heads, cfg.n_q, cfg.head_dim]
        };
        self.check_view_dt_shape(&o, dt, &exp_o, OP)?;
        self.check_view_dt_shape(&grad, dt, &exp_o, OP)?;
        self.check_view_dt_shape(&lse, CoreDType::F32, &[cfg.b, cfg.heads, cfg.n_q], OP)?;
        let (q_elems, kv_elems) = (q.layout.numel(), k.layout.numel());
        let _p = profile::scope(|| {
            format!(
                "flash_attn_bwd {}x{}x{}x{}x{} causal={} {dt:?}",
                cfg.b, cfg.heads, cfg.n_q, cfg.n_kv, cfg.head_dim, cfg.causal as u8
            )
        });
        let outs =
            self.alloc_outs([(need[0], dt, q_elems), (need[1], dt, kv_elems), (need[2], dt, kv_elems)])?;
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
                FlashAttnGradOut { dq: outs[0].raw(), dk: outs[1].raw(), dv: outs[2].raw() },
                cfg,
            )
            .core()?;
        } else {
            self.zero_opt_bufs(&[&outs[0], &outs[1], &outs[2]])?;
        }
        Ok(self.wrap_outs(outs))
    }
}
