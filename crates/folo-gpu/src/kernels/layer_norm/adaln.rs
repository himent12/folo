//! Fused WGSL LayerNorm + per-batch AdaLN modulation `(1 + scale) * y + shift` forward and backward dispatch.

use super::super::{check_buf, prod, strided, use_subgroups};
use super::shader;
use super::{
    DWB_MIN_CHUNK, DWB_SPLIT_MIN_OUTER, NORM_ROW_CACHE_MAX, check_eps, check_param_buf, check_storage_buf,
    check_u32_span,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

/// Per-batch AdaLN parameter (`scale` or `shift`) view `[B, D]` with element `offset` and `row_stride`.
///
/// When `D % 4 == 0`, both `offset` and `row_stride` must be multiples of 4 elements so the kernel can load
/// `vec4<f32>` / `vec4<f16>` directly (which always holds for `AdaLNZero` `[B, 6*D]` and `FiLM` `[B, 2*D]`).
#[derive(Clone, Copy)]
pub struct AdalnBuf<'a> {
    pub buf: &'a wgpu::Buffer,
    pub dtype: DType,
    pub offset: usize,
    pub row_stride: usize,
}

use Access::{Read as R, ReadWrite as RW};

static NORM_ADALN_FWD: KernelDef = KernelDef {
    name: "norm_adaln_fwd",
    storage: &[R, R, R, R, R, RW, RW],
    source: Source::Generated(shader::gen_adaln_fwd),
};
static NORM_ADALN_BWD_DX: KernelDef = KernelDef {
    name: "norm_adaln_bwd_dx",
    storage: &[R, R, R, R, R, RW],
    source: Source::Generated(shader::gen_adaln_bwd_dx),
};
static NORM_ADALN_BWD_AC: KernelDef = KernelDef {
    name: "norm_adaln_bwd_ac",
    storage: &[R, R, R, RW, RW],
    source: Source::Generated(|s| shader::gen_adaln_bwd_ac(s, true)),
};
static NORM_ADALN_BWD_AC1: KernelDef = KernelDef {
    name: "norm_adaln_bwd_ac1",
    storage: &[R, R, R, RW],
    source: Source::Generated(|s| shader::gen_adaln_bwd_ac(s, false)),
};
static NORM_ADALN_BWD_MOD: KernelDef = KernelDef {
    name: "norm_adaln_bwd_mod",
    storage: &[R, R, R, R, RW, RW],
    source: Source::Generated(shader::gen_adaln_bwd_mod_finish),
};
static NORM_ADALN_BWD_WB: KernelDef = KernelDef {
    name: "norm_adaln_bwd_wb",
    storage: &[R, R, R, RW, RW],
    source: Source::Generated(shader::gen_adaln_bwd_wb_finish),
};

pub(super) static ADALN_DEFS: &[&KernelDef] = &[
    &NORM_ADALN_FWD,
    &NORM_ADALN_BWD_DX,
    &NORM_ADALN_BWD_AC,
    &NORM_ADALN_BWD_AC1,
    &NORM_ADALN_BWD_MOD,
    &NORM_ADALN_BWD_WB,
];

fn check_adaln_buf(
    ctx: &GpuContext,
    param: Option<AdalnBuf<'_>>,
    batch: usize,
    d: usize,
    x_dtype: DType,
    vec4: bool,
    op: &'static str,
) -> Result<()> {
    let Some(p) = param else { return Ok(()) };
    match p.dtype {
        DType::F32 => {}
        DType::F16 if x_dtype == DType::F16 && ctx.caps().shader_f16 => {}
        DType::F16 if x_dtype == DType::F16 => return Err(GpuError::Unsupported("f16")),
        other => {
            return Err(GpuError::Shape(format!(
                "{op}: AdaLN param dtype {other:?} incompatible with activation dtype {x_dtype:?}"
            )));
        }
    }
    if !p.buf.size().is_multiple_of(4) {
        return Err(GpuError::Shape(format!(
            "{op}: AdaLN storage buffer size {} must be a multiple of 4 bytes",
            p.buf.size()
        )));
    }
    if vec4 && (!p.offset.is_multiple_of(4) || !p.row_stride.is_multiple_of(4)) {
        return Err(GpuError::Shape(format!(
            "{op}: AdaLN offset ({}) and row_stride ({}) must be multiples of 4 when d ({d}) % 4 == 0",
            p.offset, p.row_stride
        )));
    }
    if batch > 0 {
        let last_row = (batch - 1)
            .checked_mul(p.row_stride)
            .and_then(|s| s.checked_add(d))
            .and_then(|s| s.checked_add(p.offset))
            .ok_or_else(|| GpuError::Limit(format!("{op}: AdaLN buffer span overflows")))?;
        check_u32_span(last_row, op)?;
        check_buf(p.buf, last_row, p.dtype, op)?;
    }
    Ok(())
}

fn adaln_split_plan(batch: usize, s_len: usize, units: usize) -> (usize, usize) {
    let base_groups = batch.saturating_mul(units.div_ceil(32));
    if s_len < DWB_SPLIT_MIN_OUTER || base_groups >= 256 {
        return (1, s_len);
    }
    let s0 = 512usize.div_ceil(base_groups.max(1)).min((s_len / DWB_MIN_CHUNK).max(1)).min(64);
    if s0 <= 1 {
        return (1, s_len);
    }
    let chunk = s_len.div_ceil(s0);
    (s_len.div_ceil(chunk), chunk)
}

/// Fused LayerNorm + per-batch AdaLN `(1 + scale) * y + shift` forward over dense `[batch, s_len, d]`
/// (`F32` or `F16` activations and params, `F32` `stats [batch * s_len, 2]` storing `(mean, rstd)`).
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_adaln_forward(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    weight: Option<(&wgpu::Buffer, DType)>,
    bias: Option<(&wgpu::Buffer, DType)>,
    scale: Option<AdalnBuf<'_>>,
    shift: Option<AdalnBuf<'_>>,
    y: &wgpu::Buffer,
    stats: &wgpu::Buffer,
    batch: usize,
    s_len: usize,
    d: usize,
    eps: f32,
    dtype: DType,
) -> Result<()> {
    let op = "layer_norm_adaln_forward";
    check_dtype(ctx, dtype, op)?;
    check_eps(eps, op)?;
    if d == 0 {
        return Err(GpuError::Shape(format!("{op}: d must be > 0")));
    }
    let outer = prod(&[batch, s_len])?;
    let total = prod(&[outer, d])?;
    let stats_len = prod(&[outer, 2])?;
    check_storage_buf(x, total, dtype, op)?;
    check_storage_buf(y, total, dtype, op)?;
    check_storage_buf(stats, stats_len, DType::F32, op)?;
    check_param_buf(ctx, weight, d, dtype, op)?;
    check_param_buf(ctx, bias, d, dtype, op)?;
    let vec4 = d.is_multiple_of(4);
    check_adaln_buf(ctx, scale, batch, d, dtype, vec4, op)?;
    check_adaln_buf(ctx, shift, batch, d, dtype, vec4, op)?;
    if ctx.caps().max_storage_buffers < 7 {
        return Err(GpuError::Limit(format!(
            "{op}: requires 7 storage buffers, adapter supports {}",
            ctx.caps().max_storage_buffers
        )));
    }
    if total == 0 {
        return Ok(());
    }
    let units = if vec4 { d / 4 } else { d };
    let div = if vec4 { 4 } else { 1 };
    check_u32_span(prod(&[outer, units])?, op)?;
    check_u32_span(stats_len, op)?;
    let mut spec = Spec::new()
        .bool("HAS_W", weight.is_some())
        .bool("HAS_B", bias.is_some())
        .bool("HAS_SC", scale.is_some())
        .bool("HAS_SH", shift.is_some())
        .bool("VEC4", vec4)
        .bool("CACHE", units <= NORM_ROW_CACHE_MAX)
        .f16(dtype == DType::F16)
        .subgroups(use_subgroups(ctx));
    if weight.is_some_and(|(_, dt)| dt == DType::F16) {
        spec = spec.bool("W_F16", true);
    }
    if bias.is_some_and(|(_, dt)| dt == DType::F16) {
        spec = spec.bool("B_F16", true);
    }
    if scale.is_some_and(|p| p.dtype == DType::F16) {
        spec = spec.bool("SC_F16", true);
    }
    if shift.is_some_and(|p| p.dtype == DType::F16) {
        spec = spec.bool("SH_F16", true);
    }
    let k = ctx.kernel(&NORM_ADALN_FWD, spec)?;
    let p = Params::new()
        .uz(outer)?
        .uz(units)?
        .f((1.0 / d as f64) as f32)
        .f(eps)
        .f(eps.sqrt())
        .uz(s_len)?
        .uz(scale.map_or(0, |s| s.offset / div))?
        .uz(scale.map_or(0, |s| s.row_stride / div))?
        .uz(shift.map_or(0, |s| s.offset / div))?
        .uz(shift.map_or(0, |s| s.row_stride / div))?;
    ctx.dispatch(
        &k,
        &[
            x,
            weight.map_or(ctx.dummy(), |(b, _)| b),
            bias.map_or(ctx.dummy(), |(b, _)| b),
            scale.map_or(ctx.dummy(), |s| s.buf),
            shift.map_or(ctx.dummy(), |s| s.buf),
            y,
            stats,
        ],
        &p,
        ctx.grid_1d(outer as u64 * 256, 256)?,
    )
}

/// Fused LayerNorm + per-batch AdaLN backward over dense `[batch, s_len, d]`.
///
/// Writes optional `dx [batch, s_len, d]` (`dtype`) and `F32` parameter gradients `dweight [d]`,
/// `dbias [d]`, `dscale [batch, d]`, `dshift [batch, d]`. Every dispatch uses at most 6 storage bindings.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_adaln_backward(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    weight: Option<(&wgpu::Buffer, DType)>,
    bias: Option<(&wgpu::Buffer, DType)>,
    scale: Option<AdalnBuf<'_>>,
    stats: &wgpu::Buffer,
    dx: Option<&wgpu::Buffer>,
    dweight: Option<&wgpu::Buffer>,
    dbias: Option<&wgpu::Buffer>,
    dscale: Option<&wgpu::Buffer>,
    dshift: Option<&wgpu::Buffer>,
    batch: usize,
    s_len: usize,
    d: usize,
    dtype: DType,
) -> Result<()> {
    let op = "layer_norm_adaln_backward";
    check_dtype(ctx, dtype, op)?;
    if d == 0 {
        return Err(GpuError::Shape(format!("{op}: d must be > 0")));
    }
    let outer = prod(&[batch, s_len])?;
    let total = prod(&[outer, d])?;
    let bd = prod(&[batch, d])?;
    let stats_len = prod(&[outer, 2])?;
    for buf in [x, grad] {
        check_storage_buf(buf, total, dtype, op)?;
    }
    if let Some(dx_buf) = dx {
        check_storage_buf(dx_buf, total, dtype, op)?;
    }
    check_storage_buf(stats, stats_len, DType::F32, op)?;
    check_param_buf(ctx, weight, d, dtype, op)?;
    check_param_buf(ctx, bias, d, dtype, op)?;
    let vec4 = d.is_multiple_of(4);
    check_adaln_buf(ctx, scale, batch, d, dtype, vec4, op)?;
    for opt in [dweight, dbias].into_iter().flatten() {
        check_storage_buf(opt, d, DType::F32, op)?;
    }
    for opt in [dscale, dshift].into_iter().flatten() {
        check_storage_buf(opt, bd, DType::F32, op)?;
    }
    if ctx.caps().max_storage_buffers < 6 {
        return Err(GpuError::Limit(format!(
            "{op}: requires 6 storage buffers, adapter supports {}",
            ctx.caps().max_storage_buffers
        )));
    }
    if total == 0 {
        for opt in [dweight, dbias].into_iter().flatten() {
            strided::fill_words(ctx, opt, d, 0, 0)?;
        }
        if bd > 0 {
            for opt in [dscale, dshift].into_iter().flatten() {
                strided::fill_words(ctx, opt, bd, 0, 0)?;
            }
        }
        return Ok(());
    }
    if dx.is_none() && dweight.is_none() && dbias.is_none() && dscale.is_none() && dshift.is_none() {
        return Ok(());
    }
    let units = if vec4 { d / 4 } else { d };
    let div = if vec4 { 4 } else { 1 };
    check_u32_span(prod(&[outer, units])?, op)?;
    check_u32_span(stats_len, op)?;
    let half = dtype == DType::F16;
    let sc_off_u = scale.map_or(0, |s| s.offset / div);
    let sc_stride_u = scale.map_or(0, |s| s.row_stride / div);

    if let Some(dx_buf) = dx {
        let mut dx_spec = Spec::new()
            .bool("HAS_W", weight.is_some())
            .bool("HAS_SC", scale.is_some())
            .bool("VEC4", vec4)
            .bool("CACHE", units <= NORM_ROW_CACHE_MAX)
            .f16(half)
            .subgroups(use_subgroups(ctx));
        if weight.is_some_and(|(_, dt)| dt == DType::F16) {
            dx_spec = dx_spec.bool("W_F16", true);
        }
        if scale.is_some_and(|s| s.dtype == DType::F16) {
            dx_spec = dx_spec.bool("SC_F16", true);
        }
        let k_dx = ctx.kernel(&NORM_ADALN_BWD_DX, dx_spec)?;
        let p_dx = Params::new()
            .uz(outer)?
            .uz(units)?
            .f((1.0 / d as f64) as f32)
            .uz(s_len)?
            .uz(sc_off_u)?
            .uz(sc_stride_u)?;
        ctx.dispatch(
            &k_dx,
            &[
                x,
                grad,
                weight.map_or(ctx.dummy(), |(b, _)| b),
                scale.map_or(ctx.dummy(), |s| s.buf),
                stats,
                dx_buf,
            ],
            &p_dx,
            ctx.grid_1d(outer as u64 * 256, 256)?,
        )?;
    }

    if dweight.is_none() && dbias.is_none() && dscale.is_none() && dshift.is_none() {
        return Ok(());
    }

    let need_a = dscale.is_some() || dweight.is_some();
    let need_c = dshift.is_some() || dbias.is_some() || (dscale.is_some() && bias.is_some());
    let (splits, chunk) = adaln_split_plan(batch, s_len, units);
    let col_groups = units.div_ceil(32);
    let groups = prod(&[splits, batch, col_groups])?;
    let part_elems = prod(&[splits, bd])?;
    check_u32_span(groups, op)?;
    check_u32_span(prod(&[splits, batch, units])?, op)?;
    check_u32_span(prod(&[splits, chunk])?, op)?;

    // Fast path: when splits == 1 and neither affine W/B nor dw/db needs intermediate buffers,
    // `norm_adaln_bwd_ac` writes `dscale` and/or `dshift` directly in a single dispatch.
    let direct_a = splits == 1 && dscale.is_some() && weight.is_none() && bias.is_none();
    let direct_c = splits == 1 && dshift.is_some();
    let part_a_own = (need_a && !direct_a).then(|| ctx.alloc(DType::F32.bytes(part_elems))).transpose()?;
    let part_c_own = (need_c && !direct_c).then(|| ctx.alloc(DType::F32.bytes(part_elems))).transpose()?;
    let a_buf: Option<&wgpu::Buffer> = if direct_a { dscale } else { part_a_own.as_ref().map(|b| b.raw()) };
    let c_buf: Option<&wgpu::Buffer> = if direct_c { dshift } else { part_c_own.as_ref().map(|b| b.raw()) };

    let p_ac = Params::new().uz(batch)?.uz(s_len)?.uz(units)?.uz(col_groups)?.uz(splits)?.uz(chunk)?;
    let grid_ac = ctx.grid_1d(groups as u64 * 256, 256)?;
    let ac_spec = Spec::new().bool("VEC4", vec4).f16(half);
    match (a_buf, c_buf) {
        (Some(ab), Some(cb)) => {
            let k = ctx.kernel(&NORM_ADALN_BWD_AC, ac_spec)?;
            ctx.dispatch(&k, &[x, grad, stats, ab, cb], &p_ac, grid_ac)?;
        }
        (Some(out), None) => {
            let k = ctx.kernel(&NORM_ADALN_BWD_AC1, ac_spec.u32("MODE", 0))?;
            ctx.dispatch(&k, &[x, grad, stats, out], &p_ac, grid_ac)?;
        }
        (None, Some(out)) => {
            let k = ctx.kernel(&NORM_ADALN_BWD_AC1, ac_spec.u32("MODE", 1))?;
            ctx.dispatch(&k, &[x, grad, stats, out], &p_ac, grid_ac)?;
        }
        (None, None) => unreachable!(),
    }

    let need_mod_finish_sc = dscale.is_some() && !direct_a;
    let need_mod_finish_sh = dshift.is_some() && !direct_c;
    if need_mod_finish_sc || need_mod_finish_sh {
        let mode = u32::from(need_mod_finish_sc) | (u32::from(need_mod_finish_sh) << 1);
        let w_f16 = weight.is_some_and(|(_, dt)| dt == DType::F16);
        let b_f16 = bias.is_some_and(|(_, dt)| dt == DType::F16);
        let mut ms = Spec::new()
            .u32("MODE", mode)
            .bool("HAS_W", weight.is_some())
            .bool("HAS_B", bias.is_some())
            .bool("VEC4", vec4)
            .f16(w_f16 || b_f16);
        if w_f16 {
            ms = ms.bool("W_F16", true);
        }
        if b_f16 {
            ms = ms.bool("B_F16", true);
        }
        let k_mod = ctx.kernel(&NORM_ADALN_BWD_MOD, ms)?;
        let p_mod = Params::new().uz(batch)?.uz(units)?.uz(splits)?;
        // Dedicated 16-byte scratch avoids aliasing any RW binding with `ctx.dummy()` used in R bindings.
        let rw_scratch = (!need_mod_finish_sc || !need_mod_finish_sh).then(|| ctx.alloc(16)).transpose()?;
        let dsc_out = if need_mod_finish_sc { dscale.unwrap() } else { rw_scratch.as_ref().unwrap().raw() };
        let dsh_out = if need_mod_finish_sh { dshift.unwrap() } else { rw_scratch.as_ref().unwrap().raw() };
        ctx.dispatch(
            &k_mod,
            &[
                a_buf.unwrap_or(ctx.dummy()),
                c_buf.unwrap_or(ctx.dummy()),
                weight.map_or(ctx.dummy(), |(b, _)| b),
                bias.map_or(ctx.dummy(), |(b, _)| b),
                dsc_out,
                dsh_out,
            ],
            &p_mod,
            ctx.grid_1d(prod(&[batch, units])? as u64, 256)?,
        )?;
    }

    if dweight.is_some() || dbias.is_some() {
        let mode = u32::from(dweight.is_some()) | (u32::from(dbias.is_some()) << 1);
        let sc_f16 = scale.is_some_and(|s| s.dtype == DType::F16);
        let mut ws =
            Spec::new().u32("MODE", mode).bool("HAS_SC", scale.is_some()).bool("VEC4", vec4).f16(sc_f16);
        if sc_f16 {
            ws = ws.bool("SC_F16", true);
        }
        let k_wb = ctx.kernel(&NORM_ADALN_BWD_WB, ws)?;
        let p_wb = Params::new().uz(batch)?.uz(units)?.uz(splits)?.uz(sc_off_u)?.uz(sc_stride_u)?;
        let rw_scratch = (dweight.is_none() || dbias.is_none()).then(|| ctx.alloc(16)).transpose()?;
        let dw_out = dweight.unwrap_or_else(|| rw_scratch.as_ref().unwrap().raw());
        let db_out = dbias.unwrap_or_else(|| rw_scratch.as_ref().unwrap().raw());
        ctx.dispatch(
            &k_wb,
            &[
                a_buf.unwrap_or(ctx.dummy()),
                c_buf.unwrap_or(ctx.dummy()),
                scale.map_or(ctx.dummy(), |s| s.buf),
                dw_out,
                db_out,
            ],
            &p_wb,
            ctx.grid_1d(col_groups as u64 * 256, 256)?,
        )?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaln_portable_emits_no_subgroup_tokens() {
        for (def, spec) in [
            (
                &NORM_ADALN_FWD,
                Spec::new()
                    .bool("HAS_W", true)
                    .bool("HAS_B", true)
                    .bool("HAS_SC", true)
                    .bool("HAS_SH", true)
                    .bool("VEC4", true)
                    .bool("CACHE", true)
                    .subgroups(false),
            ),
            (
                &NORM_ADALN_BWD_DX,
                Spec::new()
                    .bool("HAS_W", false)
                    .bool("HAS_SC", true)
                    .bool("VEC4", false)
                    .bool("CACHE", false)
                    .subgroups(false),
            ),
        ] {
            let wgsl = crate::pipeline::render(def, &spec);
            assert!(!wgsl.contains("subgroup"), "portable {} emitted subgroup token:\n{wgsl}", def.name);
            if def.name == "norm_adaln_fwd" {
                assert!(
                    wgsl.contains("workgroupUniformLoad"),
                    "norm_adaln_fwd portable must return uniform reduction via workgroupUniformLoad"
                );
            }
        }
    }
}
