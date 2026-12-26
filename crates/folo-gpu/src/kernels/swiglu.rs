//! Fused native `F32`/`F16` WGSL SwiGLU (`silu(gate) * up`) and packed split (`[..., 2*H] -> [..., H]`)
//! forward and backward kernels.
//!
//! All arithmetic runs in `F32` registers, rounding once to `F16` on output store via `vec_prelude_f16`.
//! Backward recomputes `sigmoid(gate)` in registers so no intermediate `silu(gate)` buffer is needed.
//! `swiglu_fwd`/`swiglu_bwd` also support zero-copy `(offset, row_stride)` views so strided `narrow` slices
//! execute without `copy_strided`, and `swiglu_split_fwd`/`swiglu_split_bwd` operate directly on packed
//! `[outer, 2*H]` gate-up projections in a single dispatch (2–3 storage bindings).

use super::{
    check_storage_buf, check_storage_slots, check_strided_view, check_u32_span, prod, vec_prelude_for,
    wgsl_1d,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Spec};

/// Row-strided operand view `[outer, h]` with element `offset` and per-row `row_stride` (`inner_stride == 1`).
#[derive(Clone, Copy)]
pub struct SwigluView<'a> {
    pub buf: &'a wgpu::Buffer,
    pub offset: usize,
    pub row_stride: usize,
}

const SILU_HELPER: &str = "fn swiglu_silu4(x: vec4<f32>) -> vec4<f32> { let e = exp(-abs(x)); let r = vec4<f32>(1.0) / (vec4<f32>(1.0) + e); return select(x * e, x, x >= vec4<f32>(0.0)) * r; }\n";
const SIGM_HELPER: &str = "fn swiglu_sigm4(x: vec4<f32>) -> vec4<f32> { let e = exp(-abs(x)); let r = vec4<f32>(1.0) / (vec4<f32>(1.0) + e); return select(e * r, r, x >= vec4<f32>(0.0)); }\n";

fn gen_swiglu(spec: &Spec, split: bool, bwd: bool) -> String {
    let load = if split {
        "  let units_h = pu(1u); let row = i / units_h; let col = i - row * units_h; let base = row * (2u * units_h) + col; let g = V4(X[base]); let u = V4(X[base + units_h]);\n"
    } else if spec.get_bool("STRIDED") {
        "  let units_h = pu(1u); let row = i / units_h; let col = i - row * units_h; let g = V4(GATE[pu(2u) + row * pu(3u) + col]); let u = V4(UP[pu(4u) + row * pu(5u) + col]);\n"
    } else {
        "  let g = V4(GATE[i]); let u = V4(UP[i]);\n"
    };
    let (helper, reads, rws, body) = match (split, bwd) {
        (false, false) => (
            SILU_HELPER,
            &[("GATE", "E"), ("UP", "E")][..],
            &[("Y", "E")][..],
            "  Y[i] = OUT(swiglu_silu4(g) * u);\n",
        ),
        (false, true) => (
            SIGM_HELPER,
            &[("GATE", "E"), ("UP", "E"), ("DY", "E")][..],
            &[("DGATE", "E"), ("DUP", "E")][..],
            "  let dy = V4(DY[i]); let s = swiglu_sigm4(g);\n  if ((MODE & 1u) != 0u) { DGATE[i] = OUT(dy * u * (s + g * s * (vec4<f32>(1.0) - s))); }\n  if ((MODE & 2u) != 0u) { DUP[i] = OUT(dy * (g * s)); }\n",
        ),
        (true, false) => {
            (SILU_HELPER, &[("X", "E")][..], &[("Y", "E")][..], "  Y[i] = OUT(swiglu_silu4(g) * u);\n")
        }
        (true, true) => (
            SIGM_HELPER,
            &[("X", "E"), ("DY", "E")][..],
            &[("DX", "E")][..],
            "  let dy = V4(DY[i]); let s = swiglu_sigm4(g);\n  DX[base] = OUT(dy * u * (s + g * s * (vec4<f32>(1.0) - s)));\n  DX[base + units_h] = OUT(dy * (g * s));\n",
        ),
    };
    wgsl_1d(reads, rws, &format!("{}{helper}", vec_prelude_for(spec)), "pu(0u)", &format!("{load}{body}"))
}

use Access::{Read as R, ReadWrite as RW};

static SWIGLU_FWD: KernelDef =
    KernelDef::generated("swiglu_fwd", &[R, R, RW], |s| gen_swiglu(s, false, false));
static SWIGLU_BWD: KernelDef =
    KernelDef::generated("swiglu_bwd", &[R, R, R, RW, RW], |s| gen_swiglu(s, false, true));
static SWIGLU_SPLIT_FWD: KernelDef =
    KernelDef::generated("swiglu_split_fwd", &[R, RW], |s| gen_swiglu(s, true, false));
static SWIGLU_SPLIT_BWD: KernelDef =
    KernelDef::generated("swiglu_split_bwd", &[R, R, RW], |s| gen_swiglu(s, true, true));

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[&SWIGLU_FWD, &SWIGLU_BWD, &SWIGLU_SPLIT_FWD, &SWIGLU_SPLIT_BWD];

fn check_views_common(
    ctx: &GpuContext,
    gate: SwigluView<'_>,
    up: SwigluView<'_>,
    outer: usize,
    h: usize,
    dtype: DType,
    op: &'static str,
) -> Result<usize> {
    check_dtype(ctx, dtype, op)?;
    let total = prod(&[outer, h])?;
    for v in [gate, up] {
        check_strided_view(v.buf, v.offset, v.row_stride, outer, h, dtype, op)?;
    }
    Ok(total)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_views(
    ctx: &GpuContext,
    def: &'static KernelDef,
    mode: Option<u32>,
    gate: SwigluView<'_>,
    up: SwigluView<'_>,
    bufs: &[&wgpu::Buffer],
    (outer, h, total): (usize, usize, usize),
    dtype: DType,
    op: &'static str,
) -> Result<()> {
    let flat =
        gate.offset == 0 && up.offset == 0 && (outer <= 1 || (gate.row_stride == h && up.row_stride == h));
    let (vec4, units, p) = if flat {
        let vec4 = total.is_multiple_of(4);
        let units = if vec4 { total / 4 } else { total };
        check_u32_span(units, op)?;
        (vec4, units, Params::new().uz(units)?)
    } else {
        let vec4 = [h, gate.offset, gate.row_stride, up.offset, up.row_stride]
            .into_iter()
            .all(|v| v.is_multiple_of(4));
        let div = if vec4 { 4 } else { 1 };
        let units_h = h / div;
        let units = prod(&[outer, units_h])?;
        check_u32_span(units, op)?;
        let p = super::push_uz(
            Params::new(),
            &[units, units_h, gate.offset / div, gate.row_stride / div, up.offset / div, up.row_stride / div],
        )?;
        (vec4, units, p)
    };
    let mut spec = Spec::new();
    if let Some(m) = mode {
        spec = spec.u32("MODE", m);
    }
    let k = ctx.kernel(def, spec.bool("STRIDED", !flat).bool("VEC4", vec4).f16(dtype == DType::F16))?;
    ctx.dispatch(&k, bufs, &p, ctx.grid_1d(units as u64, 256)?)
}

fn dispatch_split(
    ctx: &GpuContext,
    def: &'static KernelDef,
    (x, mid, dx): (&wgpu::Buffer, &wgpu::Buffer, Option<&wgpu::Buffer>),
    (outer, h): (usize, usize),
    dtype: DType,
    op: &'static str,
) -> Result<()> {
    check_dtype(ctx, dtype, op)?;
    let out_total = prod(&[outer, h])?;
    let in_total = prod(&[out_total, 2])?;
    check_storage_buf(x, in_total, dtype, op)?;
    check_storage_buf(mid, out_total, dtype, op)?;
    if let Some(dx) = dx {
        check_storage_buf(dx, in_total, dtype, op)?;
    }
    if out_total == 0 {
        return Ok(());
    }
    let vec4 = h.is_multiple_of(4);
    let units_h = if vec4 { h / 4 } else { h };
    let units = prod(&[outer, units_h])?;
    check_u32_span(prod(&[units, 2])?, op)?;
    let k = ctx.kernel(def, Spec::new().bool("VEC4", vec4).f16(dtype == DType::F16))?;
    let bufs: &[&wgpu::Buffer] = match dx {
        Some(dx) => &[x, mid, dx],
        None => &[x, mid],
    };
    ctx.dispatch(&k, bufs, &Params::new().uz(units)?.uz(units_h)?, ctx.grid_1d(units as u64, 256)?)
}

/// Fused SwiGLU `y = silu(gate) * up` forward over `[outer, h]` (`F32` or `F16`).
#[allow(clippy::too_many_arguments)]
pub fn swiglu_forward(
    ctx: &GpuContext,
    gate: SwigluView<'_>,
    up: SwigluView<'_>,
    y: &wgpu::Buffer,
    outer: usize,
    h: usize,
    dtype: DType,
) -> Result<()> {
    let op = "swiglu_forward";
    let total = check_views_common(ctx, gate, up, outer, h, dtype, op)?;
    check_storage_buf(y, total, dtype, op)?;
    if total == 0 {
        return Ok(());
    }
    dispatch_views(ctx, &SWIGLU_FWD, None, gate, up, &[gate.buf, up.buf, y], (outer, h, total), dtype, op)
}

/// Fused SwiGLU backward over `[outer, h]` (`F32` or `F16`), writing optional `dgate` and/or `dup`.
#[allow(clippy::too_many_arguments)]
pub fn swiglu_backward(
    ctx: &GpuContext,
    gate: SwigluView<'_>,
    up: SwigluView<'_>,
    dy: &wgpu::Buffer,
    dgate: Option<&wgpu::Buffer>,
    dup: Option<&wgpu::Buffer>,
    outer: usize,
    h: usize,
    dtype: DType,
) -> Result<()> {
    let op = "swiglu_backward";
    let total = check_views_common(ctx, gate, up, outer, h, dtype, op)?;
    check_storage_buf(dy, total, dtype, op)?;
    for opt in [dgate, dup].into_iter().flatten() {
        check_storage_buf(opt, total, dtype, op)?;
    }
    check_storage_slots(ctx, 5, op)?;
    if total == 0 || (dgate.is_none() && dup.is_none()) {
        return Ok(());
    }
    let mode = u32::from(dgate.is_some()) | (u32::from(dup.is_some()) << 1);
    let rw_scratch = (dgate.is_none() || dup.is_none()).then(|| ctx.alloc(16)).transpose()?;
    let dg_out = dgate.unwrap_or_else(|| rw_scratch.as_ref().unwrap().raw());
    let du_out = dup.unwrap_or_else(|| rw_scratch.as_ref().unwrap().raw());
    dispatch_views(
        ctx,
        &SWIGLU_BWD,
        Some(mode),
        gate,
        up,
        &[gate.buf, up.buf, dy, dg_out, du_out],
        (outer, h, total),
        dtype,
        op,
    )
}

/// Fused packed SwiGLU forward over dense `x [outer, 2*h] -> y [outer, h]` (`F32` or `F16`).
pub fn swiglu_split_forward(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    outer: usize,
    h: usize,
    dtype: DType,
) -> Result<()> {
    dispatch_split(ctx, &SWIGLU_SPLIT_FWD, (x, y, None), (outer, h), dtype, "swiglu_split_forward")
}

/// Fused packed SwiGLU backward over dense `x [outer, 2*h]`, `dy [outer, h]` -> `dx [outer, 2*h]` (`F32` or `F16`).
pub fn swiglu_split_backward(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    dy: &wgpu::Buffer,
    dx: &wgpu::Buffer,
    outer: usize,
    h: usize,
    dtype: DType,
) -> Result<()> {
    dispatch_split(ctx, &SWIGLU_SPLIT_BWD, (x, dy, Some(dx)), (outer, h), dtype, "swiglu_split_backward")
}
