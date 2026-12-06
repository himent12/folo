//! Fused native `F32`/`F16` WGSL SwiGLU (`silu(gate) * up`) and packed split (`[..., 2*H] -> [..., H]`)
//! forward and backward kernels.
//!
//! All arithmetic runs in `F32` registers, rounding once to `F16` on output store via `vec_prelude_f16`.
//! Backward recomputes `sigmoid(gate)` in registers so no intermediate `silu(gate)` buffer is needed.
//! `swiglu_fwd`/`swiglu_bwd` also support zero-copy `(offset, row_stride)` views so strided `narrow` slices
//! execute without `copy_strided`, and `swiglu_split_fwd`/`swiglu_split_bwd` operate directly on packed
//! `[outer, 2*H]` gate-up projections in a single dispatch (2–3 storage bindings).

use super::layer_norm::{check_storage_buf, check_u32_span};
use super::{WGSL_MAIN_1D, check_buf, prod, vec_prelude_for};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

/// Row-strided operand view `[outer, h]` with element `offset` and per-row `row_stride` (`inner_stride == 1`).
#[derive(Clone, Copy)]
pub struct SwigluView<'a> {
    pub buf: &'a wgpu::Buffer,
    pub offset: usize,
    pub row_stride: usize,
}

const SIGM_HELPER: &str = "
fn swiglu_sigm4(x: vec4<f32>) -> vec4<f32> {
    let e = exp(-abs(x));
    let r = vec4<f32>(1.0) / (vec4<f32>(1.0) + e);
    return select(e * r, r, x >= vec4<f32>(0.0));
}
";

fn gen_swiglu_fwd(spec: &Spec) -> String {
    let strided = spec.get_bool("STRIDED");
    let body = if strided {
        "let total = pu(0u); let units_h = pu(1u);\n\
         let g_off = pu(2u); let g_stride = pu(3u); let u_off = pu(4u); let u_stride = pu(5u);\n\
         let i = (wid.y * nwg.x + wid.x) * 256u + lid;\n\
         if (i >= total) { return; }\n\
         let row = i / units_h;\n\
         let col = i - row * units_h;\n\
         let g = V4(GATE[g_off + row * g_stride + col]);\n\
         let u = V4(UP[u_off + row * u_stride + col]);\n\
         Y[i] = OUT((g * swiglu_sigm4(g)) * u);\n"
    } else {
        "let total = pu(0u);\n\
         let i = (wid.y * nwg.x + wid.x) * 256u + lid;\n\
         if (i >= total) { return; }\n\
         let g = V4(GATE[i]);\n\
         let u = V4(UP[i]);\n\
         Y[i] = OUT((g * swiglu_sigm4(g)) * u);\n"
    };
    format!(
        "{}{SIGM_HELPER}\
         @group(0) @binding(1) var<storage, read> GATE: array<E>;\n\
         @group(0) @binding(2) var<storage, read> UP: array<E>;\n\
         @group(0) @binding(3) var<storage, read_write> Y: array<E>;\n\
         {WGSL_MAIN_1D}{body}}}\n",
        vec_prelude_for(spec),
    )
}

fn gen_swiglu_bwd(spec: &Spec) -> String {
    let strided = spec.get_bool("STRIDED");
    let load = if strided {
        "let total = pu(0u); let units_h = pu(1u);\n\
         let g_off = pu(2u); let g_stride = pu(3u); let u_off = pu(4u); let u_stride = pu(5u);\n\
         let i = (wid.y * nwg.x + wid.x) * 256u + lid;\n\
         if (i >= total) { return; }\n\
         let row = i / units_h;\n\
         let col = i - row * units_h;\n\
         let g = V4(GATE[g_off + row * g_stride + col]);\n\
         let u = V4(UP[u_off + row * u_stride + col]);\n"
    } else {
        "let total = pu(0u);\n\
         let i = (wid.y * nwg.x + wid.x) * 256u + lid;\n\
         if (i >= total) { return; }\n\
         let g = V4(GATE[i]);\n\
         let u = V4(UP[i]);\n"
    };
    format!(
        "{}{SIGM_HELPER}\
         @group(0) @binding(1) var<storage, read> GATE: array<E>;\n\
         @group(0) @binding(2) var<storage, read> UP: array<E>;\n\
         @group(0) @binding(3) var<storage, read> DY: array<E>;\n\
         @group(0) @binding(4) var<storage, read_write> DGATE: array<E>;\n\
         @group(0) @binding(5) var<storage, read_write> DUP: array<E>;\n\
         {WGSL_MAIN_1D}{load}\
         let dy = V4(DY[i]);\n\
         let s = swiglu_sigm4(g);\n\
         if ((MODE & 1u) != 0u) {{\n\
             DGATE[i] = OUT(dy * u * (s + g * s * (vec4<f32>(1.0) - s)));\n\
         }}\n\
         if ((MODE & 2u) != 0u) {{\n\
             DUP[i] = OUT(dy * (g * s));\n\
         }}\n}}\n",
        vec_prelude_for(spec),
    )
}

fn gen_swiglu_split_fwd(spec: &Spec) -> String {
    format!(
        "{}{SIGM_HELPER}\
         @group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read_write> Y: array<E>;\n\
         {WGSL_MAIN_1D}\
         let total = pu(0u); let units_h = pu(1u);\n\
         let i = (wid.y * nwg.x + wid.x) * 256u + lid;\n\
         if (i >= total) {{ return; }}\n\
         let row = i / units_h;\n\
         let col = i - row * units_h;\n\
         let base = row * (2u * units_h) + col;\n\
         let g = V4(X[base]);\n\
         let u = V4(X[base + units_h]);\n\
         Y[i] = OUT((g * swiglu_sigm4(g)) * u);\n}}\n",
        vec_prelude_for(spec),
    )
}

fn gen_swiglu_split_bwd(spec: &Spec) -> String {
    format!(
        "{}{SIGM_HELPER}\
         @group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> DY: array<E>;\n\
         @group(0) @binding(3) var<storage, read_write> DX: array<E>;\n\
         {WGSL_MAIN_1D}\
         let total = pu(0u); let units_h = pu(1u);\n\
         let i = (wid.y * nwg.x + wid.x) * 256u + lid;\n\
         if (i >= total) {{ return; }}\n\
         let row = i / units_h;\n\
         let col = i - row * units_h;\n\
         let base = row * (2u * units_h) + col;\n\
         let g = V4(X[base]);\n\
         let u = V4(X[base + units_h]);\n\
         let dy = V4(DY[i]);\n\
         let s = swiglu_sigm4(g);\n\
         DX[base] = OUT(dy * u * (s + g * s * (vec4<f32>(1.0) - s)));\n\
         DX[base + units_h] = OUT(dy * (g * s));\n}}\n",
        vec_prelude_for(spec),
    )
}

use Access::{Read as R, ReadWrite as RW};

static SWIGLU_FWD: KernelDef =
    KernelDef { name: "swiglu_fwd", storage: &[R, R, RW], source: Source::Generated(gen_swiglu_fwd) };
static SWIGLU_BWD: KernelDef =
    KernelDef { name: "swiglu_bwd", storage: &[R, R, R, RW, RW], source: Source::Generated(gen_swiglu_bwd) };
static SWIGLU_SPLIT_FWD: KernelDef = KernelDef {
    name: "swiglu_split_fwd",
    storage: &[R, RW],
    source: Source::Generated(gen_swiglu_split_fwd),
};
static SWIGLU_SPLIT_BWD: KernelDef = KernelDef {
    name: "swiglu_split_bwd",
    storage: &[R, R, RW],
    source: Source::Generated(gen_swiglu_split_bwd),
};

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[&SWIGLU_FWD, &SWIGLU_BWD, &SWIGLU_SPLIT_FWD, &SWIGLU_SPLIT_BWD];

fn check_view(view: SwigluView<'_>, outer: usize, h: usize, dtype: DType, op: &'static str) -> Result<()> {
    if !view.buf.size().is_multiple_of(4) {
        return Err(GpuError::Shape(format!(
            "{op}: storage buffer size {} must be a multiple of 4 bytes",
            view.buf.size()
        )));
    }
    if outer > 0 && h > 0 {
        let span = (outer - 1)
            .checked_mul(view.row_stride)
            .and_then(|s| s.checked_add(h))
            .and_then(|s| s.checked_add(view.offset))
            .ok_or_else(|| GpuError::Limit(format!("{op}: strided view span overflows")))?;
        check_u32_span(span, op)?;
        check_buf(view.buf, span, dtype, op)?;
    }
    Ok(())
}

/// Fused SwiGLU `y = silu(gate) * up` forward over `[outer, h]` (`F32` or `F16`).
///
/// When both `gate` and `up` are dense (`offset == 0 && (outer <= 1 || row_stride == h)`), dispatches the
/// flat path (`VEC4` whenever `(outer * h) % 4 == 0`); otherwise dispatches the zero-copy strided path
/// (`VEC4` when `h`, offsets, and row strides are all multiples of 4).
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
    check_dtype(ctx, dtype, op)?;
    let total = prod(&[outer, h])?;
    check_view(gate, outer, h, dtype, op)?;
    check_view(up, outer, h, dtype, op)?;
    check_storage_buf(y, total, dtype, op)?;
    if total == 0 {
        return Ok(());
    }
    let flat =
        gate.offset == 0 && up.offset == 0 && (outer <= 1 || (gate.row_stride == h && up.row_stride == h));
    if flat {
        let vec4 = total.is_multiple_of(4);
        let units = if vec4 { total / 4 } else { total };
        check_u32_span(units, op)?;
        let spec = Spec::new().bool("STRIDED", false).bool("VEC4", vec4).f16(dtype == DType::F16);
        let k = ctx.kernel(&SWIGLU_FWD, spec)?;
        let p = Params::new().uz(units)?;
        ctx.dispatch(&k, &[gate.buf, up.buf, y], &p, ctx.grid_1d(units as u64, 256)?)
    } else {
        let vec4 = h.is_multiple_of(4)
            && gate.offset.is_multiple_of(4)
            && gate.row_stride.is_multiple_of(4)
            && up.offset.is_multiple_of(4)
            && up.row_stride.is_multiple_of(4);
        let div = if vec4 { 4 } else { 1 };
        let units_h = h / div;
        let units = prod(&[outer, units_h])?;
        check_u32_span(units, op)?;
        let spec = Spec::new().bool("STRIDED", true).bool("VEC4", vec4).f16(dtype == DType::F16);
        let k = ctx.kernel(&SWIGLU_FWD, spec)?;
        let p = Params::new()
            .uz(units)?
            .uz(units_h)?
            .uz(gate.offset / div)?
            .uz(gate.row_stride / div)?
            .uz(up.offset / div)?
            .uz(up.row_stride / div)?;
        ctx.dispatch(&k, &[gate.buf, up.buf, y], &p, ctx.grid_1d(units as u64, 256)?)
    }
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
    check_dtype(ctx, dtype, op)?;
    let total = prod(&[outer, h])?;
    check_view(gate, outer, h, dtype, op)?;
    check_view(up, outer, h, dtype, op)?;
    check_storage_buf(dy, total, dtype, op)?;
    for opt in [dgate, dup].into_iter().flatten() {
        check_storage_buf(opt, total, dtype, op)?;
    }
    if ctx.caps().max_storage_buffers < 5 {
        return Err(GpuError::Limit(format!(
            "{op}: requires 5 storage buffers, adapter supports {}",
            ctx.caps().max_storage_buffers
        )));
    }
    if total == 0 || (dgate.is_none() && dup.is_none()) {
        return Ok(());
    }
    let mode = u32::from(dgate.is_some()) | (u32::from(dup.is_some()) << 1);
    let rw_scratch = (dgate.is_none() || dup.is_none()).then(|| ctx.alloc(16)).transpose()?;
    let dg_out = dgate.unwrap_or_else(|| rw_scratch.as_ref().unwrap().raw());
    let du_out = dup.unwrap_or_else(|| rw_scratch.as_ref().unwrap().raw());

    let flat =
        gate.offset == 0 && up.offset == 0 && (outer <= 1 || (gate.row_stride == h && up.row_stride == h));
    if flat {
        let vec4 = total.is_multiple_of(4);
        let units = if vec4 { total / 4 } else { total };
        check_u32_span(units, op)?;
        let spec =
            Spec::new().u32("MODE", mode).bool("STRIDED", false).bool("VEC4", vec4).f16(dtype == DType::F16);
        let k = ctx.kernel(&SWIGLU_BWD, spec)?;
        let p = Params::new().uz(units)?;
        ctx.dispatch(&k, &[gate.buf, up.buf, dy, dg_out, du_out], &p, ctx.grid_1d(units as u64, 256)?)
    } else {
        let vec4 = h.is_multiple_of(4)
            && gate.offset.is_multiple_of(4)
            && gate.row_stride.is_multiple_of(4)
            && up.offset.is_multiple_of(4)
            && up.row_stride.is_multiple_of(4);
        let div = if vec4 { 4 } else { 1 };
        let units_h = h / div;
        let units = prod(&[outer, units_h])?;
        check_u32_span(units, op)?;
        let spec =
            Spec::new().u32("MODE", mode).bool("STRIDED", true).bool("VEC4", vec4).f16(dtype == DType::F16);
        let k = ctx.kernel(&SWIGLU_BWD, spec)?;
        let p = Params::new()
            .uz(units)?
            .uz(units_h)?
            .uz(gate.offset / div)?
            .uz(gate.row_stride / div)?
            .uz(up.offset / div)?
            .uz(up.row_stride / div)?;
        ctx.dispatch(&k, &[gate.buf, up.buf, dy, dg_out, du_out], &p, ctx.grid_1d(units as u64, 256)?)
    }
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
    let op = "swiglu_split_forward";
    check_dtype(ctx, dtype, op)?;
    let out_total = prod(&[outer, h])?;
    let in_total = prod(&[out_total, 2])?;
    check_storage_buf(x, in_total, dtype, op)?;
    check_storage_buf(y, out_total, dtype, op)?;
    if out_total == 0 {
        return Ok(());
    }
    let vec4 = h.is_multiple_of(4);
    let units_h = if vec4 { h / 4 } else { h };
    let units = prod(&[outer, units_h])?;
    check_u32_span(prod(&[units, 2])?, op)?;
    let spec = Spec::new().bool("VEC4", vec4).f16(dtype == DType::F16);
    let k = ctx.kernel(&SWIGLU_SPLIT_FWD, spec)?;
    let p = Params::new().uz(units)?.uz(units_h)?;
    ctx.dispatch(&k, &[x, y], &p, ctx.grid_1d(units as u64, 256)?)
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
    let op = "swiglu_split_backward";
    check_dtype(ctx, dtype, op)?;
    let out_total = prod(&[outer, h])?;
    let in_total = prod(&[out_total, 2])?;
    check_storage_buf(x, in_total, dtype, op)?;
    check_storage_buf(dy, out_total, dtype, op)?;
    check_storage_buf(dx, in_total, dtype, op)?;
    if out_total == 0 {
        return Ok(());
    }
    let vec4 = h.is_multiple_of(4);
    let units_h = if vec4 { h / 4 } else { h };
    let units = prod(&[outer, units_h])?;
    check_u32_span(prod(&[units, 2])?, op)?;
    let spec = Spec::new().bool("VEC4", vec4).f16(dtype == DType::F16);
    let k = ctx.kernel(&SWIGLU_SPLIT_BWD, spec)?;
    let p = Params::new().uz(units)?.uz(units_h)?;
    ctx.dispatch(&k, &[x, dy, dx], &p, ctx.grid_1d(units as u64, 256)?)
}
