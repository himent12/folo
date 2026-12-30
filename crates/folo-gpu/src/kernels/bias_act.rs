//! Differentiable WebGPU-portable fused `bias + GELU/SiLU + cast` kernels (`bias_act_fwd`,
//! `bias_act_bwd_dx`, `bias_act_bwd`, `bias_act_bwd_db_finish`).
//!
//! Designed for Transformer MLP expansion layers (`VitBlock::fc1` with GELU, `SparseRefineLayer::ffn1`
//! with SiLU):
//! - `bias_act_fwd` (3 storage buffers): reads dense `[outer, d]` `X` (`F32` or `F16`) and optional
//!   1-D `[d]` `BIAS` (`F32` or `F16`), computes `act(f32(x) + f32(bias))` in `F32`, and stores `Y`
//!   directly in `y_dtype` (`F32` or `F16` with IEEE-754-safe clamping).
//! - `bias_act_bwd_dx` (4 storage buffers): lightweight 1-D `vec4`/scalar backward when only `d_x` is
//!   needed (no `bias` or frozen `bias`).
//! - `bias_act_bwd` (5 storage buffers): single-read coalesced `(32, 8)` split-K backward recomputing
//!   `z = f32(x) + f32(bias)` in registers (bias loaded once per column before the row loop), writing
//!   optional `d_x` in `x_dtype` and deterministic `F32` `d_bias` partials with zero floating-point
//!   atomics and zero subgroups required.
//! - `bias_act_bwd_db_finish` (2 storage buffers): deterministic ascending-split reduction when
//!   `splits > 1`.

use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::kernels::layer_norm::{DWB_MIN_CHUNK, DWB_SPLIT_MIN_OUTER};
use crate::kernels::{
    WGSL_MAIN_1D, check_storage_buf, check_storage_slots, check_u32_span, emit_binds, prod, push_uz,
    spec_opt_flags, split_k_plan, strided, typed_io, wgsl_sum8_col,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

/// Fused activation supported by [`bias_act_forward`], [`bias_act_backward`], and
/// [`crate::try_bias_act`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum BiasAct {
    /// Tanh-approximated GELU (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`),
    /// matching `folo_core::Tensor::gelu` within `F32`/`F16` tolerance (and using the same WGSL
    /// formula as `kernels::ew`, bitwise deterministic across repeated runs on the same adapter).
    Gelu = 0,
    /// SiLU / Swish (`x * sigmoid(x)`), matching `folo_core::Tensor::silu` within `F32`/`F16`
    /// tolerance (CPU SiLU uses polynomial exp/rcp approximations while WGSL uses native `exp`/div;
    /// bitwise deterministic across repeated runs on the same adapter).
    Silu = 1,
}

impl BiasAct {
    /// WGSL specialisation code (`0 = Gelu`, `1 = Silu`).
    pub const fn code(self) -> u32 {
        self as u32
    }
}

/// Configuration for [`bias_act_forward`].
#[derive(Clone, Copy, Debug)]
pub struct BiasActFwdConfig {
    /// Outer row count (`B * S`, or `1` for 1-D `[D]`).
    pub outer: usize,
    /// Trailing feature dimension `D`.
    pub d: usize,
    /// Activation (`GELU` or `SiLU`).
    pub act: BiasAct,
    /// Storage dtype of `x` (`F32` or `F16`).
    pub x_dtype: DType,
    /// Storage dtype of output `y` (`F32` or `F16`).
    pub y_dtype: DType,
}

/// Configuration for [`bias_act_backward`].
#[derive(Clone, Copy, Debug)]
pub struct BiasActBwdConfig {
    /// Outer row count (`B * S`, or `1` for 1-D `[D]`).
    pub outer: usize,
    /// Trailing feature dimension `D`.
    pub d: usize,
    /// Activation (`GELU` or `SiLU`).
    pub act: BiasAct,
    /// Storage dtype of upstream gradient `g` (`F32` or `F16`).
    pub g_dtype: DType,
    /// Storage dtype of saved `x` and output `d_x` (`F32` or `F16`).
    pub x_dtype: DType,
}

use Access::{Read as R, ReadWrite as RW};

static BIAS_ACT_FWD: KernelDef = KernelDef::generated("bias_act_fwd", &[R, R, RW], gen_bias_act_fwd);
static BIAS_ACT_BWD_DX: KernelDef =
    KernelDef::generated("bias_act_bwd_dx", &[R, R, R, RW], gen_bias_act_bwd_dx);
static BIAS_ACT_BWD: KernelDef = KernelDef::generated("bias_act_bwd", &[R, R, R, RW, RW], gen_bias_act_bwd);
static BIAS_ACT_BWD_DB_FINISH: KernelDef =
    KernelDef::generated("bias_act_bwd_db_finish", &[R, RW], gen_bias_act_bwd_db_finish);

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] =
    &[&BIAS_ACT_FWD, &BIAS_ACT_BWD_DX, &BIAS_ACT_BWD, &BIAS_ACT_BWD_DB_FINISH];

fn check_no_rw_alias(reads: &[&wgpu::Buffer], writes: &[&wgpu::Buffer], op: &'static str) -> Result<()> {
    for (i, w) in writes.iter().enumerate() {
        if writes[i + 1..].contains(w) {
            return Err(GpuError::Shape(format!("{op}: writable output buffers must not alias each other")));
        }
        if reads.contains(w) {
            return Err(GpuError::Shape(format!("{op}: output buffer must not alias an input buffer")));
        }
    }
    Ok(())
}

fn vec_types_prelude(vec: bool) -> &'static str {
    if vec {
        "alias V = vec4<f32>;\nalias UV = vec4<u32>;\nalias BV = vec4<bool>;\n"
    } else {
        "alias V = f32;\nalias UV = u32;\nalias BV = bool;\n"
    }
}

/// WGSL activation forward (`ba_fwd`) and backward (`ba_bwd`) matching `kernels::ew` and `group_norm`
/// bit-for-bit over `V` (`vec4<f32>` or scalar `f32`).
fn act_prelude(act: u32, bwd: bool) -> &'static str {
    macro_rules! tanh_pre {
        () => {
            "fn ba_isnan(x: V) -> BV { return (bitcast<UV>(x) & UV(0x7fffffffu)) > UV(0x7f800000u); }\n\
             fn ba_tanh(x: V) -> V {\n\
               return select(select(tanh(clamp(x, V(-9.0), V(9.0))), sign(x), abs(x) >= V(9.0)), x, ba_isnan(x));\n\
             }\n"
        };
    }
    match (act, bwd) {
        (0, false) => concat!(
            tanh_pre!(),
            "fn ba_fwd(x: V) -> V {\n\
               let xc = clamp(x, V(-10.0), V(10.0));\n\
               let u = V(0.7978845608028654) * (xc + V(0.044715) * xc * xc * xc);\n\
               let raw = V(0.5) * xc * (V(1.0) + ba_tanh(u));\n\
               let sat = select(V(0.0), x, x >= V(0.0));\n\
               return select(select(raw, sat, abs(x) >= V(10.0)), x, ba_isnan(x));\n\
             }\n"
        ),
        (0, true) => concat!(
            tanh_pre!(),
            "fn ba_bwd(g: V, x: V) -> V {\n\
               let xc = clamp(x, V(-10.0), V(10.0)); let x2 = xc * xc;\n\
               let u = V(0.7978845608028654) * (xc + V(0.044715) * x2 * xc);\n\
               let t = ba_tanh(u); let e = exp(max(V(-2.0) * abs(u), V(-104.0)));\n\
               let r = V(1.0) / (V(1.0) + e); let sech2 = min(V(4.0) * e * r * r, V(1.0));\n\
               let du = V(0.7978845608028654) * (V(1.0) + V(0.134145) * x2);\n\
               let raw = V(0.5) * (V(1.0) + t + xc * sech2 * du);\n\
               let sat = select(V(0.0), V(1.0), x >= V(0.0));\n\
               return g * select(select(raw, sat, abs(x) >= V(10.0)), x, ba_isnan(x));\n\
             }\n"
        ),
        (_, false) => {
            "fn ba_fwd(x: V) -> V {\n\
               let e = exp(-abs(x)); let r = V(1.0) / (V(1.0) + e);\n\
               return select(x * e, x, x >= V(0.0)) * r;\n\
             }\n"
        }
        (_, true) => {
            "fn ba_sigm(x: V) -> V {\n\
               let e = exp(-abs(x)); let r = V(1.0) / (V(1.0) + e);\n\
               return select(e * r, r, x >= V(0.0));\n\
             }\n\
             fn ba_bwd(g: V, x: V) -> V {\n\
               let s = ba_sigm(x); return g * (s + x * s * (V(1.0) - s));\n\
             }\n"
        }
    }
}

fn gen_bias_act_fwd(s: &Spec) -> String {
    let vec = s.get_bool("VEC4");
    let f16 = s.is_f16();
    let act = s.get_u32("ACT", 0);
    let io_pre = [
        vec_types_prelude(vec).to_string(),
        typed_io("EX", "VX", None, f16 && s.get_bool("X_F16"), vec),
        typed_io("EB", "VB", None, f16 && s.get_bool("B_F16"), vec),
        typed_io("EY", "VY", Some("YOUT"), f16 && s.get_bool("Y_F16"), vec),
        act_prelude(act, false).to_string(),
    ]
    .concat();
    let binds = emit_binds(&[("X", "EX"), ("BIAS", "EB")], &[("Y", "EY")]);
    format!(
        "{io_pre}{binds}{WGSL_MAIN_1D}\
         \x20 let gid = linear_id(wid, nwg, lid, 256u);\n\
         \x20 if (gid >= pu(0u)) {{ return; }}\n\
         \x20 let units = pu(1u);\n\
         \x20 var z = VX(X[gid]);\n\
         \x20 if (HAS_BIAS) {{ z += VB(BIAS[gid % units]); }}\n\
         \x20 Y[gid] = YOUT(ba_fwd(z));\n\
         }}\n"
    )
}

fn gen_bias_act_bwd_dx(s: &Spec) -> String {
    let vec = s.get_bool("VEC4");
    let f16 = s.is_f16();
    let act = s.get_u32("ACT", 0);
    let x_f16 = f16 && s.get_bool("X_F16");
    let io_pre = [
        vec_types_prelude(vec).to_string(),
        typed_io("EG", "VG", None, f16 && s.get_bool("G_F16"), vec),
        typed_io("EX", "VX", Some("DXOUT"), x_f16, vec),
        typed_io("EB", "VB", None, f16 && s.get_bool("B_F16"), vec),
        act_prelude(act, true).to_string(),
    ]
    .concat();
    let binds = emit_binds(&[("G", "EG"), ("X", "EX"), ("BIAS", "EB")], &[("D_X", "EX")]);
    format!(
        "{io_pre}{binds}{WGSL_MAIN_1D}\
         \x20 let gid = linear_id(wid, nwg, lid, 256u);\n\
         \x20 if (gid >= pu(0u)) {{ return; }}\n\
         \x20 let units = pu(1u);\n\
         \x20 var z = VX(X[gid]);\n\
         \x20 if (HAS_BIAS) {{ z += VB(BIAS[gid % units]); }}\n\
         \x20 D_X[gid] = DXOUT(ba_bwd(VG(G[gid]), z));\n\
         }}\n"
    )
}

fn gen_bias_act_bwd(s: &Spec) -> String {
    let vec = s.get_bool("VEC4");
    let f16 = s.is_f16();
    let act = s.get_u32("ACT", 0);
    let need_dx = s.get_bool("NEED_DX");
    let x_f16 = f16 && s.get_bool("X_F16");
    let io_pre = [
        vec_types_prelude(vec).to_string(),
        typed_io("EG", "VG", None, f16 && s.get_bool("G_F16"), vec),
        typed_io("EX", "VX", Some("DXOUT"), x_f16, vec),
        typed_io("EB", "VB", None, f16 && s.get_bool("B_F16"), vec),
        act_prelude(act, true).to_string(),
    ]
    .concat();
    let binds = emit_binds(&[("G", "EG"), ("X", "EX"), ("BIAS", "EB")], &[("D_X", "EX"), ("OUT_DB", "V")]);
    let dx_stmt = if need_dx { "      D_X[idx] = DXOUT(dz);\n" } else { "" };
    let col_sum = wgsl_sum8_col("sh_db");
    format!(
        "{io_pre}{binds}var<workgroup> sh_db: array<V, 256>;\n\
         @compute @workgroup_size(32, 8)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
         \x20 let g = wid.y * nwg.x + wid.x;\n\
         \x20 let outer = pu(0u); let units = pu(1u); let col_groups = pu(2u);\n\
         \x20 let splits = pu(3u); let chunk = pu(4u);\n\
         \x20 let sidx = g / col_groups; let col = (g % col_groups) * 32u + lid.x;\n\
         \x20 let valid = sidx < splits && col < units;\n\
         \x20 var a_db = V(0.0);\n\
         \x20 if (valid) {{\n\
         \x20   let b_v = VB(BIAS[col]);\n\
         \x20   let start = sidx * chunk; let end = min(start + chunk, outer);\n\
         \x20   for (var o = start + lid.y; o < end; o += 8u) {{\n\
         \x20     let idx = o * units + col;\n\
         \x20     let dz = ba_bwd(VG(G[idx]), VX(X[idx]) + b_v);\n\
         {dx_stmt}\
         \x20     a_db += dz;\n\
         \x20   }}\n\
         \x20 }}\n\
         \x20 sh_db[lid.y * 32u + lid.x] = a_db;\n\
         \x20 workgroupBarrier();\n\
         \x20 if (lid.y == 0u && valid) {{\n\
         \x20   OUT_DB[sidx * units + col] = {col_sum};\n\
         \x20 }}\n\
         }}\n"
    )
}

fn gen_bias_act_bwd_db_finish(s: &Spec) -> String {
    let vec = s.get_bool("VEC4");
    let pre = vec_types_prelude(vec);
    let binds = emit_binds(&[("PART", "V")], &[("OUT_DB", "V")]);
    format!(
        "{pre}{binds}{WGSL_MAIN_1D}\
         \x20 let col = linear_id(wid, nwg, lid, 256u);\n\
         \x20 let units = pu(0u); let splits = pu(1u);\n\
         \x20 if (col >= units) {{ return; }}\n\
         \x20 var acc = V(0.0);\n\
         \x20 for (var sp = 0u; sp < splits; sp += 1u) {{\n\
         \x20   acc += PART[sp * units + col];\n\
         \x20 }}\n\
         \x20 OUT_DB[col] = acc;\n\
         }}\n"
    )
}

/// Fused forward `y = cast(act(f32(x) + f32(bias)))` over dense `[outer, d]` (`F32` or `F16` per
/// operand independently; `F32` math and IEEE-754-safe `F16` stores; 3 storage buffers).
pub fn bias_act_forward(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    bias: Option<(&wgpu::Buffer, DType)>,
    y: &wgpu::Buffer,
    cfg: BiasActFwdConfig,
) -> Result<()> {
    const OP: &str = "bias_act_fwd";
    check_storage_slots(ctx, 3, OP)?;
    check_dtype(ctx, cfg.x_dtype, OP)?;
    check_dtype(ctx, cfg.y_dtype, OP)?;
    if let Some((_, dt)) = bias {
        check_dtype(ctx, dt, OP)?;
    }
    let total = prod(&[cfg.outer, cfg.d])?;
    check_storage_buf(x, total, cfg.x_dtype, OP)?;
    if let Some((b, dt)) = bias {
        check_storage_buf(b, cfg.d, dt, OP)?;
    }
    check_storage_buf(y, total, cfg.y_dtype, OP)?;
    let b_buf = bias.map_or(ctx.dummy(), |(b, _)| b);
    check_no_rw_alias(&[x, b_buf], &[y], OP)?;
    if total == 0 {
        return Ok(());
    }
    let vec4 = cfg.d.is_multiple_of(4);
    let div = if vec4 { 4 } else { 1 };
    let units = cfg.d / div;
    let total_units = prod(&[cfg.outer, units])?;
    check_u32_span(total_units, OP)?;
    let f16_flags = [
        ("X_F16", cfg.x_dtype == DType::F16),
        ("B_F16", bias.is_some_and(|(_, dt)| dt == DType::F16)),
        ("Y_F16", cfg.y_dtype == DType::F16),
    ];
    let any_f16 = f16_flags.iter().any(|&(_, on)| on);
    let spec = spec_opt_flags(
        Spec::new()
            .u32("ACT", cfg.act.code())
            .bool("HAS_BIAS", bias.is_some())
            .bool("VEC4", vec4)
            .f16(any_f16),
        &f16_flags,
    );
    let k = ctx.kernel(&BIAS_ACT_FWD, spec)?;
    let p = push_uz(Params::new(), &[total_units, units])?;
    ctx.dispatch(&k, &[x, b_buf, y], &p, ctx.grid_1d(total_units as u64, 256)?)
}

/// Fused backward for `y = act(f32(x) + f32(bias))` over dense `[outer, d]`, computing optional
/// `d_x` (in `cfg.x_dtype`) and deterministic `F32` `d_bias` in 1 single read of `g` and `x`
/// (5 storage buffers max, zero float atomics, zero subgroups).
#[allow(clippy::too_many_arguments)]
pub fn bias_act_backward(
    ctx: &GpuContext,
    g: &wgpu::Buffer,
    x: &wgpu::Buffer,
    bias: Option<(&wgpu::Buffer, DType)>,
    d_x: Option<&wgpu::Buffer>,
    d_bias: Option<&wgpu::Buffer>,
    cfg: BiasActBwdConfig,
) -> Result<()> {
    const OP: &str = "bias_act_bwd";
    let (need_dx, need_db) = (d_x.is_some(), d_bias.is_some());
    if !need_dx && !need_db {
        return Ok(());
    }
    check_dtype(ctx, cfg.g_dtype, OP)?;
    check_dtype(ctx, cfg.x_dtype, OP)?;
    if let Some((_, dt)) = bias {
        check_dtype(ctx, dt, OP)?;
    }
    if need_db && bias.is_none() {
        return Err(GpuError::Shape(format!("{OP}: d_bias requires saved bias")));
    }
    let total = prod(&[cfg.outer, cfg.d])?;
    check_storage_buf(g, total, cfg.g_dtype, OP)?;
    check_storage_buf(x, total, cfg.x_dtype, OP)?;
    if let Some((b, dt)) = bias {
        check_storage_buf(b, cfg.d, dt, OP)?;
    }
    if let Some(dx) = d_x {
        check_storage_buf(dx, total, cfg.x_dtype, OP)?;
    }
    if let Some(db) = d_bias {
        check_storage_buf(db, cfg.d, DType::F32, OP)?;
    }
    let dummy = ctx.dummy();
    let b_buf = bias.map_or(dummy, |(b, _)| b);
    let mut writes = Vec::with_capacity(2);
    for w in [d_x, d_bias].into_iter().flatten() {
        writes.push(w);
    }
    check_no_rw_alias(&[g, x, b_buf], &writes, OP)?;
    if total == 0 {
        if cfg.d > 0
            && let Some(db) = d_bias
        {
            strided::fill_words(ctx, db, cfg.d, 0, 0)?;
        }
        return Ok(());
    }
    let vec4 = cfg.d.is_multiple_of(4);
    let div = if vec4 { 4 } else { 1 };
    let units = cfg.d / div;
    let total_units = prod(&[cfg.outer, units])?;
    check_u32_span(total_units, OP)?;

    let f16_flags = [
        ("G_F16", cfg.g_dtype == DType::F16),
        ("X_F16", cfg.x_dtype == DType::F16),
        ("B_F16", bias.is_some_and(|(_, dt)| dt == DType::F16)),
    ];
    let any_f16 = f16_flags.iter().any(|&(_, on)| on);

    if !need_db {
        check_storage_slots(ctx, 4, OP)?;
        let spec = spec_opt_flags(
            Spec::new()
                .u32("ACT", cfg.act.code())
                .bool("HAS_BIAS", bias.is_some())
                .bool("VEC4", vec4)
                .f16(any_f16),
            &f16_flags,
        );
        let k = ctx.kernel(&BIAS_ACT_BWD_DX, spec)?;
        let p = push_uz(Params::new(), &[total_units, units])?;
        return ctx.dispatch(&k, &[g, x, b_buf, d_x.unwrap()], &p, ctx.grid_1d(total_units as u64, 256)?);
    }

    check_storage_slots(ctx, 5, OP)?;
    let col_groups = units.div_ceil(32);
    let (splits, chunk) = split_k_plan(col_groups, cfg.outer, DWB_SPLIT_MIN_OUTER, DWB_MIN_CHUNK, usize::MAX);
    let groups = prod(&[splits, col_groups])?;
    check_u32_span(groups, OP)?;
    check_u32_span(prod(&[splits, units])?, OP)?;
    check_u32_span(prod(&[splits, chunk])?, OP)?;

    let part_db = (splits > 1).then(|| ctx.alloc(DType::F32.bytes(prod(&[splits, cfg.d])?))).transpose()?;
    let sc_dx = (!need_dx).then(|| ctx.alloc(16)).transpose()?;
    let dx_buf = d_x.unwrap_or_else(|| sc_dx.as_ref().unwrap().raw());
    let db_out = part_db.as_ref().map(|b| b.raw()).unwrap_or_else(|| d_bias.unwrap());

    let spec = spec_opt_flags(
        Spec::new().u32("ACT", cfg.act.code()).bool("NEED_DX", need_dx).bool("VEC4", vec4).f16(any_f16),
        &f16_flags,
    );
    let k = ctx.kernel(&BIAS_ACT_BWD, spec)?;
    let p = push_uz(Params::new(), &[cfg.outer, units, col_groups, splits, chunk])?;
    ctx.dispatch(&k, &[g, x, b_buf, dx_buf, db_out], &p, ctx.grid_1d(groups as u64 * 256, 256)?)?;

    if let Some(part) = part_db {
        let kf = ctx.kernel(&BIAS_ACT_BWD_DB_FINISH, Spec::new().bool("VEC4", vec4))?;
        let pf = push_uz(Params::new(), &[units, splits])?;
        ctx.dispatch(&kf, &[part.raw(), d_bias.unwrap()], &pf, ctx.grid_1d(units as u64, 256)?)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bias_act_portable_emits_no_subgroup_tokens() {
        for act in [BiasAct::Gelu.code(), BiasAct::Silu.code()] {
            for vec4 in [false, true] {
                for has_bias in [false, true] {
                    let _ = crate::pipeline::portable_wgsl(
                        &BIAS_ACT_FWD,
                        Spec::new().u32("ACT", act).bool("HAS_BIAS", has_bias).bool("VEC4", vec4),
                    );
                    let _ = crate::pipeline::portable_wgsl(
                        &BIAS_ACT_BWD_DX,
                        Spec::new().u32("ACT", act).bool("HAS_BIAS", has_bias).bool("VEC4", vec4),
                    );
                }
                for need_dx in [false, true] {
                    let _ = crate::pipeline::portable_wgsl(
                        &BIAS_ACT_BWD,
                        Spec::new().u32("ACT", act).bool("NEED_DX", need_dx).bool("VEC4", vec4),
                    );
                }
            }
        }
        for vec4 in [false, true] {
            let _ = crate::pipeline::portable_wgsl(&BIAS_ACT_BWD_DB_FINISH, Spec::new().bool("VEC4", vec4));
        }
    }

    #[test]
    fn bias_act_raw_validation_rejects_missing_undersized_and_aliased_buffers() {
        let Some(ctx) = crate::tests::ctx() else { return };
        let tiny = ctx.alloc(4).unwrap();
        let d = (tiny.raw().size() as usize / 4) + 16;
        let big = ctx.alloc((4 * d * 4) as u64).unwrap();
        let out_a = ctx.alloc((4 * d * 4) as u64).unwrap();
        let out_b = ctx.alloc((4 * d * 4) as u64).unwrap();

        let fwd_cfg =
            BiasActFwdConfig { outer: 4, d, act: BiasAct::Gelu, x_dtype: DType::F32, y_dtype: DType::F32 };
        // Aliased input/output rejected.
        assert!(bias_act_forward(&ctx, big.raw(), None, big.raw(), fwd_cfg).is_err());
        // Undersized bias rejected.
        assert!(
            bias_act_forward(&ctx, big.raw(), Some((tiny.raw(), DType::F32)), out_a.raw(), fwd_cfg).is_err()
        );

        let bwd_cfg =
            BiasActBwdConfig { outer: 4, d, act: BiasAct::Silu, g_dtype: DType::F32, x_dtype: DType::F32 };
        // d_bias without bias rejected.
        assert!(
            bias_act_backward(&ctx, big.raw(), big.raw(), None, None, Some(out_a.raw()), bwd_cfg).is_err()
        );
        // Undersized bias rejected.
        assert!(
            bias_act_backward(
                &ctx,
                big.raw(),
                big.raw(),
                Some((tiny.raw(), DType::F32)),
                Some(out_a.raw()),
                Some(out_b.raw()),
                bwd_cfg,
            )
            .is_err()
        );
        // Aliased outputs rejected.
        assert!(
            bias_act_backward(
                &ctx,
                big.raw(),
                big.raw(),
                Some((out_b.raw(), DType::F32)),
                Some(out_a.raw()),
                Some(out_a.raw()),
                bwd_cfg,
            )
            .is_err()
        );
        // Output aliasing read input rejected.
        assert!(
            bias_act_backward(
                &ctx,
                big.raw(),
                big.raw(),
                Some((out_b.raw(), DType::F32)),
                Some(big.raw()),
                None,
                bwd_cfg,
            )
            .is_err()
        );
    }
}
