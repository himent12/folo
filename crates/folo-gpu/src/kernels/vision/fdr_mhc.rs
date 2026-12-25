//! WebGPU-portable single-dispatch inference kernels for FOLO v2 `FullPadGate × BirkhoffNeckMix`
//! and `LoopedFdrHead`:
//! - `channel_scale_f32_gate`: fused per-`(batch, channel)` `F32` gate scaling over NCHW `F32`/`F16`
//!   tensors (eliminates `F16 ↔ F32` cast round-trips; 3 storage buffers, zero subgroups, with
//!   packed-`u32` `F16` fallback when `!shader_f16`).
//! - `fdr_summary`: single-pass `[B, 4·reg_max, H, W] -> [B, 8, H, W]` normalized expected distance
//!   and Shannon entropy summary using `H(P) = ln(Z) - (Σ e·u) / Z` (2 storage buffers, zero
//!   subgroups, `F32`/`F16`/packed-`F16` inputs, `F32`/native-`F16` output).
//! - `conv1x1_sites_add`: candidate-first `1×1` pointwise projection + optional residual add evaluated
//!   strictly at active sites `sites[b, 1..1 + count]` (6 storage buffers, zero subgroups, zero
//!   barriers, `F32`/`F16`/packed-`F16`).

use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::detect::{MAX_REG_MAX, common_prelude};
use crate::kernels::strided::{FN_F16_DECODE, FN_F16_ENCODE};
use crate::kernels::{
    WGSL_MAIN_1D, check_buf, check_storage_slots, emit_binds, prod, scalar_io, vec_prelude_for,
};
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

use Access::{Read as R, ReadWrite as RW};

/// Kernel definition for `channel_scale_f32_gate`.
pub(super) static CHANNEL_SCALE_F32_GATE: KernelDef = KernelDef {
    name: "channel_scale_f32_gate",
    storage: &[R, R, RW],
    source: Source::Generated(gen_channel_scale_f32_gate),
};

/// Kernel definition for `fdr_summary`.
pub(super) static FDR_SUMMARY: KernelDef =
    KernelDef { name: "fdr_summary", storage: &[R, RW], source: Source::Generated(gen_fdr_summary) };

/// Kernel definition for `conv1x1_sites_add`.
pub(super) static CONV1X1_SITES_ADD: KernelDef = KernelDef {
    name: "conv1x1_sites_add",
    storage: &[R, R, R, R, R, RW],
    source: Source::Generated(gen_conv1x1_sites_add),
};

/// Residual base layout for [`conv1x1_sites_add`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SitesBaseMode {
    /// No residual base added.
    None = 0,
    /// Dense NCHW map `[B, C_out, H, W]` indexed at pixel `px = sites[b, 1 + s]`.
    Map = 1,
    /// Compact sites buffer `[B, C_out, cap]` indexed at slot `s`.
    Sites = 2,
}

fn check_u32_len(n: usize, op: &'static str) -> Result<()> {
    if n > u32::MAX as usize {
        return Err(GpuError::Limit(format!("{op}: size {n} exceeds u32")));
    }
    Ok(())
}

fn gen_channel_scale_f32_gate(spec: &Spec) -> String {
    if spec.get_bool("PACKED_HALF") {
        let helper = format!(
            "{FN_F16_DECODE}{FN_F16_ENCODE}\n\
             fn scale_half(idx: u32, hw: u32) -> u32 {{\n\
               let w = X[idx >> 1u];\n\
               let h = (w >> ((idx & 1u) * 16u)) & 65535u;\n\
               let v = bitcast<f32>(f16tof32_bits(h)) * GATE[idx / hw];\n\
               return f16bits_u32(bitcast<u32>(v));\n\
             }}\n"
        );
        return format!(
            "{}{helper}{WGSL_MAIN_1D}\
               let i = linear_id(wid, nwg, lid, 256u);\n\
               if (i >= pu(2u)) {{ return; }}\n\
               let total = pu(0u);\n\
               let hw = pu(1u);\n\
               let j = 2u * i;\n\
               var word = scale_half(j, hw);\n\
               if (j + 1u < total) {{ word |= scale_half(j + 1u, hw) << 16u; }}\n\
               Y[i] = word;\n\
             }}\n",
            emit_binds(&[("X", "u32"), ("GATE", "f32")], &[("Y", "u32")]),
        );
    }
    format!(
        "{}{}{WGSL_MAIN_1D}\
           let i = linear_id(wid, nwg, lid, 256u);\n\
           if (i >= pu(0u)) {{ return; }}\n\
           let g = GATE[i / pu(1u)];\n\
           Y[i] = OUT(V4(X[i]) * g);\n\
         }}\n",
        vec_prelude_for(spec),
        emit_binds(&[("X", "E"), ("GATE", "f32")], &[("Y", "E")]),
    )
}

fn gen_fdr_summary(spec: &Spec) -> String {
    let in_packed = spec.get_bool("IN_PACKED_HALF");
    let in_f16 = spec.is_f16() && spec.get_bool("IN_F16");
    let out_f16 = spec.is_f16() && spec.get_bool("OUT_F16");
    let r_cap = spec.get_u32("R", 0).min(MAX_REG_MAX as u32);

    let (x_ty, load_helper) = if in_packed {
        (
            "u32",
            format!(
                "{FN_F16_DECODE}\n\
                 fn load_box(idx: u32) -> f32 {{\n\
                   let h = (BOX[idx >> 1u] >> ((idx & 1u) * 16u)) & 65535u;\n\
                   return bitcast<f32>(f16tof32_bits(h));\n\
                 }}\n"
            ),
        )
    } else if in_f16 {
        ("f16", "fn load_box(idx: u32) -> f32 { return f32(BOX[idx]); }\n".to_string())
    } else {
        ("f32", "fn load_box(idx: u32) -> f32 { return BOX[idx]; }\n".to_string())
    };
    let (out_io, binds, nan_store_expr) = if out_f16 {
        (
            scalar_io("YO", "load_yo", Some("store_yo"), true),
            emit_binds(&[("BOX", x_ty)], &[("OUT", "YO")]),
            "store_yo(qnan_f())",
        )
    } else {
        (
            "fn store_yo(x: f32) -> u32 { return bitcast<u32>(x); }\n".to_string(),
            emit_binds(&[("BOX", x_ty)], &[("OUT", "u32")]),
            "0x7fc00000u",
        )
    };
    let common = common_prelude("");

    let side_loop = if r_cap >= 2 {
        format!(
            "    var v: array<f32, {r_cap}>;\n\
                 let base = (b * 4u + side) * {r_cap}u * hw + p;\n\
                 var m = load_box(base);\n\
                 v[0] = m;\n\
                 var has_nan = is_nan_f(m);\n\
                 for (var k = 1u; k < {r_cap}u; k++) {{\n\
                   let x = load_box(base + k * hw);\n\
                   v[k] = x;\n\
                   has_nan = has_nan || is_nan_f(x);\n\
                   m = max(m, x);\n\
                 }}\n\
                 if (has_nan || !is_finite_f(m)) {{\n\
                   OUT[(b * 8u + side) * hw + p] = {nan_store_expr};\n\
                   OUT[(b * 8u + 4u + side) * hw + p] = {nan_store_expr};\n\
                   continue;\n\
                 }}\n\
                 var z = 0.0; var dist = 0.0; var su = 0.0;\n\
                 for (var k = 0u; k < {r_cap}u; k++) {{\n\
                   let u = v[k] - m;\n\
                   if (u > -103.0) {{\n\
                     let e = fexp(u);\n\
                     z += e;\n\
                     dist = fma(e, f32(k), dist);\n\
                     if (e > 0.0) {{ su = fma(e, u, su); }}\n\
                   }}\n\
                 }}\n"
        )
    } else {
        format!(
            "    let rm = pu(2u);\n\
                 let base = (b * 4u + side) * rm * hw + p;\n\
                 var m = load_box(base);\n\
                 var has_nan = is_nan_f(m);\n\
                 for (var k = 1u; k < rm; k++) {{\n\
                   let x = load_box(base + k * hw);\n\
                   has_nan = has_nan || is_nan_f(x);\n\
                   m = max(m, x);\n\
                 }}\n\
                 if (has_nan || !is_finite_f(m)) {{\n\
                   OUT[(b * 8u + side) * hw + p] = {nan_store_expr};\n\
                   OUT[(b * 8u + 4u + side) * hw + p] = {nan_store_expr};\n\
                   continue;\n\
                 }}\n\
                 var z = 0.0; var dist = 0.0; var su = 0.0;\n\
                 for (var k = 0u; k < rm; k++) {{\n\
                   let u = load_box(base + k * hw) - m;\n\
                   if (u > -103.0) {{\n\
                     let e = fexp(u);\n\
                     z += e;\n\
                     dist = fma(e, f32(k), dist);\n\
                     if (e > 0.0) {{ su = fma(e, u, su); }}\n\
                   }}\n\
                 }}\n"
        )
    };

    format!(
        "{common}{out_io}{binds}{load_helper}{WGSL_MAIN_1D}\
           let i = linear_id(wid, nwg, lid, 256u);\n\
           if (i >= pu(0u)) {{ return; }}\n\
           let hw = pu(1u);\n\
           let b = i / hw;\n\
           let p = i % hw;\n\
           let inv_rm1 = pf(3u);\n\
           let inv_log_r = pf(4u);\n\
           for (var side = 0u; side < 4u; side++) {{\n\
         {side_loop}\
             let inv_z = 1.0 / z;\n\
             let dist_norm = (dist * inv_z) * inv_rm1;\n\
             let ent_raw = log_ge1(z) - su * inv_z;\n\
             OUT[(b * 8u + side) * hw + p] = store_yo(dist_norm);\n\
             if (is_finite_f(ent_raw)) {{\n\
               OUT[(b * 8u + 4u + side) * hw + p] = store_yo(max(ent_raw, 0.0) * inv_log_r);\n\
             }} else {{\n\
               OUT[(b * 8u + 4u + side) * hw + p] = {nan_store_expr};\n\
             }}\n\
           }}\n\
         }}\n"
    )
}

fn gen_conv1x1_sites_add(spec: &Spec) -> String {
    let packed = spec.get_bool("PACKED_HALF");
    let f16 = spec.is_f16();
    let base_mode = spec.get_u32("BASE_MODE", 0);
    let has_bias = spec.get_bool("HAS_BIAS");

    let base_expr = match base_mode {
        1 => "acc += load_base((b * c_out + oc) * hw + px);\n",
        2 => "acc += load_base((b * c_out + oc) * cap + s);\n",
        _ => "",
    };
    let bias_expr = if has_bias { "acc += load_bias(oc);\n" } else { "" };

    if packed {
        let helper = format!(
            "{FN_F16_DECODE}{FN_F16_ENCODE}\n\
             fn ld_u16_x(idx: u32) -> f32 {{ return bitcast<f32>(f16tof32_bits((X[idx >> 1u] >> ((idx & 1u) * 16u)) & 65535u)); }}\n\
             fn ld_u16_w(idx: u32) -> f32 {{ return bitcast<f32>(f16tof32_bits((W[idx >> 1u] >> ((idx & 1u) * 16u)) & 65535u)); }}\n\
             fn load_bias(idx: u32) -> f32 {{ return bitcast<f32>(f16tof32_bits((BIAS[idx >> 1u] >> ((idx & 1u) * 16u)) & 65535u)); }}\n\
             fn load_base(idx: u32) -> f32 {{ return bitcast<f32>(f16tof32_bits((BASE[idx >> 1u] >> ((idx & 1u) * 16u)) & 65535u)); }}\n\
             fn eval_elem(j: u32) -> u32 {{\n\
               let c_in = pu(1u); let c_out = pu(2u); let hw = pu(3u); let cap = pu(4u);\n\
               let s = j % cap;\n\
               let bo = j / cap;\n\
               let b = bo / c_out;\n\
               let oc = bo % c_out;\n\
               let srow = b * (1u + cap);\n\
               let count = min(SITES[srow], cap);\n\
               if (s >= count) {{ return 0u; }}\n\
               let px = SITES[srow + 1u + s];\n\
               var acc = 0.0;\n\
               let x_base = b * c_in * hw + px;\n\
               let w_base = oc * c_in;\n\
               for (var ci = 0u; ci < c_in; ci++) {{\n\
                 acc = fma(ld_u16_w(w_base + ci), ld_u16_x(x_base + ci * hw), acc);\n\
               }}\n\
               {bias_expr}{base_expr}\
               return f16bits_u32(bitcast<u32>(acc));\n\
             }}\n"
        );
        return format!(
            "{}{helper}\n\
             @compute @workgroup_size(64)\n\
             fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                     @builtin(local_invocation_index) lid: u32) {{\n\
               let i = linear_id(wid, nwg, lid, 64u);\n\
               if (i >= pu(5u)) {{ return; }}\n\
               let total = pu(0u);\n\
               let j = 2u * i;\n\
               var word = eval_elem(j);\n\
               if (j + 1u < total) {{ word |= eval_elem(j + 1u) << 16u; }}\n\
               Y[i] = word;\n\
             }}\n",
            emit_binds(
                &[("X", "u32"), ("W", "u32"), ("BIAS", "u32"), ("BASE", "u32"), ("SITES", "u32")],
                &[("Y", "u32")],
            ),
        );
    }

    let io = scalar_io("E", "ld_e", Some("st_e"), f16);
    let binds =
        emit_binds(&[("X", "E"), ("W", "E"), ("BIAS", "E"), ("BASE", "E"), ("SITES", "u32")], &[("Y", "E")]);
    format!(
        "{io}{binds}\
         fn load_bias(idx: u32) -> f32 {{ return ld_e(BIAS[idx]); }}\n\
         fn load_base(idx: u32) -> f32 {{ return ld_e(BASE[idx]); }}\n\
         @compute @workgroup_size(64)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_index) lid: u32) {{\n\
           let i = linear_id(wid, nwg, lid, 64u);\n\
           if (i >= pu(0u)) {{ return; }}\n\
           let c_in = pu(1u); let c_out = pu(2u); let hw = pu(3u); let cap = pu(4u);\n\
           let oc = i % c_out;\n\
           let bs = i / c_out;\n\
           let b = bs / cap;\n\
           let s = bs % cap;\n\
           let srow = b * (1u + cap);\n\
           let count = min(SITES[srow], cap);\n\
           let out_idx = (b * c_out + oc) * cap + s;\n\
           if (s >= count) {{ Y[out_idx] = st_e(0.0); return; }}\n\
           let px = SITES[srow + 1u + s];\n\
           var acc = 0.0;\n\
           let x_base = b * c_in * hw + px;\n\
           let w_base = oc * c_in;\n\
           for (var ci = 0u; ci < c_in; ci++) {{\n\
             acc = fma(ld_e(W[w_base + ci]), ld_e(X[x_base + ci * hw]), acc);\n\
           }}\n\
           {bias_expr}{base_expr}\
           Y[out_idx] = st_e(acc);\n\
         }}\n"
    )
}

/// Validate storage binding limit, logical element byte size, and packed-`u32` F16 alignment/size.
fn check_storage_buf_fit(
    ctx: &GpuContext,
    buf: &wgpu::Buffer,
    elems: usize,
    dtype: DType,
    packed_half: bool,
    label: &str,
) -> Result<()> {
    let limit = ctx.caps().max_storage_buffer_binding_size;
    if buf.size() > limit {
        return Err(GpuError::Limit(format!(
            "{label}: buffer size {} exceeds max_storage_buffer_binding_size {limit}",
            buf.size()
        )));
    }
    check_buf(buf, elems, dtype, label)?;
    if packed_half {
        if !buf.size().is_multiple_of(4) {
            return Err(shape_err(format!(
                "{label}: packed f16 buffer size {} must be a multiple of 4",
                buf.size()
            )));
        }
        let need = (elems.div_ceil(2) as u64)
            .checked_mul(4)
            .ok_or_else(|| shape_err(format!("{label}: packed f16 byte size overflow")))?;
        if buf.size() < need {
            return Err(shape_err(format!(
                "{label}: packed f16 buffer has {} bytes, need {need}",
                buf.size()
            )));
        }
    }
    Ok(())
}

/// Single-dispatch `Y[b, c, p] = cast(f32(X[b, c, p]) * GATE[b, c])` for dense NCHW `[B, C, H, W]`.
pub fn channel_scale_f32_gate(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    gate: &wgpu::Buffer,
    y: &wgpu::Buffer,
    [b, c, h, w]: [usize; 4],
    dtype: DType,
) -> Result<()> {
    const OP: &str = "channel_scale_f32_gate";
    check_storage_slots(ctx, 3, OP)?;
    let hw = prod(&[h, w])?;
    let bc = prod(&[b, c])?;
    let total = prod(&[bc, hw])?;
    let packed = dtype == DType::F16 && !ctx.caps().shader_f16;
    check_storage_buf_fit(ctx, x, total, dtype, packed, "channel_scale x")?;
    check_storage_buf_fit(ctx, gate, bc, DType::F32, false, "channel_scale gate")?;
    check_storage_buf_fit(ctx, y, total, dtype, packed, "channel_scale y")?;
    if total == 0 {
        return Ok(());
    }
    check_u32_len(total, OP)?;

    if packed {
        let threads = total.div_ceil(2);
        let k = ctx.kernel(&CHANNEL_SCALE_F32_GATE, Spec::new().bool("PACKED_HALF", true))?;
        let p = Params::new().uz(total)?.uz(hw)?.uz(threads)?;
        return ctx.dispatch(&k, &[x, gate, y], &p, ctx.grid_1d(threads as u64, 256)?);
    }

    let vec4 = hw.is_multiple_of(4);
    let (units, plane) = if vec4 { (total / 4, hw / 4) } else { (total, hw) };
    let k = ctx.kernel(
        &CHANNEL_SCALE_F32_GATE,
        Spec::new().bool("VEC4", vec4).bool("PACKED_HALF", false).f16(dtype == DType::F16),
    )?;
    let p = Params::new().uz(units)?.uz(plane)?;
    ctx.dispatch(&k, &[x, gate, y], &p, ctx.grid_1d(units as u64, 256)?)
}

/// Single-dispatch `[B, 4·reg_max, H, W] -> [B, 8, H, W]` scale-invariant FDR localization summary.
#[allow(clippy::too_many_arguments)]
pub fn fdr_summary(
    ctx: &GpuContext,
    box_logits: &wgpu::Buffer,
    out: &wgpu::Buffer,
    [b, reg_max, h, w]: [usize; 4],
    in_dtype: DType,
    out_dtype: DType,
) -> Result<()> {
    const OP: &str = "fdr_summary";
    check_storage_slots(ctx, 2, OP)?;
    if reg_max < 2 {
        return Err(shape_err(format!("{OP}: reg_max must be >= 2, got {reg_max}")));
    }
    if out_dtype == DType::F16 && !ctx.caps().shader_f16 {
        return Err(GpuError::Unsupported("fdr_summary: F16 output requires shader-f16"));
    }
    let hw = prod(&[h, w])?;
    let pixels = prod(&[b, hw])?;
    let in_ch = prod(&[4, reg_max])?;
    let in_elems = prod(&[pixels, in_ch])?;
    let out_elems = prod(&[pixels, 8])?;
    let in_packed = in_dtype == DType::F16 && !ctx.caps().shader_f16;
    check_storage_buf_fit(ctx, box_logits, in_elems, in_dtype, in_packed, "fdr_summary box_logits")?;
    check_storage_buf_fit(ctx, out, out_elems, out_dtype, false, "fdr_summary out")?;
    if pixels == 0 {
        return Ok(());
    }
    check_u32_len(in_elems.max(out_elems), OP)?;

    let in_f16 = in_dtype == DType::F16 && !in_packed;
    let out_f16 = out_dtype == DType::F16;
    let r_spec = if reg_max <= MAX_REG_MAX { reg_max as u32 } else { 0 };
    let spec = Spec::new()
        .bool("IN_PACKED_HALF", in_packed)
        .bool("IN_F16", in_f16)
        .bool("OUT_F16", out_f16)
        .u32("R", r_spec)
        .f16(in_f16 || out_f16);
    let k = ctx.kernel(&FDR_SUMMARY, spec)?;
    let p = Params::new()
        .uz(pixels)?
        .uz(hw)?
        .uz(reg_max)?
        .f(1.0 / (reg_max - 1) as f32)
        .f(1.0 / (reg_max as f32).ln());
    ctx.dispatch(&k, &[box_logits, out], &p, ctx.grid_1d(pixels as u64, 256)?)
}

/// Single-dispatch candidate-first `1×1` pointwise conv + optional residual add at active sites.
#[allow(clippy::too_many_arguments)]
pub fn conv1x1_sites_add(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    weight: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    base: Option<&wgpu::Buffer>,
    base_mode: SitesBaseMode,
    sites: &wgpu::Buffer,
    out: &wgpu::Buffer,
    [b, c_in, c_out, hw, cap]: [usize; 5],
    dtype: DType,
) -> Result<()> {
    const OP: &str = "conv1x1_sites_add";
    check_storage_slots(ctx, 6, OP)?;
    if c_in == 0 || c_out == 0 || cap == 0 {
        return Err(shape_err(format!("{OP}: invalid dims c_in={c_in} c_out={c_out} cap={cap}")));
    }
    if b > 0 && hw == 0 {
        return Err(shape_err(format!("{OP}: hw must be > 0 when b={b}")));
    }
    let in_elems = prod(&[b, c_in, hw])?;
    let w_elems = prod(&[c_out, c_in])?;
    let out_elems = prod(&[b, c_out, cap])?;
    let site_stride =
        cap.checked_add(1).ok_or_else(|| shape_err(format!("{OP}: cap={cap} overflows 1 + cap")))?;
    let sites_elems = prod(&[b, site_stride])?;
    let packed = dtype == DType::F16 && !ctx.caps().shader_f16;
    check_storage_buf_fit(ctx, x, in_elems, dtype, packed, "conv1x1_sites_add x")?;
    check_storage_buf_fit(ctx, weight, w_elems, dtype, packed, "conv1x1_sites_add weight")?;
    if let Some(bi) = bias {
        check_storage_buf_fit(ctx, bi, c_out, dtype, packed, "conv1x1_sites_add bias")?;
    }
    match (base_mode, base) {
        (SitesBaseMode::None, _) => {}
        (SitesBaseMode::Map, Some(ba)) => {
            let base_elems = prod(&[b, c_out, hw])?;
            check_storage_buf_fit(ctx, ba, base_elems, dtype, packed, "conv1x1_sites_add base map")?;
            check_u32_len(base_elems, OP)?;
        }
        (SitesBaseMode::Sites, Some(ba)) => {
            check_storage_buf_fit(ctx, ba, out_elems, dtype, packed, "conv1x1_sites_add base sites")?;
        }
        (_, None) => return Err(shape_err(format!("{OP}: missing base buffer for {base_mode:?}"))),
    }
    check_storage_buf_fit(ctx, sites, sites_elems, DType::F32, false, "conv1x1_sites_add sites")?;
    check_storage_buf_fit(ctx, out, out_elems, dtype, packed, "conv1x1_sites_add out")?;
    if b == 0 {
        return Ok(());
    }
    check_u32_len(in_elems.max(out_elems).max(sites_elems).max(w_elems), OP)?;

    let d = ctx.dummy();
    let binds = [x, weight, bias.unwrap_or(d), base.unwrap_or(d), sites, out];
    let spec = Spec::new()
        .bool("PACKED_HALF", packed)
        .u32("BASE_MODE", base_mode as u32)
        .bool("HAS_BIAS", bias.is_some())
        .f16(dtype == DType::F16 && !packed);
    let k = ctx.kernel(&CONV1X1_SITES_ADD, spec)?;
    if packed {
        let words = out_elems.div_ceil(2);
        let p = Params::new().uz(out_elems)?.uz(c_in)?.uz(c_out)?.uz(hw)?.uz(cap)?.uz(words)?;
        ctx.dispatch(&k, &binds, &p, ctx.grid_1d(words as u64, 64)?)
    } else {
        let p = Params::new().uz(out_elems)?.uz(c_in)?.uz(c_out)?.uz(hw)?.uz(cap)?;
        ctx.dispatch(&k, &binds, &p, ctx.grid_1d(out_elems as u64, 64)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::ctx;
    use folo_core::rng::Rng;

    #[test]
    fn fdr_mhc_wgsl_is_portable_without_subgroups() {
        for &packed in &[false, true] {
            for &vec4 in &[false, true] {
                for &f16 in &[false, true] {
                    if packed && (vec4 || f16) {
                        continue;
                    }
                    let s = Spec::new().bool("VEC4", vec4).bool("PACKED_HALF", packed).f16(f16);
                    let wgsl = crate::pipeline::render(&CHANNEL_SCALE_F32_GATE, &s);
                    assert!(!wgsl.contains("subgroup"), "unexpected subgroup token:\n{wgsl}");
                    if !f16 {
                        assert!(!wgsl.contains("enable f16"), "unexpected enable f16:\n{wgsl}");
                    }
                }
            }
        }
        for (in_packed, in_f16, out_f16) in
            [(false, false, false), (false, true, false), (false, true, true), (true, false, false)]
        {
            for &r in &[0u32, 16] {
                let s = Spec::new()
                    .bool("IN_PACKED_HALF", in_packed)
                    .bool("IN_F16", in_f16)
                    .bool("OUT_F16", out_f16)
                    .u32("R", r)
                    .f16(in_f16 || out_f16);
                let wgsl = crate::pipeline::render(&FDR_SUMMARY, &s);
                assert!(!wgsl.contains("subgroup"), "unexpected subgroup token:\n{wgsl}");
            }
        }
        for (packed, f16) in [(false, false), (false, true), (true, false)] {
            for base_mode in 0u32..=2 {
                let s = Spec::new()
                    .bool("PACKED_HALF", packed)
                    .u32("BASE_MODE", base_mode)
                    .bool("HAS_BIAS", true)
                    .f16(f16);
                let wgsl = crate::pipeline::render(&CONV1X1_SITES_ADD, &s);
                assert!(!wgsl.contains("subgroup"), "unexpected subgroup token:\n{wgsl}");
                assert!(!wgsl.contains("workgroupBarrier"), "unexpected barrier:\n{wgsl}");
            }
        }
    }

    fn fdr_summary_cpu_ref(logits: &[f32], b: usize, rm: usize, hw: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; b * 8 * hw];
        let inv_rm1 = 1.0 / (rm - 1) as f32;
        let inv_log_r = 1.0 / (rm as f32).ln();
        for bi in 0..b {
            for side in 0..4 {
                for p in 0..hw {
                    let base = (bi * 4 + side) * rm * hw + p;
                    let mut m = f32::NEG_INFINITY;
                    let mut has_nan = false;
                    for k in 0..rm {
                        let v = logits[base + k * hw];
                        if v.is_nan() {
                            has_nan = true;
                        }
                        if v > m {
                            m = v;
                        }
                    }
                    if has_nan || !m.is_finite() {
                        out[(bi * 8 + side) * hw + p] = f32::NAN;
                        out[(bi * 8 + 4 + side) * hw + p] = f32::NAN;
                        continue;
                    }
                    let mut z = 0.0f64;
                    let mut dist = 0.0f64;
                    let mut su = 0.0f64;
                    for k in 0..rm {
                        let u = f64::from(logits[base + k * hw]) - f64::from(m);
                        let e = u.exp();
                        z += e;
                        dist += e * k as f64;
                        if e > 0.0 {
                            su += e * u;
                        }
                    }
                    out[(bi * 8 + side) * hw + p] = ((dist / z) * f64::from(inv_rm1)) as f32;
                    let ent = (z.ln() - su / z).max(0.0) * f64::from(inv_log_r);
                    out[(bi * 8 + 4 + side) * hw + p] = ent as f32;
                }
            }
        }
        out
    }

    fn read_pod<T: bytemuck::Pod>(ctx: &GpuContext, buf: &wgpu::Buffer, n: usize) -> Vec<T> {
        let bytes = ctx.read(buf, 0, (n * std::mem::size_of::<T>()) as u64).unwrap();
        bytemuck::cast_slice(&bytes).to_vec()
    }

    #[test]
    fn gpu_channel_scale_fdr_summary_and_sites_add_match_cpu() {
        let Some(ctx) = ctx() else { return };
        let mut rng = Rng::seed(2026);

        // 1. channel_scale_f32_gate (VEC4 and non-VEC4, F32 + F16)
        for &(b, c, h, w) in &[(2usize, 8usize, 4usize, 4usize), (1, 5, 3, 5)] {
            let x: Vec<f32> = (0..b * c * h * w).map(|_| rng.uniform(-2.0, 2.0)).collect();
            let g: Vec<f32> = (0..b * c).map(|_| rng.uniform(0.1, 1.9)).collect();
            let xb = ctx.upload(bytemuck::cast_slice(&x)).unwrap();
            let gb = ctx.upload(bytemuck::cast_slice(&g)).unwrap();
            let yb = ctx.alloc((x.len() * 4) as u64).unwrap();
            channel_scale_f32_gate(&ctx, xb.raw(), gb.raw(), yb.raw(), [b, c, h, w], DType::F32).unwrap();
            let got: Vec<f32> = read_pod(&ctx, yb.raw(), x.len());
            let hw = h * w;
            for (idx, (&got_v, &xv)) in got.iter().zip(&x).enumerate() {
                let want = xv * g[idx / hw];
                assert!((got_v - want).abs() < 1e-6, "scale f32 idx={idx}: got {got_v} want {want}");
            }
            let x16: Vec<u16> = x.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
            let mut x16_bytes = bytemuck::cast_slice(&x16).to_vec();
            while x16_bytes.len() % 4 != 0 {
                x16_bytes.push(0);
            }
            let x16b = ctx.upload(&x16_bytes).unwrap();
            let y16b = ctx.alloc(DType::F16.bytes(x.len())).unwrap();
            channel_scale_f32_gate(&ctx, x16b.raw(), gb.raw(), y16b.raw(), [b, c, h, w], DType::F16).unwrap();
            let got16_raw: Vec<u16> = read_pod(&ctx, y16b.raw(), x.len().next_multiple_of(2));
            for (idx, (&bits, &x_bits)) in got16_raw[..x.len()].iter().zip(&x16).enumerate() {
                let xf = half::f16::from_bits(x_bits).to_f32();
                let want = half::f16::from_f32(xf * g[idx / hw]).to_f32();
                let got_v = half::f16::from_bits(bits).to_f32();
                assert!((got_v - want).abs() <= 1e-3, "scale f16 idx={idx}: got {got_v} want {want}");
            }
        }

        // 2. fdr_summary (normal + extreme logits + reg_max=16 & reg_max=36 dynamic, F32 & F16)
        for &(b, rm, h, w) in &[(2usize, 16usize, 4usize, 5usize), (1, 4, 2, 2), (1, 36, 2, 2)] {
            let hw = h * w;
            let mut logits: Vec<f32> = (0..b * 4 * rm * hw).map(|_| rng.uniform(-6.0, 6.0)).collect();
            if rm == 4 {
                logits[hw] = f32::NEG_INFINITY; // side 0, bin 1, px 0
                logits[4 * hw] = 500.0; // side 1, bin 0, px 0
                logits[5 * hw] = -500.0;
            }
            let want = fdr_summary_cpu_ref(&logits, b, rm, hw);
            let lb = ctx.upload(bytemuck::cast_slice(&logits)).unwrap();
            let ob = ctx.alloc((b * 8 * hw * 4) as u64).unwrap();
            fdr_summary(&ctx, lb.raw(), ob.raw(), [b, rm, h, w], DType::F32, DType::F32).unwrap();
            let got: Vec<f32> = read_pod(&ctx, ob.raw(), b * 8 * hw);
            for (i, (&gv, &wv)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (gv.is_nan() && wv.is_nan()) || (gv - wv).abs() <= 1e-5,
                    "fdr_summary rm={rm} i={i}: got {gv} want {wv}"
                );
            }
            if rm == 16 {
                let l16: Vec<u16> = logits.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
                let l16_f32: Vec<f32> = l16.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect();
                let want16 = fdr_summary_cpu_ref(&l16_f32, b, rm, hw);
                let mut l16_bytes = bytemuck::cast_slice(&l16).to_vec();
                while l16_bytes.len() % 4 != 0 {
                    l16_bytes.push(0);
                }
                let l16b = ctx.upload(&l16_bytes).unwrap();
                // F16 input -> F32 output works both with and without shader-f16 (packed-u32 fallback).
                let o32b = ctx.alloc((b * 8 * hw * 4) as u64).unwrap();
                fdr_summary(&ctx, l16b.raw(), o32b.raw(), [b, rm, h, w], DType::F16, DType::F32).unwrap();
                let got32: Vec<f32> = read_pod(&ctx, o32b.raw(), b * 8 * hw);
                for (i, (&gv, &wv)) in got32.iter().zip(&want16).enumerate() {
                    assert!((gv - wv).abs() <= 1e-5, "fdr_summary f16->f32 i={i}: got {gv} want {wv}");
                }
                if ctx.caps().shader_f16 {
                    let o16b = ctx.alloc(DType::F16.bytes(b * 8 * hw)).unwrap();
                    fdr_summary(&ctx, l16b.raw(), o16b.raw(), [b, rm, h, w], DType::F16, DType::F16).unwrap();
                    let got16: Vec<u16> = read_pod(&ctx, o16b.raw(), (b * 8 * hw).next_multiple_of(2));
                    for (i, (&bits, &wv)) in got16[..b * 8 * hw].iter().zip(&want16).enumerate() {
                        let gv = half::f16::from_bits(bits).to_f32();
                        assert!((gv - wv).abs() <= 2e-3, "fdr_summary f16->f16 i={i}: got {gv} want {wv}");
                    }
                }
            }
        }

        // 3. conv1x1_sites_add (Map residual, None residual, Sites residual, F32 + F16)
        let (b, ci, co, h, w, cap) = (2usize, 32usize, 64usize, 4usize, 4usize, 8usize);
        let hw = h * w;
        let x: Vec<f32> = (0..b * ci * hw).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let wt: Vec<f32> = (0..co * ci).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let bi: Vec<f32> = (0..co).map(|_| rng.uniform(-0.2, 0.2)).collect();
        let base_map: Vec<f32> = (0..b * co * hw).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let base_sites: Vec<f32> = (0..b * co * cap).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let mut sites = vec![0u32; b * (1 + cap)];
        sites[0] = 3;
        sites[1] = 0;
        sites[2] = 7;
        sites[3] = 15;
        sites[1 + cap] = 2;
        sites[2 + cap] = 4;
        sites[3 + cap] = 11;
        let xb = ctx.upload(bytemuck::cast_slice(&x)).unwrap();
        let wb = ctx.upload(bytemuck::cast_slice(&wt)).unwrap();
        let bb = ctx.upload(bytemuck::cast_slice(&bi)).unwrap();
        let mb = ctx.upload(bytemuck::cast_slice(&base_map)).unwrap();
        let bsb = ctx.upload(bytemuck::cast_slice(&base_sites)).unwrap();
        let sb = ctx.upload(bytemuck::cast_slice(&sites)).unwrap();
        let yb = ctx.alloc((b * co * cap * 4) as u64).unwrap();
        for mode in [SitesBaseMode::Map, SitesBaseMode::None, SitesBaseMode::Sites] {
            let base_opt = match mode {
                SitesBaseMode::None => None,
                SitesBaseMode::Map => Some(mb.raw()),
                SitesBaseMode::Sites => Some(bsb.raw()),
            };
            conv1x1_sites_add(
                &ctx,
                xb.raw(),
                wb.raw(),
                Some(bb.raw()),
                base_opt,
                mode,
                sb.raw(),
                yb.raw(),
                [b, ci, co, hw, cap],
                DType::F32,
            )
            .unwrap();
            let got: Vec<f32> = read_pod(&ctx, yb.raw(), b * co * cap);
            for img in 0..b {
                let cnt = sites[img * (1 + cap)] as usize;
                for oc in 0..co {
                    for s in 0..cap {
                        let g = got[(img * co + oc) * cap + s];
                        if s >= cnt {
                            assert_eq!(g, 0.0);
                            continue;
                        }
                        let px = sites[img * (1 + cap) + 1 + s] as usize;
                        let mut want = bi[oc]
                            + match mode {
                                SitesBaseMode::None => 0.0,
                                SitesBaseMode::Map => base_map[(img * co + oc) * hw + px],
                                SitesBaseMode::Sites => base_sites[(img * co + oc) * cap + s],
                            };
                        for c in 0..ci {
                            want += wt[oc * ci + c] * x[(img * ci + c) * hw + px];
                        }
                        assert!(
                            (g - want).abs() < 1e-4,
                            "sites_add {mode:?} img={img} oc={oc} s={s}: got {g} want {want}"
                        );
                    }
                }
            }
        }
        // F16 SitesBaseMode::Map
        let to_f16_buf = |v: &[f32]| {
            let u: Vec<u16> = v.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
            let mut bytes = bytemuck::cast_slice(&u).to_vec();
            while bytes.len() % 4 != 0 {
                bytes.push(0);
            }
            ctx.upload(&bytes).unwrap()
        };
        let (x16b, w16b, b16b, m16b) =
            (to_f16_buf(&x), to_f16_buf(&wt), to_f16_buf(&bi), to_f16_buf(&base_map));
        let y16b = ctx.alloc(DType::F16.bytes(b * co * cap)).unwrap();
        conv1x1_sites_add(
            &ctx,
            x16b.raw(),
            w16b.raw(),
            Some(b16b.raw()),
            Some(m16b.raw()),
            SitesBaseMode::Map,
            sb.raw(),
            y16b.raw(),
            [b, ci, co, hw, cap],
            DType::F16,
        )
        .unwrap();
        let got16: Vec<u16> = read_pod(&ctx, y16b.raw(), (b * co * cap).next_multiple_of(2));
        for img in 0..b {
            let cnt = sites[img * (1 + cap)] as usize;
            for oc in 0..co {
                for s in 0..cap {
                    let g = half::f16::from_bits(got16[(img * co + oc) * cap + s]).to_f32();
                    if s >= cnt {
                        assert_eq!(g, 0.0);
                        continue;
                    }
                    let px = sites[img * (1 + cap) + 1 + s] as usize;
                    let mut want = bi[oc] + base_map[(img * co + oc) * hw + px];
                    for c in 0..ci {
                        want += wt[oc * ci + c] * x[(img * ci + c) * hw + px];
                    }
                    assert!(
                        (g - want).abs() < 2e-2,
                        "sites_add f16 img={img} oc={oc} s={s}: got {g} want {want}"
                    );
                }
            }
        }
        // Reject hw == 0 when b > 0 so callers never observe uninitialized `out`.
        assert!(
            conv1x1_sites_add(
                &ctx,
                xb.raw(),
                wb.raw(),
                Some(bb.raw()),
                None,
                SitesBaseMode::None,
                sb.raw(),
                yb.raw(),
                [1, ci, co, 0, cap],
                DType::F32,
            )
            .is_err()
        );
    }

    #[test]
    fn detection_wgsl_avoids_const_eval_nan_bitcast() {
        // Chrome Dawn/Tint rejects const-evaluated non-finite `bitcast<f32>(...)` per WGSL §15.7;
        // `f32`/`u32` detection and DFL-stats shaders store raw `0x7fc00000u` sentinels directly while
        // `f16` `fdr_summary` materializes quiet NaN at runtime via `qnan_f()` under non-finite guards.
        let forbidden =
            ["bitcast<f32>(0x7fc00000u)", "bitcast<f32>(0x7f800000u)", "bitcast<f32>(0xff800000u)"];
        let common = include_str!("../../shaders/detect_common.wgsl");
        assert!(common.contains("fn qnan_f()"), "detect_common.wgsl must define qnan_f()");
        for pat in forbidden {
            assert!(!common.contains(pat), "detect_common.wgsl must not const-eval non-finite {pat}");
        }
        for (name, src) in [
            ("detect.wgsl", include_str!("../../shaders/detect.wgsl")),
            ("sites_decode.wgsl", include_str!("../../shaders/sites_decode.wgsl")),
            ("dfl_stats.wgsl", include_str!("../../shaders/dfl_stats.wgsl")),
        ] {
            for pat in forbidden {
                assert!(!src.contains(pat), "{name} contains const-evaluated non-finite {pat}");
            }
            assert!(src.contains("0x7fc00000u"), "{name} should store raw u32 NaN sentinel");
            assert!(!src.contains("qnan_f()"), "{name} should avoid NaN float arithmetic");
        }
        let fdr_f32 = gen_fdr_summary(&Spec::new().u32("R", 16));
        for pat in forbidden {
            assert!(!fdr_f32.contains(pat), "fdr_summary(f32) contains const-evaluated non-finite {pat}");
        }
        let fdr_f32_main = fdr_f32.split("fn main(").nth(1).expect("fdr_summary(f32) main");
        assert!(fdr_f32_main.contains("0x7fc00000u"), "fdr_summary(f32) should store raw u32 NaN sentinel");
        assert!(!fdr_f32_main.contains("qnan_f()"), "fdr_summary(f32) should avoid NaN float arithmetic");
        let fdr_f16 = gen_fdr_summary(&Spec::new().f16(true).bool("OUT_F16", true).u32("R", 16));
        for pat in forbidden {
            assert!(!fdr_f16.contains(pat), "fdr_summary(f16) contains const-evaluated non-finite {pat}");
        }
        assert!(
            !fdr_f16.contains("let nan_f ="),
            "fdr_summary(f16) must guard qnan_f() behind non-finite checks"
        );
    }
}
