//! WebGPU-portable single-dispatch kernels for FOLO v2 `FullPadGate × BirkhoffNeckMix`
//! and `LoopedFdrHead`:
//! - `channel_scale_f32_gate`: fused per-`(batch, channel)` `F32` gate scaling over NCHW `F32`/`F16`
//!   tensors (eliminates `F16 ↔ F32` cast round-trips; 3 storage buffers, zero subgroups, with
//!   packed-`u32` `F16` fallback when `!shader_f16`). It also computes the gradient of `X` alone.
//! - `channel_scale_f32_gate_bwd`: gradients of `X` and of the gate in one pass, one workgroup per
//!   `(batch, channel)` plane, so each gate gradient is a fixed-order sum without atomics or partials
//!   (5 storage buffers, optional subgroups).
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
    WGSL_MAIN_1D, WGSL_MAIN_64, check_buf, check_dtypes, check_storage_slots, emit_binds, prod, push_uz,
    scalar_io, spec_f16_flags, use_subgroups, vec_prelude_for, wg256_entry, wg256_reduce_sums, wgsl_1d,
    wgsl_packed_f16_load, wgsl_packed_f16_word_main, wgsl_sh_decls,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

/// Kernel definition for `channel_scale_f32_gate`.
pub(super) static CHANNEL_SCALE_F32_GATE: KernelDef =
    KernelDef::generated("channel_scale_f32_gate", &[R, R, RW], gen_channel_scale_f32_gate);

/// Kernel definition for `channel_scale_f32_gate_bwd`.
pub(super) static CHANNEL_SCALE_F32_GATE_BWD: KernelDef =
    KernelDef::generated("channel_scale_f32_gate_bwd", &[R, R, R, RW, RW], gen_channel_scale_f32_gate_bwd);

/// Kernel definition for `fdr_summary`.
pub(super) static FDR_SUMMARY: KernelDef = KernelDef::generated("fdr_summary", &[R, RW], gen_fdr_summary);

/// Kernel definition for `conv1x1_sites_add`.
pub(super) static CONV1X1_SITES_ADD: KernelDef =
    KernelDef::generated("conv1x1_sites_add", &[R, R, R, R, R, RW], gen_conv1x1_sites_add);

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

/// Check the four-sided regression layout and derive the input and output sizes.
pub(super) fn fdr_summary_dims(
    [b, reg_max, h, w]: [usize; 4],
    op: &str,
) -> Result<(usize, usize, usize, usize)> {
    shape_error_if!(reg_max < 2, format!("{op}: reg_max must be >= 2, got {reg_max}"));
    let hw = prod(&[h, w])?;
    let pixels = prod(&[b, hw])?;
    let in_ch = prod(&[4, reg_max])?;
    Ok((hw, pixels, prod(&[pixels, in_ch])?, prod(&[pixels, 8])?))
}

/// Emit the shared per-pixel 4-side max + exp-sum passes for `fdr_summary` and `fdr_summary_bwd`.
pub(super) fn emit_fdr_summary_body(
    r_cap: u32,
    save_u: bool,
    cache_ev: bool,
    pre_max: &str,
    on_nan: &str,
    epilogue: &str,
) -> String {
    let cache_v = r_cap >= 2;
    let rm_expr = if cache_v { format!("{r_cap}u") } else { "pu(2u)".into() };
    let v_decl = if cache_v { format!("    var v: array<f32, {r_cap}>;\n") } else { String::new() };
    let ev_decl = if cache_ev { format!("    var ev: array<f32, {r_cap}>;\n") } else { String::new() };
    let store_v0 = if cache_v { "    v[0] = m;\n" } else { "" };
    let store_vk = if cache_v { "      v[k] = x;\n" } else { "" };
    let pass2_u = match (cache_v, save_u) {
        (true, true) => "let u = v[k] - m; v[k] = u;",
        (true, false) => "let u = v[k] - m;",
        (false, _) => "let u = load_box(base + k * hw) - m;",
    };
    let (ev_init, e_bind, ev_store) = if cache_ev {
        ("var e = 0.0;\n      ", "e = fexp(u);", "      ev[k] = e;\n")
    } else {
        ("", "let e = fexp(u);", "")
    };
    format!(
        "{WGSL_MAIN_1D}\
           let i = linear_id(wid, nwg, lid, 256u);\n\
           if (i >= pu(0u)) {{ return; }}\n\
           let hw = pu(1u); let b = i / hw; let p = i - b * hw;\n\
           let inv_rm1 = pf(3u); let inv_log_r = pf(4u);\n\
           for (var side = 0u; side < 4u; side++) {{\n\
             let rm = {rm_expr};\n\
             let base = (b * 4u + side) * rm * hw + p;\n\
         {pre_max}{v_decl}{ev_decl}\
             var m = load_box(base);\n\
         {store_v0}\
             var has_nan = is_nan_f(m);\n\
             for (var k = 1u; k < rm; k++) {{\n\
               let x = load_box(base + k * hw);\n\
         {store_vk}\
               has_nan = has_nan || is_nan_f(x);\n\
               m = max(m, x);\n\
             }}\n\
             if (has_nan || !is_finite_f(m)) {{\n\
         {on_nan}\
               continue;\n\
             }}\n\
             var z = 0.0; var dist = 0.0; var su = 0.0;\n\
             for (var k = 0u; k < rm; k++) {{\n\
               {pass2_u}\n\
               {ev_init}if (u > -103.0) {{\n\
                 {e_bind}\n\
                 z += e;\n\
                 dist = fma(e, f32(k), dist);\n\
                 if (e > 0.0) {{ su = fma(e, u, su); }}\n\
               }}\n\
         {ev_store}\
             }}\n\
             let inv_z = 1.0 / z;\n\
             let dist_norm = (dist * inv_z) * inv_rm1;\n\
         {epilogue}\
           }}\n\
         }}\n"
    )
}

/// Pack the pixel count, spatial size and regression bin count for FDR kernels.
pub(super) fn fdr_summary_params(pixels: usize, hw: usize, reg_max: usize) -> Result<Params> {
    Ok(push_uz(Params::new(), &[pixels, hw, reg_max])?
        .f(1.0 / (reg_max - 1) as f32)
        .f(1.0 / (reg_max as f32).ln()))
}

fn gen_channel_scale_f32_gate(spec: &Spec) -> String {
    if spec.get_bool("PACKED_HALF") {
        return format!(
            "{}{FN_F16_DECODE}{FN_F16_ENCODE}{}\
             fn scale_half(idx: u32) -> u32 {{ return f16bits_u32(bitcast<u32>(ld_x(idx) * GATE[idx / pu(1u)])); }}\n{}",
            emit_binds(&[("X", "u32"), ("GATE", "f32")], &[("Y", "u32")]),
            wgsl_packed_f16_load("ld_x", "X"),
            wgsl_packed_f16_word_main(256, "pu(0u)", "scale_half"),
        );
    }
    format!(
        "{}{}",
        vec_prelude_for(spec),
        wgsl_1d(
            &[("X", "E"), ("GATE", "f32")],
            &[("Y", "E")],
            "",
            "pu(0u)",
            "  Y[i] = OUT(V4(X[i]) * GATE[i / pu(1u)]);\n",
        ),
    )
}

fn gen_channel_scale_f32_gate_bwd(spec: &Spec) -> String {
    let sg = spec.is_subgroups();
    let store_dx = if spec.get_bool("NEED_DX") { "DX[i] = OUT(d * g); " } else { "" };
    let reduce =
        wg256_reduce_sums(sg, &[("acc", "sh")], Some("valid"), |v| format!("        DG[bc] = {};\n", v[0]));
    format!(
        "{}{}{}\
         fn scale_bwd_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
           let bc = wid.y * nwg.x + wid.x; let valid = bc < pu(0u); let plane = pu(1u); var acc = 0.0;\n\
           if (valid) {{\n\
             let g = GATE[bc]; let base = bc * plane;\n\
             for (var t = lid; t < plane; t += 256u) {{\n\
               let i = base + t; let d = V4(DY[i]); {store_dx}let p = d * V4(X[i]);\n\
               acc += select(p.x, (p.x + p.y) + (p.z + p.w), VEC);\n\
             }}\n\
           }}\n\
         {reduce}}}{}",
        vec_prelude_for(spec),
        emit_binds(&[("X", "E"), ("GATE", "f32"), ("DY", "E")], &[("DX", "E"), ("DG", "f32")]),
        wgsl_sh_decls(&["sh"], "f32", if sg { 8 } else { 256 }),
        wg256_entry("scale_bwd_run", sg),
    )
}

fn gen_fdr_summary(spec: &Spec) -> String {
    let in_packed = spec.get_bool("IN_PACKED_HALF");
    let in_f16 = spec.is_f16() && spec.get_bool("IN_F16");
    let out_f16 = spec.is_f16() && spec.get_bool("OUT_F16");
    let r_cap = spec.get_u32("R", 0).min(MAX_REG_MAX as u32);

    let (x_ty, load_helper) = if in_packed {
        ("u32", format!("{FN_F16_DECODE}{}", wgsl_packed_f16_load("load_box", "BOX")))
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
    let on_nan = format!(
        "      OUT[(b * 8u + side) * hw + p] = {nan_store_expr};\n\
         \x20     OUT[(b * 8u + 4u + side) * hw + p] = {nan_store_expr};\n"
    );
    let epilogue = format!(
        "    let ent_raw = log_ge1(z) - su * inv_z;\n\
         \x20   OUT[(b * 8u + side) * hw + p] = store_yo(dist_norm);\n\
         \x20   if (is_finite_f(ent_raw)) {{\n\
         \x20     OUT[(b * 8u + 4u + side) * hw + p] = store_yo(max(ent_raw, 0.0) * inv_log_r);\n\
         \x20   }} else {{\n\
         \x20     OUT[(b * 8u + 4u + side) * hw + p] = {nan_store_expr};\n\
         \x20   }}\n"
    );
    format!(
        "{common}{out_io}{binds}{load_helper}{}",
        emit_fdr_summary_body(r_cap, false, false, "", &on_nan, &epilogue)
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
    let (w_ld, x_ld) = if packed {
        ("ld_u16_w(w_base + ci)", "ld_u16_x(x_base + ci * hw)")
    } else {
        ("ld_e(W[w_base + ci])", "ld_e(X[x_base + ci * hw])")
    };
    let dot_body = format!(
        "let px = SITES[srow + 1u + s];\n\
         var acc = 0.0;\n\
         let x_base = b * c_in * hw + px; let w_base = oc * c_in;\n\
         for (var ci = 0u; ci < c_in; ci++) {{ acc = fma({w_ld}, {x_ld}, acc); }}\n\
         {bias_expr}{base_expr}"
    );

    if packed {
        let mut loaders = format!("{FN_F16_DECODE}{FN_F16_ENCODE}\n");
        for (fname, buf) in
            [("ld_u16_x", "X"), ("ld_u16_w", "W"), ("load_bias", "BIAS"), ("load_base", "BASE")]
        {
            loaders.push_str(&wgsl_packed_f16_load(fname, buf));
        }
        return format!(
            "{}{loaders}\
             fn eval_elem(j: u32) -> u32 {{\n\
               let c_in = pu(1u); let c_out = pu(2u); let hw = pu(3u); let cap = pu(4u);\n\
               let s = j % cap; let bo = j / cap; let b = bo / c_out; let oc = bo % c_out;\n\
               let srow = b * (1u + cap); let count = min(SITES[srow], cap);\n\
               if (s >= count) {{ return 0u; }}\n\
               {dot_body}\
               return f16bits_u32(bitcast<u32>(acc));\n\
             }}\n{}",
            emit_binds(
                &[("X", "u32"), ("W", "u32"), ("BIAS", "u32"), ("BASE", "u32"), ("SITES", "u32")],
                &[("Y", "u32")],
            ),
            wgsl_packed_f16_word_main(64, "pu(0u)", "eval_elem"),
        );
    }

    let io = scalar_io("E", "ld_e", Some("st_e"), f16);
    let binds =
        emit_binds(&[("X", "E"), ("W", "E"), ("BIAS", "E"), ("BASE", "E"), ("SITES", "u32")], &[("Y", "E")]);
    format!(
        "{io}{binds}\
         fn load_bias(idx: u32) -> f32 {{ return ld_e(BIAS[idx]); }}\n\
         fn load_base(idx: u32) -> f32 {{ return ld_e(BASE[idx]); }}\n\
         {WGSL_MAIN_64}\
           let i = linear_id(wid, nwg, lid, 64u); if (i >= pu(0u)) {{ return; }}\n\
           let c_in = pu(1u); let c_out = pu(2u); let hw = pu(3u); let cap = pu(4u);\n\
           let oc = i % c_out; let bs = i / c_out; let b = bs / cap; let s = bs % cap;\n\
           let srow = b * (1u + cap); let count = min(SITES[srow], cap);\n\
           let out_idx = (b * c_out + oc) * cap + s;\n\
           if (s >= count) {{ Y[out_idx] = st_e(0.0); return; }}\n\
           {dot_body}\
           Y[out_idx] = st_e(acc);\n\
         }}\n"
    )
}

/// Check that a kernel's logical length fits the FDR shader's u32 index space.
pub(super) fn check_u32_len(n: usize, op: &'static str) -> Result<()> {
    limit_error_if!(n > u32::MAX as usize, format!("{op}: size {n} exceeds u32"));
    Ok(())
}

/// Validate storage binding limit, logical element byte size, and packed-`u32` F16 alignment/size.
pub(super) fn check_storage_buf_fit(
    ctx: &GpuContext,
    buf: &wgpu::Buffer,
    elems: usize,
    dtype: DType,
    packed_half: bool,
    label: &str,
) -> Result<()> {
    let limit = ctx.caps().max_storage_buffer_binding_size;
    limit_error_if!(
        buf.size() > limit,
        format!("{label}: buffer size {} exceeds max_storage_buffer_binding_size {limit}", buf.size())
    );
    check_buf(buf, elems, dtype, label)?;
    if packed_half {
        shape_error_if!(
            !buf.size().is_multiple_of(4),
            format!("{label}: packed f16 buffer size {} must be a multiple of 4", buf.size())
        );
        let need = (elems.div_ceil(2) as u64)
            .checked_mul(4)
            .ok_or_else(|| shape_err(format!("{label}: packed f16 byte size overflow")))?;
        shape_error_if!(
            buf.size() < need,
            format!("{label}: packed f16 buffer has {} bytes, need {need}", buf.size())
        );
    }
    Ok(())
}

/// [`check_storage_buf_fit`] for a buffer the shader binds, whose size must also be a multiple of 4 bytes. That
/// covers packed `u32` access to `F16` data too.
pub(super) fn check_aligned_storage_fit(
    ctx: &GpuContext,
    buf: &wgpu::Buffer,
    elems: usize,
    dtype: DType,
    label: &str,
) -> Result<()> {
    check_storage_buf_fit(ctx, buf, elems, dtype, false, label)?;
    shape_error_if!(
        !buf.size().is_multiple_of(4),
        format!("{label}: storage buffer size {} must be a multiple of 4 bytes", buf.size())
    );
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
    check_aligned_storage_fit(ctx, x, total, dtype, "channel_scale x")?;
    check_aligned_storage_fit(ctx, gate, bc, DType::F32, "channel_scale gate")?;
    check_aligned_storage_fit(ctx, y, total, dtype, "channel_scale y")?;
    super::check_no_rw_alias(&[Some(x), Some(gate)], &[Some(y)], OP)?;
    if total == 0 {
        return Ok(());
    }
    check_u32_len(total, OP)?;

    let (spec, units, plane, threads) = if packed {
        (Spec::new().bool("PACKED_HALF", true), total, hw, total.div_ceil(2))
    } else {
        let vec4 = hw.is_multiple_of(4);
        let (u, pl) = if vec4 { (total / 4, hw / 4) } else { (total, hw) };
        (Spec::new().bool("VEC4", vec4).bool("PACKED_HALF", false).f16(dtype == DType::F16), u, pl, u)
    };
    let k = ctx.kernel(&CHANNEL_SCALE_F32_GATE, spec)?;
    let p = push_uz(Params::new(), &[units, plane])?;
    ctx.dispatch(&k, &[x, gate, y], &p, ctx.grid_1d(threads as u64, 256)?)
}

/// Gradients of [`channel_scale_f32_gate`]: `DX = cast(DY · gate)` in `dtype` when `dx` is given, and
/// `DG[b, c] = Σ_p DY · X` in `F32`.
pub fn channel_scale_f32_gate_bwd(
    ctx: &GpuContext,
    [x, gate, dy]: [&wgpu::Buffer; 3],
    dx: Option<&wgpu::Buffer>,
    dg: &wgpu::Buffer,
    [b, c, h, w]: [usize; 4],
    dtype: DType,
) -> Result<()> {
    const OP: &str = "channel_scale_f32_gate_bwd";
    check_storage_slots(ctx, 5, OP)?;
    check_dtypes(ctx, &[dtype], OP)?;
    let (hw, bc) = (prod(&[h, w])?, prod(&[b, c])?);
    let total = prod(&[bc, hw])?;
    for buf in [Some(x), Some(dy), dx].into_iter().flatten() {
        check_aligned_storage_fit(ctx, buf, total, dtype, OP)?;
    }
    for buf in [gate, dg] {
        check_aligned_storage_fit(ctx, buf, bc, DType::F32, OP)?;
    }
    super::check_no_rw_alias(&[Some(x), Some(gate), Some(dy)], &[dx, Some(dg)], OP)?;
    if bc == 0 {
        return Ok(());
    }
    check_u32_len(total.max(bc), OP)?;
    let vec4 = hw.is_multiple_of(4);
    let spec = Spec::new()
        .bool("VEC4", vec4)
        .bool("NEED_DX", dx.is_some())
        .f16(dtype == DType::F16)
        .subgroups(use_subgroups(ctx));
    let k = ctx.kernel(&CHANNEL_SCALE_F32_GATE_BWD, spec)?;
    let p = push_uz(Params::new(), &[bc, if vec4 { hw / 4 } else { hw }])?;
    let grid = ctx.grid_1d(bc as u64 * 256, 256)?;
    ctx.dispatch(&k, &[x, gate, dy, dx.unwrap_or(ctx.dummy()), dg], &p, grid)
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
    if out_dtype == DType::F16 && !ctx.caps().shader_f16 {
        return Err(GpuError::Unsupported("fdr_summary: F16 output requires shader-f16"));
    }
    let (hw, pixels, in_elems, out_elems) = fdr_summary_dims([b, reg_max, h, w], OP)?;
    let in_packed = in_dtype == DType::F16 && !ctx.caps().shader_f16;
    check_storage_buf_fit(ctx, box_logits, in_elems, in_dtype, in_packed, "fdr_summary box_logits")?;
    check_storage_buf_fit(ctx, out, out_elems, out_dtype, false, "fdr_summary out")?;
    if pixels == 0 {
        return Ok(());
    }
    check_u32_len(in_elems.max(out_elems), OP)?;

    let spec = spec_f16_flags(
        Spec::new().bool("IN_PACKED_HALF", in_packed),
        &[("IN_F16", in_dtype == DType::F16 && !in_packed), ("OUT_F16", out_dtype == DType::F16)],
    )
    .u32("R", if reg_max <= MAX_REG_MAX { reg_max as u32 } else { 0 });
    let k = ctx.kernel(&FDR_SUMMARY, spec)?;
    let p = fdr_summary_params(pixels, hw, reg_max)?;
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
    shape_error_if!(
        c_in == 0 || c_out == 0 || cap == 0,
        format!("{OP}: invalid dims c_in={c_in} c_out={c_out} cap={cap}")
    );
    shape_error_if!(b > 0 && hw == 0, format!("{OP}: hw must be > 0 when b={b}"));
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
    let p = push_uz(Params::new(), &[out_elems, c_in, c_out, hw, cap])?;
    let threads = if packed { out_elems.div_ceil(2) } else { out_elems };
    ctx.dispatch(&k, &binds, &p, ctx.grid_1d(threads as u64, 64)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::portable_wgsl;
    use crate::tests::{ctx, f16_round, raw_buf, read_dtype, read_pod, sg_guard, upload_dtype, upload_pod};
    use folo_core::rng::Rng;

    #[test]
    fn fdr_mhc_wgsl_is_portable_without_subgroups() {
        for (packed, vec4, f16) in [
            (false, false, false),
            (false, false, true),
            (false, true, false),
            (false, true, true),
            (true, false, false),
        ] {
            let sp = Spec::new().bool("VEC4", vec4).bool("PACKED_HALF", packed).f16(f16);
            let wgsl = portable_wgsl(&CHANNEL_SCALE_F32_GATE, sp);
            assert!(f16 || !wgsl.contains("enable f16"), "unexpected enable f16:\n{wgsl}");
        }
        for (in_packed, in_f16, out_f16) in
            [(false, false, false), (false, true, false), (false, true, true), (true, false, false)]
        {
            for r in [0u32, 16] {
                let sp = Spec::new().bool("IN_PACKED_HALF", in_packed);
                portable_wgsl(
                    &FDR_SUMMARY,
                    spec_f16_flags(sp, &[("IN_F16", in_f16), ("OUT_F16", out_f16)]).u32("R", r),
                );
            }
        }
        for (packed, f16) in [(false, false), (false, true), (true, false)] {
            for bm in 0u32..=2 {
                let sp = Spec::new()
                    .bool("PACKED_HALF", packed)
                    .u32("BASE_MODE", bm)
                    .bool("HAS_BIAS", true)
                    .f16(f16);
                let wgsl = portable_wgsl(&CONV1X1_SITES_ADD, sp);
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

    #[test]
    fn channel_scale_backward_matches_cpu_and_rejects_bad_buffers() {
        use crate::kernels::assert_close_slice;
        let Some(ctx) = ctx() else { return };
        let mut rng = Rng::seed(2928);
        let dtypes: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
        // Planes below, at and above one pass of the workgroup, vector and scalar, plus a folded grid.
        for dims @ [b, c, h, w] in
            [[2, 3, 40, 40], [1, 5, 3, 5], [3, 2, 1, 1], [2, 4, 16, 64], [1, 70_000, 1, 2]]
        {
            let (hw, n) = (h * w, b * c * h * w);
            let mut vals = |n: usize, a: f32| (0..n).map(|_| rng.uniform(-a, a)).collect::<Vec<f32>>();
            let (x, dy, g) = (vals(n, 2.0), vals(n, 1.0), vals(b * c, 1.9));
            for &dt in dtypes {
                let round = |v: &[f32]| if dt == DType::F16 { f16_round(v) } else { v.to_vec() };
                let (xr, dyr) = (round(&x), round(&dy));
                let want_dx: Vec<f32> = dyr.iter().enumerate().map(|(i, &d)| d * g[i / hw]).collect();
                let want_dg: Vec<f32> = (0..b * c)
                    .map(|i| {
                        (i * hw..(i + 1) * hw).map(|p| f64::from(xr[p]) * f64::from(dyr[p])).sum::<f64>()
                    })
                    .map(|v| v as f32)
                    .collect();
                let (xb, dyb, gb) =
                    (upload_dtype(&ctx, &x, dt), upload_dtype(&ctx, &dy, dt), upload_pod(&ctx, &g));
                let (dxb, dgb) = (ctx.alloc(dt.bytes(n)).unwrap(), ctx.alloc(4 * g.len() as u64).unwrap());
                let reads = [xb.raw(), gb.raw(), dyb.raw()];
                for (portable, need_dx) in [(false, true), (true, true), (true, false)] {
                    let _g = sg_guard(portable);
                    let dx = need_dx.then_some(dxb.raw());
                    channel_scale_f32_gate_bwd(&ctx, reads, dx, dgb.raw(), dims, dt).unwrap();
                    let tag = format!("{dims:?} {dt:?} portable={portable} dx={need_dx}");
                    assert_close_slice(
                        &read_pod(&ctx, dgb.raw(), g.len()),
                        &want_dg,
                        ..=3e-4,
                        &format!("dg {tag}"),
                    );
                    let tol = if dt == DType::F16 { 1e-3 } else { 1e-6 };
                    assert_close_slice(
                        &read_dtype(&ctx, dxb.raw(), n, dt),
                        &want_dx,
                        ..=tol,
                        &format!("dx {tag}"),
                    );
                }
                let bwd = |dx, dg, dims| channel_scale_f32_gate_bwd(&ctx, reads, dx, dg, dims, dt);
                assert!(bwd(Some(xb.raw()), dgb.raw(), dims).is_err(), "aliased dx");
                assert!(bwd(Some(dxb.raw()), gb.raw(), dims).is_err(), "aliased gate");
                assert!(bwd(Some(dxb.raw()), dgb.raw(), [b, c, h + 64, w + 64]).is_err(), "short input");
                assert!(bwd(Some(dxb.raw()), dgb.raw(), [0, c, h, w]).is_ok());
            }
        }
    }

    /// WebGPU binds storage in multiples of 4 bytes, which three `F16` elements are not.
    #[test]
    fn channel_scale_rejects_unaligned_and_aliased_buffers() {
        let Some(ctx) = ctx() else { return };
        let odd = raw_buf(ctx.wgpu_device(), 6, wgpu::BufferUsages::STORAGE);
        let [a, b, c, d] = [(); 4].map(|()| ctx.alloc(16).unwrap());
        let (a, b, c, d) = (a.raw(), b.raw(), c.raw(), d.raw());
        let dims = [1, 1, 1, 3];
        let fwd = |x, y| channel_scale_f32_gate(&ctx, x, b, y, dims, DType::F16);
        assert!(fwd(a, c).is_ok());
        for r in [fwd(&odd, c), fwd(a, &odd)] {
            assert!(r.unwrap_err().to_string().contains("multiple of 4"));
        }
        assert!(fwd(a, a).is_err() && fwd(a, b).is_err(), "aliased output");
        if ctx.caps().shader_f16 {
            let bwd = |x, dy, dx| channel_scale_f32_gate_bwd(&ctx, [x, b, dy], dx, d, dims, DType::F16);
            assert!(bwd(a, a, Some(c)).is_ok());
            for r in [bwd(&odd, a, None), bwd(a, &odd, None), bwd(a, a, Some(&odd))] {
                assert!(r.unwrap_err().to_string().contains("multiple of 4"));
            }
        }
    }

    #[test]
    fn gpu_channel_scale_fdr_summary_and_sites_add_match_cpu() {
        use crate::kernels::assert_close_slice;
        let Some(ctx) = ctx() else { return };
        let mut rng = Rng::seed(2026);

        // 1. channel_scale_f32_gate (VEC4 and non-VEC4, F32 + F16)
        for &(b, c, h, w) in &[(2usize, 8usize, 4usize, 4usize), (1, 5, 3, 5)] {
            let hw = h * w;
            let x: Vec<f32> = (0..b * c * hw).map(|_| rng.uniform(-2.0, 2.0)).collect();
            let g: Vec<f32> = (0..b * c).map(|_| rng.uniform(0.1, 1.9)).collect();
            let (xb, gb, yb) =
                (upload_pod(&ctx, &x), upload_pod(&ctx, &g), ctx.alloc((x.len() * 4) as u64).unwrap());
            channel_scale_f32_gate(&ctx, xb.raw(), gb.raw(), yb.raw(), [b, c, h, w], DType::F32).unwrap();
            let want: Vec<f32> = x.iter().enumerate().map(|(i, &v)| v * g[i / hw]).collect();
            assert_close_slice(&read_pod(&ctx, yb.raw(), x.len()), &want, ..1e-6, "scale f32");
            let x16 = f16_round(&x);
            let (x16b, y16b) =
                (upload_dtype(&ctx, &x, DType::F16), ctx.alloc(DType::F16.bytes(x.len())).unwrap());
            channel_scale_f32_gate(&ctx, x16b.raw(), gb.raw(), y16b.raw(), [b, c, h, w], DType::F16).unwrap();
            let want16: Vec<f32> =
                x16.iter().enumerate().map(|(i, &v)| half::f16::from_f32(v * g[i / hw]).to_f32()).collect();
            assert_close_slice(
                &read_dtype(&ctx, y16b.raw(), x.len(), DType::F16),
                &want16,
                ..=1e-3,
                "scale f16",
            );
        }

        // 2. fdr_summary (normal + extreme logits + reg_max=16 & reg_max=36 dynamic, F32 & F16)
        for &(b, rm, h, w) in &[(2usize, 16usize, 4usize, 5usize), (1, 4, 2, 2), (1, 36, 2, 2)] {
            let hw = h * w;
            let mut logits: Vec<f32> = (0..b * 4 * rm * hw).map(|_| rng.uniform(-6.0, 6.0)).collect();
            if rm == 4 {
                (logits[hw], logits[4 * hw], logits[5 * hw]) = (f32::NEG_INFINITY, 500.0, -500.0);
            }
            let want = fdr_summary_cpu_ref(&logits, b, rm, hw);
            let (lb, ob) = (upload_pod(&ctx, &logits), ctx.alloc((b * 8 * hw * 4) as u64).unwrap());
            fdr_summary(&ctx, lb.raw(), ob.raw(), [b, rm, h, w], DType::F32, DType::F32).unwrap();
            let got: Vec<f32> = read_pod(&ctx, ob.raw(), b * 8 * hw);
            for (i, (&gv, &wv)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (gv.is_nan() && wv.is_nan()) || (gv - wv).abs() <= 1e-5,
                    "fdr_summary rm={rm} i={i}: got {gv} want {wv}"
                );
            }
            if rm == 16 {
                let want16 = fdr_summary_cpu_ref(&f16_round(&logits), b, rm, hw);
                let l16b = upload_dtype(&ctx, &logits, DType::F16);
                let o32b = ctx.alloc((b * 8 * hw * 4) as u64).unwrap();
                fdr_summary(&ctx, l16b.raw(), o32b.raw(), [b, rm, h, w], DType::F16, DType::F32).unwrap();
                assert_close_slice(&read_pod(&ctx, o32b.raw(), b * 8 * hw), &want16, ..=1e-5, "fdr f16->f32");
                if ctx.caps().shader_f16 {
                    let o16b = ctx.alloc(DType::F16.bytes(b * 8 * hw)).unwrap();
                    fdr_summary(&ctx, l16b.raw(), o16b.raw(), [b, rm, h, w], DType::F16, DType::F16).unwrap();
                    let got16 = read_dtype(&ctx, o16b.raw(), b * 8 * hw, DType::F16);
                    assert_close_slice(&got16, &want16, ..=2e-3, "fdr f16->f16");
                }
            }
        }

        // 3. conv1x1_sites_add (Map residual, None residual, Sites residual, F32 + F16)
        let (b, ci, co, h, w, cap) = (2usize, 32usize, 64usize, 4usize, 4usize, 8usize);
        let hw = h * w;
        let mut rv = |n, lo, hi| (0..n).map(|_| rng.uniform(lo, hi)).collect::<Vec<f32>>();
        let (x, wt, bi, base_map, base_sites) = (
            rv(b * ci * hw, -1.0, 1.0),
            rv(co * ci, -0.5, 0.5),
            rv(co, -0.2, 0.2),
            rv(b * co * hw, -1.0, 1.0),
            rv(b * co * cap, -1.0, 1.0),
        );
        let mut sites = vec![0u32; b * (1 + cap)];
        sites[..4].copy_from_slice(&[3, 0, 7, 15]);
        sites[1 + cap..4 + cap].copy_from_slice(&[2, 4, 11]);
        let (xb, wb, bb, mb, bsb, sb) = (
            upload_pod(&ctx, &x),
            upload_pod(&ctx, &wt),
            upload_pod(&ctx, &bi),
            upload_pod(&ctx, &base_map),
            upload_pod(&ctx, &base_sites),
            upload_pod(&ctx, &sites),
        );
        let yb = ctx.alloc((b * co * cap * 4) as u64).unwrap();
        let check_sites = |got: &[f32], mode: SitesBaseMode, tol: f32, tag: &str| {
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
                            (g - want).abs() < tol,
                            "sites_add {tag} img={img} oc={oc} s={s}: {g} != {want}"
                        );
                    }
                }
            }
        };
        let run_sites = |ins: [&wgpu::Buffer; 3], base_opt, mode, y_b, dims, dt| {
            conv1x1_sites_add(&ctx, ins[0], ins[1], Some(ins[2]), base_opt, mode, sb.raw(), y_b, dims, dt)
        };
        let dims = [b, ci, co, hw, cap];
        let f32_ins = [xb.raw(), wb.raw(), bb.raw()];
        for (mode, base_opt) in [
            (SitesBaseMode::Map, Some(mb.raw())),
            (SitesBaseMode::None, None),
            (SitesBaseMode::Sites, Some(bsb.raw())),
        ] {
            run_sites(f32_ins, base_opt, mode, yb.raw(), dims, DType::F32).unwrap();
            check_sites(&read_pod(&ctx, yb.raw(), b * co * cap), mode, 1e-4, &format!("{mode:?}"));
        }
        let (x16b, w16b, b16b, m16b, y16b) = (
            upload_dtype(&ctx, &x, DType::F16),
            upload_dtype(&ctx, &wt, DType::F16),
            upload_dtype(&ctx, &bi, DType::F16),
            upload_dtype(&ctx, &base_map, DType::F16),
            ctx.alloc(DType::F16.bytes(b * co * cap)).unwrap(),
        );
        let f16_ins = [x16b.raw(), w16b.raw(), b16b.raw()];
        run_sites(f16_ins, Some(m16b.raw()), SitesBaseMode::Map, y16b.raw(), dims, DType::F16).unwrap();
        check_sites(&read_dtype(&ctx, y16b.raw(), b * co * cap, DType::F16), SitesBaseMode::Map, 2e-2, "f16");
        assert!(
            run_sites(f32_ins, None, SitesBaseMode::None, yb.raw(), [1, ci, co, 0, cap], DType::F32).is_err()
        );
    }

    #[test]
    fn detection_wgsl_avoids_const_eval_nan_bitcast() {
        use crate::kernels::assert_no_const_nonfinite;
        // Chrome Dawn/Tint rejects const-evaluated non-finite `bitcast<f32>(...)` per WGSL §15.7;
        // `f32`/`u32` detection and DFL-stats shaders store raw `0x7fc00000u` sentinels directly while
        // `f16` `fdr_summary` materializes quiet NaN at runtime via `qnan_f()` under non-finite guards.
        let common = include_str!("../../shaders/detect_common.wgsl");
        assert!(common.contains("fn qnan_f()"), "detect_common.wgsl must define qnan_f()");
        assert_no_const_nonfinite(common, "detect_common.wgsl");
        let emit_box = super::super::detect_dfl_emit_wgsl(&Spec::new().u32("R", 16), "BOX");
        let emit_raw = super::super::detect_dfl_emit_wgsl(&Spec::new().u32("R", 0), "RAW");
        for (name, src) in [
            ("detect.wgsl+emit", format!("{}{emit_box}", include_str!("../../shaders/detect.wgsl"))),
            (
                "sites_decode.wgsl+emit",
                format!("{}{emit_raw}", include_str!("../../shaders/sites_decode.wgsl")),
            ),
            ("dfl_stats.wgsl", include_str!("../../shaders/dfl_stats.wgsl").to_string()),
        ] {
            assert_no_const_nonfinite(&src, name);
            assert!(src.contains("0x7fc00000u"), "{name} should store raw u32 NaN sentinel");
            assert!(!src.contains("qnan_f()"), "{name} should avoid NaN float arithmetic");
        }
        let fdr_f32 = gen_fdr_summary(&Spec::new().u32("R", 16));
        assert_no_const_nonfinite(&fdr_f32, "fdr_summary(f32)");
        let fdr_f32_main = fdr_f32.split("fn main(").nth(1).expect("fdr_summary(f32) main");
        assert!(fdr_f32_main.contains("0x7fc00000u"), "fdr_summary(f32) should store raw u32 NaN sentinel");
        assert!(!fdr_f32_main.contains("qnan_f()"), "fdr_summary(f32) should avoid NaN float arithmetic");
        let fdr_f16 = gen_fdr_summary(&Spec::new().f16(true).bool("OUT_F16", true).u32("R", 16));
        assert_no_const_nonfinite(&fdr_f16, "fdr_summary(f16)");
        assert!(
            !fdr_f16.contains("let nan_f ="),
            "fdr_summary(f16) must guard qnan_f() behind non-finite checks"
        );
    }
}
