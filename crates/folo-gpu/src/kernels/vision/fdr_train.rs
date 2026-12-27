//! Fused differentiable GPU training kernels for FOLO v2 `LoopedFdrHead`:
//! - `fdr_summary_bwd`: analytical single-pass backward for `fdr_summary` (`[B, 4·reg_max, H, W]`
//!   logits + `[B, 8, H, W]` upstream grad -> `[B, 4·reg_max, H, W]` `d_box`), matching `fdr_summary_ref`
//!   across `F32`/`F16`, register-cached `R <= 32` + dynamic `R == 0` fallback, and exact `NaN`/`Inf`
//!   propagation (3 storage buffers, zero subgroups, WebGPU-portable).
//! - `fdr_film_silu_fwd`: single-dispatch fused `Y = cast(silu(f32(H) * (1 + tanh(G)) + BIAS))`
//!   with independent `F32`/`F16` dtypes for `H`, `G`, `BIAS` and `VEC4` when `hw % 4 == 0`
//!   (4 storage buffers, zero subgroups, WebGPU-portable).
//! - `fdr_film_silu_bwd_dx_part` & `fdr_film_silu_bwd_reduce`: single-read fused backward computing
//!   `DH` and deterministic atomic-free per-channel partial reductions (`PART [C, n_tiles]`) using
//!   32-wide subgroups with a portable shared-memory tree fallback, then reducing `PART` into `DG`
//!   (with `sech^2(G)`) and `DB` in their respective native dtypes.

use std::fmt::Write as _;

use super::fdr_mhc::{
    check_storage_buf_fit, check_u32_len, emit_fdr_summary_body, fdr_summary_dims, fdr_summary_params,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::detect::{MAX_REG_MAX, common_prelude};
use crate::kernels::{
    WGSL_MAIN_1D, check_dtypes, check_storage_slots, emit_binds, prod, push_uz, scalar_io, spec_f16_flags,
    typed_io, use_subgroups, wg256_entry, wg256_reduce_sums,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

/// Maximum per-channel tiles for `fdr_film_silu_bwd_dx_part` partial reductions.
pub(crate) const FILM_BWD_MAX_TILES: usize = 256;

/// Target spatial/batch vector units processed per workgroup in `fdr_film_silu_bwd_dx_part`.
const FILM_BWD_CHUNK_TARGET: usize = 1024;

/// Kernel definition for `fdr_summary_bwd`.
pub(super) static FDR_SUMMARY_BWD: KernelDef =
    KernelDef::generated("fdr_summary_bwd", &[R, R, RW], gen_fdr_summary_bwd);

/// Kernel definition for `fdr_film_silu_fwd`.
pub(super) static FDR_FILM_SILU_FWD: KernelDef =
    KernelDef::generated("fdr_film_silu_fwd", &[R, R, R, RW], gen_fdr_film_silu_fwd);

/// Kernel definition for `fdr_film_silu_bwd_dx_part`.
pub(super) static FDR_FILM_SILU_BWD_DX_PART: KernelDef =
    KernelDef::generated("fdr_film_silu_bwd_dx_part", &[R, R, R, R, RW, RW], gen_fdr_film_silu_bwd_dx_part);

/// Kernel definition for `fdr_film_silu_bwd_reduce`.
pub(super) static FDR_FILM_SILU_BWD_REDUCE: KernelDef =
    KernelDef::generated("fdr_film_silu_bwd_reduce", &[R, R, RW, RW], gen_fdr_film_silu_bwd_reduce);

/// Number of deterministic partial-reduction tiles per channel for `m_units = b * plane_units`.
#[inline]
pub(crate) fn film_bwd_tiles(m_units: usize) -> usize {
    m_units.div_ceil(FILM_BWD_CHUNK_TARGET).clamp(1, FILM_BWD_MAX_TILES)
}

const TANH_SAFE_HELPER: &str = "\
fn tanh_safe(x: f32) -> f32 {\n\
  if ((bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u) { return x; }\n\
  if (abs(x) >= 20.0) { return select(-1.0, 1.0, x >= 0.0); }\n\
  return tanh(clamp(x, -20.0, 20.0));\n\
}\n";

fn film_vec_lits(vec4: bool) -> (&'static str, &'static str, &'static str) {
    if vec4 { ("vec4<f32>", "vec4<f32>(1.0)", "vec4<f32>(0.0)") } else { ("f32", "1.0", "0.0") }
}

fn silu_fwd_helper(vec4: bool) -> String {
    let (ty, one, zero) = film_vec_lits(vec4);
    format!(
        "fn film_silu(x: {ty}) -> {ty} {{\n\
           let e = exp(-abs(x)); let r = {one} / ({one} + e);\n\
           return select(x * e, x, x >= {zero}) * r;\n}}\n"
    )
}

fn silu_bwd_helpers(vec4: bool) -> String {
    let (ty, one, zero) = film_vec_lits(vec4);
    let (uty, n20, p20, mask, vsum_body) = if vec4 {
        (
            "vec4<u32>",
            "vec4<f32>(-20.0)",
            "vec4<f32>(20.0)",
            "vec4<u32>(0x7f800000u)",
            "(v.x + v.y) + (v.z + v.w)",
        )
    } else {
        ("u32", "-20.0", "20.0", "0x7f800000u", "v")
    };
    format!(
        "fn film_dsilu(u: {ty}) -> {ty} {{\n\
           let e = exp(-abs(u)); let r = {one} / ({one} + e);\n\
           let s = select(e * r, r, u >= {zero}); let raw = s + u * (e * r * r);\n\
           let fin = (bitcast<{uty}>(u) & {mask}) != {mask};\n\
           let cl = select(select(raw, {zero}, u < {n20}), {one}, u > {p20});\n\
           return select(raw, cl, fin);\n}}\n\
         fn vsum(v: {ty}) -> f32 {{ return {vsum_body}; }}\n"
    )
}

fn film_1d_main(vec4: bool, tail: &str) -> String {
    let bias_v = if vec4 { "vec4<f32>(bias_s)" } else { "bias_s" };
    format!(
        "{WGSL_MAIN_1D}\
           let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
           let c = (i / pu(1u)) % pu(2u);\n\
           let scale = 1.0 + tanh_safe(ld_g(G[c])); let bias_s = ld_b(BIAS[c]);\n\
           let u = ld_h(H[i]) * scale + {bias_v};\n\
           {tail}\n}}\n"
    )
}

// ---------------------------------------------------------------------------
// 1. Differentiable fdr_summary backward
// ---------------------------------------------------------------------------

fn gen_fdr_summary_bwd(spec: &Spec) -> String {
    let in_f16 = spec.is_f16() && spec.get_bool("IN_F16");
    let grad_f16 = spec.is_f16() && spec.get_bool("GRAD_F16");
    let r_cap = spec.get_u32("R", 0).min(MAX_REG_MAX as u32);
    let cache_v = r_cap >= 2;
    let cache_ev = (2..=16).contains(&r_cap);

    let pass3 = if cache_ev {
        "      let e = ev[k]; var grad = 0.0;\n\
         \x20     if (e > 0.0) { grad = (e * inv_z) * (gd * (f32(k) * inv_rm1 - dist_norm) + ge_s * (mean_u - v[k])); }\n"
            .to_string()
    } else {
        let u_expr = if cache_v { "v[k]" } else { "load_box(base + k * hw) - m" };
        format!(
            "      let u = {u_expr}; var grad = 0.0;\n\
             \x20     if (u > -103.0) {{ let e = fexp(u); if (e > 0.0) {{ grad = (e * inv_z) * (gd * (f32(k) * inv_rm1 - dist_norm) + ge_s * (mean_u - u)); }} }}\n"
        )
    };
    let on_nan =
        "      let qn = st_dx(qnan_f()); for (var k = 0u; k < rm; k++) { D_BOX[base + k * hw] = qn; }\n";
    let pre_max = format!(
        "    let gd = ld_grad(GRAD_OUT[(b * 8u + side) * hw + p]);\n\
         \x20   let ge = ld_grad(GRAD_OUT[(b * 8u + 4u + side) * hw + p]);\n\
         \x20   if (!is_finite_f(gd) || !is_finite_f(ge)) {{\n{on_nan}      continue;\n    }}\n"
    );
    let epilogue = format!(
        "    let mean_u = su * inv_z; let ge_s = ge * inv_log_r;\n\
         \x20   for (var k = 0u; k < rm; k++) {{\n{pass3}      D_BOX[base + k * hw] = st_dx(grad);\n    }}\n"
    );
    format!(
        "{}{}{}{}fn load_box(idx: u32) -> f32 {{ return ld_box(BOX[idx]); }}\n{}",
        common_prelude(""),
        scalar_io("BX", "ld_box", Some("st_dx"), in_f16),
        scalar_io("GR", "ld_grad", None, grad_f16),
        emit_binds(&[("BOX", "BX"), ("GRAD_OUT", "GR")], &[("D_BOX", "BX")]),
        emit_fdr_summary_body(r_cap, true, cache_ev, &pre_max, on_nan, &epilogue),
    )
}

/// Analytical single-pass backward for `fdr_summary`: computes `d_box [B, 4·reg_max, H, W]`
/// (in `box_dtype`) from `box_logits [B, 4·reg_max, H, W]` and `grad_out [B, 8, H, W]` (`grad_dtype`).
#[allow(clippy::too_many_arguments)]
pub fn fdr_summary_bwd(
    ctx: &GpuContext,
    box_logits: &wgpu::Buffer,
    grad_out: &wgpu::Buffer,
    d_box: &wgpu::Buffer,
    [b, reg_max, h, w]: [usize; 4],
    box_dtype: DType,
    grad_dtype: DType,
) -> Result<()> {
    const OP: &str = "fdr_summary_bwd";
    check_storage_slots(ctx, 3, OP)?;
    check_dtypes(ctx, &[box_dtype, grad_dtype], OP)?;
    let (hw, pixels, in_elems, out_elems) = fdr_summary_dims([b, reg_max, h, w], OP)?;
    check_storage_buf_fit(ctx, box_logits, in_elems, box_dtype, false, "fdr_summary_bwd box_logits")?;
    check_storage_buf_fit(ctx, grad_out, out_elems, grad_dtype, false, "fdr_summary_bwd grad_out")?;
    check_storage_buf_fit(ctx, d_box, in_elems, box_dtype, false, "fdr_summary_bwd d_box")?;
    if pixels == 0 {
        return Ok(());
    }
    check_u32_len(in_elems.max(out_elems), OP)?;

    let spec = spec_f16_flags(
        Spec::new(),
        &[("IN_F16", box_dtype == DType::F16), ("GRAD_F16", grad_dtype == DType::F16)],
    )
    .u32("R", if reg_max <= MAX_REG_MAX { reg_max as u32 } else { 0 });
    let k = ctx.kernel(&FDR_SUMMARY_BWD, spec)?;
    let p = fdr_summary_params(pixels, hw, reg_max)?;
    ctx.dispatch(&k, &[box_logits, grad_out, d_box], &p, ctx.grid_1d(pixels as u64, 256)?)
}

// ---------------------------------------------------------------------------
// 2. Differentiable FdrStepFilm (`fdr_film_silu`) forward & backward
// ---------------------------------------------------------------------------

fn film_common_io(spec: &Spec, vec4: bool, h_st: Option<&str>, with_dy: bool) -> String {
    let f16 = spec.is_f16();
    let mut s = typed_io("HE", "ld_h", h_st, f16 && spec.get_bool("H_F16"), vec4);
    if with_dy {
        s.push_str(&typed_io("DYE", "ld_dy", None, f16 && spec.get_bool("DY_F16"), vec4));
    }
    s.push_str(&scalar_io("GE", "ld_g", None, f16 && spec.get_bool("G_F16")));
    s.push_str(&scalar_io("BE", "ld_b", None, f16 && spec.get_bool("B_F16")));
    s
}

fn gen_fdr_film_silu_fwd(spec: &Spec) -> String {
    let vec4 = spec.get_bool("VEC4");
    let binds = emit_binds(&[("H", "HE"), ("G", "GE"), ("BIAS", "BE")], &[("Y", "HE")]);
    format!(
        "{}{TANH_SAFE_HELPER}{}{binds}{}",
        film_common_io(spec, vec4, Some("st_h"), false),
        silu_fwd_helper(vec4),
        film_1d_main(vec4, "Y[i] = st_h(film_silu(u));"),
    )
}

fn gen_fdr_film_silu_bwd_dx_part(spec: &Spec) -> String {
    let (vec4, need_dh, need_param) =
        (spec.get_bool("VEC4"), spec.get_bool("NEED_DH"), spec.get_bool("NEED_PARAM"));
    let sg = need_param && spec.is_subgroups();
    let io = film_common_io(spec, vec4, need_dh.then_some("st_h"), true);
    let binds = emit_binds(
        &[("H", "HE"), ("DY", "DYE"), ("G", "GE"), ("BIAS", "BE")],
        &[("DH", "HE"), ("PART", "vec2<f32>")],
    );
    let bias_v = if vec4 { "vec4<f32>(bias_s)" } else { "bias_s" };

    if !need_param {
        return format!(
            "{io}{TANH_SAFE_HELPER}{}{binds}{}",
            silu_bwd_helpers(vec4),
            film_1d_main(vec4, "let du = ld_dy(DY[i]) * film_dsilu(u);\n  DH[i] = st_h(du * scale);"),
        );
    }

    let sh = crate::kernels::wgsl_sh_decls(&["sh_g", "sh_b"], "f32", if sg { 8 } else { 256 });
    let dh_store = if need_dh { "      DH[idx] = st_h(du * scale);\n" } else { "" };
    let reduce = wg256_reduce_sums(sg, &[("acc_g", "sh_g"), ("acc_b", "sh_b")], Some("valid"), |v| {
        format!("        PART[wg_id] = vec2<f32>({}, {});\n", v[0], v[1])
    });

    format!(
        "{io}{TANH_SAFE_HELPER}{}{binds}{sh}\
         fn film_bwd_part_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
           let wg_id = wid.y * nwg.x + wid.x;\n\
           let c_dim = pu(0u); let plane_u = pu(1u); let m_units = pu(2u); let n_tiles = pu(3u); let chunk = pu(4u);\n\
           let c = wg_id / n_tiles; let tile = wg_id - c * n_tiles; let valid = c < c_dim;\n\
           var acc_g = 0.0; var acc_b = 0.0;\n\
           if (valid) {{\n\
             let scale = 1.0 + tanh_safe(ld_g(G[c])); let bias_s = ld_b(BIAS[c]);\n\
             let start = tile * chunk; let end = min(start + chunk, m_units);\n\
             for (var e = start + lid; e < end; e += 256u) {{\n\
               let bi = e / plane_u; let p = e - bi * plane_u; let idx = (bi * c_dim + c) * plane_u + p;\n\
               let x = ld_h(H[idx]); let u = x * scale + {bias_v}; let du = ld_dy(DY[idx]) * film_dsilu(u);\n\
         {dh_store}\
               acc_g += vsum(du * x); acc_b += vsum(du);\n\
             }}\n\
           }}\n\
         {reduce}\
         }}{}",
        silu_bwd_helpers(vec4),
        wg256_entry("film_bwd_part_run", sg),
    )
}

fn gen_fdr_film_silu_bwd_reduce(spec: &Spec) -> String {
    let f16 = spec.is_f16();
    let g_f16 = f16 && spec.get_bool("G_F16");
    let b_f16 = f16 && spec.get_bool("B_F16");
    let need_dg = spec.get_bool("NEED_DG");
    let need_db = spec.get_bool("NEED_DB");
    let sg = spec.is_subgroups();
    let sh_n = if sg { 8 } else { 256 };

    let g_io = scalar_io("GE", "ld_g", need_dg.then_some("st_g"), g_f16);
    let b_io = scalar_io("BE", "ld_b", need_db.then_some("st_b"), b_f16);
    let binds = emit_binds(&[("PART", "vec2<f32>"), ("G", "GE")], &[("DG", "GE"), ("DB", "BE")]);

    let mut active = Vec::with_capacity(2);
    if need_dg {
        active.push(("acc_g", "sh_g"));
    }
    if need_db {
        active.push(("acc_b", "sh_b"));
    }
    let sh_names: Vec<&str> = active.iter().map(|&(_, sh)| sh).collect();
    let sh_decls = crate::kernels::wgsl_sh_decls(&sh_names, "f32", sh_n);
    let reduce = wg256_reduce_sums(sg, &active, Some("valid"), |vals| {
        let mut s = String::new();
        let mut vi = 0usize;
        if need_dg {
            let _ = writeln!(
                s,
                "        let tg = tanh_safe(ld_g(G[c]));\n        DG[c] = st_g(({}) * (1.0 - tg * tg));",
                vals[vi]
            );
            vi += 1;
        }
        if need_db {
            let _ = writeln!(s, "        DB[c] = st_b({});", vals[vi]);
        }
        s
    });
    let accum_g = if need_dg { " acc_g += p.x;" } else { "" };
    let accum_b = if need_db { " acc_b += p.y;" } else { "" };

    format!(
        "{g_io}{b_io}{TANH_SAFE_HELPER}{binds}{sh_decls}\
         fn film_bwd_red_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
           let c = wid.y * nwg.x + wid.x;\n\
           let valid = c < pu(0u);\n\
           let n_tiles = pu(1u);\n\
           var acc_g = 0.0;\n\
           var acc_b = 0.0;\n\
           if (valid) {{\n\
             let base = c * n_tiles;\n\
             for (var t = lid; t < n_tiles; t += 256u) {{ let p = PART[base + t];{accum_g}{accum_b} }}\n\
           }}\n\
         {reduce}\
         }}{}",
        wg256_entry("film_bwd_red_run", sg),
    )
}

/// Single-dispatch fused `FdrStepFilm` forward: `Y = cast(silu(f32(H) * (1 + tanh(G)) + BIAS))`
/// for dense NCHW `H [B, C, HH, WW]` and 1-D `[C]` parameters `step_gamma`, `bias`.
#[allow(clippy::too_many_arguments)]
pub fn fdr_film_silu_fwd(
    ctx: &GpuContext,
    h: &wgpu::Buffer,
    step_gamma: &wgpu::Buffer,
    bias: &wgpu::Buffer,
    y: &wgpu::Buffer,
    [b, c, hh, ww]: [usize; 4],
    [h_dt, g_dt, b_dt]: [DType; 3],
) -> Result<()> {
    const OP: &str = "fdr_film_silu_fwd";
    check_storage_slots(ctx, 4, OP)?;
    check_dtypes(ctx, &[h_dt, g_dt, b_dt], OP)?;
    let hw = prod(&[hh, ww])?;
    let total = prod(&[b, c, hw])?;
    check_storage_buf_fit(ctx, h, total, h_dt, false, "fdr_film_silu_fwd h")?;
    check_storage_buf_fit(ctx, step_gamma, c, g_dt, false, "fdr_film_silu_fwd step_gamma")?;
    check_storage_buf_fit(ctx, bias, c, b_dt, false, "fdr_film_silu_fwd bias")?;
    check_storage_buf_fit(ctx, y, total, h_dt, false, "fdr_film_silu_fwd y")?;
    if total == 0 {
        return Ok(());
    }
    check_u32_len(total, OP)?;

    let vec4 = hw.is_multiple_of(4);
    let plane_u = if vec4 { hw / 4 } else { hw };
    let total_u = prod(&[b, c, plane_u])?;
    let spec = spec_f16_flags(
        Spec::new().bool("VEC4", vec4),
        &[("H_F16", h_dt == DType::F16), ("G_F16", g_dt == DType::F16), ("B_F16", b_dt == DType::F16)],
    );
    let k = ctx.kernel(&FDR_FILM_SILU_FWD, spec)?;
    let p = push_uz(Params::new(), &[total_u, plane_u, c])?;
    ctx.dispatch(&k, &[h, step_gamma, bias, y], &p, ctx.grid_1d(total_u as u64, 256)?)
}

/// Fused backward for `FdrStepFilm`: computes any requested subset of `(dh, d_step_gamma, d_bias)`
/// in a single read of `(h, dy)` with deterministic atomic-free per-channel partial reductions.
#[allow(clippy::too_many_arguments)]
pub fn fdr_film_silu_bwd(
    ctx: &GpuContext,
    h: &wgpu::Buffer,
    dy: &wgpu::Buffer,
    step_gamma: &wgpu::Buffer,
    bias: &wgpu::Buffer,
    dh: Option<&wgpu::Buffer>,
    dg: Option<&wgpu::Buffer>,
    db: Option<&wgpu::Buffer>,
    [b, c, hh, ww]: [usize; 4],
    [h_dt, dy_dt, g_dt, b_dt]: [DType; 4],
) -> Result<()> {
    const OP: &str = "fdr_film_silu_bwd";
    let (need_dh, need_dg, need_db) = (dh.is_some(), dg.is_some(), db.is_some());
    let need_param = need_dg || need_db;
    check_storage_slots(ctx, 6, OP)?;
    check_dtypes(ctx, &[h_dt, dy_dt, g_dt, b_dt], OP)?;
    let hw = prod(&[hh, ww])?;
    let total = prod(&[b, c, hw])?;
    check_storage_buf_fit(ctx, h, total, h_dt, false, "fdr_film_silu_bwd h")?;
    check_storage_buf_fit(ctx, dy, total, dy_dt, false, "fdr_film_silu_bwd dy")?;
    check_storage_buf_fit(ctx, step_gamma, c, g_dt, false, "fdr_film_silu_bwd step_gamma")?;
    check_storage_buf_fit(ctx, bias, c, b_dt, false, "fdr_film_silu_bwd bias")?;
    for (opt, elems, dt, label) in [
        (dh, total, h_dt, "fdr_film_silu_bwd dh"),
        (dg, c, g_dt, "fdr_film_silu_bwd dg"),
        (db, c, b_dt, "fdr_film_silu_bwd db"),
    ] {
        if let Some(buf) = opt {
            check_storage_buf_fit(ctx, buf, elems, dt, false, label)?;
        }
    }
    if (!need_dh && !need_param) || c == 0 {
        return Ok(());
    }
    check_u32_len(total.max(c), OP)?;

    let (h_f16, dy_f16, g_f16, b_f16) =
        (h_dt == DType::F16, dy_dt == DType::F16, g_dt == DType::F16, b_dt == DType::F16);
    let sg = use_subgroups(ctx);
    let d = ctx.dummy();
    let dispatch_reduce = |part_raw: &wgpu::Buffer, n_tiles: usize| -> Result<()> {
        let spec = spec_f16_flags(Spec::new(), &[("G_F16", g_f16), ("B_F16", b_f16)])
            .bool("NEED_DG", need_dg)
            .bool("NEED_DB", need_db)
            .subgroups(sg);
        let k = ctx.kernel(&FDR_FILM_SILU_BWD_REDUCE, spec)?;
        let p = push_uz(Params::new(), &[c, n_tiles])?;
        ctx.dispatch(
            &k,
            &[part_raw, step_gamma, dg.unwrap_or(d), db.unwrap_or(d)],
            &p,
            ctx.grid_1d(c as u64 * 256, 256)?,
        )
    };

    if total == 0 {
        if need_param {
            let part = ctx.alloc(8)?;
            dispatch_reduce(part.raw(), 0)?;
        }
        return Ok(());
    }

    let vec4 = hw.is_multiple_of(4);
    let plane_u = if vec4 { hw / 4 } else { hw };
    let total_u = prod(&[b, c, plane_u])?;
    let base_part_spec = spec_f16_flags(
        Spec::new().bool("VEC4", vec4),
        &[("H_F16", h_f16), ("DY_F16", dy_f16), ("G_F16", g_f16), ("B_F16", b_f16)],
    )
    .bool("NEED_DH", need_dh)
    .bool("NEED_PARAM", need_param);

    if !need_param {
        let k = ctx.kernel(&FDR_FILM_SILU_BWD_DX_PART, base_part_spec)?;
        let p = push_uz(Params::new(), &[total_u, plane_u, c])?;
        return ctx.dispatch(
            &k,
            &[h, dy, step_gamma, bias, dh.expect("need_dh"), d],
            &p,
            ctx.grid_1d(total_u as u64, 256)?,
        );
    }

    let m_units = prod(&[b, plane_u])?;
    let n_tiles = film_bwd_tiles(m_units);
    let chunk = m_units.div_ceil(n_tiles);
    let total_wgs = prod(&[c, n_tiles])?;
    check_u32_len(total_wgs, OP)?;
    let part_bytes = (total_wgs as u64)
        .checked_mul(8)
        .ok_or_else(|| GpuError::Limit(format!("{OP}: partials buffer bytes overflow")))?;
    let limit = ctx.caps().max_storage_buffer_binding_size;
    let check_part_lim = |sz: u64| {
        (sz <= limit).then_some(()).ok_or_else(|| {
            GpuError::Limit(format!(
                "{OP}: partials buffer size {sz} exceeds max_storage_buffer_binding_size {limit}"
            ))
        })
    };
    check_part_lim(part_bytes)?;
    let part = ctx.alloc(part_bytes.max(8))?;
    check_part_lim(part.raw().size())?;

    let k_part = ctx.kernel(&FDR_FILM_SILU_BWD_DX_PART, base_part_spec.subgroups(sg))?;
    let p_part = push_uz(Params::new(), &[c, plane_u, m_units, n_tiles, chunk])?;
    ctx.dispatch(
        &k_part,
        &[h, dy, step_gamma, bias, dh.unwrap_or(d), part.raw()],
        &p_part,
        ctx.grid_1d(total_wgs as u64 * 256, 256)?,
    )?;
    dispatch_reduce(part.raw(), n_tiles)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{portable_wgsl, render};
    use crate::tests::{ctx, read_pod, sg_guard, upload_pod};
    use folo_core::rng::Rng;

    #[test]
    fn fdr_train_wgsl_portability_and_specialization() {
        for (in_f16, grad_f16) in [(false, false), (true, false), (false, true), (true, true)] {
            for &r in &[0u32, 4, 16, 24, 32] {
                let s =
                    spec_f16_flags(Spec::new(), &[("IN_F16", in_f16), ("GRAD_F16", grad_f16)]).u32("R", r);
                let src = portable_wgsl(&FDR_SUMMARY_BWD, s);
                assert!(!src.contains("workgroupBarrier"), "unexpected barrier:\n{src}");
                assert_eq!(src.contains("enable f16"), in_f16 || grad_f16);
            }
        }
        for &vec4 in &[false, true] {
            for (h_f16, g_f16, b_f16) in [(false, false, false), (true, false, false), (true, true, true)] {
                let s = spec_f16_flags(
                    Spec::new().bool("VEC4", vec4),
                    &[("H_F16", h_f16), ("G_F16", g_f16), ("B_F16", b_f16)],
                );
                let fwd = portable_wgsl(&FDR_FILM_SILU_FWD, s);
                assert!(!fwd.contains("workgroupBarrier"), "unexpected barrier in fwd:\n{fwd}");
                assert_eq!(fwd.contains("enable f16"), h_f16 || g_f16 || b_f16);

                for &(need_dh, need_param, sg) in
                    &[(true, false, false), (true, true, false), (true, true, true), (false, true, false)]
                {
                    let sb = spec_f16_flags(
                        Spec::new().bool("VEC4", vec4),
                        &[("H_F16", h_f16), ("DY_F16", h_f16), ("G_F16", g_f16), ("B_F16", b_f16)],
                    )
                    .bool("NEED_DH", need_dh)
                    .bool("NEED_PARAM", need_param)
                    .subgroups(sg);
                    let bwd = render(&FDR_FILM_SILU_BWD_DX_PART, &sb);
                    assert_eq!(bwd.contains("subgroup"), sg, "subgroup mismatch in dx_part:\n{bwd}");
                    assert_eq!(bwd.contains("workgroupBarrier"), need_param);
                }
            }
        }
        for &(need_dg, need_db, sg, g_f16, b_f16) in &[
            (true, true, false, false, false),
            (true, true, true, true, false),
            (true, false, false, false, false),
            (false, true, true, false, true),
        ] {
            let sr = spec_f16_flags(Spec::new(), &[("G_F16", g_f16), ("B_F16", b_f16)])
                .bool("NEED_DG", need_dg)
                .bool("NEED_DB", need_db)
                .subgroups(sg);
            let red = render(&FDR_FILM_SILU_BWD_REDUCE, &sr);
            assert_eq!(red.contains("subgroup"), sg, "subgroup mismatch in reduce:\n{red}");
            assert_eq!(red.contains("enable f16"), g_f16 || b_f16);
        }
    }

    #[test]
    fn fdr_train_raw_kernels_match_cpu_and_portable_fallback() {
        let Some(ctx) = ctx() else { return };
        if ctx.caps().max_storage_buffers < 6 {
            return;
        }
        let mut rng = Rng::seed(3301);
        let alloc = |n| ctx.alloc(DType::F32.bytes(n)).unwrap();

        // 1. fdr_summary_bwd across R in {4, 16, 24, 36}
        for &(b, rm, h, w) in &[(2usize, 16usize, 4usize, 5usize), (1, 4, 2, 3), (1, 24, 2, 2), (1, 36, 2, 2)]
        {
            let hw = h * w;
            let logits: Vec<f32> = (0..b * 4 * rm * hw).map(|_| rng.uniform(-5.0, 5.0)).collect();
            let grad_out: Vec<f32> = (0..b * 8 * hw).map(|_| rng.uniform(-2.0, 2.0)).collect();
            let (lb, gb, dxb) = (upload_pod(&ctx, &logits), upload_pod(&ctx, &grad_out), alloc(logits.len()));
            fdr_summary_bwd(&ctx, lb.raw(), gb.raw(), dxb.raw(), [b, rm, h, w], DType::F32, DType::F32)
                .unwrap();
            let got: Vec<f32> = read_pod(&ctx, dxb.raw(), logits.len());

            let (inv_rm1, inv_log_r) = (1.0 / (rm - 1) as f64, 1.0 / (rm as f64).ln());
            for bi in 0..b {
                for side in 0..4 {
                    for p in 0..hw {
                        let base = (bi * 4 + side) * rm * hw + p;
                        let m = (0..rm)
                            .map(|k| f64::from(logits[base + k * hw]))
                            .fold(f64::NEG_INFINITY, f64::max);
                        let es: Vec<f64> =
                            (0..rm).map(|k| (f64::from(logits[base + k * hw]) - m).exp()).collect();
                        let z: f64 = es.iter().sum();
                        let ps: Vec<f64> = es.iter().map(|&e| e / z).collect();
                        let dist: f64 = ps.iter().enumerate().map(|(k, &pk)| pk * (k as f64) * inv_rm1).sum();
                        let ent: f64 =
                            ps.iter().map(|&pk| if pk > 0.0 { -pk * pk.ln() } else { 0.0 }).sum::<f64>()
                                * inv_log_r;
                        let (gd, ge) = (
                            f64::from(grad_out[(bi * 8 + side) * hw + p]),
                            f64::from(grad_out[(bi * 8 + 4 + side) * hw + p]),
                        );
                        for k in 0..rm {
                            let pk = ps[k];
                            let want = if pk > 0.0 {
                                (pk * (gd * ((k as f64) * inv_rm1 - dist)
                                    + ge * (-pk.ln() * inv_log_r - ent)))
                                    as f32
                            } else {
                                0.0
                            };
                            let gv = got[base + k * hw];
                            assert!(
                                (gv - want).abs() <= 2e-5,
                                "fdr_summary_bwd rm={rm} bi={bi} s={side} p={p} k={k}: got {gv} want {want}"
                            );
                        }
                    }
                }
            }
        }

        // 2. fdr_film_silu fwd & bwd (both default subgroups and forced portable fallback, VEC4 and scalar)
        use crate::kernels::assert_close_slice;
        let run_bwd = |ins: [&wgpu::Buffer; 4], outs: [Option<&wgpu::Buffer>; 3], dims: [usize; 4]| {
            fdr_film_silu_bwd(
                &ctx,
                ins[0],
                ins[1],
                ins[2],
                ins[3],
                outs[0],
                outs[1],
                outs[2],
                dims,
                [DType::F32; 4],
            )
        };
        for &force_no_sg in &[false, true] {
            let _reset = sg_guard(force_no_sg);
            for &(b, c, hh, ww) in &[(2usize, 8usize, 4usize, 4usize), (2, 5, 3, 5)] {
                let (hw, total, dims) = (hh * ww, b * c * hh * ww, [b, c, hh, ww]);
                let mut rv = |n, lo, hi| (0..n).map(|_| rng.uniform(lo, hi)).collect::<Vec<f32>>();
                let (hv, gv, bv, dyv) =
                    (rv(total, -3.0, 3.0), rv(c, -2.0, 2.0), rv(c, -1.0, 1.0), rv(total, -1.5, 1.5));
                let [hb, gb, bb, dyb] = [&hv, &gv, &bv, &dyv].map(|v| upload_pod(&ctx, v));
                let (yb, dhb, dgb, dbb) = (alloc(total), alloc(total), alloc(c), alloc(c));
                fdr_film_silu_fwd(&ctx, hb.raw(), gb.raw(), bb.raw(), yb.raw(), dims, [DType::F32; 3])
                    .unwrap();
                run_bwd(
                    [hb.raw(), dyb.raw(), gb.raw(), bb.raw()],
                    [Some(dhb.raw()), Some(dgb.raw()), Some(dbb.raw())],
                    dims,
                )
                .unwrap();
                let (mut wy, mut wdh, mut wdg, mut wdb) =
                    (vec![0.0f32; total], vec![0.0f32; total], vec![0.0f64; c], vec![0.0f64; c]);
                for bi in 0..b {
                    for ci in 0..c {
                        let (scale, bias) = (1.0 + f64::from(gv[ci]).tanh(), f64::from(bv[ci]));
                        for p in 0..hw {
                            let idx = (bi * c + ci) * hw + p;
                            let x = f64::from(hv[idx]);
                            let u = x * scale + bias;
                            let sig = 1.0 / (1.0 + (-u).exp());
                            wy[idx] = (u * sig) as f32;
                            let du = f64::from(dyv[idx]) * (sig + u * sig * (1.0 - sig));
                            wdh[idx] = (du * scale) as f32;
                            wdg[ci] += du * x;
                            wdb[ci] += du;
                        }
                    }
                }
                let wdg32: Vec<f32> =
                    (0..c).map(|ci| (wdg[ci] * (1.0 - f64::from(gv[ci]).tanh().powi(2))) as f32).collect();
                let wdb32: Vec<f32> = wdb.iter().map(|&v| v as f32).collect();
                let sg_on = !force_no_sg;
                for (buf, want, tol, tag) in [
                    (yb.raw(), &wy[..], 1e-5, "fwd"),
                    (dhb.raw(), &wdh[..], 2e-5, "dh"),
                    (dgb.raw(), &wdg32[..], 5e-5, "dg"),
                    (dbb.raw(), &wdb32[..], 5e-5, "db"),
                ] {
                    assert_close_slice(
                        &read_pod(&ctx, buf, want.len()),
                        want,
                        ..=tol,
                        &format!("film {tag} sg={sg_on}"),
                    );
                }
            }
        }

        // Validation: reg_max < 2 rejected; zero-dim succeeds with distinct output buffers.
        let (d, g_z, dg_z, db_z) =
            (alloc(4), upload_pod(&ctx, &[0.1f32, -0.2, 0.3, 0.4]), alloc(4), alloc(4));
        let (dr, gr) = (d.raw(), g_z.raw());
        assert!(matches!(
            fdr_summary_bwd(&ctx, dr, dr, dr, [1, 1, 2, 2], DType::F32, DType::F32),
            Err(GpuError::Shape(_))
        ));
        fdr_summary_bwd(&ctx, dr, dr, dr, [0, 16, 2, 2], DType::F32, DType::F32).unwrap();
        fdr_film_silu_fwd(&ctx, dr, gr, gr, dr, [0, 4, 2, 2], [DType::F32; 3]).unwrap();
        let outs_z = [Some(dr), Some(dg_z.raw()), Some(db_z.raw())];
        run_bwd([dr, dr, gr, gr], outs_z, [0, 4, 2, 2]).unwrap();
        assert_eq!(read_pod::<f32>(&ctx, dg_z.raw(), 4), vec![0.0; 4]);
        assert_eq!(read_pod::<f32>(&ctx, db_z.raw(), 4), vec![0.0; 4]);
        run_bwd([dr; 4], outs_z, [1, 0, 2, 2]).unwrap();
    }
}
