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

use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::detect::{MAX_REG_MAX, common_prelude};
use crate::kernels::gemm::check_dtype;
use crate::kernels::{
    WGSL_MAIN_1D, check_buf, check_storage_slots, emit_binds, prod, scalar_io, use_subgroups, wg256_entry,
    wg256_reduce_sums,
};
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

use Access::{Read as R, ReadWrite as RW};

/// Maximum per-channel tiles for `fdr_film_silu_bwd_dx_part` partial reductions.
pub(crate) const FILM_BWD_MAX_TILES: usize = 256;

/// Target spatial/batch vector units processed per workgroup in `fdr_film_silu_bwd_dx_part`.
const FILM_BWD_CHUNK_TARGET: usize = 1024;

/// Kernel definition for `fdr_summary_bwd`.
pub(super) static FDR_SUMMARY_BWD: KernelDef = KernelDef {
    name: "fdr_summary_bwd",
    storage: &[R, R, RW],
    source: Source::Generated(gen_fdr_summary_bwd),
};

/// Kernel definition for `fdr_film_silu_fwd`.
pub(super) static FDR_FILM_SILU_FWD: KernelDef = KernelDef {
    name: "fdr_film_silu_fwd",
    storage: &[R, R, R, RW],
    source: Source::Generated(gen_fdr_film_silu_fwd),
};

/// Kernel definition for `fdr_film_silu_bwd_dx_part`.
pub(super) static FDR_FILM_SILU_BWD_DX_PART: KernelDef = KernelDef {
    name: "fdr_film_silu_bwd_dx_part",
    storage: &[R, R, R, R, RW, RW],
    source: Source::Generated(gen_fdr_film_silu_bwd_dx_part),
};

/// Kernel definition for `fdr_film_silu_bwd_reduce`.
pub(super) static FDR_FILM_SILU_BWD_REDUCE: KernelDef = KernelDef {
    name: "fdr_film_silu_bwd_reduce",
    storage: &[R, R, RW, RW],
    source: Source::Generated(gen_fdr_film_silu_bwd_reduce),
};

/// Number of deterministic partial-reduction tiles per channel for `m_units = b * plane_units`.
#[inline]
pub(crate) fn film_bwd_tiles(m_units: usize) -> usize {
    m_units.div_ceil(FILM_BWD_CHUNK_TARGET).clamp(1, FILM_BWD_MAX_TILES)
}

fn check_u32_len(n: usize, op: &'static str) -> Result<()> {
    if n > u32::MAX as usize {
        return Err(GpuError::Limit(format!("{op}: size {n} exceeds u32")));
    }
    Ok(())
}

fn check_storage_buf(
    ctx: &GpuContext,
    buf: &wgpu::Buffer,
    elems: usize,
    dtype: DType,
    label: &str,
) -> Result<()> {
    let limit = ctx.caps().max_storage_buffer_binding_size;
    if buf.size() > limit {
        return Err(GpuError::Limit(format!(
            "{label}: buffer size {} exceeds max_storage_buffer_binding_size {limit}",
            buf.size()
        )));
    }
    check_buf(buf, elems, dtype, label)
}

/// Emits typed scalar or `vec4` storage alias, widen-to-`f32` load, and optional IEEE-754 RNE bitcast-safe store.
fn typed_io(alias: &str, load: &str, store: Option<&str>, f16: bool, vec4: bool) -> String {
    if !vec4 {
        return scalar_io(alias, load, store, f16);
    }
    let e_ty = if f16 { "vec4<f16>" } else { "vec4<f32>" };
    let mut s = if f16 {
        format!("alias {alias} = {e_ty};\nfn {load}(x: {alias}) -> vec4<f32> {{ return vec4<f32>(x); }}\n")
    } else {
        format!("alias {alias} = {e_ty};\nfn {load}(x: {alias}) -> vec4<f32> {{ return x; }}\n")
    };
    if let Some(st) = store {
        if f16 {
            let _ = write!(
                s,
                "fn {st}(v: vec4<f32>) -> vec4<f16> {{\n\
                 \x20 let b = bitcast<vec4<u32>>(v); let a = b & vec4<u32>(0x7fffffffu);\n\
                 \x20 let inf = bitcast<vec4<f32>>((b & vec4<u32>(0x80000000u)) | vec4<u32>(0x7f800000u));\n\
                 \x20 let fin = clamp(v, vec4<f32>(-65504.0), vec4<f32>(65504.0));\n\
                 \x20 return vec4<f16>(select(select(fin, inf, a >= vec4<u32>(0x477ff000u)), v, a > vec4<u32>(0x7f800000u)));\n\
                 }}\n"
            );
        } else {
            let _ = writeln!(s, "fn {st}(v: vec4<f32>) -> vec4<f32> {{ return v; }}");
        }
    }
    s
}

const TANH_SAFE_HELPER: &str = "\
fn tanh_safe(x: f32) -> f32 {\n\
  if ((bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u) { return x; }\n\
  if (abs(x) >= 20.0) { return select(-1.0, 1.0, x >= 0.0); }\n\
  return tanh(clamp(x, -20.0, 20.0));\n\
}\n";

fn silu_fwd_helper(vec4: bool) -> &'static str {
    if vec4 {
        "fn film_silu(x: vec4<f32>) -> vec4<f32> {\n\
           let e = exp(-abs(x));\n\
           let r = vec4<f32>(1.0) / (vec4<f32>(1.0) + e);\n\
           return select(x * e, x, x >= vec4<f32>(0.0)) * r;\n\
         }\n"
    } else {
        "fn film_silu(x: f32) -> f32 {\n\
           let e = exp(-abs(x));\n\
           let r = 1.0 / (1.0 + e);\n\
           return select(x * e, x, x >= 0.0) * r;\n\
         }\n"
    }
}

fn silu_bwd_helpers(vec4: bool) -> &'static str {
    if vec4 {
        "fn film_dsilu(u: vec4<f32>) -> vec4<f32> {\n\
           let e = exp(-abs(u));\n\
           let r = vec4<f32>(1.0) / (vec4<f32>(1.0) + e);\n\
           let s = select(e * r, r, u >= vec4<f32>(0.0));\n\
           let raw = s + u * (e * r * r);\n\
           let fin = (bitcast<vec4<u32>>(u) & vec4<u32>(0x7f800000u)) != vec4<u32>(0x7f800000u);\n\
           let cl = select(select(raw, vec4<f32>(0.0), u < vec4<f32>(-20.0)), vec4<f32>(1.0), u > vec4<f32>(20.0));\n\
           return select(raw, cl, fin);\n\
         }\n\
         fn vsum(v: vec4<f32>) -> f32 { return (v.x + v.y) + (v.z + v.w); }\n"
    } else {
        "fn film_dsilu(u: f32) -> f32 {\n\
           let e = exp(-abs(u));\n\
           let r = 1.0 / (1.0 + e);\n\
           let s = select(e * r, r, u >= 0.0);\n\
           let raw = s + u * (e * r * r);\n\
           let fin = (bitcast<u32>(u) & 0x7f800000u) != 0x7f800000u;\n\
           let cl = select(select(raw, 0.0, u < -20.0), 1.0, u > 20.0);\n\
           return select(raw, cl, fin);\n\
         }\n\
         fn vsum(v: f32) -> f32 { return v; }\n"
    }
}

// ---------------------------------------------------------------------------
// 1. Differentiable fdr_summary backward
// ---------------------------------------------------------------------------

fn gen_fdr_summary_bwd(spec: &Spec) -> String {
    let in_f16 = spec.is_f16() && spec.get_bool("IN_F16");
    let grad_f16 = spec.is_f16() && spec.get_bool("GRAD_F16");
    let r_cap = spec.get_u32("R", 0).min(MAX_REG_MAX as u32);

    let common = common_prelude("");
    let box_io = scalar_io("BX", "ld_box", Some("st_dx"), in_f16);
    let grad_io = scalar_io("GR", "ld_grad", None, grad_f16);
    let binds = emit_binds(&[("BOX", "BX"), ("GRAD_OUT", "GR")], &[("D_BOX", "BX")]);

    let cache_v = r_cap >= 2;
    let cache_ev = (2..=16).contains(&r_cap);
    let rm_expr = if cache_v { format!("{r_cap}u") } else { "pu(2u)".into() };
    let v_decl = if cache_v { format!("    var v: array<f32, {r_cap}>;\n") } else { String::new() };
    let ev_decl = if cache_ev { format!("    var ev: array<f32, {r_cap}>;\n") } else { String::new() };
    let store_v0 = if cache_v { "    v[0] = m;\n" } else { "" };
    let store_vk = if cache_v { "      v[k] = x;\n" } else { "" };
    let pass2_u =
        if cache_v { "let u = v[k] - m; v[k] = u;" } else { "let u = ld_box(BOX[base + k * hw]) - m;" };
    let pass2_ev_init = if cache_ev { "var e = 0.0;\n" } else { "" };
    let pass2_e_bind = if cache_ev { "e = fexp(u);" } else { "let e = fexp(u);" };
    let pass2_ev_store = if cache_ev { "      ev[k] = e;\n" } else { "" };
    let pass3 = if cache_ev {
        "      let e = ev[k];\n\
               var grad = 0.0;\n\
               if (e > 0.0) {\n\
                 grad = (e * inv_z) * (gd * (f32(k) * inv_rm1 - dist_norm) + ge_s * (mean_u - v[k]));\n\
               }\n"
        .to_string()
    } else {
        let u_expr = if cache_v { "v[k]" } else { "ld_box(BOX[base + k * hw]) - m" };
        format!(
            "      let u = {u_expr};\n\
                   var grad = 0.0;\n\
                   if (u > -103.0) {{\n\
                     let e = fexp(u);\n\
                     if (e > 0.0) {{ grad = (e * inv_z) * (gd * (f32(k) * inv_rm1 - dist_norm) + ge_s * (mean_u - u)); }}\n\
                   }}\n"
        )
    };

    format!(
        "{common}{box_io}{grad_io}{binds}{WGSL_MAIN_1D}\
           let i = linear_id(wid, nwg, lid, 256u);\n\
           if (i >= pu(0u)) {{ return; }}\n\
           let hw = pu(1u);\n\
           let b = i / hw;\n\
           let p = i - b * hw;\n\
           let inv_rm1 = pf(3u);\n\
           let inv_log_r = pf(4u);\n\
           for (var side = 0u; side < 4u; side++) {{\n\
             let rm_len = {rm_expr};\n\
             let base = (b * 4u + side) * rm_len * hw + p;\n\
             let gd = ld_grad(GRAD_OUT[(b * 8u + side) * hw + p]);\n\
             let ge = ld_grad(GRAD_OUT[(b * 8u + 4u + side) * hw + p]);\n\
             if (!is_finite_f(gd) || !is_finite_f(ge)) {{\n\
               let qn = st_dx(qnan_f());\n\
               for (var k = 0u; k < rm_len; k++) {{ D_BOX[base + k * hw] = qn; }}\n\
               continue;\n\
             }}\n\
         {v_decl}{ev_decl}\
             var m = ld_box(BOX[base]);\n\
         {store_v0}\
             var has_nan = is_nan_f(m);\n\
             for (var k = 1u; k < rm_len; k++) {{\n\
               let x = ld_box(BOX[base + k * hw]);\n\
         {store_vk}\
               has_nan = has_nan || is_nan_f(x);\n\
               m = max(m, x);\n\
             }}\n\
             if (has_nan || !is_finite_f(m)) {{\n\
               let qn = st_dx(qnan_f());\n\
               for (var k = 0u; k < rm_len; k++) {{ D_BOX[base + k * hw] = qn; }}\n\
               continue;\n\
             }}\n\
             var z = 0.0; var dist = 0.0; var su = 0.0;\n\
             for (var k = 0u; k < rm_len; k++) {{\n\
               {pass2_u}\n\
               {pass2_ev_init}\
               if (u > -103.0) {{\n\
                 {pass2_e_bind}\n\
                 z += e;\n\
                 dist = fma(e, f32(k), dist);\n\
                 if (e > 0.0) {{ su = fma(e, u, su); }}\n\
               }}\n\
         {pass2_ev_store}\
             }}\n\
             let inv_z = 1.0 / z;\n\
             let dist_norm = (dist * inv_z) * inv_rm1;\n\
             let mean_u = su * inv_z;\n\
             let ge_s = ge * inv_log_r;\n\
             for (var k = 0u; k < rm_len; k++) {{\n\
         {pass3}\
               D_BOX[base + k * hw] = st_dx(grad);\n\
             }}\n\
           }}\n\
         }}\n"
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
    check_dtype(ctx, box_dtype, OP)?;
    check_dtype(ctx, grad_dtype, OP)?;
    if reg_max < 2 {
        return Err(shape_err(format!("{OP}: reg_max must be >= 2, got {reg_max}")));
    }
    let hw = prod(&[h, w])?;
    let pixels = prod(&[b, hw])?;
    let in_ch = prod(&[4, reg_max])?;
    let in_elems = prod(&[pixels, in_ch])?;
    let out_elems = prod(&[pixels, 8])?;
    check_storage_buf(ctx, box_logits, in_elems, box_dtype, "fdr_summary_bwd box_logits")?;
    check_storage_buf(ctx, grad_out, out_elems, grad_dtype, "fdr_summary_bwd grad_out")?;
    check_storage_buf(ctx, d_box, in_elems, box_dtype, "fdr_summary_bwd d_box")?;
    if pixels == 0 {
        return Ok(());
    }
    check_u32_len(in_elems.max(out_elems), OP)?;

    let in_f16 = box_dtype == DType::F16;
    let grad_f16 = grad_dtype == DType::F16;
    let r_spec = if reg_max <= MAX_REG_MAX { reg_max as u32 } else { 0 };
    let spec = Spec::new()
        .bool("IN_F16", in_f16)
        .bool("GRAD_F16", grad_f16)
        .u32("R", r_spec)
        .f16(in_f16 || grad_f16);
    let k = ctx.kernel(&FDR_SUMMARY_BWD, spec)?;
    let p = Params::new()
        .uz(pixels)?
        .uz(hw)?
        .uz(reg_max)?
        .f(1.0 / (reg_max - 1) as f32)
        .f(1.0 / (reg_max as f32).ln());
    ctx.dispatch(&k, &[box_logits, grad_out, d_box], &p, ctx.grid_1d(pixels as u64, 256)?)
}

// ---------------------------------------------------------------------------
// 2. Differentiable FdrStepFilm (`fdr_film_silu`) forward & backward
// ---------------------------------------------------------------------------

fn gen_fdr_film_silu_fwd(spec: &Spec) -> String {
    let f16 = spec.is_f16();
    let vec4 = spec.get_bool("VEC4");
    let h_f16 = f16 && spec.get_bool("H_F16");
    let g_f16 = f16 && spec.get_bool("G_F16");
    let b_f16 = f16 && spec.get_bool("B_F16");

    let h_io = typed_io("HE", "ld_h", Some("st_h"), h_f16, vec4);
    let g_io = scalar_io("GE", "ld_g", None, g_f16);
    let b_io = scalar_io("BE", "ld_b", None, b_f16);
    let binds = emit_binds(&[("H", "HE"), ("G", "GE"), ("BIAS", "BE")], &[("Y", "HE")]);
    let bias_v = if vec4 { "vec4<f32>(bias_s)" } else { "bias_s" };

    format!(
        "{h_io}{g_io}{b_io}{TANH_SAFE_HELPER}{}{binds}{WGSL_MAIN_1D}\
           let i = linear_id(wid, nwg, lid, 256u);\n\
           if (i >= pu(0u)) {{ return; }}\n\
           let plane_u = pu(1u);\n\
           let c = (i / plane_u) % pu(2u);\n\
           let scale = 1.0 + tanh_safe(ld_g(G[c]));\n\
           let bias_s = ld_b(BIAS[c]);\n\
           let u = ld_h(H[i]) * scale + {bias_v};\n\
           Y[i] = st_h(film_silu(u));\n\
         }}\n",
        silu_fwd_helper(vec4),
    )
}

fn gen_fdr_film_silu_bwd_dx_part(spec: &Spec) -> String {
    let f16 = spec.is_f16();
    let vec4 = spec.get_bool("VEC4");
    let h_f16 = f16 && spec.get_bool("H_F16");
    let dy_f16 = f16 && spec.get_bool("DY_F16");
    let g_f16 = f16 && spec.get_bool("G_F16");
    let b_f16 = f16 && spec.get_bool("B_F16");
    let need_dh = spec.get_bool("NEED_DH");
    let need_param = spec.get_bool("NEED_PARAM");
    let sg = need_param && spec.is_subgroups();

    let h_io = typed_io("HE", "ld_h", need_dh.then_some("st_h"), h_f16, vec4);
    let dy_io = typed_io("DYE", "ld_dy", None, dy_f16, vec4);
    let g_io = scalar_io("GE", "ld_g", None, g_f16);
    let b_io = scalar_io("BE", "ld_b", None, b_f16);
    let binds = emit_binds(
        &[("H", "HE"), ("DY", "DYE"), ("G", "GE"), ("BIAS", "BE")],
        &[("DH", "HE"), ("PART", "vec2<f32>")],
    );
    let bias_v = if vec4 { "vec4<f32>(bias_s)" } else { "bias_s" };

    if !need_param {
        return format!(
            "{h_io}{dy_io}{g_io}{b_io}{TANH_SAFE_HELPER}{}{binds}{WGSL_MAIN_1D}\
               let i = linear_id(wid, nwg, lid, 256u);\n\
               if (i >= pu(0u)) {{ return; }}\n\
               let plane_u = pu(1u);\n\
               let c = (i / plane_u) % pu(2u);\n\
               let scale = 1.0 + tanh_safe(ld_g(G[c]));\n\
               let bias_s = ld_b(BIAS[c]);\n\
               let u = ld_h(H[i]) * scale + {bias_v};\n\
               let du = ld_dy(DY[i]) * film_dsilu(u);\n\
               DH[i] = st_h(du * scale);\n\
             }}\n",
            silu_bwd_helpers(vec4),
        );
    }

    let sh_n = if sg { 8 } else { 256 };
    let dh_store = if need_dh { "      DH[idx] = st_h(du * scale);\n" } else { "" };
    let reduce = wg256_reduce_sums(sg, &[("acc_g", "sh_g"), ("acc_b", "sh_b")], Some("valid"), |v| {
        format!("        PART[wg_id] = vec2<f32>({}, {});\n", v[0], v[1])
    });

    format!(
        "{h_io}{dy_io}{g_io}{b_io}{TANH_SAFE_HELPER}{}{binds}\
         var<workgroup> sh_g: array<f32, {sh_n}>;\n\
         var<workgroup> sh_b: array<f32, {sh_n}>;\n\
         fn film_bwd_part_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
           let wg_id = wid.y * nwg.x + wid.x;\n\
           let c_dim = pu(0u); let plane_u = pu(1u); let m_units = pu(2u);\n\
           let n_tiles = pu(3u); let chunk = pu(4u);\n\
           let c = wg_id / n_tiles;\n\
           let tile = wg_id - c * n_tiles;\n\
           let valid = c < c_dim;\n\
           var acc_g = 0.0;\n\
           var acc_b = 0.0;\n\
           if (valid) {{\n\
             let scale = 1.0 + tanh_safe(ld_g(G[c]));\n\
             let bias_s = ld_b(BIAS[c]);\n\
             let start = tile * chunk;\n\
             let end = min(start + chunk, m_units);\n\
             for (var e = start + lid; e < end; e += 256u) {{\n\
               let bi = e / plane_u;\n\
               let p = e - bi * plane_u;\n\
               let idx = (bi * c_dim + c) * plane_u + p;\n\
               let x = ld_h(H[idx]);\n\
               let u = x * scale + {bias_v};\n\
               let du = ld_dy(DY[idx]) * film_dsilu(u);\n\
         {dh_store}\
               acc_g += vsum(du * x);\n\
               acc_b += vsum(du);\n\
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

    let mut active: Vec<(&str, &str)> = Vec::with_capacity(2);
    let mut sh_decls = String::new();
    if need_dg {
        active.push(("acc_g", "sh_g"));
        let _ = writeln!(sh_decls, "var<workgroup> sh_g: array<f32, {sh_n}>;");
    }
    if need_db {
        active.push(("acc_b", "sh_b"));
        let _ = writeln!(sh_decls, "var<workgroup> sh_b: array<f32, {sh_n}>;");
    }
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
    for dt in [h_dt, g_dt, b_dt] {
        check_dtype(ctx, dt, OP)?;
    }
    let hw = prod(&[hh, ww])?;
    let total = prod(&[b, c, hw])?;
    check_storage_buf(ctx, h, total, h_dt, "fdr_film_silu_fwd h")?;
    check_storage_buf(ctx, step_gamma, c, g_dt, "fdr_film_silu_fwd step_gamma")?;
    check_storage_buf(ctx, bias, c, b_dt, "fdr_film_silu_fwd bias")?;
    check_storage_buf(ctx, y, total, h_dt, "fdr_film_silu_fwd y")?;
    if total == 0 {
        return Ok(());
    }
    check_u32_len(total, OP)?;

    let vec4 = hw.is_multiple_of(4);
    let plane_u = if vec4 { hw / 4 } else { hw };
    let total_u = prod(&[b, c, plane_u])?;
    let (h_f16, g_f16, b_f16) = (h_dt == DType::F16, g_dt == DType::F16, b_dt == DType::F16);
    let spec = Spec::new()
        .bool("VEC4", vec4)
        .bool("H_F16", h_f16)
        .bool("G_F16", g_f16)
        .bool("B_F16", b_f16)
        .f16(h_f16 || g_f16 || b_f16);
    let k = ctx.kernel(&FDR_FILM_SILU_FWD, spec)?;
    let p = Params::new().uz(total_u)?.uz(plane_u)?.uz(c)?;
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
    let need_dh = dh.is_some();
    let need_dg = dg.is_some();
    let need_db = db.is_some();
    let need_param = need_dg || need_db;
    check_storage_slots(ctx, 6, OP)?;
    for dt in [h_dt, dy_dt, g_dt, b_dt] {
        check_dtype(ctx, dt, OP)?;
    }
    let hw = prod(&[hh, ww])?;
    let total = prod(&[b, c, hw])?;
    check_storage_buf(ctx, h, total, h_dt, "fdr_film_silu_bwd h")?;
    check_storage_buf(ctx, dy, total, dy_dt, "fdr_film_silu_bwd dy")?;
    check_storage_buf(ctx, step_gamma, c, g_dt, "fdr_film_silu_bwd step_gamma")?;
    check_storage_buf(ctx, bias, c, b_dt, "fdr_film_silu_bwd bias")?;
    if let Some(buf) = dh {
        check_storage_buf(ctx, buf, total, h_dt, "fdr_film_silu_bwd dh")?;
    }
    if let Some(buf) = dg {
        check_storage_buf(ctx, buf, c, g_dt, "fdr_film_silu_bwd dg")?;
    }
    if let Some(buf) = db {
        check_storage_buf(ctx, buf, c, b_dt, "fdr_film_silu_bwd db")?;
    }
    if (!need_dh && !need_param) || c == 0 {
        return Ok(());
    }
    check_u32_len(total.max(c), OP)?;

    let (h_f16, dy_f16, g_f16, b_f16) =
        (h_dt == DType::F16, dy_dt == DType::F16, g_dt == DType::F16, b_dt == DType::F16);
    let sg = use_subgroups(ctx);

    if total == 0 {
        if need_param {
            let part = ctx.alloc(8)?;
            let spec = Spec::new()
                .bool("G_F16", g_f16)
                .bool("B_F16", b_f16)
                .bool("NEED_DG", need_dg)
                .bool("NEED_DB", need_db)
                .f16(g_f16 || b_f16)
                .subgroups(sg);
            let k = ctx.kernel(&FDR_FILM_SILU_BWD_REDUCE, spec)?;
            let p = Params::new().uz(c)?.u(0);
            let d = ctx.dummy();
            ctx.dispatch(
                &k,
                &[part.raw(), step_gamma, dg.unwrap_or(d), db.unwrap_or(d)],
                &p,
                ctx.grid_1d(c as u64 * 256, 256)?,
            )?;
        }
        return Ok(());
    }

    let vec4 = hw.is_multiple_of(4);
    let plane_u = if vec4 { hw / 4 } else { hw };
    let total_u = prod(&[b, c, plane_u])?;

    if !need_param {
        let spec = Spec::new()
            .bool("VEC4", vec4)
            .bool("H_F16", h_f16)
            .bool("DY_F16", dy_f16)
            .bool("G_F16", g_f16)
            .bool("B_F16", b_f16)
            .bool("NEED_DH", true)
            .bool("NEED_PARAM", false)
            .f16(h_f16 || dy_f16 || g_f16 || b_f16);
        let k = ctx.kernel(&FDR_FILM_SILU_BWD_DX_PART, spec)?;
        let p = Params::new().uz(total_u)?.uz(plane_u)?.uz(c)?;
        let d = ctx.dummy();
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
    if part_bytes > limit {
        return Err(GpuError::Limit(format!(
            "{OP}: partials buffer size {part_bytes} exceeds max_storage_buffer_binding_size {limit}"
        )));
    }
    let part = ctx.alloc(part_bytes.max(8))?;
    if part.raw().size() > limit {
        return Err(GpuError::Limit(format!(
            "{OP}: partials buffer size {} exceeds max_storage_buffer_binding_size {limit}",
            part.raw().size()
        )));
    }

    let spec_part = Spec::new()
        .bool("VEC4", vec4)
        .bool("H_F16", h_f16)
        .bool("DY_F16", dy_f16)
        .bool("G_F16", g_f16)
        .bool("B_F16", b_f16)
        .bool("NEED_DH", need_dh)
        .bool("NEED_PARAM", true)
        .f16(h_f16 || dy_f16 || g_f16 || b_f16)
        .subgroups(sg);
    let k_part = ctx.kernel(&FDR_FILM_SILU_BWD_DX_PART, spec_part)?;
    let p_part = Params::new().uz(c)?.uz(plane_u)?.uz(m_units)?.uz(n_tiles)?.uz(chunk)?;
    let d = ctx.dummy();
    ctx.dispatch(
        &k_part,
        &[h, dy, step_gamma, bias, dh.unwrap_or(d), part.raw()],
        &p_part,
        ctx.grid_1d(total_wgs as u64 * 256, 256)?,
    )?;

    let spec_red = Spec::new()
        .bool("G_F16", g_f16)
        .bool("B_F16", b_f16)
        .bool("NEED_DG", need_dg)
        .bool("NEED_DB", need_db)
        .f16(g_f16 || b_f16)
        .subgroups(sg);
    let k_red = ctx.kernel(&FDR_FILM_SILU_BWD_REDUCE, spec_red)?;
    let p_red = Params::new().uz(c)?.uz(n_tiles)?;
    ctx.dispatch(
        &k_red,
        &[part.raw(), step_gamma, dg.unwrap_or(d), db.unwrap_or(d)],
        &p_red,
        ctx.grid_1d(c as u64 * 256, 256)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::FORCE_NO_SUBGROUPS;
    use crate::pipeline::render;
    use crate::tests::{ctx, read_pod, upload_pod};
    use folo_core::rng::Rng;

    #[test]
    fn fdr_train_wgsl_portability_and_specialization() {
        for (in_f16, grad_f16) in [(false, false), (true, false), (false, true), (true, true)] {
            for &r in &[0u32, 4, 16, 24, 32] {
                let s = Spec::new()
                    .bool("IN_F16", in_f16)
                    .bool("GRAD_F16", grad_f16)
                    .u32("R", r)
                    .f16(in_f16 || grad_f16);
                let src = render(&FDR_SUMMARY_BWD, &s);
                assert!(!src.contains("subgroup"), "unexpected subgroup token:\n{src}");
                assert!(!src.contains("workgroupBarrier"), "unexpected barrier:\n{src}");
                assert_eq!(src.contains("enable f16"), in_f16 || grad_f16);
            }
        }
        for &vec4 in &[false, true] {
            for (h_f16, g_f16, b_f16) in [(false, false, false), (true, false, false), (true, true, true)] {
                let any_f16 = h_f16 || g_f16 || b_f16;
                let s = Spec::new()
                    .bool("VEC4", vec4)
                    .bool("H_F16", h_f16)
                    .bool("G_F16", g_f16)
                    .bool("B_F16", b_f16)
                    .f16(any_f16);
                let fwd = render(&FDR_FILM_SILU_FWD, &s);
                assert!(!fwd.contains("subgroup"), "unexpected subgroup in fwd:\n{fwd}");
                assert!(!fwd.contains("workgroupBarrier"), "unexpected barrier in fwd:\n{fwd}");
                assert_eq!(fwd.contains("enable f16"), any_f16);

                for &(need_dh, need_param, sg) in
                    &[(true, false, false), (true, true, false), (true, true, true), (false, true, false)]
                {
                    let sb = Spec::new()
                        .bool("VEC4", vec4)
                        .bool("H_F16", h_f16)
                        .bool("DY_F16", h_f16)
                        .bool("G_F16", g_f16)
                        .bool("B_F16", b_f16)
                        .bool("NEED_DH", need_dh)
                        .bool("NEED_PARAM", need_param)
                        .f16(any_f16)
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
            let sr = Spec::new()
                .bool("G_F16", g_f16)
                .bool("B_F16", b_f16)
                .bool("NEED_DG", need_dg)
                .bool("NEED_DB", need_db)
                .f16(g_f16 || b_f16)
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

        // 1. fdr_summary_bwd across R in {4, 16, 24, 36}
        for &(b, rm, h, w) in &[(2usize, 16usize, 4usize, 5usize), (1, 4, 2, 3), (1, 24, 2, 2), (1, 36, 2, 2)]
        {
            let hw = h * w;
            let logits: Vec<f32> = (0..b * 4 * rm * hw).map(|_| rng.uniform(-5.0, 5.0)).collect();
            let grad_out: Vec<f32> = (0..b * 8 * hw).map(|_| rng.uniform(-2.0, 2.0)).collect();
            let lb = upload_pod(&ctx, &logits);
            let gb = upload_pod(&ctx, &grad_out);
            let dxb = ctx.alloc(DType::F32.bytes(logits.len())).unwrap();
            fdr_summary_bwd(&ctx, lb.raw(), gb.raw(), dxb.raw(), [b, rm, h, w], DType::F32, DType::F32)
                .unwrap();
            let got: Vec<f32> = read_pod(&ctx, dxb.raw(), logits.len());

            // Exact f64 reference
            let inv_rm1 = 1.0 / (rm - 1) as f64;
            let inv_log_r = 1.0 / (rm as f64).ln();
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
                        let gd = f64::from(grad_out[(bi * 8 + side) * hw + p]);
                        let ge = f64::from(grad_out[(bi * 8 + 4 + side) * hw + p]);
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
        for &force_no_sg in &[false, true] {
            struct ResetSg;
            impl Drop for ResetSg {
                fn drop(&mut self) {
                    FORCE_NO_SUBGROUPS.with(|c| c.set(false));
                }
            }
            let _reset = ResetSg;
            FORCE_NO_SUBGROUPS.with(|c| c.set(force_no_sg));

            for &(b, c, hh, ww) in &[(2usize, 8usize, 4usize, 4usize), (2, 5, 3, 5)] {
                let hw = hh * ww;
                let total = b * c * hw;
                let hv: Vec<f32> = (0..total).map(|_| rng.uniform(-3.0, 3.0)).collect();
                let gv: Vec<f32> = (0..c).map(|_| rng.uniform(-2.0, 2.0)).collect();
                let bv: Vec<f32> = (0..c).map(|_| rng.uniform(-1.0, 1.0)).collect();
                let dyv: Vec<f32> = (0..total).map(|_| rng.uniform(-1.5, 1.5)).collect();

                let (hb, gb, bb, dyb) = (
                    upload_pod(&ctx, &hv),
                    upload_pod(&ctx, &gv),
                    upload_pod(&ctx, &bv),
                    upload_pod(&ctx, &dyv),
                );
                let yb = ctx.alloc(DType::F32.bytes(total)).unwrap();
                let dhb = ctx.alloc(DType::F32.bytes(total)).unwrap();
                let dgb = ctx.alloc(DType::F32.bytes(c)).unwrap();
                let dbb = ctx.alloc(DType::F32.bytes(c)).unwrap();

                fdr_film_silu_fwd(
                    &ctx,
                    hb.raw(),
                    gb.raw(),
                    bb.raw(),
                    yb.raw(),
                    [b, c, hh, ww],
                    [DType::F32; 3],
                )
                .unwrap();
                fdr_film_silu_bwd(
                    &ctx,
                    hb.raw(),
                    dyb.raw(),
                    gb.raw(),
                    bb.raw(),
                    Some(dhb.raw()),
                    Some(dgb.raw()),
                    Some(dbb.raw()),
                    [b, c, hh, ww],
                    [DType::F32; 4],
                )
                .unwrap();

                let got_y: Vec<f32> = read_pod(&ctx, yb.raw(), total);
                let got_dh: Vec<f32> = read_pod(&ctx, dhb.raw(), total);
                let got_dg: Vec<f32> = read_pod(&ctx, dgb.raw(), c);
                let got_db: Vec<f32> = read_pod(&ctx, dbb.raw(), c);

                let mut want_dg = vec![0.0f64; c];
                let mut want_db = vec![0.0f64; c];
                let sg_on = !force_no_sg;
                for bi in 0..b {
                    for ci in 0..c {
                        let g = f64::from(gv[ci]);
                        let tg = g.tanh();
                        let scale = 1.0 + tg;
                        let bias = f64::from(bv[ci]);
                        for p in 0..hw {
                            let idx = (bi * c + ci) * hw + p;
                            let x = f64::from(hv[idx]);
                            let u = x * scale + bias;
                            let sig = 1.0 / (1.0 + (-u).exp());
                            let wy = (u * sig) as f32;
                            assert!(
                                (got_y[idx] - wy).abs() <= 1e-5,
                                "film fwd sg={sg_on} idx={idx}: got {} want {wy}",
                                got_y[idx]
                            );
                            let du = f64::from(dyv[idx]) * (sig + u * sig * (1.0 - sig));
                            let wdh = (du * scale) as f32;
                            assert!(
                                (got_dh[idx] - wdh).abs() <= 2e-5,
                                "film dh sg={sg_on} idx={idx}: got {} want {wdh}",
                                got_dh[idx]
                            );
                            want_dg[ci] += du * x;
                            want_db[ci] += du;
                        }
                    }
                }
                for ci in 0..c {
                    let tg = f64::from(gv[ci]).tanh();
                    let wdg = (want_dg[ci] * (1.0 - tg * tg)) as f32;
                    let wdb = want_db[ci] as f32;
                    assert!(
                        (got_dg[ci] - wdg).abs() <= 5e-5,
                        "film dg sg={sg_on} c={ci}: got {} want {wdg}",
                        got_dg[ci]
                    );
                    assert!(
                        (got_db[ci] - wdb).abs() <= 5e-5,
                        "film db sg={sg_on} c={ci}: got {} want {wdb}",
                        got_db[ci]
                    );
                }
            }
        }

        // Validation: reg_max < 2 rejected; zero-dim succeeds with distinct output buffers.
        let d = ctx.alloc(16).unwrap();
        let g_z = upload_pod(&ctx, &[0.1f32, -0.2, 0.3, 0.4]);
        let dg_z = ctx.alloc(16).unwrap();
        let db_z = ctx.alloc(16).unwrap();
        assert!(matches!(
            fdr_summary_bwd(&ctx, d.raw(), d.raw(), d.raw(), [1, 1, 2, 2], DType::F32, DType::F32),
            Err(GpuError::Shape(_))
        ));
        fdr_summary_bwd(&ctx, d.raw(), d.raw(), d.raw(), [0, 16, 2, 2], DType::F32, DType::F32).unwrap();
        fdr_film_silu_fwd(&ctx, d.raw(), g_z.raw(), g_z.raw(), d.raw(), [0, 4, 2, 2], [DType::F32; 3])
            .unwrap();
        fdr_film_silu_bwd(
            &ctx,
            d.raw(),
            d.raw(),
            g_z.raw(),
            g_z.raw(),
            Some(d.raw()),
            Some(dg_z.raw()),
            Some(db_z.raw()),
            [0, 4, 2, 2],
            [DType::F32; 4],
        )
        .unwrap();
        assert_eq!(read_pod::<f32>(&ctx, dg_z.raw(), 4), vec![0.0; 4]);
        assert_eq!(read_pod::<f32>(&ctx, db_z.raw(), 4), vec![0.0; 4]);
        fdr_film_silu_bwd(
            &ctx,
            d.raw(),
            d.raw(),
            d.raw(),
            d.raw(),
            Some(d.raw()),
            Some(dg_z.raw()),
            Some(db_z.raw()),
            [1, 0, 2, 2],
            [DType::F32; 4],
        )
        .unwrap();
    }
}
