//! Fused localization-summary + edge-sampling kernels of the FOLO v2 `LoopedFdrHead` refinement loop:
//! - `fdr_edge_summary_fwd`: reduces `BOX [B, 4·R, H, W]` to the 8-channel summary and samples
//!   `FEAT [B, C_e, H, W]` at the four predicted edges in one pass, writing `[B, 8 + 4·C_e, H, W]` and
//!   optionally the unrounded `F32` distances the backward needs (4 storage buffers).
//! - `fdr_edge_summary_bwd`: one pass from the gradient of that output to `D_BOX`, adding the residual
//!   gradient already flowing into the same logits (5 storage buffers).
//! - `fdr_edge_feat_bwd`: gradient of `FEAT` by gathering. Edge samples move along one axis only, so a
//!   feature pixel looks through its own row and column for the samples that read it. There are no atomics,
//!   no clear pass and no `F32` scratch map, and the result does not depend on scheduling (3 storage buffers).
//!
//! - `fdr_half_sum`: `(A + B) / 2` of two `F16` gradients, rounded once and free of overflow (3 storage buffers).
//!
//! All kernels are free of barriers and subgroups; arithmetic runs in `F32`.

use std::fmt::Write as _;

use super::fdr_edge::{EDGE_TAPS, NAN_HELPERS, check_edge_dims};
use super::fdr_mhc::{
    check_aligned_storage_fit, check_u32_len, emit_fdr_summary_body, fdr_summary_dims, fdr_summary_params,
};
use super::fdr_train::summary_grad_expr;
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::detect::{MAX_REG_MAX, common_prelude};
use crate::kernels::{
    WGSL_MAIN_1D, check_dtypes, check_storage_slots, emit_binds, prod, push_uz, scalar_io, spec_f16_flags,
    vec_prelude_for, wgsl_1d,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

/// Most compressed edge channels the fused kernels unroll.
pub const FDR_MAX_EDGE_CHANNELS: usize = 64;

/// Kernel definition for `fdr_edge_summary_fwd`.
pub(super) static FDR_EDGE_SUMMARY_FWD: KernelDef =
    KernelDef::generated("fdr_edge_summary_fwd", &[R, R, RW, RW], gen_fwd);
/// Kernel definition for `fdr_edge_summary_bwd`.
pub(super) static FDR_EDGE_SUMMARY_BWD: KernelDef =
    KernelDef::generated("fdr_edge_summary_bwd", &[R, R, R, R, RW], gen_bwd);
/// Kernel definition for `fdr_edge_feat_bwd`.
pub(super) static FDR_EDGE_FEAT_BWD: KernelDef =
    KernelDef::generated("fdr_edge_feat_bwd", &[R, R, RW], gen_feat_bwd);
/// Kernel definition for `fdr_half_sum`.
pub(super) static FDR_HALF_SUM: KernelDef = KernelDef::generated("fdr_half_sum", &[R, R, RW], gen_half_sum);

/// Decode of pixel `p` for the edge taps, after the summary pass left `dist_norm` in scope.
const EDGE_SETUP: &str = "\
    let w = pu(5u); let h = pu(6u); let off_scale = pf(7u); let y = p / w; let x = p - y * w;\n\
    let d = dist_norm * off_scale;\n";

fn act_f16(spec: &Spec) -> bool {
    spec.is_f16() && spec.get_bool("ACT_F16")
}

fn gen_fwd(spec: &Spec) -> String {
    let (r_cap, ce) = (spec.get_u32("R", 0).min(MAX_REG_MAX as u32), spec.get_u32("CE", 8));
    let off = spec.get_bool("SAVE_OFF");
    let oc = 8 + 4 * ce;
    let save =
        |v: &str| if off { format!("    OFF[(b * 4u + side) * hw + p] = {v};\n") } else { String::new() };
    let on_nan = format!(
        "      let on = b * {oc}u * hw + p; let qn = st_a(qnan_f()); OUT[on + side * hw] = qn; OUT[on + (4u + side) * hw] = qn;\n\
         \x20     for (var c = 0u; c < {ce}u; c++) {{ OUT[on + (8u + side * {ce}u + c) * hw] = qn; }}\n{}",
        save("qnan_f()")
    );
    let epilogue = format!(
        "{EDGE_SETUP}{}\
         \x20   let ent = log_ge1(z) - su * inv_z; let o = b * {oc}u * hw + p;\n\
         \x20   OUT[o + side * hw] = st_a(dist_norm);\n\
         \x20   if (is_finite_f(ent)) {{ OUT[o + (4u + side) * hw] = st_a(max(ent, 0.0) * inv_log_r); }} else {{ OUT[o + (4u + side) * hw] = st_a(qnan_f()); }}\n\
         {EDGE_TAPS}\
         \x20   let fb = b * {ce}u * hw; let os = o + (8u + side * {ce}u) * hw;\n\
         \x20   for (var c = 0u; c < {ce}u; c++) {{\n\
         \x20     let v0 = ld_a(FEAT[fb + c * hw + p0]);\n\
         \x20     OUT[os + c * hw] = st_a(select(fma(w1, ld_a(FEAT[fb + c * hw + p1]), w0 * v0), v0, w1 == 0.0));\n\
         \x20   }}\n",
        save("dist_norm")
    );
    format!(
        "{}{}{}fn load_box(idx: u32) -> f32 {{ return ld_a(BOX[idx]); }}\n{}",
        common_prelude(""),
        scalar_io("AE", "ld_a", Some("st_a"), act_f16(spec)),
        emit_binds(&[("BOX", "AE"), ("FEAT", "AE")], &[("OUT", "AE"), ("OFF", "f32")]),
        emit_fdr_summary_body(r_cap, false, false, "", &on_nan, &epilogue),
    )
}

fn gen_bwd(spec: &Spec) -> String {
    let (r_cap, ce) = (spec.get_u32("R", 0).min(MAX_REG_MAX as u32), spec.get_u32("CE", 8));
    let cache_ev = (2..=16).contains(&r_cap);
    let on_nan =
        "      let qn = st_a(qnan_f()); for (var k = 0u; k < rm; k++) { D_BOX[base + k * hw] = qn; }\n";
    let epilogue = format!(
        "{EDGE_SETUP}\
         \x20   let g0 = (b * pu(9u) + pu(8u)) * hw + p; let gs = g0 + (8u + side * {ce}u) * hw; let fb = b * {ce}u * hw;\n\
         \x20   var gd = ld_a(G[g0 + side * hw]); let ge = ld_a(G[g0 + (4u + side) * hw]);\n\
         {EDGE_TAPS}\
         \x20   if (coord_raw > 0.0 && coord_raw < max_c) {{\n\
         \x20     var acc = 0.0;\n\
         \x20     for (var c = 0u; c < {ce}u; c++) {{\n\
         \x20       let fc = fb + c * hw; acc = fma(ld_a(G[gs + c * hw]), ld_a(FEAT[fc + p1]) - ld_a(FEAT[fc + p0]), acc);\n\
         \x20     }}\n\
         \x20     gd += acc * sign * off_scale;\n\
         \x20   }}\n\
         \x20   if (!is_finite_f(gd) || !is_finite_f(ge)) {{\n{on_nan}      continue;\n    }}\n\
         \x20   let mean_u = su * inv_z; let ge_s = ge * inv_log_r;\n\
         \x20   for (var k = 0u; k < rm; k++) {{\n{}      D_BOX[base + k * hw] = st_a(grad + ld_a(G_RES[base + k * hw]));\n    }}\n",
        summary_grad_expr(r_cap >= 2, cache_ev),
    );
    format!(
        "{}{}{}fn load_box(idx: u32) -> f32 {{ return ld_a(BOX[idx]); }}\n{}",
        common_prelude(""),
        scalar_io("AE", "ld_a", Some("st_a"), act_f16(spec)),
        emit_binds(&[("BOX", "AE"), ("FEAT", "AE"), ("G", "AE"), ("G_RES", "AE")], &[("D_BOX", "AE")]),
        emit_fdr_summary_body(r_cap, true, cache_ev, "", on_nan, &epilogue),
    )
}

fn gen_feat_bwd(spec: &Spec) -> String {
    let f16 = spec.is_f16();
    let cc = spec.get_u32("CC", 1).clamp(1, 16);
    let accs = cc.div_ceil(4);
    let mut take = String::new();
    for a in 0..accs {
        let lane = |j: u32| {
            let c = a * 4 + j;
            if c < cc { format!("ld_g(G[q + {c}u * hw])") } else { "0.0".into() }
        };
        let _ = write!(
            take,
            " a{a} = fma(vec4<f32>(wt), vec4<f32>({}, {}, {}, {}), a{a});",
            lane(0),
            lane(1),
            lane(2),
            lane(3)
        );
    }
    // One search per side: samples `t` on this pixel's row (or column) with a tap here. The weights are the
    // forward's `u - floor(u)` and its complement; `1 - |u - at|` would round a tiny right weight to zero.
    let side = |s: u32, dir: &str, lim: &str, at: &str, reach: (&str, &str), src: &str| {
        format!(
            "  {{ let gs = gb + {s}u * ce * hw; let os = ob + {s}u * hw; let e = min({lim}, {at} + {});\n\
             \x20   for (var t = {at} - min({at}, {}); t <= e; t++) {{\n\
             \x20     let sp = {src}; let d = ld_off(OFF[os + sp]) * sc;\n\
             \x20     if (!is_nan_f(d)) {{\n\
             \x20       let u = clamp(f32(t) {dir} d, 0.0, f32({lim})); let c0 = floor(u); let w1 = u - c0; let tap = f32({at}) - c0;\n\
             \x20       let wt = select(select(0.0, w1, tap == 1.0), 1.0 - w1, tap == 0.0);\n\
             \x20       if (wt > 0.0) {{ let q = gs + sp;{take} }}\n\
             \x20     }}\n    }}\n  }}\n",
            reach.0, reach.1
        )
    };
    let mut s = format!(
        "{}{}{}{NAN_HELPERS}{}{WGSL_MAIN_1D}\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         \x20 let ce = pu(1u); let h = pu(2u); let w = pu(3u); let c_off = pu(4u); let sc = pf(5u); let fw = pu(8u); let bk = pu(9u);\n\
         \x20 let hw = h * w; let p = i % hw; let t0 = i / hw; let nc = ce / {cc}u; let b = t0 / nc; let ch = (t0 - b * nc) * {cc}u;\n\
         \x20 let y = p / w; let x = p - y * w; let xm = w - 1u; let ym = h - 1u;\n\
         \x20 let gb = (b * pu(7u) + pu(6u) + ch) * hw; let ob = b * c_off * hw;\n",
        scalar_io("OE", "ld_off", None, f16 && spec.get_bool("OFF_F16")),
        scalar_io("GE", "ld_g", None, f16 && spec.get_bool("GRAD_F16")),
        scalar_io("FE", "ld_f", Some("st_f"), f16 && spec.get_bool("FEAT_F16")),
        emit_binds(&[("OFF", "OE"), ("G", "GE")], &[("D_FEAT", "FE")]),
    );
    for a in 0..accs {
        let _ = writeln!(s, "  var a{a} = vec4<f32>(0.0);");
    }
    s.push_str(&side(0, "-", "xm", "x", ("fw", "bk"), "y * w + t"));
    s.push_str(&side(1, "-", "ym", "y", ("fw", "bk"), "t * w + x"));
    s.push_str(&side(2, "+", "xm", "x", ("bk", "fw"), "y * w + t"));
    s.push_str(&side(3, "+", "ym", "y", ("bk", "fw"), "t * w + x"));
    s.push_str("  let o = (b * ce + ch) * hw + p;\n");
    for c in 0..cc {
        let _ = writeln!(
            s,
            "  D_FEAT[o + {c}u * hw] = st_f(a{}.{});",
            c / 4,
            ["x", "y", "z", "w"][c as usize % 4]
        );
    }
    s.push_str("}\n");
    s
}

fn gen_half_sum(spec: &Spec) -> String {
    let body = "  Y[i] = OUT(0.5 * V4(A[i]) + 0.5 * V4(B[i]));\n";
    format!(
        "{}{}",
        vec_prelude_for(spec),
        wgsl_1d(&[("A", "E"), ("B", "E")], &[("Y", "E")], "", "pu(0u)", body)
    )
}

struct Fused {
    pixels: usize,
    hw: usize,
    box_elems: usize,
    feat_elems: usize,
    out_elems: usize,
}

fn fused_dims([b, reg_max, h, w]: [usize; 4], c_e: usize, scale: f32, op: &'static str) -> Result<Fused> {
    shape_error_if!(
        c_e == 0 || c_e > FDR_MAX_EDGE_CHANNELS,
        format!("{op}: c_e must be in 1..={FDR_MAX_EDGE_CHANNELS}, got {c_e}")
    );
    let (hw, pixels, box_elems, _) = fdr_summary_dims([b, reg_max, h, w], op)?;
    let (_, _, feat_elems, _, _) = check_edge_dims([b, c_e, h, w], 4, scale, op)?;
    let out_elems = prod(&[pixels, 8 + 4 * c_e])?;
    check_u32_len(box_elems.max(out_elems), op)?;
    Ok(Fused { pixels, hw, box_elems, feat_elems, out_elems })
}

fn fused_spec(reg_max: usize, c_e: usize, dtype: DType) -> Spec {
    spec_f16_flags(Spec::new(), &[("ACT_F16", dtype == DType::F16)])
        .u32("R", if reg_max <= MAX_REG_MAX { reg_max as u32 } else { 0 })
        .u32("CE", c_e as u32)
}

/// Writes the localization summary (channels `0..8`) and the four edge samples (channels `8..8 + 4·C_e`) of
/// `box_logits [B, 4·reg_max, H, W]` and `feat [B, C_e, H, W]` to `out`, all in `dtype`. `distances`
/// (`F32 [B, 4, H, W]`) receives the unrounded normalized distances for [`fdr_edge_feat_bwd`].
#[allow(clippy::too_many_arguments)]
pub fn fdr_edge_summary_fwd(
    ctx: &GpuContext,
    box_logits: &wgpu::Buffer,
    feat: &wgpu::Buffer,
    out: &wgpu::Buffer,
    distances: Option<&wgpu::Buffer>,
    dims @ [_, reg_max, h, w]: [usize; 4],
    c_e: usize,
    offset_scale: f32,
    dtype: DType,
) -> Result<()> {
    const OP: &str = "fdr_edge_summary_fwd";
    check_storage_slots(ctx, 4, OP)?;
    check_dtypes(ctx, &[dtype], OP)?;
    let f = fused_dims(dims, c_e, offset_scale, OP)?;
    check_aligned_storage_fit(ctx, box_logits, f.box_elems, dtype, "fdr_edge_summary_fwd box_logits")?;
    check_aligned_storage_fit(ctx, feat, f.feat_elems, dtype, "fdr_edge_summary_fwd feat")?;
    check_aligned_storage_fit(ctx, out, f.out_elems, dtype, "fdr_edge_summary_fwd out")?;
    if let Some(d) = distances {
        check_aligned_storage_fit(ctx, d, f.pixels * 4, DType::F32, "fdr_edge_summary_fwd distances")?;
    }
    super::check_no_rw_alias(&[Some(box_logits), Some(feat)], &[Some(out), distances], OP)?;
    if f.pixels == 0 {
        return Ok(());
    }
    let k = ctx.kernel(
        &FDR_EDGE_SUMMARY_FWD,
        fused_spec(reg_max, c_e, dtype).bool("SAVE_OFF", distances.is_some()),
    )?;
    let p = push_uz(fdr_summary_params(f.pixels, f.hw, reg_max)?, &[w, h])?.f(offset_scale);
    ctx.dispatch(
        &k,
        &[box_logits, feat, out, distances.unwrap_or(ctx.dummy())],
        &p,
        ctx.grid_1d(f.pixels as u64, 256)?,
    )
}

/// Backward of [`fdr_edge_summary_fwd`] into the box logits, plus their residual gradient `g_res`:
/// `d_box = g_res + J_boxᵀ g`. The gradient of the fused output starts at channel `g_at.0` of a
/// `[B, g_at.1, H, W]` buffer, so it can be read straight out of a wider convolution gradient.
#[allow(clippy::too_many_arguments)]
pub fn fdr_edge_summary_bwd(
    ctx: &GpuContext,
    box_logits: &wgpu::Buffer,
    feat: &wgpu::Buffer,
    g: &wgpu::Buffer,
    g_at: (usize, usize),
    g_res: &wgpu::Buffer,
    d_box: &wgpu::Buffer,
    dims @ [_, reg_max, h, w]: [usize; 4],
    c_e: usize,
    offset_scale: f32,
    dtype: DType,
) -> Result<()> {
    const OP: &str = "fdr_edge_summary_bwd";
    check_storage_slots(ctx, 5, OP)?;
    check_dtypes(ctx, &[dtype], OP)?;
    let f = fused_dims(dims, c_e, offset_scale, OP)?;
    let g_elems = check_grad_channels(g_at, 8 + 4 * c_e, f.pixels, OP)?;
    check_aligned_storage_fit(ctx, box_logits, f.box_elems, dtype, "fdr_edge_summary_bwd box_logits")?;
    check_aligned_storage_fit(ctx, feat, f.feat_elems, dtype, "fdr_edge_summary_bwd feat")?;
    check_aligned_storage_fit(ctx, g, g_elems, dtype, "fdr_edge_summary_bwd g")?;
    check_aligned_storage_fit(ctx, g_res, f.box_elems, dtype, "fdr_edge_summary_bwd g_res")?;
    check_aligned_storage_fit(ctx, d_box, f.box_elems, dtype, "fdr_edge_summary_bwd d_box")?;
    super::check_no_rw_alias(&[Some(box_logits), Some(feat), Some(g), Some(g_res)], &[Some(d_box)], OP)?;
    if f.pixels == 0 {
        return Ok(());
    }
    let k = ctx.kernel(&FDR_EDGE_SUMMARY_BWD, fused_spec(reg_max, c_e, dtype))?;
    let p = push_uz(fdr_summary_params(f.pixels, f.hw, reg_max)?, &[w, h])?.f(offset_scale);
    let p = push_uz(p, &[g_at.0, g_at.1])?;
    ctx.dispatch(&k, &[box_logits, feat, g, g_res, d_box], &p, ctx.grid_1d(f.pixels as u64, 256)?)
}

fn check_grad_channels(
    (lead, ch): (usize, usize),
    need: usize,
    pixels: usize,
    op: &'static str,
) -> Result<usize> {
    shape_error_if!(
        lead.checked_add(need).is_none_or(|end| end > ch),
        format!("{op}: gradient channels {lead}..{lead}+{need} exceed {ch}")
    );
    let n = prod(&[pixels, ch])?;
    check_u32_len(n, op)?;
    Ok(n)
}

/// How far, in pixels, an edge sample can be from its own pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeReach {
    /// Any finite offset of either sign.
    Any,
    /// Distances in `0..=n`, as the normalized summary distances guarantee.
    Forward(usize),
}

/// Gradient of the edge-sampled feature map: `d_feat [B, C_e, H, W]` from the gradient of the four samples,
/// which starts at channel `g_at.0` of a `[B, g_at.1, H, W]` buffer, and `offsets [B, C_off, H, W]` scaled by
/// `offset_scale`. Every pixel gathers from its own row and column, so there are no atomics and `d_feat` is
/// written once, directly in its own dtype. `dtypes` is `[feat, offsets, grad]`.
#[allow(clippy::too_many_arguments)]
pub fn fdr_edge_feat_bwd(
    ctx: &GpuContext,
    offsets: &wgpu::Buffer,
    g: &wgpu::Buffer,
    g_at: (usize, usize),
    d_feat: &wgpu::Buffer,
    dims @ [b, c_e, h, w]: [usize; 4],
    c_off: usize,
    offset_scale: f32,
    reach: EdgeReach,
    [feat_dtype, off_dtype, grad_dtype]: [DType; 3],
) -> Result<()> {
    const OP: &str = "fdr_edge_feat_bwd";
    check_storage_slots(ctx, 3, OP)?;
    check_dtypes(ctx, &[feat_dtype, off_dtype, grad_dtype], OP)?;
    let (hw, _, feat_elems, off_elems, _) = check_edge_dims(dims, c_off, offset_scale, OP)?;
    let g_elems = check_grad_channels(g_at, prod(&[4, c_e])?, prod(&[b, hw])?, OP)?;
    check_aligned_storage_fit(ctx, offsets, off_elems, off_dtype, "fdr_edge_feat_bwd offsets")?;
    check_aligned_storage_fit(ctx, g, g_elems, grad_dtype, "fdr_edge_feat_bwd g")?;
    check_aligned_storage_fit(ctx, d_feat, feat_elems, feat_dtype, "fdr_edge_feat_bwd d_feat")?;
    super::check_no_rw_alias(&[Some(offsets), Some(g)], &[Some(d_feat)], OP)?;
    if feat_elems == 0 {
        return Ok(());
    }
    check_u32_len(feat_elems.max(off_elems), OP)?;
    let cc = [16usize, 8, 4].into_iter().find(|&n| c_e.is_multiple_of(n)).unwrap_or(1);
    let spec = spec_f16_flags(
        Spec::new().u32("CC", cc as u32),
        &[
            ("FEAT_F16", feat_dtype == DType::F16),
            ("OFF_F16", off_dtype == DType::F16),
            ("GRAD_F16", grad_dtype == DType::F16),
        ],
    );
    let k = ctx.kernel(&FDR_EDGE_FEAT_BWD, spec)?;
    let side = h.max(w);
    // A sample `n` pixels away still touches the pixel next to its left tap.
    let (fw, bk) = match reach {
        EdgeReach::Any => (side, side),
        EdgeReach::Forward(n) => (n.saturating_add(1).min(side), 0),
    };
    let threads = prod(&[b, hw, c_e / cc])?;
    let p = push_uz(Params::new(), &[threads, c_e, h, w, c_off])?.f(offset_scale);
    let p = push_uz(p, &[g_at.0, g_at.1, fw, bk])?;
    ctx.dispatch(&k, &[offsets, g, d_feat], &p, ctx.grid_1d(threads as u64, 256)?)
}

/// `Y = (A + B) / 2` over `n` `F16` elements, added in `F32` and rounded once: finite whenever both inputs are,
/// while an `F16` sum of two large gradients is not.
pub fn fdr_half_sum(
    ctx: &GpuContext,
    a: &wgpu::Buffer,
    b: &wgpu::Buffer,
    y: &wgpu::Buffer,
    n: usize,
) -> Result<()> {
    const OP: &str = "fdr_half_sum";
    check_storage_slots(ctx, 3, OP)?;
    check_dtypes(ctx, &[DType::F16], OP)?;
    for buf in [a, b, y] {
        check_aligned_storage_fit(ctx, buf, n, DType::F16, OP)?;
    }
    super::check_no_rw_alias(&[Some(a), Some(b)], &[Some(y)], OP)?;
    if n == 0 {
        return Ok(());
    }
    check_u32_len(n, OP)?;
    let vec4 = n.is_multiple_of(4);
    let units = if vec4 { n / 4 } else { n };
    let k = ctx.kernel(&FDR_HALF_SUM, Spec::new().bool("VEC4", vec4).f16(true))?;
    ctx.dispatch(&k, &[a, b, y], &push_uz(Params::new(), &[units])?, ctx.grid_1d(units as u64, 256)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::portable_wgsl;
    use crate::tests::{ctx, raw_buf, read_dtype, upload_dtype};

    #[test]
    fn half_sum_is_exact_and_never_overflows() {
        let Some(ctx) = ctx() else { return };
        if !ctx.caps().shader_f16 {
            return;
        }
        let max = 65504.0;
        let a = [max, -max, 40000.0, 0.25, f32::NAN, f32::INFINITY, 1.0, -3.0];
        let b = [max, -max, 40000.0, 0.5, 1.0, 1.0, f32::NEG_INFINITY, 3.0];
        let want = [max, -max, 40000.0, 0.375, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0];
        // The vector and the scalar kernel.
        for n in [8, 7] {
            let (ab, bb) = (upload_dtype(&ctx, &a[..n], DType::F16), upload_dtype(&ctx, &b[..n], DType::F16));
            let y = ctx.alloc(DType::F16.bytes(n)).unwrap();
            fdr_half_sum(&ctx, ab.raw(), bb.raw(), y.raw(), n).unwrap();
            for (got, want) in read_dtype(&ctx, y.raw(), n, DType::F16).iter().zip(want) {
                assert!(*got == want || got.is_nan() && want.is_nan(), "n={n}: {got} vs {want}");
            }
            assert!(fdr_half_sum(&ctx, ab.raw(), bb.raw(), ab.raw(), n).is_err(), "aliased output");
            assert!(fdr_half_sum(&ctx, ab.raw(), bb.raw(), y.raw(), n + 9999).is_err(), "short input");
            let wgsl = portable_wgsl(&FDR_HALF_SUM, Spec::new().bool("VEC4", n == 8).f16(true));
            assert!(wgsl.contains("enable f16") && !wgsl.contains("subgroup"), "{wgsl}");
        }
    }

    /// WebGPU binds storage in multiples of 4 bytes, which three `F16` elements are not.
    #[test]
    fn fused_edge_kernels_reject_unaligned_f16_buffers() {
        let Some(ctx) = ctx() else { return };
        if !ctx.caps().shader_f16 {
            return;
        }
        let odd = raw_buf(ctx.wgpu_device(), 6, wgpu::BufferUsages::STORAGE);
        let big = |n: usize| ctx.alloc(n as u64 * 4).unwrap();
        let (x, y) = (big(256), big(256));
        let err = |r: Result<()>| assert!(r.unwrap_err().to_string().contains("multiple of 4"));
        let (f16, f32) = (DType::F16, DType::F32);
        err(fdr_half_sum(&ctx, &odd, x.raw(), y.raw(), 3));
        // `[1, 1, 1, 3]` edge features and `[1, 4·2, 1, 3]` box logits.
        let dims = [1, 2, 1, 3];
        err(fdr_edge_summary_fwd(&ctx, x.raw(), &odd, y.raw(), None, dims, 1, 1.0, f16));
        let g = big(256);
        err(fdr_edge_summary_bwd(&ctx, x.raw(), &odd, g.raw(), (0, 12), g.raw(), y.raw(), dims, 1, 1.0, f16));
        let reach = EdgeReach::Any;
        let dts = [f16, f32, f16];
        err(fdr_edge_feat_bwd(&ctx, x.raw(), g.raw(), (0, 4), &odd, [1, 1, 1, 3], 4, 1.0, reach, dts));
    }
}
