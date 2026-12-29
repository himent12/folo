//! Differentiable WebGPU-portable 2-D bilinear point sampling kernels (`bilinear_pts`):
//! - `bilinear_pts_fwd`: samples `FEAT [B, C, H, W]` (`F32` or `F16`) at pixel-space coordinates
//!   `PX [B, M]`, `PY [B, M]` (`F32`, `M = K · pts`) with `gx = clamp(px / stride - 0.5, 0, W - 1)`,
//!   `gy = clamp(py / stride - 0.5, 0, H - 1)`, writing `[B, K, C · pts]` in `F32` with layout
//!   `[B, K, C, pts]` (4 storage buffers, zero subgroups, zero barriers). For `pts = 1`, this is
//!   `[B, M, C]`; for `pts = 9`, this matches `SparseQueryRefiner::sample_9pt_level` directly with
//!   zero transpose or contiguous copy.
//! - `bilinear_pts_bwd_coords`: atomic-free per-`(b, m)` reduction across `C` computing `D_PX` and/or
//!   `D_PY` (`[B, M]` in `F32`) matching `folo-core`'s exact clamped subgradient
//!   (`0 <= raw <= lim`) and `NaN` propagation (6 storage buffers, zero subgroups, zero barriers).
//! - `bilinear_pts_bwd_mark` + `bilinear_pts_bwd_accum`: bit-exact deterministic two-pass packed
//!   `vec4<u32>` occupancy-bitmap backward computing `D_FEAT` (`[B, C, H, W]` in `F32`) in strictly
//!   ascending `m` order with zero floating-point atomics (`DIRECT` register-accumulated + `C4`
//!   4-channel tiling for `HW <= 2048` up to 16 MiB, else power-of-two bucketed `R <= 128`).

use super::fdr_mhc::{check_storage_buf_fit, check_u32_len};
use crate::DType;
use crate::backend::{ctx_storage_limit, storage_fits_limit};
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::{
    WGSL_MAIN_1D, WGSL_MAIN_64, check_dtypes, check_storage_slots, emit_binds, prod, push_uz, scalar_io,
    spec_f16_flags,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

/// Default upper bound on spatial hash buckets `R` per batch item for [`bilinear_pts_bwd_feat`].
pub const BILINEAR_PTS_DEFAULT_BUCKETS: usize = 128;

/// Maximum spatial size `HW` eligible for the zero-clear, register-accumulated `DIRECT` backward
/// path (`R == HW`) under the default policy when its bitmap fits within [`DIRECT_EXTRA_MAX_BYTES`].
/// Covers `SparseQueryRefiner` 640p `P5` (`20×20 = 400`) and `P4` (`40×40 = 1600`) as well as 800p
/// `P5` (`25×25 = 625`).
const BILINEAR_PTS_DIRECT_MAX_HW: usize = 2048;
const DIRECT_EXTRA_MAX_BYTES: u64 = 16 << 20;

/// Kernel definition for `bilinear_pts_fwd`.
pub(super) static BILINEAR_PTS_FWD: KernelDef =
    KernelDef::generated("bilinear_pts_fwd", &[R, R, R, RW], gen_bilinear_pts_fwd);

/// Kernel definition for `bilinear_pts_bwd_coords`.
pub(super) static BILINEAR_PTS_BWD_COORDS: KernelDef =
    KernelDef::generated("bilinear_pts_bwd_coords", &[R, R, R, R, RW, RW], gen_bilinear_pts_bwd_coords);

/// Kernel definition for `bilinear_pts_bwd_mark`.
pub(super) static BILINEAR_PTS_BWD_MARK: KernelDef =
    KernelDef::generated("bilinear_pts_bwd_mark", &[R, R, RW], gen_bilinear_pts_bwd_mark);

/// Kernel definition for `bilinear_pts_bwd_accum`.
pub(super) static BILINEAR_PTS_BWD_ACCUM: KernelDef =
    KernelDef::generated("bilinear_pts_bwd_accum", &[R, R, R, R, RW], gen_bilinear_pts_bwd_accum);

const NAN_HELPERS: &str = "\
fn is_nan_f(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }\n\
fn qnan_f() -> f32 { let bits = 0x7fc00000u; return bitcast<f32>(bits); }\n";

const COORD_TAPS: &str = "\
  let max_x = f32(w - 1u); let max_y = f32(h - 1u);\n\
  let raw_x = px_v / stride - 0.5; let raw_y = py_v / stride - 0.5;\n\
  let gx = clamp(raw_x, 0.0, max_x); let gy = clamp(raw_y, 0.0, max_y);\n\
  let x0 = min(u32(floor(gx)), w - 1u); let y0 = min(u32(floor(gy)), h - 1u);\n\
  let x1 = min(x0 + 1u, w - 1u); let y1 = min(y0 + 1u, h - 1u);\n\
  let wx1 = gx - f32(x0); let wy1 = gy - f32(y0);\n\
  let wx0 = 1.0 - wx1; let wy0 = 1.0 - wy1;\n\
  let row0 = y0 * w; let row1 = y1 * w;\n\
  let p00 = row0 + x0; let p01 = row0 + x1; let p10 = row1 + x0; let p11 = row1 + x1;\n";

fn gen_bilinear_pts_fwd(spec: &Spec) -> String {
    let feat_f16 = spec.is_f16() && spec.get_bool("FEAT_F16");
    let io = scalar_io("FE", "ld_feat", None, feat_f16);
    let binds = emit_binds(&[("FEAT", "FE"), ("PX", "f32"), ("PY", "f32")], &[("OUT", "f32")]);
    format!(
        "{io}{NAN_HELPERS}{binds}{WGSL_MAIN_1D}\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         \x20 let c_dim = pu(1u); let h = pu(2u); let w = pu(3u); let k = pu(4u); let pts = pu(5u); let stride = pf(6u);\n\
         \x20 let pi = i % pts; let t0 = i / pts; let ci = t0 % c_dim; let bk = t0 / c_dim;\n\
         \x20 let ki = bk % k; let bi = bk / k;\n\
         \x20 let bm = bi * (k * pts) + ki * pts + pi;\n\
         \x20 let px_v = PX[bm]; let py_v = PY[bm];\n\
         \x20 if (is_nan_f(px_v) || is_nan_f(py_v)) {{ OUT[i] = qnan_f(); return; }}\n\
         {COORD_TAPS}\
         \x20 let base = (bi * c_dim + ci) * (h * w);\n\
         \x20 let f00 = ld_feat(FEAT[base + p00]); let f01 = ld_feat(FEAT[base + p01]);\n\
         \x20 let f10 = ld_feat(FEAT[base + p10]); let f11 = ld_feat(FEAT[base + p11]);\n\
         \x20 let w00 = wy0 * wx0; let w01 = wy0 * wx1; let w10 = wy1 * wx0; let w11 = wy1 * wx1;\n\
         \x20 OUT[i] = fma(w11, f11, fma(w10, f10, fma(w01, f01, w00 * f00)));\n\
         }}\n"
    )
}

fn gen_bilinear_pts_bwd_coords(spec: &Spec) -> String {
    let f16 = spec.is_f16();
    let feat_f16 = f16 && spec.get_bool("FEAT_F16");
    let grad_f16 = f16 && spec.get_bool("GRAD_F16");
    let need_px = spec.get_bool("NEED_PX");
    let need_py = spec.get_bool("NEED_PY");

    let io = format!(
        "{}{}",
        scalar_io("FE", "ld_feat", None, feat_f16),
        scalar_io("GE", "ld_grad", None, grad_f16),
    );
    let binds = emit_binds(
        &[("FEAT", "FE"), ("PX", "f32"), ("PY", "f32"), ("GRAD_OUT", "GE")],
        &[("D_PX", "f32"), ("D_PY", "f32")],
    );
    let nan_px = if need_px { "    D_PX[i] = qnan_f();\n" } else { "" };
    let nan_py = if need_py { "    D_PY[i] = qnan_f();\n" } else { "" };
    let early_cond = match (need_px, need_py) {
        (true, true) => "!in_x && !in_y",
        (true, false) => "!in_x",
        (false, true) => "!in_y",
        (false, false) => "true",
    };
    let zero_px = if need_px { " D_PX[i] = 0.0;" } else { "" };
    let zero_py = if need_py { " D_PY[i] = 0.0;" } else { "" };
    let acc_x_init = if need_px { "  var acc_x = 0.0;\n" } else { "" };
    let acc_y_init = if need_py { "  var acc_y = 0.0;\n" } else { "" };
    let acc_x_step = if need_px {
        "    if (in_x) { acc_x = fma(g, wy0 * (f01 - f00) + wy1 * (f11 - f10), acc_x); }\n"
    } else {
        ""
    };
    let acc_y_step = if need_py {
        "    if (in_y) { acc_y = fma(g, wx0 * (f10 - f00) + wx1 * (f11 - f01), acc_y); }\n"
    } else {
        ""
    };
    let store_px = if need_px { "  D_PX[i] = select(0.0, acc_x / stride, in_x);\n" } else { "" };
    let store_py = if need_py { "  D_PY[i] = select(0.0, acc_y / stride, in_y);\n" } else { "" };

    format!(
        "{io}{NAN_HELPERS}{binds}{WGSL_MAIN_1D}\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         \x20 let c_dim = pu(1u); let h = pu(2u); let w = pu(3u); let k = pu(4u); let pts = pu(5u); let stride = pf(6u);\n\
         \x20 let m_len = k * pts; let bi = i / m_len; let m = i - bi * m_len;\n\
         \x20 let px_v = PX[i]; let py_v = PY[i];\n\
         \x20 if (is_nan_f(px_v) || is_nan_f(py_v)) {{\n{nan_px}{nan_py}    return;\n  }}\n\
         {COORD_TAPS}\
         \x20 let in_x = (raw_x >= 0.0) && (raw_x <= max_x);\n\
         \x20 let in_y = (raw_y >= 0.0) && (raw_y <= max_y);\n\
         \x20 if ({early_cond}) {{{zero_px}{zero_py} return; }}\n\
         \x20 let ki = m / pts; let pi = m - ki * pts;\n\
         \x20 let hw = h * w; let f_base = bi * c_dim * hw; let g_base = (bi * k + ki) * c_dim * pts + pi;\n\
         {acc_x_init}{acc_y_init}\
         \x20 for (var c = 0u; c < c_dim; c++) {{\n\
         \x20   let g = ld_grad(GRAD_OUT[g_base + c * pts]);\n\
         \x20   let fc = f_base + c * hw;\n\
         \x20   let f00 = ld_feat(FEAT[fc + p00]); let f01 = ld_feat(FEAT[fc + p01]);\n\
         \x20   let f10 = ld_feat(FEAT[fc + p10]); let f11 = ld_feat(FEAT[fc + p11]);\n\
         {acc_x_step}{acc_y_step}\
         \x20 }}\n\
         {store_px}{store_py}\
         }}\n"
    )
}

fn gen_bilinear_pts_bwd_mark(spec: &Spec) -> String {
    let direct = spec.get_bool("DIRECT");
    let binds = emit_binds(&[("PX", "f32"), ("PY", "f32")], &[("BM", "atomic<u32>")]);
    let bkt = if direct {
        "  let b00 = p00; let b01 = p01; let b10 = p10; let b11 = p11;\n"
    } else {
        "  let b00 = p00 & r_mask; let b01 = p01 & r_mask; let b10 = p10 & r_mask; let b11 = p11 & r_mask;\n"
    };
    format!(
        "{NAN_HELPERS}{binds}{WGSL_MAIN_1D}\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         \x20 let m_len = pu(1u); let h = pu(2u); let w = pu(3u);\n\
         \x20 let words4 = pu(4u); let r_buckets = pu(5u); let r_mask = pu(6u); let stride = pf(7u);\n\
         \x20 let bi = i / m_len; let m = i - bi * m_len;\n\
         \x20 let px_v = PX[i]; let py_v = PY[i];\n\
         \x20 if (is_nan_f(px_v) || is_nan_f(py_v)) {{ return; }}\n\
         \x20 let max_x = f32(w - 1u); let max_y = f32(h - 1u);\n\
         \x20 let gx = clamp(px_v / stride - 0.5, 0.0, max_x); let gy = clamp(py_v / stride - 0.5, 0.0, max_y);\n\
         \x20 let x0 = min(u32(floor(gx)), w - 1u); let y0 = min(u32(floor(gy)), h - 1u);\n\
         \x20 let x1 = min(x0 + 1u, w - 1u); let y1 = min(y0 + 1u, h - 1u);\n\
         \x20 let row0 = y0 * w; let row1 = y1 * w;\n\
         \x20 let p00 = row0 + x0; let p01 = row0 + x1; let p10 = row1 + x0; let p11 = row1 + x1;\n\
         {bkt}\
         \x20 let w_idx = m >> 5u; let bit = 1u << (m & 31u);\n\
         \x20 let base = (bi * words4 + (w_idx >> 2u)) * r_buckets; let sub = w_idx & 3u;\n\
         \x20 atomicOr(&BM[(base + b00) * 4u + sub], bit);\n\
         \x20 if (b01 != b00) {{ atomicOr(&BM[(base + b01) * 4u + sub], bit); }}\n\
         \x20 if (b10 != b00 && b10 != b01) {{ atomicOr(&BM[(base + b10) * 4u + sub], bit); }}\n\
         \x20 if (b11 != b00 && b11 != b01 && b11 != b10) {{ atomicOr(&BM[(base + b11) * 4u + sub], bit); }}\n\
         }}\n"
    )
}

fn emit_accum_word_step(mask_expr: &str, m_base_expr: &str, direct: bool, c4: bool) -> String {
    let hit = match (direct, c4) {
        (true, false) => {
            "          var w_hit = 0.0;\n\
             \x20         if (p00 == bucket) { w_hit += wy0 * wx0; }\n\
             \x20         if (p01 == bucket) { w_hit += wy0 * wx1; }\n\
             \x20         if (p10 == bucket) { w_hit += wy1 * wx0; }\n\
             \x20         if (p11 == bucket) { w_hit += wy1 * wx1; }\n\
             \x20         let g = ld_grad(GRAD_OUT[((bi * k + ki) * c_dim + ci) * pts + pi]);\n\
             \x20         acc = fma(g, w_hit, acc);\n"
        }
        (true, true) => {
            "          var w_hit = 0.0;\n\
             \x20         if (p00 == bucket) { w_hit += wy0 * wx0; }\n\
             \x20         if (p01 == bucket) { w_hit += wy0 * wx1; }\n\
             \x20         if (p10 == bucket) { w_hit += wy1 * wx0; }\n\
             \x20         if (p11 == bucket) { w_hit += wy1 * wx1; }\n\
             \x20         let gb = ((bi * k + ki) * c_dim + c0) * pts + pi;\n\
             \x20         acc0 = fma(ld_grad(GRAD_OUT[gb]), w_hit, acc0);\n\
             \x20         acc1 = fma(ld_grad(GRAD_OUT[gb + pts]), w_hit, acc1);\n\
             \x20         acc2 = fma(ld_grad(GRAD_OUT[gb + 2u * pts]), w_hit, acc2);\n\
             \x20         acc3 = fma(ld_grad(GRAD_OUT[gb + 3u * pts]), w_hit, acc3);\n"
        }
        (false, _) => {
            "          let g = ld_grad(GRAD_OUT[((bi * k + ki) * c_dim + ci) * pts + pi]);\n\
             \x20         if ((p00 & r_mask) == bucket) { D_FEAT[dp0 + p00] = fma(g, wy0 * wx0, D_FEAT[dp0 + p00]); }\n\
             \x20         if ((p01 & r_mask) == bucket) { D_FEAT[dp0 + p01] = fma(g, wy0 * wx1, D_FEAT[dp0 + p01]); }\n\
             \x20         if ((p10 & r_mask) == bucket) { D_FEAT[dp0 + p10] = fma(g, wy1 * wx0, D_FEAT[dp0 + p10]); }\n\
             \x20         if ((p11 & r_mask) == bucket) { D_FEAT[dp0 + p11] = fma(g, wy1 * wx1, D_FEAT[dp0 + p11]); }\n"
        }
    };
    format!(
        "    {{\n\
         \x20     var mask = {mask_expr};\n\
         \x20     if (mask != 0u) {{\n\
         \x20       let m_base = {m_base_expr};\n\
         \x20       loop {{\n\
         \x20         let m = m_base + countTrailingZeros(mask);\n\
         \x20         let px_v = PX[coord_base + m]; let py_v = PY[coord_base + m];\n\
         \x20         let gx = clamp(px_v / stride - 0.5, 0.0, max_x); let gy = clamp(py_v / stride - 0.5, 0.0, max_y);\n\
         \x20         let x0 = min(u32(floor(gx)), w - 1u); let y0 = min(u32(floor(gy)), h - 1u);\n\
         \x20         let x1 = min(x0 + 1u, w - 1u); let y1 = min(y0 + 1u, h - 1u);\n\
         \x20         let wx1 = gx - f32(x0); let wy1 = gy - f32(y0);\n\
         \x20         let wx0 = 1.0 - wx1; let wy0 = 1.0 - wy1;\n\
         \x20         let row0 = y0 * w; let row1 = y1 * w;\n\
         \x20         let p00 = row0 + x0; let p01 = row0 + x1; let p10 = row1 + x0; let p11 = row1 + x1;\n\
         \x20         let ki = m / pts; let pi = m - ki * pts;\n\
         {hit}\
         \x20         mask &= mask - 1u;\n\
         \x20         if (mask == 0u) {{ break; }}\n\
         \x20       }}\n\
         \x20     }}\n\
         \x20   }}\n"
    )
}

fn emit_accum_vec4_step(mv: &str, wg_expr: &str, direct: bool, c4: bool) -> String {
    let mut s =
        format!("  if (({mv}.x | {mv}.y | {mv}.z | {mv}.w) != 0u) {{\n    let mb = ({wg_expr}) << 7u;\n");
    s.push_str(&emit_accum_word_step(&format!("{mv}.x"), "mb", direct, c4));
    s.push_str(&emit_accum_word_step(&format!("{mv}.y"), "mb + 32u", direct, c4));
    s.push_str(&emit_accum_word_step(&format!("{mv}.z"), "mb + 64u", direct, c4));
    s.push_str(&emit_accum_word_step(&format!("{mv}.w"), "mb + 96u", direct, c4));
    s.push_str("  }\n");
    s
}

fn gen_bilinear_pts_bwd_accum(spec: &Spec) -> String {
    let direct = spec.get_bool("DIRECT");
    let c4 = direct && spec.get_bool("C4");
    let grad_f16 = spec.is_f16() && spec.get_bool("GRAD_F16");
    let io = scalar_io("GE", "ld_grad", None, grad_f16);
    let binds = emit_binds(
        &[("GRAD_OUT", "GE"), ("PX", "f32"), ("PY", "f32"), ("BM", "vec4<u32>")],
        &[("D_FEAT", "f32")],
    );
    let mut body = String::from(
        "  let i = linear_id(wid, nwg, lid, 64u); if (i >= pu(0u)) { return; }\n\
         \x20 let d_groups = pu(1u); let c_dim = pu(2u); let h = pu(3u); let w = pu(4u);\n\
         \x20 let k = pu(5u); let pts = pu(6u); let words4 = pu(7u);\n\
         \x20 let r_buckets = pu(8u); let r_mask = pu(9u); let r_shift = pu(10u); let stride = pf(11u);\n\
         \x20 let hw = h * w; let max_x = f32(w - 1u); let max_y = f32(h - 1u);\n",
    );
    if direct {
        body.push_str("  let bucket = i % hw; let bc_g = i / hw; let bi = bc_g / d_groups;\n");
    } else {
        body.push_str("  let bucket = i & r_mask; let bc_g = i >> r_shift; let bi = bc_g / d_groups;\n");
    }
    body.push_str("  let coord_base = bi * (k * pts); let bm_base = bi * words4 * r_buckets + bucket;\n");
    if c4 {
        body.push_str("  let c0 = (bc_g - bi * d_groups) * 4u;\n");
        body.push_str(
            "  let dp0 = (bi * c_dim + c0) * hw; let dp1 = dp0 + hw; let dp2 = dp1 + hw; let dp3 = dp2 + hw;\n",
        );
        body.push_str("  var acc0 = 0.0; var acc1 = 0.0; var acc2 = 0.0; var acc3 = 0.0;\n");
    } else {
        body.push_str("  let ci = bc_g - bi * d_groups; let dp0 = bc_g * hw;\n");
        if direct {
            body.push_str("  var acc = 0.0;\n");
        }
    }
    body.push_str("  var wg = 0u;\n  while (wg + 1u < words4) {\n");
    body.push_str("    let mv0 = BM[bm_base + wg * r_buckets];\n");
    body.push_str("    let mv1 = BM[bm_base + (wg + 1u) * r_buckets];\n");
    body.push_str(&emit_accum_vec4_step("mv0", "wg", direct, c4));
    body.push_str(&emit_accum_vec4_step("mv1", "wg + 1u", direct, c4));
    body.push_str("    wg += 2u;\n  }\n  if (wg < words4) {\n");
    body.push_str("    let mv0 = BM[bm_base + wg * r_buckets];\n");
    body.push_str(&emit_accum_vec4_step("mv0", "wg", direct, c4));
    body.push_str("  }\n");
    if direct {
        if c4 {
            body.push_str(
                "  D_FEAT[dp0 + bucket] = acc0; D_FEAT[dp1 + bucket] = acc1;\n\
                 \x20 D_FEAT[dp2 + bucket] = acc2; D_FEAT[dp3 + bucket] = acc3;\n",
            );
        } else {
            body.push_str("  D_FEAT[dp0 + bucket] = acc;\n");
        }
    }
    format!("{io}{binds}{WGSL_MAIN_64}{body}}}\n")
}

/// Selects `(r_buckets, direct, bm_words, bm_bytes)` for the packed `vec4<u32>` backward occupancy
/// bitmap `[B, ceil(ceil(M / 32) / 4), R, 4]` under `ctx`'s effective storage binding limit, or
/// `None` if even `R = 1` does not fit.
pub fn bilinear_pts_bwd_buckets(
    ctx: &GpuContext,
    b: usize,
    hw: usize,
    m: usize,
    max_buckets: usize,
) -> Option<(usize, bool, usize, u64)> {
    if b == 0 || hw == 0 || m == 0 {
        return None;
    }
    let cap_max = if max_buckets == 0 { BILINEAR_PTS_DEFAULT_BUCKETS } else { max_buckets };
    let words4 = m.div_ceil(32).div_ceil(4);
    let limit = ctx_storage_limit(ctx);
    let try_fit = |r: usize| -> Option<(usize, usize, u64)> {
        let bm_words = b.checked_mul(words4)?.checked_mul(r)?.checked_mul(4)?;
        if bm_words > u32::MAX as usize {
            return None;
        }
        let bm_bytes = (bm_words as u64).checked_mul(4)?;
        storage_fits_limit(limit, bm_bytes).then_some((r, bm_words, bm_bytes))
    };
    if hw <= cap_max
        && let Some((r, bm_words, bm_bytes)) = try_fit(hw)
    {
        return Some((r, true, bm_words, bm_bytes));
    }
    if hw <= 1 {
        return None;
    }
    let cap = (hw - 1).min(cap_max);
    let mut r = 1usize << (usize::BITS - 1 - cap.leading_zeros());
    while r >= 1 {
        if let Some((r, bm_words, bm_bytes)) = try_fit(r) {
            return Some((r, false, bm_words, bm_bytes));
        }
        r >>= 1;
    }
    None
}

/// Default bucket policy for [`bilinear_pts_bwd_feat`] and [`crate::try_bilinear_pts_sample`]:
/// uses `DIRECT` (`R == HW`) for `HW <= 128` whenever it fits device limits, additionally promotes
/// `129 <= HW <= 2048` (640p `P5` `20×20` and `P4` `40×40`) to `DIRECT` when its bitmap is at most
/// 16 MiB and fits device limits, and otherwise falls back to [`bilinear_pts_bwd_buckets`] with
/// [`BILINEAR_PTS_DEFAULT_BUCKETS`].
pub fn bilinear_pts_bwd_default_buckets(
    ctx: &GpuContext,
    b: usize,
    hw: usize,
    m: usize,
) -> Option<(usize, bool, usize, u64)> {
    if hw > BILINEAR_PTS_DEFAULT_BUCKETS
        && hw <= BILINEAR_PTS_DIRECT_MAX_HW
        && let Some((r, true, bm_words, bm_bytes)) =
            bilinear_pts_bwd_buckets(ctx, b, hw, m, BILINEAR_PTS_DIRECT_MAX_HW)
        && bm_bytes <= DIRECT_EXTRA_MAX_BYTES
    {
        return Some((r, true, bm_words, bm_bytes));
    }
    bilinear_pts_bwd_buckets(ctx, b, hw, m, BILINEAR_PTS_DEFAULT_BUCKETS)
}

fn check_bilinear_dims(
    [b, c, h, w]: [usize; 4],
    k: usize,
    pts: usize,
    stride: f32,
    op: &'static str,
) -> Result<(usize, usize, usize, usize, usize)> {
    shape_error_if!(pts == 0, format!("{op}: pts must be >= 1, got 0"));
    shape_error_if!(
        !stride.is_finite() || stride <= 0.0,
        format!("{op}: stride must be finite and > 0, got {stride}")
    );
    let hw = prod(&[h, w])?;
    let m = prod(&[k, pts])?;
    let coord_elems = prod(&[b, m])?;
    let feat_elems = prod(&[b, c, hw])?;
    let out_elems = prod(&[b, k, c, pts])?;
    shape_error_if!(
        out_elems > 0 && hw == 0,
        format!("{op}: cannot sample non-empty output from empty spatial map {h}x{w}")
    );
    Ok((hw, m, coord_elems, feat_elems, out_elems))
}

fn check_aligned_storage_fit(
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

/// Single-dispatch WebGPU-portable 2-D bilinear point sampling forward:
/// `FEAT [B, C, H, W]` (`F32` or `F16`) + `PX [B, K·pts]` (`F32`) + `PY [B, K·pts]` (`F32`) ->
/// `OUT [B, K, C·pts]` (`F32`, layout `[B, K, C, pts]`).
#[allow(clippy::too_many_arguments)]
pub fn bilinear_pts_fwd(
    ctx: &GpuContext,
    feat: &wgpu::Buffer,
    px: &wgpu::Buffer,
    py: &wgpu::Buffer,
    out: &wgpu::Buffer,
    [b, c, h, w]: [usize; 4],
    k: usize,
    pts: usize,
    stride: f32,
    feat_dtype: DType,
) -> Result<()> {
    const OP: &str = "bilinear_pts_fwd";
    check_storage_slots(ctx, 4, OP)?;
    check_dtypes(ctx, &[feat_dtype], OP)?;
    let (_, _, coord_elems, feat_elems, out_elems) = check_bilinear_dims([b, c, h, w], k, pts, stride, OP)?;
    check_aligned_storage_fit(ctx, feat, feat_elems, feat_dtype, "bilinear_pts_fwd feat")?;
    check_aligned_storage_fit(ctx, px, coord_elems, DType::F32, "bilinear_pts_fwd px")?;
    check_aligned_storage_fit(ctx, py, coord_elems, DType::F32, "bilinear_pts_fwd py")?;
    check_aligned_storage_fit(ctx, out, out_elems, DType::F32, "bilinear_pts_fwd out")?;
    if out_elems == 0 {
        return Ok(());
    }
    check_u32_len(feat_elems.max(coord_elems).max(out_elems), OP)?;

    let spec = spec_f16_flags(Spec::new(), &[("FEAT_F16", feat_dtype == DType::F16)]);
    let kern = ctx.kernel(&BILINEAR_PTS_FWD, spec)?;
    let p = push_uz(Params::new(), &[out_elems, c, h, w, k, pts])?.f(stride);
    ctx.dispatch(&kern, &[feat, px, py, out], &p, ctx.grid_1d(out_elems as u64, 256)?)
}

/// Atomic-free coordinate backward for `bilinear_pts`: computes `d_px` and/or `d_py` (`[B, K·pts]`
/// in `F32`) matching `folo-core`'s exact clamped subgradient.
#[allow(clippy::too_many_arguments)]
pub fn bilinear_pts_bwd_coords(
    ctx: &GpuContext,
    feat: &wgpu::Buffer,
    px: &wgpu::Buffer,
    py: &wgpu::Buffer,
    grad_out: &wgpu::Buffer,
    d_px: Option<&wgpu::Buffer>,
    d_py: Option<&wgpu::Buffer>,
    [b, c, h, w]: [usize; 4],
    k: usize,
    pts: usize,
    stride: f32,
    [feat_dtype, grad_dtype]: [DType; 2],
) -> Result<()> {
    const OP: &str = "bilinear_pts_bwd_coords";
    let (need_px, need_py) = (d_px.is_some(), d_py.is_some());
    check_storage_slots(ctx, 6, OP)?;
    check_dtypes(ctx, &[feat_dtype, grad_dtype], OP)?;
    let (hw, _, coord_elems, feat_elems, out_elems) = check_bilinear_dims([b, c, h, w], k, pts, stride, OP)?;
    check_aligned_storage_fit(ctx, feat, feat_elems, feat_dtype, "bilinear_pts_bwd_coords feat")?;
    check_aligned_storage_fit(ctx, px, coord_elems, DType::F32, "bilinear_pts_bwd_coords px")?;
    check_aligned_storage_fit(ctx, py, coord_elems, DType::F32, "bilinear_pts_bwd_coords py")?;
    check_aligned_storage_fit(ctx, grad_out, out_elems, grad_dtype, "bilinear_pts_bwd_coords grad_out")?;
    if let Some(buf) = d_px {
        check_aligned_storage_fit(ctx, buf, coord_elems, DType::F32, "bilinear_pts_bwd_coords d_px")?;
    }
    if let Some(buf) = d_py {
        check_aligned_storage_fit(ctx, buf, coord_elems, DType::F32, "bilinear_pts_bwd_coords d_py")?;
    }
    if (!need_px && !need_py) || coord_elems == 0 {
        return Ok(());
    }
    if c == 0 || hw == 0 {
        let bytes = DType::F32.bytes(coord_elems);
        if let Some(buf) = d_px {
            ctx.clear(buf, bytes);
        }
        if let Some(buf) = d_py {
            ctx.clear(buf, bytes);
        }
        return Ok(());
    }
    check_u32_len(feat_elems.max(coord_elems).max(out_elems), OP)?;

    let spec = spec_f16_flags(
        Spec::new().bool("NEED_PX", need_px).bool("NEED_PY", need_py),
        &[("FEAT_F16", feat_dtype == DType::F16), ("GRAD_F16", grad_dtype == DType::F16)],
    );
    let kern = ctx.kernel(&BILINEAR_PTS_BWD_COORDS, spec)?;
    let p = push_uz(Params::new(), &[coord_elems, c, h, w, k, pts])?.f(stride);
    let d = ctx.dummy();
    ctx.dispatch(
        &kern,
        &[feat, px, py, grad_out, d_px.unwrap_or(d), d_py.unwrap_or(d)],
        &p,
        ctx.grid_1d(coord_elems as u64, 256)?,
    )
}

/// Bit-exact deterministic two-pass packed `vec4<u32>` occupancy-bitmap feature backward for
/// `bilinear_pts`: computes `d_feat_f32` (`[B, C, H, W]` in `F32`) in strictly ascending `m` order
/// with zero floating-point atomics.
#[allow(clippy::too_many_arguments)]
pub fn bilinear_pts_bwd_feat(
    ctx: &GpuContext,
    px: &wgpu::Buffer,
    py: &wgpu::Buffer,
    grad_out: &wgpu::Buffer,
    d_feat_f32: &wgpu::Buffer,
    [b, c, h, w]: [usize; 4],
    k: usize,
    pts: usize,
    stride: f32,
    grad_dtype: DType,
) -> Result<()> {
    bilinear_pts_bwd_feat_with_policy(
        ctx,
        px,
        py,
        grad_out,
        d_feat_f32,
        [b, c, h, w],
        k,
        pts,
        stride,
        grad_dtype,
        None,
    )
}

/// Like [`bilinear_pts_bwd_feat`] with an explicit bucket cap `max_buckets`.
#[allow(clippy::too_many_arguments)]
pub fn bilinear_pts_bwd_feat_with_buckets(
    ctx: &GpuContext,
    px: &wgpu::Buffer,
    py: &wgpu::Buffer,
    grad_out: &wgpu::Buffer,
    d_feat_f32: &wgpu::Buffer,
    dims: [usize; 4],
    k: usize,
    pts: usize,
    stride: f32,
    grad_dtype: DType,
    max_buckets: usize,
) -> Result<()> {
    bilinear_pts_bwd_feat_with_policy(
        ctx,
        px,
        py,
        grad_out,
        d_feat_f32,
        dims,
        k,
        pts,
        stride,
        grad_dtype,
        Some(max_buckets),
    )
}

#[allow(clippy::too_many_arguments)]
fn bilinear_pts_bwd_feat_with_policy(
    ctx: &GpuContext,
    px: &wgpu::Buffer,
    py: &wgpu::Buffer,
    grad_out: &wgpu::Buffer,
    d_feat_f32: &wgpu::Buffer,
    [b, c, h, w]: [usize; 4],
    k: usize,
    pts: usize,
    stride: f32,
    grad_dtype: DType,
    explicit_max_buckets: Option<usize>,
) -> Result<()> {
    const OP: &str = "bilinear_pts_bwd_feat";
    check_storage_slots(ctx, 5, OP)?;
    check_dtypes(ctx, &[grad_dtype], OP)?;
    let (hw, m, coord_elems, feat_elems, out_elems) = check_bilinear_dims([b, c, h, w], k, pts, stride, OP)?;
    check_aligned_storage_fit(ctx, px, coord_elems, DType::F32, "bilinear_pts_bwd_feat px")?;
    check_aligned_storage_fit(ctx, py, coord_elems, DType::F32, "bilinear_pts_bwd_feat py")?;
    check_aligned_storage_fit(ctx, grad_out, out_elems, grad_dtype, "bilinear_pts_bwd_feat grad_out")?;
    check_aligned_storage_fit(ctx, d_feat_f32, feat_elems, DType::F32, "bilinear_pts_bwd_feat d_feat")?;
    if feat_elems == 0 {
        return Ok(());
    }
    if m == 0 {
        ctx.clear(d_feat_f32, DType::F32.bytes(feat_elems));
        return Ok(());
    }
    check_u32_len(feat_elems.max(coord_elems).max(out_elems), OP)?;

    let plan = match explicit_max_buckets {
        Some(max_b) => bilinear_pts_bwd_buckets(ctx, b, hw, m, max_b),
        None => bilinear_pts_bwd_default_buckets(ctx, b, hw, m),
    };
    let Some((r_buckets, direct, _bm_words, bm_bytes)) = plan else {
        return Err(GpuError::Limit(format!(
            "{OP}: bitmap for ({b}, {hw}, {m}) exceeds storage buffer limits"
        )));
    };
    let words4 = m.div_ceil(32).div_ceil(4);
    let c4 = direct && c.is_multiple_of(4) && b.saturating_mul(c / 4).saturating_mul(r_buckets) >= 4096;
    let d_groups = if c4 { c / 4 } else { c };
    let invoc = prod(&[b, d_groups, r_buckets])?;
    check_u32_len(invoc, OP)?;

    let bm = ctx.alloc(bm_bytes.max(16))?;
    ctx.clear(bm.raw(), bm_bytes);
    if !direct {
        ctx.clear(d_feat_f32, DType::F32.bytes(feat_elems));
    }

    let r_mask = r_buckets - 1;
    let r_shift = r_buckets.trailing_zeros() as usize;

    let mark_k = ctx.kernel(&BILINEAR_PTS_BWD_MARK, Spec::new().bool("DIRECT", direct))?;
    let mark_p = push_uz(Params::new(), &[coord_elems, m, h, w, words4, r_buckets, r_mask])?.f(stride);
    ctx.dispatch(&mark_k, &[px, py, bm.raw()], &mark_p, ctx.grid_1d(coord_elems as u64, 256)?)?;

    let accum_spec = spec_f16_flags(
        Spec::new().bool("DIRECT", direct).bool("C4", c4),
        &[("GRAD_F16", grad_dtype == DType::F16)],
    );
    let accum_k = ctx.kernel(&BILINEAR_PTS_BWD_ACCUM, accum_spec)?;
    let accum_p =
        push_uz(Params::new(), &[invoc, d_groups, c, h, w, k, pts, words4, r_buckets, r_mask, r_shift])?
            .f(stride);
    ctx.dispatch(
        &accum_k,
        &[grad_out, px, py, bm.raw(), d_feat_f32],
        &accum_p,
        ctx.grid_1d(invoc as u64, 64)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{assert_close_slice, assert_no_const_nonfinite};
    use crate::pipeline::portable_wgsl;
    use crate::tests::{ctx, f16_round, read_pod, upload_dtype, upload_pod};
    use folo_core::rng::Rng;

    #[test]
    fn bilinear_pts_wgsl_is_portable_and_clean() {
        for ff in [false, true] {
            let s = spec_f16_flags(Spec::new(), &[("FEAT_F16", ff)]);
            let wgsl = portable_wgsl(&BILINEAR_PTS_FWD, s);
            assert!(!wgsl.contains("workgroupBarrier"), "unexpected barrier:\n{wgsl}");
            assert!(!wgsl.contains("atomic"), "unexpected atomic:\n{wgsl}");
            assert_eq!(wgsl.contains("enable f16"), ff);
            assert_no_const_nonfinite(&wgsl, "bilinear_pts_fwd");
        }
        for (npx, npy) in [(true, false), (false, true), (true, true)] {
            for (ff, gf) in [(false, false), (true, false), (false, true), (true, true)] {
                let s = spec_f16_flags(
                    Spec::new().bool("NEED_PX", npx).bool("NEED_PY", npy),
                    &[("FEAT_F16", ff), ("GRAD_F16", gf)],
                );
                let wgsl = portable_wgsl(&BILINEAR_PTS_BWD_COORDS, s);
                assert!(!wgsl.contains("workgroupBarrier"), "unexpected barrier:\n{wgsl}");
                assert!(!wgsl.contains("atomic"), "unexpected atomic:\n{wgsl}");
                assert_eq!(wgsl.contains("enable f16"), ff || gf);
                assert_no_const_nonfinite(&wgsl, "bilinear_pts_bwd_coords");
            }
        }
        for direct in [false, true] {
            let sm = portable_wgsl(&BILINEAR_PTS_BWD_MARK, Spec::new().bool("DIRECT", direct));
            assert!(!sm.contains("workgroupBarrier"));
            assert!(sm.contains("atomicOr"));
            assert!(!sm.contains("atomicCompareExchangeWeak"));
            assert_no_const_nonfinite(&sm, "bilinear_pts_bwd_mark");
            for c4 in [false, true] {
                if c4 && !direct {
                    continue;
                }
                for gf in [false, true] {
                    let s = spec_f16_flags(
                        Spec::new().bool("DIRECT", direct).bool("C4", c4),
                        &[("GRAD_F16", gf)],
                    );
                    let sa = portable_wgsl(&BILINEAR_PTS_BWD_ACCUM, s);
                    assert!(!sa.contains("workgroupBarrier"));
                    assert!(sa.contains("countTrailingZeros"));
                    assert!(!sa.contains("atomic"));
                    assert_eq!(sa.contains("enable f16"), gf);
                    assert_no_const_nonfinite(&sa, "bilinear_pts_bwd_accum");
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_ref(
        feat: &[f32],
        px: &[f32],
        py: &[f32],
        grad_out: &[f32],
        [b, c, h, w]: [usize; 4],
        k: usize,
        pts: usize,
        stride: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let hw = h * w;
        let m_len = k * pts;
        let mut out = vec![0.0f32; b * k * c * pts];
        let mut df = vec![0.0f64; b * c * hw];
        let mut dpx = vec![0.0f32; b * m_len];
        let mut dpy = vec![0.0f32; b * m_len];
        let max_x = (w - 1) as f32;
        let max_y = (h - 1) as f32;
        for bi in 0..b {
            for m in 0..m_len {
                let ki = m / pts;
                let pi = m % pts;
                let px_v = px[bi * m_len + m];
                let py_v = py[bi * m_len + m];
                if px_v.is_nan() || py_v.is_nan() {
                    for ci in 0..c {
                        out[((bi * k + ki) * c + ci) * pts + pi] = f32::NAN;
                    }
                    dpx[bi * m_len + m] = f32::NAN;
                    dpy[bi * m_len + m] = f32::NAN;
                    continue;
                }
                let raw_x = px_v / stride - 0.5;
                let raw_y = py_v / stride - 0.5;
                let gx = raw_x.clamp(0.0, max_x);
                let gy = raw_y.clamp(0.0, max_y);
                let x0 = (gx.floor() as usize).min(w - 1);
                let y0 = (gy.floor() as usize).min(h - 1);
                let x1 = (x0 + 1).min(w - 1);
                let y1 = (y0 + 1).min(h - 1);
                let wx1 = gx - x0 as f32;
                let wy1 = gy - y0 as f32;
                let wx0 = 1.0 - wx1;
                let wy0 = 1.0 - wy1;
                let (p00, p01, p10, p11) = (y0 * w + x0, y0 * w + x1, y1 * w + x0, y1 * w + x1);
                let in_x = raw_x >= 0.0 && raw_x <= max_x;
                let in_y = raw_y >= 0.0 && raw_y <= max_y;
                let mut ax = 0.0f64;
                let mut ay = 0.0f64;
                for ci in 0..c {
                    let fc = (bi * c + ci) * hw;
                    let oi = ((bi * k + ki) * c + ci) * pts + pi;
                    let (f00, f01, f10, f11) =
                        (feat[fc + p00], feat[fc + p01], feat[fc + p10], feat[fc + p11]);
                    out[oi] = (wy0 * wx0) * f00 + (wy0 * wx1) * f01 + (wy1 * wx0) * f10 + (wy1 * wx1) * f11;
                    let g = grad_out[oi];
                    df[fc + p00] += f64::from(g * (wy0 * wx0));
                    df[fc + p01] += f64::from(g * (wy0 * wx1));
                    df[fc + p10] += f64::from(g * (wy1 * wx0));
                    df[fc + p11] += f64::from(g * (wy1 * wx1));
                    if in_x {
                        ax += f64::from(g) * f64::from(wy0 * (f01 - f00) + wy1 * (f11 - f10));
                    }
                    if in_y {
                        ay += f64::from(g) * f64::from(wx0 * (f10 - f00) + wx1 * (f11 - f01));
                    }
                }
                dpx[bi * m_len + m] = if in_x { (ax / f64::from(stride)) as f32 } else { 0.0 };
                dpy[bi * m_len + m] = if in_y { (ay / f64::from(stride)) as f32 } else { 0.0 };
            }
        }
        (out, df.into_iter().map(|v| v as f32).collect(), dpx, dpy)
    }

    #[test]
    fn bilinear_pts_raw_kernels_match_cpu_f32_and_f16() {
        let Some(ctx) = ctx() else { return };
        if ctx.caps().max_storage_buffers < 6 {
            return;
        }
        let mut rng = Rng::seed(5501);
        for &(b, c, h, w, k, pts, stride) in &[
            (2usize, 8usize, 6usize, 7usize, 5usize, 9usize, 8.0f32),
            (2, 16, 40, 40, 17, 9, 16.0), // DIRECT + C4 eligible (HW=1600)
            (1, 8, 60, 60, 12, 9, 8.0),   // BUCKETED (HW=3600 > 2048)
            (1, 4, 1, 1, 4, 9, 32.0),     // 1x1 heavy collision
            (2, 6, 5, 4, 13, 1, 1.0),     // general pts=1 ([B, M, C])
        ] {
            let hw = h * w;
            let m = k * pts;
            let feat: Vec<f32> = (0..b * c * hw).map(|_| rng.uniform(-2.0, 2.0)).collect();
            let px: Vec<f32> = (0..b * m).map(|_| rng.uniform(-4.0, (w as f32 + 1.0) * stride)).collect();
            let py: Vec<f32> = (0..b * m).map(|_| rng.uniform(-4.0, (h as f32 + 1.0) * stride)).collect();
            let grad: Vec<f32> = (0..b * k * c * pts).map(|_| rng.uniform(-1.0, 1.0)).collect();
            let (w_out, w_df, w_dpx, w_dpy) = cpu_ref(&feat, &px, &py, &grad, [b, c, h, w], k, pts, stride);

            let (fb, pxb, pyb, gb) = (
                upload_pod(&ctx, &feat),
                upload_pod(&ctx, &px),
                upload_pod(&ctx, &py),
                upload_pod(&ctx, &grad),
            );
            let out_b = ctx.alloc(DType::F32.bytes(w_out.len())).unwrap();
            let df_b = ctx.alloc(DType::F32.bytes(feat.len())).unwrap();
            let dpx_b = ctx.alloc(DType::F32.bytes(px.len())).unwrap();
            let dpy_b = ctx.alloc(DType::F32.bytes(py.len())).unwrap();

            bilinear_pts_fwd(
                &ctx,
                fb.raw(),
                pxb.raw(),
                pyb.raw(),
                out_b.raw(),
                [b, c, h, w],
                k,
                pts,
                stride,
                DType::F32,
            )
            .unwrap();
            bilinear_pts_bwd_coords(
                &ctx,
                fb.raw(),
                pxb.raw(),
                pyb.raw(),
                gb.raw(),
                Some(dpx_b.raw()),
                Some(dpy_b.raw()),
                [b, c, h, w],
                k,
                pts,
                stride,
                [DType::F32, DType::F32],
            )
            .unwrap();
            bilinear_pts_bwd_feat(
                &ctx,
                pxb.raw(),
                pyb.raw(),
                gb.raw(),
                df_b.raw(),
                [b, c, h, w],
                k,
                pts,
                stride,
                DType::F32,
            )
            .unwrap();
            assert_close_slice(&read_pod(&ctx, out_b.raw(), w_out.len()), &w_out, ..=1e-5, "bpts fwd");
            assert_close_slice(&read_pod(&ctx, df_b.raw(), feat.len()), &w_df, ..=5e-5, "bpts d_feat");
            assert_close_slice(&read_pod(&ctx, dpx_b.raw(), px.len()), &w_dpx, ..=3e-5, "bpts d_px");
            assert_close_slice(&read_pod(&ctx, dpy_b.raw(), py.len()), &w_dpy, ..=3e-5, "bpts d_py");

            if ctx.caps().shader_f16 && h > 1 && hw <= 1600 {
                let (f16, g16) = (f16_round(&feat), f16_round(&grad));
                let (w16_out, w16_df, w16_dpx, w16_dpy) =
                    cpu_ref(&f16, &px, &py, &g16, [b, c, h, w], k, pts, stride);
                let (fb16, gb16) =
                    (upload_dtype(&ctx, &feat, DType::F16), upload_dtype(&ctx, &grad, DType::F16));
                bilinear_pts_fwd(
                    &ctx,
                    fb16.raw(),
                    pxb.raw(),
                    pyb.raw(),
                    out_b.raw(),
                    [b, c, h, w],
                    k,
                    pts,
                    stride,
                    DType::F16,
                )
                .unwrap();
                bilinear_pts_bwd_coords(
                    &ctx,
                    fb16.raw(),
                    pxb.raw(),
                    pyb.raw(),
                    gb16.raw(),
                    Some(dpx_b.raw()),
                    Some(dpy_b.raw()),
                    [b, c, h, w],
                    k,
                    pts,
                    stride,
                    [DType::F16, DType::F16],
                )
                .unwrap();
                bilinear_pts_bwd_feat(
                    &ctx,
                    pxb.raw(),
                    pyb.raw(),
                    gb16.raw(),
                    df_b.raw(),
                    [b, c, h, w],
                    k,
                    pts,
                    stride,
                    DType::F16,
                )
                .unwrap();
                assert_close_slice(
                    &read_pod(&ctx, out_b.raw(), w_out.len()),
                    &w16_out,
                    ..=2e-5,
                    "bpts f16 fwd",
                );
                assert_close_slice(&read_pod(&ctx, df_b.raw(), feat.len()), &w16_df, ..=1e-4, "bpts f16 df");
                assert_close_slice(&read_pod(&ctx, dpx_b.raw(), px.len()), &w16_dpx, ..=1e-4, "bpts f16 dpx");
                assert_close_slice(&read_pod(&ctx, dpy_b.raw(), py.len()), &w16_dpy, ..=1e-4, "bpts f16 dpy");
            }
        }
    }
}
