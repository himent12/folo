//! WGSL shader generators for the fused differentiable 2-D bilinear point sampler
//! (`bilinear_pts_fwd`, `bilinear_pts_bwd_coords`, `bilinear_pts_bwd_mark`, `bilinear_pts_bwd_accum`).

use crate::kernels::{WGSL_MAIN_1D, WGSL_MAIN_64, emit_binds, scalar_io};
use crate::pipeline::Spec;

const NAN_HELPERS: &str = "\
fn is_nan_f(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }\n\
fn clamp_nan0(x: f32, lim: f32) -> f32 { return select(clamp(x, 0.0, lim), 0.0, is_nan_f(x)); }\n";

const COORD_TAPS: &str = "\
  let max_x = f32(w - 1u); let max_y = f32(h - 1u); let raw_x = px_v / stride - 0.5; let raw_y = py_v / stride - 0.5;\n\
  let gx = clamp_nan0(raw_x, max_x); let gy = clamp_nan0(raw_y, max_y);\n\
  let x0 = min(u32(floor(gx)), w - 1u); let y0 = min(u32(floor(gy)), h - 1u); let x1 = min(x0 + 1u, w - 1u); let y1 = min(y0 + 1u, h - 1u);\n\
  let wx1 = gx - f32(x0); let wy1 = gy - f32(y0); let wx0 = 1.0 - wx1; let wy0 = 1.0 - wy1;\n\
  let row0 = y0 * w; let row1 = y1 * w; let p00 = row0 + x0; let p01 = row0 + x1; let p10 = row1 + x0; let p11 = row1 + x1;\n";

pub(super) fn gen_bilinear_pts_fwd(spec: &Spec) -> String {
    format!(
        "{}{NAN_HELPERS}{}{WGSL_MAIN_1D}\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         \x20 let c_dim = pu(1u); let h = pu(2u); let w = pu(3u); let k = pu(4u); let pts = pu(5u); let stride = pf(6u);\n\
         \x20 let pi = i % pts; let t0 = i / pts; let ci = t0 % c_dim; let bk = t0 / c_dim; let ki = bk % k; let bi = bk / k;\n\
         \x20 let bm = bi * (k * pts) + ki * pts + pi; let px_v = PX[bm]; let py_v = PY[bm];\n{COORD_TAPS}\
         \x20 let base = (bi * c_dim + ci) * (h * w);\n\
         \x20 let f00 = ld_feat(FEAT[base + p00]); let f01 = ld_feat(FEAT[base + p01]); let f10 = ld_feat(FEAT[base + p10]); let f11 = ld_feat(FEAT[base + p11]);\n\
         \x20 OUT[i] = fma(wy1 * wx1, f11, fma(wy1 * wx0, f10, fma(wy0 * wx1, f01, (wy0 * wx0) * f00)));\n}}\n",
        scalar_io("FE", "ld_feat", None, spec.is_f16() && spec.get_bool("FEAT_F16")),
        emit_binds(&[("FEAT", "FE"), ("PX", "f32"), ("PY", "f32")], &[("OUT", "f32")]),
    )
}

pub(super) fn gen_bilinear_pts_bwd_coords(spec: &Spec) -> String {
    let (f16, npx, npy) = (spec.is_f16(), spec.get_bool("NEED_PX"), spec.get_bool("NEED_PY"));
    let early = match (npx, npy) {
        (true, true) => "!in_x && !in_y",
        (true, false) => "!in_x",
        (false, true) => "!in_y",
        (false, false) => "true",
    };
    format!(
        "{}{}{NAN_HELPERS}{}{WGSL_MAIN_1D}\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         \x20 let c_dim = pu(1u); let h = pu(2u); let w = pu(3u); let k = pu(4u); let pts = pu(5u); let stride = pf(6u);\n\
         \x20 let m_len = k * pts; let bi = i / m_len; let m = i - bi * m_len; let px_v = PX[i]; let py_v = PY[i];\n{COORD_TAPS}\
         \x20 let in_x = !is_nan_f(raw_x) && (raw_x >= 0.0) && (raw_x <= max_x); let in_y = !is_nan_f(raw_y) && (raw_y >= 0.0) && (raw_y <= max_y);\n\
         \x20 if ({early}) {{{}{} return; }}\n\
         \x20 let ki = m / pts; let pi = m - ki * pts; let hw = h * w; let f_base = bi * c_dim * hw; let g_base = (bi * k + ki) * c_dim * pts + pi;\n\
         {}{}\x20 for (var c = 0u; c < c_dim; c++) {{\n\
         \x20   let g = ld_grad(GRAD_OUT[g_base + c * pts]); let fc = f_base + c * hw;\n\
         \x20   let f00 = ld_feat(FEAT[fc + p00]); let f01 = ld_feat(FEAT[fc + p01]); let f10 = ld_feat(FEAT[fc + p10]); let f11 = ld_feat(FEAT[fc + p11]);\n\
         {}{}\x20 }}\n{}{}}}\n",
        scalar_io("FE", "ld_feat", None, f16 && spec.get_bool("FEAT_F16")),
        scalar_io("GE", "ld_grad", None, f16 && spec.get_bool("GRAD_F16")),
        emit_binds(
            &[("FEAT", "FE"), ("PX", "f32"), ("PY", "f32"), ("GRAD_OUT", "GE")],
            &[("D_PX", "f32"), ("D_PY", "f32")]
        ),
        if npx { " D_PX[i] = 0.0;" } else { "" },
        if npy { " D_PY[i] = 0.0;" } else { "" },
        if npx { "  var acc_x = 0.0;\n" } else { "" },
        if npy { "  var acc_y = 0.0;\n" } else { "" },
        if npx {
            "    if (in_x) { acc_x = fma(g, wy0 * (f01 - f00) + wy1 * (f11 - f10), acc_x); }\n"
        } else {
            ""
        },
        if npy {
            "    if (in_y) { acc_y = fma(g, wx0 * (f10 - f00) + wx1 * (f11 - f01), acc_y); }\n"
        } else {
            ""
        },
        if npx { "  D_PX[i] = select(0.0, acc_x / stride, in_x);\n" } else { "" },
        if npy { "  D_PY[i] = select(0.0, acc_y / stride, in_y);\n" } else { "" },
    )
}

pub(super) fn gen_bilinear_pts_bwd_mark(spec: &Spec) -> String {
    let bkt = if spec.get_bool("DIRECT") {
        "  let b00 = p00; let b01 = p01; let b10 = p10; let b11 = p11;\n"
    } else {
        "  let b00 = p00 & r_mask; let b01 = p01 & r_mask; let b10 = p10 & r_mask; let b11 = p11 & r_mask;\n"
    };
    format!(
        "{NAN_HELPERS}{}{WGSL_MAIN_1D}\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         \x20 let m_len = pu(1u); let h = pu(2u); let w = pu(3u); let words4 = pu(4u); let r_buckets = pu(5u); let r_mask = pu(6u); let stride = pf(7u);\n\
         \x20 let bi = i / m_len; let m = i - bi * m_len; let px_v = PX[i]; let py_v = PY[i];\n{COORD_TAPS}{bkt}\
         \x20 let w_idx = m >> 5u; let bit = 1u << (m & 31u); let base = (bi * words4 + (w_idx >> 2u)) * r_buckets; let sub = w_idx & 3u;\n\
         \x20 atomicOr(&BM[(base + b00) * 4u + sub], bit);\n\
         \x20 if (b01 != b00) {{ atomicOr(&BM[(base + b01) * 4u + sub], bit); }}\n\
         \x20 if (b10 != b00 && b10 != b01) {{ atomicOr(&BM[(base + b10) * 4u + sub], bit); }}\n\
         \x20 if (b11 != b00 && b11 != b01 && b11 != b10) {{ atomicOr(&BM[(base + b11) * 4u + sub], bit); }}\n}}\n",
        emit_binds(&[("PX", "f32"), ("PY", "f32")], &[("BM", "atomic<u32>")]),
    )
}

fn emit_accum_word_step(mask_expr: &str, m_base: &str, direct: bool, c4: bool) -> String {
    let w_hit = "var w_hit = 0.0; if (p00 == bucket) { w_hit += wy0 * wx0; } if (p01 == bucket) { w_hit += wy0 * wx1; } if (p10 == bucket) { w_hit += wy1 * wx0; } if (p11 == bucket) { w_hit += wy1 * wx1; }";
    let hit = match (direct, c4) {
        (true, false) => format!("          {w_hit}\n          acc = fma(ld_grad(GRAD_OUT[((bi * k + ki) * c_dim + ci) * pts + pi]), w_hit, acc);\n"),
        (true, true) => format!(
            "          {w_hit} let gb = ((bi * k + ki) * c_dim + c0) * pts + pi;\n\
             \x20         acc0 = fma(ld_grad(GRAD_OUT[gb]), w_hit, acc0); acc1 = fma(ld_grad(GRAD_OUT[gb + pts]), w_hit, acc1);\n\
             \x20         acc2 = fma(ld_grad(GRAD_OUT[gb + 2u * pts]), w_hit, acc2); acc3 = fma(ld_grad(GRAD_OUT[gb + 3u * pts]), w_hit, acc3);\n"
        ),
        (false, _) => "          let g = ld_grad(GRAD_OUT[((bi * k + ki) * c_dim + ci) * pts + pi]);\n\
             \x20         if ((p00 & r_mask) == bucket) { D_FEAT[dp0 + p00] = fma(g, wy0 * wx0, D_FEAT[dp0 + p00]); }\n\
             \x20         if ((p01 & r_mask) == bucket) { D_FEAT[dp0 + p01] = fma(g, wy0 * wx1, D_FEAT[dp0 + p01]); }\n\
             \x20         if ((p10 & r_mask) == bucket) { D_FEAT[dp0 + p10] = fma(g, wy1 * wx0, D_FEAT[dp0 + p10]); }\n\
             \x20         if ((p11 & r_mask) == bucket) { D_FEAT[dp0 + p11] = fma(g, wy1 * wx1, D_FEAT[dp0 + p11]); }\n".into(),
    };
    format!(
        "    {{ var mask = {mask_expr}; if (mask != 0u) {{ let m_base = {m_base}; loop {{\n\
         \x20     let m = m_base + countTrailingZeros(mask); let px_v = PX[coord_base + m]; let py_v = PY[coord_base + m];\n\
         \x20     let gx = clamp_nan0(px_v / stride - 0.5, max_x); let gy = clamp_nan0(py_v / stride - 0.5, max_y);\n\
         \x20     let x0 = min(u32(floor(gx)), w - 1u); let y0 = min(u32(floor(gy)), h - 1u); let x1 = min(x0 + 1u, w - 1u); let y1 = min(y0 + 1u, h - 1u);\n\
         \x20     let wx1 = gx - f32(x0); let wy1 = gy - f32(y0); let wx0 = 1.0 - wx1; let wy0 = 1.0 - wy1;\n\
         \x20     let row0 = y0 * w; let row1 = y1 * w; let p00 = row0 + x0; let p01 = row0 + x1; let p10 = row1 + x0; let p11 = row1 + x1;\n\
         \x20     let ki = m / pts; let pi = m - ki * pts;\n{hit}\
         \x20     mask &= mask - 1u; if (mask == 0u) {{ break; }}\n    }} }} }}\n"
    )
}

fn emit_accum_vec4_step(mv: &str, wg_expr: &str, direct: bool, c4: bool) -> String {
    let mut s = format!("  if (({mv}.x | {mv}.y | {mv}.z | {mv}.w) != 0u) {{ let mb = ({wg_expr}) << 7u;\n");
    for (c, off) in [("x", "mb"), ("y", "mb + 32u"), ("z", "mb + 64u"), ("w", "mb + 96u")] {
        s.push_str(&emit_accum_word_step(&format!("{mv}.{c}"), off, direct, c4));
    }
    s.push_str("  }\n");
    s
}

pub(super) fn gen_bilinear_pts_bwd_accum(spec: &Spec) -> String {
    let (direct, c4) = (spec.get_bool("DIRECT"), spec.get_bool("DIRECT") && spec.get_bool("C4"));
    let bkt = if direct {
        "  let bucket = i % hw; let bc_g = i / hw; let bi = bc_g / d_groups;\n"
    } else {
        "  let bucket = i & r_mask; let bc_g = i >> r_shift; let bi = bc_g / d_groups;\n"
    };
    let setup = if c4 {
        "  let c0 = (bc_g - bi * d_groups) * 4u; let dp0 = (bi * c_dim + c0) * hw; let dp1 = dp0 + hw; let dp2 = dp1 + hw; let dp3 = dp2 + hw;\n  var acc0 = 0.0; var acc1 = 0.0; var acc2 = 0.0; var acc3 = 0.0;\n"
    } else if direct {
        "  let ci = bc_g - bi * d_groups; let dp0 = bc_g * hw; var acc = 0.0;\n"
    } else {
        "  let ci = bc_g - bi * d_groups; let dp0 = bc_g * hw;\n"
    };
    let store = match (direct, c4) {
        (true, true) => {
            "  D_FEAT[dp0 + bucket] = acc0; D_FEAT[dp1 + bucket] = acc1; D_FEAT[dp2 + bucket] = acc2; D_FEAT[dp3 + bucket] = acc3;\n"
        }
        (true, false) => "  D_FEAT[dp0 + bucket] = acc;\n",
        (false, _) => "",
    };
    format!(
        "{}{NAN_HELPERS}{}{WGSL_MAIN_64}\
         \x20 let i = linear_id(wid, nwg, lid, 64u); if (i >= pu(0u)) {{ return; }}\n\
         \x20 let d_groups = pu(1u); let c_dim = pu(2u); let h = pu(3u); let w = pu(4u); let k = pu(5u); let pts = pu(6u);\n\
         \x20 let words4 = pu(7u); let r_buckets = pu(8u); let r_mask = pu(9u); let r_shift = pu(10u); let stride = pf(11u);\n\
         \x20 let hw = h * w; let max_x = f32(w - 1u); let max_y = f32(h - 1u);\n{bkt}\
         \x20 let coord_base = bi * (k * pts); let bm_base = bi * words4 * r_buckets + bucket;\n{setup}\
         \x20 var wg = 0u;\n\
         \x20 while (wg + 1u < words4) {{\n\
         \x20   let mv0 = BM[bm_base + wg * r_buckets]; let mv1 = BM[bm_base + (wg + 1u) * r_buckets];\n{}{}\x20   wg += 2u;\n\x20 }}\n\
         \x20 if (wg < words4) {{ let mv0 = BM[bm_base + wg * r_buckets];\n{}\x20 }}\n{store}}}\n",
        scalar_io("GE", "ld_grad", None, spec.is_f16() && spec.get_bool("GRAD_F16")),
        emit_binds(
            &[("GRAD_OUT", "GE"), ("PX", "f32"), ("PY", "f32"), ("BM", "vec4<u32>")],
            &[("D_FEAT", "f32")]
        ),
        emit_accum_vec4_step("mv0", "wg", direct, c4),
        emit_accum_vec4_step("mv1", "wg + 1u", direct, c4),
        emit_accum_vec4_step("mv0", "wg", direct, c4),
    )
}
