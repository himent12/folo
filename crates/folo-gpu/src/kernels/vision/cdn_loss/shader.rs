//! WGSL shader generators for the fused differentiable `SparseQueryRefiner` CDN loss kernels:
//! - `sparse_cdn_decode_fwd` / `sparse_cdn_decode_bwd`
//! - `sparse_cdn_box_fwd` / `sparse_cdn_box_bwd`
//! - `sparse_cdn_cls_fwd` / `sparse_cdn_cls_bwd`
//! - `sparse_cdn_reduce_sum`
//!
//! 100% WebGPU-portable: strictly `<= 8` storage buffers per kernel, zero subgroups, zero floating-point
//! atomics, uniform barrier control flow, explicit element offsets for zero-copy packed `DnBatch` views.

use crate::kernels::emit_binds;
use crate::pipeline::Spec;

pub(super) const BOX_FWD_WG: u32 = 128;
pub(super) const CLS_FWD_WG: u32 = 256;
pub(super) const REDUCE_WG: u32 = 256;
pub(super) const MAX_REDUCE_WGS: usize = 256;

/// `qnan_f` takes a bit from the element count in `pu(0)` (`>= 1` in every dispatch) so the NaN is unknown at
/// compile time: NVIDIA's Vulkan compiler folds arithmetic on a constant NaN (`ax - qnan * st`) to a finite
/// value, which would hide a diverged DFL logit from the loss.
///
/// `log1p_f` is `LOG1P` of `kernels/ew.rs` for one value: `e` from 0 to 1 only, and `u - 1` from the bits of `u`.
const COMMON_MATH: &str = "\
fn is_nan_f(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }\n\
fn is_finite_f(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }\n\
fn qnan_f() -> f32 { let bits = 0x7fc00000u | min(pu(0u), 1u); return bitcast<f32>(bits); }\n\
fn maxn(a: f32, b: f32) -> f32 { return select(select(max(a, b), a, is_nan_f(b)), b, is_nan_f(a)); }\n\
fn minn(a: f32, b: f32) -> f32 { return select(select(min(a, b), a, is_nan_f(b)), b, is_nan_f(a)); }\n\
fn max_wa(a: f32, b: f32) -> f32 { return select(select(0.0, 0.5, a == b), 1.0, a > b); }\n\
fn min_wa(a: f32, b: f32) -> f32 { return select(select(0.0, 0.5, a == b), 1.0, a < b); }\n\
fn sigm_f(x: f32) -> f32 {\n\
  let e = exp(-abs(x));\n\
  let r = 1.0 / (1.0 + e);\n\
  return select(e * r, r, x >= 0.0);\n\
}\n\
fn log1p_f(e: f32) -> f32 {\n\
  let u = 1.0 + e;\n\
  let d = f32(bitcast<u32>(u) - 0x3f800000u) * 1.1920929e-7;\n\
  return select(log(u) * (e / d), e, d == 0.0);\n\
}\n\
fn softplus_f(x: f32) -> f32 {\n\
  return max(x, 0.0) + log1p_f(exp(-abs(x)));\n\
}\n\
fn safe_exp_neg(u: f32) -> f32 {\n\
  if (is_nan_f(u)) { return qnan_f(); }\n\
  if (u <= -104.0) { return 0.0; }\n\
  return exp(u);\n\
}\n";

const BOX_LOSS_MATH: &str = "\
const EPS: f32 = 1e-7;\n\
const FOUR_OVER_PI2: f32 = 0.4052847345693511;\n\
struct BoxLossFwd { loss: f32, iou_det: f32 }\n\
struct BoxLossBwd { dx1: f32, dy1: f32, dx2: f32, dy2: f32, iou_det: f32 }\n\
fn cdn_box_ciou_l1_fwd(pd: vec4<f32>, gt: vec4<f32>, img_w: f32, img_h: f32) -> BoxLossFwd {\n\
  let w1 = maxn(pd.z - pd.x, 0.0) + EPS;\n\
  let h1 = maxn(pd.w - pd.y, 0.0) + EPS;\n\
  let w2 = maxn(gt.z - gt.x, 0.0) + EPS;\n\
  let h2 = maxn(gt.w - gt.y, 0.0) + EPS;\n\
  let iw = maxn(minn(pd.z, gt.z) - maxn(pd.x, gt.x), 0.0);\n\
  let ih = maxn(minn(pd.w, gt.w) - maxn(pd.y, gt.y), 0.0);\n\
  let inter = iw * ih;\n\
  let union_v = maxn(w1 * h1 + w2 * h2 - inter, 0.0) + EPS;\n\
  let iou = inter / union_v;\n\
  let cw = maxn(maxn(pd.z, gt.z) - minn(pd.x, gt.x), 0.0);\n\
  let ch = maxn(maxn(pd.w, gt.w) - minn(pd.y, gt.y), 0.0);\n\
  let dx = (gt.x + gt.z) - pd.x - pd.z;\n\
  let dy = (gt.y + gt.w) - pd.y - pd.w;\n\
  let rho2 = (dx * dx + dy * dy) * 0.25;\n\
  let c2 = cw * cw + ch * ch + EPS;\n\
  let rho2_over_c2 = rho2 / c2;\n\
  let u1 = (w1 - h1) / (w1 + h1 + EPS);\n\
  let a1 = u1 / fma(u1 * u1, 0.28125, 1.0);\n\
  let u2 = (w2 - h2) / (w2 + h2 + EPS);\n\
  let a2 = u2 / fma(u2 * u2, 0.28125, 1.0);\n\
  let diff_a = a2 - a1;\n\
  let v = diff_a * diff_a * FOUR_OVER_PI2;\n\
  let alpha = v / maxn(v - iou + (1.0 + EPS), EPS);\n\
  let ciou = (1.0 - iou) + rho2_over_c2 + v * alpha;\n\
  let nx1 = (pd.x - gt.x) / img_w;\n\
  let ny1 = (pd.y - gt.y) / img_h;\n\
  let nx2 = (pd.z - gt.z) / img_w;\n\
  let ny2 = (pd.w - gt.w) / img_h;\n\
  let l1 = (sqrt(fma(nx1, nx1, 1e-6)) - 1e-3)\n\
         + (sqrt(fma(ny1, ny1, 1e-6)) - 1e-3)\n\
         + (sqrt(fma(nx2, nx2, 1e-6)) - 1e-3)\n\
         + (sqrt(fma(ny2, ny2, 1e-6)) - 1e-3);\n\
  let iou_det = minn(maxn(iou, 0.0), 1.0);\n\
  return BoxLossFwd(ciou + l1, iou_det);\n\
}\n\
fn cdn_box_ciou_l1_bwd(pd: vec4<f32>, gt: vec4<f32>, img_w: f32, img_h: f32, g: f32) -> BoxLossBwd {\n\
  let dw1_raw = pd.z - pd.x;\n\
  let dh1_raw = pd.w - pd.y;\n\
  let w1 = maxn(dw1_raw, 0.0) + EPS;\n\
  let h1 = maxn(dh1_raw, 0.0) + EPS;\n\
  let w2 = maxn(gt.z - gt.x, 0.0) + EPS;\n\
  let h2 = maxn(gt.w - gt.y, 0.0) + EPS;\n\
  let ix1 = maxn(pd.x, gt.x);\n\
  let iy1 = maxn(pd.y, gt.y);\n\
  let ix2 = minn(pd.z, gt.z);\n\
  let iy2 = minn(pd.w, gt.w);\n\
  let iw_raw = ix2 - ix1;\n\
  let ih_raw = iy2 - iy1;\n\
  let iw = maxn(iw_raw, 0.0);\n\
  let ih = maxn(ih_raw, 0.0);\n\
  let inter = iw * ih;\n\
  let union_raw = w1 * h1 + w2 * h2 - inter;\n\
  let union_v = maxn(union_raw, 0.0) + EPS;\n\
  let iou = inter / union_v;\n\
  let iou_det = minn(maxn(iou, 0.0), 1.0);\n\
  let cx1 = minn(pd.x, gt.x);\n\
  let cy1 = minn(pd.y, gt.y);\n\
  let cx2 = maxn(pd.z, gt.z);\n\
  let cy2 = maxn(pd.w, gt.w);\n\
  let cw_raw = cx2 - cx1;\n\
  let ch_raw = cy2 - cy1;\n\
  let cw = maxn(cw_raw, 0.0);\n\
  let ch = maxn(ch_raw, 0.0);\n\
  let dx = (gt.x + gt.z) - pd.x - pd.z;\n\
  let dy = (gt.y + gt.w) - pd.y - pd.w;\n\
  let rho2 = (dx * dx + dy * dy) * 0.25;\n\
  let c2 = cw * cw + ch * ch + EPS;\n\
  let rho2_over_c2 = rho2 / c2;\n\
  let s1 = w1 + h1 + EPS;\n\
  let u1 = (w1 - h1) / s1;\n\
  let denom1 = fma(u1 * u1, 0.28125, 1.0);\n\
  let a1 = u1 / denom1;\n\
  let u2 = (w2 - h2) / (w2 + h2 + EPS);\n\
  let a2 = u2 / fma(u2 * u2, 0.28125, 1.0);\n\
  let diff_a = a2 - a1;\n\
  let v = diff_a * diff_a * FOUR_OVER_PI2;\n\
  let alpha = v / maxn(v - iou + (1.0 + EPS), EPS);\n\
  var d_px1 = 0.0; var d_py1 = 0.0; var d_px2 = 0.0; var d_py2 = 0.0;\n\
  var d_w1 = 0.0; var d_h1 = 0.0;\n\
  let d_union_v = g * iou / union_v;\n\
  let d_union_raw = select(0.0, d_union_v, union_raw > 0.0);\n\
  let d_inter = -g / union_v - d_union_raw;\n\
  d_w1 += d_union_raw * h1;\n\
  d_h1 += d_union_raw * w1;\n\
  let d_iw_raw = select(0.0, d_inter * ih, iw_raw > 0.0);\n\
  let d_ih_raw = select(0.0, d_inter * iw, ih_raw > 0.0);\n\
  d_px1 -= d_iw_raw * max_wa(pd.x, gt.x);\n\
  d_py1 -= d_ih_raw * max_wa(pd.y, gt.y);\n\
  d_px2 += d_iw_raw * min_wa(pd.z, gt.z);\n\
  d_py2 += d_ih_raw * min_wa(pd.w, gt.w);\n\
  let d_rho2 = g / c2;\n\
  let d_c2 = -g * rho2_over_c2 / c2;\n\
  let d_dx = d_rho2 * 0.5 * dx;\n\
  let d_dy = d_rho2 * 0.5 * dy;\n\
  d_px1 -= d_dx; d_px2 -= d_dx;\n\
  d_py1 -= d_dy; d_py2 -= d_dy;\n\
  let d_cw_raw = select(0.0, d_c2 * 2.0 * cw, cw_raw > 0.0);\n\
  let d_ch_raw = select(0.0, d_c2 * 2.0 * ch, ch_raw > 0.0);\n\
  d_px1 -= d_cw_raw * min_wa(pd.x, gt.x);\n\
  d_py1 -= d_ch_raw * min_wa(pd.y, gt.y);\n\
  d_px2 += d_cw_raw * max_wa(pd.z, gt.z);\n\
  d_py2 += d_ch_raw * max_wa(pd.w, gt.w);\n\
  let d_v = g * alpha;\n\
  let d_a1 = -d_v * (2.0 * FOUR_OVER_PI2) * diff_a;\n\
  let d_u1 = d_a1 * (1.0 - 0.28125 * u1 * u1) / (denom1 * denom1);\n\
  d_w1 += d_u1 * (1.0 - u1) / s1;\n\
  d_h1 -= d_u1 * (1.0 + u1) / s1;\n\
  let d_dw1 = select(0.0, d_w1, dw1_raw > 0.0);\n\
  let d_dh1 = select(0.0, d_h1, dh1_raw > 0.0);\n\
  d_px1 -= d_dw1; d_px2 += d_dw1;\n\
  d_py1 -= d_dh1; d_py2 += d_dh1;\n\
  let nx1 = (pd.x - gt.x) / img_w;\n\
  let ny1 = (pd.y - gt.y) / img_h;\n\
  let nx2 = (pd.z - gt.z) / img_w;\n\
  let ny2 = (pd.w - gt.w) / img_h;\n\
  d_px1 += g * (nx1 / sqrt(fma(nx1, nx1, 1e-6))) / img_w;\n\
  d_py1 += g * (ny1 / sqrt(fma(ny1, ny1, 1e-6))) / img_h;\n\
  d_px2 += g * (nx2 / sqrt(fma(nx2, nx2, 1e-6))) / img_w;\n\
  d_py2 += g * (ny2 / sqrt(fma(ny2, ny2, 1e-6))) / img_h;\n\
  return BoxLossBwd(d_px1, d_py1, d_px2, d_py2, iou_det);\n\
}\n";

/// Emit `decode_side_dfl(q, side, reg_max, ...)` reading either `BOX_BASE` alone (`with_delta == false`)
/// or `BOX_BASE + D_BOX` (`with_delta == true`). Uses a register array when `R > 0` (`reg_max <= 32`).
fn emit_dfl_decode_fn(r_spec: u32, with_delta: bool) -> String {
    let args = if with_delta {
        "q: u32, side: u32, reg_max: u32, off_base: u32, off_dbox: u32"
    } else {
        "q: u32, side: u32, reg_max: u32, off_base: u32"
    };
    let load_x = if with_delta { "BOX_BASE[base_b + r] + D_BOX[base_d + r]" } else { "BOX_BASE[base_b + r]" };
    let base_d_decl = if with_delta { " let base_d = off_dbox + row_off;" } else { "" };
    if r_spec > 0 {
        format!(
            "fn decode_side_dfl({args}) -> f32 {{\n\
             \x20 let row_off = (q * 4u + side) * R;\n\
             \x20 let base_b = off_base + row_off;{base_d_decl}\n\
             \x20 var x_arr: array<f32, R>;\n\
             \x20 var m = -3.4028234663852886e38;\n\
             \x20 var live = false;\n\
             \x20 var bad = false;\n\
             \x20 for (var r = 0u; r < R; r++) {{\n\
             \x20   let x = {load_x};\n\
             \x20   x_arr[r] = x;\n\
             \x20   if (is_nan_f(x) || (!is_finite_f(x) && x > 0.0)) {{ bad = true; }}\n\
             \x20   if (is_finite_f(x)) {{ m = select(x, max(m, x), live); live = true; }}\n\
             \x20 }}\n\
             \x20 if (bad || !live) {{ return qnan_f(); }}\n\
             \x20 var zs = 0.0; var num = 0.0;\n\
             \x20 for (var r = 0u; r < R; r++) {{\n\
             \x20   let e = safe_exp_neg(x_arr[r] - m);\n\
             \x20   zs += e;\n\
             \x20   num = fma(e, f32(r), num);\n\
             \x20 }}\n\
             \x20 if (!is_finite_f(zs) || !(zs > 0.0)) {{ return qnan_f(); }}\n\
             \x20 return num / zs;\n\
             }}\n"
        )
    } else {
        format!(
            "fn decode_side_dfl({args}) -> f32 {{\n\
             \x20 let row_off = (q * 4u + side) * reg_max;\n\
             \x20 let base_b = off_base + row_off;{base_d_decl}\n\
             \x20 var m = -3.4028234663852886e38;\n\
             \x20 var live = false;\n\
             \x20 var bad = false;\n\
             \x20 for (var r = 0u; r < reg_max; r++) {{\n\
             \x20   let x = {load_x};\n\
             \x20   if (is_nan_f(x) || (!is_finite_f(x) && x > 0.0)) {{ bad = true; }}\n\
             \x20   if (is_finite_f(x)) {{ m = select(x, max(m, x), live); live = true; }}\n\
             \x20 }}\n\
             \x20 if (bad || !live) {{ return qnan_f(); }}\n\
             \x20 var zs = 0.0; var num = 0.0;\n\
             \x20 for (var r = 0u; r < reg_max; r++) {{\n\
             \x20   let e = safe_exp_neg(({load_x}) - m);\n\
             \x20   zs += e;\n\
             \x20   num = fma(e, f32(r), num);\n\
             \x20 }}\n\
             \x20 if (!is_finite_f(zs) || !(zs > 0.0)) {{ return qnan_f(); }}\n\
             \x20 return num / zs;\n\
             }}\n"
        )
    }
}

/// Emit `write_side_dfl_bwd(q, side, reg_max, off_base, off_dbox, dist, g_dist)` writing
/// `GRAD_D_BOX[(q * 4 + side) * reg_max + r] = g_dist * p[r] * (r - dist)`.
fn emit_dfl_bwd_fn(r_spec: u32) -> String {
    if r_spec > 0 {
        "\
fn write_side_dfl_bwd(q: u32, side: u32, reg_max: u32, off_base: u32, off_dbox: u32, dist: f32, g_dist: f32) {\n\
  let row_off = (q * 4u + side) * R;\n\
  if (is_nan_f(dist)) {\n\
    for (var r = 0u; r < R; r++) { GRAD_D_BOX[row_off + r] = qnan_f(); }\n\
    return;\n\
  }\n\
  let base_b = off_base + row_off;\n\
  let base_d = off_dbox + row_off;\n\
  var x_arr: array<f32, R>;\n\
  var m = -3.4028234663852886e38;\n\
  var live = false;\n\
  for (var r = 0u; r < R; r++) {\n\
    let x = BOX_BASE[base_b + r] + D_BOX[base_d + r];\n\
    x_arr[r] = x;\n\
    if (is_finite_f(x)) { m = select(x, max(m, x), live); live = true; }\n\
  }\n\
  var e_arr: array<f32, R>;\n\
  var zs = 0.0;\n\
  for (var r = 0u; r < R; r++) {\n\
    let e = safe_exp_neg(x_arr[r] - m);\n\
    e_arr[r] = e;\n\
    zs += e;\n\
  }\n\
  let inv_z = 1.0 / zs;\n\
  for (var r = 0u; r < R; r++) {\n\
    GRAD_D_BOX[row_off + r] = g_dist * (e_arr[r] * inv_z) * (f32(r) - dist);\n\
  }\n\
}\n"
        .to_string()
    } else {
        "\
fn write_side_dfl_bwd(q: u32, side: u32, reg_max: u32, off_base: u32, off_dbox: u32, dist: f32, g_dist: f32) {\n\
  let row_off = (q * 4u + side) * reg_max;\n\
  if (is_nan_f(dist)) {\n\
    for (var r = 0u; r < reg_max; r++) { GRAD_D_BOX[row_off + r] = qnan_f(); }\n\
    return;\n\
  }\n\
  let base_b = off_base + row_off;\n\
  let base_d = off_dbox + row_off;\n\
  var m = -3.4028234663852886e38;\n\
  var live = false;\n\
  for (var r = 0u; r < reg_max; r++) {\n\
    let x = BOX_BASE[base_b + r] + D_BOX[base_d + r];\n\
    if (is_finite_f(x)) { m = select(x, max(m, x), live); live = true; }\n\
  }\n\
  var zs = 0.0;\n\
  for (var r = 0u; r < reg_max; r++) {\n\
    zs += safe_exp_neg((BOX_BASE[base_b + r] + D_BOX[base_d + r]) - m);\n\
  }\n\
  let inv_z = 1.0 / zs;\n\
  for (var r = 0u; r < reg_max; r++) {\n\
    let p = safe_exp_neg((BOX_BASE[base_b + r] + D_BOX[base_d + r]) - m) * inv_z;\n\
    GRAD_D_BOX[row_off + r] = g_dist * p * (f32(r) - dist);\n\
  }\n\
}\n"
        .to_string()
    }
}

fn emit_margin_vars_only(has_margin: bool, mf_expr: &str) -> String {
    if !has_margin {
        return String::new();
    }
    format!(
        "  let mf = {mf_expr};\n\
         \x20 let wx = x2_0 - x1_0; let wy = y2_0 - y1_0;\n\
         \x20 let ux = (maxn(wx, 0.0) - 0.5) * 0.5;\n\
         \x20 let uy = (maxn(wy, 0.0) - 0.5) * 0.5;\n"
    )
}

fn emit_margin_fwd(has_margin: bool, mf_expr: &str) -> String {
    if !has_margin {
        return "  let x1 = x1_0; let y1 = y1_0; let x2 = x2_0; let y2 = y2_0;\n".to_string();
    }
    format!(
        "  let mf = {mf_expr};\n\
         \x20 let wx = x2_0 - x1_0; let wy = y2_0 - y1_0;\n\
         \x20 let ux = (maxn(wx, 0.0) - 0.5) * 0.5;\n\
         \x20 let uy = (maxn(wy, 0.0) - 0.5) * 0.5;\n\
         \x20 let mdx = minn(maxn(ux, 0.0), mf);\n\
         \x20 let mdy = minn(maxn(uy, 0.0), mf);\n\
         \x20 let x1 = x1_0 + mdx; let y1 = y1_0 + mdy;\n\
         \x20 let x2 = x2_0 - mdx; let y2 = y2_0 - mdy;\n"
    )
}

fn emit_margin_bwd(has_margin: bool) -> &'static str {
    if !has_margin {
        "  let gx1_0 = gx1; let gy1_0 = gy1; let gx2_0 = gx2; let gy2_0 = gy2;\n"
    } else {
        "  let g_mdx = gx1 - gx2;\n\
         \x20 let g_ux = select(0.0, g_mdx, ux >= 0.0 && ux <= mf);\n\
         \x20 let g_wx = select(0.0, g_ux * 0.5, wx > 0.0);\n\
         \x20 let gx1_0 = gx1 - g_wx; let gx2_0 = gx2 + g_wx;\n\
         \x20 let g_mdy = gy1 - gy2;\n\
         \x20 let g_uy = select(0.0, g_mdy, uy >= 0.0 && uy <= mf);\n\
         \x20 let g_wy = select(0.0, g_uy * 0.5, wy > 0.0);\n\
         \x20 let gy1_0 = gy1 - g_wy; let gy2_0 = gy2 + g_wy;\n"
    }
}

/// Non-grad single-dispatch DFL box decode (`BOX_BASE [N, 4*R]` + `ANCHORS [4, N]` -> `PD_BOXES [N, 4]`).
pub(super) fn gen_sparse_cdn_decode_fwd(spec: &Spec) -> String {
    let r_spec = spec.get_u32("R", 0);
    let has_margin = spec.get_bool("HAS_MARGIN");
    let binds = emit_binds(&[("BOX_BASE", "f32"), ("ANCHORS", "f32")], &[("PD_BOXES", "f32")]);
    let dec_fn = emit_dfl_decode_fn(r_spec, false);
    let margin = emit_margin_fwd(has_margin, "pf(4u)");
    format!(
        "{COMMON_MATH}{binds}{dec_fn}\
         @compute @workgroup_size(64)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let q = linear_id(wid, nwg, lid, 64u);\n\
         \x20 let n = pu(0u);\n\
         \x20 if (q >= n) {{ return; }}\n\
         \x20 let reg_max = pu(1u); let off_base = pu(2u); let off_anc = pu(3u);\n\
         \x20 let ax = ANCHORS[off_anc + q];\n\
         \x20 let ay = ANCHORS[off_anc + n + q];\n\
         \x20 let st = ANCHORS[off_anc + 2u * n + q];\n\
         \x20 let d0 = decode_side_dfl(q, 0u, reg_max, off_base);\n\
         \x20 let d1 = decode_side_dfl(q, 1u, reg_max, off_base);\n\
         \x20 let d2 = decode_side_dfl(q, 2u, reg_max, off_base);\n\
         \x20 let d3 = decode_side_dfl(q, 3u, reg_max, off_base);\n\
         \x20 let x1_0 = ax - d0 * st; let y1_0 = ay - d1 * st;\n\
         \x20 let x2_0 = ax + d2 * st; let y2_0 = ay + d3 * st;\n\
         {margin}\
         \x20 let o = q * 4u;\n\
         \x20 PD_BOXES[o] = x1; PD_BOXES[o + 1u] = y1;\n\
         \x20 PD_BOXES[o + 2u] = x2; PD_BOXES[o + 3u] = y2;\n\
         }}\n"
    )
}

/// Backward for iterative CDN `pd_boxes` (`GRAD_BOXES [N, 4]` -> `GRAD_D_BOX [N, 4*R]`).
pub(super) fn gen_sparse_cdn_decode_bwd(spec: &Spec) -> String {
    let r_spec = spec.get_u32("R", 0);
    let has_margin = spec.get_bool("HAS_MARGIN");
    let binds = emit_binds(
        &[("BOX_BASE", "f32"), ("D_BOX", "f32"), ("ANCHORS", "f32"), ("GRAD_BOXES", "f32")],
        &[("GRAD_D_BOX", "f32")],
    );
    let dec_fn = emit_dfl_decode_fn(r_spec, true);
    let bwd_fn = emit_dfl_bwd_fn(r_spec);
    let margin_vars = emit_margin_vars_only(has_margin, "pf(6u)");
    let margin_bwd = emit_margin_bwd(has_margin);
    format!(
        "{COMMON_MATH}{binds}{dec_fn}{bwd_fn}\
         @compute @workgroup_size(64)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let q = linear_id(wid, nwg, lid, 64u);\n\
         \x20 let n = pu(0u);\n\
         \x20 if (q >= n) {{ return; }}\n\
         \x20 let reg_max = pu(1u); let off_base = pu(2u); let off_dbox = pu(3u);\n\
         \x20 let off_anc = pu(4u); let off_gbox = pu(5u);\n\
         \x20 let ax = ANCHORS[off_anc + q];\n\
         \x20 let ay = ANCHORS[off_anc + n + q];\n\
         \x20 let st = ANCHORS[off_anc + 2u * n + q];\n\
         \x20 let d0 = decode_side_dfl(q, 0u, reg_max, off_base, off_dbox);\n\
         \x20 let d1 = decode_side_dfl(q, 1u, reg_max, off_base, off_dbox);\n\
         \x20 let d2 = decode_side_dfl(q, 2u, reg_max, off_base, off_dbox);\n\
         \x20 let d3 = decode_side_dfl(q, 3u, reg_max, off_base, off_dbox);\n\
         \x20 let x1_0 = ax - d0 * st; let y1_0 = ay - d1 * st;\n\
         \x20 let x2_0 = ax + d2 * st; let y2_0 = ay + d3 * st;\n\
         {margin_vars}\
         \x20 let go = off_gbox + q * 4u;\n\
         \x20 let gx1 = GRAD_BOXES[go]; let gy1 = GRAD_BOXES[go + 1u];\n\
         \x20 let gx2 = GRAD_BOXES[go + 2u]; let gy2 = GRAD_BOXES[go + 3u];\n\
         {margin_bwd}\
         \x20 write_side_dfl_bwd(q, 0u, reg_max, off_base, off_dbox, d0, -gx1_0 * st);\n\
         \x20 write_side_dfl_bwd(q, 1u, reg_max, off_base, off_dbox, d1, -gy1_0 * st);\n\
         \x20 write_side_dfl_bwd(q, 2u, reg_max, off_base, off_dbox, d2,  gx2_0 * st);\n\
         \x20 write_side_dfl_bwd(q, 3u, reg_max, off_base, off_dbox, d3,  gy2_0 * st);\n\
         }}\n"
    )
}

/// Fused CDN box DFL decode + CIoU + Charbonnier L1 + optional IoU BCE forward + partial workgroup reduction.
pub(super) fn gen_sparse_cdn_box_fwd(spec: &Spec) -> String {
    let r_spec = spec.get_u32("R", 0);
    let has_margin = spec.get_bool("HAS_MARGIN");
    let has_iou = spec.get_bool("HAS_IOU");
    let binds = emit_binds(
        &[("BOX_BASE", "f32"), ("D_BOX", "f32"), ("ANCHORS", "f32"), ("GT_BOXES", "f32"), ("D_IOU", "f32")],
        &[("PD_BOXES", "f32"), ("IOU_DET", "f32"), ("LOSS_PART", "f32")],
    );
    let dec_fn = emit_dfl_decode_fn(r_spec, true);
    let margin = emit_margin_fwd(has_margin, "pf(8u)");
    let iou_term = if has_iou {
        "    let z_iou = D_IOU[off_diou + q];\n\
         \x20   let iou_loss = softplus_f(z_iou) - z_iou * bl.iou_det;\n\
         \x20   acc += pos_w * box_scale * bl.loss + pos_w * iou_scale * iou_loss;\n"
    } else {
        "    acc += pos_w * box_scale * bl.loss;\n"
    };
    format!(
        "{COMMON_MATH}{BOX_LOSS_MATH}{binds}{dec_fn}\
         var<workgroup> sh: array<f32, {BOX_FWD_WG}>;\n\
         @compute @workgroup_size({BOX_FWD_WG})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let wg_id = wid.y * nwg.x + wid.x;\n\
         \x20 let num_wgs = pu(2u);\n\
         \x20 if (wg_id >= num_wgs) {{ return; }}\n\
         \x20 let n = pu(0u); let reg_max = pu(1u);\n\
         \x20 let off_base = pu(3u); let off_dbox = pu(4u); let off_anc = pu(5u);\n\
         \x20 let off_gt = pu(6u); let off_diou = pu(7u);\n\
         \x20 let img_w = pf(9u); let img_h = pf(10u);\n\
         \x20 let box_scale = pf(11u); let iou_scale = pf(12u);\n\
         \x20 let stride = num_wgs * {BOX_FWD_WG}u;\n\
         \x20 var acc = 0.0;\n\
         \x20 for (var q = wg_id * {BOX_FWD_WG}u + lid; q < n; q += stride) {{\n\
         \x20   let ax = ANCHORS[off_anc + q];\n\
         \x20   let ay = ANCHORS[off_anc + n + q];\n\
         \x20   let st = ANCHORS[off_anc + 2u * n + q];\n\
         \x20   let pos_w = ANCHORS[off_anc + 3u * n + q];\n\
         \x20   let d0 = decode_side_dfl(q, 0u, reg_max, off_base, off_dbox);\n\
         \x20   let d1 = decode_side_dfl(q, 1u, reg_max, off_base, off_dbox);\n\
         \x20   let d2 = decode_side_dfl(q, 2u, reg_max, off_base, off_dbox);\n\
         \x20   let d3 = decode_side_dfl(q, 3u, reg_max, off_base, off_dbox);\n\
         \x20   let x1_0 = ax - d0 * st; let y1_0 = ay - d1 * st;\n\
         \x20   let x2_0 = ax + d2 * st; let y2_0 = ay + d3 * st;\n\
         {margin}\
         \x20   let po = q * 4u;\n\
         \x20   PD_BOXES[po] = x1; PD_BOXES[po + 1u] = y1;\n\
         \x20   PD_BOXES[po + 2u] = x2; PD_BOXES[po + 3u] = y2;\n\
         \x20   let go = off_gt + po;\n\
         \x20   let gt = vec4<f32>(GT_BOXES[go], GT_BOXES[go + 1u], GT_BOXES[go + 2u], GT_BOXES[go + 3u]);\n\
         \x20   let bl = cdn_box_ciou_l1_fwd(vec4<f32>(x1, y1, x2, y2), gt, img_w, img_h);\n\
         \x20   IOU_DET[q] = bl.iou_det;\n\
         {iou_term}\
         \x20 }}\n\
         \x20 sh[lid] = acc;\n\
         \x20 workgroupBarrier();\n\
         \x20 for (var step = {}u; step > 0u; step >>= 1u) {{\n\
         \x20   if (lid < step) {{ sh[lid] += sh[lid + step]; }}\n\
         \x20   workgroupBarrier();\n\
         \x20 }}\n\
         \x20 if (lid == 0u) {{ LOSS_PART[wg_id] = sh[0]; }}\n\
         }}\n",
        BOX_FWD_WG >> 1
    )
}

/// Fused CDN box + optional IoU BCE analytical backward (1 dispatch, zero float atomics).
pub(super) fn gen_sparse_cdn_box_bwd(spec: &Spec) -> String {
    let r_spec = spec.get_u32("R", 0);
    let has_margin = spec.get_bool("HAS_MARGIN");
    let has_iou = spec.get_bool("HAS_IOU");
    let need_box = spec.get_bool("NEED_BOX");
    let need_iou = spec.get_bool("NEED_IOU") && has_iou;
    let binds = emit_binds(
        &[
            ("BOX_BASE", "f32"),
            ("D_BOX", "f32"),
            ("ANCHORS", "f32"),
            ("GT_BOXES", "f32"),
            ("D_IOU", "f32"),
            ("GRAD_OUT", "f32"),
        ],
        &[("GRAD_D_BOX", "f32"), ("GRAD_D_IOU", "f32")],
    );
    let dec_fn = emit_dfl_decode_fn(r_spec, true);
    let bwd_fn = if need_box { emit_dfl_bwd_fn(r_spec) } else { String::new() };
    let margin_fwd = emit_margin_fwd(has_margin, "pf(8u)");
    let margin_bwd = emit_margin_bwd(has_margin);

    let box_grad_block = if need_box {
        let rm_expr = if r_spec > 0 { "R" } else { "reg_max" };
        let iou_extract = if need_iou { "  let iou_det = bwd.iou_det;\n" } else { "" };
        format!(
            "  let s_box = g_out * (pos_w * box_scale);\n\
             \x20 let any_bad = is_nan_f(d0) || is_nan_f(d1) || is_nan_f(d2) || is_nan_f(d3);\n\
             \x20 let bwd = cdn_box_ciou_l1_bwd(pd, gt, img_w, img_h, s_box);\n\
             {iou_extract}\
             \x20 if (!any_bad && s_box == 0.0 && !is_nan_f(bwd.dx1) && !is_nan_f(bwd.dy1) && !is_nan_f(bwd.dx2) && !is_nan_f(bwd.dy2)) {{\n\
             \x20   let base_out = q * 4u * {rm_expr};\n\
             \x20   for (var k = 0u; k < 4u * {rm_expr}; k++) {{ GRAD_D_BOX[base_out + k] = 0.0; }}\n\
             \x20 }} else {{\n\
             \x20   let gx1 = bwd.dx1; let gy1 = bwd.dy1; let gx2 = bwd.dx2; let gy2 = bwd.dy2;\n\
             {margin_bwd}\
             \x20   write_side_dfl_bwd(q, 0u, reg_max, off_base, off_dbox, d0, -gx1_0 * st);\n\
             \x20   write_side_dfl_bwd(q, 1u, reg_max, off_base, off_dbox, d1, -gy1_0 * st);\n\
             \x20   write_side_dfl_bwd(q, 2u, reg_max, off_base, off_dbox, d2,  gx2_0 * st);\n\
             \x20   write_side_dfl_bwd(q, 3u, reg_max, off_base, off_dbox, d3,  gy2_0 * st);\n\
             \x20 }}\n"
        )
    } else {
        "  let bl = cdn_box_ciou_l1_fwd(pd, gt, img_w, img_h);\n\
         \x20 let iou_det = bl.iou_det;\n"
            .to_string()
    };

    let iou_grad_block = if need_iou {
        "  let z_iou = D_IOU[off_diou + q];\n\
         \x20 GRAD_D_IOU[q] = g_out * (pos_w * iou_scale) * (sigm_f(z_iou) - iou_det);\n"
    } else {
        ""
    };

    format!(
        "{COMMON_MATH}{BOX_LOSS_MATH}{binds}{dec_fn}{bwd_fn}\
         @compute @workgroup_size(64)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let q = linear_id(wid, nwg, lid, 64u);\n\
         \x20 let n = pu(0u);\n\
         \x20 if (q >= n) {{ return; }}\n\
         \x20 let reg_max = pu(1u); let off_base = pu(2u); let off_dbox = pu(3u);\n\
         \x20 let off_anc = pu(4u); let off_gt = pu(5u); let off_diou = pu(6u);\n\
         \x20 let off_gout = pu(7u);\n\
         \x20 let img_w = pf(9u); let img_h = pf(10u);\n\
         \x20 let box_scale = pf(11u); let iou_scale = pf(12u);\n\
         \x20 let g_out = GRAD_OUT[off_gout];\n\
         \x20 let ax = ANCHORS[off_anc + q];\n\
         \x20 let ay = ANCHORS[off_anc + n + q];\n\
         \x20 let st = ANCHORS[off_anc + 2u * n + q];\n\
         \x20 let pos_w = ANCHORS[off_anc + 3u * n + q];\n\
         \x20 let d0 = decode_side_dfl(q, 0u, reg_max, off_base, off_dbox);\n\
         \x20 let d1 = decode_side_dfl(q, 1u, reg_max, off_base, off_dbox);\n\
         \x20 let d2 = decode_side_dfl(q, 2u, reg_max, off_base, off_dbox);\n\
         \x20 let d3 = decode_side_dfl(q, 3u, reg_max, off_base, off_dbox);\n\
         \x20 let x1_0 = ax - d0 * st; let y1_0 = ay - d1 * st;\n\
         \x20 let x2_0 = ax + d2 * st; let y2_0 = ay + d3 * st;\n\
         {margin_fwd}\
         \x20 let pd = vec4<f32>(x1, y1, x2, y2);\n\
         \x20 let go = off_gt + q * 4u;\n\
         \x20 let gt = vec4<f32>(GT_BOXES[go], GT_BOXES[go + 1u], GT_BOXES[go + 2u], GT_BOXES[go + 3u]);\n\
         {box_grad_block}\
         {iou_grad_block}\
         }}\n"
    )
}

fn emit_cls_elem_exprs(spec: &Spec, backward: bool) -> String {
    let cls_kind = spec.get_u32("CLS_KIND", 0);
    let neg_mode = spec.get_u32("NEG_MODE", 0);
    let qfl_mode = spec.get_u32("QFL_MODE", 0);
    let uses_quality = spec.get_bool("USES_QUALITY");

    let q_expr = if uses_quality { "minn(maxn(iou_q, 0.05), 1.0) * pw" } else { "pw" };

    if !backward {
        let neg_base = match neg_mode {
            0 => "    let neg_base = sp;\n",
            1 => "    let neg_base = p * sp;\n",
            2 => "    let neg_base = p * p * sp;\n",
            _ => "    let neg_base = safe_exp_neg(-neg_gm * softplus_f(-z)) * sp;\n",
        };
        let pos_expr = match (cls_kind, qfl_mode) {
            (1, _) => "    let pos_loss = bce_pos * t;\n",
            (2, 1) => {
                "    let d = p - t;\n\
                 \x20   let pos_loss = sqrt(fma(d, d, 1e-12)) * bce_pos * oh;\n"
            }
            (2, 2) => {
                "    let d = p - t;\n\
                 \x20   let pos_loss = (d * d) * bce_pos * oh;\n"
            }
            (2, 3) => {
                "    let d = p - t;\n\
                 \x20   let s = sqrt(fma(d, d, 1e-12));\n\
                 \x20   let pos_loss = exp(qfl_beta * log(s)) * bce_pos * oh;\n"
            }
            _ => "    let pos_loss = bce_pos * oh;\n",
        };
        format!(
            "    let q_val = {q_expr};\n\
             \x20   let t = oh * q_val;\n\
             \x20   let bg = am - oh;\n\
             \x20   let sp = softplus_f(z);\n\
             \x20   let p = sigm_f(z);\n\
             {neg_base}\
             \x20   let neg_loss = (neg_base * neg_sc) * bg;\n\
             \x20   let bce_pos = sp - z * t;\n\
             {pos_expr}\
             \x20   acc += neg_loss + pos_loss;\n"
        )
    } else {
        let d_neg_base = match neg_mode {
            0 => "  let d_neg_base = p;\n",
            1 => "  let d_neg_base = p * fma(q_sig, sp, p);\n",
            2 => "  let d_neg_base = (p * p) * fma(2.0 * q_sig, sp, p);\n",
            _ => {
                "  let p_g = safe_exp_neg(-neg_gm * softplus_f(-z));\n\
                 \x20 let d_neg_base = p_g * fma(neg_gm * q_sig, sp, p);\n"
            }
        };
        let d_pos_expr = match (cls_kind, qfl_mode) {
            (1, _) => "  let d_pos = (p - t) * t;\n",
            (2, 1) => {
                "  let d = p - t;\n\
                 \x20 let s = sqrt(fma(d, d, 1e-12));\n\
                 \x20 let bce_pos = sp - z * t;\n\
                 \x20 let dw_dz = (d / s) * (p * q_sig);\n\
                 \x20 let d_pos = fma(dw_dz, bce_pos, s * d) * oh;\n"
            }
            (2, 2) => {
                "  let d = p - t;\n\
                 \x20 let bce_pos = sp - z * t;\n\
                 \x20 let dw_dz = (2.0 * d) * (p * q_sig);\n\
                 \x20 let d_pos = fma(dw_dz, bce_pos, (d * d) * d) * oh;\n"
            }
            (2, 3) => {
                "  let d = p - t;\n\
                 \x20 let d2 = fma(d, d, 1e-12);\n\
                 \x20 let s = sqrt(d2);\n\
                 \x20 let w = exp(qfl_beta * log(s));\n\
                 \x20 let bce_pos = sp - z * t;\n\
                 \x20 let dw_dz = (qfl_beta * w * d / d2) * (p * q_sig);\n\
                 \x20 let d_pos = fma(dw_dz, bce_pos, w * d) * oh;\n"
            }
            _ => "  let d_pos = (p - t) * oh;\n",
        };
        format!(
            "  let q_val = {q_expr};\n\
             \x20 let t = oh * q_val;\n\
             \x20 let bg = am - oh;\n\
             \x20 let sp = softplus_f(z);\n\
             \x20 let p = sigm_f(z);\n\
             \x20 let q_sig = sigm_f(-z);\n\
             {d_neg_base}\
             \x20 let d_neg = (d_neg_base * neg_sc) * bg;\n\
             {d_pos_expr}\
             \x20 GRAD_D_CLS[idx] = g_scale * (d_neg + d_pos);\n"
        )
    }
}

/// Fused CDN classification loss forward (Plain BCE, MAL, VFL, QFL) + partial workgroup reduction.
pub(super) fn gen_sparse_cdn_cls_fwd(spec: &Spec) -> String {
    let binds = emit_binds(
        &[
            ("CLS_BASE", "f32"),
            ("D_CLS", "f32"),
            ("POS_ONEHOT", "f32"),
            ("POS_WEIGHT", "f32"),
            ("ACTIVE_MASK", "f32"),
            ("IOU_DET", "f32"),
        ],
        &[("LOSS_PART", "f32")],
    );
    let body = emit_cls_elem_exprs(spec, false);
    format!(
        "{COMMON_MATH}{binds}\
         var<workgroup> sh: array<f32, {CLS_FWD_WG}>;\n\
         @compute @workgroup_size({CLS_FWD_WG})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let wg_id = wid.y * nwg.x + wid.x;\n\
         \x20 let num_wgs = pu(2u);\n\
         \x20 if (wg_id >= num_wgs) {{ return; }}\n\
         \x20 let total = pu(0u); let nc = pu(1u);\n\
         \x20 let off_cb = pu(3u); let off_dc = pu(4u); let off_oh = pu(5u);\n\
         \x20 let off_pw = pu(6u); let off_am = pu(7u); let off_iou = pu(8u);\n\
         \x20 let neg_sc = pf(9u); let neg_gm = pf(10u); let qfl_beta = pf(11u); let final_scale = pf(12u);\n\
         \x20 let stride = num_wgs * {CLS_FWD_WG}u;\n\
         \x20 var acc = 0.0;\n\
         \x20 for (var idx = wg_id * {CLS_FWD_WG}u + lid; idx < total; idx += stride) {{\n\
         \x20   let q = idx / nc;\n\
         \x20   let z = CLS_BASE[off_cb + idx] + D_CLS[off_dc + idx];\n\
         \x20   let oh = POS_ONEHOT[off_oh + idx];\n\
         \x20   let pw = POS_WEIGHT[off_pw + q];\n\
         \x20   let am = ACTIVE_MASK[off_am + q];\n\
         \x20   let iou_q = IOU_DET[off_iou + q];\n\
         {body}\
         \x20 }}\n\
         \x20 sh[lid] = acc;\n\
         \x20 workgroupBarrier();\n\
         \x20 for (var step = {}u; step > 0u; step >>= 1u) {{\n\
         \x20   if (lid < step) {{ sh[lid] += sh[lid + step]; }}\n\
         \x20   workgroupBarrier();\n\
         \x20 }}\n\
         \x20 if (lid == 0u) {{ LOSS_PART[wg_id] = sh[0] * final_scale; }}\n\
         }}\n",
        CLS_FWD_WG >> 1
    )
}

/// Fused CDN classification loss analytical backward (Plain BCE, MAL, VFL, QFL; 1 dispatch).
pub(super) fn gen_sparse_cdn_cls_bwd(spec: &Spec) -> String {
    let binds = emit_binds(
        &[
            ("CLS_BASE", "f32"),
            ("D_CLS", "f32"),
            ("POS_ONEHOT", "f32"),
            ("POS_WEIGHT", "f32"),
            ("ACTIVE_MASK", "f32"),
            ("IOU_DET", "f32"),
            ("GRAD_OUT", "f32"),
        ],
        &[("GRAD_D_CLS", "f32")],
    );
    let body = emit_cls_elem_exprs(spec, true);
    format!(
        "{COMMON_MATH}{binds}\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let idx = linear_id(wid, nwg, lid, 256u);\n\
         \x20 let total = pu(0u);\n\
         \x20 if (idx >= total) {{ return; }}\n\
         \x20 let nc = pu(1u);\n\
         \x20 let off_cb = pu(2u); let off_dc = pu(3u); let off_oh = pu(4u);\n\
         \x20 let off_pw = pu(5u); let off_am = pu(6u); let off_iou = pu(7u);\n\
         \x20 let off_gout = pu(8u);\n\
         \x20 let neg_sc = pf(9u); let neg_gm = pf(10u); let qfl_beta = pf(11u); let cls_scale = pf(12u);\n\
         \x20 let g_scale = GRAD_OUT[off_gout] * cls_scale;\n\
         \x20 let q = idx / nc;\n\
         \x20 let z = CLS_BASE[off_cb + idx] + D_CLS[off_dc + idx];\n\
         \x20 let oh = POS_ONEHOT[off_oh + idx];\n\
         \x20 let pw = POS_WEIGHT[off_pw + q];\n\
         \x20 let am = ACTIVE_MASK[off_am + q];\n\
         \x20 let iou_q = IOU_DET[off_iou + q];\n\
         {body}\
         }}\n"
    )
}

/// Deterministic 1-workgroup portable binary-tree reduction summing `PART[0..count]` * `scale` -> `OUT[0]`.
pub(super) fn gen_sparse_cdn_reduce_sum(_spec: &Spec) -> String {
    let binds = emit_binds(&[("PART", "f32")], &[("OUT", "f32")]);
    format!(
        "{binds}\
         var<workgroup> sh: array<f32, {REDUCE_WG}>;\n\
         @compute @workgroup_size({REDUCE_WG})\n\
         fn main(@builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let count = pu(0u); let scale = pf(1u);\n\
         \x20 var acc = 0.0;\n\
         \x20 for (var i = lid; i < count; i += {REDUCE_WG}u) {{ acc += PART[i]; }}\n\
         \x20 sh[lid] = acc;\n\
         \x20 workgroupBarrier();\n\
         \x20 for (var step = {}u; step > 0u; step >>= 1u) {{\n\
         \x20   if (lid < step) {{ sh[lid] += sh[lid + step]; }}\n\
         \x20   workgroupBarrier();\n\
         \x20 }}\n\
         \x20 if (lid == 0u) {{ OUT[0] = sh[0] * scale; }}\n\
         }}\n",
        REDUCE_WG >> 1
    )
}
