//! WGSL shader generators for the fused differentiable `SparseQueryRefiner` CDN loss kernels:
//! - `sparse_cdn_decode_fwd` / `sparse_cdn_decode_bwd`
//! - `sparse_cdn_box_fwd` / `sparse_cdn_box_bwd`
//! - `sparse_cdn_cls_fwd` / `sparse_cdn_cls_bwd`
//! - `sparse_cdn_reduce_sum`
//!
//! 100% WebGPU-portable: strictly `<= 8` storage buffers per kernel, zero subgroups, zero floating-point
//! atomics, uniform barrier control flow, explicit element offsets for zero-copy packed `DnBatch` views.

use crate::kernels::{WGSL_MAIN_1D, WGSL_MAIN_64, emit_binds};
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
fn sigm_f(x: f32) -> f32 { let e = exp(-abs(x)); let r = 1.0 / (1.0 + e); return select(e * r, r, x >= 0.0); }\n\
fn log1p_f(e: f32) -> f32 { let u = 1.0 + e; let d = f32(bitcast<u32>(u) - 0x3f800000u) * 1.1920929e-7; return select(log(u) * (e / d), e, d == 0.0); }\n\
fn softplus_f(x: f32) -> f32 { return max(x, 0.0) + log1p_f(exp(-abs(x))); }\n\
fn safe_exp_neg(u: f32) -> f32 { if (is_nan_f(u)) { return qnan_f(); } if (u <= -104.0) { return 0.0; } return exp(u); }\n";

const BOX_LOSS_MATH: &str = "\
const EPS: f32 = 1e-7; const FOUR_OVER_PI2: f32 = 0.4052847345693511;\n\
struct BoxLossFwd { loss: f32, iou_det: f32 }\n\
struct BoxLossBwd { dx1: f32, dy1: f32, dx2: f32, dy2: f32, iou_det: f32 }\n\
fn cdn_box_ciou_l1_fwd(pd: vec4<f32>, gt: vec4<f32>, img_w: f32, img_h: f32) -> BoxLossFwd {\n\
  let w1 = maxn(pd.z - pd.x, 0.0) + EPS; let h1 = maxn(pd.w - pd.y, 0.0) + EPS;\n\
  let w2 = maxn(gt.z - gt.x, 0.0) + EPS; let h2 = maxn(gt.w - gt.y, 0.0) + EPS;\n\
  let iw = maxn(minn(pd.z, gt.z) - maxn(pd.x, gt.x), 0.0); let ih = maxn(minn(pd.w, gt.w) - maxn(pd.y, gt.y), 0.0);\n\
  let inter = iw * ih; let union_v = maxn(w1 * h1 + w2 * h2 - inter, 0.0) + EPS; let iou = inter / union_v;\n\
  let cw = maxn(maxn(pd.z, gt.z) - minn(pd.x, gt.x), 0.0); let ch = maxn(maxn(pd.w, gt.w) - minn(pd.y, gt.y), 0.0);\n\
  let dx = (gt.x + gt.z) - pd.x - pd.z; let dy = (gt.y + gt.w) - pd.y - pd.w;\n\
  let rho2_over_c2 = ((dx * dx + dy * dy) * 0.25) / (cw * cw + ch * ch + EPS);\n\
  let u1 = (w1 - h1) / (w1 + h1 + EPS); let a1 = u1 / fma(u1 * u1, 0.28125, 1.0);\n\
  let u2 = (w2 - h2) / (w2 + h2 + EPS); let a2 = u2 / fma(u2 * u2, 0.28125, 1.0);\n\
  let diff_a = a2 - a1; let v = diff_a * diff_a * FOUR_OVER_PI2;\n\
  let alpha = v / maxn(v - iou + (1.0 + EPS), EPS);\n\
  let ciou = (1.0 - iou) + rho2_over_c2 + v * alpha;\n\
  let nx1 = (pd.x - gt.x) / img_w; let ny1 = (pd.y - gt.y) / img_h; let nx2 = (pd.z - gt.z) / img_w; let ny2 = (pd.w - gt.w) / img_h;\n\
  let l1 = (sqrt(fma(nx1, nx1, 1e-6)) - 1e-3) + (sqrt(fma(ny1, ny1, 1e-6)) - 1e-3) + (sqrt(fma(nx2, nx2, 1e-6)) - 1e-3) + (sqrt(fma(ny2, ny2, 1e-6)) - 1e-3);\n\
  return BoxLossFwd(ciou + l1, minn(maxn(iou, 0.0), 1.0));\n\
}\n\
fn cdn_box_ciou_l1_bwd(pd: vec4<f32>, gt: vec4<f32>, img_w: f32, img_h: f32, g: f32) -> BoxLossBwd {\n\
  let dw1_raw = pd.z - pd.x; let dh1_raw = pd.w - pd.y;\n\
  let w1 = maxn(dw1_raw, 0.0) + EPS; let h1 = maxn(dh1_raw, 0.0) + EPS;\n\
  let w2 = maxn(gt.z - gt.x, 0.0) + EPS; let h2 = maxn(gt.w - gt.y, 0.0) + EPS;\n\
  let iw_raw = minn(pd.z, gt.z) - maxn(pd.x, gt.x); let ih_raw = minn(pd.w, gt.w) - maxn(pd.y, gt.y);\n\
  let iw = maxn(iw_raw, 0.0); let ih = maxn(ih_raw, 0.0); let inter = iw * ih;\n\
  let union_raw = w1 * h1 + w2 * h2 - inter; let union_v = maxn(union_raw, 0.0) + EPS;\n\
  let iou = inter / union_v; let iou_det = minn(maxn(iou, 0.0), 1.0);\n\
  let cw_raw = maxn(pd.z, gt.z) - minn(pd.x, gt.x); let ch_raw = maxn(pd.w, gt.w) - minn(pd.y, gt.y);\n\
  let cw = maxn(cw_raw, 0.0); let ch = maxn(ch_raw, 0.0);\n\
  let dx = (gt.x + gt.z) - pd.x - pd.z; let dy = (gt.y + gt.w) - pd.y - pd.w;\n\
  let c2 = cw * cw + ch * ch + EPS; let rho2_over_c2 = ((dx * dx + dy * dy) * 0.25) / c2;\n\
  let s1 = w1 + h1 + EPS; let u1 = (w1 - h1) / s1; let denom1 = fma(u1 * u1, 0.28125, 1.0); let a1 = u1 / denom1;\n\
  let u2 = (w2 - h2) / (w2 + h2 + EPS); let a2 = u2 / fma(u2 * u2, 0.28125, 1.0);\n\
  let diff_a = a2 - a1; let v = diff_a * diff_a * FOUR_OVER_PI2; let alpha = v / maxn(v - iou + (1.0 + EPS), EPS);\n\
  let d_union_raw = select(0.0, g * iou / union_v, union_raw > 0.0); let d_inter = -g / union_v - d_union_raw;\n\
  var d_w1 = d_union_raw * h1; var d_h1 = d_union_raw * w1;\n\
  let d_iw_raw = select(0.0, d_inter * ih, iw_raw > 0.0); let d_ih_raw = select(0.0, d_inter * iw, ih_raw > 0.0);\n\
  var d_px1 = -d_iw_raw * max_wa(pd.x, gt.x); var d_py1 = -d_ih_raw * max_wa(pd.y, gt.y);\n\
  var d_px2 = d_iw_raw * min_wa(pd.z, gt.z); var d_py2 = d_ih_raw * min_wa(pd.w, gt.w);\n\
  let d_rho2 = g / c2; let d_c2 = -g * rho2_over_c2 / c2; let d_dx = d_rho2 * 0.5 * dx; let d_dy = d_rho2 * 0.5 * dy;\n\
  d_px1 -= d_dx; d_px2 -= d_dx; d_py1 -= d_dy; d_py2 -= d_dy;\n\
  let d_cw_raw = select(0.0, d_c2 * 2.0 * cw, cw_raw > 0.0); let d_ch_raw = select(0.0, d_c2 * 2.0 * ch, ch_raw > 0.0);\n\
  d_px1 -= d_cw_raw * min_wa(pd.x, gt.x); d_py1 -= d_ch_raw * min_wa(pd.y, gt.y);\n\
  d_px2 += d_cw_raw * max_wa(pd.z, gt.z); d_py2 += d_ch_raw * max_wa(pd.w, gt.w);\n\
  let d_a1 = -(g * alpha) * (2.0 * FOUR_OVER_PI2) * diff_a;\n\
  let d_u1 = d_a1 * (1.0 - 0.28125 * u1 * u1) / (denom1 * denom1);\n\
  d_w1 += d_u1 * (1.0 - u1) / s1; d_h1 -= d_u1 * (1.0 + u1) / s1;\n\
  let d_dw1 = select(0.0, d_w1, dw1_raw > 0.0); let d_dh1 = select(0.0, d_h1, dh1_raw > 0.0);\n\
  d_px1 -= d_dw1; d_px2 += d_dw1; d_py1 -= d_dh1; d_py2 += d_dh1;\n\
  let nx1 = (pd.x - gt.x) / img_w; let ny1 = (pd.y - gt.y) / img_h; let nx2 = (pd.z - gt.z) / img_w; let ny2 = (pd.w - gt.w) / img_h;\n\
  d_px1 += g * (nx1 / sqrt(fma(nx1, nx1, 1e-6))) / img_w; d_py1 += g * (ny1 / sqrt(fma(ny1, ny1, 1e-6))) / img_h;\n\
  d_px2 += g * (nx2 / sqrt(fma(nx2, nx2, 1e-6))) / img_w; d_py2 += g * (ny2 / sqrt(fma(ny2, ny2, 1e-6))) / img_h;\n\
  return BoxLossBwd(d_px1, d_py1, d_px2, d_py2, iou_det);\n\
}\n";

/// Emit `decode_side_dfl(q, side, reg_max, ...)` reading either `BOX_BASE` alone (`with_delta == false`)
/// or `BOX_BASE + D_BOX` (`with_delta == true`). Uses a register array when `R > 0` (`reg_max <= 32`).
fn emit_dfl_decode_fn(r_spec: u32, with_delta: bool) -> String {
    let (args, load_x, base_d) = if with_delta {
        (
            "q: u32, side: u32, reg_max: u32, off_base: u32, off_dbox: u32",
            "BOX_BASE[base_b + r] + D_BOX[base_d + r]",
            " let base_d = off_dbox + row_off;",
        )
    } else {
        ("q: u32, side: u32, reg_max: u32, off_base: u32", "BOX_BASE[base_b + r]", "")
    };
    let (n_expr, arr_decl, arr_store, x2) = if r_spec > 0 {
        ("R", "  var x_arr: array<f32, R>;\n", "    x_arr[r] = x;\n", "x_arr[r]".into())
    } else {
        ("reg_max", "", "", format!("({load_x})"))
    };
    format!(
        "fn decode_side_dfl({args}) -> f32 {{\n\
         \x20 let row_off = (q * 4u + side) * {n_expr}; let base_b = off_base + row_off;{base_d}\n\
         {arr_decl}\x20 var m = -3.4028234663852886e38; var live = false; var bad = false;\n\
         \x20 for (var r = 0u; r < {n_expr}; r++) {{\n\
         \x20   let x = {load_x};\n{arr_store}\
         \x20   if (is_nan_f(x) || (!is_finite_f(x) && x > 0.0)) {{ bad = true; }}\n\
         \x20   if (is_finite_f(x)) {{ m = select(x, max(m, x), live); live = true; }}\n\
         \x20 }}\n\
         \x20 if (bad || !live) {{ return qnan_f(); }}\n\
         \x20 var zs = 0.0; var num = 0.0;\n\
         \x20 for (var r = 0u; r < {n_expr}; r++) {{ let e = safe_exp_neg({x2} - m); zs += e; num = fma(e, f32(r), num); }}\n\
         \x20 if (!is_finite_f(zs) || !(zs > 0.0)) {{ return qnan_f(); }}\n\
         \x20 return num / zs;\n}}\n"
    )
}

/// Emit `write_side_dfl_bwd(q, side, reg_max, off_base, off_dbox, dist, g_dist)` writing
/// `GRAD_D_BOX[(q * 4 + side) * reg_max + r] = g_dist * p[r] * (r - dist)`.
fn emit_dfl_bwd_fn(r_spec: u32) -> String {
    let (n_expr, x_decl, x_store, e_pass, p_expr) = if r_spec > 0 {
        (
            "R",
            "  var x_arr: array<f32, R>;\n",
            " x_arr[r] = x;",
            "  var e_arr: array<f32, R>; var zs = 0.0;\n  for (var r = 0u; r < R; r++) { let e = safe_exp_neg(x_arr[r] - m); e_arr[r] = e; zs += e; }\n",
            "(e_arr[r] * inv_z)",
        )
    } else {
        (
            "reg_max",
            "",
            "",
            "  var zs = 0.0; for (var r = 0u; r < reg_max; r++) { zs += safe_exp_neg((BOX_BASE[base_b + r] + D_BOX[base_d + r]) - m); }\n",
            "(safe_exp_neg((BOX_BASE[base_b + r] + D_BOX[base_d + r]) - m) * inv_z)",
        )
    };
    format!(
        "fn write_side_dfl_bwd(q: u32, side: u32, reg_max: u32, off_base: u32, off_dbox: u32, dist: f32, g_dist: f32) {{\n\
         \x20 let row_off = (q * 4u + side) * {n_expr};\n\
         \x20 if (is_nan_f(dist)) {{ for (var r = 0u; r < {n_expr}; r++) {{ GRAD_D_BOX[row_off + r] = qnan_f(); }} return; }}\n\
         \x20 let base_b = off_base + row_off; let base_d = off_dbox + row_off;\n{x_decl}\
         \x20 var m = -3.4028234663852886e38; var live = false;\n\
         \x20 for (var r = 0u; r < {n_expr}; r++) {{\n\
         \x20   let x = BOX_BASE[base_b + r] + D_BOX[base_d + r];{x_store}\n\
         \x20   if (is_finite_f(x)) {{ m = select(x, max(m, x), live); live = true; }}\n\
         \x20 }}\n{e_pass}\
         \x20 let inv_z = 1.0 / zs;\n\
         \x20 for (var r = 0u; r < {n_expr}; r++) {{ GRAD_D_BOX[row_off + r] = g_dist * {p_expr} * (f32(r) - dist); }}\n}}\n"
    )
}

fn emit_margin_vars_only(has_margin: bool, mf_expr: &str) -> String {
    if !has_margin {
        return String::new();
    }
    format!(
        "  let mf = {mf_expr}; let wx = x2_0 - x1_0; let wy = y2_0 - y1_0;\n\
         \x20 let ux = (maxn(wx, 0.0) - 0.5) * 0.5; let uy = (maxn(wy, 0.0) - 0.5) * 0.5;\n"
    )
}

fn emit_margin_fwd(has_margin: bool, mf_expr: &str) -> String {
    if !has_margin {
        return "  let x1 = x1_0; let y1 = y1_0; let x2 = x2_0; let y2 = y2_0;\n".into();
    }
    format!(
        "{}\x20 let mdx = minn(maxn(ux, 0.0), mf); let mdy = minn(maxn(uy, 0.0), mf);\n\
         \x20 let x1 = x1_0 + mdx; let y1 = y1_0 + mdy; let x2 = x2_0 - mdx; let y2 = y2_0 - mdy;\n",
        emit_margin_vars_only(true, mf_expr)
    )
}

fn emit_anchor_decode_sides(with_delta: bool, with_pos_w: bool, ind: &str) -> String {
    let extra = if with_delta { ", off_dbox" } else { "" };
    let pw = if with_pos_w { " let pos_w = ANCHORS[off_anc + 3u * n + q];" } else { "" };
    format!(
        "{ind}let ax = ANCHORS[off_anc + q]; let ay = ANCHORS[off_anc + n + q]; let st = ANCHORS[off_anc + 2u * n + q];{pw}\n\
         {ind}let d0 = decode_side_dfl(q, 0u, reg_max, off_base{extra}); let d1 = decode_side_dfl(q, 1u, reg_max, off_base{extra});\n\
         {ind}let d2 = decode_side_dfl(q, 2u, reg_max, off_base{extra}); let d3 = decode_side_dfl(q, 3u, reg_max, off_base{extra});\n\
         {ind}let x1_0 = ax - d0 * st; let y1_0 = ay - d1 * st; let x2_0 = ax + d2 * st; let y2_0 = ay + d3 * st;\n"
    )
}

fn emit_wg_sum_reduce(wg: u32, store: &str) -> String {
    format!(
        "  sh[lid] = acc; workgroupBarrier();\n\
         \x20 for (var step = {}u; step > 0u; step >>= 1u) {{ if (lid < step) {{ sh[lid] += sh[lid + step]; }} workgroupBarrier(); }}\n\
         \x20 if (lid == 0u) {{ {store} }}\n",
        wg >> 1
    )
}

fn emit_margin_bwd(has_margin: bool) -> &'static str {
    if !has_margin {
        "  let gx1_0 = gx1; let gy1_0 = gy1; let gx2_0 = gx2; let gy2_0 = gy2;\n"
    } else {
        "  let g_wx = select(0.0, select(0.0, gx1 - gx2, ux >= 0.0 && ux <= mf) * 0.5, wx > 0.0);\n\
         \x20 let gx1_0 = gx1 - g_wx; let gx2_0 = gx2 + g_wx;\n\
         \x20 let g_wy = select(0.0, select(0.0, gy1 - gy2, uy >= 0.0 && uy <= mf) * 0.5, wy > 0.0);\n\
         \x20 let gy1_0 = gy1 - g_wy; let gy2_0 = gy2 + g_wy;\n"
    }
}

const WRITE_4_SIDES_BWD: &str = "\
  write_side_dfl_bwd(q, 0u, reg_max, off_base, off_dbox, d0, -gx1_0 * st);\n\
  write_side_dfl_bwd(q, 1u, reg_max, off_base, off_dbox, d1, -gy1_0 * st);\n\
  write_side_dfl_bwd(q, 2u, reg_max, off_base, off_dbox, d2,  gx2_0 * st);\n\
  write_side_dfl_bwd(q, 3u, reg_max, off_base, off_dbox, d3,  gy2_0 * st);\n";

/// Non-grad single-dispatch DFL box decode (`BOX_BASE [N, 4*R]` + `ANCHORS [4, N]` -> `PD_BOXES [N, 4]`).
pub(super) fn gen_sparse_cdn_decode_fwd(spec: &Spec) -> String {
    let (r_spec, has_margin) = (spec.get_u32("R", 0), spec.get_bool("HAS_MARGIN"));
    format!(
        "{COMMON_MATH}{}{}{WGSL_MAIN_64}\
         \x20 let q = linear_id(wid, nwg, lid, 64u); let n = pu(0u); if (q >= n) {{ return; }}\n\
         \x20 let reg_max = pu(1u); let off_base = pu(2u); let off_anc = pu(3u);\n{}{}\
         \x20 let o = q * 4u; PD_BOXES[o] = x1; PD_BOXES[o + 1u] = y1; PD_BOXES[o + 2u] = x2; PD_BOXES[o + 3u] = y2;\n}}\n",
        emit_binds(&[("BOX_BASE", "f32"), ("ANCHORS", "f32")], &[("PD_BOXES", "f32")]),
        emit_dfl_decode_fn(r_spec, false),
        emit_anchor_decode_sides(false, false, "  "),
        emit_margin_fwd(has_margin, "pf(4u)"),
    )
}

/// Backward for iterative CDN `pd_boxes` (`GRAD_BOXES [N, 4]` -> `GRAD_D_BOX [N, 4*R]`).
pub(super) fn gen_sparse_cdn_decode_bwd(spec: &Spec) -> String {
    let (r_spec, has_margin) = (spec.get_u32("R", 0), spec.get_bool("HAS_MARGIN"));
    format!(
        "{COMMON_MATH}{}{}{}{WGSL_MAIN_64}\
         \x20 let q = linear_id(wid, nwg, lid, 64u); let n = pu(0u); if (q >= n) {{ return; }}\n\
         \x20 let reg_max = pu(1u); let off_base = pu(2u); let off_dbox = pu(3u); let off_anc = pu(4u); let off_gbox = pu(5u);\n{}{}\
         \x20 let go = off_gbox + q * 4u; let gx1 = GRAD_BOXES[go]; let gy1 = GRAD_BOXES[go + 1u]; let gx2 = GRAD_BOXES[go + 2u]; let gy2 = GRAD_BOXES[go + 3u];\n\
         {}{WRITE_4_SIDES_BWD}}}\n",
        emit_binds(
            &[("BOX_BASE", "f32"), ("D_BOX", "f32"), ("ANCHORS", "f32"), ("GRAD_BOXES", "f32")],
            &[("GRAD_D_BOX", "f32")]
        ),
        emit_dfl_decode_fn(r_spec, true),
        emit_dfl_bwd_fn(r_spec),
        emit_anchor_decode_sides(true, false, "  "),
        emit_margin_vars_only(has_margin, "pf(6u)"),
        emit_margin_bwd(has_margin),
    )
}

/// Fused CDN box DFL decode + CIoU + Charbonnier L1 + optional IoU BCE forward + partial workgroup reduction.
pub(super) fn gen_sparse_cdn_box_fwd(spec: &Spec) -> String {
    let (r_spec, has_margin, has_iou) =
        (spec.get_u32("R", 0), spec.get_bool("HAS_MARGIN"), spec.get_bool("HAS_IOU"));
    let iou_term = if has_iou {
        "    let z_iou = D_IOU[off_diou + q]; acc += pos_w * box_scale * bl.loss + pos_w * iou_scale * (softplus_f(z_iou) - z_iou * bl.iou_det);\n"
    } else {
        "    acc += pos_w * box_scale * bl.loss;\n"
    };
    format!(
        "{COMMON_MATH}{BOX_LOSS_MATH}{}{}var<workgroup> sh: array<f32, {BOX_FWD_WG}>;\n\
         @compute @workgroup_size({BOX_FWD_WG})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let wg_id = wid.y * nwg.x + wid.x; let num_wgs = pu(2u); if (wg_id >= num_wgs) {{ return; }}\n\
         \x20 let n = pu(0u); let reg_max = pu(1u); let off_base = pu(3u); let off_dbox = pu(4u); let off_anc = pu(5u); let off_gt = pu(6u); let off_diou = pu(7u);\n\
         \x20 let img_w = pf(9u); let img_h = pf(10u); let box_scale = pf(11u); let iou_scale = pf(12u);\n\
         \x20 let stride = num_wgs * {BOX_FWD_WG}u; var acc = 0.0;\n\
         \x20 for (var q = wg_id * {BOX_FWD_WG}u + lid; q < n; q += stride) {{\n{}{}\
         \x20   let po = q * 4u; PD_BOXES[po] = x1; PD_BOXES[po + 1u] = y1; PD_BOXES[po + 2u] = x2; PD_BOXES[po + 3u] = y2;\n\
         \x20   let go = off_gt + po; let gt = vec4<f32>(GT_BOXES[go], GT_BOXES[go + 1u], GT_BOXES[go + 2u], GT_BOXES[go + 3u]);\n\
         \x20   let bl = cdn_box_ciou_l1_fwd(vec4<f32>(x1, y1, x2, y2), gt, img_w, img_h); IOU_DET[q] = bl.iou_det;\n\
         {iou_term}\x20 }}\n{}}}\n",
        emit_binds(
            &[
                ("BOX_BASE", "f32"),
                ("D_BOX", "f32"),
                ("ANCHORS", "f32"),
                ("GT_BOXES", "f32"),
                ("D_IOU", "f32")
            ],
            &[("PD_BOXES", "f32"), ("IOU_DET", "f32"), ("LOSS_PART", "f32")],
        ),
        emit_dfl_decode_fn(r_spec, true),
        emit_anchor_decode_sides(true, true, "    "),
        emit_margin_fwd(has_margin, "pf(8u)"),
        emit_wg_sum_reduce(BOX_FWD_WG, "LOSS_PART[wg_id] = sh[0];"),
    )
}

/// Fused CDN box + optional IoU BCE analytical backward (1 dispatch, zero float atomics).
pub(super) fn gen_sparse_cdn_box_bwd(spec: &Spec) -> String {
    let (r_spec, has_margin, has_iou, need_box) = (
        spec.get_u32("R", 0),
        spec.get_bool("HAS_MARGIN"),
        spec.get_bool("HAS_IOU"),
        spec.get_bool("NEED_BOX"),
    );
    let need_iou = spec.get_bool("NEED_IOU") && has_iou;
    let bwd_fn = if need_box { emit_dfl_bwd_fn(r_spec) } else { String::new() };
    let box_grad = if need_box {
        let rm = if r_spec > 0 { "R" } else { "reg_max" };
        let iou_ext = if need_iou { " let iou_det = bwd.iou_det;" } else { "" };
        format!(
            "  let s_box = g_out * (pos_w * box_scale);\n\
             \x20 let any_bad = is_nan_f(d0) || is_nan_f(d1) || is_nan_f(d2) || is_nan_f(d3);\n\
             \x20 let bwd = cdn_box_ciou_l1_bwd(pd, gt, img_w, img_h, s_box);{iou_ext}\n\
             \x20 if (!any_bad && s_box == 0.0 && !is_nan_f(bwd.dx1) && !is_nan_f(bwd.dy1) && !is_nan_f(bwd.dx2) && !is_nan_f(bwd.dy2)) {{\n\
             \x20   let base_out = q * 4u * {rm}; for (var k = 0u; k < 4u * {rm}; k++) {{ GRAD_D_BOX[base_out + k] = 0.0; }}\n\
             \x20 }} else {{\n\
             \x20   let gx1 = bwd.dx1; let gy1 = bwd.dy1; let gx2 = bwd.dx2; let gy2 = bwd.dy2;\n\
             {}{WRITE_4_SIDES_BWD}\x20 }}\n",
            emit_margin_bwd(has_margin)
        )
    } else {
        "  let iou_det = cdn_box_ciou_l1_fwd(pd, gt, img_w, img_h).iou_det;\n".into()
    };
    let iou_grad = if need_iou {
        "  GRAD_D_IOU[q] = g_out * (pos_w * iou_scale) * (sigm_f(D_IOU[off_diou + q]) - iou_det);\n"
    } else {
        ""
    };
    format!(
        "{COMMON_MATH}{BOX_LOSS_MATH}{}{}{bwd_fn}{WGSL_MAIN_64}\
         \x20 let q = linear_id(wid, nwg, lid, 64u); let n = pu(0u); if (q >= n) {{ return; }}\n\
         \x20 let reg_max = pu(1u); let off_base = pu(2u); let off_dbox = pu(3u); let off_anc = pu(4u); let off_gt = pu(5u); let off_diou = pu(6u); let off_gout = pu(7u);\n\
         \x20 let img_w = pf(9u); let img_h = pf(10u); let box_scale = pf(11u); let iou_scale = pf(12u); let g_out = GRAD_OUT[off_gout];\n{}{}\
         \x20 let pd = vec4<f32>(x1, y1, x2, y2); let go = off_gt + q * 4u;\n\
         \x20 let gt = vec4<f32>(GT_BOXES[go], GT_BOXES[go + 1u], GT_BOXES[go + 2u], GT_BOXES[go + 3u]);\n\
         {box_grad}{iou_grad}}}\n",
        emit_binds(
            &[
                ("BOX_BASE", "f32"),
                ("D_BOX", "f32"),
                ("ANCHORS", "f32"),
                ("GT_BOXES", "f32"),
                ("D_IOU", "f32"),
                ("GRAD_OUT", "f32")
            ],
            &[("GRAD_D_BOX", "f32"), ("GRAD_D_IOU", "f32")],
        ),
        emit_dfl_decode_fn(r_spec, true),
        emit_anchor_decode_sides(true, true, "  "),
        emit_margin_fwd(has_margin, "pf(8u)"),
    )
}

fn emit_cls_elem_exprs(spec: &Spec, backward: bool) -> String {
    let (cls_kind, neg_mode, qfl_mode) =
        (spec.get_u32("CLS_KIND", 0), spec.get_u32("NEG_MODE", 0), spec.get_u32("QFL_MODE", 0));
    let q_expr = if spec.get_bool("USES_QUALITY") { "minn(maxn(iou_q, 0.05), 1.0) * pw" } else { "pw" };
    let common = format!(
        "let q = idx / nc; let z = CLS_BASE[off_cb + idx] + D_CLS[off_dc + idx]; let oh = POS_ONEHOT[off_oh + idx];\n\
         \x20   let pw = POS_WEIGHT[off_pw + q]; let am = ACTIVE_MASK[off_am + q]; let iou_q = IOU_DET[off_iou + q];\n\
         \x20   let t = oh * ({q_expr}); let bg = am - oh; let sp = softplus_f(z); let p = sigm_f(z);"
    );
    if !backward {
        let neg_base = match neg_mode {
            0 => "sp",
            1 => "p * sp",
            2 => "p * p * sp",
            _ => "safe_exp_neg(-neg_gm * softplus_f(-z)) * sp",
        };
        let pos_expr = match (cls_kind, qfl_mode) {
            (1, _) => "let pos_loss = bce_pos * t;",
            (2, 1) => "let d = p - t; let pos_loss = sqrt(fma(d, d, 1e-12)) * bce_pos * oh;",
            (2, 2) => "let d = p - t; let pos_loss = (d * d) * bce_pos * oh;",
            (2, 3) => {
                "let d = p - t; let pos_loss = exp(qfl_beta * log(sqrt(fma(d, d, 1e-12)))) * bce_pos * oh;"
            }
            _ => "let pos_loss = bce_pos * oh;",
        };
        format!(
            "    {common}\n\
             \x20   let neg_loss = (({neg_base}) * neg_sc) * bg; let bce_pos = sp - z * t; {pos_expr}\n\
             \x20   acc += neg_loss + pos_loss;\n"
        )
    } else {
        let d_neg = match neg_mode {
            0 => "let d_neg_base = p;",
            1 => "let d_neg_base = p * fma(q_sig, sp, p);",
            2 => "let d_neg_base = (p * p) * fma(2.0 * q_sig, sp, p);",
            _ => "let d_neg_base = safe_exp_neg(-neg_gm * softplus_f(-z)) * fma(neg_gm * q_sig, sp, p);",
        };
        let d_pos = match (cls_kind, qfl_mode) {
            (1, _) => "let d_pos = (p - t) * t;",
            (2, 1) => {
                "let d = p - t; let s = sqrt(fma(d, d, 1e-12)); let d_pos = fma((d / s) * (p * q_sig), sp - z * t, s * d) * oh;"
            }
            (2, 2) => {
                "let d = p - t; let d_pos = fma((2.0 * d) * (p * q_sig), sp - z * t, (d * d) * d) * oh;"
            }
            (2, 3) => {
                "let d = p - t; let d2 = fma(d, d, 1e-12); let w = exp(qfl_beta * log(sqrt(d2))); let d_pos = fma((qfl_beta * w * d / d2) * (p * q_sig), sp - z * t, w * d) * oh;"
            }
            _ => "let d_pos = (p - t) * oh;",
        };
        format!(
            "  {common} let q_sig = sigm_f(-z);\n\
             \x20 {d_neg} {d_pos}\n\
             \x20 GRAD_D_CLS[idx] = g_scale * ((d_neg_base * neg_sc) * bg + d_pos);\n"
        )
    }
}

/// Fused CDN classification loss forward (Plain BCE, MAL, VFL, QFL) + partial workgroup reduction.
pub(super) fn gen_sparse_cdn_cls_fwd(spec: &Spec) -> String {
    format!(
        "{COMMON_MATH}{}var<workgroup> sh: array<f32, {CLS_FWD_WG}>;\n{WGSL_MAIN_1D}\
         \x20 let wg_id = wid.y * nwg.x + wid.x; let num_wgs = pu(2u); if (wg_id >= num_wgs) {{ return; }}\n\
         \x20 let total = pu(0u); let nc = pu(1u); let off_cb = pu(3u); let off_dc = pu(4u); let off_oh = pu(5u);\n\
         \x20 let off_pw = pu(6u); let off_am = pu(7u); let off_iou = pu(8u);\n\
         \x20 let neg_sc = pf(9u); let neg_gm = pf(10u); let qfl_beta = pf(11u); let final_scale = pf(12u);\n\
         \x20 let stride = num_wgs * {CLS_FWD_WG}u; var acc = 0.0;\n\
         \x20 for (var idx = wg_id * {CLS_FWD_WG}u + lid; idx < total; idx += stride) {{\n{}\x20 }}\n{}}}\n",
        emit_binds(
            &[
                ("CLS_BASE", "f32"),
                ("D_CLS", "f32"),
                ("POS_ONEHOT", "f32"),
                ("POS_WEIGHT", "f32"),
                ("ACTIVE_MASK", "f32"),
                ("IOU_DET", "f32")
            ],
            &[("LOSS_PART", "f32")],
        ),
        emit_cls_elem_exprs(spec, false),
        emit_wg_sum_reduce(CLS_FWD_WG, "LOSS_PART[wg_id] = sh[0] * final_scale;"),
    )
}

/// Fused CDN classification loss analytical backward (Plain BCE, MAL, VFL, QFL; 1 dispatch).
pub(super) fn gen_sparse_cdn_cls_bwd(spec: &Spec) -> String {
    format!(
        "{COMMON_MATH}{}{WGSL_MAIN_1D}\
         \x20 let idx = linear_id(wid, nwg, lid, 256u); let total = pu(0u); if (idx >= total) {{ return; }}\n\
         \x20 let nc = pu(1u); let off_cb = pu(2u); let off_dc = pu(3u); let off_oh = pu(4u);\n\
         \x20 let off_pw = pu(5u); let off_am = pu(6u); let off_iou = pu(7u); let off_gout = pu(8u);\n\
         \x20 let neg_sc = pf(9u); let neg_gm = pf(10u); let qfl_beta = pf(11u); let g_scale = GRAD_OUT[off_gout] * pf(12u);\n\
         {}}}\n",
        emit_binds(
            &[
                ("CLS_BASE", "f32"),
                ("D_CLS", "f32"),
                ("POS_ONEHOT", "f32"),
                ("POS_WEIGHT", "f32"),
                ("ACTIVE_MASK", "f32"),
                ("IOU_DET", "f32"),
                ("GRAD_OUT", "f32")
            ],
            &[("GRAD_D_CLS", "f32")],
        ),
        emit_cls_elem_exprs(spec, true),
    )
}

/// Deterministic 1-workgroup portable binary-tree reduction summing `PART[0..count]` * `scale` -> `OUT[0]`.
pub(super) fn gen_sparse_cdn_reduce_sum(_spec: &Spec) -> String {
    format!(
        "{}var<workgroup> sh: array<f32, {REDUCE_WG}>;\n\
         @compute @workgroup_size({REDUCE_WG})\n\
         fn main(@builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let count = pu(0u); let scale = pf(1u); var acc = 0.0;\n\
         \x20 for (var i = lid; i < count; i += {REDUCE_WG}u) {{ acc += PART[i]; }}\n{}}}\n",
        emit_binds(&[("PART", "f32")], &[("OUT", "f32")]),
        emit_wg_sum_reduce(REDUCE_WG, "OUT[0] = sh[0] * scale;"),
    )
}
