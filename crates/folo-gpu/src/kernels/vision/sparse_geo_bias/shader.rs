//! WGSL shader generators for the fused differentiable pairwise geometric relation bias kernels
//! (`sparse_geo_bias_fwd`, `sparse_geo_bias_bwd_boxes`, `sparse_geo_bias_bwd_params_part`,
//! `sparse_geo_bias_bwd_params_reduce`).

use std::fmt::Write as _;

use crate::kernels::{emit_binds, scalar_io};
use crate::pipeline::Spec;

const COMMON_MATH: &str = "\
fn is_nan_f(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }\n\
fn maxn(a: f32, b: f32) -> f32 { return select(select(max(a, b), a, is_nan_f(b)), b, is_nan_f(a)); }\n\
fn minn(a: f32, b: f32) -> f32 { return select(select(min(a, b), a, is_nan_f(b)), b, is_nan_f(a)); }\n\
fn silu_f(x: f32) -> f32 {\n\
  let e = exp(-abs(x));\n\
  let inv = 1.0 / (1.0 + e);\n\
  return select(x * e, x, x >= 0.0) * inv;\n\
}\n\
struct Rel5 { r0: f32, r1: f32, r2: f32, r3: f32, r4: f32 }\n\
fn compute_rel5(bi: vec4<f32>, bj: vec4<f32>) -> Rel5 {\n\
  let cx_i = (bi.x + bi.z) * 0.5;\n\
  let cy_i = (bi.y + bi.w) * 0.5;\n\
  let bw_i = maxn(bi.z - bi.x, 1e-3);\n\
  let bh_i = maxn(bi.w - bi.y, 1e-3);\n\
  let cx_j = (bj.x + bj.z) * 0.5;\n\
  let cy_j = (bj.y + bj.w) * 0.5;\n\
  let bw_j = maxn(bj.z - bj.x, 1e-3);\n\
  let bh_j = maxn(bj.w - bj.y, 1e-3);\n\
  let dcx = cx_i - cx_j;\n\
  let dcy = cy_i - cy_j;\n\
  let abs_dx = sqrt(fma(dcx, dcx, 1e-6));\n\
  let abs_dy = sqrt(fma(dcy, dcy, 1e-6));\n\
  let r0 = log(abs_dx / bw_i + 1e-3);\n\
  let r1 = log(abs_dy / bh_i + 1e-3);\n\
  let r2 = log(minn(maxn(bw_j / bw_i, 1e-4), 1e4));\n\
  let r3 = log(minn(maxn(bh_j / bh_i, 1e-4), 1e4));\n\
  let ix1 = maxn(bi.x, bj.x);\n\
  let iy1 = maxn(bi.y, bj.y);\n\
  let ix2 = minn(bi.z, bj.z);\n\
  let iy2 = minn(bi.w, bj.w);\n\
  let iw = maxn(ix2 - ix1, 0.0);\n\
  let ih = maxn(iy2 - iy1, 0.0);\n\
  let inter = iw * ih;\n\
  let union_v = maxn(bw_i * bh_i + bw_j * bh_j - inter, 1e-6);\n\
  return Rel5(r0, r1, r2, r3, inter / union_v);\n\
}\n";

const BWD_BOX_HELPERS: &str = "\
fn max_wa(a: f32, b: f32) -> f32 { return select(select(0.0, 0.5, a == b), 1.0, a > b); }\n\
fn min_wa(a: f32, b: f32) -> f32 { return select(select(0.0, 0.5, a == b), 1.0, a < b); }\n\
fn dsilu_f(u: f32) -> f32 {\n\
  let e = exp(-abs(u));\n\
  let inv = 1.0 / (1.0 + e);\n\
  let s = select(e * inv, inv, u >= 0.0);\n\
  return s + u * (e * inv * inv);\n\
}\n";

const SILU_AND_DSILU: &str = "\
fn silu_and_dsilu(u: f32) -> vec2<f32> {\n\
  let e = exp(-abs(u));\n\
  let inv = 1.0 / (1.0 + e);\n\
  let s = select(e * inv, inv, u >= 0.0);\n\
  let a = select(u * e, u, u >= 0.0) * inv;\n\
  let ds = s + u * (e * inv * inv);\n\
  return vec2<f32>(a, ds);\n\
}\n";

fn p_mode_quads(p_mode: u32) -> u32 {
    match p_mode {
        0 => 1,
        1 => 2,
        _ => 8,
    }
}

fn weight_io(spec: &Spec, with_grad: bool) -> String {
    let f16 = spec.is_f16();
    let mut s = String::new();
    s.push_str(&scalar_io("W1E", "ld_w1", None, f16 && spec.get_bool("W1_F16")));
    s.push_str(&scalar_io("B1E", "ld_b1", None, f16 && spec.get_bool("B1_F16")));
    s.push_str(&scalar_io("W2E", "ld_w2", None, f16 && spec.get_bool("W2_F16")));
    if with_grad {
        s.push_str(&scalar_io("GE", "ld_grad", None, f16 && spec.get_bool("GRAD_F16")));
    }
    s
}

/// Emit cooperative workgroup load of `sh_w2[q * 32u + h]` (packing 4 heads per `vec4<f32>`).
fn emit_load_sh_w2(wg: u32, n_quads: u32) -> String {
    let mut s = String::new();
    let limit = match n_quads {
        1 => "h_dim".to_string(),
        2 => "2u * h_dim".to_string(),
        _ => "((p_dim + 3u) >> 2u) * h_dim".to_string(),
    };
    let loop_hdr = if n_quads * 32 <= wg {
        format!("  if (lid < {limit}) {{\n    let idx = lid;\n")
    } else {
        format!("  for (var idx = lid; idx < {limit}; idx += {wg}u) {{\n")
    };
    s.push_str(&loop_hdr);
    if n_quads == 1 {
        s.push_str(
            "    let h = idx;\n\
             \x20   let v0 = ld_w2(W2[h]);\n\
             \x20   var v1 = 0.0;\n\
             \x20   if (1u < p_dim) { v1 = ld_w2(W2[h_dim + h]); }\n\
             \x20   var v2 = 0.0;\n\
             \x20   if (2u < p_dim) { v2 = ld_w2(W2[2u * h_dim + h]); }\n\
             \x20   var v3 = 0.0;\n\
             \x20   if (3u < p_dim) { v3 = ld_w2(W2[3u * h_dim + h]); }\n\
             \x20   sh_w2[h] = vec4<f32>(v0, v1, v2, v3);\n",
        );
    } else {
        s.push_str(
            "    let q = idx / h_dim;\n\
             \x20   let h = idx - q * h_dim;\n\
             \x20   let p0 = q * 4u;\n\
             \x20   var v0 = 0.0;\n\
             \x20   if (p0 < p_dim) { v0 = ld_w2(W2[p0 * h_dim + h]); }\n\
             \x20   var v1 = 0.0;\n\
             \x20   if (p0 + 1u < p_dim) { v1 = ld_w2(W2[(p0 + 1u) * h_dim + h]); }\n\
             \x20   var v2 = 0.0;\n\
             \x20   if (p0 + 2u < p_dim) { v2 = ld_w2(W2[(p0 + 2u) * h_dim + h]); }\n\
             \x20   var v3 = 0.0;\n\
             \x20   if (p0 + 3u < p_dim) { v3 = ld_w2(W2[(p0 + 3u) * h_dim + h]); }\n\
             \x20   sh_w2[q * 32u + h] = vec4<f32>(v0, v1, v2, v3);\n",
        );
    }
    s.push_str("  }\n");
    s
}

/// Emit `GRAD_OUT` quad loads `g0 .. g{n_quads-1}` for a single `(b, i, j)` pair at `base_expr` with stride `nn`.
fn emit_load_grad_quads(n_quads: u32, base_expr: &str, indent: &str) -> String {
    let mut s = String::new();
    for q in 0..n_quads {
        let p0 = q * 4;
        if q == 0 {
            let _ = writeln!(
                s,
                "{indent}var g0 = vec4<f32>(ld_grad(GRAD_OUT[{base_expr}]), 0.0, 0.0, 0.0);\n\
                 {indent}if (1u < p_dim) {{ g0.y = ld_grad(GRAD_OUT[{base_expr} + nn]); }}\n\
                 {indent}if (2u < p_dim) {{ g0.z = ld_grad(GRAD_OUT[{base_expr} + 2u * nn]); }}\n\
                 {indent}if (3u < p_dim) {{ g0.w = ld_grad(GRAD_OUT[{base_expr} + 3u * nn]); }}"
            );
        } else {
            let _ = writeln!(s, "{indent}var g{q} = vec4<f32>(0.0);");
            let _ = writeln!(s, "{indent}if (p_dim > {p0}u) {{");
            let _ = writeln!(
                s,
                "{indent}  g{q}.x = ld_grad(GRAD_OUT[{base_expr} + {p0}u * nn]);\n\
                 {indent}  if ({}u < p_dim) {{ g{q}.y = ld_grad(GRAD_OUT[{base_expr} + {}u * nn]); }}\n\
                 {indent}  if ({}u < p_dim) {{ g{q}.z = ld_grad(GRAD_OUT[{base_expr} + {}u * nn]); }}\n\
                 {indent}  if ({}u < p_dim) {{ g{q}.w = ld_grad(GRAD_OUT[{base_expr} + {}u * nn]); }}",
                p0 + 1,
                p0 + 1,
                p0 + 2,
                p0 + 2,
                p0 + 3,
                p0 + 3,
            );
            let _ = writeln!(s, "{indent}}}");
        }
    }
    s
}

/// Forward kernel: `boxes [B, N, 4]` + `(w1, b1, w2)` -> `out [B, heads, N, N]` (`F32`) in 1 dispatch.
pub(super) fn gen_sparse_geo_bias_fwd(spec: &Spec) -> String {
    let p_mode = spec.get_u32("P_MODE", 0);
    let n_quads = p_mode_quads(p_mode);
    let io = weight_io(spec, false);
    let binds =
        emit_binds(&[("BOXES", "vec4<f32>"), ("W1", "W1E"), ("B1", "B1E"), ("W2", "W2E")], &[("OUT", "f32")]);
    let sh_w2_len = n_quads * 32;
    let load_w2 = emit_load_sh_w2(256, n_quads);

    let mut acc_decl = String::new();
    let mut acc_fma = String::new();
    let mut out_store = String::new();
    for q in 0..n_quads {
        let p0 = q * 4;
        let _ = writeln!(acc_decl, "  var y{q} = vec4<f32>(0.0);");
        if q == 0 {
            acc_fma.push_str("    y0 = fma(sh_w2[h], ah4, y0);\n");
        } else if q < 2 {
            let _ = writeln!(acc_fma, "    y{q} = fma(sh_w2[{}u + h], ah4, y{q});", q * 32);
        } else {
            let _ = writeln!(
                acc_fma,
                "    if (p_dim > {p0}u) {{ y{q} = fma(sh_w2[{}u + h], ah4, y{q}); }}",
                q * 32
            );
        }
        if q == 0 {
            let _ = writeln!(
                out_store,
                "  OUT[out_base] = y0.x;\n\
                 \x20 if (1u < p_dim) {{ OUT[out_base + nn] = y0.y; }}\n\
                 \x20 if (2u < p_dim) {{ OUT[out_base + 2u * nn] = y0.z; }}\n\
                 \x20 if (3u < p_dim) {{ OUT[out_base + 3u * nn] = y0.w; }}"
            );
        } else {
            let _ = writeln!(
                out_store,
                "  if (p_dim > {p0}u) {{\n\
                 \x20   OUT[out_base + {p0}u * nn] = y{q}.x;\n\
                 \x20   if ({}u < p_dim) {{ OUT[out_base + {}u * nn] = y{q}.y; }}\n\
                 \x20   if ({}u < p_dim) {{ OUT[out_base + {}u * nn] = y{q}.z; }}\n\
                 \x20   if ({}u < p_dim) {{ OUT[out_base + {}u * nn] = y{q}.w; }}\n\
                 \x20 }}",
                p0 + 1,
                p0 + 1,
                p0 + 2,
                p0 + 2,
                p0 + 3,
                p0 + 3,
            );
        }
    }

    format!(
        "{io}{COMMON_MATH}{binds}\
         var<workgroup> sh_w1: array<f32, 160>;\n\
         var<workgroup> sh_b1: array<f32, 32>;\n\
         var<workgroup> sh_w2: array<vec4<f32>, {sh_w2_len}>;\n\
         var<workgroup> sh_bi: array<vec4<f32>, 8>;\n\
         var<workgroup> sh_bj: array<vec4<f32>, 32>;\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let wg_id = wid.y * nwg.x + wid.x;\n\
         \x20 let total_wgs = pu(0u);\n\
         \x20 if (wg_id >= total_wgs) {{ return; }}\n\
         \x20 let n = pu(1u); let h_dim = pu(2u); let p_dim = pu(3u);\n\
         \x20 let tiles_i = pu(4u); let tiles_j = pu(5u);\n\
         \x20 let tj = wg_id % tiles_j; let rem = wg_id / tiles_j;\n\
         \x20 let ti = rem % tiles_i; let bi = rem / tiles_i;\n\
         \x20 let i0 = ti * 8u; let j0 = tj * 32u; let b_off = bi * n;\n\
         \x20 if (lid < h_dim * 5u) {{ sh_w1[lid] = ld_w1(W1[lid]); }}\n\
         \x20 if (lid < h_dim) {{ sh_b1[lid] = ld_b1(B1[lid]); }}\n\
         {load_w2}\
         \x20 if (lid < 8u && i0 + lid < n) {{ sh_bi[lid] = BOXES[b_off + i0 + lid]; }}\n\
         \x20 if (lid < 32u && j0 + lid < n) {{ sh_bj[lid] = BOXES[b_off + j0 + lid]; }}\n\
         \x20 workgroupBarrier();\n\
         \x20 let li = lid >> 5u; let lj = lid & 31u;\n\
         \x20 let i = i0 + li; let j = j0 + lj;\n\
         \x20 if (i >= n || j >= n) {{ return; }}\n\
         \x20 let rel = compute_rel5(sh_bi[li], sh_bj[lj]);\n\
         {acc_decl}\
         \x20 for (var h = 0u; h < h_dim; h++) {{\n\
         \x20   let wb = h * 5u;\n\
         \x20   let u = fma(sh_w1[wb + 4u], rel.r4,\n\
         \x20           fma(sh_w1[wb + 3u], rel.r3,\n\
         \x20           fma(sh_w1[wb + 2u], rel.r2,\n\
         \x20           fma(sh_w1[wb + 1u], rel.r1,\n\
         \x20           fma(sh_w1[wb], rel.r0, sh_b1[h])))));\n\
         \x20   let ah4 = vec4<f32>(silu_f(u));\n\
         {acc_fma}\
         \x20 }}\n\
         \x20 let nn = n * n;\n\
         \x20 let out_base = (bi * p_dim * n + i) * n + j;\n\
         {out_store}\
         }}\n"
    )
}

/// Atomic-free bitwise-deterministic `d_boxes [B, N, 4]` backward kernel:
/// one 64-thread workgroup per `(b, k)` accumulates query-side `(k, o)` and key-side `(o, k)`
/// gradients over `o = 0..N` sharing box/IoU geometry, then reduces in shared memory.
pub(super) fn gen_sparse_geo_bias_bwd_boxes(spec: &Spec) -> String {
    let p_mode = spec.get_u32("P_MODE", 0);
    let n_quads = p_mode_quads(p_mode);
    let io = weight_io(spec, true);
    let binds = emit_binds(
        &[("BOXES", "vec4<f32>"), ("W1", "W1E"), ("B1", "B1E"), ("W2", "W2E"), ("GRAD_OUT", "GE")],
        &[("D_BOXES", "vec4<f32>")],
    );
    let sh_w2_len = n_quads * 32;
    let load_w2 = emit_load_sh_w2(64, n_quads);

    let g_loads = emit_load_grad_quads(n_quads, "g_base", "  ");

    let mut da_expr = String::from("    var da = dot(g0, sh_w2[h]);\n");
    for q in 1..n_quads {
        let p0 = q * 4;
        if q < 2 {
            let _ = writeln!(da_expr, "    da += dot(g{q}, sh_w2[{}u + h]);", q * 32);
        } else {
            let _ =
                writeln!(da_expr, "    if (p_dim > {p0}u) {{ da += dot(g{q}, sh_w2[{}u + h]); }}", q * 32);
        }
    }

    format!(
        "{io}{COMMON_MATH}{BWD_BOX_HELPERS}{binds}\
         var<workgroup> sh_w1: array<f32, 160>;\n\
         var<workgroup> sh_b1: array<f32, 32>;\n\
         var<workgroup> sh_w2: array<vec4<f32>, {sh_w2_len}>;\n\
         var<workgroup> sh_red: array<vec4<f32>, 64>;\n\
         fn mlp_bwd_r(r0: f32, r1: f32, r2: f32, r3: f32, r4: f32, h_dim: u32, p_dim: u32, g_base: u32, nn: u32) -> Rel5 {{\n\
         {g_loads}\
         \x20 var dr0 = 0.0; var dr1 = 0.0; var dr2 = 0.0; var dr3 = 0.0; var dr4 = 0.0;\n\
         \x20 for (var h = 0u; h < h_dim; h++) {{\n\
         \x20   let wb = h * 5u;\n\
         \x20   let w0 = sh_w1[wb]; let w1 = sh_w1[wb + 1u]; let w2 = sh_w1[wb + 2u];\n\
         \x20   let w3 = sh_w1[wb + 3u]; let w4 = sh_w1[wb + 4u];\n\
         \x20   let u = fma(w4, r4, fma(w3, r3, fma(w2, r2, fma(w1, r1, fma(w0, r0, sh_b1[h])))));\n\
         {da_expr}\
         \x20   let du = da * dsilu_f(u);\n\
         \x20   dr0 = fma(du, w0, dr0);\n\
         \x20   dr1 = fma(du, w1, dr1);\n\
         \x20   dr2 = fma(du, w2, dr2);\n\
         \x20   dr3 = fma(du, w3, dr3);\n\
         \x20   dr4 = fma(du, w4, dr4);\n\
         \x20 }}\n\
         \x20 return Rel5(dr0, dr1, dr2, dr3, dr4);\n\
         }}\n\
         @compute @workgroup_size(64)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let wg_id = wid.y * nwg.x + wid.x;\n\
         \x20 let bn = pu(0u);\n\
         \x20 if (wg_id >= bn) {{ return; }}\n\
         \x20 let n = pu(1u); let h_dim = pu(2u); let p_dim = pu(3u);\n\
         \x20 for (var idx = lid; idx < h_dim * 5u; idx += 64u) {{ sh_w1[idx] = ld_w1(W1[idx]); }}\n\
         \x20 if (lid < h_dim) {{ sh_b1[lid] = ld_b1(B1[lid]); }}\n\
         {load_w2}\
         \x20 workgroupBarrier();\n\
         \x20 let bi = wg_id / n; let k = wg_id - bi * n;\n\
         \x20 let b_off = bi * n; let nn = n * n; let g_batch = bi * p_dim * nn;\n\
         \x20 let bk = BOXES[b_off + k];\n\
         \x20 let cx_k = (bk.x + bk.z) * 0.5; let cy_k = (bk.y + bk.w) * 0.5;\n\
         \x20 let dx_box_k = bk.z - bk.x; let dy_box_k = bk.w - bk.y;\n\
         \x20 let bw_k = maxn(dx_box_k, 1e-3); let bh_k = maxn(dy_box_k, 1e-3);\n\
         \x20 let area_k = bw_k * bh_k;\n\
         \x20 var acc_x1 = 0.0; var acc_y1 = 0.0; var acc_x2 = 0.0; var acc_y2 = 0.0;\n\
         \x20 var acc_cx = 0.0; var acc_cy = 0.0; var acc_bw = 0.0; var acc_bh = 0.0;\n\
         \x20 var acc_area = 0.0;\n\
         \x20 for (var o = lid; o < n; o += 64u) {{\n\
         \x20   let bo = BOXES[b_off + o];\n\
         \x20   let cx_o = (bo.x + bo.z) * 0.5; let cy_o = (bo.y + bo.w) * 0.5;\n\
         \x20   let bw_o = maxn(bo.z - bo.x, 1e-3); let bh_o = maxn(bo.w - bo.y, 1e-3);\n\
         \x20   let area_o = bw_o * bh_o;\n\
         \x20   let dcx = cx_k - cx_o; let dcy = cy_k - cy_o;\n\
         \x20   let abs_dx = sqrt(fma(dcx, dcx, 1e-6));\n\
         \x20   let abs_dy = sqrt(fma(dcy, dcy, 1e-6));\n\
         \x20   let ix1 = maxn(bk.x, bo.x); let iy1 = maxn(bk.y, bo.y);\n\
         \x20   let ix2 = minn(bk.z, bo.z); let iy2 = minn(bk.w, bo.w);\n\
         \x20   let iw_raw = ix2 - ix1; let ih_raw = iy2 - iy1;\n\
         \x20   let iw = maxn(iw_raw, 0.0); let ih = maxn(ih_raw, 0.0);\n\
         \x20   let inter = iw * ih;\n\
         \x20   let union_raw = area_k + area_o - inter;\n\
         \x20   let union_v = maxn(union_raw, 1e-6);\n\
         \x20   let iou = inter / union_v;\n\
         \x20   {{\n\
         \x20     let t0 = abs_dx / bw_k + 1e-3; let t1 = abs_dy / bh_k + 1e-3;\n\
         \x20     let rw_raw = bw_o / bw_k; let rh_raw = bh_o / bh_k;\n\
         \x20     let dr = mlp_bwd_r(\n\
         \x20       log(t0), log(t1),\n\
         \x20       log(minn(maxn(rw_raw, 1e-4), 1e4)),\n\
         \x20       log(minn(maxn(rh_raw, 1e-4), 1e4)),\n\
         \x20       iou, h_dim, p_dim, g_batch + k * n + o, nn,\n\
         \x20     );\n\
         \x20     let dt0 = dr.r0 / t0; let dt1 = dr.r1 / t1;\n\
         \x20     acc_cx += dt0 * dcx / (bw_k * abs_dx);\n\
         \x20     acc_cy += dt1 * dcy / (bh_k * abs_dy);\n\
         \x20     acc_bw -= dt0 * abs_dx / (bw_k * bw_k);\n\
         \x20     acc_bh -= dt1 * abs_dy / (bh_k * bh_k);\n\
         \x20     if (rw_raw >= 1e-4 && rw_raw <= 1e4) {{ acc_bw -= dr.r2 / bw_k; }}\n\
         \x20     if (rh_raw >= 1e-4 && rh_raw <= 1e4) {{ acc_bh -= dr.r3 / bh_k; }}\n\
         \x20     let d_union = -dr.r4 * iou / union_v;\n\
         \x20     let d_union_raw = select(0.0, d_union, union_raw >= 1e-6);\n\
         \x20     acc_area += d_union_raw;\n\
         \x20     let d_inter = dr.r4 / union_v - d_union_raw;\n\
         \x20     let d_iw_raw = select(0.0, d_inter * ih, iw_raw > 0.0);\n\
         \x20     let d_ih_raw = select(0.0, d_inter * iw, ih_raw > 0.0);\n\
         \x20     acc_x1 -= d_iw_raw * max_wa(bk.x, bo.x);\n\
         \x20     acc_y1 -= d_ih_raw * max_wa(bk.y, bo.y);\n\
         \x20     acc_x2 += d_iw_raw * min_wa(bk.z, bo.z);\n\
         \x20     acc_y2 += d_ih_raw * min_wa(bk.w, bo.w);\n\
         \x20   }}\n\
         \x20   {{\n\
         \x20     let t0 = abs_dx / bw_o + 1e-3; let t1 = abs_dy / bh_o + 1e-3;\n\
         \x20     let rw_raw = bw_k / bw_o; let rh_raw = bh_k / bh_o;\n\
         \x20     let dr = mlp_bwd_r(\n\
         \x20       log(t0), log(t1),\n\
         \x20       log(minn(maxn(rw_raw, 1e-4), 1e4)),\n\
         \x20       log(minn(maxn(rh_raw, 1e-4), 1e4)),\n\
         \x20       iou, h_dim, p_dim, g_batch + o * n + k, nn,\n\
         \x20     );\n\
         \x20     let dt0 = dr.r0 / t0; let dt1 = dr.r1 / t1;\n\
         \x20     acc_cx += dt0 * dcx / (bw_o * abs_dx);\n\
         \x20     acc_cy += dt1 * dcy / (bh_o * abs_dy);\n\
         \x20     if (rw_raw >= 1e-4 && rw_raw <= 1e4) {{ acc_bw += dr.r2 / bw_k; }}\n\
         \x20     if (rh_raw >= 1e-4 && rh_raw <= 1e4) {{ acc_bh += dr.r3 / bh_k; }}\n\
         \x20     let d_union = -dr.r4 * iou / union_v;\n\
         \x20     let d_union_raw = select(0.0, d_union, union_raw >= 1e-6);\n\
         \x20     acc_area += d_union_raw;\n\
         \x20     let d_inter = dr.r4 / union_v - d_union_raw;\n\
         \x20     let d_iw_raw = select(0.0, d_inter * ih, iw_raw > 0.0);\n\
         \x20     let d_ih_raw = select(0.0, d_inter * iw, ih_raw > 0.0);\n\
         \x20     acc_x1 -= d_iw_raw * (1.0 - max_wa(bo.x, bk.x));\n\
         \x20     acc_y1 -= d_ih_raw * (1.0 - max_wa(bo.y, bk.y));\n\
         \x20     acc_x2 += d_iw_raw * (1.0 - min_wa(bo.z, bk.z));\n\
         \x20     acc_y2 += d_ih_raw * (1.0 - min_wa(bo.w, bk.w));\n\
         \x20   }}\n\
         \x20 }}\n\
         \x20 let d_bw_tot = fma(acc_area, bh_k, acc_bw);\n\
         \x20 let d_bh_tot = fma(acc_area, bw_k, acc_bh);\n\
         \x20 let d_dx_box = select(0.0, d_bw_tot, dx_box_k >= 1e-3);\n\
         \x20 let d_dy_box = select(0.0, d_bh_tot, dy_box_k >= 1e-3);\n\
         \x20 sh_red[lid] = vec4<f32>(\n\
         \x20   fma(0.5, acc_cx, acc_x1) - d_dx_box,\n\
         \x20   fma(0.5, acc_cy, acc_y1) - d_dy_box,\n\
         \x20   fma(0.5, acc_cx, acc_x2) + d_dx_box,\n\
         \x20   fma(0.5, acc_cy, acc_y2) + d_dy_box,\n\
         \x20 );\n\
         \x20 workgroupBarrier();\n\
         \x20 for (var step = 32u; step > 0u; step >>= 1u) {{\n\
         \x20   if (lid < step) {{ sh_red[lid] += sh_red[lid + step]; }}\n\
         \x20   workgroupBarrier();\n\
         \x20 }}\n\
         \x20 if (lid == 0u) {{\n\
         \x20   D_BOXES[b_off + k] = sh_red[0];\n\
         \x20 }}\n\
         }}\n"
    )
}

/// Deterministic split-K pass 1 for `(d_w1, d_b1, d_w2)`:
/// computes `r` once per pair in `TILE_I x 32` cooperative tiles, then accumulates per-`h` parameter
/// gradients in registers and reduces across `N_SUB` threads into `PART [H*(6+P), S]`.
pub(super) fn gen_sparse_geo_bias_bwd_params_part(spec: &Spec) -> String {
    let p_mode = spec.get_u32("P_MODE", 0);
    let h_wide = spec.get_bool("H_WIDE");
    let n_quads = p_mode_quads(p_mode);
    let wg: u32 = if p_mode == 2 { 64 } else { 128 };
    let tile_i: u32 = if p_mode == 2 { 2 } else { 4 };
    let h_lanes: u32 = if h_wide { 32 } else { 16 };
    let n_sub: u32 = wg / h_lanes;
    let per_sub: u32 = wg / n_sub;

    let io = weight_io(spec, true);
    let binds = emit_binds(
        &[("BOXES", "vec4<f32>"), ("W1", "W1E"), ("B1", "B1E"), ("W2", "W2E"), ("GRAD_OUT", "GE")],
        &[("PART", "f32")],
    );

    let sh_r_len = wg * 5;
    let sh_g_len = wg * n_quads;

    // Weight loads for this thread's assigned `lh` (held in registers for the entire split-K loop).
    let mut w2_reg_decls = String::new();
    let mut w2_reg_loads = String::new();
    let mut dw2_decls = String::new();
    for q in 0..n_quads {
        let p0 = q * 4;
        let _ = writeln!(w2_reg_decls, "  var w2h_{q} = vec4<f32>(0.0);");
        let _ = writeln!(dw2_decls, "  var dw2_{q} = vec4<f32>(0.0);");
        if q == 0 {
            let _ = writeln!(
                w2_reg_loads,
                "    w2h_0.x = ld_w2(W2[lh]);\n\
                 \x20   if (1u < p_dim) {{ w2h_0.y = ld_w2(W2[h_dim + lh]); }}\n\
                 \x20   if (2u < p_dim) {{ w2h_0.z = ld_w2(W2[2u * h_dim + lh]); }}\n\
                 \x20   if (3u < p_dim) {{ w2h_0.w = ld_w2(W2[3u * h_dim + lh]); }}"
            );
        } else {
            let _ = writeln!(
                w2_reg_loads,
                "    if (p_dim > {p0}u) {{\n\
                 \x20     w2h_{q}.x = ld_w2(W2[{p0}u * h_dim + lh]);\n\
                 \x20     if ({}u < p_dim) {{ w2h_{q}.y = ld_w2(W2[{}u * h_dim + lh]); }}\n\
                 \x20     if ({}u < p_dim) {{ w2h_{q}.z = ld_w2(W2[{}u * h_dim + lh]); }}\n\
                 \x20     if ({}u < p_dim) {{ w2h_{q}.w = ld_w2(W2[{}u * h_dim + lh]); }}\n\
                 \x20   }}",
                p0 + 1,
                p0 + 1,
                p0 + 2,
                p0 + 2,
                p0 + 3,
                p0 + 3,
            );
        }
    }

    // Phase 1: store g quads into sh_g[lid * n_quads + q].
    let mut g_phase1 = emit_load_grad_quads(n_quads, "g_base", "      ");
    for q in 0..n_quads {
        if n_quads == 1 {
            let _ = writeln!(g_phase1, "      sh_g[lid] = g0;");
        } else {
            let _ = writeln!(g_phase1, "      sh_g[lid * {n_quads}u + {q}u] = g{q};");
        }
    }

    // Phase 2: read g quads from sh_g[m * n_quads + q], compute da and accumulate dw2_q.
    let mut p2_g_and_da = String::new();
    let mut p2_dw2 = String::new();
    for q in 0..n_quads {
        let p0 = q * 4;
        let idx = if n_quads == 1 { "m".to_string() } else { format!("m * {n_quads}u + {q}u") };
        if q == 0 {
            let _ = writeln!(p2_g_and_da, "        let g0 = sh_g[{idx}];");
            let _ = writeln!(p2_g_and_da, "        var da = dot(g0, w2h_0);");
            let _ = writeln!(p2_dw2, "        dw2_0 = fma(g0, a4, dw2_0);");
        } else if q < 2 {
            let _ = writeln!(p2_g_and_da, "        let g{q} = sh_g[{idx}];");
            let _ = writeln!(p2_g_and_da, "        da += dot(g{q}, w2h_{q});");
            let _ = writeln!(p2_dw2, "        dw2_{q} = fma(g{q}, a4, dw2_{q});");
        } else {
            let _ = writeln!(p2_g_and_da, "        var g{q} = vec4<f32>(0.0);");
            let _ = writeln!(
                p2_g_and_da,
                "        if (p_dim > {p0}u) {{ g{q} = sh_g[{idx}]; da += dot(g{q}, w2h_{q}); }}"
            );
            let _ = writeln!(p2_dw2, "        if (p_dim > {p0}u) {{ dw2_{q} = fma(g{q}, a4, dw2_{q}); }}");
        }
    }

    // Final deterministic reduction across N_SUB threads per lh, reusing sh_g[0..wg].
    let mut final_dw2_reduce = String::new();
    for q in 0..n_quads {
        let p0 = q * 4;
        let guard_open = if q == 0 { String::new() } else { format!("  if (p_dim > {p0}u) {{\n") };
        let guard_close = if q == 0 { String::new() } else { "  }\n".to_string() };
        let ind = if q == 0 { "  " } else { "    " };
        let _ = write!(
            final_dw2_reduce,
            "{guard_open}\
             {ind}sh_g[lid] = dw2_{q};\n\
             {ind}workgroupBarrier();\n\
             {ind}if (sub == 0u && lh < h_dim) {{\n\
             {ind}  var s = vec4<f32>(0.0);\n\
             {ind}  for (var k = 0u; k < {n_sub}u; k++) {{ s += sh_g[k * {h_lanes}u + lh]; }}\n\
             {ind}  let w2_base = h_dim * 6u;\n\
             {ind}  PART[(w2_base + {p0}u * h_dim + lh) * splits + wg_id] = s.x;\n\
             {ind}  if ({}u < p_dim) {{ PART[(w2_base + {}u * h_dim + lh) * splits + wg_id] = s.y; }}\n\
             {ind}  if ({}u < p_dim) {{ PART[(w2_base + {}u * h_dim + lh) * splits + wg_id] = s.z; }}\n\
             {ind}  if ({}u < p_dim) {{ PART[(w2_base + {}u * h_dim + lh) * splits + wg_id] = s.w; }}\n\
             {ind}}}\n\
             {ind}workgroupBarrier();\n\
             {guard_close}",
            p0 + 1,
            p0 + 1,
            p0 + 2,
            p0 + 2,
            p0 + 3,
            p0 + 3,
        );
    }

    format!(
        "{io}{COMMON_MATH}{SILU_AND_DSILU}{binds}\
         var<workgroup> sh_r: array<f32, {sh_r_len}>;\n\
         var<workgroup> sh_g: array<vec4<f32>, {sh_g_len}>;\n\
         @compute @workgroup_size({wg})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let wg_id = wid.y * nwg.x + wid.x;\n\
         \x20 let splits = pu(0u);\n\
         \x20 if (wg_id >= splits) {{ return; }}\n\
         \x20 let total_tiles = pu(1u); let tiles_per_split = pu(2u);\n\
         \x20 let n = pu(3u); let h_dim = pu(4u); let p_dim = pu(5u);\n\
         \x20 let tiles_i = pu(6u); let tiles_j = pu(7u);\n\
         \x20 let nn = n * n;\n\
         \x20 let lh = lid & {}u; let sub = lid / {h_lanes}u;\n\
         \x20 var w1h_0 = 0.0; var w1h_1 = 0.0; var w1h_2 = 0.0; var w1h_3 = 0.0; var w1h_4 = 0.0;\n\
         \x20 var b1h = 0.0;\n\
         {w2_reg_decls}\
         \x20 if (lh < h_dim) {{\n\
         \x20   let wb = lh * 5u;\n\
         \x20   w1h_0 = ld_w1(W1[wb]); w1h_1 = ld_w1(W1[wb + 1u]); w1h_2 = ld_w1(W1[wb + 2u]);\n\
         \x20   w1h_3 = ld_w1(W1[wb + 3u]); w1h_4 = ld_w1(W1[wb + 4u]);\n\
         \x20   b1h = ld_b1(B1[lh]);\n\
         {w2_reg_loads}\
         \x20 }}\n\
         \x20 var dw1_0 = 0.0; var dw1_1 = 0.0; var dw1_2 = 0.0; var dw1_3 = 0.0; var dw1_4 = 0.0;\n\
         \x20 var db1 = 0.0;\n\
         {dw2_decls}\
         \x20 let li = lid >> 5u; let lj = lid & 31u;\n\
         \x20 let m0 = sub * {per_sub}u; let m1 = m0 + {per_sub}u;\n\
         \x20 let t_start = wg_id * tiles_per_split;\n\
         \x20 let t_end = min(t_start + tiles_per_split, total_tiles);\n\
         \x20 for (var t = t_start; t < t_end; t++) {{\n\
         \x20   let tj = t % tiles_j; let rem = t / tiles_j;\n\
         \x20   let ti = rem % tiles_i; let bi = rem / tiles_i;\n\
         \x20   let i0 = ti * {tile_i}u; let j0 = tj * 32u;\n\
         \x20   let i = i0 + li; let j = j0 + lj;\n\
         \x20   if (i < n && j < n) {{\n\
         \x20     let b_off = bi * n;\n\
         \x20     let rel = compute_rel5(BOXES[b_off + i], BOXES[b_off + j]);\n\
         \x20     let rb = lid * 5u;\n\
         \x20     sh_r[rb] = rel.r0; sh_r[rb + 1u] = rel.r1; sh_r[rb + 2u] = rel.r2;\n\
         \x20     sh_r[rb + 3u] = rel.r3; sh_r[rb + 4u] = rel.r4;\n\
         \x20     let g_base = (bi * p_dim * n + i) * n + j;\n\
         {g_phase1}\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (lh < h_dim) {{\n\
         \x20     for (var m = m0; m < m1; m++) {{\n\
         \x20       if (i0 + (m >> 5u) >= n || j0 + (m & 31u) >= n) {{ continue; }}\n\
         \x20       let rb = m * 5u;\n\
         \x20       let r0 = sh_r[rb]; let r1 = sh_r[rb + 1u]; let r2 = sh_r[rb + 2u];\n\
         \x20       let r3 = sh_r[rb + 3u]; let r4 = sh_r[rb + 4u];\n\
         {p2_g_and_da}\
         \x20       let u = fma(w1h_4, r4, fma(w1h_3, r3, fma(w1h_2, r2, fma(w1h_1, r1, fma(w1h_0, r0, b1h)))));\n\
         \x20       let ads = silu_and_dsilu(u);\n\
         \x20       let a4 = vec4<f32>(ads.x);\n\
         \x20       let du = da * ads.y;\n\
         {p2_dw2}\
         \x20       db1 += du;\n\
         \x20       dw1_0 = fma(du, r0, dw1_0);\n\
         \x20       dw1_1 = fma(du, r1, dw1_1);\n\
         \x20       dw1_2 = fma(du, r2, dw1_2);\n\
         \x20       dw1_3 = fma(du, r3, dw1_3);\n\
         \x20       dw1_4 = fma(du, r4, dw1_4);\n\
         \x20     }}\n\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20 }}\n\
         \x20 sh_g[lid] = vec4<f32>(dw1_0, dw1_1, dw1_2, dw1_3);\n\
         \x20 workgroupBarrier();\n\
         \x20 if (sub == 0u && lh < h_dim) {{\n\
         \x20   var s = vec4<f32>(0.0);\n\
         \x20   for (var k = 0u; k < {n_sub}u; k++) {{ s += sh_g[k * {h_lanes}u + lh]; }}\n\
         \x20   let wb = lh * 5u;\n\
         \x20   PART[(wb + 0u) * splits + wg_id] = s.x;\n\
         \x20   PART[(wb + 1u) * splits + wg_id] = s.y;\n\
         \x20   PART[(wb + 2u) * splits + wg_id] = s.z;\n\
         \x20   PART[(wb + 3u) * splits + wg_id] = s.w;\n\
         \x20 }}\n\
         \x20 workgroupBarrier();\n\
         \x20 sh_g[lid] = vec4<f32>(dw1_4, db1, 0.0, 0.0);\n\
         \x20 workgroupBarrier();\n\
         \x20 if (sub == 0u && lh < h_dim) {{\n\
         \x20   var s = vec4<f32>(0.0);\n\
         \x20   for (var k = 0u; k < {n_sub}u; k++) {{ s += sh_g[k * {h_lanes}u + lh]; }}\n\
         \x20   PART[(lh * 5u + 4u) * splits + wg_id] = s.x;\n\
         \x20   PART[(h_dim * 5u + lh) * splits + wg_id] = s.y;\n\
         \x20 }}\n\
         \x20 workgroupBarrier();\n\
         {final_dw2_reduce}\
         }}\n",
        h_lanes - 1
    )
}

/// Deterministic split-K pass 2 for `(d_w1, d_b1, d_w2)`:
/// reduces `PART [H*(6+P), S]` along `S` in a portable 64-thread tree and stores requested grads
/// in their native `F32` / `F16` dtypes with IEEE-754 RNE saturation/Inf/NaN preservation.
pub(super) fn gen_sparse_geo_bias_bwd_params_reduce(spec: &Spec) -> String {
    let f16 = spec.is_f16();
    let need_w1 = spec.get_bool("NEED_W1");
    let need_b1 = spec.get_bool("NEED_B1");
    let need_w2 = spec.get_bool("NEED_W2");
    let w1_f16 = f16 && spec.get_bool("W1_F16");
    let b1_f16 = f16 && spec.get_bool("B1_F16");
    let w2_f16 = f16 && spec.get_bool("W2_F16");

    let io = format!(
        "{}{}{}",
        scalar_io("W1E", "ld_w1", need_w1.then_some("st_w1"), w1_f16),
        scalar_io("B1E", "ld_b1", need_b1.then_some("st_b1"), b1_f16),
        scalar_io("W2E", "ld_w2", need_w2.then_some("st_w2"), w2_f16),
    );
    let binds = emit_binds(&[("PART", "f32")], &[("D_W1", "W1E"), ("D_B1", "B1E"), ("D_W2", "W2E")]);

    let w1_store = if need_w1 { "D_W1[param_idx] = st_w1(val);" } else { "" };
    let b1_store = if need_b1 { "D_B1[param_idx - w1_end] = st_b1(val);" } else { "" };
    let w2_store = if need_w2 { "D_W2[param_idx - b1_end] = st_w2(val);" } else { "" };

    format!(
        "{io}{binds}\
         var<workgroup> sh: array<f32, 64>;\n\
         @compute @workgroup_size(64)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let param_idx = wid.y * nwg.x + wid.x;\n\
         \x20 let total_params = pu(0u);\n\
         \x20 if (param_idx >= total_params) {{ return; }}\n\
         \x20 let splits = pu(1u); let h_dim = pu(2u);\n\
         \x20 let base = param_idx * splits;\n\
         \x20 var acc = 0.0;\n\
         \x20 for (var s = lid; s < splits; s += 64u) {{ acc += PART[base + s]; }}\n\
         \x20 sh[lid] = acc;\n\
         \x20 workgroupBarrier();\n\
         \x20 for (var step = 32u; step > 0u; step >>= 1u) {{\n\
         \x20   if (lid < step) {{ sh[lid] += sh[lid + step]; }}\n\
         \x20   workgroupBarrier();\n\
         \x20 }}\n\
         \x20 if (lid == 0u) {{\n\
         \x20   let val = sh[0];\n\
         \x20   let w1_end = h_dim * 5u;\n\
         \x20   let b1_end = h_dim * 6u;\n\
         \x20   if (param_idx < w1_end) {{ {w1_store} }}\n\
         \x20   else if (param_idx < b1_end) {{ {b1_store} }}\n\
         \x20   else {{ {w2_store} }}\n\
         \x20 }}\n\
         }}\n"
    )
}
