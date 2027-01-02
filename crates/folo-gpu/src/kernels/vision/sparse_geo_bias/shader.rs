//! WGSL shader generators for the fused differentiable pairwise geometric relation bias kernels
//! (`sparse_geo_bias_fwd`, `sparse_geo_bias_bwd_boxes`, `sparse_geo_bias_bwd_params_part`,
//! `sparse_geo_bias_bwd_params_reduce`).

use std::fmt::Write as _;

use crate::kernels::{WGSL_MAIN_1D, WGSL_MAIN_64, emit_binds, scalar_io};
use crate::pipeline::Spec;

const COMMON_MATH: &str = "\
fn is_nan_f(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }\n\
fn maxn(a: f32, b: f32) -> f32 { return select(select(max(a, b), a, is_nan_f(b)), b, is_nan_f(a)); }\n\
fn minn(a: f32, b: f32) -> f32 { return select(select(min(a, b), a, is_nan_f(b)), b, is_nan_f(a)); }\n\
fn silu_f(x: f32) -> f32 { let e = exp(-abs(x)); return select(x * e, x, x >= 0.0) / (1.0 + e); }\n\
struct Rel5 { r0: f32, r1: f32, r2: f32, r3: f32, r4: f32 }\n\
fn compute_rel5(bi: vec4<f32>, bj: vec4<f32>) -> Rel5 {\n\
  let cx_i = (bi.x + bi.z) * 0.5; let cy_i = (bi.y + bi.w) * 0.5; let bw_i = maxn(bi.z - bi.x, 1e-3); let bh_i = maxn(bi.w - bi.y, 1e-3);\n\
  let cx_j = (bj.x + bj.z) * 0.5; let cy_j = (bj.y + bj.w) * 0.5; let bw_j = maxn(bj.z - bj.x, 1e-3); let bh_j = maxn(bj.w - bj.y, 1e-3);\n\
  let dcx = cx_i - cx_j; let dcy = cy_i - cy_j;\n\
  let r0 = log(sqrt(fma(dcx, dcx, 1e-6)) / bw_i + 1e-3); let r1 = log(sqrt(fma(dcy, dcy, 1e-6)) / bh_i + 1e-3);\n\
  let r2 = log(minn(maxn(bw_j / bw_i, 1e-4), 1e4)); let r3 = log(minn(maxn(bh_j / bh_i, 1e-4), 1e4));\n\
  let iw = maxn(minn(bi.z, bj.z) - maxn(bi.x, bj.x), 0.0); let ih = maxn(minn(bi.w, bj.w) - maxn(bi.y, bj.y), 0.0);\n\
  let inter = iw * ih; let union_v = maxn(bw_i * bh_i + bw_j * bh_j - inter, 1e-6);\n\
  return Rel5(r0, r1, r2, r3, inter / union_v);\n\
}\n";

const BWD_BOX_HELPERS: &str = "\
fn max_wa(a: f32, b: f32) -> f32 { return select(select(0.0, 0.5, a == b), 1.0, a > b); }\n\
fn min_wa(a: f32, b: f32) -> f32 { return select(select(0.0, 0.5, a == b), 1.0, a < b); }\n\
fn dsilu_f(u: f32) -> f32 { let e = exp(-abs(u)); let inv = 1.0 / (1.0 + e); return select(e * inv, inv, u >= 0.0) + u * (e * inv * inv); }\n";

const SILU_AND_DSILU: &str = "\
fn silu_and_dsilu(u: f32) -> vec2<f32> {\n\
  let e = exp(-abs(u)); let inv = 1.0 / (1.0 + e); let s = select(e * inv, inv, u >= 0.0);\n\
  return vec2<f32>(select(u * e, u, u >= 0.0) * inv, s + u * (e * inv * inv));\n\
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
    let mut s = format!(
        "{}{}{}",
        scalar_io("W1E", "ld_w1", None, f16 && spec.get_bool("W1_F16")),
        scalar_io("B1E", "ld_b1", None, f16 && spec.get_bool("B1_F16")),
        scalar_io("W2E", "ld_w2", None, f16 && spec.get_bool("W2_F16")),
    );
    if with_grad {
        s.push_str(&scalar_io("GE", "ld_grad", None, f16 && spec.get_bool("GRAD_F16")));
    }
    s
}

/// Emit 4-lane guarded quad statements (`lane 0` always live inside `p_dim > q*4`, lanes `1..4` guarded by `p_dim`).
fn emit_quad_lanes(out: &mut String, q: u32, ind: &str, lane: impl Fn(u32, &str) -> String) {
    let p0 = q * 4;
    let inner = if q == 0 { ind.to_string() } else { format!("{ind}  ") };
    if q > 0 {
        let _ = writeln!(out, "{ind}if (p_dim > {p0}u) {{");
    }
    let _ = writeln!(out, "{inner}{}", lane(p0, "x"));
    for (k, c) in [(1u32, "y"), (2, "z"), (3, "w")] {
        let _ = writeln!(out, "{inner}if ({}u < p_dim) {{ {} }}", p0 + k, lane(p0 + k, c));
    }
    if q > 0 {
        let _ = writeln!(out, "{ind}}}");
    }
}

/// Emit cooperative workgroup load of `sh_w2[q * 32u + h]` (packing 4 heads per `vec4<f32>`).
fn emit_load_sh_w2(wg: u32, n_quads: u32) -> String {
    let limit = match n_quads {
        1 => "h_dim",
        2 => "2u * h_dim",
        _ => "((p_dim + 3u) >> 2u) * h_dim",
    };
    let mut s = if n_quads * 32 <= wg {
        format!("  if (lid < {limit}) {{ let idx = lid;\n")
    } else {
        format!("  for (var idx = lid; idx < {limit}; idx += {wg}u) {{\n")
    };
    s.push_str(if n_quads == 1 {
        "    let h = idx;\n"
    } else {
        "    let q = idx / h_dim; let h = idx - q * h_dim; let p0 = q * 4u;\n"
    });
    for k in 0..4u32 {
        let pe = match (n_quads, k) {
            (1, _) => format!("{k}u"),
            (_, 0) => "p0".into(),
            _ => format!("(p0 + {k}u)"),
        };
        let idx = if n_quads == 1 && k == 0 { "h".into() } else { format!("{pe} * h_dim + h") };
        if n_quads == 1 && k == 0 {
            let _ = writeln!(s, "    let v0 = ld_w2(W2[{idx}]);");
        } else {
            let _ = writeln!(s, "    var v{k} = 0.0; if ({pe} < p_dim) {{ v{k} = ld_w2(W2[{idx}]); }}");
        }
    }
    let dst = if n_quads == 1 { "sh_w2[h]" } else { "sh_w2[q * 32u + h]" };
    let _ = writeln!(s, "    {dst} = vec4<f32>(v0, v1, v2, v3);\n  }}");
    s
}

/// Emit `GRAD_OUT` quad loads `g0 .. g{n_quads-1}` for a single `(b, i, j)` pair at `base_expr` with stride `nn`.
fn emit_load_grad_quads(n_quads: u32, base_expr: &str, indent: &str) -> String {
    let mut s = String::new();
    for q in 0..n_quads {
        let _ = writeln!(s, "{indent}var g{q} = vec4<f32>(0.0);");
        emit_quad_lanes(&mut s, q, indent, |p, c| {
            let off = if p == 0 { base_expr.to_string() } else { format!("{base_expr} + {p}u * nn") };
            format!("g{q}.{c} = ld_grad(GRAD_OUT[{off}]);")
        });
    }
    s
}

fn emit_sh_g_reduce(n_sub: u32, h_lanes: u32, ind: &str, val: &str, store: &str) -> String {
    format!(
        "{ind}sh_g[lid] = {val}; workgroupBarrier();\n\
         {ind}if (sub == 0u && lh < h_dim) {{\n\
         {ind}  var s = vec4<f32>(0.0); for (var k = 0u; k < {n_sub}u; k++) {{ s += sh_g[k * {h_lanes}u + lh]; }}\n\
         {store}{ind}}}\n{ind}workgroupBarrier();\n"
    )
}

fn emit_tree64_reduce(sh: &str) -> String {
    format!(
        "  workgroupBarrier(); for (var step = 32u; step > 0u; step >>= 1u) {{ if (lid < step) {{ {sh}[lid] += {sh}[lid + step]; }} workgroupBarrier(); }}\n"
    )
}

/// Forward kernel: `boxes [B, N, 4]` + `(w1, b1, w2)` -> `out [B, heads, N, N]` (`F32`) in 1 dispatch.
pub(super) fn gen_sparse_geo_bias_fwd(spec: &Spec) -> String {
    let n_quads = p_mode_quads(spec.get_u32("P_MODE", 0));
    let (mut acc_decl, mut acc_fma, mut out_store) = (String::new(), String::new(), String::new());
    for q in 0..n_quads {
        let _ = writeln!(acc_decl, "  var y{q} = vec4<f32>(0.0);");
        let sh_idx = if q == 0 { "h".into() } else { format!("{}u + h", q * 32) };
        let fma = format!("y{q} = fma(sh_w2[{sh_idx}], ah4, y{q});");
        let _ = if q < 2 {
            writeln!(acc_fma, "    {fma}")
        } else {
            writeln!(acc_fma, "    if (p_dim > {}u) {{ {fma} }}", q * 4)
        };
        emit_quad_lanes(&mut out_store, q, "  ", |p, c| {
            let off = if p == 0 { "out_base".into() } else { format!("out_base + {p}u * nn") };
            format!("OUT[{off}] = y{q}.{c};")
        });
    }
    format!(
        "{}{COMMON_MATH}{}\
         var<workgroup> sh_w1: array<f32, 160>; var<workgroup> sh_b1: array<f32, 32>;\n\
         var<workgroup> sh_w2: array<vec4<f32>, {}>; var<workgroup> sh_bi: array<vec4<f32>, 8>; var<workgroup> sh_bj: array<vec4<f32>, 32>;\n\
         {WGSL_MAIN_1D}\
         \x20 let wg_id = wid.y * nwg.x + wid.x; if (wg_id >= pu(0u)) {{ return; }}\n\
         \x20 let n = pu(1u); let h_dim = pu(2u); let p_dim = pu(3u); let tiles_i = pu(4u); let tiles_j = pu(5u);\n\
         \x20 let tj = wg_id % tiles_j; let rem = wg_id / tiles_j; let ti = rem % tiles_i; let bi = rem / tiles_i;\n\
         \x20 let i0 = ti * 8u; let j0 = tj * 32u; let b_off = bi * n;\n\
         \x20 if (lid < h_dim * 5u) {{ sh_w1[lid] = ld_w1(W1[lid]); }}\n\
         \x20 if (lid < h_dim) {{ sh_b1[lid] = ld_b1(B1[lid]); }}\n{}\
         \x20 if (lid < 8u && i0 + lid < n) {{ sh_bi[lid] = BOXES[b_off + i0 + lid]; }}\n\
         \x20 if (lid < 32u && j0 + lid < n) {{ sh_bj[lid] = BOXES[b_off + j0 + lid]; }}\n\
         \x20 workgroupBarrier();\n\
         \x20 let li = lid >> 5u; let lj = lid & 31u; let i = i0 + li; let j = j0 + lj; if (i >= n || j >= n) {{ return; }}\n\
         \x20 let rel = compute_rel5(sh_bi[li], sh_bj[lj]);\n{acc_decl}\
         \x20 for (var h = 0u; h < h_dim; h++) {{\n\
         \x20   let wb = h * 5u;\n\
         \x20   let u = fma(sh_w1[wb + 4u], rel.r4, fma(sh_w1[wb + 3u], rel.r3, fma(sh_w1[wb + 2u], rel.r2, fma(sh_w1[wb + 1u], rel.r1, fma(sh_w1[wb], rel.r0, sh_b1[h])))));\n\
         \x20   let ah4 = vec4<f32>(silu_f(u));\n{acc_fma}\x20 }}\n\
         \x20 let nn = n * n; let out_base = (bi * p_dim * n + i) * n + j;\n{out_store}}}\n",
        weight_io(spec, false),
        emit_binds(&[("BOXES", "vec4<f32>"), ("W1", "W1E"), ("B1", "B1E"), ("W2", "W2E")], &[("OUT", "f32")]),
        n_quads * 32,
        emit_load_sh_w2(256, n_quads),
    )
}

/// Atomic-free bitwise-deterministic `d_boxes [B, N, 4]` backward kernel:
/// one 64-thread workgroup per `(b, k)` accumulates query-side `(k, o)` and key-side `(o, k)`
/// gradients over `o = 0..N` sharing box/IoU geometry, then reduces in shared memory.
pub(super) fn gen_sparse_geo_bias_bwd_boxes(spec: &Spec) -> String {
    let n_quads = p_mode_quads(spec.get_u32("P_MODE", 0));
    let mut da_expr = String::from("    var da = dot(g0, sh_w2[h]);\n");
    for q in 1..n_quads {
        let dot = format!("da += dot(g{q}, sh_w2[{}u + h]);", q * 32);
        let _ = if q < 2 {
            writeln!(da_expr, "    {dot}")
        } else {
            writeln!(da_expr, "    if (p_dim > {}u) {{ {dot} }}", q * 4)
        };
    }
    let pair_side = |is_query: bool| {
        let (bwd_w, bwd_h, num_w, num_h, g_off, ratio_sign, extra_center, wx1, wy1, wx2, wy2) = if is_query {
            (
                "bw_k",
                "bh_k",
                "bw_o",
                "bh_o",
                "g_batch + k * n + o",
                "-",
                "      acc_bw -= dt0 * abs_dx / (bw_k * bw_k); acc_bh -= dt1 * abs_dy / (bh_k * bh_k);\n",
                "max_wa(bk.x, bo.x)",
                "max_wa(bk.y, bo.y)",
                "min_wa(bk.z, bo.z)",
                "min_wa(bk.w, bo.w)",
            )
        } else {
            (
                "bw_o",
                "bh_o",
                "bw_k",
                "bh_k",
                "g_batch + o * n + k",
                "+",
                "",
                "(1.0 - max_wa(bo.x, bk.x))",
                "(1.0 - max_wa(bo.y, bk.y))",
                "(1.0 - min_wa(bo.z, bk.z))",
                "(1.0 - min_wa(bo.w, bk.w))",
            )
        };
        format!(
            "    {{\n\
             \x20     let t0 = abs_dx / {bwd_w} + 1e-3; let t1 = abs_dy / {bwd_h} + 1e-3; let rw_raw = {num_w} / {bwd_w}; let rh_raw = {num_h} / {bwd_h};\n\
             \x20     let dr = mlp_bwd_r(log(t0), log(t1), log(minn(maxn(rw_raw, 1e-4), 1e4)), log(minn(maxn(rh_raw, 1e-4), 1e4)), iou, h_dim, p_dim, {g_off}, nn);\n\
             \x20     let dt0 = dr.r0 / t0; let dt1 = dr.r1 / t1;\n\
             \x20     acc_cx += dt0 * dcx / ({bwd_w} * abs_dx); acc_cy += dt1 * dcy / ({bwd_h} * abs_dy);\n\
             {extra_center}\
             \x20     if (rw_raw >= 1e-4 && rw_raw <= 1e4) {{ acc_bw {ratio_sign}= dr.r2 / bw_k; }}\n\
             \x20     if (rh_raw >= 1e-4 && rh_raw <= 1e4) {{ acc_bh {ratio_sign}= dr.r3 / bh_k; }}\n\
             \x20     let d_union_raw = select(0.0, -dr.r4 * iou / union_v, union_raw >= 1e-6); acc_area += d_union_raw;\n\
             \x20     let d_inter = dr.r4 / union_v - d_union_raw;\n\
             \x20     let d_iw_raw = select(0.0, d_inter * ih, iw_raw > 0.0); let d_ih_raw = select(0.0, d_inter * iw, ih_raw > 0.0);\n\
             \x20     acc_x1 -= d_iw_raw * {wx1}; acc_y1 -= d_ih_raw * {wy1}; acc_x2 += d_iw_raw * {wx2}; acc_y2 += d_ih_raw * {wy2};\n\
             \x20   }}\n"
        )
    };
    format!(
        "{}{COMMON_MATH}{BWD_BOX_HELPERS}{}\
         var<workgroup> sh_w1: array<f32, 160>; var<workgroup> sh_b1: array<f32, 32>;\n\
         var<workgroup> sh_w2: array<vec4<f32>, {}>; var<workgroup> sh_red: array<vec4<f32>, 64>;\n\
         fn mlp_bwd_r(r0: f32, r1: f32, r2: f32, r3: f32, r4: f32, h_dim: u32, p_dim: u32, g_base: u32, nn: u32) -> Rel5 {{\n{}\
         \x20 var dr0 = 0.0; var dr1 = 0.0; var dr2 = 0.0; var dr3 = 0.0; var dr4 = 0.0;\n\
         \x20 for (var h = 0u; h < h_dim; h++) {{\n\
         \x20   let wb = h * 5u; let w0 = sh_w1[wb]; let w1 = sh_w1[wb + 1u]; let w2 = sh_w1[wb + 2u]; let w3 = sh_w1[wb + 3u]; let w4 = sh_w1[wb + 4u];\n\
         \x20   let u = fma(w4, r4, fma(w3, r3, fma(w2, r2, fma(w1, r1, fma(w0, r0, sh_b1[h])))));\n{da_expr}\
         \x20   let du = da * dsilu_f(u); dr0 = fma(du, w0, dr0); dr1 = fma(du, w1, dr1); dr2 = fma(du, w2, dr2); dr3 = fma(du, w3, dr3); dr4 = fma(du, w4, dr4);\n\
         \x20 }}\n\x20 return Rel5(dr0, dr1, dr2, dr3, dr4);\n}}\n\
         {WGSL_MAIN_64}\
         \x20 let wg_id = wid.y * nwg.x + wid.x; if (wg_id >= pu(0u)) {{ return; }}\n\
         \x20 let n = pu(1u); let h_dim = pu(2u); let p_dim = pu(3u);\n\
         \x20 for (var idx = lid; idx < h_dim * 5u; idx += 64u) {{ sh_w1[idx] = ld_w1(W1[idx]); }}\n\
         \x20 if (lid < h_dim) {{ sh_b1[lid] = ld_b1(B1[lid]); }}\n{}\x20 workgroupBarrier();\n\
         \x20 let bi = wg_id / n; let k = wg_id - bi * n; let b_off = bi * n; let nn = n * n; let g_batch = bi * p_dim * nn;\n\
         \x20 let bk = BOXES[b_off + k]; let cx_k = (bk.x + bk.z) * 0.5; let cy_k = (bk.y + bk.w) * 0.5;\n\
         \x20 let dx_box_k = bk.z - bk.x; let dy_box_k = bk.w - bk.y; let bw_k = maxn(dx_box_k, 1e-3); let bh_k = maxn(dy_box_k, 1e-3); let area_k = bw_k * bh_k;\n\
         \x20 var acc_x1 = 0.0; var acc_y1 = 0.0; var acc_x2 = 0.0; var acc_y2 = 0.0;\n\
         \x20 var acc_cx = 0.0; var acc_cy = 0.0; var acc_bw = 0.0; var acc_bh = 0.0; var acc_area = 0.0;\n\
         \x20 for (var o = lid; o < n; o += 64u) {{\n\
         \x20   let bo = BOXES[b_off + o]; let cx_o = (bo.x + bo.z) * 0.5; let cy_o = (bo.y + bo.w) * 0.5;\n\
         \x20   let bw_o = maxn(bo.z - bo.x, 1e-3); let bh_o = maxn(bo.w - bo.y, 1e-3); let area_o = bw_o * bh_o;\n\
         \x20   let dcx = cx_k - cx_o; let dcy = cy_k - cy_o; let abs_dx = sqrt(fma(dcx, dcx, 1e-6)); let abs_dy = sqrt(fma(dcy, dcy, 1e-6));\n\
         \x20   let iw_raw = minn(bk.z, bo.z) - maxn(bk.x, bo.x); let ih_raw = minn(bk.w, bo.w) - maxn(bk.y, bo.y);\n\
         \x20   let iw = maxn(iw_raw, 0.0); let ih = maxn(ih_raw, 0.0); let inter = iw * ih;\n\
         \x20   let union_raw = area_k + area_o - inter; let union_v = maxn(union_raw, 1e-6); let iou = inter / union_v;\n{}{}\x20 }}\n\
         \x20 let d_dx_box = select(0.0, fma(acc_area, bh_k, acc_bw), dx_box_k >= 1e-3);\n\
         \x20 let d_dy_box = select(0.0, fma(acc_area, bw_k, acc_bh), dy_box_k >= 1e-3);\n\
         \x20 sh_red[lid] = vec4<f32>(fma(0.5, acc_cx, acc_x1) - d_dx_box, fma(0.5, acc_cy, acc_y1) - d_dy_box, fma(0.5, acc_cx, acc_x2) + d_dx_box, fma(0.5, acc_cy, acc_y2) + d_dy_box);\n\
         {}\x20 if (lid == 0u) {{ D_BOXES[b_off + k] = sh_red[0]; }}\n}}\n",
        weight_io(spec, true),
        emit_binds(
            &[("BOXES", "vec4<f32>"), ("W1", "W1E"), ("B1", "B1E"), ("W2", "W2E"), ("GRAD_OUT", "GE")],
            &[("D_BOXES", "vec4<f32>")]
        ),
        n_quads * 32,
        emit_load_grad_quads(n_quads, "g_base", "  "),
        emit_load_sh_w2(64, n_quads),
        pair_side(true),
        pair_side(false),
        emit_tree64_reduce("sh_red"),
    )
}

/// Deterministic split-K pass 1 for `(d_w1, d_b1, d_w2)`:
/// computes `r` once per pair in `TILE_I x 32` cooperative tiles, then accumulates per-`h` parameter
/// gradients in registers and reduces across `N_SUB` threads into `PART [H*(6+P), S]`.
pub(super) fn gen_sparse_geo_bias_bwd_params_part(spec: &Spec) -> String {
    let p_mode = spec.get_u32("P_MODE", 0);
    let (n_quads, wg, tile_i): (u32, u32, u32) =
        (p_mode_quads(p_mode), if p_mode == 2 { 64 } else { 128 }, if p_mode == 2 { 2 } else { 4 });
    let h_lanes: u32 = if spec.get_bool("H_WIDE") { 32 } else { 16 };
    let (n_sub, per_sub) = (wg / h_lanes, h_lanes);

    let (mut w2_decls, mut w2_loads, mut dw2_decls, mut p2_da, mut p2_dw2) =
        (String::new(), String::new(), String::new(), String::new(), String::new());
    let mut g_phase1 = emit_load_grad_quads(n_quads, "g_base", "      ");
    for q in 0..n_quads {
        let p0 = q * 4;
        let _ = writeln!(w2_decls, "  var w2h_{q} = vec4<f32>(0.0);");
        let _ = writeln!(dw2_decls, "  var dw2_{q} = vec4<f32>(0.0);");
        emit_quad_lanes(&mut w2_loads, q, "    ", |p, c| {
            let idx = if p == 0 { "lh".into() } else { format!("{p}u * h_dim + lh") };
            format!("w2h_{q}.{c} = ld_w2(W2[{idx}]);")
        });
        let sh_st = if n_quads == 1 { "lid".into() } else { format!("lid * {n_quads}u + {q}u") };
        let _ = writeln!(g_phase1, "      sh_g[{sh_st}] = g{q};");
        let idx = if n_quads == 1 { "m".into() } else { format!("m * {n_quads}u + {q}u") };
        if q == 0 {
            let _ = writeln!(p2_da, "        let g0 = sh_g[{idx}]; var da = dot(g0, w2h_0);");
            let _ = writeln!(p2_dw2, "        dw2_0 = fma(g0, a4, dw2_0);");
        } else if q < 2 {
            let _ = writeln!(p2_da, "        let g{q} = sh_g[{idx}]; da += dot(g{q}, w2h_{q});");
            let _ = writeln!(p2_dw2, "        dw2_{q} = fma(g{q}, a4, dw2_{q});");
        } else {
            let _ = writeln!(
                p2_da,
                "        var g{q} = vec4<f32>(0.0); if (p_dim > {p0}u) {{ g{q} = sh_g[{idx}]; da += dot(g{q}, w2h_{q}); }}"
            );
            let _ = writeln!(p2_dw2, "        if (p_dim > {p0}u) {{ dw2_{q} = fma(g{q}, a4, dw2_{q}); }}");
        }
    }

    let mut final_reduce = emit_sh_g_reduce(
        n_sub,
        h_lanes,
        "  ",
        "vec4<f32>(dw1_0, dw1_1, dw1_2, dw1_3)",
        "    let wb = lh * 5u; PART[wb * splits + wg_id] = s.x; PART[(wb + 1u) * splits + wg_id] = s.y; PART[(wb + 2u) * splits + wg_id] = s.z; PART[(wb + 3u) * splits + wg_id] = s.w;\n",
    );
    final_reduce.push_str(&emit_sh_g_reduce(
        n_sub,
        h_lanes,
        "  ",
        "vec4<f32>(dw1_4, db1, 0.0, 0.0)",
        "    PART[(lh * 5u + 4u) * splits + wg_id] = s.x; PART[(h_dim * 5u + lh) * splits + wg_id] = s.y;\n",
    ));
    for q in 0..n_quads {
        let (p0, ind) = (q * 4, if q == 0 { "  " } else { "    " });
        if q > 0 {
            let _ = writeln!(final_reduce, "  if (p_dim > {p0}u) {{");
        }
        let mut store = format!("{ind}  let w2_base = h_dim * 6u;\n");
        for (k, c) in ["x", "y", "z", "w"].into_iter().enumerate() {
            let pk = p0 + k as u32;
            let stmt = format!("PART[(w2_base + {pk}u * h_dim + lh) * splits + wg_id] = s.{c};");
            let _ = if k == 0 {
                writeln!(store, "{ind}  {stmt}")
            } else {
                writeln!(store, "{ind}  if ({pk}u < p_dim) {{ {stmt} }}")
            };
        }
        final_reduce.push_str(&emit_sh_g_reduce(n_sub, h_lanes, ind, &format!("dw2_{q}"), &store));
        if q > 0 {
            final_reduce.push_str("  }\n");
        }
    }

    format!(
        "{}{COMMON_MATH}{SILU_AND_DSILU}{}\
         var<workgroup> sh_r: array<f32, {}>; var<workgroup> sh_g: array<vec4<f32>, {}>;\n\
         @compute @workgroup_size({wg})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let wg_id = wid.y * nwg.x + wid.x; let splits = pu(0u); if (wg_id >= splits) {{ return; }}\n\
         \x20 let total_tiles = pu(1u); let tiles_per_split = pu(2u); let n = pu(3u); let h_dim = pu(4u); let p_dim = pu(5u); let tiles_i = pu(6u); let tiles_j = pu(7u);\n\
         \x20 let nn = n * n; let lh = lid & {}u; let sub = lid / {h_lanes}u;\n\
         \x20 var w1h_0 = 0.0; var w1h_1 = 0.0; var w1h_2 = 0.0; var w1h_3 = 0.0; var w1h_4 = 0.0; var b1h = 0.0;\n{w2_decls}\
         \x20 if (lh < h_dim) {{\n\
         \x20   let wb = lh * 5u; w1h_0 = ld_w1(W1[wb]); w1h_1 = ld_w1(W1[wb + 1u]); w1h_2 = ld_w1(W1[wb + 2u]); w1h_3 = ld_w1(W1[wb + 3u]); w1h_4 = ld_w1(W1[wb + 4u]); b1h = ld_b1(B1[lh]);\n{w2_loads}\x20 }}\n\
         \x20 var dw1_0 = 0.0; var dw1_1 = 0.0; var dw1_2 = 0.0; var dw1_3 = 0.0; var dw1_4 = 0.0; var db1 = 0.0;\n{dw2_decls}\
         \x20 let li = lid >> 5u; let lj = lid & 31u; let m0 = sub * {per_sub}u; let m1 = m0 + {per_sub}u;\n\
         \x20 let t_start = wg_id * tiles_per_split; let t_end = min(t_start + tiles_per_split, total_tiles);\n\
         \x20 for (var t = t_start; t < t_end; t++) {{\n\
         \x20   let tj = t % tiles_j; let rem = t / tiles_j; let ti = rem % tiles_i; let bi = rem / tiles_i;\n\
         \x20   let i0 = ti * {tile_i}u; let j0 = tj * 32u; let i = i0 + li; let j = j0 + lj;\n\
         \x20   if (i < n && j < n) {{\n\
         \x20     let b_off = bi * n; let rel = compute_rel5(BOXES[b_off + i], BOXES[b_off + j]); let rb = lid * 5u;\n\
         \x20     sh_r[rb] = rel.r0; sh_r[rb + 1u] = rel.r1; sh_r[rb + 2u] = rel.r2; sh_r[rb + 3u] = rel.r3; sh_r[rb + 4u] = rel.r4;\n\
         \x20     let g_base = (bi * p_dim * n + i) * n + j;\n{g_phase1}\x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (lh < h_dim) {{\n\
         \x20     for (var m = m0; m < m1; m++) {{\n\
         \x20       if (i0 + (m >> 5u) >= n || j0 + (m & 31u) >= n) {{ continue; }}\n\
         \x20       let rb = m * 5u; let r0 = sh_r[rb]; let r1 = sh_r[rb + 1u]; let r2 = sh_r[rb + 2u]; let r3 = sh_r[rb + 3u]; let r4 = sh_r[rb + 4u];\n\
         {p2_da}\
         \x20       let u = fma(w1h_4, r4, fma(w1h_3, r3, fma(w1h_2, r2, fma(w1h_1, r1, fma(w1h_0, r0, b1h)))));\n\
         \x20       let ads = silu_and_dsilu(u); let a4 = vec4<f32>(ads.x); let du = da * ads.y;\n\
         {p2_dw2}\
         \x20       db1 += du; dw1_0 = fma(du, r0, dw1_0); dw1_1 = fma(du, r1, dw1_1); dw1_2 = fma(du, r2, dw1_2); dw1_3 = fma(du, r3, dw1_3); dw1_4 = fma(du, r4, dw1_4);\n\
         \x20     }}\n\x20   }}\n\x20   workgroupBarrier();\n\x20 }}\n{final_reduce}}}\n",
        weight_io(spec, true),
        emit_binds(
            &[("BOXES", "vec4<f32>"), ("W1", "W1E"), ("B1", "B1E"), ("W2", "W2E"), ("GRAD_OUT", "GE")],
            &[("PART", "f32")]
        ),
        wg * 5,
        wg * n_quads,
        h_lanes - 1,
    )
}

/// Deterministic split-K pass 2 for `(d_w1, d_b1, d_w2)`:
/// reduces `PART [H*(6+P), S]` along `S` in a portable 64-thread tree and stores requested grads
/// in their native `F32` / `F16` dtypes with IEEE-754 RNE saturation/Inf/NaN preservation.
pub(super) fn gen_sparse_geo_bias_bwd_params_reduce(spec: &Spec) -> String {
    let f16 = spec.is_f16();
    let (nw1, nb1, nw2) = (spec.get_bool("NEED_W1"), spec.get_bool("NEED_B1"), spec.get_bool("NEED_W2"));
    let io = format!(
        "{}{}{}",
        scalar_io("W1E", "ld_w1", nw1.then_some("st_w1"), f16 && spec.get_bool("W1_F16")),
        scalar_io("B1E", "ld_b1", nb1.then_some("st_b1"), f16 && spec.get_bool("B1_F16")),
        scalar_io("W2E", "ld_w2", nw2.then_some("st_w2"), f16 && spec.get_bool("W2_F16")),
    );
    let w1_s = if nw1 { "D_W1[param_idx] = st_w1(val);" } else { "" };
    let b1_s = if nb1 { "D_B1[param_idx - w1_end] = st_b1(val);" } else { "" };
    let w2_s = if nw2 { "D_W2[param_idx - b1_end] = st_w2(val);" } else { "" };
    format!(
        "{io}{}var<workgroup> sh: array<f32, 64>;\n{WGSL_MAIN_64}\
         \x20 let param_idx = wid.y * nwg.x + wid.x; if (param_idx >= pu(0u)) {{ return; }}\n\
         \x20 let splits = pu(1u); let h_dim = pu(2u); let base = param_idx * splits; var acc = 0.0;\n\
         \x20 for (var s = lid; s < splits; s += 64u) {{ acc += PART[base + s]; }}\n\
         \x20 sh[lid] = acc;\n{}\
         \x20 if (lid == 0u) {{\n\
         \x20   let val = sh[0]; let w1_end = h_dim * 5u; let b1_end = h_dim * 6u;\n\
         \x20   if (param_idx < w1_end) {{ {w1_s} }} else if (param_idx < b1_end) {{ {b1_s} }} else {{ {w2_s} }}\n\
         \x20 }}\n}}\n",
        emit_binds(&[("PART", "f32")], &[("D_W1", "W1E"), ("D_B1", "B1E"), ("D_W2", "W2E")]),
        emit_tree64_reduce("sh"),
    )
}
