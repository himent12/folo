//! WGSL shader definitions and generators for fused GPU NorMuon and Cautious MuSGD post-processing
//! (row-wise second-moment EMA + Frobenius preservation, Cautious sign-agreement count/masking,
//! extended multi-tensor apply, and fused depthwise Polar LMO + NorMuon + Cautious).

use std::fmt::Write as _;

use super::STRIDE;
use super::shader::{ORIENT, RED256_SUM, many_prologue, mbinds};
use crate::kernels::WGSL_MAIN_1D;
use crate::pipeline::{Access, KernelDef, Source, Spec};

const R: Access = Access::Read;
const RW: Access = Access::ReadWrite;

/// Fixed-binding kernel computing per-row sum-of-squares `RSQ[v_off + row]` across all matrices in a group.
pub(super) static NORMUON_ROWSQ: KernelDef = KernelDef {
    name: "muon_normuon_rowsq",
    storage: &[R, RW, R],
    source: Source::Generated(gen_normuon_rowsq),
};

/// Multi-tensor kernel names served by this module (for `shader::many_def` and `shader::many_def_for`).
pub(super) const MANY_NAMES: &[&str] = &[
    "muon_normuon_update",
    "muon_cautious_count",
    "muon_cautious_count_norm",
    "muon_apply_norm",
    "muon_apply_cautious",
    "muon_dw_lmo_caut",
    "muon_dw_lmo_norm",
];

pub(super) fn many_spec(name: &'static str, j: usize) -> (Vec<Access>, fn(&Spec) -> String) {
    match name {
        "muon_normuon_update" => (std::iter::repeat_n(RW, j).chain([R, RW, R]).collect(), gen_normuon_update),
        "muon_cautious_count" => (std::iter::repeat_n(R, j).chain([RW, RW, R]).collect(), gen_cautious_count),
        "muon_cautious_count_norm" => {
            (std::iter::repeat_n(R, j).chain([RW, RW, R, R]).collect(), gen_cautious_count_norm)
        }
        "muon_apply_norm" => (std::iter::repeat_n(RW, j).chain([R, R, R]).collect(), gen_apply_norm),
        "muon_apply_cautious" => (std::iter::repeat_n(RW, j).chain([R, R, R]).collect(), gen_apply_cautious),
        "muon_dw_lmo_caut" => ((0..j).flat_map(|_| [RW, R, R]).chain([R]).collect(), gen_dw_lmo_caut),
        "muon_dw_lmo_norm" => ((0..j).flat_map(|_| [RW, R, R, RW]).chain([R]).collect(), gen_dw_lmo_norm),
        _ => unreachable!("unknown muon post kernel `{name}`"),
    }
}

fn gen_normuon_rowsq(_: &Spec) -> String {
    format!(
        "{}var<workgroup> red: array<f32, 256>; var<workgroup> wg_info: array<u32, 2>;\n\
         {WGSL_MAIN_1D}\
         \x20 let w = wid.y * nwg.x + wid.x; if (w >= pu(1u)) {{ return; }}\n\
         \x20 let count = pu(0u);\n\
         \x20 if (lid == 0u) {{ var lo = 0u; var hi = count; loop {{ if (lo + 1u >= hi) {{ break; }} let mid = (lo + hi) / 2u; if (TBL[count * 12u + mid] <= w) {{ lo = mid; }} else {{ hi = mid; }} }} wg_info = array<u32, 2>(lo, TBL[lo * {STRIDE}u + 2u]); }}\n\
         \x20 let m_u = workgroupUniformLoad(&wg_info); let i = m_u[0]; let is_trans = m_u[1] != 0u;\n\
         \x20 let q = i * {STRIDE}u; let r = TBL[q]; let c = TBL[q + 1u]; let off = TBL[q + 3u];\n\
         \x20 let ld_c = (c + 3u) & 0xfffffffcu; let sc = bitcast<f32>(TBL[count * 8u + i]);\n\
         \x20 let v_off = TBL[count * 11u + i]; let lw = w - TBL[count * 12u + i];\n\
         \x20 if (!is_trans) {{\n\
         \x20   let row_base = off + lw * ld_c; let c4 = c >> 2u; var acc = 0.0;\n\
         \x20   for (var k = lid; k < c4; k += 256u) {{ let b = row_base + (k << 2u); var v0 = X[b]; var v1 = X[b + 1u]; var v2 = X[b + 2u]; var v3 = X[b + 3u]; if (sc != 1.0) {{ v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc; }} acc += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3); }}\n\
         \x20   let tail = c4 << 2u; if (tail + lid < c) {{ var v = X[row_base + tail + lid]; if (sc != 1.0) {{ v *= sc; }} acc += v * v; }}\n\
         \x20   red[lid] = acc;\n\
         {RED256_SUM}\
         \x20   if (lid == 0u) {{ RSQ[v_off + lw] = red[0]; }}\n\
         \x20 }} else {{\n\
         \x20   let row = lw * 256u + lid;\n\
         \x20   if (row < c) {{ var acc = 0.0; for (var col = 0u; col < r; col++) {{ var v = X[off + col * ld_c + row]; if (sc != 1.0) {{ v *= sc; }} acc += v * v; }} RSQ[v_off + row] = acc; }}\n\
         \x20 }}\n\
         }}\n",
        mbinds(&[("X", false, "f32"), ("RSQ", true, "f32"), ("TBL", false, "u32")]),
    )
}

fn gen_normuon_update(spec: &Spec) -> String {
    let j = spec.get_u32("J", 1) as usize;
    let mut s = String::new();
    for t in 0..j {
        let _ = writeln!(s, "@group(0) @binding({}) var<storage, read_write> V{t}: array<f32>;", t + 1);
    }
    let _ = writeln!(
        s,
        "@group(0) @binding({}) var<storage, read> RSQ: array<f32>; @group(0) @binding({}) var<storage, read_write> RSCALE: array<f32>; @group(0) @binding({}) var<storage, read> TBL: array<u32>;\n\
         var<workgroup> red_a: array<f32, 256>; var<workgroup> red_b: array<f32, 256>;\n\
         {WGSL_MAIN_1D}\
         \x20 let t = wid.x; let i = pu(0u) + t; let count = pu(1u); let q = i * {STRIDE}u;\n\
         \x20 let r = TBL[q]; let c = TBL[q + 1u]; let trans = TBL[q + 2u] != 0u;\n\
         \x20 let rows = select(r, c, trans); let cols = select(c, r, trans);\n\
         \x20 let v_off = TBL[count * 11u + i]; let beta2 = pf(2u); let omb2 = pf(3u); let eps = pf(4u); let inv_cols = 1.0 / f32(cols);\n\
         \x20 var acc_orig = 0.0; var acc_hat = 0.0;\n\
         \x20 for (var row = lid; row < rows; row += 256u) {{\n\
         \x20   let rsq = RSQ[v_off + row]; let add_v = omb2 * (rsq * inv_cols); var nv = 0.0;\n\
         \x20   switch t {{",
        j + 1,
        j + 2,
        j + 3
    );
    for t in 0..j {
        let _ = writeln!(s, "    case {t}u: {{ nv = beta2 * V{t}[row] + add_v; V{t}[row] = nv; }}");
    }
    s.push_str(
        "    default: {}\n    }\n\
         \x20   let denom_sq = nv + eps; RSCALE[v_off + row] = sqrt(denom_sq);\n\
         \x20   acc_orig += rsq; acc_hat += rsq / denom_sq;\n\
         \x20 }\n\
         \x20 red_a[lid] = acc_orig; red_b[lid] = acc_hat;\n\
         \x20 workgroupBarrier(); for (var h = 128u; h > 0u; h >>= 1u) { if (lid < h) { red_a[lid] += red_a[lid + h]; red_b[lid] += red_b[lid + h]; } workgroupBarrier(); }\n\
         \x20 if (lid == 0u) { red_a[0] = sqrt(red_a[0]) / (sqrt(red_b[0]) + eps); }\n\
         \x20 workgroupBarrier(); let frob_scale = red_a[0];\n\
         \x20 for (var row = lid; row < rows; row += 256u) { RSCALE[v_off + row] = frob_scale / RSCALE[v_off + row]; }\n\
         }\n",
    );
    s
}

fn gen_cautious_count(spec: &Spec) -> String {
    gen_cautious_count_impl(spec, false)
}

fn gen_cautious_count_norm(spec: &Spec) -> String {
    gen_cautious_count_impl(spec, true)
}

const MASK_NAN_SAFE: &str = "fn mask_nan_safe(o: f32, agree: bool, nan: f32) -> f32 { let nf = (bitcast<u32>(o) & 0x7f800000u) == 0x7f800000u; return select(select(0.0, nan, nf), o, agree); }\n";

fn gen_cautious_count_impl(spec: &Spec, has_norm: bool) -> String {
    let j = spec.get_u32("J", 1) as usize;
    let mut s = String::new();
    for t in 0..j {
        let _ = writeln!(s, "@group(0) @binding({}) var<storage, read> G{t}: array<f32>;", t + 1);
    }
    if has_norm {
        let _ = writeln!(
            s,
            "@group(0) @binding({}) var<storage, read_write> X: array<f32>; @group(0) @binding({}) var<storage, read_write> ACTIVE: array<atomic<u32>>; @group(0) @binding({}) var<storage, read> RSCALE: array<f32>; @group(0) @binding({}) var<storage, read> TBL: array<u32>;\n\
             var<workgroup> red_u: array<u32, 256>;\n{ORIENT}{MASK_NAN_SAFE}",
            j + 1,
            j + 2,
            j + 3,
            j + 4
        );
    } else {
        let _ = writeln!(
            s,
            "@group(0) @binding({}) var<storage, read_write> X: array<f32>; @group(0) @binding({}) var<storage, read_write> ACTIVE: array<atomic<u32>>; @group(0) @binding({}) var<storage, read> TBL: array<u32>;\n\
             var<workgroup> red_u: array<u32, 256>;\n{ORIENT}{MASK_NAN_SAFE}",
            j + 1,
            j + 2,
            j + 3
        );
    }
    many_prologue(&mut s, j, STRIDE);
    s.push_str(
        "  let i = pu(0u) + t; let count = pu(1u); var agree_u = 0u;\n\
         \x20 if (ok) {\n\
         \x20   let r = TBL[q]; let c = TBL[q + 1u]; let trans = TBL[q + 2u] != 0u; let ld_c = (c + 3u) & 0xfffffffcu;\n\
         \x20   let sc = bitcast<f32>(TBL[count * 8u + i]); let at = TBL[q + 3u] + oriented_pad(e, r, c, ld_c, trans);\n\
         \x20   var o = X[at]; if (sc != 1.0) { o = o * sc; }\n",
    );
    if has_norm {
        s.push_str("    let v_off = TBL[count * 11u + i]; let orig_row = select(e / c, e / r, trans); o = o * RSCALE[v_off + orig_row];\n");
    }
    s.push_str("    var g = 0.0; switch t {\n");
    for t in 0..j {
        let _ = writeln!(s, "    case {t}u: {{ g = G{t}[e]; }}");
    }
    s.push_str(
        "    default: {}\n    }\n\
         \x20   let agree = (o > 0.0 && g > 0.0) || (o < 0.0 && g < 0.0);\n\
         \x20   agree_u = select(0u, 1u, agree); X[at] = mask_nan_safe(o, agree, pf(2u));\n\
         \x20 }\n\
         \x20 red_u[lid] = agree_u;\n\
         \x20 workgroupBarrier(); for (var h = 128u; h > 0u; h >>= 1u) { if (lid < h) { red_u[lid] += red_u[lid + h]; } workgroupBarrier(); }\n\
         \x20 if (lid == 0u && red_u[0] != 0u) { atomicAdd(&ACTIVE[i], red_u[0]); }\n\
         }\n",
    );
    s
}

fn gen_apply_norm(spec: &Spec) -> String {
    let j = spec.get_u32("J", 1) as usize;
    let mut s = String::new();
    for t in 0..j {
        let _ = writeln!(s, "@group(0) @binding({}) var<storage, read_write> P{t}: array<f32>;", t + 1);
    }
    let _ = writeln!(
        s,
        "@group(0) @binding({}) var<storage, read> X: array<f32>; @group(0) @binding({}) var<storage, read> RSCALE: array<f32>; @group(0) @binding({}) var<storage, read> TBL: array<u32>;\n{ORIENT}",
        j + 1,
        j + 2,
        j + 3
    );
    many_prologue(&mut s, j, STRIDE);
    s.push_str(
        "  if (!ok) { return; } let i = pu(0u) + t; let count = pu(1u);\n\
         \x20 let r = TBL[q]; let c = TBL[q + 1u]; let trans = TBL[q + 2u] != 0u; let ld_c = (c + 3u) & 0xfffffffcu;\n\
         \x20 let sc = bitcast<f32>(TBL[count * 8u + i]); let neg_lr = bitcast<f32>(TBL[count * 10u + i]);\n\
         \x20 let v_off = TBL[count * 11u + i]; let orig_row = select(e / c, e / r, trans);\n\
         \x20 var o = X[TBL[q + 3u] + oriented_pad(e, r, c, ld_c, trans)]; if (sc != 1.0) { o = o * sc; } o = o * RSCALE[v_off + orig_row];\n\
         \x20 switch t {\n",
    );
    for t in 0..j {
        let _ = writeln!(s, "  case {t}u: {{ P{t}[e] = P{t}[e] * 1.0 + o * neg_lr; }}");
    }
    s.push_str("  default: {} }\n}\n");
    s
}

fn gen_apply_cautious(spec: &Spec) -> String {
    let j = spec.get_u32("J", 1) as usize;
    let mut s = String::new();
    for t in 0..j {
        let _ = writeln!(s, "@group(0) @binding({}) var<storage, read_write> P{t}: array<f32>;", t + 1);
    }
    let _ = writeln!(
        s,
        "@group(0) @binding({}) var<storage, read> X: array<f32>; @group(0) @binding({}) var<storage, read> ACTIVE: array<u32>; @group(0) @binding({}) var<storage, read> TBL: array<u32>;\n{ORIENT}",
        j + 1,
        j + 2,
        j + 3
    );
    many_prologue(&mut s, j, STRIDE);
    s.push_str(
        "  if (!ok) { return; } let i = pu(0u) + t; let count = pu(1u);\n\
         \x20 let r = TBL[q]; let c = TBL[q + 1u]; let trans = TBL[q + 2u] != 0u; let ld_c = (c + 3u) & 0xfffffffcu;\n\
         \x20 let neg_lr = bitcast<f32>(TBL[count * 10u + i]);\n\
         \x20 let neg_step = (f32(n) / f32(max(ACTIVE[i], 1u))) * neg_lr;\n\
         \x20 let o = X[TBL[q + 3u] + oriented_pad(e, r, c, ld_c, trans)];\n\
         \x20 switch t {\n",
    );
    for t in 0..j {
        let _ = writeln!(s, "  case {t}u: {{ P{t}[e] = P{t}[e] * 1.0 + o * neg_step; }}");
    }
    s.push_str("  default: {} }\n}\n");
    s
}

fn gen_dw_lmo_caut(spec: &Spec) -> String {
    gen_dw_lmo_ext(spec, false, true)
}

fn gen_dw_lmo_norm(spec: &Spec) -> String {
    gen_dw_lmo_ext(spec, true, spec.get_bool("CAUTIOUS"))
}

fn emit_dw_row_polar(s: &mut String, t: usize) {
    let _ = write!(
        s,
        "let base = r * cols; var max_abs = 0.0; for (var k = 0u; k < cols; k++) {{ max_abs = max(max_abs, abs(dw_u(G{t}[base + k], M{t}[base + k], omu, mu))); }} let sc_big = select(1.0, bitcast<f32>(0x17800000u), max_abs > bitcast<f32>(0x57800000u)); var sq = 0.0; for (var k = 0u; k < cols; k++) {{ let u = dw_u(G{t}[base + k], M{t}[base + k], omu, mu); let us = select(u, u * sc_big, sc_big != 1.0); sq += us * us; }} let denom = sqrt(sq) + eps_p * sc_big; "
    );
}

fn gen_dw_lmo_ext(spec: &Spec, has_norm: bool, cautious: bool) -> String {
    let j = spec.get_u32("J", 1) as usize;
    let stride_b = if has_norm { 4 } else { 3 };
    let mut s = String::new();
    for t in 0..j {
        let b = stride_b * t;
        let _ = write!(
            s,
            "@group(0) @binding({}) var<storage, read_write> P{t}: array<f32>; @group(0) @binding({}) var<storage, read> G{t}: array<f32>; @group(0) @binding({}) var<storage, read> M{t}: array<f32>;",
            b + 1,
            b + 2,
            b + 3
        );
        if has_norm {
            let _ = write!(s, " @group(0) @binding({}) var<storage, read_write> V{t}: array<f32>;", b + 4);
        }
        s.push('\n');
    }
    let _ = writeln!(s, "@group(0) @binding({}) var<storage, read> TBL: array<u32>;", stride_b * j + 1);
    if has_norm {
        s.push_str("var<workgroup> red_a: array<f32, 256>; var<workgroup> red_b: array<f32, 256>;\n");
    }
    if cautious {
        s.push_str("var<workgroup> red_u: array<u32, 256>;\n");
        s.push_str(MASK_NAN_SAFE);
    }
    s.push_str(
        "fn dw_u(g: f32, m: f32, omu: f32, mu: f32) -> f32 { var u = m; if (NESTEROV) { u = (g * omu) * 1.0 + m * mu; } return u; }\n",
    );
    s.push_str(WGSL_MAIN_1D);
    s.push_str(
        "  let t = wid.x; let q = (pu(0u) + t) * 4u;\n\
         \x20 let rows = TBL[q]; let cols = TBL[q + 1u]; let sc = bitcast<f32>(TBL[q + 2u]); let neg_lr = bitcast<f32>(TBL[q + 3u]);\n\
         \x20 let mu = pf(1u); let omu = pf(2u); let eps_p = pf(3u);\n",
    );
    if has_norm {
        s.push_str(
            "  let beta2 = pf(4u); let omb2 = pf(5u); let eps_nm = pf(6u); let inv_cols = 1.0 / f32(cols);\n\
             \x20 var acc_orig = 0.0; var acc_hat = 0.0;\n\
             \x20 switch t {\n",
        );
        for t in 0..j {
            let _ = write!(s, "  case {t}u: {{ for (var r = lid; r < rows; r += 256u) {{ ");
            emit_dw_row_polar(&mut s, t);
            let _ = writeln!(
                s,
                "var row_sq = 0.0; for (var k = 0u; k < cols; k++) {{ let u = dw_u(G{t}[base + k], M{t}[base + k], omu, mu); let us = select(u, u * sc_big, sc_big != 1.0); var o = us / denom; if (sc != 1.0) {{ o = o * sc; }} row_sq += o * o; }} let nv = beta2 * V{t}[r] + omb2 * (row_sq * inv_cols); V{t}[r] = nv; acc_orig += row_sq; acc_hat += row_sq / (nv + eps_nm); }} }}"
            );
        }
        s.push_str(
            "  default: {} }\n\
             \x20 red_a[lid] = acc_orig; red_b[lid] = acc_hat;\n\
             \x20 workgroupBarrier(); for (var h = 128u; h > 0u; h >>= 1u) { if (lid < h) { red_a[lid] += red_a[lid + h]; red_b[lid] += red_b[lid + h]; } workgroupBarrier(); }\n\
             \x20 if (lid == 0u) { red_a[0] = sqrt(red_a[0]) / (sqrt(red_b[0]) + eps_nm); }\n\
             \x20 workgroupBarrier(); let frob_scale = red_a[0];\n",
        );
    }
    if cautious {
        s.push_str("  var active_local = 0u;\n  switch t {\n");
        for t in 0..j {
            let _ = write!(s, "  case {t}u: {{ for (var r = lid; r < rows; r += 256u) {{ ");
            emit_dw_row_polar(&mut s, t);
            if has_norm {
                let _ = write!(s, "let rscale = frob_scale / sqrt(V{t}[r] + eps_nm); ");
            }
            let norm_mul = if has_norm { " o = o * rscale;" } else { "" };
            let _ = writeln!(
                s,
                "for (var k = 0u; k < cols; k++) {{ let g = G{t}[base + k]; let u = dw_u(g, M{t}[base + k], omu, mu); let us = select(u, u * sc_big, sc_big != 1.0); var o = us / denom; if (sc != 1.0) {{ o = o * sc; }}{norm_mul} if ((o > 0.0 && g > 0.0) || (o < 0.0 && g < 0.0)) {{ active_local += 1u; }} }} }} }}"
            );
        }
        s.push_str(
            "  default: {} }\n\
             \x20 red_u[lid] = active_local;\n\
             \x20 workgroupBarrier(); for (var h = 128u; h > 0u; h >>= 1u) { if (lid < h) { red_u[lid] += red_u[lid + h]; } workgroupBarrier(); }\n\
             \x20 let neg_step = (f32(rows * cols) / f32(max(red_u[0], 1u))) * neg_lr;\n",
        );
    } else {
        s.push_str("  let neg_step = neg_lr;\n");
    }
    s.push_str("  switch t {\n");
    for t in 0..j {
        let _ = write!(s, "  case {t}u: {{ for (var r = lid; r < rows; r += 256u) {{ ");
        emit_dw_row_polar(&mut s, t);
        if has_norm {
            let _ = write!(s, "let rscale = frob_scale / sqrt(V{t}[r] + eps_nm); ");
        }
        let norm_mul = if has_norm { " o = o * rscale;" } else { "" };
        let caut_mul = if cautious {
            " o = mask_nan_safe(o, (o > 0.0 && g > 0.0) || (o < 0.0 && g < 0.0), pf(7u));"
        } else {
            ""
        };
        let _ = writeln!(
            s,
            "for (var k = 0u; k < cols; k++) {{ let g = G{t}[base + k]; let u = dw_u(g, M{t}[base + k], omu, mu); let us = select(u, u * sc_big, sc_big != 1.0); var o = us / denom; if (sc != 1.0) {{ o = o * sc; }}{norm_mul}{caut_mul} P{t}[base + k] = P{t}[base + k] * 1.0 + o * neg_step; }} }} }}"
        );
    }
    s.push_str("  default: {} }\n}\n");
    s
}
