//! WGSL shader generators and `KernelDef`s for fused QKV split + QK-RMSNorm + 2-D RoPE.

use std::fmt::Write as _;

use super::{scalar_read_ty, scalar_x_prelude};
use crate::pipeline::{Access, KernelDef, Source, Spec};

const QKV_COMMON: &str = "\
fn is_fin(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) < 0x7f800000u; }\n\
fn scale_rstd(v: f32, rstd: f32) -> f32 {\n\
  if (rstd > 0.0 && rstd < 1e-30) { return ldexp(v, -96i) * ldexp(rstd, 96i); }\n\
  return v * rstd;\n\
}\n\
fn rms_exp(amax: f32, eps: f32) -> i32 {\n\
  let e = select(0i, -96i, is_fin(amax) && amax >= 1e18);\n\
  return select(e, 64i, amax > 0.0 && amax < 1e-18 && eps < 1e-25);\n\
}\n";

fn clamp_t(spec: &Spec) -> u32 {
    match spec.get_u32("GRP", 16) {
        8 | 16 | 32 | 256 => spec.get_u32("GRP", 16),
        _ => 16,
    }
}

fn emit_binds(s: &mut String, reads: &[(&str, &str)], rws: &[(&str, &str)]) {
    let mut b = 1u32;
    for &(n, ty) in reads {
        let _ = writeln!(s, "@group(0) @binding({b}) var<storage, read> {n}: array<{ty}>;");
        b += 1;
    }
    for &(n, ty) in rws {
        let _ = writeln!(s, "@group(0) @binding({b}) var<storage, read_write> {n}: array<{ty}>;");
        b += 1;
    }
}

fn emit_reduce2(s: &mut String, t: u32, sg: bool) {
    if sg && t <= 32 {
        for (name, is_max) in [("red_max2", true), ("red_sum2", false)] {
            let _ = writeln!(
                s,
                "fn {name}(lid: u32, lg: u32, a0: f32, b0: f32) -> vec2<f32> {{\n  var a = a0; var b = b0;"
            );
            let mut m = 1u32;
            while m < t {
                if is_max {
                    let _ = writeln!(
                        s,
                        "  a = max(a, subgroupShuffleXor(a, {m}u)); b = max(b, subgroupShuffleXor(b, {m}u));"
                    );
                } else {
                    let _ =
                        writeln!(s, "  a += subgroupShuffleXor(a, {m}u); b += subgroupShuffleXor(b, {m}u);");
                }
                m <<= 1;
            }
            let _ = writeln!(s, "  return vec2<f32>(a, b);\n}}");
        }
    } else {
        let _ = writeln!(s, "var<workgroup> sh_a: array<f32, 256>;\nvar<workgroup> sh_b: array<f32, 256>;");
        for (name, is_max) in [("red_max2", true), ("red_sum2", false)] {
            let ca = if is_max {
                "sh_a[lid] = max(sh_a[lid], sh_a[lid + st]);"
            } else {
                "sh_a[lid] += sh_a[lid + st];"
            };
            let cb = if is_max {
                "sh_b[lid] = max(sh_b[lid], sh_b[lid + st]);"
            } else {
                "sh_b[lid] += sh_b[lid + st];"
            };
            let _ = writeln!(
                s,
                "fn {name}(lid: u32, lg: u32, a0: f32, b0: f32) -> vec2<f32> {{\n\
                 \x20 let base = lid - lg; sh_a[lid] = a0; sh_b[lid] = b0; workgroupBarrier();\n\
                 \x20 for (var st = {}u; st > 0u; st >>= 1u) {{ if (lg < st) {{ {ca} {cb} }} workgroupBarrier(); }}\n\
                 \x20 let res = vec2<f32>(sh_a[base], sh_b[base]); workgroupBarrier(); return res;\n}}",
                t / 2
            );
        }
    }
}

fn emit_qkv_prelude(s: &mut String, spec: &Spec, has_rope: bool, need_weights: bool, need_red: bool, t: u32) {
    let f16 = spec.is_f16();
    s.push_str(scalar_x_prelude(f16 && spec.get_bool("X_F16")));
    if need_weights {
        s.push_str(&scalar_read_ty("WQE", "WQL", f16 && spec.get_bool("WQ_F16")));
        s.push_str(&scalar_read_ty("WKE", "WKL", f16 && spec.get_bool("WK_F16")));
    }
    if has_rope {
        s.push_str(&scalar_read_ty("TE", "TL", f16 && spec.get_bool("T_F16")));
    }
    s.push_str(QKV_COMMON);
    if need_red {
        emit_reduce2(s, t, spec.is_subgroups() && t <= 32);
    }
}

fn gen_qkv_fwd(spec: &Spec, has_rope: bool, save_rstd: bool) -> String {
    let t = clamp_t(spec);
    let (has_norm, has_wq, has_wk) =
        (spec.get_bool("HAS_QK_NORM"), spec.get_bool("HAS_WQ"), spec.get_bool("HAS_WK"));
    let items_per_wg = 256 / t;

    let mut s = String::with_capacity(4096);
    emit_qkv_prelude(&mut s, spec, has_rope, true, has_norm, t);

    let mut reads = vec![("QKV", "XE"), ("WQ", "WQE"), ("WK", "WKE")];
    if has_rope {
        reads.extend([("COS_H", "TE"), ("SIN_H", "TE"), ("COS_W", "TE"), ("SIN_W", "TE")]);
    }
    let mut rws = vec![("Q_OUT", "XE"), ("K_OUT", "XE"), ("V_OUT", "XE")];
    if save_rstd {
        rws.push(("RSTD_QK", "f32"));
    }
    emit_binds(&mut s, &reads, &rws);

    let _ = writeln!(
        s,
        "@compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let total_items = pu(0u); let n = pu(1u); let heads = pu(2u); let hd = pu(3u);\n\
         \x20 let eps_q = pf(4u); let eps_k = pf(5u); let grid_w = pu(6u); let q_dim = hd / 4u;\n\
         \x20 let grp = lid / {t}u; let lg = lid - grp * {t}u;\n\
         \x20 let item = (wid.y * nwg.x + wid.x) * {items_per_wg}u + grp; let valid = item < total_items;\n\
         \x20 let bn = select(0u, item / heads, valid); let hi = select(0u, item - bn * heads, valid);\n\
         \x20 let bi = bn / n; let ni = bn - bi * n; let d_tot = heads * hd;\n\
         \x20 let in_q = bn * (3u * d_tot) + hi * hd; let in_k = in_q + d_tot; let in_v = in_k + d_tot;\n\
         \x20 let out_row = (bi * heads + hi) * n + ni; let out_b = out_row * hd;"
    );
    if has_rope {
        let _ = writeln!(s, "  let yi = ni / grid_w; let xi = ni - yi * grid_w; let pairs = 2u * q_dim;");
    }

    let wq = |i: &str| if has_wq { format!(" * WQL(WQ[{i}])") } else { String::new() };
    let wk = |i: &str| if has_wk { format!(" * WKL(WK[{i}])") } else { String::new() };
    let rstd_tail = if save_rstd {
        "  let ss = red_sum2(lid, lg, ss_q, ss_k);\n\
         \x20 let rq = ldexp(inverseSqrt(ss.x / f32(hd) + ldexp(eps_q, 2i * eq)), eq);\n\
         \x20 let rk = ldexp(inverseSqrt(ss.y / f32(hd) + ldexp(eps_k, 2i * ek)), ek);\n\
         \x20 if (valid && lg == 0u) { RSTD_QK[out_row] = rq; RSTD_QK[total_items + out_row] = rk; }"
    } else {
        "  let ss = red_sum2(lid, lg, ss_q, ss_k);\n\
         \x20 let rq = ldexp(inverseSqrt(ss.x / f32(hd) + ldexp(eps_q, 2i * eq)), eq);\n\
         \x20 let rk = ldexp(inverseSqrt(ss.y / f32(hd) + ldexp(eps_k, 2i * ek)), ek);"
    };

    if !has_norm {
        if has_rope {
            let _ = writeln!(
                s,
                "  if (valid) {{ for (var k = lg; k < pairs; k += {t}u) {{\n\
                 \x20   let is_w = k >= q_dim; let jj = select(k, k - q_dim, is_w);\n\
                 \x20   let i0 = select(jj, 2u * q_dim + jj, is_w); let i1 = i0 + q_dim;\n\
                 \x20   V_OUT[out_b + i0] = QKV[in_v + i0]; V_OUT[out_b + i1] = QKV[in_v + i1];\n\
                 \x20   let c = select(TL(COS_H[yi * q_dim + jj]), TL(COS_W[xi * q_dim + jj]), is_w);\n\
                 \x20   let sn = select(TL(SIN_H[yi * q_dim + jj]), TL(SIN_W[xi * q_dim + jj]), is_w);\n\
                 \x20   let a0 = XL(QKV[in_q + i0]); let a1 = XL(QKV[in_q + i1]);\n\
                 \x20   let b0 = XL(QKV[in_k + i0]); let b1 = XL(QKV[in_k + i1]);\n\
                 \x20   Q_OUT[out_b + i0] = XOUT(a0 * c - a1 * sn); Q_OUT[out_b + i1] = XOUT(a0 * sn + a1 * c);\n\
                 \x20   K_OUT[out_b + i0] = XOUT(b0 * c - b1 * sn); K_OUT[out_b + i1] = XOUT(b0 * sn + b1 * c);\n\
                 \x20 }} }}\n}}"
            );
        } else {
            let _ = writeln!(
                s,
                "  if (valid) {{ for (var j = lg; j < hd; j += {t}u) {{\n\
                 \x20   Q_OUT[out_b + j] = QKV[in_q + j]; K_OUT[out_b + j] = QKV[in_k + j]; V_OUT[out_b + j] = QKV[in_v + j];\n\
                 \x20 }} }}\n}}"
            );
        }
        return s;
    }

    if t <= 32 && has_rope {
        let _ = writeln!(
            s,
            "  var q0 = array<f32, 2>(0.0, 0.0); var q1 = array<f32, 2>(0.0, 0.0);\n\
             \x20 var k0 = array<f32, 2>(0.0, 0.0); var k1 = array<f32, 2>(0.0, 0.0);\n\
             \x20 var am_q = 0.0; var am_k = 0.0;\n\
             \x20 for (var u = 0u; u < 2u; u += 1u) {{ let k = lg + u * {t}u; if (valid && k < pairs) {{\n\
             \x20   let is_w = k >= q_dim; let jj = select(k, k - q_dim, is_w);\n\
             \x20   let i0 = select(jj, 2u * q_dim + jj, is_w); let i1 = i0 + q_dim;\n\
             \x20   V_OUT[out_b + i0] = QKV[in_v + i0]; V_OUT[out_b + i1] = QKV[in_v + i1];\n\
             \x20   let a0 = XL(QKV[in_q + i0]); let a1 = XL(QKV[in_q + i1]);\n\
             \x20   let b0 = XL(QKV[in_k + i0]); let b1 = XL(QKV[in_k + i1]);\n\
             \x20   q0[u] = a0; q1[u] = a1; k0[u] = b0; k1[u] = b1;\n\
             \x20   am_q = max(am_q, max(abs(a0), abs(a1))); am_k = max(am_k, max(abs(b0), abs(b1)));\n\
             \x20 }} }}\n\
             \x20 let am = red_max2(lid, lg, am_q, am_k); let eq = rms_exp(am.x, eps_q); let ek = rms_exp(am.y, eps_k);\n\
             \x20 var ss_q = 0.0; var ss_k = 0.0;\n\
             \x20 for (var u = 0u; u < 2u; u += 1u) {{ if (valid && lg + u * {t}u < pairs) {{\n\
             \x20   let sq0 = ldexp(q0[u], eq); let sq1 = ldexp(q1[u], eq); let sk0 = ldexp(k0[u], ek); let sk1 = ldexp(k1[u], ek);\n\
             \x20   ss_q += sq0 * sq0 + sq1 * sq1; ss_k += sk0 * sk0 + sk1 * sk1;\n\
             \x20 }} }}\n{rstd_tail}\n\
             \x20 for (var u = 0u; u < 2u; u += 1u) {{ let k = lg + u * {t}u; if (valid && k < pairs) {{\n\
             \x20   let is_w = k >= q_dim; let jj = select(k, k - q_dim, is_w);\n\
             \x20   let i0 = select(jj, 2u * q_dim + jj, is_w); let i1 = i0 + q_dim;\n\
             \x20   let a0 = scale_rstd(q0[u], rq){wq0}; let a1 = scale_rstd(q1[u], rq){wq1};\n\
             \x20   let b0 = scale_rstd(k0[u], rk){wk0}; let b1 = scale_rstd(k1[u], rk){wk1};\n\
             \x20   let c = select(TL(COS_H[yi * q_dim + jj]), TL(COS_W[xi * q_dim + jj]), is_w);\n\
             \x20   let sn = select(TL(SIN_H[yi * q_dim + jj]), TL(SIN_W[xi * q_dim + jj]), is_w);\n\
             \x20   Q_OUT[out_b + i0] = XOUT(a0 * c - a1 * sn); Q_OUT[out_b + i1] = XOUT(a0 * sn + a1 * c);\n\
             \x20   K_OUT[out_b + i0] = XOUT(b0 * c - b1 * sn); K_OUT[out_b + i1] = XOUT(b0 * sn + b1 * c);\n\
             \x20 }} }}\n}}",
            wq0 = wq("i0"),
            wq1 = wq("i1"),
            wk0 = wk("i0"),
            wk1 = wk("i1"),
        );
    } else if t <= 32 {
        let _ = writeln!(
            s,
            "  var qv = array<f32, 4>(0.0, 0.0, 0.0, 0.0); var kv = array<f32, 4>(0.0, 0.0, 0.0, 0.0);\n\
             \x20 var am_q = 0.0; var am_k = 0.0;\n\
             \x20 for (var u = 0u; u < 4u; u += 1u) {{ let j = lg + u * {t}u; if (valid && j < hd) {{\n\
             \x20   V_OUT[out_b + j] = QKV[in_v + j]; let a = XL(QKV[in_q + j]); let b = XL(QKV[in_k + j]);\n\
             \x20   qv[u] = a; kv[u] = b; am_q = max(am_q, abs(a)); am_k = max(am_k, abs(b));\n\
             \x20 }} }}\n\
             \x20 let am = red_max2(lid, lg, am_q, am_k); let eq = rms_exp(am.x, eps_q); let ek = rms_exp(am.y, eps_k);\n\
             \x20 var ss_q = 0.0; var ss_k = 0.0;\n\
             \x20 for (var u = 0u; u < 4u; u += 1u) {{ if (valid && lg + u * {t}u < hd) {{\n\
             \x20   let sq = ldexp(qv[u], eq); let sk = ldexp(kv[u], ek); ss_q += sq * sq; ss_k += sk * sk;\n\
             \x20 }} }}\n{rstd_tail}\n\
             \x20 for (var u = 0u; u < 4u; u += 1u) {{ let j = lg + u * {t}u; if (valid && j < hd) {{\n\
             \x20   Q_OUT[out_b + j] = XOUT(scale_rstd(qv[u], rq){wqj}); K_OUT[out_b + j] = XOUT(scale_rstd(kv[u], rk){wkj});\n\
             \x20 }} }}\n}}",
            wqj = wq("j"),
            wkj = wk("j"),
        );
    } else {
        let _ = writeln!(
            s,
            "  var am_q = 0.0; var am_k = 0.0;\n\
             \x20 if (valid) {{ for (var j = lg; j < hd; j += {t}u) {{\n\
             \x20   V_OUT[out_b + j] = QKV[in_v + j]; am_q = max(am_q, abs(XL(QKV[in_q + j]))); am_k = max(am_k, abs(XL(QKV[in_k + j])));\n\
             \x20 }} }}\n\
             \x20 let am = red_max2(lid, lg, am_q, am_k); let eq = rms_exp(am.x, eps_q); let ek = rms_exp(am.y, eps_k);\n\
             \x20 var ss_q = 0.0; var ss_k = 0.0;\n\
             \x20 if (valid) {{ for (var j = lg; j < hd; j += {t}u) {{\n\
             \x20   let sq = ldexp(XL(QKV[in_q + j]), eq); let sk = ldexp(XL(QKV[in_k + j]), ek); ss_q += sq * sq; ss_k += sk * sk;\n\
             \x20 }} }}\n{rstd_tail}"
        );
        if has_rope {
            let _ = writeln!(
                s,
                "  if (valid) {{ for (var k = lg; k < pairs; k += {t}u) {{\n\
                 \x20   let is_w = k >= q_dim; let jj = select(k, k - q_dim, is_w);\n\
                 \x20   let i0 = select(jj, 2u * q_dim + jj, is_w); let i1 = i0 + q_dim;\n\
                 \x20   let a0 = scale_rstd(XL(QKV[in_q + i0]), rq){wq0}; let a1 = scale_rstd(XL(QKV[in_q + i1]), rq){wq1};\n\
                 \x20   let b0 = scale_rstd(XL(QKV[in_k + i0]), rk){wk0}; let b1 = scale_rstd(XL(QKV[in_k + i1]), rk){wk1};\n\
                 \x20   let c = select(TL(COS_H[yi * q_dim + jj]), TL(COS_W[xi * q_dim + jj]), is_w);\n\
                 \x20   let sn = select(TL(SIN_H[yi * q_dim + jj]), TL(SIN_W[xi * q_dim + jj]), is_w);\n\
                 \x20   Q_OUT[out_b + i0] = XOUT(a0 * c - a1 * sn); Q_OUT[out_b + i1] = XOUT(a0 * sn + a1 * c);\n\
                 \x20   K_OUT[out_b + i0] = XOUT(b0 * c - b1 * sn); K_OUT[out_b + i1] = XOUT(b0 * sn + b1 * c);\n\
                 \x20 }} }}\n}}",
                wq0 = wq("i0"),
                wq1 = wq("i1"),
                wk0 = wk("i0"),
                wk1 = wk("i1"),
            );
        } else {
            let _ = writeln!(
                s,
                "  if (valid) {{ for (var j = lg; j < hd; j += {t}u) {{\n\
                 \x20   Q_OUT[out_b + j] = XOUT(scale_rstd(XL(QKV[in_q + j]), rq){wqj});\n\
                 \x20   K_OUT[out_b + j] = XOUT(scale_rstd(XL(QKV[in_k + j]), rk){wkj});\n\
                 \x20 }} }}\n}}",
                wqj = wq("j"),
                wkj = wk("j"),
            );
        }
    }
    s
}

fn gen_qkv_bwd_dx(spec: &Spec, has_rope: bool) -> String {
    let t = clamp_t(spec);
    let (has_norm, has_wq, has_wk) =
        (spec.get_bool("HAS_QK_NORM"), spec.get_bool("HAS_WQ"), spec.get_bool("HAS_WK"));
    let (has_dq, has_dk, has_dv) =
        (spec.get_bool("HAS_DQ"), spec.get_bool("HAS_DK"), spec.get_bool("HAS_DV"));
    let items_per_wg = 256 / t;

    let mut s = String::with_capacity(4096);
    emit_qkv_prelude(&mut s, spec, has_rope, true, has_norm && (has_dq || has_dk), t);

    let mut reads = vec![
        ("QKV", "XE"),
        ("DQ", "XE"),
        ("DK", "XE"),
        ("DV", "XE"),
        ("RSTD_QK", "f32"),
        ("WQ", "WQE"),
        ("WK", "WKE"),
    ];
    if has_rope {
        reads.extend([("COS_H", "TE"), ("SIN_H", "TE"), ("COS_W", "TE"), ("SIN_W", "TE")]);
    }
    emit_binds(&mut s, &reads, &[("D_QKV", "XE")]);

    let _ = writeln!(
        s,
        "@compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let total_items = pu(0u); let n = pu(1u); let heads = pu(2u); let hd = pu(3u);\n\
         \x20 let grid_w = pu(4u); let q_dim = hd / 4u; let inv_hd = 1.0 / f32(hd);\n\
         \x20 let grp = lid / {t}u; let lg = lid - grp * {t}u;\n\
         \x20 let item = (wid.y * nwg.x + wid.x) * {items_per_wg}u + grp; let valid = item < total_items;\n\
         \x20 let bn = select(0u, item / heads, valid); let hi = select(0u, item - bn * heads, valid);\n\
         \x20 let bi = bn / n; let ni = bn - bi * n; let d_tot = heads * hd;\n\
         \x20 let qkv_q = bn * (3u * d_tot) + hi * hd; let qkv_k = qkv_q + d_tot; let qkv_v = qkv_k + d_tot;\n\
         \x20 let g_row = (bi * heads + hi) * n + ni; let g_b = g_row * hd;"
    );
    if has_norm {
        let _ = writeln!(
            s,
            "  var rq = 1.0; var rk = 1.0;\n  if (valid) {{ rq = RSTD_QK[g_row]; rk = RSTD_QK[total_items + g_row]; }}"
        );
    }
    if has_rope {
        let _ = writeln!(s, "  let yi = ni / grid_w; let xi = ni - yi * grid_w; let pairs = 2u * q_dim;");
    }
    let v_val = if has_dv { "DV[g_b + j]" } else { "XE(0.0)" };
    let _ = writeln!(
        s,
        "  if (valid) {{ for (var j = lg; j < hd; j += {t}u) {{ D_QKV[qkv_v + j] = {v_val}; }} }}"
    );
    for (on, qb) in [(has_dq, "qkv_q"), (has_dk, "qkv_k")] {
        if !on {
            let _ = writeln!(
                s,
                "  if (valid) {{ for (var j = lg; j < hd; j += {t}u) {{ D_QKV[{qb} + j] = XE(0.0); }} }}"
            );
        }
    }
    if !has_dq && !has_dk {
        s.push_str("}\n");
        return s;
    }

    let wq = |i: &str| if has_wq { format!(" * WQL(WQ[{i}])") } else { String::new() };
    let wk = |i: &str| if has_wk { format!(" * WKL(WK[{i}])") } else { String::new() };
    let parts = [
        (has_dq, "DQ", "qkv_q", "rq", "mq", "dot_q", wq("i0"), wq("i1"), wq("j")),
        (has_dk, "DK", "qkv_k", "rk", "mk", "dot_k", wk("i0"), wk("i1"), wk("j")),
    ];

    if has_norm {
        let _ = writeln!(s, "  var dot_q = 0.0; var dot_k = 0.0;");
        if has_rope {
            let _ = writeln!(
                s,
                "  if (valid) {{ for (var k = lg; k < pairs; k += {t}u) {{\n\
                 \x20   let is_w = k >= q_dim; let jj = select(k, k - q_dim, is_w);\n\
                 \x20   let i0 = select(jj, 2u * q_dim + jj, is_w); let i1 = i0 + q_dim;\n\
                 \x20   let c = select(TL(COS_H[yi * q_dim + jj]), TL(COS_W[xi * q_dim + jj]), is_w);\n\
                 \x20   let sn = select(TL(SIN_H[yi * q_dim + jj]), TL(SIN_W[xi * q_dim + jj]), is_w);"
            );
            for (on, gb, qb, r, _, dot, w0, w1, _) in &parts {
                if *on {
                    let _ = writeln!(
                        s,
                        "    {{ let g0 = XL({gb}[g_b + i0]); let g1 = XL({gb}[g_b + i1]);\n\
                         \x20     {dot} += ((g0 * c + g1 * sn){w0}) * scale_rstd(XL(QKV[{qb} + i0]), {r}) \
                         + ((-g0 * sn + g1 * c){w1}) * scale_rstd(XL(QKV[{qb} + i1]), {r}); }}"
                    );
                }
            }
            let _ = writeln!(s, "  }} }}");
        } else {
            let _ = writeln!(s, "  if (valid) {{ for (var j = lg; j < hd; j += {t}u) {{");
            for (on, gb, qb, r, _, dot, _, _, wj) in &parts {
                if *on {
                    let _ = writeln!(
                        s,
                        "    {dot} += (XL({gb}[g_b + j]){wj}) * scale_rstd(XL(QKV[{qb} + j]), {r});"
                    );
                }
            }
            let _ = writeln!(s, "  }} }}");
        }
        let _ = writeln!(
            s,
            "  let dots = red_sum2(lid, lg, dot_q, dot_k); let mq = dots.x * inv_hd; let mk = dots.y * inv_hd;"
        );
    }

    if has_rope {
        let _ = writeln!(
            s,
            "  if (valid) {{ for (var k = lg; k < pairs; k += {t}u) {{\n\
             \x20   let is_w = k >= q_dim; let jj = select(k, k - q_dim, is_w);\n\
             \x20   let i0 = select(jj, 2u * q_dim + jj, is_w); let i1 = i0 + q_dim;\n\
             \x20   let c = select(TL(COS_H[yi * q_dim + jj]), TL(COS_W[xi * q_dim + jj]), is_w);\n\
             \x20   let sn = select(TL(SIN_H[yi * q_dim + jj]), TL(SIN_W[xi * q_dim + jj]), is_w);"
        );
        for (on, gb, qb, r, m, _, w0, w1, _) in &parts {
            if !on {
                continue;
            }
            let _ = writeln!(
                s,
                "    {{ let g0 = XL({gb}[g_b + i0]); let g1 = XL({gb}[g_b + i1]); var u0 = g0 * c + g1 * sn; var u1 = -g0 * sn + g1 * c;"
            );
            if has_norm {
                let _ = writeln!(
                    s,
                    "      u0 = scale_rstd(u0{w0} - scale_rstd(XL(QKV[{qb} + i0]), {r}) * {m}, {r});\n\
                     \x20     u1 = scale_rstd(u1{w1} - scale_rstd(XL(QKV[{qb} + i1]), {r}) * {m}, {r});"
                );
            }
            let _ = writeln!(s, "      D_QKV[{qb} + i0] = XOUT(u0); D_QKV[{qb} + i1] = XOUT(u1); }}");
        }
        let _ = writeln!(s, "  }} }}");
    } else {
        let _ = writeln!(s, "  if (valid) {{ for (var j = lg; j < hd; j += {t}u) {{");
        for (on, gb, qb, r, m, _, _, _, wj) in &parts {
            if !on {
                continue;
            }
            if has_norm {
                let _ = writeln!(
                    s,
                    "    D_QKV[{qb} + j] = XOUT(scale_rstd(XL({gb}[g_b + j]){wj} - scale_rstd(XL(QKV[{qb} + j]), {r}) * {m}, {r}));"
                );
            } else {
                let _ = writeln!(s, "    D_QKV[{qb} + j] = {gb}[g_b + j];");
            }
        }
        let _ = writeln!(s, "  }} }}");
    }
    s.push_str("}\n");
    s
}

fn gen_qkv_bwd_dw(spec: &Spec, has_rope: bool) -> String {
    let (x_f16, t_f16) = (spec.is_f16() && spec.get_bool("X_F16"), spec.is_f16() && spec.get_bool("T_F16"));
    let (need_wq, need_wk) = (spec.get_bool("NEED_WQ"), spec.get_bool("NEED_WK"));

    let mut s = String::with_capacity(2048);
    s.push_str(scalar_x_prelude(x_f16));
    if has_rope {
        s.push_str(&scalar_read_ty("TE", "TL", t_f16));
    }
    s.push_str(QKV_COMMON);
    let mut reads = vec![("QKV", "XE"), ("DQ", "XE"), ("DK", "XE"), ("RSTD_QK", "f32")];
    if has_rope {
        reads.extend([("COS_H", "TE"), ("SIN_H", "TE"), ("COS_W", "TE"), ("SIN_W", "TE")]);
    }
    emit_binds(&mut s, &reads, &[("DW_Q", "f32"), ("DW_K", "f32")]);

    let _ = writeln!(
        s,
        "var<workgroup> sh_q: array<f32, 256>;\nvar<workgroup> sh_k: array<f32, 256>;\n\
         @compute @workgroup_size(32, 8, 1)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
         \x20 let outer = pu(0u); let n = pu(1u); let heads = pu(2u); let hd = pu(3u);\n\
         \x20 let chunk = pu(4u); let grid_w = pu(5u); let q_dim = hd / 4u;\n\
         \x20 let j = wid.x * 32u + lid.x; let split = wid.y;\n\
         \x20 let o_beg = split * chunk; let o_end = min(outer, o_beg + chunk); let d_tot = heads * hd;\n\
         \x20 var aq = 0.0; var ak = 0.0;"
    );
    if has_rope {
        let _ = writeln!(
            s,
            "  let quarter = j / max(q_dim, 1u); let jj = j - quarter * q_dim;\n\
             \x20 let is_w = quarter >= 2u; let is_odd = (quarter & 1u) != 0u; let pj = select(j + q_dim, j - q_dim, is_odd);"
        );
    }
    let _ = writeln!(
        s,
        "  if (j < hd) {{ for (var o = o_beg + lid.y; o < o_end; o += 8u) {{\n\
         \x20   let bh = o / n; let ni = o - bh * n; let bi = bh / heads; let hi = bh - bi * heads;\n\
         \x20   let qkv_q = (bi * n + ni) * (3u * d_tot) + hi * hd + j; let g_b = o * hd;"
    );
    if has_rope {
        let _ = writeln!(
            s,
            "    let yi = ni / grid_w; let xi = ni - yi * grid_w;\n\
             \x20   let c = select(TL(COS_H[yi * q_dim + jj]), TL(COS_W[xi * q_dim + jj]), is_w);\n\
             \x20   let sn = select(TL(SIN_H[yi * q_dim + jj]), TL(SIN_W[xi * q_dim + jj]), is_w);"
        );
    }
    for (on, acc, gb, qoff, roff) in
        [(need_wq, "aq", "DQ", "qkv_q", "o"), (need_wk, "ak", "DK", "qkv_q + d_tot", "outer + o")]
    {
        if !on {
            continue;
        }
        let g = if has_rope {
            format!(
                "let gs = XL({gb}[g_b + j]); let gp = XL({gb}[g_b + pj]); let gu = select(gs * c + gp * sn, -gp * sn + gs * c, is_odd);"
            )
        } else {
            format!("let gu = XL({gb}[g_b + j]);")
        };
        let _ = writeln!(s, "    {{ {g} {acc} += gu * scale_rstd(XL(QKV[{qoff}]), RSTD_QK[{roff}]); }}");
    }
    let sum8 = |sh: &str| {
        format!(
            "(({sh}[lid.x] + {sh}[32u + lid.x]) + ({sh}[64u + lid.x] + {sh}[96u + lid.x])) \
             + (({sh}[128u + lid.x] + {sh}[160u + lid.x]) + ({sh}[192u + lid.x] + {sh}[224u + lid.x]))"
        )
    };
    let _ = writeln!(
        s,
        "  }} }}\n  let sl = lid.y * 32u + lid.x; sh_q[sl] = aq; sh_k[sl] = ak; workgroupBarrier();\n  if (lid.y == 0u && j < hd) {{"
    );
    if need_wq {
        let _ = writeln!(s, "    DW_Q[split * hd + j] = {};", sum8("sh_q"));
    }
    if need_wk {
        let _ = writeln!(s, "    DW_K[split * hd + j] = {};", sum8("sh_k"));
    }
    let _ = writeln!(s, "  }}\n}}");
    s
}

use Access::{Read as R, ReadWrite as RW};

pub(super) static QKV_FWD: KernelDef = KernelDef {
    name: "qkv_norm_fwd",
    storage: &[R, R, R, RW, RW, RW],
    source: Source::Generated(|s| gen_qkv_fwd(s, false, false)),
};
pub(super) static QKV_FWD_RSTD: KernelDef = KernelDef {
    name: "qkv_norm_fwd_rstd",
    storage: &[R, R, R, RW, RW, RW, RW],
    source: Source::Generated(|s| gen_qkv_fwd(s, false, true)),
};
pub(super) static QKV_ROPE_FWD: KernelDef = KernelDef {
    name: "qkv_norm_rope2d_fwd",
    storage: &[R, R, R, R, R, R, R, RW, RW, RW],
    source: Source::Generated(|s| gen_qkv_fwd(s, true, false)),
};
pub(super) static QKV_ROPE_FWD_RSTD: KernelDef = KernelDef {
    name: "qkv_norm_rope2d_fwd_rstd",
    storage: &[R, R, R, R, R, R, R, RW, RW, RW, RW],
    source: Source::Generated(|s| gen_qkv_fwd(s, true, true)),
};
pub(super) static QKV_BWD_DX: KernelDef = KernelDef {
    name: "qkv_norm_bwd_dx",
    storage: &[R, R, R, R, R, R, R, RW],
    source: Source::Generated(|s| gen_qkv_bwd_dx(s, false)),
};
pub(super) static QKV_ROPE_BWD_DX: KernelDef = KernelDef {
    name: "qkv_norm_rope2d_bwd_dx",
    storage: &[R, R, R, R, R, R, R, R, R, R, R, RW],
    source: Source::Generated(|s| gen_qkv_bwd_dx(s, true)),
};
pub(super) static QKV_BWD_DW: KernelDef = KernelDef {
    name: "qkv_norm_bwd_dw",
    storage: &[R, R, R, R, RW, RW],
    source: Source::Generated(|s| gen_qkv_bwd_dw(s, false)),
};
pub(super) static QKV_ROPE_BWD_DW: KernelDef = KernelDef {
    name: "qkv_norm_rope2d_bwd_dw",
    storage: &[R, R, R, R, R, R, R, R, RW, RW],
    source: Source::Generated(|s| gen_qkv_bwd_dw(s, true)),
};

pub(super) static QKV_DEFS: &[&KernelDef; 8] = &[
    &QKV_FWD,
    &QKV_FWD_RSTD,
    &QKV_ROPE_FWD,
    &QKV_ROPE_FWD_RSTD,
    &QKV_BWD_DX,
    &QKV_ROPE_BWD_DX,
    &QKV_BWD_DW,
    &QKV_ROPE_BWD_DW,
];
