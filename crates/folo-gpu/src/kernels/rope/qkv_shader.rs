//! WGSL shader generators and `KernelDef`s for fused QKV split + QK-RMSNorm + 2-D RoPE.

use std::fmt::Write as _;

use crate::kernels::{WGSL_MAIN_1D, emit_binds, scalar_io, wgsl_sh_decls, wgsl_sum8_col};
use crate::pipeline::{Access, KernelDef, Spec};

const ROPE_PAIR_IDX: &str = "let is_w = k >= q_dim; let jj = select(k, k - q_dim, is_w); let i0 = select(jj, 2u * q_dim + jj, is_w); let i1 = i0 + q_dim;";
const ROPE_TRIG: &str = "let c = select(TL(COS_H[yi * q_dim + jj]), TL(COS_W[xi * q_dim + jj]), is_w); let sn = select(TL(SIN_H[yi * q_dim + jj]), TL(SIN_W[xi * q_dim + jj]), is_w);";
const ROPE_ROT_STORE: &str = "\
Q_OUT[out_b + i0] = XOUT(a0 * c - a1 * sn); Q_OUT[out_b + i1] = XOUT(a0 * sn + a1 * c);\n\
    K_OUT[out_b + i0] = XOUT(b0 * c - b1 * sn); K_OUT[out_b + i1] = XOUT(b0 * sn + b1 * c);";
const RMS_EXP_HDR: &str = "let am = red_max2(lid, lg, am_q, am_k); let eq = rms_exp(am.x, eps_q); let ek = rms_exp(am.y, eps_k);\n  var ss_q = 0.0; var ss_k = 0.0;";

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
        s.push_str(&wgsl_sh_decls(&["sh_a", "sh_b"], "f32", 256));
        for (name, is_max) in [("red_max2", true), ("red_sum2", false)] {
            let op = |v: &str| {
                if is_max {
                    format!("{v}[lid] = max({v}[lid], {v}[lid + st]);")
                } else {
                    format!("{v}[lid] += {v}[lid + st];")
                }
            };
            let _ = writeln!(
                s,
                "fn {name}(lid: u32, lg: u32, a0: f32, b0: f32) -> vec2<f32> {{\n\
                 \x20 let base = lid - lg; sh_a[lid] = a0; sh_b[lid] = b0; workgroupBarrier();\n\
                 \x20 for (var st = {}u; st > 0u; st >>= 1u) {{ if (lg < st) {{ {} {} }} workgroupBarrier(); }}\n\
                 \x20 let res = vec2<f32>(sh_a[base], sh_b[base]); workgroupBarrier(); return res;\n}}",
                t / 2,
                op("sh_a"),
                op("sh_b"),
            );
        }
    }
}

fn emit_qkv_prelude(s: &mut String, spec: &Spec, has_rope: bool, need_weights: bool, need_red: bool, t: u32) {
    let f16 = spec.is_f16();
    s.push_str(&scalar_io("XE", "XL", Some("XOUT"), f16 && spec.get_bool("X_F16")));
    if need_weights {
        s.push_str(&scalar_io("WQE", "WQL", None, f16 && spec.get_bool("WQ_F16")));
        s.push_str(&scalar_io("WKE", "WKL", None, f16 && spec.get_bool("WK_F16")));
    }
    if has_rope {
        s.push_str(&scalar_io("TE", "TL", None, f16 && spec.get_bool("T_F16")));
    }
    s.push_str(QKV_COMMON);
    if need_red {
        emit_reduce2(s, t, spec.is_subgroups() && t <= 32);
    }
}

fn emit_qkv_item_hdr(
    s: &mut String,
    t: u32,
    extra_params: &str,
    (q_var, k_var, v_var, row_var, base_var): (&str, &str, &str, &str, &str),
    has_rope: bool,
) {
    let items_per_wg = 256 / t;
    let _ = writeln!(
        s,
        "{WGSL_MAIN_1D}\
         \x20 let total_items = pu(0u); let n = pu(1u); let heads = pu(2u); let hd = pu(3u);\n\
         \x20 {extra_params}\n\
         \x20 let grp = lid / {t}u; let lg = lid - grp * {t}u;\n\
         \x20 let item = (wid.y * nwg.x + wid.x) * {items_per_wg}u + grp; let valid = item < total_items;\n\
         \x20 let bn = select(0u, item / heads, valid); let hi = select(0u, item - bn * heads, valid);\n\
         \x20 let bi = bn / n; let ni = bn - bi * n; let d_tot = heads * hd;\n\
         \x20 let {q_var} = bn * (3u * d_tot) + hi * hd; let {k_var} = {q_var} + d_tot; let {v_var} = {k_var} + d_tot;\n\
         \x20 let {row_var} = (bi * heads + hi) * n + ni; let {base_var} = {row_var} * hd;"
    );
    if has_rope {
        let _ = writeln!(s, "  let yi = ni / grid_w; let xi = ni - yi * grid_w; let pairs = 2u * q_dim;");
    }
}

fn gen_qkv_fwd(spec: &Spec, has_rope: bool, save_rstd: bool) -> String {
    let t = clamp_t(spec);
    let (has_norm, has_wq, has_wk) =
        (spec.get_bool("HAS_QK_NORM"), spec.get_bool("HAS_WQ"), spec.get_bool("HAS_WK"));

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
    s.push_str(&emit_binds(&reads, &rws));
    emit_qkv_item_hdr(
        &mut s,
        t,
        "let eps_q = pf(4u); let eps_k = pf(5u); let grid_w = pu(6u); let q_dim = hd / 4u;",
        ("in_q", "in_k", "in_v", "out_row", "out_b"),
        has_rope,
    );

    let wq = |i: &str| if has_wq { format!(" * WQL(WQ[{i}])") } else { String::new() };
    let wk = |i: &str| if has_wk { format!(" * WKL(WK[{i}])") } else { String::new() };
    let rstd_tail = format!(
        "  let ss = red_sum2(lid, lg, ss_q, ss_k);\n\
         \x20 let rq = ldexp(inverseSqrt(ss.x / f32(hd) + ldexp(eps_q, 2i * eq)), eq);\n\
         \x20 let rk = ldexp(inverseSqrt(ss.y / f32(hd) + ldexp(eps_k, 2i * ek)), ek);{}",
        if save_rstd {
            "\n  if (valid && lg == 0u) { RSTD_QK[out_row] = rq; RSTD_QK[total_items + out_row] = rk; }"
        } else {
            ""
        }
    );

    if !has_norm {
        if has_rope {
            let _ = writeln!(
                s,
                "  if (valid) {{ for (var k = lg; k < pairs; k += {t}u) {{\n\
                 \x20   {ROPE_PAIR_IDX}\n\
                 \x20   V_OUT[out_b + i0] = QKV[in_v + i0]; V_OUT[out_b + i1] = QKV[in_v + i1];\n\
                 \x20   {ROPE_TRIG}\n\
                 \x20   let a0 = XL(QKV[in_q + i0]); let a1 = XL(QKV[in_q + i1]);\n\
                 \x20   let b0 = XL(QKV[in_k + i0]); let b1 = XL(QKV[in_k + i1]);\n\
                 \x20   {ROPE_ROT_STORE}\n  }} }}\n}}"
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

    let emit_out = |s: &mut String, loop_hdr: &str, (q0, q1, k0, k1): (&str, &str, &str, &str)| {
        if has_rope {
            let _ = writeln!(
                s,
                "{loop_hdr}\n    {ROPE_PAIR_IDX}\n\
                 \x20   let a0 = scale_rstd({q0}, rq){}; let a1 = scale_rstd({q1}, rq){};\n\
                 \x20   let b0 = scale_rstd({k0}, rk){}; let b1 = scale_rstd({k1}, rk){};\n\
                 \x20   {ROPE_TRIG}\n    {ROPE_ROT_STORE}\n  }} }}\n}}",
                wq("i0"),
                wq("i1"),
                wk("i0"),
                wk("i1"),
            );
        } else {
            let _ = writeln!(
                s,
                "{loop_hdr}\n    Q_OUT[out_b + j] = XOUT(scale_rstd({q0}, rq){}); K_OUT[out_b + j] = XOUT(scale_rstd({k0}, rk){});\n  }} }}\n}}",
                wq("j"),
                wk("j"),
            );
        }
    };
    if t <= 32 && has_rope {
        let _ = writeln!(
            s,
            "  var q0 = array<f32, 2>(0.0, 0.0); var q1 = array<f32, 2>(0.0, 0.0);\n\
             \x20 var k0 = array<f32, 2>(0.0, 0.0); var k1 = array<f32, 2>(0.0, 0.0);\n\
             \x20 var am_q = 0.0; var am_k = 0.0;\n\
             \x20 for (var u = 0u; u < 2u; u += 1u) {{ let k = lg + u * {t}u; if (valid && k < pairs) {{\n\
             \x20   {ROPE_PAIR_IDX}\n\
             \x20   V_OUT[out_b + i0] = QKV[in_v + i0]; V_OUT[out_b + i1] = QKV[in_v + i1];\n\
             \x20   let a0 = XL(QKV[in_q + i0]); let a1 = XL(QKV[in_q + i1]);\n\
             \x20   let b0 = XL(QKV[in_k + i0]); let b1 = XL(QKV[in_k + i1]);\n\
             \x20   q0[u] = a0; q1[u] = a1; k0[u] = b0; k1[u] = b1;\n\
             \x20   am_q = max(am_q, max(abs(a0), abs(a1))); am_k = max(am_k, max(abs(b0), abs(b1)));\n\
             \x20 }} }}\n\
             \x20 {RMS_EXP_HDR}\n\
             \x20 for (var u = 0u; u < 2u; u += 1u) {{ if (valid && lg + u * {t}u < pairs) {{\n\
             \x20   let sq0 = ldexp(q0[u], eq); let sq1 = ldexp(q1[u], eq); let sk0 = ldexp(k0[u], ek); let sk1 = ldexp(k1[u], ek);\n\
             \x20   ss_q += sq0 * sq0 + sq1 * sq1; ss_k += sk0 * sk0 + sk1 * sk1;\n\
             \x20 }} }}\n{rstd_tail}"
        );
        emit_out(
            &mut s,
            &format!(
                "  for (var u = 0u; u < 2u; u += 1u) {{ let k = lg + u * {t}u; if (valid && k < pairs) {{"
            ),
            ("q0[u]", "q1[u]", "k0[u]", "k1[u]"),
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
             \x20 {RMS_EXP_HDR}\n\
             \x20 for (var u = 0u; u < 4u; u += 1u) {{ if (valid && lg + u * {t}u < hd) {{\n\
             \x20   let sq = ldexp(qv[u], eq); let sk = ldexp(kv[u], ek); ss_q += sq * sq; ss_k += sk * sk;\n\
             \x20 }} }}\n{rstd_tail}"
        );
        emit_out(
            &mut s,
            &format!("  for (var u = 0u; u < 4u; u += 1u) {{ let j = lg + u * {t}u; if (valid && j < hd) {{"),
            ("qv[u]", "", "kv[u]", ""),
        );
    } else {
        let _ = writeln!(
            s,
            "  var am_q = 0.0; var am_k = 0.0;\n\
             \x20 if (valid) {{ for (var j = lg; j < hd; j += {t}u) {{\n\
             \x20   V_OUT[out_b + j] = QKV[in_v + j]; am_q = max(am_q, abs(XL(QKV[in_q + j]))); am_k = max(am_k, abs(XL(QKV[in_k + j])));\n\
             \x20 }} }}\n\
             \x20 {RMS_EXP_HDR}\n\
             \x20 if (valid) {{ for (var j = lg; j < hd; j += {t}u) {{\n\
             \x20   let sq = ldexp(XL(QKV[in_q + j]), eq); let sk = ldexp(XL(QKV[in_k + j]), ek); ss_q += sq * sq; ss_k += sk * sk;\n\
             \x20 }} }}\n{rstd_tail}"
        );
        let hdr = if has_rope {
            format!("  if (valid) {{ for (var k = lg; k < pairs; k += {t}u) {{")
        } else {
            format!("  if (valid) {{ for (var j = lg; j < hd; j += {t}u) {{")
        };
        emit_out(
            &mut s,
            &hdr,
            if has_rope {
                ("XL(QKV[in_q + i0])", "XL(QKV[in_q + i1])", "XL(QKV[in_k + i0])", "XL(QKV[in_k + i1])")
            } else {
                ("XL(QKV[in_q + j])", "", "XL(QKV[in_k + j])", "")
            },
        );
    }
    s
}

fn gen_qkv_bwd_dx(spec: &Spec, has_rope: bool) -> String {
    let t = clamp_t(spec);
    let (has_norm, has_wq, has_wk) =
        (spec.get_bool("HAS_QK_NORM"), spec.get_bool("HAS_WQ"), spec.get_bool("HAS_WK"));
    let (has_dq, has_dk, has_dv) =
        (spec.get_bool("HAS_DQ"), spec.get_bool("HAS_DK"), spec.get_bool("HAS_DV"));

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
    s.push_str(&emit_binds(&reads, &[("D_QKV", "XE")]));
    emit_qkv_item_hdr(
        &mut s,
        t,
        "let grid_w = pu(4u); let q_dim = hd / 4u; let inv_hd = 1.0 / f32(hd);",
        ("qkv_q", "qkv_k", "qkv_v", "g_row", "g_b"),
        has_rope,
    );
    if has_norm {
        let _ = writeln!(
            s,
            "  var rq = 1.0; var rk = 1.0;\n  if (valid) {{ rq = RSTD_QK[g_row]; rk = RSTD_QK[total_items + g_row]; }}"
        );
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

    let emit_pass = |s: &mut String, dot_pass: bool| {
        let hdr = if has_rope {
            format!(
                "  if (valid) {{ for (var k = lg; k < pairs; k += {t}u) {{\n    {ROPE_PAIR_IDX}\n    {ROPE_TRIG}"
            )
        } else {
            format!("  if (valid) {{ for (var j = lg; j < hd; j += {t}u) {{")
        };
        let _ = writeln!(s, "{hdr}");
        for (on, gb, qb, r, m, dot, w0, w1, wj) in &parts {
            if !*on {
                continue;
            }
            match (dot_pass, has_rope) {
                (true, true) => {
                    let _ = writeln!(
                        s,
                        "    {{ let g0 = XL({gb}[g_b + i0]); let g1 = XL({gb}[g_b + i1]); {dot} += ((g0 * c + g1 * sn){w0}) * scale_rstd(XL(QKV[{qb} + i0]), {r}) + ((-g0 * sn + g1 * c){w1}) * scale_rstd(XL(QKV[{qb} + i1]), {r}); }}"
                    );
                }
                (true, false) => {
                    let _ = writeln!(
                        s,
                        "    {dot} += (XL({gb}[g_b + j]){wj}) * scale_rstd(XL(QKV[{qb} + j]), {r});"
                    );
                }
                (false, true) => {
                    let norm = if has_norm {
                        format!(
                            " u0 = scale_rstd(u0{w0} - scale_rstd(XL(QKV[{qb} + i0]), {r}) * {m}, {r}); u1 = scale_rstd(u1{w1} - scale_rstd(XL(QKV[{qb} + i1]), {r}) * {m}, {r});"
                        )
                    } else {
                        String::new()
                    };
                    let _ = writeln!(
                        s,
                        "    {{ let g0 = XL({gb}[g_b + i0]); let g1 = XL({gb}[g_b + i1]); var u0 = g0 * c + g1 * sn; var u1 = -g0 * sn + g1 * c;{norm} D_QKV[{qb} + i0] = XOUT(u0); D_QKV[{qb} + i1] = XOUT(u1); }}"
                    );
                }
                (false, false) => {
                    let val = if has_norm {
                        format!(
                            "XOUT(scale_rstd(XL({gb}[g_b + j]){wj} - scale_rstd(XL(QKV[{qb} + j]), {r}) * {m}, {r}))"
                        )
                    } else {
                        format!("{gb}[g_b + j]")
                    };
                    let _ = writeln!(s, "    D_QKV[{qb} + j] = {val};");
                }
            }
        }
        s.push_str("  } }\n");
    };
    if has_norm {
        s.push_str("  var dot_q = 0.0; var dot_k = 0.0;\n");
        emit_pass(&mut s, true);
        s.push_str("  let dots = red_sum2(lid, lg, dot_q, dot_k); let mq = dots.x * inv_hd; let mk = dots.y * inv_hd;\n");
    }
    emit_pass(&mut s, false);
    s.push_str("}\n");
    s
}

fn gen_qkv_bwd_dw(spec: &Spec, has_rope: bool) -> String {
    let (need_wq, need_wk) = (spec.get_bool("NEED_WQ"), spec.get_bool("NEED_WK"));
    let mut s = String::with_capacity(2048);
    emit_qkv_prelude(&mut s, spec, has_rope, false, false, 0);
    let mut reads = vec![("QKV", "XE"), ("DQ", "XE"), ("DK", "XE"), ("RSTD_QK", "f32")];
    if has_rope {
        reads.extend([("COS_H", "TE"), ("SIN_H", "TE"), ("COS_W", "TE"), ("SIN_W", "TE")]);
    }
    s.push_str(&emit_binds(&reads, &[("DW_Q", "f32"), ("DW_K", "f32")]));
    s.push_str(&wgsl_sh_decls(&["sh_q", "sh_k"], "f32", 256));
    let _ = writeln!(
        s,
        "@compute @workgroup_size(32, 8, 1)\n\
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
        let _ = writeln!(s, "    let yi = ni / grid_w; let xi = ni - yi * grid_w;\n    {ROPE_TRIG}");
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
    let _ = writeln!(
        s,
        "  }} }}\n  let sl = lid.y * 32u + lid.x; sh_q[sl] = aq; sh_k[sl] = ak; workgroupBarrier();\n  if (lid.y == 0u && j < hd) {{"
    );
    if need_wq {
        let _ = writeln!(s, "    DW_Q[split * hd + j] = {};", wgsl_sum8_col("sh_q"));
    }
    if need_wk {
        let _ = writeln!(s, "    DW_K[split * hd + j] = {};", wgsl_sum8_col("sh_k"));
    }
    let _ = writeln!(s, "  }}\n}}");
    s
}

use Access::{Read as R, ReadWrite as RW};

pub(super) static QKV_FWD: KernelDef =
    KernelDef::generated("qkv_norm_fwd", &[R, R, R, RW, RW, RW], |s| gen_qkv_fwd(s, false, false));
pub(super) static QKV_FWD_RSTD: KernelDef =
    KernelDef::generated("qkv_norm_fwd_rstd", &[R, R, R, RW, RW, RW, RW], |s| gen_qkv_fwd(s, false, true));
pub(super) static QKV_ROPE_FWD: KernelDef =
    KernelDef::generated("qkv_norm_rope2d_fwd", &[R, R, R, R, R, R, R, RW, RW, RW], |s| {
        gen_qkv_fwd(s, true, false)
    });
pub(super) static QKV_ROPE_FWD_RSTD: KernelDef =
    KernelDef::generated("qkv_norm_rope2d_fwd_rstd", &[R, R, R, R, R, R, R, RW, RW, RW, RW], |s| {
        gen_qkv_fwd(s, true, true)
    });
pub(super) static QKV_BWD_DX: KernelDef =
    KernelDef::generated("qkv_norm_bwd_dx", &[R, R, R, R, R, R, R, RW], |s| gen_qkv_bwd_dx(s, false));
pub(super) static QKV_ROPE_BWD_DX: KernelDef =
    KernelDef::generated("qkv_norm_rope2d_bwd_dx", &[R, R, R, R, R, R, R, R, R, R, R, RW], |s| {
        gen_qkv_bwd_dx(s, true)
    });
pub(super) static QKV_BWD_DW: KernelDef =
    KernelDef::generated("qkv_norm_bwd_dw", &[R, R, R, R, RW, RW], |s| gen_qkv_bwd_dw(s, false));
pub(super) static QKV_ROPE_BWD_DW: KernelDef =
    KernelDef::generated("qkv_norm_rope2d_bwd_dw", &[R, R, R, R, R, R, R, R, RW, RW], |s| {
        gen_qkv_bwd_dw(s, true)
    });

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
