//! Fused native `F32`/`F16` 2-D spatial RoPE (`rope2d`) and fused QKV split + optional per-head QK-RMSNorm +
//! optional 2-D spatial RoPE (`qkv_qk_norm_rope2d_fwd` / `qkv_qk_norm_rope2d_bwd`).

use std::fmt::Write as _;

use super::layer_norm::{check_storage_buf, check_u32_span};
use super::{check_buf, prod, reduce, use_subgroups, vec_prelude, vec_prelude_f16};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

/// Optional 2-D spatial RoPE buffers and grid shape for fused QKV kernels.
pub struct Rope2dBufs<'a> {
    pub cos_h: &'a wgpu::Buffer,
    pub sin_h: &'a wgpu::Buffer,
    pub cos_w: &'a wgpu::Buffer,
    pub sin_w: &'a wgpu::Buffer,
    pub grid_h: usize,
    pub grid_w: usize,
    pub dtype: DType,
}

/// Shape and normalisation parameters for [`qkv_qk_norm_rope2d_fwd`] and [`qkv_qk_norm_rope2d_bwd`].
#[derive(Clone, Copy, Debug)]
pub struct QkvNormRopeConfig {
    pub b: usize,
    pub n: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub qk_norm: bool,
    pub eps_q: f32,
    pub eps_k: f32,
    pub x_dtype: DType,
    pub wq_dtype: Option<DType>,
    pub wk_dtype: Option<DType>,
}

/// Optional gradient input buffers `(dQ, dK, dV)` for [`qkv_qk_norm_rope2d_bwd`].
pub struct QkvGradIn<'a> {
    pub dq: Option<&'a wgpu::Buffer>,
    pub dk: Option<&'a wgpu::Buffer>,
    pub dv: Option<&'a wgpu::Buffer>,
}

/// Optional gradient output buffers `(dQKV, dW_Q, dW_K)` for [`qkv_qk_norm_rope2d_bwd`].
pub struct QkvGradOut<'a> {
    pub dqkv: Option<&'a wgpu::Buffer>,
    pub dw_q: Option<&'a wgpu::Buffer>,
    pub dw_k: Option<&'a wgpu::Buffer>,
}

fn table_prelude(f16: bool, vec: bool) -> &'static str {
    match (f16, vec) {
        (false, true) => "alias TE = vec4<f32>;\nfn TV4(x: TE) -> vec4<f32> { return x; }\n",
        (false, false) => "alias TE = f32;\nfn TV4(x: TE) -> vec4<f32> { return vec4<f32>(x); }\n",
        (true, true) => "alias TE = vec4<f16>;\nfn TV4(x: TE) -> vec4<f32> { return vec4<f32>(x); }\n",
        (true, false) => "alias TE = f16;\nfn TV4(x: TE) -> vec4<f32> { return vec4<f32>(f32(x)); }\n",
    }
}

fn gen_rope2d(spec: &Spec) -> String {
    let vec = spec.get_bool("VEC4");
    let (x_f16, t_f16) = (spec.is_f16() && spec.get_bool("X_F16"), spec.is_f16() && spec.get_bool("T_F16"));
    let x_pre = if x_f16 { vec_prelude_f16(vec) } else { vec_prelude(vec) };
    format!("{x_pre}{}{}", table_prelude(t_f16, vec), include_str!("../shaders/rope2d.wgsl"))
}

fn scalar_read_ty(alias: &str, load: &str, f16: bool) -> String {
    let (ty, expr) = if f16 { ("f16", "f32(x)") } else { ("f32", "x") };
    format!("alias {alias} = {ty};\nfn {load}(x: {alias}) -> f32 {{ return {expr}; }}\n")
}

fn scalar_x_prelude(f16: bool) -> &'static str {
    if f16 {
        "alias XE = f16;\nfn XL(x: XE) -> f32 { return f32(x); }\n\
         fn XOUT(x: f32) -> XE {\n\
           let b = bitcast<u32>(x); let a = b & 0x7fffffffu;\n\
           let inf = bitcast<f32>((b & 0x80000000u) | 0x7f800000u);\n\
           let fin = clamp(x, -65504.0, 65504.0);\n\
           return f16(select(select(fin, inf, a >= 0x477ff000u), x, a > 0x7f800000u));\n\
         }\n"
    } else {
        "alias XE = f32;\nfn XL(x: XE) -> f32 { return x; }\nfn XOUT(x: f32) -> XE { return x; }\n"
    }
}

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

static ROPE2D: KernelDef =
    KernelDef { name: "rope2d", storage: &[R, R, R, R, R, RW], source: Source::Generated(gen_rope2d) };
static QKV_FWD: KernelDef = KernelDef {
    name: "qkv_norm_fwd",
    storage: &[R, R, R, RW, RW, RW],
    source: Source::Generated(|s| gen_qkv_fwd(s, false, false)),
};
static QKV_FWD_RSTD: KernelDef = KernelDef {
    name: "qkv_norm_fwd_rstd",
    storage: &[R, R, R, RW, RW, RW, RW],
    source: Source::Generated(|s| gen_qkv_fwd(s, false, true)),
};
static QKV_ROPE_FWD: KernelDef = KernelDef {
    name: "qkv_norm_rope2d_fwd",
    storage: &[R, R, R, R, R, R, R, RW, RW, RW],
    source: Source::Generated(|s| gen_qkv_fwd(s, true, false)),
};
static QKV_ROPE_FWD_RSTD: KernelDef = KernelDef {
    name: "qkv_norm_rope2d_fwd_rstd",
    storage: &[R, R, R, R, R, R, R, RW, RW, RW, RW],
    source: Source::Generated(|s| gen_qkv_fwd(s, true, true)),
};
static QKV_BWD_DX: KernelDef = KernelDef {
    name: "qkv_norm_bwd_dx",
    storage: &[R, R, R, R, R, R, R, RW],
    source: Source::Generated(|s| gen_qkv_bwd_dx(s, false)),
};
static QKV_ROPE_BWD_DX: KernelDef = KernelDef {
    name: "qkv_norm_rope2d_bwd_dx",
    storage: &[R, R, R, R, R, R, R, R, R, R, R, RW],
    source: Source::Generated(|s| gen_qkv_bwd_dx(s, true)),
};
static QKV_BWD_DW: KernelDef = KernelDef {
    name: "qkv_norm_bwd_dw",
    storage: &[R, R, R, R, RW, RW],
    source: Source::Generated(|s| gen_qkv_bwd_dw(s, false)),
};
static QKV_ROPE_BWD_DW: KernelDef = KernelDef {
    name: "qkv_norm_rope2d_bwd_dw",
    storage: &[R, R, R, R, R, R, R, R, RW, RW],
    source: Source::Generated(|s| gen_qkv_bwd_dw(s, true)),
};

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[
    &ROPE2D,
    &QKV_FWD,
    &QKV_FWD_RSTD,
    &QKV_ROPE_FWD,
    &QKV_ROPE_FWD_RSTD,
    &QKV_BWD_DX,
    &QKV_ROPE_BWD_DX,
    &QKV_BWD_DW,
    &QKV_ROPE_BWD_DW,
];

fn pick_t(head_dim: usize) -> u32 {
    if head_dim <= 32 {
        8
    } else if head_dim <= 64 {
        16
    } else if head_dim <= 128 {
        32
    } else {
        256
    }
}

fn check_rope_bufs(
    ctx: &GpuContext,
    rope: &Rope2dBufs<'_>,
    n: usize,
    hd: usize,
    op: &'static str,
) -> Result<()> {
    check_dtype(ctx, rope.dtype, op)?;
    if hd < 4 || !hd.is_multiple_of(4) || rope.grid_h.checked_mul(rope.grid_w) != Some(n) {
        return Err(GpuError::Shape(format!(
            "{op}: invalid rope2d grid {}x{} for n={n}, hd={hd}",
            rope.grid_h, rope.grid_w
        )));
    }
    let q = hd / 4;
    let (he, we) = (prod(&[rope.grid_h, q])?, prod(&[rope.grid_w, q])?);
    for (b, elems) in [(rope.cos_h, he), (rope.sin_h, he), (rope.cos_w, we), (rope.sin_w, we)] {
        check_storage_buf(b, elems, rope.dtype, op)?;
    }
    check_u32_span(he, op)?;
    check_u32_span(we, op)
}

/// Fused 2-D spatial RoPE over dense `x` (`[bh, h, w, 4 * q]`) with tables `cos_h`/`sin_h` (`[h, q]`) and
/// `cos_w`/`sin_w` (`[w, q]`), writing dense `y` (`[bh, h, w, 4 * q]`).
#[allow(clippy::too_many_arguments)]
pub fn rope2d(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    cos_h: &wgpu::Buffer,
    sin_h: &wgpu::Buffer,
    cos_w: &wgpu::Buffer,
    sin_w: &wgpu::Buffer,
    y: &wgpu::Buffer,
    bh: usize,
    h: usize,
    w: usize,
    q: usize,
    x_dtype: DType,
    table_dtype: DType,
    inverse: bool,
) -> Result<()> {
    let op = "rope2d";
    check_dtype(ctx, x_dtype, op)?;
    check_dtype(ctx, table_dtype, op)?;
    if ctx.caps().max_storage_buffers < 6 {
        return Err(GpuError::Limit(format!(
            "{op}: requires 6 storage buffers, adapter supports {}",
            ctx.caps().max_storage_buffers
        )));
    }
    let total_elems = prod(&[bh, h, w, prod(&[4, q])?])?;
    let (h_elems, w_elems) = (prod(&[h, q])?, prod(&[w, q])?);
    check_storage_buf(x, total_elems, x_dtype, op)?;
    check_storage_buf(cos_h, h_elems, table_dtype, op)?;
    check_storage_buf(sin_h, h_elems, table_dtype, op)?;
    check_storage_buf(cos_w, w_elems, table_dtype, op)?;
    check_storage_buf(sin_w, w_elems, table_dtype, op)?;
    check_storage_buf(y, total_elems, x_dtype, op)?;
    if total_elems == 0 {
        return Ok(());
    }
    let vec4 = q.is_multiple_of(4);
    let units_q = if vec4 { q / 4 } else { q };
    let total_units = prod(&[bh, h, w, units_q])?;
    check_u32_span(prod(&[total_units, 4])?, op)?;
    check_u32_span(prod(&[h, units_q])?, op)?;
    check_u32_span(prod(&[w, units_q])?, op)?;

    let (x_f16, t_f16) = (x_dtype == DType::F16, table_dtype == DType::F16);
    let spec = Spec::new().bool("VEC4", vec4).bool("X_F16", x_f16).bool("T_F16", t_f16).f16(x_f16 || t_f16);
    let k = ctx.kernel(&ROPE2D, spec)?;
    let p = Params::new().uz(total_units)?.uz(units_q)?.uz(h)?.uz(w)?.f(if inverse { -1.0 } else { 1.0 });
    ctx.dispatch(&k, &[x, cos_h, sin_h, cos_w, sin_w, y], &p, ctx.grid_1d(total_units as u64, 256)?)
}

fn check_qkv_common(
    ctx: &GpuContext,
    qkv: &wgpu::Buffer,
    rope: Option<&Rope2dBufs<'_>>,
    cfg: QkvNormRopeConfig,
    op: &'static str,
) -> Result<(usize, usize, usize)> {
    check_dtype(ctx, cfg.x_dtype, op)?;
    for dt in [cfg.wq_dtype, cfg.wk_dtype].into_iter().flatten() {
        check_dtype(ctx, dt, op)?;
    }
    let total_items = prod(&[cfg.b, cfg.n, cfg.heads])?;
    let part_elems = prod(&[total_items, cfg.head_dim])?;
    let qkv_elems = prod(&[part_elems, 3])?;
    check_storage_buf(qkv, qkv_elems, cfg.x_dtype, op)?;
    if let Some(rp) = rope {
        check_rope_bufs(ctx, rp, cfg.n, cfg.head_dim, op)?;
    }
    Ok((total_items, part_elems, qkv_elems))
}

fn qkv_f16_flags(cfg: QkvNormRopeConfig, rope: Option<&Rope2dBufs<'_>>) -> (bool, bool, bool, bool) {
    (
        cfg.x_dtype == DType::F16,
        cfg.wq_dtype == Some(DType::F16),
        cfg.wk_dtype == Some(DType::F16),
        rope.is_some_and(|r| r.dtype == DType::F16),
    )
}

fn check_buf_limit(ctx: &GpuContext, def: &KernelDef, op: &'static str) -> Result<()> {
    if (ctx.caps().max_storage_buffers as usize) < def.storage.len() {
        return Err(GpuError::Limit(format!("{op}: requires {} storage buffers", def.storage.len())));
    }
    Ok(())
}

/// Fused QKV split + optional QK-RMSNorm + optional 2-D RoPE forward in a single GPU dispatch.
#[allow(clippy::too_many_arguments)]
pub fn qkv_qk_norm_rope2d_fwd(
    ctx: &GpuContext,
    qkv: &wgpu::Buffer,
    w_q: Option<&wgpu::Buffer>,
    w_k: Option<&wgpu::Buffer>,
    rope: Option<&Rope2dBufs<'_>>,
    q_out: &wgpu::Buffer,
    k_out: &wgpu::Buffer,
    v_out: &wgpu::Buffer,
    rstd_qk: Option<&wgpu::Buffer>,
    cfg: QkvNormRopeConfig,
) -> Result<()> {
    let op = "qkv_qk_norm_rope2d";
    let save_rstd = cfg.qk_norm && rstd_qk.is_some();
    let def = match (rope.is_some(), save_rstd) {
        (false, false) => &QKV_FWD,
        (false, true) => &QKV_FWD_RSTD,
        (true, false) => &QKV_ROPE_FWD,
        (true, true) => &QKV_ROPE_FWD_RSTD,
    };
    check_buf_limit(ctx, def, op)?;
    let (total_items, part_elems, qkv_elems) = check_qkv_common(ctx, qkv, rope, cfg, op)?;
    for b in [q_out, k_out, v_out] {
        check_storage_buf(b, part_elems, cfg.x_dtype, op)?;
    }
    for (w, dt) in [(w_q, cfg.wq_dtype), (w_k, cfg.wk_dtype)] {
        if let (Some(b), Some(d)) = (w, dt) {
            check_storage_buf(b, cfg.head_dim, d, op)?;
        }
    }
    if let Some(r) = rstd_qk.filter(|_| save_rstd) {
        check_storage_buf(r, prod(&[2, total_items])?, DType::F32, op)?;
    }
    if part_elems == 0 {
        return Ok(());
    }
    check_u32_span(qkv_elems, op)?;

    let t = pick_t(cfg.head_dim);
    let sg = cfg.qk_norm && t <= 32 && use_subgroups(ctx);
    let (x_f16, wq_f16, wk_f16, t_f16) = qkv_f16_flags(cfg, rope);
    let spec = Spec::new()
        .u32("GRP", t)
        .bool("HAS_QK_NORM", cfg.qk_norm)
        .bool("HAS_WQ", cfg.qk_norm && w_q.is_some())
        .bool("HAS_WK", cfg.qk_norm && w_k.is_some())
        .bool("X_F16", x_f16)
        .bool("WQ_F16", wq_f16)
        .bool("WK_F16", wk_f16)
        .bool("T_F16", t_f16)
        .f16(x_f16 || wq_f16 || wk_f16 || t_f16)
        .subgroups(sg);
    let k = ctx.kernel(def, spec)?;
    let dummy = ctx.dummy();
    let p = Params::new()
        .uz(total_items)?
        .uz(cfg.n)?
        .uz(cfg.heads)?
        .uz(cfg.head_dim)?
        .f(cfg.eps_q)
        .f(cfg.eps_k)
        .uz(rope.map_or(1, |r| r.grid_w))?;
    let mut bufs: Vec<&wgpu::Buffer> = vec![qkv, w_q.unwrap_or(dummy), w_k.unwrap_or(dummy)];
    if let Some(rp) = rope {
        bufs.extend([rp.cos_h, rp.sin_h, rp.cos_w, rp.sin_w]);
    }
    bufs.extend([q_out, k_out, v_out]);
    if let Some(r) = rstd_qk.filter(|_| save_rstd) {
        bufs.push(r);
    }
    ctx.dispatch(&k, &bufs, &p, ctx.grid_1d(total_items as u64, 256 / t)?)
}

/// Fused QKV split + optional QK-RMSNorm + optional 2-D RoPE backward (`dQKV` + optional `dW_Q`/`dW_K` in `F32`).
#[allow(clippy::too_many_arguments)]
pub fn qkv_qk_norm_rope2d_bwd(
    ctx: &GpuContext,
    qkv: &wgpu::Buffer,
    grads_in: QkvGradIn<'_>,
    rstd_qk: Option<&wgpu::Buffer>,
    w_q: Option<&wgpu::Buffer>,
    w_k: Option<&wgpu::Buffer>,
    rope: Option<&Rope2dBufs<'_>>,
    grads_out: QkvGradOut<'_>,
    cfg: QkvNormRopeConfig,
) -> Result<()> {
    let op = "qkv_qk_norm_rope2d_bwd";
    let (total_items, part_elems, qkv_elems) = check_qkv_common(ctx, qkv, rope, cfg, op)?;
    for g in [grads_in.dq, grads_in.dk, grads_in.dv].into_iter().flatten() {
        check_storage_buf(g, part_elems, cfg.x_dtype, op)?;
    }
    if cfg.qk_norm {
        let r = rstd_qk.ok_or_else(|| GpuError::Shape(format!("{op}: missing rstd_qk")))?;
        check_storage_buf(r, prod(&[2, total_items])?, DType::F32, op)?;
    }
    if part_elems == 0 {
        return Ok(());
    }
    check_u32_span(qkv_elems, op)?;
    let dummy = ctx.dummy();
    let (x_f16, wq_f16, wk_f16, t_f16) = qkv_f16_flags(cfg, rope);
    let grid_w = rope.map_or(1, |r| r.grid_w);

    if let Some(dqkv) = grads_out.dqkv {
        check_storage_buf(dqkv, qkv_elems, cfg.x_dtype, op)?;
        let def = if rope.is_some() { &QKV_ROPE_BWD_DX } else { &QKV_BWD_DX };
        check_buf_limit(ctx, def, op)?;
        let t = pick_t(cfg.head_dim);
        let sg =
            cfg.qk_norm && (grads_in.dq.is_some() || grads_in.dk.is_some()) && t <= 32 && use_subgroups(ctx);
        let spec = Spec::new()
            .u32("GRP", t)
            .bool("HAS_QK_NORM", cfg.qk_norm)
            .bool("HAS_WQ", cfg.qk_norm && w_q.is_some())
            .bool("HAS_WK", cfg.qk_norm && w_k.is_some())
            .bool("HAS_DQ", grads_in.dq.is_some())
            .bool("HAS_DK", grads_in.dk.is_some())
            .bool("HAS_DV", grads_in.dv.is_some())
            .bool("X_F16", x_f16)
            .bool("WQ_F16", wq_f16)
            .bool("WK_F16", wk_f16)
            .bool("T_F16", t_f16)
            .f16(x_f16 || wq_f16 || wk_f16 || t_f16)
            .subgroups(sg);
        let k = ctx.kernel(def, spec)?;
        let p = Params::new().uz(total_items)?.uz(cfg.n)?.uz(cfg.heads)?.uz(cfg.head_dim)?.uz(grid_w)?;
        let mut bufs = vec![
            qkv,
            grads_in.dq.unwrap_or(dummy),
            grads_in.dk.unwrap_or(dummy),
            grads_in.dv.unwrap_or(dummy),
            rstd_qk.unwrap_or(dummy),
            w_q.unwrap_or(dummy),
            w_k.unwrap_or(dummy),
        ];
        if let Some(rp) = rope {
            bufs.extend([rp.cos_h, rp.sin_h, rp.cos_w, rp.sin_w]);
        }
        bufs.push(dqkv);
        ctx.dispatch(&k, &bufs, &p, ctx.grid_1d(total_items as u64, 256 / t)?)?;
    }

    let (need_wq, need_wk) = (
        cfg.qk_norm && grads_out.dw_q.is_some() && grads_in.dq.is_some(),
        cfg.qk_norm && grads_out.dw_k.is_some() && grads_in.dk.is_some(),
    );
    if need_wq || need_wk {
        let def = if rope.is_some() { &QKV_ROPE_BWD_DW } else { &QKV_BWD_DW };
        check_buf_limit(ctx, def, op)?;
        for (b, on) in [(grads_out.dw_q, need_wq), (grads_out.dw_k, need_wk)] {
            if let Some(buf) = b.filter(|_| on) {
                check_buf(buf, cfg.head_dim, DType::F32, op)?;
            }
        }
        let col_groups = cfg.head_dim.div_ceil(32);
        let (splits, chunk) = if total_items < 256 || col_groups >= 256 {
            (1, total_items)
        } else {
            let c = total_items.div_ceil(64usize.min((total_items / 32).max(1)));
            (total_items.div_ceil(c), c)
        };
        let part_q = (splits > 1 && need_wq)
            .then(|| ctx.alloc(DType::F32.bytes(splits * cfg.head_dim)))
            .transpose()?;
        let part_k = (splits > 1 && need_wk)
            .then(|| ctx.alloc(DType::F32.bytes(splits * cfg.head_dim)))
            .transpose()?;
        let rw_dummy = (!need_wq || !need_wk).then(|| ctx.alloc(4)).transpose()?;
        let rw_d = rw_dummy.as_ref().map(|b| b.raw()).unwrap_or(dummy);
        let spec = Spec::new()
            .bool("NEED_WQ", need_wq)
            .bool("NEED_WK", need_wk)
            .bool("X_F16", x_f16)
            .bool("T_F16", t_f16)
            .f16(x_f16 || t_f16);
        let k = ctx.kernel(def, spec)?;
        let p = Params::new()
            .uz(total_items)?
            .uz(cfg.n)?
            .uz(cfg.heads)?
            .uz(cfg.head_dim)?
            .uz(chunk)?
            .uz(grid_w)?;
        let mut bufs =
            vec![qkv, grads_in.dq.unwrap_or(dummy), grads_in.dk.unwrap_or(dummy), rstd_qk.unwrap_or(dummy)];
        if let Some(rp) = rope {
            bufs.extend([rp.cos_h, rp.sin_h, rp.cos_w, rp.sin_w]);
        }
        bufs.extend([
            part_q.as_ref().map(|b| b.raw()).or(grads_out.dw_q).unwrap_or(rw_d),
            part_k.as_ref().map(|b| b.raw()).or(grads_out.dw_k).unwrap_or(rw_d),
        ]);
        ctx.dispatch(&k, &bufs, &p, [col_groups as u32, splits as u32, 1])?;
        for (part, dst) in [(part_q, grads_out.dw_q), (part_k, grads_out.dw_k)] {
            if let (Some(pb), Some(out)) = (part, dst) {
                reduce::reduce_split_as(
                    ctx,
                    reduce::ReduceOp::Sum,
                    (pb.raw(), DType::F32),
                    (out, DType::F32),
                    1,
                    splits,
                    cfg.head_dim,
                )?;
            }
        }
    }
    Ok(())
}
