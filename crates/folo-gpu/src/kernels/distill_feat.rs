//! Fused GPU forward and backward kernels for feature distillation losses (`docs/MODEL.md` §8.9):
//! - Channel-Wise Knowledge Distillation (`cwd_fwd`, `cwd_combine`, `cwd_bwd`)
//! - Masked VFM Cosine Feature Distillation (`vfm_fwd`, `vfm_combine`, `vfm_bwd`)
//!
//! All arithmetic runs in `F32` registers directly on native `F32` or `F16` buffers (independently per
//! operand) with zero `[B, C, H, W]` intermediate allocations, deterministic fixed-order reductions
//! (zero float atomics), and 32-wide subgroup reductions with portable shared-memory tree fallbacks.

use std::fmt::Write as _;

use super::detect::common_prelude;
use super::{
    WGSL_ISNAN1, WGSL_ISNAN4, check_buf, check_storage_slots, emit_binds, prod, use_subgroups, wg256_entry,
    wg256_reduce_sum_fn, wg256_reduce_sums,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

use Access::{Read as R, ReadWrite as RW};

const CWD_WG: usize = 256;
const VFM_WG: usize = 64;

/// Allowed `CACHE_N` register-cache unroll counts for `cwd_fwd` / `cwd_bwd` (`0` = streaming 2-pass).
pub(crate) const CWD_CACHE_NS: [u32; 4] = [0, 1, 2, 4];

fn select_cwd_cache_n(units: usize) -> u32 {
    if units <= CWD_WG {
        1
    } else if units <= 2 * CWD_WG {
        2
    } else if units <= 4 * CWD_WG {
        4
    } else {
        0
    }
}

/// Emits typed scalar or `vec4` storage alias, widen-to-`f32` load, and optional IEEE-754 RNE bitcast-safe store.
fn typed_io(alias: &str, load: &str, store: Option<&str>, f16: bool, vec4: bool) -> String {
    let (e_ty, f_ty) = match (f16, vec4) {
        (false, false) => ("f32", "f32"),
        (false, true) => ("vec4<f32>", "vec4<f32>"),
        (true, false) => ("f16", "f32"),
        (true, true) => ("vec4<f16>", "vec4<f32>"),
    };
    let mut s = if f16 {
        format!("alias {alias} = {e_ty};\nfn {load}(x: {alias}) -> {f_ty} {{ return {f_ty}(x); }}\n")
    } else {
        format!("alias {alias} = {e_ty};\nfn {load}(x: {alias}) -> {f_ty} {{ return x; }}\n")
    };
    if let Some(st) = store {
        match (f16, vec4) {
            (false, _) => {
                let _ = writeln!(s, "fn {st}(v: {f_ty}) -> {alias} {{ return v; }}");
            }
            (true, false) => {
                let _ = write!(
                    s,
                    "fn {st}(v: f32) -> f16 {{\n\
                     \x20 let b = bitcast<u32>(v); let a = b & 0x7fffffffu;\n\
                     \x20 let inf = bitcast<f32>((b & 0x80000000u) | 0x7f800000u);\n\
                     \x20 let fin = clamp(v, -65504.0, 65504.0);\n\
                     \x20 return f16(select(select(fin, inf, a >= 0x477ff000u), v, a > 0x7f800000u));\n\
                     }}\n"
                );
            }
            (true, true) => {
                let _ = write!(
                    s,
                    "fn {st}(v: vec4<f32>) -> vec4<f16> {{\n\
                     \x20 let b = bitcast<vec4<u32>>(v); let a = b & vec4<u32>(0x7fffffffu);\n\
                     \x20 let inf = bitcast<vec4<f32>>((b & vec4<u32>(0x80000000u)) | vec4<u32>(0x7f800000u));\n\
                     \x20 let fin = clamp(v, vec4<f32>(-65504.0), vec4<f32>(65504.0));\n\
                     \x20 return vec4<f16>(select(select(fin, inf, a >= vec4<u32>(0x477ff000u)), v, a > vec4<u32>(0x7f800000u)));\n\
                     }}\n"
                );
            }
        }
    }
    s
}

fn wg64_entry(fn_name: &str, sg: bool) -> String {
    if sg {
        format!(
            "\n@compute @workgroup_size(64)\n\
             fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
             \x20       @builtin(local_invocation_index) lid: u32,\n\
             \x20       @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32) {{\n\
             \x20   {fn_name}(wid, nwg, lid, sgid, lane);\n}}\n"
        )
    } else {
        format!(
            "\n@compute @workgroup_size(64)\n\
             fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
             \x20       @builtin(local_invocation_index) lid: u32) {{\n\
             \x20   {fn_name}(wid, nwg, lid, 0u, 0u);\n}}\n"
        )
    }
}

// ---------------------------------------------------------------------------
// 1. Channel-Wise Knowledge Distillation (CWD) kernels
// ---------------------------------------------------------------------------

const CWD_ONLINE_HELPERS: &str = "\
fn online_merge(a: vec2<f32>, b: vec2<f32>, inv_t: f32) -> vec2<f32> {\n\
  if (isnan1(a.x) || isnan1(a.y) || isnan1(b.x) || isnan1(b.y)) { return vec2<f32>(0.0, qnan_f()); }\n\
  if (a.y == 0.0) { return b; }\n\
  if (b.y == 0.0) { return a; }\n\
  if (a.x > b.x) { let d = (b.x - a.x) * inv_t; return vec2<f32>(a.x, a.y + b.y * select(0.0, exp(d), d > -104.0)); }\n\
  if (b.x > a.x) { let d = (a.x - b.x) * inv_t; return vec2<f32>(b.x, b.y + a.y * select(0.0, exp(d), d > -104.0)); }\n\
  return vec2<f32>(a.x, a.y + b.y);\n\
}\n";

const CWD_STEP_SCALAR: &str = "\
fn online_step(st: vec2<f32>, x: f32, inv_t: f32) -> vec2<f32> {\n\
  if (isnan1(x)) { return vec2<f32>(0.0, qnan_f()); }\n\
  if (!is_finite_f(x)) { if (x > 0.0) { return vec2<f32>(0.0, qnan_f()); } return st; }\n\
  return online_merge(st, vec2<f32>(x, 1.0), inv_t);\n\
}\n\
fn kl_elem(s: f32, t: f32, ms: f32, log_ds: f32, mt: f32, log_dt: f32, inv_dt: f32, inv_t: f32) -> f32 {\n\
  let ut = (t - mt) * inv_t; let us = (s - ms) * inv_t;\n\
  let pt = select(0.0, exp(ut), ut > -104.0) * inv_dt;\n\
  return select(0.0, pt * ((ut - us) + (log_ds - log_dt)), pt > 0.0);\n\
}\n\
fn grad_elem(s: f32, t: f32, ms: f32, inv_ds: f32, mt: f32, inv_dt: f32, inv_t: f32, scale: f32) -> f32 {\n\
  let us = (s - ms) * inv_t; let ut = (t - mt) * inv_t;\n\
  let ps = select(0.0, exp(us), us > -104.0) * inv_ds;\n\
  let pt = select(0.0, exp(ut), ut > -104.0) * inv_dt;\n\
  return scale * (ps - pt);\n\
}\n";

const CWD_STEP_VEC4: &str = "\
fn online_step(st: vec2<f32>, v: vec4<f32>, inv_t: f32) -> vec2<f32> {\n\
  if (any(isnan4(v))) { return vec2<f32>(0.0, qnan_f()); }\n\
  let m4 = max(max(v.x, v.y), max(v.z, v.w));\n\
  if (!is_finite_f(m4)) { if (m4 > 0.0) { return vec2<f32>(0.0, qnan_f()); } return st; }\n\
  let u4 = (v - vec4<f32>(m4)) * inv_t;\n\
  let d4 = select(vec4<f32>(0.0), exp(u4), u4 > vec4<f32>(-104.0));\n\
  return online_merge(st, vec2<f32>(m4, (d4.x + d4.y) + (d4.z + d4.w)), inv_t);\n\
}\n\
fn kl_elem(s: vec4<f32>, t: vec4<f32>, ms: f32, log_ds: f32, mt: f32, log_dt: f32, inv_dt: f32, inv_t: f32) -> f32 {\n\
  let ut = (t - vec4<f32>(mt)) * inv_t; let us = (s - vec4<f32>(ms)) * inv_t;\n\
  let pt = select(vec4<f32>(0.0), exp(ut), ut > vec4<f32>(-104.0)) * inv_dt;\n\
  let term = select(vec4<f32>(0.0), pt * ((ut - us) + vec4<f32>(log_ds - log_dt)), pt > vec4<f32>(0.0));\n\
  return (term.x + term.y) + (term.z + term.w);\n\
}\n\
fn grad_elem(s: vec4<f32>, t: vec4<f32>, ms: f32, inv_ds: f32, mt: f32, inv_dt: f32, inv_t: f32, scale: f32) -> vec4<f32> {\n\
  let us = (s - vec4<f32>(ms)) * inv_t; let ut = (t - vec4<f32>(mt)) * inv_t;\n\
  let ps = select(vec4<f32>(0.0), exp(us), us > vec4<f32>(-104.0)) * inv_ds;\n\
  let pt = select(vec4<f32>(0.0), exp(ut), ut > vec4<f32>(-104.0)) * inv_dt;\n\
  return scale * (ps - pt);\n\
}\n";

fn gen_cwd_reduce_pair(sg: bool) -> &'static str {
    if sg {
        "var<workgroup> sh_s: array<vec2<f32>, 8>;\nvar<workgroup> sh_t: array<vec2<f32>, 8>;\n\
         fn reduce_online_pair(lid: u32, sgid: u32, lane: u32, ss_in: vec2<f32>, st_in: vec2<f32>, inv_t: f32) -> vec4<f32> {\n\
           var ss = ss_in; var st = st_in;\n\
           for (var off = 16u; off > 0u; off >>= 1u) {\n\
             let osm = subgroupShuffleDown(ss.x, off); let osd = subgroupShuffleDown(ss.y, off);\n\
             let otm = subgroupShuffleDown(st.x, off); let otd = subgroupShuffleDown(st.y, off);\n\
             if (lane < off) { ss = online_merge(ss, vec2<f32>(osm, osd), inv_t); st = online_merge(st, vec2<f32>(otm, otd), inv_t); }\n\
           }\n\
           let sg = min(sgid, 7u); if (lane == 0u) { sh_s[sg] = ss; sh_t[sg] = st; } workgroupBarrier();\n\
           var rs = sh_s[lane & 7u]; var rt = sh_t[lane & 7u];\n\
           for (var m = 4u; m > 0u; m >>= 1u) {\n\
             let osm = subgroupShuffleXor(rs.x, m); let osd = subgroupShuffleXor(rs.y, m);\n\
             let otm = subgroupShuffleXor(rt.x, m); let otd = subgroupShuffleXor(rt.y, m);\n\
             rs = online_merge(rs, vec2<f32>(osm, osd), inv_t); rt = online_merge(rt, vec2<f32>(otm, otd), inv_t);\n\
           }\n\
           return vec4<f32>(rs.x, rs.y, rt.x, rt.y);\n\
         }\n"
    } else {
        "var<workgroup> sh_s: array<vec2<f32>, 256>;\nvar<workgroup> sh_t: array<vec2<f32>, 256>;\n\
         fn reduce_online_pair(lid: u32, _sgid: u32, _lane: u32, ss_in: vec2<f32>, st_in: vec2<f32>, inv_t: f32) -> vec4<f32> {\n\
           sh_s[lid] = ss_in; sh_t[lid] = st_in; workgroupBarrier();\n\
           for (var step = 128u; step > 0u; step >>= 1u) {\n\
             if (lid < step) { sh_s[lid] = online_merge(sh_s[lid], sh_s[lid + step], inv_t); sh_t[lid] = online_merge(sh_t[lid], sh_t[lid + step], inv_t); }\n\
             workgroupBarrier();\n\
           }\n\
           return vec4<f32>(sh_s[0].x, sh_s[0].y, sh_t[0].x, sh_t[0].y);\n\
         }\n"
    }
}

fn gen_cwd(spec: &Spec, backward: bool) -> String {
    let f16 = spec.is_f16();
    let s_f16 = f16 && spec.get_bool("S_F16");
    let t_f16 = f16 && spec.get_bool("T_F16");
    let vec4 = spec.get_bool("VEC4");
    let cache_n = spec.get_u32("CACHE_N", 0) as usize;
    let sg = spec.is_subgroups();
    let zero_val = if vec4 { "vec4<f32>(0.0)" } else { "0.0" };
    let qnan_val = if vec4 { "vec4<f32>(qnan_f())" } else { "qnan_f()" };

    let mut hdr = common_prelude(&format!("{WGSL_ISNAN1}{WGSL_ISNAN4}"));
    hdr.push_str(&typed_io("SE", "SL", backward.then_some("SOUT"), s_f16, vec4));
    hdr.push_str(&typed_io("TE", "TL", None, t_f16, vec4));
    hdr.push_str(CWD_ONLINE_HELPERS);
    hdr.push_str(if vec4 { CWD_STEP_VEC4 } else { CWD_STEP_SCALAR });
    if backward {
        hdr.push_str(&emit_binds(&[("STU", "SE"), ("TCH", "TE"), ("GRAD", "f32")], &[("D_S", "SE")]));
    } else {
        hdr.push_str(&emit_binds(&[("STU", "SE"), ("TCH", "TE")], &[("KL_BC", "f32")]));
    }
    hdr.push_str(gen_cwd_reduce_pair(sg));
    if !backward {
        let _ = writeln!(hdr, "var<workgroup> sh_kl: array<f32, {}>;", if sg { 8 } else { 256 });
        hdr.push_str(&wg256_reduce_sum_fn("wg_sum_kl", "sh_kl", sg, false));
    }

    let mut body = String::from(
        "fn cwd_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {\n\
         \x20 let row = wid.y * nwg.x + wid.x; let rows = pu(0u); let units = pu(1u); let inv_t = pf(2u);\n\
         \x20 let valid = row < rows; let base = row * units;\n\
         \x20 var ss = vec2<f32>(0.0, 0.0); var st = vec2<f32>(0.0, 0.0);\n",
    );
    if cache_n > 0 {
        for k in 0..cache_n {
            let _ = writeln!(body, "  var sv{k} = {zero_val}; var tv{k} = {zero_val};");
        }
        body.push_str("  if (valid) {\n");
        for k in 0..cache_n {
            let off = k * CWD_WG;
            let _ = writeln!(
                body,
                "    let i{k} = lid + {off}u; if (i{k} < units) {{ sv{k} = SL(STU[base + i{k}]); tv{k} = TL(TCH[base + i{k}]); ss = online_step(ss, sv{k}, inv_t); st = online_step(st, tv{k}, inv_t); }}"
            );
        }
        body.push_str("  }\n");
    } else {
        body.push_str(
            "  if (valid) { for (var i = lid; i < units; i += 256u) { ss = online_step(ss, SL(STU[base + i]), inv_t); st = online_step(st, TL(TCH[base + i]), inv_t); } }\n",
        );
    }

    body.push_str(
        "  let red = reduce_online_pair(lid, sgid, lane, ss, st, inv_t);\n\
         \x20 let ms = red.x; let ds = red.y; let mt = red.z; let dt = red.w;\n\
         \x20 let bad = !is_finite_f(ms) || !is_finite_f(ds) || !(ds > 0.0) || !is_finite_f(mt) || !is_finite_f(dt) || !(dt > 0.0);\n",
    );

    if backward {
        let _ = writeln!(body, "  if (!valid) {{ return; }}\n  if (bad) {{\n    let qn = SOUT({qnan_val});");
        if cache_n > 0 {
            for k in 0..cache_n {
                let off = k * CWD_WG;
                let _ = writeln!(body, "    if (lid + {off}u < units) {{ D_S[base + lid + {off}u] = qn; }}");
            }
        } else {
            body.push_str("    for (var i = lid; i < units; i += 256u) { D_S[base + i] = qn; }\n");
        }
        body.push_str("    return;\n  }\n  let inv_ds = 1.0 / ds; let inv_dt = 1.0 / dt; let scale = GRAD[0] * pf(3u);\n");
        if cache_n > 0 {
            for k in 0..cache_n {
                let off = k * CWD_WG;
                let _ = writeln!(
                    body,
                    "  if (lid + {off}u < units) {{ D_S[base + lid + {off}u] = SOUT(grad_elem(sv{k}, tv{k}, ms, inv_ds, mt, inv_dt, inv_t, scale)); }}"
                );
            }
        } else {
            body.push_str(
                "  for (var i = lid; i < units; i += 256u) { D_S[base + i] = SOUT(grad_elem(SL(STU[base + i]), TL(TCH[base + i]), ms, inv_ds, mt, inv_dt, inv_t, scale)); }\n",
            );
        }
    } else {
        body.push_str(
            "  var kl = 0.0;\n  if (valid && !bad) {\n\
             \x20   let log_ds = log_ge1(max(ds, 1.0)); let log_dt = log_ge1(max(dt, 1.0)); let inv_dt = 1.0 / dt;\n",
        );
        if cache_n > 0 {
            for k in 0..cache_n {
                let off = k * CWD_WG;
                let _ = writeln!(
                    body,
                    "    if (lid + {off}u < units) {{ kl += kl_elem(sv{k}, tv{k}, ms, log_ds, mt, log_dt, inv_dt, inv_t); }}"
                );
            }
        } else {
            body.push_str(
                "    for (var i = lid; i < units; i += 256u) { kl += kl_elem(SL(STU[base + i]), TL(TCH[base + i]), ms, log_ds, mt, log_dt, inv_dt, inv_t); }\n",
            );
        }
        body.push_str(
            "  }\n\
             \x20 let total_kl = wg_sum_kl(lid, sgid, lane, kl);\n\
             \x20 if (valid && lid == 0u) { KL_BC[row] = select(total_kl, qnan_f(), bad); }\n",
        );
    }
    body.push_str("}\n");
    format!("{hdr}{body}{}", wg256_entry("cwd_run", sg))
}

fn gen_cwd_combine(spec: &Spec) -> String {
    let sg = spec.is_subgroups();
    let sh_n = if sg { 8 } else { 256 };
    let red = wg256_reduce_sums(sg, &[("a0", "sh0"), ("a1", "sh1"), ("a2", "sh2")], None, |v| {
        format!(
            "        let s0 = {}; let s1 = {}; let s2 = {};\n\
             \x20       OUT[0] = ((s0 * pf(3u) + s1 * pf(4u)) + s2 * pf(5u)) * pf(6u);\n",
            v[0], v[1], v[2]
        )
    });
    format!(
        "{}var<workgroup> sh0: array<f32, {sh_n}>; var<workgroup> sh1: array<f32, {sh_n}>; var<workgroup> sh2: array<f32, {sh_n}>;\n\
         fn cwd_comb_run(_wid: vec3<u32>, _nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
         \x20 var a0 = 0.0; var a1 = 0.0; var a2 = 0.0;\n\
         \x20 for (var i = lid; i < pu(0u); i += 256u) {{ a0 += KL0[i]; }}\n\
         \x20 for (var i = lid; i < pu(1u); i += 256u) {{ a1 += KL1[i]; }}\n\
         \x20 for (var i = lid; i < pu(2u); i += 256u) {{ a2 += KL2[i]; }}\n\
         {red}\
         }}{}",
        emit_binds(&[("KL0", "f32"), ("KL1", "f32"), ("KL2", "f32")], &[("OUT", "f32")]),
        wg256_entry("cwd_comb_run", sg),
    )
}

// ---------------------------------------------------------------------------
// 2. Masked VFM Cosine Feature Distillation kernels
// ---------------------------------------------------------------------------

/// Generates the 4× unrolled channel accumulation loop (`sum_p2`, `sum_t2`, `dot_v`) shared by `vfm_fwd` and `vfm_bwd`.
fn gen_vfm_accum_loop(vec4: bool) -> String {
    let z = if vec4 { "vec4<f32>(0.0)" } else { "0.0" };
    let ld = |buf: &str, f: &str, idx: &str| {
        if vec4 {
            format!("select(vec4<f32>(0.0), {f}({buf}[{idx}]), act)")
        } else {
            format!("{f}({buf}[{idx}])")
        }
    };
    let mut s = format!(
        "  var sum_p2 = {z}; var sum_t2 = {z}; var dot_v = {z};\n\
         \x20 var off = base; var c = 0u;\n\
         \x20 for (; c + 4u <= c_dim; c += 4u) {{\n"
    );
    for (k, idx) in [(0, "off"), (1, "off + plane_units"), (2, "off + s2"), (3, "off + s3")] {
        let _ =
            writeln!(s, "    let p{k} = {}; let t{k} = {};", ld("PRED", "PL", idx), ld("TARGET", "TL", idx));
    }
    for k in 0..4 {
        let _ = writeln!(
            s,
            "    sum_p2 = fma(p{k}, p{k}, sum_p2); sum_t2 = fma(t{k}, t{k}, sum_t2); dot_v = fma(p{k}, t{k}, dot_v);"
        );
    }
    let _ = write!(
        s,
        "    off += s4;\n  }}\n  for (; c < c_dim; c += 1u) {{\n\
         \x20   let p0 = {}; let t0 = {};\n\
         \x20   sum_p2 = fma(p0, p0, sum_p2); sum_t2 = fma(t0, t0, sum_t2); dot_v = fma(p0, t0, dot_v);\n\
         \x20   off += plane_units;\n  }}\n",
        ld("PRED", "PL", "off"),
        ld("TARGET", "TL", "off")
    );
    s
}

fn gen_vfm_fwd(spec: &Spec) -> String {
    let f16 = spec.is_f16();
    let (p_f16, t_f16, m_f16) =
        (f16 && spec.get_bool("P_F16"), f16 && spec.get_bool("T_F16"), f16 && spec.get_bool("M_F16"));
    let vec4 = spec.get_bool("VEC4");
    let sg = spec.is_subgroups();
    let sh_n = if sg { 2 } else { VFM_WG };

    let mut s = format!("{WGSL_ISNAN1}{WGSL_ISNAN4}");
    s.push_str(&typed_io("PE", "PL", None, p_f16, vec4));
    s.push_str(&typed_io("TE", "TL", None, t_f16, vec4));
    s.push_str(&typed_io("ME", "ML", None, m_f16, vec4));
    s.push_str(&emit_binds(
        &[("PRED", "PE"), ("TARGET", "TE"), ("MASK", "ME")],
        &[("PARTIALS", "vec2<f32>")],
    ));
    let _ = writeln!(s, "var<workgroup> sh: array<vec2<f32>, {sh_n}>;");

    let accum = gen_vfm_accum_loop(vec4);
    let (guard, finish) = if vec4 {
        (
            "let act = (!isnan4(m)) & (m > vec4<f32>(0.0));\n    if (any(act)) {",
            "let inv_p = inverseSqrt(sum_p2 + vec4<f32>(1e-12));\n\
             \x20     let inv_t = inverseSqrt(sum_t2 + vec4<f32>(1e-12));\n\
             \x20     let cos_v = (dot_v * inv_p) * inv_t;\n\
             \x20     let cl = select(vec4<f32>(0.0), (vec4<f32>(1.0) - cos_v) * m, act);\n\
             \x20     let mc = select(vec4<f32>(0.0), m, act);\n\
             \x20     loss_acc = (cl.x + cl.y) + (cl.z + cl.w); mask_acc = (mc.x + mc.y) + (mc.z + mc.w);",
        )
    } else {
        (
            "if (!isnan1(m) && m > 0.0) {",
            "let inv_p = inverseSqrt(sum_p2 + 1e-12); let inv_t = inverseSqrt(sum_t2 + 1e-12);\n\
             \x20     loss_acc = (1.0 - (dot_v * inv_p) * inv_t) * m; mask_acc = m;",
        )
    };
    let red_body = if sg {
        "  let rl = subgroupAdd(loss_acc); let rm = subgroupAdd(mask_acc);\n\
         \x20 if (lane == 0u) { sh[min(sgid, 1u)] = vec2<f32>(rl, rm); } workgroupBarrier();\n\
         \x20 if (lid == 0u && wg_id < num_wgs) { PARTIALS[wg_id] = sh[0] + sh[1]; }\n"
    } else {
        "  sh[lid] = vec2<f32>(loss_acc, mask_acc); workgroupBarrier();\n\
         \x20 for (var step = 32u; step > 0u; step >>= 1u) { if (lid < step) { sh[lid] += sh[lid + step]; } workgroupBarrier(); }\n\
         \x20 if (lid == 0u && wg_id < num_wgs) { PARTIALS[wg_id] = sh[0]; }\n"
    };

    format!(
        "{s}fn vfm_fwd_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
         \x20 let wg_id = wid.y * nwg.x + wid.x; let idx = wg_id * 64u + lid;\n\
         \x20 let total_units = pu(0u); let c_dim = pu(1u); let plane_units = pu(2u); let num_wgs = pu(3u);\n\
         \x20 var loss_acc = 0.0; var mask_acc = 0.0;\n\
         \x20 if (idx < total_units) {{\n\
         \x20   let m = ML(MASK[idx]);\n    {guard}\n\
         \x20     let b_idx = idx / plane_units; let p_idx = idx - b_idx * plane_units;\n\
         \x20     let base = b_idx * c_dim * plane_units + p_idx;\n\
         \x20     let s2 = plane_units * 2u; let s3 = plane_units * 3u; let s4 = plane_units * 4u;\n\
         {accum}\
         \x20     {finish}\n    }}\n  }}\n\
         {red_body}}}{}",
        wg64_entry("vfm_fwd_run", sg),
    )
}

fn gen_vfm_combine(spec: &Spec) -> String {
    let sg = spec.is_subgroups();
    let sh_n = if sg { 8 } else { 256 };
    let red = wg256_reduce_sums(sg, &[("al", "sh_l"), ("am", "sh_m")], None, |v| {
        format!(
            "        let sum_l = {}; let sum_m = {};\n\
             \x20       let denom = max(sum_m, 1.0);\n\
             \x20       DENOM[0] = denom;\n\
             \x20       TOTAL[0] = (sum_l / denom) * pf(1u);\n",
            v[0], v[1]
        )
    });
    format!(
        "{}var<workgroup> sh_l: array<f32, {sh_n}>; var<workgroup> sh_m: array<f32, {sh_n}>;\n\
         fn vfm_comb_run(_wid: vec3<u32>, _nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
         \x20 var al = 0.0; var am = 0.0;\n\
         \x20 for (var i = lid; i < pu(0u); i += 256u) {{ let p = PARTIALS[i]; al += p.x; am += p.y; }}\n\
         {red}}}{}",
        emit_binds(&[("PARTIALS", "vec2<f32>")], &[("DENOM", "f32"), ("TOTAL", "f32")]),
        wg256_entry("vfm_comb_run", sg),
    )
}

fn gen_vfm_bwd(spec: &Spec) -> String {
    let f16 = spec.is_f16();
    let (p_f16, t_f16, m_f16) =
        (f16 && spec.get_bool("P_F16"), f16 && spec.get_bool("T_F16"), f16 && spec.get_bool("M_F16"));
    let vec4 = spec.get_bool("VEC4");

    let mut s = format!("{WGSL_ISNAN1}{WGSL_ISNAN4}");
    s.push_str(&typed_io("PE", "PL", Some("POUT"), p_f16, vec4));
    s.push_str(&typed_io("TE", "TL", None, t_f16, vec4));
    s.push_str(&typed_io("ME", "ML", None, m_f16, vec4));
    s.push_str(&emit_binds(
        &[("PRED", "PE"), ("TARGET", "TE"), ("MASK", "ME"), ("GRAD", "f32"), ("DENOM", "f32")],
        &[("D_PRED", "PE")],
    ));

    let z = if vec4 { "vec4<f32>(0.0)" } else { "0.0" };
    let eps = if vec4 { "vec4<f32>(1e-12)" } else { "1e-12" };
    let mask_check = if vec4 {
        "let act = (!isnan4(m)) & (m > vec4<f32>(0.0));\n  if (!any(act))"
    } else {
        "if (isnan1(m) || !(m > 0.0))"
    };
    let store_expr = |p: &str, t: &str| {
        if vec4 {
            format!("POUT(select(vec4<f32>(0.0), coeff * fma({t}, inv_t, -(c_inv_p * {p})), act))")
        } else {
            format!("POUT(coeff * fma({t}, inv_t, -(c_inv_p * {p})))")
        }
    };
    let ld = |buf: &str, f: &str, idx: &str| {
        if vec4 {
            format!("select(vec4<f32>(0.0), {f}({buf}[{idx}]), act)")
        } else {
            format!("{f}({buf}[{idx}])")
        }
    };
    let mut write_loop = String::from("  off = base; c = 0u;\n  for (; c + 4u <= c_dim; c += 4u) {\n");
    for (k, idx) in [(0, "off"), (1, "off + plane_units"), (2, "off + s2"), (3, "off + s3")] {
        let _ = writeln!(
            write_loop,
            "    let p{k} = {}; let t{k} = {};",
            ld("PRED", "PL", idx),
            ld("TARGET", "TL", idx)
        );
        let _ =
            writeln!(write_loop, "    D_PRED[{idx}] = {};", store_expr(&format!("p{k}"), &format!("t{k}")));
    }
    let _ = write!(
        write_loop,
        "    off += s4;\n  }}\n  for (; c < c_dim; c += 1u) {{\n\
         \x20   let p0 = {}; let t0 = {}; D_PRED[off] = {}; off += plane_units;\n  }}\n",
        ld("PRED", "PL", "off"),
        ld("TARGET", "TL", "off"),
        store_expr("p0", "t0"),
    );

    let accum = gen_vfm_accum_loop(vec4);
    format!(
        "{s}fn vfm_bwd_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, _sgid: u32, _lane: u32) {{\n\
         \x20 let idx = linear_id(wid, nwg, lid, 64u);\n\
         \x20 let total_units = pu(0u); let c_dim = pu(1u); let plane_units = pu(2u);\n\
         \x20 if (idx >= total_units) {{ return; }}\n\
         \x20 let m = ML(MASK[idx]);\n\
         \x20 let b_idx = idx / plane_units; let p_idx = idx - b_idx * plane_units;\n\
         \x20 let base = b_idx * c_dim * plane_units + p_idx;\n\
         \x20 let s2 = plane_units * 2u; let s3 = plane_units * 3u; let s4 = plane_units * 4u;\n\
         \x20 {mask_check} {{\n\
         \x20   let z = POUT({z}); var off = base; var c = 0u;\n\
         \x20   for (; c + 4u <= c_dim; c += 4u) {{ D_PRED[off] = z; D_PRED[off + plane_units] = z; D_PRED[off + s2] = z; D_PRED[off + s3] = z; off += s4; }}\n\
         \x20   for (; c < c_dim; c += 1u) {{ D_PRED[off] = z; off += plane_units; }}\n\
         \x20   return;\n  }}\n\
         {accum}\
         \x20 let inv_p = inverseSqrt(sum_p2 + {eps}); let inv_t = inverseSqrt(sum_t2 + {eps});\n\
         \x20 let cos_v = (dot_v * inv_p) * inv_t;\n\
         \x20 let scale = -(GRAD[0] * (pf(3u) / DENOM[0]));\n\
         \x20 let coeff = (scale * m) * inv_p; let c_inv_p = cos_v * inv_p;\n\
         {write_loop}}}{}",
        wg64_entry("vfm_bwd_run", false),
    )
}

static CWD_FWD: KernelDef =
    KernelDef { name: "cwd_fwd", storage: &[R, R, RW], source: Source::Generated(|s| gen_cwd(s, false)) };
static CWD_COMBINE: KernelDef =
    KernelDef { name: "cwd_combine", storage: &[R, R, R, RW], source: Source::Generated(gen_cwd_combine) };
static CWD_BWD: KernelDef =
    KernelDef { name: "cwd_bwd", storage: &[R, R, R, RW], source: Source::Generated(|s| gen_cwd(s, true)) };
static VFM_FWD: KernelDef =
    KernelDef { name: "vfm_fwd", storage: &[R, R, R, RW], source: Source::Generated(gen_vfm_fwd) };
static VFM_COMBINE: KernelDef =
    KernelDef { name: "vfm_combine", storage: &[R, RW, RW], source: Source::Generated(gen_vfm_combine) };
static VFM_BWD: KernelDef =
    KernelDef { name: "vfm_bwd", storage: &[R, R, R, R, R, RW], source: Source::Generated(gen_vfm_bwd) };

fn check_u32_span(elems: usize, op: &'static str) -> Result<()> {
    if elems > u32::MAX as usize {
        return Err(GpuError::Limit(format!("{op}: tensor span {elems} exceeds u32")));
    }
    Ok(())
}

/// Dispatches fused CWD forward for one pyramid level `[B, C, H, W]`, writing per-channel KL `[B * C]`.
#[allow(clippy::too_many_arguments)]
pub fn cwd_forward_level(
    ctx: &GpuContext,
    student: &wgpu::Buffer,
    teacher: &wgpu::Buffer,
    kl_bc: &wgpu::Buffer,
    dims: [usize; 4],
    s_dtype: DType,
    t_dtype: DType,
    temp: f32,
) -> Result<()> {
    const OP: &str = "cwd_fwd";
    check_storage_slots(ctx, 3, OP)?;
    check_dtype(ctx, s_dtype, OP)?;
    check_dtype(ctx, t_dtype, OP)?;
    let [b, c, h, w] = dims;
    let hw = prod(&[h, w])?;
    let rows = prod(&[b, c])?;
    let total = prod(&[rows, hw])?;
    check_u32_span(total, OP)?;
    check_buf(student, total, s_dtype, "cwd_fwd student")?;
    check_buf(teacher, total, t_dtype, "cwd_fwd teacher")?;
    check_buf(kl_bc, rows, DType::F32, "cwd_fwd kl_bc")?;
    if total == 0 {
        return Ok(());
    }
    let vec4 = hw.is_multiple_of(4);
    let units = if vec4 { hw / 4 } else { hw };
    let (s_f16, t_f16) = (s_dtype == DType::F16, t_dtype == DType::F16);
    let spec = Spec::new()
        .f16(s_f16 || t_f16)
        .bool("S_F16", s_f16)
        .bool("T_F16", t_f16)
        .bool("VEC4", vec4)
        .u32("CACHE_N", select_cwd_cache_n(units))
        .subgroups(use_subgroups(ctx));
    let k = ctx.kernel(&CWD_FWD, spec)?;
    let p = Params::new().uz(rows)?.uz(units)?.f(1.0 / temp);
    ctx.dispatch(&k, &[student, teacher, kl_bc], &p, ctx.grid_1d(rows as u64, 1)?)
}

/// Deterministically reduces three per-channel KL buffers `[B * C_l]` into one scalar `total [1]`.
pub fn cwd_combine(
    ctx: &GpuContext,
    kl_bc: [&wgpu::Buffer; 3],
    rows: [usize; 3],
    level_scales: [f32; 3],
    outer_scale: f32,
    out: &wgpu::Buffer,
) -> Result<()> {
    const OP: &str = "cwd_combine";
    check_storage_slots(ctx, 4, OP)?;
    for l in 0..3 {
        check_u32_span(rows[l], OP)?;
        check_buf(kl_bc[l], rows[l], DType::F32, "cwd_combine kl_bc")?;
    }
    check_buf(out, 1, DType::F32, "cwd_combine out")?;
    let k = ctx.kernel(&CWD_COMBINE, Spec::new().subgroups(use_subgroups(ctx)))?;
    let p = Params::new()
        .uz(rows[0])?
        .uz(rows[1])?
        .uz(rows[2])?
        .f(level_scales[0])
        .f(level_scales[1])
        .f(level_scales[2])
        .f(outer_scale);
    ctx.dispatch(&k, &[kl_bc[0], kl_bc[1], kl_bc[2], out], &p, [1, 1, 1])
}

/// Dispatches fused CWD backward for one pyramid level `[B, C, H, W]`, writing `d_student` in `s_dtype`.
#[allow(clippy::too_many_arguments)]
pub fn cwd_backward_level(
    ctx: &GpuContext,
    student: &wgpu::Buffer,
    teacher: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    d_student: &wgpu::Buffer,
    dims: [usize; 4],
    s_dtype: DType,
    t_dtype: DType,
    temp: f32,
    scale: f32,
) -> Result<()> {
    const OP: &str = "cwd_bwd";
    check_storage_slots(ctx, 4, OP)?;
    check_dtype(ctx, s_dtype, OP)?;
    check_dtype(ctx, t_dtype, OP)?;
    let [b, c, h, w] = dims;
    let hw = prod(&[h, w])?;
    let rows = prod(&[b, c])?;
    let total = prod(&[rows, hw])?;
    check_u32_span(total, OP)?;
    check_buf(student, total, s_dtype, "cwd_bwd student")?;
    check_buf(teacher, total, t_dtype, "cwd_bwd teacher")?;
    check_buf(grad, 1, DType::F32, "cwd_bwd grad")?;
    check_buf(d_student, total, s_dtype, "cwd_bwd d_student")?;
    if total == 0 {
        return Ok(());
    }
    let vec4 = hw.is_multiple_of(4);
    let units = if vec4 { hw / 4 } else { hw };
    let (s_f16, t_f16) = (s_dtype == DType::F16, t_dtype == DType::F16);
    let spec = Spec::new()
        .f16(s_f16 || t_f16)
        .bool("S_F16", s_f16)
        .bool("T_F16", t_f16)
        .bool("VEC4", vec4)
        .u32("CACHE_N", select_cwd_cache_n(units))
        .subgroups(use_subgroups(ctx));
    let k = ctx.kernel(&CWD_BWD, spec)?;
    let p = Params::new().uz(rows)?.uz(units)?.f(1.0 / temp).f(scale);
    ctx.dispatch(&k, &[student, teacher, grad, d_student], &p, ctx.grid_1d(rows as u64, 1)?)
}

/// Dispatches fused masked VFM cosine forward (`vfm_fwd` + `vfm_combine`), writing scalar `denom [1]` and `total [1]`.
#[allow(clippy::too_many_arguments)]
pub fn vfm_cosine_forward(
    ctx: &GpuContext,
    pred: &wgpu::Buffer,
    target: &wgpu::Buffer,
    mask: &wgpu::Buffer,
    denom: &wgpu::Buffer,
    total: &wgpu::Buffer,
    dims: [usize; 4],
    dtypes: [DType; 3],
    outer_scale: f32,
) -> Result<()> {
    const OP: &str = "vfm_fwd";
    check_storage_slots(ctx, 4, OP)?;
    for dt in dtypes {
        check_dtype(ctx, dt, OP)?;
    }
    let [b, c, h, w] = dims;
    let hw = prod(&[h, w])?;
    let cells = prod(&[b, hw])?;
    let elems = prod(&[b, c, hw])?;
    let bc1 = b
        .checked_mul(c)
        .and_then(|x| x.checked_add(1))
        .ok_or_else(|| GpuError::Limit(format!("{OP}: span overflow")))?;
    check_u32_span(prod(&[bc1, hw])?, OP)?;
    check_buf(pred, elems, dtypes[0], "vfm_fwd pred")?;
    check_buf(target, elems, dtypes[1], "vfm_fwd target")?;
    check_buf(mask, cells, dtypes[2], "vfm_fwd mask")?;
    check_buf(denom, 1, DType::F32, "vfm_fwd denom")?;
    check_buf(total, 1, DType::F32, "vfm_fwd total")?;
    if elems == 0 {
        return Ok(());
    }
    let vec4 = hw.is_multiple_of(4);
    let plane_units = if vec4 { hw / 4 } else { hw };
    let total_units = prod(&[b, plane_units])?;
    let num_wgs = total_units.div_ceil(VFM_WG);
    check_u32_span(num_wgs, OP)?;

    let partials = ctx.alloc(DType::F32.bytes(prod(&[num_wgs, 2])?))?;
    let (p_f16, t_f16, m_f16) = (dtypes[0] == DType::F16, dtypes[1] == DType::F16, dtypes[2] == DType::F16);
    let sg = use_subgroups(ctx);
    let spec = Spec::new()
        .f16(p_f16 || t_f16 || m_f16)
        .bool("P_F16", p_f16)
        .bool("T_F16", t_f16)
        .bool("M_F16", m_f16)
        .bool("VEC4", vec4)
        .subgroups(sg);
    let k_fwd = ctx.kernel(&VFM_FWD, spec)?;
    let p_fwd = Params::new().uz(total_units)?.uz(c)?.uz(plane_units)?.uz(num_wgs)?;
    ctx.dispatch(
        &k_fwd,
        &[pred, target, mask, partials.raw()],
        &p_fwd,
        ctx.grid_1d(total_units as u64, VFM_WG as u32)?,
    )?;

    let k_comb = ctx.kernel(&VFM_COMBINE, Spec::new().subgroups(sg))?;
    let p_comb = Params::new().uz(num_wgs)?.f(outer_scale);
    ctx.dispatch(&k_comb, &[partials.raw(), denom, total], &p_comb, [1, 1, 1])
}

/// Dispatches fused masked VFM cosine backward (`vfm_bwd`), writing `d_pred` in `dtypes[0]`.
#[allow(clippy::too_many_arguments)]
pub fn vfm_cosine_backward(
    ctx: &GpuContext,
    pred: &wgpu::Buffer,
    target: &wgpu::Buffer,
    mask: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    denom: &wgpu::Buffer,
    d_pred: &wgpu::Buffer,
    dims: [usize; 4],
    dtypes: [DType; 3],
    outer_scale: f32,
) -> Result<()> {
    const OP: &str = "vfm_bwd";
    check_storage_slots(ctx, 6, OP)?;
    for dt in dtypes {
        check_dtype(ctx, dt, OP)?;
    }
    let [b, c, h, w] = dims;
    let hw = prod(&[h, w])?;
    let cells = prod(&[b, hw])?;
    let elems = prod(&[b, c, hw])?;
    let bc1 = b
        .checked_mul(c)
        .and_then(|x| x.checked_add(1))
        .ok_or_else(|| GpuError::Limit(format!("{OP}: span overflow")))?;
    check_u32_span(prod(&[bc1, hw])?, OP)?;
    check_buf(pred, elems, dtypes[0], "vfm_bwd pred")?;
    check_buf(target, elems, dtypes[1], "vfm_bwd target")?;
    check_buf(mask, cells, dtypes[2], "vfm_bwd mask")?;
    check_buf(grad, 1, DType::F32, "vfm_bwd grad")?;
    check_buf(denom, 1, DType::F32, "vfm_bwd denom")?;
    check_buf(d_pred, elems, dtypes[0], "vfm_bwd d_pred")?;
    if elems == 0 {
        return Ok(());
    }
    let vec4 = hw.is_multiple_of(4);
    let plane_units = if vec4 { hw / 4 } else { hw };
    let total_units = prod(&[b, plane_units])?;
    let (p_f16, t_f16, m_f16) = (dtypes[0] == DType::F16, dtypes[1] == DType::F16, dtypes[2] == DType::F16);
    let spec = Spec::new()
        .f16(p_f16 || t_f16 || m_f16)
        .bool("P_F16", p_f16)
        .bool("T_F16", t_f16)
        .bool("M_F16", m_f16)
        .bool("VEC4", vec4);
    let k = ctx.kernel(&VFM_BWD, spec)?;
    let p = Params::new().uz(total_units)?.uz(c)?.uz(plane_units)?.f(outer_scale);
    ctx.dispatch(
        &k,
        &[pred, target, mask, grad, denom, d_pred],
        &p,
        ctx.grid_1d(total_units as u64, VFM_WG as u32)?,
    )
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[&CWD_FWD, &CWD_COMBINE, &CWD_BWD, &VFM_FWD, &VFM_COMBINE, &VFM_BWD];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::render;
    use crate::tests::{assert_close, read_pod, sg_guard, upload_pod};
    use folo_core::rng::Rng;

    #[test]
    fn distill_feat_wgsl_portable_and_no_const_nonfinite() {
        for &vec4 in &[false, true] {
            for &cache_n in &CWD_CACHE_NS {
                for &sg in &[false, true] {
                    let s = Spec::new()
                        .bool("S_F16", false)
                        .bool("T_F16", false)
                        .bool("VEC4", vec4)
                        .u32("CACHE_N", cache_n)
                        .subgroups(sg);
                    for def in [&CWD_FWD, &CWD_BWD] {
                        let wgsl = render(def, &s);
                        if !sg {
                            assert!(!wgsl.contains("subgroup"), "{} portable:\n{wgsl}", def.name);
                        }
                        assert!(!wgsl.contains("0xff800000u"), "{} -Inf sentinel", def.name);
                    }
                }
            }
            for &sg in &[false, true] {
                let s = Spec::new()
                    .bool("P_F16", false)
                    .bool("T_F16", false)
                    .bool("M_F16", false)
                    .bool("VEC4", vec4)
                    .subgroups(sg);
                let wgsl = render(&VFM_FWD, &s);
                if !sg {
                    assert!(!wgsl.contains("subgroup"), "vfm_fwd portable:\n{wgsl}");
                }
            }
            let s_bwd =
                Spec::new().bool("P_F16", false).bool("T_F16", false).bool("M_F16", false).bool("VEC4", vec4);
            let wgsl_bwd = render(&VFM_BWD, &s_bwd);
            assert!(!wgsl_bwd.contains("subgroup") && !wgsl_bwd.contains("workgroupBarrier"));
        }
        for def in [&CWD_COMBINE, &VFM_COMBINE] {
            let wgsl = render(def, &Spec::new().subgroups(false));
            assert!(!wgsl.contains("subgroup"), "{} portable", def.name);
        }
    }

    #[test]
    fn distill_feat_portable_fallback_matches_subgroup_path() {
        let Some(ctx) = crate::tests::ctx() else { return };
        if ctx.caps().max_storage_buffers < 6 {
            return;
        }
        let mut rng = Rng::seed(3131);
        // Test CWD across all cache tiers (CACHE_N = 1, 2, 4, 0) + scalar odd hw + cwd_combine.
        for &(b, c, h, w) in &[(2usize, 4, 4, 4), (1, 3, 5, 5), (1, 2, 40, 40), (1, 2, 80, 80)] {
            let n = b * c * h * w;
            let sv: Vec<f32> = (0..n).map(|_| rng.uniform(-3.0, 3.0)).collect();
            let tv: Vec<f32> = (0..n).map(|_| rng.uniform(-3.0, 3.0)).collect();
            let sb = upload_pod(&ctx, &sv);
            let tb = upload_pod(&ctx, &tv);
            let gb = upload_pod(&ctx, &[1.75f32]);

            let run_cwd = |portable: bool| {
                let _g = sg_guard(portable);
                let kl = ctx.alloc(DType::F32.bytes(b * c)).unwrap();
                let tot = ctx.alloc(4).unwrap();
                let ds = ctx.alloc(DType::F32.bytes(n)).unwrap();
                cwd_forward_level(
                    &ctx,
                    sb.raw(),
                    tb.raw(),
                    kl.raw(),
                    [b, c, h, w],
                    DType::F32,
                    DType::F32,
                    4.0,
                )
                .unwrap();
                cwd_combine(
                    &ctx,
                    [kl.raw(), kl.raw(), kl.raw()],
                    [b * c; 3],
                    [0.25, 0.5, 0.75],
                    1.5,
                    tot.raw(),
                )
                .unwrap();
                cwd_backward_level(
                    &ctx,
                    sb.raw(),
                    tb.raw(),
                    gb.raw(),
                    ds.raw(),
                    [b, c, h, w],
                    DType::F32,
                    DType::F32,
                    4.0,
                    0.5,
                )
                .unwrap();
                (
                    read_pod::<f32>(&ctx, kl.raw(), b * c),
                    read_pod::<f32>(&ctx, tot.raw(), 1)[0],
                    read_pod::<f32>(&ctx, ds.raw(), n),
                )
            };
            let (kl_sg, tot_sg, ds_sg) = run_cwd(false);
            let (kl_pt, tot_pt, ds_pt) = run_cwd(true);
            assert_close(&kl_pt, &kl_sg, 1e-4, 1e-5, &format!("cwd kl {b}x{c}x{h}x{w}"));
            assert!((tot_pt - tot_sg).abs() < 1e-4, "cwd combine {b}x{c}x{h}x{w}: {tot_pt} vs {tot_sg}");
            assert_close(&ds_pt, &ds_sg, 1e-5, 1e-5, &format!("cwd ds {b}x{c}x{h}x{w}"));
        }

        // Test VFM across vec4 and scalar odd hw.
        for &(b, c, h, w) in &[(2usize, 32, 4, 4), (2, 19, 5, 5)] {
            let n = b * c * h * w;
            let cells = b * h * w;
            let pv: Vec<f32> = (0..n).map(|_| rng.uniform(-2.0, 2.0)).collect();
            let tv: Vec<f32> = (0..n).map(|_| rng.uniform(-2.0, 2.0)).collect();
            let mv: Vec<f32> = (0..cells).map(|i| if i % 3 == 0 { 0.0 } else { 1.0 }).collect();
            let pb = upload_pod(&ctx, &pv);
            let tb = upload_pod(&ctx, &tv);
            let mb = upload_pod(&ctx, &mv);
            let run_vfm = |portable: bool| {
                let _g = sg_guard(portable);
                let den = ctx.alloc(4).unwrap();
                let tot = ctx.alloc(4).unwrap();
                vfm_cosine_forward(
                    &ctx,
                    pb.raw(),
                    tb.raw(),
                    mb.raw(),
                    den.raw(),
                    tot.raw(),
                    [b, c, h, w],
                    [DType::F32; 3],
                    1.5,
                )
                .unwrap();
                (read_pod::<f32>(&ctx, den.raw(), 1)[0], read_pod::<f32>(&ctx, tot.raw(), 1)[0])
            };
            let (d_sg, t_sg) = run_vfm(false);
            let (d_pt, t_pt) = run_vfm(true);
            assert!(
                (d_pt - d_sg).abs() < 1e-5 && (t_pt - t_sg).abs() < 1e-5,
                "vfm {b}x{c}x{h}x{w}: d_sg={d_sg} d_pt={d_pt} t_sg={t_sg} t_pt={t_pt}"
            );
        }
    }
}
