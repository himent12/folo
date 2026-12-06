//! WGSL shader generators for fused LayerNorm, RMSNorm, and LayerNorm + AdaLN modulation kernels.

use super::super::{WGSL_LANE_SUM, vec_prelude_for, wg256_entry, wg256_reduce_sum_fn};
use crate::pipeline::Spec;

pub(super) fn param_f32_prelude(vec: bool) -> &'static str {
    if vec {
        "alias PF = vec4<f32>;\nfn PF4(x: PF) -> vec4<f32> { return x; }\nfn PFOUT(v: vec4<f32>) -> PF { return v; }\n"
    } else {
        "alias PF = f32;\nfn PF4(x: PF) -> vec4<f32> { return vec4<f32>(x); }\nfn PFOUT(v: vec4<f32>) -> PF { return v.x; }\n"
    }
}

pub(super) fn param_read_prelude(ty: &str, load_fn: &str, vec: bool, f16: bool) -> String {
    match (vec, f16) {
        (true, false) => {
            format!("alias {ty} = vec4<f32>;\nfn {load_fn}(x: {ty}) -> vec4<f32> {{ return x; }}\n")
        }
        (false, false) => {
            format!("alias {ty} = f32;\nfn {load_fn}(x: {ty}) -> vec4<f32> {{ return vec4<f32>(x); }}\n")
        }
        (true, true) => {
            format!(
                "alias {ty} = vec4<f16>;\nfn {load_fn}(x: {ty}) -> vec4<f32> {{ return vec4<f32>(x); }}\n"
            )
        }
        (false, true) => {
            format!("alias {ty} = f16;\nfn {load_fn}(x: {ty}) -> vec4<f32> {{ return vec4<f32>(f32(x)); }}\n")
        }
    }
}

pub(in crate::kernels) const REDUCE_EXTRA_SG: &str = r#"
fn reduce_sum_max(lid: u32, sgid: u32, lane: u32, s: f32, mx: f32) -> vec2<f32> {
    let rs = subgroupAdd(s); let rm = subgroupMax(mx);
    let sg = min(sgid, 7u);
    if (lane == 0u) { sh_a[sg] = rs; sh_b[sg] = rm; }
    workgroupBarrier();
    if (lid == 0u) {
        let vs = ((sh_a[0] + sh_a[1]) + (sh_a[2] + sh_a[3])) + ((sh_a[4] + sh_a[5]) + (sh_a[6] + sh_a[7]));
        let vm = max(max(max(sh_b[0], sh_b[1]), max(sh_b[2], sh_b[3])), max(max(sh_b[4], sh_b[5]), max(sh_b[6], sh_b[7])));
        sh_u = vec2<f32>(vs, vm);
    }
    return workgroupUniformLoad(&sh_u);
}
fn reduce_sum3(lid: u32, sgid: u32, lane: u32, a: f32, b: f32, c: f32) -> vec3<f32> {
    let ra = subgroupAdd(a); let rb = subgroupAdd(b); let rc = subgroupAdd(c);
    let sg = min(sgid, 7u);
    if (lane == 0u) { sh_a[sg] = ra; sh_b[sg] = rb; sh_c[sg] = rc; }
    workgroupBarrier();
    var va = sh_a[lane & 7u]; var vb = sh_b[lane & 7u]; var vc = sh_c[lane & 7u];
    for (var m = 4u; m > 0u; m >>= 1u) {
        va += subgroupShuffleXor(va, m); vb += subgroupShuffleXor(vb, m); vc += subgroupShuffleXor(vc, m);
    }
    return vec3<f32>(va, vb, vc);
}
"#;

pub(in crate::kernels) const REDUCE_EXTRA_PORTABLE: &str = r#"
fn reduce_sum_max(lid: u32, sgid: u32, lane: u32, s: f32, mx: f32) -> vec2<f32> {
    sh_a[lid] = s; sh_b[lid] = mx;
    workgroupBarrier();
    for (var step = 128u; step > 0u; step >>= 1u) {
        if (lid < step) { sh_a[lid] += sh_a[lid + step]; sh_b[lid] = max(sh_b[lid], sh_b[lid + step]); }
        workgroupBarrier();
    }
    if (lid == 0u) { sh_u = vec2<f32>(sh_a[0], sh_b[0]); }
    return workgroupUniformLoad(&sh_u);
}
fn reduce_sum3(lid: u32, sgid: u32, lane: u32, a: f32, b: f32, c: f32) -> vec3<f32> {
    sh_a[lid] = a; sh_b[lid] = b; sh_c[lid] = c;
    workgroupBarrier();
    for (var step = 128u; step > 0u; step >>= 1u) {
        if (lid < step) { sh_a[lid] += sh_a[lid + step]; sh_b[lid] += sh_b[lid + step]; sh_c[lid] += sh_c[lid + step]; }
        workgroupBarrier();
    }
    let res = vec3<f32>(sh_a[0], sh_b[0], sh_c[0]);
    workgroupBarrier();
    return res;
}
"#;

pub(in crate::kernels) const LANE_HELPERS: &str = r#"
fn lane_amax(v: vec4<f32>) -> f32 {
    let a = abs(v);
    if (VEC) { return max(max(a.x, a.y), max(a.z, a.w)); }
    return a.x;
}
fn is_finite1(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) < 0x7f800000u; }
fn is_inf1(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) == 0x7f800000u; }
fn norm_xh(x: vec4<f32>, mean: f32, rstd: f32) -> vec4<f32> {
    if (rstd > 0.0 && rstd < 1e-30) {
        let xs = ldexp(x, vec4<i32>(-96i));
        let ms = select(vec4<f32>(ldexp(mean, -96i)), vec4<f32>(0.0), RMS);
        return (xs - ms) * ldexp(rstd, 96i);
    }
    let xc = select(x - vec4<f32>(mean), x, RMS);
    return xc * rstd;
}
"#;

fn sum8(sh: &str) -> String {
    format!(
        "(({sh}[lid.x] + {sh}[32u + lid.x]) + ({sh}[64u + lid.x] + {sh}[96u + lid.x])) \
         + (({sh}[128u + lid.x] + {sh}[160u + lid.x]) + ({sh}[192u + lid.x] + {sh}[224u + lid.x]))"
    )
}

/// Coalesced `(32, 8)` column reduction for `F32` `dweight` and/or `dbias` over `X`/`G` (`F32` or `F16`).
pub(super) fn gen_bwd_dwb(spec: &Spec, two_out: bool) -> String {
    let pre = vec_prelude_for(spec);
    let pf = param_f32_prelude(spec.get_bool("VEC4"));
    let (out_binds, sh_decls, acc_decls, loop_body, sh_store, reduce_store) = if two_out {
        (
            "@group(0) @binding(5) var<storage, read_write> DW: array<PF>;\n\
             @group(0) @binding(6) var<storage, read_write> DB: array<PF>;",
            "var<workgroup> sh_w: array<vec4<f32>, 256>;\nvar<workgroup> sh_b: array<vec4<f32>, 256>;",
            "var aw = vec4<f32>(0.0); var ab = vec4<f32>(0.0);",
            "var mean = 0.0; if (!RMS) { mean = MEAN[o]; }\n\
             aw += gv * norm_xh(V4(X[idx]), mean, RSTD[o]); ab += gv;",
            "sh_w[slot] = aw; sh_b[slot] = ab;",
            format!(
                "DW[sidx * units + col] = PFOUT({}); DB[sidx * units + col] = PFOUT({});",
                sum8("sh_w"),
                sum8("sh_b")
            ),
        )
    } else {
        // MODE 0 = dweight, MODE 1 = dbias.
        (
            "@group(0) @binding(5) var<storage, read_write> OUTB: array<PF>;",
            "var<workgroup> sh_v: array<vec4<f32>, 256>;",
            "var acc = vec4<f32>(0.0);",
            "if (MODE == 0u) { var mean = 0.0; if (!RMS) { mean = MEAN[o]; } acc += gv * norm_xh(V4(X[idx]), mean, RSTD[o]); } else { acc += gv; }",
            "sh_v[slot] = acc;",
            format!("OUTB[sidx * units + col] = PFOUT({});", sum8("sh_v")),
        )
    };
    format!(
        "{pre}{pf}{WGSL_LANE_SUM}{LANE_HELPERS}\n\
         @group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> G: array<E>;\n\
         @group(0) @binding(3) var<storage, read> MEAN: array<f32>;\n\
         @group(0) @binding(4) var<storage, read> RSTD: array<f32>;\n\
         {out_binds}\n{sh_decls}\n\
         @compute @workgroup_size(32, 8)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
             let g = wid.y * nwg.x + wid.x;\n\
             let outer = pu(0u); let units = pu(1u); let col_groups = pu(2u); let splits = pu(3u); let chunk = pu(4u);\n\
             let sidx = g / col_groups;\n\
             let col = (g % col_groups) * 32u + lid.x;\n\
             {acc_decls}\n\
             let valid = sidx < splits && col < units;\n\
             if (valid) {{\n\
                 let start = sidx * chunk;\n\
                 let end = min(start + chunk, outer);\n\
                 for (var o = start + lid.y; o < end; o += 8u) {{\n\
                     let idx = o * units + col;\n\
                     let gv = V4(G[idx]);\n\
                     {loop_body}\n\
                 }}\n\
             }}\n\
             let slot = lid.y * 32u + lid.x;\n\
             {sh_store}\n\
             workgroupBarrier();\n\
             if (lid.y == 0u && valid) {{\n\
                 {reduce_store}\n\
             }}\n\
         }}\n"
    )
}

pub(super) fn gen_row_norm(s: &Spec, body: &str, entry_fn: &str, has_bias_binding: bool) -> String {
    let sg = s.is_subgroups();
    let vec = s.get_bool("VEC4");
    let w_f16 = s.is_f16() && s.get_bool("W_F16");
    let b_f16 = s.is_f16() && s.get_bool("B_F16");
    let n = if sg { 8 } else { 256 };
    let extra = if sg { REDUCE_EXTRA_SG } else { REDUCE_EXTRA_PORTABLE };
    let pb = if has_bias_binding { param_read_prelude("PB", "PB4", vec, b_f16) } else { String::new() };
    format!(
        "{}{}{}const CACHE_ROW: bool = {};\n{WGSL_LANE_SUM}{LANE_HELPERS}\
         var<workgroup> sh_a: array<f32, {n}>;\n\
         var<workgroup> sh_b: array<f32, {n}>;\n\
         var<workgroup> sh_c: array<f32, {n}>;\n\
         var<workgroup> sh_u: vec2<f32>;\n\
         {}{extra}{body}{}",
        vec_prelude_for(s),
        param_read_prelude("PW", "PW4", vec, w_f16),
        pb,
        s.get_bool("CACHE"),
        wg256_reduce_sum_fn("reduce_sum1", "sh_a", sg, true),
        wg256_entry(entry_fn, sg),
    )
}

const ADALN_FWD_BODY: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<E>;
@group(0) @binding(2) var<storage, read> W: array<PW>;
@group(0) @binding(3) var<storage, read> B: array<PB>;
@group(0) @binding(4) var<storage, read> SC: array<PSC>;
@group(0) @binding(5) var<storage, read> SH: array<PSH>;
@group(0) @binding(6) var<storage, read_write> Y: array<E>;
@group(0) @binding(7) var<storage, read_write> STATS: array<f32>;

fn apply_adaln(xh: vec4<f32>, idx: u32, sc_base: u32, sh_base: u32) -> E {
    var v = xh;
    if (HAS_W) { v *= PW4(W[idx]); }
    if (HAS_B) { v += PB4(B[idx]); }
    if (HAS_SC) { v *= vec4<f32>(1.0) + PSC4(SC[sc_base + idx]); }
    if (HAS_SH) { v += PSH4(SH[sh_base + idx]); }
    return OUT(v);
}

fn adaln_fwd_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let row = wid.y * nwg.x + wid.x;
    let rows = pu(0u);
    let units = pu(1u);
    let inv_d = pf(2u);
    let eps = pf(3u);
    let eps_sqrt = pf(4u);
    let s_len = pu(5u);
    let sc_off = pu(6u);
    let sc_stride = pu(7u);
    let sh_off = pu(8u);
    let sh_stride = pu(9u);
    let valid = row < rows;
    let base = row * units;
    let b_idx = row / s_len;
    let sc_base = sc_off + b_idx * sc_stride;
    let sh_base = sh_off + b_idx * sh_stride;

    if (CACHE_ROW) {
        var v0 = vec4<f32>(0.0); var v1 = vec4<f32>(0.0); var v2 = vec4<f32>(0.0); var v3 = vec4<f32>(0.0);
        let i0 = lid; let i1 = lid + 256u; let i2 = lid + 512u; let i3 = lid + 768u;
        let h0 = valid && i0 < units; let h1 = valid && i1 < units;
        let h2 = valid && i2 < units; let h3 = valid && i3 < units;
        if (h0) { v0 = V4(X[base + i0]); }
        if (h1) { v1 = V4(X[base + i1]); }
        if (h2) { v2 = V4(X[base + i2]); }
        if (h3) { v3 = V4(X[base + i3]); }

        var s = 0.0; var am = 0.0;
        if (h0) { s += lane_sum(v0); am = max(am, lane_amax(v0)); }
        if (h1) { s += lane_sum(v1); am = max(am, lane_amax(v1)); }
        if (h2) { s += lane_sum(v2); am = max(am, lane_amax(v2)); }
        if (h3) { s += lane_sum(v3); am = max(am, lane_amax(v3)); }
        let sm = reduce_sum_max(lid, sgid, lane, s, am);
        var mean = sm.x * inv_d;
        let raw_amax = sm.y;
        let raw_nonfinite = !is_finite1(sm.x) && sm.y > 0.0 && is_finite1(sm.y);
        if (raw_nonfinite) {
            var ss = 0.0;
            if (h0) { ss += lane_sum(ldexp(v0, vec4<i32>(-32))); }
            if (h1) { ss += lane_sum(ldexp(v1, vec4<i32>(-32))); }
            if (h2) { ss += lane_sum(ldexp(v2, vec4<i32>(-32))); }
            if (h3) { ss += lane_sum(ldexp(v3, vec4<i32>(-32))); }
            mean = ldexp(reduce_sum1(lid, sgid, lane, ss) * inv_d, 32i);
        }

        let mv = vec4<f32>(mean);
        var sq = 0.0; var dam = 0.0;
        if (h0) { let d0 = v0 - mv; sq += lane_sum(d0 * d0); dam = max(dam, lane_amax(d0)); }
        if (h1) { let d1 = v1 - mv; sq += lane_sum(d1 * d1); dam = max(dam, lane_amax(d1)); }
        if (h2) { let d2 = v2 - mv; sq += lane_sum(d2 * d2); dam = max(dam, lane_amax(d2)); }
        if (h3) { let d3 = v3 - mv; sq += lane_sum(d3 * d3); dam = max(dam, lane_amax(d3)); }
        let sq_m = reduce_sum_max(lid, sgid, lane, sq, dam);
        let ms = sq_m.x * inv_d;
        let sq_nan = !is_finite1(sq_m.x) && !is_inf1(sq_m.x);
        let finite_scale = select(raw_amax, sq_m.y, is_finite1(sq_m.y));
        let need_scale = !sq_nan && (is_inf1(sq_m.x) || (ms < 1e-30 && eps < 1e-30))
            && finite_scale > 0.0 && is_finite1(finite_scale);
        var rstd = inverseSqrt(ms + eps);
        var shift_s = 0i; var inv_adj = 1.0; var inv_rms_s = rstd;
        if (need_scale) {
            let scale = max(finite_scale, eps_sqrt);
            shift_s = select(select(0i, 64i, scale < 1e-18), -64i, scale > 1e18);
            inv_adj = 1.0 / ldexp(scale, shift_s);
            let sv = vec4<i32>(shift_s);
            let ms_s = vec4<f32>(ldexp(mean, shift_s));
            var usq = 0.0;
            if (h0) { let u = (ldexp(v0, sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
            if (h1) { let u = (ldexp(v1, sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
            if (h2) { let u = (ldexp(v2, sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
            if (h3) { let u = (ldexp(v3, sv) - ms_s) * inv_adj; usq += lane_sum(u * u); }
            let usq_tot = reduce_sum1(lid, sgid, lane, usq);
            let es = ldexp(eps_sqrt, shift_s) * inv_adj;
            inv_rms_s = inverseSqrt(usq_tot * inv_d + es * es);
            rstd = ldexp(inv_rms_s * inv_adj, shift_s);
        }
        if (!valid) { return; }
        if (lid == 0u) {
            STATS[row * 2u] = mean;
            STATS[row * 2u + 1u] = rstd;
        }
        if (need_scale) {
            let sv = vec4<i32>(shift_s);
            let ms_s = vec4<f32>(ldexp(mean, shift_s));
            if (h0) { Y[base + i0] = apply_adaln(((ldexp(v0, sv) - ms_s) * inv_adj) * inv_rms_s, i0, sc_base, sh_base); }
            if (h1) { Y[base + i1] = apply_adaln(((ldexp(v1, sv) - ms_s) * inv_adj) * inv_rms_s, i1, sc_base, sh_base); }
            if (h2) { Y[base + i2] = apply_adaln(((ldexp(v2, sv) - ms_s) * inv_adj) * inv_rms_s, i2, sc_base, sh_base); }
            if (h3) { Y[base + i3] = apply_adaln(((ldexp(v3, sv) - ms_s) * inv_adj) * inv_rms_s, i3, sc_base, sh_base); }
        } else {
            if (h0) { Y[base + i0] = apply_adaln((v0 - mv) * rstd, i0, sc_base, sh_base); }
            if (h1) { Y[base + i1] = apply_adaln((v1 - mv) * rstd, i1, sc_base, sh_base); }
            if (h2) { Y[base + i2] = apply_adaln((v2 - mv) * rstd, i2, sc_base, sh_base); }
            if (h3) { Y[base + i3] = apply_adaln((v3 - mv) * rstd, i3, sc_base, sh_base); }
        }
        return;
    }

    var s = 0.0; var am = 0.0;
    if (valid) {
        for (var i = lid; i < units; i += 256u) {
            let v = V4(X[base + i]);
            s += lane_sum(v); am = max(am, lane_amax(v));
        }
    }
    let sm = reduce_sum_max(lid, sgid, lane, s, am);
    var mean = sm.x * inv_d;
    let raw_amax = sm.y;
    let raw_nonfinite = !is_finite1(sm.x) && sm.y > 0.0 && is_finite1(sm.y);
    if (raw_nonfinite) {
        var ss = 0.0;
        if (valid) {
            for (var i = lid; i < units; i += 256u) {
                ss += lane_sum(ldexp(V4(X[base + i]), vec4<i32>(-32)));
            }
        }
        mean = ldexp(reduce_sum1(lid, sgid, lane, ss) * inv_d, 32i);
    }

    var sq = 0.0; var dam = 0.0;
    if (valid) {
        for (var i = lid; i < units; i += 256u) {
            let v = V4(X[base + i]) - vec4<f32>(mean);
            sq += lane_sum(v * v); dam = max(dam, lane_amax(v));
        }
    }
    let sq_m = reduce_sum_max(lid, sgid, lane, sq, dam);
    let ms = sq_m.x * inv_d;
    let sq_nan = !is_finite1(sq_m.x) && !is_inf1(sq_m.x);
    let finite_scale = select(raw_amax, sq_m.y, is_finite1(sq_m.y));
    let need_scale = !sq_nan && (is_inf1(sq_m.x) || (ms < 1e-30 && eps < 1e-30))
        && finite_scale > 0.0 && is_finite1(finite_scale);
    var rstd = inverseSqrt(ms + eps);
    var shift_s = 0i; var inv_adj = 1.0; var inv_rms_s = rstd;
    if (need_scale) {
        let scale = max(finite_scale, eps_sqrt);
        shift_s = select(select(0i, 64i, scale < 1e-18), -64i, scale > 1e18);
        inv_adj = 1.0 / ldexp(scale, shift_s);
        let sv = vec4<i32>(shift_s);
        let ms_s = vec4<f32>(ldexp(mean, shift_s));
        var usq = 0.0;
        if (valid) {
            for (var i = lid; i < units; i += 256u) {
                let u = (ldexp(V4(X[base + i]), sv) - ms_s) * inv_adj;
                usq += lane_sum(u * u);
            }
        }
        let usq_tot = reduce_sum1(lid, sgid, lane, usq);
        let es = ldexp(eps_sqrt, shift_s) * inv_adj;
        inv_rms_s = inverseSqrt(usq_tot * inv_d + es * es);
        rstd = ldexp(inv_rms_s * inv_adj, shift_s);
    }
    if (!valid) { return; }
    if (lid == 0u) {
        STATS[row * 2u] = mean;
        STATS[row * 2u + 1u] = rstd;
    }
    let sv = vec4<i32>(shift_s);
    let ms_s = vec4<f32>(ldexp(mean, shift_s));
    let mv = vec4<f32>(mean);
    for (var i = lid; i < units; i += 256u) {
        let vx = V4(X[base + i]);
        let xh = select((vx - mv) * rstd, ((ldexp(vx, sv) - ms_s) * inv_adj) * inv_rms_s, need_scale);
        Y[base + i] = apply_adaln(xh, i, sc_base, sh_base);
    }
}
"#;

const ADALN_BWD_DX_BODY: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<E>;
@group(0) @binding(2) var<storage, read> G: array<E>;
@group(0) @binding(3) var<storage, read> W: array<PW>;
@group(0) @binding(4) var<storage, read> SC: array<PSC>;
@group(0) @binding(5) var<storage, read> STATS: array<f32>;
@group(0) @binding(6) var<storage, read_write> DX: array<E>;

fn adaln_bwd_dx_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let row = wid.y * nwg.x + wid.x;
    let rows = pu(0u);
    let units = pu(1u);
    let inv_d = pf(2u);
    let s_len = pu(3u);
    let sc_off = pu(4u);
    let sc_stride = pu(5u);
    let valid = row < rows;
    let base = row * units;
    let b_idx = row / s_len;
    let sc_base = sc_off + b_idx * sc_stride;
    var mean = 0.0;
    var rstd = 0.0;
    if (valid) {
        mean = STATS[row * 2u];
        rstd = STATS[row * 2u + 1u];
    }

    if (CACHE_ROW) {
        var xh0 = vec4<f32>(0.0); var gw0 = vec4<f32>(0.0);
        var xh1 = vec4<f32>(0.0); var gw1 = vec4<f32>(0.0);
        var xh2 = vec4<f32>(0.0); var gw2 = vec4<f32>(0.0);
        var xh3 = vec4<f32>(0.0); var gw3 = vec4<f32>(0.0);
        let i0 = lid; let i1 = lid + 256u; let i2 = lid + 512u; let i3 = lid + 768u;
        let h0 = valid && i0 < units; let h1 = valid && i1 < units;
        let h2 = valid && i2 < units; let h3 = valid && i3 < units;
        var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;
        if (h0) {
            xh0 = norm_xh(V4(X[base + i0]), mean, rstd);
            gw0 = V4(G[base + i0]);
            if (HAS_SC) { gw0 *= vec4<f32>(1.0) + PSC4(SC[sc_base + i0]); }
            if (HAS_W) { gw0 *= PW4(W[i0]); }
            s1 += lane_sum(gw0); s2 += lane_sum(gw0 * xh0); s3 += lane_sum(xh0);
        }
        if (h1) {
            xh1 = norm_xh(V4(X[base + i1]), mean, rstd);
            gw1 = V4(G[base + i1]);
            if (HAS_SC) { gw1 *= vec4<f32>(1.0) + PSC4(SC[sc_base + i1]); }
            if (HAS_W) { gw1 *= PW4(W[i1]); }
            s1 += lane_sum(gw1); s2 += lane_sum(gw1 * xh1); s3 += lane_sum(xh1);
        }
        if (h2) {
            xh2 = norm_xh(V4(X[base + i2]), mean, rstd);
            gw2 = V4(G[base + i2]);
            if (HAS_SC) { gw2 *= vec4<f32>(1.0) + PSC4(SC[sc_base + i2]); }
            if (HAS_W) { gw2 *= PW4(W[i2]); }
            s1 += lane_sum(gw2); s2 += lane_sum(gw2 * xh2); s3 += lane_sum(xh2);
        }
        if (h3) {
            xh3 = norm_xh(V4(X[base + i3]), mean, rstd);
            gw3 = V4(G[base + i3]);
            if (HAS_SC) { gw3 *= vec4<f32>(1.0) + PSC4(SC[sc_base + i3]); }
            if (HAS_W) { gw3 *= PW4(W[i3]); }
            s1 += lane_sum(gw3); s2 += lane_sum(gw3 * xh3); s3 += lane_sum(xh3);
        }
        let sums = reduce_sum3(lid, sgid, lane, s1, s2, s3);
        if (!valid) { return; }
        let c2_d = sums.y * inv_d;
        let c1_adj = sums.x * inv_d - (sums.z * inv_d) * c2_d;
        if (h0) { DX[base + i0] = OUT(rstd * (gw0 - (vec4<f32>(c1_adj) + xh0 * c2_d))); }
        if (h1) { DX[base + i1] = OUT(rstd * (gw1 - (vec4<f32>(c1_adj) + xh1 * c2_d))); }
        if (h2) { DX[base + i2] = OUT(rstd * (gw2 - (vec4<f32>(c1_adj) + xh2 * c2_d))); }
        if (h3) { DX[base + i3] = OUT(rstd * (gw3 - (vec4<f32>(c1_adj) + xh3 * c2_d))); }
        return;
    }

    var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;
    if (valid) {
        for (var i = lid; i < units; i += 256u) {
            let xh = norm_xh(V4(X[base + i]), mean, rstd);
            var gw = V4(G[base + i]);
            if (HAS_SC) { gw *= vec4<f32>(1.0) + PSC4(SC[sc_base + i]); }
            if (HAS_W) { gw *= PW4(W[i]); }
            s1 += lane_sum(gw); s2 += lane_sum(gw * xh); s3 += lane_sum(xh);
        }
    }
    let sums = reduce_sum3(lid, sgid, lane, s1, s2, s3);
    if (!valid) { return; }
    let c2_d = sums.y * inv_d;
    let c1_adj = sums.x * inv_d - (sums.z * inv_d) * c2_d;
    for (var i = lid; i < units; i += 256u) {
        let xh = norm_xh(V4(X[base + i]), mean, rstd);
        var gw = V4(G[base + i]);
        if (HAS_SC) { gw *= vec4<f32>(1.0) + PSC4(SC[sc_base + i]); }
        if (HAS_W) { gw *= PW4(W[i]); }
        DX[base + i] = OUT(rstd * (gw - (vec4<f32>(c1_adj) + xh * c2_d)));
    }
}
"#;

pub(super) fn gen_adaln_fwd(s: &Spec) -> String {
    let sg = s.is_subgroups();
    let vec = s.get_bool("VEC4");
    let w_f16 = s.is_f16() && s.get_bool("W_F16");
    let b_f16 = s.is_f16() && s.get_bool("B_F16");
    let sc_f16 = s.is_f16() && s.get_bool("SC_F16");
    let sh_f16 = s.is_f16() && s.get_bool("SH_F16");
    let n = if sg { 8 } else { 256 };
    let extra = if sg { REDUCE_EXTRA_SG } else { REDUCE_EXTRA_PORTABLE };
    format!(
        "{}{}{}{}{}const RMS: bool = false;\nconst CACHE_ROW: bool = {};\n{WGSL_LANE_SUM}{LANE_HELPERS}\
         var<workgroup> sh_a: array<f32, {n}>;\n\
         var<workgroup> sh_b: array<f32, {n}>;\n\
         var<workgroup> sh_c: array<f32, {n}>;\n\
         var<workgroup> sh_u: vec2<f32>;\n\
         {}{extra}{ADALN_FWD_BODY}{}",
        vec_prelude_for(s),
        param_read_prelude("PW", "PW4", vec, w_f16),
        param_read_prelude("PB", "PB4", vec, b_f16),
        param_read_prelude("PSC", "PSC4", vec, sc_f16),
        param_read_prelude("PSH", "PSH4", vec, sh_f16),
        s.get_bool("CACHE"),
        wg256_reduce_sum_fn("reduce_sum1", "sh_a", sg, true),
        wg256_entry("adaln_fwd_run", sg),
    )
}

pub(super) fn gen_adaln_bwd_dx(s: &Spec) -> String {
    let sg = s.is_subgroups();
    let vec = s.get_bool("VEC4");
    let w_f16 = s.is_f16() && s.get_bool("W_F16");
    let sc_f16 = s.is_f16() && s.get_bool("SC_F16");
    let n = if sg { 8 } else { 256 };
    let extra = if sg { REDUCE_EXTRA_SG } else { REDUCE_EXTRA_PORTABLE };
    format!(
        "{}{}{}const RMS: bool = false;\nconst CACHE_ROW: bool = {};\n{WGSL_LANE_SUM}{LANE_HELPERS}\
         var<workgroup> sh_a: array<f32, {n}>;\n\
         var<workgroup> sh_b: array<f32, {n}>;\n\
         var<workgroup> sh_c: array<f32, {n}>;\n\
         var<workgroup> sh_u: vec2<f32>;\n\
         {extra}{ADALN_BWD_DX_BODY}{}",
        vec_prelude_for(s),
        param_read_prelude("PW", "PW4", vec, w_f16),
        param_read_prelude("PSC", "PSC4", vec, sc_f16),
        s.get_bool("CACHE"),
        wg256_entry("adaln_bwd_dx_run", sg),
    )
}

/// Coalesced `(32, 8)` per-`(split, b, col)` reduction over sequence `S` for
/// `A = sum_s (g * x_hat)` and/or `C = sum_s g`.
/// Params: 0 = batch, 1 = s_len, 2 = units, 3 = col_groups, 4 = splits, 5 = chunk.
pub(super) fn gen_adaln_bwd_ac(spec: &Spec, two_out: bool) -> String {
    let pre = vec_prelude_for(spec);
    let pf = param_f32_prelude(spec.get_bool("VEC4"));
    let (out_binds, sh_decls, acc_decls, loop_body, sh_store, reduce_store) = if two_out {
        (
            "@group(0) @binding(4) var<storage, read_write> OUT_A: array<PF>;\n\
             @group(0) @binding(5) var<storage, read_write> OUT_C: array<PF>;",
            "var<workgroup> sh_a: array<vec4<f32>, 256>;\nvar<workgroup> sh_c: array<vec4<f32>, 256>;",
            "var aa = vec4<f32>(0.0); var ac = vec4<f32>(0.0);",
            "aa += gv * norm_xh(V4(X[idx]), STATS[row * 2u], STATS[row * 2u + 1u]); ac += gv;",
            "sh_a[slot] = aa; sh_c[slot] = ac;",
            format!(
                "let out_i = (sidx * batch + b) * units + col;\n\
                 OUT_A[out_i] = PFOUT({}); OUT_C[out_i] = PFOUT({});",
                sum8("sh_a"),
                sum8("sh_c")
            ),
        )
    } else {
        // MODE 0 = A (g * x_hat), MODE 1 = C (g).
        (
            "@group(0) @binding(4) var<storage, read_write> OUTB: array<PF>;",
            "var<workgroup> sh_v: array<vec4<f32>, 256>;",
            "var acc = vec4<f32>(0.0);",
            "if (MODE == 0u) { acc += gv * norm_xh(V4(X[idx]), STATS[row * 2u], STATS[row * 2u + 1u]); } else { acc += gv; }",
            "sh_v[slot] = acc;",
            format!("OUTB[(sidx * batch + b) * units + col] = PFOUT({});", sum8("sh_v")),
        )
    };
    format!(
        "{pre}{pf}const RMS: bool = false;\n{WGSL_LANE_SUM}{LANE_HELPERS}\n\
         @group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> G: array<E>;\n\
         @group(0) @binding(3) var<storage, read> STATS: array<f32>;\n\
         {out_binds}\n{sh_decls}\n\
         @compute @workgroup_size(32, 8)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
             let g = wid.y * nwg.x + wid.x;\n\
             let batch = pu(0u); let s_len = pu(1u); let units = pu(2u);\n\
             let col_groups = pu(3u); let splits = pu(4u); let chunk = pu(5u);\n\
             let cg = g % col_groups;\n\
             let rem = g / col_groups;\n\
             let b = rem % batch;\n\
             let sidx = rem / batch;\n\
             let col = cg * 32u + lid.x;\n\
             {acc_decls}\n\
             let valid = sidx < splits && col < units;\n\
             if (valid) {{\n\
                 let start = sidx * chunk;\n\
                 let end = min(start + chunk, s_len);\n\
                 for (var s = start + lid.y; s < end; s += 8u) {{\n\
                     let row = b * s_len + s;\n\
                     let idx = row * units + col;\n\
                     let gv = V4(G[idx]);\n\
                     {loop_body}\n\
                 }}\n\
             }}\n\
             let slot = lid.y * 32u + lid.x;\n\
             {sh_store}\n\
             workgroupBarrier();\n\
             if (lid.y == 0u && valid) {{\n\
                 {reduce_store}\n\
             }}\n\
         }}\n"
    )
}

/// Finishing pass combining split partials `PA`/`PC [splits, B, units]` with optional `W`/`B`
/// into `DSC` (`w * sum(A) + b * sum(C)`) and/or `DSH` (`sum(C)`).
/// Params: 0 = batch, 1 = units, 2 = splits.
pub(super) fn gen_adaln_bwd_mod_finish(spec: &Spec) -> String {
    let vec = spec.get_bool("VEC4");
    let w_f16 = spec.is_f16() && spec.get_bool("W_F16");
    let b_f16 = spec.is_f16() && spec.get_bool("B_F16");
    format!(
        "{}{}{}\n\
         @group(0) @binding(1) var<storage, read> PA: array<PF>;\n\
         @group(0) @binding(2) var<storage, read> PC: array<PF>;\n\
         @group(0) @binding(3) var<storage, read> W: array<PW>;\n\
         @group(0) @binding(4) var<storage, read> B: array<PB>;\n\
         @group(0) @binding(5) var<storage, read_write> DSC: array<PF>;\n\
         @group(0) @binding(6) var<storage, read_write> DSH: array<PF>;\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_index) lid: u32) {{\n\
             let idx = (wid.y * nwg.x + wid.x) * 256u + lid;\n\
             let batch = pu(0u); let units = pu(1u); let splits = pu(2u);\n\
             let total = batch * units;\n\
             if (idx >= total) {{ return; }}\n\
             let col = idx % units;\n\
             var sa = vec4<f32>(0.0);\n\
             var sc = vec4<f32>(0.0);\n\
             let need_a = (MODE & 1u) != 0u;\n\
             let need_c = (MODE & 2u) != 0u || (need_a && HAS_B);\n\
             for (var sp = 0u; sp < splits; sp += 1u) {{\n\
                 let p = sp * total + idx;\n\
                 if (need_a) {{ sa += PF4(PA[p]); }}\n\
                 if (need_c) {{ sc += PF4(PC[p]); }}\n\
             }}\n\
             if ((MODE & 1u) != 0u) {{\n\
                 var v = sa;\n\
                 if (HAS_W) {{ v *= PW4(W[col]); }}\n\
                 if (HAS_B) {{ v += PB4(B[col]) * sc; }}\n\
                 DSC[idx] = PFOUT(v);\n\
             }}\n\
             if ((MODE & 2u) != 0u) {{\n\
                 DSH[idx] = PFOUT(sc);\n\
             }}\n\
         }}\n",
        param_f32_prelude(vec),
        param_read_prelude("PW", "PW4", vec, w_f16),
        param_read_prelude("PB", "PB4", vec, b_f16),
    )
}

/// Finishing pass reducing `PA`/`PC [splits, B, units]` across `(splits, B)` weighted by `(1 + scale)`
/// into `DW [units]` and/or `DB [units]`.
/// Params: 0 = batch, 1 = units, 2 = splits, 3 = sc_off, 4 = sc_stride.
pub(super) fn gen_adaln_bwd_wb_finish(spec: &Spec) -> String {
    let vec = spec.get_bool("VEC4");
    let sc_f16 = spec.is_f16() && spec.get_bool("SC_F16");
    format!(
        "{}{}\n\
         @group(0) @binding(1) var<storage, read> PA: array<PF>;\n\
         @group(0) @binding(2) var<storage, read> PC: array<PF>;\n\
         @group(0) @binding(3) var<storage, read> SC: array<PSC>;\n\
         @group(0) @binding(4) var<storage, read_write> DW: array<PF>;\n\
         @group(0) @binding(5) var<storage, read_write> DB: array<PF>;\n\
         var<workgroup> sh_w: array<vec4<f32>, 256>;\n\
         var<workgroup> sh_b: array<vec4<f32>, 256>;\n\
         @compute @workgroup_size(32, 8)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
             let g = wid.y * nwg.x + wid.x;\n\
             let batch = pu(0u); let units = pu(1u); let splits = pu(2u);\n\
             let sc_off = pu(3u); let sc_stride = pu(4u);\n\
             let col = g * 32u + lid.x;\n\
             var aw = vec4<f32>(0.0);\n\
             var ab = vec4<f32>(0.0);\n\
             let valid = col < units;\n\
             if (valid) {{\n\
                 let total_sb = splits * batch;\n\
                 for (var sb = lid.y; sb < total_sb; sb += 8u) {{\n\
                     let b = sb % batch;\n\
                     var sf = vec4<f32>(1.0);\n\
                     if (HAS_SC) {{ sf += PSC4(SC[sc_off + b * sc_stride + col]); }}\n\
                     let p = sb * units + col;\n\
                     if ((MODE & 1u) != 0u) {{ aw += sf * PF4(PA[p]); }}\n\
                     if ((MODE & 2u) != 0u) {{ ab += sf * PF4(PC[p]); }}\n\
                 }}\n\
             }}\n\
             let slot = lid.y * 32u + lid.x;\n\
             sh_w[slot] = aw;\n\
             sh_b[slot] = ab;\n\
             workgroupBarrier();\n\
             if (lid.y == 0u && valid) {{\n\
                 if ((MODE & 1u) != 0u) {{ DW[col] = PFOUT({}); }}\n\
                 if ((MODE & 2u) != 0u) {{ DB[col] = PFOUT({}); }}\n\
             }}\n\
         }}\n",
        param_f32_prelude(vec),
        param_read_prelude("PSC", "PSC4", vec, sc_f16),
        sum8("sh_w"),
        sum8("sh_b"),
    )
}
