// Single-dispatch fused QK-RMSNorm + 2-D spatial RoPE over dense `[B, H, T, D]` (`T = grid_h * grid_w`, `D = 4 * q`).
// `kernels/vision/rope_norm.rs` prepends scalar I/O (`XE/XL/XS`, `WE/WL`, `TE/TL`) and bindings 1..=7.
// Spec: GRP (8|16|32|64|256), CACHE, HAS_W, X_F16, W_F16, T_F16. Params: 0=total_rows, 1=grid_h, 2=grid_w, 3=q, 4=inv_d, 5=eps, 6=sqrt(eps).
const ITEMS_PER_WG: u32 = 256u / GRP;
var<workgroup> sh_ss: array<f32, 256>;
var<workgroup> sh_am: array<f32, 256>;
var<workgroup> sh_any_scale: atomic<u32>;
var<workgroup> sh_scale_flag: u32;

fn qkr_is_fin1(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) < 0x7f800000u; }
fn qkr_amax2_or_inf(a: f32, b: f32) -> f32 {
    let m = max(bitcast<u32>(a) & 0x7fffffffu, bitcast<u32>(b) & 0x7fffffffu);
    return bitcast<f32>(min(m, 0x7f800000u)); // NaN -> +inf, at run time: Tint rejects a constant infinity
}
fn qkr_red_sum_max(lid: u32, lane: u32, s: f32, am: f32) -> vec2<f32> {
    sh_ss[lid] = s; sh_am[lid] = am; workgroupBarrier();
    for (var step = GRP >> 1u; step > 0u; step >>= 1u) {
        if (lane < step) { sh_ss[lid] += sh_ss[lid + step]; sh_am[lid] = max(sh_am[lid], sh_am[lid + step]); }
        workgroupBarrier();
    }
    let base = lid - lane; return vec2<f32>(sh_ss[base], sh_am[base]);
}
fn qkr_red_sum(lid: u32, lane: u32, s: f32) -> f32 {
    sh_ss[lid] = s; workgroupBarrier();
    for (var step = GRP >> 1u; step > 0u; step >>= 1u) { if (lane < step) { sh_ss[lid] += sh_ss[lid + step]; } workgroupBarrier(); }
    return sh_ss[lid - lane];
}
fn qkr_pair_i0(k: u32, q: u32) -> u32 { let is_w = k >= q; return select(k, 2u * q + (k - q), is_w); }
fn qkr_store_pair(base: u32, q: u32, h_base: u32, w_base: u32, k: u32, n0_in: f32, n1_in: f32) {
    let is_w = k >= q; let jj = select(k, k - q, is_w); let i0 = select(jj, 2u * q + jj, is_w); let i1 = i0 + q;
    var n0 = n0_in; var n1 = n1_in; if (HAS_W) { n0 *= WL(W[i0]); n1 *= WL(W[i1]); }
    var c: f32; var s: f32;
    if (is_w) { c = TL(COS_W[w_base + jj]); s = TL(SIN_W[w_base + jj]); } else { c = TL(COS_H[h_base + jj]); s = TL(SIN_H[h_base + jj]); }
    Y[base + i0] = XS(n0 * c - n1 * s); Y[base + i1] = XS(n0 * s + n1 * c);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    if (lid == 0u) { atomicStore(&sh_any_scale, 0u); }
    let total_rows = pu(0u); let grid_h = pu(1u); let grid_w = pu(2u); let q = pu(3u);
    let inv_d = pf(4u); let eps = pf(5u); let eps_sqrt = pf(6u); let d = 4u * q; let pairs = 2u * q;
    let item = lid / GRP; let lane = lid - item * GRP; let row = (wid.y * nwg.x + wid.x) * ITEMS_PER_WG + item;
    let valid = row < total_rows; let base = row * d;
    let row_bh = row / grid_w; let xi = row - row_bh * grid_w; let yi = row_bh % grid_h;
    let h_base = yi * q; let w_base = xi * q;
    let k0 = lane; let k1 = lane + GRP; let h0 = valid && k0 < pairs; let h1 = valid && k1 < pairs;
    var a0 = 0.0; var b0 = 0.0; var a1 = 0.0; var b1 = 0.0; var ss = 0.0; var am = 0.0;
    if (CACHE) {
        if (h0) { let i0 = qkr_pair_i0(k0, q); a0 = XL(X[base + i0]); b0 = XL(X[base + i0 + q]); ss += a0 * a0 + b0 * b0; am = max(am, qkr_amax2_or_inf(a0, b0)); }
        if (h1) { let i0 = qkr_pair_i0(k1, q); a1 = XL(X[base + i0]); b1 = XL(X[base + i0 + q]); ss += a1 * a1 + b1 * b1; am = max(am, qkr_amax2_or_inf(a1, b1)); }
    } else if (valid) {
        for (var k = lane; k < pairs; k += GRP) {
            let i0 = qkr_pair_i0(k, q); let a = XL(X[base + i0]); let b = XL(X[base + i0 + q]);
            ss += a * a + b * b; am = max(am, qkr_amax2_or_inf(a, b));
        }
    }
    let sm = qkr_red_sum_max(lid, lane, ss, am); let ms = sm.x * inv_d;
    let need_scale = valid && qkr_is_fin1(sm.y) && (!qkr_is_fin1(sm.x) || (ms < 1e-30 && eps < 1e-30)) && sm.y > 0.0;
    if (need_scale && lane == 0u) { atomicStore(&sh_any_scale, 1u); }
    workgroupBarrier();
    if (lid == 0u) { sh_scale_flag = atomicLoad(&sh_any_scale); }
    let rstd = inverseSqrt(ms + eps); var shift_s = 0i; var inv_adj = 1.0; var inv_rms_s = rstd;
    if (workgroupUniformLoad(&sh_scale_flag) != 0u) {
        var usq = 0.0;
        if (need_scale) {
            let scale = max(sm.y, eps_sqrt); shift_s = select(select(0i, 64i, scale < 1e-18), -64i, scale > 1e18);
            inv_adj = 1.0 / ldexp(scale, shift_s);
            if (CACHE) {
                if (h0) { let ua = ldexp(a0, shift_s) * inv_adj; let ub = ldexp(b0, shift_s) * inv_adj; usq += ua * ua + ub * ub; }
                if (h1) { let ua = ldexp(a1, shift_s) * inv_adj; let ub = ldexp(b1, shift_s) * inv_adj; usq += ua * ua + ub * ub; }
            } else {
                for (var k = lane; k < pairs; k += GRP) {
                    let i0 = qkr_pair_i0(k, q); let ua = ldexp(XL(X[base + i0]), shift_s) * inv_adj; let ub = ldexp(XL(X[base + i0 + q]), shift_s) * inv_adj;
                    usq += ua * ua + ub * ub;
                }
            }
        }
        let us = qkr_red_sum(lid, lane, usq);
        if (need_scale) { let es = ldexp(eps_sqrt, shift_s) * inv_adj; let var_u = us * inv_d + es * es; inv_rms_s = select(inverseSqrt(var_u), 0.0, var_u == 0.0 && eps > 0.0); }
    }
    if (!valid) { return; }
    if (CACHE) {
        if (need_scale) {
            if (h0) { qkr_store_pair(base, q, h_base, w_base, k0, (ldexp(a0, shift_s) * inv_adj) * inv_rms_s, (ldexp(b0, shift_s) * inv_adj) * inv_rms_s); }
            if (h1) { qkr_store_pair(base, q, h_base, w_base, k1, (ldexp(a1, shift_s) * inv_adj) * inv_rms_s, (ldexp(b1, shift_s) * inv_adj) * inv_rms_s); }
        } else {
            if (h0) { qkr_store_pair(base, q, h_base, w_base, k0, a0 * rstd, b0 * rstd); }
            if (h1) { qkr_store_pair(base, q, h_base, w_base, k1, a1 * rstd, b1 * rstd); }
        }
    } else if (need_scale) {
        for (var k = lane; k < pairs; k += GRP) {
            let i0 = qkr_pair_i0(k, q);
            qkr_store_pair(base, q, h_base, w_base, k, (ldexp(XL(X[base + i0]), shift_s) * inv_adj) * inv_rms_s, (ldexp(XL(X[base + i0 + q]), shift_s) * inv_adj) * inv_rms_s);
        }
    } else {
        for (var k = lane; k < pairs; k += GRP) { let i0 = qkr_pair_i0(k, q); qkr_store_pair(base, q, h_base, w_base, k, XL(X[base + i0]) * rstd, XL(X[base + i0 + q]) * rstd); }
    }
}
