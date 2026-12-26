// Shared detection math helpers (assigner, loss, decode, kernels/detect.rs).
// Transcendentals use basic arithmetic for cross-adapter CPU parity (`fexp`, `log1p_unit`, `atan_wh`).

const DET_NONE: u32 = 0xffffffffu;

fn is_finite_f(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }
fn is_nan_f(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }
// Materialize quiet NaN at runtime (`let` avoids WGSL const-eval rejection of `NaN` in Chrome Dawn/Tint).
fn qnan_f() -> f32 { let bits = 0x7fc00000u; return bitcast<f32>(bits); }

fn fexp(x: f32) -> f32 {
    let xc = clamp(x, -104.0, 89.0);
    let z = fma(xc, 1.442695041, 12582912.0);
    let n = z - 12582912.0;
    let r = fma(n, 2.1219444e-4, fma(n, -0.6933594, xc));
    var p = 8.290312e-3;
    p = fma(p, r, 4.1897953e-2);
    p = fma(p, r, 1.6667636e-1);
    p = fma(p, r, 4.999915e-1);
    p = fma(p, r, 9.999997e-1);
    let y = fma(p, r, 1.0);
    let ni = bitcast<i32>(z) - 0x4b400000;
    let n1 = ni >> 1u;
    let n2 = ni - n1;
    return (y * bitcast<f32>(u32(n1 + 127) << 23u)) * bitcast<f32>(u32(n2 + 127) << 23u);
}

// ln(1 + e) for e in [0, 1] (4-term Remez on z^2, z = e / (2 + e)).
fn log1p_unit(e: f32) -> f32 {
    let z = e / (2.0 + e);
    let z2 = z * z;
    var s = 1.3893566e-1;
    s = fma(s, z2, 1.402164e-1);
    s = fma(s, z2, 2.0009655e-1);
    s = fma(s, z2, 3.3333224e-1);
    let u = 2.0 * z;
    return fma(u * z2, s, u);
}

fn softplus_f(x: f32) -> f32 { return max(x, 0.0) + log1p_unit(fexp(-abs(x))); }

// Stable sigmoid matching f32 underflow-to-zero for x <= -88.72284.
fn sigmoid_f(x: f32) -> f32 {
    if (is_nan_f(x)) { return x; }
    if (x <= -88.72284) { return 0.0; }
    let e = fexp(-abs(x));
    let r = 1.0 / (1.0 + e);
    return select(e * r, r, x >= 0.0);
}

// Fuses class probability `p_cls` with IoU quality `p_iou` in f32 (`detect.wgsl`, `sites_decode_iou.wgsl`).
fn fuse_cls_iou_f(p_cls: f32, p_iou: f32, iou_fac: f32, iou_alpha: f32, has_iou: u32) -> f32 {
    if (has_iou == 0u) { return p_cls; }
    if (iou_alpha == 0.5) { return sqrt(p_cls * p_iou); }
    if (p_cls <= 0.0) { return 0.0; }
    if (p_cls >= 1.0) { return iou_fac; }
    return pow(p_cls, 1.0 - iou_alpha) * iou_fac;
}

// Branch-free 3-region Remez atan(w / h), finite when h == 0.
fn atan_wh(w: f32, h: f32) -> f32 {
    let aw = abs(w);
    let ah = abs(h);
    let gt_hi = aw > 2.414213562 * ah;
    let gt_lo = aw > 0.414213562 * ah;
    let y0 = select(select(0.0, 0.785398163, gt_lo), 1.570796327, gt_hi);
    let num = select(select(aw, aw - ah, gt_lo), -ah, gt_hi);
    let den = select(select(ah, aw + ah, gt_lo), aw, gt_hi);
    let x = select(num / den, 0.0, den == 0.0);
    let z = x * x;
    var p = 8.05374449538e-2;
    p = fma(p, z, -1.38776856032e-1);
    p = fma(p, z, 1.99777106478e-1);
    p = fma(p, z, -3.33329491539e-1);
    let y = y0 + fma(p * z, x, x);
    return select(y, -y, (w < 0.0) != (h < 0.0));
}

// CIoU of xyxy boxes matching folo-vision's `boxes::ciou_eps` (`V_K = 4 / pi^2` from `kernels/detect.rs`).
fn ciou_eps(a: vec4<f32>, b: vec4<f32>) -> f32 {
    let eps = 1e-7;
    let w1 = a.z - a.x;
    let h1 = a.w - a.y + eps;
    let w2 = b.z - b.x;
    let h2 = b.w - b.y + eps;
    let inter = max(min(a.z, b.z) - max(a.x, b.x), 0.0) * max(min(a.w, b.w) - max(a.y, b.y), 0.0);
    let iou = inter / (w1 * h1 + w2 * h2 - inter + eps);
    let cw = max(a.z, b.z) - min(a.x, b.x);
    let ch = max(a.w, b.w) - min(a.y, b.y);
    let c2 = cw * cw + ch * ch + eps;
    let dx = b.x + b.z - a.x - a.z;
    let dy = b.y + b.w - a.y - a.w;
    let rho2 = (dx * dx + dy * dy) / 4.0;
    let d = atan_wh(w2, h2) - atan_wh(w1, h1);
    let v = V_K * d * d;
    let alpha = v / (v - iou + (1.0 + eps));
    return iou - (rho2 / c2 + v * alpha);
}

// ln(z) for normal z >= 1 via exponent + log1p_unit(mantissa - 1).
fn log_ge1(z: f32) -> f32 {
    let bits = bitcast<u32>(z);
    let k = i32((bits >> 23u) & 0xffu) - 127;
    let f = bitcast<f32>((bits & 0x007fffffu) | 0x3f800000u);
    return f32(k) * 0.6931471805599453 + log1p_unit(f - 1.0);
}

// x^y for x >= 0, y >= 0, safe at x = 0 and specialized for y = 0, 1, 2.
fn pow_pos(x: f32, y: f32) -> f32 {
    if (y == 0.0) { return 1.0; }
    if (x <= 0.0) { return 0.0; }
    if (y == 2.0) { return x * x; }
    if (y == 1.0) { return x; }
    return pow(x, y);
}

fn iou_plain(a: vec4<f32>, b: vec4<f32>) -> f32 {
    let w1 = max(a.z - a.x, 0.0);
    let h1 = max(a.w - a.y, 0.0);
    let w2 = max(b.z - b.x, 0.0);
    let h2 = max(b.w - b.y, 0.0);
    let inter = max(min(a.z, b.z) - max(a.x, b.x), 0.0) * max(min(a.w, b.w) - max(a.y, b.y), 0.0);
    return inter / (w1 * h1 + w2 * h2 - inter + 1e-7);
}

fn nwd_box(a: vec4<f32>, b: vec4<f32>, c: f32) -> f32 {
    let dcx = 0.5 * (a.x + a.z - b.x - b.z);
    let dcy = 0.5 * (a.y + a.w - b.y - b.w);
    let dw = (a.z - a.x) - (b.z - b.x);
    let dh = (a.w - a.y) - (b.w - b.y);
    return fexp(-sqrt(dcx * dcx + dcy * dcy + 0.25 * (dw * dw + dh * dh) + 1e-6) / c);
}

fn nwd_lambda(gt_w_px: f32, gt_h_px: f32, weight: f32) -> f32 {
    if (weight <= 0.0) { return 0.0; }
    return weight * fexp(-(max(gt_w_px, 0.0) * max(gt_h_px, 0.0)) / (24.0 * 24.0));
}

// STAL small-target predicate matching folo-vision's `assign::is_stal_small`.
fn is_stal_small(gt: vec4<f32>, stal_min_px: f32) -> bool {
    if (!is_finite_f(stal_min_px) || !(stal_min_px > 0.0)) { return false; }
    if (!is_finite_f(gt.x) || !is_finite_f(gt.y) || !is_finite_f(gt.z) || !is_finite_f(gt.w)) { return false; }
    let w = gt.z - gt.x;
    let h = gt.w - gt.y;
    if (!(w > 0.0 && h > 0.0)) { return false; }
    let area = w * h;
    return is_finite_f(area) && area > 0.0 && sqrt(area) < stal_min_px;
}

// Scale constant `C` for STAL NWD similarity matching `assign::stal_nwd_scale`.
fn stal_nwd_scale(stal_min_px: f32) -> f32 { return max(stal_min_px * 0.8, 4.0); }

// Clamped finite NWD score in `[0.1, 1.0]` matching `assign::safe_stal_score`.
fn safe_stal_score(gt: vec4<f32>, pd: vec4<f32>, stal_c: f32) -> f32 {
    let dcx = 0.5 * (gt.x + gt.z - pd.x - pd.z);
    let dcy = 0.5 * (gt.y + gt.w - pd.y - pd.w);
    let dw = (gt.z - gt.x) - (pd.z - pd.x);
    let dh = (gt.w - gt.y) - (pd.w - pd.y);
    let dist = sqrt(dcx * dcx + dcy * dcy + 0.25 * (dw * dw + dh * dh) + 1e-6);
    if (!is_finite_f(dist)) { return 0.1; }
    let s = fexp(-dist / stal_c);
    return select(0.1, clamp(s, 0.1, 1.0), is_finite_f(s));
}

// Strict weak ordering for `(dist2, anchor)` pairs (nearest distance first, ties by smaller anchor).
fn dist_before(da: f32, aa: u32, db: f32, ab: u32) -> bool {
    if (ab == DET_NONE) { return aa != DET_NONE; }
    if (aa == DET_NONE) { return false; }
    if (da != db) { return da < db; }
    return aa < ab;
}

// Split raw IEEE-754 `bits` into `(m, e)` with `|m| in [1, 2)` and `x = m * 2^e` (never flushes subnormals).
fn norm_f32_bits(bits: u32) -> vec2<f32> {
    let exp_bits = (bits >> 23u) & 0xffu;
    let mant_bits = bits & 0x007fffffu;
    let sign_bit = bits & 0x80000000u;
    if (exp_bits == 0u) {
        if (mant_bits == 0u) { return vec2<f32>(0.0); }
        let shift = countLeadingZeros(mant_bits) - 8u;
        let m = bitcast<f32>(sign_bit | 0x3f800000u | ((mant_bits << shift) & 0x007fffffu));
        return vec2<f32>(m, f32(-126 - i32(shift)));
    }
    if (exp_bits == 255u) { return vec2<f32>(bitcast<f32>(bits), 0.0); }
    return vec2<f32>(bitcast<f32>(sign_bit | 0x3f800000u | mant_bits), f32(i32(exp_bits) - 127));
}

// Split finite `x` into `(m, e)` with `|m| in [1, 2)` and `x = m * 2^e` via integer bits (FTZ-safe).
fn norm_f32(x: f32) -> vec2<f32> { return norm_f32_bits(bitcast<u32>(x)); }

// Pack non-negative exponent-split `(m, e)` into exact IEEE-754 RNE `f32` bits, preserving subnormals down to 2^-149.
fn pack_pos_f32_bits(a: vec2<f32>) -> u32 {
    if (!(a.x > 0.0)) { return 0u; }
    if (!is_finite_f(a.x)) { return bitcast<u32>(a.x); }
    if (a.y < -150.0) { return 0u; }
    if (a.y > 127.0) { return 0x7f800000u; }
    let e = i32(a.y);
    if (e >= -126) {
        return (u32(e + 127) << 23u) | (bitcast<u32>(a.x) & 0x007fffffu);
    }
    let sig = 0x00800000u | (bitcast<u32>(a.x) & 0x007fffffu);
    let shift = u32(-126 - e);
    let q = sig >> shift;
    let rem = sig & ((1u << shift) - 1u);
    let half = 1u << (shift - 1u);
    let round_up = rem > half || (rem == half && (q & 1u) != 0u);
    return q + select(0u, 1u, round_up);
}

fn sqrt_split(x: vec2<f32>) -> vec2<f32> {
    if (!(x.x > 0.0)) { return vec2<f32>(0.0); }
    var m = x.x;
    var e = i32(x.y);
    if ((e & 1) != 0) { m = m * 2.0; e = e - 1; }
    let n = norm_f32(sqrt(m));
    return vec2<f32>(n.x, n.y + f32(e / 2));
}

fn pow_int_split(base_in: vec2<f32>, e_in: u32) -> vec2<f32> {
    var r = vec2<f32>(1.0, 0.0);
    var b = base_in;
    var e = e_in;
    while (e > 0u) {
        if ((e & 1u) == 1u) { r = mul_split(r, b); }
        b = mul_split(b, b);
        e = e >> 1u;
    }
    return r;
}

fn pow_gen_split(x: vec2<f32>, y: f32) -> vec2<f32> {
    if (y == 0.0) { return vec2<f32>(1.0, 0.0); }
    if (!(x.x > 0.0)) { return vec2<f32>(0.0); }
    let ey = (x.y + log_ge1(x.x) * 1.442695041) * y;
    if (!is_finite_f(ey) || ey < -160.0) { return vec2<f32>(0.0); }
    if (ey > 160.0) { return vec2<f32>(1.0, 160.0); }
    let k = floor(ey);
    let v = fexp((ey - k) * 0.6931471805599453);
    let n = norm_f32(v);
    return vec2<f32>(n.x, n.y + k);
}

// Exact `x * 2^e` across full exponent range without intermediate overflow/underflow.
fn mul_pow2(x: f32, e: i32) -> f32 {
    if (x == 0.0) { return 0.0; }
    if (!is_finite_f(x)) { return x; }
    var v = x;
    var r = e;
    if (r > 127) { v = v * bitcast<f32>(0x7f000000u); r = r - 127; }
    if (r > 127) { v = v * bitcast<f32>(0x7f000000u); r = r - 127; }
    if (r < -126) { v = v * bitcast<f32>(0x00800000u); r = r + 126; }
    if (r < -126) { v = v * bitcast<f32>(0x00800000u); r = r + 126; }
    return v * bitcast<f32>(u32(clamp(r, -126, 127) + 127) << 23u);
}

// `exp(x)` for `x <= 0` in exponent-split `(m, e)` form (`(0, 0)` for `x <= -700.0`).
fn exp_split_neg(x: f32) -> vec2<f32> {
    if (x <= -700.0) { return vec2<f32>(0.0); }
    let n = round(x * 1.442695041);
    let r = x - n * 0.6933594 - n * -2.1219444e-4;
    var p = 1.9875691e-4;
    p = p * r + 1.3981999e-3;
    p = p * r + 8.333452e-3;
    p = p * r + 4.1665796e-2;
    p = p * r + 1.6666665e-1;
    p = p * r + 0.5;
    let yn = norm_f32(p * r * r + r + 1.0);
    return vec2<f32>(yn.x, yn.y + n);
}

fn add_split(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    if (!is_finite_f(a.x) || !is_finite_f(b.x)) { return vec2<f32>(a.x + b.x, 0.0); }
    if (a.x == 0.0) { return b; }
    if (b.x == 0.0) { return a; }
    var hi = a;
    var lo = b;
    if (b.y > a.y) { hi = b; lo = a; }
    let diff = i32(hi.y) - i32(lo.y);
    if (diff > 26) { return hi; }
    let s = hi.x + mul_pow2(lo.x, -diff);
    if (s == 0.0) { return vec2<f32>(0.0); }
    let sn = norm_f32(s);
    return vec2<f32>(sn.x, sn.y + hi.y);
}

fn mul_split(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    if (!is_finite_f(a.x) || !is_finite_f(b.x)) { return vec2<f32>(a.x * b.x, 0.0); }
    if (a.x == 0.0 || b.x == 0.0) { return vec2<f32>(0.0); }
    let pn = norm_f32(a.x * b.x);
    return vec2<f32>(pn.x, pn.y + a.y + b.y);
}

fn div_split(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    if (!is_finite_f(a.x) || !is_finite_f(b.x) || b.x == 0.0) { return vec2<f32>(a.x / b.x, 0.0); }
    if (a.x == 0.0) { return vec2<f32>(0.0); }
    let qn = norm_f32(a.x / b.x);
    return vec2<f32>(qn.x, qn.y + a.y - b.y);
}

fn split_to_f32(a: vec2<f32>) -> f32 {
    if (!is_finite_f(a.x)) { return a.x; }
    if (a.x == 0.0 || a.y < -160.0) { return 0.0; }
    if (a.y > 160.0) { return mul_pow2(a.x, 200); }
    return mul_pow2(a.x, i32(a.y));
}

fn scaled_edge_u(dx: f32, q_m: f32, e_q: i32) -> f32 {
    if (dx == 0.0) { return 0.0; }
    let dn = norm_f32(dx);
    return mul_pow2(dn.x * q_m, i32(dn.y) + e_q);
}

// Rational-Focal Edge-Decoupled IoU loss (R-PIoU) with overflow-safe exponent-split scaling.
fn rpiou_loss_f(a: vec4<f32>, b: vec4<f32>, beta: f32, kappa: f32, delta0: f32) -> f32 {
    let eps = 1e-7;
    let w1 = max(a.z - a.x, 0.0); let h1 = max(a.w - a.y, 0.0);
    let w2 = max(b.z - b.x, 0.0); let h2 = max(b.w - b.y, 0.0);
    let area1 = w1 * h1; let area2 = w2 * h2;
    let inter = max(min(a.z, b.z) - max(a.x, b.x), 0.0) * max(min(a.w, b.w) - max(a.y, b.y), 0.0);
    let uni = area1 + area2 - inter + eps;
    let focal_iou = ((max(area1 - inter, 0.0) + max(area2 - inter, 0.0) + eps) / uni) * (1.0 + beta * (inter / uni));
    let rkn = norm_f32(sqrt(kappa));
    let sx = max(w2, delta0); let sy = max(h2, delta0);
    let sxn = norm_f32(sx); let syn = norm_f32(sy);
    let wx = w2 / sx; let dx_f = delta0 / sx;
    let hy = h2 / sy; let dy_f = delta0 / sy;
    let q_xm = rkn.x / sxn.x; let e_qx = i32(rkn.y) - i32(sxn.y);
    let q_ym = rkn.x / syn.x; let e_qy = i32(rkn.y) - i32(syn.y);
    let ux1 = scaled_edge_u(a.x - b.x, q_xm, e_qx); let ux2 = scaled_edge_u(a.z - b.z, q_xm, e_qx);
    let uy1 = scaled_edge_u(a.y - b.y, q_ym, e_qy); let uy2 = scaled_edge_u(a.w - b.w, q_ym, e_qy);
    let ke2_raw = 0.25 * ((ux1 * ux1 + ux2 * ux2) / (wx * wx + dx_f * dx_f) + (uy1 * uy1 + uy2 * uy2) / (hy * hy + dy_f * dy_f));
    let ke2 = select(1e16, min(ke2_raw, 1e16), is_finite_f(ke2_raw));
    let edge_pen = select(1.0, ke2 * (1.0 / (1.0 + ke2)), is_finite_f(ke2_raw));
    return focal_iou + edge_pen;
}

// Overflow-safe `(q(u), u * q(u))` where `q(u) = (1 + u^2)^(-1/2)`.
fn inv_sqrt_1p_sq(u: f32) -> vec2<f32> {
    let au = abs(u);
    if (au > 1e4) { return vec2<f32>(1.0 / au, select(-1.0, 1.0, u >= 0.0)); }
    let q = 1.0 / sqrt(1.0 + u * u);
    return vec2<f32>(q, u * q);
}

fn sae_phi(qt: vec2<f32>) -> f32 { return (qt.y * qt.y) / (1.0 + qt.x); }

// Scale-normalized Algebraic Edge IoU loss (S-AEIoU).
fn saeiou_loss_f(a: vec4<f32>, b: vec4<f32>, beta: f32, kappa: f32, delta0: f32) -> f32 {
    let w1 = max(a.z - a.x, 0.0); let h1 = max(a.w - a.y, 0.0);
    let w2 = max(b.z - b.x, 0.0); let h2 = max(b.w - b.y, 0.0);
    let mx = max(w1, w2); let my = max(h1, h2);
    let inv_sx = select(1.0, 1.0 / mx, mx > 1e6);
    let inv_sy = select(1.0, 1.0 / my, my > 1e6);
    let w1s = w1 * inv_sx; let w2s = w2 * inv_sx;
    let h1s = h1 * inv_sy; let h2s = h2 * inv_sy;
    let iws = max(min(a.z, b.z) - max(a.x, b.x), 0.0) * inv_sx;
    let ihs = max(min(a.w, b.w) - max(a.y, b.y), 0.0) * inv_sy;
    let area1 = w1s * h1s; let area2 = w2s * h2s; let inter = iws * ihs;
    let eps_eff = max(1e-7 * inv_sx * inv_sy, 1e-30);
    let uni = area1 + area2 - inter + eps_eff;
    let deficit = max(area1 - inter, 0.0) + max(area2 - inter, 0.0) + eps_eff;
    let focal_iou = (deficit / uni) * (1.0 + beta * (inter / uni));
    let sc_d = select(1.0, 1e-20, max(max(w2, h2), delta0) > 1e18);
    let sx_n = w2 * sc_d + delta0 * sc_d; let sy_n = h2 * sc_d + delta0 * sc_d;
    let inv_sum_n = 1.0 / (sx_n + sy_n);
    let sc_x = select(1.0, 1e-20, max(w2, delta0) > 1e18);
    let sc_y = select(1.0, 1e-20, max(h2, delta0) > 1e18);
    let sx_x = w2 * sc_x + delta0 * sc_x; let sy_y = h2 * sc_y + delta0 * sc_y;
    let rk = sqrt(kappa);
    let phi_x = sae_phi(inv_sqrt_1p_sq(rk * ((a.x * sc_x - b.x * sc_x) / sx_x)))
        + sae_phi(inv_sqrt_1p_sq(rk * ((a.z * sc_x - b.z * sc_x) / sx_x)));
    let phi_y = sae_phi(inv_sqrt_1p_sq(rk * ((a.y * sc_y - b.y * sc_y) / sy_y)))
        + sae_phi(inv_sqrt_1p_sq(rk * ((a.w * sc_y - b.w * sc_y) / sy_y)));
    return focal_iou + 0.25 * (2.0 * sx_n * inv_sum_n * phi_x + 2.0 * sy_n * inv_sum_n * phi_y);
}
