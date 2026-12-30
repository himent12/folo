// Detection loss, box + DFL terms (docs/MODEL.md §7.4) per pick slot; specialized by `kernels/detect.rs` (`gen_box`),
// which also emits the logit type `TB` (f32 or f16) with its load `LB` and gradient store `SB`.
// MODE 0 writes OUT[5s..5s+5] = (box, DFL CE, OT-DFL split (m, e), CRPS-DFL), one thread per slot.
// MODE 1 writes d(loss)/d(box_raw), one thread per slot and side.
// Params: 0 = slots, 1 = A, 2 = G, 3 = gt box off, 4 = top clamp, 5 = nwd_w, 6 = box_kind,
//         7 = rpiou_beta, 8 = rpiou_kappa, 9 = rpiou_delta, 10 = dfl_ot_w, 11 = box_gain, 12 = dfl_gain, 13 = dfl_crps_w.
@group(0) @binding(1) var<storage, read> BOX: array<TB>;
@group(0) @binding(2) var<storage, read> META: array<u32>;
@group(0) @binding(3) var<storage, read> PICK: array<u32>;
@group(0) @binding(4) var<storage, read> SLOT: array<u32>;
// @if FWD
@group(0) @binding(5) var<storage, read_write> OUT: array<f32>;
// @else
@group(0) @binding(5) var<storage, read_write> OUT: array<TB>;
// @endif
@group(0) @binding(6) var<storage, read> STATS: array<f32>;
@group(0) @binding(7) var<storage, read> GRAD: array<f32>;

// @if NEED_SPLIT_HELPERS
const OT_SHIFT: f32 = 5.960464477539063e-8; // 2^-24
fn safe_exp_diff(a: f32, b: f32) -> f32 {
    if (a * OT_SHIFT - b * OT_SHIFT <= -100.0 * OT_SHIFT) { return 0.0; }
    return fexp(a - b);
}
fn exp_diff_split(a: f32, b: f32) -> vec2<f32> {
    if (a * OT_SHIFT - b * OT_SHIFT <= -700.0 * OT_SHIFT) { return vec2<f32>(0.0); }
    return exp_split_neg(a - b);
}
fn safe_exp_neg(d: f32) -> f32 { return select(0.0, fexp(d), d > -100.0); }
// @endif

// @if OT
fn lse_push(s: vec2<f32>, x: f32) -> vec2<f32> {
    if (x > s.x) { return vec2<f32>(x, s.y * safe_exp_diff(s.x, x) + 1.0); }
    return vec2<f32>(s.x, s.y + safe_exp_diff(x, s.x));
}
// Per cut c (bins 0..=c | c+1..R): running log-sum-exp states (max, scaled sum) of both parts, one scan each.
fn ot_cut_states(base: u32, sb: u32, na: u32, pre: ptr<function, array<vec2<f32>, R>>, suf: ptr<function, array<vec2<f32>, R>>) {
    var st = vec2<f32>(LB(BOX[base + sb * na]), 1.0); (*pre)[0] = st;
    for (var c = 1u; c + 1u < R; c++) { st = lse_push(st, LB(BOX[base + (sb + c) * na])); (*pre)[c] = st; }
    st = vec2<f32>(LB(BOX[base + (sb + R - 1u) * na]), 1.0); var c = R - 2u; (*suf)[c] = st;
    while (c > 0u) { st = lse_push(st, LB(BOX[base + (sb + c) * na])); c = c - 1u; (*suf)[c] = st; }
}
fn ot_prefix_suffix(p: ptr<function, array<f32, R>>, out: ptr<function, array<f32, R>>, ju: u32) -> f32 {
    var f_acc = 0.0; for (var k = 0u; k < ju; k++) { f_acc = f_acc + (*p)[k]; (*out)[k] = f_acc; }
    var s_acc = 0.0; var kr = R - 1u;
    while (kr > ju) { s_acc = s_acc + (*p)[kr]; kr = kr - 1u; (*out)[kr] = s_acc; }
    return f_acc;
}
// @endif

// @if OT_FWD
fn ot_softplus_split(m_e: f32, a_e: f32, m_r: f32, a_r: f32) -> vec2<f32> {
    let dm_s = m_e * OT_SHIFT - m_r * OT_SHIFT; let dl = log_ge1(a_e) - log_ge1(a_r);
    if (dm_s > 100.0 * OT_SHIFT) { let n = norm_f32(dm_s + dl * OT_SHIFT); return vec2<f32>(n.x, n.y + 24.0); }
    if (dm_s < -710.0 * OT_SHIFT) { return vec2<f32>(0.0); }
    let delta = (m_e - m_r) + dl;
    if (delta >= 0.0) { return norm_f32(delta + log1p_unit(safe_exp_neg(-delta))); }
    if (delta > -20.0) { return norm_f32(log1p_unit(fexp(delta))); }
    return exp_split_neg(delta);
}
// @endif

// @if OT_BWD
fn ot_sigmoid_split(m_e: f32, a_e: f32, m_r: f32, a_r: f32) -> vec2<f32> {
    let dm_s = m_e * OT_SHIFT - m_r * OT_SHIFT;
    if (dm_s > 100.0 * OT_SHIFT) { return vec2<f32>(1.0, 0.0); }
    if (dm_s < -710.0 * OT_SHIFT) { return vec2<f32>(0.0); }
    let delta = (m_e - m_r) + (log_ge1(a_e) - log_ge1(a_r));
    if (delta >= 0.0) { return norm_f32(1.0 / (1.0 + safe_exp_neg(-delta))); }
    if (delta > -20.0) { let e = fexp(delta); return norm_f32(e / (1.0 + e)); }
    return exp_split_neg(delta);
}
// @endif

// @if RPIOU_BWD_SPLIT
fn rpiou_edge_split(sign_s: f32, u: f32, denom: f32, in1: vec2<f32>, q_m: f32, e_q: i32, gn: vec2<f32>) -> vec2<f32> {
    if (u == 0.0 || gn.x == 0.0) { return vec2<f32>(0.0); }
    let qn = norm_f32(q_m);
    let base = mul_split(mul_split(norm_f32(u / denom), mul_split(in1, in1)), vec2<f32>(qn.x, qn.y + f32(e_q)));
    let res = mul_split(base, gn);
    return vec2<f32>(sign_s * res.x, res.y);
}
// @endif

// @if BWD
fn w_min(a: f32, b: f32) -> f32 { return select(select(0.0, 0.5, a == b), 1.0, a < b); }
fn w_max(a: f32, b: f32) -> f32 { return select(select(0.0, 0.5, a == b), 1.0, a > b); }
// @if SPLIT_JAC
fn focal_iou_grad(pd: vec4<f32>, tb: vec4<f32>, beta: f32, inv_sx: f32, inv_sy: f32, eps_eff: f32) -> vec4<f32> {
    let w1s = max(pd.z - pd.x, 0.0) * inv_sx; let h1s = max(pd.w - pd.y, 0.0) * inv_sy;
    let w2s = max(tb.z - tb.x, 0.0) * inv_sx; let h2s = max(tb.w - tb.y, 0.0) * inv_sy;
    let ix = min(pd.z, tb.z) - max(pd.x, tb.x); let iy = min(pd.w, tb.w) - max(pd.y, tb.y);
    let iws = max(ix, 0.0) * inv_sx; let ihs = max(iy, 0.0) * inv_sy;
    let area1 = w1s * h1s; let area2 = w2s * h2s; let inter = iws * ihs;
    let inv_uni = 1.0 / (area1 + area2 - inter + eps_eff);
    let deficit = max(area1 - inter, 0.0) + max(area2 - inter, 0.0) + eps_eff;
    let g_u = -(1.0 - beta + 2.0 * beta * (inter * inv_uni)) * inv_uni;
    let gx = g_u * inv_sx; let gy = g_u * inv_sy;
    let h1_a = select(0.0, h1s, pd.z > pd.x); let w1_a = select(0.0, w1s, pd.w > pd.y);
    let cx1 = select(0.0, w_max(pd.x, tb.x), ix > 0.0); let cx2 = select(0.0, w_min(pd.z, tb.z), ix > 0.0);
    let cy1 = select(0.0, w_max(pd.y, tb.y), iy > 0.0); let cy2 = select(0.0, w_min(pd.w, tb.w), iy > 0.0);
    return vec4<f32>(
        gx * ((inter * (2.0 * cx1 * ihs - h1_a) + deficit * (cx1 * ihs)) * inv_uni),
        gy * ((inter * (2.0 * cy1 * iws - w1_a) + deficit * (cy1 * iws)) * inv_uni),
        gx * ((inter * (2.0 * cx2 * ihs - h1_a) + deficit * (cx2 * ihs)) * inv_uni),
        gy * ((inter * (2.0 * cy2 * iws - w1_a) + deficit * (cy2 * iws)) * inv_uni),
    );
}
// @if SAFE_SPLIT
fn safe_prob_split(x: f32, m: f32, inv_z: f32, z_sp: vec2<f32>) -> vec2<f32> {
    let q = fexp(x - m) * inv_z;
    if (q < 1e-30) { return div_split(exp_diff_split(x, m), z_sp); }
    return norm_f32(q);
}
// @endif
// @endif
// @endif

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
// @if FWD
    let s = linear_id(wid, nwg, lid, 64u); if (s >= pu(0u)) { return; }
// @else
    // One thread per side: a slot on OT-DFL's slow path takes far longer than the rest, and the dispatch waits for it.
    let i = linear_id(wid, nwg, lid, 64u); let s = i >> 2u; let side = i & 3u; if (s >= pu(0u)) { return; }
// @endif
    let t = bitcast<f32>(SLOT[2u * s]);
    if (SLOT[2u * s + 1u] != 1u || t == 0.0) {
// @if FWD
        for (var k = 0u; k < 5u; k++) { OUT[5u * s + k] = 0.0; }
// @endif
        return;
    }
    let na = pu(1u); let gi = s / K; let b = gi / pu(2u); let a = PICK[3u * s];
    let ax = bitcast<f32>(META[3u * a]); let ay = bitcast<f32>(META[3u * a + 1u]);
    let stride = bitcast<f32>(META[3u * a + 2u]); let inv = 1.0 / stride;
    let o = pu(3u) + 4u * gi;
    let tb = vec4<f32>(bitcast<f32>(META[o]), bitcast<f32>(META[o + 1u]), bitcast<f32>(META[o + 2u]), bitcast<f32>(META[o + 3u])) * inv;
    let base = b * 4u * R * na + a; let wt = t * 0.25; let hi = pf(4u);
    let ltrb = vec4<f32>(ax - tb.x, ay - tb.y, tb.z - ax, tb.w - ay);

// @if FWD
    var d: vec4<f32>; var dfl = 0.0;
// @if OT
    var ot_sum_f = 0.0; var ot_sum = vec2<f32>(0.0); var ot_tmp: array<f32, R>;
// @endif
// @if CRPS
    var crps_sum = 0.0;
// @endif
// @if OT_OR_CRPS
    var p_side: array<f32, R>;
// @endif
    for (var side = 0u; side < 4u; side++) {
        let sb = side * R; var m = LB(BOX[base + sb * na]);
// @if OT
        var x_min = m;
// @endif
        for (var k = 1u; k < R; k++) {
            let x = LB(BOX[base + (sb + k) * na]);
            if (x > m) { m = x; }
// @if OT
            if (x < x_min) { x_min = x; }
// @endif
        }
        var z = 0.0; var dist_num = 0.0;
        for (var k = 0u; k < R; k++) {
            let e = fexp(LB(BOX[base + (sb + k) * na]) - m);
// @if OT_OR_CRPS
            p_side[k] = e;
// @endif
            z = z + e; dist_num = fma(e, f32(k), dist_num);
        }
        let lz = log_ge1(z); let inv_z = 1.0 / z;
// @if OT_OR_CRPS
        for (var k = 0u; k < R; k++) { p_side[k] = p_side[k] * inv_z; }
// @endif
        d[side] = dist_num * inv_z;
        let dt = clamp(ltrb[side], 0.0, hi); let j = floor(max(dt, 0.0)); let l = j + 1.0 - dt; let ju = u32(j);
        let lp_l = (LB(BOX[base + (sb + ju) * na]) - m) - lz; let lp_r = (LB(BOX[base + (sb + ju + 1u) * na]) - m) - lz;
        dfl = dfl + lp_l * (l * wt) + lp_r * ((1.0 - l) * wt);
// @if CRPS
        {
            var f_mass = 0.0; var crps_side = 0.0;
            for (var k = 0u; k <= ju; k++) { f_mass = f_mass + p_side[k]; if (k < ju) { crps_side = crps_side + f_mass * f_mass; } }
            var s_mass = 0.0; var k_rev = R - 1u;
            while (k_rev > ju) { s_mass = s_mass + p_side[k_rev]; k_rev = k_rev - 1u; if (k_rev > ju) { crps_side = crps_side + s_mass * s_mass; } }
            let e_j = select(f_mass - l, (1.0 - l) - s_mass, l > 0.5);
            crps_sum = crps_sum + wt * (crps_side + e_j * e_j);
        }
// @endif
// @if OT
        if (is_finite_f(m) && is_finite_f(x_min) && (m - x_min) < 35.0) {
            let f_acc = ot_prefix_suffix(&p_side, &ot_tmp, ju); var l_tail_f = 0.0;
            if (ju > 0u) {
                var s_c = ot_tmp[ju] + p_side[ju]; var c = ju;
                while (c > 0u) {
                    c = c - 1u; let ratio = ot_tmp[c] / s_c;
                    l_tail_f = l_tail_f + select(log_ge1(1.0 + ratio), log1p_unit(ratio), ratio <= 1.0);
                    if (c > 0u) { s_c = s_c + p_side[c]; }
                }
            }
            if (ju + 2u < R) {
                var f_c = f_acc + p_side[ju];
                for (var c = ju + 1u; c + 1u < R; c++) {
                    f_c = f_c + p_side[c]; let ratio = ot_tmp[c] / f_c;
                    l_tail_f = l_tail_f + select(log_ge1(1.0 + ratio), log1p_unit(ratio), ratio <= 1.0);
                }
            }
            ot_sum_f = ot_sum_f + l_tail_f;
        } else {
            var l_tail = vec2<f32>(0.0); var ot_pre: array<vec2<f32>, R>; var ot_suf: array<vec2<f32>, R>;
            ot_cut_states(base, sb, na, &ot_pre, &ot_suf);
            for (var cut = 0u; cut + 1u < R; cut++) {
                if (cut == ju) { continue; }
                let pst = ot_pre[cut]; let sst = ot_suf[cut];
                if (cut < ju) { l_tail = add_split(l_tail, ot_softplus_split(pst.x, pst.y, sst.x, sst.y)); }
                else { l_tail = add_split(l_tail, ot_softplus_split(sst.x, sst.y, pst.x, pst.y)); }
            }
            ot_sum = add_split(ot_sum, mul_split(norm_f32(wt), l_tail));
        }
// @endif
    }
    let pd = vec4<f32>(ax - d[0], ay - d[1], ax + d[2], ay + d[3]);
// @if RPIOU_FWD_FAST
    let focal_iou = focal_iou_scaled(pd, tb, pf(7u), 1.0, 1.0, 1e-7);
    let w2 = max(tb.z - tb.x, 0.0); let h2 = max(tb.w - tb.y, 0.0); let rpiou_delta = pf(9u);
    let sx = max(w2, rpiou_delta); let sy = max(h2, rpiou_delta);
    let rx = min(w2, rpiou_delta) / sx; let ry = min(h2, rpiou_delta) / sy;
    let ux1 = (pd.x - tb.x) / sx; let ux2 = (pd.z - tb.z) / sx; let uy1 = (pd.y - tb.y) / sy; let uy2 = (pd.w - tb.w) / sy;
    let ke2_raw = pf(8u) * 0.25 * ((ux1 * ux1 + ux2 * ux2) / (1.0 + rx * rx) + (uy1 * uy1 + uy2 * uy2) / (1.0 + ry * ry));
    let ke2 = select(1e16, min(ke2_raw, 1e16), is_finite_f(ke2_raw));
    let l_base = focal_iou + select(1.0, ke2 / (1.0 + ke2), is_finite_f(ke2_raw));
// @endif
// @if RPIOU_FWD_SPLIT
    let l_base = rpiou_loss_f(pd, tb, pf(7u), pf(8u), pf(9u));
// @endif
// @if SAEIOU
    let l_base = saeiou_loss_f(pd, tb, pf(7u), pf(8u), pf(9u));
// @endif
// @if CIOU
    let eps = 1e-7;
    let w1 = max(pd.z - pd.x, 0.0); let h1 = max(pd.w - pd.y, 0.0) + eps;
    let w2 = max(tb.z - tb.x, 0.0); let h2 = max(tb.w - tb.y, 0.0) + eps;
    let inter = max(min(pd.z, tb.z) - max(pd.x, tb.x), 0.0) * max(min(pd.w, tb.w) - max(pd.y, tb.y), 0.0);
    let iou = inter / (max(w1 * h1 + w2 * h2 - inter, 0.0) + eps);
    let cw = max(max(pd.z, tb.z) - min(pd.x, tb.x), 0.0); let ch = max(max(pd.w, tb.w) - min(pd.y, tb.y), 0.0);
    let c2 = cw * cw + ch * ch + eps;
    let dx = tb.x + tb.z - pd.x - pd.z; let dy = tb.y + tb.w - pd.y - pd.w; let rho2 = (dx * dx + dy * dy) * 0.25;
    let dd = atan_wh(w2, h2) - atan_wh(w1, h1); let v = V_K * dd * dd;
    let l_base = 1.0 - (iou - (rho2 / c2 + v * (v / max(v - iou + (1.0 + eps), eps))));
// @endif
// @if NWD
    let lam = nwd_lambda((tb.z - tb.x) * stride, (tb.w - tb.y) * stride, pf(5u)); var l_box = l_base;
    if (lam > 0.0) { l_box = (1.0 - lam) * l_base + lam * (1.0 - nwd_box(pd, tb, 12.8 * inv)); }
// @else
    let l_box = l_base;
// @endif
    OUT[5u * s] = l_box * t; OUT[5u * s + 1u] = dfl;
// @if OT
    if (ot_sum_f != 0.0) { ot_sum = add_split(ot_sum, mul_split(norm_f32(wt), norm_f32(ot_sum_f))); }
    OUT[5u * s + 2u] = ot_sum.x; OUT[5u * s + 3u] = ot_sum.y;
// @else
    OUT[5u * s + 2u] = 0.0; OUT[5u * s + 3u] = 0.0;
// @endif
// @if CRPS
    OUT[5u * s + 4u] = crps_sum;
// @else
    OUT[5u * s + 4u] = 0.0;
// @endif
// @endif

// @if BWD
    var side_m: vec4<f32>; var side_z: vec4<f32>; var d: vec4<f32>;
// @if OT
    var side_xmin: vec4<f32>;
// @endif
// @if SPLIT_JAC
    var side_kstar: vec4<u32>;
// @endif
    for (var sd_i = 0u; sd_i < 4u; sd_i++) {
        let sb = sd_i * R; var m = LB(BOX[base + sb * na]);
// @if OT
        var x_min = m;
// @endif
// @if SPLIT_JAC
        var ks = 0u;
// @endif
        for (var k = 1u; k < R; k++) {
            let x = LB(BOX[base + (sb + k) * na]);
            if (x > m) {
                m = x;
// @if SPLIT_JAC
                ks = k;
// @endif
            }
// @if OT
            if (x < x_min) { x_min = x; }
// @endif
        }
        var z = 0.0; var dist_num = 0.0;
        for (var k = 0u; k < R; k++) { let e = fexp(LB(BOX[base + (sb + k) * na]) - m); z = z + e; dist_num = fma(e, f32(k), dist_num); }
        side_m[sd_i] = m; side_z[sd_i] = z; d[sd_i] = dist_num / z;
// @if OT
        side_xmin[sd_i] = x_min;
// @endif
// @if SPLIT_JAC
        side_kstar[sd_i] = ks;
// @endif
    }
    let pd = vec4<f32>(ax - d[0], ay - d[1], ax + d[2], ay + d[3]); let g = GRAD[0];
// @if NWD
    let lam = nwd_lambda((tb.z - tb.x) * stride, (tb.w - tb.y) * stride, pf(5u)); let c_s = 12.8 * inv; let one_m_lam = 1.0 - lam;
// @else
    let one_m_lam = 1.0;
// @endif
    let g_base = t * STATS[8] * g * one_m_lam;
// @if NEED_GD
    var gbox = vec4<f32>(0.0);
// @endif
// @if SPLIT_JAC
    let rpiou_beta = pf(7u); let rpiou_kappa = pf(8u); let rpiou_delta = pf(9u); var fiou_d = vec4<f32>(0.0);
// @if SAFE_SPLIT
    let g_base_sp = div_split(
        mul_split(mul_split(mul_split(norm_f32(t), norm_f32(STATS[11])), mul_split(norm_f32(pf(11u)), norm_f32(g))), norm_f32(one_m_lam)),
        norm_f32(STATS[7]),
    );
    var edge_m = vec4<f32>(0.0); var edge_e = vec4<f32>(0.0);
// @else
    var edge_d = vec4<f32>(0.0);
// @endif
// @endif
// @if RPIOU
    {
        fiou_d = focal_iou_grad(pd, tb, rpiou_beta, 1.0, 1.0, 1e-7);
        let w2 = max(tb.z - tb.x, 0.0); let h2 = max(tb.w - tb.y, 0.0);
        let sx = max(w2, rpiou_delta); let sy = max(h2, rpiou_delta);
        let rx = min(w2, rpiou_delta) / sx; let ry = min(h2, rpiou_delta) / sy;
        let denom_x = 1.0 + rx * rx; let denom_y = 1.0 + ry * ry;
// @if SAFE_SPLIT
        let rkn = norm_f32(sqrt(rpiou_kappa)); let sxn = norm_f32(sx); let syn = norm_f32(sy);
        let q_xm = rkn.x / sxn.x; let e_qx = i32(rkn.y) - i32(sxn.y);
        let q_ym = rkn.x / syn.x; let e_qy = i32(rkn.y) - i32(syn.y);
        let ux1 = scaled_edge_u(pd.x - tb.x, q_xm, e_qx); let ux2 = scaled_edge_u(pd.z - tb.z, q_xm, e_qx);
        let uy1 = scaled_edge_u(pd.y - tb.y, q_ym, e_qy); let uy2 = scaled_edge_u(pd.w - tb.w, q_ym, e_qy);
        let ke2_raw = 0.25 * ((ux1 * ux1 + ux2 * ux2) / denom_x + (uy1 * uy1 + uy2 * uy2) / denom_y);
        if (is_finite_f(ke2_raw) && ke2_raw < 1e16) {
            let in1 = norm_f32(1.0 / (1.0 + ke2_raw));
            let gn = select(vec2<f32>(0.0), vec2<f32>(g_base_sp.x, g_base_sp.y - 1.0), g_base_sp.x != 0.0);
            let s0 = rpiou_edge_split(-1.0, ux1, denom_x, in1, q_xm, e_qx, gn); let s1 = rpiou_edge_split(-1.0, uy1, denom_y, in1, q_ym, e_qy, gn);
            let s2 = rpiou_edge_split(1.0, ux2, denom_x, in1, q_xm, e_qx, gn); let s3 = rpiou_edge_split(1.0, uy2, denom_y, in1, q_ym, e_qy, gn);
            edge_m = vec4<f32>(s0.x, s1.x, s2.x, s3.x); edge_e = vec4<f32>(s0.y, s1.y, s2.y, s3.y);
        }
// @else
        let inv_sx = 1.0 / sx; let inv_sy = 1.0 / sy;
        let ux1 = (pd.x - tb.x) * inv_sx; let ux2 = (pd.z - tb.z) * inv_sx; let uy1 = (pd.y - tb.y) * inv_sy; let uy2 = (pd.w - tb.w) * inv_sy;
        let ke2_raw = rpiou_kappa * 0.25 * ((ux1 * ux1 + ux2 * ux2) / denom_x + (uy1 * uy1 + uy2 * uy2) / denom_y);
        if (is_finite_f(ke2_raw) && ke2_raw < 1e16) {
            let inv1 = 1.0 / (1.0 + ke2_raw); let c_edge = 0.5 * rpiou_kappa * (inv1 * inv1) * g_base;
            let cx = c_edge * inv_sx / denom_x; let cy = c_edge * inv_sy / denom_y;
            edge_d = vec4<f32>(-ux1 * cx, -uy1 * cy, ux2 * cx, uy2 * cy);
        }
// @endif
    }
// @endif
// @if SAEIOU
    {
        let w1 = max(pd.z - pd.x, 0.0); let h1 = max(pd.w - pd.y, 0.0);
        let w2 = max(tb.z - tb.x, 0.0); let h2 = max(tb.w - tb.y, 0.0);
        let mx = max(w1, w2); let my = max(h1, h2);
        let inv_sx = select(1.0, 1.0 / mx, mx > 1e6); let inv_sy = select(1.0, 1.0 / my, my > 1e6);
        fiou_d = focal_iou_grad(pd, tb, rpiou_beta, inv_sx, inv_sy, max(1e-7 * inv_sx * inv_sy, 1e-30));
        let sc_d = select(1.0, 1e-20, max(max(w2, h2), rpiou_delta) > 1e18);
        let inv_sum_n = 1.0 / ((w2 * sc_d + rpiou_delta * sc_d) + (h2 * sc_d + rpiou_delta * sc_d));
        let rk = sqrt(rpiou_kappa);
        let sc_x = select(1.0, 1e-20, max(w2, rpiou_delta) > 1e18); let sc_y = select(1.0, 1e-20, max(h2, rpiou_delta) > 1e18);
        let sx_x = w2 * sc_x + rpiou_delta * sc_x; let sy_y = h2 * sc_y + rpiou_delta * sc_y;
        let qt_x1 = inv_sqrt_1p_sq(rk * ((pd.x * sc_x - tb.x * sc_x) / sx_x));
        let qt_x2 = inv_sqrt_1p_sq(rk * ((pd.z * sc_x - tb.z * sc_x) / sx_x));
        let qt_y1 = inv_sqrt_1p_sq(rk * ((pd.y * sc_y - tb.y * sc_y) / sy_y));
        let qt_y2 = inv_sqrt_1p_sq(rk * ((pd.w * sc_y - tb.w * sc_y) / sy_y));
        let qv = vec4<f32>(-qt_x1.y * (qt_x1.x * qt_x1.x), -qt_y1.y * (qt_y1.x * qt_y1.x), qt_x2.y * (qt_x2.x * qt_x2.x), qt_y2.y * (qt_y2.x * qt_y2.x));
// @if SAFE_SPLIT
        let c_edge_sp = mul_split(g_base_sp, mul_split(norm_f32(0.5 * rk * sc_d), norm_f32(inv_sum_n)));
        let s0 = mul_split(c_edge_sp, norm_f32(qv.x)); let s1 = mul_split(c_edge_sp, norm_f32(qv.y));
        let s2 = mul_split(c_edge_sp, norm_f32(qv.z)); let s3 = mul_split(c_edge_sp, norm_f32(qv.w));
        edge_m = vec4<f32>(s0.x, s1.x, s2.x, s3.x); edge_e = vec4<f32>(s0.y, s1.y, s2.y, s3.y);
// @else
        edge_d = (g_base * (0.5 * rk * sc_d * inv_sum_n)) * qv;
// @endif
    }
// @endif
// @if CIOU
    {
        let eps = 1e-7; let w1_raw = pd.z - pd.x; let h1_raw = pd.w - pd.y;
        let w1 = max(w1_raw, 0.0); let h1 = max(h1_raw, 0.0) + eps;
        let w2 = max(tb.z - tb.x, 0.0); let h2 = max(tb.w - tb.y, 0.0) + eps;
        let ix = min(pd.z, tb.z) - max(pd.x, tb.x); let iy = min(pd.w, tb.w) - max(pd.y, tb.y);
        let iw = max(ix, 0.0); let ih = max(iy, 0.0); let inter = iw * ih;
        let uni_raw = w1 * h1 + w2 * h2 - inter; let inv_uni = 1.0 / (max(uni_raw, 0.0) + eps); let iou = inter * inv_uni;
        let cw_raw = max(pd.z, tb.z) - min(pd.x, tb.x); let ch_raw = max(pd.w, tb.w) - min(pd.y, tb.y);
        let cw = max(cw_raw, 0.0); let ch = max(ch_raw, 0.0); let inv_c2 = 1.0 / (cw * cw + ch * ch + eps);
        let dx = tb.x + tb.z - pd.x - pd.z; let dy = tb.y + tb.w - pd.y - pd.w; let rho2 = (dx * dx + dy * dy) * 0.25;
        let inv_h1 = 1.0 / h1; let r1 = w1 * inv_h1;
        let dd = atan_wh(w2, h2) - atan_wh(w1, h1); let v = dd * dd * V_K; let alpha = v / max(v - iou + (1.0 + eps), eps);
        let gc = -g_base; let g_rho2 = -gc * inv_c2; let g_c2 = gc * rho2 * (inv_c2 * inv_c2);
        let g_uni = select(0.0, -gc * inter * (inv_uni * inv_uni), uni_raw >= 0.0); let g_inter = gc * inv_uni - g_uni;
        let g_r1 = -(-gc * alpha) * V_K * 2.0 * dd / (1.0 + r1 * r1);
        let g_w1 = select(0.0, g_uni * h1 + g_r1 * inv_h1, w1_raw >= 0.0); let g_h1 = select(0.0, g_uni * w1 - g_r1 * r1 * inv_h1, h1_raw >= 0.0);
        let g_ix = select(0.0, g_inter * ih, ix > 0.0); let g_iy = select(0.0, g_inter * iw, iy > 0.0);
        let g_cw = select(0.0, g_c2 * 2.0 * cw, cw_raw >= 0.0); let g_ch = select(0.0, g_c2 * 2.0 * ch, ch_raw >= 0.0);
        let g_dx = g_rho2 * 0.5 * dx; let g_dy = g_rho2 * 0.5 * dy;
        gbox = vec4<f32>(
            -g_w1 - g_ix * w_max(pd.x, tb.x) - g_cw * w_min(pd.x, tb.x) - g_dx,
            -g_h1 - g_iy * w_max(pd.y, tb.y) - g_ch * w_min(pd.y, tb.y) - g_dy,
            g_w1 + g_ix * w_min(pd.z, tb.z) + g_cw * w_max(pd.z, tb.z) - g_dx,
            g_h1 + g_iy * w_min(pd.w, tb.w) + g_ch * w_max(pd.w, tb.w) - g_dy,
        );
    }
// @endif
// @if NWD
    if (lam > 0.0) {
        let dcx = 0.5 * (pd.x + pd.z - tb.x - tb.z); let dcy = 0.5 * (pd.y + pd.w - tb.y - tb.w);
        let dw = (pd.z - pd.x) - (tb.z - tb.x); let dh = (pd.w - pd.y) - (tb.w - tb.y);
        let dist = sqrt(dcx * dcx + dcy * dcy + 0.25 * (dw * dw + dh * dh) + 1e-6);
        let gn = t * STATS[8] * g * lam * fexp(-dist / c_s) / (2.0 * c_s * dist);
        gbox = gbox + vec4<f32>(gn * (dcx - 0.5 * dw), gn * (dcy - 0.5 * dh), gn * (dcx + 0.5 * dw), gn * (dcy + 0.5 * dh));
    }
// @endif
// @if NEED_GD
    let g_d = vec4<f32>(-gbox.x, -gbox.y, gbox.z, gbox.w);
// @endif
    let sd = STATS[10] * g;
// @if NEED_SD_SP
    let tss_d = STATS[7]; let nb_d = STATS[11]; let dfl_gain = pf(12u);
    let sd_sp = div_split(mul_split(mul_split(norm_f32(nb_d), norm_f32(dfl_gain)), norm_f32(g)), norm_f32(tss_d));
// @endif
// @if SAFE_SPLIT
    let sd_wt_sp = mul_split(sd_sp, norm_f32(wt));
// @endif
// @if OT
    let dfl_ot_w = pf(10u); let ot_scale = mul_split(mul_split(sd_sp, norm_f32(dfl_ot_w)), norm_f32(wt)); let ot_scale_f = sd * dfl_ot_w * wt;
// @if SAFE_SPLIT
    let ot_scale_ok = false;
// @else
    let ot_scale_ok = is_finite_f(g) && is_finite_f(tss_d) && is_finite_f(ot_scale_f)
        && abs(dfl_ot_w) <= 1e10 && abs(dfl_ot_w) >= 1e-10 && abs(dfl_gain) <= 1e10 && (dfl_gain == 0.0 || abs(dfl_gain) >= 1e-10)
        && abs(nb_d) <= 1e10 && wt >= 1e-10 && abs(g) <= 1e10 && (g == 0.0 || abs(g) >= 1e-10)
        && tss_d >= 1e-10 && tss_d <= 1e10 && (ot_scale_f == 0.0 || (abs(ot_scale_f) >= 1e-30 && abs(ot_scale_f) <= 1e30));
// @endif
// @endif
// @if CRPS
    let dfl_crps_w = pf(13u);
// @if SAFE_SPLIT
    let crps_scale = mul_split(mul_split(sd_sp, norm_f32(dfl_crps_w)), norm_f32(wt));
// @else
    let crps_scale_f = sd * dfl_crps_w * wt;
// @endif
// @endif

    {
        let sb = side * R; let m = side_m[side]; let z = side_z[side]; let inv_z = 1.0 / z; let d_s = d[side];
        let dt = clamp(ltrb[side], 0.0, hi); let j = floor(max(dt, 0.0)); let l_s = j + 1.0 - dt; let ju = u32(j);
// @if FAST_SCALE
        let wl_s = l_s * wt; let wr_s = (1.0 - l_s) * wt; let wsum = wl_s + wr_s;
// @endif
// @if OT_OR_CRPS
        var p_side: array<f32, R>;
        for (var k = 0u; k < R; k++) { p_side[k] = fexp(LB(BOX[base + (sb + k) * na]) - m) * inv_z; }
// @endif
// @if CRPS
        var crps_g: array<f32, R>; var crps_gbar = 0.0;
        {
            var f_mass = 0.0;
            for (var k = 0u; k <= ju; k++) { f_mass = f_mass + p_side[k]; if (k < ju) { crps_g[k] = f_mass; } }
            var s_mass = 0.0; var k_rev = R - 1u;
            while (k_rev > ju) { s_mass = s_mass + p_side[k_rev]; k_rev = k_rev - 1u; if (k_rev > ju) { crps_g[k_rev] = -s_mass; } }
            crps_g[ju] = select(f_mass - l_s, (1.0 - l_s) - s_mass, l_s > 0.5); crps_g[R - 1u] = 0.0;
            var g_acc = 0.0; var cm = R - 1u;
            while (cm > 0u) { cm = cm - 1u; g_acc = g_acc + 2.0 * crps_g[cm]; crps_g[cm] = g_acc; crps_gbar = crps_gbar + p_side[cm] * g_acc; }
        }
// @endif
// @if OT
        var ot_r: array<f32, R>;
        // Slow path, per cut: the part's max logit, then its split weight sigmoid / scaled sum.
        var ot_pre: array<vec2<f32>, R>; var ot_suf: array<vec2<f32>, R>; var ot_wp: array<vec2<f32>, R>; var ot_ws: array<vec2<f32>, R>;
        let fast_ot = ot_scale_ok && is_finite_f(m) && is_finite_f(side_xmin[side]) && (m - side_xmin[side]) < 35.0;
        if (fast_ot) {
            let f_ju = ot_prefix_suffix(&p_side, &ot_r, ju) + p_side[ju];
            if (ju > 0u) {
                var s_c = ot_r[ju] + p_side[ju]; var c = ju;
                while (c > 0u) { c = c - 1u; ot_r[c] = ot_r[c] / s_c; if (c > 0u) { s_c = s_c + p_side[c]; } }
                for (var r_i = 1u; r_i < ju; r_i++) { ot_r[r_i] = ot_r[r_i - 1u] + ot_r[r_i]; }
            }
            if (ju + 2u < R) {
                var f_c = f_ju;
                for (var c = ju + 1u; c + 1u < R; c++) { f_c = f_c + p_side[c]; ot_r[c] = ot_r[c] / f_c; }
                var r_i = R - 2u; while (r_i > ju + 1u) { r_i = r_i - 1u; ot_r[r_i] = ot_r[r_i + 1u] + ot_r[r_i]; }
            }
        } else {
            ot_cut_states(base, sb, na, &ot_pre, &ot_suf);
            for (var cut = 0u; cut + 1u < R; cut++) {
                if (cut == ju) { continue; }
                let pst = ot_pre[cut]; let sst = ot_suf[cut]; var sig: vec2<f32>;
                if (cut < ju) { sig = ot_sigmoid_split(pst.x, pst.y, sst.x, sst.y); } else { sig = ot_sigmoid_split(sst.x, sst.y, pst.x, pst.y); }
                ot_wp[cut] = div_split(sig, norm_f32(pst.y)); ot_ws[cut] = div_split(sig, norm_f32(sst.y));
            }
        }
// @endif
// @if SPLIT_JAC
        let k_star = side_kstar[side]; let fd_s = fiou_d[side];
// @if SAFE_SPLIT
        let z_sp = norm_f32(z); var delta_sp = vec2<f32>(0.0);
        for (var dm = 1u; dm < R; dm++) {
            var pr = vec2<f32>(0.0); if (k_star + dm < R) { pr = safe_prob_split(LB(BOX[base + (sb + k_star + dm) * na]), m, inv_z, z_sp); }
            var pl = vec2<f32>(0.0); if (dm <= k_star) { pl = safe_prob_split(LB(BOX[base + (sb + k_star - dm) * na]), m, inv_z, z_sp); }
            delta_sp = add_split(delta_sp, mul_split(add_split(pr, vec2<f32>(-pl.x, pl.y)), norm_f32(f32(dm))));
        }
// @else
        let rpiou_gd = fd_s * g_base + edge_d[side]; var delta_f = 0.0;
        for (var dm = 1u; dm < R; dm++) {
// @if OT_OR_CRPS
            let pr = select(0.0, p_side[min(k_star + dm, R - 1u)], k_star + dm < R);
            let pl = select(0.0, p_side[select(0u, k_star - dm, dm <= k_star)], dm <= k_star);
// @else
            var pr = 0.0; if (k_star + dm < R) { pr = fexp(LB(BOX[base + (sb + k_star + dm) * na]) - m) * inv_z; }
            var pl = 0.0; if (dm <= k_star) { pl = fexp(LB(BOX[base + (sb + k_star - dm) * na]) - m) * inv_z; }
// @endif
            delta_f = fma(pr - pl, f32(dm), delta_f);
        }
// @endif
// @endif
// @if NEED_GD
        let gd_s = g_d[side];
// @endif
        for (var k = 0u; k < R; k++) {
// @if OT_OR_CRPS
            let q = p_side[k];
// @else
            let q = fexp(LB(BOX[base + (sb + k) * na]) - m) * inv_z;
// @endif
            var gk = 0.0;
// @if NEED_GD
            gk = gd_s * (q * (f32(k) - d_s));
// @endif
// @if FAST_SCALE
            gk = gk + sd * wsum * q;
// @endif
// @if SAFE_SPLIT
            var ce_c = q; if (k == ju) { ce_c = ce_c - l_s; } if (k == ju + 1u) { ce_c = ce_c - (1.0 - l_s); }
            var acc_sp = mul_split(sd_wt_sp, norm_f32(ce_c));
// @endif
// @if SPLIT_JAC
// @if SAFE_SPLIT
            var q_sp = norm_f32(q); if (q < 1e-30) { q_sp = div_split(exp_diff_split(LB(BOX[base + (sb + k) * na]), m), z_sp); }
            let neg_delta = vec2<f32>(-delta_sp.x, delta_sp.y);
            let k_minus_d_sp = select(add_split(norm_f32(f32(i32(k) - i32(k_star))), neg_delta), neg_delta, k == k_star);
            let jac_sp = mul_split(q_sp, k_minus_d_sp);
            if (fd_s != 0.0 && jac_sp.x != 0.0 && g_base_sp.x != 0.0) { acc_sp = add_split(acc_sp, mul_split(mul_split(norm_f32(fd_s), jac_sp), g_base_sp)); }
            if (edge_m[side] != 0.0 && jac_sp.x != 0.0) { acc_sp = add_split(acc_sp, mul_split(vec2<f32>(edge_m[side], edge_e[side]), jac_sp)); }
// @else
            let k_minus_d = select(f32(i32(k) - i32(k_star)) - delta_f, -delta_f, k == k_star);
            gk = gk + rpiou_gd * (q * k_minus_d);
// @endif
// @endif
// @if FAST_SCALE
            if (k == ju) { gk = gk - sd * wl_s; } if (k == ju + 1u) { gk = gk - sd * wr_s; }
// @endif
// @if CRPS
            let dj = crps_g[k] - crps_gbar;
// @if SAFE_SPLIT
            if (q > 0.0 && dj != 0.0) { acc_sp = add_split(acc_sp, mul_split(crps_scale, mul_split(norm_f32(q), norm_f32(dj)))); }
// @else
            gk = gk + crps_scale_f * (q * dj);
// @endif
// @endif
// @if OT
            if (fast_ot) {
                var exc = 0.0;
                if (k < ju) { exc = f32(ju - k); } else if (k > ju + 1u) { exc = f32(k - ju - 1u); }
                var a_l = 0.0; if (ju > 0u && k > 0u) { a_l = ot_r[min(k - 1u, ju - 1u)]; }
                var a_r = 0.0; if (ju + 2u < R && k + 1u < R) { a_r = ot_r[max(k, ju + 1u)]; }
                gk = gk + ot_scale_f * (q * (exc - a_l - a_r));
            } else {
                let xk = LB(BOX[base + (sb + k) * na]); var d_ot = vec2<f32>(0.0);
                // The running maxima repeat over most cuts, and so does their exponential.
                var ref_x = select(ot_suf[0].x, ot_pre[0].x, k == 0u); var ex = exp_diff_split(xk, ref_x);
                for (var cut = 0u; cut + 1u < R; cut++) {
                    if (cut == ju) { continue; }
                    let on_l = k <= cut; let left = cut < ju;
                    let cut_x = select(ot_suf[cut].x, ot_pre[cut].x, on_l);
                    if (cut_x != ref_x) { ref_x = cut_x; ex = exp_diff_split(xk, ref_x); }
                    let term = mul_split(ex, select(ot_ws[cut], ot_wp[cut], on_l));
                    d_ot = add_split(d_ot, select(vec2<f32>(-term.x, term.y), term, left == on_l));
                }
// @if SAFE_SPLIT
                acc_sp = add_split(acc_sp, mul_split(d_ot, ot_scale));
// @else
                gk = gk + split_to_f32(mul_split(d_ot, ot_scale));
// @endif
            }
// @endif
// @if SAFE_SPLIT
            gk = gk + split_to_f32(acc_sp);
// @endif
            OUT[base + (sb + k) * na] = SB(gk);
        }
    }
// @endif
}
