// Task-aligned assigner, steps 1-3 (docs/MODEL.md §7.3): one WG per (gt g, image b).
// Scans candidate anchors into per-thread sorted top-K in workgroup memory, then merges K tournament rounds.
// Spec: K, WG, ALPHA_SQRT, BETA_INT (0 = pow), HAS_STAL (optional bool).
// Params: 0 = A, 1 = NC, 2 = G, 3 = gt off, 4 = label off, 5 = count off, 6 = eps, 7 = min box, 8 = alpha, 9 = beta, 10 = nwd_w
//         [, 11 = stal_min_px, 12 = stal_min_k when HAS_STAL].
@group(0) @binding(1) var<storage, read> PD: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> CLS: array<f32>;
@group(0) @binding(3) var<storage, read> META: array<u32>;
@group(0) @binding(4) var<storage, read_write> PICK: array<u32>;

// @if HAS_STAL
var<workgroup> LM: array<u32, WG * K>;
// @else
var<workgroup> LM: array<f32, WG * K>;
// @endif
var<workgroup> LA: array<u32, WG * K>;
var<workgroup> LU: array<f32, WG * K>;
var<workgroup> LEN: array<u32, WG>;
var<workgroup> HEAD: array<u32, WG>;
var<workgroup> BEST: array<u32, WG>;
// @if HAS_STAL
var<workgroup> ND: array<f32, WG>;
var<workgroup> NA: array<u32, WG>;
// @endif

fn pow_c(x: f32, y: f32) -> f32 {
    if (y == 0.0) { return 1.0; }
    if (x == 0.0) { return select(bitcast<f32>(0x7f800000u), 0.0, y > 0.0); }
    return pow(x, y);
}

fn pow_alpha(x: f32) -> f32 {
    if (ALPHA_SQRT) { return sqrt(x); }
    return pow_c(x, pf(8u));
}

fn pow_beta(x: f32) -> f32 {
    if (BETA_INT == 0u) { return pow_c(x, pf(9u)); }
    var r = 1.0; var base = x; var e = BETA_INT;
    while (e > 0u) {
        if ((e & 1u) == 1u) { r = r * base; }
        base = base * base;
        e = e >> 1u;
    }
    return r;
}

// @if HAS_STAL
fn eval_m_bits(score: f32, u: f32) -> u32 {
    let pa = pow_alpha(score);
    let pb = pow_beta(u);
    let m = pa * pb;
    if (m > 0.0 || !is_finite_f(m)) { return bitcast<u32>(m); }
    let a_exp = pf(8u);
    let b_exp = pf(9u);
    if ((score <= 0.0 && (ALPHA_SQRT || a_exp > 0.0))
        || (u <= 0.0 && (BETA_INT > 0u || b_exp > 0.0)))
    {
        return 0u;
    }
    var sa_bits = bitcast<u32>(pa);
    if (sa_bits == 0u && score > 0.0) {
        let s_sp = norm_f32(score);
        let sa_sp = select(pow_gen_split(s_sp, a_exp), sqrt_split(s_sp), ALPHA_SQRT);
        sa_bits = pack_pos_f32_bits(sa_sp);
    }
    if (sa_bits == 0u) { return 0u; }
    var ub_bits = bitcast<u32>(pb);
    if (ub_bits == 0u && u > 0.0) {
        let u_sp = norm_f32(u);
        var ub_sp: vec2<f32>;
        if (BETA_INT == 0u) { ub_sp = pow_gen_split(u_sp, b_exp); }
        else { ub_sp = pow_int_split(u_sp, BETA_INT); }
        ub_bits = pack_pos_f32_bits(ub_sp);
    }
    if (ub_bits == 0u) { return 0u; }
    return pack_pos_f32_bits(mul_split(norm_f32_bits(sa_bits), norm_f32_bits(ub_bits)));
}
// @endif

fn before(i: u32, j: u32) -> bool {
    if (LM[i] != LM[j]) { return LM[i] > LM[j]; }
    return LA[i] < LA[j];
}

fn head_of(t: u32) -> u32 {
    if (t == DET_NONE || HEAD[t] >= LEN[t]) { return DET_NONE; }
    return t * K + HEAD[t];
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let g = wid.x; let b = wid.y;
    let na = pu(0u); let nc = pu(1u); let ng = pu(2u);
    let gi = b * ng + g;
    let real = g < META[pu(5u) + b];
    let o = pu(3u) + 4u * gi;
    let gt = vec4<f32>(bitcast<f32>(META[o]), bitcast<f32>(META[o + 1u]),
                       bitcast<f32>(META[o + 2u]), bitcast<f32>(META[o + 3u]));
    let label = META[pu(4u) + gi];
    let eps = pf(6u); let ms = pf(7u);
    var cb = gt;
    if (gt.z - gt.x < ms) { let c = (gt.x + gt.z) * 0.5; cb.x = c - ms * 0.5; cb.z = c + ms * 0.5; }
    if (gt.w - gt.y < ms) { let c = (gt.y + gt.w) * 0.5; cb.y = c - ms * 0.5; cb.w = c + ms * 0.5; }
    let seg = lid * K;
    var len = 0u;
    let nwd_w = pf(10u);
    let lam = nwd_lambda(gt.z - gt.x, gt.w - gt.y, nwd_w);
// @if HAS_STAL
    let stal_min_px = pf(11u);
    let stal_min_k = pu(12u);
    let stal_c = select(0.0, stal_nwd_scale(stal_min_px), real && is_stal_small(gt, stal_min_px));
    let gcx = 0.5 * (gt.x + gt.z);
    let gcy = 0.5 * (gt.y + gt.w);
    var nd0 = 0.0;
    var na0 = DET_NONE;
    var nd1 = 0.0;
    var na1 = DET_NONE;
// @endif
    if (real) {
        let cls_row = (b * nc + label) * na;
        for (var a = lid; a < na; a += WG) {
            let s = bitcast<f32>(META[3u * a + 2u]);
            let px = bitcast<f32>(META[3u * a]) * s;
            let py = bitcast<f32>(META[3u * a + 1u]) * s;
// @if HAS_STAL
            if (stal_c > 0.0) {
                let dx = px - gcx;
                let dy = py - gcy;
                let d2 = dx * dx + dy * dy;
                if (dist_before(d2, a, nd0, na0)) {
                    nd1 = nd0; na1 = na0;
                    nd0 = d2; na0 = a;
                } else if (dist_before(d2, a, nd1, na1)) {
                    nd1 = d2; na1 = a;
                }
            }
// @endif
            if (min(min(px - cb.x, py - cb.y), min(cb.z - px, cb.w - py)) > eps) {
                var u = 0.0;
                if (nwd_w > 0.0) {
                    let pd_a = PD[b * na + a];
                    u = (1.0 - lam) * iou_plain(gt, pd_a) + lam * nwd_box(gt, pd_a, 12.8);
                } else {
                    let c = ciou_eps(gt, PD[b * na + a]);
                    u = select(0.0, c, c > 0.0);
                }
// @if HAS_STAL
                if (stal_c > 0.0) {
                    u = max(u, nwd_box(gt, PD[b * na + a], stal_c));
                }
                let m = eval_m_bits(1.0 / (1.0 + fexp(-CLS[cls_row + a])), u);
// @else
                let m = pow_alpha(1.0 / (1.0 + fexp(-CLS[cls_row + a]))) * pow_beta(u);
// @endif
                var pos = len;
                if (len < K) { len = len + 1u; }
                else if (m > LM[seg + K - 1u]) { pos = K - 1u; }
                else { continue; }
                while (pos > 0u && m > LM[seg + pos - 1u]) {
                    LM[seg + pos] = LM[seg + pos - 1u];
                    LA[seg + pos] = LA[seg + pos - 1u];
                    LU[seg + pos] = LU[seg + pos - 1u];
                    pos = pos - 1u;
                }
                LM[seg + pos] = m; LA[seg + pos] = a; LU[seg + pos] = u;
            }
        }
    }
    LEN[lid] = len;
    HEAD[lid] = 0u;
// @if HAS_STAL
    if (real && stal_c > 0.0) {
        BEST[lid] = len;
        workgroupBarrier();
        for (var step = WG / 2u; step > 0u; step = step >> 1u) {
            if (lid < step) { BEST[lid] = BEST[lid] + BEST[lid + step]; }
            workgroupBarrier();
        }
        let total_in_box = BEST[0];
        workgroupBarrier();
        ND[lid] = nd0;
        NA[lid] = na0;
        BEST[lid] = lid;
        workgroupBarrier();
        for (var step = WG / 2u; step > 0u; step = step >> 1u) {
            if (lid < step) {
                let o = lid + step;
                if (dist_before(ND[o], NA[o], ND[lid], NA[lid])) {
                    ND[lid] = ND[o]; NA[lid] = NA[o]; BEST[lid] = BEST[o];
                }
            }
            workgroupBarrier();
        }
        let win_a0 = NA[0];
        let win_t0 = BEST[0];
        var win_a1 = DET_NONE;
        if (stal_min_k > 1u) {
            workgroupBarrier();
            if (lid == win_t0) { ND[lid] = nd1; NA[lid] = na1; }
            else { ND[lid] = nd0; NA[lid] = na0; }
            workgroupBarrier();
            for (var step = WG / 2u; step > 0u; step = step >> 1u) {
                if (lid < step) {
                    let o = lid + step;
                    if (dist_before(ND[o], NA[o], ND[lid], NA[lid])) {
                        ND[lid] = ND[o]; NA[lid] = NA[o];
                    }
                }
                workgroupBarrier();
            }
            win_a1 = NA[0];
        }
        if (lid == 0u && total_in_box < stal_min_k) {
            let cls_row = (b * nc + label) * na;
            var len0 = LEN[0];
            for (var idx = 0u; idx < stal_min_k; idx++) {
                let a = select(win_a1, win_a0, idx == 0u);
                if (a == DET_NONE) { continue; }
                let s = bitcast<f32>(META[3u * a + 2u]);
                let px = bitcast<f32>(META[3u * a]) * s;
                let py = bitcast<f32>(META[3u * a + 1u]) * s;
                if (min(min(px - cb.x, py - cb.y), min(cb.z - px, cb.w - py)) > eps) {
                    continue;
                }
                let pd_a = PD[b * na + a];
                var u = 0.0;
                if (nwd_w > 0.0) {
                    u = (1.0 - lam) * iou_plain(gt, pd_a) + lam * nwd_box(gt, pd_a, 12.8);
                } else {
                    let c = ciou_eps(gt, pd_a);
                    u = select(0.0, c, c > 0.0);
                }
                u = max(u, nwd_box(gt, pd_a, stal_c));
                let m = eval_m_bits(1.0 / (1.0 + fexp(-CLS[cls_row + a])), u);
                var pos = len0;
                if (len0 < K) {
                    len0 = len0 + 1u;
                } else if (m > LM[K - 1u] || (m == LM[K - 1u] && a < LA[K - 1u])) {
                    pos = K - 1u;
                } else {
                    continue;
                }
                while (pos > 0u && (m > LM[pos - 1u] || (m == LM[pos - 1u] && a < LA[pos - 1u]))) {
                    LM[pos] = LM[pos - 1u];
                    LA[pos] = LA[pos - 1u];
                    LU[pos] = LU[pos - 1u];
                    pos = pos - 1u;
                }
                LM[pos] = m; LA[pos] = a; LU[pos] = u;
            }
            LEN[0] = len0;
        }
    }
// @endif
    workgroupBarrier();
    let out = gi * K;
    for (var r = 0u; r < K; r++) {
        BEST[lid] = select(DET_NONE, lid, HEAD[lid] < LEN[lid]);
        workgroupBarrier();
        for (var step = WG / 2u; step > 0u; step = step >> 1u) {
            if (lid < step) {
                let y = BEST[lid + step];
                let hx = head_of(BEST[lid]);
                let hy = head_of(y);
                if (hx == DET_NONE || (hy != DET_NONE && before(hy, hx))) { BEST[lid] = y; }
            }
            workgroupBarrier();
        }
        if (lid == 0u) {
            let w = BEST[0];
            let h = head_of(w);
            let p = 3u * (out + r);
            if (h == DET_NONE) {
                PICK[p] = DET_NONE; PICK[p + 1u] = 0u; PICK[p + 2u] = 0u;
            } else {
// @if HAS_STAL
                PICK[p] = LA[h]; PICK[p + 1u] = LM[h]; PICK[p + 2u] = bitcast<u32>(LU[h]);
// @else
                PICK[p] = LA[h]; PICK[p + 1u] = bitcast<u32>(LM[h]); PICK[p + 2u] = bitcast<u32>(LU[h]);
// @endif
                HEAD[w] = HEAD[w] + 1u;
            }
        }
        workgroupBarrier();
    }
}
