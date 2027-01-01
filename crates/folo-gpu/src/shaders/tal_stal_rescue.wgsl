// Task-aligned assigner, post-conflict STAL fallback (docs/MODEL.md §7.3): one 256-thread WG per image b.
// Spec: K (<= 64), HAS_WEIGHTS (optional bool).
// Params: 0 = A, 1 = G, 2 = B·A, 3 = gt box off, 4 = label off, 5 = count off, 6 = stal_min_px, 7 = min_k [, 8 = weight off].
@group(0) @binding(1) var<storage, read> PD: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> META: array<u32>;
@group(0) @binding(3) var<storage, read_write> PICK: array<u32>;
@group(0) @binding(4) var<storage, read_write> OWN: array<u32>;
@group(0) @binding(5) var<storage, read_write> SLOT: array<u32>;
@group(0) @binding(6) var<storage, read_write> DENSE: array<u32>;
@group(0) @binding(7) var<storage, read_write> GT_INFO: array<u32>;

var<workgroup> SD: array<f32, 256>;
var<workgroup> SA: array<u32, 256>;
var<workgroup> SW: array<u32, 256>;
var<workgroup> CANDS: array<u32, 8>;
var<workgroup> UFLAG: u32;

// A `return` inside the loop is just as right, but Mesa's software driver crashes on it (fixed in Mesa 26.2.0).
fn find_free_slot(gi: u32) -> u32 {
    let base = gi * K; var free = DET_NONE;
    for (var k = 0u; k < K; k++) { let s = base + k; if (free == DET_NONE && SLOT[2u * s + 1u] == 0u) { free = s; } }
    return free;
}
fn assign_slot(b_anchor_base: u32, ba: u32, gi: u32, g: u32, a: u32, new_s: u32, gt: vec4<f32>, stal_c: f32) {
    PICK[3u * new_s] = a; SLOT[2u * new_s] = bitcast<u32>(safe_stal_score(gt, PD[b_anchor_base + a], stal_c)); SLOT[2u * new_s + 1u] = 1u;
    OWN[b_anchor_base + a] = g; OWN[ba + b_anchor_base + a] = new_s;
    let info = GT_INFO[gi]; GT_INFO[gi] = ((info & 0x7fffffffu) + 1u) | (info & 0x80000000u);
}
fn assign_free(b_anchor_base: u32, ba: u32, gi: u32, g: u32, a: u32, gt: vec4<f32>, stal_c: f32) {
    let new_s = find_free_slot(gi); if (new_s != DET_NONE) { assign_slot(b_anchor_base, ba, gi, g, a, new_s, gt, stal_c); }
}
fn steal_anchor(b_anchor_base: u32, b_gt_base: u32, ba: u32, gi: u32, g: u32, a: u32, gt: vec4<f32>, stal_c: f32) {
    let new_s = find_free_slot(gi); if (new_s == DET_NONE) { return; }
    let og = OWN[b_anchor_base + a]; let old_s = OWN[ba + b_anchor_base + a];
    PICK[3u * old_s] = DET_NONE; SLOT[2u * old_s] = 0u; SLOT[2u * old_s + 1u] = 0u;
    let ogi = b_gt_base + og; let og_info = GT_INFO[ogi];
    GT_INFO[ogi] = ((og_info & 0x7fffffffu) - 1u) | (og_info & 0x80000000u);
    assign_slot(b_anchor_base, ba, gi, g, a, new_s, gt, stal_c);
}
fn anchor_d2(a: u32, gcx: f32, gcy: f32) -> f32 {
    let s_a = bitcast<f32>(META[3u * a + 2u]);
    let dx = bitcast<f32>(META[3u * a]) * s_a - gcx; let dy = bitcast<f32>(META[3u * a + 1u]) * s_a - gcy;
    return dx * dx + dy * dy;
}
fn wg_min_dist(lid: u32, d: f32, a: u32) {
    SD[lid] = d; SA[lid] = a; SW[lid] = lid; workgroupBarrier();
    for (var step = 128u; step > 0u; step = step >> 1u) {
        if (lid < step) {
            let off = lid + step;
            if (dist_before(SD[off], SA[off], SD[lid], SA[lid])) { SD[lid] = SD[off]; SA[lid] = SA[off]; SW[lid] = SW[off]; }
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let b = wid.x; let na = pu(0u); let ng = pu(1u); let ba = pu(2u);
    let gt_box_off = pu(3u); let gt_label_off = pu(4u); let gt_count_off = pu(5u);
    let stal_min_px = pf(6u); let min_k = pu(7u); let n_gt = META[gt_count_off + b];
    if (n_gt == 0u || min_k == 0u) { return; }
    let stal_c = stal_nwd_scale(stal_min_px); let probe_k = min(min_k + 6u, min(na, 8u));
    let b_anchor_base = b * na; let b_gt_base = b * ng;
    for (var a = lid; a < na; a += 256u) { OWN[b_anchor_base + a] = DET_NONE; OWN[ba + b_anchor_base + a] = DET_NONE; }
    storageBarrier();
    for (var g = lid; g < n_gt; g += 256u) {
        let gi = b_gt_base + g; let o = gt_box_off + 4u * gi;
        let gt = vec4<f32>(bitcast<f32>(META[o]), bitcast<f32>(META[o + 1u]), bitcast<f32>(META[o + 2u]), bitcast<f32>(META[o + 3u]));
        let small = is_stal_small(gt, stal_min_px); var cnt = 0u; let base = gi * K;
        for (var k = 0u; k < K; k++) {
            let s = base + k;
            if (SLOT[2u * s + 1u] == 1u) {
                cnt = cnt + 1u; let a = PICK[3u * s]; OWN[b_anchor_base + a] = g; OWN[ba + b_anchor_base + a] = s;
                let t_bits = SLOT[2u * s]; let t_abs = t_bits & 0x7fffffffu;
                if (small && (t_abs == 0u || ((t_bits & 0x80000000u) != 0u && t_abs <= 0x7f800000u))) {
                    SLOT[2u * s] = bitcast<u32>(safe_stal_score(gt, PD[b_anchor_base + a], stal_c));
                }
            }
        }
        GT_INFO[gi] = cnt | select(0u, 0x80000000u, small);
    }
    storageBarrier();
    for (var g = 0u; g < n_gt; g++) {
        let gi = b_gt_base + g; let o = gt_box_off + 4u * gi;
        let gt = vec4<f32>(bitcast<f32>(META[o]), bitcast<f32>(META[o + 1u]), bitcast<f32>(META[o + 2u]), bitcast<f32>(META[o + 3u]));
        if (!is_stal_small(gt, stal_min_px)) { continue; }
        if (lid == 0u) { UFLAG = select(0u, 1u, (GT_INFO[gi] & 0x7fffffffu) < min_k); }
        if (workgroupUniformLoad(&UFLAG) == 0u) { continue; }
        let gcx = 0.5 * (gt.x + gt.z); let gcy = 0.5 * (gt.y + gt.w);
        var ld: array<f32, 8>; var la: array<u32, 8>; var llen = 0u;
        for (var a = lid; a < na; a += 256u) {
            let d2 = anchor_d2(a, gcx, gcy); var pos = llen;
            if (llen < probe_k) { llen = llen + 1u; }
            else if (dist_before(d2, a, ld[probe_k - 1u], la[probe_k - 1u])) { pos = probe_k - 1u; } else { continue; }
            while (pos > 0u && dist_before(d2, a, ld[pos - 1u], la[pos - 1u])) { ld[pos] = ld[pos - 1u]; la[pos] = la[pos - 1u]; pos = pos - 1u; }
            ld[pos] = d2; la[pos] = a;
        }
        var lhead = 0u;
        for (var r = 0u; r < probe_k; r++) {
            wg_min_dist(lid, select(0.0, ld[lhead], lhead < llen), select(DET_NONE, la[lhead], lhead < llen));
            if (lid == 0u) { CANDS[r] = SA[0]; } if (lid == SW[0]) { lhead = lhead + 1u; } workgroupBarrier();
        }
        if (lid == 0u) {
            var cur_cnt = GT_INFO[gi] & 0x7fffffffu;
            for (var r = 0u; r < probe_k; r++) {
                if (cur_cnt >= min_k) { break; }
                let a = CANDS[r];
                if (a != DET_NONE && OWN[b_anchor_base + a] == DET_NONE) { assign_free(b_anchor_base, ba, gi, g, a, gt, stal_c); cur_cnt = cur_cnt + 1u; }
            }
            let allow_last = probe_k == na;
            while (cur_cnt < min_k) {
                var chosen = DET_NONE;
                for (var prio = 0u; prio < 3u && chosen == DET_NONE; prio++) {
                    if (prio == 2u && !(allow_last && cur_cnt == 0u)) { break; }
                    for (var r = 0u; r < probe_k; r++) {
                        let a = CANDS[r]; if (a == DET_NONE) { continue; }
                        let og = OWN[b_anchor_base + a]; if (og == DET_NONE || og == g) { continue; }
                        let oi = GT_INFO[b_gt_base + og]; let oc = oi & 0x7fffffffu; let osm = (oi & 0x80000000u) != 0u;
                        if (select(select(oc > 1u, osm && oc > min_k, prio == 1u), !osm && oc > 1u, prio == 0u)) { chosen = a; break; }
                    }
                }
                if (chosen == DET_NONE) { break; }
                steal_anchor(b_anchor_base, b_gt_base, ba, gi, g, chosen, gt, stal_c); cur_cnt = cur_cnt + 1u;
            }
        }
        storageBarrier();
        if (probe_k < na) {
            for (var wide_iter = 0u; wide_iter < 2u; wide_iter++) {
                if (lid == 0u) { UFLAG = select(0u, 1u, (GT_INFO[gi] & 0x7fffffffu) < min_k && (wide_iter == 0u || SW[0] != 0u)); }
                if (workgroupUniformLoad(&UFLAG) == 0u) { break; }
                let w_cnt = GT_INFO[gi] & 0x7fffffffu;
                var bd = array<f32, 4>(0.0, 0.0, 0.0, 0.0); var ba_idx = array<u32, 4>(DET_NONE, DET_NONE, DET_NONE, DET_NONE);
                for (var a = lid; a < na; a += 256u) {
                    let og = OWN[b_anchor_base + a]; var bucket = 4u;
                    if (og == DET_NONE) { bucket = 0u; } else if (og != g) {
                        let oi = GT_INFO[b_gt_base + og]; let og_small = (oi & 0x80000000u) != 0u; let og_cnt = oi & 0x7fffffffu;
                        if (!og_small && og_cnt > 1u) { bucket = 1u; } else if (og_small && og_cnt > min_k) { bucket = 2u; } else if (w_cnt == 0u && og_cnt > 1u) { bucket = 3u; }
                    }
                    if (bucket < 4u) { let d2 = anchor_d2(a, gcx, gcy); if (dist_before(d2, a, bd[bucket], ba_idx[bucket])) { bd[bucket] = d2; ba_idx[bucket] = a; } }
                }
                for (var bk = 0u; bk < 4u; bk++) { wg_min_dist(lid, bd[bk], ba_idx[bk]); if (lid == 0u) { CANDS[bk] = SA[0]; } workgroupBarrier(); }
                if (lid == 0u) {
                    var pick_a = DET_NONE; var is_free = false;
                    if (CANDS[0] != DET_NONE) { pick_a = CANDS[0]; is_free = true; }
                    else if (CANDS[1] != DET_NONE) { pick_a = CANDS[1]; }
                    else if (CANDS[2] != DET_NONE) { pick_a = CANDS[2]; }
                    else if (w_cnt == 0u && CANDS[3] != DET_NONE) { pick_a = CANDS[3]; }
                    if (pick_a != DET_NONE) {
                        if (is_free) { assign_free(b_anchor_base, ba, gi, g, pick_a, gt, stal_c); }
                        else { steal_anchor(b_anchor_base, b_gt_base, ba, gi, g, pick_a, gt, stal_c); }
                    }
                    SW[0] = select(0u, 1u, pick_a != DET_NONE);
                }
                storageBarrier();
            }
        }
    }
    let n_slots = n_gt * K;
    for (var local_s = lid; local_s < n_slots; local_s += 256u) {
        let s = b_gt_base * K + local_s;
        if (SLOT[2u * s + 1u] == 1u) {
            let gi = b_gt_base + local_s / K; var t_bits = SLOT[2u * s];
// @if HAS_WEIGHTS
            t_bits = bitcast<u32>(bitcast<f32>(t_bits) * bitcast<f32>(META[pu(8u) + gi]));
            SLOT[2u * s] = t_bits;
// @endif
            let cell = b_anchor_base + PICK[3u * s];
            DENSE[cell] = META[gt_label_off + gi] + 1u; DENSE[ba + cell] = t_bits;
        }
    }
}
