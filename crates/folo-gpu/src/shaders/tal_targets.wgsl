// Task-aligned assigner, step 5 (docs/MODEL.md §7.3): one WG per (gt g, image b), one thread per pick.
// Writes SLOT = (t bits, is_pos) and DENSE = [label + 1 | t bits] for owned picks (first K2 if K2 > 0).
// Spec: K (<= 64), K2 (0 = off), HAS_WEIGHTS (optional bool), HAS_STAL (optional bool).
// Params: 0 = A, 1 = G, 2 = B·A, 3 = label off, 4 = eps, 5 = eps_free [, 6 = weight off when HAS_WEIGHTS].
@group(0) @binding(1) var<storage, read> PICK: array<u32>;
@group(0) @binding(2) var<storage, read> OWN: array<u32>;
@group(0) @binding(3) var<storage, read> META: array<u32>;
@group(0) @binding(4) var<storage, read_write> SLOT: array<u32>;
@group(0) @binding(5) var<storage, read_write> DENSE: array<u32>;

// @if HAS_STAL
var<workgroup> MM: array<u32, 64>;
// @else
var<workgroup> MM: array<f32, 64>;
// @endif
var<workgroup> UM: array<f32, 64>;
var<workgroup> POS: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let g = wid.x; let b = wid.y;
    let na = pu(0u); let gi = b * pu(1u) + g;
    let s = gi * K + lid;
    var pos = false; var a = 0u; var m_bits = 0u; var m = 0.0; var u = 0.0;
    if (lid < K) {
        a = PICK[3u * s];
        if (a != DET_NONE) {
            m_bits = PICK[3u * s + 1u];
            m = bitcast<f32>(m_bits);
            u = bitcast<f32>(PICK[3u * s + 2u]);
            pos = OWN[pu(2u) + b * na + a] == ~g;
        }
    }
    if (K2 > 0u) {
        POS[lid] = select(0u, 1u, pos);
        workgroupBarrier();
        var before = 0u;
        for (var j = 0u; j < lid; j = j + 1u) { before = before + POS[j]; }
        pos = pos && before < K2;
    }
// @if HAS_STAL
    MM[lid] = select(0u, m_bits, pos);
// @else
    MM[lid] = select(0.0, m, pos);
// @endif
    UM[lid] = select(0.0, u, pos);
    workgroupBarrier();
    for (var step = 32u; step > 0u; step = step >> 1u) {
        if (lid < step) {
            MM[lid] = max(MM[lid], MM[lid + step]);
            UM[lid] = max(UM[lid], UM[lid + step]);
        }
        workgroupBarrier();
    }
    if (lid < K) {
        var t_bits = 0u;
        if (pos) {
            let eps_f = pf(4u);
            let eps_free = pu(5u) != 0u;
// @if HAS_STAL
            let mm_bits = MM[0]; let mm = bitcast<f32>(mm_bits); let um = UM[0];
            if (!(m_bits < 0x7f800000u && mm_bits < 0x7f800000u && is_finite_f(um))) {
                let t = select(m * um / (mm + eps_f), select(0.0, (m / mm) * um, mm > 0.0), eps_free);
                t_bits = bitcast<u32>(t);
            } else if (m_bits != 0u && um > 0.0) {
                var use_split = false;
                if (eps_free) {
                    if (mm_bits != 0u) {
                        if (m_bits < 0x00800000u || mm_bits < 0x00800000u || mm_bits >= 0x7e800000u) { use_split = true; }
                        else { let t = (m / mm) * um; t_bits = bitcast<u32>(t); use_split = t == 0.0 || !is_finite_f(t); }
                    }
                } else {
                    let denom = mm + eps_f; let db = bitcast<u32>(denom);
                    if (m_bits < 0x00800000u || (mm_bits < 0x00800000u && eps_f == 0.0) || db < 0x00800000u || db >= 0x7e800000u) {
                        use_split = true;
                    } else { let t = m * um / denom; t_bits = bitcast<u32>(t); use_split = t == 0.0 || !is_finite_f(t); }
                }
                if (use_split) {
                    let m_sp = norm_f32_bits(m_bits); let mm_sp = norm_f32_bits(mm_bits); let um_sp = norm_f32(um);
                    if (eps_free) {
                        let rb = pack_pos_f32_bits(div_split(m_sp, mm_sp));
                        t_bits = select(0u, pack_pos_f32_bits(mul_split(norm_f32_bits(rb), um_sp)), rb != 0u);
                    } else {
                        let pb = pack_pos_f32_bits(mul_split(m_sp, um_sp));
                        let db = pack_pos_f32_bits(add_split(mm_sp, norm_f32(eps_f)));
                        t_bits = select(0u, pack_pos_f32_bits(div_split(norm_f32_bits(pb), norm_f32_bits(db))), pb != 0u && db != 0u);
                    }
                }
            }
// @else
            var t = select(m * UM[0] / (MM[0] + eps_f), select(0.0, (m / MM[0]) * UM[0], MM[0] > 0.0), eps_free);
// @if HAS_WEIGHTS
            t = t * bitcast<f32>(META[pu(6u) + gi]);
// @endif
            t_bits = bitcast<u32>(t);
// @endif
            let cell = b * na + a;
            DENSE[cell] = META[pu(3u) + gi] + 1u;
            DENSE[pu(2u) + cell] = t_bits;
        }
        SLOT[2u * s] = t_bits;
        SLOT[2u * s + 1u] = select(0u, 1u, pos);
    }
}
