// Workgroup-parallel top-k helpers (exact f32::total_cmp, -0.0 == +0.0, ties broken by lower index).
// Spec: LARGEST (+ path-specific constants). Values are raw u32 bits; indices are i64 (lo, 0).
const TOPK_EMPTY: u32 = 0xffffffffu;
// Monotone f32::total_cmp key (-0 maps to +0 so ties break by index).
fn key(bits: u32) -> u32 {
    let b = select(bits, 0u, bits == 0x80000000u);
    return select(b ^ 0x80000000u, ~b, (b >> 31u) == 1u);
}
// Direction-normalized ascending sort key: smaller `okey` always ranks earlier.
fn okey(bits: u32) -> u32 {
    let k = key(bits);
    if (LARGEST) { return ~k; }
    return k;
}
fn before(ka: u32, ia: u32, kb: u32, ib: u32) -> bool {
    if (ka != kb) { if (LARGEST) { return ka > kb; } return ka < kb; }
    return ia < ib;
}
fn better_slot(ka: u32, ia: u32, kb: u32, ib: u32) -> bool {
    if (ia == TOPK_EMPTY) { return false; } if (ib == TOPK_EMPTY) { return true; } return before(ka, ia, kb, ib);
}
// Ascending order on direction-normalized `okey`, sorting `TOPK_EMPTY` strictly last.
fn sort_before(ka: u32, ia: u32, kb: u32, ib: u32) -> bool {
    if (ia == TOPK_EMPTY) { return false; } if (ib == TOPK_EMPTY) { return true; }
    if (ka != kb) { return ka < kb; }
    return ia < ib;
}
