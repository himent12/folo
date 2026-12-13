// Workgroup-parallel top-k per row (bitonic for D <= 512, k selection passes otherwise; exact f32::total_cmp).
// Spec: LARGEST, BITONIC. Params: 0 = rows, 1 = D, 2 = k. Values are raw u32 bits; indices are i64 (lo, 0).
@group(0) @binding(1) var<storage, read> X: array<u32>;
@group(0) @binding(2) var<storage, read_write> V: array<u32>;
@group(0) @binding(3) var<storage, read_write> I: array<u32>;

const TOPK_EMPTY: u32 = 0xffffffffu;

// Monotone f32::total_cmp key (-0 maps to +0 so ties break by index).
fn key(bits: u32) -> u32 {
    let b = select(bits, 0u, bits == 0x80000000u);
    return select(b ^ 0x80000000u, ~b, (b >> 31u) == 1u);
}

fn before(ka: u32, ia: u32, kb: u32, ib: u32) -> bool {
    if (ka != kb) { if (LARGEST) { return ka > kb; } return ka < kb; }
    return ia < ib;
}

fn better_slot(ka: u32, ia: u32, kb: u32, ib: u32) -> bool {
    if (ia == TOPK_EMPTY) { return false; }
    if (ib == TOPK_EMPTY) { return true; }
    return before(ka, ia, kb, ib);
}
