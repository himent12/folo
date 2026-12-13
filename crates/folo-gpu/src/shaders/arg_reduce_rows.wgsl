// Workgroup-parallel argmax/argmin along contiguous last axis (NaN wins, ties by smallest index).
// Spec: MAX, MODE (0 single-pass, 1 split-K pass 1, 2 split-K merge), VEC4.
// Params: MODE 0: 0=rows, 1=r_units; MODE 1: +2=splits, 3=chunk; MODE 2: 0=rows, 1=splits.
const ARG_EMPTY: u32 = 0xffffffffu;

fn isnan1(v: f32) -> bool { return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u; }

fn arg_better(va: f32, ia: u32, vb: f32, ib: u32) -> bool {
    if (ia == ARG_EMPTY) { return false; }
    if (ib == ARG_EMPTY) { return true; }
    let na = isnan1(va); let nb = isnan1(vb);
    if (na && nb) { return ia < ib; }
    if (na) { return true; }
    if (nb) { return false; }
    if (MAX) { return va > vb || (va == vb && ia < ib); }
    return va < vb || (va == vb && ia < ib);
}

fn arg_write(row: u32, bv: f32, bi: u32) {
    if (MODE == 1u) { Y[2u * row] = bitcast<u32>(bv); Y[2u * row + 1u] = bi; }
    else { Y[2u * row] = bi; Y[2u * row + 1u] = 0u; }
}
