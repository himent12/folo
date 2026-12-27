// Shared reduction helpers for `reduce_rows` and `reduce_cols` (`reduce/mod.rs` sets `ID_IDX` and bindings).
// Spec: OP (0 sum, 1 max, 2 min), SPLIT, VEC4.

fn identity() -> f32 { return pf(ID_IDX); }
fn isnan1(v: f32) -> bool { return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u; }
fn isnan4(v: vec4<f32>) -> vec4<bool> { return (bitcast<vec4<u32>>(v) & vec4<u32>(0x7fffffffu)) > vec4<u32>(0x7f800000u); }

fn combine(a: f32, b: f32) -> f32 {
    switch OP {
        case 1u: { if (isnan1(a)) { return a; } if (isnan1(b)) { return b; } return max(a, b); }
        case 2u: { if (isnan1(a)) { return a; } if (isnan1(b)) { return b; } return min(a, b); }
        default: { return a + b; }
    }
}

fn combine4(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    switch OP {
        case 1u: { return select(select(max(a, b), b, isnan4(b)), a, isnan4(a)); }
        case 2u: { return select(select(min(a, b), b, isnan4(b)), a, isnan4(a)); }
        default: { return a + b; }
    }
}
