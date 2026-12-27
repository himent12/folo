// Shared DFL box decode and candidate emitter for `sites_decode` and `sites_decode_iou`.
// `detect_sites.rs` appends `detect_dfl_emit` after these bindings.
// Params: 0 = B * CAP, 1 = CAP, 2 = RM, 3 = W, 4 = stride, 5 = first anchor, 6 = OUT words/img, 7 = level bit.
@group(0) @binding(1) var<storage, read> RAW: array<T>;
@group(0) @binding(2) var<storage, read> SITES: array<u32>;
@group(0) @binding(3) var<storage, read> RECS: array<u32>;
@group(0) @binding(4) var<storage, read_write> OUT: array<atomic<u32>>;

fn sites_decode_emit(b: u32, s: u32, cap: u32, rm: u32, j: u32, best: u32, score_bits: u32, region: u32) {
    let w = pu(3u);
    let r = region + 2u + atomicAdd(&OUT[region], 1u) * RECORD_WORDS;
    detect_dfl_emit(b, s, cap, rm, f32(j % w) + 0.5, f32(j / w) + 0.5, pf(4u), pu(5u) + j, best, score_bits, r);
}
