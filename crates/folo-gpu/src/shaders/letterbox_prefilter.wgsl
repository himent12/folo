// Box-prefilter pass for letterbox_rgb8 (fx > 1 || fy > 1): packs fx x fy averages into u32 [R,G,B,0].
// Params: 0 = pw * ph, 1 = pw, 2 = sw, 3 = sh, 4 = fx, 5 = fy, 6 = src_off (bytes).
@group(0) @binding(1) var<storage, read> SRC: array<u32>;
@group(0) @binding(2) var<storage, read_write> PRE: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let idx = linear_id(wid, nwg, lid, 256u);
    if (idx >= pu(0u)) { return; }
    let pw = pu(1u); let sw = pu(2u); let sh = pu(3u); let fx = pu(4u); let fy = pu(5u); let src_off = pu(6u);
    let x0 = (idx % pw) * fx; let x1 = min(x0 + fx, sw);
    let y0 = (idx / pw) * fy; let y1 = min(y0 + fy, sh);
    var s = vec3<u32>(0u);
    for (var y = y0; y < y1; y++) {
        var byte_off = src_off + (y * sw + x0) * 3u;
        var wi = byte_off >> 2u;
        var w0 = SRC[wi];
        for (var x = x0; x < x1; x++) {
            let phase = byte_off & 3u;
            if (phase == 0u) {
                s += vec3<u32>(w0 & 0xffu, (w0 >> 8u) & 0xffu, (w0 >> 16u) & 0xffu);
            } else if (phase == 1u) {
                s += vec3<u32>((w0 >> 8u) & 0xffu, (w0 >> 16u) & 0xffu, w0 >> 24u);
                if (x + 1u < x1) { wi += 1u; w0 = SRC[wi]; }
            } else {
                wi += 1u;
                let w1 = SRC[wi];
                if (phase == 2u) { s += vec3<u32>((w0 >> 16u) & 0xffu, w0 >> 24u, w1 & 0xffu); }
                else { s += vec3<u32>(w0 >> 24u, w1 & 0xffu, (w1 >> 8u) & 0xffu); }
                w0 = w1;
            }
            byte_off += 3u;
        }
    }
    let n = (x1 - x0) * (y1 - y0);
    let r = (s + vec3<u32>(n >> 1u)) / vec3<u32>(n);
    PRE[idx] = r.x | (r.y << 8u) | (r.z << 16u);
}
