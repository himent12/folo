// Distillation final reduction (1 WG): sums class + DFL partials; non-finite MISC[0] sets outputs to NaN.
// STATS: 0 cls, 1 dfl, 2 non-finite, 3 0; TOTAL[0] = total. Params: 0 = PC len, 1 = PD len, 2 = cls scale, 3 = dfl scale, 4 = B.
@group(0) @binding(1) var<storage, read> PC: array<f32>;
@group(0) @binding(2) var<storage, read> PD: array<f32>;
@group(0) @binding(3) var<storage, read> MISC: array<u32>;
@group(0) @binding(4) var<storage, read_write> STATS: array<f32>;
@group(0) @binding(5) var<storage, read_write> TOTAL: array<f32>;

var<workgroup> S: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
    var acc = vec2<f32>(0.0);
    for (var i = lid; i < pu(0u); i += 256u) { acc.x = acc.x + PC[i]; }
    for (var i = lid; i < pu(1u); i += 256u) { acc.y = acc.y + PD[i]; }
    S[lid] = acc;
    workgroupBarrier();
    for (var step = 128u; step > 0u; step = step >> 1u) {
        if (lid < step) { S[lid] = S[lid] + S[lid + step]; }
        workgroupBarrier();
    }
    if (lid == 0u) {
        var c = S[0].x * pf(2u);
        var d = S[0].y * pf(3u);
        var total = (c + d) * pf(4u);
        let bad = MISC[0] != 0u;
        if (bad) { let nan = bitcast<f32>(0x7fc00000u); c = nan; d = nan; total = nan; }
        STATS[0] = c; STATS[1] = d; STATS[2] = select(0.0, 1.0, bad); STATS[3] = 0.0;
        TOTAL[0] = total;
    }
}
