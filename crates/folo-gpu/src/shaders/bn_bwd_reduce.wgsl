// Pass 1 of BatchNorm backward: per-thread partial sums of dz and dz·x̂ into PART [C, chunks, 2].
// `norm/mod.rs` appends subgroup or shared-memory reduction.
// Grid: (C, chunks). Params: 0..6 as bn_stats; [7..10 = x_off, x_n_stride, g_off, g_n_stride].
@group(0) @binding(1) var<storage, read> X: array<E>;
@group(0) @binding(2) var<storage, read> G: array<E>;
@group(0) @binding(3) var<storage, read> MEAN: array<f32>;
@group(0) @binding(4) var<storage, read> INVSTD: array<f32>;
@group(0) @binding(5) var<storage, read> W: array<f32>;
@group(0) @binding(6) var<storage, read> B: array<f32>;
@group(0) @binding(7) var<storage, read_write> PART: array<f32>;

struct BnIdx { e: u32, wi: u32, xi: u32, gi: u32 }

fn bn_bwd_adv(s: ptr<function, BnIdx>, hw: u32, step_i: u32, x_step: u32, g_step: u32, x_gap: u32, g_gap: u32) {
    (*s).e += 256u; (*s).wi += step_i; (*s).xi += x_step;
    if (IS_STRIDED) { (*s).gi += g_step; }
    if ((*s).wi >= hw) {
        (*s).wi -= hw; (*s).xi += x_gap;
        if (IS_STRIDED) { (*s).gi += g_gap; }
    }
}

fn bn_bwd_reduce_thread(c: u32, chunk: u32, lid: u32) -> vec2<f32> {
    let channels = pu(0u); let hw = pu(1u);
    let start = chunk * pu(3u); let end = min(start + pu(3u), pu(2u));
    let m = MEAN[c]; let inv = INVSTD[c]; let wc = W[c]; let bc = B[c];
    let step_n = pu(5u); let step_i = pu(6u);
    let ch_off = c * hw;
    let x_ns = select(channels * hw, pu(8u), IS_STRIDED);
    let g_ns = select(channels * hw, pu(10u), IS_STRIDED);
    let x_step = step_n * x_ns + step_i; let g_step = step_n * g_ns + step_i;
    let x_gap = x_ns - hw; let g_gap = g_ns - hw;
    var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0);
    let e0 = start + lid; let n0 = e0 / hw; let wi0 = e0 - n0 * hw;
    var st = BnIdx(
        e0, wi0,
        select(0u, pu(7u), IS_STRIDED) + n0 * x_ns + ch_off + wi0,
        select(0u, pu(9u), IS_STRIDED) + n0 * g_ns + ch_off + wi0,
    );
    if (VEC) {
        loop {
            if (st.e + 256u >= end) { break; }
            let xi0 = st.xi; let gi0 = select(xi0, st.gi, IS_STRIDED);
            bn_bwd_adv(&st, hw, step_i, x_step, g_step, x_gap, g_gap);
            let xi1 = st.xi; let gi1 = select(xi1, st.gi, IS_STRIDED);
            bn_bwd_adv(&st, hw, step_i, x_step, g_step, x_gap, g_gap);
            let xv0 = V4(X[xi0]); let gv0 = V4(G[gi0]);
            let xv1 = V4(X[xi1]); let gv1 = V4(G[gi1]);
            let xh0 = (xv0 - vec4<f32>(m)) * inv; var dz0 = gv0;
            if (ACT != 0u) { dz0 *= bn_act_grad(xh0 * wc + vec4<f32>(bc)); }
            let xh1 = (xv1 - vec4<f32>(m)) * inv; var dz1 = gv1;
            if (ACT != 0u) { dz1 *= bn_act_grad(xh1 * wc + vec4<f32>(bc)); }
            a1 += dz0 + dz1;
            a2 += dz0 * xh0 + dz1 * xh1;
        }
        if (st.e < end) {
            let xh = (V4(X[st.xi]) - vec4<f32>(m)) * inv;
            var dz = V4(G[select(st.xi, st.gi, IS_STRIDED)]);
            if (ACT != 0u) { dz *= bn_act_grad(xh * wc + vec4<f32>(bc)); }
            a1 += dz; a2 += dz * xh;
        }
    } else {
        loop {
            if (st.e >= end) { break; }
            let xh = (V4(X[st.xi]).x - m) * inv;
            var dz = V4(G[select(st.xi, st.gi, IS_STRIDED)]).x;
            if (ACT != 0u) { dz *= bn_act_grad_f32(xh * wc + bc); }
            a1.x += dz; a2.x += dz * xh;
            bn_bwd_adv(&st, hw, step_i, x_step, g_step, x_gap, g_gap);
        }
    }
    return vec2<f32>(
        select(a1.x, (a1.x + a1.y) + (a1.z + a1.w), VEC),
        select(a2.x, (a2.x + a2.y) + (a2.z + a2.w), VEC),
    );
}
