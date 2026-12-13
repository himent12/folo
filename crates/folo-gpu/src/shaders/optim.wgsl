// In-place optimizer updates (`V = f32 | vec4<f32>`), matching folo-nn CPU op order.
// Spec: MODE (0..1 SGD, 2 AdamW, 3 axpby, 4..7 decoupled/cautious SGD), FLAG, NESTEROV, VEC4.
// Params: 0 = n; SGD: 1 = lr, 2 = mu, 3 = wd; AdamW: 1..8 = decay, b1, 1-b1, b2, 1-b2, step, sqrt(1-b2^t), eps; axpby: 1 = a, 2 = b.
@group(0) @binding(1) var<storage, read_write> PARAM: array<V>;
@group(0) @binding(2) var<storage, read> G: array<V>;
@group(0) @binding(3) var<storage, read_write> S0: array<V>;
@group(0) @binding(4) var<storage, read_write> S1: array<V>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let i = linear_id(wid, nwg, lid, 256u);
    if (i >= pu(0u)) { return; }
    let g = G[i];
    var p = PARAM[i];
    switch MODE {
        case 0u, 1u: {
            var d = g;
            if (FLAG) { d = g + pf(3u) * p; }
            if (MODE == 1u) {
                let mu = pf(2u);
                let b = mu * S0[i] + d;
                S0[i] = b;
                if (NESTEROV) { d = d + mu * b; } else { d = b; }
            }
            p = p + (-pf(1u)) * d;
        }
        case 2u: {
            if (FLAG) { p = p * pf(1u); }
            let m = pf(2u) * S0[i] + pf(3u) * g;
            let v = pf(4u) * S1[i] + pf(5u) * (g * g);
            S0[i] = m; S1[i] = v;
            p = p + (-pf(6u)) * (m / (sqrt(v) / pf(7u) + V(pf(8u))));
        }
        case 4u, 5u, 6u, 7u: {
            var u = g;
            if (MODE == 5u || MODE == 7u) {
                let mu = pf(2u);
                let b = mu * S0[i] + g;
                S0[i] = b;
                if (NESTEROV) { u = g + mu * b; } else { u = b; }
            }
            var decay = V(0.0);
            if (FLAG) {
                if (MODE >= 6u) { decay = select(V(0.0), pf(3u) * p, u * p > V(0.0)); }
                else { decay = pf(3u) * p; }
            }
            p = p - pf(1u) * u - decay;
        }
        default: { p = p * pf(1u) + g * pf(2u); }
    }
    PARAM[i] = p;
}
