// Pass 3 of BatchNorm backward: DX = w·invstd·(dz - db/n - x̂·dw/n), K = (mean, invstd, w, b, db/n, dw/n).
// Spec: VEC4, GRID3D, STRIDED. Params: 0 = elements (E), 1 = C, 2 = hw_units, [3..6 = x/g off & stride].
@group(0) @binding(1) var<storage, read> X: array<E>;
@group(0) @binding(2) var<storage, read> G: array<E>;
@group(0) @binding(3) var<storage, read> K: array<f32>;
@group(0) @binding(4) var<storage, read_write> DX: array<E>;

fn bn_dx_v4(xv: vec4<f32>, gv: vec4<f32>, m: f32, inv: f32, w: f32, b: f32, db_n: f32, dw_n: f32, sc: f32) -> E {
    let xh = (xv - m) * inv;
    var dz = gv;
    if (ACT != 0u) { dz *= bn_act_grad(xh * w + b); }
    return OUT(sc * (dz - db_n - xh * dw_n));
}

fn bn_dx_f32(xv: f32, gv: f32, m: f32, inv: f32, w: f32, b: f32, db_n: f32, dw_n: f32, sc: f32) -> E {
    let xh = (xv - m) * inv;
    var dz = gv;
    if (ACT != 0u) { dz *= bn_act_grad_f32(xh * w + b); }
    return OUT(vec4<f32>(sc * (dz - db_n - xh * dw_n)));
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let channels = pu(1u); let hw = pu(2u);
    if (USE_GRID3D) {
        let j0 = wid.x * 512u + lid;
        if (j0 >= hw) { return; }
        let c = wid.y; let n = wid.z;
        let k = 6u * c;
        let m = K[k]; let inv = K[k + 1u]; let w = K[k + 2u];
        let b = K[k + 3u]; let db_n = K[k + 4u]; let dw_n = K[k + 5u];
        let sc = w * inv;
        let ch_j0 = c * hw + j0;
        let dx_i0 = n * channels * hw + ch_j0;
        let x_i0 = select(dx_i0, pu(3u) + n * pu(4u) + ch_j0, IS_STRIDED);
        let g_i0 = select(dx_i0, pu(5u) + n * pu(6u) + ch_j0, IS_STRIDED);
        if (j0 + 256u < hw) {
            let x_i1 = x_i0 + 256u; let g_i1 = g_i0 + 256u; let dx_i1 = dx_i0 + 256u;
            if (VEC) {
                let xv0 = V4(X[x_i0]); let gv0 = V4(G[g_i0]);
                let xv1 = V4(X[x_i1]); let gv1 = V4(G[g_i1]);
                DX[dx_i0] = bn_dx_v4(xv0, gv0, m, inv, w, b, db_n, dw_n, sc);
                DX[dx_i1] = bn_dx_v4(xv1, gv1, m, inv, w, b, db_n, dw_n, sc);
            } else {
                let xv0 = V4(X[x_i0]).x; let gv0 = V4(G[g_i0]).x;
                let xv1 = V4(X[x_i1]).x; let gv1 = V4(G[g_i1]).x;
                DX[dx_i0] = bn_dx_f32(xv0, gv0, m, inv, w, b, db_n, dw_n, sc);
                DX[dx_i1] = bn_dx_f32(xv1, gv1, m, inv, w, b, db_n, dw_n, sc);
            }
        } else {
            if (VEC) { DX[dx_i0] = bn_dx_v4(V4(X[x_i0]), V4(G[g_i0]), m, inv, w, b, db_n, dw_n, sc); }
            else { DX[dx_i0] = bn_dx_f32(V4(X[x_i0]).x, V4(G[g_i0]).x, m, inv, w, b, db_n, dw_n, sc); }
        }
        return;
    }
    let i = linear_id(wid, nwg, lid, 256u);
    if (i >= pu(0u)) { return; }
    let p = i / hw; let j = i - p * hw;
    let n = p / channels; let c = p - n * channels;
    let ch_j = c * hw + j;
    let x_i = select(i, pu(3u) + n * pu(4u) + ch_j, IS_STRIDED);
    let g_i = select(i, pu(5u) + n * pu(6u) + ch_j, IS_STRIDED);
    let k = 6u * c;
    let inv = K[k + 1u]; let w = K[k + 2u];
    if (VEC) { DX[i] = bn_dx_v4(V4(X[x_i]), V4(G[g_i]), K[k], inv, w, K[k + 3u], K[k + 4u], K[k + 5u], w * inv); }
    else { DX[i] = bn_dx_f32(V4(X[x_i]).x, V4(G[g_i]).x, K[k], inv, w, K[k + 3u], K[k + 4u], K[k + 5u], w * inv); }
}
