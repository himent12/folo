// Shared backward `dx` kernel for LayerNorm (`!RMS`), LayerNorm+AdaLN, RMSNorm (`RMS`), and GroupNorm (+FiLM +Act).
// `layer_norm/shader.rs` and `group_norm/shader.rs` prepend `NormBwdRow`, `norm_bwd_row`, `norm_bwd_stats`,
// `norm_bwd_xh`, `norm_bwd_gw`, `norm_bwd_out`, bindings, preludes, and `@compute fn main`.

fn norm_bwd_dx_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let row = wid.y * nwg.x + wid.x;
    let rows = pu(0u); let units = pu(1u);
    let valid = row < rows; let base = row * units;
    let rc = norm_bwd_row(row);
    var st = vec3<f32>(0.0, 0.0, 1.0);
    if (valid) { st = norm_bwd_stats(row); }

    var xhs: array<vec4<f32>, 4>; var gws: array<vec4<f32>, 4>;
    var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;
    if (CACHE_ROW && valid) {
        for (var j = 0u; j < 4u; j++) {
            let idx = lid + j * 256u;
            if (idx < units) {
                let xh = norm_bwd_xh(V4(X[base + idx]), st); let gw = norm_bwd_gw(xh, V4(G[base + idx]), idx, rc);
                xhs[j] = xh; gws[j] = gw; s2 += lane_sum(gw * xh);
                if (!RMS) { s1 += lane_sum(gw); s3 += lane_sum(xh); }
            }
        }
    } else if (!CACHE_ROW && valid) {
        for (var i = lid; i < units; i += 256u) {
            let xh = norm_bwd_xh(V4(X[base + i]), st); let gw = norm_bwd_gw(xh, V4(G[base + i]), i, rc);
            s2 += lane_sum(gw * xh); if (!RMS) { s1 += lane_sum(gw); s3 += lane_sum(xh); }
        }
    }

    var c1_adj = 0.0; var c2_d = 0.0;
    if (RMS) {
        c2_d = reduce_sum1(lid, sgid, lane, s2) * rc.inv_m;
    } else {
        let sums = reduce_sum3(lid, sgid, lane, s1, s2, s3);
        c2_d = sums.y * rc.inv_m; c1_adj = sums.x * rc.inv_m - (sums.z * rc.inv_m) * c2_d;
    }
    if (!valid) { return; }
    if (CACHE_ROW) {
        for (var j = 0u; j < 4u; j++) {
            let idx = lid + j * 256u;
            if (idx < units) {
                let sub = select(vec4<f32>(c1_adj) + xhs[j] * c2_d, xhs[j] * c2_d, RMS);
                DX[base + idx] = norm_bwd_out(gws[j] - sub, st);
            }
        }
    } else {
        for (var i = lid; i < units; i += 256u) {
            let xh = norm_bwd_xh(V4(X[base + i]), st); let gw = norm_bwd_gw(xh, V4(G[base + i]), i, rc);
            let sub = select(vec4<f32>(c1_adj) + xh * c2_d, xh * c2_d, RMS);
            DX[base + i] = norm_bwd_out(gw - sub, st);
        }
    }
}
