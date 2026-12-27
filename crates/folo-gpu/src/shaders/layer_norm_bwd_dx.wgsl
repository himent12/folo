// Shared backward `dx` kernel for LayerNorm (`!RMS`), LayerNorm+AdaLN, RMSNorm (`RMS`), and GroupNorm (+FiLM +Act).
// `layer_norm/shader.rs` and `group_norm/shader.rs` prepend `NormBwdRow`, `norm_bwd_row`, `norm_bwd_stats`,
// `norm_bwd_xh`, `norm_bwd_gw`, `norm_bwd_out`, bindings, preludes, and `@compute fn main`.

fn norm_bwd_sub(xh: vec4<f32>, c1_adj: f32, c2_d: f32) -> vec4<f32> {
    if (RMS) { return xh * c2_d; } else { return vec4<f32>(c1_adj) + xh * c2_d; }
}

fn norm_bwd_dx_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let row = wid.y * nwg.x + wid.x;
    let rows = pu(0u); let units = pu(1u);
    let valid = row < rows; let base = row * units;
    let rc = norm_bwd_row(row);
    var st = vec3<f32>(0.0, 0.0, 1.0);
    if (valid) { st = norm_bwd_stats(row); }

    let u0 = lid; let u1 = lid + 256u; let u2 = lid + 512u; let u3 = lid + 768u;
    var xh0 = vec4<f32>(0.0); var xh1 = vec4<f32>(0.0); var xh2 = vec4<f32>(0.0); var xh3 = vec4<f32>(0.0);
    var gw0 = vec4<f32>(0.0); var gw1 = vec4<f32>(0.0); var gw2 = vec4<f32>(0.0); var gw3 = vec4<f32>(0.0);
    var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;
    if (CACHE_ROW && valid) {
        if (u0 < units) {
            xh0 = norm_bwd_xh(V4(X[base + u0]), st); gw0 = norm_bwd_gw(xh0, V4(G[base + u0]), u0, rc);
            s2 += lane_sum(gw0 * xh0); if (!RMS) { s1 += lane_sum(gw0); s3 += lane_sum(xh0); }
        }
        if (u1 < units) {
            xh1 = norm_bwd_xh(V4(X[base + u1]), st); gw1 = norm_bwd_gw(xh1, V4(G[base + u1]), u1, rc);
            s2 += lane_sum(gw1 * xh1); if (!RMS) { s1 += lane_sum(gw1); s3 += lane_sum(xh1); }
        }
        if (u2 < units) {
            xh2 = norm_bwd_xh(V4(X[base + u2]), st); gw2 = norm_bwd_gw(xh2, V4(G[base + u2]), u2, rc);
            s2 += lane_sum(gw2 * xh2); if (!RMS) { s1 += lane_sum(gw2); s3 += lane_sum(xh2); }
        }
        if (u3 < units) {
            xh3 = norm_bwd_xh(V4(X[base + u3]), st); gw3 = norm_bwd_gw(xh3, V4(G[base + u3]), u3, rc);
            s2 += lane_sum(gw3 * xh3); if (!RMS) { s1 += lane_sum(gw3); s3 += lane_sum(xh3); }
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
        if (u0 < units) { DX[base + u0] = norm_bwd_out(gw0 - norm_bwd_sub(xh0, c1_adj, c2_d), st); }
        if (u1 < units) { DX[base + u1] = norm_bwd_out(gw1 - norm_bwd_sub(xh1, c1_adj, c2_d), st); }
        if (u2 < units) { DX[base + u2] = norm_bwd_out(gw2 - norm_bwd_sub(xh2, c1_adj, c2_d), st); }
        if (u3 < units) { DX[base + u3] = norm_bwd_out(gw3 - norm_bwd_sub(xh3, c1_adj, c2_d), st); }
    } else {
        for (var i = lid; i < units; i += 256u) {
            let xh = norm_bwd_xh(V4(X[base + i]), st); let gw = norm_bwd_gw(xh, V4(G[base + i]), i, rc);
            DX[base + i] = norm_bwd_out(gw - norm_bwd_sub(xh, c1_adj, c2_d), st);
        }
    }
}
