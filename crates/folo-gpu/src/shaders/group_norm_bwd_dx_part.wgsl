// Pass 1 of spatial-split GroupNorm (+ optional FiLM + optional activation) backward `dx`.
// Launches `(splits, ng, 1)` workgroups (`256` threads/WG). Each WG reduces `(sum(gw), sum(gw * xh), sum(xh))`
// over its slice `[start..end)` of group `row = wid.y` and writes `PART[row * (splits + 1) + s_idx]`.
// Workgroup `s_idx == 0` also copies `(mean, rstd_s, scale)` into `PART[row * (splits + 1) + splits]` so
// Pass 2 does not need a separate `STATS` binding (keeping FiLM backward within 8 storage buffers).
//
// `group_norm/split_shader.rs` prepends `vec_prelude` / `vec_prelude_f16`, scalar param preludes,
// `HAS_FILM`, `act_prelude`, `WGSL_LANE_SUM`, `GN_XH_HELPER`, `eval_gw`, `eval_gw_c`, `load_b`/`load_fs`/`load_fb`,
// bindings (`X`, `G`, `W`, optional `B`/`FS`/`FB`, `STATS`, `PART`), `wg_sum3_write`, and `@compute fn main`.
// Params: 0 = units, 1 = splits, 2 = chunk, 3 = cpg, 4 = hw_or_hwu, 5 = num_groups,
//         6 = step_c, 7 = step_s.
//         When `HAS_FILM`: 8 = fs_off, 9 = fs_stride, 10 = fb_off, 11 = fb_stride.

fn gn_bwd_dx_part_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let s_idx = wid.x;
    let row = wid.y;
    let units = pu(0u);
    let splits = pu(1u);
    let chunk = pu(2u);
    let cpg = pu(3u);
    let hw_or_hwu = pu(4u);
    let num_groups = pu(5u);
    let step_c = pu(6u);
    let step_s = pu(7u);
    let base = row * units;
    let start = s_idx * chunk;
    let end = min(start + chunk, units);
    let n_idx = row / num_groups;
    let g_base_c = (row - n_idx * num_groups) * cpg;
    var fs_base = 0u;
    var fb_base = 0u;
    if (HAS_FILM) {
        fs_base = pu(8u) + n_idx * pu(9u);
        fb_base = pu(10u) + n_idx * pu(11u);
    }
    let mean = STATS[row * 3u];
    let rstd_s = STATS[row * 3u + 1u];
    let scale = STATS[row * 3u + 2u];

    var s1 = 0.0;
    var s2 = 0.0;
    var s3 = 0.0;
    if (!VEC || HW_VEC4) {
        var i = start + lid;
        if (i < end) {
            var cg = i / hw_or_hwu;
            var si = i - cg * hw_or_hwu;
            var last_cg = 0xffffffffu;
            var wc = 1.0;
            var bc = 0.0;
            var s_eff = 1.0;
            var fbc = 0.0;
            loop {
                if (cg != last_cg) {
                    last_cg = cg;
                    let c = g_base_c + cg;
                    if (HAS_W) { wc = PWS(W[c]); }
                    bc = load_b(c);
                    if (HAS_FILM) {
                        s_eff = load_fs(fs_base + c);
                        fbc = load_fb(fb_base + c);
                    }
                }
                let xh = gn_xh(V4(X[base + i]), mean, rstd_s, scale);
                let gw = eval_gw_c(xh, V4(G[base + i]), wc, bc, s_eff, fbc);
                s1 += lane_sum(gw);
                s2 += lane_sum(gw * xh);
                s3 += lane_sum(xh);
                i += 256u;
                if (i >= end) { break; }
                cg += step_c;
                si += step_s;
                if (si >= hw_or_hwu) {
                    si -= hw_or_hwu;
                    cg += 1u;
                }
            }
        }
    } else {
        for (var i = start + lid; i < end; i += 256u) {
            let xh = gn_xh(V4(X[base + i]), mean, rstd_s, scale);
            let gw = eval_gw(xh, V4(G[base + i]), g_base_c, fs_base, fb_base, i, hw_or_hwu);
            s1 += lane_sum(gw);
            s2 += lane_sum(gw * xh);
            s3 += lane_sum(xh);
        }
    }

    let pbase = row * (splits + 1u);
    wg_sum3_write(lid, sgid, lane, s1, s2, s3, pbase, s_idx, splits, mean, rstd_s, scale);
}
