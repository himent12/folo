// `layer_norm_warp_fwd.wgsl` for rows whose values are all F16 (same callers, hooks and `#` lines). F32 sums of up to
// 1024 F16 values and of their squares neither overflow nor vanish, so nothing has to be rescaled, and a row takes
// three subgroup operations instead of eight.
//
// The mean is summed as offsets from the row's first value. `sum(x) / d` may be a few units in the last place off
// even when every `x` is equal, and dividing that remainder by a deviation of zero would turn a constant row into
// anything up to 1 instead of 0. The offsets of a constant row are exactly 0.

fn norm_warp_fwd_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {
    let row = (wid.y * nwg.x + wid.x) * 2u + min(sgid, 1u);
    let rows = pu(0u); let units = pu(1u);
    let valid = row < rows; let base = row * units;
    let rc = norm_fwd_row(row);

    let u# = lane + 32u * #u; let on# = valid && u# < units; var v# = vec4<f32>(0.0);
    if (on#) { v# = norm_load_in(base + u#, u#, rc); }

    var mean = 0.0;
    if (!RMS) {
        let first = subgroupBroadcastFirst(v0.x);
        var s = 0.0;
        if (on#) { s += lane_sum(v# - vec4<f32>(first)); }
        mean = first + subgroupAdd(s) * rc.inv_m;
    }
    let mv = vec4<f32>(mean);
    var sq = 0.0;
    if (on#) { let d = v# - mv; sq += lane_sum(d * d); }
    let rstd = inverseSqrt(subgroupAdd(sq) * rc.inv_m + rc.eps);
    if (!valid) { return; }
    if (lane == 0u) { norm_write_stats(row, mean, rstd, 1.0, 0i, false); }
    if (on#) { Y[base + u#] = norm_apply_out((v# - mv) * rstd, u#, rc); }
}
