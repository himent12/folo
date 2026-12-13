// Detection loss final reduction (docs/MODEL.md §7.4), 1 WG; `kernels/detect.rs` appends WG reduction.
// STATS: 0 total, 1 box, 2 cls, 3 dfl, 4 positives, 5 Σt, 6 non-finite, 7 tss, 8..10 bwd scales, 11 B.
// Params: 0 = BCE partials, 1 = slots, 2 = B, 3 = box_gain, 4 = cls_gain, 5 = dfl_gain, 6 = ot_w, 7 = crps_w.
@group(0) @binding(1) var<storage, read> PART: array<f32>;
@group(0) @binding(2) var<storage, read> TERMS: array<f32>;
@group(0) @binding(3) var<storage, read> SLOT: array<u32>;
@group(0) @binding(4) var<storage, read> MISC: array<u32>;
@group(0) @binding(5) var<storage, read_write> STATS: array<f32>;
@group(0) @binding(6) var<storage, read_write> TOTAL: array<f32>;

struct CombineAcc { s: vec4<f32>, nf: f32, ot: vec2<f32>, crps: f32 }

fn det_combine_thread(lid: u32, dfl_ot_w: f32, dfl_crps_w: f32) -> CombineAcc {
    var acc = vec4<f32>(0.0);
    var nfg = 0.0;
    var ot_acc = vec2<f32>(0.0);
    var crps_acc = 0.0;
    for (var i = lid; i < pu(0u); i += 256u) { acc.x = acc.x + PART[i]; }
    for (var s = lid; s < pu(1u); s += 256u) {
        acc.y = acc.y + TERMS[5u * s];
        acc.z = acc.z + TERMS[5u * s + 1u];
        if (dfl_ot_w > 0.0) { ot_acc = add_split(ot_acc, vec2<f32>(TERMS[5u * s + 2u], TERMS[5u * s + 3u])); }
        if (dfl_crps_w > 0.0) { crps_acc = crps_acc + TERMS[5u * s + 4u]; }
        if (SLOT[2u * s + 1u] == 1u) { acc.w = acc.w + bitcast<f32>(SLOT[2u * s]); nfg = nfg + 1.0; }
    }
    return CombineAcc(acc, nfg, ot_acc, crps_acc);
}

fn scale_split_term(val: vec2<f32>, tss: f32, w: f32, g: f32) -> f32 {
    return split_to_f32(mul_split(mul_split(div_split(val, norm_f32(tss)), norm_f32(w)), norm_f32(g)));
}

fn det_combine_finish(r: vec4<f32>, nf_sum: f32, ot_sum: vec2<f32>, crps_sum: f32, dfl_ot_w: f32, dfl_crps_w: f32) {
    let tss = max(r.w, 1.0);
    let nb = pf(2u);
    let dfl_g = pf(5u);
    var wb = r.y / tss * pf(3u);
    var wc = r.x / tss * pf(4u);
    var wd = -r.z / tss * dfl_g;
    if (dfl_ot_w > 0.0 && dfl_g != 0.0 && ot_sum.x > 0.0) { wd = wd + scale_split_term(ot_sum, tss, dfl_ot_w, dfl_g); }
    if (dfl_crps_w > 0.0 && dfl_g != 0.0 && crps_sum > 0.0) { wd = wd + scale_split_term(norm_f32(crps_sum), tss, dfl_crps_w, dfl_g); }
    var total = (wb + wc + wd) * nb;
    let bad = MISC[0] != 0u;
    if (bad) { let nan = bitcast<f32>(0x7fc00000u); wb = nan; wc = nan; wd = nan; total = nan; }
    STATS[0] = total; STATS[1] = wb; STATS[2] = wc; STATS[3] = wd;
    STATS[4] = nf_sum; STATS[5] = r.w; STATS[6] = select(0.0, 1.0, bad); STATS[7] = tss;
    STATS[8] = (nb / tss) * pf(3u); STATS[9] = (nb / tss) * pf(4u); STATS[10] = (nb / tss) * dfl_g; STATS[11] = nb;
    TOTAL[0] = total;
}
