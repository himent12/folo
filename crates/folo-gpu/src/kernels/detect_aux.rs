//! Auxiliary detection loss kernels operating directly on a device [`crate::detect::Assignment`]:
//! - Fused localization-quality IoU head BCE loss (`det_iou_fwd`, `det_iou_bwd`)
//! - Fused GO-LSD self-distillation KL loss (`det_golsd_fwd`, `det_golsd_bwd`)
//! - Shared deterministic 1-workgroup slot reduction (`det_aux_reduce`, 32-wide subgroup + portable fallback)
//!
//! All arithmetic runs in `F32` registers directly on native `F32` or `F16` buffers (independently per
//! operand), with zero host readbacks, zero index-gather buffers, and zero float atomics.

use std::fmt::Write as _;

use super::detect::{DetectDesc, MAX_REG_MAX, MAX_TOPK, common_prelude};
use super::{
    check_buf, check_storage_slots, emit_binds, scalar_io, use_subgroups, wg256_entry, wg256_reduce_sums,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

use Access::{Read as R, ReadWrite as RW};

const SLOT_WG: u32 = 64;

const WGSL_MAIN_64: &str = "\
@compute @workgroup_size(64)\n\
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
        @builtin(local_invocation_index) lid: u32) {\n";

const DECODE_TARGET_IOU: &str = "\
fn decode_target_iou(b: u32, gi: u32, a: u32, na: u32, gt_off: u32) -> f32 {\n\
    let ax = bitcast<f32>(META[3u * a]);\n\
    let ay = bitcast<f32>(META[3u * a + 1u]);\n\
    let stride = bitcast<f32>(META[3u * a + 2u]);\n\
    if (!is_finite_f(stride) || !(stride > 0.0)) { return qnan_f(); }\n\
    let inv = 1.0 / stride;\n\
    let o = gt_off + 4u * gi;\n\
    let tb = vec4<f32>(\n\
        bitcast<f32>(META[o]), bitcast<f32>(META[o + 1u]),\n\
        bitcast<f32>(META[o + 2u]), bitcast<f32>(META[o + 3u]),\n\
    ) * inv;\n\
    let base = b * 4u * R * na + a;\n\
    var d: vec4<f32>;\n\
    var x_arr: array<f32, R>;\n\
    for (var side = 0u; side < 4u; side++) {\n\
        let sb = side * R;\n\
        var m = -3.40282347e38;\n\
        var live = false;\n\
        for (var r = 0u; r < R; r++) {\n\
            let x = BL(BOX[base + (sb + r) * na]);\n\
            x_arr[r] = x;\n\
            if (is_nan_f(x) || (!is_finite_f(x) && x > 0.0)) { return qnan_f(); }\n\
            if (is_finite_f(x)) {\n\
                if (!live || x > m) { m = x; }\n\
                live = true;\n\
            }\n\
        }\n\
        if (!live) { return qnan_f(); }\n\
        var zs = 0.0;\n\
        var dist_num = 0.0;\n\
        for (var r = 0u; r < R; r++) {\n\
            let x = x_arr[r];\n\
            let diff = x - m;\n\
            let e = select(0.0, fexp(diff), is_finite_f(x) && is_finite_f(diff) && diff > -104.0);\n\
            zs = zs + e;\n\
            dist_num = fma(e, f32(r), dist_num);\n\
        }\n\
        if (!is_finite_f(zs) || !(zs > 0.0)) { return qnan_f(); }\n\
        d[side] = dist_num / zs;\n\
    }\n\
    let pd = vec4<f32>(ax - d[0], ay - d[1], ax + d[2], ay + d[3]);\n\
    let iw = max(min(pd.z, tb.z) - max(pd.x, tb.x), 0.0);\n\
    let ih = max(min(pd.w, tb.w) - max(pd.y, tb.y), 0.0);\n\
    let inter = iw * ih;\n\
    let area_pd = max(pd.z - pd.x, 0.0) * max(pd.w - pd.y, 0.0);\n\
    let area_gt = max(tb.z - tb.x, 0.0) * max(tb.w - tb.y, 0.0);\n\
    let uni = max(area_pd + area_gt - inter, 0.0) + 1e-7;\n\
    return clamp(inter / uni, 0.0, 1.0);\n\
}\n";

fn gen_iou(spec: &Spec, backward: bool) -> String {
    let f16 = spec.is_f16();
    let iou_f16 = f16 && spec.get_bool("IOU_F16");
    let box_f16 = f16 && spec.get_bool("BOX_F16");
    let mut s = common_prelude("");
    s.push_str(&scalar_io("IE", "IL", backward.then_some("IOUT"), iou_f16));
    s.push_str(&scalar_io("BE", "BL", None, box_f16));
    if backward {
        s.push_str(&emit_binds(
            &[
                ("IOU", "IE"),
                ("BOX", "BE"),
                ("META", "u32"),
                ("PICK", "u32"),
                ("SLOT", "u32"),
                ("STATS", "f32"),
                ("GRAD", "f32"),
            ],
            &[("D_IOU", "IE")],
        ));
    } else {
        s.push_str(&emit_binds(
            &[("IOU", "IE"), ("BOX", "BE"), ("META", "u32"), ("PICK", "u32"), ("SLOT", "u32")],
            &[("TERMS", "f32")],
        ));
    }
    s.push_str(DECODE_TARGET_IOU);
    s.push_str(WGSL_MAIN_64);
    if backward {
        s.push_str(
            "    let s = linear_id(wid, nwg, lid, 64u);\n\
             \x20   if (s >= pu(0u)) { return; }\n\
             \x20   if (SLOT[2u * s + 1u] != 1u) { return; }\n\
             \x20   let na = pu(1u);\n\
             \x20   let gi = s / K;\n\
             \x20   let b = gi / pu(2u);\n\
             \x20   let a = PICK[3u * s];\n\
             \x20   if (a >= na) { return; }\n\
             \x20   let idx = b * na + a;\n\
             \x20   let w = bitcast<f32>(SLOT[2u * s]);\n\
             \x20   let z = IL(IOU[idx]);\n\
             \x20   let target_iou = decode_target_iou(b, gi, a, na, pu(3u));\n\
             \x20   let tss = STATS[7u];\n\
             \x20   let bad_stats = STATS[6u] != 0.0 || !is_finite_f(tss) || !(tss > 0.0);\n\
             \x20   if (bad_stats || is_nan_f(target_iou) || is_nan_f(z) || is_nan_f(w)) {\n\
             \x20       D_IOU[idx] = IOUT(qnan_f());\n\
             \x20       return;\n\
             \x20   }\n\
             \x20   let scale = GRAD[0u] * (pf(4u) / tss);\n\
             \x20   D_IOU[idx] = IOUT(scale * w * (sigmoid_f(z) - target_iou));\n\
             }\n",
        );
    } else {
        s.push_str(
            "    let s = linear_id(wid, nwg, lid, 64u);\n\
             \x20   if (s >= pu(0u)) { return; }\n\
             \x20   if (SLOT[2u * s + 1u] != 1u) { TERMS[s] = 0.0; return; }\n\
             \x20   let na = pu(1u);\n\
             \x20   let gi = s / K;\n\
             \x20   let b = gi / pu(2u);\n\
             \x20   let a = PICK[3u * s];\n\
             \x20   if (a >= na) { TERMS[s] = qnan_f(); return; }\n\
             \x20   let w = bitcast<f32>(SLOT[2u * s]);\n\
             \x20   let z = IL(IOU[b * na + a]);\n\
             \x20   let target_iou = decode_target_iou(b, gi, a, na, pu(3u));\n\
             \x20   if (is_nan_f(target_iou) || is_nan_f(z) || is_nan_f(w)) {\n\
             \x20       TERMS[s] = qnan_f();\n\
             \x20       return;\n\
             \x20   }\n\
             \x20   if (!is_finite_f(z)) {\n\
             \x20       if (z > 0.0) { TERMS[s] = qnan_f(); }\n\
             \x20       else { TERMS[s] = select(qnan_f(), w * bitcast<f32>(0x7f800000u), target_iou > 0.0); }\n\
             \x20       return;\n\
             \x20   }\n\
             \x20   TERMS[s] = w * (softplus_f(z) - z * target_iou);\n\
             }\n",
        );
    }
    s
}

fn gen_golsd(spec: &Spec, backward: bool) -> String {
    let f16 = spec.is_f16();
    let early_f16 = f16 && spec.get_bool("EARLY_F16");
    let final_f16 = f16 && spec.get_bool("FINAL_F16");
    let mut s = common_prelude("");
    s.push_str(&scalar_io("EE", "EL", backward.then_some("EOUT"), early_f16));
    s.push_str(&scalar_io("FE", "FL", None, final_f16));
    if backward {
        s.push_str(&emit_binds(
            &[
                ("EARLY", "EE"),
                ("FINAL", "FE"),
                ("PICK", "u32"),
                ("SLOT", "u32"),
                ("STATS", "f32"),
                ("GRAD", "f32"),
            ],
            &[("D_EARLY", "EE")],
        ));
    } else {
        s.push_str(&emit_binds(
            &[("EARLY", "EE"), ("FINAL", "FE"), ("PICK", "u32"), ("SLOT", "u32")],
            &[("TERMS", "f32")],
        ));
    }
    s.push_str(WGSL_MAIN_64);
    if backward {
        s.push_str(
            "    let tid = linear_id(wid, nwg, lid, 64u);\n\
             \x20   if (tid >= pu(0u)) { return; }\n\
             \x20   let s = tid >> 2u;\n\
             \x20   let side = tid & 3u;\n\
             \x20   if (SLOT[2u * s + 1u] != 1u) { return; }\n\
             \x20   let na = pu(1u);\n\
             \x20   let gi = s / K;\n\
             \x20   let b = gi / pu(2u);\n\
             \x20   let a = PICK[3u * s];\n\
             \x20   if (a >= na) { return; }\n\
             \x20   let w = bitcast<f32>(SLOT[2u * s]);\n\
             \x20   let base = (b * 4u + side) * R * na + a;\n\
             \x20   let tss = STATS[7u];\n\
             \x20   let bad_stats = STATS[6u] != 0.0 || !is_finite_f(tss) || !(tss > 0.0) || is_nan_f(w);\n\
             \x20   if (bad_stats) {\n\
             \x20       let qn = EOUT(qnan_f());\n\
             \x20       for (var r = 0u; r < R; r++) { D_EARLY[base + r * na] = qn; }\n\
             \x20       return;\n\
             \x20   }\n\
             \x20   let inv_t = pf(3u);\n\
             \x20   var vt: array<f32, R>;\n\
             \x20   var vs: array<f32, R>;\n\
             \x20   var mt = -3.40282347e38;\n\
             \x20   var ms = -3.40282347e38;\n\
             \x20   var live_t = false;\n\
             \x20   var live_s = false;\n\
             \x20   var bad = false;\n\
             \x20   for (var r = 0u; r < R; r++) {\n\
             \x20       let idx = base + r * na;\n\
             \x20       let zt = FL(FINAL[idx]);\n\
             \x20       let zs = EL(EARLY[idx]);\n\
             \x20       let qt = zt * inv_t;\n\
             \x20       let qs = zs * inv_t;\n\
             \x20       vt[r] = qt;\n\
             \x20       vs[r] = qs;\n\
             \x20       if (is_nan_f(zt) || is_nan_f(qt) || (!is_finite_f(qt) && qt > 0.0)) { bad = true; }\n\
             \x20       if (is_nan_f(zs) || is_nan_f(qs) || (!is_finite_f(qs) && qs > 0.0)) { bad = true; }\n\
             \x20       if (is_finite_f(qt)) {\n\
             \x20           if (!live_t || qt > mt) { mt = qt; }\n\
             \x20           live_t = true;\n\
             \x20       }\n\
             \x20       if (is_finite_f(qs)) {\n\
             \x20           if (!live_s || qs > ms) { ms = qs; }\n\
             \x20           live_s = true;\n\
             \x20       }\n\
             \x20   }\n\
             \x20   if (!live_t || !live_s || bad) {\n\
             \x20       let qn = EOUT(qnan_f());\n\
             \x20       for (var r = 0u; r < R; r++) { D_EARLY[base + r * na] = qn; }\n\
             \x20       return;\n\
             \x20   }\n\
             \x20   var et: array<f32, R>;\n\
             \x20   var es: array<f32, R>;\n\
             \x20   var st = 0.0;\n\
             \x20   var ss = 0.0;\n\
             \x20   for (var r = 0u; r < R; r++) {\n\
             \x20       let dt = vt[r] - mt;\n\
             \x20       let ds = vs[r] - ms;\n\
             \x20       let e_t = select(0.0, fexp(dt), is_finite_f(vt[r]) && is_finite_f(dt) && dt > -104.0);\n\
             \x20       let e_s = select(0.0, fexp(ds), is_finite_f(vs[r]) && is_finite_f(ds) && ds > -104.0);\n\
             \x20       et[r] = e_t;\n\
             \x20       es[r] = e_s;\n\
             \x20       st = st + e_t;\n\
             \x20       ss = ss + e_s;\n\
             \x20   }\n\
             \x20   if (!is_finite_f(st) || !(st > 0.0) || !is_finite_f(ss) || !(ss > 0.0)) {\n\
             \x20       let qn = EOUT(qnan_f());\n\
             \x20       for (var r = 0u; r < R; r++) { D_EARLY[base + r * na] = qn; }\n\
             \x20       return;\n\
             \x20   }\n\
             \x20   let inv_st = 1.0 / st;\n\
             \x20   let inv_ss = 1.0 / ss;\n\
             \x20   let scale = GRAD[0u] * (pf(4u) / tss) * w;\n\
             \x20   for (var r = 0u; r < R; r++) {\n\
             \x20       D_EARLY[base + r * na] = EOUT(scale * (es[r] * inv_ss - et[r] * inv_st));\n\
             \x20   }\n\
             }\n",
        );
    } else {
        s.push_str(
            "    let s = linear_id(wid, nwg, lid, 64u);\n\
             \x20   if (s >= pu(0u)) { return; }\n\
             \x20   if (SLOT[2u * s + 1u] != 1u) { TERMS[s] = 0.0; return; }\n\
             \x20   let na = pu(1u);\n\
             \x20   let gi = s / K;\n\
             \x20   let b = gi / pu(2u);\n\
             \x20   let a = PICK[3u * s];\n\
             \x20   if (a >= na) { TERMS[s] = qnan_f(); return; }\n\
             \x20   let w = bitcast<f32>(SLOT[2u * s]);\n\
             \x20   if (is_nan_f(w)) { TERMS[s] = qnan_f(); return; }\n\
             \x20   let inv_t = pf(3u);\n\
             \x20   let base = b * 4u * R * na + a;\n\
             \x20   var kl = 0.0;\n\
             \x20   var bad = false;\n\
             \x20   var vt: array<f32, R>;\n\
             \x20   var vs: array<f32, R>;\n\
             \x20   var et: array<f32, R>;\n\
             \x20   for (var side = 0u; side < 4u; side++) {\n\
             \x20       let sb = side * R;\n\
             \x20       var mt = -3.40282347e38;\n\
             \x20       var ms = -3.40282347e38;\n\
             \x20       var live_t = false;\n\
             \x20       var live_s = false;\n\
             \x20       for (var r = 0u; r < R; r++) {\n\
             \x20           let idx = base + (sb + r) * na;\n\
             \x20           let zt = FL(FINAL[idx]);\n\
             \x20           let zs = EL(EARLY[idx]);\n\
             \x20           let qt = zt * inv_t;\n\
             \x20           let qs = zs * inv_t;\n\
             \x20           vt[r] = qt;\n\
             \x20           vs[r] = qs;\n\
             \x20           if (is_nan_f(zt) || is_nan_f(qt) || (!is_finite_f(qt) && qt > 0.0)) { bad = true; }\n\
             \x20           if (is_nan_f(zs) || is_nan_f(qs) || (!is_finite_f(qs) && qs > 0.0)) { bad = true; }\n\
             \x20           if (is_finite_f(qt)) {\n\
             \x20               if (!live_t || qt > mt) { mt = qt; }\n\
             \x20               live_t = true;\n\
             \x20           }\n\
             \x20           if (is_finite_f(qs)) {\n\
             \x20               if (!live_s || qs > ms) { ms = qs; }\n\
             \x20               live_s = true;\n\
             \x20           }\n\
             \x20       }\n\
             \x20       if (!live_t || !live_s) { bad = true; continue; }\n\
             \x20       var st = 0.0;\n\
             \x20       var ss = 0.0;\n\
             \x20       for (var r = 0u; r < R; r++) {\n\
             \x20           let dt = vt[r] - mt;\n\
             \x20           let ds = vs[r] - ms;\n\
             \x20           let e_t = select(0.0, fexp(dt), is_finite_f(vt[r]) && is_finite_f(dt) && dt > -104.0);\n\
             \x20           let e_s = select(0.0, fexp(ds), is_finite_f(vs[r]) && is_finite_f(ds) && ds > -104.0);\n\
             \x20           et[r] = e_t;\n\
             \x20           st = st + e_t;\n\
             \x20           ss = ss + e_s;\n\
             \x20       }\n\
             \x20       if (!is_finite_f(st) || !(st > 0.0) || !is_finite_f(ss) || !(ss > 0.0)) { bad = true; continue; }\n\
             \x20       let lt = log_ge1(st);\n\
             \x20       let ls = log_ge1(ss);\n\
             \x20       let inv_st = 1.0 / st;\n\
             \x20       for (var r = 0u; r < R; r++) {\n\
             \x20           let pt = et[r] * inv_st;\n\
             \x20           if (pt > 0.0) {\n\
             \x20               if (!is_finite_f(vs[r])) {\n\
             \x20                   kl = kl + bitcast<f32>(0x7f800000u);\n\
             \x20               } else {\n\
             \x20                   let log_pt = (vt[r] - mt) - lt;\n\
             \x20                   let log_ps = (vs[r] - ms) - ls;\n\
             \x20                   kl = kl + pt * (log_pt - log_ps);\n\
             \x20               }\n\
             \x20           }\n\
             \x20       }\n\
             \x20   }\n\
             \x20   TERMS[s] = select(w * kl, qnan_f(), bad);\n\
             }\n",
        );
    }
    s
}

fn gen_aux_reduce(spec: &Spec) -> String {
    let sg = spec.is_subgroups();
    let sh_n = if sg { 8 } else { 256 };
    let mut s = common_prelude("");
    s.push_str(&emit_binds(&[("TERMS", "f32"), ("STATS", "f32")], &[("TOTAL", "f32")]));
    let _ = writeln!(s, "var<workgroup> SH: array<f32, {sh_n}>;");
    s.push_str(
        "fn aux_reduce(_wid: vec3<u32>, _nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {\n\
         \x20   var acc = 0.0;\n\
         \x20   for (var i = lid; i < pu(0u); i += 256u) { acc = acc + TERMS[i]; }\n",
    );
    s.push_str(&wg256_reduce_sums(sg, &[("acc", "SH")], None, |vals| {
        format!(
            "        let sum = {};\n\
             \x20       let tss = STATS[7u];\n\
             \x20       let bad = STATS[6u] != 0.0 || !is_finite_f(tss) || !(tss > 0.0);\n\
             \x20       TOTAL[0u] = select(sum * (pf(1u) / tss), qnan_f(), bad);\n",
            vals[0]
        )
    }));
    s.push_str("}\n");
    s.push_str(&wg256_entry("aux_reduce", sg));
    s
}

static IOU_FWD: KernelDef = KernelDef {
    name: "det_iou_fwd",
    storage: &[R, R, R, R, R, RW],
    source: Source::Generated(|spec| gen_iou(spec, false)),
};
static IOU_BWD: KernelDef = KernelDef {
    name: "det_iou_bwd",
    storage: &[R, R, R, R, R, R, R, RW],
    source: Source::Generated(|spec| gen_iou(spec, true)),
};
static GOLSD_FWD: KernelDef = KernelDef {
    name: "det_golsd_fwd",
    storage: &[R, R, R, R, RW],
    source: Source::Generated(|spec| gen_golsd(spec, false)),
};
static GOLSD_BWD: KernelDef = KernelDef {
    name: "det_golsd_bwd",
    storage: &[R, R, R, R, R, R, RW],
    source: Source::Generated(|spec| gen_golsd(spec, true)),
};
static AUX_REDUCE: KernelDef =
    KernelDef { name: "det_aux_reduce", storage: &[R, R, RW], source: Source::Generated(gen_aux_reduce) };

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[&IOU_FWD, &IOU_BWD, &GOLSD_FWD, &GOLSD_BWD, &AUX_REDUCE];

fn check_aux_dtype(ctx: &GpuContext, dtype: DType, op: &'static str) -> Result<()> {
    if !matches!(dtype, DType::F32 | DType::F16) {
        return Err(GpuError::DType { op, dtype });
    }
    check_dtype(ctx, dtype, op)
}

fn check_desc(d: &DetectDesc) -> Result<()> {
    d.validate()?;
    if !(2..=MAX_REG_MAX).contains(&d.reg_max) || !(1..=MAX_TOPK).contains(&d.k) {
        return Err(shape_err("detect_aux: invalid reg_max or topk"));
    }
    Ok(())
}

/// Forward per-slot localization-quality IoU BCE terms into `terms [slots]`.
#[allow(clippy::too_many_arguments)]
pub fn iou_forward(
    ctx: &GpuContext,
    d: &DetectDesc,
    iou_raw: &wgpu::Buffer,
    box_raw: &wgpu::Buffer,
    meta: &wgpu::Buffer,
    pick: &wgpu::Buffer,
    slot: &wgpu::Buffer,
    terms: &wgpu::Buffer,
    iou_dtype: DType,
    box_dtype: DType,
) -> Result<()> {
    const OP: &str = "det_iou_fwd";
    check_storage_slots(ctx, 6, OP)?;
    check_desc(d)?;
    check_aux_dtype(ctx, iou_dtype, OP)?;
    check_aux_dtype(ctx, box_dtype, OP)?;
    let slots = d.slots();
    if slots == 0 {
        return Ok(());
    }
    check_buf(iou_raw, d.b * d.a, iou_dtype, "det_iou_fwd iou_raw")?;
    check_buf(box_raw, d.b * 4 * d.reg_max * d.a, box_dtype, "det_iou_fwd box_raw")?;
    check_buf(meta, d.meta_words(), DType::F32, "det_iou_fwd meta")?;
    check_buf(pick, slots * 3, DType::F32, "det_iou_fwd pick")?;
    check_buf(slot, slots * 2, DType::F32, "det_iou_fwd slot")?;
    check_buf(terms, slots, DType::F32, "det_iou_fwd terms")?;
    let (iou_f16, box_f16) = (iou_dtype == DType::F16, box_dtype == DType::F16);
    let spec = Spec::new()
        .f16(iou_f16 || box_f16)
        .u32("R", d.reg_max as u32)
        .u32("K", d.k as u32)
        .bool("IOU_F16", iou_f16)
        .bool("BOX_F16", box_f16);
    let k = ctx.kernel(&IOU_FWD, spec)?;
    let p = Params::new().uz(slots)?.uz(d.a)?.uz(d.g)?.uz(d.gt_box_offset())?;
    ctx.dispatch(&k, &[iou_raw, box_raw, meta, pick, slot, terms], &p, ctx.grid_1d(slots as u64, SLOT_WG)?)
}

/// Backward localization-quality IoU BCE gradient into zero-cleared `d_iou [B, 1, A]`.
#[allow(clippy::too_many_arguments)]
pub fn iou_backward(
    ctx: &GpuContext,
    d: &DetectDesc,
    iou_raw: &wgpu::Buffer,
    box_raw: &wgpu::Buffer,
    meta: &wgpu::Buffer,
    pick: &wgpu::Buffer,
    slot: &wgpu::Buffer,
    stats: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    d_iou: &wgpu::Buffer,
    iou_dtype: DType,
    box_dtype: DType,
    scale_num: f32,
) -> Result<()> {
    const OP: &str = "det_iou_bwd";
    check_storage_slots(ctx, 8, OP)?;
    check_desc(d)?;
    check_aux_dtype(ctx, iou_dtype, OP)?;
    check_aux_dtype(ctx, box_dtype, OP)?;
    let slots = d.slots();
    if slots == 0 {
        return Ok(());
    }
    check_buf(iou_raw, d.b * d.a, iou_dtype, "det_iou_bwd iou_raw")?;
    check_buf(box_raw, d.b * 4 * d.reg_max * d.a, box_dtype, "det_iou_bwd box_raw")?;
    check_buf(meta, d.meta_words(), DType::F32, "det_iou_bwd meta")?;
    check_buf(pick, slots * 3, DType::F32, "det_iou_bwd pick")?;
    check_buf(slot, slots * 2, DType::F32, "det_iou_bwd slot")?;
    check_buf(stats, 12, DType::F32, "det_iou_bwd stats")?;
    check_buf(grad, 1, DType::F32, "det_iou_bwd grad")?;
    check_buf(d_iou, d.b * d.a, iou_dtype, "det_iou_bwd d_iou")?;
    let (iou_f16, box_f16) = (iou_dtype == DType::F16, box_dtype == DType::F16);
    let spec = Spec::new()
        .f16(iou_f16 || box_f16)
        .u32("R", d.reg_max as u32)
        .u32("K", d.k as u32)
        .bool("IOU_F16", iou_f16)
        .bool("BOX_F16", box_f16);
    let k = ctx.kernel(&IOU_BWD, spec)?;
    let p = Params::new().uz(slots)?.uz(d.a)?.uz(d.g)?.uz(d.gt_box_offset())?.f(scale_num);
    ctx.dispatch(
        &k,
        &[iou_raw, box_raw, meta, pick, slot, stats, grad, d_iou],
        &p,
        ctx.grid_1d(slots as u64, SLOT_WG)?,
    )
}

/// Forward per-slot GO-LSD KL terms into `terms [slots]`.
#[allow(clippy::too_many_arguments)]
pub fn golsd_forward(
    ctx: &GpuContext,
    d: &DetectDesc,
    early_box: &wgpu::Buffer,
    final_box: &wgpu::Buffer,
    pick: &wgpu::Buffer,
    slot: &wgpu::Buffer,
    terms: &wgpu::Buffer,
    early_dtype: DType,
    final_dtype: DType,
    inv_temp: f32,
) -> Result<()> {
    const OP: &str = "det_golsd_fwd";
    check_storage_slots(ctx, 5, OP)?;
    check_desc(d)?;
    check_aux_dtype(ctx, early_dtype, OP)?;
    check_aux_dtype(ctx, final_dtype, OP)?;
    let slots = d.slots();
    if slots == 0 {
        return Ok(());
    }
    let box_elems = d.b * 4 * d.reg_max * d.a;
    check_buf(early_box, box_elems, early_dtype, "det_golsd_fwd early_box")?;
    check_buf(final_box, box_elems, final_dtype, "det_golsd_fwd final_box")?;
    check_buf(pick, slots * 3, DType::F32, "det_golsd_fwd pick")?;
    check_buf(slot, slots * 2, DType::F32, "det_golsd_fwd slot")?;
    check_buf(terms, slots, DType::F32, "det_golsd_fwd terms")?;
    let (e_f16, f_f16) = (early_dtype == DType::F16, final_dtype == DType::F16);
    let spec = Spec::new()
        .f16(e_f16 || f_f16)
        .u32("R", d.reg_max as u32)
        .u32("K", d.k as u32)
        .bool("EARLY_F16", e_f16)
        .bool("FINAL_F16", f_f16);
    let k = ctx.kernel(&GOLSD_FWD, spec)?;
    let p = Params::new().uz(slots)?.uz(d.a)?.uz(d.g)?.f(inv_temp);
    ctx.dispatch(&k, &[early_box, final_box, pick, slot, terms], &p, ctx.grid_1d(slots as u64, SLOT_WG)?)
}

/// Backward GO-LSD KL gradient into zero-cleared `d_early [B, 4·reg_max, A]`.
#[allow(clippy::too_many_arguments)]
pub fn golsd_backward(
    ctx: &GpuContext,
    d: &DetectDesc,
    early_box: &wgpu::Buffer,
    final_box: &wgpu::Buffer,
    pick: &wgpu::Buffer,
    slot: &wgpu::Buffer,
    stats: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    d_early: &wgpu::Buffer,
    early_dtype: DType,
    final_dtype: DType,
    inv_temp: f32,
    scale_num: f32,
) -> Result<()> {
    const OP: &str = "det_golsd_bwd";
    check_storage_slots(ctx, 7, OP)?;
    check_desc(d)?;
    check_aux_dtype(ctx, early_dtype, OP)?;
    check_aux_dtype(ctx, final_dtype, OP)?;
    let slots = d.slots();
    if slots == 0 {
        return Ok(());
    }
    let box_elems = d.b * 4 * d.reg_max * d.a;
    check_buf(early_box, box_elems, early_dtype, "det_golsd_bwd early_box")?;
    check_buf(final_box, box_elems, final_dtype, "det_golsd_bwd final_box")?;
    check_buf(pick, slots * 3, DType::F32, "det_golsd_bwd pick")?;
    check_buf(slot, slots * 2, DType::F32, "det_golsd_bwd slot")?;
    check_buf(stats, 12, DType::F32, "det_golsd_bwd stats")?;
    check_buf(grad, 1, DType::F32, "det_golsd_bwd grad")?;
    check_buf(d_early, box_elems, early_dtype, "det_golsd_bwd d_early")?;
    let (e_f16, f_f16) = (early_dtype == DType::F16, final_dtype == DType::F16);
    let spec = Spec::new()
        .f16(e_f16 || f_f16)
        .u32("R", d.reg_max as u32)
        .u32("K", d.k as u32)
        .bool("EARLY_F16", e_f16)
        .bool("FINAL_F16", f_f16);
    let k = ctx.kernel(&GOLSD_BWD, spec)?;
    let tasks = slots * 4;
    let p = Params::new().uz(tasks)?.uz(d.a)?.uz(d.g)?.f(inv_temp).f(scale_num);
    ctx.dispatch(
        &k,
        &[early_box, final_box, pick, slot, stats, grad, d_early],
        &p,
        ctx.grid_1d(tasks as u64, SLOT_WG)?,
    )
}

/// Deterministic 1-workgroup slot reduction: sums `terms[0..slots]`, divides by `stats[7]` (propagating
/// `NaN` when `stats[6] != 0.0` or `!is_finite(stats[7])`), multiplies by `scale_num`, writes `total[0]`.
pub fn aux_reduce(
    ctx: &GpuContext,
    slots: usize,
    scale_num: f32,
    terms: &wgpu::Buffer,
    stats: &wgpu::Buffer,
    total: &wgpu::Buffer,
) -> Result<()> {
    const OP: &str = "det_aux_reduce";
    check_storage_slots(ctx, 3, OP)?;
    check_buf(terms, slots.max(1), DType::F32, "det_aux_reduce terms")?;
    check_buf(stats, 12, DType::F32, "det_aux_reduce stats")?;
    check_buf(total, 1, DType::F32, "det_aux_reduce total")?;
    let k = ctx.kernel(&AUX_REDUCE, Spec::new().subgroups(use_subgroups(ctx)))?;
    let p = Params::new().uz(slots)?.f(scale_num);
    ctx.dispatch(&k, &[terms, stats, total], &p, [1, 1, 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgsl_generators_cover_f32_f16_and_subgroup_variants() {
        for (iou_f16, box_f16) in [(false, false), (true, false), (false, true), (true, true)] {
            let sp = Spec::new()
                .f16(iou_f16 || box_f16)
                .u32("R", 16)
                .u32("K", 10)
                .bool("IOU_F16", iou_f16)
                .bool("BOX_F16", box_f16);
            let fwd = gen_iou(&sp, false);
            let bwd = gen_iou(&sp, true);
            assert!(fwd.contains("decode_target_iou") && fwd.contains("TERMS[s]"));
            assert!(bwd.contains("decode_target_iou") && bwd.contains("D_IOU[idx]"));
            assert_eq!(fwd.contains("alias IE = f16;"), iou_f16);
            assert_eq!(fwd.contains("alias BE = f16;"), box_f16);
        }
        for (e_f16, f_f16) in [(false, false), (true, false), (false, true), (true, true)] {
            let sp = Spec::new()
                .f16(e_f16 || f_f16)
                .u32("R", 16)
                .u32("K", 10)
                .bool("EARLY_F16", e_f16)
                .bool("FINAL_F16", f_f16);
            let fwd = gen_golsd(&sp, false);
            let bwd = gen_golsd(&sp, true);
            assert!(fwd.contains("TERMS[s]") && bwd.contains("D_EARLY[base + r * na]"));
            assert_eq!(fwd.contains("alias EE = f16;"), e_f16);
            assert_eq!(fwd.contains("alias FE = f16;"), f_f16);
        }
        let sg = gen_aux_reduce(&Spec::new().subgroups(true));
        let port = gen_aux_reduce(&Spec::new().subgroups(false));
        assert!(sg.contains("subgroupAdd") && sg.contains("array<f32, 8>"));
        assert!(!port.contains("subgroup") && port.contains("array<f32, 256>"));
    }
}
