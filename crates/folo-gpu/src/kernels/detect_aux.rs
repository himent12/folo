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
    WGSL_MAIN_64, check_buf, check_storage_slots, emit_binds, push_uz, scalar_io, spec_f16_flags,
    use_subgroups, wg256_entry, wg256_reduce_sums,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

const SLOT_WG: u32 = 64;
const BAD_STATS_EXPR: &str = "STATS[6u] != 0.0 || !is_finite_f(tss) || !(tss > 0.0)";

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

fn slot_decode_head(id_line: &str, on_inactive: &str, on_oob_a: &str) -> String {
    format!(
        "{id_line}\
         \x20   if (SLOT[2u * s + 1u] != 1u) {{ {on_inactive}return; }}\n\
         \x20   let na = pu(1u); let gi = s / K; let b = gi / pu(2u); let a = PICK[3u * s];\n\
         \x20   if (a >= na) {{ {on_oob_a}return; }}\n\
         \x20   let w = bitcast<f32>(SLOT[2u * s]);\n"
    )
}

fn aux_hdr(
    spec: &Spec,
    backward: bool,
    (t1, l1, o1, f1): (&str, &str, &str, &str),
    (t2, l2, f2): (&str, &str, &str),
    mut reads: Vec<(&str, &str)>,
    out_bwd: (&str, &str),
) -> String {
    let f16 = spec.is_f16();
    if backward {
        reads.extend_from_slice(&[("STATS", "f32"), ("GRAD", "f32")]);
    }
    let out_bind = [if backward { out_bwd } else { ("TERMS", "f32") }];
    format!(
        "{}{}{}{}",
        common_prelude(""),
        scalar_io(t1, l1, backward.then_some(o1), f16 && spec.get_bool(f1)),
        scalar_io(t2, l2, None, f16 && spec.get_bool(f2)),
        emit_binds(&reads, &out_bind),
    )
}

fn gen_iou(spec: &Spec, backward: bool) -> String {
    let mut s = aux_hdr(
        spec,
        backward,
        ("IE", "IL", "IOUT", "IOU_F16"),
        ("BE", "BL", "BOX_F16"),
        vec![("IOU", "IE"), ("BOX", "BE"), ("META", "u32"), ("PICK", "u32"), ("SLOT", "u32")],
        ("D_IOU", "IE"),
    );
    s.push_str(DECODE_TARGET_IOU);
    s.push_str(WGSL_MAIN_64);
    let (inact, oob) = if backward { ("", "") } else { ("TERMS[s] = 0.0; ", "TERMS[s] = qnan_f(); ") };
    s.push_str(&slot_decode_head(
        "    let s = linear_id(wid, nwg, lid, 64u); if (s >= pu(0u)) { return; }\n",
        inact,
        oob,
    ));
    s.push_str(
        "    let idx = b * na + a; let z = IL(IOU[idx]);\n\
         \x20   let target_iou = decode_target_iou(b, gi, a, na, pu(3u));\n",
    );
    if backward {
        let _ = write!(
            s,
            "    let tss = STATS[7u];\n\
             \x20   if ({BAD_STATS_EXPR} || is_nan_f(target_iou) || is_nan_f(z) || is_nan_f(w)) {{ D_IOU[idx] = IOUT(qnan_f()); return; }}\n\
             \x20   D_IOU[idx] = IOUT(GRAD[0u] * (pf(4u) / tss) * w * (sigmoid_f(z) - target_iou));\n}}\n",
        );
    } else {
        s.push_str(
            "    if (is_nan_f(target_iou) || is_nan_f(z) || is_nan_f(w)) { TERMS[s] = qnan_f(); return; }\n\
             \x20   if (!is_finite_f(z)) {\n\
             \x20       if (z > 0.0) { TERMS[s] = qnan_f(); }\n\
             \x20       else { TERMS[s] = select(qnan_f(), w * bitcast<f32>(0x7f800000u), target_iou > 0.0); }\n\
             \x20       return;\n    }\n\
             \x20   TERMS[s] = w * (softplus_f(z) - z * target_iou);\n}\n",
        );
    }
    s
}

fn golsd_side_softmax(ind: &str, idx_expr: &str, track_es: bool, on_bad_1: &str, on_bad_2: &str) -> String {
    let store_es = if track_es { " es[r] = e_s;" } else { "" };
    format!(
        "{ind}var mt = -3.40282347e38; var ms = -3.40282347e38;\n\
         {ind}var live_t = false; var live_s = false;\n\
         {ind}for (var r = 0u; r < R; r++) {{\n\
         {ind}    let idx = {idx_expr};\n\
         {ind}    let zt = FL(FINAL[idx]); let zs = EL(EARLY[idx]);\n\
         {ind}    let qt = zt * inv_t; let qs = zs * inv_t;\n\
         {ind}    vt[r] = qt; vs[r] = qs;\n\
         {ind}    if (is_nan_f(zt) || is_nan_f(qt) || (!is_finite_f(qt) && qt > 0.0)) {{ bad = true; }}\n\
         {ind}    if (is_nan_f(zs) || is_nan_f(qs) || (!is_finite_f(qs) && qs > 0.0)) {{ bad = true; }}\n\
         {ind}    if (is_finite_f(qt)) {{ if (!live_t || qt > mt) {{ mt = qt; }} live_t = true; }}\n\
         {ind}    if (is_finite_f(qs)) {{ if (!live_s || qs > ms) {{ ms = qs; }} live_s = true; }}\n\
         {ind}}}\n\
         {ind}{on_bad_1}\n\
         {ind}var st = 0.0; var ss = 0.0;\n\
         {ind}for (var r = 0u; r < R; r++) {{\n\
         {ind}    let dt = vt[r] - mt; let ds = vs[r] - ms;\n\
         {ind}    let e_t = select(0.0, fexp(dt), is_finite_f(vt[r]) && is_finite_f(dt) && dt > -104.0);\n\
         {ind}    let e_s = select(0.0, fexp(ds), is_finite_f(vs[r]) && is_finite_f(ds) && ds > -104.0);\n\
         {ind}    et[r] = e_t;{store_es} st = st + e_t; ss = ss + e_s;\n\
         {ind}}}\n\
         {ind}{on_bad_2}\n"
    )
}

fn gen_golsd(spec: &Spec, backward: bool) -> String {
    let mut s = aux_hdr(
        spec,
        backward,
        ("EE", "EL", "EOUT", "EARLY_F16"),
        ("FE", "FL", "FINAL_F16"),
        vec![("EARLY", "EE"), ("FINAL", "FE"), ("PICK", "u32"), ("SLOT", "u32")],
        ("D_EARLY", "EE"),
    );
    s.push_str(WGSL_MAIN_64);
    if backward {
        s.push_str(&slot_decode_head(
            "    let tid = linear_id(wid, nwg, lid, 64u); if (tid >= pu(0u)) { return; }\n    let s = tid >> 2u; let side = tid & 3u;\n",
            "",
            "",
        ));
        let write_nan =
            "let qn = EOUT(qnan_f()); for (var r = 0u; r < R; r++) { D_EARLY[base + r * na] = qn; } return;";
        let _ = write!(
            s,
            "    let base = (b * 4u + side) * R * na + a;\n\
             \x20   let tss = STATS[7u];\n\
             \x20   if ({BAD_STATS_EXPR} || is_nan_f(w)) {{ {write_nan} }}\n\
             \x20   let inv_t = pf(3u); var bad = false;\n\
             \x20   var vt: array<f32, R>; var vs: array<f32, R>; var et: array<f32, R>; var es: array<f32, R>;\n\
             {}\
             \x20   let inv_st = 1.0 / st; let inv_ss = 1.0 / ss; let scale = GRAD[0u] * (pf(4u) / tss) * w;\n\
             \x20   for (var r = 0u; r < R; r++) {{ D_EARLY[base + r * na] = EOUT(scale * (es[r] * inv_ss - et[r] * inv_st)); }}\n}}\n",
            golsd_side_softmax(
                "    ",
                "base + r * na",
                true,
                &format!("if (!live_t || !live_s || bad) {{ {write_nan} }}"),
                &format!(
                    "if (!is_finite_f(st) || !(st > 0.0) || !is_finite_f(ss) || !(ss > 0.0)) {{ {write_nan} }}"
                ),
            ),
        );
    } else {
        s.push_str(&slot_decode_head(
            "    let s = linear_id(wid, nwg, lid, 64u); if (s >= pu(0u)) { return; }\n",
            "TERMS[s] = 0.0; ",
            "TERMS[s] = qnan_f(); ",
        ));
        let _ = write!(
            s,
            "    if (is_nan_f(w)) {{ TERMS[s] = qnan_f(); return; }}\n\
             \x20   let inv_t = pf(3u); let base = b * 4u * R * na + a;\n\
             \x20   var kl = 0.0; var bad = false;\n\
             \x20   var vt: array<f32, R>; var vs: array<f32, R>; var et: array<f32, R>;\n\
             \x20   for (var side = 0u; side < 4u; side++) {{\n\
             \x20       let sb = side * R;\n\
             {}\
             \x20       let lt = log_ge1(st); let ls = log_ge1(ss); let inv_st = 1.0 / st;\n\
             \x20       for (var r = 0u; r < R; r++) {{\n\
             \x20           let pt = et[r] * inv_st;\n\
             \x20           if (pt > 0.0) {{\n\
             \x20               if (!is_finite_f(vs[r])) {{ kl = kl + bitcast<f32>(0x7f800000u); }}\n\
             \x20               else {{ kl = kl + pt * (((vt[r] - mt) - lt) - ((vs[r] - ms) - ls)); }}\n\
             \x20           }}\n        }}\n    }}\n\
             \x20   TERMS[s] = select(w * kl, qnan_f(), bad);\n}}\n",
            golsd_side_softmax(
                "        ",
                "base + (sb + r) * na",
                false,
                "if (!live_t || !live_s) { bad = true; continue; }",
                "if (!is_finite_f(st) || !(st > 0.0) || !is_finite_f(ss) || !(ss > 0.0)) { bad = true; continue; }",
            ),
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
            "        let sum = {}; let tss = STATS[7u];\n\
             \x20       TOTAL[0u] = select(sum * (pf(1u) / tss), qnan_f(), {BAD_STATS_EXPR});\n",
            vals[0]
        )
    }));
    s.push_str("}\n");
    s.push_str(&wg256_entry("aux_reduce", sg));
    s
}

static IOU_FWD: KernelDef =
    KernelDef::generated("det_iou_fwd", &[R, R, R, R, R, RW], |spec| gen_iou(spec, false));
static IOU_BWD: KernelDef =
    KernelDef::generated("det_iou_bwd", &[R, R, R, R, R, R, R, RW], |spec| gen_iou(spec, true));
static GOLSD_FWD: KernelDef =
    KernelDef::generated("det_golsd_fwd", &[R, R, R, R, RW], |spec| gen_golsd(spec, false));
static GOLSD_BWD: KernelDef =
    KernelDef::generated("det_golsd_bwd", &[R, R, R, R, R, R, RW], |spec| gen_golsd(spec, true));
static AUX_REDUCE: KernelDef = KernelDef::generated("det_aux_reduce", &[R, R, RW], gen_aux_reduce);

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

fn aux_pair_setup(
    ctx: &GpuContext,
    d: &DetectDesc,
    (need_slots, op): (u32, &'static str),
    (dt_a, dt_b): (DType, DType),
    (flag_a, flag_b): (&'static str, &'static str),
) -> Result<Option<(usize, Spec)>> {
    check_storage_slots(ctx, need_slots, op)?;
    check_desc(d)?;
    check_aux_dtype(ctx, dt_a, op)?;
    check_aux_dtype(ctx, dt_b, op)?;
    let slots = d.slots();
    if slots == 0 {
        return Ok(None);
    }
    let spec = spec_f16_flags(
        Spec::new().u32("R", d.reg_max as u32).u32("K", d.k as u32),
        &[(flag_a, dt_a == DType::F16), (flag_b, dt_b == DType::F16)],
    );
    Ok(Some((slots, spec)))
}

enum AuxMode<'a> {
    Fwd(&'a wgpu::Buffer),
    Bwd(&'a wgpu::Buffer, &'a wgpu::Buffer, &'a wgpu::Buffer, f32),
}

#[allow(clippy::too_many_arguments)]
fn dispatch_aux(
    ctx: &GpuContext,
    d: &DetectDesc,
    is_iou: bool,
    ins: &[&wgpu::Buffer],
    dtypes: (DType, DType),
    inv_temp: f32,
    mode: AuxMode<'_>,
) -> Result<()> {
    let (need, op) = match (is_iou, &mode) {
        (true, AuxMode::Fwd(_)) => (6, "det_iou_fwd"),
        (true, AuxMode::Bwd(..)) => (8, "det_iou_bwd"),
        (false, AuxMode::Fwd(_)) => (5, "det_golsd_fwd"),
        (false, AuxMode::Bwd(..)) => (7, "det_golsd_bwd"),
    };
    let flags = if is_iou { ("IOU_F16", "BOX_F16") } else { ("EARLY_F16", "FINAL_F16") };
    let Some((slots, spec)) = aux_pair_setup(ctx, d, (need, op), dtypes, flags)? else {
        return Ok(());
    };
    let box_elems = d.b * 4 * d.reg_max * d.a;
    let first_elems = if is_iou { d.b * d.a } else { box_elems };
    let tail = if is_iou { 3 } else { 2 };
    let (first, second) = if is_iou { ("iou_raw", "box_raw") } else { ("early_box", "final_box") };
    check_buf(ins[0], first_elems, dtypes.0, format_args!("{op} {first}"))?;
    check_buf(ins[1], box_elems, dtypes.1, format_args!("{op} {second}"))?;
    if is_iou {
        check_buf(ins[2], d.meta_words(), DType::F32, format_args!("{op} meta"))?;
    }
    check_buf(ins[tail], slots * 3, DType::F32, format_args!("{op} pick"))?;
    check_buf(ins[tail + 1], slots * 2, DType::F32, format_args!("{op} slot"))?;

    let mut bufs = [ctx.dummy(); 8];
    let n_in = ins.len();
    bufs[..n_in].copy_from_slice(ins);
    let (def, p, tasks, n_bufs) = match mode {
        AuxMode::Fwd(terms) => {
            check_buf(
                terms,
                slots,
                DType::F32,
                if is_iou { "det_iou_fwd terms" } else { "det_golsd_fwd terms" },
            )?;
            bufs[n_in] = terms;
            let p = if is_iou {
                push_uz(Params::new(), &[slots, d.a, d.g, d.gt_box_offset()])?
            } else {
                push_uz(Params::new(), &[slots, d.a, d.g])?.f(inv_temp)
            };
            (if is_iou { &IOU_FWD } else { &GOLSD_FWD }, p, slots, n_in + 1)
        }
        AuxMode::Bwd(stats, grad, d_out, scale_num) => {
            check_buf(stats, 12, DType::F32, format_args!("{op} stats"))?;
            check_buf(grad, 1, DType::F32, format_args!("{op} grad"))?;
            let name = if is_iou { "d_iou" } else { "d_early" };
            check_buf(d_out, first_elems, dtypes.0, format_args!("{op} {name}"))?;
            bufs[n_in..n_in + 3].copy_from_slice(&[stats, grad, d_out]);
            let tasks = if is_iou { slots } else { slots * 4 };
            let p = if is_iou {
                push_uz(Params::new(), &[slots, d.a, d.g, d.gt_box_offset()])?.f(scale_num)
            } else {
                push_uz(Params::new(), &[tasks, d.a, d.g])?.f(inv_temp).f(scale_num)
            };
            (if is_iou { &IOU_BWD } else { &GOLSD_BWD }, p, tasks, n_in + 3)
        }
    };
    let k = ctx.kernel(def, spec)?;
    ctx.dispatch(&k, &bufs[..n_bufs], &p, ctx.grid_1d(tasks as u64, SLOT_WG)?)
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
    let ins = [iou_raw, box_raw, meta, pick, slot];
    dispatch_aux(ctx, d, true, &ins, (iou_dtype, box_dtype), 0.0, AuxMode::Fwd(terms))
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
    let ins = [iou_raw, box_raw, meta, pick, slot];
    dispatch_aux(ctx, d, true, &ins, (iou_dtype, box_dtype), 0.0, AuxMode::Bwd(stats, grad, d_iou, scale_num))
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
    let ins = [early_box, final_box, pick, slot];
    dispatch_aux(ctx, d, false, &ins, (early_dtype, final_dtype), inv_temp, AuxMode::Fwd(terms))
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
    let ins = [early_box, final_box, pick, slot];
    dispatch_aux(
        ctx,
        d,
        false,
        &ins,
        (early_dtype, final_dtype),
        inv_temp,
        AuxMode::Bwd(stats, grad, d_early, scale_num),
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
    ctx.dispatch(&k, &[terms, stats, total], &Params::new().uz(slots)?.f(scale_num), [1, 1, 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgsl_generators_cover_f32_f16_and_subgroup_variants() {
        for (a_f16, b_f16) in [(false, false), (true, false), (false, true), (true, true)] {
            let base = Spec::new().u32("R", 16).u32("K", 10);
            let sp_iou = spec_f16_flags(base.clone(), &[("IOU_F16", a_f16), ("BOX_F16", b_f16)]);
            let (fwd, bwd) = (gen_iou(&sp_iou, false), gen_iou(&sp_iou, true));
            assert!(fwd.contains("decode_target_iou") && fwd.contains("TERMS[s]"));
            assert!(bwd.contains("decode_target_iou") && bwd.contains("D_IOU[idx]"));
            assert_eq!(fwd.contains("alias IE = f16;"), a_f16);
            assert_eq!(fwd.contains("alias BE = f16;"), b_f16);
            let sp_g = spec_f16_flags(base, &[("EARLY_F16", a_f16), ("FINAL_F16", b_f16)]);
            let (fwd, bwd) = (gen_golsd(&sp_g, false), gen_golsd(&sp_g, true));
            assert!(fwd.contains("TERMS[s]") && bwd.contains("D_EARLY[base + r * na]"));
            assert_eq!(fwd.contains("alias EE = f16;"), a_f16);
            assert_eq!(fwd.contains("alias FE = f16;"), b_f16);
        }
        let sg = gen_aux_reduce(&Spec::new().subgroups(true));
        let port = gen_aux_reduce(&Spec::new().subgroups(false));
        assert!(sg.contains("subgroupAdd") && sg.contains("array<f32, 8>"));
        assert!(!port.contains("subgroup") && port.contains("array<f32, 256>"));
    }
}
