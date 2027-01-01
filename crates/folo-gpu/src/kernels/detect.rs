//! Detection kernels: the task-aligned assigner (docs/MODEL.md §7.3) and fused detection loss (§7.4) on raw
//! buffers. [`crate::detect`] wraps them for folo-core tensors.

mod candidates;
#[cfg(test)]
mod rounding;

use super::{
    check_buf, check_dtypes, prod, push_f, push_uz, scalar_io, spec_f16_flags, typed_io, use_subgroups,
    wgsl_sum8,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{Result, shape_err};
use crate::pipeline::{Access, KernelDef, Params, Spec};

pub use candidates::{
    CANDIDATE_RECORD_WORDS, candidate_region_words, dfl_stats, multi_label_candidates,
    multi_label_candidates_iou,
};

use Access::{Read as R, ReadWrite as RW};

const COMMON: &str = include_str!("../shaders/detect_common.wgsl");
/// Shared first-maximum selection, for kernels that bind a class tensor named `CLS`.
pub(super) const CLASS_CHOICE: &str = include_str!("../shaders/detect_winner.wgsl");

/// `4 / π²` as the CPU CIoU computes it in f32.
pub(crate) fn v_k() -> f32 {
    4.0 / (std::f32::consts::PI * std::f32::consts::PI)
}

/// Prelude of a dense pass over `LANES` anchors per thread (4 with `VEC4`): lane aliases, their math, and the
/// logit type `alias` with its load `load` and optional gradient store. `SET_LANE` replaces the whole vector: DX12's
/// FXC unrolls a loop that writes one dynamically indexed component, and fails when it cannot.
fn lanes_prelude(spec: &Spec, alias: &str, load: &str, store: Option<&str>, f16: bool) -> String {
    let vec4 = spec.get_bool("VEC4");
    let lanes = if vec4 {
        "const LANES: u32 = 4u;\nalias VF = vec4<f32>;\nalias VU = vec4<u32>;\nalias VI = vec4<i32>;\nalias VB = vec4<bool>;\n\
         fn ANY(b: VB) -> bool { return any(b); }\nfn LANE(v: VF, i: u32) -> f32 { return v[i]; }\n\
         fn SET_LANE(v: ptr<function, VF>, i: u32, x: f32) { *v = select(*v, VF(x), VU(0u, 1u, 2u, 3u) == VU(i)); }\n\
         fn HSUM(v: VF) -> f32 { return (v.x + v.y) + (v.z + v.w); }\n"
    } else {
        "const LANES: u32 = 1u;\nalias VF = f32;\nalias VU = u32;\nalias VI = i32;\nalias VB = bool;\n\
         fn ANY(b: VB) -> bool { return b; }\nfn LANE(v: VF, i: u32) -> f32 { return v; }\n\
         fn SET_LANE(v: ptr<function, VF>, i: u32, x: f32) { *v = x; }\n\
         fn HSUM(v: VF) -> f32 { return v; }\n"
    };
    format!(
        "{}{lanes}{}{}",
        common_prelude(""),
        typed_io(alias, load, store, f16, vec4),
        include_str!("../shaders/detect_lanes.wgsl")
    )
}

/// Shared WGSL prelude (`V_K`, optional extra declarations, and `detect_common.wgsl`).
pub(crate) fn common_prelude(extra: &str) -> String {
    let vk = v_k();
    format!("const V_K: f32 = {vk:?}f;\n{extra}{COMMON}")
}

fn wg256_reduce(
    prelude: &str,
    shader: &str,
    sg: bool,
    decls: &[(&str, &str)],
    head_args: &str,
    init: &str,
    (sg_body, port_body): (&str, &str),
) -> String {
    let n = if sg { 8 } else { 256 };
    let wg_decls: String =
        decls.iter().map(|(k, ty)| format!("var<workgroup> {k}: array<{ty}, {n}>; ")).collect();
    let sg_args =
        if sg { ", @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32" } else { "" };
    let body = if sg { sg_body } else { port_body };
    format!(
        "{prelude}{shader}\n{wg_decls}\n@compute @workgroup_size(256)\nfn main({head_args}@builtin(local_invocation_index) lid: u32{sg_args}) {{\n{init}{body}}}\n"
    )
}

/// The classification kernels' source for the loss kind (`KIND`) and focal switch of `spec`, with a weight per
/// class if `weighted`.
fn gen_bce(spec: &Spec, tmpl: &str, store: Option<&str>, weighted: bool) -> String {
    let (kind, focal) = (spec.get_u32("KIND", 0), spec.get_bool("FOCAL"));
    let prelude = lanes_prelude(spec, "TC", "LC", store, spec.get_bool("CLS_F16"));
    preprocess_flags_raw(tmpl, prelude, |tag| match tag {
        "BCE" => kind == 0,
        "VFL" => kind == 1,
        "QFL" => kind == 2,
        "FOCAL" => focal,
        "CLASS_WEIGHTS" => weighted,
        other => panic!("det_bce: unknown @if flag `{other}`"),
    })
}

fn gen_bce_fwd(spec: &Spec, weighted: bool) -> String {
    let sg_body = format!(
        "  if (subgroupAny(r.y != 0.0) && lane == 0u) {{ atomicOr(&MISC[0], 1u); }} let r_sg = subgroupAdd(r.x); if (lane == 0u) {{ ACC[min(sgid, 7u)] = r_sg; }} workgroupBarrier();\n\
         \x20 if (lid == 0u) {{ PART[wid.y * pu(2u) + wid.x] = {}; }}\n",
        wgsl_sum8("ACC")
    );
    let port_body = "  if (r.y != 0.0) { atomicOr(&MISC[0], 1u); } ACC[lid] = r.x; workgroupBarrier();\n\
        \x20 for (var step = 128u; step > 0u; step >>= 1u) { if (lid < step) { ACC[lid] += ACC[lid + step]; } workgroupBarrier(); }\n\
        \x20 if (lid == 0u) { PART[wid.y * pu(2u) + wid.x] = ACC[0]; }\n";
    wg256_reduce(
        "",
        &gen_bce(spec, include_str!("../shaders/det_bce_fwd.wgsl"), None, weighted),
        spec.is_subgroups(),
        &[("ACC", "f32")],
        "@builtin(workgroup_id) wid: vec3<u32>, ",
        "  let r = det_bce_thread(wid, lid);\n",
        (&sg_body, port_body),
    )
}

fn gen_combine(spec: &Spec) -> String {
    let sg_body = format!(
        "  let s_sg = vec4<f32>(subgroupAdd(t.s.x), subgroupAdd(t.s.y), subgroupAdd(t.s.z), subgroupAdd(t.s.w)); let nf_sg = subgroupAdd(t.nf); let crps_sg = subgroupAdd(t.crps); var ot = t.ot;\n\
         \x20 if (dfl_ot_w > 0.0) {{ for (var off = 16u; off > 0u; off >>= 1u) {{ let ox = subgroupShuffleDown(ot.x, off); let oy = subgroupShuffleDown(ot.y, off); if (lane < off) {{ ot = add_split(ot, vec2<f32>(ox, oy)); }} }} }}\n\
         \x20 let sg = min(sgid, 7u); if (lane == 0u) {{ S[sg] = s_sg; NF[sg] = nf_sg; OT[sg] = ot; CRPS[sg] = crps_sg; }} workgroupBarrier();\n\
         \x20 if (lid == 0u) {{ var ot_sum = vec2<f32>(0.0, 0.0); if (dfl_ot_w > 0.0) {{ ot_sum = add_split(add_split(add_split(OT[0], OT[1]), add_split(OT[2], OT[3])), add_split(add_split(OT[4], OT[5]), add_split(OT[6], OT[7]))); }}\n\
         \x20   det_combine_finish({}, {}, ot_sum, {}, dfl_ot_w, dfl_crps_w); }}\n",
        wgsl_sum8("S"),
        wgsl_sum8("NF"),
        wgsl_sum8("CRPS")
    );
    let port_body = "  S[lid] = t.s; NF[lid] = t.nf; OT[lid] = t.ot; CRPS[lid] = t.crps; workgroupBarrier();\n\
        \x20 for (var step = 128u; step > 0u; step >>= 1u) { if (lid < step) { S[lid] += S[lid + step]; NF[lid] += NF[lid + step]; if (dfl_ot_w > 0.0) { OT[lid] = add_split(OT[lid], OT[lid + step]); } if (dfl_crps_w > 0.0) { CRPS[lid] += CRPS[lid + step]; } } workgroupBarrier(); }\n\
        \x20 if (lid == 0u) { det_combine_finish(S[0], NF[0], OT[0], CRPS[0], dfl_ot_w, dfl_crps_w); }\n";
    wg256_reduce(
        &common_prelude(""),
        include_str!("../shaders/det_combine.wgsl"),
        spec.is_subgroups(),
        &[("S", "vec4<f32>"), ("NF", "f32"), ("OT", "vec2<f32>"), ("CRPS", "f32")],
        "",
        "  let dfl_ot_w = pf(6u); let dfl_crps_w = pf(7u); let t = det_combine_thread(lid, dfl_ot_w, dfl_crps_w);\n",
        (&sg_body, port_body),
    )
}

fn gen_common(src: &'static str) -> String {
    format!("{}{src}", common_prelude(""))
}

fn preprocess_flags_raw(tmpl: &str, mut out: String, eval: impl Fn(&str) -> bool) -> String {
    out.reserve(tmpl.len());
    let mut stack: Vec<(bool, bool)> = Vec::new();
    for line in tmpl.lines() {
        let trim = line.trim();
        if let Some(tag) = trim.strip_prefix("// @if ") {
            let parent = stack.last().is_none_or(|&(_, active)| active);
            stack.push((parent, parent && eval(tag.trim())));
        } else if trim == "// @else" {
            let top = stack.last_mut().expect("wgsl: unmatched @else");
            top.1 = top.0 && !top.1;
        } else if trim == "// @endif" {
            stack.pop().expect("wgsl: unmatched @endif");
        } else if stack.last().is_none_or(|&(_, active)| active) {
            out.push_str(line);
            out.push('\n');
        }
    }
    assert!(stack.is_empty(), "wgsl: unclosed @if block");
    out
}

fn preprocess_flags(tmpl: &str, eval: impl Fn(&str) -> bool) -> String {
    preprocess_flags_raw(tmpl, common_prelude(""), eval)
}

fn gen_flagged(tmpl: &str, spec: &Spec, allowed: &[&str]) -> String {
    preprocess_flags(tmpl, |tag| {
        assert!(allowed.contains(&tag), "unknown @if flag `{tag}`");
        spec.get_bool(tag)
    })
}

static IGNORE: KernelDef = KernelDef::generated("tal_ignore", &[R, R, RW], |_| {
    gen_common(include_str!("../shaders/tal_ignore.wgsl"))
});
static DECODE: KernelDef = KernelDef::generated("tal_decode", &[R, R, RW, RW], |s| {
    lanes_prelude(s, "TB", "LB", None, s.get_bool("BOX_F16")) + include_str!("../shaders/tal_decode.wgsl")
});
static TOPK: KernelDef = KernelDef::generated("tal_topk", &[R, R, R, RW], |s| {
    scalar_io("TC", "LC", None, s.get_bool("CLS_F16"))
        + &gen_flagged(include_str!("../shaders/tal_topk.wgsl"), s, &["HAS_STAL"])
});
static OWNER: KernelDef =
    KernelDef::generated("tal_owner", &[R, RW], |_| gen_common(include_str!("../shaders/tal_owner.wgsl")));
static TARGETS: KernelDef = KernelDef::generated("tal_targets", &[R, R, R, RW, RW], |s| {
    gen_flagged(include_str!("../shaders/tal_targets.wgsl"), s, &["HAS_WEIGHTS", "HAS_STAL"])
});
static STAL_RESCUE: KernelDef = KernelDef::generated("tal_stal_rescue", &[R, R, RW, RW, RW, RW, RW], |s| {
    gen_flagged(include_str!("../shaders/tal_stal_rescue.wgsl"), s, &["HAS_WEIGHTS"])
});
static BCE_FWD: KernelDef = KernelDef::generated("det_bce_fwd", &[R, R, RW, RW], |s| gen_bce_fwd(s, false));
static BCE_FWD_CW: KernelDef =
    KernelDef::generated("det_bce_fwd_cw", &[R, R, RW, RW, R], |s| gen_bce_fwd(s, true));
fn gen_box(spec: &Spec) -> String {
    let (fwd, box_kind) = (spec.get_u32("MODE", 0) == 0, spec.get_u32("BOX_KIND", 0));
    let (bwd, rpiou, saeiou) = (!fwd, box_kind == 1, box_kind == 2);
    let (ciou, split_jac) = (!rpiou && !saeiou, rpiou || saeiou);
    let (has_nwd, has_ot, has_crps, safe_split) = (
        spec.get_bool("HAS_NWD"),
        spec.get_bool("HAS_OT") && spec.get_u32("R", 16) > 2,
        spec.get_bool("HAS_CRPS"),
        spec.get_bool("SAFE_SPLIT"),
    );
    let eval = |tag: &str| match tag {
        "FWD" => fwd,
        "BWD" => bwd,
        "CIOU" => ciou,
        "RPIOU" => rpiou,
        "SAEIOU" => saeiou,
        "SPLIT_JAC" => split_jac,
        "NWD" => has_nwd,
        "OT" => has_ot,
        "CRPS" => has_crps,
        "OT_OR_CRPS" => has_ot || has_crps,
        "OT_FWD" => fwd && has_ot,
        "OT_BWD" => bwd && has_ot,
        "RPIOU_FWD_FAST" => fwd && rpiou && !safe_split,
        "RPIOU_FWD_SPLIT" => fwd && rpiou && safe_split,
        "RPIOU_BWD_SPLIT" => bwd && rpiou && safe_split,
        "SAFE_SPLIT" => safe_split,
        "FAST_SCALE" => !safe_split,
        "NEED_SPLIT_HELPERS" => has_ot || (bwd && split_jac && safe_split),
        "NEED_GD" => ciou || has_nwd,
        "NEED_SD_SP" => has_ot || safe_split,
        other => panic!("det_box.wgsl: unknown @if flag `{other}`"),
    };
    scalar_io("TB", "LB", bwd.then_some("SB"), spec.get_bool("BOX_F16"))
        + &preprocess_flags(include_str!("../shaders/det_box.wgsl"), eval)
}

fn gen_bce_bwd(spec: &Spec, weighted: bool) -> String {
    gen_bce(spec, include_str!("../shaders/det_bce_bwd.wgsl"), Some("SC"), weighted)
}

static BCE_BWD: KernelDef = KernelDef::generated("det_bce_bwd", &[R, R, R, R, RW], |s| gen_bce_bwd(s, false));
static BCE_BWD_CW: KernelDef =
    KernelDef::generated("det_bce_bwd_cw", &[R, R, R, R, RW, R], |s| gen_bce_bwd(s, true));
static BOX: KernelDef = KernelDef::generated("det_box", &[R, R, R, R, RW, R, R], gen_box);
static COMBINE: KernelDef = KernelDef::generated("det_combine", &[R, R, R, R, RW, RW], gen_combine);
/// Largest `reg_max` (DFL bins per side) the loss kernels take.
pub const MAX_REG_MAX: usize = 32;
/// Largest `topk` the assigner kernels take.
pub const MAX_TOPK: usize = 64;
/// Anchors per BCE workgroup (4 per thread).
const BCE_CHUNK: usize = 1024;
/// Classes each BCE thread covers, so it reads its anchors' targets once for all of them.
const BCE_CLASSES: usize = 8;
/// Problem sizes and settings of one assigner + loss call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetectDesc {
    /// Images.
    pub b: usize,
    /// Anchors per image.
    pub a: usize,
    /// Classes.
    pub nc: usize,
    /// Gt slots per image.
    pub g: usize,
    /// Candidates kept per gt (`topk`, at most [`MAX_TOPK`]).
    pub k: usize,
    /// Positives each gt keeps after conflict resolution (`topk2`; `0` keeps all).
    pub k2: usize,
    /// DFL bins per side.
    pub reg_max: usize,
    /// Alignment score exponent.
    pub alpha: f32,
    /// Alignment IoU exponent.
    pub beta: f32,
    /// Inside-box margin and normaliser epsilon.
    pub eps: f32,
    /// Minimum candidate box side (pixels).
    pub min_box_size: f32,
    /// Epsilon-free TAL target normalization.
    pub eps_free: bool,
    /// Scale-adaptive NWD blending weight in TAL.
    pub tal_nwd_weight: f32,
    /// Small-Target-Aware Label Assignment threshold in input pixels (`0.0` = disabled).
    pub stal_min_px: f32,
    /// Matchability-Aware Loss exponent on background.
    pub mal_gamma: f32,
    /// Classification loss kind (`0` = BCE/MAL, `1` = VFL, `2` = QFL).
    pub cls_loss_kind: u32,
    /// Primary classification loss parameter (`vfl_alpha` or `qfl_beta`).
    pub cls_param0: f32,
    /// Secondary classification loss parameter (`vfl_gamma`).
    pub cls_param1: f32,
    /// Scale-adaptive NWD blending weight in box loss.
    pub box_nwd_weight: f32,
    /// Box geometry loss kind (`0` = CIoU, `1` = R-PIoU, `2` = S-AEIoU).
    pub box_loss_kind: u32,
    /// High-IoU focusing slope `β` for R-PIoU / S-AEIoU.
    pub rpiou_beta: f32,
    /// Edge-penalty sharpness `κ` for R-PIoU / S-AEIoU.
    pub rpiou_kappa: f32,
    /// Grid-unit GT-size floor `δ₀` for R-PIoU / S-AEIoU.
    pub rpiou_delta: f32,
    /// 1D optimal-transport DFL weight `λ_ot`.
    pub dfl_ot_weight: f32,
    /// 1D excess CRPS DFL weight `λ_crps`.
    pub dfl_crps_weight: f32,
    /// Box loss gain (for exponent-split backward scaling).
    pub box_gain: f32,
    /// DFL loss gain (for exponent-split OT-DFL backward scaling).
    pub dfl_gain: f32,
    /// Whether `meta` carries a trailing `[B, G]` f32 per-GT weight table after the GT counts.
    pub has_gt_weights: bool,
    /// Element type of `box_raw` and its gradient (`F32`, or `F16` with `shader-f16`); the math is f32 either way.
    pub box_dtype: DType,
    /// Element type of `cls_raw` and its gradient, like `box_dtype`.
    pub cls_dtype: DType,
}

impl DetectDesc {
    pub(crate) const fn base(b: usize, a: usize, nc: usize) -> Self {
        Self {
            b,
            a,
            nc,
            g: 0,
            k: 0,
            k2: 0,
            reg_max: 16,
            alpha: 0.5,
            beta: 6.0,
            eps: 1e-9,
            min_box_size: 0.0,
            eps_free: false,
            tal_nwd_weight: 0.0,
            stal_min_px: 0.0,
            mal_gamma: 0.0,
            cls_loss_kind: 0,
            cls_param0: 1.0,
            cls_param1: 1.0,
            box_nwd_weight: 0.0,
            box_loss_kind: 0,
            rpiou_beta: 0.5,
            rpiou_kappa: 2.0,
            rpiou_delta: 0.5,
            dfl_ot_weight: 0.0,
            dfl_crps_weight: 0.0,
            box_gain: 0.0,
            dfl_gain: 0.0,
            has_gt_weights: false,
            box_dtype: DType::F32,
            cls_dtype: DType::F32,
        }
    }

    /// Word offset of the gt boxes in `meta`.
    pub fn gt_box_offset(&self) -> usize {
        3 * self.a
    }
    /// Word offset of the gt labels in `meta`.
    pub fn gt_label_offset(&self) -> usize {
        self.gt_box_offset() + 4 * self.b * self.g
    }
    /// Word offset of the per-image gt counts in `meta`.
    pub fn gt_count_offset(&self) -> usize {
        self.gt_label_offset() + self.b * self.g
    }
    /// Word offset of the optional per-gt weights in `meta` (present only when `has_gt_weights` is set).
    pub fn gt_weight_offset(&self) -> usize {
        self.gt_count_offset() + self.b
    }
    /// Words of `meta`.
    pub fn meta_words(&self) -> usize {
        self.gt_weight_offset() + if self.has_gt_weights { self.b * self.g } else { 0 }
    }
    /// Pick slots, `B · G · K`.
    pub fn slots(&self) -> usize {
        self.b * self.g * self.k
    }
    /// BCE partial sums written by [`bce_forward`].
    pub fn bce_partials(&self) -> usize {
        self.b * self.nc.div_ceil(BCE_CLASSES) * self.a.div_ceil(BCE_CHUNK)
    }

    /// Whether dense passes take 4 anchors per thread: every row then starts on a `vec4` boundary.
    fn vec4(&self) -> bool {
        self.a.is_multiple_of(4)
    }

    /// Guaranteed minimum anchor matches per STAL-eligible small target (`2` for `o2m`, `1` for `o2o`).
    pub(crate) fn stal_min_matches(&self) -> usize {
        let cap = if self.k2 > 0 { self.k2.min(2) } else { 2 };
        self.k.min(cap)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        shape_error_if!(
            !(1..=MAX_TOPK).contains(&self.k),
            format!("detect: topk {} must be in 1..={MAX_TOPK}", self.k)
        );
        shape_error_if!(
            !(2..=MAX_REG_MAX).contains(&self.reg_max),
            format!("detect: reg_max {} must be in 2..={MAX_REG_MAX}", self.reg_max)
        );
        shape_error_if!(
            !(self.stal_min_px.is_finite() && self.stal_min_px >= 0.0),
            format!("detect: stal_min_px {} must be finite and >= 0", self.stal_min_px)
        );
        let ov = || shape_err("detect: problem size overflow");
        let mul = |ds: &[usize]| prod(ds).map_err(|_| ov());
        let b_nc = mul(&[self.b, self.nc])?;
        shape_error_if!(
            self.g > 65535 || self.b > 65535 || b_nc > 65535,
            format!("detect: {} images x {} gts x {} classes exceed one dispatch", self.b, self.g, self.nc)
        );
        let bg = mul(&[self.b, self.g])?;
        let per_gt = if self.has_gt_weights { 6 } else { 5 };
        let meta = mul(&[self.a, 3])?
            .checked_add(mul(&[bg, per_gt])?)
            .and_then(|v| v.checked_add(self.b))
            .ok_or_else(ov)?;
        let words =
            [meta, mul(&[self.b, 4, self.reg_max, self.a])?, mul(&[b_nc, self.a])?, mul(&[bg, self.k, 5])?]
                .into_iter()
                .max()
                .unwrap();
        shape_error_if!(words >= u32::MAX as usize / 4, "detect: problem too large for 32-bit indexing");
        Ok(())
    }

    fn topk_spec(&self, max_storage: u32) -> Result<Spec> {
        let has_stal = self.stal_min_px > 0.0;
        let per_thread = (self.k + 1) * 12 + if has_stal { 8 } else { 0 };
        let wg = [128usize, 64, 32, 16, 8, 4, 2, 1]
            .into_iter()
            .find(|&wg| wg * per_thread <= max_storage as usize)
            .ok_or_else(|| {
                shape_err(format!(
                    "detect: topk {} does not fit {max_storage} bytes of workgroup memory",
                    self.k
                ))
            })?;
        let beta_int =
            if self.beta.fract() == 0.0 && (1.0..=16.0).contains(&self.beta) { self.beta as u32 } else { 0 };
        let spec = Spec::new()
            .u32("K", self.k as u32)
            .u32("WG", wg as u32)
            .bool("ALPHA_SQRT", self.alpha == 0.5)
            .u32("BETA_INT", beta_int);
        let spec = if has_stal { spec.bool("HAS_STAL", true) } else { spec };
        Ok(spec_f16_flags(spec, &[("CLS_F16", self.cls_dtype == DType::F16)]))
    }
}

/// Specialization, parameters, and grid shared by both classification passes.
fn bce_dispatch(d: &DetectDesc) -> Result<(Spec, Params, [u32; 3])> {
    shape_error_if!(d.cls_loss_kind > 2, format!("detect: unknown cls_loss_kind {}", d.cls_loss_kind));
    let (exponent, alpha) = match d.cls_loss_kind {
        0 => (d.mal_gamma, 1.0),
        1 => (d.cls_param1, d.cls_param0),
        _ => (d.cls_param0, 1.0),
    };
    let spec = Spec::new().u32("KIND", d.cls_loss_kind).bool("FOCAL", exponent > 0.0).bool("VEC4", d.vec4());
    let spec = spec_f16_flags(spec, &[("CLS_F16", d.cls_dtype == DType::F16)]);
    let (chunks, groups) = (d.a.div_ceil(BCE_CHUNK), d.nc.div_ceil(BCE_CLASSES));
    let p = push_f(push_uz(Params::new(), &[d.a, d.nc, chunks, groups, d.b])?, &[exponent, alpha]);
    Ok((spec, p, [chunks as u32, (d.b * groups) as u32, 1]))
}

/// Workgroup storage (bytes) used by `tal_stal_rescue` (`SD`, `SA`, `SW`, `CANDS[8]`, `UFLAG`).
pub const STAL_RESCUE_WORKGROUP_STORAGE: usize = (256 * 3 + 8 + 1) * 4;

/// Initialize the dense background from packed uncertain regions, even for batches without active GT.
pub(crate) fn init_ignore(
    ctx: &GpuContext,
    d: &DetectDesc,
    meta: &wgpu::Buffer,
    regions: &wgpu::Buffer,
    dense: &wgpu::Buffer,
) -> Result<()> {
    let ba = d.b * d.a;
    let k = ctx.kernel(&IGNORE, Spec::new())?;
    ctx.dispatch(
        &k,
        &[meta, regions, dense],
        &Params::new().uz(ba)?.uz(d.a)?.f(d.eps),
        ctx.grid_1d(ba as u64, 256)?,
    )
}

/// The assigner: decode, top-k per gt, conflict resolution, soft targets, and optional STAL rescue.
/// Zero `own` and `misc` and initialize `dense` to zeros or an ignore mask. `gt_info` (`B · G` u32) is required when
/// `d.stal_min_px > 0.0 && d.slots() > 0`.
#[allow(clippy::too_many_arguments)]
pub fn assign(
    ctx: &GpuContext,
    d: &DetectDesc,
    box_raw: &wgpu::Buffer,
    cls_raw: &wgpu::Buffer,
    meta: &wgpu::Buffer,
    pd: &wgpu::Buffer,
    pick: &wgpu::Buffer,
    own: &wgpu::Buffer,
    slot: &wgpu::Buffer,
    dense: &wgpu::Buffer,
    misc: &wgpu::Buffer,
    gt_info: Option<&wgpu::Buffer>,
) -> Result<()> {
    d.validate()?;
    let ba = d.b * d.a;
    if ba == 0 {
        return Ok(());
    }
    check_dtypes(ctx, &[d.box_dtype, d.cls_dtype], "detect")?;
    let spec = Spec::new().u32("R", d.reg_max as u32).bool("VEC4", d.vec4());
    let k = ctx.kernel(&DECODE, spec_f16_flags(spec, &[("BOX_F16", d.box_dtype == DType::F16)]))?;
    let threads = if d.vec4() { ba / 4 } else { ba };
    ctx.dispatch(
        &k,
        &[box_raw, meta, pd, misc],
        &Params::new().uz(ba)?.uz(d.a)?,
        ctx.grid_1d(threads as u64, 256)?,
    )?;
    if d.slots() == 0 {
        return Ok(());
    }
    let has_stal = d.stal_min_px > 0.0;
    let k = ctx.kernel(&TOPK, d.topk_spec(ctx.caps().max_workgroup_storage)?)?;
    let mut p = push_f(
        push_uz(
            Params::new(),
            &[d.a, d.nc, d.g, d.gt_box_offset(), d.gt_label_offset(), d.gt_count_offset()],
        )?,
        &[d.eps, d.min_box_size, d.alpha, d.beta, d.tal_nwd_weight],
    );
    if has_stal {
        p = p.f(d.stal_min_px).uz(d.stal_min_matches())?;
    }
    ctx.dispatch(&k, &[pd, cls_raw, meta, pick], &p, [d.g as u32, d.b as u32, 1])?;
    let (p, sgrid) =
        (push_uz(Params::new(), &[d.slots(), d.a, d.g, ba])?, ctx.grid_1d(d.slots() as u64, 256)?);
    for mode in 0..2 {
        let k = ctx.kernel(&OWNER, Spec::new().u32("MODE", mode).u32("K", d.k as u32))?;
        ctx.dispatch(&k, &[pick, own], &p, sgrid)?;
    }
    let mut tspec = Spec::new().u32("K", d.k as u32).u32("K2", d.k2 as u32);
    let mut p =
        push_uz(Params::new(), &[d.a, d.g, ba, d.gt_label_offset()])?.f(d.eps).u(u32::from(d.eps_free));
    if has_stal {
        tspec = tspec.bool("HAS_STAL", true);
    } else if d.has_gt_weights {
        tspec = tspec.bool("HAS_WEIGHTS", true);
        p = p.uz(d.gt_weight_offset())?;
    }
    let k = ctx.kernel(&TARGETS, tspec)?;
    ctx.dispatch(&k, &[pick, own, meta, slot, dense], &p, [d.g as u32, d.b as u32, 1])?;
    if has_stal {
        shape_error_if!(
            (ctx.caps().max_workgroup_storage as usize) < STAL_RESCUE_WORKGROUP_STORAGE,
            format!(
                "detect: tal_stal_rescue requires {STAL_RESCUE_WORKGROUP_STORAGE} bytes of workgroup memory, device has {}",
                ctx.caps().max_workgroup_storage
            )
        );
        let gt_info = gt_info.ok_or_else(|| shape_err("detect: stal_min_px > 0 requires gt_info buffer"))?;
        check_buf(gt_info, d.b * d.g, DType::F32, "tal_stal_rescue gt_info")?;
        let mut rspec = Spec::new().u32("K", d.k as u32);
        let mut rp = push_uz(
            Params::new(),
            &[d.a, d.g, ba, d.gt_box_offset(), d.gt_label_offset(), d.gt_count_offset()],
        )?
        .f(d.stal_min_px)
        .uz(d.stal_min_matches())?;
        if d.has_gt_weights {
            rspec = rspec.bool("HAS_WEIGHTS", true);
            rp = rp.uz(d.gt_weight_offset())?;
        }
        let k = ctx.kernel(&STAL_RESCUE, rspec)?;
        ctx.dispatch(&k, &[pd, meta, pick, own, slot, dense, gt_info], &rp, [d.b as u32, 1, 1])?;
    }
    Ok(())
}

/// Σ classification partial sums into `part` ([`DetectDesc::bce_partials`] floats). `class_weights` (`NC` floats)
/// multiplies the terms of each class.
#[allow(clippy::too_many_arguments)]
pub fn bce_forward(
    ctx: &GpuContext,
    d: &DetectDesc,
    cls_raw: &wgpu::Buffer,
    dense: &wgpu::Buffer,
    part: &wgpu::Buffer,
    misc: &wgpu::Buffer,
    class_weights: Option<&wgpu::Buffer>,
) -> Result<()> {
    check_dtypes(ctx, &[d.cls_dtype], "detect")?;
    let (spec, p, grid) = bce_dispatch(d)?;
    let spec = spec.subgroups(use_subgroups(ctx));
    let Some(w) = class_weights else {
        let k = ctx.kernel(&BCE_FWD, spec)?;
        return ctx.dispatch(&k, &[cls_raw, dense, part, misc], &p, grid);
    };
    check_buf(w, d.nc, DType::F32, "detect class weights")?;
    let k = ctx.kernel(&BCE_FWD_CW, spec)?;
    ctx.dispatch(&k, &[cls_raw, dense, part, misc, w], &p, grid)
}

/// The gradient of the total with respect to `cls_raw` into `dcls` (`[B, NC, A]` in `d.cls_dtype`), with the
/// `class_weights` of [`bce_forward`].
#[allow(clippy::too_many_arguments)]
pub fn bce_backward(
    ctx: &GpuContext,
    d: &DetectDesc,
    cls_raw: &wgpu::Buffer,
    dense: &wgpu::Buffer,
    stats: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    dcls: &wgpu::Buffer,
    class_weights: Option<&wgpu::Buffer>,
) -> Result<()> {
    check_dtypes(ctx, &[d.cls_dtype], "detect")?;
    let (spec, p, grid) = bce_dispatch(d)?;
    let Some(w) = class_weights else {
        let k = ctx.kernel(&BCE_BWD, spec)?;
        return ctx.dispatch(&k, &[cls_raw, dense, stats, grad, dcls], &p, grid);
    };
    check_buf(w, d.nc, DType::F32, "detect class weights")?;
    let k = ctx.kernel(&BCE_BWD_CW, spec)?;
    ctx.dispatch(&k, &[cls_raw, dense, stats, grad, dcls, w], &p, grid)
}

fn box_needs_safe_split(d: &DetectDesc) -> bool {
    let extreme = |v: f32| !v.is_finite() || v.abs() > 1e6 || (v != 0.0 && v.abs() < 1e-6);
    extreme(d.box_gain)
        || extreme(d.dfl_gain)
        || extreme(d.dfl_ot_weight)
        || extreme(d.dfl_crps_weight)
        || (d.box_loss_kind != 0
            && (extreme(d.rpiou_beta)
                || extreme(d.rpiou_kappa)
                || !d.rpiou_delta.is_finite()
                || d.rpiou_delta > 1e6
                || d.rpiou_delta < 1e-4))
}

/// The box terms: `backward = false` writes per-slot `(box, dfl)` terms; `backward = true` writes `box_raw`
/// gradients into `out` (in `d.box_dtype`, zeroed by the caller).
#[allow(clippy::too_many_arguments)]
pub fn box_terms(
    ctx: &GpuContext,
    d: &DetectDesc,
    backward: bool,
    box_raw: &wgpu::Buffer,
    meta: &wgpu::Buffer,
    pick: &wgpu::Buffer,
    slot: &wgpu::Buffer,
    out: &wgpu::Buffer,
    stats: &wgpu::Buffer,
    grad: &wgpu::Buffer,
) -> Result<()> {
    if d.slots() == 0 {
        return Ok(());
    }
    check_dtypes(ctx, &[d.box_dtype], "detect")?;
    let spec = Spec::new()
        .u32("R", d.reg_max as u32)
        .u32("K", d.k as u32)
        .u32("MODE", backward as u32)
        .u32("BOX_KIND", d.box_loss_kind)
        .bool("HAS_NWD", d.box_nwd_weight > 0.0)
        .bool("HAS_OT", d.dfl_ot_weight > 0.0 && d.reg_max > 2)
        .bool("HAS_CRPS", d.dfl_crps_weight > 0.0)
        .bool("SAFE_SPLIT", box_needs_safe_split(d));
    let k = ctx.kernel(&BOX, spec_f16_flags(spec, &[("BOX_F16", d.box_dtype == DType::F16)]))?;
    let p = push_f(
        push_uz(Params::new(), &[d.slots(), d.a, d.g, d.gt_box_offset()])?
            .f(d.reg_max as f32 - 1.01)
            .f(d.box_nwd_weight)
            .u(d.box_loss_kind),
        &[
            d.rpiou_beta,
            d.rpiou_kappa,
            d.rpiou_delta,
            d.dfl_ot_weight,
            d.box_gain,
            d.dfl_gain,
            d.dfl_crps_weight,
        ],
    );
    let threads = d.slots() as u64 * if backward { 4 } else { 1 };
    ctx.dispatch(&k, &[box_raw, meta, pick, slot, out, stats, grad], &p, ctx.grid_1d(threads, 64)?)
}

/// The final reduction into `stats` and `total`.
#[allow(clippy::too_many_arguments)]
pub fn combine(
    ctx: &GpuContext,
    d: &DetectDesc,
    gains: [f32; 3],
    part: &wgpu::Buffer,
    terms: &wgpu::Buffer,
    slot: &wgpu::Buffer,
    misc: &wgpu::Buffer,
    stats: &wgpu::Buffer,
    total: &wgpu::Buffer,
) -> Result<()> {
    let k = ctx.kernel(&COMBINE, Spec::new().subgroups(use_subgroups(ctx)))?;
    let p = push_f(
        Params::new().uz(d.bce_partials())?.uz(d.slots())?,
        &[d.b as f32, gains[0], gains[1], gains[2], d.dfl_ot_weight, d.dfl_crps_weight],
    );
    ctx.dispatch(&k, &[part, terms, slot, misc, stats, total], &p, [1, 1, 1])
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[
    &IGNORE,
    &DECODE,
    &TOPK,
    &OWNER,
    &TARGETS,
    &STAL_RESCUE,
    &BCE_FWD,
    &BCE_FWD_CW,
    &BCE_BWD,
    &BCE_BWD_CW,
    &BOX,
    &COMBINE,
    &candidates::CANDIDATES,
    &candidates::CANDIDATES_IOU,
    &candidates::DFL_STATS,
];

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(k: usize) -> DetectDesc {
        DetectDesc {
            g: 1,
            k,
            min_box_size: 16.0,
            box_gain: 7.5,
            dfl_gain: 1.5,
            ..DetectDesc::base(1, 100, 2)
        }
    }

    #[test]
    fn classification_kernels_reject_unknown_loss_kinds() {
        for kind in 0..=4 {
            let d = DetectDesc { cls_loss_kind: kind, ..desc(10) };
            assert_eq!(bce_dispatch(&d).is_ok(), kind <= 2, "kind {kind}");
        }
    }

    #[test]
    fn topk_workgroup_fits_workgroup_memory() {
        for (k, storage, want) in
            [(10, 48 * 1024, 128), (10, 16 * 1024, 64), (64, 16 * 1024, 16), (17, 49152, 128)]
        {
            let wg = desc(k).topk_spec(storage).unwrap().get_u32("WG", 0) as usize;
            assert_eq!(wg, want, "k {k}, {storage} bytes");
            assert!(wg * k * 12 + wg * 12 <= storage as usize);
        }
        (1..=MAX_TOPK).for_each(|k| assert!(desc(k).topk_spec(16 * 1024).is_ok(), "k {k}"));
    }

    fn no_dirs(s: &str) -> bool {
        !s.contains("// @if") && !s.contains("// @else") && !s.contains("// @endif")
    }

    #[test]
    fn gen_box_specializes_all_combinations_without_4r_arrays() {
        let base = |r, mode, bk| Spec::new().u32("R", r).u32("K", 10).u32("MODE", mode).u32("BOX_KIND", bk);
        for mode in 0u32..2 {
            for box_kind in 0u32..3 {
                for mask in 0u8..16 {
                    let (nwd, ot, crps, ss) = (mask & 1 != 0, mask & 2 != 0, mask & 4 != 0, mask & 8 != 0);
                    let sp = base(16, mode, box_kind)
                        .bool("HAS_NWD", nwd)
                        .bool("HAS_OT", ot)
                        .bool("HAS_CRPS", crps)
                        .bool("SAFE_SPLIT", ss);
                    let src = gen_box(&sp);
                    assert!(no_dirs(&src) && !src.contains("4u * R>"));
                    assert!(ot || (!src.contains("ot_softplus_split") && !src.contains("ot_sigmoid_split")));
                    assert!((crps || !src.contains("crps_g")) && (ot || crps || !src.contains("p_side")));
                    assert!(box_kind != 1 || ss || !src.contains("rpiou_edge_split"));
                }
            }
            let r2 = gen_box(&base(2, mode, 0).bool("HAS_OT", true));
            assert!(
                no_dirs(&r2)
                    && ["ot_softplus_split", "ot_sigmoid_split", "ot_tmp", "ot_r", "p_side"]
                        .iter()
                        .all(|t| !r2.contains(t))
            );
        }
        let legacy = gen_box(&Spec::new().u32("R", 16).u32("K", 10).u32("MODE", 0));
        assert!(legacy.contains("fn main(") && no_dirs(&legacy));
    }

    #[test]
    fn tal_targets_meta_words_and_wgsl_specialization() {
        let base = DetectDesc { g: 4, k: 10, ..DetectDesc::base(2, 100, 3) };
        assert!(!base.has_gt_weights && base.meta_words() == base.gt_count_offset() + base.b);
        let weighted = DetectDesc { has_gt_weights: true, ..base };
        assert_eq!(weighted.meta_words(), base.meta_words() + base.b * base.g);
        assert_eq!(weighted.gt_weight_offset(), base.meta_words());

        let render = |def: &KernelDef, sp: Spec| crate::pipeline::render(def, &sp);
        let src_plain = render(&TARGETS, Spec::new().u32("K", 10).u32("K2", 0));
        assert!(
            no_dirs(&src_plain)
                && !src_plain.contains("pu(6u)")
                && src_plain.contains("var<workgroup> MM: array<f32, 64>")
                && !src_plain.contains("var<workgroup> MM: array<u32, 64>")
        );
        let src_w = render(&TARGETS, Spec::new().u32("K", 10).u32("K2", 1).bool("HAS_WEIGHTS", true));
        assert!(no_dirs(&src_w) && src_w.contains("META[pu(6u) + gi]"));
        let src_stal = render(&TARGETS, Spec::new().u32("K", 10).u32("K2", 0).bool("HAS_STAL", true));
        assert!(no_dirs(&src_stal) && src_stal.contains("var<workgroup> MM: array<u32, 64>"));
        let topk_plain = render(&TOPK, Spec::new().u32("K", 10).u32("WG", 64));
        assert!(
            no_dirs(&topk_plain)
                && !topk_plain.contains("pf(11u)")
                && !topk_plain.contains("var<workgroup> ND")
        );
        let topk_stal = render(&TOPK, Spec::new().u32("K", 10).u32("WG", 64).bool("HAS_STAL", true));
        assert!(
            no_dirs(&topk_stal)
                && topk_stal.contains("pf(11u)")
                && topk_stal.contains("var<workgroup> ND")
                && !topk_stal.contains("var nd0 = bitcast<f32>(0x7f800000u)")
        );
        let res_plain = render(&STAL_RESCUE, Spec::new().u32("K", 10));
        let res_w = render(&STAL_RESCUE, Spec::new().u32("K", 10).bool("HAS_WEIGHTS", true));
        assert!(
            no_dirs(&res_plain)
                && !res_plain.contains("pu(8u)")
                && res_plain.contains("workgroupUniformLoad(&UFLAG)")
                && !res_plain.contains("bitcast<f32>(0x7f800000u)")
        );
        assert!(no_dirs(&res_w) && res_w.contains("META[pu(8u) + gi]"));
        let stal_desc = DetectDesc { stal_min_px: 16.0, ..desc(10) };
        assert_eq!(stal_desc.stal_min_matches(), 2);
        assert_eq!(DetectDesc { k2: 1, ..stal_desc }.stal_min_matches(), 1);
        assert_eq!(DetectDesc { k: 1, ..stal_desc }.stal_min_matches(), 1);
        assert!(DetectDesc { stal_min_px: -1.0, ..stal_desc }.validate().is_err());
        assert!(DetectDesc { stal_min_px: f32::NAN, ..stal_desc }.validate().is_err());
        let wg_s = stal_desc.topk_spec(16 * 1024).unwrap().get_u32("WG", 0) as usize;
        assert!(wg_s * ((10 + 1) * 12 + 8) <= 16 * 1024);
    }
    /// The weighted classification kernels are the plain ones with one more binding and one more factor.
    #[test]
    fn class_weights_only_add_a_binding_and_a_factor() {
        for (kind, focal, vec4, sg) in
            [(0, false, true, false), (0, true, false, true), (1, true, true, true)]
        {
            let spec = Spec::new().u32("KIND", kind).bool("FOCAL", focal).bool("VEC4", vec4);
            let fwd = spec.clone().subgroups(sg);
            for (plain, weighted) in [
                (gen_bce_fwd(&fwd, false), gen_bce_fwd(&fwd, true)),
                (gen_bce_bwd(&spec, false), gen_bce_bwd(&spec, true)),
            ] {
                assert!(!plain.contains("CW"));
                let kept: Vec<&str> = weighted.lines().filter(|l| !l.contains("> CW: array<f32>")).collect();
                assert_eq!(kept.len() + 1, weighted.lines().count());
                assert_eq!(kept.join("\n").replace("CW[c] * ", ""), plain.trim_end());
            }
        }
    }
}
