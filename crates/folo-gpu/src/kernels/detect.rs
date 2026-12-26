//! Detection kernels: the task-aligned assigner (docs/MODEL.md §7.3) and fused detection loss (§7.4) on raw
//! buffers. [`crate::detect`] wraps them for folo-core tensors.

use super::strided::FN_F16_DECODE;
use super::{check_buf, prod, use_subgroups};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

const COMMON: &str = include_str!("../shaders/detect_common.wgsl");
/// Shared first-maximum selection, for kernels that bind a class tensor named `CLS`.
pub(super) const CLASS_CHOICE: &str = include_str!("../shaders/detect_winner.wgsl");

/// `4 / π²` as the CPU CIoU computes it in f32.
pub(crate) fn v_k() -> f32 {
    4.0 / (std::f32::consts::PI * std::f32::consts::PI)
}

/// Shared WGSL prelude (`V_K`, optional extra declarations, and `detect_common.wgsl`).
pub(crate) fn common_prelude(extra: &str) -> String {
    let vk = v_k();
    format!("const V_K: f32 = {vk:?}f;\n{extra}{COMMON}")
}

fn tree8(a: &str) -> String {
    format!("(({a}[0] + {a}[1]) + ({a}[2] + {a}[3])) + (({a}[4] + {a}[5]) + ({a}[6] + {a}[7]))")
}

fn wg256_reduce(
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
        "{}{shader}\n{wg_decls}\n@compute @workgroup_size(256)\nfn main({head_args}@builtin(local_invocation_index) lid: u32{sg_args}) {{\n{init}{body}}}\n",
        common_prelude("")
    )
}

fn gen_bce_fwd(spec: &Spec) -> String {
    let sg_body = format!(
        "  if (subgroupAny(r.y != 0.0) && lane == 0u) {{ atomicOr(&MISC[0], 1u); }} let r_sg = subgroupAdd(r.x); if (lane == 0u) {{ ACC[min(sgid, 7u)] = r_sg; }} workgroupBarrier();\n\
         \x20 if (lid == 0u) {{ PART[wid.y * pu(2u) + wid.x] = {}; }}\n",
        tree8("ACC")
    );
    let port_body = "  if (r.y != 0.0) { atomicOr(&MISC[0], 1u); } ACC[lid] = r.x; workgroupBarrier();\n\
        \x20 for (var step = 128u; step > 0u; step >>= 1u) { if (lid < step) { ACC[lid] += ACC[lid + step]; } workgroupBarrier(); }\n\
        \x20 if (lid == 0u) { PART[wid.y * pu(2u) + wid.x] = ACC[0]; }\n";
    wg256_reduce(
        include_str!("../shaders/det_bce_fwd.wgsl"),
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
        tree8("S"),
        tree8("NF"),
        tree8("CRPS")
    );
    let port_body = "  S[lid] = t.s; NF[lid] = t.nf; OT[lid] = t.ot; CRPS[lid] = t.crps; workgroupBarrier();\n\
        \x20 for (var step = 128u; step > 0u; step >>= 1u) { if (lid < step) { S[lid] += S[lid + step]; NF[lid] += NF[lid + step]; if (dfl_ot_w > 0.0) { OT[lid] = add_split(OT[lid], OT[lid + step]); } if (dfl_crps_w > 0.0) { CRPS[lid] += CRPS[lid + step]; } } workgroupBarrier(); }\n\
        \x20 if (lid == 0u) { det_combine_finish(S[0], NF[0], OT[0], CRPS[0], dfl_ot_w, dfl_crps_w); }\n";
    wg256_reduce(
        include_str!("../shaders/det_combine.wgsl"),
        spec.is_subgroups(),
        &[("S", "vec4<f32>"), ("NF", "f32"), ("OT", "vec2<f32>"), ("CRPS", "f32")],
        "",
        "  let dfl_ot_w = pf(6u); let dfl_crps_w = pf(7u); let t = det_combine_thread(lid, dfl_ot_w, dfl_crps_w);\n",
        (&sg_body, port_body),
    )
}

macro_rules! detect_kernel {
    ($id:ident, $name:literal, $file:literal, [$($acc:ident),*]) => {
        static $id: KernelDef = KernelDef {
            name: $name,
            storage: &[$(Access::$acc),*],
            source: Source::Generated(|_| format!("{}{}", common_prelude(""), include_str!(concat!("../shaders/", $file)))),
        };
    };
}

fn preprocess_flags(tmpl: &str, eval: impl Fn(&str) -> bool) -> String {
    let mut out = common_prelude("");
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

fn gen_topk(spec: &Spec) -> String {
    let has_stal = spec.get_bool("HAS_STAL");
    preprocess_flags(include_str!("../shaders/tal_topk.wgsl"), |tag| match tag {
        "HAS_STAL" => has_stal,
        other => panic!("tal_topk.wgsl: unknown @if flag `{other}`"),
    })
}

fn gen_targets(spec: &Spec) -> String {
    let (has_weights, has_stal) = (spec.get_bool("HAS_WEIGHTS"), spec.get_bool("HAS_STAL"));
    preprocess_flags(include_str!("../shaders/tal_targets.wgsl"), |tag| match tag {
        "HAS_WEIGHTS" => has_weights,
        "HAS_STAL" => has_stal,
        other => panic!("tal_targets.wgsl: unknown @if flag `{other}`"),
    })
}

fn gen_stal_rescue(spec: &Spec) -> String {
    let has_weights = spec.get_bool("HAS_WEIGHTS");
    preprocess_flags(include_str!("../shaders/tal_stal_rescue.wgsl"), |tag| match tag {
        "HAS_WEIGHTS" => has_weights,
        other => panic!("tal_stal_rescue.wgsl: unknown @if flag `{other}`"),
    })
}

detect_kernel!(DECODE, "tal_decode", "tal_decode.wgsl", [Read, Read, ReadWrite, ReadWrite]);
static TOPK: KernelDef = KernelDef {
    name: "tal_topk",
    storage: &[Access::Read, Access::Read, Access::Read, Access::ReadWrite],
    source: Source::Generated(gen_topk),
};
detect_kernel!(OWNER, "tal_owner", "tal_owner.wgsl", [Read, ReadWrite]);
static TARGETS: KernelDef = KernelDef {
    name: "tal_targets",
    storage: &[Access::Read, Access::Read, Access::Read, Access::ReadWrite, Access::ReadWrite],
    source: Source::Generated(gen_targets),
};
static STAL_RESCUE: KernelDef = KernelDef {
    name: "tal_stal_rescue",
    storage: &[
        Access::Read,
        Access::Read,
        Access::ReadWrite,
        Access::ReadWrite,
        Access::ReadWrite,
        Access::ReadWrite,
        Access::ReadWrite,
    ],
    source: Source::Generated(gen_stal_rescue),
};
static BCE_FWD: KernelDef = KernelDef {
    name: "det_bce_fwd",
    storage: &[Access::Read, Access::Read, Access::ReadWrite, Access::ReadWrite],
    source: Source::Generated(gen_bce_fwd),
};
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
    let tmpl = include_str!("../shaders/det_box.wgsl");
    let mut out = common_prelude("");
    out.reserve(tmpl.len());
    let mut stack: Vec<(bool, bool)> = Vec::new();
    for line in tmpl.lines() {
        let trim = line.trim();
        if let Some(tag) = trim.strip_prefix("// @if ") {
            let parent = stack.last().is_none_or(|&(_, active)| active);
            stack.push((parent, parent && eval(tag.trim())));
        } else if trim == "// @else" {
            let top = stack.last_mut().expect("det_box.wgsl: unmatched @else");
            top.1 = top.0 && !top.1;
        } else if trim == "// @endif" {
            stack.pop().expect("det_box.wgsl: unmatched @endif");
        } else if stack.last().is_none_or(|&(_, active)| active) {
            out.push_str(line);
            out.push('\n');
        }
    }
    assert!(stack.is_empty(), "det_box.wgsl: unclosed @if block");
    out
}

use Access::{Read as R, ReadWrite as RW};
detect_kernel!(BCE_BWD, "det_bce_bwd", "det_bce_bwd.wgsl", [Read, Read, Read, Read, ReadWrite]);
static BOX: KernelDef =
    KernelDef { name: "det_box", storage: &[R, R, R, R, RW, R, R], source: Source::Generated(gen_box) };
static COMBINE: KernelDef =
    KernelDef { name: "det_combine", storage: &[R, R, R, R, RW, RW], source: Source::Generated(gen_combine) };
fn gen_candidates_iou(spec: &Spec) -> String {
    let iou_loader = if spec.get_bool("IOU_F16") {
        format!(
            "{FN_F16_DECODE}\
             fn load_iou_prob(i: u32) -> f32 {{\n\
             \x20   let h = (IOU[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu;\n\
             \x20   let exp = (h >> 10u) & 0x1fu;\n\
             \x20   let mant = h & 0x3ffu;\n\
             \x20   if (exp == 31u) {{\n\
             \x20       if (mant != 0u) {{ return -1.0; }}\n\
             \x20       return select(1.0, 0.0, (h & 0x8000u) != 0u);\n\
             \x20   }}\n\
             \x20   let x = bitcast<f32>(f16tof32_bits(h));\n\
             \x20   if (x >= 88.72284) {{ return 1.0; }}\n\
             \x20   if (x <= -88.72284) {{ return 0.0; }}\n\
             \x20   return sigmoid_f(x);\n\
             }}\n"
        )
    } else {
        "fn load_iou_prob(i: u32) -> f32 {\n\
         \x20   let bits = IOU[i];\n\
         \x20   let am = bits & 0x7fffffffu;\n\
         \x20   if (am > 0x7f800000u) { return -1.0; }\n\
         \x20   if (am == 0x7f800000u) { return select(1.0, 0.0, (bits & 0x80000000u) != 0u); }\n\
         \x20   let x = bitcast<f32>(bits);\n\
         \x20   if (x >= 88.72284) { return 1.0; }\n\
         \x20   if (x <= -88.72284) { return 0.0; }\n\
         \x20   return sigmoid_f(x);\n\
         }\n"
        .to_string()
    };
    format!("{}{}{}", common_prelude(""), include_str!("../shaders/det_candidates_iou.wgsl"), iou_loader)
}

static CANDIDATES: KernelDef = KernelDef {
    name: "det_candidates",
    storage: &[R, RW],
    source: Source::Static(include_str!("../shaders/det_candidates.wgsl")),
};
static CANDIDATES_IOU: KernelDef = KernelDef {
    name: "det_candidates_iou",
    storage: &[R, R, RW],
    source: Source::Generated(gen_candidates_iou),
};
detect_kernel!(DFL_STATS, "det_dfl_stats", "dfl_stats.wgsl", [Read, ReadWrite]);

/// Largest `reg_max` (DFL bins per side) the loss kernels take.
pub const MAX_REG_MAX: usize = 32;
/// Largest `topk` the assigner kernels take.
pub const MAX_TOPK: usize = 64;
/// Anchors per BCE workgroup (4 per thread).
const BCE_CHUNK: usize = 1024;
/// Words per record of [`multi_label_candidates`]: `(anchor, class, score bits)`.
pub const CANDIDATE_RECORD_WORDS: usize = 3;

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
        self.b * self.nc * self.a.div_ceil(BCE_CHUNK)
    }

    /// Guaranteed minimum anchor matches per STAL-eligible small target (`2` for `o2m`, `1` for `o2o`).
    pub(crate) fn stal_min_matches(&self) -> usize {
        let cap = if self.k2 > 0 { self.k2.min(2) } else { 2 };
        self.k.min(cap)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if !(1..=MAX_TOPK).contains(&self.k) {
            return Err(shape_err(format!("detect: topk {} must be in 1..={MAX_TOPK}", self.k)));
        }
        if !(2..=MAX_REG_MAX).contains(&self.reg_max) {
            return Err(shape_err(format!("detect: reg_max {} must be in 2..={MAX_REG_MAX}", self.reg_max)));
        }
        if !(self.stal_min_px.is_finite() && self.stal_min_px >= 0.0) {
            return Err(shape_err(format!(
                "detect: stal_min_px {} must be finite and >= 0",
                self.stal_min_px
            )));
        }
        let ov = || shape_err("detect: problem size overflow");
        let mul = |ds: &[usize]| prod(ds).map_err(|_| ov());
        let b_nc = mul(&[self.b, self.nc])?;
        if self.g > 65535 || self.b > 65535 || b_nc > 65535 {
            return Err(shape_err(format!(
                "detect: {} images x {} gts x {} classes exceed one dispatch",
                self.b, self.g, self.nc
            )));
        }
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
        if words >= u32::MAX as usize / 4 {
            return Err(shape_err("detect: problem too large for 32-bit indexing"));
        }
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
        Ok(if has_stal { spec.bool("HAS_STAL", true) } else { spec })
    }
}

fn push_uz(mut p: Params, vs: &[usize]) -> Result<Params> {
    for &v in vs {
        p = p.uz(v)?;
    }
    Ok(p)
}

fn push_f(p: Params, vs: &[f32]) -> Params {
    vs.iter().copied().fold(p, Params::f)
}

fn cls_loss_params(p: Params, d: &DetectDesc) -> Result<Params> {
    Ok(p.uz(d.b * d.a)?.f(d.mal_gamma).u(d.cls_loss_kind).f(d.cls_param0).f(d.cls_param1))
}

/// Workgroup storage (bytes) used by `tal_stal_rescue` (`SD`, `SA`, `SW`, `CANDS[8]`, `UFLAG`).
pub const STAL_RESCUE_WORKGROUP_STORAGE: usize = (256 * 3 + 8 + 1) * 4;

/// The assigner: decode, top-k per gt, conflict resolution, soft targets, and optional STAL rescue.
/// `own`, `dense` and `misc` must be zeroed by the caller; `gt_info` (`B · G` u32) is required when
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
    let k = ctx.kernel(&DECODE, Spec::new().u32("R", d.reg_max as u32))?;
    ctx.dispatch(
        &k,
        &[box_raw, meta, pd, misc],
        &Params::new().uz(ba)?.uz(d.a)?,
        ctx.grid_1d(ba as u64, 256)?,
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
        if (ctx.caps().max_workgroup_storage as usize) < STAL_RESCUE_WORKGROUP_STORAGE {
            return Err(shape_err(format!(
                "detect: tal_stal_rescue requires {STAL_RESCUE_WORKGROUP_STORAGE} bytes of workgroup memory, device has {}",
                ctx.caps().max_workgroup_storage
            )));
        }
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

/// Σ classification partial sums into `part` ([`DetectDesc::bce_partials`] floats).
pub fn bce_forward(
    ctx: &GpuContext,
    d: &DetectDesc,
    cls_raw: &wgpu::Buffer,
    dense: &wgpu::Buffer,
    part: &wgpu::Buffer,
    misc: &wgpu::Buffer,
) -> Result<()> {
    let chunks = d.a.div_ceil(BCE_CHUNK);
    let k = ctx.kernel(&BCE_FWD, Spec::new().subgroups(use_subgroups(ctx)))?;
    let p = cls_loss_params(Params::new().uz(d.a)?.uz(d.nc)?.uz(chunks)?, d)?;
    ctx.dispatch(&k, &[cls_raw, dense, part, misc], &p, [chunks as u32, (d.b * d.nc) as u32, 1])
}

/// The gradient of the total with respect to `cls_raw` into `dcls` (`[B, NC, A]`).
#[allow(clippy::too_many_arguments)]
pub fn bce_backward(
    ctx: &GpuContext,
    d: &DetectDesc,
    cls_raw: &wgpu::Buffer,
    dense: &wgpu::Buffer,
    stats: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    dcls: &wgpu::Buffer,
) -> Result<()> {
    let n = d.b * d.nc * d.a;
    let k = ctx.kernel(&BCE_BWD, Spec::new())?;
    let p = cls_loss_params(Params::new().uz(d.a)?.uz(d.nc)?.uz(n)?, d)?;
    ctx.dispatch(&k, &[cls_raw, dense, stats, grad, dcls], &p, ctx.grid_1d(n as u64, 256)?)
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
/// gradients into `out` (zeroed by the caller).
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
    let k = ctx.kernel(
        &BOX,
        Spec::new()
            .u32("R", d.reg_max as u32)
            .u32("K", d.k as u32)
            .u32("MODE", backward as u32)
            .u32("BOX_KIND", d.box_loss_kind)
            .bool("HAS_NWD", d.box_nwd_weight > 0.0)
            .bool("HAS_OT", d.dfl_ot_weight > 0.0 && d.reg_max > 2)
            .bool("HAS_CRPS", d.dfl_crps_weight > 0.0)
            .bool("SAFE_SPLIT", box_needs_safe_split(d)),
    )?;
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
    ctx.dispatch(&k, &[box_raw, meta, pick, slot, out, stats, grad], &p, ctx.grid_1d(d.slots() as u64, 64)?)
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

/// Fused single-pass per-anchor DFL statistics: `box_raw [B, 4·rm, A]` → `out [B, ch, A]`.
#[allow(clippy::too_many_arguments)]
pub fn dfl_stats(
    ctx: &GpuContext,
    box_raw: &wgpu::Buffer,
    out: &wgpu::Buffer,
    batch: usize,
    anchors: usize,
    rm: usize,
    want_moments: bool,
    want_ent: bool,
    dtype: DType,
) -> Result<()> {
    check_dtype(ctx, dtype, "dfl_stats")?;
    if anchors == 0 || rm == 0 || rm > MAX_REG_MAX || !(want_moments || want_ent) {
        return Err(shape_err("dfl_stats: invalid reg_max, anchors, or flags"));
    }
    let ch = (if want_moments { 8 } else { 0 }) + usize::from(want_ent);
    let ov = || shape_err("dfl_stats: too large");
    let ba = prod(&[batch, anchors]).map_err(|_| ov())?;
    let (in_e, out_e) = (prod(&[ba, 4 * rm]).map_err(|_| ov())?, prod(&[ba, ch]).map_err(|_| ov())?);
    if in_e.max(out_e) > u32::MAX as usize {
        return Err(ov());
    }
    check_buf(box_raw, in_e, dtype, "dfl_stats box_raw")?;
    check_buf(out, out_e, DType::F32, "dfl_stats output")?;
    if batch == 0 {
        return Ok(());
    }
    let spec = Spec::new()
        .f16(dtype == DType::F16)
        .u32("R", rm as u32)
        .bool("MOMENTS", want_moments)
        .bool("ENT", want_ent);
    let k = ctx.kernel(&DFL_STATS, spec)?;
    ctx.dispatch(&k, &[box_raw, out], &Params::new().uz(ba)?.uz(anchors)?, ctx.grid_1d(ba as u64, 256)?)
}

/// Words of one image's region in the output of [`multi_label_candidates`]: a count, then `cap` records.
pub fn candidate_region_words(cap: usize) -> usize {
    1 + CANDIDATE_RECORD_WORDS * cap
}

/// Multi-label candidates of decoded detections (`decoded [B, 4 + nc, A]` → `out u32 [B, 1 + 3·cap]`).
/// Clears `out` first.
#[allow(clippy::too_many_arguments)]
pub fn multi_label_candidates(
    ctx: &GpuContext,
    decoded: &wgpu::Buffer,
    out: &wgpu::Buffer,
    batch: usize,
    anchors: usize,
    nc: usize,
    cap: usize,
    conf: f32,
) -> Result<()> {
    if anchors == 0 || nc == 0 || cap == 0 {
        return Err(shape_err("multi_label_candidates: empty head or capacity"));
    }
    let ov = || shape_err("multi_label_candidates: too large");
    let ba = prod(&[batch, anchors]).map_err(|_| ov())?;
    let dec = prod(&[ba, 4 + nc]).map_err(|_| ov())?;
    let words = prod(&[batch, candidate_region_words(cap)]).map_err(|_| ov())?;
    if dec.max(words) > u32::MAX as usize {
        return Err(ov());
    }
    check_buf(decoded, dec, DType::F32, "candidates decoded")?;
    check_buf(out, words, DType::F32, "candidates output")?;
    if batch == 0 {
        return Ok(());
    }
    ctx.clear(out, 4 * words as u64);
    let k = ctx.kernel(&CANDIDATES, Spec::new())?;
    let p = Params::new().uz(ba)?.uz(anchors)?.uz(nc)?.uz(cap)?.f(conf);
    ctx.dispatch(&k, &[decoded, out], &p, ctx.grid_1d(ba as u64, 256)?)
}

/// Multi-label candidates with IoU-quality screening (`decoded_ca [B, 4 + nc, A]` f32 + `iou_raw [B, 1, A]`
/// f32 or packed f16 → `out u32 [B, 1 + 3·cap]`). Emits `(anchor, class, raw_cls bits)` for pairs passing
/// `sqrt(clamp(raw_cls, 0, 1) * sigmoid(iou)) > conf_guard`; works without `shader-f16`; clears `out` first.
#[allow(clippy::too_many_arguments)]
pub fn multi_label_candidates_iou(
    ctx: &GpuContext,
    decoded_ca: &wgpu::Buffer,
    iou_raw: &wgpu::Buffer,
    out: &wgpu::Buffer,
    batch: usize,
    anchors: usize,
    nc: usize,
    cap: usize,
    conf_guard: f32,
    iou_dtype: DType,
) -> Result<()> {
    if !matches!(iou_dtype, DType::F32 | DType::F16) {
        return Err(GpuError::DType { op: "multi_label_candidates_iou", dtype: iou_dtype });
    }
    if anchors == 0 || nc == 0 || cap == 0 {
        return Err(shape_err("multi_label_candidates_iou: empty head or capacity"));
    }
    let ov = || shape_err("multi_label_candidates_iou: too large");
    let ba = prod(&[batch, anchors]).map_err(|_| ov())?;
    let dec = prod(&[ba, 4 + nc]).map_err(|_| ov())?;
    let words = prod(&[batch, candidate_region_words(cap)]).map_err(|_| ov())?;
    if dec.max(words) > u32::MAX as usize {
        return Err(ov());
    }
    check_buf(decoded_ca, dec, DType::F32, "candidates_iou decoded_ca")?;
    let iou_words = if iou_dtype == DType::F16 { ba.div_ceil(2) } else { ba };
    check_buf(iou_raw, iou_words, DType::F32, "candidates_iou iou_raw")?;
    check_buf(out, words, DType::F32, "candidates_iou output")?;
    if batch == 0 {
        return Ok(());
    }
    ctx.clear(out, 4 * words as u64);
    let k = ctx.kernel(&CANDIDATES_IOU, Spec::new().bool("IOU_F16", iou_dtype == DType::F16))?;
    let p = Params::new().uz(ba)?.uz(anchors)?.uz(nc)?.uz(cap)?.f(conf_guard);
    ctx.dispatch(&k, &[decoded_ca, iou_raw, out], &p, ctx.grid_1d(ba as u64, 256)?)
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[
    &DECODE,
    &TOPK,
    &OWNER,
    &TARGETS,
    &STAL_RESCUE,
    &BCE_FWD,
    &BCE_BWD,
    &BOX,
    &COMBINE,
    &CANDIDATES,
    &CANDIDATES_IOU,
    &DFL_STATS,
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

    #[test]
    fn gen_box_specializes_all_combinations_without_4r_arrays() {
        let no_dirs = |s: &str| !s.contains("// @if") && !s.contains("// @else") && !s.contains("// @endif");
        let base = |r, mode, bk| Spec::new().u32("R", r).u32("K", 10).u32("MODE", mode).u32("BOX_KIND", bk);
        for mode in 0u32..2 {
            for box_kind in 0u32..3 {
                for mask in 0u8..16 {
                    let (nwd, ot, crps, ss) = (mask & 1 != 0, mask & 2 != 0, mask & 4 != 0, mask & 8 != 0);
                    let src = gen_box(
                        &base(16, mode, box_kind)
                            .bool("HAS_NWD", nwd)
                            .bool("HAS_OT", ot)
                            .bool("HAS_CRPS", crps)
                            .bool("SAFE_SPLIT", ss),
                    );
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
        assert!(!base.has_gt_weights);
        assert_eq!(base.meta_words(), base.gt_count_offset() + base.b);
        let weighted = DetectDesc { has_gt_weights: true, ..base };
        assert_eq!(weighted.meta_words(), base.meta_words() + base.b * base.g);
        assert_eq!(weighted.gt_weight_offset(), base.meta_words());

        let src_plain = gen_targets(&Spec::new().u32("K", 10).u32("K2", 0));
        assert!(
            !src_plain.contains("// @if")
                && !src_plain.contains("// @else")
                && !src_plain.contains("// @endif")
                && !src_plain.contains("pu(6u)")
                && src_plain.contains("var<workgroup> MM: array<f32, 64>")
                && !src_plain.contains("var<workgroup> MM: array<u32, 64>")
        );
        let src_w = gen_targets(&Spec::new().u32("K", 10).u32("K2", 1).bool("HAS_WEIGHTS", true));
        assert!(
            !src_w.contains("// @if")
                && !src_w.contains("// @else")
                && !src_w.contains("// @endif")
                && src_w.contains("META[pu(6u) + gi]")
        );
        let src_stal = gen_targets(&Spec::new().u32("K", 10).u32("K2", 0).bool("HAS_STAL", true));
        assert!(
            !src_stal.contains("// @if")
                && !src_stal.contains("// @else")
                && !src_stal.contains("// @endif")
                && src_stal.contains("var<workgroup> MM: array<u32, 64>")
        );
        let topk_plain = gen_topk(&Spec::new().u32("K", 10).u32("WG", 64));
        assert!(
            !topk_plain.contains("// @if")
                && !topk_plain.contains("// @endif")
                && !topk_plain.contains("pf(11u)")
                && !topk_plain.contains("var<workgroup> ND")
        );
        let topk_stal = gen_topk(&Spec::new().u32("K", 10).u32("WG", 64).bool("HAS_STAL", true));
        assert!(
            !topk_stal.contains("// @if")
                && !topk_stal.contains("// @endif")
                && topk_stal.contains("pf(11u)")
                && topk_stal.contains("var<workgroup> ND")
        );
        let res_plain = gen_stal_rescue(&Spec::new().u32("K", 10));
        let res_w = gen_stal_rescue(&Spec::new().u32("K", 10).bool("HAS_WEIGHTS", true));
        assert!(
            !res_plain.contains("// @if")
                && !res_plain.contains("pu(8u)")
                && res_plain.contains("workgroupUniformLoad(&UFLAG)")
                && !res_plain.contains("bitcast<f32>(0x7f800000u)")
        );
        assert!(!res_w.contains("// @if") && res_w.contains("META[pu(8u) + gi]"));
        assert!(!topk_stal.contains("var nd0 = bitcast<f32>(0x7f800000u)"));
        let stal_desc = DetectDesc { stal_min_px: 16.0, ..desc(10) };
        assert_eq!(stal_desc.stal_min_matches(), 2);
        assert_eq!(DetectDesc { k2: 1, ..stal_desc }.stal_min_matches(), 1);
        assert_eq!(DetectDesc { k: 1, ..stal_desc }.stal_min_matches(), 1);
        assert!(DetectDesc { stal_min_px: -1.0, ..stal_desc }.validate().is_err());
        assert!(DetectDesc { stal_min_px: f32::NAN, ..stal_desc }.validate().is_err());
        let wg_s = stal_desc.topk_spec(16 * 1024).unwrap().get_u32("WG", 0) as usize;
        assert!(wg_s * ((10 + 1) * 12 + 8) <= 16 * 1024);
    }
}
