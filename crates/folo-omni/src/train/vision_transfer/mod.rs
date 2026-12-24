//! Warm-start perception transfer from standalone `folo-vision` (`folo.task = "detect"`)
//! checkpoints/weights (`FoloModel` v1 and `FoloV2Model` v2, both unfused BatchNorm and
//! already-fused `Conv2d`) into [`FoloOmniModel`]'s `encoder.*`, `neck.*`, and (for v2
//! `LazyAlignHead`) `detect_head.*` convolutions.
//!
//! - Prefers `ema.*` tensors when present in a checkpoint (never mixing EMA conv weights with
//!   live BatchNorm buffers).
//! - Folds every `BatchNorm2d` `(weight, bias, running_mean, running_var)` (and unfused v2
//!   `WsQARepConv3x3` multi-branch kernels) in `F32` using the source file's `bn_eps`.
//! - Maps shape-compatible `Conv2d` weights 1-to-1 strictly within matching subsystems AND
//!   matching pyramid stages/strides (`backbone.* -> encoder.*`, `neck.* -> neck.*`), never
//!   copying stride-2 `backbone.stem` into stride-1 `encoder.stem_conv` or cross-stage blocks
//!   into different strides.
//! - Transfers shape-compatible `FoloV2Model::LazyAlignHead` (`head.*`, `o2m` branch) convolutions
//!   and output projections into `OmniDetectHead` (`detect_head.*` P3–P5 levels; optional P2 layers
//!   stay untouched) via [`head`], enforcing matching effective strides (skipping latent-space
//!   models), matching `dfl_margin` for `box.*.out` and `box.*.iou_out`, and matching ordered class
//!   names for `cls.*.out`.
//! - Transfers direct `Conv2d` biases (e.g. `GnResBlock.conv1/conv2` and head `out`/`iou_out`) while
//!   intentionally leaving `ConvGnSilu` `GroupNorm` `{weight, bias}` untouched so folded BN bias
//!   (`beta - k * running_mean`) never double-subtracts the running mean after GroupNorm centering.
//! - Stages and validates every tensor for finiteness BEFORE mutating `model`, returning
//!   [`OmniError::Invalid`] on zero matches or corrupt/non-finite weights (zero partial updates).

mod head;
mod stage;

use std::collections::HashMap;

use folo_core::{DType, Tensor, no_grad};
use folo_nn::io::{FoloFile, Namespace};
use folo_nn::{BN_EPS, Module};

pub(super) use self::stage::commit_staged_tensors;
use self::stage::{check_tensor_finite, materialize_source_conv, prepare_staged_tensor};
use super::checkpoint::TransferReport;
use crate::error::{OmniError, Result, ensure_omni};
use crate::model::FoloOmniModel;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Subsystem {
    Backbone,
    Neck,
    Head,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum PyramidStage {
    /// Stride 1 (`encoder.stem_conv`, `encoder.stem_res`).
    S1,
    /// Stride 2 (`backbone.stem`, `encoder.down1`, `encoder.stage1`).
    S2,
    /// Stride 4 (`backbone.down2/stage2`, `encoder.down2/stage2`).
    S4,
    /// Stride 8 (`backbone.down3/stage3`, `encoder.down3/stage3`, `neck.p2_proj`, `neck.out3*`).
    S8,
    /// Stride 16 (`backbone.down4/stage4`, `encoder.down4/stage4`, `neck.td4*`, `neck.down3`, `neck.out4*`).
    S16,
    /// Stride 32 (`backbone.down5/stage5/sppf`, `encoder.down5/stage5/sppf`, `neck.down4`, `neck.out5*`).
    S32,
    /// Unclassified stage (never matched in Pass 2/3).
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ConvRole {
    Stem,
    Down,
    SppfCv1,
    SppfCv2,
    P2Proj,
    Spatial3x3,
    Pointwise1x1,
    Other,
}

pub(super) enum SrcConvKind {
    /// Fused or bias-only `Conv2d` (`*.conv.weight` or `*.weight` + optional bias).
    Conv { conv_w: String, conv_b: Option<String> },
    /// Unfused `ConvBnAct` (`*.conv.weight`, optional `*.conv.bias`, and `*.bn.{weight,bias,running_mean,running_var}`).
    ConvBn {
        conv_w: String,
        conv_b: Option<String>,
        bn_w: String,
        bn_b: String,
        bn_rm: String,
        bn_rv: String,
    },
    /// Unfused FOLO v2 `WsQARepConv3x3` (`w3x3 + w1x3 + w3x1 + w1x1 + optional gamma_id` + post-BN).
    WsQARepBn {
        w3x3: String,
        w1x3: String,
        w3x1: String,
        w1x1: String,
        gamma_id: Option<String>,
        bn_w: String,
        bn_b: String,
        bn_rm: String,
        bn_rv: String,
    },
}

pub(super) struct SrcConvMeta {
    pub(super) subsystem: Subsystem,
    pub(super) stage: PyramidStage,
    pub(super) module_prefix: String,
    pub(super) shape: [usize; 4],
    pub(super) role: ConvRole,
    pub(super) kind: SrcConvKind,
}

pub(super) struct DstConv {
    pub(super) subsystem: Subsystem,
    pub(super) stage: PyramidStage,
    pub(super) block_prefix: String,
    pub(super) weight_name: String,
    pub(super) bias_name: Option<String>,
    pub(super) shape: [usize; 4],
    pub(super) role: ConvRole,
    pub(super) weight_dtype: DType,
    pub(super) bias_dtype: Option<DType>,
}

/// Transfer shape-compatible `Conv2d` weights (and folded BN biases) from a standalone `folo-vision`
/// (`folo.task = "detect"`) `.folo` file into `model.encoder.*`, `model.neck.*`, and (for v2
/// `LazyAlignHead`) `model.detect_head.*` atomically.
pub(super) fn transfer_from_vision_detector(
    model: &FoloOmniModel,
    file: &FoloFile,
) -> Result<TransferReport> {
    let source_task = file.task().to_string();
    let detect_meta = file.as_detect_metadata();
    let bn_eps = detect_meta.map_or(BN_EPS, |m| m.config.bn_eps);
    let is_fused = detect_meta.map(|m| m.fused);
    let is_v2 = detect_meta.is_some_and(|m| m.config.is_v2());
    ensure_omni!(
        bn_eps.is_finite() && bn_eps > 0.0,
        "transfer_from_world_or_vision: invalid folo-vision bn_eps {bn_eps}"
    );

    let by_logical = collect_source_namespace(file);
    let mut src_convs = discover_source_convs(file, &by_logical, is_fused)?;

    let all_tensors = model.named_tensors();
    let tensor_by_name: HashMap<String, Tensor> =
        all_tensors.iter().map(|nt| (nt.name.clone(), nt.tensor.clone())).collect();
    let mut dst_convs = discover_dst_convs(&all_tensors, &tensor_by_name)?;

    let mut matches = match_convs(&dst_convs, &src_convs);

    if is_v2 && let Some(dmeta) = detect_meta {
        let mcfg = model.config();
        let expected_strides = mcfg.p3_to_p5_strides();
        let strides_match = (!mcfg.latent_space || mcfg.pixel_perception)
            && dmeta.config.strides.as_slice() == expected_strides;
        if strides_match {
            let allow_box_out = dmeta.config.dfl_margin == mcfg.dfl_margin;
            let allow_cls_out = if !dmeta.classes.is_empty() && !mcfg.class_names.is_empty() {
                dmeta.classes == mcfg.class_names
            } else {
                true
            };
            let src_offset = src_convs.len();
            let dst_offset = dst_convs.len();
            let head_srcs = head::discover_head_source_convs(file, &by_logical, is_fused)?;
            let head_dsts = head::discover_head_dst_convs(&all_tensors, &tensor_by_name);
            let head_matches = head::match_head_convs(&head_dsts, &head_srcs, allow_box_out, allow_cls_out);
            src_convs.extend(head_srcs);
            dst_convs.extend(head_dsts);
            matches.extend(head_matches.into_iter().map(|(di, si)| (dst_offset + di, src_offset + si)));
        }
    }

    ensure_omni!(
        !matches.is_empty(),
        "transfer_from_world_or_vision: zero compatible Conv2d tensors matched from folo-vision `.folo` file (source task `{source_task}`)"
    );

    // Stage and validate EVERY matched tensor BEFORE mutating any tensor on `model`.
    let _ng = no_grad();
    let mut staged: HashMap<String, Tensor> = HashMap::with_capacity(matches.len() * 2);
    for (dst_idx, src_idx) in matches {
        let dst = &dst_convs[dst_idx];
        let src = &src_convs[src_idx];
        let (w_f32, b_f32) = materialize_source_conv(file, &src.kind, bn_eps, &src.module_prefix)?;
        ensure_omni!(
            w_f32.dims() == dst.shape,
            "transfer_from_world_or_vision: folded weight shape {:?} for `{}` != target `{}` shape {:?}",
            w_f32.dims(),
            src.module_prefix,
            dst.weight_name,
            dst.shape
        );

        let dst_w_tensor = &tensor_by_name[&dst.weight_name];
        let w_ready = prepare_staged_tensor(
            w_f32,
            dst.weight_dtype,
            dst_w_tensor.device(),
            &src.module_prefix,
            &dst.weight_name,
        )?;
        staged.insert(dst.weight_name.clone(), w_ready);

        if let Some(ref b_t) = b_f32 {
            check_tensor_finite(b_t, &src.module_prefix, "folded bias")?;
        }
        if let (Some(bias_name), Some(bias_dt), Some(b_t)) = (&dst.bias_name, dst.bias_dtype, b_f32) {
            ensure_omni!(
                b_t.dims() == [dst.shape[0]],
                "transfer_from_world_or_vision: folded bias shape {:?} for `{}` != target `{}` shape [{}]",
                b_t.dims(),
                src.module_prefix,
                bias_name,
                dst.shape[0]
            );
            let dst_b_tensor = &tensor_by_name[bias_name];
            let b_ready =
                prepare_staged_tensor(b_t, bias_dt, dst_b_tensor.device(), &src.module_prefix, bias_name)?;
            staged.insert(bias_name.clone(), b_ready);
        }
    }

    ensure_omni!(
        !staged.is_empty(),
        "transfer_from_world_or_vision: zero compatible tensors staged from `.folo` file (source task `{source_task}`)"
    );

    let mut commit_plan = Vec::with_capacity(staged.len());
    let mut skipped_names = Vec::with_capacity(all_tensors.len().saturating_sub(staged.len()));
    for nt in all_tensors {
        if let Some(src_t) = staged.remove(&nt.name) {
            commit_plan.push((nt.name, nt.tensor, src_t));
        } else {
            skipped_names.push(nt.name);
        }
    }

    let loaded_names = commit_staged_tensors(commit_plan)?;
    Ok(build_transfer_report(source_task, loaded_names, skipped_names))
}

/// Minimum destination tensor coverage ratio before warm-start transfer emits a warning.
pub(super) const LOW_TRANSFER_COVERAGE_THRESHOLD: f64 = 0.25;

/// Assemble a [`TransferReport`] and populate `low_coverage_warning` whenever matched tensor
/// coverage falls below 25% so callers (CLI, server, examples) can surface it cleanly without
/// unsolicited library `stderr` output.
pub(super) fn build_transfer_report(
    source_task: String,
    loaded_names: Vec<String>,
    skipped_names: Vec<String>,
) -> TransferReport {
    let loaded = loaded_names.len();
    let total = loaded + skipped_names.len();
    let low_coverage_warning = if total > 0
        && (loaded as f64 / total as f64) < LOW_TRANSFER_COVERAGE_THRESHOLD
    {
        let pct = (loaded as f64 / total as f64) * 100.0;
        let msg = if source_task == "detect" {
            format!(
                "low warm-start transfer coverage from `{source_task}` checkpoint: only {loaded}/{total} ({pct:.1}%) FoloOmniModel tensors matched (< 25%). Standalone `folo-vision` detectors use BatchNorm2d + v1/v2 channel widths whereas `FoloOmniModel` uses pure GroupNorm + Omni dynamics/bridges, so most tensors remain randomly initialized."
            )
        } else {
            format!(
                "low warm-start transfer coverage from `{source_task}` checkpoint: only {loaded}/{total} ({pct:.1}%) FoloOmniModel tensors matched (< 25%); verify scale, context_len, latent_channels, or BatchNorm vs GroupNorm architecture compatibility."
            )
        };
        Some(msg)
    } else {
        None
    };
    TransferReport { source_task, loaded, loaded_names, skipped_names, low_coverage_warning }
}

/// Build `logical_name -> file_tensor_key` preferring `ema.*` when present in `file`.
fn collect_source_namespace(file: &FoloFile) -> HashMap<String, String> {
    let mut map = HashMap::new();
    if file.has_ema() {
        for name in file.names(Namespace::Ema) {
            if let Some(logical) = name.strip_prefix("ema.")
                && !logical.starts_with("__")
            {
                map.insert(logical.to_string(), name.to_string());
            }
        }
    } else {
        for name in file.names(Namespace::Model) {
            map.insert(name.to_string(), name.to_string());
        }
    }
    map
}

fn is_excluded_vision_prefix(prefix: &str) -> bool {
    // Skip v1 C2PSA (attention + FFN projections), v2 HyperContext projections, and v2 FullPAD head
    // FiLM gates — only spatial backbone/neck feature convolutions transfer.
    prefix.starts_with("backbone.psa.")
        || prefix.contains(".attn.")
        || prefix.starts_with("backbone.hyper.")
        || prefix.starts_with("neck.pad_")
}

pub(super) fn strip_unfused_vision_suffix(logical: &str) -> Option<&str> {
    for suffix in [
        ".w3x3",
        ".w1x3",
        ".w3x1",
        ".w1x1",
        ".gamma_id",
        ".bn.weight",
        ".bn.bias",
        ".bn.running_mean",
        ".bn.running_var",
    ] {
        if let Some(prefix) = logical.strip_suffix(suffix) {
            return Some(prefix);
        }
    }
    None
}

pub(super) fn parse_4d_shape(file: &FoloFile, key: &str) -> Option<[usize; 4]> {
    let info = file.info(key)?;
    if info.shape.len() == 4 {
        Some([info.shape[0], info.shape[1], info.shape[2], info.shape[3]])
    } else {
        None
    }
}

pub(super) fn verify_1d_shape(file: &FoloFile, key: &str, want: usize, what: &str) -> Result<()> {
    verify_exact_shape(file, key, &[want], what)
}

pub(super) fn verify_exact_shape(file: &FoloFile, key: &str, want: &[usize], what: &str) -> Result<()> {
    let info = file.info(key).ok_or_else(|| {
        OmniError::Invalid(format!("transfer_from_world_or_vision: missing {what} tensor `{key}`"))
    })?;
    ensure_omni!(
        info.shape.as_slice() == want,
        "transfer_from_world_or_vision: {what} tensor `{key}` has shape {:?}, expected {want:?}",
        info.shape
    );
    Ok(())
}

/// Resolve the destination bias target for a conv at `conv_prefix`:
/// - Direct `Conv2d` bias (`{conv_prefix}.bias`) when present (e.g. `GnResBlock.conv1/conv2` or
///   head `out`/`iou_out`).
/// - Deliberately skips `ConvGnSilu.norm.bias` (`GroupNorm` beta): folded BN bias
///   `beta_bn - k * running_mean` would otherwise double-subtract the running mean after GroupNorm
///   centers the post-conv activations.
pub(super) fn resolve_dst_bias(
    conv_prefix: &str,
    _block_prefix: &str,
    cout: usize,
    tensor_by_name: &HashMap<String, Tensor>,
) -> (Option<String>, Option<DType>) {
    let direct = format!("{conv_prefix}.bias");
    if let Some(bt) = tensor_by_name.get(&direct)
        && bt.dims() == [cout]
    {
        return (Some(direct), Some(bt.dtype()));
    }
    (None, None)
}

pub(super) fn parse_conv_bn_kind(
    file: &FoloFile,
    by_logical: &HashMap<String, String>,
    module_prefix: &str,
    conv_w: &str,
    cout: usize,
    is_fused: Option<bool>,
) -> Result<SrcConvKind> {
    let conv_b = by_logical.get(&format!("{module_prefix}.conv.bias")).cloned();
    if let Some(ref bk) = conv_b {
        verify_1d_shape(file, bk, cout, "conv bias")?;
    }
    let bn_keys = [
        by_logical.get(&format!("{module_prefix}.bn.weight")).cloned(),
        by_logical.get(&format!("{module_prefix}.bn.bias")).cloned(),
        by_logical.get(&format!("{module_prefix}.bn.running_mean")).cloned(),
        by_logical.get(&format!("{module_prefix}.bn.running_var")).cloned(),
    ];
    let bn_present = bn_keys.iter().filter(|k| k.is_some()).count();
    match bn_present {
        0 => {
            if is_fused == Some(false) {
                return Err(OmniError::Invalid(format!(
                    "transfer_from_world_or_vision: unfused folo-vision layer `{module_prefix}` is missing BatchNorm tensors (found 0 of 4)"
                )));
            }
            Ok(SrcConvKind::Conv { conv_w: conv_w.to_string(), conv_b })
        }
        4 => {
            let [Some(bn_w), Some(bn_b), Some(bn_rm), Some(bn_rv)] = bn_keys else {
                unreachable!("checked count == 4");
            };
            verify_1d_shape(file, &bn_w, cout, "bn.weight")?;
            verify_1d_shape(file, &bn_b, cout, "bn.bias")?;
            verify_1d_shape(file, &bn_rm, cout, "bn.running_mean")?;
            verify_1d_shape(file, &bn_rv, cout, "bn.running_var")?;
            Ok(SrcConvKind::ConvBn { conv_w: conv_w.to_string(), conv_b, bn_w, bn_b, bn_rm, bn_rv })
        }
        _ => Err(OmniError::Invalid(format!(
            "transfer_from_world_or_vision: incomplete BatchNorm tensors for `{module_prefix}` (found {bn_present} of 4)"
        ))),
    }
}

pub(super) fn parse_ws_qarep_kind(
    file: &FoloFile,
    by_logical: &HashMap<String, String>,
    module_prefix: &str,
    w3x3: &str,
) -> Result<([usize; 4], SrcConvKind)> {
    let Some(shape) = parse_4d_shape(file, w3x3) else {
        let got = file.info(w3x3).map(|i| i.shape.clone()).unwrap_or_default();
        return Err(OmniError::Invalid(format!(
            "transfer_from_world_or_vision: WsQARepConv3x3 `{module_prefix}.w3x3` has shape {got:?}, expected rank-4 [Cout, Cin, 3, 3]"
        )));
    };
    let [cout, cin, kh, kw] = shape;
    if kh != 3 || kw != 3 {
        return Err(OmniError::Invalid(format!(
            "transfer_from_world_or_vision: WsQARepConv3x3 `{module_prefix}.w3x3` has spatial dims ({kh}, {kw}), expected (3, 3)"
        )));
    }
    let get_req = |suffix: &str| -> Result<String> {
        by_logical.get(&format!("{module_prefix}.{suffix}")).cloned().ok_or_else(|| {
            OmniError::Invalid(format!(
                "transfer_from_world_or_vision: WsQARepConv3x3 `{module_prefix}` is missing `{suffix}`"
            ))
        })
    };
    let w1x3 = get_req("w1x3")?;
    let w3x1 = get_req("w3x1")?;
    let w1x1 = get_req("w1x1")?;
    let bn_w = get_req("bn.weight")?;
    let bn_b = get_req("bn.bias")?;
    let bn_rm = get_req("bn.running_mean")?;
    let bn_rv = get_req("bn.running_var")?;
    verify_exact_shape(file, &w1x3, &[cout, cin, 1, 3], "w1x3")?;
    verify_exact_shape(file, &w3x1, &[cout, cin, 3, 1], "w3x1")?;
    verify_exact_shape(file, &w1x1, &[cout, cin, 1, 1], "w1x1")?;
    verify_1d_shape(file, &bn_w, cout, "bn.weight")?;
    verify_1d_shape(file, &bn_b, cout, "bn.bias")?;
    verify_1d_shape(file, &bn_rm, cout, "bn.running_mean")?;
    verify_1d_shape(file, &bn_rv, cout, "bn.running_var")?;
    let gamma_id = if cin == cout {
        let gk = get_req("gamma_id")?;
        verify_1d_shape(file, &gk, cout, "gamma_id")?;
        Some(gk)
    } else if by_logical.contains_key(&format!("{module_prefix}.gamma_id")) {
        return Err(OmniError::Invalid(format!(
            "transfer_from_world_or_vision: WsQARepConv3x3 `{module_prefix}` has gamma_id with cin ({cin}) != cout ({cout})"
        )));
    } else {
        None
    };
    Ok((
        shape,
        SrcConvKind::WsQARepBn {
            w3x3: w3x3.to_string(),
            w1x3,
            w3x1,
            w1x1,
            gamma_id,
            bn_w,
            bn_b,
            bn_rm,
            bn_rv,
        },
    ))
}

pub(super) fn shape_fallback_role(shape: [usize; 4]) -> ConvRole {
    match (shape[2], shape[3]) {
        (3, 3) => ConvRole::Spatial3x3,
        (1, 1) => ConvRole::Pointwise1x1,
        _ => ConvRole::Other,
    }
}

fn classify_src_role(subsystem: Subsystem, prefix: &str, shape: [usize; 4]) -> ConvRole {
    match (subsystem, prefix) {
        (Subsystem::Backbone, "backbone.stem" | "backbone.stem.conv") => ConvRole::Stem,
        (Subsystem::Backbone, "backbone.down2" | "backbone.down3" | "backbone.down4" | "backbone.down5") => {
            ConvRole::Down
        }
        (Subsystem::Backbone, "backbone.sppf.cv1") => ConvRole::SppfCv1,
        (Subsystem::Backbone, "backbone.sppf.cv2") => ConvRole::SppfCv2,
        (Subsystem::Neck, "neck.p2_proj") => ConvRole::P2Proj,
        (Subsystem::Neck, "neck.down3" | "neck.down4") => ConvRole::Down,
        _ => shape_fallback_role(shape),
    }
}

fn classify_src_stage(subsystem: Subsystem, prefix: &str) -> PyramidStage {
    match subsystem {
        Subsystem::Backbone => {
            let seg = prefix.strip_prefix("backbone.").unwrap_or(prefix).split('.').next().unwrap_or("");
            match seg {
                // FOLO v1/v2 stems are stride-2 (`H/2`), never stride-1.
                "stem" => PyramidStage::S2,
                "down2" | "stage2" => PyramidStage::S4,
                "down3" | "stage3" => PyramidStage::S8,
                "down4" | "stage4" => PyramidStage::S16,
                "down5" | "stage5" | "sppf" => PyramidStage::S32,
                _ => PyramidStage::Unknown,
            }
        }
        Subsystem::Neck => {
            let seg = prefix.strip_prefix("neck.").unwrap_or(prefix).split('.').next().unwrap_or("");
            match seg {
                "p2_proj" | "out3" => PyramidStage::S8,
                "td4" | "down3" | "out4" => PyramidStage::S16,
                "down4" | "out5" => PyramidStage::S32,
                _ => PyramidStage::Unknown,
            }
        }
        Subsystem::Head => PyramidStage::Unknown,
    }
}

fn classify_dst_stage(subsystem: Subsystem, block_prefix: &str) -> PyramidStage {
    match subsystem {
        Subsystem::Backbone => {
            let seg =
                block_prefix.strip_prefix("encoder.").unwrap_or(block_prefix).split('.').next().unwrap_or("");
            match seg {
                "stem_conv" | "stem_res" => PyramidStage::S1,
                "down1" | "stage1" => PyramidStage::S2,
                "down2" | "stage2" => PyramidStage::S4,
                "down3" | "stage3" => PyramidStage::S8,
                "down4" | "stage4" => PyramidStage::S16,
                "down5" | "stage5" | "sppf" => PyramidStage::S32,
                _ => PyramidStage::Unknown,
            }
        }
        Subsystem::Neck => {
            let seg =
                block_prefix.strip_prefix("neck.").unwrap_or(block_prefix).split('.').next().unwrap_or("");
            match seg {
                "out2_proj" | "out2_res" => PyramidStage::S4,
                "p2_proj" | "out3_proj" | "out3_res" => PyramidStage::S8,
                "td4_proj" | "td4_res" | "down3" | "out4_proj" | "out4_res" => PyramidStage::S16,
                "down4" | "out5_proj" | "out5_res" => PyramidStage::S32,
                _ => PyramidStage::Unknown,
            }
        }
        Subsystem::Head => PyramidStage::Unknown,
    }
}

fn src_stage_order(subsystem: Subsystem, prefix: &str) -> u8 {
    match subsystem {
        Subsystem::Backbone => {
            let seg = prefix.strip_prefix("backbone.").unwrap_or(prefix).split('.').next().unwrap_or("");
            match seg {
                "stem" => 0,
                "down2" => 1,
                "stage2" => 2,
                "down3" => 3,
                "stage3" => 4,
                "down4" => 5,
                "stage4" => 6,
                "down5" => 7,
                "stage5" => 8,
                "sppf" => 9,
                _ => 10,
            }
        }
        Subsystem::Neck => {
            let seg = prefix.strip_prefix("neck.").unwrap_or(prefix).split('.').next().unwrap_or("");
            match seg {
                "td4" => 0,
                "p2_proj" => 1,
                "out3" => 2,
                "down3" => 3,
                "out4" => 4,
                "down4" => 5,
                "out5" => 6,
                _ => 7,
            }
        }
        Subsystem::Head => 0,
    }
}

fn discover_source_convs(
    file: &FoloFile,
    by_logical: &HashMap<String, String>,
    is_fused: Option<bool>,
) -> Result<Vec<SrcConvMeta>> {
    let mut logicals: Vec<&String> = by_logical.keys().collect();
    logicals.sort();

    let mut convs = Vec::new();
    for logical in logicals {
        let subsystem = if logical.starts_with("backbone.") {
            Subsystem::Backbone
        } else if logical.starts_with("neck.") {
            Subsystem::Neck
        } else {
            continue;
        };

        if is_fused == Some(true)
            && let Some(unfused_prefix) = strip_unfused_vision_suffix(logical)
            && !is_excluded_vision_prefix(unfused_prefix)
        {
            return Err(OmniError::Invalid(format!(
                "transfer_from_world_or_vision: fused folo-vision file still contains unfused tensor `{logical}`"
            )));
        }

        if let Some(module_prefix) = logical.strip_suffix(".conv.weight") {
            if is_excluded_vision_prefix(module_prefix) {
                continue;
            }
            let conv_w = &by_logical[logical];
            let Some(shape) = parse_4d_shape(file, conv_w) else {
                continue;
            };
            let kind = parse_conv_bn_kind(file, by_logical, module_prefix, conv_w, shape[0], is_fused)?;
            convs.push(SrcConvMeta {
                subsystem,
                stage: classify_src_stage(subsystem, module_prefix),
                module_prefix: module_prefix.to_string(),
                shape,
                role: classify_src_role(subsystem, module_prefix, shape),
                kind,
            });
        } else if let Some(module_prefix) = logical.strip_suffix(".w3x3") {
            if is_excluded_vision_prefix(module_prefix) {
                continue;
            }
            let w3x3 = &by_logical[logical];
            let (shape, kind) = parse_ws_qarep_kind(file, by_logical, module_prefix, w3x3)?;
            convs.push(SrcConvMeta {
                subsystem,
                stage: classify_src_stage(subsystem, module_prefix),
                module_prefix: module_prefix.to_string(),
                shape,
                role: classify_src_role(subsystem, module_prefix, shape),
                kind,
            });
        }
    }

    convs.sort_by(|a, b| {
        (a.subsystem, src_stage_order(a.subsystem, &a.module_prefix), &a.module_prefix).cmp(&(
            b.subsystem,
            src_stage_order(b.subsystem, &b.module_prefix),
            &b.module_prefix,
        ))
    });
    Ok(convs)
}

fn classify_dst_role(subsystem: Subsystem, block_prefix: &str, shape: [usize; 4]) -> ConvRole {
    match (subsystem, block_prefix) {
        (Subsystem::Backbone, "encoder.stem_conv") => ConvRole::Stem,
        (
            Subsystem::Backbone,
            "encoder.down1" | "encoder.down2" | "encoder.down3" | "encoder.down4" | "encoder.down5",
        ) => ConvRole::Down,
        (Subsystem::Backbone, "encoder.sppf.cv1") => ConvRole::SppfCv1,
        (Subsystem::Backbone, "encoder.sppf.cv2") => ConvRole::SppfCv2,
        (Subsystem::Neck, "neck.p2_proj") => ConvRole::P2Proj,
        (Subsystem::Neck, "neck.down3" | "neck.down4") => ConvRole::Down,
        _ => shape_fallback_role(shape),
    }
}

fn discover_dst_convs(
    all_tensors: &[folo_nn::NamedTensor],
    tensor_by_name: &HashMap<String, Tensor>,
) -> Result<Vec<DstConv>> {
    let mut dst_convs = Vec::new();
    for nt in all_tensors {
        let subsystem = if nt.name.starts_with("encoder.")
            && !nt.name.starts_with("encoder.p5_attn.")
            && !nt.name.starts_with("encoder.p5_rope.")
        {
            Subsystem::Backbone
        } else if nt.name.starts_with("neck.") {
            Subsystem::Neck
        } else {
            continue;
        };
        let Some(conv_prefix) = nt.name.strip_suffix(".weight") else {
            continue;
        };
        let dims = nt.tensor.dims();
        if dims.len() != 4 {
            continue;
        }
        let shape = [dims[0], dims[1], dims[2], dims[3]];
        let block_prefix = conv_prefix.strip_suffix(".conv").unwrap_or(conv_prefix).to_string();
        let (bias_name, bias_dtype) = resolve_dst_bias(conv_prefix, &block_prefix, shape[0], tensor_by_name);
        let stage = classify_dst_stage(subsystem, &block_prefix);
        let role = classify_dst_role(subsystem, &block_prefix, shape);
        dst_convs.push(DstConv {
            subsystem,
            stage,
            block_prefix,
            weight_name: nt.name.clone(),
            bias_name,
            shape,
            role,
            weight_dtype: nt.tensor.dtype(),
            bias_dtype,
        });
    }
    Ok(dst_convs)
}

fn exact_semantic_sources(dst_block_prefix: &str) -> &'static [&'static str] {
    // Note: `encoder.stem_conv` is stride 1 (`S1`) while `backbone.stem` is stride 2 (`S2`),
    // so they are intentionally NOT paired.
    match dst_block_prefix {
        "encoder.down2" => &["backbone.down2"],
        "encoder.down3" => &["backbone.down3"],
        "encoder.down4" => &["backbone.down4"],
        "encoder.down5" => &["backbone.down5"],
        "encoder.sppf.cv1" => &["backbone.sppf.cv1"],
        "encoder.sppf.cv2" => &["backbone.sppf.cv2"],
        "neck.p2_proj" => &["neck.p2_proj"],
        "neck.down3" => &["neck.down3"],
        "neck.down4" => &["neck.down4"],
        "neck.td4_proj" => &["neck.td4.cv1"],
        "neck.out3_proj" => &["neck.out3.cv1"],
        "neck.out4_proj" => &["neck.out4.cv1"],
        "neck.out5_proj" => &["neck.out5.cv1"],
        _ => &[],
    }
}

fn match_convs(dst_convs: &[DstConv], src_convs: &[SrcConvMeta]) -> Vec<(usize, usize)> {
    let mut dst_assigned: Vec<Option<usize>> = vec![None; dst_convs.len()];
    let mut src_used: Vec<bool> = vec![false; src_convs.len()];
    // Pass 1: exact semantic counterpart (same subsystem + same pyramid stage + exact shape).
    for (di, dst) in dst_convs.iter().enumerate() {
        'cand: for &want in exact_semantic_sources(&dst.block_prefix) {
            if let Some(si) = src_convs.iter().enumerate().find_map(|(si, src)| {
                (!src_used[si]
                    && src.subsystem == dst.subsystem
                    && src.stage == dst.stage
                    && src.stage != PyramidStage::Unknown
                    && src.module_prefix == want
                    && src.shape == dst.shape)
                    .then_some(si)
            }) {
                dst_assigned[di] = Some(si);
                src_used[si] = true;
                break 'cand;
            }
        }
    }
    let mut assign_pass = |pred: &dyn Fn(&DstConv, &SrcConvMeta) -> bool| {
        for (di, dst) in dst_convs.iter().enumerate() {
            if dst_assigned[di].is_some() || dst.stage == PyramidStage::Unknown {
                continue;
            }
            if let Some(si) = src_convs.iter().enumerate().find_map(|(si, src)| {
                (!src_used[si]
                    && src.subsystem == dst.subsystem
                    && src.stage == dst.stage
                    && src.shape == dst.shape
                    && pred(dst, src))
                .then_some(si)
            }) {
                dst_assigned[di] = Some(si);
                src_used[si] = true;
            }
        }
    };
    // Pass 2: same subsystem + same pyramid stage + same role + exact 4-D shape.
    assign_pass(&|d, s| s.role == d.role);
    // Pass 3: same subsystem + same pyramid stage + exact 4-D shape (excluding stem & stride-2 downsamples).
    assign_pass(&|d, s| {
        !matches!(d.role, ConvRole::Stem | ConvRole::Down)
            && !matches!(s.role, ConvRole::Stem | ConvRole::Down)
    });
    dst_assigned.into_iter().enumerate().filter_map(|(di, si)| si.map(|s| (di, s))).collect()
}
