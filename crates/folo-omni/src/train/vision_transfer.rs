//! Warm-start perception transfer from standalone `folo-vision` (`folo.task = "detect"`)
//! checkpoints/weights (`FoloModel` v1 and `FoloV2Model` v2, both unfused BatchNorm and
//! already-fused `Conv2d`) into [`FoloOmniModel`]'s `encoder.*` and `neck.*` convolutions.
//!
//! - Prefers `ema.*` tensors when present in a checkpoint (never mixing EMA conv weights with
//!   live BatchNorm buffers).
//! - Folds every `BatchNorm2d` `(weight, bias, running_mean, running_var)` (and unfused v2
//!   `WsQARepConv3x3` multi-branch kernels) in `F32` using the source file's `bn_eps`.
//! - Maps shape-compatible `Conv2d` weights (and paired `GnResBlock` biases) 1-to-1 strictly
//!   within matching subsystems (`backbone.* -> encoder.*`, `neck.* -> neck.*`), leaving all
//!   `GroupNorm` (`gamma = 1, beta = 0`), attention/RoPE, head, bridge, and dynamics tensors
//!   untouched.
//! - Stages and validates every tensor for finiteness BEFORE mutating `model`, returning
//!   [`OmniError::Invalid`] on zero matches or corrupt/non-finite weights (zero partial updates).

use std::collections::HashMap;

use folo_core::{DType, Tensor, no_grad};
use folo_nn::io::{FoloFile, Namespace};
use folo_nn::{BN_EPS, Module, fuse_conv_bn};

use super::checkpoint::TransferReport;
use crate::error::{OmniError, Result};
use crate::model::FoloOmniModel;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Subsystem {
    Backbone,
    Neck,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConvRole {
    Stem,
    Down,
    SppfCv1,
    SppfCv2,
    P2Proj,
    Spatial3x3,
    Pointwise1x1,
    Other,
}

enum SrcConvKind {
    /// Fused or bias-only `Conv2d` (`*.conv.weight` + optional `*.conv.bias`).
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

struct SrcConvMeta {
    subsystem: Subsystem,
    module_prefix: String,
    shape: [usize; 4],
    role: ConvRole,
    kind: SrcConvKind,
}

struct DstConv {
    subsystem: Subsystem,
    block_prefix: String,
    weight_name: String,
    bias_name: Option<String>,
    shape: [usize; 4],
    role: ConvRole,
    weight_dtype: DType,
    bias_dtype: Option<DType>,
}

/// Transfer shape-compatible `Conv2d` weights from a standalone `folo-vision` (`folo.task = "detect"`)
/// `.folo` file into `model.encoder.*` and `model.neck.*` atomically.
pub(super) fn transfer_from_vision_detector(
    model: &FoloOmniModel,
    file: &FoloFile,
) -> Result<TransferReport> {
    let source_task = file.task().to_string();
    let detect_meta = file.as_detect_metadata();
    let bn_eps = detect_meta.map_or(BN_EPS, |m| m.config.bn_eps);
    let is_fused = detect_meta.map(|m| m.fused);
    if !bn_eps.is_finite() || bn_eps <= 0.0 {
        return Err(OmniError::Invalid(format!(
            "transfer_from_world_or_vision: invalid folo-vision bn_eps {bn_eps}"
        )));
    }

    let by_logical = collect_source_namespace(file);
    let src_convs = discover_source_convs(file, &by_logical, is_fused)?;

    let all_tensors = model.named_tensors();
    let mut tensor_by_name: HashMap<String, Tensor> = HashMap::with_capacity(all_tensors.len());
    for nt in &all_tensors {
        tensor_by_name.insert(nt.name.clone(), nt.tensor.clone());
    }
    let dst_convs = discover_dst_convs(&all_tensors, &tensor_by_name)?;

    let matches = match_convs(&dst_convs, &src_convs);
    if matches.is_empty() {
        return Err(OmniError::Invalid(format!(
            "transfer_from_world_or_vision: zero compatible Conv2d tensors matched from folo-vision `.folo` file (source task `{source_task}`)"
        )));
    }

    // Stage and validate EVERY matched tensor BEFORE mutating any tensor on `model`.
    let _ng = no_grad();
    let mut staged: HashMap<String, Tensor> = HashMap::with_capacity(matches.len() * 2);
    for (dst_idx, src_idx) in matches {
        let dst = &dst_convs[dst_idx];
        let src = &src_convs[src_idx];
        let (w_f32, b_f32) = materialize_source_conv(file, &src.kind, bn_eps, &src.module_prefix)?;
        if w_f32.dims() != dst.shape {
            return Err(OmniError::Invalid(format!(
                "transfer_from_world_or_vision: folded weight shape {:?} for `{}` != target `{}` shape {:?}",
                w_f32.dims(),
                src.module_prefix,
                dst.weight_name,
                dst.shape
            )));
        }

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
            if b_t.dims() != [dst.shape[0]] {
                return Err(OmniError::Invalid(format!(
                    "transfer_from_world_or_vision: folded bias shape {:?} for `{}` != target `{}` shape [{}]",
                    b_t.dims(),
                    src.module_prefix,
                    bias_name,
                    dst.shape[0]
                )));
            }
            let dst_b_tensor = &tensor_by_name[bias_name];
            let b_ready =
                prepare_staged_tensor(b_t, bias_dt, dst_b_tensor.device(), &src.module_prefix, bias_name)?;
            staged.insert(bias_name.clone(), b_ready);
        }
    }

    if staged.is_empty() {
        return Err(OmniError::Invalid(format!(
            "transfer_from_world_or_vision: zero compatible tensors staged from `.folo` file (source task `{source_task}`)"
        )));
    }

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

/// Preflight every destination tensor for writability, snapshot originals, and transactionally
/// copy all staged tensors into their destinations (rolling back every earlier write on error).
pub(super) fn commit_staged_tensors(plan: Vec<(String, Tensor, Tensor)>) -> Result<Vec<String>> {
    commit_staged_tensors_with(plan, |dst, src| dst.copy_from(src))
}

fn commit_staged_tensors_with<F>(plan: Vec<(String, Tensor, Tensor)>, mut write_fn: F) -> Result<Vec<String>>
where
    F: FnMut(&Tensor, &Tensor) -> folo_core::Result<()>,
{
    let _ng = no_grad();
    for (name, dst, src) in &plan {
        if !dst.layout().is_non_overlapping() {
            return Err(OmniError::Invalid(format!(
                "transfer_from_world_or_vision: target tensor `{name}` is a broadcast/overlapping view and cannot be written"
            )));
        }
        if dst.dims() != src.dims() {
            return Err(OmniError::Invalid(format!(
                "transfer_from_world_or_vision: staged shape {:?} != target `{name}` shape {:?}",
                src.dims(),
                dst.dims()
            )));
        }
        if dst.dtype() != src.dtype() || dst.device() != src.device() {
            return Err(OmniError::Invalid(format!(
                "transfer_from_world_or_vision: staged ({}, {:?}) != target `{name}` ({}, {:?})",
                src.dtype(),
                src.device(),
                dst.dtype(),
                dst.device()
            )));
        }
    }

    let mut backups = Vec::with_capacity(plan.len());
    for (_, dst, _) in &plan {
        let backup = Tensor::zeros_with(dst.shape().clone(), dst.dtype(), dst.device())?;
        backup.copy_from(dst)?;
        backups.push(backup);
    }

    let mut applied: Vec<(String, Tensor, Tensor)> = Vec::with_capacity(plan.len());
    let mut loaded_names = Vec::with_capacity(plan.len());
    for ((name, dst, src), backup) in plan.into_iter().zip(backups) {
        if let Err(err) = write_fn(&dst, &src) {
            let mut rollback_errs = Vec::new();
            if let Err(rb_err) = dst.copy_from(&backup) {
                rollback_errs.push(format!("{name}: {rb_err}"));
            }
            for (prev_name, prev_dst, prev_backup) in applied.into_iter().rev() {
                if let Err(rb_err) = prev_dst.copy_from(&prev_backup) {
                    rollback_errs.push(format!("{prev_name}: {rb_err}"));
                }
            }
            if !rollback_errs.is_empty() {
                return Err(OmniError::Invalid(format!(
                    "transfer_from_world_or_vision: commit failed on `{name}` ({err}); rollback failed: {}",
                    rollback_errs.join("; ")
                )));
            }
            return Err(err.into());
        }
        applied.push((name.clone(), dst, backup));
        loaded_names.push(name);
    }
    Ok(loaded_names)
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

fn strip_unfused_vision_suffix(logical: &str) -> Option<&str> {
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

fn parse_4d_shape(file: &FoloFile, key: &str) -> Option<[usize; 4]> {
    let info = file.info(key)?;
    if info.shape.len() == 4 {
        Some([info.shape[0], info.shape[1], info.shape[2], info.shape[3]])
    } else {
        None
    }
}

fn verify_1d_shape(file: &FoloFile, key: &str, want: usize, what: &str) -> Result<()> {
    let info = file.info(key).ok_or_else(|| {
        OmniError::Invalid(format!("transfer_from_world_or_vision: missing {what} tensor `{key}`"))
    })?;
    if info.shape.as_slice() != [want] {
        return Err(OmniError::Invalid(format!(
            "transfer_from_world_or_vision: {what} tensor `{key}` has shape {:?}, expected [{want}]",
            info.shape
        )));
    }
    Ok(())
}

fn verify_exact_shape(file: &FoloFile, key: &str, want: &[usize], what: &str) -> Result<()> {
    let info = file.info(key).ok_or_else(|| {
        OmniError::Invalid(format!("transfer_from_world_or_vision: missing {what} tensor `{key}`"))
    })?;
    if info.shape.as_slice() != want {
        return Err(OmniError::Invalid(format!(
            "transfer_from_world_or_vision: {what} tensor `{key}` has shape {:?}, expected {want:?}",
            info.shape
        )));
    }
    Ok(())
}

fn classify_src_role(subsystem: Subsystem, prefix: &str, shape: [usize; 4]) -> ConvRole {
    match subsystem {
        Subsystem::Backbone => {
            if prefix == "backbone.stem" || prefix == "backbone.stem.conv" {
                ConvRole::Stem
            } else if matches!(
                prefix,
                "backbone.down2" | "backbone.down3" | "backbone.down4" | "backbone.down5"
            ) {
                ConvRole::Down
            } else if prefix == "backbone.sppf.cv1" {
                ConvRole::SppfCv1
            } else if prefix == "backbone.sppf.cv2" {
                ConvRole::SppfCv2
            } else if shape[2] == 3 && shape[3] == 3 {
                ConvRole::Spatial3x3
            } else if shape[2] == 1 && shape[3] == 1 {
                ConvRole::Pointwise1x1
            } else {
                ConvRole::Other
            }
        }
        Subsystem::Neck => {
            if prefix == "neck.p2_proj" {
                ConvRole::P2Proj
            } else if matches!(prefix, "neck.down3" | "neck.down4") {
                ConvRole::Down
            } else if shape[2] == 3 && shape[3] == 3 {
                ConvRole::Spatial3x3
            } else if shape[2] == 1 && shape[3] == 1 {
                ConvRole::Pointwise1x1
            } else {
                ConvRole::Other
            }
        }
    }
}

fn src_stage_order(subsystem: Subsystem, prefix: &str) -> u8 {
    match subsystem {
        Subsystem::Backbone => {
            let rest = prefix.strip_prefix("backbone.").unwrap_or(prefix);
            let seg = rest.split('.').next().unwrap_or("");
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
            let rest = prefix.strip_prefix("neck.").unwrap_or(prefix);
            let seg = rest.split('.').next().unwrap_or("");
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
            let cout = shape[0];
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
            let kind = match bn_present {
                0 => {
                    if is_fused == Some(false) {
                        return Err(OmniError::Invalid(format!(
                            "transfer_from_world_or_vision: unfused folo-vision layer `{module_prefix}` is missing BatchNorm tensors (found 0 of 4)"
                        )));
                    }
                    SrcConvKind::Conv { conv_w: conv_w.clone(), conv_b }
                }
                4 => {
                    let [Some(bn_w), Some(bn_b), Some(bn_rm), Some(bn_rv)] = bn_keys else {
                        unreachable!("checked count == 4");
                    };
                    verify_1d_shape(file, &bn_w, cout, "bn.weight")?;
                    verify_1d_shape(file, &bn_b, cout, "bn.bias")?;
                    verify_1d_shape(file, &bn_rm, cout, "bn.running_mean")?;
                    verify_1d_shape(file, &bn_rv, cout, "bn.running_var")?;
                    SrcConvKind::ConvBn { conv_w: conv_w.clone(), conv_b, bn_w, bn_b, bn_rm, bn_rv }
                }
                _ => {
                    return Err(OmniError::Invalid(format!(
                        "transfer_from_world_or_vision: incomplete BatchNorm tensors for `{module_prefix}` (found {bn_present} of 4)"
                    )));
                }
            };

            let role = classify_src_role(subsystem, module_prefix, shape);
            convs.push(SrcConvMeta {
                subsystem,
                module_prefix: module_prefix.to_string(),
                shape,
                role,
                kind,
            });
        } else if let Some(module_prefix) = logical.strip_suffix(".w3x3") {
            if is_excluded_vision_prefix(module_prefix) {
                continue;
            }
            let w3x3 = &by_logical[logical];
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
            let role = classify_src_role(subsystem, module_prefix, shape);
            convs.push(SrcConvMeta {
                subsystem,
                module_prefix: module_prefix.to_string(),
                shape,
                role,
                kind: SrcConvKind::WsQARepBn {
                    w3x3: w3x3.clone(),
                    w1x3,
                    w3x1,
                    w1x1,
                    gamma_id,
                    bn_w,
                    bn_b,
                    bn_rm,
                    bn_rv,
                },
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
    match subsystem {
        Subsystem::Backbone => {
            if block_prefix == "encoder.stem_conv" {
                ConvRole::Stem
            } else if matches!(
                block_prefix,
                "encoder.down1" | "encoder.down2" | "encoder.down3" | "encoder.down4" | "encoder.down5"
            ) {
                ConvRole::Down
            } else if block_prefix == "encoder.sppf.cv1" {
                ConvRole::SppfCv1
            } else if block_prefix == "encoder.sppf.cv2" {
                ConvRole::SppfCv2
            } else if shape[2] == 3 && shape[3] == 3 {
                ConvRole::Spatial3x3
            } else if shape[2] == 1 && shape[3] == 1 {
                ConvRole::Pointwise1x1
            } else {
                ConvRole::Other
            }
        }
        Subsystem::Neck => {
            if block_prefix == "neck.p2_proj" {
                ConvRole::P2Proj
            } else if matches!(block_prefix, "neck.down3" | "neck.down4") {
                ConvRole::Down
            } else if shape[2] == 3 && shape[3] == 3 {
                ConvRole::Spatial3x3
            } else if shape[2] == 1 && shape[3] == 1 {
                ConvRole::Pointwise1x1
            } else {
                ConvRole::Other
            }
        }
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
        let candidate_bias = format!("{conv_prefix}.bias");
        let (bias_name, bias_dtype) = match tensor_by_name.get(&candidate_bias) {
            Some(bt) if bt.dims() == [shape[0]] => (Some(candidate_bias), Some(bt.dtype())),
            _ => (None, None),
        };
        let role = classify_dst_role(subsystem, &block_prefix, shape);
        dst_convs.push(DstConv {
            subsystem,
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
    match dst_block_prefix {
        "encoder.stem_conv" => &["backbone.stem", "backbone.stem.conv"],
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

/// Deterministic 3-pass 1-to-1 matching between destination `FoloOmniModel` Conv2d layers and
/// source `folo-vision` Conv2d layers (strictly same subsystem & identical 4-D shape):
/// 1. Exact semantic module correspondence (`stem`, `down2..5`, `sppf.cv1/2`, `p2_proj`, `neck.down3/4`, ...).
/// 2. Same subsystem + same `ConvRole` + exact 4-D shape.
/// 3. Same subsystem + exact 4-D shape (same kernel size & channel widths).
fn match_convs(dst_convs: &[DstConv], src_convs: &[SrcConvMeta]) -> Vec<(usize, usize)> {
    let mut dst_assigned: Vec<Option<usize>> = vec![None; dst_convs.len()];
    let mut src_used: Vec<bool> = vec![false; src_convs.len()];

    // Pass 1: exact semantic counterpart.
    for (di, dst) in dst_convs.iter().enumerate() {
        let targets = exact_semantic_sources(&dst.block_prefix);
        if targets.is_empty() {
            continue;
        }
        'cand: for &want_prefix in targets {
            for (si, src) in src_convs.iter().enumerate() {
                if !src_used[si]
                    && src.subsystem == dst.subsystem
                    && src.module_prefix == want_prefix
                    && src.shape == dst.shape
                {
                    dst_assigned[di] = Some(si);
                    src_used[si] = true;
                    break 'cand;
                }
            }
        }
    }

    // Pass 2: same subsystem + same role + exact 4-D shape.
    for (di, dst) in dst_convs.iter().enumerate() {
        if dst_assigned[di].is_some() {
            continue;
        }
        for (si, src) in src_convs.iter().enumerate() {
            if !src_used[si]
                && src.subsystem == dst.subsystem
                && src.role == dst.role
                && src.shape == dst.shape
            {
                dst_assigned[di] = Some(si);
                src_used[si] = true;
                break;
            }
        }
    }

    // Pass 3: same subsystem + exact 4-D shape (excluding stem so non-stem convs never overwrite stem).
    for (di, dst) in dst_convs.iter().enumerate() {
        if dst_assigned[di].is_some() || dst.role == ConvRole::Stem {
            continue;
        }
        for (si, src) in src_convs.iter().enumerate() {
            if !src_used[si]
                && src.role != ConvRole::Stem
                && src.subsystem == dst.subsystem
                && src.shape == dst.shape
            {
                dst_assigned[di] = Some(si);
                src_used[si] = true;
                break;
            }
        }
    }

    dst_assigned.into_iter().enumerate().filter_map(|(di, maybe_si)| maybe_si.map(|si| (di, si))).collect()
}

fn load_f32(file: &FoloFile, key: &str) -> Result<Tensor> {
    let t = file.tensor(key)?;
    if !t.dtype().is_float() {
        return Err(OmniError::Invalid(format!(
            "transfer_from_world_or_vision: expected floating-point tensor for `{key}`, got {}",
            t.dtype()
        )));
    }
    if t.dtype() == DType::F32 { Ok(t) } else { Ok(t.to_dtype(DType::F32)?) }
}

fn materialize_source_conv(
    file: &FoloFile,
    kind: &SrcConvKind,
    bn_eps: f64,
    label: &str,
) -> Result<(Tensor, Option<Tensor>)> {
    match kind {
        SrcConvKind::Conv { conv_w, conv_b } => {
            let w = load_f32(file, conv_w)?;
            let b = conv_b.as_deref().map(|k| load_f32(file, k)).transpose()?;
            Ok((w, b))
        }
        SrcConvKind::ConvBn { conv_w, conv_b, bn_w, bn_b, bn_rm, bn_rv } => {
            let w = load_f32(file, conv_w)?;
            let cb = conv_b.as_deref().map(|k| load_f32(file, k)).transpose()?;
            let gamma = load_f32(file, bn_w)?;
            let beta = load_f32(file, bn_b)?;
            let rm = load_f32(file, bn_rm)?;
            let rv = load_f32(file, bn_rv)?;
            check_bn_var_positive(&rv, bn_eps, label)?;
            let (wf, bf) = fuse_conv_bn(&w, cb.as_ref(), &gamma, &beta, &rm, &rv, bn_eps)?;
            Ok((wf, Some(bf)))
        }
        SrcConvKind::WsQARepBn { w3x3, w1x3, w3x1, w1x1, gamma_id, bn_w, bn_b, bn_rm, bn_rv } => {
            let mut w_eff = load_f32(file, w3x3)?;
            let t13 = load_f32(file, w1x3)?;
            let t31 = load_f32(file, w3x1)?;
            let t11 = load_f32(file, w1x1)?;
            w_eff = w_eff.add(&t13.pad(&[(1, 1), (0, 0)], 0.0)?)?;
            w_eff = w_eff.add(&t31.pad(&[(0, 0), (1, 1)], 0.0)?)?;
            w_eff = w_eff.add(&t11.pad(&[(1, 1), (1, 1)], 0.0)?)?;
            if let Some(gk) = gamma_id {
                let g = load_f32(file, gk)?;
                let c = w_eff.dims()[0];
                let eye = Tensor::eye(c);
                let id_1x1 = g.reshape([c, 1])?.mul(&eye)?.reshape([c, c, 1, 1])?;
                w_eff = w_eff.add(&id_1x1.pad(&[(1, 1), (1, 1)], 0.0)?)?;
            }
            let gamma = load_f32(file, bn_w)?;
            let beta = load_f32(file, bn_b)?;
            let rm = load_f32(file, bn_rm)?;
            let rv = load_f32(file, bn_rv)?;
            check_bn_var_positive(&rv, bn_eps, label)?;
            let (wf, bf) = fuse_conv_bn(&w_eff, None, &gamma, &beta, &rm, &rv, bn_eps)?;
            Ok((wf, Some(bf)))
        }
    }
}

fn check_bn_var_positive(rv: &Tensor, bn_eps: f64, label: &str) -> Result<()> {
    let vals = rv.to_vec::<f32>()?;
    let eps = bn_eps as f32;
    for (c, &v) in vals.iter().enumerate() {
        if !v.is_finite() || v < 0.0 || v + eps <= 0.0 {
            return Err(OmniError::Invalid(format!(
                "transfer_from_world_or_vision: `{label}.bn.running_var[{c}]` = {v} yields invalid variance with eps={bn_eps}"
            )));
        }
    }
    Ok(())
}

fn check_tensor_finite(t_f32: &Tensor, src_label: &str, what: &str) -> Result<()> {
    let vals_f32 = t_f32.to_vec::<f32>()?;
    if !vals_f32.iter().all(|v| v.is_finite()) {
        return Err(OmniError::Invalid(format!(
            "transfer_from_world_or_vision: non-finite {what} when folding `{src_label}`"
        )));
    }
    Ok(())
}

fn prepare_staged_tensor(
    t_f32: Tensor,
    dst_dtype: DType,
    dst_device: folo_core::Device,
    src_label: &str,
    dst_name: &str,
) -> Result<Tensor> {
    check_tensor_finite(&t_f32, src_label, &format!("value for `{dst_name}`"))?;
    let cast = if dst_dtype == DType::F32 {
        t_f32
    } else {
        let c = t_f32.to_dtype(dst_dtype)?;
        let check = c.to_dtype(DType::F32)?.to_vec::<f32>()?;
        if !check.iter().all(|v| v.is_finite()) {
            return Err(OmniError::Invalid(format!(
                "transfer_from_world_or_vision: value overflowed {dst_dtype} when staging `{src_label}` into `{dst_name}`"
            )));
        }
        c
    };
    Ok(if cast.device() == dst_device { cast } else { cast.to_device(dst_device)? })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commit_staged_tensors_rolls_back_earlier_writes_on_late_copy_error() {
        let d0 = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        let d1 = Tensor::from_vec(vec![5.0f32, 6.0, 7.0, 8.0], [2, 2]).unwrap();
        let d2 = Tensor::from_vec(vec![9.0f32, 10.0, 11.0, 12.0], [2, 2]).unwrap();
        let s0 = Tensor::from_vec(vec![101.0f32, 102.0, 103.0, 104.0], [2, 2]).unwrap();
        let s1 = Tensor::from_vec(vec![201.0f32, 202.0, 203.0, 204.0], [2, 2]).unwrap();
        let s2 = Tensor::from_vec(vec![301.0f32, 302.0, 303.0, 304.0], [2, 2]).unwrap();

        let plan = vec![
            ("t0".to_string(), d0.clone(), s0),
            ("t1".to_string(), d1.clone(), s1),
            ("t2".to_string(), d2.clone(), s2),
        ];
        let mut calls = 0usize;
        let err = commit_staged_tensors_with(plan, |dst, src| {
            calls += 1;
            if calls == 3 {
                // Simulate a partial/dirty write into the failing destination before returning Err.
                dst.copy_from(src)?;
                return Err(folo_core::Error::Backend {
                    backend: "test",
                    msg: "simulated backend copy failure".into(),
                });
            }
            dst.copy_from(src)
        })
        .unwrap_err();
        assert!(err.to_string().contains("simulated backend copy failure"));
        assert_eq!(d0.to_vec::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(d1.to_vec::<f32>().unwrap(), vec![5.0, 6.0, 7.0, 8.0]);
        assert_eq!(d2.to_vec::<f32>().unwrap(), vec![9.0, 10.0, 11.0, 12.0]);
    }
}
