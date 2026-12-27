//! `FoloV2Model::LazyAlignHead` (`head.*`, `o2m` branch) → `OmniDetectHead` (`detect_head.*`)
//! warm-start transfer.
//!
//! Transfers shape-compatible `box.{p3,p4,p5}.{conv0, conv1, out, iou_out}` and
//! `cls.{p3,p4,p5}.{conv0/conv1, out}` layers from both unfused (`WsQARepConv3x3 + BN`) and fused
//! (`Conv2d`) FOLO v2 checkpoints (direct `Conv2d` biases on `out` / `iou_out`; `GroupNorm` params
//! untouched). Caller-supplied semantic guards skip `box.*.out` and `box.*.iou_out` when source
//! and destination `dfl_margin` differ, and skip `cls.*.out` when source and destination declare
//! different ordered class names. The `o2o` auxiliary head branch is intentionally left untouched.

use std::collections::HashMap;

use folo_core::Tensor;
use folo_nn::io::FoloFile;

use super::{
    DstConv, PyramidStage, SrcConvKind, SrcConvMeta, Subsystem, build_dst_conv, ensure_no_unfused_when_fused,
    parse_4d_shape, parse_conv_bn_kind, parse_ws_qarep_kind, shape_fallback_role, sorted_logicals,
    verify_1d_shape,
};
use crate::error::Result;

fn level_stage(level: &str) -> PyramidStage {
    match level {
        "p3" => PyramidStage::S8,
        "p4" => PyramidStage::S16,
        "p5" => PyramidStage::S32,
        _ => PyramidStage::Unknown,
    }
}

/// Parse a `<root><branch>.<level>.<slot>` prefix supported for `LazyAlignHead` / `OmniDetectHead`.
fn parse_head_slot<'a>(prefix: &'a str, root: &str) -> Option<(&'a str, &'a str, &'a str)> {
    let mut parts = prefix.strip_prefix(root)?.split('.');
    let (Some(branch), Some(level), Some(slot), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return None;
    };
    let valid_slot = match branch {
        "box" => matches!(slot, "conv0" | "conv1" | "out" | "iou_out"),
        "cls" => matches!(slot, "conv0" | "conv1" | "out"),
        _ => false,
    };
    (matches!(level, "p3" | "p4" | "p5") && valid_slot).then_some((branch, level, slot))
}

/// Discover transferable `LazyAlignHead` convolutions and output projections from `by_logical`.
pub(super) fn discover_head_source_convs(
    file: &FoloFile,
    by_logical: &HashMap<String, String>,
    is_fused: Option<bool>,
) -> Result<Vec<SrcConvMeta>> {
    let mut convs = Vec::new();
    for logical in sorted_logicals(by_logical) {
        if !logical.starts_with("head.") {
            continue;
        }
        ensure_no_unfused_when_fused(is_fused, logical, |p| parse_head_slot(p, "head.").is_some())?;

        let parsed = if let Some(module_prefix) = logical.strip_suffix(".w3x3")
            && let Some((_, level, _)) = parse_head_slot(module_prefix, "head.")
        {
            let (shape, kind) = parse_ws_qarep_kind(file, by_logical, module_prefix, &by_logical[logical])?;
            Some((module_prefix, level, shape, kind))
        } else if let Some(module_prefix) = logical.strip_suffix(".conv.weight")
            && let Some((_, level, _)) = parse_head_slot(module_prefix, "head.")
            && let Some(shape) = parse_4d_shape(file, &by_logical[logical])
        {
            let kind = parse_conv_bn_kind(
                file,
                by_logical,
                module_prefix,
                &by_logical[logical],
                shape[0],
                is_fused,
            )?;
            Some((module_prefix, level, shape, kind))
        } else if let Some(module_prefix) = logical.strip_suffix(".weight")
            && let Some((_, level, slot)) = parse_head_slot(module_prefix, "head.")
            && matches!(slot, "out" | "iou_out")
            && let Some(shape) = parse_4d_shape(file, &by_logical[logical])
        {
            let conv_b = by_logical.get(&format!("{module_prefix}.bias")).cloned();
            if let Some(ref bk) = conv_b {
                verify_1d_shape(file, bk, shape[0], "head output bias")?;
            }
            Some((
                module_prefix,
                level,
                shape,
                SrcConvKind::Conv { conv_w: by_logical[logical].clone(), conv_b },
            ))
        } else {
            None
        };
        if let Some((module_prefix, level, shape, kind)) = parsed {
            convs.push(SrcConvMeta {
                subsystem: Subsystem::Head,
                stage: level_stage(level),
                module_prefix: module_prefix.to_string(),
                shape,
                role: shape_fallback_role(shape),
                kind,
            });
        }
    }

    convs.sort_by(|a, b| a.module_prefix.cmp(&b.module_prefix));
    Ok(convs)
}

/// Discover transferable `OmniDetectHead` destination convs (`detect_head.{box,cls}.{p3,p4,p5}.*`).
pub(super) fn discover_head_dst_convs(
    all_tensors: &[folo_nn::NamedTensor],
    tensor_by_name: &HashMap<String, Tensor>,
) -> Vec<DstConv> {
    let mut dsts = Vec::new();
    for nt in all_tensors {
        let Some(conv_prefix) = nt.name.strip_suffix(".weight") else { continue };
        let dims = nt.tensor.dims();
        if dims.len() != 4 {
            continue;
        }
        let block_prefix = conv_prefix.strip_suffix(".conv").unwrap_or(conv_prefix).to_string();
        let Some((_, level, _)) = parse_head_slot(&block_prefix, "detect_head.") else { continue };
        let shape = [dims[0], dims[1], dims[2], dims[3]];
        dsts.push(build_dst_conv(
            nt,
            conv_prefix,
            Subsystem::Head,
            level_stage(level),
            block_prefix,
            shape_fallback_role(shape),
            tensor_by_name,
        ));
    }
    dsts
}

/// Match `LazyAlignHead` layers (`head.*`) strictly to their corresponding `OmniDetectHead`
/// (`detect_head.*`) branch/level/slot counterparts with exact 4-D shape compatibility.
///
/// Because `ClsBranchV2` consists of `[optional 1x1 align] -> conv0 (c_cls -> c_cls, 3x3) -> out`
/// whereas `OmniClsBranch` has `conv0 (in_ch -> c_cls, 3x3) -> conv1 (c_cls -> c_cls, 3x3) -> out`,
/// `detect_head.cls.{lvl}.conv1` is matched first against `head.cls.{lvl}.conv1` and then against
/// `head.cls.{lvl}.conv0` so the pre-`out` `c_cls -> c_cls` spatial conv transfers directly.
pub(super) fn match_head_convs(
    dst_convs: &[DstConv],
    src_convs: &[SrcConvMeta],
    allow_box_out: bool,
    allow_cls_out: bool,
) -> Vec<(usize, usize)> {
    let mut dst_assigned: Vec<Option<usize>> = vec![None; dst_convs.len()];
    let mut src_used: Vec<bool> = vec![false; src_convs.len()];

    let try_assign = |di: usize,
                      dst: &DstConv,
                      candidates: &[String],
                      dst_assigned: &mut [Option<usize>],
                      src_used: &mut [bool]| {
        if dst_assigned[di].is_some() {
            return;
        }
        for want in candidates {
            if let Some(si) = src_convs.iter().enumerate().find_map(|(si, src)| {
                (!src_used[si]
                    && src.stage == dst.stage
                    && src.module_prefix == *want
                    && src.shape == dst.shape)
                    .then_some(si)
            }) {
                dst_assigned[di] = Some(si);
                src_used[si] = true;
                return;
            }
        }
    };

    // Priority 1: `cls.*.conv1` claims `head.cls.*.conv1` (or `LazyAlignHead`'s `head.cls.*.conv0`).
    for (di, dst) in dst_convs.iter().enumerate() {
        let Some(rest) = dst.block_prefix.strip_prefix("detect_head.") else {
            continue;
        };
        if let Some(lvl) = rest.strip_prefix("cls.").and_then(|s| s.strip_suffix(".conv1")) {
            let cands = [format!("head.cls.{lvl}.conv1"), format!("head.cls.{lvl}.conv0")];
            try_assign(di, dst, &cands, &mut dst_assigned, &mut src_used);
        }
    }

    // Priority 2: exact 1-to-1 counterpart `detect_head.<rest> <- head.<rest>` for all remaining slots,
    // respecting `allow_box_out` (matching `dfl_margin`) and `allow_cls_out` (matching ordered class names).
    for (di, dst) in dst_convs.iter().enumerate() {
        let Some(rest) = dst.block_prefix.strip_prefix("detect_head.") else {
            continue;
        };
        if rest.starts_with("box.")
            && (rest.ends_with(".out") || rest.ends_with(".iou_out"))
            && !allow_box_out
        {
            continue;
        }
        if rest.starts_with("cls.") && rest.ends_with(".out") && !allow_cls_out {
            continue;
        }
        let cands = [format!("head.{rest}")];
        try_assign(di, dst, &cands, &mut dst_assigned, &mut src_used);
    }

    dst_assigned.into_iter().enumerate().filter_map(|(di, si)| si.map(|s| (di, s))).collect()
}
