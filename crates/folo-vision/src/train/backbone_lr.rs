//! Differential backbone learning rates. Split only after the optimizer has assigned its base groups.

use std::collections::BTreeMap;

use folo_nn::optim::ParamGroup;

fn backbone_path(name: &str) -> Option<&str> {
    let path = name.strip_prefix("backbone.")?;
    Some(path.strip_prefix("vit.").unwrap_or(path))
}

fn block_index(path: &str) -> Option<usize> {
    // ModuleList uses block0, block1, ...; also accept the dotted blocks.0 convention.
    let rest = path.strip_prefix("blocks.").or_else(|| path.strip_prefix("block"))?;
    let (index, _) = rest.split_once('.')?;
    index.parse().ok()
}

/// The block index that sets the number of LR layers: a top-level ViT block or a block of ConvNeXt's long stage.
fn depth_block_index(path: &str) -> Option<usize> {
    block_index(path.strip_prefix("cnx_stage2.").unwrap_or(path))
}

/// (parameter depth, final depth) of a ConvNeXt parameter in the layout of the ConvNeXt authors: stem, stage 0 and
/// stage 1 take one layer each, every three blocks of stage 2 share one, and stage 3 takes the last backbone layer.
/// The final norm and the laterals train at the full backbone rate.
fn convnext_param_depth(path: &str, stage2_blocks: usize) -> (usize, usize) {
    let stage3 = 3 + stage2_blocks.div_ceil(3);
    let depth = match path.split('.').next().unwrap_or_default() {
        "cnx_stem" => 0,
        "cnx_stage0" => 1,
        "cnx_down1" | "cnx_stage1" => 2,
        "cnx_down2" => 3,
        "cnx_stage2" => 3 + depth_block_index(path).unwrap_or(0) / 3,
        "cnx_down3" | "cnx_stage3" => stage3,
        _ => stage3 + 1,
    };
    (depth, stage3 + 1)
}

/// Zero-based (parameter depth, final depth). Only top-level ViT blocks count, never e.g. PSA blocks.
fn backbone_param_depth(name: &str, blocks: usize) -> Option<(usize, usize)> {
    let path = backbone_path(name)?;
    let last = blocks + 1;
    Some(match path.split('.').next()? {
        "stem" | "down2" | "stage2" => (0, 4),
        "down3" | "stage3" => (1, 4),
        "down4" | "stage4" | "area_attn" => (2, 4),
        "down5" | "stage5" | "sppf" => (3, 4),
        "psa" | "hyper" => (4, 4),
        s if s.starts_with("aifi") => (4, 4),
        "patch_embed" | "pos_embed" | "register_tokens" | "cls_token" => (0, last),
        "norm" => (last, last),
        s if s.starts_with("sta_") => (last, last),
        s if s.starts_with("cnx_") => convnext_param_depth(path, blocks),
        _ => (block_index(path)? + 1, last),
    })
}

pub(super) fn split_groups(groups: Vec<ParamGroup>, scale: f64, decay: f64) -> Vec<ParamGroup> {
    if scale == 1.0 && decay == 1.0 {
        return groups;
    }
    let blocks = if decay == 1.0 {
        0
    } else {
        groups
            .iter()
            .flat_map(|g| &g.params)
            .filter_map(|(n, _)| depth_block_index(backbone_path(n)?))
            .max()
            .map_or(0, |i| i + 1)
    };
    let mut out = Vec::new();
    for mut base in groups {
        let params = std::mem::take(&mut base.params);
        let mask = std::mem::take(&mut base.depthwise);
        // Keep the original group first, followed by a deterministic sequence of backbone groups.
        // Bucket by distance to the output so a depth shared by different families cannot mix LRs.
        let mut buckets = BTreeMap::new();
        if params.is_empty() {
            out.push(base);
            continue;
        }
        for (i, (name, tensor)) in params.into_iter().enumerate() {
            let bucket = name.starts_with("backbone.").then(|| {
                if decay == 1.0 {
                    0
                } else {
                    backbone_param_depth(&name, blocks).map_or(0, |(depth, last)| last - depth)
                }
            });
            let group = buckets.entry(bucket).or_insert_with(|| {
                let mut g = base.clone();
                if let Some(distance) = bucket {
                    g.name.push_str(".backbone");
                    if decay != 1.0 {
                        g.name.push_str(&format!(".{distance}"));
                    }
                    g = g.lr(base.base_lr * (scale * decay.powi(distance as i32)));
                }
                g
            });
            group.params.push((name, tensor));
            if !mask.is_empty() {
                group.depthwise.push(mask[i]);
            }
        }
        for mut group in buckets.into_values() {
            if !group.depthwise.contains(&true) {
                group.depthwise.clear();
            }
            out.push(group);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vit_block_names_scale_all_twelve_layers_and_ignore_nested_blocks() {
        for prefix in ["backbone.", "backbone.vit."] {
            for block in ["block", "blocks."] {
                let mut expected = vec![
                    (format!("{prefix}patch_embed.proj.weight"), 13),
                    (format!("{prefix}pos_embed"), 13),
                    (format!("{prefix}register_tokens"), 13),
                    (format!("{prefix}norm.weight"), 0),
                    (format!("{prefix}sta_p3.weight"), 0),
                    ("backbone.psa.block0.attn.weight".into(), 0),
                    ("backbone.unknown.block99.weight".into(), 0),
                ];
                for i in 0..12 {
                    expected.push((format!("{prefix}{block}{i}.attn.weight"), 12 - i));
                }
                let params =
                    expected.iter().map(|(n, _)| (n.clone(), folo_core::Tensor::zeros([1]))).collect();
                let groups = split_groups(vec![ParamGroup::new("decay", params).lr(1.0)], 0.25, 0.5);
                for (name, distance) in expected {
                    let g = groups.iter().find(|g| g.params.iter().any(|(n, _)| n == &name)).unwrap();
                    assert_eq!(g.base_lr, 0.25 * 0.5_f64.powi(distance), "{name}");
                }
            }
        }
        assert_eq!(backbone_param_depth("backbone.psa.block0.attn.weight", 12), Some((4, 4)));
        for name in ["head.block0.weight", "backbone.unknown.block0.weight", "backbone.block0x.weight"] {
            assert_eq!(backbone_param_depth(name, 12), None, "{name}");
        }
    }

    #[test]
    fn convnext_depth_follows_the_stages_and_groups_the_long_stage_by_three() {
        for (stage2, last) in [(9, 7), (27, 13)] {
            let mut expected = vec![
                ("backbone.cnx_stem.conv.weight".to_string(), 0),
                ("backbone.cnx_stem.norm.weight".into(), 0),
                ("backbone.cnx_stage0.block2.gamma".into(), 1),
                ("backbone.cnx_down1.conv.weight".into(), 2),
                ("backbone.cnx_stage1.block0.dwconv.weight".into(), 2),
                ("backbone.cnx_down2.norm.weight".into(), 3),
                ("backbone.cnx_down3.conv.weight".into(), last - 1),
                ("backbone.cnx_stage3.block2.pwconv1.weight".into(), last - 1),
                ("backbone.cnx_norm.weight".into(), last),
                ("backbone.cnx_p2.conv.weight".into(), last),
            ];
            expected.extend((0..stage2).map(|j| (format!("backbone.cnx_stage2.block{j}.gamma"), 3 + j / 3)));
            let params = expected.iter().map(|(n, _)| (n.clone(), folo_core::Tensor::zeros([1]))).collect();
            let groups = split_groups(vec![ParamGroup::new("decay", params).lr(1.0)], 0.5, 0.85);
            for (name, depth) in expected {
                assert_eq!(backbone_param_depth(&name, stage2), Some((depth, last)), "{name}");
                let g = groups.iter().find(|g| g.params.iter().any(|(n, _)| n == &name)).unwrap();
                let want = 0.5 * 0.85_f64.powi((last - depth) as i32);
                assert!((g.base_lr - want).abs() < 1e-12, "{name}: {} vs {want}", g.base_lr);
            }
        }
    }

    #[test]
    fn vit_depth_uses_the_deepest_block_across_all_base_groups() {
        let group = |base: &str, names: &[&str]| {
            let params = names.iter().map(|n| (n.to_string(), folo_core::Tensor::zeros([1]))).collect();
            ParamGroup::new(base, params).lr(1.0)
        };
        let names = [
            ("backbone.patch_embed.proj.weight", 13),
            ("backbone.vit.pos_embed", 13),
            ("backbone.register_tokens", 13),
            ("backbone.blocks.0.attn.weight", 12),
            ("backbone.vit.blocks.10.ffn.weight", 2),
            ("backbone.norm.weight", 0),
            ("backbone.sta_p4.weight", 0),
        ];
        let groups = split_groups(
            vec![
                group("decay", &names.map(|x| x.0)),
                group("bias", &["backbone.vit.blocks.11.norm.bias", "head.blocks.15.bias"]),
            ],
            0.25,
            0.5,
        );
        let lr =
            |name: &str| groups.iter().find(|g| g.params.iter().any(|(n, _)| n == name)).unwrap().base_lr;
        for (name, distance) in names {
            assert_eq!(lr(name), 0.25 * 0.5f64.powi(distance), "{name}");
        }
        assert_eq!(lr("backbone.vit.blocks.11.norm.bias"), 0.125);
        assert_eq!(lr("head.blocks.15.bias"), 1.0);
    }

    #[test]
    fn vit_block_names_scale_all_twenty_four_layers_for_dinov2_l() {
        let mut decay_names = vec![
            ("backbone.patch_embed.weight".to_string(), 25),
            ("backbone.pos_embed".to_string(), 25),
            ("backbone.register_tokens".to_string(), 25),
            ("backbone.norm.weight".to_string(), 0),
            ("backbone.sta_s4.conv.weight".to_string(), 0),
            ("backbone.sta_fuse_p3.conv.weight".to_string(), 0),
        ];
        for i in 0..24 {
            decay_names.push((format!("backbone.block{i}.qkv.weight"), 24 - i));
        }
        let bias_names = vec![
            ("backbone.block0.ls1".to_string(), 24),
            ("backbone.block11.ls2".to_string(), 13),
            ("backbone.block23.norm2.bias".to_string(), 1),
            ("head.cls.bias".to_string(), -1),
        ];
        let to_group = |base: &str, items: &[(String, i32)]| {
            let params = items.iter().map(|(n, _)| (n.clone(), folo_core::Tensor::zeros([1]))).collect();
            ParamGroup::new(base, params).lr(1.0)
        };
        let groups =
            split_groups(vec![to_group("decay", &decay_names), to_group("bias", &bias_names)], 0.25, 0.85);
        let lr =
            |name: &str| groups.iter().find(|g| g.params.iter().any(|(n, _)| n == name)).unwrap().base_lr;
        for (name, dist) in decay_names.into_iter().chain(bias_names) {
            let expected = if dist < 0 { 1.0 } else { 0.25 * 0.85_f64.powi(dist) };
            assert!((lr(&name) - expected).abs() < 1e-12, "{name}: got {}, expected {expected}", lr(&name));
        }
    }
}
