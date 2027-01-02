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

    fn mk_group(base: &str, names: &[String]) -> ParamGroup {
        ParamGroup::new(base, names.iter().map(|n| (n.clone(), folo_core::Tensor::zeros([1]))).collect())
            .lr(1.0)
    }

    fn lr_of(groups: &[ParamGroup], name: &str) -> f64 {
        groups.iter().find(|g| g.params.iter().any(|(n, _)| n == name)).unwrap().base_lr
    }

    fn assert_lrs(
        groups: &[ParamGroup],
        scale: f64,
        decay: f64,
        items: impl IntoIterator<Item = (String, i32)>,
    ) {
        for (name, dist) in items {
            let want = if dist < 0 { 1.0 } else { scale * decay.powi(dist) };
            assert!((lr_of(groups, &name) - want).abs() < 1e-12, "{name}");
        }
    }

    #[test]
    fn vit_convnext_and_multi_group_backbone_depths() {
        for (prefix, block) in
            ["backbone.", "backbone.vit."].into_iter().flat_map(|p| ["block", "blocks."].map(|b| (p, b)))
        {
            let mut exp: Vec<(String, i32)> = [
                ("patch_embed.proj.weight", 13),
                ("pos_embed", 13),
                ("register_tokens", 13),
                ("norm.weight", 0),
                ("sta_p3.weight", 0),
            ]
            .map(|(k, d)| (format!("{prefix}{k}"), d))
            .into_iter()
            .chain([
                ("backbone.psa.block0.attn.weight".into(), 0),
                ("backbone.unknown.block99.weight".into(), 0),
            ])
            .chain((0..12).map(|i| (format!("{prefix}{block}{i}.attn.weight"), 12 - i)))
            .collect();
            let names: Vec<_> = exp.iter().map(|(n, _)| n.clone()).collect();
            assert_lrs(&split_groups(vec![mk_group("decay", &names)], 0.25, 0.5), 0.25, 0.5, exp.drain(..));
        }
        assert_eq!(backbone_param_depth("backbone.psa.block0.attn.weight", 12), Some((4, 4)));
        for name in ["head.block0.weight", "backbone.unknown.block0.weight", "backbone.block0x.weight"] {
            assert_eq!(backbone_param_depth(name, 12), None, "{name}");
        }
        for (stage2, last) in [(9, 7), (27, 13)] {
            let exp: Vec<(String, usize)> = [
                ("cnx_stem.conv.weight", 0),
                ("cnx_stem.norm.weight", 0),
                ("cnx_stage0.block2.gamma", 1),
                ("cnx_down1.conv.weight", 2),
                ("cnx_stage1.block0.dwconv.weight", 2),
                ("cnx_down2.norm.weight", 3),
                ("cnx_down3.conv.weight", last - 1),
                ("cnx_stage3.block2.pwconv1.weight", last - 1),
                ("cnx_norm.weight", last),
                ("cnx_p2.conv.weight", last),
            ]
            .into_iter()
            .map(|(n, d)| (format!("backbone.{n}"), d))
            .chain((0..stage2).map(|j| (format!("backbone.cnx_stage2.block{j}.gamma"), 3 + j / 3)))
            .collect();
            let names: Vec<_> = exp.iter().map(|(n, _)| n.clone()).collect();
            let groups = split_groups(vec![mk_group("decay", &names)], 0.5, 0.85);
            for (name, depth) in &exp {
                assert_eq!(backbone_param_depth(name, stage2), Some((*depth, last)), "{name}");
            }
            assert_lrs(&groups, 0.5, 0.85, exp.into_iter().map(|(n, d)| (n, (last - d) as i32)));
        }
        let d12 = [
            ("backbone.patch_embed.proj.weight", 13),
            ("backbone.vit.pos_embed", 13),
            ("backbone.register_tokens", 13),
            ("backbone.blocks.0.attn.weight", 12),
            ("backbone.vit.blocks.10.ffn.weight", 2),
            ("backbone.norm.weight", 0),
            ("backbone.sta_p4.weight", 0),
        ];
        let b12 = [("backbone.vit.blocks.11.norm.bias", 1), ("head.blocks.15.bias", -1)];
        let g12 = split_groups(
            vec![mk_group("decay", &d12.map(|x| x.0.into())), mk_group("bias", &b12.map(|x| x.0.into()))],
            0.25,
            0.5,
        );
        assert_lrs(&g12, 0.25, 0.5, d12.into_iter().chain(b12).map(|(n, d)| (n.into(), d)));

        let d24: Vec<(String, i32)> = [
            ("backbone.patch_embed.weight", 25),
            ("backbone.pos_embed", 25),
            ("backbone.register_tokens", 25),
            ("backbone.norm.weight", 0),
            ("backbone.sta_s4.conv.weight", 0),
            ("backbone.sta_fuse_p3.conv.weight", 0),
        ]
        .into_iter()
        .map(|(n, d)| (n.into(), d))
        .chain((0..24).map(|i| (format!("backbone.block{i}.qkv.weight"), 24 - i)))
        .collect();
        let b24: Vec<(String, i32)> = [
            ("backbone.block0.ls1", 24),
            ("backbone.block11.ls2", 13),
            ("backbone.block23.norm2.bias", 1),
            ("head.cls.bias", -1),
        ]
        .map(|(n, d)| (n.into(), d))
        .into();
        let g24 = split_groups(
            vec![
                mk_group("decay", &d24.iter().map(|x| x.0.clone()).collect::<Vec<_>>()),
                mk_group("bias", &b24.iter().map(|x| x.0.clone()).collect::<Vec<_>>()),
            ],
            0.25,
            0.85,
        );
        assert_lrs(&g24, 0.25, 0.85, d24.into_iter().chain(b24));
    }
}
