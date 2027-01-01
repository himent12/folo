//! Optimizer and parameter-group construction for [`super::Trainer`].

use folo_nn::Module;
use folo_nn::optim::{
    AUTO_MUSGD_SCRATCH_WEIGHTS, AdamW, MuSgd, MuSgdWeights, OptimKind, Optimizer, Sgd, StandardGroups,
};

use super::{OptimizerChoice, ResolvedOptim, TrainConfig};
use crate::error::Result;
use crate::model::Detector;

/// What a run that names `musgd` and keeps its default step weights is told, if `auto` would train it with MuSGD and the
/// step weights for runs from scratch (docs/MODEL.md §8.2). Asking `auto` covers start weights, older rules and the
/// backbones that it trains with AdamW.
pub(super) fn step_weight_hint(
    cfg: &TrainConfig,
    resolved: &ResolvedOptim,
    images: usize,
    classes: usize,
) -> Option<String> {
    let (used, scratch) = (MuSgdWeights::default(), AUTO_MUSGD_SCRATCH_WEIGHTS);
    let named = cfg.optimizer == OptimizerChoice::Musgd && resolved.musgd == used;
    let auto = named.then(|| {
        TrainConfig { optimizer: OptimizerChoice::Auto, ..cfg.clone() }.resolve_optimizer(images, classes)
    })?;
    (auto.kind == OptimKind::MuSgd && auto.musgd == scratch).then(|| {
        format!(
            "in short detection tests from scratch, MuSGD did better with the step weights {m} / {s} than with {} / {}: \
             --set musgd.muon={m} --set musgd.sgd={s}. --optimizer auto uses them too, but sets lr0 and momentum itself",
            used.muon, used.sgd, m = scratch.muon, s = scratch.sgd
        )
    })
}

pub(super) fn build_optimizer(
    cfg: &TrainConfig,
    resolved: ResolvedOptim,
    accumulate: usize,
    model: &Detector,
    adapters: Option<&crate::loss::distill::DistillAdapters>,
    aux_head: Option<&super::AuxBackboneHead>,
    lora: Option<&super::lora::LoraRun>,
) -> Result<Box<dyn Optimizer>> {
    let (decoupled, cautious, wd) = cfg.resolved_wd_mode(resolved.kind, accumulate);
    config_error_if!(
        resolved.kind == OptimKind::AdamW && cautious,
        "cautious_wd is supported for SGD and MuSGD only, not AdamW"
    );
    config_error_if!(
        resolved.kind != OptimKind::MuSgd && cfg.cls_lr_close_scale != 1.0,
        "cls_lr_close_scale applies only to MuSGD (which has a separate .cls parameter group)"
    );
    let mut sg = StandardGroups::from_module(model);
    if let Some(lora) = lora {
        lora.restrict(&mut sg);
    }
    for extra in
        [adapters.map(|a| a as &dyn Module), aux_head.map(|a| a as &dyn Module)].into_iter().flatten()
    {
        let eg = StandardGroups::from_module(extra);
        sg.decay.extend(eg.decay);
        sg.bn.extend(eg.bn);
        sg.bias.extend(eg.bias);
        sg.depthwise.extend(eg.depthwise);
    }
    let mut groups = match resolved.kind {
        OptimKind::MuSgd => {
            sg.into_boosted_groups(resolved.lr0, resolved.momentum, wd, is_cls_head_param, cfg.musgd.cls_lr)
        }
        _ => sg.into_groups(resolved.lr0, resolved.momentum, wd),
    };
    if resolved.kind != OptimKind::AdamW && (decoupled || cautious) {
        groups.iter_mut().for_each(|g| (g.decoupled_wd, g.cautious_wd) = (decoupled, cautious));
    }
    if resolved.kind == OptimKind::MuSgd && cfg.musgd.cautious {
        groups.iter_mut().for_each(|g| g.cautious = true);
    }
    let (backbone_lr_scale, backbone_layer_decay) = cfg.resolved_backbone_lr();
    let groups = super::backbone_lr::split_groups(groups, backbone_lr_scale, backbone_layer_decay);
    Ok(match resolved.kind {
        OptimKind::Sgd => Box::new(Sgd::new(groups)?),
        OptimKind::AdamW => Box::new(AdamW::new(groups)?),
        OptimKind::MuSgd => {
            let mut opt = MuSgd::with_ortho_and_geo(groups, resolved.musgd, cfg.musgd.ortho, cfg.musgd.geo)?;
            if let Some(beta2) = cfg.musgd.normuon_beta2 {
                opt = opt.with_normuon(beta2)?;
            }
            Box::new(opt)
        }
    })
}

pub(super) fn is_cls_head_param(name: &str) -> bool {
    name.starts_with("head.cls.")
        || name.starts_with("head.o2o.cls.")
        || (name.starts_with("head.o2o.") && name.contains(".cls."))
        || name.starts_with("aux_head.cls.")
}

#[cfg(test)]
mod tests {
    use crate::train::tests::{small_cfg, synthetic_data};
    use crate::train::{OptimizerChoice, TrainConfig, TrainOptions, Trainer};

    #[test]
    fn vit_sta_optimizer_decays_real_block_names_and_preserves_adapter_rates() {
        let cfg = TrainConfig {
            arch: "folo2-s".into(),
            v2_vit_backbone: Some("vit_t".into()),
            backbone_lr_scale: 0.5,
            backbone_layer_decay: 0.75,
            ema: false,
            ..small_cfg(OptimizerChoice::Adamw)
        };
        let t = Trainer::new(cfg, synthetic_data(4, &["circle"], 1, 0.5), TrainOptions::default()).unwrap();
        let check = |prefix: &str, distance| {
            let mut seen = false;
            for group in t.param_groups() {
                if group.params.iter().any(|(name, _)| name.starts_with(prefix)) {
                    assert_eq!(
                        group.base_lr,
                        t.optimizer().lr0 * (0.5 * 0.75_f64.powi(distance)),
                        "{prefix}"
                    );
                    seen = true;
                }
            }
            assert!(seen, "missing parameters for {prefix}");
        };
        check("backbone.pos_embed", 13);
        check("backbone.patch_embed.", 13);
        for i in 0..12 {
            check(&format!("backbone.block{i}."), 12 - i);
        }
        check("backbone.norm.", 0);
        check("backbone.sta_", 0);
    }

    #[test]
    fn auto_rule_7_vit_scratch_and_transfer_resolve_adamw_and_llrd() {
        use folo_nn::optim::{
            AUTO_VIT_BACKBONE_LAYER_DECAY, AUTO_VIT_BACKBONE_LR_SCALE, AUTO_VIT_LR0, AUTO_VIT_WEIGHT_DECAY,
            OptimKind,
        };
        use folo_test_support::TestDir;

        // 1. Scratch ViT run built from `TrainConfig::for_arch` (which defaults to cautious_wd=true, wd=0.004)
        //    automatically switches to AdamW + wd=0.05 + LLRD (0.5, 0.85) without failing on cautious_wd.
        let scratch_cfg = TrainConfig {
            arch: "folo2-s".into(),
            v2_vit_backbone: Some("vit_t".into()),
            epochs: 1,
            batch: 2,
            nbs: 2,
            imgsz: 64,
            device: "cpu".into(),
            workers: 0,
            ema: false,
            augment: folo_data::AugmentConfig::none(),
            ..TrainConfig::for_arch("folo2-s")
        };
        let t = Trainer::new(scratch_cfg, synthetic_data(4, &["circle"], 1, 0.5), TrainOptions::default())
            .unwrap();
        assert_eq!((t.optimizer().kind, t.optimizer().lr0), (OptimKind::AdamW, AUTO_VIT_LR0));
        let non_bb_decay = t.param_groups().iter().find(|g| g.name == "decay").unwrap();
        assert!((non_bb_decay.weight_decay - AUTO_VIT_WEIGHT_DECAY).abs() < 1e-12);
        assert!(!non_bb_decay.cautious_wd && !non_bb_decay.decoupled_wd);
        let patch_group = t
            .param_groups()
            .iter()
            .find(|g| g.params.iter().any(|(n, _)| n.starts_with("backbone.patch_embed.")))
            .unwrap();
        let want_patch_lr =
            AUTO_VIT_LR0 * (AUTO_VIT_BACKBONE_LR_SCALE * AUTO_VIT_BACKBONE_LAYER_DECAY.powi(13));
        assert!((patch_group.base_lr - want_patch_lr).abs() < 1e-12);

        // Save ViT weights and verify `--weights` transfer inherits `vit_backbone` and auto-selects AdamW + LLRD.
        let dir = TestDir::new("auto-vit-transfer");
        let ckpt = dir.join("vit.folo");
        t.model_v2().unwrap().save(&ckpt).unwrap();

        let transfer_cfg = TrainConfig {
            epochs: 1,
            batch: 2,
            nbs: 2,
            imgsz: 64,
            device: "cpu".into(),
            workers: 0,
            ema: false,
            augment: folo_data::AugmentConfig::none(),
            ..TrainConfig::for_arch("folo2-s")
        };
        let t_xfer = Trainer::new(
            transfer_cfg.clone(),
            synthetic_data(4, &["circle"], 1, 0.5),
            TrainOptions { weights: Some(ckpt.clone()), ..Default::default() },
        )
        .unwrap();
        assert_eq!(t_xfer.config().v2_vit_backbone.as_deref(), Some("vit_t"));
        assert_eq!((t_xfer.optimizer().kind, t_xfer.optimizer().lr0), (OptimKind::AdamW, AUTO_VIT_LR0));
        let xfer_patch = t_xfer
            .param_groups()
            .iter()
            .find(|g| g.params.iter().any(|(n, _)| n.starts_with("backbone.patch_embed.")))
            .unwrap();
        assert!((xfer_patch.base_lr - want_patch_lr).abs() < 1e-12);

        // Explicit `backbone_lr_scale` override on transfer is respected (no default 0.85 decay injected).
        let t_ov = Trainer::new(
            TrainConfig { backbone_lr_scale: 0.2, ..transfer_cfg.clone() },
            synthetic_data(4, &["circle"], 1, 0.5),
            TrainOptions { weights: Some(ckpt.clone()), ..Default::default() },
        )
        .unwrap();
        assert_eq!(t_ov.optimizer().kind, OptimKind::AdamW);
        let ov_patch = t_ov
            .param_groups()
            .iter()
            .find(|g| g.params.iter().any(|(n, _)| n.starts_with("backbone.patch_embed.")))
            .unwrap();
        assert!((ov_patch.base_lr - AUTO_VIT_LR0 * 0.2).abs() < 1e-12);

        // Explicit `weight_decay = 0.0005` and explicit `(1.0, 1.0)` LLRD disable auto substitution on transfer too.
        let t_explicit = Trainer::new(
            TrainConfig {
                weight_decay: 0.0005,
                weight_decay_explicit: true,
                backbone_lr_scale: 1.0,
                backbone_layer_decay: 1.0,
                backbone_lr_explicit: true,
                ..transfer_cfg
            },
            synthetic_data(4, &["circle"], 1, 0.5),
            TrainOptions { weights: Some(ckpt), ..Default::default() },
        )
        .unwrap();
        let exp_decay = t_explicit.param_groups().iter().find(|g| g.name == "decay").unwrap();
        assert!((exp_decay.weight_decay - 0.0005).abs() < 1e-12);
        let exp_patch = t_explicit
            .param_groups()
            .iter()
            .find(|g| g.params.iter().any(|(n, _)| n.starts_with("backbone.patch_embed.")))
            .unwrap();
        assert!((exp_patch.base_lr - AUTO_VIT_LR0).abs() < 1e-12);
    }
}
