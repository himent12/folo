//! Optimizer and parameter-group construction for [`super::Trainer`].

use folo_nn::Module;
use folo_nn::optim::{AdamW, MuSgd, OptimKind, Optimizer, Sgd, StandardGroups};

use super::{ResolvedOptim, TrainConfig};
use crate::error::Result;
use crate::model::Detector;

pub(super) fn build_optimizer(
    cfg: &TrainConfig,
    resolved: ResolvedOptim,
    accumulate: usize,
    model: &Detector,
    adapters: Option<&crate::loss::distill::DistillAdapters>,
    aux_head: Option<&super::AuxBackboneHead>,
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
    let groups = super::backbone_lr::split_groups(groups, cfg.backbone_lr_scale, cfg.backbone_layer_decay);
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
