//! Optimizer and parameter-group construction for [`super::Trainer`].

use folo_nn::Module;
use folo_nn::optim::{AdamW, MuSgd, OptimKind, Optimizer, ParamGroup, Sgd, StandardGroups};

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
    if cfg.backbone_lr_scale != 1.0 {
        groups = split_backbone_groups(groups, cfg.backbone_lr_scale);
    }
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

fn split_backbone_groups(groups: Vec<ParamGroup>, scale: f64) -> Vec<ParamGroup> {
    let mut out = Vec::with_capacity(groups.len() * 2);
    let mask = |dw: Vec<bool>| if dw.iter().any(|&d| d) { dw } else { Vec::new() };
    for mut g in groups {
        let (params, dw_all) = (std::mem::take(&mut g.params), std::mem::take(&mut g.depthwise));
        let (mut rp, mut rdw, mut bp, mut bdw) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (i, (n, t)) in params.into_iter().enumerate() {
            let dw = dw_all.get(i).copied().unwrap_or(false);
            if n.starts_with("backbone.") {
                bp.push((n, t));
                bdw.push(dw);
            } else {
                rp.push((n, t));
                rdw.push(dw);
            }
        }
        if !rp.is_empty() || bp.is_empty() {
            out.push(ParamGroup { params: rp, depthwise: mask(rdw), ..g.clone() });
        }
        if !bp.is_empty() {
            let lr = g.base_lr * scale;
            out.push(ParamGroup {
                name: format!("{}.backbone", g.name),
                params: bp,
                base_lr: lr,
                lr,
                depthwise: mask(bdw),
                ..g
            });
        }
    }
    out
}
