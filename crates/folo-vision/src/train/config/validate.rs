//! Validation and device-string resolution for [`TrainConfig`].

use folo_core::Device;
use folo_nn::optim::AUTO_RULE;

use super::TrainConfig;
use crate::error::{Error, Result};

impl TrainConfig {
    /// Whether any `v2_*` architecture override is explicitly set on this config.
    pub(crate) fn has_v2_overrides(&self) -> bool {
        [
            self.v2_plus,
            self.v2_iou_head,
            self.v2_spd_stem,
            self.v2_fullpad,
            self.v2_mhc_neck,
            self.v2_wide_p5,
            self.v2_spatial_pe,
            self.v2_area_attn,
            self.v2_fdr_cls_ctx,
            self.v2_fdr_edge_sample,
            self.v2_sparse_refine_iter,
            self.v2_sta_rich,
        ]
        .iter()
        .any(Option::is_some)
            || self.v2_fdr_loops.is_some()
            || self.v2_aifi_layers.is_some()
            || self.v2_vit_backbone.is_some()
            || self.v2_convnext_backbone.is_some()
            || self.v2_sparse_refine_k.is_some()
            || self.v2_sparse_refine_layers.is_some()
    }

    /// Check every field against docs/API.md's limits and MODEL.md §8.1.
    pub fn validate(&self) -> Result<()> {
        macro_rules! check {
            ($cond:expr, $($arg:tt)+) => { if !$cond { return Err(Error::Config(format!($($arg)+))); } };
        }
        let arch = super::super::auto_batch::parse_arch(&self.arch)?;
        check!(self.compact_box != Some(true) || arch == (false, "n"), "compact_box requires folo-n");
        if let Some(c) = self.cls_channels {
            check!(!arch.0, "cls_channels requires a v1 folo-* model");
            check!((1..=4096).contains(&c), "cls_channels must be in 1..=4096, got {c}");
        }
        let (m, l) = (&self.musgd, &self.loss);
        let (lo, hi) = (super::super::MIN_AUTO_BATCH_UTILIZATION, super::super::MAX_AUTO_BATCH_UTILIZATION);
        for (k, v, min, max) in [
            ("epochs", self.epochs as usize, 1, 10_000),
            ("batch", self.batch, 1, 1024),
            ("val_batch", self.val_batch, 0, 4096),
            ("auto_rule", self.auto_rule as usize, 1, AUTO_RULE as usize),
            ("keep_last_epochs", self.keep_last_epochs as usize, 0, 100),
            ("sparse_cdn_groups", self.sparse_cdn_groups, 1, crate::model::v2::SPARSE_CDN_MAX_GROUPS),
        ] {
            check!((min..=max).contains(&v), "{k} must be in {min}..={max}, got {v}");
        }
        for (k, v, max) in [
            ("dfl_margin", self.dfl_margin.map(|x| x as usize), 4),
            ("v2_fdr_loops", self.v2_fdr_loops, 8),
            ("v2_aifi_layers", self.v2_aifi_layers, 4),
            ("v2_sparse_refine_layers", self.v2_sparse_refine_layers, 4),
        ] {
            if let Some(v) = v {
                check!(v <= max, "{k} must be in 0..={max}, got {v}");
            }
        }
        if let Some(k) = self.v2_sparse_refine_k {
            check!(k == 0 || (16..=512).contains(&k), "v2_sparse_refine_k must be 0 or in 16..=512, got {k}");
        }
        check!(
            !(self.v2_sparse_refine_layers.unwrap_or(0) > 0
                && (self.v2_sparse_refine_k == Some(0)
                    || (self.v2_sparse_refine_k.is_none() && !self.transfer))),
            "v2_sparse_refine_layers requires v2_sparse_refine_k in 16..=512"
        );
        check!(
            !(self.v2_sparse_refine_iter == Some(true)
                && (self.v2_sparse_refine_k == Some(0)
                    || (self.v2_sparse_refine_k.is_none() && !self.transfer)
                    || self.v2_sparse_refine_layers.is_some_and(|l| l < 2)
                    || (self.v2_sparse_refine_layers.is_none() && !self.transfer))),
            "v2_sparse_refine_iter requires v2_sparse_refine_k in 16..=512 and v2_sparse_refine_layers in 2..=4"
        );
        if let Some(s) = self.max_time_secs {
            check!(s.is_finite() && s > 0.0, "max_time_secs must be a positive number of seconds, got {s}");
        }
        check!(
            self.fraction > 0.0 && self.fraction <= 1.0,
            "fraction must be above 0 and at most 1, got {}",
            self.fraction
        );
        check!(
            self.classes.as_ref().is_none_or(|c| !c.is_empty()),
            "classes must name at least one class; leave it out to train on all of them"
        );
        if let Some(w) = &self.cls_weights {
            check!(
                w.iter().all(|w| w.is_finite() && *w >= 0.0) && w.iter().any(|&w| w > 0.0),
                "cls_weights must be finite numbers >= 0, at least one of them above 0, got {w:?}"
            );
            check!(self.auto_cls_weights == 0.0, "use cls_weights or auto_cls_weights, not both");
        }
        check!(
            (0.0..=1.0).contains(&self.auto_cls_weights),
            "auto_cls_weights must be in 0..=1, got {}",
            self.auto_cls_weights
        );
        for (k, v) in [
            ("nbs", self.nbs),
            ("restarts_cycles", self.restarts_cycles),
            ("multi_scale_interval", self.multi_scale_interval),
        ] {
            check!(v >= 1, "{k} must be at least 1, got {v}");
        }
        check!(
            self.imgsz.is_multiple_of(32) && (64..=4096).contains(&self.imgsz),
            "imgsz must be a multiple of 32 in 64..=4096 for training, got {}",
            self.imgsz
        );
        check!(self.lr0 > 0.0 && self.lr0 < 10.0, "lr0 must be in (0, 10), got {}", self.lr0);
        check!(self.lrf > 0.0 && self.lrf <= 1.0, "lrf must be in (0, 1], got {}", self.lrf);
        for (name, v) in [("momentum", self.momentum), ("warmup_momentum", self.warmup_momentum)] {
            check!((0.0..1.0).contains(&v), "{name} must be in [0, 1), got {v}");
        }
        check!(
            l.tal.topk > 0 && l.tal.topk2 != Some(0),
            "loss.tal.topk and loss.tal.topk2 must be at least 1"
        );
        check!(
            self.auto_batch_target.is_finite() && (lo..=hi).contains(&self.auto_batch_target),
            "auto_batch_target must be a finite number in {lo}..={hi}, got {}",
            self.auto_batch_target
        );
        check!(
            !((self.sparse_aux_gain > 0.0 || self.sparse_cdn_gain > 0.0)
                && (!self.is_v2()
                    || self.v2_sparse_refine_k == Some(0)
                    || (self.v2_sparse_refine_k.is_none() && !self.transfer))),
            "sparse_aux_gain / sparse_cdn_gain require a folo2-* model with v2_sparse_refine_k in 16..=512"
        );
        check!(
            !(self.sparse_aux_gain > 0.0
                && (self.v2_sparse_refine_layers.is_some_and(|layers| layers <= 1)
                    || (self.v2_sparse_refine_layers.is_none() && !self.transfer))),
            "sparse_aux_gain requires v2_sparse_refine_layers in 2..=4"
        );
        check!(
            self.is_v2() || self.sparse_cdn_groups == crate::model::v2::DEFAULT_SPARSE_CDN_GROUPS,
            "sparse_cdn_groups applies only to folo2-* models"
        );
        for (k, v, rlo, rhi) in [
            ("wsd_decay_fraction", self.wsd_decay_fraction, 0.01f32, 0.95f32),
            ("aux_head_gain", self.aux_head_gain, 0.0, 10.0),
            ("sparse_aux_gain", self.sparse_aux_gain, 0.0, 10.0),
            ("sparse_cdn_gain", self.sparse_cdn_gain, 0.0, 10.0),
            ("multi_scale", self.multi_scale, 0.0, 0.5),
            ("repeat_factor_t", self.repeat_factor_t, 0.0, 1.0),
        ] {
            check!(
                v.is_finite() && (rlo..=rhi).contains(&v),
                "{k} must be a finite number in {rlo}..={rhi}, got {v}"
            );
        }
        check!(
            self.is_v2() || !self.has_v2_overrides(),
            "v2_plus / v2_iou_head / v2_spd_stem / v2_fullpad / v2_fdr_loops / v2_mhc_neck / v2_wide_p5 / v2_spatial_pe / v2_area_attn / v2_aifi_layers / v2_fdr_cls_ctx / v2_fdr_edge_sample / v2_vit_backbone / v2_convnext_backbone / v2_sta_rich / v2_sparse_refine_k / v2_sparse_refine_layers / v2_sparse_refine_iter apply only to folo2-* models"
        );
        check!(
            !(self.v2_fdr_edge_sample == Some(true) && self.v2_fdr_loops == Some(0)),
            "v2_fdr_edge_sample requires v2_fdr_loops > 0"
        );
        check!(
            !(self.v2_sta_rich == Some(true) && self.v2_vit_backbone.is_none() && !self.transfer),
            "v2_sta_rich requires v2_vit_backbone"
        );
        if let Some(cnx) = &self.v2_convnext_backbone {
            check!(
                folo_nn::io::VALID_CONVNEXT_BACKBONES.contains(&cnx.as_str()),
                "v2_convnext_backbone: unknown `{cnx}` (expected {})",
                folo_nn::io::VALID_CONVNEXT_BACKBONES.join(", ")
            );
            check!(
                self.v2_vit_backbone.is_none() && self.v2_sta_rich != Some(true),
                "v2_convnext_backbone cannot be combined with v2_vit_backbone or v2_sta_rich"
            );
            check!(
                self.v2_wide_p5 != Some(true)
                    && self.v2_spatial_pe != Some(true)
                    && self.v2_area_attn != Some(true)
                    && self.v2_aifi_layers.unwrap_or(0) == 0,
                "v2_convnext_backbone cannot be combined with CNN backbone extensions (v2_wide_p5, v2_spatial_pe, v2_area_attn, v2_aifi_layers)"
            );
        }
        if let Some(vit) = &self.v2_vit_backbone {
            check!(
                folo_nn::io::VALID_VIT_BACKBONES.contains(&vit.as_str()),
                "v2_vit_backbone: unknown `{vit}` (expected {})",
                folo_nn::io::VALID_VIT_BACKBONES.join(", ")
            );
            check!(
                self.v2_wide_p5 != Some(true)
                    && self.v2_spatial_pe != Some(true)
                    && self.v2_area_attn != Some(true)
                    && self.v2_aifi_layers.unwrap_or(0) == 0,
                "v2_vit_backbone cannot be combined with CNN backbone extensions (v2_wide_p5, v2_spatial_pe, v2_area_attn, v2_aifi_layers)"
            );
        }
        if let Some(beta2) = m.normuon_beta2 {
            folo_nn::optim::NorMuonConfig::new(beta2)
                .validate()
                .map_err(|e| Error::Config(format!("musgd.normuon_beta2: {e}")))?;
        }
        for (k, v) in [
            ("weight_decay", self.weight_decay),
            ("warmup_epochs", self.warmup_epochs),
            ("warmup_bias_lr", self.warmup_bias_lr),
            ("clip_grad_norm", self.clip_grad_norm),
            ("ema_run_fraction", self.ema_run_fraction),
            ("musgd.muon", m.muon),
            ("musgd.sgd", m.sgd),
            ("musgd.cls_lr", m.cls_lr),
            ("loss.box_gain", l.box_gain as f64),
            ("loss.cls_gain", l.cls_gain as f64),
            ("loss.dfl_gain", l.dfl_gain as f64),
            ("loss.tal.alpha", l.tal.alpha as f64),
            ("loss.tal.beta", l.tal.beta as f64),
            ("loss.tal.min_box_size", l.tal.min_box_size as f64),
            ("iou_loss_gain", self.iou_loss_gain as f64),
        ]
        .into_iter()
        .chain(self.wd_eff.map(|v| ("wd_eff", v)))
        .chain(self.transfer_bias_lr_cap.map(|v| ("transfer_bias_lr_cap", f64::from(v))))
        {
            check!(v.is_finite() && v >= 0.0, "{k} must be a finite number >= 0, got {v}");
        }
        for (k, v) in [
            ("loss.tal.eps", l.tal.eps as f64),
            ("cls_lr_close_scale", self.cls_lr_close_scale),
            ("backbone_lr_scale", self.backbone_lr_scale),
        ] {
            check!(v.is_finite() && v > 0.0, "{k} must be a finite number > 0, got {v}");
        }
        check!(
            self.backbone_layer_decay > 0.0 && self.backbone_layer_decay <= 1.0,
            "backbone_layer_decay must be in (0, 1], got {}",
            self.backbone_layer_decay
        );
        self.augment.validate().map_err(|e| Error::Config(format!("augment: {e}")))?;
        l.validate_params().map_err(Error::Config)?;
        if let Some(d) = &self.distill {
            d.validate().map_err(Error::Config)?;
        }
        if let Some(lora) = self.lora_config() {
            lora.validate()
                .map_err(|e| Error::Config(format!("lora_rank / lora_alpha / lora_target: {e}")))?;
            check!(self.lora_rank <= 1024, "lora_rank must be in 0..=1024, got {}", self.lora_rank);
            check!(
                !self.gauge_norm,
                "gauge_norm rescales the pretrained weights, which a LoRA run (lora_rank > 0) must keep as they are"
            );
        }
        self.trackers.validate().map_err(|e| Error::Config(format!("trackers: {e}")))?;
        super::super::resolve_devices(&self.device)?;
        Ok(())
    }
}

/// Parse a device string: `cpu`, `gpu` (= `gpu:0`), `gpu:<n>`, or `auto` (the GPU when there is one, else the CPU). A
/// software GPU adapter counts for `auto` only when `FOLO_GPU_ADAPTER` asks for it ([`folo_gpu::auto_may_use`]).
pub fn resolve_device(s: &str) -> Result<Device> {
    let gpu = |i: usize| {
        let d = Device::Gpu(i);
        folo_core::backend::backend(d).map(|_| d).map_err(|_| super::super::device_not_found(d))
    };
    match s.trim().to_ascii_lowercase().as_str() {
        "cpu" => Ok(Device::Cpu),
        "auto" | "" => Ok(super::super::device::auto_device()),
        "gpu" | "cuda" => gpu(0),
        other => match other
            .strip_prefix("gpu:")
            .or_else(|| other.strip_prefix("cuda:"))
            .and_then(|n| n.parse().ok())
        {
            Some(i) => gpu(i),
            None => Err(Error::Config(format!("device must be auto, cpu or gpu:<n>, got `{s}`"))),
        },
    }
}
