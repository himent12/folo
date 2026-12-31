//! First-class zero-teacher training recipes ([`TrainRecipe`]) for [`TrainConfig`].

use serde::{Deserialize, Serialize};

use super::{LrScheduleKind, OptimizerChoice, TrainConfig};
use crate::error::{Error, Result};

/// Built-in zero-teacher training recipe presets for [`TrainConfig::for_recipe`].
///
/// Every recipe is pure zero-teacher (no external teacher weights or VFM banks required) and
/// can be overridden field-by-field via explicit CLI flags or `--set KEY=VALUE`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TrainRecipe {
    /// Default unified training recipe ([`TrainConfig::for_arch`]); supports `folo-*` and `folo2-*`.
    #[default]
    Standard,
    /// Pure zero-teacher FOLO v2 CNN frontier recipe (`folo2-*` only).
    ///
    /// Enables Looped-FDR (`2` loops + cls-context + 4-edge bilinear sampling), mHC neck,
    /// IoU head, FullPAD-Lite, `SparseQueryRefiner` (`K = 300`, `2` layers, CDN + aux),
    /// MAL (`gamma = 1.5`), DFL-OT (`0.25`), GoLSD (`0.5`), eps-free STAL (`16 px`),
    /// LSJ (`0.1..=2.0`, 6-epoch taper), multi-scale (`0.25`, interval `16`),
    /// `keep_last_epochs = 5`, Power EMA, and cosine LR decay.
    Frontier,
    /// Pure zero-teacher FOLO v2 ViT+STA frontier recipe (`folo2-*` only).
    ///
    /// Builds on [`Self::Frontier`] with a scale-matched ViT+STA backbone (`vit_t` for `n`/`s`,
    /// `dinov2_s_reg4` for `m`/`l`/`x`; [`Self::vit_backbones_for_scale`] lists the larger choices for
    /// `v2_vit_backbone`), Rich-STA detail refinement, per-block gradient checkpointing, and `optimizer = auto`
    /// (`auto_rule >= 7` auto-resolves AdamW `lr0 = 5e-4`, `wd = 0.05`, `backbone_lr_scale = 0.5`,
    /// and `backbone_layer_decay = 0.85`).
    Vit,
    /// Pure zero-teacher FOLO v2 ConvNeXt recipe (`folo2-*` only).
    ///
    /// [`Self::Frontier`] with a scale-matched ConvNeXt backbone (`convnext_t` for `n`/`s`/`m`, `convnext_s` for
    /// `l`, `convnext_b` for `x`), per-block gradient checkpointing, and the same `optimizer = auto` AdamW and
    /// layer-wise LR decay as [`Self::Vit`]. Start it from a converted checkpoint
    /// (`scripts/convert_backbone.py`) with `--weights`.
    ConvNeXt,
}

impl TrainRecipe {
    /// Canonical lowercase name (`"standard"`, `"frontier"`, `"vit"`, `"convnext"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Frontier => "frontier",
            Self::Vit => "vit",
            Self::ConvNeXt => "convnext",
        }
    }

    /// Scale-matched ViT+STA backbone for [`Self::Vit`]: `vit_t` on `n`/`s`, `dinov2_s_reg4` on `m`/`l`/`x`.
    pub fn vit_backbone_for_scale(scale: &str) -> Result<&'static str> {
        Ok(Self::vit_backbones_for_scale(scale)?[0])
    }

    /// ViT+STA backbones that suit `scale`, smallest first. The first one is the [`Self::Vit`] default; pick a
    /// larger one with `--set v2_vit_backbone=NAME` or by starting from weights that have it.
    pub fn vit_backbones_for_scale(scale: &str) -> Result<&'static [&'static str]> {
        match scale {
            "n" | "s" => Ok(&["vit_t", "dinov2_s_reg4"]),
            "m" => Ok(&["dinov2_s_reg4"]),
            "l" => Ok(&["dinov2_s_reg4", "dinov2_b_reg4"]),
            "x" => Ok(&["dinov2_s_reg4", "dinov2_b_reg4", "dinov2_l_reg4"]),
            other => Err(unknown_scale(other)),
        }
    }

    /// Scale-matched backbone for [`Self::ConvNeXt`]: `convnext_t` on `n`/`s`/`m`, `convnext_s` on `l`,
    /// `convnext_b` on `x`.
    pub fn convnext_backbone_for_scale(scale: &str) -> Result<&'static str> {
        match scale {
            "n" | "s" | "m" => Ok("convnext_t"),
            "l" => Ok("convnext_s"),
            "x" => Ok("convnext_b"),
            other => Err(unknown_scale(other)),
        }
    }
}

fn unknown_scale(scale: &str) -> Error {
    Error::Config(format!("unknown FOLO scale `{scale}` (expected n, s, m, l, or x)"))
}

impl std::fmt::Display for TrainRecipe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for TrainRecipe {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "standard" => Ok(Self::Standard),
            "frontier" => Ok(Self::Frontier),
            "vit" => Ok(Self::Vit),
            "convnext" => Ok(Self::ConvNeXt),
            other => Err(Error::Config(format!(
                "unknown training recipe `{other}` (expected standard, frontier, vit, or convnext)"
            ))),
        }
    }
}

impl TrainConfig {
    /// Build a zero-teacher training configuration for `arch` and `recipe` with `optimizer = auto`.
    pub fn for_recipe(arch: impl Into<String>, recipe: TrainRecipe) -> Result<Self> {
        Self::for_recipe_and_optimizer(arch, recipe, OptimizerChoice::Auto)
    }

    /// Like [`Self::for_recipe`], respecting an explicit [`OptimizerChoice`].
    pub fn for_recipe_and_optimizer(
        arch: impl Into<String>,
        recipe: TrainRecipe,
        optimizer: OptimizerChoice,
    ) -> Result<Self> {
        let arch = arch.into();
        if recipe == TrainRecipe::Standard {
            return Ok(Self::for_arch_and_optimizer(arch, optimizer));
        }
        let (is_v2, scale) = super::super::auto_batch::parse_arch(&arch)?;
        if !is_v2 {
            return Err(Error::Config(format!(
                "recipe `{recipe}` requires a FOLO v2 architecture (`folo2-n`..`folo2-x`), got `{arch}`"
            )));
        }
        let mut cfg = Self::for_arch_and_optimizer(arch.clone(), optimizer);
        cfg.v2_fdr_loops = Some(2);
        cfg.v2_fdr_cls_ctx = Some(true);
        cfg.v2_fdr_edge_sample = Some(true);
        cfg.v2_mhc_neck = Some(true);
        cfg.v2_iou_head = Some(true);
        cfg.v2_fullpad = Some(true);
        cfg.v2_sparse_refine_k = Some(300);
        cfg.v2_sparse_refine_layers = Some(2);
        cfg.sparse_cdn_gain = 1.0;
        cfg.sparse_aux_gain = 0.5;
        cfg.loss.mal_gamma = 1.5;
        cfg.loss.dfl_ot_weight = 0.25;
        cfg.loss.golsd_weight = 0.5;
        cfg.loss.tal.eps_free = true;
        cfg.loss.tal.stal_min_px = 16.0;
        cfg.augment.scale_min = Some(0.1);
        cfg.augment.scale_max = Some(2.0);
        cfg.augment.decay_epochs = 6;
        cfg.multi_scale = 0.25;
        cfg.multi_scale_interval = 16;
        cfg.keep_last_epochs = 5;
        cfg.ema_mode = folo_nn::EmaMode::Power;
        cfg.cos_lr = true;
        cfg.lr_schedule = LrScheduleKind::Cosine;

        match recipe {
            TrainRecipe::Vit => {
                cfg.v2_vit_backbone = Some(TrainRecipe::vit_backbone_for_scale(scale)?.into());
                cfg.v2_sta_rich = Some(true);
            }
            TrainRecipe::ConvNeXt => {
                cfg.v2_convnext_backbone = Some(TrainRecipe::convnext_backbone_for_scale(scale)?.into());
            }
            TrainRecipe::Standard | TrainRecipe::Frontier => {}
        }
        if matches!(recipe, TrainRecipe::Vit | TrainRecipe::ConvNeXt) {
            cfg.grad_checkpoint = true;
            if optimizer == OptimizerChoice::Auto {
                cfg.decoupled_wd = false;
                cfg.cautious_wd = false;
                cfg.weight_decay = folo_nn::optim::AUTO_VIT_WEIGHT_DECAY;
                cfg.weight_decay_explicit = true;
                cfg.backbone_lr_scale = folo_nn::optim::AUTO_VIT_BACKBONE_LR_SCALE;
                cfg.backbone_layer_decay = folo_nn::optim::AUTO_VIT_BACKBONE_LAYER_DECAY;
                cfg.backbone_lr_explicit = true;
            }
        }
        Ok(cfg)
    }
}
