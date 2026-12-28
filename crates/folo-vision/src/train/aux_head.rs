//! Opt-in training-only auxiliary backbone supervision head ([`AuxBackboneHead`], PGI-Lite / RT-DETRv3
//! style, `docs/MODEL.md` §11.6) for FOLO v1 (`folo-n/s/m/l/x`) and FOLO v2 (`folo2-n/s/m/l/x`).
//!
//! Attaches lightweight decoupled `Conv3×3+BN+SiLU → Conv1×1` box and classification branches directly to
//! backbone `[P3, P4, P5]` taps (`stage3`, `stage4` [+ `area_attn`], `psa` or `stage5`/`sppf`/`hyper`/`aifi`)
//! so direct detection-loss gradients reach every backbone stage without traversing the neck.
//!
//! All tensors live strictly inside [`super::Trainer`] under [`folo_nn::io::Namespace::AuxHead`]
//! (`aux_head.*`) — persisted in training checkpoints for bit-exact `--resume` and excluded from
//! [`crate::model::FoloModel`], [`crate::model::v2::FoloV2Model`], [`folo_nn::ModelEma`], exported weights,
//! ONNX, and LUT1, so inference has **zero** extra parameters, FLOPs, or latency.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor};
use folo_nn::io::ModelConfig;
use folo_nn::{Conv2d, Conv2dConfig, ConvBnAct, Error, Forward, Module, Result, init};

use crate::decode::Anchors;
use crate::loss::{ImageTargets, LossConfig, decode_device_loss_values, encode_detection_loss_device};
use crate::model::Scaling;
use crate::model::blocks::{Init, impl_module_children};
use crate::model::head::Detect;
use crate::model::v2::{FoloV2Config, MAL_CLS_BIAS_PRIOR, ScalingV2};

/// Deterministic RNG salt for [`AuxBackboneHead::from_seed`] so enabling auxiliary supervision never
/// perturbs the main detector's weight-initialisation stream.
const AUX_HEAD_SEED_SALT: u64 = 0x4155_5848_4541_4432; // "AUXHEAD2"

/// Lightweight decoupled auxiliary branch: `Conv3×3+BN+SiLU(c_in → c_mid) → Conv1×1(c_mid → c_out)`.
pub struct AuxBranch {
    /// Spatial `3×3` conv + BatchNorm + SiLU (`conv0.*`).
    pub conv0: ConvBnAct,
    /// Output `1×1` projection with bias (`out.{weight, bias}`).
    pub out: Conv2d,
}

impl AuxBranch {
    fn new(c_in: usize, c_mid: usize, c_out: usize, init_ctx: &mut Init) -> Self {
        let conv0 = init_ctx.conv(c_in, c_mid, 3, 1);
        let out = Conv2d::new(Conv2dConfig::new(c_mid, c_out, 1), init_ctx.rng);
        Self { conv0, out }
    }
}

impl_module_children!(AuxBranch => conv0, out);

impl Forward for AuxBranch {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.conv0.forward(x)?;
        self.out.forward(&h)
    }
}

/// One pyramid level (`p3`, `p4`, or `p5`) of [`AuxBackboneHead`].
pub struct AuxBackboneLevel {
    /// Auxiliary box regression branch (`aux_head.box.{p3,p4,p5}.*`).
    pub box_branch: AuxBranch,
    /// Auxiliary classification branch (`aux_head.cls.{p3,p4,p5}.*`).
    pub cls_branch: AuxBranch,
    /// Spatial stride (`8`, `16`, or `32`).
    pub stride: u32,
}

/// Training-only auxiliary detection head directly supervising FOLO v1/v2 backbone `[P3, P4, P5]` taps.
///
/// Tensor names follow `aux_head.{box,cls}.{p3,p4,p5}.{conv0.{conv.weight,bn.*},out.{weight,bias}}`.
pub struct AuxBackboneHead {
    /// Per-level `[P3, P4, P5]` auxiliary box and classification branches.
    pub levels: [AuxBackboneLevel; 3],
    /// Backbone input channel widths `[C_P3, C_P4, C_P5]`.
    pub in_channels: [usize; 3],
    /// Box branch hidden width (`Detect::box_widths` on v1, `ScalingV2::c_box` on v2).
    pub c_box: usize,
    /// Class branch hidden width (`Detect::cls_width` on v1, `ScalingV2::c_cls` on v2).
    pub c_cls: usize,
    /// DFL bins per side (`reg_max`).
    pub reg_max: usize,
    /// Number of detection classes.
    pub num_classes: usize,
    /// Whether `cls.out.bias` uses [`MAL_CLS_BIAS_PRIOR`] instead of per-level `cls_bias_prior`.
    pub mal_bias_prior: bool,
}

impl AuxBackboneHead {
    /// Construct an [`AuxBackboneHead`] matching `cfg`'s backbone `[P3, P4, P5]` channels and head widths.
    pub fn new(cfg: &FoloV2Config, mal_bias_prior: bool, rng: &mut Rng) -> Result<Self> {
        cfg.validate()?;
        let s = ScalingV2::of(cfg);
        let in_channels = [s.ch(512), s.ch(512), s.ch(1024)];
        let mut init_ctx = Init { rng, bn_eps: cfg.bn_eps, bn_momentum: cfg.bn_momentum };
        let levels = std::array::from_fn(|i| AuxBackboneLevel {
            box_branch: AuxBranch::new(in_channels[i], s.c_box, 4 * cfg.reg_max, &mut init_ctx),
            cls_branch: AuxBranch::new(in_channels[i], s.c_cls, cfg.num_classes, &mut init_ctx),
            stride: cfg.strides[i],
        });
        let head = Self {
            levels,
            in_channels,
            c_box: s.c_box,
            c_cls: s.c_cls,
            reg_max: cfg.reg_max,
            num_classes: cfg.num_classes,
            mal_bias_prior,
        };
        head.reset_priors()?;
        Ok(head)
    }

    /// Deterministically build an [`AuxBackboneHead`] from a run's `seed` without touching the main
    /// model's RNG stream.
    pub fn from_seed(cfg: &FoloV2Config, mal_bias_prior: bool, seed: u64) -> Result<Self> {
        let mut rng = Rng::seed(seed ^ AUX_HEAD_SEED_SALT);
        Self::new(cfg, mal_bias_prior, &mut rng)
    }

    /// Deterministically build an [`AuxBackboneHead`] for either a FOLO v1 (`folo-*`) or FOLO v2 (`folo2-*`)
    /// [`ModelConfig`] from a run's `seed` without touching the main model's RNG stream.
    pub fn from_model_config(cfg: &ModelConfig, mal_bias_prior: bool, seed: u64) -> Result<Self> {
        cfg.validate()?;
        if cfg.is_v2() {
            return Self::from_seed(&FoloV2Config::from_model_config(cfg)?, mal_bias_prior, seed);
        }
        let s = Scaling::of(cfg);
        let in_channels = [s.ch(512), s.ch(512), s.ch(1024)];
        let reg_max = cfg.reg_max as usize;
        let [_, c_box] = Detect::box_widths(s.ch(256), reg_max, cfg.compact_box);
        let c_cls = Detect::cls_width(s.ch(256), cfg.num_classes, cfg.cls_channels);
        let mut rng = Rng::seed(seed ^ AUX_HEAD_SEED_SALT);
        let mut init_ctx = Init { rng: &mut rng, bn_eps: cfg.bn_eps, bn_momentum: cfg.bn_momentum };
        let levels = std::array::from_fn(|i| AuxBackboneLevel {
            box_branch: AuxBranch::new(in_channels[i], c_box, 4 * reg_max, &mut init_ctx),
            cls_branch: AuxBranch::new(in_channels[i], c_cls, cfg.num_classes, &mut init_ctx),
            stride: cfg.strides[i],
        });
        let head =
            Self { levels, in_channels, c_box, c_cls, reg_max, num_classes: cfg.num_classes, mal_bias_prior };
        head.reset_priors()?;
        Ok(head)
    }

    fn cls_prior(&self, stride: u32) -> f32 {
        if self.mal_bias_prior { MAL_CLS_BIAS_PRIOR } else { init::cls_bias_prior(self.num_classes, stride) }
    }

    /// Initialise `box.out.bias = BOX_BIAS_PRIOR` (`2.0`) and `cls.out.bias` to [`MAL_CLS_BIAS_PRIOR`]
    /// or per-level [`init::cls_bias_prior`], matching [`crate::model::v2::LazyAlignHead::reset_priors`].
    pub fn reset_priors(&self) -> Result<()> {
        for l in &self.levels {
            if let Some(b) = &l.box_branch.out.bias {
                init::constant_(b, init::BOX_BIAS_PRIOR)?;
            }
            if let Some(b) = &l.cls_branch.out.bias {
                init::constant_(b, self.cls_prior(l.stride))?;
            }
        }
        Ok(())
    }

    /// Run all three levels on backbone `[P3, P4, P5]` taps, returning `(aux_box_raw, aux_cls_raw)`
    /// with shapes `[B, 4·reg_max, A]` and `[B, num_classes, A]`.
    pub fn forward(&self, feats: [&Tensor; 3]) -> Result<(Tensor, Tensor)> {
        let mut batch = None;
        let mut box_outs = Vec::with_capacity(3);
        let mut cls_outs = Vec::with_capacity(3);
        for (i, &x) in feats.iter().enumerate() {
            let (b, c, h, w) = x.dims4().map_err(|_| {
                Error::Invalid(format!("AuxBackboneHead::forward: level {i} {:?} must be NCHW", x.dims()))
            })?;
            if c != self.in_channels[i] {
                return Err(Error::Invalid(format!(
                    "AuxBackboneHead::forward: level {i} expected {} channels, got {c}",
                    self.in_channels[i]
                )));
            }
            if let Some(b0) = batch
                && b0 != b
            {
                return Err(Error::Invalid(format!(
                    "AuxBackboneHead::forward: level {i} batch {b} != level 0 batch {b0}"
                )));
            }
            batch = Some(b);
            let bx = self.levels[i].box_branch.forward(x)?.reshape([b, 4 * self.reg_max, h * w])?;
            let cx = self.levels[i].cls_branch.forward(x)?.reshape([b, self.num_classes, h * w])?;
            box_outs.push(bx);
            cls_outs.push(cx);
        }
        Ok((Tensor::cat(&box_outs, 2)?, Tensor::cat(&cls_outs, 2)?))
    }
}

impl Module for AuxBackboneHead {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        const BOX_NAMES: [&str; 3] = ["aux_head.box.p3", "aux_head.box.p4", "aux_head.box.p5"];
        const CLS_NAMES: [&str; 3] = ["aux_head.cls.p3", "aux_head.cls.p4", "aux_head.cls.p5"];
        for (i, l) in self.levels.iter().enumerate() {
            f(BOX_NAMES[i], &l.box_branch);
            f(CLS_NAMES[i], &l.cls_branch);
        }
    }
}

/// Encode the GPU detection loss for optional auxiliary backbone outputs without blocking.
pub(super) fn encode_aux_device_loss(
    aux_out: Option<(Tensor, Tensor)>,
    anchors: &Anchors,
    targets: &[ImageTargets],
    loss_cfg: &LossConfig,
) -> crate::error::Result<Option<folo_gpu::detect::DeviceLoss>> {
    let Some((ab, ac)) = aux_out else { return Ok(None) };
    let (dev, _asg) = encode_detection_loss_device(
        &ab.to_dtype(DType::F32)?,
        &ac.to_dtype(DType::F32)?,
        anchors,
        targets,
        loss_cfg,
    )?;
    Ok(Some(dev))
}

/// Check finiteness of an unpacked auxiliary GPU `DeviceLoss::stats` buffer.
pub(super) fn aux_device_stats_finite(stats: &[f32]) -> bool {
    let (tv, items, _, _, ok) = decode_device_loss_values(stats);
    ok && items.is_finite() && tv.is_finite()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::Xyxy;
    use crate::loss::{LossConfig, detection_loss};
    use crate::model::v2::FoloV2Model;
    use folo_nn::io::Namespace;

    fn tiny_targets() -> Vec<ImageTargets> {
        vec![
            ImageTargets { boxes: vec![Xyxy::new(8.0, 8.0, 28.0, 28.0)], labels: vec![0], weights: None },
            ImageTargets {
                boxes: vec![Xyxy::new(20.0, 16.0, 52.0, 48.0), Xyxy::new(4.0, 32.0, 20.0, 56.0)],
                labels: vec![1, 2],
                weights: None,
            },
        ]
    }

    #[test]
    fn aux_head_shapes_priors_and_namespace_across_scales() {
        for (scale, wide_p5, mal) in [
            ("n", false, false),
            ("n", true, true),
            ("s", false, true),
            ("m", false, false),
            ("l", true, true),
            ("x", false, false),
        ] {
            let cfg = FoloV2Config::new(scale, 4).unwrap().with_wide_p5(wide_p5).with_mal_bias_prior(mal);
            let s = ScalingV2::of(&cfg);
            let head = AuxBackboneHead::from_seed(&cfg, mal, 7).unwrap();
            assert_eq!(head.in_channels, [s.ch(512), s.ch(512), s.ch(1024)]);
            assert_eq!((head.c_box, head.c_cls), (s.c_box, s.c_cls));

            let named = head.named_tensors();
            assert!(!named.is_empty());
            for nt in &named {
                assert_eq!(Namespace::of(&nt.name), Namespace::AuxHead, "{}", nt.name);
                assert_eq!(nt.tensor.dtype(), DType::F32, "{}", nt.name);
            }
            for l in &head.levels {
                let bb = l.box_branch.out.bias.as_ref().unwrap().to_vec::<f32>().unwrap();
                assert!(bb.iter().all(|&v| (v - init::BOX_BIAS_PRIOR).abs() < 1e-6));
                let want_cls = if mal { MAL_CLS_BIAS_PRIOR } else { init::cls_bias_prior(4, l.stride) };
                let cb = l.cls_branch.out.bias.as_ref().unwrap().to_vec::<f32>().unwrap();
                assert!(cb.iter().all(|&v| (v - want_cls).abs() < 1e-5), "scale={scale} mal={mal}");
            }
            if scale == "n" {
                let mut rng = Rng::seed(11);
                let feats = [
                    Tensor::randn([2, head.in_channels[0], 8, 8], 0.0, 0.5, &mut rng),
                    Tensor::randn([2, head.in_channels[1], 4, 4], 0.0, 0.5, &mut rng),
                    Tensor::randn([2, head.in_channels[2], 2, 2], 0.0, 0.5, &mut rng),
                ];
                let (bx, cx) = head.forward([&feats[0], &feats[1], &feats[2]]).unwrap();
                assert_eq!((bx.dims(), cx.dims()), (&[2, 64, 84][..], &[2, 4, 84][..]));
            }
        }
    }

    #[test]
    fn aux_head_injects_direct_backbone_gradients_without_neck_flow() {
        let cfg = FoloV2Config::new("n", 4).unwrap().with_area_attn(true).with_aifi_layers(1);
        let model = FoloV2Model::with_rng(cfg.clone(), &mut Rng::seed(3)).unwrap();
        let aux = AuxBackboneHead::from_seed(&cfg, false, 3).unwrap();
        let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(5));

        // Main output from `forward_training_taps` matches plain `forward` (eval mode for deterministic BN).
        model.eval();
        let plain = model.forward(&x).unwrap();
        let tapped = model.forward_training_taps(&x, false).unwrap();
        assert_eq!(plain.box_raw.to_vec::<f32>().unwrap(), tapped.output.box_raw.to_vec::<f32>().unwrap());
        assert_eq!(plain.cls_raw.to_vec::<f32>().unwrap(), tapped.output.cls_raw.to_vec::<f32>().unwrap());

        model.train();
        aux.train();
        let taps = model.forward_training_taps(&x, false).unwrap();
        let (out, bb_taps) = (taps.output, taps.backbone_taps);
        assert_eq!(bb_taps[0].dims(), [2, model.backbone_channels()[0], 8, 8]);
        assert_eq!(bb_taps[1].dims(), [2, model.backbone_channels()[1], 4, 4]);
        assert_eq!(bb_taps[2].dims(), [2, model.backbone_channels()[2], 2, 2]);

        // Compute loss strictly on AuxBackboneHead outputs (zero gradient through neck or main head).
        let (aux_box, aux_cls) = aux.forward([&bb_taps[0], &bb_taps[1], &bb_taps[2]]).unwrap();
        let loss = detection_loss(&aux_box, &aux_cls, &out.anchors, &tiny_targets(), &LossConfig::default())
            .unwrap();
        assert!(loss.is_finite());
        let grads = loss.total.backward().unwrap();

        let has_nonzero = |t: &Tensor| {
            grads
                .get(t)
                .is_some_and(|g| g.to_vec::<f32>().unwrap().iter().any(|v| v.is_finite() && v.abs() > 1e-9))
        };
        for (name, param) in [
            ("stem", &model.backbone.stem.conv.conv.weight),
            ("stage3", &model.backbone.stage3.cv2.conv.weight),
            ("stage4", &model.backbone.stage4.cv2.conv.weight),
            ("area_attn", &model.backbone.area_attn.as_ref().unwrap().gamma1),
            ("stage5", &model.backbone.stage5.cv2.conv.weight),
            ("sppf", &model.backbone.sppf.cv2.conv.weight),
            ("hyper", &model.backbone.hyper.out_proj.conv.weight),
            ("aifi", &model.backbone.aifi.items()[0].gamma1),
        ] {
            assert!(has_nonzero(param), "{name} grad missing");
        }

        for (name, p) in model.neck.named_parameters().into_iter().chain(model.head.named_parameters()) {
            assert!(grads.get(&p).is_none(), "param {name} should have no aux-only grad");
        }
        for (name, p) in aux.named_parameters() {
            let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad for {name}"));
            assert!(g.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()), "non-finite grad for {name}");
        }
    }

    #[test]
    fn aux_head_v1_compact_backbone_gradients_without_neck_flow() {
        let mut mc = ModelConfig::new("n", 4).unwrap();
        mc.compact_box = true;
        mc.cls_channels = Some(80);
        let model = crate::model::FoloModel::with_rng(mc.clone(), &mut Rng::seed(3)).unwrap();
        let aux = AuxBackboneHead::from_model_config(&mc, false, 3).unwrap();
        assert_eq!(aux.in_channels, model.backbone_channels());
        assert_eq!((aux.c_box, aux.c_cls), (32, 80));

        let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(5));
        model.eval();
        let plain = model.forward(&x).unwrap();
        let tapped = model.forward_training_taps(&x, true).unwrap();
        assert_eq!(plain.box_raw.to_vec::<f32>().unwrap(), tapped.output.box_raw.to_vec::<f32>().unwrap());
        assert_eq!(plain.cls_raw.to_vec::<f32>().unwrap(), tapped.output.cls_raw.to_vec::<f32>().unwrap());
        let cf = tapped.cross_features.expect("cross features requested");
        assert_eq!((cf.box_feats[0].dims()[1], cf.cls_feats[0].dims()[1]), (24, 80));

        model.train();
        aux.train();
        let taps = model.forward_training_taps(&x, false).unwrap();
        let (out, bb_taps) = (taps.output, taps.backbone_taps);
        let (aux_box, aux_cls) = aux.forward([&bb_taps[0], &bb_taps[1], &bb_taps[2]]).unwrap();
        let loss = detection_loss(&aux_box, &aux_cls, &out.anchors, &tiny_targets(), &LossConfig::default())
            .unwrap();
        assert!(loss.is_finite());
        let grads = loss.total.backward().unwrap();
        let has_nonzero = |t: &Tensor| {
            grads
                .get(t)
                .is_some_and(|g| g.to_vec::<f32>().unwrap().iter().any(|v| v.is_finite() && v.abs() > 1e-9))
        };
        assert!(has_nonzero(&model.backbone.stem.conv.weight), "v1 stem grad missing");
        assert!(has_nonzero(&model.backbone.stage3.cv2.conv.weight), "v1 stage3 grad missing");
        assert!(has_nonzero(&model.backbone.stage4.cv2.conv.weight), "v1 stage4 grad missing");
        assert!(has_nonzero(&model.backbone.stage5.cv2.conv.weight), "v1 stage5 grad missing");
        assert!(has_nonzero(&model.backbone.sppf.cv2.conv.weight), "v1 sppf grad missing");
        assert!(has_nonzero(&model.backbone.psa.cv2.conv.weight), "v1 psa grad missing");
        for (name, p) in model.neck.named_parameters() {
            assert!(grads.get(&p).is_none(), "v1 neck param {name} should have no aux-only grad");
        }
        for (name, p) in model.head.named_parameters() {
            assert!(grads.get(&p).is_none(), "v1 main head param {name} should have no aux-only grad");
        }
    }

    #[test]
    fn aux_head_cpu_vs_gpu_forward_and_backward_parity() {
        let Some(dev) = crate::test_util::test_gpu() else { return };
        let cfg = FoloV2Config::new("n", 3).unwrap();
        let cpu = AuxBackboneHead::from_seed(&cfg, false, 19).unwrap();
        let mut gpu = AuxBackboneHead::from_seed(&cfg, false, 19).unwrap();
        gpu.to_device(dev).unwrap();
        cpu.train();
        gpu.train();

        let mut rng = Rng::seed(23);
        let cpu_in: [Tensor; 3] = std::array::from_fn(|i| {
            let s = 8 >> i;
            Tensor::randn([2, cpu.in_channels[i], s, s], 0.0, 0.5, &mut rng).requires_grad_()
        });
        let gpu_in = cpu_in.each_ref().map(|t| t.detach().to_device(dev).unwrap().requires_grad_());
        let (cb, cc) = cpu.forward(cpu_in.each_ref()).unwrap();
        let (gb, gc) = gpu.forward(gpu_in.each_ref()).unwrap();
        crate::test_util::assert_tensors_close(&cb, &gb, 2e-4, "aux_box_raw");
        crate::test_util::assert_tensors_close(&cc, &gc, 2e-4, "aux_cls_raw");

        let (anchors, targets) = (crate::decode::make_anchors(64, 64, &[8, 16, 32], 0.5), tiny_targets());
        let l_cpu = detection_loss(&cb, &cc, &anchors, &targets, &LossConfig::default()).unwrap();
        let l_gpu = detection_loss(&gb, &gc, &anchors, &targets, &LossConfig::default()).unwrap();
        assert!((l_cpu.total_value - l_gpu.total_value).abs() < 2e-3);

        let (g_cpu, g_gpu) = (l_cpu.total.backward().unwrap(), l_gpu.total.backward().unwrap());
        let pairs = cpu_in
            .iter()
            .zip(&gpu_in)
            .enumerate()
            .map(|(i, (c, g))| (format!("input_grad[{i}]"), c.clone(), g.clone()))
            .chain(
                cpu.named_parameters()
                    .into_iter()
                    .zip(gpu.named_parameters())
                    .map(|((n, c), (_, g))| (format!("param_grad[{n}]"), c, g)),
            );
        for (tag, cp, gp) in pairs {
            crate::test_util::assert_tensors_close(
                g_cpu.get(&cp).unwrap(),
                g_gpu.get(&gp).unwrap(),
                5e-3,
                &tag,
            );
        }
    }
}
