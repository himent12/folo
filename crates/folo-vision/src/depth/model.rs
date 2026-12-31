//! [`FoloDepthModel`]: the backbone and neck of a FOLO detector with a decoder that predicts a depth per pixel.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_nn::io::ModelConfig;
use folo_nn::{Conv2d, Conv2dConfig, ConvBnAct, Forward, Mode, Module, ModuleList};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::model::blocks::{Fuse, Init, impl_fuse, impl_module_children};
use crate::model::v2::{FoloV2Model, FullPadGate, V2Backbone, space_to_depth_2x2};
use crate::model::{Detector, FoloModel, check_model_input};

/// Input pixels per predicted depth, along each side.
pub const DEPTH_STRIDE: u32 = 4;
/// Name of the detector part that a depth model leaves out.
const HEAD: &str = "head";
/// Smallest decoder width.
const MIN_WIDTH: usize = 32;

/// The depths a model can predict, in the unit of its training data (metres for metric data).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DepthRange {
    /// Smallest depth, above 0.
    pub min_depth: f32,
    /// Largest depth.
    pub max_depth: f32,
}

impl Default for DepthRange {
    /// 0.1 to 10 metres, the usual range of indoor data such as NYU Depth v2. KITTI uses 0.001 to 80.
    fn default() -> Self {
        DepthRange { min_depth: 0.1, max_depth: 10.0 }
    }
}

impl DepthRange {
    /// Fails unless `0 < min_depth < max_depth`, both finite.
    pub fn check(&self) -> Result<()> {
        config_error_if!(
            !(self.min_depth > 0.0 && self.min_depth < self.max_depth && self.max_depth.is_finite()),
            "a depth range needs 0 < min_depth < max_depth, got {} to {}",
            self.min_depth,
            self.max_depth
        );
        Ok(())
    }

    /// Whether `depth` was measured and lies in the range.
    pub fn contains(&self, depth: f32) -> bool {
        // Not true for a NaN.
        depth >= self.min_depth && depth <= self.max_depth
    }

    /// `min_depth + (max_depth - min_depth) * sigmoid(logits)`, in `F32`.
    pub(crate) fn depth_of(&self, logits: &Tensor) -> Result<Tensor> {
        let unit = logits.to_dtype(DType::F32)?.sigmoid()?;
        Ok(unit.mul_scalar(self.max_depth - self.min_depth)?.add_scalar(self.min_depth)?)
    }
}

/// One step from a coarse level to the next finer one. Tensor names: `lateral.*`, `fuse.*`.
pub struct FusionStage {
    /// `Conv(level → width, 1)`, the skip connection.
    pub lateral: ConvBnAct,
    /// `Conv(width → width, 3)`, added to its input.
    pub fuse: ConvBnAct,
}

impl_module_children!(FusionStage => lateral, fuse);
impl_fuse!(FusionStage => lateral, fuse);

impl FusionStage {
    fn forward(&self, coarse: &Tensor, level: &Tensor) -> folo_nn::Result<Tensor> {
        let y = coarse.upsample_nearest2d(2)?.add(&self.lateral.forward(level)?)?;
        Ok(self.fuse.forward(&y)?.add(&y)?)
    }
}

/// A light version of the decoder of DPT: it goes from the coarsest level to the finest, doubles the resolution at each
/// step and adds the next level.
///
/// Tensor names: `entry.*`, `stage{i}.*` from coarse to fine, `refine.*`, `out.{weight, bias}`.
pub struct DepthDecoder {
    /// `Conv(P5 → width, 1)`.
    pub entry: ConvBnAct,
    /// The steps to P4 and P3, and to P2 when there is one.
    pub stages: ModuleList<FusionStage>,
    /// `Conv(width → width, 3)` at a quarter of the input's resolution.
    pub refine: ConvBnAct,
    /// `Conv2d(width → 1, 1)` with bias.
    pub out: Conv2d,
}

impl_module_children!(DepthDecoder => entry, (flat stages), refine, out);
impl_fuse!(DepthDecoder => entry, stages, refine);

impl DepthDecoder {
    /// A decoder for levels of `channels` channels, coarsest first.
    fn new(channels: &[usize], width: usize, init: &mut Init) -> Self {
        let stage = |&c: &usize| FusionStage {
            lateral: init.conv(c, width, 1, 1),
            fuse: init.conv(width, width, 3, 1),
        };
        let stages = ModuleList::with_prefix("stage", channels[1..].iter().map(stage).collect());
        DepthDecoder {
            entry: init.conv(channels[0], width, 1, 1),
            stages,
            refine: init.conv(width, width, 3, 1),
            out: Conv2d::new(Conv2dConfig::new(width, 1, 1), init.rng),
        }
    }

    /// Channels between the stages.
    pub fn width(&self) -> usize {
        self.out.config().in_channels
    }

    /// Whether the finest level is P3, which has half the resolution of the output.
    pub(crate) fn upsamples_last(&self) -> bool {
        self.stages.len() == 2
    }

    /// Logits `[B, 1, H / 4, W / 4]` for the levels of an image, coarsest first.
    fn forward(&self, levels: &[Tensor]) -> folo_nn::Result<Tensor> {
        let mut y = self.entry.forward(&levels[0])?;
        for (stage, level) in self.stages.iter().zip(&levels[1..]) {
            y = stage.forward(&y, level)?;
        }
        if self.upsamples_last() {
            y = y.upsample_nearest2d(2)?;
        }
        self.out.forward(&self.refine.forward(&y)?)
    }
}

/// A monocular depth model: the backbone and neck of any FOLO detector (v1 or v2) and a [`DepthDecoder`].
///
/// Its tensors are the detector's `backbone.*` and `neck.*` under their usual names, then `depth.*`. The detection head
/// is not part of the model: it does not run, does not learn and is not saved.
pub struct FoloDepthModel {
    /// Gives the config, the backbone and the neck. Its head stays unused.
    detector: Detector,
    decoder: DepthDecoder,
    range: DepthRange,
}

impl Module for FoloDepthModel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        self.detector.visit_children(&mut |name, m| {
            if name != HEAD {
                f(name, m);
            }
        });
        f("depth", &self.decoder);
    }
    fn mode(&self) -> Option<&Mode> {
        self.detector.mode()
    }
}

impl FoloDepthModel {
    /// A model with fresh weights.
    pub fn new(config: &ModelConfig, range: DepthRange, rng: &mut Rng) -> Result<Self> {
        Self::from_detector(Detector::from_model_config(config, rng)?, range, rng)
    }

    /// Takes the backbone and the neck of a detector, for example a pretrained one, and adds a fresh decoder.
    ///
    /// The detector must not be fused.
    pub fn from_detector(detector: Detector, range: DepthRange, rng: &mut Rng) -> Result<Self> {
        range.check()?;
        config_error_if!(detector.is_fused(), "a depth decoder needs a detector that is not fused");
        let [p3, p4, p5] = detector.neck_channels();
        let mut channels = vec![p5, p4, p3];
        if let Some(v2) = detector.as_v2() {
            // The neck reads P2 as 2x2 patches.
            channels.push(v2.neck.p2_proj.conv.config().in_channels / 4);
        }
        let mut decoder = DepthDecoder::new(&channels, (p3 / 2).max(MIN_WIDTH), &mut Init::new(rng));
        decoder.to_dtype(detector.dtype())?;
        decoder.to_device(detector.device())?;
        decoder.set_training(detector.is_training());
        Ok(FoloDepthModel { detector, decoder, range })
    }

    /// The detector whose backbone and neck this model uses. Its head has no meaning here.
    pub fn detector(&self) -> &Detector {
        &self.detector
    }

    /// The decoder.
    pub fn decoder(&self) -> &DepthDecoder {
        &self.decoder
    }

    /// The depths the model can predict.
    pub fn range(&self) -> DepthRange {
        self.range
    }

    /// Input size the model was trained at.
    pub fn imgsz(&self) -> u32 {
        self.detector.imgsz()
    }

    /// Changes the image size kept in the weight file.
    pub fn set_imgsz(&mut self, imgsz: u32) {
        self.detector.set_imgsz(imgsz);
    }

    /// Device of the weights.
    pub fn device(&self) -> Device {
        self.detector.device()
    }

    /// Type of the weights, `F32` or `F16`.
    pub fn dtype(&self) -> DType {
        self.detector.dtype()
    }

    /// Whether the model is fused.
    pub fn is_fused(&self) -> bool {
        self.detector.is_fused()
    }

    /// The largest stride: the sides of an input must be multiples of it.
    pub(crate) fn stride(&self) -> u32 {
        self.detector.strides().into_iter().max().expect("three strides")
    }

    /// Folds every BatchNorm into its convolution and switches to evaluation mode.
    pub fn fuse(&mut self) -> Result<()> {
        self.eval();
        self.detector.fuse()?;
        Ok(self.decoder.fuse_()?)
    }

    /// Depths `[B, 1, H / 4, W / 4]` in `F32` for `[B, 3, H, W]` values in `0..=1`. `H` and `W` must be multiples of 32.
    /// Every depth is inside [`FoloDepthModel::range`].
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.range.depth_of(&self.forward_logits(x)?)
    }

    /// What [`FoloDepthModel::forward`] turns into depths, in the type of the weights.
    pub fn forward_logits(&self, x: &Tensor) -> Result<Tensor> {
        check_model_input("depth", self.detector.in_channels(), self.stride() as usize, x)?;
        let run = || Ok(self.decoder.forward(&self.levels(x)?)?);
        if x.device().is_cpu() { folo_core::cpu::in_pool(run) } else { run() }
    }

    /// The levels of an image, coarsest first.
    pub(crate) fn levels(&self, x: &Tensor) -> folo_nn::Result<Vec<Tensor>> {
        match &self.detector {
            Detector::V1(m) => levels_v1(m, x),
            Detector::V2(m) => levels_v2(m, x),
        }
    }
}

/// P5, P4 and P3 after the neck, as the detection head gets them.
fn levels_v1(m: &FoloModel, x: &Tensor) -> folo_nn::Result<Vec<Tensor>> {
    let (b, n) = (&m.backbone, &m.neck);
    let y = b.stage2.forward(&b.down2.forward(&b.stem.forward(x)?)?)?;
    let c3 = b.stage3.forward(&b.down3.forward(&y)?)?;
    let c4 = b.stage4.forward(&b.down4.forward(&c3)?)?;
    let y = b.stage5.forward(&b.down5.forward(&c4)?)?;
    let c5 = b.psa.forward(&b.sppf.forward(&y)?)?;
    let td4 = n.td4.forward_cat(&[&c5.upsample_nearest2d(2)?, &c4])?;
    let p3 = n.out3.forward_cat(&[&td4.upsample_nearest2d(2)?, &c3])?;
    let p4 = n.out4.forward_cat(&[&n.down3.forward(&p3)?, &td4])?;
    let p5 = n.out5.forward_cat(&[&n.down4.forward(&p4)?, &c5])?;
    Ok(vec![p5, p4, p3])
}

/// P5, P4 and P3 after the neck, as the detection head gets them, and P2 of the backbone.
/// [`FoloV2Model::forward_features`] computes the same but does not return P2.
fn levels_v2(m: &FoloV2Model, x: &Tensor) -> folo_nn::Result<Vec<Tensor>> {
    let n = &m.neck;
    let (c2, c3, c4, c5, scene) = match &m.backbone {
        V2Backbone::Cnn(b) => {
            let c2 = b.stage2.forward(&b.down2.forward(&b.stem.forward(x)?)?)?;
            let c3 = b.stage3.forward(&b.down3.forward(&c2)?)?;
            let mut c4 = b.stage4.forward(&b.down4.forward(&c3)?)?;
            if let Some(a) = &b.area_attn {
                c4 = a.forward(&c4)?;
            }
            let y = b.stage5.forward(&b.down5.forward(&c4)?)?;
            let (mut c5, scene) = b.hyper.forward_with_scene(&b.sppf.forward(&y)?)?;
            for block in b.aifi.items() {
                c5 = block.forward(&c5)?;
            }
            (c2, c3, c4, c5, scene)
        }
        V2Backbone::Vit(vit) => vit.forward_pyramid(x)?,
        V2Backbone::ConvNeXt(cnx) => cnx.forward_pyramid(x)?,
    };
    let td4 = n.td4.forward_cat(&[&c5.upsample_nearest2d(2)?, &c4])?;
    let patches = n.p2_proj.forward(&space_to_depth_2x2(&c2)?)?;
    let p3 = n.out3.forward_cat(&[&td4.upsample_nearest2d(2)?, &c3, &patches])?;
    let p4 = n.out4.forward_cat(&[&n.down3.forward(&p3)?, &td4])?;
    let p5 = n.out5.forward_cat(&[&n.down4.forward(&p4)?, &c5])?;
    let pads = [n.pad_p3.as_ref(), n.pad_p4.as_ref()];
    let [p3, p4, p5] = match &n.mhc_mix {
        Some(mix) => mix.forward_with_fullpad([p3, p4, p5], pads, &scene)?,
        None => {
            let gate = |g: Option<&FullPadGate>, x: Tensor| match g {
                Some(g) => g.forward(&x, &scene),
                None => Ok(x),
            };
            [gate(pads[0], p3)?, gate(pads[1], p4)?, p5]
        }
    };
    Ok(vec![p5, p4, p3, c2])
}
