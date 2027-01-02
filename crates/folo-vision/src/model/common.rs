//! Shared runtime helpers for [`super::FoloModel`] and [`super::v2::FoloV2Model`]: named tensor
//! copying, eval-clone finalisation, and int8 plan validation/lookup.

use std::collections::HashSet;
use std::sync::Arc;

use folo_core::{DType, Device, Tensor};
use folo_nn::{BatchNorm2d, Error, Module, NamedTensor, Result};

use super::quant;
use crate::train::{DOWNLOAD_CHUNK, download_all};

/// The tensors of `src` and `dst` in pairs, after checking that they line up.
fn tensor_pairs(src: &dyn Module, dst: &dyn Module, ctx: &str) -> Result<Vec<(NamedTensor, NamedTensor)>> {
    let (src, dst) = (src.named_tensors(), dst.named_tensors());
    if src.len() != dst.len() {
        return Err(Error::Invalid(format!("{ctx}: tensor count mismatch ({} vs {})", src.len(), dst.len())));
    }
    for (s, d) in src.iter().zip(&dst) {
        if s.name != d.name {
            return Err(Error::Invalid(format!(
                "{ctx}: tensor name mismatch (`{}` vs `{}`)",
                s.name, d.name
            )));
        }
        if s.tensor.dims() != d.tensor.dims() {
            let (a, b) = (s.tensor.dims(), d.tensor.dims());
            return Err(Error::Invalid(format!("{ctx}: `{}` is {a:?}, expected {b:?}", s.name)));
        }
    }
    Ok(src.into_iter().zip(dst).collect())
}

/// Copy tensors into `F32` tensors on the CPU, with one readback per dtype for every `chunk` bytes. A larger tensor is
/// read back on its own, in one piece.
fn copy_to_cpu_f32(mut pairs: &[(NamedTensor, NamedTensor)], chunk: u64) -> Result<()> {
    while !pairs.is_empty() {
        let mut bytes = 0;
        let fits = |(s, _): &&(NamedTensor, NamedTensor)| {
            bytes += (s.tensor.numel() * s.tensor.dtype().size_in_bytes()) as u64;
            bytes <= chunk
        };
        let (part, rest) = pairs.split_at(pairs.iter().take_while(fits).count().max(1));
        let mut host: Vec<_> = part.iter().map(|(s, _)| (String::new(), s.tensor.clone())).collect();
        download_all(&mut host)?;
        for ((_, t), (_, d)) in host.iter().zip(part) {
            d.tensor.copy_from(&t.to_dtype(DType::F32)?)?;
        }
        pairs = rest;
    }
    Ok(())
}

/// Copy every tensor of `src` to its namesake in `dst`, which is on the CPU in `F32` if `to_cpu_f32`.
pub(crate) fn copy_named_tensors(
    src: &dyn Module,
    dst: &dyn Module,
    ctx: &str,
    to_cpu_f32: bool,
) -> Result<()> {
    let _g = folo_core::no_grad();
    let pairs = tensor_pairs(src, dst, ctx)?;
    if to_cpu_f32 {
        return copy_to_cpu_f32(&pairs, DOWNLOAD_CHUNK);
    }
    for (s, d) in &pairs {
        d.tensor.copy_from(&s.tensor.to_device(d.tensor.device())?)?;
    }
    Ok(())
}

fn parent(name: &str) -> &str {
    name.rsplit_once('.').map_or("", |(p, _)| p)
}

/// Tells by name which tensors of `m` fusing rewrites: those of every layer with a BatchNorm, and the LayerScale
/// `gamma` next to such a layer. Other parameters there, such as position embeddings, stay as they are.
fn rewritten_by_fusing(m: &dyn Module) -> impl Fn(&str) -> bool + use<> {
    let (mut layers, mut gammas) = (HashSet::new(), HashSet::new());
    m.for_each_module(&mut |name, m| {
        if (m as &dyn std::any::Any).is::<BatchNorm2d>() {
            let layer = parent(name);
            layers.insert(layer.to_string());
            gammas.insert(format!("{}.gamma", parent(layer)));
        }
    });
    move |name| {
        gammas.contains(name)
            || std::iter::successors(Some(parent(name)), |p| (!p.is_empty()).then(|| parent(p)))
                .any(|p| layers.contains(p))
    }
}

/// Copy `src`, an unfused model on a GPU, to `dst`, an unfused `F32` model on the CPU that is fused next.
///
/// Fusing is computed on the CPU (docs/MODEL.md §9.1). The tensors it rewrites are read back together and stay there
/// until the caller moves `dst`: read one by one, they cost five waits for the GPU per layer. All others move to the
/// device of `src` and are copied on it. In a ViT or ConvNeXt backbone these are nearly all weights.
pub(crate) fn copy_for_fusing(src: &dyn Module, dst: &dyn Module, ctx: &str) -> Result<()> {
    let _g = folo_core::no_grad();
    let rewritten = rewritten_by_fusing(src);
    let (host, kept): (Vec<_>, Vec<_>) =
        tensor_pairs(src, dst, ctx)?.into_iter().partition(|(s, _)| rewritten(&s.name));
    for (s, d) in &kept {
        d.tensor.to_dtype_(s.tensor.dtype())?;
        d.tensor.to_device_(s.tensor.device())?;
        d.tensor.copy_from(&s.tensor)?;
    }
    copy_to_cpu_f32(&host, DOWNLOAD_CHUNK)
}

pub(crate) fn clone_active_int8(
    dst: &dyn Module,
    active: Option<&Arc<quant::Int8Plan>>,
) -> Option<Arc<quant::Int8Plan>> {
    active.map(|p| Arc::new(quant::Int8Plan::new_for_module(p.calibration().clone(), dst)))
}

/// Run `f` inside the CPU rayon pool when `dev` is CPU, or directly on GPU.
pub(crate) fn run_in_pool_if_cpu<T: Send>(dev: Device, f: impl FnOnce() -> T + Send) -> T {
    if dev.is_cpu() { folo_core::cpu::in_pool(f) } else { f() }
}

pub(crate) fn finalize_eval_clone(m: &dyn Module) {
    m.eval();
    for p in m.parameters() {
        p.set_requires_grad(false);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_set_int8(
    module: &dyn Module,
    fused: bool,
    dtype: DType,
    dev: Device,
    in_ch: usize,
    cal: Option<quant::Calibration>,
    fuse_hint: &str,
    fp_err: &str,
    check_fake: impl FnOnce(&quant::Calibration, &Tensor) -> Result<()>,
) -> Result<Option<Arc<quant::Int8Plan>>> {
    if cal.is_some() && (!fused || dtype != DType::F32) {
        return Err(Error::Invalid(format!("int8 needs a fused F32 model ({fuse_hint})")));
    }
    if cal.is_some() && !dev.is_cpu() {
        return Err(Error::Invalid("int8 runs on the CPU: move the model there first".into()));
    }
    if let Some(want) = cal.as_ref().and_then(|c| c.weights.as_deref())
        && want != quant::fingerprint_module(module)?
    {
        return Err(Error::Invalid(fp_err.into()));
    }
    if let Some(c) = &cal {
        let x = Tensor::zeros([1, in_ch, 64, 64]);
        let _g = folo_core::no_grad();
        check_fake(c, &x).map_err(|e| Error::Invalid(e.to_string()))?;
    }
    Ok(cal.map(|c| Arc::new(quant::Int8Plan::new_for_module(c, module))))
}

pub(crate) fn active_int8_plan<'a>(
    module: &dyn Module,
    dtype: DType,
    int8: &'a Option<Arc<quant::Int8Plan>>,
) -> Option<&'a Arc<quant::Int8Plan>> {
    (dtype == DType::F32)
        .then(|| int8.as_ref().filter(|p| p.check_module(module, || quant::fingerprint_module(module))))
        .flatten()
}

#[inline]
pub(crate) fn has_u8_stem(
    dev: Device,
    training: bool,
    in_ch: usize,
    dtype: DType,
    int8: &Option<Arc<quant::Int8Plan>>,
    stem_name: &str,
) -> bool {
    dev.is_cpu()
        && !training
        && in_ch == 3
        && dtype == DType::F32
        && int8.as_ref().is_some_and(|p| {
            !p.is_invalidated() && p.calibration().u8_stem && !p.calibration().is_f32(stem_name)
        })
}

pub(crate) fn u8_stem_plan(
    module: &dyn Module,
    dev: Device,
    training: bool,
    in_ch: usize,
    dtype: DType,
    int8: &Option<Arc<quant::Int8Plan>>,
    stem_name: &str,
) -> Option<Arc<quant::Int8Plan>> {
    (dev.is_cpu() && !training && in_ch == 3)
        .then(|| {
            active_int8_plan(module, dtype, int8)
                .filter(|p| p.calibration().u8_stem && !p.calibration().is_f32(stem_name))
                .cloned()
        })
        .flatten()
}

/// Shared detector accessors, fusion, device/dtype moves, GPU plan controls, int8 helpers, candidate-first
/// wrappers, input checks, and [`Module`] impl for [`super::FoloModel`] and [`super::v2::FoloV2Model`].
macro_rules! impl_detector_common {
    (
        $ty:ty,
        cfg: $cfg:ty,
        scaling: $scaling:ty,
        out: $out:ty,
        prefix: $prefix:literal,
        stem_name: $stem_name:literal,
        fwd_label: $fwd_label:literal,
        clone_ctx: $clone_ctx:literal,
        is_v2: $is_v2:expr,
        candidate_requirements: ($predict:literal, $packed:literal),
        weight: |$s:ident| $weight:expr,
        features_fn: |$fs:ident, $fx:ident| $features:expr,
        rgb0_features_fn: |$rs:ident, $rp:ident, $rr:ident, $rb:ident, $rh:ident, $rw:ident| $rgb0_features:expr
    ) => {
        impl $ty {
            /// Build the model of `config`, initialised from seed `0`. Class names default to `class0`, `class1`, …,
            /// and the training image size to `640`.
            pub fn new(config: $cfg) -> folo_nn::Result<Self> {
                Self::with_rng(config, &mut folo_core::rng::Rng::seed(0))
            }
            /// Build the model of `config`, drawing the initial weights from `rng` in canonical order.
            pub fn with_rng(config: $cfg, rng: &mut folo_core::rng::Rng) -> folo_nn::Result<Self> {
                let init = crate::model::blocks::Init {
                    rng,
                    bn_eps: config.bn_eps,
                    bn_momentum: config.bn_momentum,
                };
                Self::build(config, &mut crate::model::init::LayerInit::Seeded(init))
            }
            /// The model config (`folo.config`).
            pub fn config(&self) -> &$cfg {
                &self.config
            }
            /// Channel widths `[C_P3, C_P4, C_P5]` of the three neck feature maps entering the detection head.
            pub fn neck_channels(&self) -> [usize; 3] {
                let s = <$scaling>::of(&self.config);
                [s.ch(256), s.ch(512), s.ch(1024)]
            }
            /// Channel widths `[C_P3, C_P4, C_P5]` of the three backbone feature maps entering the neck.
            pub fn backbone_channels(&self) -> [usize; 3] {
                let s = <$scaling>::of(&self.config);
                [s.ch(512), s.ch(512), s.ch(1024)]
            }
            /// Architecture identifier (`folo.arch`, e.g. `"folo-n"` or `"folo2-n"`).
            pub fn arch(&self) -> String {
                format!("{}-{}", $prefix, self.config.scale)
            }
            /// Number of detection classes.
            pub fn num_classes(&self) -> usize {
                self.config.num_classes
            }
            /// Class names (`folo.classes`), index = class id.
            pub fn classes(&self) -> &[String] {
                &self.classes
            }
            /// Set class names (`folo.classes`); must match `num_classes`.
            pub fn set_classes(&mut self, classes: Vec<String>) -> folo_nn::Result<()> {
                if classes.len() != self.config.num_classes {
                    return Err(folo_nn::Error::Invalid(format!(
                        "the model has {} classes, got {} names",
                        self.config.num_classes,
                        classes.len()
                    )));
                }
                self.classes = classes;
                Ok(())
            }
            /// Default training / inference image size recorded in weight files (`folo.imgsz`).
            pub fn imgsz(&self) -> u32 {
                self.imgsz
            }
            /// Set the image size recorded in weight files (`folo.imgsz`).
            pub fn set_imgsz(&mut self, imgsz: u32) {
                self.imgsz = imgsz;
            }
            /// True when this detector comes from a known published COCO checkpoint or carries `folo.coco_fit = "true"`.
            pub fn coco_fit(&self) -> bool {
                self.coco_fit.load(std::sync::atomic::Ordering::Relaxed)
            }
            /// Mark whether COCO-fitted post-processing (`dfl-rank`, `refine_edges`) applies to this detector.
            pub fn set_coco_fit(&mut self, coco_fit: bool) {
                *self.coco_fit.get_mut() = coco_fit;
            }
            /// Anchors for an `h × w` input (MODEL.md §6.2).
            pub fn anchors(&self, h: usize, w: usize) -> crate::decode::Anchors {
                let mut anchors = crate::decode::make_anchors(h as u32, w as u32, &self.config.strides, 0.5);
                anchors.dfl_margin = self.config.dfl_margin;
                anchors
            }
            /// Active evaluation head mode (`O2m` or `O2o`).
            pub fn head_mode(&self) -> crate::model::HeadMode {
                self.head_mode
            }
            /// True once `fuse()` has folded BatchNorms (and v2 `WS-QARepConv3x3` branches).
            pub fn is_fused(&self) -> bool {
                self.fused
            }
            /// Fold every BatchNorm (and v2 `WS-QARepConv3x3` branches) into dense convs in place and switch to
            /// eval mode. Idempotent.
            pub fn fuse(&mut self) -> folo_nn::Result<()> {
                folo_nn::Module::eval(self);
                if self.fused {
                    return Ok(());
                }
                crate::model::blocks::Fuse::fuse_(&mut self.backbone)?;
                crate::model::blocks::Fuse::fuse_(&mut self.neck)?;
                crate::model::blocks::Fuse::fuse_(&mut self.head)?;
                self.fused = true;
                Ok(())
            }
            /// Return an independent, detached, eval-mode clone with every BatchNorm (and v2 `WS-QARepConv3x3`)
            /// pre-folded on the same device and dtype, leaving `self` untouched.
            pub fn fused_eval_clone(&self) -> folo_nn::Result<Self> {
                self.clone_fused_eval(false, $clone_ctx)
            }
            /// Build a detached, eval-mode, fused clone, optionally normalized to CPU `F32`.
            pub(super) fn clone_fused_eval(&self, to_cpu_f32: bool, ctx: &str) -> folo_nn::Result<Self> {
                let mut clone = Self::new(self.config.clone())?;
                clone.classes = self.classes.clone();
                clone.imgsz = self.imgsz;
                clone.set_coco_fit(self.coco_fit());
                *clone.tables.get_mut().unwrap() = self.embedded_tables();
                clone.head_mode = self.head_mode;
                if $is_v2 {
                    clone.head.o2o_detach = self.head.o2o_detach;
                }
                if self.fused {
                    clone.fuse()?;
                }
                let (dev, dtype) = (self.device(), self.dtype());
                if to_cpu_f32 {
                    crate::model::copy_named_tensors(self, &clone, ctx, true)?;
                    clone.fuse()?;
                } else if self.fused || (!$is_v2 && dev.is_cpu()) {
                    clone.to_dtype(dtype)?;
                    clone.to_device(dev)?;
                    crate::model::copy_named_tensors(self, &clone, ctx, false)?;
                    if !self.fused {
                        clone.fuse()?;
                    }
                } else {
                    if dev.is_cpu() {
                        clone.to_dtype(dtype)?;
                        crate::model::copy_named_tensors(self, &clone, ctx, false)?;
                        clone.to_dtype(folo_core::DType::F32)?;
                    } else {
                        crate::model::copy_for_fusing(self, &clone, ctx)?;
                    }
                    clone.fuse()?;
                    clone.to_dtype(dtype)?;
                    clone.to_device(dev)?;
                }
                clone.int8 = crate::model::clone_active_int8(&clone, self.active_int8());
                crate::model::finalize_eval_clone(&clone);
                Ok(clone)
            }
            /// Device holding the model weights.
            pub fn device(&self) -> folo_core::Device {
                let $s = self;
                ($weight).device()
            }
            /// Floating dtype of the model weights (`F32` or `F16`).
            pub fn dtype(&self) -> folo_core::DType {
                let $s = self;
                ($weight).dtype()
            }
            /// Move every weight and BatchNorm buffer to `device` in place (folo-nn's [`folo_nn::Module::to_device`]):
            /// tensor identities, names, `requires_grad` and the train/eval and fused state are kept, so an optimizer
            /// or EMA built over this model stays valid. Inputs must be on the same device; `forward` then runs
            /// entirely there, and the outputs live there too.
            ///
            /// ```no_run
            /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
            /// use folo_vision::model::{FoloModel, ModelConfig};
            /// let dev = folo_gpu::init()?; // Device::Gpu(0)
            /// let mut model = FoloModel::new(ModelConfig::new("n", 80)?)?;
            /// model.to_device(dev)?;
            /// model.fuse()?; // fused Conv + bias + SiLU kernels on the GPU
            /// # Ok(())
            /// # }
            /// ```
            pub fn to_device(&mut self, device: folo_core::Device) -> folo_nn::Result<()> {
                folo_nn::Module::to_device(self, device)
            }
            /// Cast all floating weights and buffers to `dtype` in place; converting away from `F32` clears any
            /// attached int8 plan.
            pub fn to_dtype(&mut self, dtype: folo_core::DType) -> folo_nn::Result<()> {
                folo_nn::Module::to_dtype(self, dtype)?;
                if dtype != folo_core::DType::F32 {
                    self.int8 = None;
                }
                Ok(())
            }
            /// Active, non-invalidated int8 plan (requires `F32` weights and matching recorded fingerprint if any).
            pub(crate) fn active_int8(&self) -> Option<&std::sync::Arc<crate::model::quant::Int8Plan>> {
                crate::model::active_int8_plan(self, self.dtype(), &self.int8)
            }
            /// The calibration of the active int8 plan, if enabled and not invalidated.
            pub fn int8(&self) -> Option<&crate::model::quant::Calibration> {
                self.active_int8().map(|p| p.calibration())
            }
            /// Enable or disable recorded GPU forwards ([`folo_gpu::ForwardPlans`]).
            pub fn set_forward_plans(&self, on: bool) {
                self.plans.set_enabled(on);
            }
            /// Cap the number of cached GPU forward plans for this model (`None` uses the context limit).
            pub fn set_forward_plan_limit(&self, limit: Option<usize>) {
                self.plans.set_max_plans(limit);
            }
            /// Active per-model GPU forward plan cap (`None` uses the context limit).
            pub fn forward_plan_limit(&self) -> Option<usize> {
                self.plans.max_plans()
            }
            /// Number of GPU forwards or candidate-first passes answered from a recorded plan so far.
            pub fn plan_replays(&self) -> u64 {
                self.plans.replays()
            }
            /// Why the last recording of this model's forward did not become a plan.
            pub fn plan_refusal(&self) -> Option<String> {
                self.plans.refusal()
            }
            /// Cheap O(1) pre-check indicating whether direct `u8` RGB0 stem execution is configured.
            #[inline]
            pub(crate) fn has_int8_u8_stem(&self) -> bool {
                crate::model::has_u8_stem(
                    self.device(),
                    folo_nn::Module::is_training(self),
                    self.config.in_channels,
                    self.dtype(),
                    &self.int8,
                    $stem_name,
                )
            }
            /// Active int8 plan when CPU direct `u8` stem inference applies (validating the weight stamp once).
            pub(crate) fn int8_u8_stem_plan(&self) -> Option<std::sync::Arc<crate::model::quant::Int8Plan>> {
                crate::model::u8_stem_plan(
                    self,
                    self.device(),
                    folo_nn::Module::is_training(self),
                    self.config.in_channels,
                    self.dtype(),
                    &self.int8,
                    $stem_name,
                )
            }
            /// The head strides, `[8, 16, 32]`.
            pub fn strides(&self) -> [u32; 3] {
                [self.config.strides[0], self.config.strides[1], self.config.strides[2]]
            }
            /// Forward pass reading a pre-packed `[b, h, w]` `u32` `[R, G, B, 0]` canvas straight into the
            /// direct `u8` int8 stem using an already-validated [`crate::model::quant::Int8Plan`].
            pub(crate) fn forward_rgb0_u8_with_plan(
                &self,
                plan: &crate::model::quant::Int8Plan,
                rgb0: &[u32],
                b: usize,
                h: usize,
                w: usize,
            ) -> folo_nn::Result<$out> {
                self.check_hw(b, h, w)?;
                folo_core::cpu::in_pool(|| {
                    let ($rs, $rp, $rr, $rb, $rh, $rw) = (self, plan, rgb0, b, h, w);
                    let feats = $rgb0_features?;
                    self.head_from_features([&feats[0], &feats[1], &feats[2]], h, w, self.head_mode)
                })
            }
            /// [`Self::forward`], also returning the three neck feature maps `[P3, P4, P5]` entering the head.
            pub fn forward_with_pyramid(
                &self,
                x: &folo_core::Tensor,
            ) -> folo_nn::Result<($out, [folo_core::Tensor; 3])> {
                self.forward_head_with_pyramid(x, self.head_mode)
            }
            /// Candidate-first prediction (MODEL.md §9.5) of `[B, in_channels, H, W]` with [`Self::head_mode`].
            pub fn predict_candidates(
                &self,
                x: &folo_core::Tensor,
                nms: &crate::nms::NmsConfig,
            ) -> folo_nn::Result<Vec<crate::model::ImageCandidates>> {
                if !self.candidates_first_applies(x.device(), nms) {
                    return Err(folo_nn::Error::Invalid(
                        concat!(
                            stringify!($ty),
                            "::predict_candidates needs a fused ",
                            $predict,
                            ", single-label"
                        )
                        .into(),
                    ));
                }
                if !x.device().is_cpu() {
                    return self.predict_candidates_gpu(x, nms);
                }
                folo_core::cpu::in_pool(|| {
                    let _g = folo_core::no_grad();
                    let _ = self.check_input(x)?;
                    let ($fs, $fx) = (self, x);
                    let feats = $features?;
                    self.predict_candidates_from_features(feats, x.dims()[0], nms)
                })
            }
            /// Candidate-first prediction reading a pre-packed `[b, h, w]` `u32` `[R, G, B, 0]` canvas directly
            /// into the int8 `u8` stem using an already-validated [`crate::model::quant::Int8Plan`].
            pub(crate) fn predict_candidates_rgb0_u8_with_plan(
                &self,
                plan: &crate::model::quant::Int8Plan,
                rgb0: &[u32],
                b: usize,
                h: usize,
                w: usize,
                nms: &crate::nms::NmsConfig,
            ) -> folo_nn::Result<Vec<crate::model::ImageCandidates>> {
                if !self.candidates_first_applies(folo_core::Device::Cpu, nms) {
                    return Err(folo_nn::Error::Invalid(
                        concat!(
                            stringify!($ty),
                            "::predict_candidates needs a fused ",
                            $packed,
                            ", single-label"
                        )
                        .into(),
                    ));
                }
                folo_core::cpu::in_pool(|| {
                    let _g = folo_core::no_grad();
                    self.check_hw(b, h, w)?;
                    let ($rs, $rp, $rr, $rb, $rh, $rw) = (self, plan, rgb0, b, h, w);
                    let feats = $rgb0_features?;
                    self.predict_candidates_from_features(feats, b, nms)
                })
            }
            /// Post-process one image's candidates from [`Self::predict_candidates`] with [`Self::head_mode`].
            pub fn finish_candidates(
                &self,
                c: &crate::model::ImageCandidates,
                nms: &crate::nms::NmsConfig,
            ) -> Vec<crate::nms::Detection> {
                c.finish(self.head_mode, nms)
            }
            /// Which DFL side statistics `nms` needs on this model's branch (`o2m` only).
            pub(super) fn dfl_wants(&self, nms: &crate::nms::NmsConfig) -> crate::model::predict::DflWants {
                crate::model::predict::DflWants::for_mode(self.head_mode, nms)
            }
            /// Whether the post-process of `nms` needs each candidate's anchor stride (`o2m` head).
            pub(super) fn wants_strides(&self, nms: &crate::nms::NmsConfig) -> bool {
                crate::model::predict::DflWants::wants_strides(self.head_mode, nms)
            }
            /// Validate the batch and spatial dimensions for the detector backbone.
            pub(super) fn check_hw(&self, b: usize, h: usize, w: usize) -> folo_nn::Result<()> {
                crate::model::check_model_hw(
                    $fwd_label,
                    self.config.in_channels,
                    self.strides()[2] as usize,
                    b,
                    h,
                    w,
                )
            }
            /// Check the input shape and channels before the forward pass.
            pub(super) fn check_input(&self, x: &folo_core::Tensor) -> folo_nn::Result<(usize, usize)> {
                crate::model::check_model_input(
                    $fwd_label,
                    self.config.in_channels,
                    self.strides()[2] as usize,
                    x,
                )
            }
        }

        impl folo_nn::Module for $ty {
            fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn folo_nn::Module)) {
                f("backbone", &self.backbone);
                f("neck", &self.neck);
                f("head", &self.head);
            }
            fn mode(&self) -> Option<&folo_nn::Mode> {
                Some(&self.mode)
            }
        }
    };
}
pub(crate) use impl_detector_common;

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_nn::{Conv2d, Conv2dConfig, ModuleList};

    use super::*;
    use crate::model::v2::{FoloV2Config, FoloV2Model};

    fn bits(m: &dyn Module) -> Vec<(String, Vec<u8>)> {
        let host = |t: &NamedTensor| t.tensor.to_cpu_storage().unwrap().as_bytes().to_vec();
        m.named_tensors().iter().map(|t| (t.name.clone(), host(t))).collect()
    }

    fn layers(channels: &[usize], seed: u64) -> ModuleList<Conv2d> {
        let mut rng = Rng::seed(seed);
        ModuleList::new(channels.iter().map(|&c| Conv2d::new(Conv2dConfig::new(c, 4, 1), &mut rng)).collect())
    }

    #[test]
    fn tensors_reach_the_cpu_in_chunks_and_must_line_up() {
        let _g = folo_core::no_grad();
        let mut src = layers(&[3, 5, 2], 1);
        let want = bits(&src);
        if let Some(dev) = crate::test_util::test_gpu() {
            src.to_device(dev).unwrap();
        }
        // Everything at once, about one layer at a time, and one tensor at a time.
        for chunk in [DOWNLOAD_CHUNK, 64, 1] {
            let dst = layers(&[3, 5, 2], 2);
            copy_to_cpu_f32(&tensor_pairs(&src, &dst, "test").unwrap(), chunk).unwrap();
            assert_eq!(bits(&dst), want, "chunk {chunk}");
        }
        for (other, message) in [
            (layers(&[3, 5], 2), "test: tensor count mismatch (6 vs 4)"),
            (layers(&[3, 5, 4], 2), "test: `2.weight` is [4, 2, 1, 1], expected [4, 4, 1, 1]"),
        ] {
            for to_cpu_f32 in [false, true] {
                let before = bits(&other);
                let e = copy_named_tensors(&src, &other, "test", to_cpu_f32).unwrap_err();
                assert_eq!(e.to_string(), message);
                assert_eq!(bits(&other), before, "a mismatch copies nothing");
            }
        }
    }

    #[test]
    fn exactly_the_tensors_that_fusing_rewrites_are_read_back() {
        let _g = folo_core::no_grad();
        let cfg = || FoloV2Config::new("n", 2).unwrap();
        for (cfg, read, kept) in [
            (cfg().with_area_attn(true), "backbone.area_attn.qkv.bn.weight", "backbone.area_attn.gamma1"),
            (
                cfg().with_vit_backbone(Some("vit_t".into())).with_sta_rich(true),
                "backbone.sta_stem.bn.weight",
                "backbone.pos_embed",
            ),
        ] {
            let mut m = FoloV2Model::with_rng(cfg, &mut Rng::seed(1)).unwrap();
            let rewritten = rewritten_by_fusing(&m);
            assert!(rewritten(read) && !rewritten(kept));
            let before = bits(&m);
            assert!([read, kept].iter().all(|n| before.iter().any(|(name, _)| name == n)));
            m.fuse().unwrap();
            let after: std::collections::HashMap<_, _> = bits(&m).into_iter().collect();
            for (name, was) in &before {
                assert_eq!(rewritten(name), after.get(name) != Some(was), "{name}");
            }
        }
    }
}
