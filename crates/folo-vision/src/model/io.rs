//! `.folo` weight IO for [`FoloModel`] and shared IO helpers for [`super::v2::FoloV2Model`] (docs/FORMAT.md).

use std::collections::HashMap;
use std::path::Path;

use folo_core::{DType, Device, Tensor};
use folo_nn::io::{
    FileKind, FloatDType, LoadOptions, LoadReport, Metadata, ModelConfig, ModelFile, Purpose, export_module,
};
use folo_nn::{Error, Module, Result};

use super::class_transfer::{ClassTransferReport, apply_class_row_transfer, snapshot_class_outputs};
use super::{FoloModel, quant};

/// Shared `.folo` file-loading contract for [`FoloModel`] and [`super::v2::FoloV2Model`].
pub(crate) trait ModelIo: Module + Sized {
    /// Construct the exact target topology. Inference placeholders must pass a strict load before use.
    fn for_strict_load(meta: &Metadata, purpose: Purpose) -> Result<Self>;
    fn io_fuse(&mut self) -> Result<()>;
    fn io_to_dtype(&mut self, dtype: DType) -> Result<()>;
    fn io_to_device(&mut self, device: Device) -> Result<()>;
    fn io_load(&self, file: &ModelFile, opts: LoadOptions) -> Result<LoadReport>;
    fn io_set_int8(&mut self, cal: Option<quant::Calibration>) -> Result<()>;
}

pub(crate) fn build_metadata(
    module: &dyn Module,
    config: ModelConfig,
    classes: Vec<String>,
    imgsz: u32,
    fused: bool,
    coco_fit: bool,
    cal: Option<&quant::Calibration>,
) -> Result<Metadata> {
    let mut m = Metadata::new(FileKind::Weights, config, classes, imgsz)?;
    m.fused = fused;
    if coco_fit {
        m.extra.insert(crate::preset::COCO_FIT_META_KEY.into(), "true".into());
    }
    if let Some(cal) = cal {
        let matches = match cal.weights.as_deref() {
            Some(want) => quant::fingerprint_module(module)? == want,
            None => true,
        };
        if matches {
            cal.store(&mut m)?;
        }
    }
    Ok(m)
}

pub(crate) fn load_from_file<M: ModelIo>(file: &ModelFile, purpose: Purpose) -> Result<(M, LoadReport)> {
    let meta = file.metadata();
    let model = M::for_strict_load(meta, purpose)?;
    let report = model.io_load(file, LoadOptions::strict(purpose))?;
    if purpose == Purpose::Inference {
        model.eval();
    }
    Ok((model, report))
}

pub(crate) fn load_for_inference<M: ModelIo>(file: &ModelFile, device: Device, dtype: DType) -> Result<M> {
    if !matches!(dtype, DType::F32 | DType::F16) {
        return Err(Error::Invalid(format!("inference dtype must be f32 or f16, got {dtype}")));
    }
    let meta = file.metadata();
    if dtype == DType::F16 && meta.fused && meta.dtype == FloatDType::F16 {
        let mut model = M::for_strict_load(meta, Purpose::Inference)?;
        model.io_to_dtype(DType::F16)?;
        // Keep the device check before decoding, but upload only the final F16 weights.
        folo_core::backend::backend(device)?;
        model.io_load(file, LoadOptions::strict(Purpose::Inference))?;
        return upload_weights(model, device);
    }
    // Fused and converted on the CPU, then uploaded once (fusing on the device would read every block back).
    let (mut model, _) = load_from_file::<M>(file, Purpose::Inference)?;
    model.io_fuse()?;
    model.io_to_dtype(dtype)?;
    upload_weights(model, device)
}

fn upload_weights<M: ModelIo>(mut model: M, device: Device) -> Result<M> {
    let transfer = model.io_to_device(device);
    // Native queue writes hold staging space until the next submission. Start
    // even a partial transfer on failure, preserving the original load error.
    #[cfg(not(target_arch = "wasm32"))]
    let submission = folo_gpu::context_for(device).map(|ctx| ctx.submit_uploads()).transpose();
    transfer?;
    #[cfg(not(target_arch = "wasm32"))]
    submission.map_err(folo_core::Error::from)?;
    Ok(model)
}

pub(crate) fn load_int8<M: ModelIo>(file: &ModelFile) -> Result<M> {
    let cal = quant::Calibration::from_metadata(file.metadata())?.ok_or_else(|| {
        Error::Metadata(format!("`.folo` file has no `{}` int8 calibration metadata", quant::META_KEY))
    })?;
    let mut model = load_for_inference::<M>(file, Device::Cpu, DType::F32)?;
    model.io_set_int8(Some(cal))?;
    Ok(model)
}

pub(crate) fn load_checked(
    module: &dyn Module,
    fused: bool,
    fused_msg: &str,
    classes: &[String],
    file: &ModelFile,
    mut opts: LoadOptions,
    on_loaded: impl FnOnce(),
) -> Result<LoadReport> {
    if fused && opts.purpose == Purpose::Training {
        return Err(Error::Load(fused_msg.into()));
    }
    if opts.classes.is_none() {
        opts.classes = Some(classes.to_vec());
    }
    let report = file.load(module, &opts)?;
    // Eagerly check/invalidate a fingerprinted int8 plan against the newly loaded weights.
    on_loaded();
    Ok(report)
}

pub(crate) fn copy_o2o_transfer(
    state: Vec<(String, Tensor)>,
    report: &mut LoadReport,
    map_target: impl Fn(&str) -> Option<String>,
) -> Result<()> {
    let tensors: HashMap<String, Tensor> = state.into_iter().collect();
    let mut copied = Vec::new();
    for name in &report.loaded {
        let Some(target) = map_target(name) else { continue };
        if let (Some(src), Some(dst)) = (tensors.get(name), tensors.get(&target))
            && src.shape() == dst.shape()
        {
            folo_nn::init::copy_(dst, src)?;
            copied.push(target);
        }
    }
    report.missing.retain(|n| !copied.contains(n));
    report.loaded.extend(copied);
    Ok(())
}

/// Implement [`ModelIo`] and the shared `.folo` persistence methods (`save`, `metadata`, `from_file`, `open`,
/// `from_file_on`, `open_on`, `from_file_for_inference`, `from_file_int8`, `open_int8`, `load`, `state`,
/// `transfer_from`, `transfer_from_with_ema`, `transfer_from_with_options`) for a detector model.
macro_rules! impl_model_io {
    (
        $ty:ty,
        fused_msg: $fused_msg:literal,
        ema_vis: $ema_vis:vis,
        config: |$meta:ident| $config:expr,
        meta_config: |$mc_self:ident| $meta_config:expr,
        o2o_map: |$o2o_name:ident| $o2o_map:expr
    ) => {
        impl crate::model::io::ModelIo for $ty {
            fn for_strict_load($meta: &folo_nn::io::Metadata, purpose: folo_nn::io::Purpose) -> folo_nn::Result<Self> {
                let config = $config;
                let mut model = match purpose {
                    folo_nn::io::Purpose::Inference => {
                        Self::build(config, &mut crate::model::init::LayerInit::Load($meta))?
                    }
                    folo_nn::io::Purpose::Training => Self::new(config)?,
                };
                model.set_classes($meta.classes.clone())?;
                model.set_imgsz($meta.imgsz);
                if $meta.fused && purpose == folo_nn::io::Purpose::Inference {
                    model.fuse()?;
                }
                Ok(model)
            }
            fn io_fuse(&mut self) -> folo_nn::Result<()> {
                self.fuse()
            }
            fn io_to_dtype(&mut self, dtype: folo_core::DType) -> folo_nn::Result<()> {
                self.to_dtype(dtype)
            }
            fn io_to_device(&mut self, device: folo_core::Device) -> folo_nn::Result<()> {
                self.to_device(device)
            }
            fn io_load(
                &self,
                file: &folo_nn::io::ModelFile,
                opts: folo_nn::io::LoadOptions,
            ) -> folo_nn::Result<folo_nn::io::LoadReport> {
                self.load(file, opts)
            }
            fn io_set_int8(&mut self, cal: Option<crate::model::quant::Calibration>) -> folo_nn::Result<()> {
                self.set_int8(cal)
            }
        }

        impl $ty {
            /// Write the current tensors (parameters and BatchNorm buffers, or the fused set) as a `weights` file.
            pub fn save(&self, path: impl AsRef<std::path::Path>) -> folo_nn::Result<()> {
                folo_nn::io::save_weights(path, &self.metadata()?, self)
            }

            /// Build the model described by `file` (`folo.config`, `folo.classes`, `folo.imgsz`) and load it strictly.
            pub fn from_file(
                file: &folo_nn::io::ModelFile,
                purpose: folo_nn::io::Purpose,
            ) -> folo_nn::Result<(Self, folo_nn::io::LoadReport)> {
                crate::model::io::load_from_file(file, purpose)
            }

            /// Open a `.folo` file for inference ([`Self::from_file`] with [`folo_nn::io::Purpose::Inference`]).
            pub fn open(path: impl AsRef<std::path::Path>) -> folo_nn::Result<Self> {
                Ok(Self::from_file(&folo_nn::io::ModelFile::open(path)?, folo_nn::io::Purpose::Inference)?.0)
            }

            /// [`Self::from_file`], then move the model to `device`.
            pub fn from_file_on(
                file: &folo_nn::io::ModelFile,
                purpose: folo_nn::io::Purpose,
                device: folo_core::Device,
            ) -> folo_nn::Result<(Self, folo_nn::io::LoadReport)> {
                let (mut model, report) = Self::from_file(file, purpose)?;
                model.to_device(device)?;
                Ok((model, report))
            }

            /// [`Self::open`] straight onto `device`.
            pub fn open_on(
                path: impl AsRef<std::path::Path>,
                device: folo_core::Device,
            ) -> folo_nn::Result<Self> {
                Ok(Self::from_file_on(
                    &folo_nn::io::ModelFile::open(path)?,
                    folo_nn::io::Purpose::Inference,
                    device,
                )?
                .0)
            }

            /// A fused, eval-mode model ready for inference on `device` in `dtype` (`F32` or `F16`).
            pub fn from_file_for_inference(
                file: &folo_nn::io::ModelFile,
                device: folo_core::Device,
                dtype: folo_core::DType,
            ) -> folo_nn::Result<Self> {
                crate::model::io::load_for_inference(file, device, dtype)
            }

            /// Load a fused CPU `F32` model from `file` and attach its stored `folo.quant` int8 calibration plan.
            pub fn from_file_int8(file: &folo_nn::io::ModelFile) -> folo_nn::Result<Self> {
                crate::model::io::load_int8(file)
            }

            /// Open a quantized `.folo` file for CPU int8 inference ([`Self::from_file_int8`]).
            pub fn open_int8(path: impl AsRef<std::path::Path>) -> folo_nn::Result<Self> {
                Self::from_file_int8(&folo_nn::io::ModelFile::open(path)?)
            }

            /// Load `file` into this model with `opts` (FORMAT.md loading rules).
            pub fn load(
                &self,
                file: &folo_nn::io::ModelFile,
                opts: folo_nn::io::LoadOptions,
            ) -> folo_nn::Result<folo_nn::io::LoadReport> {
                let source_margin = file.metadata().config.dfl_margin;
                let target_margin = self.config().dfl_margin;
                if opts.strict && source_margin != target_margin {
                    return Err(folo_nn::Error::Load(format!(
                        "dfl_margin mismatch (file {source_margin}, model {target_margin}). Use partial loading for transfer."
                    )));
                }
                let strict_infer = opts.strict && opts.purpose == folo_nn::io::Purpose::Inference;
                let report = crate::model::io::load_checked(
                    self,
                    self.fused,
                    $fused_msg,
                    &self.classes,
                    file,
                    opts,
                    || {
                        let _ = self.active_int8();
                    },
                )?;
                let coco_fit = strict_infer && crate::preset::file_has_coco_fit(file);
                self.coco_fit.store(coco_fit, std::sync::atomic::Ordering::Relaxed);
                Ok(report)
            }

            /// The metadata of a weights file of this model (`folo.arch`, `folo.config`, `folo.classes`,
            /// `folo.imgsz`, `folo.fused`, and `folo.quant` when an int8 plan is active).
            pub fn metadata(&self) -> folo_nn::Result<folo_nn::io::Metadata> {
                let $mc_self = self;
                crate::model::io::build_metadata(
                    self,
                    $meta_config,
                    self.classes.clone(),
                    self.imgsz,
                    self.fused,
                    self.coco_fit(),
                    self.int8(),
                )
            }

            /// Every tensor (parameters and buffers) with its name, in canonical order.
            pub fn state(&self) -> Vec<(String, folo_core::Tensor)> {
                folo_nn::Module::named_tensors(self).into_iter().map(|t| (t.name, t.tensor)).collect()
            }

            /// Transfer learning: partial loading for training (copies loaded o2m head weights into the
            /// o2o head when initialising a dual-head `o2o` model from an `o2m` checkpoint).
            pub fn transfer_from(&self, file: &folo_nn::io::ModelFile) -> folo_nn::Result<folo_nn::io::LoadReport> {
                self.transfer_from_with_ema(file, false)
            }

            /// Transfer learning with optional EMA source selection: when `load_ema` is true and `file`
            /// carries `ema.*` tensors, loads from the `ema.*` namespace instead of live model weights.
            $ema_vis fn transfer_from_with_ema(
                &self,
                file: &folo_nn::io::ModelFile,
                load_ema: bool,
            ) -> folo_nn::Result<folo_nn::io::LoadReport> {
                Ok(self.transfer_from_with_options(file, load_ema, false)?.0)
            }

            /// Transfer learning with optional EMA source selection and optional semantic class-name
            /// partial row transfer onto classification output tensors (`match_classes`).
            pub fn transfer_from_with_options(
                &self,
                file: &folo_nn::io::ModelFile,
                load_ema: bool,
                match_classes: bool,
            ) -> folo_nn::Result<(folo_nn::io::LoadReport, Option<crate::model::class_transfer::ClassTransferReport>)> {
                crate::model::io::transfer_from_with_options_impl(
                    self.fused.then_some($fused_msg),
                    self.has_o2o(),
                    &self.classes,
                    file,
                    load_ema,
                    match_classes,
                    |opts| self.load(file, opts),
                    || self.state(),
                    |$o2o_name| $o2o_map,
                )
            }
        }
    };
}
pub(crate) use impl_model_io;

impl_model_io!(
    FoloModel,
    fused_msg: "this model is fused (Conv+BN folded) and can only be loaded for inference; build an unfused model to train",
    ema_vis: pub,
    config: |meta| meta.config.clone(),
    meta_config: |s| s.config.clone(),
    o2o_map: |name| name.strip_prefix("head.").map(|rest| format!("head.o2o.{rest}"))
);

#[allow(clippy::too_many_arguments)]
pub(crate) fn transfer_from_with_options_impl(
    fused_err: Option<&str>,
    has_o2o: bool,
    dst_classes: &[String],
    file: &ModelFile,
    load_ema: bool,
    match_classes: bool,
    load: impl FnOnce(LoadOptions) -> Result<LoadReport>,
    state: impl Fn() -> Vec<(String, Tensor)>,
    map_o2o: impl Fn(&str) -> Option<String>,
) -> Result<(LoadReport, Option<ClassTransferReport>)> {
    let src_classes = &file.metadata().classes;
    let fresh_snapshot =
        if match_classes && src_classes != dst_classes && src_classes.len() == dst_classes.len() {
            Some(snapshot_class_outputs(&state())?)
        } else {
            None
        };
    let opts = if load_ema && file.has_ema() {
        if file.metadata().fused {
            return Err(Error::Load(
                "this file has fused Conv+BN weights (folo.fused = \"true\"), which can only be loaded for \
                 inference; load an unfused weights file or a checkpoint to train"
                    .into(),
            ));
        }
        if let Some(msg) = fused_err {
            return Err(Error::Load(msg.into()));
        }
        LoadOptions::partial(Purpose::Inference)
    } else {
        LoadOptions::partial(Purpose::Training)
    };
    let mut report = load(opts)?;
    if has_o2o && !report.loaded.iter().any(|n| n.starts_with("head.o2o.")) {
        copy_o2o_transfer(state(), &mut report, map_o2o)?;
    }
    let class_report = if match_classes {
        Some(apply_class_row_transfer(
            &state(),
            dst_classes,
            has_o2o,
            file,
            report.source,
            fresh_snapshot.as_ref(),
        )?)
    } else {
        None
    };
    Ok((report, class_report))
}

impl FoloModel {
    /// `folo export` from memory: fuse Conv+BN in `F32` (unless already fused), cast to `dtype` and write a
    /// fused `weights` file. The model itself is not modified.
    pub fn export(&self, path: impl AsRef<Path>, dtype: FloatDType) -> Result<()> {
        let mut meta = self.metadata()?;
        if dtype != FloatDType::F32 {
            meta.extra.remove(quant::META_KEY);
        }
        export_module(path, &meta, self, dtype)
    }
}

impl crate::model::Detector {
    /// Transfer learning with optional EMA source selection: when `load_ema` is true and `file` carries
    /// `ema.*` tensors (for example a full training checkpoint), loads from the `ema.*` namespace instead
    /// of the raw live model weights; otherwise falls back to [`Self::transfer_from`].
    pub fn transfer_from_with_ema(&self, file: &ModelFile, load_ema: bool) -> Result<LoadReport> {
        match self {
            Self::V1(m) => m.transfer_from_with_ema(file, load_ema),
            Self::V2(m) => m.transfer_from_with_ema(file, load_ema),
        }
    }

    /// Transfer learning with optional EMA source selection and optional semantic class-name partial row
    /// transfer onto classification output tensors (`match_classes`).
    pub fn transfer_from_with_options(
        &self,
        file: &ModelFile,
        load_ema: bool,
        match_classes: bool,
    ) -> Result<(LoadReport, Option<ClassTransferReport>)> {
        match self {
            Self::V1(m) => m.transfer_from_with_options(file, load_ema, match_classes),
            Self::V2(m) => m.transfer_from_with_options(file, load_ema, match_classes),
        }
    }
}
