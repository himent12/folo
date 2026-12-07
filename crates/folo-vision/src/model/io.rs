//! `.folo` weight IO for [`FoloModel`] and shared IO helpers for [`super::v2::FoloV2Model`] (docs/FORMAT.md).

use std::collections::HashMap;
use std::path::Path;

use folo_core::{DType, Device, Tensor};
use folo_nn::io::{
    FileKind, FloatDType, LoadOptions, LoadReport, Metadata, ModelConfig, ModelFile, Purpose, export_module,
};
use folo_nn::{Error, Module, Result};

use super::{FoloModel, quant};

/// Shared `.folo` file-loading contract for [`FoloModel`] and [`super::v2::FoloV2Model`].
pub(crate) trait ModelIo: Module + Sized {
    fn from_meta(meta: &Metadata) -> Result<Self>;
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
    cal: Option<&quant::Calibration>,
) -> Result<Metadata> {
    let mut m = Metadata::new(FileKind::Weights, config, classes, imgsz)?;
    m.fused = fused;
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
    let mut model = M::from_meta(meta)?;
    if meta.fused && purpose == Purpose::Inference {
        model.io_fuse()?;
    }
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
        let mut model = M::from_meta(meta)?;
        model.io_fuse()?;
        model.io_to_dtype(DType::F16)?;
        model.io_to_device(device)?;
        model.io_load(file, LoadOptions::strict(Purpose::Inference))?;
        return Ok(model);
    }
    // Fused and converted on the CPU, then uploaded once (fusing on the device would read every block back).
    let (mut model, _) = load_from_file::<M>(file, Purpose::Inference)?;
    model.io_fuse()?;
    model.io_to_dtype(dtype)?;
    model.io_to_device(device)?;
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

/// Implement [`ModelIo`] and the shared `.folo` persistence methods (`save`, `from_file`, `open`, `from_file_on`,
/// `open_on`, `from_file_for_inference`, `from_file_int8`, `open_int8`, `load`, `state`) for a detector model.
macro_rules! impl_model_io {
    ($ty:ty, fused_msg: $fused_msg:literal, build: |$meta:ident| $build:expr) => {
        impl crate::model::io::ModelIo for $ty {
            fn from_meta($meta: &folo_nn::io::Metadata) -> folo_nn::Result<Self> {
                let mut model = $build?;
                model.set_classes($meta.classes.clone())?;
                model.set_imgsz($meta.imgsz);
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
                crate::model::io::load_checked(
                    self,
                    self.fused,
                    $fused_msg,
                    &self.classes,
                    file,
                    opts,
                    || {
                        let _ = self.active_int8();
                    },
                )
            }

            /// Every tensor (parameters and buffers) with its name, in canonical order.
            pub fn state(&self) -> Vec<(String, folo_core::Tensor)> {
                folo_nn::Module::named_tensors(self).into_iter().map(|t| (t.name, t.tensor)).collect()
            }
        }
    };
}
pub(crate) use impl_model_io;

impl_model_io!(
    FoloModel,
    fused_msg: "this model is fused (Conv+BN folded) and can only be loaded for inference; build an unfused model to train",
    build: |meta| FoloModel::new(meta.config.clone())
);

impl FoloModel {
    /// The metadata of a weights file of this model (`folo.arch`, `folo.config`, `folo.classes`, `folo.imgsz`,
    /// `folo.fused`, and `folo.quant` when an int8 plan is active).
    pub fn metadata(&self) -> Result<Metadata> {
        build_metadata(self, self.config.clone(), self.classes.clone(), self.imgsz, self.fused, self.int8())
    }

    /// `folo export` from memory: fuse Conv+BN in `F32` (unless already fused), cast to `dtype` and write a
    /// fused `weights` file. The model itself is not modified.
    pub fn export(&self, path: impl AsRef<Path>, dtype: FloatDType) -> Result<()> {
        let mut meta = self.metadata()?;
        if dtype != FloatDType::F32 {
            meta.extra.remove(quant::META_KEY);
        }
        export_module(path, &meta, self, dtype)
    }

    /// Transfer learning: partial loading for training (copies loaded `head.*` weights into `head.o2o.*` when
    /// initialising a dual-head `o2o` model from an `o2m` checkpoint).
    pub fn transfer_from(&self, file: &ModelFile) -> Result<LoadReport> {
        self.transfer_from_with_ema(file, false)
    }

    /// Transfer learning with optional EMA source selection: when `load_ema` is true and `file` carries
    /// `ema.*` tensors (for example a full training checkpoint), loads from the `ema.*` namespace instead
    /// of the raw live model weights; otherwise falls back to loading the model namespace.
    pub fn transfer_from_with_ema(&self, file: &ModelFile, load_ema: bool) -> Result<LoadReport> {
        let opts = if load_ema && file.has_ema() {
            ensure_unfused_for_transfer_v1(self.fused, file)?;
            LoadOptions::partial(Purpose::Inference)
        } else {
            LoadOptions::partial(Purpose::Training)
        };
        let mut report = self.load(file, opts)?;
        if self.has_o2o() && !report.loaded.iter().any(|n| n.starts_with("head.o2o.")) {
            copy_o2o_transfer(self.state(), &mut report, |name| {
                name.strip_prefix("head.").map(|rest| format!("head.o2o.{rest}"))
            })?;
        }
        Ok(report)
    }
}

fn ensure_unfused_for_transfer_v1(model_fused: bool, file: &ModelFile) -> Result<()> {
    if file.metadata().fused {
        return Err(Error::Load(
            "this file has fused Conv+BN weights (folo.fused = \"true\"), which can only be loaded for \
             inference; load an unfused weights file or a checkpoint to train"
                .into(),
        ));
    }
    if model_fused {
        return Err(Error::Load(
            "this model is fused (Conv+BN folded) and can only be loaded for inference; build an unfused model to train"
                .into(),
        ));
    }
    Ok(())
}

impl crate::model::Detector {
    /// Transfer learning with optional EMA source selection: when `load_ema` is true and `file` carries
    /// `ema.*` tensors (for example a full training checkpoint), loads from the `ema.*` namespace instead
    /// of the raw live model weights; otherwise falls back to [`Self::transfer_from`].
    pub fn transfer_from_with_ema(&self, file: &ModelFile, load_ema: bool) -> Result<LoadReport> {
        if !load_ema || !file.has_ema() {
            return self.transfer_from(file);
        }
        if file.metadata().fused {
            return Err(Error::Load(
                "this file has fused Conv+BN weights (folo.fused = \"true\"), which can only be loaded for \
                 inference; load an unfused weights file or a checkpoint to train"
                    .into(),
            ));
        }
        if self.is_fused() {
            return Err(Error::Load(
                match self {
                    Self::V1(_) => {
                        "this model is fused (Conv+BN folded) and can only be loaded for inference; build an unfused model to train"
                    }
                    Self::V2(_) => {
                        "this model is fused (WS-QARep + Conv+BN folded) and can only be loaded for inference; build an unfused model to train"
                    }
                }
                .into(),
            ));
        }
        let opts = LoadOptions::partial(Purpose::Inference);
        let mut report = match self {
            Self::V1(m) => m.load(file, opts)?,
            Self::V2(m) => m.load(file, opts)?,
        };
        if self.has_o2o() && !report.loaded.iter().any(|n| n.starts_with("head.o2o.")) {
            match self {
                Self::V1(m) => copy_o2o_transfer(m.state(), &mut report, |name| {
                    name.strip_prefix("head.").map(|rest| format!("head.o2o.{rest}"))
                })?,
                Self::V2(m) => copy_o2o_transfer(m.state(), &mut report, |name| {
                    let (level, suffix) = name.strip_prefix("head.cls.")?.split_once('.')?;
                    Some(format!("head.o2o.{level}.cls.{suffix}"))
                })?,
            }
        }
        Ok(report)
    }
}
