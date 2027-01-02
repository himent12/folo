//! `.folo` files of detectors with an extra head: the detector's config nested in the task's (docs/FORMAT.md).

use std::path::Path;

use folo_core::rng::Rng;
use folo_nn::Module;
use folo_nn::io::{
    CustomMetadata, FileKind, FileMetadata, FoloFile, LoadOptions, ModelConfig, Purpose, TaskKind,
    save_weights_any,
};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::model::Detector;

/// The version of these configs.
const SPEC: u32 = 1;

/// `folo.config` of a task file. `H` holds the keys of the extra head.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct TaskConfig<H> {
    family: String,
    spec: u32,
    /// The detector's architecture, for readers that do not know its config.
    arch: String,
    pub classes: Vec<String>,
    pub imgsz: u32,
    pub detector: ModelConfig,
    #[serde(flatten)]
    pub head: H,
}

/// Metadata of a model made of `det` and a head described by `head`. `task` is `folo.task`, and the family is
/// `folo-<task>`.
pub(crate) fn metadata<H: Serialize>(det: &Detector, task: &str, head: H) -> Result<CustomMetadata> {
    let base = det.metadata()?;
    let config = TaskConfig {
        family: format!("folo-{task}"),
        spec: SPEC,
        arch: det.arch(),
        classes: det.classes().to_vec(),
        imgsz: det.imgsz(),
        detector: base.config,
        head,
    };
    let arch = format!("{}-{task}", det.arch());
    let mut meta = CustomMetadata::new(TaskKind::Other(task.into()), FileKind::Weights, arch, config)?;
    (meta.fused, meta.dtype) = (det.is_fused(), base.dtype);
    Ok(meta)
}

/// Writes the weights of `model`.
pub(crate) fn save(path: impl AsRef<Path>, meta: CustomMetadata, model: &dyn Module) -> Result<()> {
    Ok(save_weights_any(path, &FileMetadata::Custom(meta), model)?)
}

/// Validates that `file` holds a custom `task` model of `SPEC` and returns its metadata.
pub(crate) fn read_task_metadata<'a>(file: &'a FoloFile, task: &str) -> Result<&'a CustomMetadata> {
    let meta = file.as_custom_metadata().filter(|m| m.task.as_str() == task).ok_or_else(|| {
        Error::Config(format!("this .folo file holds a `{}` model, not a `{task}` model", file.task()))
    })?;
    config_error_if!(
        meta.family != format!("folo-{task}") || meta.spec != SPEC,
        "unknown {task} model {} (spec {}): this version reads folo-{task} (spec {SPEC})",
        meta.family,
        meta.spec
    );
    Ok(meta)
}

/// The config of a `task` file.
pub(crate) fn read_config<H: DeserializeOwned>(file: &FoloFile, task: &str) -> Result<TaskConfig<H>> {
    let cfg: TaskConfig<H> = read_task_metadata(file, task)?.parse_config()?;
    config_error_if!(
        cfg.classes.len() != cfg.detector.num_classes,
        "folo.config has {} class names for {} classes",
        cfg.classes.len(),
        cfg.detector.num_classes
    );
    Ok(cfg)
}

/// Builds a detector from `detector_cfg` in `file`, checking its architecture and applying `imgsz`.
pub(crate) fn build_detector_checked(
    file: &FoloFile,
    detector_cfg: &ModelConfig,
    arch: &str,
    imgsz: u32,
    purpose: Purpose,
    rng: &mut Rng,
) -> Result<Detector> {
    let mut det = Detector::for_task_file(file, detector_cfg, purpose, rng)?;
    config_error_if!(det.arch() != arch, "folo.config says arch {arch}, but its detector is {}", det.arch());
    det.set_imgsz(imgsz);
    Ok(det)
}

/// The detector of the config `cfg` of `file`. See [`Detector::for_task_file`] for its weights.
pub(crate) fn build_detector<H>(
    file: &FoloFile,
    cfg: &TaskConfig<H>,
    purpose: Purpose,
    rng: &mut Rng,
) -> Result<Detector> {
    let mut det = build_detector_checked(file, &cfg.detector, &cfg.arch, cfg.imgsz, purpose, rng)?;
    det.set_classes(cfg.classes.clone())?;
    Ok(det)
}

/// An unfused `F32` detector on the CPU with the config of `det`. Its weights are zeros.
pub(crate) fn same_detector(det: &Detector) -> Result<Detector> {
    let mut copy = Detector::for_ema(&det.metadata()?.config)?;
    copy.set_classes(det.classes().to_vec())?;
    copy.set_imgsz(det.imgsz());
    Ok(copy)
}

/// Match each child module's dtype, device and training mode to `det`.
pub(crate) fn place_like_detector(det: &Detector, mods: &mut [&mut dyn Module]) -> Result<()> {
    let (dtype, device, training) = (det.dtype(), det.device(), det.is_training());
    for m in mods {
        m.to_dtype(dtype)?;
        m.to_device(device)?;
        m.set_training(training);
    }
    Ok(())
}

/// Fills `model` from `file`. All tensors must match.
pub(crate) fn load(file: &FoloFile, model: &dyn Module, purpose: Purpose) -> Result<()> {
    file.load(model, &LoadOptions::strict(purpose))?;
    if purpose == Purpose::Inference {
        model.eval();
    }
    Ok(())
}

/// Fuses `model` when loading a fused file for inference, then loads its tensors strictly.
pub(crate) fn finish_from_file<M: Module>(
    file: &FoloFile,
    purpose: Purpose,
    mut model: M,
    fuse: impl FnOnce(&mut M) -> Result<()>,
) -> Result<M> {
    if file.file_metadata().fused() && purpose == Purpose::Inference {
        fuse(&mut model)?;
    }
    load(file, &model, purpose)?;
    Ok(model)
}

/// Reads a `TaskConfig<H>` file, builds its detector and task head, fuses when needed, and loads weights.
pub(crate) fn from_file<H: DeserializeOwned, M: Module>(
    file: &FoloFile,
    task: &str,
    purpose: Purpose,
    build: impl FnOnce(Detector, H, &mut Rng) -> Result<M>,
    fuse: impl FnOnce(&mut M) -> Result<()>,
) -> Result<M> {
    let cfg = read_config::<H>(file, task)?;
    let mut rng = Rng::seed(0);
    let detector = build_detector(file, &cfg, purpose, &mut rng)?;
    let model = build(detector, cfg.head, &mut rng)?;
    finish_from_file(file, purpose, model, fuse)
}

/// Shared `fuse` / `is_fused` / `device` / `dtype` (and optional `save` / `open`) methods on task models
/// wrapping a `detector: Detector` plus one or more fusible head modules.
macro_rules! task_model_common {
    (fuse: $($branch:ident),+ $(,)?) => {
        /// Folds every BatchNorm into its convolution and switches to evaluation mode.
        pub fn fuse(&mut self) -> crate::error::Result<()> {
            use crate::model::blocks::Fuse as _;
            use folo_nn::Module as _;
            self.eval();
            self.detector.fuse()?;
            $(self.$branch.fuse_()?;)+
            Ok(())
        }

        /// Whether the model is fused.
        pub fn is_fused(&self) -> bool {
            self.detector.is_fused()
        }

        /// Device of the weights.
        pub fn device(&self) -> folo_core::Device {
            self.detector.device()
        }

        /// Type of the weights, `F32` or `F16`.
        pub fn dtype(&self) -> folo_core::DType {
            self.detector.dtype()
        }
    };
    (fuse: $($branch:ident),+; io) => {
        crate::task_head::task_model_common!(fuse: $($branch),+);

        /// Writes the weights as a `.folo` file.
        pub fn save(&self, path: impl AsRef<std::path::Path>) -> crate::error::Result<()> {
            crate::task_head::save(path, self.metadata()?, self)
        }

        /// Opens a `.folo` file for inference.
        pub fn open(path: impl AsRef<std::path::Path>) -> crate::error::Result<Self> {
            Self::from_file(&folo_nn::io::FoloFile::open(path)?, folo_nn::io::Purpose::Inference)
        }
    };
}
pub(crate) use task_model_common;
