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

/// The config of a `task` file.
pub(crate) fn read_config<H: DeserializeOwned>(file: &FoloFile, task: &str) -> Result<TaskConfig<H>> {
    let meta = file.as_custom_metadata().filter(|m| m.task.as_str() == task).ok_or_else(|| {
        Error::Config(format!("this .folo file holds a `{}` model, not a `{task}` model", file.task()))
    })?;
    config_error_if!(
        meta.family != format!("folo-{task}") || meta.spec != SPEC,
        "unknown {task} model {} (spec {}): this version reads folo-{task} (spec {SPEC})",
        meta.family,
        meta.spec
    );
    let cfg: TaskConfig<H> = meta.parse_config()?;
    config_error_if!(
        cfg.classes.len() != cfg.detector.num_classes,
        "folo.config has {} class names for {} classes",
        cfg.classes.len(),
        cfg.detector.num_classes
    );
    Ok(cfg)
}

/// The detector of the config `cfg` of `file`. See [`Detector::for_task_file`] for its weights.
pub(crate) fn build_detector<H>(
    file: &FoloFile,
    cfg: &TaskConfig<H>,
    purpose: Purpose,
    rng: &mut Rng,
) -> Result<Detector> {
    let mut det = Detector::for_task_file(file, &cfg.detector, purpose, rng)?;
    config_error_if!(
        det.arch() != cfg.arch,
        "folo.config says arch {}, but its detector is {}",
        cfg.arch,
        det.arch()
    );
    det.set_classes(cfg.classes.clone())?;
    det.set_imgsz(cfg.imgsz);
    Ok(det)
}

/// An unfused `F32` detector on the CPU with the config of `det`. Its weights are zeros.
pub(crate) fn same_detector(det: &Detector) -> Result<Detector> {
    let mut copy = Detector::for_ema(&det.metadata()?.config)?;
    copy.set_classes(det.classes().to_vec())?;
    copy.set_imgsz(det.imgsz());
    Ok(copy)
}

/// Fills `model` from `file`. All tensors must match.
pub(crate) fn load(file: &FoloFile, model: &dyn Module, purpose: Purpose) -> Result<()> {
    file.load(model, &LoadOptions::strict(purpose))?;
    if purpose == Purpose::Inference {
        model.eval();
    }
    Ok(())
}
