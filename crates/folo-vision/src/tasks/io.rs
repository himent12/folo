//! `.folo` files of the task models (docs/FORMAT.md, Non-detection files).

use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, FoloFile, ModelConfig, TaskKind};
use folo_nn::{Error, Result};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

/// The `folo.config` object of a task model: what a detection file keeps in `folo.arch`, `folo.classes` and
/// `folo.imgsz`, the config of the detector whose backbone it uses, and the task's own settings `E`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct TaskConfig<E> {
    pub family: String,
    pub spec: u32,
    /// Architecture of the detector it is built on: `folo-n`, `folo2-s`, …
    pub arch: String,
    pub classes: Vec<String>,
    pub imgsz: u32,
    pub detector: ModelConfig,
    #[serde(flatten)]
    pub task: E,
}

/// The names that mark one task's files.
pub(crate) struct TaskFormat {
    /// `folo.task`.
    pub task: &'static str,
    /// `folo.config.family`.
    pub family: &'static str,
    /// `folo.config.spec`.
    pub spec: u32,
}

fn base_arch(detector: &ModelConfig) -> String {
    format!("{}-{}", detector.family, detector.scale)
}

impl TaskFormat {
    /// `folo.arch` of a model on the backbone of `detector`: `folo-n-obb`, …
    pub fn arch(&self, detector: &ModelConfig) -> String {
        format!("{}-{}", base_arch(detector), self.task)
    }

    pub fn task_config<E>(
        &self,
        detector: ModelConfig,
        classes: Vec<String>,
        imgsz: u32,
        task: E,
    ) -> TaskConfig<E> {
        let (family, arch) = (self.family.into(), base_arch(&detector));
        TaskConfig { family, spec: self.spec, arch, classes, imgsz, detector, task }
    }

    /// Metadata of a weights file.
    pub fn metadata<E: Serialize>(&self, config: &TaskConfig<E>, fused: bool) -> Result<FileMetadata> {
        let (kind, arch) = (TaskKind::Other(self.task.into()), self.arch(&config.detector));
        let mut meta = CustomMetadata::new(kind, FileKind::Weights, arch, config)?;
        meta.fused = fused;
        Ok(FileMetadata::Custom(meta))
    }

    /// The config of `file`, after checking that the file belongs to this task and its numbers agree.
    pub fn config<E: DeserializeOwned>(&self, file: &FoloFile) -> Result<TaskConfig<E>> {
        let meta = file.as_custom_metadata().filter(|m| m.task.as_str() == self.task).ok_or_else(|| {
            Error::Metadata(format!("this file has folo.task `{}`, expected `{}`", file.task(), self.task))
        })?;
        let c: TaskConfig<E> = meta.parse_config()?;
        if c.family != self.family || c.spec != self.spec {
            return Err(Error::Metadata(format!(
                "unsupported {} model family `{}` spec {} (this version reads `{}` spec {})",
                self.task, c.family, c.spec, self.family, self.spec
            )));
        }
        c.detector.validate()?;
        if c.arch != base_arch(&c.detector) {
            return Err(Error::Metadata(format!(
                "folo.config names the architecture `{}`, but its detector is a `{}`",
                c.arch,
                base_arch(&c.detector)
            )));
        }
        check_classes(&c.classes, c.detector.num_classes)?;
        Ok(c)
    }
}

pub(crate) fn check_classes(classes: &[String], n: usize) -> Result<()> {
    if classes.len() != n {
        return Err(Error::Invalid(format!("the model has {n} classes, got {} names", classes.len())));
    }
    Ok(())
}
