//! `.folo` files of depth models: the detector's config nested in the depth model's (docs/FORMAT.md).

use std::path::Path;

use folo_core::rng::Rng;
use folo_nn::io::{CustomMetadata, FileKind, FoloFile, ModelConfig, Purpose, TaskKind};
use serde::{Deserialize, Serialize};

use super::model::{DepthRange, FoloDepthModel};
use crate::error::{Error, Result};
use crate::model::Detector;
use crate::task_head;

/// `folo.task` of depth files.
pub const TASK: &str = "depth";
/// `folo.config.family` of depth files.
const FAMILY: &str = "folo-depth";
/// The version of the config.
const SPEC: u32 = 1;

/// `folo.config` of a depth file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct DepthConfig {
    family: String,
    spec: u32,
    /// The detector's architecture, for readers that do not know its config.
    arch: String,
    /// The config of the detector that the backbone and the neck come from.
    detector: ModelConfig,
    imgsz: u32,
    #[serde(flatten)]
    range: DepthRange,
}

impl FoloDepthModel {
    /// The architecture's name, for example `folo-n-depth`.
    pub fn arch(&self) -> String {
        format!("{}-{TASK}", self.detector().arch())
    }

    /// The `.folo` metadata of this model (`folo.task = "depth"`).
    pub fn metadata(&self) -> Result<CustomMetadata> {
        let base = self.detector().metadata()?;
        let config = DepthConfig {
            family: FAMILY.into(),
            spec: SPEC,
            arch: self.detector().arch(),
            detector: base.config,
            imgsz: self.imgsz(),
            range: self.range(),
        };
        let mut meta =
            CustomMetadata::new(TaskKind::Other(TASK.into()), FileKind::Weights, self.arch(), config)?;
        (meta.fused, meta.dtype) = (self.is_fused(), base.dtype);
        Ok(meta)
    }

    /// Writes the weights as a `.folo` file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        task_head::save(path, self.metadata()?, self)
    }

    /// Reads a model. Fused files can be loaded for inference only.
    pub fn from_file(file: &FoloFile, purpose: Purpose) -> Result<Self> {
        let meta = file.as_custom_metadata().filter(|m| m.task.as_str() == TASK).ok_or_else(|| {
            Error::Config(format!("this .folo file holds a `{}` model, not a `{TASK}` model", file.task()))
        })?;
        config_error_if!(
            meta.family != FAMILY || meta.spec != SPEC,
            "unknown {TASK} model {} (spec {}): this version reads {FAMILY} (spec {SPEC})",
            meta.family,
            meta.spec
        );
        let cfg: DepthConfig = meta.parse_config()?;
        config_error_if!(cfg.imgsz == 0, "folo.config says imgsz 0, but it must be positive");
        let mut rng = Rng::seed(0);
        let mut detector = Detector::for_task_file(file, &cfg.detector, purpose, &mut rng)?;
        config_error_if!(
            detector.arch() != cfg.arch,
            "folo.config says arch {}, but its detector is {}",
            cfg.arch,
            detector.arch()
        );
        detector.set_imgsz(cfg.imgsz);
        let mut model = Self::from_detector(detector, cfg.range, &mut rng)?;
        if file.file_metadata().fused() && purpose == Purpose::Inference {
            model.fuse()?;
        }
        task_head::load(file, &model, purpose)?;
        Ok(model)
    }

    /// Opens a `.folo` file for inference.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file(&FoloFile::open(path)?, Purpose::Inference)
    }

    /// An unfused `F32` model of the same shape on the CPU. Its weights do not matter.
    pub(crate) fn same_shape(&self) -> Result<Self> {
        Self::from_detector(task_head::same_detector(self.detector())?, self.range(), &mut Rng::seed(0))
    }
}
