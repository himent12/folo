//! `.folo` files of depth models: the detector's config nested in the depth model's (docs/FORMAT.md).

use folo_core::rng::Rng;
use folo_nn::io::{CustomMetadata, FileKind, FoloFile, ModelConfig, Purpose, TaskKind};
use serde::{Deserialize, Serialize};

use super::model::{DepthRange, FoloDepthModel};
use crate::error::Result;
use crate::task_head;

/// `folo.task` of depth files.
pub const TASK: &str = "depth";
const FAMILY: &str = "folo-depth";
const SPEC: u32 = 1;

/// `folo.config` of a depth file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct DepthConfig {
    family: String,
    spec: u32,
    arch: String,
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

    /// Reads a model. Fused files can be loaded for inference only.
    pub fn from_file(file: &FoloFile, purpose: Purpose) -> Result<Self> {
        let cfg: DepthConfig = task_head::read_task_metadata(file, TASK)?.parse_config()?;
        config_error_if!(cfg.imgsz == 0, "folo.config says imgsz 0, but it must be positive");
        let mut rng = Rng::seed(0);
        let detector =
            task_head::build_detector_checked(file, &cfg.detector, &cfg.arch, cfg.imgsz, purpose, &mut rng)?;
        let model = Self::from_detector(detector, cfg.range, &mut rng)?;
        task_head::finish_from_file(file, purpose, model, Self::fuse)
    }

    /// An unfused `F32` model of the same shape on the CPU. Its weights do not matter.
    pub(crate) fn same_shape(&self) -> Result<Self> {
        Self::from_detector(task_head::same_detector(self.detector())?, self.range(), &mut Rng::seed(0))
    }
}
