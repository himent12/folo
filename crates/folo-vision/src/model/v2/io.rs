//! `.folo` weight IO for [`FoloV2Model`] through folo-nn (docs/FORMAT.md, docs/MODEL.md §11).

use std::path::Path;

use folo_nn::Result;
use folo_nn::io::{FloatDType, export_module};

use super::{FoloV2Config, FoloV2Model};
use crate::model::io::impl_model_io;
use crate::model::quant;

impl_model_io!(
    FoloV2Model,
    fused_msg: "this model is fused (WS-QARep + Conv+BN folded) and can only be loaded for inference; build an unfused model to train",
    ema_vis: pub(crate),
    build: |meta| FoloV2Model::new(FoloV2Config::from_model_config(&meta.config)?),
    meta_config: |s| s.config.to_model_config()?,
    o2o_map: |name| {
        let (level, suffix) = name.strip_prefix("head.cls.")?.split_once('.')?;
        Some(format!("head.o2o.{level}.cls.{suffix}"))
    }
);

impl FoloV2Model {
    /// Export a fused `.folo` weights file at `dtype`: folds all `WS-QARepConv3x3` multi-branch kernels and
    /// BatchNorms on a detached CPU `F32` clone (leaving `self` untouched), casts once to `dtype`, and writes
    /// atomically.
    pub fn export(&self, path: impl AsRef<Path>, dtype: FloatDType) -> Result<()> {
        let fused = self.fused_cpu_f32_clone()?;
        let mut meta = fused.metadata()?;
        if dtype != FloatDType::F32 {
            meta.extra.remove(quant::META_KEY);
        }
        export_module(path, &meta, &fused, dtype)
    }
}
