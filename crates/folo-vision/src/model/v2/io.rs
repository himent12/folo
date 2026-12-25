//! `.folo` weight IO for [`FoloV2Model`] through folo-nn (docs/FORMAT.md, docs/MODEL.md §11).

use std::path::Path;

use folo_nn::Result;
use folo_nn::io::{FloatDType, LoadReport, Metadata, ModelFile, export_module};

use super::{FoloV2Config, FoloV2Model};
use crate::model::class_transfer::ClassTransferReport;
use crate::model::io::{build_metadata, impl_model_io, transfer_from_with_options_impl};
use crate::model::quant;

impl_model_io!(
    FoloV2Model,
    fused_msg: "this model is fused (WS-QARep + Conv+BN folded) and can only be loaded for inference; build an unfused model to train",
    build: |meta| FoloV2Model::new(FoloV2Config::from_model_config(&meta.config)?)
);

impl FoloV2Model {
    /// The metadata of a weights file of this model (`folo.arch = "folo2-<scale>"`, `folo.config`,
    /// `folo.classes`, `folo.imgsz`, `folo.fused`, and `folo.quant` when an int8 plan is active).
    pub fn metadata(&self) -> Result<Metadata> {
        build_metadata(
            self,
            self.config.to_model_config()?,
            self.classes.clone(),
            self.imgsz,
            self.fused,
            self.coco_fit(),
            self.int8(),
        )
    }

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

    /// Transfer learning: partial loading for training (copies loaded `head.cls.*` weights into `head.o2o.*.cls`
    /// when initialising a dual-head `o2o` model from an `o2m` checkpoint).
    pub fn transfer_from(&self, file: &ModelFile) -> Result<LoadReport> {
        self.transfer_from_with_ema(file, false)
    }

    pub(crate) fn transfer_from_with_ema(&self, file: &ModelFile, load_ema: bool) -> Result<LoadReport> {
        Ok(self.transfer_from_with_options(file, load_ema, false)?.0)
    }

    /// Transfer learning with optional EMA source selection and optional semantic class-name partial row
    /// transfer onto classification output tensors (`match_classes`).
    pub fn transfer_from_with_options(
        &self,
        file: &ModelFile,
        load_ema: bool,
        match_classes: bool,
    ) -> Result<(LoadReport, Option<ClassTransferReport>)> {
        transfer_from_with_options_impl(
            self.fused.then_some(
                "this model is fused (WS-QARep + Conv+BN folded) and can only be loaded for inference; build an unfused model to train",
            ),
            self.has_o2o(),
            &self.classes,
            file,
            load_ema,
            match_classes,
            |opts| self.load(file, opts),
            || self.state(),
            |name| {
                let (level, suffix) = name.strip_prefix("head.cls.")?.split_once('.')?;
                Some(format!("head.o2o.{level}.cls.{suffix}"))
            },
        )
    }
}
