//! Mock weights (`GET /api/models/{id}/weights`): real `.folo` files of the folo-n architecture with seeded random
//! weights, generated on first request and cached in memory (`format=onnx` runs the real exporter).

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::SystemTime;

use axum::body::Bytes;
use folo_api::{Head, Model, ModelPrecision};
use folo_core::rng::Rng;
use folo_nn::io::{FloatDType, ModelConfig, ModelFile, write_weights};
use folo_vision::FoloModel;

use crate::error::{Error, Result};
use crate::store::{Weights, WeightsBody, WeightsFormat, weights_file_name};
use crate::util::fnv1a;

type Key = (Vec<String>, u32, Head, WeightsFormat);

pub(super) struct MockWeights {
    born: SystemTime,
    files: Mutex<HashMap<Key, (Bytes, String)>>,
}

impl MockWeights {
    pub(super) fn new() -> MockWeights {
        MockWeights { born: SystemTime::now(), files: Mutex::default() }
    }

    pub(super) fn get(&self, model: &Model, format: WeightsFormat) -> Result<Weights> {
        let file = match format {
            WeightsFormat::Stored if model.precision == Some(ModelPrecision::F16) => WeightsFormat::F16,
            f => f,
        };
        let (bytes, etag) = self.file(&model.classes, model.imgsz, model.head, file)?;
        Ok(Weights {
            len: bytes.len() as u64,
            body: WeightsBody::Bytes(bytes),
            modified: self.born,
            etag,
            file_name: weights_file_name(&model.name, format),
        })
    }

    fn file(
        &self,
        classes: &[String],
        imgsz: u32,
        head: Head,
        format: WeightsFormat,
    ) -> Result<(Bytes, String)> {
        let key = (classes.to_vec(), imgsz, head, format);
        if let Some(f) = self.files.lock().unwrap().get(&key) {
            return Ok(f.clone());
        }
        let load_base = || -> Result<ModelFile> {
            let (f32_bytes, _) = self.file(classes, imgsz, head, WeightsFormat::Stored)?;
            ModelFile::from_bytes(f32_bytes.to_vec()).map_err(internal)
        };
        let bytes = match format {
            WeightsFormat::Stored => generate(classes, imgsz, head)?,
            WeightsFormat::F16 => {
                let mut out = Vec::new();
                load_base()?.export_to(&mut out, FloatDType::F16).map_err(internal)?;
                out
            }
            WeightsFormat::Onnx(switches) => crate::models::onnx_export(&load_base()?, switches)?.bytes,
        };
        let etag = format!("\"{:x}-{:016x}\"", bytes.len(), fnv1a(&bytes));
        let f = (Bytes::from(bytes), etag);
        Ok(self.files.lock().unwrap().entry(key).or_insert(f).clone())
    }
}

fn internal(e: folo_nn::Error) -> Error {
    Error::internal(format!("generating mock weights: {e}"))
}

fn generate(classes: &[String], imgsz: u32, head: Head) -> Result<Vec<u8>> {
    let mut config = ModelConfig::new("n", classes.len()).map_err(internal)?;
    config.head = head.as_str().into();
    let mut model = FoloModel::with_rng(config, &mut Rng::seed(fnv1a(classes.join("\n").as_bytes())))
        .map_err(internal)?;
    model.set_classes(classes.to_vec()).map_err(internal)?;
    model.set_imgsz(imgsz);
    let mut out = Vec::new();
    write_weights(&mut out, &model.metadata().map_err(internal)?, &model).map_err(internal)?;
    Ok(out)
}
