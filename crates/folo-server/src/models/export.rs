//! Model exports (`POST /api/models/{id}/export`) to `<data dir>/exports/` and shared [`onnx_export`].

use std::path::Path;

use folo_api::{ExportFormat, ExportResult, ExportSpec};
use folo_nn::io::{FloatDType, ModelFile, Purpose};
use folo_vision::export::onnx::{self, DynamicAxes, OnnxOptions};
use folo_vision::model::v2::FoloV2Model;
use folo_vision::train::{Reads, check_weights};

use crate::engine::{self, engine_error, nn_error};
use crate::error::{Error, Result};

use super::{ModelRef, Models};

const MAX_STEM_BYTES: usize = 200;

impl Models {
    /// Exports `m` to `<data dir>/exports/` without overwriting existing files.
    pub fn export(&self, m: &ModelRef, spec: ExportSpec) -> Result<ExportResult> {
        self.export_with_axes(m, spec, DynamicAxes::from_dynamic(spec.onnx.dynamic))
    }

    /// Exports `m` with independent ONNX dynamic batch / spatial axes.
    pub fn export_with_axes(
        &self,
        m: &ModelRef,
        spec: ExportSpec,
        axes: DynamicAxes,
    ) -> Result<ExportResult> {
        let file = engine::read_model_file(&m.path)?;
        check_weights(&m.path, file.as_folo_file(), Reads::Averaged).map_err(engine_error)?;
        let dir = self.data_dir.join("exports");
        std::fs::create_dir_all(&dir)
            .map_err(|e| Error::internal(format!("creating {}: {e}", dir.display())))?;
        let base = export_stem(&m.model.name);
        let (suffix, ext) = match spec.format {
            ExportFormat::FoloF16 => ("-f16", "folo"),
            ExportFormat::Onnx => (spec.onnx.file_suffix(), "onnx"),
        };
        let name = |n: u32| {
            let tag = if n == 1 { String::new() } else { format!("-{n}") };
            dir.join(format!("{base}{suffix}{tag}.{ext}"))
        };
        let creating = |e: std::io::Error| Error::internal(format!("creating {}: {e}", name(1).display()));
        let tmp = folo_nn::io::temp_path(&dir).map_err(creating)?;
        let written = match spec.format {
            ExportFormat::FoloF16 => export_folo_f16(&file, &tmp),
            ExportFormat::Onnx => onnx_export_with_axes(&file, spec.onnx, axes)
                .and_then(|x| x.write_to(&tmp).map_err(engine_error)),
        }
        .and_then(|()| folo_nn::io::publish_free(&tmp, name).map_err(creating));
        let out = written.inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })?;
        let bytes = std::fs::metadata(&out).map(|x| x.len()).unwrap_or(0);
        Ok(ExportResult { path: folo_api::json::path(&out), bytes })
    }
}

fn export_stem(name: &str) -> String {
    let mut stem = String::new();
    for c in name.chars() {
        let c = if c.is_control() || matches!(c, '/' | '\\' | ':' | '<' | '>' | '"' | '|' | '?' | '*') {
            '-'
        } else {
            c
        };
        if stem.len() + c.len_utf8() > MAX_STEM_BYTES {
            break;
        }
        stem.push(c);
    }
    stem
}

fn load_fused_v2(file: &ModelFile) -> Result<FoloV2Model> {
    let (mut model, _) = FoloV2Model::from_file(file, Purpose::Inference).map_err(nn_error)?;
    model.fuse().map_err(nn_error)?;
    Ok(model)
}

fn export_folo_f16_with(
    file: &ModelFile,
    path: &Path,
    propagate: impl FnOnce(&ModelFile, &mut folo_nn::io::Metadata),
) -> Result<()> {
    let mut meta = file.metadata().clone();
    propagate(file, &mut meta);
    if meta.config.is_v2() {
        let model = load_fused_v2(file)?;
        meta.fused = true;
        folo_nn::io::export_tensors(path, &meta, model.state(), FloatDType::F16).map_err(nn_error)
    } else {
        let tensors = file.inference_tensors().map_err(nn_error)?;
        folo_nn::io::export_tensors(path, &meta, tensors, FloatDType::F16).map_err(nn_error)
    }
}

pub(crate) fn export_folo_f16(file: &ModelFile, path: &Path) -> Result<()> {
    export_folo_f16_with(file, path, folo_vision::preset::propagate_coco_fit)
}

/// Exports `file` (v1 or v2) to ONNX with `switches`.
pub fn onnx_export(file: &ModelFile, switches: folo_api::OnnxSwitches) -> Result<onnx::OnnxExport> {
    onnx_export_with_axes(file, switches, DynamicAxes::from_dynamic(switches.dynamic))
}

/// Exports `file` to ONNX with independent dynamic batch and spatial axes.
pub fn onnx_export_with_axes(
    file: &ModelFile,
    switches: folo_api::OnnxSwitches,
    axes: DynamicAxes,
) -> Result<onnx::OnnxExport> {
    let mut opts = OnnxOptions::new(file.metadata().imgsz);
    (opts.decode, opts.dynamic, opts.half) = (switches.decode, axes.batch && axes.hw, switches.half);
    opts.metadata = file.metadata().for_weights().to_map();
    if file.metadata().config.is_v2() {
        let names: std::collections::BTreeMap<String, &str> =
            file.metadata().classes.iter().enumerate().map(|(i, c)| (i.to_string(), c.as_str())).collect();
        if let Ok(json_names) = serde_json::to_string(&names) {
            opts.metadata.insert("names".into(), json_names);
        }
        let model = load_fused_v2(file)?;
        onnx::export_v2_with_axes(&model, &opts, axes).map_err(engine_error)
    } else {
        onnx::export_file_with_axes(file, &opts, axes).map_err(engine_error)
    }
}

#[cfg(test)]
mod tests {
    use folo_nn::Module;
    use folo_nn::io::Metadata;
    use folo_test_support::TestDir;
    use folo_vision::model::v2::FoloV2Config;
    use folo_vision::model::{FoloModel, ModelConfig};
    use folo_vision::preset::{COCO_CLASSES, COCO_FIT_META_KEY, metadata_coco_fit};

    use super::*;

    fn save_unfused_keyless(path: &Path, v2: bool) {
        let classes: Vec<String> = COCO_CLASSES.iter().map(|s| (*s).to_string()).collect();
        let mut rng = folo_core::rng::Rng::seed(13);
        if v2 {
            let mut m = FoloV2Model::with_rng(FoloV2Config::new("n", 80).unwrap(), &mut rng).unwrap();
            m.set_classes(classes).unwrap();
            m.set_imgsz(64);
            m.eval();
            m.save(path).unwrap();
        } else {
            let mut m = FoloModel::with_rng(ModelConfig::new("n", 80).unwrap(), &mut rng).unwrap();
            m.set_classes(classes).unwrap();
            m.set_imgsz(64);
            m.eval();
            m.save(path).unwrap();
        }
    }

    #[test]
    fn export_folo_f16_propagates_coco_fit_for_keyless_v1_and_v2_without_marking_custom_80_class() {
        let dir = TestDir::new("server-export-f16-coco-fit");
        let stamp_true = |_file: &ModelFile, meta: &mut Metadata| {
            meta.extra.insert(COCO_FIT_META_KEY.into(), "true".into());
        };
        for (tag, v2) in [("v1", false), ("v2", true)] {
            let src = dir.join(format!("{tag}-src.folo"));
            save_unfused_keyless(&src, v2);
            let file = ModelFile::open(&src).unwrap();
            assert_eq!(metadata_coco_fit(file.metadata()), None);

            // Keyless published release seam: stamped `folo.coco_fit = "true"` survives fused F16 export.
            let stamped = dir.join(format!("{tag}-stamped-f16.folo"));
            export_folo_f16_with(&file, &stamped, stamp_true).unwrap();
            let reopened_stamped = ModelFile::open(&stamped).unwrap();
            assert_eq!(reopened_stamped.metadata().dtype, FloatDType::F16, "{tag} stamped dtype");
            assert!(reopened_stamped.metadata().fused, "{tag} stamped fused");
            assert_eq!(metadata_coco_fit(reopened_stamped.metadata()), Some(true), "{tag} stamped coco_fit");

            // Unmarked 80-class custom checkpoint: real `export_folo_f16` must NEVER grant `folo.coco_fit`.
            let unmarked = dir.join(format!("{tag}-unmarked-f16.folo"));
            export_folo_f16(&file, &unmarked).unwrap();
            let reopened_unmarked = ModelFile::open(&unmarked).unwrap();
            assert_eq!(reopened_unmarked.metadata().dtype, FloatDType::F16, "{tag} unmarked dtype");
            assert!(reopened_unmarked.metadata().fused, "{tag} unmarked fused");
            assert_eq!(metadata_coco_fit(reopened_unmarked.metadata()), None, "{tag} unmarked coco_fit");
        }
        // Atomic writes leave no `.tmp` files behind.
        let temps: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(temps.is_empty(), "leftover temp files: {temps:?}");
    }
}
