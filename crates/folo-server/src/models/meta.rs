//! `.folo` header metadata reading ([`read_meta`]), [`FileMeta`], [`ModelRef`], FLOPs estimates, and ID helpers.

use std::path::{Path, PathBuf};

use axum::http::StatusCode;
use folo_api::{Arch, Head, Model, ModelMetrics, ModelPrecision, ModelSource, ModelV2Config, TrainedWith};
use folo_nn::io::safetensors::Container;
use folo_nn::io::{CustomMetadata, FileMetadata, Metadata, ModelConfig, Namespace};
use serde::Deserialize;

use crate::engine::nn_error;
use crate::error::{Error, Result};
use crate::runs::DatasetRef;
use crate::util::{fnv1a, rfc3339};

/// The vision tasks besides detection whose files are listed as models. World, Omni and RL files have their own lists.
const TASKS: [&str; 6] = ["segment", "pose", "classify", "obb", "semseg", "depth"];

/// Metadata extracted from a `.folo` file header.
#[derive(Clone, Debug)]
pub struct FileMeta {
    /// `folo.task`, one of [`TASKS`] (`None` for detectors).
    pub task: Option<String>,
    pub arch: Arch,
    pub arch_name: String,
    /// The detector: the model itself, or what a task's head sits on (`None` without one, or with only its backbone).
    pub detector: Option<ModelConfig>,
    /// Full structural FOLO v2 recipe from `folo.config` (`None` for v1 models).
    pub v2: Option<ModelV2Config>,
    pub imgsz: u32,
    pub classes: Vec<String>,
    pub params: u64,
    pub bytes: u64,
    pub created: String,
    pub metrics: Option<ModelMetrics>,
    pub head: Head,
    pub trained_with: Option<TrainedWith>,
    pub precision: Option<ModelPrecision>,
    pub fused: Option<bool>,
}

crate::util::delegate_methods! {
    pub(super) fn precision(dtype: Option<&str>) -> Option<ModelPrecision> => match dtype? { "F32" => Some(ModelPrecision::F32), "F16" => Some(ModelPrecision::F16), _ => None };
    pub(super) fn fused(fused: Option<&str>) -> Option<bool> => match fused { None | Some("false") => Some(false), Some("true") => Some(true), Some(_) => None };
    pub(super) fn trained_with(train: Option<&String>) -> Option<TrainedWith> => { let t: TrainMeta = serde_json::from_str(train?).ok()?; Some(TrainedWith { amp: t.amp, imgsz: t.imgsz, epochs: t.epochs }) };
    pub(crate) fn gflops_640(arch: Arch) -> f64 => match arch { Arch::N => 6.54, Arch::S => 21.59, Arch::M => 68.10, Arch::L => 87.15, Arch::X => 195.27 };
    fn is_buffer(name: &str) -> bool => name.ends_with("running_mean") || name.ends_with("running_var") || name.ends_with("num_batches_tracked");
    /// Stable 8-hex-digit id (`m_xxxxxxxx`) for a `.folo` file under `<data dir>/models`.
    pub fn file_model_id(path: &Path) -> String => { let h = fnv1a(path.to_string_lossy().as_bytes()); format!("m_{:08x}", (h >> 32) as u32 ^ h as u32) };
    /// GFLOPs per image of a detector, to two decimals. 0 for a config that cannot be counted, so that the model stays in the list.
    fn flops_g(detector: &ModelConfig, imgsz: u32) -> f64 => (folo_vision::train::forward_gflops(detector, imgsz).unwrap_or(0.0) * 100.0).round() / 100.0;
}

pub(crate) fn read_meta(path: &Path) -> Result<FileMeta> {
    let file = std::fs::File::open(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            Error::new(
                StatusCode::NOT_FOUND,
                "model_not_found",
                format!("{} no longer exists", path.display()),
            )
        } else {
            nn_error(folo_nn::Error::Io { path: path.display().to_string(), source: e })
        }
    })?;
    read_meta_from_file(file, path)
}

/// Completes `file` for a detector.
fn detector_meta(file: FileMeta, m: Metadata) -> FileMeta {
    let file = file.with_detector(&m.config);
    FileMeta {
        arch_name: format!("{}-{}", m.config.family, m.config.scale),
        imgsz: m.imgsz,
        metrics: m.metrics.map(|x| ModelMetrics {
            map50: x.map50 as f32,
            map50_95: x.map50_95 as f32,
            precision: x.precision as f32,
            recall: x.recall as f32,
            best_f1_conf: x.best_f1_conf.map(|c| c as f32),
        }),
        created: m.created.unwrap_or(file.created),
        classes: m.classes,
        ..file
    }
}

/// Refuses a model of another task than detection, for everything that runs or reads it as a detector.
pub(crate) fn require_detector(m: &Model) -> Result<()> {
    match &m.task {
        Some(task) => Err(other_task(m, task, "the server can only do this with detection models")),
        None => Ok(()),
    }
}

/// The error for a model `m` of a `task` that the server cannot use. `can` says what it can.
pub(crate) fn other_task(m: &Model, task: &str, can: &str) -> Error {
    Error::new(StatusCode::NOT_IMPLEMENTED, "not_implemented", format!("model '{}' is a {task} model; {can}", m.id))
            .hint("pick a model without a `task`, or download this one (GET /api/models/{id}/weights) and run it with the library (docs/VISION.md)")
}

/// Builds a [`Model`] API record from header metadata.
pub fn model_of(
    id: String,
    name: String,
    meta: &FileMeta,
    run_id: Option<String>,
    metrics: Option<ModelMetrics>,
) -> Model {
    Model {
        source: Some(if run_id.is_some() { ModelSource::Run } else { ModelSource::File }),
        about: None,
        task: meta.task.clone(),
        path: None,
        id,
        name,
        arch: meta.arch,
        imgsz: meta.imgsz,
        classes: meta.classes.clone(),
        params: meta.params,
        flops_g: meta.detector.as_ref().map_or(0.0, |d| flops_g(d, meta.imgsz)),
        bytes: meta.bytes,
        created: meta.created.clone(),
        run_id,
        metrics,
        head: meta.head,
        trained_with: meta.trained_with,
        precision: meta.precision,
        fused: meta.fused,
        v2: meta.v2.clone(),
    }
}

/// The keys of a task file's `folo.config` that every task shares (docs/FORMAT.md).
#[derive(Deserialize)]
struct TaskConfig {
    imgsz: std::num::NonZeroU32,
    #[serde(default)]
    classes: Vec<String>,
    /// The size, such as `folo-n` or `folo2-n`.
    #[serde(default)]
    arch: String,
    /// The detector that the task's head sits on.
    detector: Option<ModelConfig>,
}

#[derive(Deserialize)]
struct TrainMeta {
    #[serde(default)]
    amp: bool,
    imgsz: u32,
    epochs: u32,
}

fn read_meta_from_file(file: std::fs::File, path: &Path) -> Result<FileMeta> {
    // The path may be atomically replaced between reading the header and
    // looking up a packed matrix's shape in its payload.
    let io = |e| Error::internal(format!("{}: {e}", path.display()));
    let fs = file.metadata().map_err(io)?;
    let header = Container::read_header_from_file(file.try_clone().map_err(io)?, path).map_err(nn_error)?;
    let mut map = header.metadata.unwrap_or_default();
    let precision = precision(map.get("folo.dtype").map(String::as_str));
    let fused = fused(map.get("folo.fused").map(String::as_str));
    if precision.is_none() {
        map.remove("folo.dtype");
    }
    if fused.is_none() {
        map.remove("folo.fused");
    }
    let known_task = map.get("folo.task").is_some_and(|t| TASKS.contains(&t.as_str()));
    let m = if known_task { FileMetadata::from_map(&map) } else { Metadata::from_map(&map).map(Into::into) };
    let m = m.map_err(nn_error)?;
    // The raw safetensors header counts encoded bytes for LUT1 matrices.
    // Leave ordinary files on the header-only path.
    let packed;
    let tensors = if map.contains_key("folo.packing") {
        packed = folo_nn::io::ModelFile::from_open_file(file, path).map_err(nn_error)?;
        packed.tensor_infos()
    } else {
        &header.tensors
    };
    let params = tensors
        .iter()
        .filter(|t| Namespace::of(&t.name) == Namespace::Model && !is_buffer(&t.name))
        .map(|t| t.shape.iter().product::<usize>() as u64)
        .sum();
    let mtime = fs
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0.0, |d| d.as_secs_f64());
    let file = FileMeta {
        task: None,
        arch: Arch::default(),
        arch_name: m.arch().to_string(),
        detector: None,
        v2: None,
        imgsz: 0,
        classes: Vec::new(),
        params,
        bytes: fs.len(),
        created: rfc3339(mtime),
        metrics: None,
        head: Head::default(),
        trained_with: trained_with(m.extra().get("folo.train")),
        precision,
        fused,
    };
    match m {
        FileMetadata::Detect(m) => Ok(detector_meta(file, m)),
        FileMetadata::Custom(m) => task_meta(file, m).map_err(nn_error),
    }
}

/// Completes `file` for a model of one of the [`TASKS`].
fn task_meta(file: FileMeta, m: CustomMetadata) -> folo_nn::Result<FileMeta> {
    let config: TaskConfig = m.parse_config()?;
    let file = match &config.detector {
        Some(detector) => {
            detector.validate()?;
            file.with_detector(detector)
        }
        None => {
            // A config without `arch` leaves the size to `folo.arch`, such as `folo2-m-classify`.
            let task = format!("-{}", m.task.as_str());
            let named = file.arch_name.strip_suffix(&task).unwrap_or(&file.arch_name);
            let size = |arch| crate::store::parse_arch_override(arch).ok().map(|(size, _)| size);
            FileMeta { arch: size(&config.arch).or_else(|| size(named)).unwrap_or_default(), ..file }
        }
    };
    Ok(FileMeta {
        // A classifier is built from a detector's config, but keeps only the backbone.
        detector: file.detector.filter(|_| m.task.as_str() != "classify"),
        task: Some(m.task.as_str().to_string()),
        imgsz: config.imgsz.get(),
        classes: config.classes,
        // Only metrics with the detectors' names fit the API. The file keeps the others.
        metrics: m.metrics.and_then(|x| serde_json::from_value(x).ok()),
        created: m.created.unwrap_or(file.created),
        ..file
    })
}

impl FileMeta {
    /// Takes over what the config of the detector says about the network.
    fn with_detector(self, c: &ModelConfig) -> FileMeta {
        FileMeta {
            arch: Arch::parse(&format!("folo-{}", c.scale)).unwrap_or_default(),
            detector: Some(c.clone()),
            v2: c.is_v2().then(|| v2_recipe(c)),
            head: if c.has_o2o() { Head::O2o } else { Head::O2m },
            ..self
        }
    }
}

/// The FOLO v2 recipe of `c` for the API. A test fails when a v2 setting of [`ModelConfig`] is missing here.
fn v2_recipe(c: &ModelConfig) -> ModelV2Config {
    ModelV2Config {
        spec: c.spec,
        plus: c.plus.unwrap_or(false),
        iou_head: c.iou_head.unwrap_or(false),
        spd_stem: c.spd_stem.unwrap_or(true),
        fullpad: c.fullpad.unwrap_or(true),
        mal_bias_prior: c.mal_bias_prior.unwrap_or(false),
        fdr_loops: c.fdr_loops.unwrap_or(0),
        mhc_neck: c.mhc_neck.unwrap_or(false),
        wide_p5: c.wide_p5.unwrap_or(false),
        spatial_pe: c.spatial_pe.unwrap_or(false),
        area_attn: c.area_attn.unwrap_or(false),
        aifi_layers: c.aifi_layers.unwrap_or(0),
        fdr_cls_ctx: c.fdr_cls_ctx.unwrap_or(false),
        fdr_edge_sample: c.fdr_edge_sample.unwrap_or(false),
        vit_backbone: c.vit_backbone.clone(),
        convnext_backbone: c.convnext_backbone.clone(),
        sta_rich: c.sta_rich.unwrap_or(false),
        sparse_refine_k: c.sparse_refine_k.unwrap_or(0),
        sparse_refine_layers: c.sparse_refine_layers.unwrap_or(0),
        sparse_refine_iter: c.sparse_refine_iter.unwrap_or(false),
    }
}

/// A resolved model record along with its weights path and originating dataset.
#[derive(Clone, Debug)]
pub struct ModelRef {
    pub model: Model,
    pub arch_name: String,
    pub path: PathBuf,
    pub dataset: Option<DatasetRef>,
}

impl ModelRef {
    /// Sets the exact architecture name from the weights header (e.g. `"folo2-n"`).
    pub fn with_arch_name(mut self, arch_name: String) -> ModelRef {
        self.arch_name = arch_name;
        self
    }

    /// Builds a [`ModelRef`], populating `Model.path` with `/` separators.
    pub fn new(model: Model, path: PathBuf, dataset: Option<DatasetRef>) -> ModelRef {
        let mut model = model;
        model.path = Some(folo_api::json::path(&path));
        let arch_name = model.arch.as_str().to_string();
        ModelRef { model, arch_name, path, dataset }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_nn::io::FOLO2_SPEC_LEGACY;

    #[test]
    fn packed_weights_count_logical_parameters_and_physical_bytes() {
        use folo_nn::io::{FileKind, FloatDType, ModelConfig, safetensors};
        let mut m =
            Metadata::new(FileKind::Weights, ModelConfig::new("n", 1).unwrap(), vec!["ball".into()], 640)
                .unwrap();
        m.fused = true;
        m.dtype = FloatDType::F16;
        let mut header = m.to_map();
        header.insert("folo.packing".into(), "lut1".into());
        // One 4-bit matrix with six entries, one group in each row.
        let mut block = vec![4u8, 0, 3, 0];
        for dim in [2u32, 3, 0, 0] {
            block.extend_from_slice(&dim.to_le_bytes());
        }
        block.extend([0; 32]);
        block.extend([0, 60, 0, 60, 0, 0, 0]);
        let n = block.len();
        let dir = folo_test_support::TestDir::new("lut1-params");
        let file = dir.join("tiny.folo");
        safetensors::write_file(
            &file,
            Some(&header),
            &[("conv.weight".into(), folo_core::Tensor::from_vec(block, [n]).unwrap())],
        )
        .unwrap();
        let meta = read_meta(&file).unwrap();
        assert_eq!(meta.params, 6);
        assert_eq!(meta.bytes, file.metadata().unwrap().len());
        assert_eq!(meta.precision, Some(ModelPrecision::F16));
        let opened = std::fs::File::open(&file).unwrap();
        let saved = read_meta_from_file(opened, &dir.join("no-longer-present")).unwrap();
        assert_eq!((saved.bytes, saved.params), (meta.bytes, 6));
    }

    /// Every setting with a value other than its default.
    fn every_setting() -> ModelConfig {
        // Written out in full, so that a new setting does not compile until somebody comes here. Both tests below then
        // ask what it does: whether `ModelV2Config` has it, and whether it changes `flops_g`.
        let all = ModelConfig {
            family: "folo2".into(),
            spec: FOLO2_SPEC_LEGACY,
            scale: "s".into(),
            depth: 0.5,
            width: 0.75,
            max_channels: 1024,
            num_classes: 3,
            in_channels: 4,
            strides: vec![4, 8, 16],
            reg_max: 8,
            dfl_margin: 2,
            compact_box: true,
            cls_channels: Some(80),
            head: "o2o".into(),
            bn_eps: 0.5,
            bn_momentum: 0.5,
            iou_head: Some(true),
            spd_stem: Some(false),
            plus: Some(true),
            fullpad: Some(false),
            mal_bias_prior: Some(true),
            fdr_loops: Some(1),
            mhc_neck: Some(true),
            wide_p5: Some(true),
            spatial_pe: Some(true),
            area_attn: Some(true),
            aifi_layers: Some(2),
            fdr_cls_ctx: Some(true),
            fdr_edge_sample: Some(true),
            vit_backbone: Some("dinov2_s_reg4".into()),
            convnext_backbone: Some("convnext_t".into()),
            sta_rich: Some(true),
            sparse_refine_k: Some(300),
            sparse_refine_layers: Some(3),
            sparse_refine_iter: Some(true),
        };
        assert!(!format!("{all:?}").contains("None"), "a setting without a value is not tested");
        all
    }

    /// A model must not be described as a plain v2 model because a setting of it was forgotten in the API.
    #[test]
    fn the_v2_recipe_has_every_v2_setting_of_the_model_config() {
        // Settings that `ModelV2Config` does not have, with the reason.
        const NOT_IN_THE_RECIPE: [(&str, &str); 15] = [
            ("family", "`arch_name` of the model"),
            ("scale", "`arch_name` of the model"),
            ("depth", "follows from the scale and the recipe"),
            ("width", "follows from the scale and the recipe"),
            ("max_channels", "follows from the scale and the recipe"),
            ("num_classes", "`classes` of the model"),
            ("in_channels", "the same in every model"),
            ("strides", "the same in every model"),
            ("reg_max", "the same in every model"),
            ("dfl_margin", "box decoding of v1 and v2, not a part of the network"),
            ("compact_box", "only folo-n has it"),
            ("cls_channels", "only v1 has it"),
            ("head", "`head` of the model"),
            ("bn_eps", "a constant of BatchNorm"),
            ("bn_momentum", "a constant of BatchNorm"),
        ];
        let json = |c: &ModelConfig| serde_json::to_value(c).unwrap();
        let recipe = |c: &ModelConfig| serde_json::to_value(v2_recipe(c)).unwrap();
        let plain = ModelConfig::new_v2("n", 2).unwrap();
        let plain_recipe = recipe(&plain);
        // The exact answer for a plain model, which a new setting must not change.
        assert_eq!(
            plain_recipe,
            serde_json::json!({ "spec": 3, "plus": false, "iou_head": false, "spd_stem": true, "fullpad": true })
        );
        let all = json(&every_setting());
        for (key, value) in all.as_object().unwrap() {
            let mut one = json(&plain);
            one[key] = value.clone();
            let mut want = plain_recipe.clone();
            if !NOT_IN_THE_RECIPE.iter().any(|(name, _)| name == key) {
                want[key] = value.clone();
                assert_ne!(want, plain_recipe, "{key} needs a value other than its default");
            }
            assert_eq!(recipe(&serde_json::from_value(one).unwrap()), want, "only {key} is set");
        }
        for (key, _) in NOT_IN_THE_RECIPE {
            assert!(all.get(key).is_some(), "the model config has no {key}");
        }
    }

    /// A setting that adds layers must not leave `flops_g` at the value of the plain model.
    #[test]
    fn flops_g_follows_every_setting_that_changes_the_work() {
        // Each changes the count of a v2 model that has only the settings behind it. If a new one with layers of its own
        // does not, the walk in folo-vision's `footprint.rs` lacks them, and the memory estimate does too.
        const CHANGES: [(&str, &[&str]); 22] = [
            ("spec", &["max_channels"]),
            ("num_classes", &[]),
            ("in_channels", &[]),
            ("reg_max", &[]),
            ("iou_head", &[]),
            ("spd_stem", &[]),
            ("plus", &[]),
            ("fullpad", &[]),
            ("fdr_loops", &[]),
            ("mhc_neck", &[]),
            ("wide_p5", &["max_channels"]),
            ("spatial_pe", &[]),
            ("area_attn", &[]),
            ("aifi_layers", &[]),
            ("fdr_cls_ctx", &["fdr_loops"]),
            ("fdr_edge_sample", &["fdr_loops"]),
            ("vit_backbone", &[]),
            ("convnext_backbone", &[]),
            ("sta_rich", &["vit_backbone"]),
            ("sparse_refine_k", &[]),
            ("sparse_refine_layers", &["sparse_refine_k"]),
            ("sparse_refine_iter", &["sparse_refine_k", "sparse_refine_layers"]),
        ];
        // The same for a v1 model.
        const CHANGES_V1: [&str; 2] = ["compact_box", "cls_channels"];
        const SAME: [(&str, &str); 5] = [
            ("dfl_margin", "box decoding after the network"),
            ("head", "prediction runs one head of an NMS-free model"),
            ("mal_bias_prior", "a start value"),
            ("bn_eps", "a constant of BatchNorm"),
            ("bn_momentum", "a constant of BatchNorm"),
        ];
        // No model can have one of them alone. folo-vision tests the count of every size.
        const SIZE: [&str; 6] = ["family", "scale", "depth", "width", "max_channels", "strides"];

        let json = |c: &ModelConfig| serde_json::to_value(c).unwrap();
        let all = json(&every_setting());
        let count = |base: &ModelConfig, keys: &[&str]| {
            let mut config = json(base);
            keys.iter().for_each(|&key| config[key] = all[key].clone());
            let config: ModelConfig = serde_json::from_value(config).unwrap();
            folo_vision::train::forward_gflops(&config, 640).map_err(|e| format!("{keys:?}: {e}")).unwrap()
        };
        let (v1, v2) = (ModelConfig::new("n", 2).unwrap(), ModelConfig::new_v2("n", 2).unwrap());
        for (key, needs) in CHANGES {
            let mut keys = needs.to_vec();
            // The channel limit belongs to the setting itself, not to the model without it.
            let without = if needs == ["max_channels"] { count(&v2, &[]) } else { count(&v2, &keys) };
            keys.push(key);
            assert_ne!(count(&v2, &keys), without, "{key} does not change the count");
        }
        for key in CHANGES_V1 {
            assert_ne!(count(&v1, &[key]), count(&v1, &[]), "{key} does not change the count");
        }
        for (key, why) in SAME {
            assert_eq!(count(&v2, &[key]), count(&v2, &[]), "{key} changes the count, although it is {why}");
        }

        let mut listed: Vec<&str> = CHANGES.iter().map(|(key, _)| *key).collect();
        listed.extend(CHANGES_V1.iter().chain(&SIZE));
        listed.extend(SAME.iter().map(|(key, _)| *key));
        listed.sort_unstable();
        let mut settings: Vec<&str> = all.as_object().unwrap().keys().map(String::as_str).collect();
        settings.sort_unstable();
        assert_eq!(listed, settings, "say for each setting whether it changes the count");
    }
}
