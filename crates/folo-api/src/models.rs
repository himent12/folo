//! Models (docs/API.md, *Models*): trained weights, their validation results and exports.

use serde::{Deserialize, Serialize};

#[cfg(doc)]
use crate::weights;
use crate::{ClassMetrics, Head, Split, default_true, is_zero_u32};

api_enums! {
    /// [`Model::source`].
    #[serde(rename_all = "lowercase")] [Hash] ModelSource {
        Run => "The `best.folo` / `last.folo` of a run.", File => "A `.folo` file under `<data dir>/models`.",
        Published => "Published weights from the local `folo weights` cache ([`weights::cache_dir`]).",
    }
    /// [`Model::precision`]: the floating dtype a model's weights are stored in.
    #[serde(rename_all = "lowercase")] [Hash] ModelPrecision(parse) {
        F32 = "f32" => "32-bit floats (training checkpoints, `folo export` without half precision).",
        F16 = "f16" => "16-bit floats (`folo-f16` exports).",
    }
    /// Detector architecture (scale).
    [Default, Hash] Arch(ALL, parse) {
        #[default] N = "folo-n" => "Nano.", S = "folo-s" => "Small.", M = "folo-m" => "Medium.",
        L = "folo-l" => "Large.", X = "folo-x" => "Extra large.",
    }
    /// Export format.
    ExportFormat { #[serde(rename = "folo-f16")] FoloF16 => "`.folo` with f16 weights.", #[serde(rename = "onnx")] Onnx => "ONNX." }
}

/// Deserializes [`Model::precision`] leniently: `null` and values this version does not know (a newer server's)
/// read as `None` instead of failing the whole object.
pub(crate) fn lenient_precision<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<ModelPrecision>, D::Error> {
    let v = Option::<serde_json::Value>::deserialize(d)?;
    Ok(v.as_ref().and_then(serde_json::Value::as_str).and_then(ModelPrecision::parse))
}

api_structs! {
    /// `GET /api/models`.
    ModelList { pub models: Vec<Model> => "Models, newest first." }
    /// A trained model (`.folo` weights).
    Model {
        pub id: String => "Opaque id, e.g. `m_31aa`.", pub name: String => "Display name.", pub arch: Arch => "Architecture.",
        pub imgsz: u32 => "Training / inference image size.", pub classes: Vec<String> => "Class names.", pub params: u64 => "Parameter count.",
        pub flops_g: f64 => "GFLOPs per image at `imgsz`, counted from the model's settings, two per multiply-add. For a model with a `task`: of the detector inside it, or 0 without one.", pub bytes: u64 => "File size in bytes.", pub created: String => "RFC 3339 creation time.",
        pub run_id: Option<String> => "The run that produced it, if any.", pub metrics: Option<ModelMetrics> => "Validation metrics of these weights, if known.",
        @def pub head: Head => "Detection head (docs/MODEL.md §6.6), from the file's `folo.config`: `o2o` models predict with the NMS-free one-to-one branch. Additive: older servers leave it out, which reads as `o2m`.",
        @def pub trained_with: Option<TrainedWith> => "How the weights were trained, from the file's `folo.train` (training checkpoints have it); `null` for files without it (exports, imported weights). Additive: missing reads as `null`.",
        #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "lenient_precision")]
        pub precision: Option<ModelPrecision> => "Stored weight dtype, from the file's `folo.dtype` (docs/FORMAT.md): `f16` for half-precision exports, `f32` otherwise. Left out when unknown: older servers, files without `folo.dtype`, and dtypes this API has no name for (a client reads any value it does not know as unknown too).",
        @opt pub fused: Option<bool> => "Whether Conv+BN are fused (`folo.fused`): an inference-only tensor set, as `folo export` writes; run checkpoints are unfused. Left out when unknown (older servers, a `folo.fused` value other than `\"true\"` / `\"false\"`).",
        @opt pub source: Option<ModelSource> => "Where the model comes from: a run, a file under the server's models folder, or published weights downloaded with `folo weights pull` (their id is the published name, e.g. `folo-n`). Left out by older servers.",
        @opt pub about: Option<String> => "What published weights are (the line `folo weights list` prints); absent for other models.",
        @opt pub task: Option<String> => "What the model does when it is not a plain object detector, from the file's `folo.task` (docs/FORMAT.md): `segment`, `pose`, `classify`, `obb`, `semseg` or `depth`. `POST /api/predict` runs the first four of them; to evaluate, export or train, the server needs a detector. Left out for detectors and by older servers.",
        @opt pub path: Option<String> => "The weights file on the server's machine (`/` separators): what `folo train --weights`, `val --model` and `export --model` take there. Left out by the mock server and older servers.",
        @opt pub v2: Option<ModelV2Config> => "Structural FOLO v2 recipe from the file's `folo.config` (docs/MODEL.md §11): spec, depth tier, stem/head flags, and active frontier modules (`fdr_loops`, `mhc_neck`, `wide_p5`, `spatial_pe`, `area_attn`, `aifi_layers`, `fdr_cls_ctx`, `fdr_edge_sample`, `vit_backbone`, `convnext_backbone`, `sta_rich`, `sparse_refine_k`, `sparse_refine_layers`, `sparse_refine_iter`). Present for `folo2-*` models; omitted for v1 models and older servers.",
    }
    /// [`Model::v2`]: structural FOLO v2 recipe extracted from `folo.config` (docs/MODEL.md §11).
    [Eq] ModelV2Config {
        pub spec: u32 => "FOLO v2 architecture spec (`2` legacy or `3` compact).", @def pub plus: bool => "High-capacity `v2-Plus` depth tier.",
        @def pub iou_head: bool => "Separate localization-quality (`iou_out`) branch.", @def("default_true") pub spd_stem: bool => "Lossless `SPD(2x2) + Conv1x1` stem.",
        @def("default_true") pub fullpad: bool => "Relocated `FullPAD-Lite` FiLM gates on P3/P4 head inputs.", @flag pub mal_bias_prior: bool => "MAL focal bias prior on `cls.out.bias`.",
        #[serde(default, skip_serializing_if = "is_zero_u32")] pub fdr_loops: u32 => "Weight-shared Looped-FDR refinement iterations (`0` when disabled).",
        @flag pub mhc_neck: bool => "Birkhoff doubly-stochastic cross-scale neck context mixing.", @flag pub wide_p5: bool => "Spec-3 channel reallocation with wider P5 channels.",
        @flag pub spatial_pe: bool => "Depthwise 5x5 spatial positional encoding inside HyperContext.", @flag pub area_attn: bool => "P4 Area Self-Attention (A2) with DWConv7x7 positional encoding.",
        #[serde(default, skip_serializing_if = "is_zero_u32")] pub aifi_layers: u32 => "P5 AIFI 2-D sinusoidal-PE transformer encoder layers (`0` when disabled).",
        @flag pub fdr_cls_ctx: bool => "Inject classification branch feature context into Looped-FDR refinement.",
        @flag pub fdr_edge_sample: bool => "Differentiable 4-edge bilinear feature sampling inside Looped-FDR refinement.",
        @opt pub vit_backbone: Option<String> => "ViT hybrid backbone in place of the standard CNN, e.g. `dinov2_s_reg4`. Left out for models without one and by older servers.",
        @opt pub convnext_backbone: Option<String> => "ConvNeXt backbone in place of the standard CNN, e.g. `convnext_t`. Left out for models without one and by older servers.",
        @flag pub sta_rich: bool => "Rich-STA refinement blocks in the detail stream beside `vit_backbone`.",
        #[serde(default, skip_serializing_if = "is_zero_u32")] pub sparse_refine_k: u32 => "Top-K proposal count for SparseQueryRefiner (`0` when disabled).",
        #[serde(default, skip_serializing_if = "is_zero_u32")] pub sparse_refine_layers: u32 => "Geometry-biased decoder layers in SparseQueryRefiner (`0` when disabled).",
        @flag pub sparse_refine_iter: bool => "Iterative per-layer multi-scale 9-point box re-sampling in SparseQueryRefiner.",
    }
    /// [`Model::trained_with`]: the few training settings a front end shows next to a model.
    [Copy, Eq] TrainedWith {
        pub amp: bool => "Mixed-precision training (`TrainConfig.amp`, docs/MODEL.md §8.8).", pub imgsz: u32 => "Training image size.",
        pub epochs: u32 => "Planned epochs (`TrainConfig.epochs`; a stopped run trained fewer).",
    }
    /// Detection metrics.
    [Copy] ModelMetrics {
        pub map50: f32 => "mAP at IoU 0.5.", pub map50_95: f32 => "mAP averaged over IoU 0.5:0.95.",
        pub precision: f32 => "Precision at `best_f1_conf`.", pub recall: f32 => "Recall at `best_f1_conf`.",
        @def pub best_f1_conf: Option<f32> => "The operating point of `precision` and `recall`: the confidence threshold (on a 0.001 grid) that maximises the class-mean F1 at IoU 0.5 (docs/METRICS.md). `null` when unknown (runs, `metrics.jsonl` and `.folo` files from before the field). Additive: missing reads as `null`.",
    }
    /// `GET /api/models/{id}/eval`: validation results of a model (PR curves, confusion matrix, per-class metrics).
    ModelEval {
        pub pr: Vec<PrCurve> => "One precision-recall curve per class, in class order.",
        pub confusion: Vec<Vec<u32>> => "`(classes + 1) x (classes + 1)` counts: rows are the true class, columns the predicted class; the last row and column are background (`confusion[c][n]` = missed objects of class `c`, `confusion[n][c]` = false positives predicted as `c`, `confusion[n][n]` = 0).",
        pub per_class: Vec<ClassMetrics> => "Per-class metrics (`map50` equals the curve's `ap50`).", pub images: u32 => "Validation images evaluated.",
        @def pub best_f1_conf: Option<f32> => "The confidence at which the `per_class` precision and recall are taken ([`ModelMetrics::best_f1_conf`]). Additive: missing (older servers) reads as `null`.",
        @def pub dataset_id: Option<String> => "The dataset evaluated: its registered id (for a run model whose dataset is no longer registered, the id it had when the run started). Additive: missing (older servers) reads as `null`.",
        @def pub dataset_name: Option<String> => "The evaluated dataset's name. Additive: missing reads as `null`.",
        @def pub split: Option<Split> => "The split actually evaluated: `val`, or `train` when the dataset has no validation images (then `split_fallback` is set). Additive: missing (older servers) reads as `null`, which means unknown, not `val`.",
        @def pub split_fallback: Option<SplitFallback> => "Set when `split` is not the split `/eval` evaluates (`val`): which split was wanted and why it was not used. `null` when the validation split was evaluated. Additive: missing reads as `null`.",
        @def pub confusion_conf: Option<f32> => "The confusion matrix counts predictions with `score > confusion_conf` (docs/METRICS.md §7: 0.25). Additive: missing reads as `null`.",
        @def pub confusion_iou: Option<f32> => "The confusion matrix matches a prediction to a ground truth when their IoU is `> confusion_iou` (docs/METRICS.md §7: 0.45). Additive: missing reads as `null`.",
    }
    /// [`ModelEval::split_fallback`]: the evaluation used another split than the one it is defined on.
    [Eq] SplitFallback {
        pub requested: Split => "The split that was wanted (`/eval`: `val`).",
        pub reason: String => "Why it was not used, a stable code: [`SplitFallback::EMPTY_SPLIT`] (it has no images). Clients treat a code they do not know like this one.",
        pub message: String => "One sentence for people, naming the dataset and both splits.",
    }
    /// A precision-recall curve at IoU 0.5, sampled at 101 recall points (`0.00, 0.01, ..., 1.00`). Precision is the COCO-interpolated envelope, so it never increases with recall.
    PrCurve {
        pub class: u32 => "Class index.", pub recall: Vec<f32> => "Recall points.",
        pub precision: Vec<f32> => "Precision at each recall point.", pub ap50: f32 => "AP at IoU 0.5: the mean of `precision`.",
    }
    /// The ONNX switches of `POST /api/models/{id}/export` (docs/CLI.md, ONNX export), all off by default. Only valid with `format: onnx`.
    #[serde(default)] [Copy, Default, Eq, Hash] OnnxSwitches {
        pub decode: bool => "Decode inside the graph: one `detections: [B, A, 4 + nc]` output instead of the raw head.",
        pub dynamic: bool => "Symbolic batch, height and width.",
        pub half: bool => "F16 weights, input, activations and outputs (the file name gets `-f16`).",
    }
    /// The full body of `POST /api/models/{id}/export`: [`ExportRequest`]'s `format` plus the [`OnnxSwitches`] (every one optional, so an [`ExportRequest`] body is one of these).
    [Copy, Eq] ExportSpec { pub format: ExportFormat => "Target format.", #[serde(flatten)] pub onnx: OnnxSwitches => "ONNX switches." }
    /// `POST /api/models/{id}/export` with the format only ([`ExportSpec`] adds the ONNX switches).
    ExportRequest { pub format: ExportFormat => "Target format." }
    /// Result of an export.
    ExportResult { pub path: String => "Where the file was written.", pub bytes: u64 => "Its size." }
}

impl SplitFallback {
    /// [`SplitFallback::reason`] when the requested split has no images.
    pub const EMPTY_SPLIT: &'static str = "empty_split";

    /// `requested` of dataset `dataset` (its name) is empty, so `used` (with `images` images) was evaluated.
    pub fn empty_split(requested: Split, used: Split, dataset: &str, images: u64) -> SplitFallback {
        let (r, u) = (requested.as_str(), used.as_str());
        let held_out = if used == Split::Train { ": training-set numbers, not held-out ones" } else { "" };
        SplitFallback {
            requested,
            reason: Self::EMPTY_SPLIT.into(),
            message: format!(
                "dataset '{dataset}' has no {r} images, so this is its {u} split ({images} images){held_out}"
            ),
        }
    }
}

impl OnnxSwitches {
    /// Whether any switch is on.
    pub fn any(&self) -> bool {
        self.decode || self.dynamic || self.half
    }

    /// What an ONNX file's name gets for these switches, before `.onnx`: `-decoded` with `decode`, `-f16` with
    /// `half`, both `-decoded-f16` (as `folo export` names its files). The export path and the download name share it,
    /// so two different graphs are never offered under one name.
    pub fn file_suffix(&self) -> &'static str {
        match (self.decode, self.half) {
            (true, true) => "-decoded-f16",
            (false, true) => "-f16",
            (true, false) => "-decoded",
            (false, false) => "",
        }
    }
}

impl ModelV2Config {
    /// Default compact `FOLO v2-Iso` structural recipe (`spec = 3`, `spd_stem = true`, `fullpad = true`).
    pub const fn compact_default() -> Self {
        Self {
            spec: 3,
            plus: false,
            iou_head: false,
            spd_stem: true,
            fullpad: true,
            mal_bias_prior: false,
            fdr_loops: 0,
            mhc_neck: false,
            wide_p5: false,
            spatial_pe: false,
            area_attn: false,
            aifi_layers: 0,
            fdr_cls_ctx: false,
            fdr_edge_sample: false,
            vit_backbone: None,
            convnext_backbone: None,
            sta_rich: false,
            sparse_refine_k: 0,
            sparse_refine_layers: 0,
            sparse_refine_iter: false,
        }
    }
}

impl From<ExportRequest> for ExportSpec {
    fn from(r: ExportRequest) -> Self {
        ExportSpec { format: r.format, onnx: OnnxSwitches::default() }
    }
}
