//! Inference, profiling, evaluation, quantization, and export arguments (`val`, `predict`, `profile`, `export`, `quantize`).

use std::path::PathBuf;

use super::bounds::{define_args, define_value_enums, impl_enum_map};

const TTA_ARGS: [&str; 3] = ["tta", "tta_scales", "no_tta_hflip"];
const TILE_ARGS: [&str; 5] = ["tile", "tile_overlap", "no_tile_full_image", "tile_batch", "tile_merge"];
const VIEW_ARGS: [&str; 5] =
    ["paired_imgsz", "pyramid_sizes", "refine_pyramid", "adaptive_pyramid", "adaptive_pair"];

define_value_enums! {
    /// Detection head (docs/MODEL.md §6.6).
    pub enum HeadArg {
        O2m => "One-to-many head with NMS.",
        #[value(alias = "end2end")] O2o => "One-to-one (NMS-free) head.",
    }
    /// Box fusion after NMS (docs/MODEL.md §9.4).
    pub enum FusionArg {
        None => "The kept boxes as NMS keeps them.",
        Vote => "Score-weighted box voting.",
        Dfl => "DFL evidence fusion: score times per-side DFL certainty.",
        Sebf => "Student-t Exclusive Box Fusion: exclusive NMS ownership + IoU^4 affinity + 1-step Student-t IRLS.",
        W2 => "Wasserstein-2 Gaussian Box Barycenter Fusion: closed-form W2 Fréchet barycenter over NMS-owned clusters.",
    }
    /// How the boxes NMS keeps are scored (docs/MODEL.md §9.4).
    pub enum ScoreArg {
        None => "The class score.",
        Consensus => "The class score scaled by the score mass of the box's cluster.",
        Elc => "Exclusive logit-space consensus: each candidate votes only for the kept box that suppressed it.",
        #[value(name = "dfl-consensus")] DflConsensus => "Scale-free exclusive logit-space consensus combined with fused DFL excess-variance precision.",
        #[value(name = "dfl-repulse")] DflRepulse => "Power-weighted exclusive logit consensus with DFL Shannon entropy, cross-stride agreement and greedy\nlog-survival soft repulsion on output boxes.",
        #[value(name = "dfl-cgr")] DflCgr => "Confidence-gated DFL repulsion: `dfl-repulse` with `p_m^{0.25}` suppressor gating (`γ = 3.0`), best\npaired with `--fusion sebf --iou 0.78 --max-det 1000`.",
        #[value(name = "dfl-cgr-diou")] DflCgrDiou => "Center-distance-aware `dfl-cgr`: uses `max(0, DIoU)` in sequential repulsion to cut false crowd\nsuppression on dense overlapping scenes while matching `dfl-cgr` on concentric duplicates.",
        #[value(name = "dfl-loop")] DflLoop => "Four rounds of support and duplicate competition between overlapping predictions.",
        #[value(name = "dfl-rank")] DflRank => "Refine the four feedback rounds with a frozen COCO-trained scorer for localization and label ambiguity.",
    }
    /// Dataset split.
    pub enum SplitArg { Train => "Training split.", Val => "Validation split.", Test => "Test split." }
    /// Precision of `val` and `predict`.
    pub enum PrecisionArg {
        F32 => "f32 weights and activations.",
        F16 => "f16 on a GPU with shader-f16 (--half).",
        Int8 => "int8 backbone and neck on the CPU (`folo quantize` first).",
    }
    /// How `folo quantize` picks each range.
    pub enum QuantMethodArg {
        Percentile => "The `--tail` and `1 - --tail` quantiles of the calibration values.",
        Minmax => "The minimum and maximum.",
        Mse => "The range of least expected squared error (rounding inside, clipping outside).",
    }
    /// Selective-`f32` layer-skip policy for `folo quantize` (docs/MODEL.md §9.6).
    pub enum F32PolicyArg [Default] {
        #[default] Auto => "Sensitivity-ranked selection within `--max-f32-macs` and `--sqnr-threshold` (default).",
        #[value(name = "p5-tail")] P5Tail => "Keep the P5 neck tail (`neck.out5.*`) in `f32` regardless of sensitivity thresholds.",
        None => "Quantize every eligible conv to int8 unless named with `--f32-conv`.",
    }
    /// Inference preset controlling the latency/accuracy trade-off (`docs/VISION.md`, `docs/BENCHMARKS.md`).
    pub enum PresetArg [Default] {
        Fast => "Lowest latency: plain NMS (`iou 0.70`, no fusion, score rescoring, or edge refinement) or NMS-free `o2o` top-k (does not auto-enable embedded calibration tables).",
        #[default] Balanced => "Checkpoint-aware recommendation (default): auto-activates embedded `folo.rank_table` / `folo.edge_table` when present; otherwise SEBF + DFL-Rank (`iou 0.78`) on COCO `o2m`, model-free SEBF on custom and `iou_head` `o2m` models, and top-k on `o2o`.",
        Accurate => "Highest single-pass accuracy: auto-activates embedded calibration tables when present; otherwise adds RGB edge refinement on COCO `o2m` and analytical SEBF + DFL-Loop (`iou 0.78`) on custom `o2m` models.",
    }
    /// Task defaults profiled by `folo profile`.
    pub enum ProfileTaskArg [Default] {
        #[default] Predict => "Single-image prediction defaults (`conf 0.25`, rectangular letterboxing, single-label NMS).",
        Val => "Validation defaults (`conf 0.001`, square letterboxing, multi-label NMS).",
    }
}
impl_enum_from!(HeadArg => folo_vision::model::HeadMode { O2m, O2o });
impl_enum_from!(FusionArg => folo_vision::fusion::BoxFusion { None, Vote, Dfl, Sebf, W2 });
impl_enum_from!(ScoreArg => folo_vision::fusion::ScoreRule { None, Consensus, Elc, DflConsensus, DflRepulse, DflCgr, DflCgrDiou, DflLoop, DflRank });
impl_enum_from!(SplitArg => folo_data::Split { Train, Val, Test });
impl_enum_from!(PresetArg => folo_api::InferencePreset { Fast, Balanced, Accurate });
impl_enum_from!(ProfileTaskArg => folo_api::InferenceTask { Predict, Val });
impl_enum_map!(SplitArg, "Canonical lowercase split name.", as_str -> &'static str {
    Train => "train", Val => "val", Test => "test",
});
impl_enum_map!(QuantMethodArg, "Canonical lowercase CLI name.", as_str -> &'static str {
    Percentile => "percentile", Minmax => "minmax", Mse => "mse",
});
impl_enum_map!(F32PolicyArg, "Canonical lowercase CLI name.", as_str -> &'static str {
    Auto => "auto", P5Tail => "p5-tail", None => "none",
});

define_args! {
    /// Shared post-NMS box fusion options for `val` and `predict`.
    pub struct FusionArgs {
        @enum_opt(fusion: FusionArg, "Refine each kept box from its NMS cluster (docs/MODEL.md §9.4): `vote` moves each side to the\nscore-weighted mean of its cluster, `dfl` weighs each member's side by its score times the certainty of its\nDFL distribution, `sebf` (Student-t Exclusive Box Fusion) fuses exclusively owned cluster members with\n`IoU⁴` affinity and 1-step Student-t (`ν = 3`) IRLS outlier rejection, and `w2` uses Wasserstein-2 barycenters\n[default: from --preset]."),
        @opt(fusion_iou: f32, "With --fusion: a kept box's cluster is the candidates of its class whose IoU with it is at least this [0..=1]\n[default: 0.75]."),
    }
}

define_args! {
    /// Shared device and precision options for `val`, `predict`, and `profile`.
    pub struct InferRuntimeArgs {
        @arg(device: String, [long, default_value = "auto"], "Device: auto, cpu or gpu:<n>."),
        @flag(half, "Half precision: f16 weights and activations (f32 accumulation) on a GPU with shader-f16; runs in f32 with a\nnote anywhere else. Saves the most time with larger batches or models on tensor cores. Nano gains little on\nphotos read one at a time."),
        @arg(precision: Option<PrecisionArg>, [long, value_enum, conflicts_with = "half"], "Precision: f32, f16 (the same as --half) or int8 (the backbone and neck on the CPU's int8 kernels, with the\ncalibration `folo quantize` stored in the weights; CPU only) [default: f32]."),
        @flag(tensor_cores, "With --half, run the f16 convolutions and matrix products on the GPU's tensor cores (wgpu's experimental\ncooperative matrices; the same as FOLO_GPU_TENSOR_CORES=1). They are\non by default on NVIDIA GPUs that have them, such as RTX (Vulkan driver 580 or newer). Elsewhere this asks\nfor them, and falls back to the regular kernels, with a note, where they are not available."),
    }
    /// `folo quantize`.
    pub struct QuantizeArgs {
        @arg(model: PathBuf, [long], "Weights (.folo, or a published name) to calibrate."),
        @arg(data: String, [long], "Dataset whose images calibrate the ranges: a folder (YOLO or COCO) or a data.yaml."),
        @enum_def(split: SplitArg = SplitArg::Train, "Split the images come from."),
        @def(images: usize = 512, "Calibration images [>= 1], drawn at random (by --seed) from the split; all of them when it has fewer."),
        @def(seed: u64 = 0, "Seed of the draw."),
        @enum_def(method: QuantMethodArg = QuantMethodArg::Percentile, "How each range is picked."),
        @def(tail: f64 = 1e-4, "With --method percentile: the mass cut from each tail in (0, 0.5)."),
        @enum_def(f32_policy: F32PolicyArg = F32PolicyArg::Auto, "Selective-`f32` layer-skip policy: `auto` (sensitivity-ranked within MAC budget), `p5-tail`\n(`neck.out5.*`), or `none` (quantize every eligible conv unless named with `--f32-conv`)."),
        @opt_vn(max_f32_macs: f64, "FRACTION", "With `--f32-policy auto`: maximum fraction of backbone+neck MACs kept in `f32` [0..=1] [default: 0.05]."),
        @arg(sqnr_threshold: Option<f64>, [long, value_name = "DB", allow_negative_numbers = true], "With `--f32-policy auto`: promote convs whose folded-weight SQNR is below this threshold in dB\n[default: 35.0]."),
        @flag(no_p5_head_out, "With `--f32-policy auto`: do not force the head-facing `neck.out5.cv2` conv to stay in `f32`."),
        @flag(no_pair_bottlenecks, "With `--f32-policy auto`: allow promoting one conv of a residual bottleneck without its partner."),
        @arg(f32_conv: Vec<String>, [long = "f32-conv", value_name = "NAME", value_delimiter = ','], "Keep this int8-eligible conv in `f32` (repeatable or comma-separated, e.g.\n`neck.out5.cv2,backbone.stage4.cv1`)."),
        @opt(imgsz: u32, "Square input size of the calibration images [32..=8192, multiple of 32] [default: the model's training size]."),
        @def(batch: u32 = 8, "Batch size [>= 1]."),
        @opt(workers: usize, "Data loader worker threads [default: min(cores, 16)]."),
        @opt(output: PathBuf, "Output file: fused f32 weights with the calibration [default: `<name>-int8.folo` next to the input, with\n`-2`, `-3`, ... when taken]."),
    }
    /// `folo val`.
pub struct ValArgs {
    @arg(model: PathBuf, [long], "Weights (.folo for `folo-*` or `folo2-*`, or a published name such as folo-n) to evaluate (EMA weights when the file has them)."),
    @arg(data: String, [long], "Dataset: a folder (YOLO or COCO) or a data.yaml. For a depth model it is a folder with images in\n`images/val/` and a PNG of the same name for each in `depths/val/`."),
    @enum_def(split: SplitArg = SplitArg::Val, "Split to evaluate."),
    @arg(batch: u32, [long, default_value_t = 32, default_value_if("auto_size", clap::builder::ArgPredicate::IsPresent, "1")], "Batch size [>= 1]. With --auto-size this defaults to 1 and must stay at 1."),
    @opt(imgsz: u32, "Square input size in pixels [>= 32, multiple of 32] [default: the model's training size]."),
    @arg(rect: bool, [long, conflicts_with_all = VIEW_ARGS], "Trim padding to multiples of 32, as in predict. Mixed canvas sizes keep the batch square.\nUse --batch 1 to trim each image independently. Runs the detector once per image."),
    @arg(fit_area: bool, [long, conflicts_with_all = VIEW_ARGS.into_iter().chain(["rect"])], "Choose a rectangle per aspect ratio, up to --imgsz squared pixels, then trim padding.\nThe nominal size must be a multiple of 32 from 32 through 8192, including model defaults.\nUse --batch 1 for independent shapes. Mixed targets fall back to the nominal square\nbefore trimming. One detector pass per image, with long side at most 1.5× --imgsz."),
    @arg(auto_size: bool, [long, conflicts_with_all = VIEW_ARGS.into_iter().chain(["rect", "imgsz", "fit_area"])], "Choose one canvas per image from RGB pixels. Replaces --imgsz and requires batch 1.\nUses up to 960² pixels for v1 Nano, 640² for v2 Small or 896² for v2 Large.\nRuns one pass unless --tta-hflip adds a mirrored view."),
    @opt_vn(paired_imgsz: u32, "PX", "Match the square base view with a second, horizontally mirrored square [32..=8192, multiple of 32].\nBoth views use the selected head, fusion and scoring rules. Runs inference twice per image."),
    @arg(pyramid_sizes: Vec<u32>, [long, value_delimiter = ',', value_name = "A,B,C,D", conflicts_with_all = ["imgsz", "paired_imgsz"]], "Fuse four square views, for example 576,640,832,1152. Passes two and four are mirrored.\nEach size must be a multiple of 32 in 32..=8192. Replaces --imgsz. Runs four times by default."),
    @infer_pyramid(["imgsz", "paired_imgsz"], ["imgsz", "paired_imgsz", "adaptive_pyramid"]),
    @flag(tta_hflip, "Horizontal-flip Test-Time Augmentation: evaluate both original and horizontally flipped\nviews (2 views on single-scale, 2 × K views with --pyramid-sizes / --paired-imgsz) and\nmerge detections symmetrically."),
    @infer_edges(VIEW_ARGS, VIEW_ARGS.into_iter().chain(["no_refine_edges"])),
    @infer_preset,
    @def(conf: f32 = 0.001, "Confidence threshold [0..=1] (low for mAP)."),
    @infer_iou,
    @flag(agnostic_nms, "Class-agnostic NMS: a box suppresses overlapping boxes of every class, not only of its own. No effect\non a single view of an `o2o` head, which runs no NMS."),
    @def(max_det: u32 = 300, "Maximum detections per image [>= 1] (COCO's AP reads the best 100 of them)."),
    @infer_fusion,
    @enum_opt(score: ScoreArg, "Score of each kept box (docs/MODEL.md §9.4): `elc` updates log-odds from exclusive NMS suppressor mass,\n`dfl-consensus` adds scale-free fused DFL precision, `dfl-repulse` combines power-weighted exclusive\nconsensus, DFL Shannon entropy, cross-stride agreement and greedy log-survival soft repulsion (best with\n`--fusion dfl --iou 0.75 --max-det 1000`), `dfl-cgr` / `dfl-cgr-diou` gate greedy repulsion by suppressor confidence\n`p_m^{0.25}` (`γ = 3.0`, using IoU or `max(0, DIoU)`). `dfl-loop` runs four rounds of support and duplicate\ncompetition. `dfl-rank` adds a frozen COCO-trained scorer using DFL uncertainty, support and other boxes.\n`consensus` scales probabilities by cluster mass (changes the score scale) [default: from --preset]."),
    @infer_iou_rank,
    @enum_opt(head: HeadArg, "Head to evaluate [default: the model's: o2o, without NMS, for a model trained with --head o2o]; `o2m`\nevaluates such a model's one-to-many branch with NMS."),
    @infer_runtime,
    @opt(workers: usize, "Data loader worker threads [default: min(cores, 16)]."),
    @flag(coco, "Also evaluate exactly as pycocotools' COCOeval does on a COCO dataset: original-image boxes, crowd regions,\nannotation areas, the small / medium / large buckets and AR@1/10/100 (adds a `coco` object)."),
    @opt_vn(save_json: PathBuf, "FILE", "Write the detections as a COCO results file (the input of pycocotools' loadRes; COCO datasets only)."),
    @opt_vn(save_thresholds: PathBuf, "FILE", "Save calibrated global and per-class F1 confidence thresholds to this JSON file (for `folo predict --thresholds`)."),
    @flag(diagnostics, "Compute per-image error diagnosis (TP, FP, FN, localization, class confusion, duplicates, background FP,\nper-image F1, mean TP IoU) and list the worst-performing failing images (adds a `diagnostics` object)."),
    @opt_vn(worst: usize, "N", "Number of worst failing images to report [>= 1] (implies `--diagnostics`; default 10 with `--diagnostics`)."),
    @opt_f32(diag_conf, "SCORE", "With --diagnostics / --worst: minimum prediction confidence score included in error diagnosis [0..=1] [default: 0.25]."),
    @opt_f32(diag_tp_iou, "IOU", "With --diagnostics / --worst: IoU threshold for true-positive matching in error diagnosis [0..=1] [default: 0.5]."),
    @opt_f32(diag_bg_iou, "IOU", "With --diagnostics / --worst: background IoU threshold in error diagnosis [0..=1] (`<= --diag-tp-iou`) [default: 0.1]."),
    @opt_f32(depth_scale, "STEPS", "Depth models: steps per metre of the dataset's 16-bit depth maps [> 0] [default: 1000, millimetres]. KITTI has\n256 and TUM RGB-D 5000."),
    @flag(median_scaling, "Depth models: scale each prediction to the median of its measured depths first, for a model that only knows\nwhich pixel is closer."),
    @infer_explicit,
}
/// `folo predict`.
#[command(group(clap::ArgGroup::new("input").required(true).args(["sources", "stdin_rgb24"])))]
pub struct PredictArgs {
    @arg(model: PathBuf, [long], "Weights (.folo for `folo-*` or `folo2-*`, or a published name such as folo-n; EMA weights when the file has them)."),
    @pos(sources: Vec<PathBuf>, "Images, folders (searched recursively), quoted glob patterns (`\"frames/**/*.jpg\"`), image URLs, video files\n(`.mp4`/`.mkv`/`.mov`/`.webm`/`.avi`/`.m4v`), a webcam number (`0`), or `http(s)://` / `rtsp(s)://` stream URLs."),
    @arg(stdin_rgb24: Option<[u32; 2]>, [long, value_name = "WxH", value_parser = super::bounds::rgb24_size, conflicts_with = "sources"], "Read tightly packed RGB24 frames from stdin until EOF (1..=8192 per side).\nWith `--json`, flushes one frame record per processed frame immediately (when `--batch 1`;\nlarger `--batch` values flush after each completed micro-batch or clip reset)."),
    @arg(reset_tags: bool, [long, requires = "stdin_rgb24", conflicts_with = "sources"], "With `--stdin-rgb24`: prefix each frame with a byte (`0` = continue, `1` = reset ByteTrack before this frame)."),
    @arg(vid_stride: usize, [long, value_name = "N", default_value_t = 1], "Process every Nth frame of a stream or input list [>= 1]."),
    @opt_vn(max_frames: usize, "N", "Maximum number of processed frames to emit before stopping [>= 1]."),
    @flag(every_frame, "Predict every frame of a webcam, `rtsp(s)://` or MJPEG stream, even if the results fall behind it. By default\nframes that arrive during a prediction are left out, except the newest one. `--save-video` also uses every frame."),
    @infer_preset,
    @arg(budget_ms: Option<f64>, [long, value_name = "MS", allow_negative_numbers = true, conflicts_with_all = VIEW_ARGS.into_iter().chain(TILE_ARGS).chain(TTA_ARGS).chain(["fit_area", "auto_size", "thresholds", "track"])], "Per-image decoded latency budget in milliseconds (> 0; covers preprocess + inference + postprocess, excluding\nimage file decoding and `--save` writing): profiles `fast`, `balanced`, and `accurate` on this device and\ncheckpoint before running and selects the highest-accuracy feasible preset (unless `--preset` is passed explicitly)."),
    @def(conf: f32 = 0.25, "Confidence threshold [0..=1]."),
    @flag(multi_label, "Keep candidates for multiple classes per anchor, as in validation. The default keeps only the best class.\nMore candidates can increase latency, especially at low confidence thresholds."),
    @arg(thresholds: Option<PathBuf>, [long, value_name = "FILE", conflicts_with = "conf"], "Apply calibrated per-class F1 confidence thresholds from a JSON file written by `folo val --save-thresholds`.\nMutually exclusive with --conf."),
    @infer_iou,
    @flag(agnostic_nms, "Class-agnostic NMS: a box suppresses overlapping boxes of every class, not only of its own. No effect\non a single view of an `o2o` head, which runs no NMS."),
    @arg(classes: Vec<String>, [long, value_name = "LIST", value_delimiter = ','], "Keep only these classes: comma-separated names or ids of the model (`person,car` or `0,2`; repeatable).\nWrite `id:N` or `name:NAME` where a name is itself a number. Other classes are dropped before NMS and\ntracking, so they do not count towards --max-det."),
    @def(max_det: u32 = 300, "Maximum detections per image [>= 1]."),
    @def(batch: u32 = 1, "Batch size for multi-image inference [>= 1] (must stay at 1 with --auto-size)."),
    @infer_fusion,
    @enum_opt(score: ScoreArg, "Score of each kept box (docs/MODEL.md §9.4). `elc`, `dfl-consensus`, `dfl-repulse`, `dfl-cgr`, `dfl-cgr-diou`,\n`dfl-loop` (four feedback rounds) and `dfl-rank` (loop plus a COCO-trained scorer) update\nlog-odds from exclusive suppressor mass (plus DFL precision / entropy and soft repulsion) while preserving\nthe `[0, 1]` scale. In single-label mode with `--conf > 0.10`, gather anchors down to 0.10 before filtering\nfinal scores by `--conf` (for `--conf <= 0.10`, calibrated scores below `--conf` are kept in full).\n`consensus` scales probabilities by cluster mass (changes the score scale) [default: from --preset]."),
    @infer_iou_rank,
    @enum_opt(head: HeadArg, "Head to predict with [default: the model's: o2o, without NMS, for a model trained with --head o2o]; `o2m`\nuses such a model's one-to-many branch with NMS."),
    @opt(imgsz: u32, "Letterbox size in pixels [32..=8192, multiple of 32] [default: the model's training size]."),
    @arg(rect: bool, [long, conflicts_with_all = VIEW_ARGS.into_iter().chain(TILE_ARGS).chain(TTA_ARGS).chain(["fit_area", "auto_size", "square"])], "Pad only to multiples of 32 instead of to a square: 1280x720 runs at 640x384 with --imgsz 640. Detectors do\nso by default, models for masks, keypoints, oriented boxes, pixel classes and depth only with this flag.\nImages of one --batch that need different sizes share the square."),
    @arg(square: bool, [long, conflicts_with_all = VIEW_ARGS.into_iter().chain(TILE_ARGS).chain(TTA_ARGS).chain(["fit_area", "auto_size"])], "Use a square `--imgsz × --imgsz` canvas instead of rectangular stride-32 padding trimming [default for\nmodels that are not detectors]."),
    @arg(paired_imgsz: Option<u32>, [long, value_name = "PX", conflicts_with_all = TILE_ARGS.into_iter().chain(TTA_ARGS)], "Match the square base view with a second, horizontally mirrored square [32..=8192, multiple of 32].\nRuns inference twice. In single-label mode each view collects to min(--conf, 0.10), then matched\nresults are filtered at --conf. Conflicts with --tile and --tta."),
    @arg(pyramid_sizes: Vec<u32>, [long, value_delimiter = ',', value_name = "A,B,C,D", conflicts_with_all = ["imgsz", "paired_imgsz"].into_iter().chain(TILE_ARGS).chain(TTA_ARGS)], "Fuse four square views, for example 576,640,832,1152. Passes two and four are mirrored.\nEach size must be a multiple of 32 in 32..=8192. Replaces --imgsz. Runs four times by default.\nIn single-label mode each pass collects to min(--conf, 0.10), then --conf filters the merged scores."),
    @infer_pyramid(
        ["imgsz", "paired_imgsz"].into_iter().chain(TILE_ARGS).chain(TTA_ARGS),
        ["imgsz", "paired_imgsz", "adaptive_pyramid"].into_iter().chain(TILE_ARGS).chain(TTA_ARGS)
    ),
    @arg(tta_hflip: bool, [long, conflicts_with_all = TILE_ARGS.into_iter().chain(TTA_ARGS).chain(["budget_ms"])], "Horizontal-flip Test-Time Augmentation: evaluate both original and horizontally flipped\nviews (2 views on single-scale, 2 × K views with --pyramid-sizes / --paired-imgsz) and\nmerge detections symmetrically. Conflicts with --tile, --tta, and --budget-ms."),
    @infer_edges(
        VIEW_ARGS.into_iter().chain(TILE_ARGS).chain(TTA_ARGS),
        VIEW_ARGS.into_iter().chain(TILE_ARGS).chain(TTA_ARGS).chain(["no_refine_edges"])
    ),
    @arg(fit_area: bool, [long, conflicts_with_all = VIEW_ARGS.into_iter().chain(TILE_ARGS).chain(TTA_ARGS)], "Choose a rectangle using the image aspect ratio, then trim padding. Runs one\ndetector pass with at most --imgsz squared pixels and long side at most 1.5× --imgsz."),
    @arg(auto_size: bool, [long, conflicts_with_all = VIEW_ARGS.into_iter().chain(TILE_ARGS).chain(TTA_ARGS).chain(["imgsz", "fit_area"])], "Choose one canvas per image from RGB pixels. Replaces --imgsz and requires batch 1.\nUses up to 960² pixels for v1 Nano, 640² for v2 Small or 896² for v2 Large.\nRuns one pass unless --tta-hflip adds a mirrored view."),
    @infer_runtime,
    @arg(tile: Option<u32>, [long, value_name = "PX", conflicts_with_all = TTA_ARGS], "SAHI tiled inference: square tile size in pixels [>= 1] (clamped to the image size). Slices large images\ninto overlapping windows and merges detections across tiles. Mutually exclusive with --tta."),
    @arg(tile_overlap: Option<f32>, [long, value_name = "RATIO", requires = "tile", conflicts_with_all = TTA_ARGS], "With --tile: overlap ratio between adjacent tiles in [0, 1) [default: 0.2]."),
    @arg(no_tile_full_image: bool, [long, requires = "tile", conflicts_with_all = TTA_ARGS], "With --tile: skip the full-image pass alongside the cropped tiles (tiles only)."),
    @arg(tile_batch: Option<usize>, [long, value_name = "N", requires = "tile", conflicts_with_all = TTA_ARGS], "With --tile: maximum cropped tiles predicted per batch [>= 1] [default: 8]."),
    @arg(tile_merge: Option<TileMergeArg>, [long, value_enum, requires = "tile", conflicts_with_all = TTA_ARGS], "With --tile: cross-tile overlap metric (`ios` or `iou`) [default: ios]."),
    @arg(tta: bool, [long, conflicts_with_all = TILE_ARGS], "Test-Time Augmentation: multi-scale + horizontal-flip ensembling (`0.83,1.0,1.17` with horizontal flip by\ndefault). Mutually exclusive with --tile."),
    @arg(tta_scales: Option<Vec<f32>>, [long, value_name = "SCALES", value_delimiter = ',', requires = "tta", conflicts_with_all = TILE_ARGS], "With --tta: comma-separated scale multipliers (> 0) applied to --imgsz [default: 0.83,1.0,1.17]."),
    @arg(no_tta_hflip: bool, [long, requires = "tta", conflicts_with_all = TILE_ARGS], "With --tta: disable the horizontally flipped view at each scale."),
    @flag(track, "Enable ByteTrack multi-object tracking across ordered image, directory, or stream inputs; each emitted box\nincludes persistent `track_id`, `age`, and `hits`."),
    @arg(track_high_thresh: Option<f32>, [long, value_name = "SCORE", requires = "track"], "With --track: stage-1 high-confidence detection threshold [0..=1] [default: 0.5]."),
    @arg(track_low_thresh: Option<f32>, [long, value_name = "SCORE", requires = "track"], "With --track: stage-2 low-confidence occlusion recovery threshold [0..=1] (`<= --track-high-thresh`)\n[default: min(0.1, --track-high-thresh)]."),
    @arg(track_new_thresh: Option<f32>, [long, value_name = "SCORE", requires = "track"], "With --track: minimum score for an unmatched high-confidence detection to spawn a new track [0..=1]\n(`>= --track-high-thresh`) [default: max(0.6, --track-high-thresh)]."),
    @arg(track_match_iou: Option<f32>, [long, value_name = "IOU", requires = "track"], "With --track: stage-1 association minimum IoU [0..=1] [default: 0.2]."),
    @arg(track_buffer: Option<u32>, [long, value_name = "FRAMES", requires = "track"], "With --track: consecutive missed frames a lost track coasts before retiring [default: 30]."),
    @arg(track_min_hits: Option<u32>, [long, value_name = "N", requires = "track"], "With --track: consecutive matched detections required before confirming a new track [>= 1] [default: 1]."),
    @arg(track_class_agnostic: bool, [long, requires = "track"], "With --track: allow tracks to match detections across different classes (default is class-aware)."),
    @opt(save: PathBuf, "Write annotated images (boxes coloured by class, with class id and score; per-frame PNGs in stream mode) to this folder."),
    @arg(save_txt: bool, [long, requires = "save"], "With --save: write one YOLO label file per image or frame to `labels/` in that folder, with a\n`class cx cy w h` line per box in fractions of the image size. For an oriented-box model it is\n`class x1 y1 x2 y2 x3 y3 x4 y4`, the four corners. An image without boxes gets an empty file."),
    @arg(save_conf: bool, [long, requires = "save_txt"], "With --save-txt: add the confidence at the end of each line."),
    @arg(save_crop: bool, [long, requires = "save"], "With --save: write each detection's pixels, without annotations, to `crops/<class>/<image>_<box>.png` in that\nfolder. `<box>` is the index in the record's `boxes`."),
    @arg(save_maps: bool, [long, requires = "save"], "With --save and a model for depth or semantic segmentation: write one grayscale PNG per image to that folder. A\ndepth model writes the depth of every pixel with 16 bits to `depths/`, and a segmentation model its class id\nwith 8 bits to `masks/`."),
    @arg(depth_scale: Option<f32>, [long, value_name = "STEPS", requires = "save_maps"], "With --save-maps: steps per metre in the PNG files [> 0] [default: 1000, millimetres]."),
    @opt_vn(save_video: PathBuf, "PATH", "Write annotated frames (with class id, score, and `#<track_id>` when `--track` is active) to an `.mp4`,\n`.mkv`, or `.webm` video file via `ffmpeg` (written atomically via a temporary file and rename)."),
    @arg(ffmpeg: Option<PathBuf>, [long, value_name = "PATH", env = "FOLO_FFMPEG"], "Path to the `ffmpeg` executable used for video file / webcam / RTSP decoding and `--save-video` encoding\n[default: `ffmpeg` on PATH]."),
    @infer_explicit,
}
/// `folo profile`.
pub struct ProfileArgs {
    @arg(model: PathBuf, [long], "Weights (.folo for `folo-*` or `folo2-*`, or a published name such as folo-n; EMA weights when the file has them)."),
    @arg(images: Vec<PathBuf>, [long = "image", value_name = "PATH"], "Probe image file(s) to measure (repeatable; defaults to a deterministic 640×480 synthetic RGB probe image)."),
    @arg(budget_ms: Option<f64>, [long, value_name = "MS", allow_negative_numbers = true], "Optional per-image decoded latency budget in milliseconds (> 0; covers preprocess + inference + postprocess,\nexcluding image file decoding) for automatic preset recommendation."),
    @enum_opt(preset: PresetArg, "Optional explicit preset override (`selected` honors this while `recommended` still reports the profile choice)."),
    @enum_def(task: ProfileTaskArg = ProfileTaskArg::Predict, "Task defaults to profile (`predict`: conf 0.25 + rect; `val`: conf 0.001 + square + multi-label)."),
    @opt(imgsz: u32, "Input size override in pixels [32..=8192, multiple of 32] [default: the model's training size]."),
    @arg(rect: bool, [long, conflicts_with = "square"], "Force rectangular stride-32 letterboxing [default: true for predict, false for val]."),
    @arg(square: bool, [long, conflicts_with = "rect"], "Force square `--imgsz × --imgsz` letterboxing [default: false for predict, true for val]."),
    @opt(conf: f32, "Confidence threshold override [0..=1] [default: 0.25 for predict, 0.001 for val]."),
    @opt(max_det: u32, "Maximum detections per image override [>= 1] [default: 300]."),
    @enum_opt(head: HeadArg, "Head branch override [default: the model's]."),
    @opt(warmup: usize, "Warmup passes per distinct preset [0..=100] [default: 3 on CPU, 5 on GPU]."),
    @opt(repeats: usize, "Timed repeats per preset [1..=500] [default: 10 on CPU, 20 on GPU]."),
    @infer_runtime,
}
}

define_value_enums! {
    /// Cross-tile overlap metric for SAHI tiled inference (`folo predict --tile`).
    pub enum TileMergeArg {
        Ios => "Intersection-over-Smaller: suppresses both cross-tile duplicates and truncated seam fragments.",
        Iou => "Standard Intersection-over-Union.",
    }
    /// Export format.
    pub enum ExportFormatArg {
        FoloF16 => "Fused `.folo` with f16 weights.",
        Folo => "Fused `.folo` with f32 weights.",
        Weights => "Unfused `.folo` weights file in f32 (the EMA weights when present, no optimizer state): for fine-tuning\nwith `folo train --weights` and for publishing.",
        Onnx => "ONNX (opset 17) graph of the fused model (v1 `folo-*` and v2-Iso `folo2-*`), for onnxruntime, TensorRT,\nOpenVINO, ...",
    }
}
impl_enum_from!(TileMergeArg => folo_vision::TileMergeMetric { Ios, Iou });

define_args! {
/// `folo export`.
pub struct ExportArgs {
    @arg(model: PathBuf, [long], "Weights (.folo, or a published name) to export (supports v1 `folo-*` and v2-Iso `folo2-*`)."),
    @enum_def(format: ExportFormatArg = ExportFormatArg::FoloF16, "Target format."),
    @opt(output: PathBuf, "Output file [default: next to the input, `<name>-f16.folo` / `<name>-fused.folo` / `<name>-weights.folo` /\n`<name>.onnx` / `<name>-f16.onnx` / `<name>-decoded.onnx` / `<name>-decoded-f16.onnx`, with `-2`, `-3`, ...\nwhen taken. --project-neck adds -projected before .onnx]."),
    @opt(imgsz: u32, "Square input size baked into the graph, or its longer side with --frame [32..=8192, multiple of 32]\n(ONNX only; `.folo` files are size-independent) [default: the model's training imgsz]."),
    @arg(frame: Option<[u32; 2]>, [long, value_name = "WxH", value_parser = super::bounds::rgb24_size, conflicts_with_all = ["dynamic", "dynamic_hw"]], "Size of your camera's pictures (ONNX only): the graph gets their shape instead of a square, so less of it is\npadding. 1280x720 gives 640x384 at --imgsz 640, the canvas that `folo predict` uses for a detector. Pictures\nof another shape still fit, but can get smaller. Not for classifiers."),
    @arg(batch: Option<usize>, [long, conflicts_with_all = ["dynamic", "dynamic_batch"]], "Fixed batch size of the graph [>= 1] (ONNX only) [default: 1]."),
    @arg(dynamic: bool, [long, conflicts_with = "batch"], "Symbolic batch, height and width (ONNX only): any batch, any H and W that are multiples of 32 (shorthand\nfor `--dynamic-batch --dynamic-hw`)."),
    @arg(dynamic_batch: bool, [long, conflicts_with = "batch"], "Symbolic batch dimension only (ONNX only): any batch size with fixed height/width and constant anchors\nunless `--dynamic-hw` is also set."),
    @flag(dynamic_hw, "Symbolic height and width only (ONNX only): any H and W that are positive multiples of 32 (can be combined\nwith `--batch` or `--dynamic-batch`)."),
    @flag(half, "F16 weights, input, activations and outputs (ONNX only; use `--format folo-f16` for `.folo`)."),
    @arg(project_neck: bool, [long, conflicts_with = "half"], "Project the coarse features before each 2× resize (F32 ONNX only). This reduces pointwise\nwork and can change rounding. Benchmark the result on your inference runtime."),
    @flag(decode, "Decode in the graph (ONNX only): one `detections` output `[B, A, 4 + nc]` (x1 y1 x2 y2 in input pixels,\nthen sigmoid class scores; NMS not included) instead of the raw `box_raw` / `cls_raw` head outputs. A model\ntrained with --head o2o exports end-to-end detections instead: `[B, K, 6]` (x1 y1 x2 y2 score class, by\nscore, no NMS needed), K = min(--max-det, anchors)."),
    @opt(max_det: usize, "With --decode on an o2o model (ONNX only): detections per image [>= 1] [default: 300]."),
    @enum_opt(head: HeadArg, "Head to export (ONNX only) [default: the model's]; `o2m` exports an o2o model's one-to-many branch\n(raw, or decoded for NMS) instead of its one-to-one branch."),
}
}

#[cfg(test)]
mod tests {
    use crate::cli::{Cli, Command};
    use clap::Parser;

    fn parse(base: &[&str], extra: &str) -> Result<Command, clap::Error> {
        Cli::try_parse_from(base.iter().copied().chain(extra.split_whitespace())).map(|c| c.command)
    }

    const VAL: &[&str] = &["folo", "val", "--model", "folo-n", "--data", "unused"];
    const PRED: &[&str] = &["folo", "predict", "--model", "folo-n", "img.jpg"];

    #[test]
    fn batch_default_changes_only_for_image_selected_canvases() {
        for (options, batch) in
            [("", 32), ("--fit-area", 32), ("--auto-size --refine-edges", 1), ("--batch 2 --auto-size", 2)]
        {
            let Command::Val(v) = parse(VAL, options).unwrap() else { unreachable!() };
            assert_eq!(v.batch, batch);
        }
    }

    #[test]
    fn tta_hflip_parses_and_enforces_conflicts_on_val_and_predict() {
        let ok_cases = [
            "--tta-hflip",
            "--tta-hflip --refine-edges",
            "--auto-size --tta-hflip",
            "--pyramid-sizes 576,640,832,1152 --tta-hflip --refine-pyramid",
        ];
        for (label, base) in [("val", VAL), ("predict", PRED)] {
            let hflip = |extra| match parse(base, extra).unwrap() {
                Command::Val(v) => v.tta_hflip,
                Command::Predict(p) => p.tta_hflip,
                _ => unreachable!(),
            };
            assert!(!hflip(""), "{label} default");
            for extra in ok_cases {
                assert!(hflip(extra), "{label} {extra}");
            }
        }
        for bad in [
            "--tta-hflip --tta",
            "--tta-hflip --no-tta-hflip",
            "--tta-hflip --tta-scales 1.0",
            "--tta-hflip --tile 512",
            "--tta-hflip --budget-ms 10",
        ] {
            assert!(parse(PRED, bad).is_err(), "expected conflict for `{bad}`");
        }
    }

    #[test]
    fn everyday_predict_flags_parse_lists_and_requirements() {
        let predict = |extra| match parse(PRED, extra).unwrap() {
            Command::Predict(p) => p,
            _ => unreachable!(),
        };
        let p = predict("--classes 0,person --classes id:2 --agnostic-nms");
        assert!(p.classes == ["0", "person", "id:2"] && p.agnostic_nms);
        let p = predict("");
        assert!(p.classes.is_empty() && !p.agnostic_nms && !p.save_txt && !p.save_conf && !p.save_crop);
        let p = predict("--save out --save-txt --save-conf --save-crop");
        assert!(p.save_txt && p.save_conf && p.save_crop);
        for bad in ["--save-txt", "--save-crop", "--save-conf", "--save out --save-conf", "--classes"] {
            assert!(parse(PRED, bad).is_err(), "expected an error for `{bad}`");
        }
        let Command::Val(v) = parse(VAL, "--agnostic-nms").unwrap() else { unreachable!() };
        assert!(v.agnostic_nms);
    }

    #[test]
    fn edge_table_requires_refine_edges_and_enforces_multiview_conflicts() {
        let shared_bad = [
            "--edge-table e.json",
            "--refine-edges --edge-table e.json --paired-imgsz 640",
            "--refine-edges --edge-table e.json --pyramid-sizes 576,640,832,1152",
            "--no-refine-edges --edge-table e.json",
        ];
        for (label, base, extra_bad) in [
            ("val", VAL, &[][..]),
            (
                "predict",
                PRED,
                &[
                    "--refine-edges --edge-table e.json --tile 512",
                    "--refine-edges --edge-table e.json --tta",
                ][..],
            ),
        ] {
            let got = match parse(base, "--refine-edges --edge-table e.json").unwrap() {
                Command::Val(v) => v.edge_table,
                Command::Predict(p) => p.edge_table,
                _ => unreachable!(),
            };
            assert_eq!(got.as_deref(), Some(std::path::Path::new("e.json")), "{label}");
            for &bad in shared_bad.iter().chain(extra_bad) {
                assert!(parse(base, bad).is_err(), "{label} expected error for `{bad}`");
            }
        }
    }
}
