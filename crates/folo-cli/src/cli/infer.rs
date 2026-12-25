//! Inference, profiling, evaluation, quantization, and export arguments (`val`, `predict`, `profile`, `export`, `quantize`).

use std::path::PathBuf;

use clap::{Args, ValueEnum};

const TTA_ARGS: [&str; 3] = ["tta", "tta_scales", "no_tta_hflip"];
const TILE_ARGS: [&str; 5] = ["tile", "tile_overlap", "no_tile_full_image", "tile_batch", "tile_merge"];
const VIEW_ARGS: [&str; 5] =
    ["paired_imgsz", "pyramid_sizes", "refine_pyramid", "adaptive_pyramid", "adaptive_pair"];

/// Detection head (docs/MODEL.md §6.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum HeadArg {
    /// One-to-many head with NMS.
    O2m,
    /// One-to-one (NMS-free) head.
    #[value(alias = "end2end")]
    O2o,
}
impl_enum_from!(HeadArg => folo_vision::model::HeadMode { O2m, O2o });

/// Box fusion after NMS (docs/MODEL.md §9.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum FusionArg {
    /// The kept boxes as NMS keeps them.
    None,
    /// Score-weighted box voting.
    Vote,
    /// DFL evidence fusion: score times per-side DFL certainty.
    Dfl,
    /// Student-t Exclusive Box Fusion: exclusive NMS ownership + IoU^4 affinity + 1-step Student-t IRLS.
    Sebf,
    /// Wasserstein-2 Gaussian Box Barycenter Fusion: closed-form W2 Fréchet barycenter over NMS-owned clusters.
    W2,
}
impl_enum_from!(FusionArg => folo_vision::fusion::BoxFusion { None, Vote, Dfl, Sebf, W2 });

/// How the boxes NMS keeps are scored (docs/MODEL.md §9.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ScoreArg {
    /// The class score.
    None,
    /// The class score scaled by the score mass of the box's cluster.
    Consensus,
    /// Exclusive logit-space consensus: each candidate votes only for the kept box that suppressed it.
    Elc,
    /// Scale-free exclusive logit-space consensus combined with fused DFL excess-variance precision.
    #[value(name = "dfl-consensus")]
    DflConsensus,
    /// Power-weighted exclusive logit consensus with DFL Shannon entropy, cross-stride agreement and greedy
    /// log-survival soft repulsion on output boxes.
    #[value(name = "dfl-repulse")]
    DflRepulse,
    /// Confidence-gated DFL repulsion: `dfl-repulse` with `p_m^{0.25}` suppressor gating (`γ = 3.0`), best
    /// paired with `--fusion sebf --iou 0.78 --max-det 1000`.
    #[value(name = "dfl-cgr")]
    DflCgr,
    /// Center-distance-aware `dfl-cgr`: uses `max(0, DIoU)` in sequential repulsion to cut false crowd
    /// suppression on dense overlapping scenes while matching `dfl-cgr` on concentric duplicates.
    #[value(name = "dfl-cgr-diou")]
    DflCgrDiou,
    /// Four rounds of support and duplicate competition between overlapping predictions.
    #[value(name = "dfl-loop")]
    DflLoop,
    /// Refine the four feedback rounds with a frozen COCO-trained scorer for localization and label ambiguity.
    #[value(name = "dfl-rank")]
    DflRank,
}
impl_enum_from!(ScoreArg => folo_vision::fusion::ScoreRule { None, Consensus, Elc, DflConsensus, DflRepulse, DflCgr, DflCgrDiou, DflLoop, DflRank });

/// Dataset split.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum SplitArg {
    /// Training split.
    Train,
    /// Validation split.
    Val,
    /// Test split.
    Test,
}
impl_enum_from!(SplitArg => folo_data::Split { Train, Val, Test });

/// Precision of `val` and `predict`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum PrecisionArg {
    /// f32 weights and activations.
    F32,
    /// f16 on a GPU with shader-f16 (--half).
    F16,
    /// int8 backbone and neck on the CPU (`folo quantize` first).
    Int8,
}

/// How `folo quantize` picks each range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum QuantMethodArg {
    /// The `--tail` and `1 - --tail` quantiles of the calibration values.
    Percentile,
    /// The minimum and maximum.
    Minmax,
    /// The range of least expected squared error (rounding inside, clipping outside).
    Mse,
}

/// Selective-`f32` layer-skip policy for `folo quantize` (docs/MODEL.md §9.6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum F32PolicyArg {
    /// Sensitivity-ranked selection within `--max-f32-macs` and `--sqnr-threshold` (default).
    #[default]
    Auto,
    /// Keep the P5 neck tail (`neck.out5.*`) in `f32` regardless of sensitivity thresholds.
    #[value(name = "p5-tail")]
    P5Tail,
    /// Quantize every eligible conv to int8 unless named with `--f32-conv`.
    None,
}

/// Inference preset controlling the latency/accuracy trade-off (`docs/VISION.md`, `docs/BENCHMARKS.md`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum PresetArg {
    /// Lowest latency: plain NMS (`iou 0.70`, no fusion, score rescoring, or edge refinement) or NMS-free `o2o` top-k.
    Fast,
    /// Checkpoint-aware recommendation (default): SEBF + DFL-Rank (`iou 0.78`) on COCO `o2m`, model-free SEBF on
    /// custom and `iou_head` `o2m` models, and top-k on `o2o`.
    #[default]
    Balanced,
    /// Highest single-pass accuracy: adds RGB edge refinement on COCO `o2m` and analytical SEBF + DFL-Loop
    /// (`iou 0.78`) on custom `o2m` models.
    Accurate,
}
impl_enum_from!(PresetArg => folo_api::InferencePreset { Fast, Balanced, Accurate });

/// Task defaults profiled by `folo profile`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum ProfileTaskArg {
    /// Single-image prediction defaults (`conf 0.25`, rectangular letterboxing, single-label NMS).
    #[default]
    Predict,
    /// Validation defaults (`conf 0.001`, square letterboxing, multi-label NMS).
    Val,
}
impl_enum_from!(ProfileTaskArg => folo_api::InferenceTask { Predict, Val });

/// Shared post-NMS box fusion options for `val` and `predict`.
#[derive(Debug, Args)]
pub struct FusionArgs {
    /// Refine each kept box from its NMS cluster (docs/MODEL.md §9.4): `vote` moves each side to the
    /// score-weighted mean of its cluster, `dfl` weighs each member's side by its score times the certainty of its
    /// DFL distribution, `sebf` (Student-t Exclusive Box Fusion) fuses exclusively owned cluster members with
    /// `IoU⁴` affinity and 1-step Student-t (`ν = 3`) IRLS outlier rejection, and `w2` uses Wasserstein-2 barycenters
    /// [default: from --preset].
    #[arg(long, value_enum)]
    pub fusion: Option<FusionArg>,
    /// With --fusion: a kept box's cluster is the candidates of its class whose IoU with it is at least this [0..=1]
    /// [default: 0.75].
    #[arg(long)]
    pub fusion_iou: Option<f32>,
}

/// Shared device and precision options for `val`, `predict`, and `profile`.
#[derive(Debug, Args)]
pub struct InferRuntimeArgs {
    /// Device: auto, cpu or gpu:<n>.
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Half precision: f16 weights and activations (f32 accumulation) on a GPU with shader-f16; runs in f32 with a
    /// note anywhere else.
    #[arg(long)]
    pub half: bool,
    /// Precision: f32, f16 (the same as --half) or int8 (the backbone and neck on the CPU's int8 kernels, with the
    /// calibration `folo quantize` stored in the weights; CPU only) [default: f32].
    #[arg(long, value_enum, conflicts_with = "half")]
    pub precision: Option<PrecisionArg>,
    /// With --half, run the f16 convolutions and matrix products on the GPU's tensor cores (wgpu's experimental
    /// cooperative matrices; the same as FOLO_GPU_TENSOR_CORES=1). Falls back to the regular kernels, with a note,
    /// where they are not available.
    #[arg(long)]
    pub tensor_cores: bool,
}

/// `folo quantize`.
#[derive(Debug, Args)]
pub struct QuantizeArgs {
    /// Weights (.folo, or a published name) to calibrate.
    #[arg(long)]
    pub model: PathBuf,
    /// Dataset whose images calibrate the ranges: a folder (YOLO or COCO) or a data.yaml.
    #[arg(long)]
    pub data: String,
    /// Split the images come from.
    #[arg(long, value_enum, default_value_t = SplitArg::Train)]
    pub split: SplitArg,
    /// Calibration images [>= 1], drawn at random (by --seed) from the split; all of them when it has fewer.
    #[arg(long, default_value_t = 512)]
    pub images: usize,
    /// Seed of the draw.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// How each range is picked.
    #[arg(long, value_enum, default_value_t = QuantMethodArg::Percentile)]
    pub method: QuantMethodArg,
    /// With --method percentile: the mass cut from each tail in (0, 0.5).
    #[arg(long, default_value_t = 1e-4)]
    pub tail: f64,
    /// Selective-`f32` layer-skip policy: `auto` (sensitivity-ranked within MAC budget), `p5-tail`
    /// (`neck.out5.*`), or `none` (quantize every eligible conv unless named with `--f32-conv`).
    #[arg(long, value_enum, default_value_t = F32PolicyArg::Auto)]
    pub f32_policy: F32PolicyArg,
    /// With `--f32-policy auto`: maximum fraction of backbone+neck MACs kept in `f32` [0..=1] [default: 0.05].
    #[arg(long, value_name = "FRACTION")]
    pub max_f32_macs: Option<f64>,
    /// With `--f32-policy auto`: promote convs whose folded-weight SQNR is below this threshold in dB
    /// [default: 35.0].
    #[arg(long, value_name = "DB", allow_negative_numbers = true)]
    pub sqnr_threshold: Option<f64>,
    /// With `--f32-policy auto`: do not force the head-facing `neck.out5.cv2` conv to stay in `f32`.
    #[arg(long)]
    pub no_p5_head_out: bool,
    /// With `--f32-policy auto`: allow promoting one conv of a residual bottleneck without its partner.
    #[arg(long)]
    pub no_pair_bottlenecks: bool,
    /// Keep this int8-eligible conv in `f32` (repeatable or comma-separated, e.g.
    /// `neck.out5.cv2,backbone.stage4.cv1`).
    #[arg(long = "f32-conv", value_name = "NAME", value_delimiter = ',')]
    pub f32_conv: Vec<String>,
    /// Square input size of the calibration images [32..=8192, multiple of 32] [default: the model's training size].
    #[arg(long)]
    pub imgsz: Option<u32>,
    /// Batch size [>= 1].
    #[arg(long, default_value_t = 8)]
    pub batch: u32,
    /// Data loader worker threads [default: min(cores, 16)].
    #[arg(long)]
    pub workers: Option<usize>,
    /// Output file: fused f32 weights with the calibration [default: `<name>-int8.folo` next to the input, with
    /// `-2`, `-3`, ... when taken].
    #[arg(long)]
    pub output: Option<PathBuf>,
}

/// `folo val`.
#[derive(Debug, Args)]
pub struct ValArgs {
    /// Weights (.folo for `folo-*` or `folo2-*`, or a published name such as folo-n) to evaluate (EMA weights when the file has them).
    #[arg(long)]
    pub model: PathBuf,
    /// Dataset: a folder (YOLO or COCO) or a data.yaml.
    #[arg(long)]
    pub data: String,
    /// Split to evaluate.
    #[arg(long, value_enum, default_value_t = SplitArg::Val)]
    pub split: SplitArg,
    /// Batch size [>= 1]. With --auto-size this defaults to 1 and must stay at 1.
    #[arg(
        long,
        default_value_t = 32,
        default_value_if("auto_size", clap::builder::ArgPredicate::IsPresent, "1")
    )]
    pub batch: u32,
    /// Square input size in pixels [>= 32, multiple of 32] [default: the model's training size].
    #[arg(long)]
    pub imgsz: Option<u32>,
    /// Trim padding to multiples of 32, as in predict. Mixed canvas sizes keep the batch square.
    /// Use --batch 1 to trim each image independently. Runs the detector once per image.
    #[arg(long, conflicts_with_all = VIEW_ARGS)]
    pub rect: bool,
    /// Choose a rectangle per aspect ratio, up to --imgsz squared pixels, then trim padding.
    /// The nominal size must be a multiple of 32 from 32 through 8192, including model defaults.
    /// Use --batch 1 for independent shapes. Mixed targets fall back to the nominal square
    /// before trimming. One detector pass per image, with long side at most 1.5× --imgsz.
    #[arg(long, conflicts_with_all = VIEW_ARGS.into_iter().chain(["rect"]))]
    pub fit_area: bool,
    /// Choose one canvas from each image's RGB pixels before detection. Uses up to
    /// 960² pixels for Nano or 640² for Small. Replaces --imgsz and requires batch 1.
    #[arg(long, conflicts_with_all = VIEW_ARGS.into_iter().chain(["rect", "imgsz", "fit_area"]))]
    pub auto_size: bool,
    /// Match the square base view with a second, horizontally mirrored square [32..=8192, multiple of 32].
    /// Both views use the selected head, fusion and scoring rules. Runs inference twice per image.
    #[arg(long, value_name = "PX")]
    pub paired_imgsz: Option<u32>,
    /// Fuse four square views, for example 576,640,832,1152. Passes two and four are mirrored.
    /// Each size must be a multiple of 32 in 32..=8192. Replaces --imgsz. Runs four times by default.
    #[arg(long,value_delimiter=',',value_name="A,B,C,D",conflicts_with_all=["imgsz","paired_imgsz"])]
    pub pyramid_sizes: Vec<u32>,
    /// Refine scores and edges after matching. Trained on FOLO-n COCO v6 with
    /// --pyramid-sizes 576,640,832,1152 --score dfl-rank --fusion sebf --iou 0.78 --max-det 1000.
    /// Other settings use the same readout. No extra model passes.
    #[arg(long,requires="pyramid_sizes",conflicts_with_all=["imgsz","paired_imgsz"])]
    pub refine_pyramid: bool,
    /// Run the largest fourth view when the first two views suggest small objects or lack
    /// a confident detection. Includes --refine-pyramid and runs at least three passes.
    /// Requires --pyramid-sizes with the largest side last. Tuned for 576,640,832,1152.
    #[arg(long,requires="pyramid_sizes",conflicts_with_all=["imgsz","paired_imgsz"])]
    pub adaptive_pyramid: bool,
    /// Run exactly two views. From four strictly increasing --pyramid-sizes, run the first
    /// and choose one more from its detections. Positions two and four are mirrored.
    /// Includes --refine-pyramid. Tuned for 576,640,832,1152 on FOLO-n COCO v6.
    #[arg(long,requires="pyramid_sizes",conflicts_with_all=["imgsz","paired_imgsz","adaptive_pyramid"])]
    pub adaptive_pair: bool,
    /// Horizontal-flip Test-Time Augmentation: evaluate both original and horizontally flipped
    /// views (2 views on single-scale, 2 × K views with --pyramid-sizes / --paired-imgsz) and
    /// merge detections symmetrically.
    #[arg(long)]
    pub tta_hflip: bool,
    /// Refine up to 32 boxes after one detector pass using RGB contrast near their edges.
    /// Keeps scores and classes unchanged. Fitted on COCO with Nano at 640 px, SEBF and DFL-Rank.
    /// Overrides --preset when given.
    #[arg(long, conflicts_with_all = VIEW_ARGS)]
    pub refine_edges: bool,
    /// Disable RGB edge refinement even when `--preset accurate` would otherwise enable it.
    #[arg(long, conflicts_with = "refine_edges")]
    pub no_refine_edges: bool,
    /// With `--refine-edges`: skip RGB edge refinement for detections whose area exceeds this fraction of the
    /// image area `(0, 1]` (keeps large objects untouched while refining small and medium boxes).
    #[arg(long, value_name = "FRAC", allow_negative_numbers = true, requires = "refine_edges")]
    pub edge_max_area_frac: Option<f32>,
    /// With `--refine-edges`: runtime JSON Box-Edges coefficient table emitted by
    /// `bench/fusion/train_edges.py --json` (replaces the built-in COCO table).
    #[arg(
        long,
        value_name = "FILE",
        requires = "refine_edges",
        conflicts_with_all = VIEW_ARGS.into_iter().chain(["no_refine_edges"])
    )]
    pub edge_table: Option<PathBuf>,
    /// Inference preset (`fast`, `balanced`, `accurate`); explicit flags override individual preset settings.
    #[arg(long, value_enum, default_value_t = PresetArg::Balanced)]
    pub preset: PresetArg,
    /// Confidence threshold [0..=1] (low for mAP).
    #[arg(long, default_value_t = 0.001)]
    pub conf: f32,
    /// NMS IoU threshold [0..=1] [default: from --preset: 0.78 with dfl-rank/dfl-loop, else 0.70].
    #[arg(long)]
    pub iou: Option<f32>,
    /// Maximum detections per image [>= 1] (COCO's AP reads the best 100 of them).
    #[arg(long, default_value_t = 300)]
    pub max_det: u32,
    /// Post-NMS box fusion options.
    #[command(flatten)]
    pub fusion: FusionArgs,
    /// Score of each kept box (docs/MODEL.md §9.4): `elc` updates log-odds from exclusive NMS suppressor mass,
    /// `dfl-consensus` adds scale-free fused DFL precision, `dfl-repulse` combines power-weighted exclusive
    /// consensus, DFL Shannon entropy, cross-stride agreement and greedy log-survival soft repulsion (best with
    /// `--fusion dfl --iou 0.75 --max-det 1000`), `dfl-cgr` / `dfl-cgr-diou` gate greedy repulsion by suppressor confidence
    /// `p_m^{0.25}` (`γ = 3.0`, using IoU or `max(0, DIoU)`). `dfl-loop` runs four rounds of support and duplicate
    /// competition. `dfl-rank` adds a frozen COCO-trained scorer using DFL uncertainty, support and other boxes.
    /// `consensus` scales probabilities by cluster mass (changes the score scale) [default: from --preset].
    #[arg(long, value_enum)]
    pub score: Option<ScoreArg>,
    /// FOLO v2 IoU-head pre-NMS score fusion exponent in [0, 1) (`0` disables pre-NMS IoU fusion and keeps raw
    /// class scores intact for `--score dfl-rank`; default `0.5`).
    #[arg(long, default_value_t = folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA)]
    pub iou_alpha: f32,
    /// Post-rank IoU logit calibration blend weight in [0..=1] for `--score dfl-rank` on IoU-head models
    /// (`sigmoid(logit(p_rank) + beta * (logit(p_iou) - logit(p_cls)))`; requires `--iou-alpha 0`; `0` disables).
    #[arg(long, default_value_t = 0.0)]
    pub iou_rank_blend: f32,
    /// Runtime JSON DFL-Rank readout table (25-feature base or 27-feature IoU-aware from `bench/fusion/train_rank.py`);
    /// requires `--score dfl-rank` (and `--iou-alpha 0` on an `iou_head` model for 27-feature tables).
    #[arg(long, value_name = "FILE")]
    pub rank_table: Option<PathBuf>,
    /// Head to evaluate [default: the model's: o2o, without NMS, for a model trained with --head o2o]; `o2m`
    /// evaluates such a model's one-to-many branch with NMS.
    #[arg(long, value_enum)]
    pub head: Option<HeadArg>,
    /// Device and precision options.
    #[command(flatten)]
    pub runtime: InferRuntimeArgs,
    /// Data loader worker threads [default: min(cores, 16)].
    #[arg(long)]
    pub workers: Option<usize>,
    /// Also evaluate exactly as pycocotools' COCOeval does on a COCO dataset: original-image boxes, crowd regions,
    /// annotation areas, the small / medium / large buckets and AR@1/10/100 (adds a `coco` object).
    #[arg(long)]
    pub coco: bool,
    /// Write the detections as a COCO results file (the input of pycocotools' loadRes; COCO datasets only).
    #[arg(long, value_name = "FILE")]
    pub save_json: Option<PathBuf>,
    /// Save calibrated global and per-class F1 confidence thresholds to this JSON file (for `folo predict --thresholds`).
    #[arg(long, value_name = "FILE")]
    pub save_thresholds: Option<PathBuf>,
    /// Compute per-image error diagnosis (TP, FP, FN, localization, class confusion, duplicates, background FP,
    /// per-image F1, mean TP IoU) and list the worst-performing failing images (adds a `diagnostics` object).
    #[arg(long)]
    pub diagnostics: bool,
    /// Number of worst failing images to report [>= 1] (implies `--diagnostics`; default 10 with `--diagnostics`).
    #[arg(long, value_name = "N")]
    pub worst: Option<usize>,
    /// With --diagnostics / --worst: minimum prediction confidence score included in error diagnosis [0..=1] [default: 0.25].
    #[arg(long, value_name = "SCORE")]
    pub diag_conf: Option<f32>,
    /// With --diagnostics / --worst: IoU threshold for true-positive matching in error diagnosis [0..=1] [default: 0.5].
    #[arg(long, value_name = "IOU")]
    pub diag_tp_iou: Option<f32>,
    /// With --diagnostics / --worst: background IoU threshold in error diagnosis [0..=1] (`<= --diag-tp-iou`) [default: 0.1].
    #[arg(long, value_name = "IOU")]
    pub diag_bg_iou: Option<f32>,
    /// Argument ids passed explicitly on the command line (populated by `main::parse`, not a CLI flag).
    #[arg(skip)]
    pub explicit: Vec<String>,
}

/// `folo predict`.
#[derive(Debug, Args)]
#[command(group(clap::ArgGroup::new("input").required(true).args(["sources", "stdin_rgb24"])))]
pub struct PredictArgs {
    /// Weights (.folo for `folo-*` or `folo2-*`, or a published name such as folo-n; EMA weights when the file has them).
    #[arg(long)]
    pub model: PathBuf,
    /// Images, folders (searched recursively), video files (`.mp4`/`.mkv`/`.mov`/`.webm`/`.avi`/`.m4v`),
    /// or `http(s)://` / `rtsp(s)://` stream URLs.
    pub sources: Vec<PathBuf>,
    /// Read tightly packed RGB24 frames from stdin until EOF (1..=8192 per side).
    /// With `--json`, flushes one frame record per processed frame immediately (when `--batch 1`;
    /// larger `--batch` values flush after each completed micro-batch or clip reset).
    #[arg(long, value_name = "WxH", value_parser = super::bounds::rgb24_size, conflicts_with = "sources")]
    pub stdin_rgb24: Option<[u32; 2]>,
    /// With `--stdin-rgb24`: prefix each frame with a byte (`0` = continue, `1` = reset ByteTrack before this frame).
    #[arg(long, requires = "stdin_rgb24", conflicts_with = "sources")]
    pub reset_tags: bool,
    /// Process every Nth frame of a stream or input list [>= 1].
    #[arg(long, value_name = "N", default_value_t = 1)]
    pub vid_stride: usize,
    /// Maximum number of processed frames to emit before stopping [>= 1].
    #[arg(long, value_name = "N")]
    pub max_frames: Option<usize>,
    /// Inference preset (`fast`, `balanced`, `accurate`); explicit flags override individual preset settings.
    #[arg(long, value_enum, default_value_t = PresetArg::Balanced)]
    pub preset: PresetArg,
    /// Per-image decoded latency budget in milliseconds (> 0; covers preprocess + inference + postprocess, excluding
    /// image file decoding and `--save` writing): profiles `fast`, `balanced`, and `accurate` on this device and
    /// checkpoint before running and selects the highest-accuracy feasible preset (unless `--preset` is passed explicitly).
    #[arg(long, value_name = "MS", allow_negative_numbers = true, conflicts_with_all = VIEW_ARGS.into_iter().chain(TILE_ARGS).chain(TTA_ARGS).chain(["fit_area", "auto_size", "thresholds", "track"]))]
    pub budget_ms: Option<f64>,
    /// Confidence threshold [0..=1].
    #[arg(long, default_value_t = 0.25)]
    pub conf: f32,
    /// Apply calibrated per-class F1 confidence thresholds from a JSON file written by `folo val --save-thresholds`.
    /// Mutually exclusive with --conf.
    #[arg(long, value_name = "FILE", conflicts_with = "conf")]
    pub thresholds: Option<PathBuf>,
    /// NMS IoU threshold [0..=1] [default: from --preset: 0.78 with dfl-rank/dfl-loop, else 0.70].
    #[arg(long)]
    pub iou: Option<f32>,
    /// Maximum detections per image [>= 1].
    #[arg(long, default_value_t = 300)]
    pub max_det: u32,
    /// Batch size for multi-image inference [>= 1] (must stay at 1 with --auto-size).
    #[arg(long, default_value_t = 1)]
    pub batch: u32,
    /// Post-NMS box fusion options.
    #[command(flatten)]
    pub fusion: FusionArgs,
    /// Score of each kept box (docs/MODEL.md §9.4). `elc`, `dfl-consensus`, `dfl-repulse`, `dfl-cgr`, `dfl-cgr-diou`,
    /// `dfl-loop` (four feedback rounds) and `dfl-rank` (loop plus a COCO-trained scorer) update
    /// log-odds from exclusive suppressor mass (plus DFL precision / entropy and soft repulsion) while preserving
    /// the `[0, 1]` scale; when `--conf > 0.10`, supporting anchors are gathered down to 0.10 before filtering
    /// final scores by `--conf` (for `--conf <= 0.10`, calibrated scores below `--conf` are kept in full).
    /// `consensus` scales probabilities by cluster mass (changes the score scale) [default: from --preset].
    #[arg(long, value_enum)]
    pub score: Option<ScoreArg>,
    /// FOLO v2 IoU-head pre-NMS score fusion exponent in [0, 1) (`0` disables pre-NMS IoU fusion and keeps raw
    /// class scores intact for `--score dfl-rank`; default `0.5`).
    #[arg(long, default_value_t = folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA)]
    pub iou_alpha: f32,
    /// Post-rank IoU logit calibration blend weight in [0..=1] for `--score dfl-rank` on IoU-head models
    /// (`sigmoid(logit(p_rank) + beta * (logit(p_iou) - logit(p_cls)))`; requires `--iou-alpha 0`; `0` disables).
    #[arg(long, default_value_t = 0.0)]
    pub iou_rank_blend: f32,
    /// Runtime JSON DFL-Rank readout table (25-feature base or 27-feature IoU-aware from `bench/fusion/train_rank.py`);
    /// requires `--score dfl-rank` (and `--iou-alpha 0` on an `iou_head` model for 27-feature tables).
    #[arg(long, value_name = "FILE")]
    pub rank_table: Option<PathBuf>,
    /// Head to predict with [default: the model's: o2o, without NMS, for a model trained with --head o2o]; `o2m`
    /// uses such a model's one-to-many branch with NMS.
    #[arg(long, value_enum)]
    pub head: Option<HeadArg>,
    /// Letterbox size in pixels [32..=8192, multiple of 32] [default: the model's training size].
    #[arg(long)]
    pub imgsz: Option<u32>,
    /// Use a square `--imgsz × --imgsz` canvas instead of rectangular stride-32 padding trimming.
    #[arg(long, conflicts_with_all = VIEW_ARGS.into_iter().chain(TILE_ARGS).chain(TTA_ARGS).chain(["fit_area", "auto_size"]))]
    pub square: bool,
    /// Match the square base view with a second, horizontally mirrored square [32..=8192, multiple of 32].
    /// Runs inference twice. Each view collects candidates down to min(--conf, 0.10), then the matched
    /// results are filtered at --conf. Conflicts with --tile and --tta.
    #[arg(long, value_name = "PX", conflicts_with_all = TILE_ARGS.into_iter().chain(TTA_ARGS))]
    pub paired_imgsz: Option<u32>,
    /// Fuse four square views, for example 576,640,832,1152. Passes two and four are mirrored.
    /// Each size must be a multiple of 32 in 32..=8192. Replaces --imgsz. Runs four times by default.
    /// Each pass collects to min(--conf, 0.10), then applies --conf to the merged scores.
    #[arg(long,value_delimiter=',',value_name="A,B,C,D",conflicts_with_all=["imgsz","paired_imgsz"].into_iter().chain(TILE_ARGS).chain(TTA_ARGS))]
    pub pyramid_sizes: Vec<u32>,
    /// Refine scores and edges after matching. Trained on FOLO-n COCO v6 with
    /// --pyramid-sizes 576,640,832,1152 --score dfl-rank --fusion sebf --iou 0.78 --max-det 1000.
    /// Other settings use the same readout. No extra model passes.
    #[arg(long,requires="pyramid_sizes",conflicts_with_all=["imgsz","paired_imgsz"].into_iter().chain(TILE_ARGS).chain(TTA_ARGS))]
    pub refine_pyramid: bool,
    /// Run the largest fourth view when the first two views suggest small objects or lack
    /// a confident detection. Includes --refine-pyramid and runs at least three passes.
    /// Requires --pyramid-sizes with the largest side last. Tuned for 576,640,832,1152.
    #[arg(long,requires="pyramid_sizes",conflicts_with_all=["imgsz","paired_imgsz"].into_iter().chain(TILE_ARGS).chain(TTA_ARGS))]
    pub adaptive_pyramid: bool,
    /// Run exactly two views. From four strictly increasing --pyramid-sizes, run the first
    /// and choose one more from its detections. Positions two and four are mirrored.
    /// Includes --refine-pyramid. Tuned for 576,640,832,1152 on FOLO-n COCO v6.
    #[arg(long,requires="pyramid_sizes",conflicts_with_all=["imgsz","paired_imgsz","adaptive_pyramid"].into_iter().chain(TILE_ARGS).chain(TTA_ARGS))]
    pub adaptive_pair: bool,
    /// Horizontal-flip Test-Time Augmentation: evaluate both original and horizontally flipped
    /// views (2 views on single-scale, 2 × K views with --pyramid-sizes / --paired-imgsz) and
    /// merge detections symmetrically. Conflicts with --tile, --tta, and --budget-ms.
    #[arg(long, conflicts_with_all = TILE_ARGS.into_iter().chain(TTA_ARGS).chain(["budget_ms"]))]
    pub tta_hflip: bool,
    /// Refine up to 32 boxes after one detector pass using RGB contrast near their edges.
    /// Keeps scores and classes unchanged. Fitted on COCO with Nano at 640 px, SEBF and DFL-Rank.
    /// Overrides --preset when given.
    #[arg(long, conflicts_with_all = VIEW_ARGS.into_iter().chain(TILE_ARGS).chain(TTA_ARGS))]
    pub refine_edges: bool,
    /// Disable RGB edge refinement even when `--preset accurate` would otherwise enable it.
    #[arg(long, conflicts_with = "refine_edges")]
    pub no_refine_edges: bool,
    /// With `--refine-edges`: skip RGB edge refinement for detections whose area exceeds this fraction of the
    /// image area `(0, 1]` (keeps large objects untouched while refining small and medium boxes).
    #[arg(long, value_name = "FRAC", allow_negative_numbers = true, requires = "refine_edges")]
    pub edge_max_area_frac: Option<f32>,
    /// With `--refine-edges`: runtime JSON Box-Edges coefficient table emitted by
    /// `bench/fusion/train_edges.py --json` (replaces the built-in COCO table).
    #[arg(
        long,
        value_name = "FILE",
        requires = "refine_edges",
        conflicts_with_all = VIEW_ARGS.into_iter().chain(TILE_ARGS).chain(TTA_ARGS).chain(["no_refine_edges"])
    )]
    pub edge_table: Option<PathBuf>,
    /// Choose a rectangle using the image aspect ratio, then trim padding. Runs one
    /// detector pass with at most --imgsz squared pixels and long side at most 1.5× --imgsz.
    #[arg(long, conflicts_with_all = VIEW_ARGS.into_iter().chain(TILE_ARGS).chain(TTA_ARGS))]
    pub fit_area: bool,
    /// Choose one canvas from each image's RGB pixels before detection. Uses up to
    /// 960² pixels for Nano or 640² for Small. Replaces --imgsz. One detector pass.
    #[arg(long, conflicts_with_all = VIEW_ARGS.into_iter().chain(TILE_ARGS).chain(TTA_ARGS).chain(["imgsz", "fit_area"]))]
    pub auto_size: bool,
    /// Device and precision options.
    #[command(flatten)]
    pub runtime: InferRuntimeArgs,
    /// SAHI tiled inference: square tile size in pixels [>= 1] (clamped to the image size). Slices large images
    /// into overlapping windows and merges detections across tiles. Mutually exclusive with --tta.
    #[arg(long, value_name = "PX", conflicts_with_all = TTA_ARGS)]
    pub tile: Option<u32>,
    /// With --tile: overlap ratio between adjacent tiles in [0, 1) [default: 0.2].
    #[arg(long, value_name = "RATIO", requires = "tile", conflicts_with_all = TTA_ARGS)]
    pub tile_overlap: Option<f32>,
    /// With --tile: skip the full-image pass alongside the cropped tiles (tiles only).
    #[arg(long, requires = "tile", conflicts_with_all = TTA_ARGS)]
    pub no_tile_full_image: bool,
    /// With --tile: maximum cropped tiles predicted per batch [>= 1] [default: 8].
    #[arg(long, value_name = "N", requires = "tile", conflicts_with_all = TTA_ARGS)]
    pub tile_batch: Option<usize>,
    /// With --tile: cross-tile overlap metric (`ios` or `iou`) [default: ios].
    #[arg(long, value_enum, requires = "tile", conflicts_with_all = TTA_ARGS)]
    pub tile_merge: Option<TileMergeArg>,
    /// Test-Time Augmentation: multi-scale + horizontal-flip ensembling (`0.83,1.0,1.17` with horizontal flip by
    /// default). Mutually exclusive with --tile.
    #[arg(long, conflicts_with_all = TILE_ARGS)]
    pub tta: bool,
    /// With --tta: comma-separated scale multipliers (> 0) applied to --imgsz [default: 0.83,1.0,1.17].
    #[arg(long, value_name = "SCALES", value_delimiter = ',', requires = "tta", conflicts_with_all = TILE_ARGS)]
    pub tta_scales: Option<Vec<f32>>,
    /// With --tta: disable the horizontally flipped view at each scale.
    #[arg(long, requires = "tta", conflicts_with_all = TILE_ARGS)]
    pub no_tta_hflip: bool,
    /// Enable ByteTrack multi-object tracking across ordered image, directory, or stream inputs; each emitted box
    /// includes persistent `track_id`, `age`, and `hits`.
    #[arg(long)]
    pub track: bool,
    /// With --track: stage-1 high-confidence detection threshold [0..=1] [default: 0.5].
    #[arg(long, value_name = "SCORE", requires = "track")]
    pub track_high_thresh: Option<f32>,
    /// With --track: stage-2 low-confidence occlusion recovery threshold [0..=1] (`<= --track-high-thresh`)
    /// [default: min(0.1, --track-high-thresh)].
    #[arg(long, value_name = "SCORE", requires = "track")]
    pub track_low_thresh: Option<f32>,
    /// With --track: minimum score for an unmatched high-confidence detection to spawn a new track [0..=1]
    /// (`>= --track-high-thresh`) [default: max(0.6, --track-high-thresh)].
    #[arg(long, value_name = "SCORE", requires = "track")]
    pub track_new_thresh: Option<f32>,
    /// With --track: stage-1 association minimum IoU [0..=1] [default: 0.2].
    #[arg(long, value_name = "IOU", requires = "track")]
    pub track_match_iou: Option<f32>,
    /// With --track: consecutive missed frames a lost track coasts before retiring [default: 30].
    #[arg(long, value_name = "FRAMES", requires = "track")]
    pub track_buffer: Option<u32>,
    /// With --track: consecutive matched detections required before confirming a new track [>= 1] [default: 1].
    #[arg(long, value_name = "N", requires = "track")]
    pub track_min_hits: Option<u32>,
    /// With --track: allow tracks to match detections across different classes (default is class-aware).
    #[arg(long, requires = "track")]
    pub track_class_agnostic: bool,
    /// Write annotated images (boxes coloured by class, with class id and score; per-frame PNGs in stream mode) to this folder.
    #[arg(long)]
    pub save: Option<PathBuf>,
    /// Write annotated frames (with class id, score, and `#<track_id>` when `--track` is active) to an `.mp4`,
    /// `.mkv`, or `.webm` video file via `ffmpeg` (written atomically via a temporary file and rename).
    #[arg(long, value_name = "PATH")]
    pub save_video: Option<PathBuf>,
    /// Path to the `ffmpeg` executable used for video file / RTSP decoding and `--save-video` encoding
    /// [default: `ffmpeg` on PATH].
    #[arg(long, value_name = "PATH", env = "FOLO_FFMPEG")]
    pub ffmpeg: Option<PathBuf>,
    /// Argument ids passed explicitly on the command line (populated by `main::parse`, not a CLI flag).
    #[arg(skip)]
    pub explicit: Vec<String>,
}

/// `folo profile`.
#[derive(Debug, Args)]
pub struct ProfileArgs {
    /// Weights (.folo for `folo-*` or `folo2-*`, or a published name such as folo-n; EMA weights when the file has them).
    #[arg(long)]
    pub model: PathBuf,
    /// Probe image file(s) to measure (repeatable; defaults to a deterministic 640×480 synthetic RGB probe image).
    #[arg(long = "image", value_name = "PATH")]
    pub images: Vec<PathBuf>,
    /// Optional per-image decoded latency budget in milliseconds (> 0; covers preprocess + inference + postprocess,
    /// excluding image file decoding) for automatic preset recommendation.
    #[arg(long, value_name = "MS", allow_negative_numbers = true)]
    pub budget_ms: Option<f64>,
    /// Optional explicit preset override (`selected` honors this while `recommended` still reports the profile choice).
    #[arg(long, value_enum)]
    pub preset: Option<PresetArg>,
    /// Task defaults to profile (`predict`: conf 0.25 + rect; `val`: conf 0.001 + square + multi-label).
    #[arg(long, value_enum, default_value_t = ProfileTaskArg::Predict)]
    pub task: ProfileTaskArg,
    /// Input size override in pixels [32..=8192, multiple of 32] [default: the model's training size].
    #[arg(long)]
    pub imgsz: Option<u32>,
    /// Force rectangular stride-32 letterboxing [default: true for predict, false for val].
    #[arg(long, conflicts_with = "square")]
    pub rect: bool,
    /// Force square `--imgsz × --imgsz` letterboxing [default: false for predict, true for val].
    #[arg(long, conflicts_with = "rect")]
    pub square: bool,
    /// Confidence threshold override [0..=1] [default: 0.25 for predict, 0.001 for val].
    #[arg(long)]
    pub conf: Option<f32>,
    /// Maximum detections per image override [>= 1] [default: 300].
    #[arg(long)]
    pub max_det: Option<u32>,
    /// Head branch override [default: the model's].
    #[arg(long, value_enum)]
    pub head: Option<HeadArg>,
    /// Warmup passes per distinct preset [0..=100] [default: 3 on CPU, 5 on GPU].
    #[arg(long)]
    pub warmup: Option<usize>,
    /// Timed repeats per preset [1..=500] [default: 10 on CPU, 20 on GPU].
    #[arg(long)]
    pub repeats: Option<usize>,
    /// Device and precision options.
    #[command(flatten)]
    pub runtime: InferRuntimeArgs,
}

/// Cross-tile overlap metric for SAHI tiled inference (`folo predict --tile`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum TileMergeArg {
    /// Intersection-over-Smaller: suppresses both cross-tile duplicates and truncated seam fragments.
    Ios,
    /// Standard Intersection-over-Union.
    Iou,
}
impl_enum_from!(TileMergeArg => folo_vision::TileMergeMetric { Ios, Iou });

/// Export format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ExportFormatArg {
    /// Fused `.folo` with f16 weights.
    FoloF16,
    /// Fused `.folo` with f32 weights.
    Folo,
    /// Unfused `.folo` weights file in f32 (the EMA weights when present, no optimizer state): for fine-tuning
    /// with `folo train --weights` and for publishing.
    Weights,
    /// ONNX (opset 17) graph of the fused model (v1 `folo-*` and v2-Iso `folo2-*`), for onnxruntime, TensorRT,
    /// OpenVINO, ...
    Onnx,
}

/// `folo export`.
#[derive(Debug, Args)]
pub struct ExportArgs {
    /// Weights (.folo, or a published name) to export (supports v1 `folo-*` and v2-Iso `folo2-*`).
    #[arg(long)]
    pub model: PathBuf,
    /// Target format.
    #[arg(long, value_enum, default_value_t = ExportFormatArg::FoloF16)]
    pub format: ExportFormatArg,
    /// Output file [default: next to the input, `<name>-f16.folo` / `<name>-fused.folo` / `<name>-weights.folo` /
    /// `<name>.onnx` / `<name>-f16.onnx` / `<name>-decoded.onnx` / `<name>-decoded-f16.onnx`, with `-2`, `-3`, ...
    /// when taken. --project-neck adds -projected before .onnx].
    #[arg(long)]
    pub output: Option<PathBuf>,
    /// Square input size baked into the graph [32..=8192, multiple of 32] (ONNX only; `.folo` files are
    /// size-independent) [default: the model's training imgsz].
    #[arg(long)]
    pub imgsz: Option<u32>,
    /// Fixed batch size of the graph [>= 1] (ONNX only) [default: 1].
    #[arg(long, conflicts_with_all = ["dynamic", "dynamic_batch"])]
    pub batch: Option<usize>,
    /// Symbolic batch, height and width (ONNX only): any batch, any H and W that are multiples of 32 (shorthand
    /// for `--dynamic-batch --dynamic-hw`).
    #[arg(long, conflicts_with = "batch")]
    pub dynamic: bool,
    /// Symbolic batch dimension only (ONNX only): any batch size with fixed height/width and constant anchors
    /// unless `--dynamic-hw` is also set.
    #[arg(long, conflicts_with = "batch")]
    pub dynamic_batch: bool,
    /// Symbolic height and width only (ONNX only): any H and W that are positive multiples of 32 (can be combined
    /// with `--batch` or `--dynamic-batch`).
    #[arg(long)]
    pub dynamic_hw: bool,
    /// F16 weights, input, activations and outputs (ONNX only; use `--format folo-f16` for `.folo`).
    #[arg(long)]
    pub half: bool,
    /// Project the coarse features before each 2× resize (F32 ONNX only). This reduces pointwise
    /// work and can change rounding. Benchmark the result on your inference runtime.
    #[arg(long, conflicts_with = "half")]
    pub project_neck: bool,
    /// Decode in the graph (ONNX only): one `detections` output `[B, A, 4 + nc]` (x1 y1 x2 y2 in input pixels,
    /// then sigmoid class scores; NMS not included) instead of the raw `box_raw` / `cls_raw` head outputs. A model
    /// trained with --head o2o exports end-to-end detections instead: `[B, K, 6]` (x1 y1 x2 y2 score class, by
    /// score, no NMS needed), K = min(--max-det, anchors).
    #[arg(long)]
    pub decode: bool,
    /// With --decode on an o2o model (ONNX only): detections per image [>= 1].
    #[arg(long, default_value_t = 300)]
    pub max_det: usize,
    /// Head to export (ONNX only) [default: the model's]; `o2m` exports an o2o model's one-to-many branch
    /// (raw, or decoded for NMS) instead of its one-to-one branch.
    #[arg(long, value_enum)]
    pub head: Option<HeadArg>,
}

#[cfg(test)]
mod tests {
    use crate::cli::{Cli, Command};
    use clap::Parser;

    #[test]
    fn batch_default_changes_only_for_image_selected_canvases() {
        let val = ["folo", "val", "--model", "folo-n", "--data", "unused"];
        for (options, batch) in
            [("", 32), ("--fit-area", 32), ("--auto-size --refine-edges", 1), ("--batch 2 --auto-size", 2)]
        {
            let args = val.into_iter().chain(options.split_whitespace());
            let Command::Val(v) = Cli::try_parse_from(args).unwrap().command else { unreachable!() };
            assert_eq!(v.batch, batch);
        }
    }

    #[test]
    fn tta_hflip_parses_and_enforces_conflicts_on_val_and_predict() {
        let val = ["folo", "val", "--model", "folo-n", "--data", "unused"];
        let Command::Val(v0) = Cli::try_parse_from(val).unwrap().command else { unreachable!() };
        assert!(!v0.tta_hflip);
        for extra in [
            "--tta-hflip",
            "--tta-hflip --refine-edges",
            "--pyramid-sizes 576,640,832,1152 --tta-hflip --refine-pyramid",
        ] {
            let args = val.into_iter().chain(extra.split_whitespace());
            let Command::Val(v) = Cli::try_parse_from(args).unwrap().command else { unreachable!() };
            assert!(v.tta_hflip, "val {extra}");
        }

        let pred = ["folo", "predict", "--model", "folo-n", "img.jpg"];
        let Command::Predict(p0) = Cli::try_parse_from(pred).unwrap().command else { unreachable!() };
        assert!(!p0.tta_hflip);
        for extra in [
            "--tta-hflip",
            "--tta-hflip --refine-edges",
            "--pyramid-sizes 576,640,832,1152 --tta-hflip --refine-pyramid",
        ] {
            let args = pred.into_iter().chain(extra.split_whitespace());
            let Command::Predict(p) = Cli::try_parse_from(args).unwrap().command else { unreachable!() };
            assert!(p.tta_hflip, "predict {extra}");
        }
        for bad in [
            "--tta-hflip --tta",
            "--tta-hflip --no-tta-hflip",
            "--tta-hflip --tta-scales 1.0",
            "--tta-hflip --tile 512",
            "--tta-hflip --budget-ms 10",
        ] {
            let args = pred.into_iter().chain(bad.split_whitespace());
            assert!(Cli::try_parse_from(args).is_err(), "expected conflict for `{bad}`");
        }
    }

    #[test]
    fn edge_table_requires_refine_edges_and_enforces_multiview_conflicts() {
        let val = ["folo", "val", "--model", "folo-n", "--data", "unused"];
        let Command::Val(v) =
            Cli::try_parse_from(val.into_iter().chain(["--refine-edges", "--edge-table", "e.json"]))
                .unwrap()
                .command
        else {
            unreachable!()
        };
        assert_eq!(v.edge_table.as_deref(), Some(std::path::Path::new("e.json")));
        for bad in [
            "--edge-table e.json",
            "--refine-edges --edge-table e.json --paired-imgsz 640",
            "--refine-edges --edge-table e.json --pyramid-sizes 576,640,832,1152",
            "--no-refine-edges --edge-table e.json",
        ] {
            let args = val.into_iter().chain(bad.split_whitespace());
            assert!(Cli::try_parse_from(args).is_err(), "val expected error for `{bad}`");
        }

        let pred = ["folo", "predict", "--model", "folo-n", "img.jpg"];
        let Command::Predict(p) =
            Cli::try_parse_from(pred.into_iter().chain(["--refine-edges", "--edge-table", "e.json"]))
                .unwrap()
                .command
        else {
            unreachable!()
        };
        assert_eq!(p.edge_table.as_deref(), Some(std::path::Path::new("e.json")));
        for bad in [
            "--edge-table e.json",
            "--refine-edges --edge-table e.json --paired-imgsz 640",
            "--refine-edges --edge-table e.json --pyramid-sizes 576,640,832,1152",
            "--refine-edges --edge-table e.json --tile 512",
            "--refine-edges --edge-table e.json --tta",
            "--no-refine-edges --edge-table e.json",
        ] {
            let args = pred.into_iter().chain(bad.split_whitespace());
            assert!(Cli::try_parse_from(args).is_err(), "predict expected error for `{bad}`");
        }
    }
}
