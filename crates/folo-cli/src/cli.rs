//! The clap command tree. `folo describe` serialises it, so help strings and defaults here are the documented
//! surface: keep them accurate. `folo label`'s arguments are in `cli/label.rs`, `folo bench`'s in
//! `cli/bench.rs`, `folo dataset`'s in `cli/dataset.rs`, `val`/`predict`/`export`/`quantize` in `cli/infer.rs`, and
//! `folo train --task`'s values in `cli/task.rs`.

use std::path::PathBuf;

use clap::Parser;
use clap::builder::{BoolishValueParser, NonEmptyStringValueParser};

use self::bounds::{define_args, define_subcommands, define_value_enums};

macro_rules! impl_enum_from {
    ($src:ty => $dst:ty { $($v:ident),+ $(,)? }) => {
        impl From<$src> for $dst {
            fn from(value: $src) -> Self {
                match value {
                    $(<$src>::$v => <$dst>::$v,)+
                }
            }
        }
    };
}

mod bench;
pub mod bounds;
mod dataset;
mod infer;
mod label;
mod omni;
mod rl;
mod task;
mod world;
pub use bench::*;
pub use dataset::*;
pub use infer::*;
pub use label::*;
pub use omni::*;
pub use rl::*;
pub use task::*;
pub use world::*;

/// FOLO: a from-scratch, very fast vision framework (YOLO-style detector, training, export, Studio).
#[derive(Debug, Parser)]
#[command(name = "folo", bin_name = "folo", version = crate::VERSION, propagate_version = true)]
pub struct Cli {
    /// Machine-readable output: stdout carries one JSON object per line, human text goes to stderr.
    #[arg(long, global = true)]
    pub json: bool,

    #[command(subcommand)]
    pub command: Command,
}

define_subcommands! {
    /// Top-level commands.
    #[allow(clippy::large_enum_variant)]
    pub enum Command {
        Serve(ServeArgs) => "Run the HTTP API (docs/API.md) and serve FOLO Studio.",
        Describe(DescribeArgs) => "Print the CLI surface, one command, or a summary of the .folo file of a detector or another vision model as JSON.",
        Doctor(DoctorArgs) => "Check the environment: version, OS, CPU, memory, GPU adapters and the one FOLO picks, web app build.",
        #[command(allow_negative_numbers = true)] Train(TrainArgs) => "Train a detector, or a segmentation, pose, classification, oriented-box or depth model with --task.",
        Stop(StopArgs) => "Ask a running `folo train` to stop after its current batch (it keeps the last epoch's checkpoint; a request\nthat comes after its last batch ends `completed`).\n\nA run is the CLI's to stop while a `folo train` process holds its folder, also a FOLO server's run resumed in\nplace with `folo train --resume`; a server's run folder (`run.json`) that no `folo train` holds is stopped in\nStudio or with POST /api/runs/{id}/stop. A run of an older FOLO can be stopped once it is resumed with this\nversion (it then gets its folo-train.json); a finished one needs no stop.",
        Val(ValArgs) => "Evaluate weights on a dataset split (mAP, precision, recall).",
        Predict(PredictArgs) => "Run inference on images, folders, video files, or live streams (stdin RGB24 / HTTP MJPEG / RTSP).",
        Profile(ProfileArgs) => "Profile `fast`, `balanced`, and `accurate` presets on this device and checkpoint to recommend the best preset for a latency budget.",
        Export(ExportArgs) => "Export weights to another format.",
        Quantize(QuantizeArgs) => "Calibrate int8 inference on sample images and write the weights with the calibration (docs/MODEL.md §9.6).",
        #[command(subcommand)] Bench(BenchCommand) => "Vision benchmarks (docs/BENCH.md): frozen sets of labeled images with a plan of stress conditions, and the\nentries (FOLO models, predictions made elsewhere) that ran them with their scores.",
        #[command(subcommand)] Dataset(DatasetCommand) => "Inspect and generate datasets.",
        #[command(subcommand)] Weights(WeightsCommand) => "List or download pretrained weights, edit calibration tables, condense models, or average compatible checkpoints.",
        #[command(subcommand)] Cloud(CloudCommand) => "Cloud compute (docs/CLOUD.md): providers, connections, offers and instances of the data dir, with or without\na server running.",
        #[command(subcommand)] Label(LabelCommand) => "Agent labeling (docs/LABELING.md): jobs of unlabeled images, boxes drawn by Claude Code, Codex or\nAntigravity, review, and the dataset made from them.",
        World(WorldArgs) => "World models (docs/WORLD.md): environments, episode datasets, training, evaluation, benchmarks, rollouts and weights.",
        Omni(OmniArgs) => "Unified Vision + World models (`FoloOmniModel`): box-annotated synth, training, temporal detection, rollouts, object-aware MPC planning, 6-axis benchmarks and export.",
        Rl(RlArgs) => "Reinforcement learning and agent-generated RL environments: base models, procedural environments, multi-env RL training, and policies.",
        Mcp(McpArgs) => "Run a Model Context Protocol server over stdio so agents can drive FOLO.",
    }
}

define_args! {
    /// `folo serve`.
    pub struct ServeArgs {
        @flag(mock, "Serve deterministic mock data instead of the real engine."),
        @arg(host: String, [long, default_value = "127.0.0.1"], "Address to bind."),
        @def(port: u16 = 7878, "Port to bind [0..=65535] (0 picks a free one)."),
        @opt(web_dir: PathBuf, "Built web app folder to serve (with SPA fallback to index.html) [default: the Studio embedded in this binary\nif it was built with `embed-web`, else apps/studio/dist]."),
        @arg(data_dir: Option<PathBuf>, [long, env = "FOLO_DATA_DIR"], "Where registered datasets, models and runs are kept [default: $FOLO_HOME or ~/.folo]."),
        @flag(cors_any, "Allow cross-origin requests from any website (default: only localhost / 127.0.0.1 / [::1] origins)."),
        @arg(device: String, [long, env = "FOLO_DEVICE", default_value = "auto"], "Device of inference and model evaluation: auto (the GPU when one can hold the model, else the CPU), cpu or\ngpu:<n>. Training runs use their own `device` setting."),
        @arg(precision: String, [long, env = "FOLO_PRECISION", default_value = "f32"], "Precision of inference and model evaluation: f32, or f16 (half precision on a GPU with shader-f16; f32\nwith a warning where f16 is not available)."),
        @arg(tensor_cores: bool, [long, env = "FOLO_GPU_TENSOR_CORES", value_parser = BoolishValueParser::new()], "Ask for the GPU's tensor cores (wgpu's experimental cooperative matrices). f16 inference and evaluation\n(`--precision f16`) run on them, and training runs with `\"amp\": true` need them (`not_supported` without).\nThey are on by default on NVIDIA GPUs that have them, such as RTX (Vulkan driver 580 or newer);\nFOLO_GPU_TENSOR_CORES=0 turns them off."),
        @arg(token: Option<String>, [long, env = "FOLO_TOKEN", hide_env_values = true, value_parser = NonEmptyStringValueParser::new()], "Require `Authorization: Bearer <token>` on every /api request but GET /api/health, and on GET /metrics\n(/healthz and /readyz stay open). Use it whenever the server listens beyond loopback (docs/CLOUD.md,\nSecuring a server). Never logged or printed."),
        @arg(allow_host: Vec<String>, [long = "allow-host", value_name = "NAME", value_parser = NonEmptyStringValueParser::new()], "A Host name a server on loopback answers besides localhost, 127.x.y.z and [::1] (repeatable): a tunnel or\nreverse proxy that keeps its own Host. Other names are refused (forbidden_host) against DNS rebinding."),
        @arg(tls_cert: Option<PathBuf>, [long = "tls-cert", env = "FOLO_TLS_CERT", value_name = "PATH", requires = "tls_key"], "PEM certificate chain file to serve HTTPS natively (must be paired with --tls-key)."),
        @arg(tls_key: Option<PathBuf>, [long = "tls-key", env = "FOLO_TLS_KEY", value_name = "PATH", requires = "tls_cert"], "PEM private key file matching --tls-cert (PKCS#8, PKCS#1, or SEC1; must be paired with --tls-cert)."),
    }
    /// `folo describe`.
    pub struct DescribeArgs {
        @pos(command: Vec<String>, "Describe one command, e.g. `train` or `dataset check`, or inspect the MODEL.folo file of a detector or another vision model, or a downloaded published model by name, e.g. `folo-n`."),
        @flag(no_mcp_tools, "Leave out `mcp_tools` (the `folo mcp` tool schemas), which most of the full output is."),
    }
    /// `folo stop`.
    pub struct StopArgs { @pos(run_dir: PathBuf, "The run folder `folo train` prints (`run_dir`), e.g. runs/shapes-n."), }
    /// `folo doctor`.
    pub struct DoctorArgs {
        @opt(web_dir: PathBuf, "Built web app folder to check [default: apps/studio/dist]."),
        @arg(tensor_cores: bool, [long, env = "FOLO_GPU_TENSOR_CORES", value_parser = BoolishValueParser::new()], "Ask for the tensor-core kernels, as `folo serve --tensor-cores` does, so `capabilities` shows what that\nserver would report (the same as FOLO_GPU_TENSOR_CORES=1)."),
    }
}

define_value_enums! {
    /// `folo train --cache`.
    pub enum CacheArg [Default] {
        #[default] None => "Decode every image every epoch.",
        Ram => "Decoded and resized images in memory.",
        Disk => "Decoded images in FOLO's cache folder, shrunk to the training size.",
    }
    /// Which `folo train --json` records to print.
    pub enum JsonEvents [Default] {
        #[default] All => "Every record: status, step (throttled to about 10 per second), epoch, log and done.",
        Epoch => "No step records: status, epoch, log and done (about 1 KB per epoch).",
    }
    /// Optimizer.
    pub enum OptimizerArg {
        Auto => "MuSGD for CNN runs (`auto` rule 7: lr0 0.012 on folo2-* from scratch, 0.01 otherwise), and AdamW (lr0 5e-4, wd 0.05, LLRD 0.85) on folo2-* runs with a ViT or ConvNeXt backbone (docs/MODEL.md §8.2).",
        Sgd => "SGD with Nesterov momentum.",
        Adamw => "AdamW.",
        Musgd => "MuSGD: SGD plus a Muon (orthogonalised momentum) update on conv weights (docs/MODEL.md §8.2). Its step weights are 0.2 / 1 unless `musgd.muon` and `musgd.sgd` are set, while `auto` trains a CNN detector from scratch with 0.5 / 0.5.",
    }
    /// Zero-teacher training recipe (`folo train --recipe`).
    pub enum RecipeArg [Default] {
        #[default] Standard => "Default unified training recipe (folo-* and folo2-*).",
        Frontier => "Zero-teacher FOLO v2 CNN frontier recipe (Looped-FDR, mHC neck, IoU head, FullPAD, sparse refiner + CDN, MAL, GoLSD, STAL, LSJ, multi-scale, Power EMA, cosine LR; folo2-* only).",
        Vit => "Zero-teacher FOLO v2 ViT+STA frontier recipe (Frontier + scale-matched ViT backbone, Rich-STA detail refinement, gradient checkpointing, and auto AdamW + LLRD; folo2-* only).",
        #[value(name = "convnext")] ConvNeXt => "Zero-teacher FOLO v2 ConvNeXt recipe (Frontier + scale-matched ConvNeXt backbone, gradient checkpointing, and auto AdamW + LLRD; folo2-* only).",
    }
    /// Learning-rate decay schedule (`folo train --lr-schedule`).
    pub enum LrScheduleArg {
        Linear => "Linear decay from lr0 to lr0 * lrf after warmup.",
        Cosine => "Cosine decay from lr0 to lr0 * lrf after warmup.",
        Wsd => "Warmup-Stable-Decay: holds lr0 on a plateau, then decays over the last wsd_decay_fraction.",
        #[value(name = "one_cycle", alias = "one-cycle")] OneCycle => "OneCycleLR: cosine rise then cosine anneal with inverse momentum cycling.",
        #[value(name = "cosine_restarts", alias = "cosine-restarts")] CosineRestarts => "Cosine annealing with warm restarts (SGDR).",
    }
    /// Target floating-point weight dtype (`folo weights condense --dtype`).
    pub enum WeightsCondenseDtypeArg {
        F32 => "Single-precision (`f32`) floating weights (ready for recovery fine-tuning via `folo train --weights`).",
        F16 => "Half-precision (`f16`) floating weights (~50% smaller storage footprint).",
    }
}
impl_enum_from!(CacheArg => folo_data::CacheMode { None, Ram, Disk });
impl_enum_from!(OptimizerArg => folo_vision::train::OptimizerChoice { Auto, Sgd, Adamw, Musgd });
impl_enum_from!(RecipeArg => folo_vision::train::TrainRecipe { Standard, Frontier, Vit, ConvNeXt });
impl_enum_from!(OptimizerArg => folo_api::Optimizer { Auto, Sgd, Adamw, Musgd });
impl_enum_from!(LrScheduleArg => folo_vision::train::LrScheduleKind { Linear, Cosine, Wsd, OneCycle, CosineRestarts });
impl_enum_from!(WeightsCondenseDtypeArg => folo_core::DType { F32, F16 });
impl_enum_from!(HeadArg => folo_api::Head { O2m, O2o });
impl_enum_from!(SplitArg => folo_api::Split { Train, Val, Test });
impl_enum_from!(AgentArg => folo_api::LabelAgentId { Claude, Codex, Antigravity });
impl_enum_from!(EffortArg => folo_api::LabelEffort { Low, Medium, High });
impl_enum_from!(ImageStatusArg => folo_api::LabelImageStatus { Pending, Labeling, Labeled, Failed });
impl_enum_from!(RlEnvSourceArg => folo_api::RlEnvSource { Builtin, Agent, Custom });
impl_enum_from!(RlDifficultyArg => folo_api::RlEnvDifficulty { Easy, Medium, Hard, Adversarial });
impl_enum_from!(RlPresetArg => folo_api::RlPreset { Fast, Balanced, Sota });

/// `folo train --batch`: a fixed micro-batch size (`1..=1024`) or `auto` to probe GPU VRAM at startup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchArg {
    /// Fixed physical micro-batch size (`1..=1024`).
    Fixed(u32),
    /// Probe GPU VRAM at startup and pick the largest safe batch size with gradient accumulation.
    Auto,
}

impl BatchArg {
    /// Fixed integer batch size (`16` when `Auto`, matching `TrainConfig`'s default requested batch).
    pub fn fixed_or_default(self) -> u32 {
        match self {
            Self::Fixed(n) => n,
            Self::Auto => 16,
        }
    }

    /// True when `--batch auto` was selected.
    pub fn is_auto(self) -> bool {
        matches!(self, Self::Auto)
    }
}

impl std::fmt::Display for BatchArg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fixed(n) => write!(f, "{n}"),
            Self::Auto => f.write_str("auto"),
        }
    }
}

impl std::str::FromStr for BatchArg {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        trimmed
            .parse::<u32>()
            .map(Self::Fixed)
            .map_err(|_| format!("expected an integer in 1..=1024 or `auto`, got `{s}`"))
    }
}

define_args! {
    /// `folo train`. Mirrors `TrainConfig` in docs/API.md (plus the docs/MODEL.md §8.1 recipe keys).
    #[command(group(clap::ArgGroup::new("input").required(true).multiple(true).args(["data", "resume"])))]
    pub struct TrainArgs {
        @enum_def(task: TaskArg = TaskArg::Detect, "What the model learns. `segment`, `pose` and `obb` read YOLO datasets with polygons, keypoints or rotated boxes,\n`classify` a folder of images per class, and `depth` images with a depth map each. All take fewer of these flags\n(docs/CLI.md)."),
        @opt(data: String, "Dataset: a folder (YOLO, COCO or Pascal VOC), data.yaml, COCO .json or VOC .xml."),
        @enum_def(format: FormatArg = FormatArg::Auto, "Format of --data: auto (detect from the files), or yolo / coco / voc for a folder that has multiple."),
        @arg(model: String, [long, visible_alias = "arch", default_value = "folo-n"], "Architecture for training from scratch (folo-n through folo-x or folo2-n through folo2-x).\nEven folo-n starts from random weights here: --weights folo-n fine-tunes the published model.\nA local .folo file also starts a fine-tune."),
        @arg(recipe: RecipeArg, [long, value_enum, default_value_t = RecipeArg::Standard, conflicts_with_all = ["cloud", "resume"]], "Zero-teacher training recipe: standard (default), frontier (FOLO v2 CNN breakthrough recipe), vit or\nconvnext (Frontier + a scale-matched ViT+STA or ConvNeXt backbone with automatic AdamW + LLRD). Explicit flags\nand `--set` override any recipe field."),
        @arg(weights: Option<String>, [long, conflicts_with = "model"], "Start from these weights (transfer learning; the architecture is theirs): a .folo file (local training) or a\nmodel id / published name in the store such as folo-n (`folo weights list`; download with `folo weights pull`)."),
        @arg(teacher: Option<String>, [long, conflicts_with = "cloud"], "Distil from this frozen teacher (docs/MODEL.md §8.9): a .folo file, a published name such as folo-s,\nor a comma-separated list of teachers (`path1.folo,path2.folo`) for multi-teacher logit ensembling\n(equal-weight by default, or weighted via `--set distill.teacher_weights=[w1,w2,...]`),\nwith the student's classes, reg_max and strides. Starts with distill.cls_gain 0.5, distill.dfl_gain 1.5,\nand distill.temperature 4; change them with --set distill.<key>=<value>."),
        @arg(vfm_dir: Option<String>, [long = "vfm-dir", value_name = "PATH[,PATH2]", conflicts_with = "cloud"], "Precomputed Vision Foundation Model (VFM) `.fvfm` feature bank directory (or comma-separated list of\ndirectories sharing `(grid_h, grid_w, channels)`) for P3/P4/P5 cosine and raw P5 patch affinity distillation (docs/MODEL.md §8.9).\nWorks with or without --teacher. Override the defaults with --set distill.vfm_gain=1.0,\n--set distill.vfm_p4_gain=0, --set distill.vfm_p3_gain=0 and --set distill.vfm_rel_gain=0."),
        @opt(name: String, "Run name [default: <dataset>-<arch suffix>]; an existing run folder gets a numeric suffix."),
        @def(epochs: u32 = 100, "Number of epochs [1..=10000]. Without the flag, --task depth trains for 50."),
        @arg(batch: BatchArg, [long, value_name = "N|auto", default_value_t = BatchArg::Fixed(16)], "Batch size [1..=1024], or `auto` to probe GPU VRAM and pick the largest safe batch with gradient\naccumulation."),
        @arg(auto_batch_target: Option<f64>, [long, value_name = "FRACTION", conflicts_with = "cloud"], "With `--batch auto`: target GPU VRAM utilization fraction [0.25..=0.95] [default: 0.80]."),
        @def(imgsz: u32 = 640, "Square input size in pixels [64..=4096, multiple of 32]."),
        @arg(device: String, [long, default_value = "auto", conflicts_with = "cloud"], "Device: auto, cpu, gpu:<n>, comma-separated local GPUs (`gpu:0,1`, `gpu:0,1,2,3`), or `gpu:all` to train across all top-tier local hardware GPUs."),
        @arg(workers: Option<usize>, [long, conflicts_with = "cloud"], "Data loader worker threads [default: min(cores, 16)]."),
        @arg(cache: CacheArg, [long, value_enum, default_value_t = CacheArg::None, conflicts_with = "cloud"], "Keep the training images between epochs: `ram` decodes each once and keeps it resized in memory (faster\nepochs for large JPEGs; refused up front when it does not fit), and `disk` keeps it in files under\n$FOLO_CACHE_DIR/images (default ~/.folo/cache/images), also for later runs. The batches are the same either way."),
        @arg(classes: Vec<String>, [long, value_name = "CLASS", value_delimiter = ',', conflicts_with = "cloud"], "Train on these classes only (comma-separated names or ids, e.g. `person,car` or `0,2`; `name:X` or `id:N` when\nboth could be meant, `id:N` for a name with a comma). They are numbered from 0 in the order of the dataset. Boxes of other classes are ignored,\nand their images stay as background."),
        @arg(single_cls: bool, [long, conflicts_with = "cloud"], "Train with all classes (or all of --classes) as one class, `object`."),
        @arg(fraction: f64, [long, default_value_t = 1.0, conflicts_with = "cloud"], "Share of the training images to use, in (0, 1]; --seed chooses them. Validation keeps all its images."),
        @arg(rect: bool, [long, conflicts_with = "cloud"], "Rectangular training batches: images of a similar shape share a batch with no more padding than they need.\nFaster for wide or tall images."),
        @arg(cls_weights: Option<Vec<f32>>, [long, value_name = "W1,W2,...", value_delimiter = ',', conflicts_with_all = ["cloud", "auto_cls_weights"]], "Weight of each class in the classification loss (comma-separated, one value >= 0 per trained class, used as given)."),
        @arg(auto_cls_weights: Option<f64>, [long, value_name = "POWER", num_args = 0..=1, require_equals = true, default_missing_value = "1", conflicts_with = "cloud"], "Weight rare classes more in the classification loss: by the inverse of their number of training boxes to the\npower POWER in 0 to 1 (`--auto-cls-weights` alone is 1, `--auto-cls-weights=0.5` is milder), with a mean of 1."),
        @enum_def(optimizer: OptimizerArg = OptimizerArg::Auto, "Optimizer."),
        @def(lr0: f32 = 0.01, "Initial learning rate in (0, 10) (ignored by --optimizer auto). Without the flag, --task depth has 0.0005."),
        @arg(lrf: f64, [long, default_value_t = 0.01, conflicts_with = "cloud"], "Final learning rate as a fraction of lr0 in (0, 1]."),
        @arg(cos_lr: bool, [long, conflicts_with = "cloud"], "Cosine instead of linear learning-rate decay."),
        @arg(lr_schedule: Option<LrScheduleArg>, [long, value_enum, conflicts_with = "cloud", conflicts_with = "cos_lr"], "Learning-rate decay schedule: linear, cosine, wsd (Warmup-Stable-Decay), one_cycle, or cosine_restarts\n[default: cosine when --cos-lr is set, else linear]."),
        @flag(amp, "Mixed-precision training: f16 activations, convolutions and matrix products on the GPU's tensor cores, f32\nmaster weights, loss and BatchNorm statistics, dynamic loss scaling. Needs a GPU with tensor cores\n(cooperative matrices; asked for automatically); anything else is `not_supported`."),
        @enum_opt(head: HeadArg, "Detection head: o2m (one-to-many, NMS at inference) or o2o (also the NMS-free one-to-one branch, trained\nwith dual assignment: the model then predicts end to end without NMS; `end2end` is an alias)\n[default: the --weights file's head, else o2m]."),
        @arg(warmup_epochs: f64, [long, default_value_t = 3.0, conflicts_with = "cloud"], "Warmup length in epochs [>= 0]. Without the flag, --task depth has 1."),
        @arg(patience: u32, [long, default_value_t = 100, conflicts_with = "cloud"], "Stop after this many epochs without a mAP@0.5:0.95 gain."),
        @def(seed: u64 = 0, "RNG seed."),
        @def(mosaic: f32 = 1.0, "Mosaic augmentation probability [0..=1]."),
        @def(mixup: f32 = 0.0, "Mixup augmentation probability [0..=1]."),
        @arg(hsv: Vec<f32>, [long, value_delimiter = ',', num_args = 1..=3, default_values_t = [0.015, 0.7, 0.4]], "HSV jitter gains h,s,v [>= 0] (`--hsv 0.015,0.7,0.4` or `--hsv 0.015 0.7 0.4`)."),
        @def(fliplr: f32 = 0.5, "Horizontal flip probability [0..=1]."),
        @def(scale: f32 = 0.5, "Scale jitter (± fraction) in [0, 1)."),
        @def(translate: f32 = 0.1, "Translation jitter (fraction of the image) [>= 0]."),
        @def(close_mosaic: u32 = 10, "Disable mosaic for the last N epochs."),
        @arg(set: Vec<String>, [long = "set", value_name = "KEY=VALUE", conflicts_with = "cloud"], "Set any other training key as KEY=VALUE (repeatable): the keys of a run's `config.json` `train` object\n(docs/MODEL.md §8.1), nested ones dotted, e.g. `--set momentum=0.9 --set weight_decay=0.001\n--set loss.tal.topk=13 --set augment.degrees=5`. Applied after the other flags; an unknown key or a value of\nthe wrong type is `invalid_config`."),
        @arg(project: PathBuf, [long, default_value = "runs", conflicts_with = "cloud"], "Folder that run outputs (weights, metrics) go under."),
        @opt(resume: PathBuf, "Continue an interrupted run: its folder (runs/<name>) or a checkpoint in it (weights/last.folo). The run's stored\nsettings are used: only --workers, --device, --data, --format, --cache, --project, --json-events, --max-hours, --teacher,\n--vfm-dir and --set distill.* may differ, other flags must match or be left out. A run that completed cannot be resumed;\nstart a new run with --model <run>/weights/best.folo instead."),
        @opt_f32(min_depth, "DEPTH", "With --task depth: smallest depth to learn and predict, in metres [> 0] [default: 0.1, or that of a depth model\ngiven with --weights]."),
        @opt_f32(max_depth, "DEPTH", "With --task depth: largest depth to learn and predict, in metres [> --min-depth] [default: 10, or that of a\ndepth model given with --weights]. Outdoor scenes need more, such as 80."),
        @opt_f32(depth_scale, "STEPS", "With --task depth: steps per metre of the dataset's 16-bit depth maps [> 0] [default: 1000, millimetres]. KITTI\nhas 256 and TUM RGB-D 5000."),
        @enum_def(json_events: JsonEvents = JsonEvents::All, "Which records --json prints: all, or epoch (no per-batch step records)."),
        @arg(cloud: Option<String>, [long, value_name = "CONNECTION_ID", conflicts_with = "resume", value_parser = NonEmptyStringValueParser::new()], "Train on a connected cloud provider instead of locally: the connection id (`cc_…`, `folo cloud connections`)."),
        @arg(swarm_size: u32, [long, value_name = "N", requires = "cloud", default_value_t = 1], "Paid Colab GPU runtimes training one detector (1 to 8). Each consumes compute units.\nRequires a positive balance. --batch is per GPU."),
        @arg(hybrid: bool, [long, requires = "cloud"], "Train one shard on GPU 0 here and one on a single paid Colab GPU. Requires a fast connection."),
        @arg(offer: Option<String>, [long, value_name = "OFFER_ID", requires = "cloud", value_parser = NonEmptyStringValueParser::new()], "With --cloud: GPU offer id (`folo cloud offers CONNECTION_ID`) [default: cheapest available offer]."),
        @arg(max_hours: Option<f64>, [long, value_name = "HOURS"], "Stop training after this many hours, at the end of the last epoch that fits. The first epoch always ends.\nThe run can be resumed, and then the time counts again. With --cloud: maximum wall-clock hours before the\ncloud instance is stopped [0.25..=720] [default: 12]."),
        @arg(disk_gb: Option<u32>, [long, value_name = "GB", requires = "cloud"], "With --cloud: cloud instance disk size in GB [10..=4096] [default: sized for the dataset]."),
        @arg(max_preempt_retries: Option<u32>, [long, value_name = "N", requires = "cloud"], "With --cloud: maximum automatic spot-preemption retries [0..=20] [default: 3; 0 disables auto-resume]."),
        @arg(data_dir: Option<PathBuf>, [long, env = "FOLO_DATA_DIR"], "With --cloud: data dir holding cloud connections, datasets and runs [default: $FOLO_HOME or ~/.folo]."),
        @arg(server: Option<String>, [long, env = "FOLO_SERVER", value_name = "URL", value_parser = NonEmptyStringValueParser::new()], "With --cloud: submit the cloud run to this `folo serve` URL instead of the local data dir."),
        @arg(token: Option<String>, [long, env = "FOLO_TOKEN", hide_env_values = true, value_parser = NonEmptyStringValueParser::new()], "With --cloud: bearer token for `--server` (`folo serve --token`)."),
        @arg(tls_ca: Option<PathBuf>, [long = "tls-ca", env = "FOLO_TLS_CA", value_name = "PATH"], "With --cloud: PEM CA certificate file for an https:// `--server`."),
        @arg(explicit: Vec<String>, [skip], "The arguments given on the command line (set by `main`, so --resume can tell them from defaults)."),
    }
}

define_subcommands! {
    /// `folo weights`.
    pub enum WeightsCommand {
        Tables(WeightsTablesArgs) => "Attach or strip detector calibration tables and the COCO mark without changing tensor data.",
        List => "Published weights, whether each is downloaded, and its cache path ($FOLO_WEIGHTS_DIR or\n<FOLO_HOME or ~/.folo>/weights).",
        Pull(WeightsPullArgs) => "Download published weights from the repository's GitHub release (over HTTPS; the GitHub CLI `gh`\nonly as a fallback when that is refused) and verify their SHA-256 against the release's SHA256SUMS.",
        #[command(allow_negative_numbers = true)] Soup(Box<WeightsSoupArgs>) => "Average two or more compatible `.folo` checkpoints or weights files into one model soup.",
        Condense(WeightsCondenseArgs) => "Structurally condense a trained `.folo` detector into a lighter, faster weights file without a teacher.",
    }
    /// `folo cloud`.
    pub enum CloudCommand {
        Providers(CloudDirArgs) => "The providers FOLO can use and the values a connection to each takes (`--json`: one record per provider).",
        Connect(CloudConnectArgs) => "Connect a provider: its values are checked with it before anything is stored.",
        Connections(CloudDirArgs) => "The connections, with what their last check found (`--json`: one record per connection, zero lines when empty).",
        Check(CloudIdArgs) => "Check a connection's stored credentials again.",
        Disconnect(CloudIdArgs) => "Forget a connection (refused while it has live instances or active runs).",
        Offers(CloudOffersArgs) => "What a connection can run on now, cheapest first (`--json`: one record per offer, zero lines when empty).",
        Instances(CloudDirArgs) => "The instances FOLO launched: alive first, then those that ended in the last 7 days (`--json`: one record per instance, zero lines when empty).",
        Terminate(CloudIdArgs) => "Terminate an instance now (FOLO retries until the provider confirms); a run still using it fails.",
    }
}

define_args! {
    /// `folo weights tables`.
    #[command(group(clap::ArgGroup::new("edits").args(["rank_table", "edge_table", "coco_fit", "clear_rank_table", "clear_edge_table", "clear_coco_fit"]).required(true).multiple(true)))]
    pub struct WeightsTablesArgs {
        @pos(input: PathBuf, "Detection .folo weights or checkpoint."),
        @arg(output: PathBuf, [short = 'o', long, value_name = "PATH"], "Write the updated .folo file atomically."),
        @arg(rank_table: Option<PathBuf>, [long, value_name = "JSON", conflicts_with = "clear_rank_table"], "Attach a 25-feature or 27-feature IoU-aware DFL-Rank table."),
        @arg(edge_table: Option<PathBuf>, [long, value_name = "JSON", conflicts_with = "clear_edge_table"], "Attach a Box-Edges v1 table."),
        @flag(clear_rank_table, "Remove the embedded DFL-Rank table."),
        @flag(clear_edge_table, "Remove the embedded Box-Edges table."),
        @arg(coco_fit: bool, [long, conflicts_with = "clear_coco_fit"], "Mark a model trained on COCO, so `--preset balanced` and `accurate` use the score and edge rules fitted on COCO.\nIf a model with the 80 COCO classes was fine-tuned on other images, compare both ways on your own validation images first."),
        @flag(clear_coco_fit, "Remove the mark, also from a published model."),
        @flag(overwrite, "Replace an existing output. The input and JSON files are protected."),
    }
    /// `folo weights pull`.
    pub struct WeightsPullArgs {
        @pos(name: String, "Published name (`folo weights list`), e.g. folo-n."),
        @flag(force, "Download again even if the file is already in the cache."),
        @arg(repo: String, [long, default_value = crate::WEIGHTS_REPO], "GitHub repository (owner/name) whose release holds the weights."),
    }
    /// `folo weights soup`.
    #[command(group(clap::ArgGroup::new("soup_data").args(["recalibrate_data", "greedy_data"]).multiple(true)))]
    pub struct WeightsSoupArgs {
        @arg(inputs: Vec<PathBuf>, [value_name = "INPUT", required = true], "Two or more compatible `.folo` checkpoints or weights files (or cached published names) to average."),
        @arg(output: PathBuf, [short = 'o', long, value_name = "PATH"], "Output `.folo` weights file path (written atomically)."),
        @arg(weights: Option<Vec<f32>>, [long, value_name = "W1,W2,...", value_delimiter = ','], "Per-input positive weights, comma-separated (normalized to sum to 1.0) [default: uniform]."),
        @flag(no_ema, "Average live model tensors instead of `ema.*` tensors when inputs are checkpoints with EMA."),
        @flag(fuse_bn, "Fuse Conv+BN layers into inference form on export (otherwise preserves unfused weights).\nWith `--recalibrate-data` or `--greedy-data`, fusion runs after BatchNorm recalibration / selection\n(supporting both `folo-*` and `folo2-*`)."),
        @arg(recalibrate_data: Option<PathBuf>, [long = "recalibrate-data", value_name = "DIR"], "Opt-in SWA BatchNorm recalibration dataset: recompute exact cumulative `running_mean` / `running_var`\non clean (non-mosaic) `train` split images (YOLO, COCO or Pascal VOC folder, data.yaml, COCO .json or\nVOC .xml) right before optional `--fuse-bn`."),
        @arg(greedy_data: Option<PathBuf>, [long = "greedy-data", value_name = "DIR", conflicts_with = "weights"], "Opt-in Greedy Validation-Guided Model Soup dataset (Wortsman et al., ICML 2022): score each\ncandidate on the `val` split (YOLO, COCO or Pascal VOC folder, data.yaml, COCO .json or VOC .xml),\nsort descending by `mAP50-95`, and greedily add a candidate to an equal-weight average only when it\nstrictly improves validation `mAP50-95` (conflicts with `--weights`)."),
        @arg(top_k: Option<usize>, [long, value_name = "K", requires = "greedy_data", conflicts_with = "greedy_min_delta"], "With `--greedy-data`, average exactly the K highest-scoring candidates with equal weights (1 through the input count). Skips greedy trials."),
        @arg(greedy_min_delta: Option<f64>, [long = "greedy-min-delta", value_name = "F64", requires = "greedy_data"], "With `--greedy-data`: minimum `mAP50-95` improvement required to keep an added candidate [0..=1] [default: 0.0]."),
        @arg(half: bool, [long, requires = "greedy_data"], "With `--greedy-data`: evaluate candidates and greedy trials in `f16` on GPU (falls back to `f32` on CPU;\nBatchNorm recalibration and saved output weights always remain `f32`)."),
        @arg(format: Option<FormatArg>, [long, value_enum, requires = "soup_data"], "With `--recalibrate-data` or `--greedy-data`: format of the dataset (`auto`, `yolo`, `coco`, or `voc`) [default: auto]."),
        @arg(recalibrate_batches: Option<usize>, [long = "recalibrate-batches", value_name = "N", requires = "recalibrate_data"], "With `--recalibrate-data`: maximum clean training batches to accumulate [>= 1] [default: 64]."),
        @arg(batch: Option<u32>, [long, value_name = "N", requires = "soup_data"], "With `--recalibrate-data` or `--greedy-data`: batch size for recalibration / validation passes [>= 1] [default: 16]."),
        @arg(imgsz: Option<u32>, [long, value_name = "PX", requires = "soup_data"], "With `--recalibrate-data` or `--greedy-data`: square input size in pixels [32..=8192, multiple of 32; 64..=8192 with --recalibrate-data] [default: the model's imgsz]."),
        @arg(device: Option<String>, [long, requires = "soup_data"], "With `--recalibrate-data` or `--greedy-data`: device (`auto`, `cpu`, or `gpu:<n>`) [default: auto]."),
        @arg(workers: Option<usize>, [long, value_name = "N", requires = "soup_data"], "With `--recalibrate-data` or `--greedy-data`: data loader worker threads [default: min(cores, 16)]."),
        @arg(seed: Option<u64>, [long, value_name = "U64", requires = "recalibrate_data"], "With `--recalibrate-data`: deterministic RNG seed for shuffling recalibration batches [default: 0]."),
    }
    /// `folo weights condense`.
    #[command(group(clap::ArgGroup::new("ops").args(["sparse_k", "sparse_layers", "fdr_loops", "drop_o2o", "fuse_bn", "dtype"]).required(true).multiple(true)))]
    pub struct WeightsCondenseArgs {
        @pos(model: PathBuf, "Detection `.folo` weights or checkpoint (or cached published name) to condense."),
        @arg(output: PathBuf, [short = 'o', long, value_name = "PATH"], "Output `.folo` weights file path (written atomically)."),
        @arg(sparse_k: Option<usize>, [long = "sparse-k", value_name = "N"], "Override `SparseQueryRefiner` top-K proposals (`0` strips `SparseQueryRefiner` completely; `16..=512` reduces runtime top-K proposals without changing weights; FOLO v2 only) [0 or 16..=512]."),
        @arg(sparse_layers: Option<usize>, [long = "sparse-layers", value_name = "N"], "Keep only the first `N` `SparseQueryRefiner` decoder layers (`0..=4`, <= source; FOLO v2 only) [0..=4]."),
        @arg(fdr_loops: Option<usize>, [long = "fdr-loops", value_name = "N"], "Reduce `LoopedFdrHead` refinement iterations (`0..=8`, <= source; `0` strips `LoopedFdrHead` cleanly; FOLO v2 only) [0..=8]."),
        @flag(drop_o2o, "Drop the auxiliary `o2o` (`PeakSuppress`) head branch from a dual-head checkpoint and switch `folo.config.head` to `o2m`."),
        @flag(fuse_bn, "Fold `Conv+BN` (and FOLO v2 `WsQARepConv3x3`) training branches into compact fused inference weights."),
        @enum_opt(dtype: WeightsCondenseDtypeArg, "Target floating-point weight dtype (`f32` for recovery fine-tuning or `f16` for 50% smaller storage) [default: preserve source dtype]."),
        @flag(overwrite, "Replace an existing output file. The input model file is always protected."),
    }
    /// The data dir of a `folo cloud` command.
    pub struct CloudDirArgs {
        @arg(data_dir: Option<PathBuf>, [long, env = "FOLO_DATA_DIR"], "The data dir whose cloud state to use, as `folo serve` resolves it [default: $FOLO_HOME or ~/.folo]."),
    }
    /// `folo cloud check`, `disconnect` and `terminate`.
    pub struct CloudIdArgs {
        @pos(id: String, "The connection's id (`cc_…`), or for `terminate` the instance's (`ci_…`)."),
        @flat(dir: CloudDirArgs),
    }
    /// `folo cloud offers`.
    pub struct CloudOffersArgs {
        @pos(connection: String, "The connection's id (`cc_…`)."),
        @flag(refresh, "Ask the provider again instead of using the answer of the last minute."),
        @flat(dir: CloudDirArgs),
    }
    /// `folo cloud connect`.
    pub struct CloudConnectArgs {
        @pos(provider: String, "The provider's id (`folo cloud providers`), e.g. runpod, colab, gcp, or remote."),
        @arg(name: String, [long, default_value = "", hide_default_value = true], "The connection's name [default: the provider's name, with 2, 3, ... when taken]."),
        @arg(set: Vec<String>, [long = "set", value_name = "KEY=VALUE"], "A value that is not secret, as KEY=VALUE (repeatable), e.g. --set url=https://gpu-box.example.com:7878."),
        @arg(secret: Vec<String>, [long = "secret", value_name = "KEY=env:VAR|KEY=file:PATH|KEY=-"], "A secret, from the environment (KEY=env:VAR), a local file (KEY=file:PATH, for multi-line Google\nADC/service-account JSON), or one line of stdin (KEY=-), repeatable, e.g. --secret\napi_key=env:RUNPOD_API_KEY. Never as a value on the command line, which other processes and the shell\nhistory can read."),
        @flat(dir: CloudDirArgs),
    }
    /// `folo mcp`.
    pub struct McpArgs {
        @arg(data_dir: Option<PathBuf>, [long, env = "FOLO_DATA_DIR"], "Where FOLO writes (datasets, runs, exports) and the base of relative input paths [default: $FOLO_HOME or\n~/.folo]."),
        @arg(mock: bool, [long, conflicts_with = "server"], "Serve deterministic mock data (like `folo serve --mock`), so the whole flow works without the engine."),
        @flag(read_only, "Only expose tools that do not change state; mutating tools are hidden and rejected."),
        @flag(confine, "Only read input paths inside --data-dir (canonical paths, symlinks and junctions resolved)."),
        @arg(server: Option<String>, [long, env = "FOLO_SERVER", value_name = "URL", value_parser = NonEmptyStringValueParser::new()], "Forward every tool to a running `folo serve` at this URL (e.g. http://127.0.0.1:7878) instead of running\nthe engine in this process."),
        @arg(token: Option<String>, [long, env = "FOLO_TOKEN", hide_env_values = true, value_parser = NonEmptyStringValueParser::new()], "With --server: the token that `folo serve` was started with (`--token`), sent as `Authorization: Bearer`."),
        @arg(tls_ca: Option<PathBuf>, [long = "tls-ca", env = "FOLO_TLS_CA", value_name = "PATH", conflicts_with = "mock"], "PEM CA certificate file to trust when connecting to an https:// `folo serve` (for self-signed or private-CA\ncertificates)."),
        @arg(device: String, [long, env = "FOLO_DEVICE", default_value = "auto"], "Embedded mode: device of `predict`, `predict_batch` and `val`: auto (the GPU when one can hold the model,\nelse the CPU), cpu or gpu:<n>. Training runs use their own `device` setting."),
        @arg(tensor_cores: bool, [long, env = "FOLO_GPU_TENSOR_CORES", value_parser = BoolishValueParser::new()], "Embedded mode: ask for the GPU's tensor cores, as `folo serve --tensor-cores` does, so `train` with\n`\"amp\": true` (mixed precision) can run and f16 inference uses them (the same as FOLO_GPU_TENSOR_CORES=1).\nThey are on by default on NVIDIA GPUs that have them, such as RTX (Vulkan driver 580 or newer).\nWith --server, the `folo serve` decides."),
    }
}
