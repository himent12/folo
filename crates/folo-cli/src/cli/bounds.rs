//! Shared numeric validation bounds for CLI arguments, read by both runtime validation and `folo describe`.

use serde_json::{Map, Value, json};

/// Generates a `pub const fn` mapping every variant of a CLI `ValueEnum` to a value.
macro_rules! impl_enum_map {
    ($ty:ty, $doc:literal, $fn_name:ident -> $ret:ty { $($v:ident => $out:expr),+ $(,)? }) => {
        impl $ty {
            #[doc = $doc]
            pub const fn $fn_name(self) -> $ret { match self { $(Self::$v => $out,)+ } }
        }
    };
}
pub(super) use impl_enum_map;

/// Defines one or more `clap::Subcommand` enums compactly while preserving exact variant docs and attributes.
#[rustfmt::skip]
macro_rules! define_subcommands {
    ($($(#[$emeta:meta])* pub enum $name:ident { $($(#[$vmeta:meta])* $var:ident $(($ty:ty))? => $doc:literal),+ $(,)? })*) => {
        $(
            #[derive(Debug, clap::Subcommand)]
            $(#[$emeta])*
            pub enum $name { $(#[doc = $doc] $(#[$vmeta])* $var $(($ty))?,)+ }
        )*
    };
}
pub(super) use define_subcommands;

/// Defines one or more `clap::ValueEnum` enums compactly while preserving exact variant docs and attributes.
#[rustfmt::skip]
macro_rules! define_value_enums {
    ($($(#[$emeta:meta])* pub enum $name:ident $([$($extra:path),*])? { $($(#[$vmeta:meta])* $var:ident => $doc:literal),+ $(,)? })*) => {
        $(
            #[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum $(, $($extra),*)?)]
            $(#[$emeta])*
            pub enum $name { $(#[doc = $doc] $(#[$vmeta])* $var,)+ }
        )*
    };
}
pub(super) use define_value_enums;

/// Generates a server-connection `Args` struct (`BenchServerArgs`, `LabelServerArgs`) with its exact `data_dir` doc.
macro_rules! define_server_args {
    ($struct_doc:literal, $name:ident, $data_dir_doc:literal) => {
        #[doc = $struct_doc]
        #[derive(Debug, clap::Args)]
        pub struct $name {
            #[doc = $data_dir_doc]
            #[arg(long, env = "FOLO_DATA_DIR")]
            pub data_dir: Option<std::path::PathBuf>,
            /// Use the `folo serve` at this URL (e.g. http://127.0.0.1:7878) instead of the data dir.
            #[arg(long, env = "FOLO_SERVER", value_name = "URL", value_parser = clap::builder::NonEmptyStringValueParser::new())]
            pub server: Option<String>,
            /// The token that `folo serve` was started with (`--token`).
            #[arg(long, env = "FOLO_TOKEN", hide_env_values = true, value_parser = clap::builder::NonEmptyStringValueParser::new())]
            pub token: Option<String>,
            /// PEM CA certificate file to trust when connecting to an https:// `folo serve` (for self-signed or private-CA
            /// certificates).
            #[arg(long = "tls-ca", env = "FOLO_TLS_CA", value_name = "PATH")]
            pub tls_ca: Option<std::path::PathBuf>,
        }
    };
}
pub(super) use define_server_args;

/// Defines a flat `#[derive(Debug, clap::Args)]` struct with reusable `@preset` field blocks so callers keep flat
/// field access and `folo describe` keeps exact field order and help text.
#[rustfmt::skip]
macro_rules! define_args {
    ($($(#[$smeta:meta])* pub struct $name:ident { $($body:tt)* })+) => {
        $($crate::cli::bounds::define_args!(@munch [$(#[$smeta])*] $name [] $($body)*);)+
    };
    (@munch [$($smeta:tt)*] $name:ident [$($acc:tt)*]) => {
        #[derive(Debug, clap::Args)] $($smeta)* pub struct $name { $($acc)* }
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @device, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Device: `auto`, `cpu`, `gpu`, or `gpu:<n>`."] #[arg(long, default_value = "auto")] pub device: String,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @amp, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Enable mixed-precision training (`f16` autocast + `GradScaler`; requires GPU tensor cores)."] #[arg(long)] pub amp: bool,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @seed, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Master deterministic RNG seed."] #[arg(long, default_value_t = 0)] pub seed: u64,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @val_fraction, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Fraction of episodes assigned to the `val` split [0..=1]."] #[arg(long, default_value_t = 0.2)] pub val_fraction: f32,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @synth_counts, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Total episodes to generate across `train` and `val` [>= 1]."] #[arg(long, default_value_t = 32)] pub episodes: usize, #[doc = "Maximum rollout steps per episode [>= 1]."] #[arg(long, default_value_t = 32)] pub steps: u32,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @synth_policy, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Scripted policy driving episode rollouts."] #[arg(long, value_enum, default_value_t = $crate::cli::WorldPolicyArg::Mixed)] pub policy: $crate::cli::WorldPolicyArg,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @discount_term, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Per-step reward discount factor in (0, 1]."] #[arg(long, default_value_t = 0.99)] pub discount: f64, #[doc = "Non-negative penalty subtracted proportionally to predicted termination probability [>= 0]."] #[arg(long, default_value_t = 0.0)] pub terminal_penalty: f64,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @world_data, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "World dataset folder or `world.yaml` path."] #[arg(long, value_name = "DIR")] pub data: std::path::PathBuf,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @world_src_out, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Source world dataset folder or `world.yaml` path."] #[arg(long, value_name = "DIR")] pub data: std::path::PathBuf, #[doc = "Output dataset folder (must not exist or be empty)."] #[arg(long, value_name = "DIR")] pub out: std::path::PathBuf,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @world_cache, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Training episode frame cache mode (`none` or `ram`)."] #[arg(long, value_enum, default_value_t = $crate::cli::WorldCacheArg::None)] pub cache: $crate::cli::WorldCacheArg,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @world_model, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Path to a `.folo` (`TaskKind::World`) weights or checkpoint file."] #[arg(long, value_name = "PATH")] pub model: std::path::PathBuf,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @world_vae, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Path to the matching `.folo` (`world-vae`) codec (required for latent-space world models)."] #[arg(long, value_name = "PATH")] pub vae: Option<std::path::PathBuf>,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @world_ode, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "ODE solver override [default: the model's stored default solver]."] #[arg(long, value_enum)] pub solver: Option<$crate::cli::WorldSolverArg>, #[doc = "ODE denoising steps per frame override [>= 1] [default: the model's stored default]."] #[arg(long)] pub denoise_steps: Option<usize>,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @world_ode_full, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)*] @world_ode, #[doc = "ODE flow-time schedule (`uniform`, `cosine`, or `shifted:<S>` with finite `S > 0`)."] #[arg(long, value_name = "SPEC", default_value = "uniform")] pub schedule: String, @cfg_f32, #[doc = "CFG variance-rescaling strength `phi` in `[0..=1]` (`0` disables; active when `--cfg != 1`)."] #[arg(long, value_name = "F32", default_value_t = 0.0)] pub cfg_rescale: f32, $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @cfg_f32, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Classifier-free guidance scale [>= 0] (`1.0` disables CFG)."] #[arg(long, default_value_t = 1.0)] pub cfg: f32,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @seed_u64($def:expr, $doc:literal), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = $doc] #[arg(long, default_value_t = $def)] pub seed: u64,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @opt_env($doc:literal), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = $doc] #[arg(long, value_name = "ENV")] pub env: Option<String>,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @infer_runtime, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Device and precision options."] #[command(flatten)] pub runtime: InferRuntimeArgs,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @infer_preset, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Inference preset (`fast`, `balanced`, `accurate`); explicit flags override individual preset settings."] #[arg(long, value_enum, default_value_t = PresetArg::Balanced)] pub preset: PresetArg,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @infer_iou, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "NMS IoU threshold [0..=1] [default: from --preset: 0.78 with dfl-rank/dfl-loop, else 0.70]."] #[arg(long)] pub iou: Option<f32>,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @infer_fusion, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Post-NMS box fusion options."] #[command(flatten)] pub fusion: FusionArgs,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @infer_explicit, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Argument ids passed explicitly on the command line (populated by `main::parse`, not a CLI flag)."] #[arg(skip)] pub explicit: Vec<String>,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @forecast_feedback, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Use previous-frame colors to suppress small RGB fluctuations (pixel models only)."] #[arg(long, conflicts_with = "vae")] pub color_feedback: bool, #[doc = "Correct RGB forecasts from local motion and texture in up to two prior frames (pixel models only)."] #[arg(long, conflicts_with_all = ["color_feedback", "vae"])] pub motion_feedback: bool, #[doc = "Flow initialization. Antithetic uses two solves per step for a single averaged forecast."] #[arg(long, value_enum, default_value = "gaussian")] pub forecast_noise: $crate::cli::ForecastNoiseArg,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @infer_iou_rank, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "FOLO v2 IoU-head pre-NMS score fusion exponent in [0, 1) (`0` disables pre-NMS IoU fusion and keeps raw\nclass scores intact for `--score dfl-rank`; default `0.5`)."] #[arg(long, default_value_t = folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA)] pub iou_alpha: f32, #[doc = "Post-rank IoU logit calibration blend weight in [0..=1] for `--score dfl-rank` on IoU-head models\n(`sigmoid(logit(p_rank) + beta * (logit(p_iou) - logit(p_cls)))`; requires `--iou-alpha 0`; `0` disables)."] #[arg(long, default_value_t = 0.0)] pub iou_rank_blend: f32, #[doc = "Runtime JSON DFL-Rank readout table (25-feature base or 27-feature IoU-aware from `bench/fusion/train_rank.py`);\nrequires `--score dfl-rank` (and `--iou-alpha 0` on an `iou_head` model for 27-feature tables)."] #[arg(long, value_name = "FILE")] pub rank_table: Option<std::path::PathBuf>,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @infer_pyramid($c:expr, $cp:expr), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)*
            #[doc = "Refine scores and edges after matching. Trained on FOLO-n COCO v6 with\n--pyramid-sizes 576,640,832,1152 --score dfl-rank --fusion sebf --iou 0.78 --max-det 1000.\nOther settings use the same readout. No extra model passes."]
            #[arg(long, requires = "pyramid_sizes", conflicts_with_all = $c)]
            pub refine_pyramid: bool,
            #[doc = "Run the largest fourth view when the first two views suggest small objects or lack\na confident detection. Includes --refine-pyramid and runs at least three passes.\nRequires --pyramid-sizes with the largest side last. Tuned for 576,640,832,1152."]
            #[arg(long, requires = "pyramid_sizes", conflicts_with_all = $c)]
            pub adaptive_pyramid: bool,
            #[doc = "Run exactly two views. From four strictly increasing --pyramid-sizes, run the first\nand choose one more from its detections. Positions two and four are mirrored.\nIncludes --refine-pyramid. Tuned for 576,640,832,1152 on FOLO-n COCO v6."]
            #[arg(long, requires = "pyramid_sizes", conflicts_with_all = $cp)]
            pub adaptive_pair: bool,
        ] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @infer_edges($ce:expr, $ct:expr), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)*
            #[doc = "Refine up to 32 boxes after one detector pass using RGB contrast near their edges.\nKeeps scores and classes unchanged. Fitted on COCO with Nano at 640 px, SEBF and DFL-Rank.\nOverrides --preset when given."]
            #[arg(long, conflicts_with_all = $ce)]
            pub refine_edges: bool,
            #[doc = "Disable RGB edge refinement even when `--preset accurate` would otherwise enable it."]
            #[arg(long, conflicts_with = "refine_edges")]
            pub no_refine_edges: bool,
            #[doc = "With `--refine-edges`: skip RGB edge refinement for detections whose area exceeds this fraction of the\nimage area `(0, 1]` (keeps large objects untouched while refining small and medium boxes)."]
            #[arg(long, value_name = "FRAC", allow_negative_numbers = true, requires = "refine_edges")]
            pub edge_max_area_frac: Option<f32>,
            #[doc = "With `--refine-edges`: runtime JSON Box-Edges coefficient table emitted by\n`bench/fusion/train_edges.py --json` (replaces the built-in COCO table)."]
            #[arg(long, value_name = "FILE", requires = "refine_edges", conflicts_with_all = $ct)]
            pub edge_table: Option<std::path::PathBuf>,
            #[doc = "Ignore embedded rank and edge tables (also disables automatic activation under balanced/accurate presets). Explicit --rank-table and --edge-table still apply."]
            #[arg(long)]
            pub no_embedded_tables: bool,
        ] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @omni_conf_iou($cd:literal, $cdef:expr, $id:literal), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = $cd] #[arg(long, default_value_t = $cdef)] pub conf: f32, #[doc = $id] #[arg(long, default_value_t = 0.7)] pub iou: f32,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @omni_out($doc:literal), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = $doc] #[arg(long, visible_alias = "output", value_name = "PATH")] pub out: Option<std::path::PathBuf>,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @omni_seed($doc:literal), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = $doc] #[arg(long, default_value_t = 0)] pub seed: u64,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @omni_split_ep($sd:literal, $ed:literal, $conf:expr), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = $sd] #[arg(long, value_enum, requires = "dataset", conflicts_with_all = $conf)] pub split: Option<$crate::cli::SplitArg>, #[doc = $ed] #[arg(long, requires = "dataset", conflicts_with_all = $conf)] pub episode: Option<usize>,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @omni_rl_io($wd:literal, $vd:literal, $dd:literal, $od:literal), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = $wd] #[arg(long, value_name = "PATH")] pub weights: std::path::PathBuf, #[doc = $vd] #[arg(long, value_name = "PATH")] pub vae: Option<std::path::PathBuf>, #[doc = $dd] #[arg(long, visible_alias = "data", value_name = "DIR")] pub dataset: std::path::PathBuf, #[doc = $od] #[arg(long, visible_alias = "out", value_name = "PATH")] pub output: std::path::PathBuf,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @omni_io, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)*] @omni_model, @omni_vae, $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @omni_dev_tc, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)*] @device, @omni_tc, $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @omni_model, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Path to a `.folo` (`folo.task = \"omni\"`) weights or checkpoint file."] #[arg(long, value_name = "PATH")] pub model: std::path::PathBuf,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @omni_vae, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Optional frozen `WorldVae` `.folo` file (required when `--model` is a latent-space omni model; rejected for pixel models)."] #[arg(long, value_name = "PATH")] pub vae: Option<std::path::PathBuf>,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @omni_ode, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "ODE solver override (`euler`, `midpoint`, `heun`, or `unipc2`) [default: the model's stored default solver]."] #[arg(long, value_enum)] pub solver: Option<$crate::cli::WorldSolverArg>, #[doc = "ODE denoising steps per frame override [>= 1] [default: the model's stored default]."] #[arg(long, value_name = "K")] pub denoise_steps: Option<usize>,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @omni_tc, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Request hardware GPU cooperative-matrix tensor cores before initializing the GPU backend."] #[arg(long)] pub tensor_cores: bool,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @ds_from_to, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = "Format of the input."] #[arg(long, value_enum, default_value_t = $crate::cli::FormatArg::Auto)] pub from: $crate::cli::FormatArg, #[doc = "Target format [default: the input dataset's format]."] #[arg(long, value_enum)] pub to: Option<$crate::cli::TargetFormatArg>,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @opt_f32($f:ident, $vn:literal, $doc:literal), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = $doc] #[arg(long, value_name = $vn)] pub $f: Option<f32>,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @minmax($lo:ident, $hi:ident, $vn:literal, $ty:ty, $desc:literal), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = concat!("Minimum ", $desc, ".")] #[arg(long, value_name = $vn, help = concat!("Minimum ", $desc))] pub $lo: Option<$ty>, #[doc = concat!("Maximum ", $desc, ".")] #[arg(long, value_name = $vn, help = concat!("Maximum ", $desc))] pub $hi: Option<$ty>,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @flag($f:ident, $doc:literal), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = $doc] #[arg(long)] pub $f: bool,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @def($f:ident : $ty:ty = $val:expr, $doc:literal), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = $doc] #[arg(long, default_value_t = $val)] pub $f: $ty,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @opt($f:ident : $ty:ty, $doc:literal), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = $doc] #[arg(long)] pub $f: Option<$ty>,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @opt_vn($f:ident : $ty:ty, $vn:literal, $doc:literal), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = $doc] #[arg(long, value_name = $vn)] pub $f: Option<$ty>,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @enum_def($f:ident : $ty:ty = $val:expr, $doc:literal), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = $doc] #[arg(long, value_enum, default_value_t = $val)] pub $f: $ty,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @enum_opt($f:ident : $ty:ty, $doc:literal), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = $doc] #[arg(long, value_enum)] pub $f: Option<$ty>,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @arg($f:ident : $ty:ty, [$($attr:tt)*], $doc:literal), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = $doc] #[arg($($attr)*)] pub $f: $ty,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @pos($f:ident : $ty:ty, $doc:literal), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[doc = $doc] pub $f: $ty,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] @flat($f:ident : $ty:ty), $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* #[command(flatten)] pub $f: $ty,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] $(#[$fmeta:meta])* pub $f:ident : $ty:ty, $($r:tt)*) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* $(#[$fmeta])* pub $f: $ty,] $($r)*);
    };
    (@munch [$($m:tt)*] $n:ident [$($a:tt)*] $(#[$fmeta:meta])* pub $f:ident : $ty:ty) => {
        $crate::cli::bounds::define_args!(@munch [$($m)*] $n [$($a)* $(#[$fmeta])* pub $f: $ty,]);
    };
}
pub(super) use define_args;

macro_rules! cmd_table {
    ($( $cmd:literal => { $( [ $( $arg:literal ),+ $(,)? ] : $val:expr ),* $(,)? } ),* $(,)?) => {
        &[ $( $( $( ($cmd, $arg, $val), )+ )* )* ]
    };
}

/// A numeric bound value (unsigned integer or finite float) serialized without spurious `.0` on integers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BoundValue {
    /// An unsigned integer bound.
    Int(u64),
    /// A floating-point bound.
    Float(f64),
}

impl BoundValue {
    fn to_json(self) -> Value {
        match self {
            Self::Int(v) => json!(v),
            Self::Float(v) => json!(v),
        }
    }

    fn as_f64(self) -> f64 {
        match self {
            Self::Int(n) => n as f64,
            Self::Float(f) => f,
        }
    }
}

/// Validated numeric bounds for a CLI argument, shared between runtime checks and `folo describe`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NumericBounds {
    /// Lower bound, if any.
    pub min: Option<BoundValue>,
    /// Upper bound, if any.
    pub max: Option<BoundValue>,
    /// Whether `min` is inclusive (`>=`) rather than strictly exclusive (`>`).
    pub min_inclusive: bool,
    /// Whether `max` is inclusive (`<=`) rather than strictly exclusive (`<`).
    pub max_inclusive: bool,
    /// Required integer divisor, if any (e.g. `32` for network stride).
    pub multiple_of: Option<u64>,
    /// Extra discrete sentinel integer values allowed outside `[min..=max]` (e.g. `&[0]` to disable).
    pub allowed_values: &'static [u64],
}

impl NumericBounds {
    const fn new(
        min: Option<BoundValue>,
        max: Option<BoundValue>,
        min_inclusive: bool,
        max_inclusive: bool,
        multiple_of: Option<u64>,
    ) -> Self {
        Self { min, max, min_inclusive, max_inclusive, multiple_of, allowed_values: &[] }
    }

    /// Inclusive integer range `[min..=max]`.
    pub const fn int_range(min: u64, max: u64) -> Self {
        Self::new(Some(BoundValue::Int(min)), Some(BoundValue::Int(max)), true, true, None)
    }

    /// Inclusive integer range `[min..=max]` plus explicit extra allowed sentinel values (e.g. `&[0]`).
    pub const fn int_range_or(min: u64, max: u64, allowed_values: &'static [u64]) -> Self {
        Self {
            min: Some(BoundValue::Int(min)),
            max: Some(BoundValue::Int(max)),
            min_inclusive: true,
            max_inclusive: true,
            multiple_of: None,
            allowed_values,
        }
    }

    /// Lower-bounded integer `[>= min]`.
    pub const fn int_min(min: u64) -> Self {
        Self::new(Some(BoundValue::Int(min)), None, true, true, None)
    }

    /// Inclusive integer range `[min..=max]` restricted to multiples of `step`.
    pub const fn int_range_multiple(min: u64, max: u64, step: u64) -> Self {
        Self::new(Some(BoundValue::Int(min)), Some(BoundValue::Int(max)), true, true, Some(step))
    }

    /// Lower-bounded integer `[>= min]` restricted to multiples of `step`.
    pub const fn int_min_multiple(min: u64, step: u64) -> Self {
        Self::new(Some(BoundValue::Int(min)), None, true, true, Some(step))
    }

    /// Floating-point range with configurable endpoint inclusivity.
    pub const fn float_range(min: f64, min_inclusive: bool, max: f64, max_inclusive: bool) -> Self {
        Self::new(
            Some(BoundValue::Float(min)),
            Some(BoundValue::Float(max)),
            min_inclusive,
            max_inclusive,
            None,
        )
    }

    /// Lower-bounded finite float `[>= min]` or `(> min)`.
    pub const fn float_min(min: f64, min_inclusive: bool) -> Self {
        Self::new(Some(BoundValue::Float(min)), None, min_inclusive, true, None)
    }

    /// Whether an unsigned integer value satisfies these bounds.
    pub fn contains_u64(self, v: u64) -> bool {
        if self.allowed_values.contains(&v) {
            return true;
        }
        let min_ok = self.min.is_none_or(|b| match b {
            BoundValue::Int(lo) => v > lo || (self.min_inclusive && v == lo),
            BoundValue::Float(lo) if !lo.is_finite() => false,
            BoundValue::Float(lo) if lo < 0.0 => true,
            BoundValue::Float(0.0) => self.min_inclusive || v > 0,
            BoundValue::Float(lo) => {
                let f = lo.floor();
                f < u64::MAX as f64
                    && if lo == f && self.min_inclusive { v >= f as u64 } else { v > f as u64 }
            }
        });
        let max_ok = self.max.is_none_or(|b| match b {
            BoundValue::Int(hi) => v < hi || (self.max_inclusive && v == hi),
            BoundValue::Float(hi) if !hi.is_finite() || hi < 0.0 => false,
            BoundValue::Float(0.0) => self.max_inclusive && v == 0,
            BoundValue::Float(hi) => {
                let f = hi.floor();
                f >= u64::MAX as f64
                    || if hi == f && !self.max_inclusive { v < f as u64 } else { v <= f as u64 }
            }
        });
        min_ok && max_ok && self.multiple_of.is_none_or(|step| step > 0 && v.is_multiple_of(step))
    }

    /// Whether a finite floating-point value satisfies these bounds (`NaN` and infinities always fail).
    pub fn contains_f64(self, v: f64) -> bool {
        if v.is_finite()
            && v >= 0.0
            && v.fract() == 0.0
            && v <= u64::MAX as f64
            && self.allowed_values.contains(&(v as u64))
        {
            return true;
        }
        v.is_finite()
            && self.min.is_none_or(|b| {
                let lo = b.as_f64();
                lo.is_finite() && (v > lo || (self.min_inclusive && v == lo))
            })
            && self.max.is_none_or(|b| {
                let hi = b.as_f64();
                hi.is_finite() && (v < hi || (self.max_inclusive && v == hi))
            })
            && self.multiple_of.is_none_or(|step| step > 0 && (v % step as f64) == 0.0)
    }

    /// Serializes active bounds as a JSON object (`minimum`/`exclusive_minimum`, `maximum`/`exclusive_maximum`, `multiple_of`).
    pub fn to_json(self) -> Value {
        let mut map = Map::new();
        if let Some(min) = self.min {
            map.insert(
                if self.min_inclusive { "minimum" } else { "exclusive_minimum" }.into(),
                min.to_json(),
            );
        }
        if let Some(max) = self.max {
            map.insert(
                if self.max_inclusive { "maximum" } else { "exclusive_maximum" }.into(),
                max.to_json(),
            );
        }
        if let Some(step) = self.multiple_of {
            map.insert("multiple_of".into(), json!(step));
        }
        if !self.allowed_values.is_empty() {
            map.insert("allowed_values".into(), json!(self.allowed_values));
        }
        Value::Object(map)
    }
}

macro_rules! define_bounds {
    ($($name:ident = $val:expr => $doc:literal;)*) => {
        $(#[doc = $doc] pub const $name: NumericBounds = $val;)*
    };
}

/// Network stride divisor for square input sizes.
pub const IMGSZ_STRIDE: u64 = 32;
/// Maximum square input size for inference, ONNX export, quantization, and synthetic generation.
pub const INFER_IMGSZ_MAX: u32 = 8192;

define_bounds! {
    UNIT_INTERVAL = NumericBounds::float_range(0.0, true, 1.0, true) => "Unit interval `[0..=1]` (confidence thresholds, IoU thresholds, probabilities).";
    POSITIVE_INT = NumericBounds::int_min(1) => "Positive integer `[>= 1]` (batch sizes, max detections, image counts, 1-based offsets).";
    NON_NEGATIVE_INT = NumericBounds::int_min(0) => "Non-negative integer `[>= 0]` (optional counts, horizons, or intervals where `0` disables).";
    NON_NEGATIVE_FLOAT = NumericBounds::float_min(0.0, true) => "Non-negative finite float `[>= 0]`.";
    POSITIVE_FLOAT = NumericBounds::float_min(0.0, false) => "Strictly positive finite float `(> 0)` (e.g. TTA scale multipliers).";
    TILE_OVERLAP = NumericBounds::float_range(0.0, true, 1.0, false) => "Half-open unit interval `[0, 1)` (SAHI tile overlap ratio).";
    IOU_ALPHA = NumericBounds::float_range(0.0, true, 1.0, false) => "Half-open unit interval `[0, 1)` (FOLO v2 IoU-head score fusion exponent `--iou-alpha`).";
    EDGE_MAX_AREA_FRAC = NumericBounds::float_range(0.0, false, 1.0, true) => "Half-open unit interval `(0, 1]` (scale-gated Box-Edges `--edge-max-area-frac`).";
    INFER_IMGSZ = NumericBounds::int_range_multiple(IMGSZ_STRIDE, INFER_IMGSZ_MAX as u64, IMGSZ_STRIDE) => "Square input size for `predict`, `export`, and `quantize`: `32..=8192`, multiple of 32.";
    RECAL_IMGSZ = NumericBounds::int_range_multiple(64, INFER_IMGSZ_MAX as u64, IMGSZ_STRIDE) => "Square input size for `folo weights soup --recalibrate-data`: `64..=8192`, multiple of 32 (`>= 64` guarantees stride-32 feature maps are at least `2×2` so BatchNorm training has `N·H·W >= 4`).";
    VAL_IMGSZ = NumericBounds::int_min_multiple(IMGSZ_STRIDE, IMGSZ_STRIDE) => "Square input size for `val`: `>= 32`, multiple of 32.";
    TRAIN_EPOCHS = NumericBounds::int_range(1, 10_000) => "`folo train --epochs`.";
    TRAIN_AUTO_BATCH_TARGET = NumericBounds::float_range(folo_vision::train::MIN_AUTO_BATCH_UTILIZATION, true, folo_vision::train::MAX_AUTO_BATCH_UTILIZATION, true) => "`folo train --auto-batch-target`.";
    TRAIN_IMGSZ = NumericBounds::int_range_multiple(64, 4096, IMGSZ_STRIDE) => "`folo train --imgsz`.";
    TRAIN_LR0 = NumericBounds::float_range(0.0, false, 10.0, false) => "`folo train --lr0`.";
    TRAIN_LRF = NumericBounds::float_range(0.0, false, 1.0, true) => "`folo train --lrf`.";
    TRAIN_FRACTION = NumericBounds::float_range(0.0, false, 1.0, true) => "`folo train --fraction`.";
    TRAIN_SCALE = NumericBounds::float_range(0.0, true, 1.0, false) => "`folo train --scale`.";
    TRAIN_MAX_HOURS = NumericBounds::float_range(0.0, false, 8760.0, true) => "`folo train --max-hours` (with `--cloud`: [`CLOUD_MAX_HOURS`]).";
    CLOUD_MAX_HOURS = NumericBounds::float_range(0.25, true, 720.0, true) => "`folo train --cloud --max-hours`.";
    CLOUD_DISK_GB = NumericBounds::int_range(10, 4096) => "`folo train --cloud --disk-gb`.";
    CLOUD_SWARM_SIZE = NumericBounds::int_range(1, folo_api::MAX_SWARM_SIZE as u64) => "`folo train --cloud --swarm-size`.";
    CLOUD_MAX_PREEMPT_RETRIES = NumericBounds::int_range(0, folo_server::store::MAX_PREEMPT_RETRIES as u64) => "`folo train --cloud --max-preempt-retries`.";
    QUANTIZE_TAIL = NumericBounds::float_range(0.0, false, 0.5, false) => "`folo quantize --tail` (open interval `(0, 0.5)`).";
    SYNTH_IMAGES = NumericBounds::int_range(1, 1_000_000) => "`folo dataset synth --images`.";
    SYNTH_IMGSZ = NumericBounds::int_range(32, INFER_IMGSZ_MAX as u64) => "`folo dataset synth --imgsz`.";
    LABEL_BATCH = NumericBounds::int_range(1, 16) => "`folo label start --batch`.";
    LABEL_PARALLEL = NumericBounds::int_range(1, 8) => "`folo label start --parallel`.";
    LABEL_LOG = NumericBounds::int_range(0, 50) => "`folo label status --log`.";
    LABEL_LIMIT = NumericBounds::int_range(1, 1000) => "`folo label images --limit`.";
    LABEL_VIEW_SIZE = NumericBounds::int_range(256, 1568) => "`folo label view --size`.";
    LABEL_VAL_FRACTION = NumericBounds::float_range(0.0, true, 0.5, true) => "`folo label export --val-fraction`.";
    SERVE_PORT = NumericBounds::int_range(0, u16::MAX as u64) => "`folo serve --port` (`0..=65535`; `0` picks a free port).";
    DHASH_THRESHOLD = NumericBounds::int_range(0, 64) => "`folo dataset check --dhash-threshold` (64-bit Hamming distance `0..=64`).";
    BENCH_MAX_IMAGES = NumericBounds::int_range(1, 5000) => "`folo bench create --max-images` / `--images`.";
    BENCH_GENERATED_IMGSZ = NumericBounds::int_range(folo_server::bench::GENERATED_MIN_IMGSZ as u64, folo_server::bench::GENERATED_MAX_IMGSZ as u64) => "`folo bench create --generated --imgsz`.";
    BENCH_SEED = NumericBounds::int_range(0, (1u64 << 53) - 1) => "`folo bench create --seed` (exact JS safe integer limit `2^53 - 1`).";
    WORLD_VAE_DOWNSAMPLE = NumericBounds::int_range_multiple(4, 8, 4) => "`folo world vae train --downsample` (`4` or `8`).";
    WORLD_VAE_LATENT_CHANNELS = NumericBounds::int_range(1, 512) => "`folo world vae train --latent-channels` (`1..=512`).";
    WORLD_VAE_BASE_CHANNELS = NumericBounds::int_range(1, 1024) => "`folo world vae train --base-channels` (`1..=1024`).";
    WORLD_MEMORY_CHANNELS = NumericBounds::int_range(0, 512) => "`folo world train --memory-channels` (`0` or `4..=512`).";
    WORLD_TERMINAL_OVERSAMPLE = NumericBounds::int_range(1, 64) => "`folo world train --terminal-oversample` (`1..=64`).";
    WORLD_SHORTCUT_DT = NumericBounds::float_range(0.0, false, 0.5, true) => "`folo world train --shortcut-dt` (`(0, 0.5]`).";
    WORLD_SHORTCUT_FRACTION = NumericBounds::float_range(0.0, false, 1.0, true) => "`folo world train --shortcut-fraction` (`(0, 1]`).";
    JPEG_QUALITY = NumericBounds::int_range(1, 100) => "JPEG quality (`1..=100`).";
    WORLD_EPISODE_LEN = NumericBounds::int_min(2) => "`folo world import --episode-len` (`>= 2`).";
    WORLD_DISCOUNT = NumericBounds::float_range(0.0, false, 1.0, true) => "`folo world plan --discount` (`(0, 1]`).";
    OMNI_CONTEXT_LEN = NumericBounds::int_range(1, 64) => "`folo omni train --context` (`1..=64`).";
    OMNI_DFL_MARGIN = NumericBounds::int_range(0, folo_omni::MAX_DFL_MARGIN as u64) => "`folo omni train --dfl-margin` (`0..=4`).";
    OMNI_MAL_GAMMA = NumericBounds::float_range(0.0, true, 5.0, true) => "`folo omni train --mal-gamma` (`0..=5`).";
    OMNI_RARE_CLASS_OVERSAMPLE = NumericBounds::int_range(1, 16) => "`folo omni train --rare-class-oversample` (`1..=16`).";
    OMNI_RL_CRITICS = NumericBounds::int_range(1, folo_omni::rl::MAX_RL_CRITICS as u64) => "`folo omni rl-train --critics` (`1..=16`).";
    OMNI_ADAPTIVE_CROPS = NumericBounds::int_range(0, folo_omni::MAX_ADAPTIVE_CROPS as u64) => "`folo omni detect --adaptive-crops` (`0` disables, `1..=16` bounds crops per frame).";
    RL_ENV_COUNT = NumericBounds::int_range(1, 12) => "`folo rl generate --count` / `folo rl train --generate-envs` (`1..=12`).";
    RL_EPISODES_PER_ENV = NumericBounds::int_range(1, 500) => "`folo rl train --episodes-per-env` (`1..=500`).";
    RL_DYNA_ROUNDS = NumericBounds::int_range(1, 100) => "`folo rl train --dyna-rounds` (`1..=100`).";
    RL_HORIZON = NumericBounds::int_range(1, 64) => "`folo rl train --horizon` (`1..=64`).";
    RL_BATCH_SIZE = NumericBounds::int_range(1, 512) => "`folo rl train --batch-size` (`1..=512`).";
    RL_ADAPT_EPOCHS = NumericBounds::int_range(0, 100) => "`folo rl train --adapt-epochs` (`0..=100`).";
    PROFILE_WARMUP = NumericBounds::int_range(0, folo_vision::preset::MAX_PROFILE_WARMUP as u64) => "`folo profile --warmup` (`0..=100`).";
    PROFILE_REPEATS = NumericBounds::int_range(1, folo_vision::preset::MAX_PROFILE_REPEATS as u64) => "`folo profile --repeats` (`1..=500`).";
    CONDENSE_SPARSE_K = NumericBounds::int_range_or(folo_vision::model::v2::SPARSE_REFINE_MIN_K as u64, folo_vision::model::v2::SPARSE_REFINE_MAX_K as u64, &[0]) => "`folo weights condense --sparse-k` (`0` disables, or `16..=512`).";
    CONDENSE_SPARSE_K_ACTIVE = NumericBounds::int_range(folo_vision::model::v2::SPARSE_REFINE_MIN_K as u64, folo_vision::model::v2::SPARSE_REFINE_MAX_K as u64) => "`folo weights condense --sparse-k` when keeping `SparseQueryRefiner` (`16..=512`).";
    CONDENSE_SPARSE_LAYERS = NumericBounds::int_range(0, folo_vision::model::v2::SPARSE_REFINE_MAX_LAYERS as u64) => "`folo weights condense --sparse-layers` (`0..=4`).";
    CONDENSE_FDR_LOOPS = NumericBounds::int_range(0, folo_vision::condense::MAX_FDR_LOOPS as u64) => "`folo weights condense --fdr-loops` (`0..=8`).";
}

/// Parses the `WxH` of `--stdin-rgb24` and `folo export --frame`, bounding each side to `1..=8192` before allocation.
pub fn rgb24_size(spec: &str) -> Result<[u32; 2], &'static str> {
    const USAGE: &str = "expected WxH with each side in 1..=8192 (e.g. 1920x1080)";
    let (w, h) = spec.split_once(['x', 'X']).ok_or(USAGE)?;
    let side = |s: &str| s.parse::<u32>().ok().filter(|n| (1..=8192).contains(n)).ok_or(USAGE);
    Ok([side(w)?, side(h)?])
}

/// Validated numeric bounds for CLI arguments, keyed by `(command_path, arg_id)`.
pub const ARG_BOUNDS: &[(&str, &str, NumericBounds)] = cmd_table! {
    "folo serve" => { ["port"]: SERVE_PORT },
    "folo train" => {
        ["epochs"]: TRAIN_EPOCHS, ["auto_batch_target"]: TRAIN_AUTO_BATCH_TARGET, ["imgsz"]: TRAIN_IMGSZ,
        ["lr0"]: TRAIN_LR0, ["lrf"]: TRAIN_LRF, ["scale"]: TRAIN_SCALE,
        ["fraction"]: TRAIN_FRACTION,
        ["warmup_epochs", "hsv", "translate"]: NON_NEGATIVE_FLOAT,
        ["min_depth", "max_depth", "depth_scale"]: POSITIVE_FLOAT,
        ["mosaic", "mixup", "fliplr", "auto_cls_weights"]: UNIT_INTERVAL,
        ["max_hours"]: TRAIN_MAX_HOURS, ["disk_gb"]: CLOUD_DISK_GB,
        ["swarm_size"]: CLOUD_SWARM_SIZE, ["max_preempt_retries"]: CLOUD_MAX_PREEMPT_RETRIES,
    },
    "folo val" => {
        ["batch", "max_det", "worst"]: POSITIVE_INT, ["imgsz"]: VAL_IMGSZ, ["paired_imgsz","pyramid_sizes"]: INFER_IMGSZ,
        ["conf", "iou", "fusion_iou", "iou_rank_blend", "diag_conf", "diag_tp_iou", "diag_bg_iou"]: UNIT_INTERVAL,
        ["iou_alpha"]: IOU_ALPHA,
        ["edge_max_area_frac"]: EDGE_MAX_AREA_FRAC, ["depth_scale"]: POSITIVE_FLOAT,
    },
    "folo predict" => {
        ["conf", "iou", "fusion_iou", "iou_rank_blend", "track_high_thresh", "track_low_thresh", "track_new_thresh", "track_match_iou"]: UNIT_INTERVAL,
        ["iou_alpha"]: IOU_ALPHA,
        ["edge_max_area_frac"]: EDGE_MAX_AREA_FRAC,
        ["batch", "max_det", "tile", "tile_batch", "track_min_hits", "vid_stride", "max_frames"]: POSITIVE_INT,
        ["imgsz", "paired_imgsz", "pyramid_sizes"]: INFER_IMGSZ, ["tile_overlap"]: TILE_OVERLAP,
        ["tta_scales", "budget_ms", "depth_scale"]: POSITIVE_FLOAT,
    },
    "folo profile" => {
        ["budget_ms"]: POSITIVE_FLOAT, ["imgsz"]: INFER_IMGSZ, ["conf"]: UNIT_INTERVAL,
        ["max_det"]: POSITIVE_INT, ["warmup"]: PROFILE_WARMUP, ["repeats"]: PROFILE_REPEATS,
    },
    "folo export" => { ["imgsz"]: INFER_IMGSZ, ["batch", "max_det"]: POSITIVE_INT },
    "folo quantize" => {
        ["images", "batch"]: POSITIVE_INT, ["tail"]: QUANTIZE_TAIL, ["imgsz"]: INFER_IMGSZ,
        ["max_f32_macs"]: UNIT_INTERVAL,
    },
    "folo weights soup" => {
        ["recalibrate_batches", "batch", "top_k"]: POSITIVE_INT,
        ["imgsz"]: INFER_IMGSZ,
        ["greedy_min_delta"]: UNIT_INTERVAL,
    },
    "folo weights condense" => {
        ["sparse_k"]: CONDENSE_SPARSE_K,
        ["sparse_layers"]: CONDENSE_SPARSE_LAYERS,
        ["fdr_loops"]: CONDENSE_FDR_LOOPS,
    },
    "folo dataset check" => { ["dhash_threshold"]: DHASH_THRESHOLD },
    "folo dataset synth" => { ["images"]: SYNTH_IMAGES, ["imgsz"]: SYNTH_IMGSZ, ["val_frac"]: UNIT_INTERVAL },
    "folo dataset split" => { ["val", "test"]: UNIT_INTERVAL },
    "folo dataset merge" => { ["val", "test"]: UNIT_INTERVAL },
    "folo dataset filter" => {
        ["min_box_area", "max_box_area"]: UNIT_INTERVAL,
        ["min_box_width", "max_box_width", "min_box_height", "max_box_height"]: NON_NEGATIVE_FLOAT,
        ["min_image_width", "max_image_width", "min_image_height", "max_image_height"]: POSITIVE_INT,
    },
    "folo label start" => { ["batch"]: LABEL_BATCH, ["parallel"]: LABEL_PARALLEL },
    "folo label status" => { ["log"]: LABEL_LOG },
    "folo label images" => { ["limit"]: LABEL_LIMIT },
    "folo label view" => { ["size"]: LABEL_VIEW_SIZE, ["from"]: POSITIVE_INT },
    "folo label set" => { ["remove"]: POSITIVE_INT },
    "folo label export" => { ["val_fraction"]: LABEL_VAL_FRACTION },
    "folo bench create" => {
        ["images", "max_images"]: BENCH_MAX_IMAGES, ["imgsz"]: BENCH_GENERATED_IMGSZ, ["seed"]: BENCH_SEED,
    },
    "folo bench run" => { ["max_images"]: POSITIVE_INT },
    "folo world synth" => { ["episodes", "steps"]: POSITIVE_INT, ["val_fraction"]: UNIT_INTERVAL },
    "folo world pack" => { ["jpeg_quality"]: JPEG_QUALITY },
    "folo world split" => { ["val_fraction", "test_fraction"]: UNIT_INTERVAL },
    "folo world import" => { ["fps"]: POSITIVE_FLOAT, ["val_fraction"]: UNIT_INTERVAL, ["episode_len"]: WORLD_EPISODE_LEN },
    "folo world vae train" => {
        ["downsample"]: WORLD_VAE_DOWNSAMPLE, ["latent_channels"]: WORLD_VAE_LATENT_CHANNELS,
        ["base_channels"]: WORLD_VAE_BASE_CHANNELS, ["groups", "batch"]: POSITIVE_INT,
        ["epochs"]: TRAIN_EPOCHS, ["lr"]: TRAIN_LR0,
    },
    "folo world train" => {
        ["epochs"]: TRAIN_EPOCHS, ["lr"]: TRAIN_LR0, ["memory_channels"]: WORLD_MEMORY_CHANNELS,
        ["batch", "grad_accum", "context", "bptt_steps", "self_forcing_steps", "eval_episodes", "eval_horizon", "denoise_steps"]: POSITIVE_INT,
        ["self_forcing", "context_noise_prob", "cfg_rescale"]: UNIT_INTERVAL,
        ["shortcut_weight", "context_noise", "cfg"]: NON_NEGATIVE_FLOAT,
        ["shortcut_dt"]: WORLD_SHORTCUT_DT, ["shortcut_fraction"]: WORLD_SHORTCUT_FRACTION,
        ["terminal_oversample"]: WORLD_TERMINAL_OVERSAMPLE,
    },
    "folo world eval" => {
        ["horizon", "episodes", "eval_batch_size", "denoise_steps"]: POSITIVE_INT,
        ["cfg"]: NON_NEGATIVE_FLOAT, ["cfg_rescale"]: UNIT_INTERVAL,
    },
    "folo world bench" => { ["horizon", "episodes", "denoise_steps"]: POSITIVE_INT, ["cfg"]: NON_NEGATIVE_FLOAT },
    "folo world rollout" => { ["steps", "denoise_steps"]: POSITIVE_INT, ["cfg"]: NON_NEGATIVE_FLOAT, ["cfg_rescale"]: UNIT_INTERVAL },
    "folo world plan" => {
        ["horizon", "branches", "beam_width", "iterations", "elites", "action_repeat", "steps", "episodes", "denoise_steps"]: POSITIVE_INT,
        ["temperature"]: POSITIVE_FLOAT, ["discount"]: WORLD_DISCOUNT, ["terminal_penalty", "cfg"]: NON_NEGATIVE_FLOAT,
    },
    "folo omni synth" => { ["episodes", "steps"]: POSITIVE_INT, ["val_fraction"]: UNIT_INTERVAL },
    "folo omni train" => {
        ["epochs"]: TRAIN_EPOCHS, ["steps", "batch", "aux_vision_every"]: POSITIVE_INT, ["lr"]: TRAIN_LR0,
        ["context"]: OMNI_CONTEXT_LEN, ["memory_channels"]: WORLD_MEMORY_CHANNELS,
        ["dfl_margin"]: OMNI_DFL_MARGIN, ["mal_gamma"]: OMNI_MAL_GAMMA,
        ["rare_class_oversample"]: OMNI_RARE_CLASS_OVERSAMPLE,
        ["subcell_weight", "stal_min_px", "min_box_size", "vfl_gamma", "qfl_beta", "iou_loss_weight", "motion_flow_weight", "laplacian_flow_weight", "flow_straightness_weight", "jepa_cosine_weight"]: NON_NEGATIVE_FLOAT,
        ["box_nwd_weight", "tal_nwd_weight", "prior_grad_scale", "small_entity_knockout_prob", "context_corrupt_prob"]: UNIT_INTERVAL,
        ["freeze_encoder_epochs", "val_every"]: NON_NEGATIVE_INT,
        ["vfl_alpha", "encoder_lr_scale", "dynamics_lr_scale", "aux_vision_weight"]: POSITIVE_FLOAT,
    },
    "folo omni rl-train" => {
        ["iterations", "batch_size", "horizon", "steps", "hidden_dim"]: POSITIVE_INT,
        ["gamma", "lambda"]: UNIT_INTERVAL, ["actor_lr", "critic_lr"]: TRAIN_LR0,
        ["offline_critic_weight", "bc_weight", "relation_weight"]: NON_NEGATIVE_FLOAT,
        ["critics"]: OMNI_RL_CRITICS, ["simnorm_groups"]: NON_NEGATIVE_INT,
    },
    "folo omni detect" => {
        ["max_frames", "max_det"]: POSITIVE_INT,
        ["anticipate", "track_buffer"]: NON_NEGATIVE_INT,
        ["adaptive_crops", "crop_track_crops"]: OMNI_ADAPTIVE_CROPS,
        ["conf", "iou", "crop_conf"]: UNIT_INTERVAL,
    },
    "folo omni diagnose" => {
        ["conf", "nms_conf", "iou", "iou_alpha", "nwd_weight"]: UNIT_INTERVAL,
        ["max_det", "batch", "max_images"]: POSITIVE_INT,
        ["center_radius", "stal_min_px", "min_box_size"]: NON_NEGATIVE_FLOAT,
        ["nwd_scale"]: POSITIVE_FLOAT,
    },
    "folo omni rollout" => { ["horizon", "denoise_steps"]: POSITIVE_INT, ["cfg"]: NON_NEGATIVE_FLOAT, ["conf", "iou"]: UNIT_INTERVAL },
    "folo omni plan" => {
        ["horizon", "samples", "beam_width", "iterations", "elites", "steps", "denoise_steps"]: POSITIVE_INT,
        ["discount"]: WORLD_DISCOUNT, ["terminal_penalty", "policy_prior_weight"]: NON_NEGATIVE_FLOAT,
        ["policy_prior_fraction", "conf", "iou"]: UNIT_INTERVAL,
    },
    "folo omni bench" => {
        ["episodes", "horizon", "denoise_steps"]: POSITIVE_INT,
        ["counterfactual_pairs", "mpc_episodes"]: NON_NEGATIVE_INT, ["conf", "iou"]: UNIT_INTERVAL,
    },
    "folo omni readiness" => {
        ["episodes", "denoise_steps"]: POSITIVE_INT, ["conf", "iou"]: UNIT_INTERVAL,
    },
    "folo rl generate" => { ["count"]: RL_ENV_COUNT },
    "folo rl train" => {
        ["generate_envs"]: RL_ENV_COUNT,
        ["iterations"]: TRAIN_EPOCHS,
        ["episodes_per_env"]: RL_EPISODES_PER_ENV,
        ["dyna_rounds"]: RL_DYNA_ROUNDS,
        ["horizon"]: RL_HORIZON,
        ["batch_size"]: RL_BATCH_SIZE,
        ["adapt_epochs"]: RL_ADAPT_EPOCHS,
    },
};

/// Looks up the validated numeric bounds for `(cmd_path, arg_id)`, if any.
pub fn for_arg(cmd_path: &str, arg_id: &str) -> Option<NumericBounds> {
    ARG_BOUNDS.iter().find(|&&(p, a, _)| p == cmd_path && a == arg_id).map(|&(_, _, b)| b)
}

/// Peer arguments unconditionally required whenever an argument is supplied, keyed by `(command_path, arg_id)`.
pub const ARG_REQUIRES: &[(&str, &str, &[&str])] = cmd_table! {
    "folo serve" => { ["tls_cert"]: &["tls_key"], ["tls_key"]: &["tls_cert"] },
    "folo val" => {
        ["refine_pyramid", "adaptive_pyramid", "adaptive_pair"]: &["pyramid_sizes"],
        ["edge_max_area_frac", "edge_table"]: &["refine_edges"],
    },
    "folo predict" => {
        ["refine_pyramid", "adaptive_pyramid", "adaptive_pair"]: &["pyramid_sizes"],
        ["edge_max_area_frac", "edge_table"]: &["refine_edges"],
        ["tile_overlap", "no_tile_full_image", "tile_batch", "tile_merge"]: &["tile"],
        ["tta_scales", "no_tta_hflip"]: &["tta"],
        ["track_high_thresh", "track_low_thresh", "track_new_thresh", "track_match_iou", "track_buffer", "track_min_hits", "track_class_agnostic"]: &["track"],
        ["reset_tags"]: &["stdin_rgb24"],
        ["save_txt", "save_crop", "save_maps"]: &["save"],
        ["save_conf"]: &["save_txt"], ["depth_scale"]: &["save_maps"],
    },
    "folo bench create" => { ["images", "classes", "imgsz", "vary_aspect"]: &["generated"] },
    "folo bench compare" => { ["min_delta"]: &["fail_on_regression"] },
    "folo train" => { ["offer", "disk_gb", "swarm_size", "hybrid", "max_preempt_retries"]: &["cloud"] },
    "folo weights soup" => {
        ["recalibrate_batches", "seed"]: &["recalibrate_data"],
        ["greedy_min_delta", "half", "top_k"]: &["greedy_data"],
    },
    "folo world import" => { ["chunk_overlap"]: &["episode_len"] },
    "folo world eval" => { ["split"]: &["data"] },
    "folo world rollout" => { ["split", "episode"]: &["data"], ["policy"]: &["env"] },
    "folo omni train" => { ["aux_vision_every", "aux_vision_weight"]: &["aux_vision"] },
    "folo omni detect" => { ["split", "episode"]: &["dataset"], ["reset_tags"]: &["stdin_rgb24"], ["track_buffer"]: &["track"] },
    "folo omni rollout" => { ["split", "episode"]: &["dataset"], ["policy"]: &["env"] },
    "folo rl train" => { ["agent_model", "effort", "fast", "generate_envs", "goal", "spread"]: &["agent"] },
};

/// Peer arguments required when an argument is passed explicitly on the command line (enforced at
/// runtime rather than solely by clap `requires`, e.g. env-backed flags or peers of a defaulted flag).
pub const ARG_CLI_REQUIRES: &[(&str, &str, &[&str])] = cmd_table! {
    "folo train" => { ["data_dir", "server", "token", "tls_ca"]: &["cloud"] },
    "folo omni detect" => {
        ["crop_size", "crop_model", "crop_classes", "crop_conf", "crop_track_crops"]: &["adaptive_crops"],
        ["crop_vae"]: &["adaptive_crops", "crop_model"],
    },
};

/// Disjunctive peer arguments where at least one peer must be supplied whenever an argument is passed,
/// keyed by `(command_path, arg_id)`.
pub const ARG_REQUIRES_ANY: &[(&str, &str, &[&str])] = cmd_table! {
    "folo weights soup" => {
        ["format", "batch", "imgsz", "device", "workers"]: &["recalibrate_data", "greedy_data"],
    },
};

/// `--max-det` of `folo export` without the flag, which is optional so that models without objects can refuse it.
pub const EXPORT_MAX_DET: usize = 300;

/// Effective defaults for conditional `Option<T>` arguments that cannot carry clap `default_value_t`.
pub const ARG_EFFECTIVE_DEFAULTS: &[(&str, &str, &str)] = cmd_table! {
    "folo train" => {
        ["auto_batch_target"]: "0.80", ["swarm_size"]: "1", ["max_preempt_retries"]: "3",
        ["min_depth"]: "0.1", ["max_depth"]: "10", ["depth_scale"]: "1000",
    },
    "folo weights soup" => {
        ["format"]: "auto", ["recalibrate_batches"]: "64", ["batch"]: "16", ["device"]: "auto", ["seed"]: "0",
        ["greedy_min_delta"]: "0.0",
    },
    "folo val" => { ["fusion_iou"]: "0.75", ["depth_scale"]: "1000" },
    "folo predict" => { ["fusion_iou"]: "0.75", ["depth_scale"]: "1000" },
    "folo profile" => { ["max_det"]: "300" },
    "folo export" => { ["max_det"]: "300" },
    "folo bench compare" => { ["min_delta"]: "0.0" },
    "folo world train" => { ["self_forcing"]: "0.2", ["terminal_oversample"]: "4" },
    "folo world eval" => { ["split"]: "val" },
    "folo world rollout" => { ["split"]: "val", ["episode"]: "0", ["policy"]: "mixed" },
    "folo omni train" => { ["aux_vision_every"]: "4", ["aux_vision_weight"]: "1.0" },
    "folo omni rl-train" => { ["hidden_dim"]: "256", ["critics"]: "2" },
    "folo omni detect" => { ["split"]: "val", ["episode"]: "0", ["track_buffer"]: "30", ["crop_size"]: "480" },
    "folo omni rollout" => { ["split"]: "val", ["episode"]: "0", ["policy"]: "mixed" },
    "folo rl train" => { ["generate_envs"]: "4", ["spread"]: "curriculum" },
};

/// Looks up the peer argument ids required whenever `(cmd_path, arg_id)` is supplied on the command line.
pub fn required_args(cmd_path: &str, arg_id: &str) -> &'static [&'static str] {
    ARG_REQUIRES
        .iter()
        .chain(ARG_CLI_REQUIRES.iter())
        .find(|&&(p, a, _)| p == cmd_path && a == arg_id)
        .map_or(&[], |&(_, _, reqs)| reqs)
}

/// Looks up the disjunctive peer argument ids (at least one required) for `(cmd_path, arg_id)`.
pub fn required_any_args(cmd_path: &str, arg_id: &str) -> &'static [&'static str] {
    ARG_REQUIRES_ANY.iter().find(|&&(p, a, _)| p == cmd_path && a == arg_id).map_or(&[], |&(_, _, reqs)| reqs)
}

/// Looks up the effective default value for a conditional argument, if one is declared.
pub fn effective_default(cmd_path: &str, arg_id: &str) -> Option<&'static str> {
    ARG_EFFECTIVE_DEFAULTS.iter().find(|&&(p, a, _)| p == cmd_path && a == arg_id).map(|&(_, _, val)| val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_defaults_match_engine_constants() {
        for cmd in ["folo val", "folo predict"] {
            let s = effective_default(cmd, "fusion_iou").expect("fusion_iou default");
            let parsed: f32 = s.parse().expect("f32");
            assert!((parsed - folo_vision::fusion::FUSION_IOU).abs() < 1e-6, "{cmd}: {s}");
        }
        let export = EXPORT_MAX_DET.to_string();
        assert_eq!(effective_default("folo export", "max_det"), Some(export.as_str()));
        assert_eq!(effective_default("folo profile", "max_det"), Some("300"));
    }

    #[test]
    fn contains_f64_handles_inclusive_exclusive_nonfinite_and_multiple_of() {
        for &(b, ok, bad) in &[
            (
                UNIT_INTERVAL,
                &[0.0, 0.5, 1.0][..],
                &[-0.001, 1.001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY][..],
            ),
            (QUANTIZE_TAIL, &[1e-4], &[0.0, 0.5, f64::NAN]),
            (TRAIN_LR0, &[0.01], &[0.0, 10.0]),
            (TRAIN_LRF, &[1.0], &[0.0]),
            (TRAIN_SCALE, &[0.0], &[1.0]),
            (NON_NEGATIVE_FLOAT, &[0.0, 100.0], &[-1e-9, f64::INFINITY, f64::NAN]),
            (INFER_IMGSZ, &[32.0, 640.0], &[33.0, 32.5]),
            (NumericBounds::int_min_multiple(1, 0), &[], &[32.0]),
        ] {
            assert!(
                ok.iter().all(|&v| b.contains_f64(v)) && bad.iter().all(|&v| !b.contains_f64(v)),
                "{b:?}"
            );
        }
    }

    #[test]
    fn contains_u64_enforces_int_float_and_multiple_of_bounds() {
        for &(b, ok, bad) in &[
            (POSITIVE_INT, &[1u64][..], &[0u64][..]),
            (INFER_IMGSZ, &[32, 8192], &[0, 33, 8224]),
            (RECAL_IMGSZ, &[64, 8192], &[0, 32, 65, 8224]),
            (NumericBounds::int_min_multiple(1, 0), &[], &[32]),
            (BENCH_SEED, &[0, (1u64 << 53) - 1], &[1u64 << 53]),
            (UNIT_INTERVAL, &[0, 1], &[2, 42]),
            (QUANTIZE_TAIL, &[], &[0, 1]),
            (TRAIN_SCALE, &[0], &[1]),
            (TRAIN_LR0, &[1, 9], &[0, 10]),
            (CONDENSE_SPARSE_K, &[0, 16, 512], &[1, 15, 513]),
            (NumericBounds::float_range(f64::NAN, true, 1.0, true), &[], &[0]),
        ] {
            assert!(
                ok.iter().all(|&v| b.contains_u64(v)) && bad.iter().all(|&v| !b.contains_u64(v)),
                "{b:?}"
            );
        }
    }

    #[test]
    fn to_json_serializes_active_keys_only() {
        for (b, want) in [
            (UNIT_INTERVAL, json!({ "minimum": 0.0, "maximum": 1.0 })),
            (POSITIVE_INT, json!({ "minimum": 1 })),
            (INFER_IMGSZ, json!({ "minimum": 32, "maximum": 8192, "multiple_of": 32 })),
            (VAL_IMGSZ, json!({ "minimum": 32, "multiple_of": 32 })),
            (TRAIN_LR0, json!({ "exclusive_minimum": 0.0, "exclusive_maximum": 10.0 })),
            (TRAIN_LRF, json!({ "exclusive_minimum": 0.0, "maximum": 1.0 })),
            (TRAIN_SCALE, json!({ "minimum": 0.0, "exclusive_maximum": 1.0 })),
            (CONDENSE_SPARSE_K, json!({ "minimum": 16, "maximum": 512, "allowed_values": [0] })),
        ] {
            assert_eq!(b.to_json(), want);
        }
    }
}
