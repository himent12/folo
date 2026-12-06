//! Zero-dependency CLI argument parser for `world-game-player`.

use std::path::PathBuf;

use folo_world::{OdeSolver, Result, TimeSchedule, WorldError};

pub use crate::cli_types::{
    Backbone, DeviceChoice, DreamControl, ModelMode, ModelSize, PlannerArgs, PlannerChoice, SamplingArgs,
};
use crate::games::GAME_NAMES;

/// Arguments for the `train` subcommand.
#[derive(Debug, Clone)]
pub struct TrainArgs {
    pub game: String,
    pub mode: ModelMode,
    pub backbone: Backbone,
    pub size: ModelSize,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub episodes: usize,
    pub val_episodes: usize,
    pub episode_len: Option<usize>,
    pub context_len: usize,
    pub memory_channels: usize,
    pub patch_size: Option<usize>,
    pub continuous: Option<bool>,
    pub vae_epochs: u32,
    pub epochs: u32,
    pub batch_size: usize,
    pub lr: f64,
    pub bptt: usize,
    pub self_forcing: f32,
    pub self_forcing_steps: usize,
    pub self_forcing_warmup_epochs: u32,
    pub shortcut_weight: f32,
    pub shortcut_dt: f32,
    pub shortcut_fraction: f32,
    pub context_noise: f32,
    pub context_noise_prob: f32,
    pub value_head: bool,
    pub value_epochs: usize,
    pub value_gamma: f32,
    pub value_lambda: f32,
    pub value_lr: f64,
    pub amp: bool,
    pub device: DeviceChoice,
    pub out: PathBuf,
    pub seed: u64,
}

impl Default for TrainArgs {
    fn default() -> Self {
        Self {
            game: "pong".into(),
            mode: ModelMode::Pixel,
            backbone: Backbone::Unet,
            size: ModelSize::Nano,
            width: None,
            height: None,
            episodes: 24,
            val_episodes: 4,
            episode_len: None,
            context_len: 2,
            memory_channels: 16,
            patch_size: None,
            continuous: None,
            vae_epochs: 10,
            epochs: 20,
            batch_size: 8,
            lr: 1e-3,
            bptt: 1,
            self_forcing: 0.15,
            self_forcing_steps: 1,
            self_forcing_warmup_epochs: 0,
            shortcut_weight: 0.0,
            shortcut_dt: 0.25,
            shortcut_fraction: 0.25,
            context_noise: 0.0,
            context_noise_prob: 0.5,
            value_head: false,
            value_epochs: 12,
            value_gamma: 0.99,
            value_lambda: 0.95,
            value_lr: 3e-4,
            amp: false,
            device: DeviceChoice::Auto,
            out: PathBuf::from("runs/world-game-player"),
            seed: 42,
        }
    }
}

/// Arguments for the `play` subcommand.
#[derive(Debug, Clone)]
pub struct PlayArgs {
    pub model: PathBuf,
    pub vae: Option<PathBuf>,
    pub value_head: Option<PathBuf>,
    pub value_weight: f32,
    pub game: String,
    pub continuous: Option<bool>,
    pub planner: PlannerArgs,
    pub steps: usize,
    pub episodes: usize,
    pub seed: u64,
    pub device: DeviceChoice,
    pub sampling: SamplingArgs,
    pub out: PathBuf,
    pub html_out: Option<PathBuf>,
}

impl Default for PlayArgs {
    fn default() -> Self {
        Self {
            model: PathBuf::from("runs/world-game-player/model.folo"),
            vae: None,
            value_head: None,
            value_weight: 1.0,
            game: "pong".into(),
            continuous: None,
            planner: PlannerArgs::default(),
            steps: 64,
            episodes: 3,
            seed: 42,
            device: DeviceChoice::Auto,
            sampling: SamplingArgs::default(),
            out: PathBuf::from("runs/world-game-player"),
            html_out: None,
        }
    }
}

/// Arguments for the `dream` subcommand.
#[derive(Debug, Clone)]
pub struct DreamArgs {
    pub model: PathBuf,
    pub vae: Option<PathBuf>,
    pub value_head: Option<PathBuf>,
    pub value_weight: f32,
    pub game: String,
    pub continuous: Option<bool>,
    pub control: DreamControl,
    pub planner: PlannerArgs,
    pub steps: usize,
    pub seed: u64,
    pub device: DeviceChoice,
    pub sampling: SamplingArgs,
    pub out: PathBuf,
    pub html_out: Option<PathBuf>,
    pub sheet_out: Option<PathBuf>,
}

impl Default for DreamArgs {
    fn default() -> Self {
        Self {
            model: PathBuf::from("runs/world-game-player/model.folo"),
            vae: None,
            value_head: None,
            value_weight: 1.0,
            game: "pong".into(),
            continuous: None,
            control: DreamControl::Mpc,
            planner: PlannerArgs::default(),
            steps: 32,
            seed: 42,
            device: DeviceChoice::Auto,
            sampling: SamplingArgs::default(),
            out: PathBuf::from("runs/world-game-player"),
            html_out: None,
            sheet_out: None,
        }
    }
}

/// Arguments for the `demo` (`all-in-one`) subcommand.
#[derive(Debug, Clone)]
pub struct DemoArgs {
    pub train: TrainArgs,
    pub planner: PlannerArgs,
    pub value_weight: f32,
    pub play_steps: usize,
    pub play_episodes: usize,
    pub dream_steps: usize,
    pub dream_control: DreamControl,
    pub sampling: SamplingArgs,
}

impl Default for DemoArgs {
    fn default() -> Self {
        Self {
            train: TrainArgs::default(),
            planner: PlannerArgs::default(),
            value_weight: 1.0,
            play_steps: 48,
            play_episodes: 2,
            dream_steps: 24,
            dream_control: DreamControl::Mpc,
            sampling: SamplingArgs::default(),
        }
    }
}

/// Parsed top-level command.
#[derive(Debug, Clone)]
pub enum Command {
    Help,
    ListGames,
    Train(TrainArgs),
    Play(PlayArgs),
    Dream(DreamArgs),
    Demo(DemoArgs),
}

/// Parse CLI arguments (excluding argv[0]).
pub fn parse_args(args: &[String]) -> Result<Command> {
    if args.is_empty() {
        return Ok(Command::Help);
    }
    match args[0].as_str() {
        "-h" | "--help" | "help" => Ok(Command::Help),
        "games" | "list-games" => Ok(Command::ListGames),
        "train" => Ok(Command::Train(parse_train(&args[1..])?)),
        "play" => Ok(Command::Play(parse_play(&args[1..])?)),
        "dream" => Ok(Command::Dream(parse_dream(&args[1..])?)),
        "demo" | "all-in-one" => Ok(Command::Demo(parse_demo(&args[1..])?)),
        other => Err(WorldError::Invalid(format!(
            "unknown subcommand `{other}` (expected train, play, dream, demo, all-in-one, or games)"
        ))),
    }
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str> {
    if *i + 1 >= args.len() {
        return Err(WorldError::Invalid(format!("missing value for `{flag}`")));
    }
    *i += 1;
    Ok(args[*i].as_str())
}

fn parse_num<T: std::str::FromStr>(s: &str, flag: &str) -> Result<T> {
    s.parse::<T>().map_err(|_| WorldError::Invalid(format!("invalid value `{s}` for `{flag}`")))
}

fn parse_opt_bool(s: &str, flag: &str) -> Result<Option<bool>> {
    match s.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(None),
        "true" | "1" | "yes" => Ok(Some(true)),
        "false" | "0" | "no" => Ok(Some(false)),
        other => Err(WorldError::Invalid(format!("invalid value `{other}` for `{flag}` (auto|true|false)"))),
    }
}

fn try_parse_sampling(args: &[String], i: &mut usize, s: &mut SamplingArgs) -> Result<bool> {
    match args[*i].as_str() {
        "--solver" => {
            s.solver = match next_val(args, i, "--solver")?.to_ascii_lowercase().as_str() {
                "euler" => OdeSolver::Euler,
                "midpoint" => OdeSolver::Midpoint,
                "heun" => OdeSolver::Heun,
                other => return Err(WorldError::Invalid(format!("unknown --solver `{other}`"))),
            };
        }
        "--ode-steps" => s.ode_steps = parse_num(next_val(args, i, "--ode-steps")?, "--ode-steps")?,
        "--cfg-scale" => s.cfg_scale = parse_num(next_val(args, i, "--cfg-scale")?, "--cfg-scale")?,
        "--cfg-rescale" => s.cfg_rescale = parse_num(next_val(args, i, "--cfg-rescale")?, "--cfg-rescale")?,
        "--schedule" => {
            let v = next_val(args, i, "--schedule")?.to_ascii_lowercase();
            s.schedule = if v == "uniform" {
                TimeSchedule::Uniform
            } else if v == "cosine" {
                TimeSchedule::Cosine
            } else if let Some(rest) = v.strip_prefix("shifted:") {
                let sh = TimeSchedule::Shifted(parse_num(rest, "--schedule")?);
                sh.validate()?;
                sh
            } else {
                return Err(WorldError::Invalid(format!("unknown --schedule `{v}`")));
            };
        }
        "--deterministic-init" => s.deterministic_init = true,
        _ => return Ok(false),
    }
    Ok(true)
}

fn try_parse_planner(args: &[String], i: &mut usize, p: &mut PlannerArgs) -> Result<bool> {
    match args[*i].as_str() {
        "--planner" => p.planner = PlannerChoice::parse(next_val(args, i, "--planner")?)?,
        "--horizon" => p.horizon = Some(parse_num(next_val(args, i, "--horizon")?, "--horizon")?),
        "--branches" => p.branches = Some(parse_num(next_val(args, i, "--branches")?, "--branches")?),
        "--beam-width" => p.beam_width = Some(parse_num(next_val(args, i, "--beam-width")?, "--beam-width")?),
        "--iterations" => p.iterations = Some(parse_num(next_val(args, i, "--iterations")?, "--iterations")?),
        "--discount" => p.discount = parse_num(next_val(args, i, "--discount")?, "--discount")?,
        "--terminal-penalty" => {
            p.terminal_penalty =
                Some(parse_num(next_val(args, i, "--terminal-penalty")?, "--terminal-penalty")?);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn try_parse_train(args: &[String], i: &mut usize, cfg: &mut TrainArgs) -> Result<bool> {
    match args[*i].as_str() {
        "--game" => cfg.game = next_val(args, i, "--game")?.into(),
        "--mode" => cfg.mode = ModelMode::parse(next_val(args, i, "--mode")?)?,
        "--backbone" => cfg.backbone = Backbone::parse(next_val(args, i, "--backbone")?)?,
        "--size" => cfg.size = ModelSize::parse(next_val(args, i, "--size")?)?,
        "--width" => cfg.width = Some(parse_num(next_val(args, i, "--width")?, "--width")?),
        "--height" => cfg.height = Some(parse_num(next_val(args, i, "--height")?, "--height")?),
        "--episodes" => cfg.episodes = parse_num(next_val(args, i, "--episodes")?, "--episodes")?,
        "--val-episodes" => {
            cfg.val_episodes = parse_num(next_val(args, i, "--val-episodes")?, "--val-episodes")?
        }
        "--episode-len" => {
            cfg.episode_len = Some(parse_num(next_val(args, i, "--episode-len")?, "--episode-len")?)
        }
        "--context-len" => cfg.context_len = parse_num(next_val(args, i, "--context-len")?, "--context-len")?,
        "--memory-channels" => {
            cfg.memory_channels = parse_num(next_val(args, i, "--memory-channels")?, "--memory-channels")?;
        }
        "--patch-size" => {
            cfg.patch_size = Some(parse_num(next_val(args, i, "--patch-size")?, "--patch-size")?)
        }
        "--continuous" => {
            cfg.continuous = parse_opt_bool(next_val(args, i, "--continuous")?, "--continuous")?
        }
        "--vae-epochs" => cfg.vae_epochs = parse_num(next_val(args, i, "--vae-epochs")?, "--vae-epochs")?,
        "--epochs" => cfg.epochs = parse_num(next_val(args, i, "--epochs")?, "--epochs")?,
        "--batch-size" => cfg.batch_size = parse_num(next_val(args, i, "--batch-size")?, "--batch-size")?,
        "--lr" => cfg.lr = parse_num(next_val(args, i, "--lr")?, "--lr")?,
        "--bptt" => cfg.bptt = parse_num(next_val(args, i, "--bptt")?, "--bptt")?,
        "--self-forcing" => {
            cfg.self_forcing = parse_num(next_val(args, i, "--self-forcing")?, "--self-forcing")?
        }
        "--self-forcing-steps" => {
            cfg.self_forcing_steps =
                parse_num(next_val(args, i, "--self-forcing-steps")?, "--self-forcing-steps")?
        }
        "--self-forcing-warmup-epochs" => {
            cfg.self_forcing_warmup_epochs = parse_num(
                next_val(args, i, "--self-forcing-warmup-epochs")?,
                "--self-forcing-warmup-epochs",
            )?;
        }
        "--shortcut-weight" => {
            cfg.shortcut_weight = parse_num(next_val(args, i, "--shortcut-weight")?, "--shortcut-weight")?
        }
        "--shortcut-dt" => cfg.shortcut_dt = parse_num(next_val(args, i, "--shortcut-dt")?, "--shortcut-dt")?,
        "--shortcut-fraction" => {
            cfg.shortcut_fraction =
                parse_num(next_val(args, i, "--shortcut-fraction")?, "--shortcut-fraction")?
        }
        "--context-noise" => {
            cfg.context_noise = parse_num(next_val(args, i, "--context-noise")?, "--context-noise")?
        }
        "--context-noise-prob" => {
            cfg.context_noise_prob =
                parse_num(next_val(args, i, "--context-noise-prob")?, "--context-noise-prob")?
        }
        "--value-head" => cfg.value_head = true,
        "--value-epochs" => {
            cfg.value_epochs = parse_num(next_val(args, i, "--value-epochs")?, "--value-epochs")?
        }
        "--value-gamma" => cfg.value_gamma = parse_num(next_val(args, i, "--value-gamma")?, "--value-gamma")?,
        "--value-lambda" => {
            cfg.value_lambda = parse_num(next_val(args, i, "--value-lambda")?, "--value-lambda")?
        }
        "--value-lr" => cfg.value_lr = parse_num(next_val(args, i, "--value-lr")?, "--value-lr")?,
        "--amp" => cfg.amp = true,
        "--device" => cfg.device = DeviceChoice::parse(next_val(args, i, "--device")?)?,
        "--out" => cfg.out = PathBuf::from(next_val(args, i, "--out")?),
        "--seed" => cfg.seed = parse_num(next_val(args, i, "--seed")?, "--seed")?,
        _ => return Ok(false),
    }
    Ok(true)
}

fn parse_train(args: &[String]) -> Result<TrainArgs> {
    let mut cfg = TrainArgs::default();
    let mut i = 0;
    while i < args.len() {
        if !try_parse_train(args, &mut i, &mut cfg)? {
            return Err(WorldError::Invalid(format!("unknown train flag `{}`", args[i])));
        }
        i += 1;
    }
    Ok(cfg)
}

fn parse_play(args: &[String]) -> Result<PlayArgs> {
    let mut cfg = PlayArgs::default();
    let mut i = 0;
    while i < args.len() {
        if try_parse_sampling(args, &mut i, &mut cfg.sampling)?
            || try_parse_planner(args, &mut i, &mut cfg.planner)?
        {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--model" => cfg.model = PathBuf::from(next_val(args, &mut i, "--model")?),
            "--vae" => cfg.vae = Some(PathBuf::from(next_val(args, &mut i, "--vae")?)),
            "--value-head" => cfg.value_head = Some(PathBuf::from(next_val(args, &mut i, "--value-head")?)),
            "--value-weight" => {
                cfg.value_weight = parse_num(next_val(args, &mut i, "--value-weight")?, "--value-weight")?
            }
            "--game" => cfg.game = next_val(args, &mut i, "--game")?.into(),
            "--continuous" => {
                cfg.continuous = parse_opt_bool(next_val(args, &mut i, "--continuous")?, "--continuous")?
            }
            "--steps" => cfg.steps = parse_num(next_val(args, &mut i, "--steps")?, "--steps")?,
            "--episodes" => cfg.episodes = parse_num(next_val(args, &mut i, "--episodes")?, "--episodes")?,
            "--seed" => cfg.seed = parse_num(next_val(args, &mut i, "--seed")?, "--seed")?,
            "--device" => cfg.device = DeviceChoice::parse(next_val(args, &mut i, "--device")?)?,
            "--out" => cfg.out = PathBuf::from(next_val(args, &mut i, "--out")?),
            "--html-out" => cfg.html_out = Some(PathBuf::from(next_val(args, &mut i, "--html-out")?)),
            other => return Err(WorldError::Invalid(format!("unknown play flag `{other}`"))),
        }
        i += 1;
    }
    Ok(cfg)
}

fn parse_dream(args: &[String]) -> Result<DreamArgs> {
    let mut cfg = DreamArgs::default();
    let mut i = 0;
    while i < args.len() {
        if try_parse_sampling(args, &mut i, &mut cfg.sampling)?
            || try_parse_planner(args, &mut i, &mut cfg.planner)?
        {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--model" => cfg.model = PathBuf::from(next_val(args, &mut i, "--model")?),
            "--vae" => cfg.vae = Some(PathBuf::from(next_val(args, &mut i, "--vae")?)),
            "--value-head" => cfg.value_head = Some(PathBuf::from(next_val(args, &mut i, "--value-head")?)),
            "--value-weight" => {
                cfg.value_weight = parse_num(next_val(args, &mut i, "--value-weight")?, "--value-weight")?
            }
            "--game" => cfg.game = next_val(args, &mut i, "--game")?.into(),
            "--continuous" => {
                cfg.continuous = parse_opt_bool(next_val(args, &mut i, "--continuous")?, "--continuous")?
            }
            "--control" => cfg.control = DreamControl::parse(next_val(args, &mut i, "--control")?)?,
            "--steps" => cfg.steps = parse_num(next_val(args, &mut i, "--steps")?, "--steps")?,
            "--seed" => cfg.seed = parse_num(next_val(args, &mut i, "--seed")?, "--seed")?,
            "--device" => cfg.device = DeviceChoice::parse(next_val(args, &mut i, "--device")?)?,
            "--out" => cfg.out = PathBuf::from(next_val(args, &mut i, "--out")?),
            "--html-out" => cfg.html_out = Some(PathBuf::from(next_val(args, &mut i, "--html-out")?)),
            "--sheet-out" => cfg.sheet_out = Some(PathBuf::from(next_val(args, &mut i, "--sheet-out")?)),
            other => return Err(WorldError::Invalid(format!("unknown dream flag `{other}`"))),
        }
        i += 1;
    }
    Ok(cfg)
}

fn parse_demo(args: &[String]) -> Result<DemoArgs> {
    let mut cfg = DemoArgs::default();
    let mut i = 0;
    while i < args.len() {
        if try_parse_train(args, &mut i, &mut cfg.train)?
            || try_parse_sampling(args, &mut i, &mut cfg.sampling)?
            || try_parse_planner(args, &mut i, &mut cfg.planner)?
        {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--value-weight" => {
                cfg.value_weight = parse_num(next_val(args, &mut i, "--value-weight")?, "--value-weight")?
            }
            "--play-steps" => {
                cfg.play_steps = parse_num(next_val(args, &mut i, "--play-steps")?, "--play-steps")?
            }
            "--play-episodes" => {
                cfg.play_episodes = parse_num(next_val(args, &mut i, "--play-episodes")?, "--play-episodes")?;
            }
            "--dream-steps" => {
                cfg.dream_steps = parse_num(next_val(args, &mut i, "--dream-steps")?, "--dream-steps")?
            }
            "--dream-control" => {
                cfg.dream_control = DreamControl::parse(next_val(args, &mut i, "--dream-control")?)?;
            }
            other => return Err(WorldError::Invalid(format!("unknown demo flag `{other}`"))),
        }
        i += 1;
    }
    Ok(cfg)
}

/// Usage help text printed for `--help` or no subcommand.
pub fn usage_text() -> String {
    format!(
        "FOLO 2D & 3D Game-Playing World Model Runner (world-game-player)\n\n\
         SUBCOMMANDS:\n\
         \x20 train       Synthesize trajectories, optionally train WorldVae, train UNet/DiT world model\n\
         \x20             (ramped multi-step Self-Forcing, Shortcut distillation, Diffusion Forcing noise)\n\
         \x20             and optional DreamerV3 WorldValueHead (--value-head)\n\
         \x20 play        Closed-loop GPU MPC (with optional --value-head bootstrapping) vs Random & Oracle\n\
         \x20 dream       Pure neural imagination rollout (with optional --value-head MPC) + PNG & HTML5\n\
         \x20 demo        All-in-one pipeline: train -> play -> dream (alias: all-in-one)\n\
         \x20 games       List all 9 supported 2D & 3D games and their defaults\n\n\
         GAMES ({count}): {games}\n",
        count = GAME_NAMES.len(),
        games = GAME_NAMES.join(", "),
    )
}
