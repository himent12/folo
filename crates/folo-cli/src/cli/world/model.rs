//! `folo world` training, evaluation, benchmarking, rollout, and MPC planning argument structs.

use std::path::PathBuf;

use super::super::SplitArg;
use super::super::bounds::define_args;
use super::{WorldOptimizerArg, WorldPlannerArg, WorldPolicyArg, WorldScaleArg, WorldSolverArg};

define_args! {
    /// `folo world train`.
    pub struct WorldTrainArgs {
        @world_data,
        @arg(val: Option<PathBuf>, [long, value_name = "DIR", conflicts_with = "no_val"], "Separate validation world dataset [default: the `val` split inside `--data` if non-empty]."),
        @arg(no_val: bool, [long, conflicts_with = "val"], "Disable in-loop validation even when `--data` has a `val` split."),
        @enum_def(scale: WorldScaleArg = WorldScaleArg::FoloWorldN, "World model capacity preset (`tiny`, `folo-world-n`, `folo-world-s`, `folo-world-m`)."),
        @def(epochs: u32 = 50, "Total training epochs [1..=10000]."),
        @def(batch: usize = 16, "Training minibatch size [>= 1]."),
        @def(grad_accum: usize = 1, "Gradient accumulation micro-batches per optimizer step [>= 1]."),
        @arg(size: String, [long, value_name = "WxH", default_value = "64"], "Frame resolution as square `N` or `WxH` (`8..=1024` and divisible by 8 per side)."),
        @def(context: usize = 4, "Number of past context frames concatenated along channels [>= 1]."),
        @def(lr: f64 = 3e-4, "Peak learning rate in (0, 10)."),
        @enum_def(optimizer: WorldOptimizerArg = WorldOptimizerArg::Adamw, "Optimizer (`adamw` or `musgd`)."),
        @device, @amp,
        @flag(no_ema, "Disable `PC-PEMA` exponential moving average shadow weights."),
        @flag(reward, "Enable the auxiliary symlog reward prediction head and loss."),
        @flag(done, "Enable the auxiliary terminal (`done`) prediction head and loss."),
        @flag(grad_checkpoint, "Enable activation checkpointing across UNet blocks to reduce training memory."),
        @opt_vn(vae: PathBuf, "PATH", "Optional path to a frozen `.folo` (`world-vae`) model for latent-space world training."),
        @def(memory_channels: usize = 0, "Recurrent spatial bottleneck ConvGRU memory channels (`0` disables memory, `4`, or a multiple of scale groups `8` in 4..=512; `tiny` accepts any multiple of `4`)."),
        @def(bptt_steps: usize = 1, "Consecutive rollout steps unrolled per training batch for truncated BPTT [>= 1]."),
        @opt_f32(self_forcing, "F32", "Optional override for Self-Forcing context-replacement probability [0..=1] [default: 0.2]."),
        @arg(self_forcing_steps: usize, [long, value_name = "N", default_value_t = 1], "Number of chained detached 1-step Self-Forcing context rollouts when `--bptt-steps` is 1 [1..=context]."),
        @arg(self_forcing_ramp_epochs: u32, [long, visible_alias = "self-forcing-warmup-epochs", value_name = "N", default_value_t = 0], "Linear ramp duration in epochs after `warmup_iters` over which Self-Forcing ramps from `0` to `--self-forcing` (`0` switches immediately)."),
        @arg(shortcut_weight: f32, [long, value_name = "F32", default_value_t = 0.0], "Weight multiplying the Rectified-Flow Shortcut self-consistency distillation velocity MSE loss [>= 0] (`0` disables)."),
        @arg(shortcut_dt: f32, [long, value_name = "F32", default_value_t = 0.25], "Teacher half-step size `dt` in `(0, 0.5]` for Shortcut self-consistency distillation (`0.5` distills 1-step from 2-step; `0.25` distills 2-step from 4-step)."),
        @arg(shortcut_fraction: f32, [long, value_name = "F32", default_value_t = 0.25], "Fraction of each training batch in `(0, 1]` supervised by Shortcut self-consistency distillation when `--shortcut-weight > 0`."),
        @arg(context_noise: f32, [long, visible_alias = "context-noise-std", value_name = "F32", default_value_t = 0.0], "Diffusion Forcing independent per-context-frame zero-mean Gaussian noise std [>= 0] (`0` disables)."),
        @arg(context_noise_prob: f32, [long, value_name = "F32", default_value_t = 0.15], "Probability in `[0..=1]` of applying FlowObjective scalar `tau` context noise augmentation during training."),
        @opt_vn(terminal_oversample: usize, "N", "Optional override for terminal (`done == 1`) transition oversampling factor [1..=64] [default: 4]."),
        @world_cache,
        @flag(flip_augment, "Enable temporally consistent 50% horizontal-flip augmentation with automatically inferred action remapping."),
        @def(eval_every: u32 = 5, "Run validation every N epochs (0 disables in-loop validation)."),
        @def(eval_episodes: usize = 4, "Maximum episodes evaluated per validation pass [>= 1]."),
        @def(eval_horizon: usize = 8, "Autoregressive rollout horizon during validation [>= 1]."),
        @enum_def(solver: WorldSolverArg = WorldSolverArg::Euler, "Default ODE solver stored in weights metadata and used for validation rollouts."),
        @def(denoise_steps: usize = 4, "Default ODE denoising steps per frame stored in weights metadata and used for validation [>= 1]."),
        @arg(schedule: String, [long, value_name = "SPEC", default_value = "uniform"], "ODE flow-time schedule used for validation rollouts (`uniform`, `cosine`, or `shifted:<S>` with finite `S > 0`)."),
        @def(cfg: f32 = 1.0, "Classifier-free guidance scale for validation rollouts [>= 0] (`1.0` disables CFG; pair with `--cfg-rescale` when `--cfg != 1`)."),
        @arg(cfg_rescale: f32, [long, value_name = "F32", default_value_t = 0.0], "CFG variance-rescaling strength `phi` in `[0..=1]` for validation sampling (`0` disables; active when `--cfg != 1`)."),
        @opt_vn(resume: PathBuf, "CKPT", "Resume bit-exactly from a run folder, or from a saved `.folo` world training checkpoint in it (`weights/last.folo`)."),
        @seed,
        @opt_vn(out: PathBuf, "DIR", "Optional output run directory for saving `weights/last.folo`, `weights/best.folo`, and `folo stop` lock/marker."),
        @arg(explicit: Vec<String>, [skip], "Arguments given explicitly on the command line (populated by `main` for `--resume` compatibility checks)."),
    }
    /// `folo world eval`.
    #[command(group(clap::ArgGroup::new("source").required(true).args(["data", "env"])))]
    pub struct WorldEvalArgs {
        @world_model, @world_vae,
        @opt_vn(data: PathBuf, "DIR", "World dataset folder or `world.yaml` path to evaluate on."),
        @arg(split: Option<SplitArg>, [long, value_enum, requires = "data", conflicts_with = "env"], "With `--data`: dataset split to evaluate (`val`, `train`, or `test`) [default: val]."),
        @opt_env("Built-in environment name to evaluate on (run `folo world envs` to list all available environments)."),
        @def(horizon: usize = 8, "Autoregressive rollout horizon in steps [>= 1]."),
        @def(episodes: usize = 4, "Maximum number of episodes to evaluate [>= 1]."),
        @arg(eval_batch_size: usize, [long, value_name = "N", default_value_t = folo_world::DEFAULT_EVAL_BATCH_SIZE], "Number of episodes/windows evaluated in parallel via `BatchedRolloutEngine` [>= 1] (`1` uses single-stream `RolloutEngine`)."),
        @forecast_feedback, @world_ode_full, @device,
        @seed_u64(42, "Deterministic evaluation seed."),
    }
    /// `folo world bench`.
    pub struct WorldBenchArgs {
        @world_model,
        @arg(envs: Vec<String>, [long, value_name = "ENVS", value_delimiter = ','], "Comma-separated built-in 4-axis benchmark environments (`arena`, `breakout`, `drive`; run `folo world envs` for all built-in environments)\n[default: inferred from the model's action space]."),
        @def(horizon: u32 = 16, "Autoregressive rollout horizon in steps [>= 1]."),
        @def(episodes: u32 = 4, "Episodes evaluated per environment [>= 1]."),
        @world_ode, @cfg_f32, @device,
        @seed_u64(42, "Deterministic benchmark seed."),
    }
    /// `folo world rollout`.
    #[command(group(clap::ArgGroup::new("source").required(true).args(["data", "env"])))]
    pub struct WorldRolloutArgs {
        @world_model, @world_vae,
        @opt_env("Built-in environment name to seed the context window and ground truth (run `folo world envs` to list all available environments)."),
        @opt_vn(data: PathBuf, "DIR", "World dataset folder or `world.yaml` path to seed the context window and ground truth."),
        @arg(split: Option<SplitArg>, [long, value_enum, requires = "data", conflicts_with = "env"], "With `--data`: dataset split to read the seed episode from (`val`, `train`, or `test`) [default: val]."),
        @arg(episode: Option<usize>, [long, requires = "data", conflicts_with = "env"], "With `--data`: 0-based episode index inside the chosen split [default: 0]."),
        @arg(actions: Option<String>, [long, value_name = "SPEC", allow_hyphen_values = true], "Action sequence: comma-separated discrete indices (`1,2,3`), action names (`up,right,down`), or JSON list\n(`[0,1,2]` or `[[0.5,0.2],[-0.5,0.2]]`)."),
        @opt(steps: usize, "Number of rollout steps [>= 1] [default: length of `--actions`, or 8 when `--actions` is omitted]."),
        @arg(policy: Option<WorldPolicyArg>, [long, value_enum, requires = "env", conflicts_with = "data"], "With `--env` and no `--actions`: scripted policy generating rollout actions [default: mixed]."),
        @opt_vn(out: PathBuf, "PATH", "Optional PNG path to write a horizontal rollout filmstrip (ground-truth top row + predicted bottom row when GT is available)."),
        @forecast_feedback, @world_ode_full, @device,
        @seed_u64(0, "Deterministic rollout seed."),
    }
    /// `folo world plan`.
    pub struct WorldPlanArgs {
        @world_model, @world_vae,
        @arg(env: Option<String>, [long, value_name = "ENV", conflicts_with = "frames"], "Built-in environment name for closed-loop MPC (run `folo world envs` to list all available environments)."),
        @arg(frames: Option<PathBuf>, [long, value_name = "DIR", conflicts_with = "env"], "Directory of initial image frames (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`) to seed imagined MPC rollouts\n[default: synthetic initial frame when neither `--env` nor `--frames` is set]."),
        @enum_opt(planner: WorldPlannerArg, "MPC planning strategy (`beam`, `cem`, `mppi`, or `exhaustive`) [default: `beam` for discrete, `cem` for continuous]."),
        @def(horizon: usize = 6, "Planning lookahead horizon in macro-steps [>= 1]."),
        @opt(branches: usize, "Candidate trajectory / branch budget (`num_samples` for `cem`/`mppi`, `max_branches` for `exhaustive`,\n`continuous_branch_factor` for continuous `beam`, or discrete `beam` budget when `--beam-width` is omitted) [>= 1]."),
        @opt(beam_width: usize, "Surviving beams kept per step for `--planner beam` [>= 1] [default: 8]."),
        @opt(iterations: usize, "Optimization rounds for `cem` [default: 3] and `mppi` [default: 1] [>= 1]."),
        @opt(elites: usize, "Top elite trajectories refitted per round for `cem` [>= 1] [default: min(8, max(1, branches / 4))]."),
        @def(temperature: f64 = 1.0, "Softmax inverse-temperature for `--planner mppi` (> 0)."),
        @discount_term,
        @def(action_repeat: usize = 1, "Consecutive world-model transitions per planned macro-action [>= 1]."),
        @flag(no_warm_start, "Disable receding-horizon warm-start shifting between consecutive decisions."),
        @def(steps: usize = 16, "Maximum control steps per episode [>= 1]."),
        @def(episodes: usize = 1, "Number of episodes to run [>= 1]."),
        @flag(compare_random, "Run a matched-seed uniform random baseline alongside MPC and report both returns and `return_gain`."),
        @world_ode,
        @def(cfg: f64 = 1.0, "Classifier-free guidance scale [>= 0] (`1.0` disables CFG)."),
        @device,
        @seed_u64(0, "Deterministic master RNG seed."),
    }
}
