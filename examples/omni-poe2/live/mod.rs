//! Real-time PoE2 Co-Pilot & 60+ Hz Reflex inference engine (`omni-poe2 live`).
//!
//! Supports four execution modes over one shared `FoloOmniModel` (zero weight duplication in
//! `reflex`, `hybrid`, and `fast_actor` modes):
//! - **`reflex` (60–200+ Hz):** Zero-dynamics single-plan GPU [`folo_omni::OmniReflexRunner`] fusing
//!   `u8 RGB -> encoder -> neck -> detect_head + GPU candidates -> GeoSpatial RL -> OmniActorCritic`
//!   into one cached `ForwardPlans::run_many` command list and one `download_many` readback.
//! - **`hybrid` (dual-rate System-1 / System-2):** Runs `OmniReflexRunner` on `stride - 1` frames
//!   and refreshes `SpatialMemoryCell` + `FuturePyramid` via `TemporalDetectEngine` every `stride`
//!   frames.
//! - **`fast_actor` (`--fast-actor-only`):** Backwards-compatible low-latency policy mode backed by
//!   `OmniReflexRunner` when `OmniActorCritic` (or heuristic fallback) is active.
//! - **`mpc`:** Full 8-action counterfactual `BatchedOmniRolloutEngine` (lazily initialized on first
//!   MPC tick; skips speculative `TemporalDetectEngine` anticipation to eliminate redundant UNet work).

mod bench;
pub mod control;
pub mod protocol;
mod scoring;
mod session;
#[cfg(test)]
mod tests;

use std::io::{self, BufReader, BufWriter, Read, Write};

use folo_omni::{BatchedPriorMode, load_omni_actor_critic};
use folo_world::WorldValueHead;

use crate::{
    CriticPath, format_vram_stats, has_flag, init_device, load_omni_model_on_device, parse_arg,
    parse_arg_str, precision_label, resolve_critic_path, validate_known_flags, validate_subdir_name,
    work_dir_from_args,
};

use self::bench::run_benchmark_ticks;
use self::protocol::{
    LiveCommand, LiveControlResponse, LiveErrorResponse, MAX_HORIZON, MAX_SAMPLE_STEPS, read_request,
    write_json_response,
};
pub use self::session::{LiveInferParams, LiveSession, LiveSessionOptions, resize_rgb_if_needed};

const LIVE_VALUE_FLAGS: &[&str] = &[
    "--work-dir",
    "--device",
    "--out-subdir",
    "--actor-critic",
    "--value-head",
    "--mode",
    "--reflex-stride",
    "--horizon",
    "--sample-steps",
    "--benchmark-ticks",
    "--warmup",
];

const LIVE_BOOL_FLAGS: &[&str] = &[
    "--tensor-cores",
    "--f16",
    "--full-encode-prior",
    "--stdin-frames",
    "--fast-actor-only",
    "--no-imagined-rgb",
];

/// Execution mode for `omni-poe2 live`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LiveMode {
    /// Full 8-action counterfactual lookahead MPC (`BatchedOmniRolloutEngine`).
    #[default]
    Mpc,
    /// Low-latency single-pass policy mode (`--fast-actor-only`).
    FastActor,
    /// Pure 60–200+ Hz zero-dynamics single-plan GPU reflex mode (`OmniReflexRunner`).
    Reflex,
    /// Dual-rate System-1 / System-2: `OmniReflexRunner` + strided `TemporalDetectEngine` refresh.
    Hybrid,
}

impl LiveMode {
    /// Parse `--mode` CLI string (`reflex`, `hybrid`, `fast` / `fast_actor`, or `mpc`).
    pub fn parse(s: &str) -> Result<Self, Box<dyn std::error::Error>> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mpc" => Ok(Self::Mpc),
            "fast" | "fast_actor" | "fast-actor" => Ok(Self::FastActor),
            "reflex" => Ok(Self::Reflex),
            "hybrid" => Ok(Self::Hybrid),
            other => {
                Err(format!("invalid --mode `{other}` (expected `reflex`, `hybrid`, `fast`, or `mpc`)")
                    .into())
            }
        }
    }

    /// Canonical wire string for this execution mode.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mpc => "mpc",
            Self::FastActor => "fast_actor",
            Self::Reflex => "reflex",
            Self::Hybrid => "hybrid",
        }
    }
}

/// Parsed and validated CLI arguments for `omni-poe2 live`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveCliConfig {
    pub work_dir: std::path::PathBuf,
    pub device_str: String,
    pub out_subdir: String,
    pub mode: LiveMode,
    pub reflex_stride: usize,
    pub horizon: usize,
    pub sample_steps: usize,
    pub benchmark_ticks: usize,
    pub warmup_ticks: usize,
    pub tensor_cores: bool,
    pub want_f16: bool,
    pub full_encode_prior: bool,
    pub stdin_frames: bool,
    pub fast_actor_only: bool,
    pub no_imagined_rgb: bool,
}

/// Validate and parse `omni-poe2 live` CLI arguments before touching devices or files.
pub fn parse_live_cli(args: &[String]) -> Result<LiveCliConfig, Box<dyn std::error::Error>> {
    validate_known_flags(args, LIVE_VALUE_FLAGS, LIVE_BOOL_FLAGS)?;
    let work_dir = work_dir_from_args(args)?;
    let device_str = parse_arg_str(args, "--device")?.unwrap_or_else(|| "gpu".to_string());
    if device_str != "gpu" && device_str != "cpu" {
        return Err(format!("invalid --device `{device_str}` (expected `gpu` or `cpu`)").into());
    }
    let out_subdir = validate_subdir_name(
        "--out-subdir",
        &parse_arg_str(args, "--out-subdir")?.unwrap_or_else(|| "out".to_string()),
    )?;
    let fast_actor_only = has_flag(args, "--fast-actor-only");
    let mode = match parse_arg_str(args, "--mode")? {
        Some(raw) => LiveMode::parse(&raw)?,
        None if fast_actor_only => LiveMode::FastActor,
        None => LiveMode::Mpc,
    };
    let default_stride = if mode == LiveMode::Hybrid { 15usize } else { 0usize };
    let reflex_stride: usize = parse_arg(args, "--reflex-stride", default_stride)?;
    if mode == LiveMode::Hybrid && reflex_stride < 2 {
        return Err(
            format!("invalid --reflex-stride `{reflex_stride}` for `--mode hybrid` (expected >= 2)").into()
        );
    }
    let horizon: usize = parse_arg(args, "--horizon", 2usize)?;
    if !(1..=MAX_HORIZON as usize).contains(&horizon) {
        return Err(format!("invalid --horizon `{horizon}` (expected 1..={MAX_HORIZON})").into());
    }
    let sample_steps: usize = parse_arg(args, "--sample-steps", 2usize)?;
    if !(1..=MAX_SAMPLE_STEPS as usize).contains(&sample_steps) {
        return Err(
            format!("invalid --sample-steps `{sample_steps}` (expected 1..={MAX_SAMPLE_STEPS})").into()
        );
    }
    let benchmark_ticks: usize = parse_arg(args, "--benchmark-ticks", 0usize)?;
    let default_warmup = if device_str == "gpu" { 5usize } else { 0usize };
    let warmup_ticks: usize = parse_arg(args, "--warmup", default_warmup)?;
    let stdin_frames = has_flag(args, "--stdin-frames");
    if !stdin_frames && benchmark_ticks == 0 {
        return Err(
            "omni-poe2 live requires either `--stdin-frames` (binary RPC) or `--benchmark-ticks <N>` (N >= 1)"
                .into(),
        );
    }
    if stdin_frames && benchmark_ticks > 0 {
        return Err("`--stdin-frames` and `--benchmark-ticks > 0` are mutually exclusive".into());
    }
    Ok(LiveCliConfig {
        work_dir,
        device_str,
        out_subdir,
        mode,
        reflex_stride,
        horizon,
        sample_steps,
        benchmark_ticks,
        warmup_ticks,
        tensor_cores: has_flag(args, "--tensor-cores"),
        want_f16: has_flag(args, "--f16"),
        full_encode_prior: has_flag(args, "--full-encode-prior"),
        stdin_frames,
        fast_actor_only: fast_actor_only || mode == LiveMode::FastActor,
        no_imagined_rgb: has_flag(args, "--no-imagined-rgb"),
    })
}

fn is_broken_pipe_err(err: &(dyn std::error::Error + 'static)) -> bool {
    err.downcast_ref::<io::Error>().is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe)
}

/// Serve binary `FLV1` -> `FLR1` RPC frames over `(reader, writer)` until EOF or `Shutdown`.
pub fn serve_stdin_rpc<R: Read, W: Write>(
    session: &mut LiveSession,
    reader: &mut R,
    writer: &mut W,
) -> Result<u64, Box<dyn std::error::Error>> {
    let ready = session.ready_response();
    write_json_response(writer, 0, &ready, None)?;

    let mut processed = 0u64;
    loop {
        let req = match read_request(reader) {
            Ok(Some(r)) => r,
            Ok(None) => break,
            Err(e) => {
                let err_resp = LiveErrorResponse { ok: false, read_only: true, error: e.to_string() };
                let _ = write_json_response(writer, 1, &err_resp, None);
                return Err(e);
            }
        };
        match req.cmd {
            LiveCommand::Shutdown => {
                let ack = LiveControlResponse { ok: true, read_only: true, event: "shutdown".into() };
                if let Err(e) = write_json_response(writer, 0, &ack, None)
                    && !is_broken_pipe_err(e.as_ref())
                {
                    return Err(e);
                }
                break;
            }
            LiveCommand::Reset => {
                session.reset();
                let ack = LiveControlResponse { ok: true, read_only: true, event: "reset".into() };
                write_json_response(writer, 0, &ack, None)?;
            }
            LiveCommand::Infer => {
                let (tw, th) = session.resolution();
                let params = LiveInferParams {
                    want_imagined_rgb: req.want_imagined_rgb(),
                    fast_actor_only: req.fast_actor_only(),
                    reflex_only: req.reflex_only(),
                    horizon: req.horizon,
                    sample_steps: req.sample_steps,
                    hp_pct: req.hp_pct,
                    mana_pct: req.mana_pct,
                    obs_action: req.obs_action,
                    obs_flow: req.obs_flow,
                };
                match resize_rgb_if_needed(req.width, req.height, req.rgb_payload, tw, th)
                    .and_then(|img| session.infer_frame(img, params))
                {
                    Ok((tick_resp, imag_opt)) => {
                        let imag_ref = imag_opt.as_ref().map(|im| (im.width, im.height, im.data.as_slice()));
                        write_json_response(writer, 0, &tick_resp, imag_ref)?;
                        processed += 1;
                    }
                    Err(e) => {
                        let err_resp = LiveErrorResponse { ok: false, read_only: true, error: e.to_string() };
                        write_json_response(writer, 1, &err_resp, None)?;
                    }
                }
            }
        }
    }
    Ok(processed)
}

/// Entrypoint for `omni-poe2 live`.
pub fn run_live(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let cli = parse_live_cli(args)?;
    let out_dir = cli.work_dir.join(&cli.out_subdir);
    let critic_path = resolve_critic_path(args, &out_dir)?;

    let device = init_device(&cli.device_str, cli.tensor_cores)?;
    let model_path = out_dir.join("omni_poe2.folo");
    let (model, using_f16) = load_omni_model_on_device(&model_path, device, cli.want_f16, true)?;
    let (ac_opt, vh_opt) = match critic_path {
        CriticPath::ActorCritic(p) => (Some(load_omni_actor_critic(&p, device)?.0), None),
        CriticPath::ValueHead(p) => (None, Some(WorldValueHead::load_folo(&p, device)?)),
        CriticPath::None => (None, None),
    };
    let precision = precision_label(using_f16, device);
    let prior_mode = if cli.full_encode_prior {
        BatchedPriorMode::FullEncode
    } else {
        BatchedPriorMode::FuturePyramidReuse
    };

    let mut session = LiveSession::new(
        model,
        ac_opt,
        vh_opt,
        LiveSessionOptions {
            prior_mode,
            precision,
            default_mode: cli.mode,
            reflex_stride: cli.reflex_stride,
            default_horizon: cli.horizon,
            default_sample_steps: cli.sample_steps,
            default_fast_actor_only: cli.fast_actor_only,
            no_imagined_rgb: cli.no_imagined_rgb,
        },
    )?;

    let ready = session.ready_response();
    eprintln!(
        "[omni-poe2 live] ready: {} ({:.2}M @ {}x{}, {}, {}, mem={}ch, mode={}, stride={}, prior={}, h={}, steps={})",
        ready.model_arch,
        ready.model_params as f64 / 1e6,
        ready.resolution[0],
        ready.resolution[1],
        ready.precision,
        ready.rl_mode,
        ready.memory_channels,
        ready.default_mode,
        ready.reflex_stride,
        ready.prior_mode,
        ready.default_horizon,
        ready.default_sample_steps,
    );
    if let Some(vram) = format_vram_stats(device) {
        eprintln!("[omni-poe2 live] {vram}");
    }

    if cli.benchmark_ticks > 0 {
        run_benchmark_ticks(&mut session, cli.benchmark_ticks, cli.warmup_ticks, device)?;
        return Ok(());
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = BufWriter::new(stdout.lock());
    let n = serve_stdin_rpc(&mut session, &mut reader, &mut writer)?;
    eprintln!("[omni-poe2 live] shutdown cleanly after {n} live ticks.");
    Ok(())
}
