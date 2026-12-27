//! `folo world rollout`: autoregressive world-model rollout with optional horizontal PNG filmstrip output.

use std::io::Cursor;
use std::path::Path;
use std::time::Instant;

use folo_api::json;
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EnvConfig, Policy, ResizeMode, ScriptedPolicy, create_env, psnr,
    resize_frame,
};
use folo_data::{Image, Rng, Split, mix_seed};
use folo_world::{OdeSolver, RolloutEngine, SampleConfig, WorldActionConfig, WorldModel, WorldWeightsMeta};
use image::{ImageFormat, Rgb, RgbImage};
use serde::Serialize;
use serde_json::json;

use crate::bench::{io_err, rt_err};
use crate::cli::{ForecastNoiseArg, SplitArg, WorldPolicyArg, WorldRolloutArgs, WorldSolverArg, bounds};
use crate::output::{CliError, ExitCode, Out};
use crate::output_file::OutputFile;

use super::{
    check_action_space_compat_raw, check_non_empty_path, check_non_neg_f32, check_pos, check_unit_f32,
    device_label, ensure_parent_dir, extract_transition_action, format_schedule, invalid_config,
    load_vae_for_world_model, load_world_model, normalize_zero, open_world_dataset, open_world_episode,
    parse_schedule, probe_env_action_space, resolve_world_device, solver_name, validate_env_name,
    world_data_error, world_error,
};

const DEFAULT_ROLLOUT_STEPS: usize = 8;

/// Validate that every `(flag, value)` pair is at least `1`.
pub(crate) fn check_pos_all(pairs: &[(&str, usize)]) -> Result<(), CliError> {
    for &(flag, val) in pairs {
        check_pos(flag, val as u64)?;
    }
    Ok(())
}

/// Validate that every present `(flag, Some(value))` pair is at least `1`.
pub(crate) fn check_pos_opt(pairs: &[(&str, Option<usize>)]) -> Result<(), CliError> {
    for &(flag, opt) in pairs {
        if let Some(v) = opt {
            check_pos(flag, v as u64)?;
        }
    }
    Ok(())
}

/// Validate that every `(flag, value)` pair is finite and in `0..=1`.
pub(crate) fn check_unit_all(pairs: &[(&str, f32)]) -> Result<(), CliError> {
    for &(flag, val) in pairs {
        check_unit_f32(flag, val)?;
    }
    Ok(())
}

/// Validate that every `(flag, value)` pair is finite and non-negative.
pub(crate) fn check_non_neg_all(pairs: &[(&str, f32)]) -> Result<(), CliError> {
    for &(flag, val) in pairs {
        check_non_neg_f32(flag, val)?;
    }
    Ok(())
}

/// Validate that every present `(flag, Some(path))` pair is non-empty.
pub(crate) fn check_opt_paths(pairs: &[(&str, Option<&Path>)]) -> Result<(), CliError> {
    for &(flag, opt) in pairs {
        if let Some(p) = opt {
            check_non_empty_path(flag, p)?;
        }
    }
    Ok(())
}

/// Dispatch a block over either a pixel-space `FlowWorldModel` or a VAE-wrapped `LatentFlowWorldModel`.
macro_rules! with_world_model {
    ($cmd:expr, $model:expr, $vae:expr, |$m:ident| $body:expr) => {
        match $vae {
            Some(vae) => {
                let $m = folo_world::LatentFlowWorldModel::new($model, vae)
                    .map_err(|e| crate::world::world_error($cmd, e))?;
                $body
            }
            None => {
                let $m = $model;
                $body
            }
        }
    };
}
pub(crate) use with_world_model;

/// Clamped `[0, 100]` dB PSNR between a predicted frame and ground truth, if computable.
pub(crate) fn clamped_psnr(frame: &Image, gt: &Image) -> Option<f64> {
    psnr(frame, gt).ok().map(|p| if p.is_finite() { p.clamp(0.0, 100.0) } else { 100.0 })
}

/// Shared upfront check for an optional `--out` file path that must never overwrite an existing entry.
pub(crate) fn check_new_out_file(path: Option<&Path>, hint: &str) -> Result<(), CliError> {
    if let Some(out_path) = path {
        check_non_empty_path("--out", out_path)?;
        if std::fs::symlink_metadata(out_path).is_ok() {
            return Err(
                rt_err("output_exists", format!("{} already exists", json::path(out_path))).hint(hint)
            );
        }
    }
    Ok(())
}

/// Atomically write `bytes` to `path`, creating parent directories as needed.
pub(crate) fn write_bytes_atomic(command: &'static str, path: &Path, bytes: &[u8]) -> Result<(), CliError> {
    ensure_parent_dir(path)?;
    let mut output = OutputFile::new_explicit(command, path.to_path_buf())?;
    output.write_bytes(bytes)?;
    output.publish()?;
    Ok(())
}

/// Encode an RGB [`Image`] as PNG and publish it atomically to `path`.
pub(crate) fn write_image_png_atomic(
    command: &'static str,
    path: &Path,
    img: &Image,
) -> Result<(), CliError> {
    let rgb = RgbImage::from_raw(img.width, img.height, img.data.clone())
        .ok_or_else(|| rt_err("internal", "predicted frame buffer size mismatch"))?;
    let mut buf = Cursor::new(Vec::new());
    rgb.write_to(&mut buf, ImageFormat::Png)
        .map_err(|e| io_err(format!("failed to encode PNG {}: {e}", json::path(path))))?;
    write_bytes_atomic(command, path, &buf.into_inner())
}

/// Atomically serialize `value` as pretty JSON (optionally normalized via `folo_api::json::to_value`)
/// to `path`, creating parent directories as needed.
pub(crate) fn write_pretty_json_atomic<T: Serialize>(
    command: &'static str,
    path: &Path,
    value: &T,
    label: &str,
    normalize_api: bool,
) -> Result<(), CliError> {
    let serialize_err = |e| rt_err("internal", format!("failed to serialize {label}: {e}"));
    let bytes = if normalize_api {
        let v = json::to_value(value)
            .map_err(|e| rt_err("internal", format!("failed to normalize {label}: {e}")))?;
        let mut b = serde_json::to_vec_pretty(&v).map_err(serialize_err)?;
        b.push(b'\n');
        b
    } else {
        serde_json::to_vec_pretty(value).map_err(serialize_err)?
    };
    write_bytes_atomic(command, path, &bytes)
}

/// Reject `--color-feedback` / `--motion-feedback` when the model is not a 3-channel RGB pixel model.
pub(crate) fn check_rgb_feedback(
    color_feedback: bool,
    motion_feedback: bool,
    latent_space: bool,
    latent_channels: usize,
) -> Result<(), CliError> {
    if (color_feedback || motion_feedback) && (latent_space || latent_channels != 3) {
        return Err(invalid_config(if motion_feedback {
            "--motion-feedback requires an RGB pixel model"
        } else {
            "--color-feedback requires an RGB pixel model"
        }));
    }
    Ok(())
}

/// Build a [`SampleConfig`] for `world eval` / `world rollout` / `omni rollout` with feedback & CFG options.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_feedback_sample(
    solver_override: Option<WorldSolverArg>,
    default_solver: OdeSolver,
    denoise_override: Option<usize>,
    default_denoise: usize,
    forecast_noise: ForecastNoiseArg,
    color_feedback: bool,
    motion_feedback: bool,
    cfg: f32,
) -> (OdeSolver, usize, SampleConfig) {
    let solver = solver_override.map_or(default_solver, |s| s.to_solver());
    let denoise_steps = denoise_override.unwrap_or(default_denoise);
    let sample = forecast_noise
        .apply(SampleConfig::new(solver, denoise_steps))
        .with_color_feedback(color_feedback)
        .with_motion_feedback(motion_feedback)
        .with_cfg_scale(normalize_zero(cfg));
    (solver, denoise_steps, sample)
}

/// Shared validation of `--discount` and `--terminal-penalty` in `f32` precision for MPC planners.
pub(crate) fn check_discount_and_penalty(
    discount: f64,
    terminal_penalty: f64,
    penalty_bound: &str,
) -> Result<(), CliError> {
    if !bounds::WORLD_DISCOUNT.contains_f64(discount) || (discount as f32) <= 0.0 || (discount as f32) > 1.0 {
        return Err(invalid_config(format!("--discount must be finite and in (0, 1], got {discount}")));
    }
    if !bounds::NON_NEGATIVE_FLOAT.contains_f64(terminal_penalty) || !(terminal_penalty as f32).is_finite() {
        return Err(invalid_config(format!(
            "--terminal-penalty must be finite and {penalty_bound}, got {terminal_penalty}"
        )));
    }
    Ok(())
}

/// Append a stepped environment frame and action into the bounded context window used by MPC planners.
pub(crate) fn push_context_window(
    ctx_frames: &mut Vec<Image>,
    ctx_actions: &mut Vec<Action>,
    frame: Image,
    action: Action,
    ctx_len: usize,
    target_size: [u32; 2],
) {
    ctx_frames.push(fit_frame(frame, target_size));
    ctx_actions.push(action);
    while ctx_frames.len() > ctx_len {
        ctx_frames.remove(0);
    }
    while ctx_actions.len() > ctx_frames.len().saturating_sub(1) {
        ctx_actions.remove(0);
    }
}

/// Format an optional value with `f`, returning `"n/a"` when `None`.
pub(crate) fn fmt_opt<T>(v: Option<T>, f: impl FnOnce(T) -> String) -> String {
    v.map_or_else(|| "n/a".into(), f)
}

/// Shallow-merge fields from `extra` into `base` when both are JSON objects.
pub(crate) fn merge_json(mut base: serde_json::Value, extra: serde_json::Value) -> serde_json::Value {
    if let (Some(b), Some(e)) = (base.as_object_mut(), extra.as_object()) {
        for (k, v) in e {
            b.insert(k.clone(), v.clone());
        }
    }
    base
}

/// Validate world ODE sampling arguments and parse `--schedule`.
pub(crate) fn check_world_sample_args(
    denoise_steps: Option<usize>,
    schedule: &str,
    cfg: f32,
    cfg_rescale: f32,
) -> Result<folo_world::TimeSchedule, CliError> {
    check_pos_opt(&[("--denoise-steps", denoise_steps)])?;
    let sched = parse_schedule(schedule)?;
    check_non_neg_f32("--cfg", cfg)?;
    check_unit_f32("--cfg-rescale", cfg_rescale)?;
    Ok(sched)
}

/// Build the common JSON fields describing a world-model sampling run.
#[allow(clippy::too_many_arguments)]
pub(crate) fn world_sample_json(
    model: &Path,
    vae: Option<&Path>,
    latent_space: bool,
    source_kind: &str,
    data: Option<&Path>,
    env: Option<&str>,
    device: folo_core::Device,
    solver: OdeSolver,
    denoise_steps: usize,
    sample: &SampleConfig,
    forecast_noise: ForecastNoiseArg,
) -> serde_json::Value {
    json!({
        "model": json::path(model), "vae": vae.map(json::path), "latent_space": latent_space,
        "source": source_kind, "data": data.map(json::path), "env": env,
        "device": device_label(device), "solver": solver_name(solver), "denoise_steps": denoise_steps,
        "schedule": format_schedule(sample.schedule), "cfg": sample.cfg_scale,
        "cfg_rescale": sample.cfg_rescale, "color_feedback": sample.color_feedback,
        "motion_feedback": sample.motion_feedback, "forecast_noise": forecast_noise,
    })
}

/// Shared validation & [`SampleConfig`] setup for `world eval` and `world rollout`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_world_sample(
    meta: &WorldWeightsMeta,
    solver: Option<WorldSolverArg>,
    denoise_steps: Option<usize>,
    schedule: folo_world::TimeSchedule,
    forecast_noise: ForecastNoiseArg,
    color_feedback: bool,
    motion_feedback: bool,
    cfg: f32,
    cfg_rescale: f32,
) -> Result<(OdeSolver, usize, SampleConfig), CliError> {
    check_rgb_feedback(color_feedback, motion_feedback, meta.model.latent_space, meta.model.latent_channels)?;
    let (solver, steps, sample) = build_feedback_sample(
        solver,
        meta.default_solver,
        denoise_steps,
        meta.default_denoise_steps,
        forecast_noise,
        color_feedback,
        motion_feedback,
        cfg,
    );
    Ok((solver, steps, sample.with_schedule(schedule).with_cfg_rescale(normalize_zero(cfg_rescale))))
}

/// Prepared context, actions, and optional ground-truth frames shared by `world rollout` and `omni rollout`.
pub(crate) struct RolloutInputs {
    pub(crate) ctx_frames: Vec<Image>,
    pub(crate) ctx_actions: Vec<Action>,
    pub(crate) actions: Vec<Action>,
    pub(crate) gt_frames: Option<Vec<Image>>,
    pub(crate) action_space: ActionSpace,
}

/// Roll out a built-in environment to collect context frames, actions, and ground truth.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_env_rollout(
    env_id: &str,
    target_size: [u32; 2],
    ctx_len: usize,
    model_action: &WorldActionConfig,
    saved_space: Option<&ActionSpace>,
    actions_spec: Option<&str>,
    steps: Option<usize>,
    policy_arg: Option<WorldPolicyArg>,
    seed: u64,
    policy_salt: u64,
) -> Result<RolloutInputs, CliError> {
    let space = probe_env_action_space(env_id, target_size, model_action.is_continuous())?;
    check_action_space_compat_raw(saved_space, model_action, &space, &format!("environment `{env_id}`"))?;
    let explicit = actions_spec.map(|spec| parse_actions(spec, model_action, Some(&space))).transpose()?;
    let num_steps = steps.or_else(|| explicit.as_ref().map(Vec::len)).unwrap_or(DEFAULT_ROLLOUT_STEPS);
    let env_cfg = EnvConfig {
        resolution: target_size,
        fps: 15.0,
        max_steps: u32::try_from(ctx_len.saturating_add(num_steps).saturating_add(128)).unwrap_or(u32::MAX),
        continuous: Some(model_action.is_continuous()),
    };
    let mut env = create_env(env_id, env_cfg).map_err(|e| invalid_config(e.to_string()))?;
    let mut policy = ScriptedPolicy::new(policy_arg.unwrap_or(WorldPolicyArg::Mixed).to_policy_kind());
    policy.reset();
    let mut pol_rng = Rng::derive(&[seed, policy_salt]);

    let init = env.reset(seed);
    let (mut ctx_frames, mut ctx_actions) =
        (Vec::with_capacity(ctx_len), Vec::with_capacity(ctx_len.saturating_sub(1)));
    ctx_frames.push(init.frame);
    let mut info = init.info;
    for _ in 0..ctx_len.saturating_sub(1) {
        let a = policy.act(env_id, &space, &info, &mut pol_rng);
        let st = env.step(&a);
        ctx_actions.push(a);
        ctx_frames.push(st.frame);
        info = st.info;
    }
    let (mut actions, mut gt_frames) = (Vec::with_capacity(num_steps), Vec::with_capacity(num_steps));
    for i in 0..num_steps {
        let act = match &explicit {
            Some(list) => list[i % list.len()].clone(),
            None => policy.act(env_id, &space, &info, &mut pol_rng),
        };
        let st = env.step(&act);
        actions.push(act);
        gt_frames.push(st.frame);
        info = st.info;
    }
    Ok(RolloutInputs { ctx_frames, ctx_actions, actions, gt_frames: Some(gt_frames), action_space: space })
}

/// Load context frames, actions, and optional ground truth from a world dataset episode.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_dataset_rollout(
    data_path: &Path,
    split_arg: Option<SplitArg>,
    episode: Option<usize>,
    target_size: [u32; 2],
    ctx_len: usize,
    model_action: &WorldActionConfig,
    saved_space: Option<&ActionSpace>,
    actions_spec: Option<&str>,
    steps: Option<usize>,
) -> Result<RolloutInputs, CliError> {
    let loaded = open_world_dataset(data_path)?;
    let split: Split = split_arg.unwrap_or(SplitArg::Val).into();
    let (split_ds, ep_idx) = open_world_episode(&loaded, data_path, split, episode)?;
    let space = split_ds.action_space().clone();
    check_action_space_compat_raw(saved_space, model_action, &space, "dataset")?;
    let ep_len = split_ds.episode_len(ep_idx);
    if ep_len < ctx_len {
        return Err(rt_err(
            "invalid_dataset",
            format!("episode {ep_idx} has only {ep_len} frames (model needs context_len={ctx_len})"),
        ));
    }
    let mut ctx_frames = Vec::with_capacity(ctx_len);
    for k in 0..ctx_len {
        let f = split_ds.get_frame(ep_idx, k).map_err(|e| world_data_error(e, data_path))?;
        ctx_frames.push(fit_frame(f, target_size));
    }
    let trans = split_ds.get_transitions(ep_idx).map_err(|e| world_data_error(e, data_path))?;
    let get_act = |idx: usize| {
        extract_transition_action(&space, &trans, idx).ok_or_else(|| {
            rt_err("invalid_dataset", format!("episode {ep_idx} is missing action at transition {idx}"))
        })
    };
    let mut ctx_actions = Vec::with_capacity(ctx_len.saturating_sub(1));
    for k in 0..ctx_len.saturating_sub(1) {
        ctx_actions.push(get_act(k)?);
    }
    let explicit = actions_spec.map(|spec| parse_actions(spec, model_action, Some(&space))).transpose()?;
    let avail_future = ep_len.saturating_sub(ctx_len);
    let (actions, gt_frames) = match explicit {
        Some(list) => {
            let n = steps.unwrap_or(list.len());
            ((0..n).map(|i| list[i % list.len()].clone()).collect(), None)
        }
        None => {
            if avail_future == 0 {
                return Err(rt_err(
                    "invalid_dataset",
                    format!("episode {ep_idx} has no future frames beyond context_len={ctx_len}"),
                )
                .hint("pass `--actions` to roll out explicit actions from this context"));
            }
            let n = steps.unwrap_or(DEFAULT_ROLLOUT_STEPS.min(avail_future)).min(avail_future);
            let (mut acts, mut gts) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for i in 0..n {
                acts.push(get_act(ctx_len - 1 + i)?);
                let gt =
                    split_ds.get_frame(ep_idx, ctx_len + i).map_err(|e| world_data_error(e, data_path))?;
                gts.push(fit_frame(gt, target_size));
            }
            (acts, Some(gts))
        }
    };
    Ok(RolloutInputs { ctx_frames, ctx_actions, actions, gt_frames, action_space: space })
}

pub(super) fn rollout(args: WorldRolloutArgs, out: Out) -> Result<(), CliError> {
    check_pos_opt(&[("--steps", args.steps)])?;
    let schedule = check_world_sample_args(args.denoise_steps, &args.schedule, args.cfg, args.cfg_rescale)?;
    check_new_out_file(args.out.as_deref(), "pick a new --out path, or delete the existing file first")?;
    let env_name = args.env.as_deref().map(validate_env_name).transpose()?;
    let device = resolve_world_device("world rollout", &args.device)?;
    let (model, meta) = load_world_model(&args.model, device)?;

    let (solver, denoise_steps, sample) = prepare_world_sample(
        &meta,
        args.solver,
        args.denoise_steps,
        schedule,
        args.forecast_noise,
        args.color_feedback,
        args.motion_feedback,
        args.cfg,
        args.cfg_rescale,
    )?;
    let vae = load_vae_for_world_model(&meta, &args.model, args.vae.as_deref(), device, "rolling out")?;

    let (inputs, source_kind) = if let Some(ref env_id) = env_name {
        let inp = prepare_env_rollout(
            env_id,
            meta.model.image_size,
            meta.model.context_len,
            &meta.model.action,
            meta.action_space.as_ref(),
            args.actions.as_deref(),
            args.steps,
            args.policy,
            args.seed,
            0x2011_0071,
        )?;
        (inp, "env")
    } else {
        let data_path = args.data.as_deref().expect("clap group requires --env or --data");
        let inp = prepare_dataset_rollout(
            data_path,
            args.split,
            args.episode,
            meta.model.image_size,
            meta.model.context_len,
            &meta.model.action,
            meta.action_space.as_ref(),
            args.actions.as_deref(),
            args.steps,
        )?;
        (inp, "dataset")
    };

    let (pred_frames, total_step_ms) = with_world_model!("world rollout", model, vae, |m| {
        let mut engine =
            RolloutEngine::new(m, sample, args.seed).map_err(|e| world_error("world rollout", e))?;
        run_rollout_steps(&mut engine, &inputs, args.seed, out)?
    });

    let (mut filmstrip_size, mut saved_path) = (None, None);
    if let Some(ref out_path) = args.out {
        let (png_bytes, dims) = build_filmstrip_png(&pred_frames, inputs.gt_frames.as_deref())?;
        write_bytes_atomic("world rollout", out_path, &png_bytes)?;
        filmstrip_size = Some(dims);
        saved_path = Some(out_path.clone());
    }

    let n = inputs.actions.len().max(1) as f64;
    let mean_step_ms = total_step_ms / n;
    let fps = if mean_step_ms > 0.0 { 1000.0 / mean_step_ms } else { 0.0 };
    let base = world_sample_json(
        &args.model,
        args.vae.as_deref(),
        meta.model.latent_space,
        source_kind,
        args.data.as_deref(),
        env_name.as_deref(),
        device,
        solver,
        denoise_steps,
        &sample,
        args.forecast_noise,
    );
    out.record(&merge_json(
        base,
        json!({
            "event": "done", "steps": inputs.actions.len(), "mean_step_ms": mean_step_ms, "fps": fps,
            "has_ground_truth": inputs.gt_frames.is_some(),
            "filmstrip_path": saved_path.as_deref().map(json::path), "filmstrip_size": filmstrip_size,
        }),
    ));
    if let Some(ref p) = saved_path {
        let [fw, fh] = filmstrip_size.unwrap_or([0, 0]);
        out.human(format!(
            "wrote {fw}x{fh} rollout filmstrip ({} steps) to {} ({mean_step_ms:.2} ms/step, {fps:.1} FPS)",
            inputs.actions.len(),
            json::path(p),
        ));
    } else {
        out.human(format!(
            "rolled out {} steps ({mean_step_ms:.2} ms/step, {fps:.1} FPS)",
            inputs.actions.len()
        ));
    }
    Ok(())
}

fn run_rollout_steps<W: WorldModel>(
    engine: &mut RolloutEngine<W>,
    inputs: &RolloutInputs,
    seed: u64,
    out: Out,
) -> Result<(Vec<Image>, f64), CliError> {
    engine
        .reset_frames_with_actions(
            &inputs.ctx_frames,
            &inputs.ctx_actions,
            Some(mix_seed(&[seed, 0x2011_0072])),
        )
        .map_err(|e| world_error("world rollout", e))?;

    let mut pred_frames = Vec::with_capacity(inputs.actions.len());
    let mut total_step_ms = 0.0f64;
    for (i, act) in inputs.actions.iter().enumerate() {
        let t0 = Instant::now();
        let step = engine.step(act).map_err(|e| world_error("world rollout", e))?;
        let frame = step.frame_image().map_err(|e| world_error("world rollout", e))?;
        let reward = step.reward().map_err(|e| world_error("world rollout", e))?;
        let done = step.done().map_err(|e| world_error("world rollout", e))?;
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        total_step_ms += step_ms;

        let step_psnr = inputs.gt_frames.as_deref().and_then(|gts| clamped_psnr(&frame, &gts[i]));
        let done_str = done.map(done_label);
        out.record(&json!({
            "event": "step",
            "step": step.step,
            "action": act,
            "reward": reward,
            "done": done_str,
            "psnr": step_psnr,
            "step_ms": step_ms,
        }));
        let rew_s = reward.map_or_else(String::new, |r| format!("  reward={r:+.3}"));
        let done_s = done_str.map_or_else(String::new, |d| format!("  done={d}"));
        let psnr_s = step_psnr.map_or_else(String::new, |p| format!("  psnr={p:.2}dB"));
        out.human(format!("  step {:>3}  action={act:?}{rew_s}{done_s}{psnr_s}  {step_ms:.2} ms", step.step));
        pred_frames.push(frame);
    }
    Ok((pred_frames, total_step_ms))
}

/// Resize `img` to `target_size` only when its dimensions differ.
pub(crate) fn fit_frame(img: Image, target_size: [u32; 2]) -> Image {
    if [img.width, img.height] == target_size {
        img
    } else {
        resize_frame(&img, target_size, ResizeMode::default())
    }
}

/// Return the canonical lowercase label for a [`DoneFlag`].
pub(crate) fn done_label(d: DoneFlag) -> &'static str {
    match d {
        DoneFlag::Running => "running",
        DoneFlag::Terminated => "terminated",
        DoneFlag::Truncated => "truncated",
    }
}

fn invalid_action(msg: impl Into<String>) -> CliError {
    CliError::new(ExitCode::Usage, "invalid_action", msg)
}

/// Parses `--actions` as a JSON list (`[0, 1]` or `[[0.5, -0.2], ...]`), comma-separated discrete indices
/// (`1,2,3`), or comma-separated discrete action names (`up,right,down`), validating every entry against
/// `model_act`.
pub(crate) fn parse_actions(
    spec: &str,
    model_act: &WorldActionConfig,
    space: Option<&ActionSpace>,
) -> Result<Vec<Action>, CliError> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(invalid_action("--actions must not be empty"));
    }

    let raw: Vec<Action> = if trimmed.starts_with('[') {
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| invalid_action(format!("--actions JSON parse error: {e}")))?;
        let arr =
            val.as_array().ok_or_else(|| invalid_action("--actions JSON must be an array of actions"))?;
        if arr.is_empty() {
            return Err(invalid_action("--actions list must contain at least one action"));
        }
        arr.iter()
            .enumerate()
            .map(|(i, item)| match model_act {
                WorldActionConfig::Discrete { .. } => {
                    if let Some(u) = item.as_u64() {
                        u32::try_from(u)
                            .map(Action::Discrete)
                            .map_err(|_| invalid_action(format!("action[{i}] `{u}` exceeds u32")))
                    } else if let Some(name) = item.as_str() {
                        Ok(Action::Discrete(resolve_discrete_token(name, space, i)?))
                    } else {
                        Err(invalid_action(format!(
                            "action[{i}] expected a discrete integer or name, got {item}"
                        )))
                    }
                }
                WorldActionConfig::Continuous { dim } => {
                    let vec = item.as_array().ok_or_else(|| {
                        invalid_action(format!(
                            "action[{i}] expected a continuous array of {dim} floats, got {item}"
                        ))
                    })?;
                    let floats = vec
                        .iter()
                        .enumerate()
                        .map(|(j, elem)| {
                            let f = elem.as_f64().ok_or_else(|| {
                                invalid_action(format!(
                                    "action[{i}][{j}] expected a finite number, got {elem}"
                                ))
                            })? as f32;
                            f.is_finite()
                                .then_some(f)
                                .ok_or_else(|| invalid_action(format!("action[{i}][{j}] must be finite")))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    Ok(Action::Continuous(floats))
                }
            })
            .collect::<Result<_, _>>()?
    } else {
        match model_act {
            WorldActionConfig::Discrete { .. } => trimmed
                .split(',')
                .enumerate()
                .map(|(i, tok)| {
                    let t = tok.trim();
                    if t.is_empty() {
                        return Err(invalid_action("--actions contains an empty entry"));
                    }
                    Ok(Action::Discrete(resolve_discrete_token(t, space, i)?))
                })
                .collect::<Result<_, _>>()?,
            WorldActionConfig::Continuous { dim } => {
                let vals: Vec<f32> = trimmed
                    .split(',')
                    .enumerate()
                    .map(|(j, tok)| {
                        tok.trim().parse::<f32>().ok().filter(|v| v.is_finite()).ok_or_else(|| {
                            invalid_action(format!(
                                "continuous action element {j} `{tok}` is not a finite float (for multi-step continuous actions pass JSON, e.g. `[[0.5,0.2],[-0.5,0.2]]`)"
                            ))
                        })
                    })
                    .collect::<Result<_, _>>()?;
                if vals.len() != *dim {
                    return Err(invalid_action(format!(
                        "continuous action length {} does not match model dim {dim} (pass JSON list `[[...], ...]` for multiple steps)",
                        vals.len()
                    )));
                }
                vec![Action::Continuous(vals)]
            }
        }
    };

    for (i, act) in raw.iter().enumerate() {
        match (model_act, act) {
            (WorldActionConfig::Discrete { num_actions }, Action::Discrete(a))
                if (*a as usize) >= *num_actions =>
            {
                return Err(invalid_action(format!("action[{i}] = {a} is out of range 0..{num_actions}")));
            }
            (WorldActionConfig::Continuous { dim }, Action::Continuous(v)) => {
                if v.len() != *dim {
                    return Err(invalid_action(format!(
                        "action[{i}] length {} != expected dim {dim}",
                        v.len()
                    )));
                }
                if v.iter().any(|x| !x.is_finite()) {
                    return Err(invalid_action(format!("action[{i}] contains non-finite value")));
                }
                if let Some(sp @ ActionSpace::Continuous { low, high, .. }) = space
                    && !sp.contains(act)
                {
                    return Err(invalid_action(format!(
                        "action[{i}] = {v:?} is outside allowed continuous bounds low={low:?}, high={high:?}"
                    )));
                }
            }
            (WorldActionConfig::Discrete { .. }, Action::Discrete(_)) => {}
            _ => {
                return Err(invalid_action(format!(
                    "action[{i}] {act:?} does not match model action config {model_act:?}"
                )));
            }
        }
    }
    Ok(raw)
}

fn resolve_discrete_token(token: &str, space: Option<&ActionSpace>, index: usize) -> Result<u32, CliError> {
    if let Ok(u) = token.parse::<u32>() {
        return Ok(u);
    }
    if let Some(ActionSpace::Discrete { names }) = space
        && let Some(pos) = names.iter().position(|n| n.eq_ignore_ascii_case(token))
    {
        return Ok(pos as u32);
    }
    let hint = match space {
        Some(ActionSpace::Discrete { names }) => format!("valid names: {}", names.join(", ")),
        _ => "pass non-negative discrete integer indices".into(),
    };
    Err(invalid_action(format!("action[{index}] `{token}` is not a valid discrete action")).hint(hint))
}

fn build_filmstrip_png(preds: &[Image], gt: Option<&[Image]>) -> Result<(Vec<u8>, [u32; 2]), CliError> {
    if preds.is_empty() {
        return Err(rt_err("internal", "cannot render empty rollout filmstrip"));
    }
    let (w, h) = (preds[0].width, preds[0].height);
    let cols = preds.len() as u32;
    let has_gt = gt.is_some_and(|g| g.len() == preds.len());
    let (total_w, total_h) = (w.saturating_mul(cols), h.saturating_mul(if has_gt { 2 } else { 1 }));
    let mut canvas = RgbImage::new(total_w, total_h);

    let blit = |canvas: &mut RgbImage, img: &Image, ox: u32, oy: u32| {
        for y in 0..img.height.min(h) {
            for x in 0..img.width.min(w) {
                let idx = (y as usize * img.width as usize + x as usize) * 3;
                canvas.put_pixel(ox + x, oy + y, Rgb([img.data[idx], img.data[idx + 1], img.data[idx + 2]]));
            }
        }
    };
    if let Some(gts) = gt.filter(|_| has_gt) {
        for (i, (g, p)) in gts.iter().zip(preds).enumerate() {
            blit(&mut canvas, g, (i as u32) * w, 0);
            blit(&mut canvas, p, (i as u32) * w, h);
        }
    } else {
        for (i, p) in preds.iter().enumerate() {
            blit(&mut canvas, p, (i as u32) * w, 0);
        }
    }

    let mut buf = Cursor::new(Vec::new());
    canvas
        .write_to(&mut buf, ImageFormat::Png)
        .map_err(|e| io_err(format!("failed to encode filmstrip PNG: {e}")))?;
    Ok((buf.into_inner(), [total_w, total_h]))
}
