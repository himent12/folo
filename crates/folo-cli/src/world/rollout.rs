//! `folo world rollout`: autoregressive world-model rollout with optional horizontal PNG filmstrip output.

use std::io::Cursor;
use std::path::Path;
use std::time::Instant;

use folo_api::json;
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EnvConfig, Policy, ResizeMode, ScriptedPolicy, WorldDataset, create_env,
    psnr, resize_frame,
};
use folo_data::{Image, Rng, Split, mix_seed};
use folo_world::{LatentFlowWorldModel, RolloutEngine, SampleConfig, WorldActionConfig, WorldModel};
use image::{ImageFormat, Rgb, RgbImage};
use serde_json::json;

use crate::bench::{io_err, not_found_err, rt_err, usage_err};
use crate::cli::{SplitArg, WorldPolicyArg, WorldRolloutArgs, bounds};
use crate::output::{CliError, ExitCode, Out};
use crate::output_file::OutputFile;

use super::vae::load_world_vae_model;
use super::{
    check_action_space_compat, device_label, format_schedule, invalid_config, load_world_model,
    normalize_zero, open_world_dataset, parse_schedule, resolve_world_device, solver_name, validate_env_name,
    world_error,
};

const DEFAULT_ROLLOUT_STEPS: usize = 8;

pub(super) fn rollout(args: WorldRolloutArgs, out: Out) -> Result<(), CliError> {
    if let Some(steps) = args.steps
        && !bounds::POSITIVE_INT.contains_u64(steps as u64)
    {
        return Err(invalid_config("--steps must be at least 1"));
    }
    if let Some(steps) = args.denoise_steps
        && !bounds::POSITIVE_INT.contains_u64(steps as u64)
    {
        return Err(invalid_config("--denoise-steps must be at least 1"));
    }
    let schedule = parse_schedule(&args.schedule)?;
    if !bounds::NON_NEGATIVE_FLOAT.contains_f64(f64::from(args.cfg)) {
        return Err(invalid_config(format!("--cfg must be finite and >= 0, got {}", args.cfg)));
    }
    if !bounds::UNIT_INTERVAL.contains_f64(f64::from(args.cfg_rescale)) {
        return Err(invalid_config(format!(
            "--cfg-rescale must be finite in 0..=1, got {}",
            args.cfg_rescale
        )));
    }
    if let Some(ref out_path) = args.out {
        if out_path.as_os_str().is_empty() {
            return Err(usage_err("--out path must not be empty"));
        }
        if std::fs::symlink_metadata(out_path).is_ok() {
            return Err(rt_err("output_exists", format!("{} already exists", json::path(out_path)))
                .hint("pick a new --out path, or delete the existing file first"));
        }
    }
    let env_name = args.env.as_deref().map(validate_env_name).transpose()?;

    let device = resolve_world_device("world rollout", &args.device)?;
    let (model, meta) = load_world_model(&args.model, device)?;
    let ctx_len = meta.model.context_len;
    let target_size = meta.model.image_size;

    let solver = args.solver.map_or(meta.default_solver, |s| s.to_solver());
    let denoise_steps = args.denoise_steps.unwrap_or(meta.default_denoise_steps);
    let sample = SampleConfig::new(solver, denoise_steps)
        .with_cfg_scale(normalize_zero(args.cfg))
        .with_schedule(schedule)
        .with_cfg_rescale(normalize_zero(args.cfg_rescale));

    let vae = match (meta.model.latent_space, args.vae.as_deref()) {
        (true, None) => {
            return Err(invalid_config(format!(
                "{} is a latent-space world model (latent_channels={}) and requires `--vae <PATH>`",
                json::path(&args.model),
                meta.model.latent_channels,
            ))
            .hint("pass `--vae <PATH>` pointing to the matching `.folo` WorldVae weights"));
        }
        (false, Some(_)) => {
            return Err(invalid_config(format!(
                "{} is a pixel-space world model and cannot be paired with `--vae`",
                json::path(&args.model),
            ))
            .hint("omit `--vae` when rolling out a pixel-space world model"));
        }
        (true, Some(vae_path)) => Some(load_world_vae_model(vae_path, device)?.0),
        (false, None) => None,
    };

    // Prepare context frames, action sequence, and optional ground-truth future frames.
    let (ctx_frames, ctx_actions, actions, gt_frames, source_kind) = if let Some(ref env_id) = env_name {
        let probe_cfg = EnvConfig {
            resolution: target_size,
            fps: 15.0,
            max_steps: 32,
            continuous: Some(meta.model.action.is_continuous()),
        };
        let probe_env = create_env(env_id, probe_cfg).map_err(|e| invalid_config(e.to_string()))?;
        let space = probe_env.action_space();
        drop(probe_env);
        check_action_space_compat(&meta, &space, &format!("environment `{env_id}`"))?;
        let explicit_actions = args
            .actions
            .as_deref()
            .map(|spec| parse_actions(spec, &meta.model.action, Some(&space)))
            .transpose()?;
        let num_steps = match (&explicit_actions, args.steps) {
            (Some(_), Some(n)) => n,
            (Some(acts), None) => acts.len(),
            (None, Some(n)) => n,
            (None, None) => DEFAULT_ROLLOUT_STEPS,
        };
        let env_cfg = EnvConfig {
            resolution: target_size,
            fps: 15.0,
            max_steps: u32::try_from(ctx_len.saturating_add(num_steps).saturating_add(128))
                .unwrap_or(u32::MAX),
            continuous: Some(meta.model.action.is_continuous()),
        };
        let mut env = create_env(env_id, env_cfg).map_err(|e| invalid_config(e.to_string()))?;

        let policy_kind = args.policy.unwrap_or(WorldPolicyArg::Mixed).to_policy_kind();
        let mut policy = ScriptedPolicy::new(policy_kind);
        policy.reset();
        let mut pol_rng = Rng::derive(&[args.seed, 0x2011_0071]);

        let init = env.reset(args.seed);
        let mut ctx_frames = Vec::with_capacity(ctx_len);
        let mut ctx_actions = Vec::with_capacity(ctx_len.saturating_sub(1));
        ctx_frames.push(init.frame);
        let mut info = init.info;
        for _ in 0..ctx_len.saturating_sub(1) {
            let a = policy.act(env_id, &space, &info, &mut pol_rng);
            let st = env.step(&a);
            ctx_actions.push(a);
            ctx_frames.push(st.frame);
            info = st.info;
        }

        let mut actions = Vec::with_capacity(num_steps);
        let mut gt_frames = Vec::with_capacity(num_steps);
        for i in 0..num_steps {
            let act = match &explicit_actions {
                Some(list) => list[i % list.len()].clone(),
                None => policy.act(env_id, &space, &info, &mut pol_rng),
            };
            let st = env.step(&act);
            actions.push(act);
            gt_frames.push(st.frame);
            info = st.info;
        }
        (ctx_frames, ctx_actions, actions, Some(gt_frames), "env")
    } else {
        let data_path = args.data.as_deref().expect("clap group requires --env or --data");
        let loaded = open_world_dataset(data_path)?;
        let split_arg = args.split.unwrap_or(SplitArg::Val);
        let split: Split = split_arg.into();
        let split_ds = loaded.split(split);
        if split_ds.is_empty() {
            return Err(rt_err(
                "invalid_dataset",
                format!("split `{split}` in {} has no episodes", json::path(data_path)),
            )
            .hint("pass `--split train` or generate a dataset with a non-empty validation split"));
        }
        let ep_idx = args.episode.unwrap_or(0);
        if ep_idx >= split_ds.len() {
            return Err(not_found_err(
                "world_episode_not_found",
                format!(
                    "episode index {ep_idx} is out of range for split `{split}` (has {} episode(s))",
                    split_ds.len()
                ),
            )
            .hint(format!("pass `--episode` in 0..{}", split_ds.len())));
        }
        let space = split_ds.action_space().clone();
        check_action_space_compat(&meta, &space, "dataset")?;
        let ep_len = split_ds.episode_len(ep_idx);
        if ep_len < ctx_len {
            return Err(rt_err(
                "invalid_dataset",
                format!("episode {ep_idx} has only {ep_len} frames (model needs context_len={ctx_len})"),
            ));
        }
        let mut ctx_frames = Vec::with_capacity(ctx_len);
        for k in 0..ctx_len {
            let f = split_ds.get_frame(ep_idx, k).map_err(|e| super::world_data_error(e, data_path))?;
            ctx_frames.push(fit_frame(f, target_size));
        }
        let trans = split_ds.get_transitions(ep_idx).map_err(|e| super::world_data_error(e, data_path))?;
        let mut ctx_actions = Vec::with_capacity(ctx_len.saturating_sub(1));
        for k in 0..ctx_len.saturating_sub(1) {
            let a = match &space {
                ActionSpace::Discrete { .. } => Action::Discrete(trans.actions_discrete[k]),
                ActionSpace::Continuous { dim, .. } => {
                    Action::Continuous(trans.actions_continuous[k * dim..(k + 1) * dim].to_vec())
                }
            };
            ctx_actions.push(a);
        }
        let explicit_actions = args
            .actions
            .as_deref()
            .map(|spec| parse_actions(spec, &meta.model.action, Some(&space)))
            .transpose()?;

        let avail_future = ep_len.saturating_sub(ctx_len);
        let (actions, gt_frames) = match explicit_actions {
            Some(list) => {
                let n = args.steps.unwrap_or(list.len());
                let acts: Vec<Action> = (0..n).map(|i| list[i % list.len()].clone()).collect();
                (acts, None)
            }
            None => {
                if avail_future == 0 {
                    return Err(rt_err(
                        "invalid_dataset",
                        format!("episode {ep_idx} has no future frames beyond context_len={ctx_len}"),
                    )
                    .hint("pass `--actions` to roll out synthetic actions from this context"));
                }
                let n = args.steps.unwrap_or(DEFAULT_ROLLOUT_STEPS.min(avail_future)).min(avail_future);
                let mut acts = Vec::with_capacity(n);
                let mut gts = Vec::with_capacity(n);
                for i in 0..n {
                    let t_idx = ctx_len - 1 + i;
                    let a = match &space {
                        ActionSpace::Discrete { .. } => Action::Discrete(trans.actions_discrete[t_idx]),
                        ActionSpace::Continuous { dim, .. } => Action::Continuous(
                            trans.actions_continuous[t_idx * dim..(t_idx + 1) * dim].to_vec(),
                        ),
                    };
                    let gt = split_ds
                        .get_frame(ep_idx, ctx_len + i)
                        .map_err(|e| super::world_data_error(e, data_path))?;
                    acts.push(a);
                    gts.push(fit_frame(gt, target_size));
                }
                (acts, Some(gts))
            }
        };
        (ctx_frames, ctx_actions, actions, gt_frames, "dataset")
    };

    let (pred_frames, total_step_ms) = match vae {
        Some(vae) => {
            let latent_model =
                LatentFlowWorldModel::new(model, vae).map_err(|e| world_error("world rollout", e))?;
            let mut engine = RolloutEngine::new(latent_model, sample, args.seed)
                .map_err(|e| world_error("world rollout", e))?;
            run_rollout_steps(
                &mut engine,
                &ctx_frames,
                &ctx_actions,
                &actions,
                gt_frames.as_deref(),
                args.seed,
                out,
            )?
        }
        None => {
            let mut engine =
                RolloutEngine::new(model, sample, args.seed).map_err(|e| world_error("world rollout", e))?;
            run_rollout_steps(
                &mut engine,
                &ctx_frames,
                &ctx_actions,
                &actions,
                gt_frames.as_deref(),
                args.seed,
                out,
            )?
        }
    };

    let mut filmstrip_size: Option<[u32; 2]> = None;
    let mut saved_path = None;
    if let Some(ref out_path) = args.out {
        let (png_bytes, dims) = build_filmstrip_png(&pred_frames, gt_frames.as_deref())?;
        write_png_atomic(out_path, &png_bytes)?;
        filmstrip_size = Some(dims);
        saved_path = Some(out_path.clone());
    }

    let n = actions.len().max(1) as f64;
    let mean_step_ms = total_step_ms / n;
    let fps = if mean_step_ms > 0.0 { 1000.0 / mean_step_ms } else { 0.0 };
    out.record(&json!({
        "event": "done",
        "model": json::path(&args.model),
        "vae": args.vae.as_deref().map(json::path),
        "latent_space": meta.model.latent_space,
        "source": source_kind,
        "env": env_name,
        "data": args.data.as_deref().map(json::path),
        "device": device_label(device),
        "solver": solver_name(solver),
        "denoise_steps": denoise_steps,
        "schedule": format_schedule(sample.schedule),
        "cfg": sample.cfg_scale,
        "cfg_rescale": sample.cfg_rescale,
        "steps": actions.len(),
        "mean_step_ms": mean_step_ms,
        "fps": fps,
        "has_ground_truth": gt_frames.is_some(),
        "filmstrip_path": saved_path.as_deref().map(json::path),
        "filmstrip_size": filmstrip_size,
    }));
    if let Some(ref p) = saved_path {
        let [fw, fh] = filmstrip_size.unwrap_or([0, 0]);
        out.human(format!(
            "wrote {}x{} rollout filmstrip ({} steps) to {} ({mean_step_ms:.2} ms/step, {fps:.1} FPS)",
            fw,
            fh,
            actions.len(),
            json::path(p),
        ));
    } else {
        out.human(format!("rolled out {} steps ({mean_step_ms:.2} ms/step, {fps:.1} FPS)", actions.len()));
    }
    Ok(())
}

fn run_rollout_steps<W: WorldModel>(
    engine: &mut RolloutEngine<W>,
    ctx_frames: &[Image],
    ctx_actions: &[Action],
    actions: &[Action],
    gt_frames: Option<&[Image]>,
    seed: u64,
    out: Out,
) -> Result<(Vec<Image>, f64), CliError> {
    engine
        .reset_frames_with_actions(ctx_frames, ctx_actions, Some(mix_seed(&[seed, 0x2011_0072])))
        .map_err(|e| world_error("world rollout", e))?;

    let mut pred_frames = Vec::with_capacity(actions.len());
    let mut total_step_ms = 0.0f64;

    for (i, act) in actions.iter().enumerate() {
        let t0 = Instant::now();
        let step = engine.step(act).map_err(|e| world_error("world rollout", e))?;
        let frame = step.frame_image().map_err(|e| world_error("world rollout", e))?;
        let reward = step.reward().map_err(|e| world_error("world rollout", e))?;
        let done = step.done().map_err(|e| world_error("world rollout", e))?;
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        total_step_ms += step_ms;

        let step_psnr = gt_frames.and_then(|gts| {
            psnr(&frame, &gts[i]).ok().map(|p| if p.is_finite() { p.clamp(0.0, 100.0) } else { 100.0 })
        });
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

pub(crate) fn fit_frame(img: Image, target_size: [u32; 2]) -> Image {
    if [img.width, img.height] == target_size {
        img
    } else {
        resize_frame(&img, target_size, ResizeMode::default())
    }
}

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
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            match model_act {
                WorldActionConfig::Discrete { .. } => {
                    if let Some(u) = item.as_u64() {
                        let a = u32::try_from(u)
                            .map_err(|_| invalid_action(format!("action[{i}] `{u}` exceeds u32")))?;
                        out.push(Action::Discrete(a));
                    } else if let Some(name) = item.as_str() {
                        out.push(Action::Discrete(resolve_discrete_token(name, space, i)?));
                    } else {
                        return Err(invalid_action(format!(
                            "action[{i}] expected a discrete integer or name, got {item}"
                        )));
                    }
                }
                WorldActionConfig::Continuous { dim } => {
                    let vec = item.as_array().ok_or_else(|| {
                        invalid_action(format!(
                            "action[{i}] expected a continuous array of {dim} floats, got {item}"
                        ))
                    })?;
                    let mut floats = Vec::with_capacity(vec.len());
                    for (j, elem) in vec.iter().enumerate() {
                        let f = elem.as_f64().ok_or_else(|| {
                            invalid_action(format!("action[{i}][{j}] expected a finite number, got {elem}"))
                        })? as f32;
                        if !f.is_finite() {
                            return Err(invalid_action(format!("action[{i}][{j}] must be finite")));
                        }
                        floats.push(f);
                    }
                    out.push(Action::Continuous(floats));
                }
            }
        }
        out
    } else {
        match model_act {
            WorldActionConfig::Discrete { .. } => {
                let mut out = Vec::new();
                for (i, tok) in trimmed.split(',').enumerate() {
                    let t = tok.trim();
                    if t.is_empty() {
                        return Err(invalid_action("--actions contains an empty entry"));
                    }
                    out.push(Action::Discrete(resolve_discrete_token(t, space, i)?));
                }
                out
            }
            WorldActionConfig::Continuous { dim } => {
                // Allow a single comma-separated vector like `0.5,-0.25` for convenience.
                let vals: Vec<f32> = trimmed
                    .split(',')
                    .enumerate()
                    .map(|(j, tok)| {
                        tok.trim()
                            .parse::<f32>()
                            .ok()
                            .filter(|v| v.is_finite())
                            .ok_or_else(|| {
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
            (WorldActionConfig::Discrete { num_actions }, Action::Discrete(a)) => {
                if (*a as usize) >= *num_actions {
                    return Err(invalid_action(format!(
                        "action[{i}] = {a} is out of range 0..{num_actions}"
                    )));
                }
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

/// Composes predicted frames (and optional ground-truth top row) into a horizontal PNG filmstrip.
fn build_filmstrip_png(preds: &[Image], gt: Option<&[Image]>) -> Result<(Vec<u8>, [u32; 2]), CliError> {
    if preds.is_empty() {
        return Err(rt_err("internal", "cannot render empty rollout filmstrip"));
    }
    let (w, h) = (preds[0].width, preds[0].height);
    let cols = preds.len() as u32;
    let has_gt = gt.is_some_and(|g| g.len() == preds.len());
    let rows = if has_gt { 2u32 } else { 1u32 };
    let total_w = w.saturating_mul(cols);
    let total_h = h.saturating_mul(rows);
    let mut canvas = RgbImage::new(total_w, total_h);

    let blit = |canvas: &mut RgbImage, img: &Image, ox: u32, oy: u32| {
        for y in 0..img.height.min(h) {
            for x in 0..img.width.min(w) {
                let idx = (y as usize * img.width as usize + x as usize) * 3;
                canvas.put_pixel(ox + x, oy + y, Rgb([img.data[idx], img.data[idx + 1], img.data[idx + 2]]));
            }
        }
    };

    if has_gt {
        let gts = gt.expect("checked");
        for (i, (g, p)) in gts.iter().zip(preds).enumerate() {
            let ox = (i as u32) * w;
            blit(&mut canvas, g, ox, 0);
            blit(&mut canvas, p, ox, h);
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

fn write_png_atomic(path: &Path, bytes: &[u8]) -> Result<(), CliError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| io_err(format!("cannot create {}: {e}", json::path(parent))))?;
    }
    let mut output = OutputFile::new_explicit("world rollout", path.to_path_buf())?;
    output.write_bytes(bytes)?;
    output.publish()?;
    Ok(())
}
