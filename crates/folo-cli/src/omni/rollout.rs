//! `folo omni rollout`: action-conditioned unified rollout via `OmniRolloutEngine`, emitting
//! predicted frames (optional `--out-dir`), anticipated future detections per step, predicted
//! rewards, done flags, and FPS.

use std::io::Cursor;
use std::path::Path;
use std::time::Instant;

use folo_api::json;
use folo_data::world::{
    Action, ActionSpace, EnvConfig, Policy, ScriptedPolicy, WorldDataset, create_env, psnr,
};
use folo_data::{Image, Rng, Split, mix_seed};
use folo_omni::OmniRolloutEngine;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::SampleConfig;
use image::{ImageFormat, RgbImage};
use serde_json::json;

use crate::bench::{io_err, not_found_err, rt_err, usage_err};
use crate::cli::{OmniRolloutArgs, SplitArg, WorldPolicyArg, bounds};
use crate::output::{CliError, Out};
use crate::output_file::OutputFile;
use crate::world::rollout::{done_label, fit_frame, parse_actions};
use crate::world::{
    device_label, invalid_config, open_world_dataset, resolve_world_device, solver_name, validate_env_name,
    world_data_error,
};

use super::{
    check_omni_action_space_compat, default_action, describe_action, detections_to_scored_boxes,
    load_omni_model, load_rgb_image, model_size_u32, omni_error, resolve_omni_action_space,
};

const DEFAULT_ROLLOUT_HORIZON: usize = 8;

pub(super) fn rollout(args: OmniRolloutArgs, out: Out) -> Result<(), CliError> {
    if let Some(h) = args.horizon
        && !bounds::POSITIVE_INT.contains_u64(h as u64)
    {
        return Err(invalid_config("--horizon must be at least 1"));
    }
    if let Some(steps) = args.denoise_steps
        && !bounds::POSITIVE_INT.contains_u64(steps as u64)
    {
        return Err(invalid_config("--denoise-steps must be at least 1"));
    }
    if !bounds::NON_NEGATIVE_FLOAT.contains_f64(f64::from(args.cfg)) {
        return Err(invalid_config(format!("--cfg must be finite and >= 0, got {}", args.cfg)));
    }
    if !bounds::UNIT_INTERVAL.contains_f64(f64::from(args.conf)) {
        return Err(invalid_config(format!("--conf must be finite in 0..=1, got {}", args.conf)));
    }
    if !bounds::UNIT_INTERVAL.contains_f64(f64::from(args.iou)) {
        return Err(invalid_config(format!("--iou must be finite in 0..=1, got {}", args.iou)));
    }
    if let Some(ref out_dir) = args.out_dir {
        if out_dir.as_os_str().is_empty() {
            return Err(usage_err("--out-dir path must not be empty"));
        }
        if out_dir.exists() && !out_dir.is_dir() {
            return Err(rt_err(
                "output_exists",
                format!("--out-dir {} exists and is not a directory", json::path(out_dir)),
            )
            .hint("pass a folder path for `--out-dir`"));
        }
    }
    let env_name = args.env.as_deref().map(validate_env_name).transpose()?;

    if args.tensor_cores {
        folo_gpu::context::request_tensor_cores();
    }
    let device = resolve_world_device("omni rollout", &args.device)?;
    let (model, meta) = load_omni_model(&args.model, device)?;
    let ctx_len = meta.model.context_len;
    let target_size = model_size_u32(&meta);
    let class_names = meta.model.class_names.clone();
    let solver = args.solver.map_or(meta.default_solver, |s| s.to_solver());
    let denoise_steps = args.denoise_steps.unwrap_or(meta.default_denoise_steps);
    let cfg_scale = if args.cfg == 0.0 { 0.0 } else { args.cfg };
    let sample = SampleConfig::new(solver, denoise_steps).with_cfg_scale(cfg_scale);
    let nms = NmsConfig { conf: args.conf, iou: args.iou, ..NmsConfig::default() };

    let (ctx_frames, ctx_actions, actions, gt_frames, action_space, source_kind) = if let Some(ref env_id) =
        env_name
    {
        let probe_cfg = EnvConfig {
            resolution: target_size,
            fps: 15.0,
            max_steps: 32,
            continuous: Some(meta.model.action.is_continuous()),
        };
        let probe_env = create_env(env_id, probe_cfg).map_err(|e| invalid_config(e.to_string()))?;
        let space = probe_env.action_space();
        drop(probe_env);
        check_omni_action_space_compat(&meta, &space, &format!("environment `{env_id}`"))?;
        let explicit_actions = args
            .actions
            .as_deref()
            .map(|spec| parse_actions(spec, &meta.model.action, Some(&space)))
            .transpose()?;
        let horizon = match (&explicit_actions, args.horizon) {
            (_, Some(n)) => n,
            (Some(acts), None) => acts.len(),
            (None, None) => DEFAULT_ROLLOUT_HORIZON,
        };
        let env_cfg = EnvConfig {
            resolution: target_size,
            fps: 15.0,
            max_steps: u32::try_from(ctx_len.saturating_add(horizon).saturating_add(128)).unwrap_or(u32::MAX),
            continuous: Some(meta.model.action.is_continuous()),
        };
        let mut env = create_env(env_id, env_cfg).map_err(|e| invalid_config(e.to_string()))?;
        let policy_kind = args.policy.unwrap_or(WorldPolicyArg::Mixed).to_policy_kind();
        let mut policy = ScriptedPolicy::new(policy_kind);
        policy.reset();
        let mut pol_rng = Rng::derive(&[args.seed, 0x0A11_2011]);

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
        let mut actions = Vec::with_capacity(horizon);
        let mut gts = Vec::with_capacity(horizon);
        for i in 0..horizon {
            let act = match &explicit_actions {
                Some(list) => list[i % list.len()].clone(),
                None => policy.act(env_id, &space, &info, &mut pol_rng),
            };
            let st = env.step(&act);
            actions.push(act);
            gts.push(st.frame);
            info = st.info;
        }
        (ctx_frames, ctx_actions, actions, Some(gts), space, "env")
    } else if let Some(ref img_path) = args.image {
        let space = resolve_omni_action_space(&meta);
        let img = fit_frame(load_rgb_image(img_path)?, target_size);
        let explicit_actions = args
            .actions
            .as_deref()
            .map(|spec| parse_actions(spec, &meta.model.action, Some(&space)))
            .transpose()?;
        let horizon = match (&explicit_actions, args.horizon) {
            (_, Some(n)) => n,
            (Some(acts), None) => acts.len(),
            (None, None) => DEFAULT_ROLLOUT_HORIZON,
        };
        let def_act = default_action(&meta.model.action);
        let actions: Vec<Action> = (0..horizon)
            .map(|i| match &explicit_actions {
                Some(list) => list[i % list.len()].clone(),
                None => def_act.clone(),
            })
            .collect();
        (vec![img], Vec::new(), actions, None, space, "image")
    } else {
        let data_path = args.dataset.as_deref().expect("clap group requires source");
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
        check_omni_action_space_compat(&meta, &space, "dataset")?;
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
        let mut ctx_actions = Vec::with_capacity(ctx_len.saturating_sub(1));
        for k in 0..ctx_len.saturating_sub(1) {
            ctx_actions.push(get_transition_action(&space, &trans, k, ep_idx)?);
        }
        let explicit_actions = args
            .actions
            .as_deref()
            .map(|spec| parse_actions(spec, &meta.model.action, Some(&space)))
            .transpose()?;
        let avail_future = ep_len.saturating_sub(ctx_len);
        let (actions, gts) = match explicit_actions {
            Some(list) => {
                let n = args.horizon.unwrap_or(list.len());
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
                let n = args.horizon.unwrap_or(DEFAULT_ROLLOUT_HORIZON.min(avail_future)).min(avail_future);
                let mut acts = Vec::with_capacity(n);
                let mut gts = Vec::with_capacity(n);
                for i in 0..n {
                    let t_idx = ctx_len - 1 + i;
                    let a = get_transition_action(&space, &trans, t_idx, ep_idx)?;
                    let gt = split_ds
                        .get_frame(ep_idx, ctx_len + i)
                        .map_err(|e| world_data_error(e, data_path))?;
                    acts.push(a);
                    gts.push(fit_frame(gt, target_size));
                }
                (acts, Some(gts))
            }
        };
        (ctx_frames, ctx_actions, actions, gts, space, "dataset")
    };

    if let Some(ref out_dir) = args.out_dir {
        // Pre-check target PNG paths BEFORE creating the directory or running rollout steps.
        if out_dir.exists() {
            for step_num in 1..=actions.len() {
                let p = out_dir.join(format!("step_{step_num:04}.png"));
                if std::fs::symlink_metadata(&p).is_ok() {
                    return Err(rt_err(
                        "output_exists",
                        format!("{} already exists; omni rollout never overwrites", json::path(&p)),
                    )
                    .hint("pick a new --out-dir or delete existing step PNGs first"));
                }
            }
        }
        std::fs::create_dir_all(out_dir)
            .map_err(|e| io_err(format!("cannot create {}: {e}", json::path(out_dir))))?;
    }

    let t_all = Instant::now();
    let mut engine =
        OmniRolloutEngine::new(model, sample, args.seed).map_err(|e| omni_error("omni rollout", e))?;
    engine
        .reset_frames_with_actions(&ctx_frames, &ctx_actions, Some(mix_seed(&[args.seed, 0x0A11_2012])))
        .map_err(|e| omni_error("omni rollout", e))?;

    let mut total_step_ms = 0.0f64;
    let mut saved_frames = Vec::new();
    for (i, act) in actions.iter().enumerate() {
        let t0 = Instant::now();
        let step = engine.step(act).map_err(|e| omni_error("omni rollout", e))?;
        let frame = step.frame_image().map_err(|e| omni_error("omni rollout", e))?;
        let anticipated_raw = step
            .anticipated_detections(engine.omni_model(), &nms, DEFAULT_IOU_FUSION_ALPHA)
            .map_err(|e| omni_error("omni rollout", e))?;
        let reward = step.reward().map_err(|e| omni_error("omni rollout", e))?;
        let done = step.done().map_err(|e| omni_error("omni rollout", e))?;
        let done_prob = step.done_prob().map_err(|e| omni_error("omni rollout", e))?;
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        total_step_ms += step_ms;

        let anticipated =
            detections_to_scored_boxes(&anticipated_raw, &class_names, target_size, target_size);
        let step_psnr = gt_frames.as_ref().and_then(|gts| {
            psnr(&frame, &gts[i]).ok().map(|p| if p.is_finite() { p.clamp(0.0, 100.0) } else { 100.0 })
        });
        let done_str = done.map(done_label);
        let action_desc = describe_action(act, Some(&action_space));

        let frame_path = if let Some(ref out_dir) = args.out_dir {
            let p = out_dir.join(format!("step_{:04}.png", step.step));
            write_frame_png(&p, &frame)?;
            saved_frames.push(json::path(&p));
            Some(p)
        } else {
            None
        };

        let mut step_rec = json!({
            "event": "step",
            "step": step.step,
            "action": act,
            "action_desc": action_desc,
            "anticipated_detections": anticipated,
            "reward": reward,
            "done": done_str,
            "done_prob": done_prob,
            "psnr": step_psnr,
            "frame_path": frame_path.as_deref().map(json::path),
            "step_ms": step_ms,
        });
        folo_api::json::clean_floats(&mut step_rec);
        out.record(&step_rec);
        let rew_s = reward.map_or_else(String::new, |r| format!("  rew={r:+.3}"));
        let done_s = done_str.map_or_else(String::new, |d| format!("  done={d}"));
        let psnr_s = step_psnr.map_or_else(String::new, |p| format!("  psnr={p:.2}dB"));
        out.human(format!(
            "  step {:>3}  action={action_desc}  dets={:<3}{rew_s}{done_s}{psnr_s}  {step_ms:.2} ms",
            step.step,
            anticipated.len(),
        ));
    }

    let n = actions.len().max(1) as f64;
    let mean_step_ms = total_step_ms / n;
    let fps = if mean_step_ms > 0.0 { 1000.0 / mean_step_ms } else { 0.0 };
    let secs = t_all.elapsed().as_secs_f64();

    let mut done_rec = json!({
        "event": "done",
        "model": json::path(&args.model),
        "scale": meta.model.scale.as_str(),
        "source": source_kind,
        "env": env_name,
        "image": args.image.as_deref().map(json::path),
        "dataset": args.dataset.as_deref().map(json::path),
        "device": device_label(device),
        "tensor_cores": args.tensor_cores,
        "solver": solver_name(solver),
        "denoise_steps": denoise_steps,
        "horizon": actions.len(),
        "steps": actions.len(),
        "mean_step_ms": mean_step_ms,
        "fps": fps,
        "has_ground_truth": gt_frames.is_some(),
        "out_dir": args.out_dir.as_deref().map(json::path),
        "saved_frames": saved_frames,
        "seconds": secs,
    });
    folo_api::json::clean_floats(&mut done_rec);
    out.record(&done_rec);
    out.human(format!(
        "omni rollout ({source_kind}, {} {} steps)  {} step(s)  {mean_step_ms:.2} ms/step ({fps:.1} FPS) in {secs:.2}s",
        solver_name(solver),
        denoise_steps,
        actions.len(),
    ));
    Ok(())
}

fn get_transition_action(
    space: &ActionSpace,
    trans: &folo_data::world::EpisodeTransitions,
    idx: usize,
    ep_idx: usize,
) -> Result<Action, CliError> {
    match space {
        ActionSpace::Discrete { .. } => {
            trans.actions_discrete.get(idx).copied().map(Action::Discrete).ok_or_else(|| {
                rt_err(
                    "invalid_dataset",
                    format!("episode {ep_idx} is missing discrete action at transition {idx}"),
                )
            })
        }
        ActionSpace::Continuous { dim, .. } => {
            let range = idx.checked_mul(*dim).and_then(|start| start.checked_add(*dim).map(|end| start..end));
            range
                .and_then(|r| trans.actions_continuous.get(r))
                .map(|s| Action::Continuous(s.to_vec()))
                .ok_or_else(|| {
                    rt_err(
                        "invalid_dataset",
                        format!("episode {ep_idx} is missing continuous action at transition {idx}"),
                    )
                })
        }
    }
}

fn write_frame_png(path: &Path, img: &Image) -> Result<(), CliError> {
    let rgb = RgbImage::from_raw(img.width, img.height, img.data.clone())
        .ok_or_else(|| rt_err("internal", "predicted frame buffer size mismatch"))?;
    let mut buf = Cursor::new(Vec::new());
    rgb.write_to(&mut buf, ImageFormat::Png)
        .map_err(|e| io_err(format!("failed to encode PNG {}: {e}", json::path(path))))?;
    let mut output = OutputFile::new_explicit("omni rollout", path.to_path_buf())?;
    output.write_bytes(&buf.into_inner())?;
    output.publish()?;
    Ok(())
}
