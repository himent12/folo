//! `folo omni rl-train`: native DreamerV3/TD-MPC2 imagination Actor-Critic RL training
//! (`OmniRlTrainer`) inside a frozen pixel-space `FoloOmniModel` or latent-space
//! `LatentOmniModel` (with `--vae`), saving an `omni-rl` `.folo` policy file.

use std::path::Path;
use std::time::Instant;

use folo_api::json;
use folo_core::DType;
use folo_data::world::WorldDataset;
use folo_nn::Module;
use folo_omni::{
    LatentOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniModel, OmniRlTrainConfig, OmniRlTrainReport,
    OmniRlTrainer, save_omni_actor_critic,
};
use folo_world::SampleConfig;
use serde_json::json;

use crate::bench::{io_err, rt_err, usage_err};
use crate::cli::{OmniRlTrainArgs, bounds};
use crate::output::{CliError, Out};
use crate::world::vae::load_world_vae_model;
use crate::world::{
    describe_action_space, device_label, invalid_config, open_world_dataset, resolve_world_device,
    solver_name,
};

use super::plan::parse_objectives;
use super::{check_omni_action_space_compat, load_omni_model_any, load_omni_policy, omni_error};

pub(super) fn rl_train(args: OmniRlTrainArgs, out: Out) -> Result<(), CliError> {
    validate_rl_train_args(&args)?;

    let parsed_objs = parse_objectives(&args.objectives)?;
    if parsed_objs.extra_terminal_penalty > 0.0 || parsed_objs.planner_objectives.is_empty() {
        return Err(invalid_config(
            "`survive` terminal-penalty objective is only supported by `folo omni plan`; pass `neural-reward`, `approach`, `avoid`, `align-axis`, or `keep-visible` for `folo omni rl-train`",
        ));
    }

    let want_amp = args.amp && !args.no_amp;
    if want_amp {
        folo_gpu::context::request_tensor_cores();
    }
    let device = resolve_world_device("omni rl-train", &args.device)?;
    if want_amp {
        folo_vision::train::amp_support(device)
            .map_err(|e| crate::engine::engine_error("omni rl-train", e))?;
    }

    let (model, meta) = load_omni_model_any(&args.weights, device)?;
    if meta.model.latent_space && args.vae.is_none() {
        return Err(invalid_config(format!(
            "{} is a latent-space omni model (latent_channels={}); pass `--vae <PATH>` with the matching WorldVae",
            json::path(&args.weights),
            meta.model.latent_channels,
        ))
        .hint("pass `--vae <PATH>` pointing to the `.folo` WorldVae used to train this model"));
    }
    if !meta.model.latent_space && args.vae.is_some() {
        return Err(invalid_config(format!(
            "{} is a pixel-space omni model; omit `--vae` when training an RL policy on it",
            json::path(&args.weights),
        )));
    }

    let loaded = open_world_dataset(&args.dataset)?;
    if loaded.train.is_empty() {
        return Err(rt_err(
            "invalid_dataset",
            format!("{} has no training episodes", json::path(&args.dataset)),
        )
        .hint("generate a box-annotated dataset with `folo omni synth`"));
    }
    let train_ds = loaded.train;
    check_omni_action_space_compat(&meta, train_ds.action_space(), "dataset")?;

    let resume_policy = match &args.resume {
        Some(path) => {
            let (ac, ac_meta) = load_omni_policy(path, device)?;
            if let Some(hd) = args.hidden_dim
                && hd != ac_meta.config.hidden_dim
            {
                return Err(invalid_config(format!(
                    "cannot change `--hidden-dim` ({hd}) when resuming policy {} (hidden_dim={})",
                    json::path(path),
                    ac_meta.config.hidden_dim,
                )));
            }
            if let Some(k) = args.critics
                && k != ac_meta.config.num_critics
            {
                return Err(invalid_config(format!(
                    "cannot change `--critics` ({k}) when resuming policy {} (num_critics={})",
                    json::path(path),
                    ac_meta.config.num_critics,
                )));
            }
            Some(ac)
        }
        None => None,
    };

    let solver = args.solver.to_solver();
    let sample = SampleConfig::new(solver, args.steps);
    let train_cfg = OmniRlTrainConfig {
        iterations: args.iterations,
        batch_size: args.batch_size,
        imagination_horizon: args.horizon,
        gamma: args.gamma,
        lambda: args.lambda,
        actor_lr: args.actor_lr,
        critic_lr: args.critic_lr,
        offline_critic_weight: args.offline_critic_weight,
        bc_weight: args.bc_weight,
        objectives: parsed_objs.planner_objectives,
        sample,
        amp: want_amp,
        seed: args.seed,
        device,
        ..OmniRlTrainConfig::default()
    };
    train_cfg.validate().map_err(|e| omni_error("omni rl-train", e))?;

    let ac_cfg = if let Some(ref ac) = resume_policy {
        ac.config().clone()
    } else {
        let mut cfg = OmniActorCriticConfig::for_model(&meta.model);
        if let Some(hd) = args.hidden_dim {
            cfg = cfg.with_hidden_dim(hd);
        }
        if let Some(k) = args.critics {
            cfg = cfg.with_num_critics(k);
        }
        cfg.validate().map_err(|e| omni_error("omni rl-train", e))?;
        cfg
    };

    ensure_output_parent(&args.output)?;

    let action_space = train_ds.action_space().clone();
    let action_space_desc = describe_action_space(&action_space);
    out.human(format!(
        "training omni-rl policy ({}, latent={}, iters={}, B={}, H={}, hidden={}, critics={}, device={}, amp={})",
        meta.model.scale.as_str(),
        meta.model.latent_space,
        train_cfg.iterations,
        train_cfg.batch_size,
        train_cfg.imagination_horizon,
        ac_cfg.hidden_dim,
        ac_cfg.num_critics,
        device_label(device),
        train_cfg.amp,
    ));

    let t0 = Instant::now();
    let (trained_ac, report) = if let Some(ref vae_path) = args.vae {
        let (mut vae, _vae_meta) = load_world_vae_model(vae_path, device)?;
        let model_dtype = model.weight_dtype();
        if vae.weight_dtype() != model_dtype {
            vae.to_dtype(model_dtype).map_err(|e| omni_error("omni rl-train", e.into()))?;
        }
        if vae.weight_dtype() != DType::F32 && model_dtype == DType::F32 {
            vae.to_dtype(DType::F32).map_err(|e| omni_error("omni rl-train", e.into()))?;
        }
        vae.eval();
        let latent_model = LatentOmniModel::new(model, vae).map_err(|e| omni_error("omni rl-train", e))?;
        run_rl_trainer(latent_model, ac_cfg.clone(), resume_policy, &action_space, train_cfg, &train_ds)?
    } else {
        run_rl_trainer(model, ac_cfg.clone(), resume_policy, &action_space, train_cfg, &train_ds)?
    };
    let elapsed_s = t0.elapsed().as_secs_f64();

    let metrics_json = json!({
        "iterations_completed": report.iterations_completed,
        "actor_steps": report.actor_steps,
        "critic_steps": report.critic_steps,
        "final_critic_loss": report.final_critic_loss,
        "final_actor_loss": report.final_actor_loss,
        "final_imagined_return": report.final_imagined_return,
        "return_scale": report.return_scale,
    });
    save_omni_actor_critic(&args.output, &trained_ac, &action_space, Some(metrics_json))
        .map_err(|e| omni_error("omni rl-train", e))?;

    let mut rec = json!({
        "event": "done",
        "weights": json::path(&args.weights),
        "vae": args.vae.as_deref().map(json::path),
        "dataset": json::path(&args.dataset),
        "output": json::path(&args.output),
        "resume": args.resume.as_deref().map(json::path),
        "scale": meta.model.scale.as_str(),
        "latent_space": meta.model.latent_space,
        "device": device_label(device),
        "amp": want_amp,
        "action_space": action_space_desc,
        "objectives": parsed_objs.wire_specs,
        "solver": solver_name(solver),
        "denoise_steps": args.steps,
        "iterations": args.iterations,
        "batch_size": args.batch_size,
        "horizon": args.horizon,
        "hidden_dim": ac_cfg.hidden_dim,
        "critics": ac_cfg.num_critics,
        "report": report,
        "elapsed_s": elapsed_s,
    });
    folo_api::json::clean_floats(&mut rec);
    out.record(&rec);
    out.human(format!(
        "omni rl-train complete: {} iter(s), actor_steps={}, critic_steps={}, critic_loss={:.4}, actor_loss={:.4}, imagined_ret={:+.3} -> {} in {elapsed_s:.2}s",
        report.iterations_completed,
        report.actor_steps,
        report.critic_steps,
        report.final_critic_loss,
        report.final_actor_loss,
        report.final_imagined_return,
        json::path(&args.output),
    ));
    Ok(())
}

fn run_rl_trainer<M: OmniModel>(
    world_model: M,
    ac_cfg: OmniActorCriticConfig,
    resume_policy: Option<OmniActorCritic>,
    action_space: &folo_data::world::ActionSpace,
    train_cfg: OmniRlTrainConfig,
    dataset: &dyn WorldDataset,
) -> Result<(OmniActorCritic, OmniRlTrainReport), CliError> {
    let mut trainer = match resume_policy {
        Some(ac) => {
            OmniRlTrainer::with_actor_critic(world_model, ac, action_space.clone(), train_cfg, dataset)
                .map_err(|e| omni_error("omni rl-train", e))?
        }
        None => OmniRlTrainer::new(world_model, ac_cfg, train_cfg, dataset)
            .map_err(|e| omni_error("omni rl-train", e))?,
    };
    let report = trainer.train().map_err(|e| omni_error("omni rl-train", e))?;
    Ok((trainer.into_actor_critic(), report))
}

fn validate_rl_train_args(args: &OmniRlTrainArgs) -> Result<(), CliError> {
    if args.weights.as_os_str().is_empty() {
        return Err(usage_err("--weights path must not be empty"));
    }
    if args.dataset.as_os_str().is_empty() {
        return Err(usage_err("--dataset path must not be empty"));
    }
    if args.output.as_os_str().is_empty() {
        return Err(usage_err("--output path must not be empty"));
    }
    if args.output.is_dir() {
        return Err(invalid_config(format!(
            "--output {} is an existing directory; pass a `.folo` file path",
            json::path(&args.output)
        )));
    }
    if same_path(&args.output, &args.weights) {
        return Err(usage_err("--output must not overwrite --weights"));
    }
    if let Some(ref vae) = args.vae
        && same_path(&args.output, vae)
    {
        return Err(usage_err("--output must not overwrite --vae"));
    }
    let check_pos = |name: &str, v: usize| -> Result<(), CliError> {
        if !bounds::POSITIVE_INT.contains_u64(v as u64) {
            return Err(invalid_config(format!("{name} must be at least 1, got {v}")));
        }
        Ok(())
    };
    check_pos("--iterations", args.iterations)?;
    check_pos("--batch-size", args.batch_size)?;
    check_pos("--horizon", args.horizon)?;
    check_pos("--steps", args.steps)?;
    if let Some(hd) = args.hidden_dim {
        check_pos("--hidden-dim", hd)?;
    }
    if let Some(k) = args.critics
        && !bounds::OMNI_RL_CRITICS.contains_u64(k as u64)
    {
        return Err(invalid_config(format!(
            "--critics must be in 1..={}, got {k}",
            folo_omni::rl::MAX_RL_CRITICS
        )));
    }
    if !bounds::UNIT_INTERVAL.contains_f64(f64::from(args.gamma)) {
        return Err(invalid_config(format!("--gamma must be finite in 0..=1, got {}", args.gamma)));
    }
    if !bounds::UNIT_INTERVAL.contains_f64(f64::from(args.lambda)) {
        return Err(invalid_config(format!("--lambda must be finite in 0..=1, got {}", args.lambda)));
    }
    if !bounds::TRAIN_LR0.contains_f64(args.actor_lr) {
        return Err(invalid_config(format!("--actor-lr must be finite in (0, 10), got {}", args.actor_lr)));
    }
    if !bounds::TRAIN_LR0.contains_f64(args.critic_lr) {
        return Err(invalid_config(format!("--critic-lr must be finite in (0, 10), got {}", args.critic_lr)));
    }
    if !bounds::NON_NEGATIVE_FLOAT.contains_f64(f64::from(args.offline_critic_weight)) {
        return Err(invalid_config(format!(
            "--offline-critic-weight must be finite and >= 0, got {}",
            args.offline_critic_weight
        )));
    }
    if !bounds::NON_NEGATIVE_FLOAT.contains_f64(f64::from(args.bc_weight)) {
        return Err(invalid_config(format!("--bc-weight must be finite and >= 0, got {}", args.bc_weight)));
    }
    Ok(())
}

fn ensure_output_parent(path: &Path) -> Result<(), CliError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| io_err(format!("cannot create {}: {e}", json::path(parent))))?;
    }
    Ok(())
}

fn same_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (std::path::absolute(a), std::path::absolute(b)) {
        (Ok(aa), Ok(bb)) => aa == bb,
        _ => false,
    }
}
