//! `folo omni rl-train`: native DreamerV3/TD-MPC2 imagination Actor-Critic RL training
//! (`OmniRlTrainer`) inside a frozen pixel-space `FoloOmniModel` or latent-space
//! `LatentOmniModel` (with `--vae`), saving an `omni-rl` `.folo` policy file.

use std::path::{Path, PathBuf};
use std::time::Instant;

use folo_api::json;
use folo_data::world::WorldDataset;
use folo_nn::Module;
use folo_nn::io::FoloFile;
use folo_omni::{
    LatentOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniModel, OmniRlFeatureMode, OmniRlTrainConfig,
    OmniRlTrainReport, OmniRlTrainer, save_omni_actor_critic, vae_fingerprint,
};
use folo_world::{SampleConfig, WorldVae};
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
    if parsed_objs.has_survive || parsed_objs.planner_objectives.is_empty() {
        return Err(invalid_config(
            "`survive` terminal-penalty objective is only supported by `folo omni plan`; pass `neural-reward`, `approach`, `avoid`, `align-axis`, or `keep-visible` for `folo omni rl-train`",
        ));
    }

    let want_amp = args.amp && !args.no_amp;
    if want_amp || args.tensor_cores {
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
            if ac_meta.action_space != *train_ds.action_space() {
                return Err(invalid_config(format!(
                    "resumed policy {} action space ({}) does not match dataset action space ({})",
                    json::path(path),
                    describe_action_space(&ac_meta.action_space),
                    describe_action_space(train_ds.action_space()),
                )));
            }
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
            if let Some(fm) = args.feature_mode
                && fm.to_feature_mode() != ac_meta.config.feature_mode
            {
                return Err(invalid_config(format!(
                    "cannot change `--feature-mode` ({}) when resuming policy {} (feature_mode={:?})",
                    fm.as_str(),
                    json::path(path),
                    ac_meta.config.feature_mode,
                )));
            }
            if args.q_critic && !ac_meta.config.use_q_critic {
                return Err(invalid_config(format!(
                    "cannot enable `--q-critic` when resuming V-critic policy {}",
                    json::path(path),
                )));
            }
            if args.no_q_critic && ac_meta.config.use_q_critic {
                return Err(invalid_config(format!(
                    "cannot pass `--no-q-critic` when resuming Q-critic policy {}",
                    json::path(path),
                )));
            }
            if let Some(g) = args.simnorm_groups
                && g != ac_meta.config.simnorm_groups
            {
                return Err(invalid_config(format!(
                    "cannot change `--simnorm-groups` ({g}) when resuming policy {} (simnorm_groups={})",
                    json::path(path),
                    ac_meta.config.simnorm_groups,
                )));
            }
            Some(ac)
        }
        None => None,
    };

    let is_explicit = |id: &str| args.explicit.iter().any(|k| k == id);
    let solver = args.solver.to_solver();
    let sample = SampleConfig::new(solver, args.steps);
    let mut train_cfg = if args.sota { OmniRlTrainConfig::sota() } else { OmniRlTrainConfig::default() };
    train_cfg.iterations = args.iterations;
    train_cfg.batch_size = args.batch_size;
    train_cfg.imagination_horizon = args.horizon;
    train_cfg.gamma = args.gamma;
    train_cfg.lambda = args.lambda;
    if !args.sota || is_explicit("actor_lr") {
        train_cfg.actor_lr = args.actor_lr;
    }
    if !args.sota || is_explicit("critic_lr") {
        train_cfg.critic_lr = args.critic_lr;
    }
    train_cfg.offline_critic_weight = args.offline_critic_weight;
    train_cfg.bc_weight = args.bc_weight;
    train_cfg.objectives = parsed_objs.planner_objectives;
    train_cfg.sample = sample;
    train_cfg.amp = want_amp;
    train_cfg.seed = args.seed;
    train_cfg.device = device;
    train_cfg.validate().map_err(|e| omni_error("omni rl-train", e))?;

    let ac_cfg = if let Some(ref ac) = resume_policy {
        ac.config().clone()
    } else {
        let mut cfg = if args.sota {
            OmniActorCriticConfig::sota_for_model(&meta.model)
        } else {
            OmniActorCriticConfig::for_model(&meta.model)
        };
        if let Some(fm) = args.feature_mode {
            let mode = fm.to_feature_mode();
            cfg = cfg
                .with_feature_mode(mode)
                .with_feature_dim(OmniActorCriticConfig::feature_dim_for_model_mode(&meta.model, mode));
        }
        if args.q_critic {
            cfg = cfg.with_q_critic(true);
        } else if args.no_q_critic {
            cfg = cfg.with_q_critic(false);
        }
        if let Some(g) = args.simnorm_groups {
            cfg = cfg.with_simnorm_groups(g);
        }
        if let Some(hd) = args.hidden_dim {
            cfg = cfg.with_hidden_dim(hd);
        }
        if let Some(k) = args.critics {
            cfg = cfg.with_num_critics(k);
        }
        cfg.validate().map_err(|e| omni_error("omni rl-train", e))?;
        cfg
    };
    let feature_mode_label = match ac_cfg.feature_mode {
        OmniRlFeatureMode::LegacyPool => "legacy",
        OmniRlFeatureMode::GeoSpatial => "geospatial",
    };

    let action_space = train_ds.action_space().clone();
    let action_space_desc = describe_action_space(&action_space);
    out.human(format!(
        "training omni-rl policy ({}, latent={}, sota={}, features={}, q_critic={}, simnorm={}, bins={}, iters={}, B={}, H={}, hidden={}, critics={}, device={}, amp={})",
        meta.model.scale.as_str(),
        meta.model.latent_space,
        args.sota,
        feature_mode_label,
        ac_cfg.use_q_critic,
        ac_cfg.simnorm_groups,
        ac_cfg.twohot.num_bins,
        train_cfg.iterations,
        train_cfg.batch_size,
        train_cfg.imagination_horizon,
        ac_cfg.hidden_dim,
        ac_cfg.num_critics,
        device_label(device),
        train_cfg.amp,
    ));

    let actor_lr = train_cfg.actor_lr;
    let critic_lr = train_cfg.critic_lr;
    let t0 = Instant::now();
    let (trained_ac, report) = if let Some(ref vae_path) = args.vae {
        let (mut vae, _vae_meta) = load_world_vae_model(vae_path, device)?;
        validate_latent_vae_against_weights(&args.weights, &vae)?;
        let model_dtype = model.weight_dtype();
        if vae.weight_dtype() != model_dtype {
            vae.to_dtype(model_dtype).map_err(|e| omni_error("omni rl-train", e.into()))?;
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
    ensure_output_parent(&args.output)?;
    check_output_not_overwriting_inputs(&args)?;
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
        "tensor_cores": want_amp || args.tensor_cores,
        "sota": args.sota,
        "feature_mode": feature_mode_label,
        "use_q_critic": ac_cfg.use_q_critic,
        "simnorm_groups": ac_cfg.simnorm_groups,
        "twohot_bins": ac_cfg.twohot.num_bins,
        "action_space": action_space_desc,
        "objectives": parsed_objs.wire_specs,
        "solver": solver_name(solver),
        "denoise_steps": args.steps,
        "iterations": args.iterations,
        "batch_size": args.batch_size,
        "horizon": args.horizon,
        "actor_lr": actor_lr,
        "critic_lr": critic_lr,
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
    if let Some(ref vae) = args.vae
        && vae.as_os_str().is_empty()
    {
        return Err(usage_err("--vae path must not be empty"));
    }
    if let Some(ref resume) = args.resume
        && resume.as_os_str().is_empty()
    {
        return Err(usage_err("--resume path must not be empty"));
    }
    if args.output.is_dir() {
        return Err(invalid_config(format!(
            "--output {} is an existing directory; pass a `.folo` file path",
            json::path(&args.output)
        )));
    }
    check_output_not_overwriting_inputs(args)?;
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

/// When `--weights` carries latent training checkpoint metadata (`folo.omni.vae_latent_scale`
/// and/or `folo.omni.vae_fingerprint`), verify the loaded [`WorldVae`] matches before RL training.
fn validate_latent_vae_against_weights(weights_path: &Path, vae: &WorldVae) -> Result<(), CliError> {
    let file = FoloFile::open(weights_path).map_err(|e| omni_error("omni rl-train", e.into()))?;
    let Some(cm) = file.as_custom_metadata() else {
        return Ok(());
    };
    if let Some(raw_scale) = cm.extra.get("folo.omni.vae_latent_scale") {
        let saved_scale = raw_scale.parse::<f32>().ok().filter(|v| v.is_finite()).ok_or_else(|| {
            invalid_config(format!(
                "{} has invalid `folo.omni.vae_latent_scale` metadata {raw_scale:?}",
                json::path(weights_path)
            ))
        })?;
        if vae.config().latent_scale.to_bits() != saved_scale.to_bits() {
            return Err(invalid_config(format!(
                "--vae latent_scale {} does not match {} latent_scale {saved_scale}",
                vae.config().latent_scale,
                json::path(weights_path)
            )));
        }
    }
    if let Some(raw_fp) = cm.extra.get("folo.omni.vae_fingerprint") {
        let saved_fp = raw_fp.parse::<u64>().map_err(|_| {
            invalid_config(format!(
                "{} has invalid `folo.omni.vae_fingerprint` metadata {raw_fp:?}",
                json::path(weights_path)
            ))
        })?;
        let cur_fp = vae_fingerprint(vae).map_err(|e| omni_error("omni rl-train", e))?;
        if cur_fp != saved_fp {
            return Err(invalid_config(format!(
                "--vae config or weights do not match {} (WorldVae fingerprint mismatch)",
                json::path(weights_path)
            )));
        }
    }
    Ok(())
}

fn resolve_target_path(path: &Path) -> PathBuf {
    use std::path::Component;
    if let Ok(canon) = std::fs::canonicalize(path) {
        return canon;
    }
    let abs = if path.is_relative() {
        std::env::current_dir().map(|cwd| cwd.join(path)).unwrap_or_else(|_| path.to_path_buf())
    } else {
        path.to_path_buf()
    };
    // Walk left-to-right, canonicalizing each existing prefix BEFORE collapsing `..` so symlinks
    // followed by `..` resolve relative to the symlink target rather than lexically.
    let mut cur = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if let Ok(canon) = std::fs::canonicalize(&cur) {
                    cur = canon;
                }
                if matches!(cur.components().next_back(), Some(Component::Normal(_))) {
                    cur.pop();
                } else if !cur.has_root() {
                    cur.push(comp);
                }
            }
            Component::Normal(part) => {
                cur.push(part);
                if let Ok(canon) = std::fs::canonicalize(&cur) {
                    cur = canon;
                }
            }
            other => {
                cur.push(other.as_os_str());
                if cur.has_root()
                    && let Ok(canon) = std::fs::canonicalize(&cur)
                {
                    cur = canon;
                }
            }
        }
    }
    std::fs::canonicalize(&cur).unwrap_or(cur)
}

fn check_output_not_overwriting_inputs(args: &OmniRlTrainArgs) -> Result<(), CliError> {
    if same_target_path(&args.weights, &args.output) {
        return Err(usage_err("--output must not overwrite --weights"));
    }
    if let Some(ref vae) = args.vae
        && same_target_path(vae, &args.output)
    {
        return Err(usage_err("--output must not overwrite --vae"));
    }
    if same_target_path(&args.dataset, &args.output) {
        return Err(usage_err("--output must not overwrite --dataset"));
    }
    let resolved_ds = resolve_target_path(&args.dataset);
    let ds_root = if resolved_ds.is_dir() { Some(resolved_ds.as_path()) } else { resolved_ds.parent() };
    if let Some(root) = ds_root {
        if same_target_path(&root.join("world.yaml"), &args.output) {
            return Err(usage_err("--output must not overwrite --dataset manifest `world.yaml`"));
        }
        for sidecar in ["train_boxes.json", "val_boxes.json"] {
            let p = root.join(sidecar);
            if p.exists() && same_target_path(&p, &args.output) {
                return Err(usage_err(format!("--output must not overwrite --dataset sidecar `{sidecar}`")));
            }
        }
    }
    Ok(())
}

fn same_target_path(existing_input: &Path, output: &Path) -> bool {
    let a = resolve_target_path(existing_input);
    let b = resolve_target_path(output);
    #[cfg(windows)]
    {
        a == b || a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
    }
    #[cfg(not(windows))]
    {
        a == b
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_test_support::TestDir;

    #[test]
    fn same_target_path_detects_parent_aliases_and_case_variants() {
        let dir = TestDir::new("cli-omni-rl-same-path");
        let existing = dir.join("model.folo");
        std::fs::write(&existing, b"stub").unwrap();

        let via_parent = dir.join("nested").join("..").join("model.folo");
        assert!(same_target_path(&existing, &via_parent));
        assert!(!same_target_path(&existing, &dir.join("policy.folo")));

        #[cfg(unix)]
        {
            let models_sub = dir.join("models").join("sub");
            let work = dir.join("work");
            std::fs::create_dir_all(&models_sub).unwrap();
            std::fs::create_dir_all(&work).unwrap();
            let real_weights = dir.join("models").join("model.folo");
            std::fs::write(&real_weights, b"stub").unwrap();
            let link = work.join("link");
            std::os::unix::fs::symlink(&models_sub, &link).unwrap();
            // `/work/link/../new/../model.folo` resolves through `link -> /models/sub` to
            // `/models/model.folo` even when `new` does not exist yet.
            let aliased = link.join("..").join("new").join("..").join("model.folo");
            assert!(same_target_path(&real_weights, &aliased));
            assert!(!same_target_path(&real_weights, &work.join("model.folo")));
        }

        #[cfg(windows)]
        {
            let upper = dir.join("MODEL.FOLO");
            assert!(same_target_path(&existing, &upper));
            let non_existing_a = dir.join("missing.folo");
            let non_existing_b = dir.join("MISSING.FOLO");
            assert!(same_target_path(&non_existing_a, &non_existing_b));
        }
    }
}
