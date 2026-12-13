//! `folo omni rl-fit` fits a greedy actor from logged motion and rewards.
//! `folo omni rl-train` provides DreamerV3/TD-MPC2 imagination actor-critic training
//! (`OmniRlTrainer`) inside a frozen pixel-space `FoloOmniModel` or latent-space
//! `LatentOmniModel` (with `--vae`), saving an `omni-rl` `.folo` policy file.

use std::path::{Path, PathBuf};
use std::time::Instant;

use folo_api::json;
use folo_data::world::{LoadedWorldDataset, WorldDataset};
use folo_nn::Module;
use folo_nn::io::FoloFile;
use folo_omni::{
    FoloOmniModel, LatentOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniModel, OmniRlFeatureMode,
    OmniRlTrainConfig, OmniRlTrainReport, OmniRlTrainer, OmniWeightsMeta, save_omni_actor_critic,
    vae_fingerprint,
};
use folo_world::{SampleConfig, WorldVae};
use serde_json::json;

use crate::bench::usage_err;
use crate::cli::{OmniRlFitArgs, OmniRlTrainArgs, bounds};
use crate::dataset::canonical_target;
use crate::output::{CliError, Out};
use crate::world::vae::load_world_vae_model;
use crate::world::{
    check_bound_f64, check_bound_u64, check_non_empty_path, check_non_neg_f32, check_pos, check_unit_f32,
    describe_action_space, device_label, ensure_parent_dir, invalid_config, open_world_dataset,
    require_non_empty_train, resolve_world_device, solver_name,
};

use super::plan::parse_objectives;
use super::{check_omni_action_space_compat, load_omni_model_any, load_omni_policy, omni_error};

pub(super) fn rl_fit(args: OmniRlFitArgs, out: Out) -> Result<(), CliError> {
    const CMD: &str = "omni rl-fit";
    let check_paths = || check_policy_paths(&args.weights, args.vae.as_deref(), &args.dataset, &args.output);
    check_paths()?;
    if args.tensor_cores {
        folo_gpu::context::request_tensor_cores();
    }
    let device = resolve_world_device(CMD, &args.device)?;
    let (model, meta) = load_rl_world(&args.weights, args.vae.as_deref(), device)?;
    let data = open_world_dataset(&args.dataset)?;
    require_non_empty_train(&data, &args.dataset, "supply recorded episodes with rewards and actions")?;
    let train = &data.train;
    check_omni_action_space_compat(&meta, train.action_space(), "dataset")?;
    let check_dataset = || check_fit_output(&data, &args.output);
    check_dataset()?;
    let start = Instant::now();
    let policy = if let Some(vae) = &args.vae {
        let latent = with_vae(model, &args.weights, vae, CMD)?;
        OmniActorCritic::fit_from_motion(&latent, train)
    } else {
        OmniActorCritic::fit_from_motion(&model, train)
    }
    .map_err(|e| omni_error(CMD, e))?;
    let elapsed = start.elapsed().as_secs_f64();
    ensure_parent_dir(&args.output)?;
    check_paths()?;
    check_dataset()?;
    let metrics = json!({"method": "motion", "episodes": train.len(), "critic_trained": false});
    save_omni_actor_critic(&args.output, &policy, train.action_space(), Some(metrics))
        .map_err(|e| omni_error(CMD, e))?;

    out.record(&json!({
        "event": "done",
        "weights": json::path(&args.weights),
        "vae": args.vae.as_deref().map(json::path),
        "dataset": json::path(&args.dataset),
        "output": json::path(&args.output),
        "scale": meta.model.scale.as_str(),
        "latent_space": meta.model.latent_space,
        "device": device_label(device),
        "tensor_cores": args.tensor_cores,
        "method": "motion",
        "episodes": train.len(),
        "action_space": describe_action_space(train.action_space()),
        "feature_mode": "relations",
        "hidden_dim": policy.config().hidden_dim,
        "parameters": policy.num_parameters(),
        "critic_trained": false,
        "elapsed_s": elapsed,
    }));
    out.human(format!(
        "Fitted greedy actor from {} episodes in {elapsed:.2}s. Saved {} with an untrained value critic.",
        train.len(),
        json::path(&args.output),
    ));
    Ok(())
}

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

    let (model, meta) = load_rl_world(&args.weights, args.vae.as_deref(), device)?;
    let loaded = open_world_dataset(&args.dataset)?;
    require_non_empty_train(
        &loaded,
        &args.dataset,
        "generate a box-annotated dataset with `folo omni synth`",
    )?;
    let train_ds = loaded.train;
    check_omni_action_space_compat(&meta, train_ds.action_space(), "dataset")?;

    let resume_policy = match &args.resume {
        Some(path) => {
            let (ac, ac_meta) = load_omni_policy(path, device)?;
            let p = json::path(path);
            if ac_meta.action_space != *train_ds.action_space() {
                return Err(invalid_config(format!(
                    "resumed policy {p} action space ({}) does not match dataset action space ({})",
                    describe_action_space(&ac_meta.action_space),
                    describe_action_space(train_ds.action_space()),
                )));
            }
            let c = &ac_meta.config;
            let mismatch = |flag: &str, got: &str, field: &str, saved: &str| {
                invalid_config(format!(
                    "cannot change `{flag}` ({got}) when resuming policy {p} ({field}={saved})"
                ))
            };
            if let Some(hd) = args.hidden_dim
                && hd != c.hidden_dim
            {
                return Err(mismatch(
                    "--hidden-dim",
                    &hd.to_string(),
                    "hidden_dim",
                    &c.hidden_dim.to_string(),
                ));
            }
            if let Some(k) = args.critics
                && k != c.num_critics
            {
                return Err(mismatch("--critics", &k.to_string(), "num_critics", &c.num_critics.to_string()));
            }
            if let Some(fm) = args.feature_mode
                && fm.to_feature_mode() != c.feature_mode
            {
                return Err(mismatch(
                    "--feature-mode",
                    fm.as_str(),
                    "feature_mode",
                    &format!("{:?}", c.feature_mode),
                ));
            }
            if args.q_critic && !c.use_q_critic {
                return Err(invalid_config(format!(
                    "cannot enable `--q-critic` when resuming V-critic policy {p}"
                )));
            }
            if args.no_q_critic && c.use_q_critic {
                return Err(invalid_config(format!(
                    "cannot pass `--no-q-critic` when resuming Q-critic policy {p}"
                )));
            }
            if let Some(g) = args.simnorm_groups
                && g != c.simnorm_groups
            {
                return Err(mismatch(
                    "--simnorm-groups",
                    &g.to_string(),
                    "simnorm_groups",
                    &c.simnorm_groups.to_string(),
                ));
            }
            Some(ac)
        }
        None => None,
    };

    let is_explicit = |id: &str| args.explicit.iter().any(|k| k == id);
    let solver = args.solver.to_solver();
    let sample = SampleConfig::new(solver, args.steps).with_deterministic_init(args.ranked);
    let mut train_cfg = if args.ranked {
        OmniRlTrainConfig::ranked_for_model(&meta.model)
    } else if args.sota {
        OmniRlTrainConfig::sota()
    } else {
        OmniRlTrainConfig::default()
    };
    train_cfg.iterations = args.iterations;
    if !args.ranked || is_explicit("batch_size") {
        train_cfg.batch_size = args.batch_size;
    }
    if !args.ranked || is_explicit("horizon") {
        train_cfg.imagination_horizon = args.horizon;
    }
    if !args.ranked || is_explicit("gamma") {
        train_cfg.gamma = args.gamma;
    }
    train_cfg.lambda = args.lambda;
    if !(args.sota || args.ranked) || is_explicit("actor_lr") {
        train_cfg.actor_lr = args.actor_lr;
    }
    if !(args.sota || args.ranked) || is_explicit("critic_lr") {
        train_cfg.critic_lr = args.critic_lr;
    }
    train_cfg.offline_critic_weight = args.offline_critic_weight;
    train_cfg.relation_weight = args.relation_weight;
    if !args.ranked || is_explicit("bc_weight") {
        train_cfg.bc_weight = args.bc_weight;
    }
    train_cfg.objectives = parsed_objs.planner_objectives;
    train_cfg.sample = sample;
    train_cfg.amp = want_amp;
    train_cfg.seed = args.seed;
    train_cfg.device = device;
    train_cfg.validate().map_err(|e| omni_error("omni rl-train", e))?;

    let ac_cfg = if let Some(ref ac) = resume_policy {
        ac.config().clone()
    } else {
        let mut cfg = if args.ranked {
            OmniActorCriticConfig::ranked_for_model(&meta.model)
        } else if args.sota {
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
        OmniRlFeatureMode::ObjectRelations => "relations",
    };

    let action_space = train_ds.action_space().clone();
    let action_space_desc = describe_action_space(&action_space);
    out.human(format!(
        "training omni-rl policy ({}, latent={}, sota={}, ranked={}, features={}, q_critic={}, simnorm={}, bins={}, iters={}, B={}, H={}, hidden={}, critics={}, device={}, amp={})",
        meta.model.scale.as_str(),
        meta.model.latent_space,
        args.sota,
        args.ranked,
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

    let batch_size = train_cfg.batch_size;
    let horizon = train_cfg.imagination_horizon;
    let actor_lr = train_cfg.actor_lr;
    let critic_lr = train_cfg.critic_lr;
    let t0 = Instant::now();
    let (trained_ac, report) = if let Some(ref vae_path) = args.vae {
        let latent_model = with_vae(model, &args.weights, vae_path, "omni rl-train")?;
        run_rl_trainer(latent_model, ac_cfg.clone(), resume_policy, &action_space, train_cfg, &train_ds)?
    } else {
        run_rl_trainer(model, ac_cfg.clone(), resume_policy, &action_space, train_cfg, &train_ds)?
    };
    let elapsed_s = t0.elapsed().as_secs_f64();
    if args.relation_weight > 0.0 && !report.relation_prior_active {
        out.human("skipped relation guidance because replay did not support a directional preference");
    }

    let metrics_json = json!({
        "iterations_completed": report.iterations_completed,
        "actor_steps": report.actor_steps,
        "critic_steps": report.critic_steps,
        "final_critic_loss": report.final_critic_loss,
        "final_actor_loss": report.final_actor_loss,
        "final_imagined_return": report.final_imagined_return,
        "return_scale": report.return_scale,
    });
    ensure_parent_dir(&args.output)?;
    check_policy_paths(&args.weights, args.vae.as_deref(), &args.dataset, &args.output)?;
    save_omni_actor_critic(&args.output, &trained_ac, &action_space, Some(metrics_json))
        .map_err(|e| omni_error("omni rl-train", e))?;

    out.record(&json!({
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
        "ranked": args.ranked,
        "relation_weight": args.relation_weight,
        "feature_mode": feature_mode_label,
        "use_q_critic": ac_cfg.use_q_critic,
        "simnorm_groups": ac_cfg.simnorm_groups,
        "twohot_bins": ac_cfg.twohot.num_bins,
        "action_space": action_space_desc,
        "objectives": parsed_objs.wire_specs,
        "solver": solver_name(solver),
        "denoise_steps": args.steps,
        "iterations": args.iterations,
        "batch_size": batch_size,
        "horizon": horizon,
        "actor_lr": actor_lr,
        "critic_lr": critic_lr,
        "hidden_dim": ac_cfg.hidden_dim,
        "critics": ac_cfg.num_critics,
        "report": report,
        "elapsed_s": elapsed_s,
    }));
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

fn load_rl_world(
    weights: &Path,
    vae: Option<&Path>,
    device: folo_core::Device,
) -> Result<(FoloOmniModel, OmniWeightsMeta), CliError> {
    let (model, meta) = load_omni_model_any(weights, device)?;
    if meta.model.latent_space && vae.is_none() {
        return Err(invalid_config(format!(
            "{} is a latent-space omni model (latent_channels={}); pass `--vae <PATH>` with the matching WorldVae",
            json::path(weights),
            meta.model.latent_channels,
        ))
        .hint("pass `--vae <PATH>` pointing to the `.folo` WorldVae used to train this model"));
    }
    if !meta.model.latent_space && vae.is_some() {
        return Err(invalid_config(format!(
            "{} is a pixel-space omni model; omit `--vae` when training an RL policy on it",
            json::path(weights),
        )));
    }
    Ok((model, meta))
}

fn with_vae(
    model: FoloOmniModel,
    weights: &Path,
    vae_path: &Path,
    command: &str,
) -> Result<LatentOmniModel, CliError> {
    let (mut vae, _vae_meta) = load_world_vae_model(vae_path, model.device())?;
    validate_latent_vae_against_weights(weights, &vae, command)?;
    let model_dtype = model.weight_dtype();
    if vae.weight_dtype() != model_dtype {
        vae.to_dtype(model_dtype).map_err(|e| omni_error(command, e.into()))?;
    }
    vae.eval();
    LatentOmniModel::new(model, vae).map_err(|e| omni_error(command, e))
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
    check_policy_paths(&args.weights, args.vae.as_deref(), &args.dataset, &args.output)?;
    if let Some(ref resume) = args.resume {
        check_non_empty_path("--resume", resume)?;
    }
    for (flag, v) in [
        ("--iterations", args.iterations),
        ("--batch-size", args.batch_size),
        ("--horizon", args.horizon),
        ("--steps", args.steps),
    ] {
        check_pos(flag, v as u64)?;
    }
    if let Some(hd) = args.hidden_dim {
        check_pos("--hidden-dim", hd as u64)?;
    }
    if let Some(k) = args.critics {
        check_bound_u64(
            "--critics",
            k as u64,
            bounds::OMNI_RL_CRITICS,
            &format!("in 1..={}", folo_omni::rl::MAX_RL_CRITICS),
        )?;
    }
    check_unit_f32("--gamma", args.gamma)?;
    check_unit_f32("--lambda", args.lambda)?;
    check_bound_f64("--actor-lr", args.actor_lr, bounds::TRAIN_LR0, "in (0, 10)")?;
    check_bound_f64("--critic-lr", args.critic_lr, bounds::TRAIN_LR0, "in (0, 10)")?;
    check_non_neg_f32("--offline-critic-weight", args.offline_critic_weight)?;
    check_non_neg_f32("--bc-weight", args.bc_weight)?;
    check_non_neg_f32("--relation-weight", args.relation_weight)?;
    Ok(())
}

/// When `--weights` carries latent training checkpoint metadata (`folo.omni.vae_latent_scale`
/// and/or `folo.omni.vae_fingerprint`), verify the loaded [`WorldVae`] matches before RL training.
fn validate_latent_vae_against_weights(
    weights_path: &Path,
    vae: &WorldVae,
    command: &str,
) -> Result<(), CliError> {
    let file = FoloFile::open(weights_path).map_err(|e| omni_error(command, e.into()))?;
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
        let cur_fp = vae_fingerprint(vae).map_err(|e| omni_error(command, e))?;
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
    canonical_target(path).unwrap_or_else(|| path.to_path_buf())
}

fn check_fit_output(data: &LoadedWorldDataset, output: &Path) -> Result<(), CliError> {
    let target = resolve_target_path(output);
    for source in &data.sources {
        let path = resolve_target_path(source);
        if same_resolved_path(&path, &target) {
            return Err(usage_err("--output must not overwrite a dataset file"));
        }
        // A loose split treats new subdirectories as episodes. Also check
        // missing parents that create_dir_all could create on the way to `..`.
        if source.is_dir()
            && (target.starts_with(&path)
                || output
                    .ancestors()
                    .skip(1)
                    .take_while(|p| !p.exists())
                    .any(|p| resolve_target_path(p).starts_with(&path)))
        {
            return Err(usage_err("--output must be outside loose replay split directories"));
        }
    }
    // A loose frame or step log can itself be a link to a file outside the
    // split. No need to scan the paths of every frame for a new output.
    if output.exists()
        && data
            .loose_episode_files()
            .any(|file| std::fs::canonicalize(file).is_ok_and(|path| same_resolved_path(&path, &target)))
    {
        return Err(usage_err("--output must not overwrite a replay episode file"));
    }
    Ok(())
}

fn check_policy_paths(
    weights: &Path,
    vae: Option<&Path>,
    dataset: &Path,
    output: &Path,
) -> Result<(), CliError> {
    check_non_empty_path("--weights", weights)?;
    check_non_empty_path("--dataset", dataset)?;
    check_non_empty_path("--output", output)?;
    if let Some(vae) = vae {
        check_non_empty_path("--vae", vae)?;
    }
    if output.is_dir() {
        return Err(invalid_config(format!(
            "--output {} is an existing directory; pass a `.folo` file path",
            json::path(output)
        )));
    }
    if same_target_path(weights, output) {
        return Err(usage_err("--output must not overwrite --weights"));
    }
    if let Some(vae) = vae
        && same_target_path(vae, output)
    {
        return Err(usage_err("--output must not overwrite --vae"));
    }
    if same_target_path(dataset, output) {
        return Err(usage_err("--output must not overwrite --dataset"));
    }
    // Like locate_world, resolve sidecars beside the supplied manifest, even
    // when that manifest is a symlink to a file in another directory.
    let ds_root = if dataset.is_dir() { Some(dataset) } else { dataset.parent() };
    if let Some(root) = ds_root {
        if same_target_path(&root.join("world.yaml"), output) {
            return Err(usage_err("--output must not overwrite --dataset manifest `world.yaml`"));
        }
        for sidecar in ["train_boxes.json", "val_boxes.json", "test_boxes.json"] {
            let p = root.join(sidecar);
            if p.exists() && same_target_path(&p, output) {
                return Err(usage_err(format!("--output must not overwrite --dataset sidecar `{sidecar}`")));
            }
        }
    }
    Ok(())
}

fn same_target_path(existing_input: &Path, output: &Path) -> bool {
    same_resolved_path(&resolve_target_path(existing_input), &resolve_target_path(output))
}

fn same_resolved_path(a: &Path, b: &Path) -> bool {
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

            let manifest = work.join("world.yaml");
            let config = dir.join("world.yaml");
            let sidecar = work.join("test_boxes.json");
            std::fs::write(&config, b"stub").unwrap();
            std::os::unix::fs::symlink(config, &manifest).unwrap();
            std::fs::write(&sidecar, b"stub").unwrap();
            assert!(check_policy_paths(&real_weights, None, &manifest, &sidecar).is_err());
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
