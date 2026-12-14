//! Real multi-environment RL training execution (`FoloOmniModel` / `LatentOmniModel`, transfer from
//! Vision/World checkpoints, quick dynamics adaptation, `OmniRlTrainer` + Dyna online rollouts, greedy
//! per-env evaluation, and `omni-rl` `.folo` policy export).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use folo_api::{
    OmniPlanObjective, OmniTrainMode, RlBaseModelKind, RlEnv, RlEnvScore, RlPreset, RlRunConfig,
    RlRunIteration, RlRunPhase, RlTransferSummary,
};
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::world::{
    Action, ActionSpace, DoneFlag, Environment, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset,
    ResizeMode, resize_frame,
};
use folo_data::{Split, mix_seed};
use folo_nn::Module;
use folo_nn::io::FoloFile;
use folo_omni::{
    FoloOmniModel, LatentOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniAdaptScope, OmniError,
    OmniModel, OmniModelConfig, OmniObjectiveConfig, OmniRlTrainConfig, OmniRlTrainer, OmniScale,
    OmniTrainConfig, OmniTrainer, OmniWeightsMeta, load_omni_actor_critic, load_omni_weights,
    save_omni_actor_critic, transfer_from_world_or_vision,
};
use folo_world::{
    OdeSolver, SampleConfig, WorldActionConfig, WorldScale, inspect_world_meta, load_world_vae,
};

use crate::engine;
use crate::error::Result;

use super::base_models::ResolvedBaseModel;
use super::envs::RlEnvs;
use super::policies::{RegisterTrainedPolicy, RlPolicies};
use super::runs::RlRunEntry;
use super::{err_invalid_config, from_data_action_space, omni_error};

pub(super) const MAX_COLLECT_STEPS: usize = 64;
pub(super) const EVAL_EPISODES_PER_ENV: usize = 2;

/// Effective per-episode step limit shared by preflight replay budgeting and rollout collection.
pub(super) fn effective_collect_steps(max_steps: u32) -> u32 {
    max_steps.clamp(4, MAX_COLLECT_STEPS as u32)
}

enum PreparedOmni {
    Pixel {
        model: Box<FoloOmniModel>,
        resumed_ac: Option<Box<OmniActorCritic>>,
        parent_omni_path: Option<PathBuf>,
        needs_adapt: bool,
        adapt_scope: OmniAdaptScope,
    },
    Latent {
        model: Box<LatentOmniModel>,
        resumed_ac: Option<Box<OmniActorCritic>>,
        parent_omni_path: Option<PathBuf>,
    },
}

struct InstantiatedEnv {
    env: Box<dyn Environment>,
    meta: RlEnv,
    classes: Vec<String>,
}

struct GpuReleaseGuard(Device);

impl Drop for GpuReleaseGuard {
    fn drop(&mut self) {
        engine::release_gpu_memory(self.0);
    }
}

/// Executes one RL run end-to-end. Returns `Ok(Some(policy_id))` on completion, `Ok(None)` if stopped.
pub(super) fn execute_rl_run(
    entry: &RlRunEntry,
    base: &ResolvedBaseModel,
    envs_store: &RlEnvs,
    policies: &RlPolicies,
) -> Result<Option<String>> {
    if entry.stop_requested() {
        return Ok(None);
    }
    entry.mark_running();
    let run_snap = entry.run();
    let cfg = run_snap.config.clone();
    let t0 = Instant::now();

    let device = engine::resolve(&cfg.device)?;
    let _gpu_guard = GpuReleaseGuard(device);
    let mut envs = instantiate_all(envs_store, &cfg.env_ids)?;
    let action_space = envs[0].env.action_space();
    let action_cfg = WorldActionConfig::from_action_space(&action_space)
        .map_err(|e| err_invalid_config(format!("action_space: {e}")))?;

    // Merge classes across base model and all selected environments.
    let mut merged_classes = Vec::new();
    for c in &base.model.classes {
        if !c.trim().is_empty() && !merged_classes.contains(c) {
            merged_classes.push(c.clone());
        }
    }
    for e in &envs {
        for c in &e.classes {
            if !c.trim().is_empty() && !merged_classes.contains(c) {
                merged_classes.push(c.clone());
            }
        }
    }
    if merged_classes.is_empty() {
        merged_classes.push("object".into());
    }

    // Phase 1: Prepare base model
    entry.set_phase(
        RlRunPhase::PreparingBase,
        Some(format!("Preparing {} base model '{}'", base.model.kind.as_str(), base.model.name)),
        None,
    );
    let (prepared, transfer) =
        prepare_base_model(base, &envs, &action_cfg, &merged_classes, device, cfg.seed)?;
    entry.set_phase(
        RlRunPhase::PreparingBase,
        Some(format!(
            "Prepared {} ({}/{} tensors)",
            base.model.name, transfer.loaded_tensors, transfer.total_tensors
        )),
        Some(transfer),
    );
    if entry.stop_requested() {
        return Ok(None);
    }

    // Phase 2: Collect initial multi-env episodes
    entry.set_phase(
        RlRunPhase::CollectingEpisodes,
        Some(format!("Collecting {} episode(s) across {} environment(s)", cfg.episodes_per_env, envs.len())),
        None,
    );
    let target_size = match &prepared {
        PreparedOmni::Pixel { model, .. } => {
            let s = model.config().image_size;
            [s[0] as u32, s[1] as u32]
        }
        PreparedOmni::Latent { model, .. } => {
            let s = model.omni().config().image_size;
            [s[0] as u32, s[1] as u32]
        }
    };
    let Some(dataset) = collect_initial_dataset(
        entry,
        &mut envs,
        &action_space,
        target_size,
        cfg.episodes_per_env as usize,
        cfg.seed,
    )?
    else {
        return Ok(None);
    };

    // Phase 3 (optional): Adapt world dynamics for Detect/World transfers, then run RL + Evaluation.
    let result = match prepared {
        PreparedOmni::Pixel { model, resumed_ac, parent_omni_path, needs_adapt, adapt_scope } => {
            let mut model = *model;
            if needs_adapt && cfg.adapt_epochs > 0 {
                entry.set_phase(
                    RlRunPhase::AdaptingDynamics,
                    Some(format!("Adapting world dynamics for {} epoch(s)", cfg.adapt_epochs)),
                    None,
                );
                let Some(adapted) = adapt_dynamics(entry, model, &dataset, &cfg, adapt_scope, device)? else {
                    return Ok(None);
                };
                model = adapted;
            }
            if entry.stop_requested() {
                return Ok(None);
            }
            run_rl_and_eval(
                entry,
                base,
                model,
                resumed_ac.map(|b| *b),
                parent_omni_path,
                &mut envs,
                &action_space,
                &dataset,
                &cfg,
                device,
                t0,
                policies,
            )?
        }
        PreparedOmni::Latent { model, resumed_ac, parent_omni_path } => run_rl_and_eval(
            entry,
            base,
            *model,
            resumed_ac.map(|b| *b),
            parent_omni_path,
            &mut envs,
            &action_space,
            &dataset,
            &cfg,
            device,
            t0,
            policies,
        )?,
    };

    Ok(result)
}

fn instantiate_all(envs_store: &RlEnvs, env_ids: &[String]) -> Result<Vec<InstantiatedEnv>> {
    let mut out = Vec::with_capacity(env_ids.len());
    for id in env_ids {
        let (env, classes, meta) = envs_store.instantiate(id)?;
        out.push(InstantiatedEnv { env, meta, classes });
    }
    Ok(out)
}

pub(super) fn round_omni_dim(dim: u32) -> usize {
    let clamped = dim.clamp(32, 128);
    let rounded = ((clamped + 15) / 32) * 32;
    rounded.clamp(32, 128) as usize
}

fn omni_scale_for_world(scale: WorldScale) -> OmniScale {
    match scale {
        WorldScale::TinyTest => OmniScale::TinyTest,
        WorldScale::Nano => OmniScale::Nano,
        WorldScale::Small => OmniScale::Small,
        WorldScale::Medium => OmniScale::Medium,
    }
}

fn omni_scale_for_detect(arch: &str) -> OmniScale {
    let lower = arch.trim().to_ascii_lowercase();
    let tokens: Vec<&str> = lower.split(['-', '_']).filter(|t| !t.is_empty()).collect();
    // Parse the scale token immediately following a `folo`/`folo2` family prefix (e.g.
    // `folo2-n-plus` -> `n`), falling back to scanning standalone scale tokens.
    let scale_tok = tokens
        .iter()
        .position(|t| *t == "folo" || *t == "folo2")
        .and_then(|idx| tokens.get(idx + 1).copied())
        .or_else(|| tokens.iter().rev().copied().find(|t| matches!(*t, "n" | "s" | "m" | "l" | "x")));
    match scale_tok {
        Some("m" | "l" | "x") => OmniScale::Medium,
        Some("s") => OmniScale::Small,
        Some("n") => OmniScale::Nano,
        _ => OmniScale::TinyTest,
    }
}

/// Choose `DynamicsAndBridgesOnly` for Detect-to-Omni adaptation only when a meaningful majority of
/// perception conv weights actually transferred (at least 50% of 4-D perception convs); otherwise
/// retain `Full` adaptation so unmatched or freshly initialized perception layers are not frozen.
fn detect_transfer_adapt_scope(omni: &FoloOmniModel, loaded_names: &[String]) -> OmniAdaptScope {
    let total_perc_convs = omni
        .named_tensors()
        .iter()
        .filter(|nt| {
            nt.name.ends_with(".weight")
                && nt.tensor.dims().len() == 4
                && (nt.name.starts_with("encoder.")
                    || nt.name.starts_with("neck.")
                    || nt.name.starts_with("detect_head."))
        })
        .count();
    let loaded_perc_convs = loaded_names
        .iter()
        .filter(|n| {
            n.ends_with(".weight")
                && (n.starts_with("encoder.") || n.starts_with("neck.") || n.starts_with("detect_head."))
        })
        .count();
    if loaded_perc_convs > 0 && loaded_perc_convs * 2 >= total_perc_convs.max(1) {
        OmniAdaptScope::DynamicsAndBridgesOnly
    } else {
        OmniAdaptScope::Full
    }
}

fn prepare_base_model(
    base: &ResolvedBaseModel,
    envs: &[InstantiatedEnv],
    action_cfg: &WorldActionConfig,
    merged_classes: &[String],
    device: Device,
    seed: u64,
) -> Result<(PreparedOmni, RlTransferSummary)> {
    let env_res = envs[0].env.resolution();
    let op_size = [round_omni_dim(env_res[0]), round_omni_dim(env_res[1])];

    match base.model.kind {
        RlBaseModelKind::Omni => {
            let (mut omni, meta) = load_omni_weights(&base.path).map_err(omni_error)?;
            let total = omni.named_tensors().len() as u64;
            if meta.model.latent_space {
                let vp = base.vae_path.as_ref().ok_or_else(|| {
                    err_invalid_config(
                        "latent-space Omni base model requires a paired `vae_path` registered on the base model",
                    )
                })?;
                let (mut vae, _) = load_world_vae(vp).map_err(crate::world::world_error)?;
                if !device.is_cpu() {
                    omni.to_device(device).map_err(engine::nn_error)?;
                    vae.to_device(device).map_err(engine::nn_error)?;
                }
                let latent = LatentOmniModel::new(omni, vae).map_err(omni_error)?;
                let summary = RlTransferSummary {
                    source_task: "omni".into(),
                    loaded_tensors: total,
                    total_tensors: total,
                    note: Some("Loaded latent-space FoloOmniModel + WorldVae directly".into()),
                };
                Ok((
                    PreparedOmni::Latent {
                        model: Box::new(latent),
                        resumed_ac: None,
                        parent_omni_path: Some(base.path.clone()),
                    },
                    summary,
                ))
            } else {
                let summary = RlTransferSummary {
                    source_task: "omni".into(),
                    loaded_tensors: total,
                    total_tensors: total,
                    note: Some("Loaded FoloOmniModel weights directly".into()),
                };
                Ok((
                    PreparedOmni::Pixel {
                        model: Box::new(omni),
                        resumed_ac: None,
                        parent_omni_path: Some(base.path.clone()),
                        needs_adapt: false,
                        adapt_scope: OmniAdaptScope::Full,
                    },
                    summary,
                ))
            }
        }
        RlBaseModelKind::World => {
            let wmeta = inspect_world_meta(&base.path).map_err(crate::world::world_error)?;
            if wmeta.model.latent_space {
                return Err(err_invalid_config(
                    "latent world models require an Omni checkpoint + VAE; register a pixel world model or an Omni model + VAE",
                ));
            }
            let scale = omni_scale_for_world(wmeta.model.scale);
            let w_size =
                [round_omni_dim(wmeta.model.image_size[0]), round_omni_dim(wmeta.model.image_size[1])];
            let mcfg = OmniModelConfig::new(
                scale,
                w_size,
                merged_classes.len(),
                wmeta.model.context_len.clamp(1, 4),
                action_cfg.clone(),
            )
            .with_class_names(merged_classes.to_vec())
            .with_reward_done(true)
            .with_memory_channels(wmeta.model.memory_channels);
            let omni = FoloOmniModel::new(mcfg, &mut Rng::seed(mix_seed(&[seed, 0x574F_524C])))
                .map_err(omni_error)?;
            let total = omni.named_tensors().len() as u64;
            let summary = match transfer_from_world_or_vision(&omni, &base.path) {
                Ok(rep) => RlTransferSummary {
                    source_task: rep.source_task,
                    loaded_tensors: rep.loaded as u64,
                    total_tensors: total,
                    note: rep.low_coverage_warning.or_else(|| {
                        Some(format!("Transferred {}/{} world dynamics tensors", rep.loaded, total))
                    }),
                },
                Err(OmniError::Invalid(ref msg)) if msg.contains("zero compatible") => RlTransferSummary {
                    source_task: "world".into(),
                    loaded_tensors: 0,
                    total_tensors: total,
                    note: Some(format!("Initialized fresh Omni weights (0 tensors matched: {msg})")),
                },
                Err(err) => return Err(omni_error(err)),
            };
            Ok((
                PreparedOmni::Pixel {
                    model: Box::new(omni),
                    resumed_ac: None,
                    parent_omni_path: None,
                    needs_adapt: true,
                    adapt_scope: OmniAdaptScope::Full,
                },
                summary,
            ))
        }
        RlBaseModelKind::Detect => {
            FoloFile::open(&base.path).map_err(engine::nn_error)?;
            let scale = omni_scale_for_detect(&base.model.arch);
            let mcfg = OmniModelConfig::new(scale, op_size, merged_classes.len(), 2, action_cfg.clone())
                .with_class_names(merged_classes.to_vec())
                .with_reward_done(true);
            let omni = FoloOmniModel::new(mcfg, &mut Rng::seed(mix_seed(&[seed, 0x4445_5445])))
                .map_err(omni_error)?;
            let total = omni.named_tensors().len() as u64;
            let (summary, adapt_scope) = match transfer_from_world_or_vision(&omni, &base.path) {
                Ok(rep) => {
                    let scope = detect_transfer_adapt_scope(&omni, &rep.loaded_names);
                    let sum = RlTransferSummary {
                        source_task: rep.source_task,
                        loaded_tensors: rep.loaded as u64,
                        total_tensors: total,
                        note: rep.low_coverage_warning.or_else(|| {
                            Some(format!("Transferred {}/{} vision perception tensors", rep.loaded, total))
                        }),
                    };
                    (sum, scope)
                }
                Err(OmniError::Invalid(ref msg)) if msg.contains("zero compatible") => (
                    RlTransferSummary {
                        source_task: "detect".into(),
                        loaded_tensors: 0,
                        total_tensors: total,
                        note: Some(format!("Initialized fresh Omni weights (0 tensors matched: {msg})")),
                    },
                    OmniAdaptScope::Full,
                ),
                Err(err) => return Err(omni_error(err)),
            };
            Ok((
                PreparedOmni::Pixel {
                    model: Box::new(omni),
                    resumed_ac: None,
                    parent_omni_path: None,
                    needs_adapt: true,
                    adapt_scope,
                },
                summary,
            ))
        }
        RlBaseModelKind::OmniRl => {
            let (ac, _ac_meta) = load_omni_actor_critic(&base.path, device).map_err(omni_error)?;
            let pp = base.parent_omni_path.as_ref().ok_or_else(|| {
                err_invalid_config(format!(
                    "RL policy '{}' has no parent Omni world model checkpoint; cannot resume RL without its paired Omni backbone",
                    base.model.id
                ))
            })?;
            if !pp.is_file() {
                return Err(err_invalid_config(format!(
                    "parent Omni world model checkpoint '{}' for RL policy '{}' is missing on disk",
                    pp.display(),
                    base.model.id
                )));
            }
            let (mut omni, omni_meta) = load_omni_weights(pp).map_err(omni_error)?;
            let expected_dim =
                OmniActorCriticConfig::feature_dim_for_model_mode(omni.config(), ac.config().feature_mode);
            if ac.config().feature_dim != expected_dim {
                return Err(err_invalid_config(format!(
                    "RL policy '{}' feature_dim ({}) does not match parent Omni model feature_dim ({expected_dim})",
                    base.model.id,
                    ac.config().feature_dim
                )));
            }
            let total = ac.named_tensors().len() as u64;
            if omni_meta.model.latent_space {
                let vp = base.vae_path.as_ref().ok_or_else(|| {
                    err_invalid_config(format!(
                        "RL policy '{}' uses a latent-space parent Omni model and requires a paired `vae_path`",
                        base.model.id
                    ))
                })?;
                let (mut vae, _) = load_world_vae(vp).map_err(crate::world::world_error)?;
                if !device.is_cpu() {
                    omni.to_device(device).map_err(engine::nn_error)?;
                    vae.to_device(device).map_err(engine::nn_error)?;
                }
                let latent = LatentOmniModel::new(omni, vae).map_err(omni_error)?;
                let summary = RlTransferSummary {
                    source_task: "omni-rl".into(),
                    loaded_tensors: total,
                    total_tensors: total,
                    note: Some(
                        "Resumed OmniActorCritic policy weights (latent-space Omni + WorldVae)".into(),
                    ),
                };
                Ok((
                    PreparedOmni::Latent {
                        model: Box::new(latent),
                        resumed_ac: Some(Box::new(ac)),
                        parent_omni_path: Some(pp.clone()),
                    },
                    summary,
                ))
            } else {
                let summary = RlTransferSummary {
                    source_task: "omni-rl".into(),
                    loaded_tensors: total,
                    total_tensors: total,
                    note: Some("Resumed OmniActorCritic policy weights".into()),
                };
                Ok((
                    PreparedOmni::Pixel {
                        model: Box::new(omni),
                        resumed_ac: Some(Box::new(ac)),
                        parent_omni_path: Some(pp.clone()),
                        needs_adapt: false,
                        adapt_scope: OmniAdaptScope::Full,
                    },
                    summary,
                ))
            }
        }
    }
}

fn collect_initial_dataset(
    entry: &RlRunEntry,
    envs: &mut [InstantiatedEnv],
    action_space: &ActionSpace,
    target_size: [u32; 2],
    episodes_per_env: usize,
    seed: u64,
) -> Result<Option<InMemoryWorldDataset>> {
    let mut episodes = Vec::with_capacity(envs.len() * episodes_per_env);
    let mut rng = Rng::seed(mix_seed(&[seed, 0x434F_4C4C]));
    let fps = envs[0].env.fps();

    for (env_i, item) in envs.iter_mut().enumerate() {
        let max_steps = effective_collect_steps(item.meta.max_steps) as usize;
        for ep_i in 0..episodes_per_env {
            if entry.stop_requested() {
                return Ok(None);
            }
            let ep_seed = mix_seed(&[seed, env_i as u64, ep_i as u64, 0x4550_5344]);
            let reset = item.env.reset(ep_seed);
            let mut frames = Vec::with_capacity(max_steps + 1);
            frames.push(normalize_frame(reset.frame, target_size));
            let mut actions_discrete = Vec::new();
            let mut actions_continuous = Vec::new();
            let mut rewards = Vec::with_capacity(max_steps);
            let mut dones = Vec::with_capacity(max_steps);

            let mut held_action = sample_exploration_action(action_space, &mut rng);
            for step in 0..max_steps {
                if step % 3 == 0 {
                    held_action = sample_exploration_action(action_space, &mut rng);
                }
                let out = item.env.step(&held_action);
                frames.push(normalize_frame(out.frame, target_size));
                match &held_action {
                    Action::Discrete(idx) => actions_discrete.push(*idx),
                    Action::Continuous(vals) => actions_continuous.extend_from_slice(vals),
                }
                rewards.push(if out.reward.is_finite() { out.reward } else { 0.0 });
                dones.push(out.done);
                if out.done != DoneFlag::Running {
                    break;
                }
            }
            if frames.len() >= 2 {
                episodes.push(InMemoryEpisode {
                    id: format!("env{env_i}_ep{ep_i}"),
                    frames,
                    transitions: EpisodeTransitions {
                        actions_discrete,
                        actions_continuous,
                        rewards: Some(rewards),
                        dones: Some(dones),
                    },
                    meta_json: None,
                });
            }
        }
    }

    if episodes.is_empty() {
        return Err(err_invalid_config("no episodes could be collected from the selected environments"));
    }

    Ok(Some(InMemoryWorldDataset {
        split: Split::Train,
        action_space: action_space.clone(),
        fps,
        resolution: target_size,
        has_rewards: true,
        has_dones: true,
        episodes,
    }))
}

fn normalize_frame(frame: folo_data::Image, target_size: [u32; 2]) -> folo_data::Image {
    if [frame.width, frame.height] == target_size {
        frame
    } else {
        resize_frame(&frame, target_size, ResizeMode::default())
    }
}

fn sample_exploration_action(space: &ActionSpace, rng: &mut Rng) -> Action {
    match space {
        ActionSpace::Discrete { names } => Action::Discrete((rng.next_u64() as usize % names.len()) as u32),
        ActionSpace::Continuous { dim, low, high, .. } => {
            let vals = (0..*dim).map(|i| rng.uniform(low[i], high[i])).collect();
            Action::Continuous(vals)
        }
    }
}

fn adapt_dynamics(
    entry: &RlRunEntry,
    model: FoloOmniModel,
    dataset: &InMemoryWorldDataset,
    cfg: &RlRunConfig,
    adapt_scope: OmniAdaptScope,
    device: Device,
) -> Result<Option<FoloOmniModel>> {
    let adapt_cfg = OmniTrainConfig {
        mode: OmniTrainMode::WorldSelfSupervised,
        epochs: cfg.adapt_epochs,
        batch_size: (cfg.batch_size as usize).clamp(1, 16),
        adapt_scope,
        warmup_epochs: 0.0,
        use_ema: false,
        amp: cfg.amp,
        self_forcing_prob: 0.0,
        terminal_oversample: 1,
        objective: OmniObjectiveConfig { perceptual_loss_weight: 0.0, ..OmniObjectiveConfig::default() },
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        val_every: 0,
        loader_workers: 0,
        seed: mix_seed(&[cfg.seed, 0x4144_4150]),
        device,
        ..OmniTrainConfig::default()
    };
    let mut trainer = OmniTrainer::new_world(model, Arc::new(dataset.clone()), None, adapt_cfg, None)
        .map_err(omni_error)?;
    let summary = trainer.run(Some(entry.stop_flag()), None).map_err(omni_error)?;
    if summary.stopped || entry.stop_requested() {
        return Ok(None);
    }
    let model = trainer.into_model();
    model.eval();
    Ok(Some(model))
}

#[allow(clippy::too_many_arguments)]
fn run_rl_and_eval<M: OmniModel>(
    entry: &RlRunEntry,
    base: &ResolvedBaseModel,
    model: M,
    resumed_ac: Option<OmniActorCritic>,
    parent_omni_path: Option<PathBuf>,
    envs: &mut [InstantiatedEnv],
    action_space: &ActionSpace,
    dataset: &InMemoryWorldDataset,
    cfg: &RlRunConfig,
    device: Device,
    t0: Instant,
    policies: &RlPolicies,
) -> Result<Option<String>> {
    let mcfg = model.omni_model().config().clone();
    let is_discrete = matches!(action_space, ActionSpace::Discrete { .. });
    let discrete_count = match action_space {
        ActionSpace::Discrete { names } => names.len(),
        ActionSpace::Continuous { .. } => 0,
    };
    let rank_actions = cfg.ranked && (!is_discrete || discrete_count >= 2);

    let ac_cfg = if let Some(ref ac) = resumed_ac {
        if rank_actions && is_discrete && !ac.config().use_q_critic {
            return Err(err_invalid_config(format!(
                "RL policy '{}' was trained without a Q critic (use_q_critic=false) and cannot be resumed with ranked=true on a discrete action space",
                base.model.id
            )));
        }
        ac.config().clone()
    } else {
        let mut c = match cfg.preset {
            RlPreset::Sota => OmniActorCriticConfig::sota_for_model(&mcfg),
            RlPreset::Balanced => OmniActorCriticConfig::for_model_geospatial(&mcfg),
            RlPreset::Fast => OmniActorCriticConfig::for_model(&mcfg),
        };
        if rank_actions && is_discrete {
            c.use_q_critic = true;
        }
        c
    };

    let group = if !rank_actions {
        1
    } else if is_discrete {
        discrete_count.min(3)
    } else {
        2
    };
    let raw_bs = (cfg.batch_size as usize).max(1);
    let batch_size = if group > 1 { raw_bs.div_ceil(group) * group } else { raw_bs };

    let objectives = resolve_objectives(cfg, &mcfg, envs);
    let mut train_cfg = match cfg.preset {
        RlPreset::Sota => OmniRlTrainConfig::sota(),
        RlPreset::Balanced | RlPreset::Fast => OmniRlTrainConfig::default(),
    };
    train_cfg.iterations = cfg.iterations as usize;
    train_cfg.batch_size = batch_size;
    train_cfg.imagination_horizon = cfg.horizon as usize;
    train_cfg.rank_actions = rank_actions;
    train_cfg.objectives = objectives;
    train_cfg.amp = cfg.amp;
    train_cfg.seed = cfg.seed;
    train_cfg.device = device;
    train_cfg.sample = SampleConfig::new(OdeSolver::Euler, if cfg.preset == RlPreset::Fast { 1 } else { 2 });

    let actor_critic = match resumed_ac {
        Some(ac) => ac,
        None => OmniActorCritic::new(ac_cfg, &mut Rng::seed(mix_seed(&[cfg.seed, 0x524C_494E])))
            .map_err(omni_error)?,
    };

    entry.set_phase(
        RlRunPhase::TrainingRl,
        Some(format!(
            "Training RL ({} iteration(s), {} Dyna round(s), preset {})",
            cfg.iterations,
            cfg.dyna_rounds.max(1),
            cfg.preset.as_str()
        )),
        None,
    );

    let mut trainer =
        OmniRlTrainer::with_actor_critic(model, actor_critic, action_space.clone(), train_cfg, dataset)
            .map_err(omni_error)?;

    let total = cfg.iterations as usize;
    let rounds = (cfg.dyna_rounds as usize).clamp(1, total);
    let [op_w, op_h] = mcfg.operating_size();
    let op_frame_bytes = (op_w as u64)
        .saturating_mul(op_h as u64)
        .saturating_mul(mcfg.latent_channels as u64)
        .saturating_mul(std::mem::size_of::<f32>() as u64);
    let mut retained_bytes: u64 = dataset
        .episodes
        .iter()
        .map(|ep| (ep.frames.len() as u64).saturating_mul(op_frame_bytes))
        .fold(0u64, u64::saturating_add);

    for i in 1..=total {
        if entry.stop_requested() {
            return Ok(None);
        }
        let report = trainer.train_iterations(1).map_err(omni_error)?;
        let iter_metrics = RlRunIteration {
            iteration: i as u32,
            total_iterations: cfg.iterations,
            actor_loss: finite_or_zero(report.final_actor_loss),
            critic_loss: finite_or_zero(report.final_critic_loss),
            entropy: finite_or_zero(report.entropies.last().copied().unwrap_or(0.0)),
            mean_return: finite_or_zero(report.final_imagined_return),
            elapsed_s: t0.elapsed().as_secs_f64(),
        };
        entry.record_iteration(iter_metrics);

        // Between Dyna rounds, collect fresh online rollouts from every selected environment
        // while enforcing the aggregate retained replay byte budget.
        let cur_round = (i * rounds) / total;
        let prev_round = ((i - 1) * rounds) / total;
        if rounds > 1 && i < total && cur_round > prev_round {
            for item in envs.iter_mut() {
                if entry.stop_requested() {
                    return Ok(None);
                }
                let steps = effective_collect_steps(item.meta.max_steps) as usize;
                let ep_bytes = (steps as u64 + 1).saturating_mul(op_frame_bytes);
                if retained_bytes.saturating_add(ep_bytes) > super::runs::MAX_RL_REPLAY_BYTES {
                    break;
                }
                let _ = trainer
                    .collect_env_episodes(item.env.as_mut(), 1, steps, false, None)
                    .map_err(omni_error)?;
                retained_bytes = retained_bytes.saturating_add(ep_bytes);
            }
        }
    }

    if entry.stop_requested() {
        return Ok(None);
    }

    // Phase 5: Greedy evaluation across every selected environment
    entry.set_phase(
        RlRunPhase::Evaluating,
        Some(format!("Evaluating trained policy across {} environment(s)", envs.len())),
        None,
    );
    let mut scores = Vec::with_capacity(envs.len());
    for item in envs.iter_mut() {
        if entry.stop_requested() {
            return Ok(None);
        }
        let steps = effective_collect_steps(item.meta.max_steps) as usize;
        let eval_rep = trainer
            .collect_env_episodes(item.env.as_mut(), EVAL_EPISODES_PER_ENV, steps, true, None)
            .map_err(omni_error)?;
        scores.push(RlEnvScore {
            env_id: item.meta.id.clone(),
            env_name: item.meta.name.clone(),
            mean_return: finite_or_zero(eval_rep.mean_episode_return),
            episodes: eval_rep.episodes_collected as u32,
        });
    }
    entry.record_env_eval(cfg.iterations, scores.clone());

    let mean_return = if scores.is_empty() {
        None
    } else {
        let avg = scores.iter().map(|s| f64::from(s.mean_return)).sum::<f64>() / scores.len() as f64;
        Some(avg as f32)
    };

    // Save `policy.folo` and register in RlPolicies (persisting derived Omni backbone into
    // `<data_dir>/rl/policies/<policy_id>.omni.folo` whenever `parent_omni_path` is None).
    let (trained_world, trained_ac) = trainer.into_parts();
    let policy_path = entry.dir().join("policy.folo");
    let metrics_json = serde_json::json!({
        "mean_return": mean_return,
        "iterations": cfg.iterations,
        "env_scores": &scores,
    });
    save_omni_actor_critic(&policy_path, &trained_ac, action_space, Some(metrics_json))
        .map_err(omni_error)?;

    let derived_omni_meta = if parent_omni_path.is_none() {
        Some(
            OmniWeightsMeta::new(mcfg.clone(), OdeSolver::Euler, 2, Some(action_space.clone()))
                .map_err(omni_error)?,
        )
    } else {
        None
    };
    let parent_omni_to_save = derived_omni_meta.as_ref().map(|meta| (trained_world.omni_model(), meta));

    let run_snap = entry.run();
    let policy = policies.register_trained(RegisterTrainedPolicy {
        name: format!("{}-policy", run_snap.name),
        run_id: entry.id().to_string(),
        base_model_id: base.model.id.clone(),
        base_model_kind: base.model.kind,
        base_model_name: base.model.name.clone(),
        env_ids: cfg.env_ids.clone(),
        action_space: from_data_action_space(action_space),
        mean_return,
        resolution: [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32],
        classes: mcfg.class_names.clone(),
        src_weights: &policy_path,
        parent_omni_path,
        parent_omni_to_save,
        vae_path: base.vae_path.clone(),
    })?;

    Ok(Some(policy.id))
}

fn resolve_objectives(
    cfg: &RlRunConfig,
    mcfg: &OmniModelConfig,
    envs: &[InstantiatedEnv],
) -> Vec<OmniPlanObjective> {
    let filter_supported = |objs: Vec<OmniPlanObjective>| -> Vec<OmniPlanObjective> {
        objs.into_iter()
            .filter(|o| match o {
                OmniPlanObjective::NeuralReward { .. } => mcfg.predict_reward_done,
                OmniPlanObjective::Approach { actor_class, target_class, .. } => {
                    mcfg.class_names.contains(actor_class) && mcfg.class_names.contains(target_class)
                }
                OmniPlanObjective::Avoid { actor_class, hazard_class, .. } => {
                    mcfg.class_names.contains(actor_class) && mcfg.class_names.contains(hazard_class)
                }
                OmniPlanObjective::AlignAxis { actor_class, target_class, .. } => {
                    mcfg.class_names.contains(actor_class) && mcfg.class_names.contains(target_class)
                }
                OmniPlanObjective::KeepVisible { class_name, .. } => mcfg.class_names.contains(class_name),
            })
            .collect()
    };

    if !cfg.objectives.is_empty() {
        let filtered = filter_supported(cfg.objectives.clone());
        if !filtered.is_empty() {
            return filtered;
        }
    }
    if mcfg.predict_reward_done {
        return vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];
    }
    for e in envs {
        let filtered = filter_supported(e.meta.objectives.clone());
        if !filtered.is_empty() {
            return filtered;
        }
    }
    let cls = mcfg.class_names.first().cloned().unwrap_or_else(|| "object".into());
    vec![OmniPlanObjective::KeepVisible { class_name: cls, bonus: 1.0 }]
}

fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn omni_scale_for_detect_preserves_model_capacity_tiers() {
        assert_eq!(omni_scale_for_detect("folo2-n"), OmniScale::Nano);
        assert_eq!(omni_scale_for_detect("folo2-n-plus"), OmniScale::Nano);
        assert_eq!(omni_scale_for_detect("folo-n"), OmniScale::Nano);
        assert_eq!(omni_scale_for_detect("folo2-s"), OmniScale::Small);
        assert_eq!(omni_scale_for_detect("folo2-s-plus"), OmniScale::Small);
        assert_eq!(omni_scale_for_detect("folo2-m"), OmniScale::Medium);
        assert_eq!(omni_scale_for_detect("folo2-l"), OmniScale::Medium);
        assert_eq!(omni_scale_for_detect("folo2-x"), OmniScale::Medium);
        assert_eq!(omni_scale_for_detect("custom"), OmniScale::TinyTest);

        // Zero-match or sparse transfer must keep `OmniAdaptScope::Full` instead of freezing
        // randomly initialized perception weights.
        let omni = FoloOmniModel::new(
            OmniModelConfig::new(
                OmniScale::TinyTest,
                [32, 32],
                2,
                2,
                WorldActionConfig::Discrete { num_actions: 4 },
            ),
            &mut Rng::seed(1),
        )
        .unwrap();
        assert_eq!(detect_transfer_adapt_scope(&omni, &[]), OmniAdaptScope::Full);
        assert_eq!(
            detect_transfer_adapt_scope(&omni, &["encoder.down5.conv.weight".into()]),
            OmniAdaptScope::Full
        );
        let all_perc_weights: Vec<String> = omni
            .named_tensors()
            .into_iter()
            .filter(|nt| {
                nt.name.ends_with(".weight")
                    && nt.tensor.dims().len() == 4
                    && (nt.name.starts_with("encoder.")
                        || nt.name.starts_with("neck.")
                        || nt.name.starts_with("detect_head."))
            })
            .map(|nt| nt.name)
            .collect();
        assert_eq!(
            detect_transfer_adapt_scope(&omni, &all_perc_weights),
            OmniAdaptScope::DynamicsAndBridgesOnly
        );
    }
}
