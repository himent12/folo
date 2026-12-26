//! Native DreamerV3 / TD-MPC2 / PPO / Expected-Q Imagination Actor-Critic trainer ([`OmniRlTrainer`]).

mod imagination;
mod ranking;
mod relations;
mod updates;

use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::{ActionSpace, DoneFlag, Environment, ResizeMode, WorldDataset, resize_frame};
use folo_data::{Image, mix_seed};
use folo_nn::Module;
use folo_nn::amp::GradScaler;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_world::BatchedNoiseMode;

use crate::engine::helpers::{build_action_history, encode_context_frames, init_memory};
use crate::engine::{BatchedOmniRolloutEngine, OmniModel, OmniRolloutState};
use crate::error::{OmniError, Result, ensure_omni};
use crate::planner::{ObjectAwareBranchScorer, OmniPlannerConfig, plan_with_borrowed_engine};

use super::config::{OmniActorCriticConfig, OmniCollectReport, OmniRlTrainConfig, OmniRlTrainReport};
use super::dist::move_to;
use super::episodes::{
    CachedRlEpisode, OmniRlEpisode, build_cached_episode, encode_single_image, map_encoded_episodes,
    pack_action_history_tensors, pack_collected_actions, pack_context_tensors,
};
use super::model::{OmniActorCritic, validate_action_space_compat};
use super::returns::ReturnNormalizer;

/// Native DreamerV3 / TD-MPC2 / PPO / Expected-Q Imagination Actor-Critic trainer over any frozen
/// [`OmniModel`] (`FoloOmniModel` or `LatentOmniModel`).
pub struct OmniRlTrainer<M: OmniModel> {
    pub(super) cfg: OmniRlTrainConfig,
    pub(super) rollout_engine: Option<BatchedOmniRolloutEngine<M>>,
    pub(super) actor_critic: OmniActorCritic,
    pub(super) action_space: ActionSpace,
    pub(super) scorer: ObjectAwareBranchScorer,
    pub(super) actor_opt: AdamW,
    pub(super) critic_opt: AdamW,
    pub(super) actor_acc: GradAccumulator,
    pub(super) critic_acc: GradAccumulator,
    pub(super) critic_scaler: Option<GradScaler>,
    pub(super) episodes: Vec<CachedRlEpisode>,
    pub(super) rng: Rng,
    pub(super) iter_count: usize,
    relation_prior: Option<relations::RelationPrior>,
    relation_episodes: usize,
}

impl<M: OmniModel> OmniRlTrainer<M> {
    /// Construct a fresh [`OmniRlTrainer`] over a frozen [`OmniModel`] and [`WorldDataset`].
    pub fn new(
        world_model: M,
        ac_cfg: OmniActorCriticConfig,
        train_cfg: OmniRlTrainConfig,
        dataset: &dyn WorldDataset,
    ) -> Result<Self> {
        ac_cfg.validate()?;
        train_cfg.validate()?;
        let actor_critic =
            OmniActorCritic::new(ac_cfg, &mut Rng::seed(mix_seed(&[train_cfg.seed, 0x524C_494E])))?;
        let action_space = dataset.action_space().clone();
        Self::with_actor_critic(world_model, actor_critic, action_space, train_cfg, dataset)
    }

    /// Like [`Self::new`], with the fresh actor calibrated on the CPU training replay.
    /// Standardization is folded into the first layer once, before the first optimizer
    /// step. The model needs no extra state or preprocessing for deployment.
    /// Uses only the training observations. Actions and rewards do not enter the
    /// calibration. This initializer requires the CPU F32 trainer.
    pub fn new_with_calibrated_actor(
        world_model: M,
        ac_cfg: OmniActorCriticConfig,
        train_cfg: OmniRlTrainConfig,
        dataset: &dyn WorldDataset,
    ) -> Result<Self> {
        ensure_omni!(train_cfg.device.is_cpu(), "actor calibration requires CPU F32");
        let trainer = Self::new(world_model, ac_cfg, train_cfg, dataset)?;
        let rows = trainer.episodes.iter().flat_map(|ep| ep.features.chunks_exact(ep.feature_dim));
        trainer.actor_critic.actor.calibrate_input(rows)?;
        Ok(trainer)
    }

    /// Construct an [`OmniRlTrainer`] starting from an existing [`OmniActorCritic`].
    pub fn with_actor_critic(
        mut world_model: M,
        actor_critic: OmniActorCritic,
        action_space: ActionSpace,
        train_cfg: OmniRlTrainConfig,
        dataset: &dyn WorldDataset,
    ) -> Result<Self> {
        train_cfg.validate()?;
        actor_critic.config().validate()?;
        validate_action_space_compat(
            &world_model.omni_model().config().action,
            &action_space,
            "OmniRlTrainer::with_actor_critic",
        )?;
        ensure_omni!(
            &action_space == dataset.action_space(),
            "OmniRlTrainer::with_actor_critic: supplied action_space ({action_space:?}) does not match dataset.action_space() ({:?})",
            dataset.action_space()
        );
        if world_model.device() != train_cfg.device {
            world_model.to_device(train_cfg.device)?;
        }
        world_model.eval();
        let episodes = map_encoded_episodes(dataset, &world_model, world_model.device(), Ok)?;
        Self::from_episodes(world_model, actor_critic, action_space, train_cfg, episodes)
    }

    /// Construct an [`OmniRlTrainer`] directly from pre-encoded [`OmniRlEpisode`]s.
    pub fn from_episodes(
        mut world_model: M,
        mut actor_critic: OmniActorCritic,
        action_space: ActionSpace,
        train_cfg: OmniRlTrainConfig,
        raw_episodes: Vec<OmniRlEpisode>,
    ) -> Result<Self> {
        train_cfg.validate()?;
        actor_critic.config().validate()?;
        action_space.validate()?;
        ensure_omni!(!raw_episodes.is_empty(), "OmniRlTrainer: episodes cannot be empty");

        let mcfg = world_model.omni_model().config().clone();
        let feature_mode = actor_critic.config().feature_mode;
        let expected_feat_dim = OmniActorCriticConfig::feature_dim_for_model_mode(&mcfg, feature_mode);
        ensure_omni!(
            actor_critic.config().feature_dim == expected_feat_dim,
            "OmniRlTrainer: actor_critic.feature_dim ({}) != model feature_dim ({expected_feat_dim}) for mode {feature_mode:?}",
            actor_critic.config().feature_dim
        );
        ensure_omni!(
            actor_critic.config().action == mcfg.action,
            "OmniRlTrainer: actor_critic.action ({:?}) != model.action ({:?})",
            actor_critic.config().action,
            mcfg.action
        );
        validate_action_space_compat(&mcfg.action, &action_space, "OmniRlTrainer::from_episodes")?;
        if train_cfg.relation_weight > 0.0 {
            ensure_omni!(
                feature_mode == super::OmniRlFeatureMode::ObjectRelations
                    && (!action_space.is_discrete() || action_space.size() >= 2)
                    && mcfg.num_classes >= 2,
                "relation_weight requires ObjectRelations features, at least two classes, and at least two choices for discrete controls"
            );
        }
        if train_cfg.rank_actions {
            let group = train_cfg.action_group_size(&action_space);
            if matches!(action_space, ActionSpace::Discrete { .. })
                && (!actor_critic.config().use_q_critic || group < 2)
            {
                return Err(OmniError::Invalid(
                    "ranked discrete rollouts require a Q critic and at least two actions".into(),
                ));
            }
            if !train_cfg.batch_size.is_multiple_of(group) {
                return Err(OmniError::Invalid(format!(
                    "ranked rollouts require batch_size ({}) to be a multiple of {group}",
                    train_cfg.batch_size
                )));
            }
        }

        let scorer =
            ObjectAwareBranchScorer::new(train_cfg.objectives.clone(), &mcfg.class_names, mcfg.num_classes)?;
        ensure_omni!(
            !scorer.uses_neural_reward() || mcfg.predict_reward_done,
            "OmniRlTrainer: NeuralReward objective requires model predict_reward_done = true"
        );
        if let Some(ref pcfg) = train_cfg.mpc_distill_planner {
            let distill_scorer = pcfg.validate(&action_space, &mcfg.class_names, mcfg.num_classes)?;
            ensure_omni!(
                !distill_scorer.uses_neural_reward() || mcfg.predict_reward_done,
                "OmniRlTrainer: mpc_distill_planner NeuralReward requires model predict_reward_done = true"
            );
        }

        if world_model.device() != train_cfg.device {
            world_model.to_device(train_cfg.device)?;
        }
        world_model.eval();
        for nt in world_model.named_tensors() {
            nt.tensor.set_requires_grad(false);
        }

        if actor_critic.device() != train_cfg.device {
            actor_critic.to_device(train_cfg.device)?;
        }
        actor_critic.actor.train();
        actor_critic.critics.train();
        if let Some(ref qc) = actor_critic.q_critics {
            qc.train();
        }
        actor_critic.freeze_target_critics();
        if !actor_critic.return_normalizer.initialized {
            actor_critic.return_normalizer =
                ReturnNormalizer::new(train_cfg.return_ema_decay, train_cfg.return_scale_floor)?;
        } else {
            actor_critic.return_normalizer.decay = train_cfg.return_ema_decay;
            actor_critic.return_normalizer.floor = train_cfg.return_scale_floor;
            actor_critic.return_normalizer.validate()?;
        }

        let [op_w, op_h] = mcfg.operating_size();
        let expected_frame_shape = [mcfg.latent_channels, op_h, op_w];
        let cached_episodes: Vec<CachedRlEpisode> = raw_episodes
            .into_iter()
            .enumerate()
            .map(|(i, ep)| {
                ep.validate(&mcfg.action)?;
                ep.validate_action_bounds(&action_space)
                    .map_err(|e| OmniError::Invalid(format!("OmniRlTrainer: episode {i}: {e}")))?;
                ensure_omni!(
                    ep.frame_shape == expected_frame_shape,
                    "OmniRlTrainer: episode {i} frame_shape {:?} != expected {expected_frame_shape:?}",
                    ep.frame_shape
                );
                build_cached_episode(
                    world_model.omni_model(),
                    ep,
                    expected_feat_dim,
                    feature_mode,
                    &scorer,
                    &train_cfg,
                    1.0,
                )
            })
            .collect::<Result<_>>()?;

        let mut rollout_engine = BatchedOmniRolloutEngine::new(
            world_model,
            train_cfg.sample,
            train_cfg.batch_size,
            mix_seed(&[train_cfg.seed, 0x524C_524F]),
        )?;
        rollout_engine.set_noise_mode(if train_cfg.rank_actions {
            BatchedNoiseMode::Shared
        } else {
            BatchedNoiseMode::Independent
        });

        let actor_opt = AdamW::new(StandardGroups::from_module(&actor_critic.actor).into_groups(
            train_cfg.actor_lr,
            0.9,
            train_cfg.weight_decay,
        ))?;
        let critic_opt =
            AdamW::new(StandardGroups::from_module(actor_critic.active_critics_module()).into_groups(
                train_cfg.critic_lr,
                0.9,
                train_cfg.weight_decay,
            ))?;
        let actor_acc = GradAccumulator::new(&actor_critic.actor.parameters());
        let critic_acc = GradAccumulator::new(&actor_critic.critic_parameters());
        let critic_scaler = train_cfg.amp.then(GradScaler::new);
        let rng = Rng::seed(mix_seed(&[train_cfg.seed, 0x524C_5452]));

        Ok(Self {
            cfg: train_cfg,
            rollout_engine: Some(rollout_engine),
            actor_critic,
            action_space,
            scorer,
            actor_opt,
            critic_opt,
            actor_acc,
            critic_acc,
            critic_scaler,
            episodes: cached_episodes,
            rng,
            iter_count: 0,
            relation_prior: None,
            relation_episodes: 0,
        })
    }

    #[inline]
    pub(super) fn engine(&self) -> &BatchedOmniRolloutEngine<M> {
        self.rollout_engine.as_ref().expect("rollout_engine always present")
    }

    #[inline]
    pub(super) fn engine_mut(&mut self) -> &mut BatchedOmniRolloutEngine<M> {
        self.rollout_engine.as_mut().expect("rollout_engine always present")
    }

    /// Borrow the active [`OmniRlTrainConfig`].
    pub fn config(&self) -> &OmniRlTrainConfig {
        &self.cfg
    }

    /// Borrow the live [`OmniActorCritic`].
    pub fn actor_critic(&self) -> &OmniActorCritic {
        &self.actor_critic
    }

    /// Mutably borrow the live [`OmniActorCritic`].
    pub fn actor_critic_mut(&mut self) -> &mut OmniActorCritic {
        &mut self.actor_critic
    }

    /// Borrow the underlying frozen [`OmniModel`].
    pub fn world_model(&self) -> &M {
        self.engine().model()
    }

    /// Action space trained over.
    pub fn action_space(&self) -> &ActionSpace {
        &self.action_space
    }

    /// Number of episodes currently in the trainer's replay pool.
    pub fn num_episodes(&self) -> usize {
        self.episodes.len()
    }

    /// Current per-episode TD-error priority weights used when `prioritized_replay_alpha > 0.0`.
    pub fn episode_priorities(&self) -> Vec<f32> {
        self.episodes.iter().map(|c| c.priority).collect()
    }

    /// Consume the trainer and return the trained eval-mode [`OmniActorCritic`].
    pub fn into_actor_critic(self) -> OmniActorCritic {
        self.actor_critic.eval();
        self.actor_critic
    }

    /// Consume the trainer and return `(world_model, eval_actor_critic)`.
    pub fn into_parts(mut self) -> (M, OmniActorCritic) {
        self.actor_critic.eval();
        let engine = self.rollout_engine.take().expect("rollout_engine always present");
        (engine.into_model(), self.actor_critic)
    }

    fn refresh_relations(&mut self) -> Result<()> {
        // The pool is append-only. Refit once after Dyna collection, including when
        // the previous pool had insufficient variation to form a prior.
        if self.cfg.relation_weight > 0.0 && self.relation_episodes != self.episodes.len() {
            self.relation_prior = relations::RelationPrior::fit(
                &self.episodes,
                self.engine().omni_model().config().num_classes,
                &self.action_space,
                self.cfg.gamma,
                self.cfg.device,
            )?;
            self.relation_episodes = self.episodes.len();
        }
        Ok(())
    }

    /// Project the replay guide into a separate, greedy actor without any optimizer steps.
    /// This leaves the training policy and critic untouched. The new value head starts at zero.
    ///
    /// Returns `None` when `relation_weight` is zero, evidence is insufficient, or any
    /// action or control lacks support. A local approximation represents pose dependence,
    /// so nearly tied scores can change order. Use greedy action selection.
    pub fn relation_actor(&mut self) -> Result<Option<OmniActorCritic>> {
        self.refresh_relations()?;
        let Some(prior) = &self.relation_prior else {
            return Ok(None);
        };
        let cfg = OmniActorCriticConfig::ranked_for_model(self.engine().omni_model().config());
        prior.actor(cfg, self.cfg.device)
    }

    /// Run `self.cfg.iterations` imagination Actor-Critic iterations and return [`OmniRlTrainReport`].
    pub fn train(&mut self) -> Result<OmniRlTrainReport> {
        self.train_iterations(self.cfg.iterations)
    }

    /// Run `num_iterations` imagination Actor-Critic updates.
    pub fn train_iterations(&mut self, num_iterations: usize) -> Result<OmniRlTrainReport> {
        ensure_omni!(num_iterations > 0, "OmniRlTrainer::train_iterations: num_iterations must be >= 1");
        self.refresh_relations()?;
        let (
            mut critic_losses,
            mut actor_losses,
            mut entropies,
            mut mean_imagined_returns,
            mut mean_critic_values,
        ) = (
            Vec::with_capacity(num_iterations),
            Vec::with_capacity(num_iterations),
            Vec::with_capacity(num_iterations),
            Vec::with_capacity(num_iterations),
            Vec::with_capacity(num_iterations),
        );
        for _ in 0..num_iterations {
            let m = self.train_one_iteration()?;
            critic_losses.push(m.critic_loss);
            actor_losses.push(m.actor_loss);
            entropies.push(m.entropy);
            mean_imagined_returns.push(m.mean_root_return);
            mean_critic_values.push(m.mean_critic_value);
        }
        Ok(OmniRlTrainReport {
            relation_prior_active: self.relation_prior.is_some(),
            iterations_completed: num_iterations,
            actor_steps: self.actor_opt.step_count(),
            critic_steps: self.critic_opt.step_count(),
            final_critic_loss: critic_losses.last().copied().unwrap_or(f32::NAN),
            final_actor_loss: actor_losses.last().copied().unwrap_or(f32::NAN),
            final_imagined_return: mean_imagined_returns.last().copied().unwrap_or(f32::NAN),
            critic_losses,
            actor_losses,
            entropies,
            mean_imagined_returns,
            mean_critic_values,
            return_scale: self.actor_critic.return_normalizer.scale(),
            return_ema_lo: self.actor_critic.return_normalizer.ema_lo,
            return_ema_hi: self.actor_critic.return_normalizer.ema_hi,
        })
    }

    /// Dyna-style online rollout collection over any [`Environment`].
    pub fn collect_env_episodes(
        &mut self,
        env: &mut dyn Environment,
        num_episodes: usize,
        max_steps: usize,
        greedy: bool,
        planner_cfg: Option<&OmniPlannerConfig>,
    ) -> Result<OmniCollectReport> {
        ensure_omni!(
            num_episodes > 0 && max_steps > 0,
            "OmniRlTrainer::collect_env_episodes: num_episodes and max_steps must be >= 1"
        );
        let env_space = env.action_space();
        ensure_omni!(
            env_space == self.action_space,
            "OmniRlTrainer::collect_env_episodes: env action_space {:?} != trainer action_space {:?}",
            env_space,
            self.action_space
        );
        let mcfg = self.engine().omni_model().config().clone();
        let target_size = [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32];
        let [op_w, op_h] = mcfg.operating_size();
        let c_z = self.engine().model().codec().latent_channels();
        let (context_len, feature_dim, feature_mode) = (
            mcfg.context_len,
            self.actor_critic.config().feature_dim,
            self.actor_critic.config().feature_mode,
        );
        let normalize_frame = |frame: Image| {
            if [frame.width, frame.height] == target_size {
                frame
            } else {
                resize_frame(&frame, target_size, ResizeMode::default())
            }
        };

        let (mut total_return, mut total_steps) = (0.0f64, 0usize);
        for ep_i in 0..num_episodes {
            let ep_seed = mix_seed(&[self.cfg.seed, self.episodes.len() as u64, ep_i as u64, 0x4459_4E41]);
            let reset_frame = normalize_frame(env.reset(ep_seed).frame);
            let mut encoded_frames = encode_single_image(
                &reset_frame,
                self.engine().model().codec(),
                target_size,
                self.cfg.device,
            )?;
            let mut raw_images = vec![reset_frame];
            let (mut actions, mut rewards, mut dones) =
                (Vec::with_capacity(max_steps), Vec::with_capacity(max_steps), Vec::with_capacity(max_steps));
            let mut ep_ret = 0.0f64;

            for step_idx in 0..max_steps {
                let frame_win = &raw_images[raw_images.len().saturating_sub(context_len)..];
                let act_win = &actions[actions.len().saturating_sub(frame_win.len().saturating_sub(1))..];

                let action = if let Some(pcfg) = planner_cfg {
                    let engine = self.rollout_engine.as_mut().expect("rollout_engine always present");
                    plan_with_borrowed_engine(
                        engine,
                        frame_win,
                        act_win,
                        &self.action_space,
                        pcfg,
                        Some(&self.actor_critic),
                        ep_seed.wrapping_add(step_idx as u64),
                    )?
                    .best_action
                } else {
                    let _ng = no_grad();
                    let engine = self.rollout_engine.as_ref().expect("rollout_engine always present");
                    let ctx =
                        encode_context_frames(engine.model(), frame_win, self.cfg.device, engine.dtype())?;
                    let ah = build_action_history(
                        &mcfg.action,
                        context_len,
                        act_win,
                        engine.dtype(),
                        self.cfg.device,
                    )?;
                    let state = build_rollout_state(
                        engine.model(),
                        ctx,
                        ah,
                        engine.dtype(),
                        self.cfg.device,
                        step_idx as u64,
                        ep_seed,
                        "OmniRlTrainer::collect_env_episodes",
                    )?;
                    self.actor_critic.select_action(
                        engine.omni_model(),
                        &state,
                        &self.action_space,
                        greedy,
                        &mut self.rng,
                    )?
                };

                let out = env.step(&action);
                let next_frame = normalize_frame(out.frame);
                encoded_frames.extend_from_slice(&encode_single_image(
                    &next_frame,
                    self.engine().model().codec(),
                    target_size,
                    self.cfg.device,
                )?);
                raw_images.push(next_frame);
                actions.push(action);
                rewards.push(out.reward);
                dones.push(out.done);
                ep_ret += f64::from(out.reward);
                if out.done != DoneFlag::Running {
                    break;
                }
            }

            if actions.is_empty() {
                continue;
            }
            total_return += ep_ret;
            total_steps += actions.len();

            let (actions_discrete, actions_continuous) = pack_collected_actions(&actions, &mcfg.action)?;
            let episode = OmniRlEpisode {
                num_frames: raw_images.len(),
                frame_shape: [c_z, op_h, op_w],
                frames: encoded_frames,
                actions_discrete,
                actions_continuous,
                rewards: Some(rewards),
                dones,
            };
            episode.validate(&mcfg.action)?;
            let init_prio = self
                .episodes
                .iter()
                .flat_map(|c| c.transition_priorities.iter().copied().chain(std::iter::once(c.priority)))
                .fold(1.0f32, f32::max);
            let cached = build_cached_episode(
                self.engine().omni_model(),
                episode,
                feature_dim,
                feature_mode,
                &self.scorer,
                &self.cfg,
                init_prio,
            )?;
            self.episodes.push(cached);
        }

        let denom = num_episodes as f64;
        Ok(OmniCollectReport {
            episodes_collected: num_episodes,
            transitions_collected: total_steps,
            mean_episode_return: (total_return / denom) as f32,
            mean_episode_steps: (total_steps as f64 / denom) as f32,
            total_pool_episodes: self.episodes.len(),
        })
    }

    pub(super) fn pack_starting_batch(
        &self,
        episodes: &[&OmniRlEpisode],
        coords: &[(usize, usize)],
    ) -> Result<(Tensor, Tensor)> {
        let engine = self.engine();
        let mcfg = engine.omni_model().config();
        let (dev, dt) = (self.cfg.device, engine.dtype());
        Ok((
            pack_context_tensors(episodes, coords, mcfg.context_len, dev, dt)?,
            pack_action_history_tensors(episodes, coords, &mcfg.action, mcfg.context_len, dev, dt)?,
        ))
    }
}

pub(super) struct IterMetrics {
    pub critic_loss: f32,
    pub actor_loss: f32,
    pub entropy: f32,
    pub mean_root_return: f32,
    pub mean_critic_value: f32,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_rollout_state<M: OmniModel>(
    model: &M,
    context: Tensor,
    action_history: Tensor,
    dtype: folo_core::DType,
    dev: Device,
    step: u64,
    seed: u64,
    caller: &str,
) -> Result<OmniRolloutState> {
    let (_, _, h, w) = context.dims4()?;
    Ok(OmniRolloutState {
        context,
        action_history,
        memory: init_memory(model, 1, [h, w], dtype, dev, caller)?,
        last_future: None,
        prev_n3: None,
        prev_n3_tag: None,
        step,
        seed,
        philox_counter: 0,
    })
}

pub(super) fn to_dev_1d(vals: Vec<f32>, dev: Device) -> Result<Tensor> {
    let n = vals.len();
    move_to(Tensor::from_vec(vals, [n])?, dev)
}
