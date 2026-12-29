//! Native DreamerV3 / TD-MPC2 / PPO / Expected-Q Imagination Actor-Critic trainer ([`OmniRlTrainer`]).

mod imagination;
mod ranking;
mod relations;
mod updates;

use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad, with_autocast};
use folo_data::world::{Action, ActionSpace, DoneFlag, Environment, ResizeMode, WorldDataset, resize_frame};
use folo_data::{Image, mix_seed};
use folo_nn::Module;
use folo_nn::amp::GradScaler;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_vision::model::HeadMode;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::BatchedNoiseMode;

use crate::engine::helpers::init_memory;
use crate::engine::{BatchedOmniRolloutEngine, OmniModel, OmniRolloutState};
use crate::error::{OmniError, Result, ensure_omni, pub_accessors};
use crate::model::FoloOmniModel;
use crate::planner::{ObjectAwareBranchScorer, OmniPlannerConfig, plan_with_borrowed_engine};

use super::config::{
    OmniActorCriticConfig, OmniCollectReport, OmniRlFeatureMode, OmniRlTrainConfig, OmniRlTrainReport,
};
use super::dist::{move_to, to_cpu_f32_vec as download_f32_vec};
use super::episodes::{
    CachedRlEpisode, OmniRlEpisode, build_cached_episode, checked_scores_to_f32, encode_single_frame_tensor,
    encode_single_image, map_encoded_episodes, pack_action_history_tensors, pack_collected_actions,
    pack_context_tensors,
};
use super::features::{OmniRlFeatures, extract_rl_features_from_parts, object_relations, policy_class_map};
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

    pub_accessors! {
        /// Borrow the active [`OmniRlTrainConfig`].
        ref config => cfg: OmniRlTrainConfig;
        /// Borrow the live [`OmniActorCritic`].
        ref actor_critic => actor_critic: OmniActorCritic;
        /// Mutably borrow the live [`OmniActorCritic`].
        mut actor_critic_mut => actor_critic: OmniActorCritic;
        /// Action space trained over.
        ref action_space => action_space: ActionSpace;
        /// Number of episodes currently in the trainer's replay pool.
        call num_episodes => episodes.len() -> usize;
    }

    /// Borrow the underlying frozen [`OmniModel`].
    pub fn world_model(&self) -> &M {
        self.engine().model()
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
        if planner_cfg.is_none() {
            ensure_omni!(
                !mcfg.pixel_perception,
                "folo_omni::rl: extracting RL features directly from latent rollout context is unsupported when pixel_perception=true; pass a precomputed OmniPerceptionContext via extract_rl_features_from_ctx_mode"
            );
            validate_action_space_compat(
                &self.actor_critic.config().action,
                &self.action_space,
                "OmniActorCritic::select_action",
            )?;
        }
        let target_size = [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32];
        let pixel_hw = [mcfg.image_size[1], mcfg.image_size[0]];
        let [op_w, op_h] = mcfg.operating_size();
        let c_z = self.engine().model().codec().latent_channels();
        let frame_shape = [c_z, op_h, op_w];
        let frame_elems = c_z * op_h * op_w;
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

        let score = self.cfg.offline_critic_weight > 0.0 || self.cfg.relation_weight > 0.0;
        let need_dets = score && self.scorer.needs_detections();
        let zero_mem = if planner_cfg.is_none()
            && feature_mode != OmniRlFeatureMode::ObjectRelations
            && mcfg.memory_channels > 0
        {
            let _ng = no_grad();
            Some(Tensor::zeros_with(
                [1, mcfg.memory_channels, op_h / 8, op_w / 8],
                self.engine().omni_model().weight_dtype(),
                self.cfg.device,
            )?)
        } else {
            None
        };

        const MAX_INIT_STEPS: usize = 64;
        const MAX_INIT_FLOATS: usize = 4 * 1024 * 1024;
        let init_steps = max_steps.min(MAX_INIT_STEPS);
        let init_frames = init_steps.saturating_add(1);

        let (mut total_return, mut total_steps) = (0.0f64, 0usize);
        for ep_i in 0..num_episodes {
            let ep_seed = mix_seed(&[self.cfg.seed, self.episodes.len() as u64, ep_i as u64, 0x4459_4E41]);
            let reset_frame = normalize_frame(env.reset(ep_seed).frame);
            let (mut actions, mut rewards, mut dones) = (
                Vec::with_capacity(init_steps),
                Vec::with_capacity(init_steps),
                Vec::with_capacity(init_steps),
            );
            let mut ep_ret = 0.0f64;

            let (episode, prebuilt) = if let Some(pcfg) = planner_cfg {
                let mut encoded_frames = encode_single_image(
                    &reset_frame,
                    self.engine().model().codec(),
                    target_size,
                    self.cfg.device,
                )?;
                let mut raw_images = vec![reset_frame];
                for step_idx in 0..max_steps {
                    let frame_win = &raw_images[raw_images.len().saturating_sub(context_len)..];
                    let act_win = &actions[actions.len().saturating_sub(frame_win.len().saturating_sub(1))..];
                    let engine = self.rollout_engine.as_mut().expect("rollout_engine always present");
                    let action = plan_with_borrowed_engine(
                        engine,
                        frame_win,
                        act_win,
                        &self.action_space,
                        pcfg,
                        Some(&self.actor_critic),
                        ep_seed.wrapping_add(step_idx as u64),
                    )?
                    .best_action;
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
                let (actions_discrete, actions_continuous) = pack_collected_actions(&actions, &mcfg.action)?;
                let episode = OmniRlEpisode {
                    num_frames: raw_images.len(),
                    frame_shape,
                    frames: encoded_frames,
                    actions_discrete,
                    actions_continuous,
                    rewards: Some(rewards),
                    dones,
                };
                (episode, None)
            } else {
                // Single-pass actor rollout: encode each unique frame once through the codec and
                // once through perception (reusing cached prev_n3 across steps), capturing replay
                // features and optional successor-frame detections inline so no post-episode
                // re-encoding pass is needed.
                let weight_dt = self.engine().omni_model().weight_dtype();
                let (first_host, mut cur_frame_dev) = encode_single_frame_tensor(
                    &reset_frame,
                    self.engine().model().codec(),
                    target_size,
                    frame_shape,
                    self.cfg.device,
                    weight_dt,
                )?;
                let init_frame_cap =
                    init_frames.saturating_mul(frame_elems).min(MAX_INIT_FLOATS).max(frame_elems);
                let init_feat_cap =
                    init_frames.saturating_mul(feature_dim).min(MAX_INIT_FLOATS).max(feature_dim);
                let mut encoded_frames = Vec::with_capacity(init_frame_cap);
                encoded_frames.extend_from_slice(&first_host);
                let is_cpu = self.cfg.device.is_cpu();
                let mut cached_features = if is_cpu { Vec::with_capacity(init_feat_cap) } else { Vec::new() };
                let mut gpu_feat_rows = if is_cpu { Vec::new() } else { Vec::with_capacity(init_frames) };
                let mut successor_dets = need_dets.then(|| Vec::with_capacity(init_steps));
                let mut prev_n3: Option<Tensor> = None;

                for step_idx in 0..max_steps {
                    let (feats, next_n3, dets_opt) = {
                        let engine = self.rollout_engine.as_ref().expect("rollout_engine always present");
                        eval_collect_frame(
                            engine.omni_model(),
                            &cur_frame_dev,
                            prev_n3.as_ref(),
                            zero_mem.as_ref(),
                            feature_mode,
                            (need_dets && step_idx > 0).then_some((
                                pixel_hw,
                                &self.cfg.nms,
                                self.cfg.iou_alpha,
                            )),
                        )?
                    };
                    if is_cpu {
                        cached_features.extend(download_f32_vec(feats.as_tensor())?);
                    } else {
                        gpu_feat_rows.push(feats.as_tensor().clone());
                    }
                    if let (Some(dst), Some(dets)) = (successor_dets.as_mut(), dets_opt) {
                        dst.push(dets);
                    }
                    prev_n3 = next_n3;

                    let action = with_autocast(false, || {
                        self.actor_critic.select_action_from_features(
                            feats.as_tensor(),
                            &self.action_space,
                            greedy,
                            &mut self.rng,
                        )
                    })?;
                    validate_collected_action(&action, &self.action_space)?;

                    let out = env.step(&action);
                    let next_frame = normalize_frame(out.frame);
                    let (next_host, next_dev) = encode_single_frame_tensor(
                        &next_frame,
                        self.engine().model().codec(),
                        target_size,
                        frame_shape,
                        self.cfg.device,
                        weight_dt,
                    )?;
                    encoded_frames.extend_from_slice(&next_host);
                    cur_frame_dev = next_dev;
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
                let (last_feats, _, last_dets) = {
                    let engine = self.rollout_engine.as_ref().expect("rollout_engine always present");
                    eval_collect_frame(
                        engine.omni_model(),
                        &cur_frame_dev,
                        prev_n3.as_ref(),
                        zero_mem.as_ref(),
                        feature_mode,
                        need_dets.then_some((pixel_hw, &self.cfg.nms, self.cfg.iou_alpha)),
                    )?
                };
                if is_cpu {
                    cached_features.extend(download_f32_vec(last_feats.as_tensor())?);
                } else {
                    gpu_feat_rows.push(last_feats.as_tensor().clone());
                    let _ng = no_grad();
                    let stacked = Tensor::cat(&gpu_feat_rows, 0)?;
                    cached_features = download_f32_vec(&stacked)?;
                }
                if let (Some(dst), Some(dets)) = (successor_dets.as_mut(), last_dets) {
                    dst.push(dets);
                }

                if encoded_frames.capacity() > encoded_frames.len().saturating_add(frame_elems) {
                    encoded_frames.shrink_to_fit();
                }
                if cached_features.capacity() > cached_features.len().saturating_add(feature_dim) {
                    cached_features.shrink_to_fit();
                }

                let num_frames = actions.len() + 1;
                let (actions_discrete, actions_continuous) = pack_collected_actions(&actions, &mcfg.action)?;
                let episode = OmniRlEpisode {
                    num_frames,
                    frame_shape,
                    frames: encoded_frames,
                    actions_discrete,
                    actions_continuous,
                    rewards: Some(rewards),
                    dones,
                };
                (episode, Some((cached_features, successor_dets)))
            };

            total_return += ep_ret;
            total_steps += actions.len();

            episode.validate(&mcfg.action)?;
            let init_prio = self
                .episodes
                .iter()
                .flat_map(|c| c.transition_priorities.iter().copied().chain(std::iter::once(c.priority)))
                .fold(1.0f32, f32::max);
            let cached = match prebuilt {
                Some((cached_features, successor_dets)) => {
                    let scored_rewards = if score {
                        let raw_rews = episode.rewards.as_deref().expect("collected rewards");
                        let values =
                            self.scorer.score_batch(successor_dets.as_deref(), pixel_hw, raw_rews)?;
                        Some(checked_scores_to_f32(&values)?)
                    } else {
                        None
                    };
                    debug_assert_eq!(cached_features.len(), episode.num_frames * feature_dim);
                    CachedRlEpisode::new(
                        episode,
                        cached_features,
                        feature_dim,
                        feature_mode,
                        scored_rewards,
                        init_prio,
                    )
                }
                None => build_cached_episode(
                    self.engine().omni_model(),
                    episode,
                    feature_dim,
                    feature_mode,
                    &self.scorer,
                    &self.cfg,
                    init_prio,
                )?,
            };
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

fn validate_collected_action(action: &Action, action_space: &ActionSpace) -> Result<()> {
    match (action, action_space) {
        (Action::Discrete(idx), ActionSpace::Discrete { names }) => {
            ensure_omni!(
                (*idx as usize) < names.len(),
                "OmniRlTrainer::collect_env_episodes: discrete action {idx} >= num_actions ({})",
                names.len()
            );
            Ok(())
        }
        (Action::Continuous(vals), ActionSpace::Continuous { dim, low, high, .. }) => {
            ensure_omni!(
                vals.len() == *dim,
                "OmniRlTrainer::collect_env_episodes: continuous action len ({}) != {dim}",
                vals.len()
            );
            for (d, &v) in vals.iter().enumerate() {
                ensure_omni!(
                    v.is_finite() && v >= low[d] && v <= high[d],
                    "OmniRlTrainer::collect_env_episodes: continuous action[{d}] ({v}) is non-finite or outside [{}, {}]",
                    low[d],
                    high[d]
                );
            }
            Ok(())
        }
        _ => Err(OmniError::Invalid(format!(
            "OmniRlTrainer::collect_env_episodes: action {action:?} does not match action_space {action_space:?}"
        ))),
    }
}

/// Evaluate one operating-space frame `[1, C_z, H_op, W_op]` once through perception, extracting
/// RL state features (reusing `prev_n3` across steps) and optional detections for transition
/// scoring in the same forward pass.
fn eval_collect_frame(
    omni: &FoloOmniModel,
    frame_dev: &Tensor,
    prev_n3: Option<&Tensor>,
    zero_mem: Option<&Tensor>,
    feature_mode: OmniRlFeatureMode,
    det_spec: Option<([usize; 2], &NmsConfig, f32)>,
) -> Result<(OmniRlFeatures, Option<Tensor>, Option<Vec<Detection>>)> {
    let _ng = no_grad();
    with_autocast(false, || {
        let inputs = omni.encoder.forward_neck_inputs_opt(frame_dev, false)?;
        let (neck, _) = omni.neck.forward_into_inputs_opt(inputs, det_spec.is_some())?;
        let mut cls_maps = None;
        let dets_opt = if let Some((pixel_hw, nms, iou_alpha)) = det_spec {
            let (head, maps) = omni.detect_head.forward_with_cls_maps_mode(&neck, pixel_hw, true)?;
            // Policies always consume one-to-many class maps, even when scoring O2O boxes.
            if omni.detect_head.head_mode() == HeadMode::O2m {
                cls_maps = Some(maps);
            }
            Some(head.detections(nms, iou_alpha)?.pop().unwrap_or_default())
        } else {
            None
        };
        let s3 = policy_class_map(omni, &neck, cls_maps.as_ref(), feature_mode)?;
        if feature_mode == OmniRlFeatureMode::ObjectRelations {
            let feats = object_relations(&s3, neck.n3.dtype())?;
            return Ok((feats, None, dets_opt));
        }
        let has_temporal = omni.config().context_len >= 2;
        let delta_n3 = if has_temporal {
            match prev_n3 {
                Some(prev) => neck.n3.sub(prev)?,
                None => neck.n3.sub(&neck.n3)?,
            }
        } else {
            Tensor::zeros_with(neck.n3.dims(), neck.n3.dtype(), neck.n3.device())?
        };
        let feats =
            extract_rl_features_from_parts(&neck.n3, &s3, &delta_n3, &neck.n5, zero_mem, feature_mode)?;
        let next_n3 = has_temporal.then_some(neck.n3);
        Ok((feats, next_n3, dets_opt))
    })
}

pub(super) fn to_dev_1d(vals: Vec<f32>, dev: Device) -> Result<Tensor> {
    let n = vals.len();
    move_to(Tensor::from_vec(vals, [n])?, dev)
}
