//! Native DreamerV3 / TD-MPC2 / PPO / Expected-Q Imagination Actor-Critic trainer
//! ([`OmniRlTrainer`]) with:
//! - Parallel GPU imagination rollouts via [`BatchedOmniRolloutEngine`] (`ForwardPlans`) and
//!   zero-duplicate-perception `FuturePyramid` + cached-root feature extraction,
//! - Neural and/or zero-shot [`folo_api::OmniPlanObjective`] reward shaping + epistemic
//!   critic-ensemble disagreement curiosity,
//! - Survival-weighted TD(λ) returns, DreamerV3 5th/95th percentile [`ReturnNormalizer`], and
//!   TD-error prioritized start-state sampling,
//! - Twin/ensemble distributional [`folo_world::SymlogTwoHot`] `V(s)` or discrete `Q(s, a)` critics
//!   with DreamerV3 slow-EMA target regularization and offline real-dataset TD(λ) grounding,
//! - Multi-epoch PPO-clipped trust-region updates or Zero-Variance Exact Discrete Expected-Q Soft
//!   Policy Gradients + entropy bonus + optional BC anchor + periodic MPC expert distillation,
//! - Dyna-style [`OmniRlTrainer::collect_env_episodes`] over any [`folo_data::world::Environment`].

mod imagination;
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
use crate::error::{OmniError, Result};
use crate::planner::{ObjectAwareBranchScorer, OmniPlannerConfig, plan_with_borrowed_engine};

use super::config::{
    OmniActorCriticConfig, OmniCollectReport, OmniRlFeatureMode, OmniRlTrainConfig, OmniRlTrainReport,
};
use super::episodes::{
    CachedRlEpisode, OmniRlEpisode, encode_single_image, encode_world_dataset_episodes,
    extract_episode_features, pack_action_history_tensors, pack_collected_actions, pack_context_tensors,
    score_episode_rewards,
};
use super::model::{OmniActorCritic, validate_action_space_compat};
use super::returns::ReturnNormalizer;

/// Native DreamerV3 / TD-MPC2 / PPO / Expected-Q Imagination Actor-Critic trainer over any frozen
/// [`OmniModel`] (`FoloOmniModel` or `LatentOmniModel`).
pub struct OmniRlTrainer<M: OmniModel> {
    pub(super) cfg: OmniRlTrainConfig,
    /// Owned batched rollout engine (wrapped in `Option` solely so MPC distillation can briefly
    /// move it into `OmniPlanner::from_engine` and immediately restore it via `into_engine`).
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
        let mut init_rng = Rng::seed(mix_seed(&[train_cfg.seed, 0x524C_494E]));
        let actor_critic = OmniActorCritic::new(ac_cfg, &mut init_rng)?;
        let action_space = dataset.action_space().clone();
        Self::with_actor_critic(world_model, actor_critic, action_space, train_cfg, dataset)
    }

    /// Construct an [`OmniRlTrainer`] starting from an existing [`OmniActorCritic`] (e.g. warm-started
    /// from disk) over a frozen [`OmniModel`] and [`WorldDataset`].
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
        if &action_space != dataset.action_space() {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainer::with_actor_critic: supplied action_space ({action_space:?}) does not match dataset.action_space() ({:?})",
                dataset.action_space()
            )));
        }
        if world_model.device() != train_cfg.device {
            world_model.to_device(train_cfg.device)?;
        }
        world_model.eval();
        let episodes = encode_world_dataset_episodes(dataset, &world_model, world_model.device())?;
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
        if raw_episodes.is_empty() {
            return Err(OmniError::Invalid("OmniRlTrainer: episodes cannot be empty".into()));
        }

        let mcfg = world_model.omni_model().config().clone();
        let feature_mode = actor_critic.config().feature_mode;
        let expected_feat_dim = OmniActorCriticConfig::feature_dim_for_model_mode(&mcfg, feature_mode);
        if actor_critic.config().feature_dim != expected_feat_dim {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainer: actor_critic.feature_dim ({}) != model feature_dim ({expected_feat_dim}) for mode {feature_mode:?}",
                actor_critic.config().feature_dim
            )));
        }
        if actor_critic.config().action != mcfg.action {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainer: actor_critic.action ({:?}) != model.action ({:?})",
                actor_critic.config().action,
                mcfg.action
            )));
        }
        validate_action_space_compat(&mcfg.action, &action_space, "OmniRlTrainer::from_episodes")?;

        let scorer =
            ObjectAwareBranchScorer::new(train_cfg.objectives.clone(), &mcfg.class_names, mcfg.num_classes)?;
        if scorer.uses_neural_reward() && !mcfg.predict_reward_done {
            return Err(OmniError::Invalid(
                "OmniRlTrainer: NeuralReward objective requires model predict_reward_done = true".into(),
            ));
        }
        if let Some(ref pcfg) = train_cfg.mpc_distill_planner {
            let distill_scorer = pcfg.validate(&action_space, &mcfg.class_names, mcfg.num_classes)?;
            if distill_scorer.uses_neural_reward() && !mcfg.predict_reward_done {
                return Err(OmniError::Invalid(
                    "OmniRlTrainer: mpc_distill_planner NeuralReward requires model predict_reward_done = true"
                        .into(),
                ));
            }
        }

        // Place both frozen world model and trainable Actor-Critic on `train_cfg.device`.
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
        let mut cached_episodes = Vec::with_capacity(raw_episodes.len());
        for (i, ep) in raw_episodes.into_iter().enumerate() {
            ep.validate(&mcfg.action)?;
            ep.validate_action_bounds(&action_space)
                .map_err(|e| OmniError::Invalid(format!("OmniRlTrainer: episode {i}: {e}")))?;
            if ep.frame_shape != expected_frame_shape {
                return Err(OmniError::Invalid(format!(
                    "OmniRlTrainer: episode {i} frame_shape {:?} != expected {expected_frame_shape:?}",
                    ep.frame_shape
                )));
            }
            let features = extract_episode_features(
                world_model.omni_model(),
                &ep,
                expected_feat_dim,
                feature_mode,
                train_cfg.device,
            )?;
            let scored_rewards = if train_cfg.offline_critic_weight > 0.0 {
                score_episode_rewards(
                    world_model.omni_model(),
                    &ep,
                    &scorer,
                    &train_cfg.nms,
                    train_cfg.iou_alpha,
                    train_cfg.device,
                )?
            } else {
                None
            };
            cached_episodes.push(CachedRlEpisode::new(
                ep,
                features,
                expected_feat_dim,
                feature_mode,
                scored_rewards,
                1.0,
            ));
        }

        let mut rollout_engine = BatchedOmniRolloutEngine::new(
            world_model,
            train_cfg.sample,
            train_cfg.batch_size,
            mix_seed(&[train_cfg.seed, 0x524C_524F]),
        )?;
        rollout_engine.set_noise_mode(BatchedNoiseMode::Independent);

        let actor_groups = StandardGroups::from_module(&actor_critic.actor).into_groups(
            train_cfg.actor_lr,
            0.9,
            train_cfg.weight_decay,
        );
        let critic_groups = StandardGroups::from_module(actor_critic.active_critics_module()).into_groups(
            train_cfg.critic_lr,
            0.9,
            train_cfg.weight_decay,
        );
        let actor_opt = AdamW::new(actor_groups)?;
        let critic_opt = AdamW::new(critic_groups)?;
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

    /// Run `self.cfg.iterations` imagination Actor-Critic iterations and return [`OmniRlTrainReport`].
    pub fn train(&mut self) -> Result<OmniRlTrainReport> {
        self.train_iterations(self.cfg.iterations)
    }

    /// Run `num_iterations` imagination Actor-Critic updates (useful inside Dyna collect-then-train loops).
    pub fn train_iterations(&mut self, num_iterations: usize) -> Result<OmniRlTrainReport> {
        if num_iterations == 0 {
            return Err(OmniError::Invalid(
                "OmniRlTrainer::train_iterations: num_iterations must be >= 1".into(),
            ));
        }
        let mut critic_losses = Vec::with_capacity(num_iterations);
        let mut actor_losses = Vec::with_capacity(num_iterations);
        let mut entropies = Vec::with_capacity(num_iterations);
        let mut mean_imagined_returns = Vec::with_capacity(num_iterations);
        let mut mean_critic_values = Vec::with_capacity(num_iterations);

        for _ in 0..num_iterations {
            let m = self.train_one_iteration()?;
            critic_losses.push(m.critic_loss);
            actor_losses.push(m.actor_loss);
            entropies.push(m.entropy);
            mean_imagined_returns.push(m.mean_root_return);
            mean_critic_values.push(m.mean_critic_value);
        }

        let final_critic_loss = critic_losses.last().copied().unwrap_or(f32::NAN);
        let final_actor_loss = actor_losses.last().copied().unwrap_or(f32::NAN);
        let final_imagined_return = mean_imagined_returns.last().copied().unwrap_or(f32::NAN);
        Ok(OmniRlTrainReport {
            iterations_completed: num_iterations,
            actor_steps: self.actor_opt.step_count(),
            critic_steps: self.critic_opt.step_count(),
            critic_losses,
            actor_losses,
            entropies,
            mean_imagined_returns,
            mean_critic_values,
            return_scale: self.actor_critic.return_normalizer.scale(),
            return_ema_lo: self.actor_critic.return_normalizer.ema_lo,
            return_ema_hi: self.actor_critic.return_normalizer.ema_hi,
            final_critic_loss,
            final_actor_loss,
            final_imagined_return,
        })
    }

    /// Dyna-style online rollout collection over any [`Environment`].
    ///
    /// Runs `num_episodes` episodes (up to `max_steps` each) selecting actions via either:
    /// - the fast sub-millisecond live Actor (`planner_cfg = None`), or
    /// - [`crate::OmniPlanner`] (`planner_cfg = Some(&OmniPlannerConfig)`),
    ///
    /// encodes every collected episode into model operating space, pre-extracts its RL state
    /// features using `actor_critic.config().feature_mode`, and appends it to the replay pool.
    ///
    /// Note: When `planner_cfg = Some(...)` and `actor_critic.config().feature_mode` is
    /// [`OmniRlFeatureMode::GeoSpatial`], collection currently falls back to pure Object-Aware MPC
    /// (without attaching the Actor-Critic to `OmniPlanner`) until Wave-2 wires `GeoSpatial`
    /// support into `OmniPlanner`.
    pub fn collect_env_episodes(
        &mut self,
        env: &mut dyn Environment,
        num_episodes: usize,
        max_steps: usize,
        greedy: bool,
        planner_cfg: Option<&OmniPlannerConfig>,
    ) -> Result<OmniCollectReport> {
        if num_episodes == 0 || max_steps == 0 {
            return Err(OmniError::Invalid(
                "OmniRlTrainer::collect_env_episodes: num_episodes and max_steps must be >= 1".into(),
            ));
        }
        let env_space = env.action_space();
        if env_space != self.action_space {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainer::collect_env_episodes: env action_space {:?} != trainer action_space {:?}",
                env_space, self.action_space
            )));
        }
        let mcfg = self.engine().omni_model().config().clone();
        let target_size = [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32];
        let [op_w, op_h] = mcfg.operating_size();
        let c_z = self.engine().model().codec().latent_channels();
        let context_len = mcfg.context_len;
        let feature_dim = self.actor_critic.config().feature_dim;
        let feature_mode = self.actor_critic.config().feature_mode;
        let normalize_frame = |frame: Image| -> Image {
            if [frame.width, frame.height] == target_size {
                frame
            } else {
                resize_frame(&frame, target_size, ResizeMode::default())
            }
        };

        let mut total_return = 0.0f64;
        let mut total_steps = 0usize;

        for ep_i in 0..num_episodes {
            let ep_seed = mix_seed(&[self.cfg.seed, self.episodes.len() as u64, ep_i as u64, 0x4459_4E41]);
            let reset_out = env.reset(ep_seed);
            let reset_frame = normalize_frame(reset_out.frame);
            let mut encoded_frames = encode_single_image(
                &reset_frame,
                self.engine().model().codec(),
                target_size,
                self.cfg.device,
            )?;
            let mut raw_images = vec![reset_frame];
            let mut actions = Vec::with_capacity(max_steps);
            let mut rewards = Vec::with_capacity(max_steps);
            let mut dones = Vec::with_capacity(max_steps);
            let mut ep_ret = 0.0f64;

            for step_idx in 0..max_steps {
                let win_start = raw_images.len().saturating_sub(context_len);
                let frame_win = &raw_images[win_start..];
                let act_start = actions.len().saturating_sub(frame_win.len().saturating_sub(1));
                let act_win = &actions[act_start..];

                let action = if let Some(pcfg) = planner_cfg {
                    // Planner validates legacy feature_dim when actor_critic is passed; fall back
                    // cleanly to pure Object-Aware MPC for GeoSpatial actors until planner wiring lands.
                    let ac_opt =
                        (feature_mode == OmniRlFeatureMode::LegacyPool).then_some(&self.actor_critic);
                    let engine = self.rollout_engine.as_mut().expect("rollout_engine always present");
                    let plan = plan_with_borrowed_engine(
                        engine,
                        frame_win,
                        act_win,
                        &self.action_space,
                        pcfg,
                        ac_opt,
                        ep_seed.wrapping_add(step_idx as u64),
                    )?;
                    plan.best_action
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
                    let (_, _, h, w) = ctx.dims4()?;
                    let mem = init_memory(
                        engine.model(),
                        1,
                        [h, w],
                        engine.dtype(),
                        self.cfg.device,
                        "OmniRlTrainer::collect_env_episodes",
                    )?;
                    let state = OmniRolloutState {
                        context: ctx,
                        action_history: ah,
                        memory: mem,
                        last_future: None,
                        prev_n3: None,
                        prev_n3_tag: None,
                        step: step_idx as u64,
                        seed: ep_seed,
                        philox_counter: 0,
                    };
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
                let enc = encode_single_image(
                    &next_frame,
                    self.engine().model().codec(),
                    target_size,
                    self.cfg.device,
                )?;
                raw_images.push(next_frame);
                encoded_frames.extend_from_slice(&enc);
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
            let features = extract_episode_features(
                self.engine().omni_model(),
                &episode,
                feature_dim,
                feature_mode,
                self.cfg.device,
            )?;
            let scored_rewards = if self.cfg.offline_critic_weight > 0.0 {
                score_episode_rewards(
                    self.engine().omni_model(),
                    &episode,
                    &self.scorer,
                    &self.cfg.nms,
                    self.cfg.iou_alpha,
                    self.cfg.device,
                )?
            } else {
                None
            };
            let init_prio = self
                .episodes
                .iter()
                .flat_map(|c| c.transition_priorities.iter().copied().chain(std::iter::once(c.priority)))
                .fold(1.0f32, f32::max);
            self.episodes.push(CachedRlEpisode::new(
                episode,
                features,
                feature_dim,
                feature_mode,
                scored_rewards,
                init_prio,
            ));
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
        let dev = self.cfg.device;
        let dt = engine.dtype();
        let ctx = pack_context_tensors(episodes, coords, mcfg.context_len, dev, dt)?;
        let ah = pack_action_history_tensors(episodes, coords, &mcfg.action, mcfg.context_len, dev, dt)?;
        Ok((ctx, ah))
    }
}

pub(super) struct IterMetrics {
    pub critic_loss: f32,
    pub actor_loss: f32,
    pub entropy: f32,
    pub mean_root_return: f32,
    pub mean_critic_value: f32,
}

pub(super) fn to_dev_1d(vals: Vec<f32>, dev: Device) -> Result<Tensor> {
    let n = vals.len();
    let mut t = Tensor::from_vec(vals, [n])?;
    if !dev.is_cpu() {
        t = t.to_device(dev)?;
    }
    Ok(t)
}
