//! Native DreamerV3 / TD-MPC2 Imagination Actor-Critic trainer ([`OmniRlTrainer`]) with:
//! - Parallel GPU imagination rollouts via [`BatchedOmniRolloutEngine`] (`ForwardPlans`),
//! - Neural and/or zero-shot [`folo_api::OmniPlanObjective`] reward shaping,
//! - Survival-weighted TD(λ) returns and DreamerV3 5th/95th percentile [`ReturnNormalizer`],
//! - Twin/ensemble distributional [`folo_world::SymlogTwoHot`] critics with DreamerV3 slow-EMA
//!   target regularization and optional offline real-dataset TD(λ) critic grounding,
//! - Survival-weighted policy gradient + entropy bonus + optional offline behavior-cloning anchor,
//! - Dyna-style [`OmniRlTrainer::collect_env_episodes`] over any [`folo_data::world::Environment`].

use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad, with_autocast};
use folo_data::mix_seed;
use folo_data::world::{Action, ActionSpace, DoneFlag, Environment, WorldDataset};
use folo_nn::Module;
use folo_nn::amp::GradScaler;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_world::{BatchedNoiseMode, WorldActionConfig, compute_lambda_returns};

use crate::engine::helpers::{
    build_action_history, encode_context_frames, future_pyramid_pixel_hw, init_memory,
};
use crate::engine::{BatchedOmniRolloutEngine, OmniModel, OmniRolloutState};
use crate::error::{OmniError, Result};
use crate::planner::{ObjectAwareBranchScorer, OmniPlannerConfig, plan_with_borrowed_engine};

use super::config::{OmniActorCriticConfig, OmniCollectReport, OmniRlTrainConfig, OmniRlTrainReport};
use super::episodes::{
    CachedRlEpisode, OmniRlEpisode, encode_single_image, encode_world_dataset_episodes,
    extract_episode_features, pack_action_history_tensors, pack_collected_actions, pack_context_tensors,
};
use super::features::extract_rl_features_from_batched_state;
use super::model::{OmniActorCritic, validate_action_space_compat};
use super::returns::{ReturnNormalizer, compute_imagination_lambda_returns, compute_survival_weights};

/// Native DreamerV3 / TD-MPC2 Imagination Actor-Critic trainer over any frozen [`OmniModel`]
/// (`FoloOmniModel` or `LatentOmniModel`).
pub struct OmniRlTrainer<M: OmniModel> {
    cfg: OmniRlTrainConfig,
    rollout_engine: BatchedOmniRolloutEngine<M>,
    actor_critic: OmniActorCritic,
    action_space: ActionSpace,
    scorer: ObjectAwareBranchScorer,
    actor_opt: AdamW,
    critic_opt: AdamW,
    actor_acc: GradAccumulator,
    critic_acc: GradAccumulator,
    actor_scaler: Option<GradScaler>,
    critic_scaler: Option<GradScaler>,
    episodes: Vec<CachedRlEpisode>,
    rng: Rng,
    iter_count: usize,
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
        world_model: M,
        actor_critic: OmniActorCritic,
        action_space: ActionSpace,
        train_cfg: OmniRlTrainConfig,
        dataset: &dyn WorldDataset,
    ) -> Result<Self> {
        train_cfg.validate()?;
        let episodes = encode_world_dataset_episodes(dataset, &world_model, train_cfg.device)?;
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
        let expected_feat_dim = OmniActorCriticConfig::feature_dim_for_model(&mcfg);
        if actor_critic.config().feature_dim != expected_feat_dim {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainer: actor_critic.feature_dim ({}) != model feature_dim ({expected_feat_dim})",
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
            if ep.frame_shape != expected_frame_shape {
                return Err(OmniError::Invalid(format!(
                    "OmniRlTrainer: episode {i} frame_shape {:?} != expected {expected_frame_shape:?}",
                    ep.frame_shape
                )));
            }
            let features =
                extract_episode_features(world_model.omni_model(), &ep, expected_feat_dim, train_cfg.device)?;
            cached_episodes.push(CachedRlEpisode { episode: ep, features, feature_dim: expected_feat_dim });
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
        let critic_groups = StandardGroups::from_module(&actor_critic.critics).into_groups(
            train_cfg.critic_lr,
            0.9,
            train_cfg.weight_decay,
        );
        let actor_opt = AdamW::new(actor_groups)?;
        let critic_opt = AdamW::new(critic_groups)?;
        let actor_acc = GradAccumulator::new(&actor_critic.actor.parameters());
        let critic_acc = GradAccumulator::new(&actor_critic.critics.parameters());
        let actor_scaler = train_cfg.amp.then(GradScaler::new);
        let critic_scaler = train_cfg.amp.then(GradScaler::new);
        let rng = Rng::seed(mix_seed(&[train_cfg.seed, 0x524C_5452]));

        Ok(Self {
            cfg: train_cfg,
            rollout_engine,
            actor_critic,
            action_space,
            scorer,
            actor_opt,
            critic_opt,
            actor_acc,
            critic_acc,
            actor_scaler,
            critic_scaler,
            episodes: cached_episodes,
            rng,
            iter_count: 0,
        })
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
        self.rollout_engine.model()
    }

    /// Action space trained over.
    pub fn action_space(&self) -> &ActionSpace {
        &self.action_space
    }

    /// Number of episodes currently in the trainer's replay pool.
    pub fn num_episodes(&self) -> usize {
        self.episodes.len()
    }

    /// Consume the trainer and return the trained eval-mode [`OmniActorCritic`].
    pub fn into_actor_critic(self) -> OmniActorCritic {
        self.actor_critic.eval();
        self.actor_critic
    }

    /// Consume the trainer and return `(world_model, eval_actor_critic)`.
    pub fn into_parts(self) -> (M, OmniActorCritic) {
        self.actor_critic.eval();
        (self.rollout_engine.into_model(), self.actor_critic)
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
    /// - TD-MPC2 Policy-Guided [`crate::OmniPlanner`] (`planner_cfg = Some(&OmniPlannerConfig)`),
    ///
    /// encodes every collected episode into model operating space, pre-extracts its RL state
    /// features, and appends it to the trainer's episode pool for subsequent imagination updates.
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
        let mcfg = self.rollout_engine.omni_model().config().clone();
        let target_size = [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32];
        let [op_w, op_h] = mcfg.operating_size();
        let c_z = self.rollout_engine.model().codec().latent_channels();
        let context_len = mcfg.context_len;
        let feature_dim = self.actor_critic.config().feature_dim;

        let mut total_return = 0.0f64;
        let mut total_steps = 0usize;

        for ep_i in 0..num_episodes {
            let ep_seed = mix_seed(&[self.cfg.seed, self.episodes.len() as u64, ep_i as u64, 0x4459_4E41]);
            let reset_out = env.reset(ep_seed);
            let mut raw_images = vec![reset_out.frame.clone()];
            let mut encoded_frames = encode_single_image(
                &reset_out.frame,
                self.rollout_engine.model().codec(),
                target_size,
                self.cfg.device,
            )?;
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
                    let plan = plan_with_borrowed_engine(
                        &mut self.rollout_engine,
                        frame_win,
                        act_win,
                        &self.action_space,
                        pcfg,
                        Some(&self.actor_critic),
                        ep_seed.wrapping_add(step_idx as u64),
                    )?;
                    plan.best_action
                } else {
                    let _ng = no_grad();
                    let ctx = encode_context_frames(
                        self.rollout_engine.model(),
                        frame_win,
                        self.cfg.device,
                        self.rollout_engine.dtype(),
                    )?;
                    let ah = build_action_history(
                        &mcfg.action,
                        context_len,
                        act_win,
                        self.rollout_engine.dtype(),
                        self.cfg.device,
                    )?;
                    let (_, _, h, w) = ctx.dims4()?;
                    let mem = init_memory(
                        self.rollout_engine.model(),
                        1,
                        [h, w],
                        self.rollout_engine.dtype(),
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
                        self.rollout_engine.omni_model(),
                        &state,
                        &self.action_space,
                        greedy,
                        &mut self.rng,
                    )?
                };

                let out = env.step(&action);
                let enc = encode_single_image(
                    &out.frame,
                    self.rollout_engine.model().codec(),
                    target_size,
                    self.cfg.device,
                )?;
                raw_images.push(out.frame);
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
                self.rollout_engine.omni_model(),
                &episode,
                feature_dim,
                self.cfg.device,
            )?;
            self.episodes.push(CachedRlEpisode { episode, features, feature_dim });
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

    fn train_one_iteration(&mut self) -> Result<IterMetrics> {
        let iter_idx = self.iter_count;
        self.iter_count = self.iter_count.saturating_add(1);
        let b = self.cfg.batch_size;
        let h = self.cfg.imagination_horizon;
        let dev = self.cfg.device;

        // 1. Sample B real starting context windows and reset the batched imagination engine.
        let start_coords = self.sample_transition_coords(b);
        let raw_eps: Vec<&OmniRlEpisode> = self.episodes.iter().map(|c| &c.episode).collect();
        let (init_ctx, init_ah) = self.pack_starting_batch(&raw_eps, &start_coords)?;
        let rollout_seed = mix_seed(&[self.cfg.seed, iter_idx as u64, 0x494D_4147]);
        self.rollout_engine.reset_tensor_with_history(init_ctx, init_ah, Some(rollout_seed))?;

        // 2. Roll out B parallel trajectories of horizon H inside imagination under `no_grad`.
        let sample_cfg = self.cfg.sample;
        let emit_future = self.scorer.needs_detections();
        let mut step_feats: Vec<Tensor> = Vec::with_capacity(h + 1);
        let mut step_actions_disc: Vec<Vec<u32>> = Vec::with_capacity(h);
        let mut step_raw_u: Vec<Tensor> = Vec::with_capacity(h);
        let mut step_rewards: Vec<Vec<f32>> = Vec::with_capacity(h);
        let mut step_alives: Vec<Vec<f32>> = Vec::with_capacity(h);

        {
            let _ng = no_grad();
            self.actor_critic.actor.eval();
            for step_h in 0..=h {
                let feats = extract_rl_features_from_batched_state(
                    self.rollout_engine.omni_model(),
                    self.rollout_engine.state(),
                    Some(b),
                )?;
                let f_tensor = feats.as_tensor().detach();
                if step_h < h {
                    let dist = self.actor_critic.forward_actor(&f_tensor)?;
                    let (actions, raw_u) = dist.sample_actions_with_raw(&self.action_space, &mut self.rng)?;
                    if let Some(u) = raw_u {
                        step_raw_u.push(u.detach());
                    } else {
                        let disc: Vec<u32> = actions
                            .iter()
                            .map(|a| match *a {
                                Action::Discrete(idx) => idx,
                                Action::Continuous(_) => 0,
                            })
                            .collect();
                        step_actions_disc.push(disc);
                    }

                    let step_out = self.rollout_engine.step_batch_latents_with_options(
                        &actions,
                        &sample_cfg,
                        emit_future,
                    )?;
                    let active_scores =
                        step_out.extract_active_scores(b, self.scorer.uses_neural_reward())?;
                    let scored = if self.scorer.needs_detections() {
                        let fp = step_out.future_pyramid.as_ref().ok_or_else(|| {
                            OmniError::Invalid(
                                "OmniRlTrainer: object-centric objectives require FuturePyramid".into(),
                            )
                        })?;
                        let img_hw = future_pyramid_pixel_hw(fp, self.rollout_engine.omni_model())?;
                        let dets = self.rollout_engine.decode_branch_detections(
                            fp,
                            &self.cfg.nms,
                            self.cfg.iou_alpha,
                        )?;
                        self.scorer.score_batch(Some(&dets), img_hw, &active_scores.rewards)?
                    } else {
                        self.scorer.score_batch(None, [0, 0], &active_scores.rewards)?
                    };

                    step_rewards.push(scored.into_iter().map(|v| v as f32).collect());
                    step_alives.push(
                        active_scores
                            .alive_probs_f64
                            .into_iter()
                            .map(|v| (v as f32).clamp(0.0, 1.0))
                            .collect(),
                    );
                }
                step_feats.push(f_tensor);
            }
        }

        // 3. Evaluate slow-EMA target critic values V_target(s_0..=s_H) and compute TD(λ) returns.
        let all_feats = Tensor::cat(&step_feats, 0)?;
        let target_v_all = {
            let _ng = no_grad();
            let v = self.actor_critic.predict_target_value(&all_feats)?;
            let v_cpu = if v.device().is_cpu() { v } else { v.to_device(Device::Cpu)? };
            v_cpu.to_vec::<f32>()?
        };
        let bootstrap_values: Vec<Vec<f32>> = target_v_all.chunks_exact(b).map(|row| row.to_vec()).collect();
        let lambda_returns = compute_imagination_lambda_returns(
            &step_rewards,
            &step_alives,
            &bootstrap_values,
            self.cfg.gamma,
            self.cfg.lambda,
        )?;
        let surv_weights = compute_survival_weights(&step_alives, self.cfg.gamma)?;

        let hb = h * b;
        let mut flat_returns = Vec::with_capacity(hb);
        let mut flat_v_target = Vec::with_capacity(hb);
        let mut flat_weights = Vec::with_capacity(hb);
        for step_h in 0..h {
            flat_returns.extend_from_slice(&lambda_returns[step_h]);
            flat_v_target.extend_from_slice(&bootstrap_values[step_h]);
            flat_weights.extend_from_slice(&surv_weights[step_h]);
        }
        let mean_root_return =
            lambda_returns[0].iter().map(|&v| f64::from(v)).sum::<f64>() as f32 / (b as f32);

        // Normalize survival weights to unit mean so gradient scale stays well-conditioned.
        let w_mean = (flat_weights.iter().map(|&w| f64::from(w)).sum::<f64>() / (hb as f64)).max(1e-8);
        for w in &mut flat_weights {
            *w = (f64::from(*w) / w_mean) as f32;
        }

        self.actor_critic.return_normalizer.update(&flat_returns)?;
        let flat_adv =
            self.actor_critic.return_normalizer.normalize_advantages(&flat_returns, &flat_v_target)?;

        let imag_feats = Tensor::cat(&step_feats[..h], 0)?.detach();
        let returns_t = to_dev_1d(flat_returns, dev)?;
        let v_target_t = to_dev_1d(flat_v_target, dev)?;
        let weights_t = to_dev_1d(flat_weights, dev)?;
        let adv_t = to_dev_1d(flat_adv, dev)?;

        // 4. Critic Update (imagination two-hot CE + DreamerV3 slow-EMA reg + optional offline TD(λ)).
        self.actor_critic.critics.train();
        let offline_batch =
            if self.cfg.offline_critic_weight > 0.0 { self.build_offline_critic_batch(b)? } else { None };
        let (critic_loss_val, mean_critic_val, critic_ok) =
            self.step_critic(&imag_feats, &returns_t, &v_target_t, &weights_t, offline_batch.as_ref())?;

        // 5. Actor Update (survival-weighted advantage PG + entropy bonus + optional BC anchor).
        self.actor_critic.actor.train();
        let bc_batch = if self.cfg.bc_weight > 0.0 { Some(self.build_offline_bc_batch(b)?) } else { None };
        let (actor_loss_val, entropy_val) = self.step_actor(
            &imag_feats,
            &step_actions_disc,
            &step_raw_u,
            &weights_t,
            &adv_t,
            bc_batch.as_ref(),
        )?;

        // 6. Slow EMA target critic update.
        if critic_ok {
            self.actor_critic.ema_update_targets(self.cfg.critic_ema_tau)?;
        }

        Ok(IterMetrics {
            critic_loss: critic_loss_val,
            actor_loss: actor_loss_val,
            entropy: entropy_val,
            mean_root_return,
            mean_critic_value: mean_critic_val,
        })
    }

    fn step_critic(
        &mut self,
        imag_feats: &Tensor,
        returns_t: &Tensor,
        v_target_t: &Tensor,
        weights_t: &Tensor,
        offline_batch: Option<&(Tensor, Tensor)>,
    ) -> Result<(f32, f32, bool)> {
        let mut mean_val_out = 0.0f32;
        let loss_tensor = with_autocast(self.cfg.amp, || -> Result<Tensor> {
            let logits_list = self.actor_critic.forward_critic_logits(imag_feats)?;
            let mut sum_loss: Option<Tensor> = None;
            let mut decoded_vals = Vec::with_capacity(logits_list.len());

            for logits in &logits_list {
                let td_loss =
                    self.actor_critic.twohot_loss_from_logits(logits, returns_t, Some(weights_t))?;
                let k_loss = if self.cfg.critic_slow_reg > 0.0 {
                    let reg =
                        self.actor_critic.twohot_loss_from_logits(logits, v_target_t, Some(weights_t))?;
                    td_loss.add(&reg.mul_scalar(self.cfg.critic_slow_reg)?)?
                } else {
                    td_loss
                };
                sum_loss = Some(match sum_loss {
                    Some(acc) => acc.add(&k_loss)?,
                    None => k_loss,
                });
                let _ng = no_grad();
                decoded_vals.push(self.actor_critic.decode_critic_logits(&logits.detach())?);
            }

            {
                let _ng = no_grad();
                let agg = self.actor_critic.aggregate_values(&decoded_vals)?;
                let m = agg.mean_all()?;
                let m_cpu = if m.device().is_cpu() { m } else { m.to_device(Device::Cpu)? };
                mean_val_out = m_cpu.item::<f32>()?;
            }

            let mut total = sum_loss.expect("num_critics >= 1").div_scalar(logits_list.len() as f32)?;

            if let Some((off_feats, off_targets)) = offline_batch {
                let off_logits = self.actor_critic.forward_critic_logits(off_feats)?;
                let mut off_sum: Option<Tensor> = None;
                for logits in &off_logits {
                    let l = self.actor_critic.twohot_loss_from_logits(logits, off_targets, None)?;
                    off_sum = Some(match off_sum {
                        Some(acc) => acc.add(&l)?,
                        None => l,
                    });
                }
                let off_mean = off_sum.expect("num_critics >= 1").div_scalar(off_logits.len() as f32)?;
                total = total.add(&off_mean.mul_scalar(self.cfg.offline_critic_weight)?)?;
            }
            Ok(total)
        })?;

        let loss_cpu = if loss_tensor.device().is_cpu() {
            loss_tensor.clone()
        } else {
            loss_tensor.to_device(Device::Cpu)?
        };
        let loss_val = loss_cpu.item::<f32>()?;
        let finite_loss = loss_val.is_finite();

        let step_res = (|| -> Result<bool> {
            if finite_loss {
                let scaled = match self.critic_scaler.as_ref() {
                    Some(sc) => loss_tensor.mul_scalar(sc.scale() as f32)?,
                    None => loss_tensor.clone(),
                };
                let grads = scaled.backward()?;
                self.critic_acc.add(&grads)?;
            }
            let clip = f64::from(self.cfg.grad_clip);
            let finite = if let Some(ref mut sc) = self.critic_scaler {
                let ok = finite_loss && self.critic_acc.unscale_clip(sc.inv_scale(), clip)?;
                sc.update(!ok);
                ok
            } else {
                finite_loss && self.critic_acc.unscale_clip(1.0, clip)?
            };
            if finite {
                self.critic_opt.step(&self.critic_acc)?;
            }
            Ok(finite)
        })();
        self.critic_acc.zero();
        let ok = step_res?;
        Ok((loss_val, mean_val_out, ok))
    }

    #[allow(clippy::too_many_arguments)]
    fn step_actor(
        &mut self,
        imag_feats: &Tensor,
        step_actions_disc: &[Vec<u32>],
        step_raw_u: &[Tensor],
        weights_t: &Tensor,
        adv_t: &Tensor,
        bc_batch: Option<&(Tensor, Vec<Action>)>,
    ) -> Result<(f32, f32)> {
        let dev = self.cfg.device;
        let flat_disc_idx = if !step_actions_disc.is_empty() {
            let flat: Vec<u32> = step_actions_disc.iter().flat_map(|v| v.iter().copied()).collect();
            let n = flat.len();
            let mut t = Tensor::from_vec(flat, [n, 1])?;
            if !dev.is_cpu() {
                t = t.to_device(dev)?;
            }
            Some(t)
        } else {
            None
        };
        let flat_raw_u = if !step_raw_u.is_empty() { Some(Tensor::cat(step_raw_u, 0)?) } else { None };

        let mut mean_ent_out = 0.0f32;
        let loss_tensor = with_autocast(self.cfg.amp, || -> Result<Tensor> {
            let dist = self.actor_critic.forward_actor(imag_feats)?;
            let log_probs = match (&flat_disc_idx, &flat_raw_u) {
                (Some(idx), None) => dist.log_prob_discrete(idx)?,
                (None, Some(raw_u)) => dist.log_prob_continuous_raw(raw_u, &self.action_space)?,
                _ => {
                    return Err(OmniError::Invalid(
                        "OmniRlTrainer::step_actor: inconsistent sampled action representation".into(),
                    ));
                }
            };
            let entropy = dist.entropy()?;
            let weighted_ent = weights_t.mul(&entropy)?.mean_all()?;
            {
                let _ng = no_grad();
                let ent_mean = entropy.detach().mean_all()?;
                let ent_cpu =
                    if ent_mean.device().is_cpu() { ent_mean } else { ent_mean.to_device(Device::Cpu)? };
                mean_ent_out = ent_cpu.item::<f32>()?;
            }

            let pg_loss = weights_t.mul(adv_t)?.mul(&log_probs)?.mean_all()?.neg()?;
            let mut total = if self.cfg.entropy_coef > 0.0 {
                pg_loss.sub(&weighted_ent.mul_scalar(self.cfg.entropy_coef)?)?
            } else {
                pg_loss
            };

            if let Some((bc_feats, bc_actions)) = bc_batch {
                let bc_dist = self.actor_critic.forward_actor(bc_feats)?;
                let bc_nll = bc_dist.log_prob_actions(bc_actions, &self.action_space)?.mean_all()?.neg()?;
                total = total.add(&bc_nll.mul_scalar(self.cfg.bc_weight)?)?;
            }
            Ok(total)
        })?;

        let loss_cpu = if loss_tensor.device().is_cpu() {
            loss_tensor.clone()
        } else {
            loss_tensor.to_device(Device::Cpu)?
        };
        let loss_val = loss_cpu.item::<f32>()?;
        let finite_loss = loss_val.is_finite();

        let step_res = (|| -> Result<()> {
            if finite_loss {
                let scaled = match self.actor_scaler.as_ref() {
                    Some(sc) => loss_tensor.mul_scalar(sc.scale() as f32)?,
                    None => loss_tensor.clone(),
                };
                let grads = scaled.backward()?;
                self.actor_acc.add(&grads)?;
            }
            let clip = f64::from(self.cfg.grad_clip);
            let finite = if let Some(ref mut sc) = self.actor_scaler {
                let ok = finite_loss && self.actor_acc.unscale_clip(sc.inv_scale(), clip)?;
                sc.update(!ok);
                ok
            } else {
                finite_loss && self.actor_acc.unscale_clip(1.0, clip)?
            };
            if finite {
                self.actor_opt.step(&self.actor_acc)?;
            }
            Ok(())
        })();
        self.actor_acc.zero();
        step_res?;
        Ok((loss_val, mean_ent_out))
    }

    fn build_offline_critic_batch(&mut self, batch_size: usize) -> Result<Option<(Tensor, Tensor)>> {
        let rewarded_eps: Vec<usize> = self
            .episodes
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.episode.rewards.is_some().then_some(i))
            .collect();
        if rewarded_eps.is_empty() {
            return Ok(None);
        }
        let dev = self.cfg.device;
        let fdim = self.actor_critic.config().feature_dim;

        // Sample distinct episodes (up to batch_size) to compute exact full-episode TD(λ) targets
        // over cached [N, F] real features using the slow-EMA target critic (zero CNN work).
        let mut chosen_coords = Vec::with_capacity(batch_size);
        let mut unique_eps = Vec::new();
        for _ in 0..batch_size {
            let ep_idx = rewarded_eps[(self.rng.next_u64() as usize) % rewarded_eps.len()];
            let t_len = self.episodes[ep_idx].episode.num_frames - 1;
            let t = (self.rng.next_u64() as usize) % t_len;
            chosen_coords.push((ep_idx, t));
            if !unique_eps.contains(&ep_idx) {
                unique_eps.push(ep_idx);
            }
        }

        let mut ep_returns: Vec<(usize, Vec<f32>)> = Vec::with_capacity(unique_eps.len());
        {
            let _ng = no_grad();
            for &ep_idx in &unique_eps {
                let cached = &self.episodes[ep_idx];
                let n = cached.episode.num_frames;
                let mut f_t = Tensor::from_vec(cached.features.clone(), [n, fdim])?;
                if !dev.is_cpu() {
                    f_t = f_t.to_device(dev)?;
                }
                let v = self.actor_critic.predict_target_value(&f_t)?;
                let v_cpu = if v.device().is_cpu() { v } else { v.to_device(Device::Cpu)? };
                let boot = v_cpu.to_vec::<f32>()?;
                let rews = cached.episode.rewards.as_ref().expect("rewarded episode");
                let rets = compute_lambda_returns(
                    rews,
                    &cached.episode.dones,
                    &boot,
                    self.cfg.gamma,
                    self.cfg.lambda,
                )?;
                ep_returns.push((ep_idx, rets));
            }
        }

        let mut feat_buf = Vec::with_capacity(batch_size * fdim);
        let mut tgt_buf = Vec::with_capacity(batch_size);
        for &(ep_idx, t) in &chosen_coords {
            feat_buf.extend_from_slice(self.episodes[ep_idx].feature_slice(t));
            let rets = &ep_returns.iter().find(|(id, _)| *id == ep_idx).expect("cached ep returns").1;
            tgt_buf.push(rets[t]);
        }

        let mut feats_t = Tensor::from_vec(feat_buf, [batch_size, fdim])?;
        if !dev.is_cpu() {
            feats_t = feats_t.to_device(dev)?;
        }
        let tgts_t = to_dev_1d(tgt_buf, dev)?;
        Ok(Some((feats_t, tgts_t)))
    }

    fn build_offline_bc_batch(&mut self, batch_size: usize) -> Result<(Tensor, Vec<Action>)> {
        let dev = self.cfg.device;
        let fdim = self.actor_critic.config().feature_dim;
        let action_cfg = self.actor_critic.config().action.clone();
        let coords = self.sample_transition_coords(batch_size);
        let mut feat_buf = Vec::with_capacity(batch_size * fdim);
        let mut actions = Vec::with_capacity(batch_size);
        for &(ep_idx, t) in &coords {
            let cached = &self.episodes[ep_idx];
            feat_buf.extend_from_slice(cached.feature_slice(t));
            let act = match action_cfg {
                WorldActionConfig::Discrete { .. } => Action::Discrete(cached.episode.actions_discrete[t]),
                WorldActionConfig::Continuous { dim } => {
                    let off = t * dim;
                    Action::Continuous(cached.episode.actions_continuous[off..off + dim].to_vec())
                }
            };
            actions.push(act);
        }
        let mut feats_t = Tensor::from_vec(feat_buf, [batch_size, fdim])?;
        if !dev.is_cpu() {
            feats_t = feats_t.to_device(dev)?;
        }
        Ok((feats_t, actions))
    }

    fn sample_transition_coords(&mut self, count: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let ep_idx = (self.rng.next_u64() as usize) % self.episodes.len();
            let t_len = self.episodes[ep_idx].episode.num_frames - 1;
            let t = (self.rng.next_u64() as usize) % t_len;
            out.push((ep_idx, t));
        }
        out
    }

    fn pack_starting_batch(
        &self,
        episodes: &[&OmniRlEpisode],
        coords: &[(usize, usize)],
    ) -> Result<(Tensor, Tensor)> {
        let mcfg = self.rollout_engine.omni_model().config();
        let dev = self.cfg.device;
        let dt = self.rollout_engine.dtype();
        let ctx = pack_context_tensors(episodes, coords, mcfg.context_len, dev, dt)?;
        let ah = pack_action_history_tensors(episodes, coords, &mcfg.action, mcfg.context_len, dev, dt)?;
        Ok((ctx, ah))
    }
}

struct IterMetrics {
    critic_loss: f32,
    actor_loss: f32,
    entropy: f32,
    mean_root_return: f32,
    mean_critic_value: f32,
}

fn to_dev_1d(vals: Vec<f32>, dev: Device) -> Result<Tensor> {
    let n = vals.len();
    let mut t = Tensor::from_vec(vals, [n])?;
    if !dev.is_cpu() {
        t = t.to_device(dev)?;
    }
    Ok(t)
}
