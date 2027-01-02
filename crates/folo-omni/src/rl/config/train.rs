//! Native training configuration and report types ([`OmniRlTrainConfig`], [`OmniRlTrainReport`],
//! [`OmniCollectReport`]) for [`crate::rl::OmniRlTrainer`].

use folo_api::OmniPlanObjective;
use folo_core::Device;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::SampleConfig;

use crate::error::{Result, builder_setters, check_fields, ensure_omni};
use crate::planner::OmniPlannerConfig;

folo_data::data_structs! {
    /// Native configuration for [`crate::rl::OmniRlTrainer`] (DreamerV3 / TD-MPC2 / PPO / Expected-Q imagination Actor-Critic).
    #[serde(default)]
    @default OmniRlTrainConfig {
        pub iterations: usize = 100 => "Total imagination Actor-Critic update iterations (`>= 1`).",
        pub batch_size: usize = 16 => "Number of parallel imagination trajectories `B` rolled out per iteration (`>= 1`).",
        pub rank_actions: bool => "Compare actions at each replay root (3 branches for discrete >= 3 actions, or 2 for binary/continuous).",
        pub relation_weight: f32 => "Weight of replay-derived action preferences for ObjectRelations policies (`0.0` disables).",
        pub imagination_horizon: usize = 8 => "Imagination rollout horizon `H >= 1` (default `8`).",
        pub gamma: f32 = 0.99 => "Discount factor `gamma` in `[0.0, 1.0]` (default `0.99`).",
        pub lambda: f32 = 0.95 => "TD(λ) trace parameter `lambda` in `[0.0, 1.0]` (default `0.95`).",
        pub actor_lr: f64 = 3e-4 => "AdamW learning rate for the Actor (`> 0.0`, default `3e-4`).",
        pub critic_lr: f64 = 3e-4 => "AdamW learning rate for the Critic ensemble (`> 0.0`, default `3e-4`).",
        pub weight_decay: f64 = 1e-4 => "AdamW decoupled weight decay (`>= 0.0`, default `1e-4`).",
        pub grad_clip: f32 = 10.0 => "Global gradient-norm clip threshold (`> 0.0`, default `10.0`).",
        pub entropy_coef: f32 = 3e-4 => "Policy entropy bonus coefficient (`>= 0.0`, default `3e-4`).",
        pub critic_ema_tau: f32 = 0.02 => "Slow EMA update rate `tau` for target critics in `(0.0, 1.0]` (default `0.02`).",
        pub critic_slow_reg: f32 = 1.0 => "DreamerV3 slow-EMA target critic regularization weight (`>= 0.0`, default `1.0`).",
        pub return_ema_decay: f32 = 0.99 => "DreamerV3 percentile return normalizer EMA decay in `[0.0, 1.0)` (default `0.99`).",
        pub return_scale_floor: f32 = 1.0 => "Minimum scale floor for `ReturnNormalizer` (`> 0.0`, default `1.0`).",
        pub offline_critic_weight: f32 = 0.25 => "Weight on offline real-dataset TD(λ) critic grounding loss (`>= 0.0`, default `0.25`).",
        pub bc_weight: f32 => "Optional behavior-cloning NLL anchor weight on offline dataset actions (`>= 0.0`, default `0.0`).",
        pub ppo_epochs: usize = 1 => "Number of gradient reuse epochs over each imagined rollout batch (`>= 1`, default `1`, SOTA `3`).",
        pub ppo_clip_eps: f32 => "PPO clipped trust-region epsilon in `[0.0, 1.0)` (`0.0` = unclipped PG, SOTA `0.2`).",
        pub normalize_advantage_std: bool => "When `true`, whiten advantages by batch standard deviation after percentile scaling.",
        pub curiosity_beta: f32 => "Epistemic curiosity weight `beta >= 0.0` adding clamped critic-ensemble disagreement to imagined rewards.",
        pub prioritized_replay_alpha: f32 => "TD-error prioritized replay exponent `alpha >= 0.0` (`0.0` = uniform, SOTA `0.6`).",
        pub mpc_distill_weight: f32 => "Optional MPC-to-policy expert distillation NLL loss weight (`>= 0.0`, default `0.0`).",
        pub mpc_distill_every: usize = 4 => "Run MPC expert distillation every `mpc_distill_every` iterations (`>= 1`, default `4`).",
        pub mpc_distill_batch_size: usize = 2 => "Number of sampled root states distilled via MPC per distillation step (`>= 1`, default `2`).",
        pub mpc_distill_planner: Option<OmniPlannerConfig> => "Optional `OmniPlannerConfig` used when `mpc_distill_weight > 0.0`.",
        pub use_future_pyramid_features: bool => "When `true`, extract imagination step `h >= 1` RL features directly from `FuturePyramid`.",
        pub objectives: Vec<OmniPlanObjective> = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }] => "Imagination reward objectives evaluated at every imagined step.",
        pub sample: SampleConfig => "ODE sampling config for imagination rollouts inside `BatchedOmniRolloutEngine`.",
        pub nms: NmsConfig => "NMS configuration used when `objectives` require decoding imagined `FuturePyramid` boxes.",
        pub iou_alpha: f32 = DEFAULT_IOU_FUSION_ALPHA => "IoU score fusion exponent in `[0.0, 1.0]` for imagined detections.",
        pub amp: bool => "Enable `F16` AMP + `GradScaler` for Critic ensemble trunk updates.",
        pub seed: u64 => "Deterministic master seed.",
        #[serde(skip)] pub device: Device = Device::Cpu => "Execution device (`Device::Cpu` or GPU).",
    }
}

impl OmniRlTrainConfig {
    /// SOTA imagination RL preset enabling PPO clipped multi-epoch reuse (`epochs=3, clip=0.2`),
    /// faster short-run critic/actor learning rates (`actor_lr=5e-4, critic_lr=2e-3, critic_ema_tau=0.05`)
    /// paired with 65-bin [`OmniActorCriticConfig::sota_for_model`], advantage whitening,
    /// critic-ensemble epistemic curiosity (`0.05`), TD-error prioritized start-state sampling
    /// (`alpha=0.6`), and zero-duplicate-perception `FuturePyramid` features.
    pub fn sota() -> Self {
        Self {
            actor_lr: 5e-4,
            critic_lr: 2e-3,
            critic_ema_tau: 0.05,
            ppo_epochs: 3,
            ppo_clip_eps: 0.2,
            normalize_advantage_std: true,
            curiosity_beta: 0.05,
            prioritized_replay_alpha: 0.6,
            use_future_pyramid_features: true,
            entropy_coef: 3e-2,
            ..Self::default()
        }
    }

    /// Short, matched rollouts with an imitation anchor for discrete policies. Pair with
    /// [`super::OmniActorCriticConfig::ranked_for_model`] and a trained world model.
    pub fn ranked() -> Self {
        Self {
            rank_actions: true,
            batch_size: 48,
            imagination_horizon: 2,
            gamma: 0.95,
            bc_weight: 0.1,
            sample: SampleConfig::new(folo_world::OdeSolver::Euler, 1).with_deterministic_init(true),
            ..Self::sota()
        }
    }

    /// Match the ranked preset to the model. Use pairs and no imitation by default
    /// for continuous controls, where logged actions can be exactly at the bounds.
    pub fn ranked_for_model(model: &crate::OmniModelConfig) -> Self {
        let mut cfg = Self::ranked();
        if matches!(model.action, folo_world::WorldActionConfig::Continuous { .. }) {
            cfg.bc_weight = 0.0;
        }
        cfg
    }

    pub(crate) fn action_group_size(&self, space: &folo_data::world::ActionSpace) -> usize {
        use folo_data::world::ActionSpace;
        match space {
            _ if !self.rank_actions => 1,
            ActionSpace::Continuous { .. } => 2,
            ActionSpace::Discrete { names } => names.len().min(3),
        }
    }

    builder_setters! {
        with_iterations(iterations: usize) => "Set total imagination update iterations (`>= 1`).";
        with_batch_size(batch_size: usize) => "Set parallel imagination batch size `B >= 1`.";
        with_imagination_horizon(imagination_horizon: usize) => "Set imagination horizon `H >= 1`.";
        with_entropy_coef(entropy_coef: f32) => "Set entropy bonus coefficient.";
        with_offline_critic_weight(offline_critic_weight: f32) => "Set offline critic grounding weight (`>= 0.0`).";
        with_bc_weight(bc_weight: f32) => "Set offline behavior-cloning NLL weight (`>= 0.0`).";
        with_relation_weight(relation_weight: f32) => "Guide discrete or continuous actions using motion and returns observed in replay.";
        with_normalize_advantage_std(normalize_advantage_std: bool) => "Enable or disable batch standard-deviation advantage whitening.";
        with_curiosity_beta(curiosity_beta: f32) => "Set critic-ensemble epistemic curiosity bonus weight (`>= 0.0`).";
        with_prioritized_replay_alpha(prioritized_replay_alpha: f32) => "Set TD-error prioritized start-state sampling exponent `alpha >= 0.0`.";
        with_mpc_distill_batch_size(mpc_distill_batch_size: usize) => "Set how many sampled root states are queried by MPC on each distillation step (`>= 1`).";
        with_use_future_pyramid_features(use_future_pyramid_features: bool) => "Enable or disable zero-re-encode `FuturePyramid` RL features on imagination steps `h >= 1`.";
        with_objectives(objectives: Vec<OmniPlanObjective>) => "Set imagination reward objectives (`NeuralReward`, `Approach`, `Avoid`, `AlignAxis`, `KeepVisible`).";
        with_sample(sample: SampleConfig) => "Set imagination rollout ODE sampling configuration.";
        with_nms(nms: NmsConfig) => "Set NMS config for object-aware imagination scoring.";
        with_amp(amp: bool) => "Enable or disable `F16` AMP + `GradScaler`.";
        with_seed(seed: u64) => "Set deterministic seed.";
        with_device(device: Device) => "Set execution device (`Device::Cpu` or GPU).";
    }

    /// Set `(gamma, lambda)` for survival-weighted TD(λ) returns.
    pub fn with_td_lambda(mut self, gamma: f32, lambda: f32) -> Self {
        (self.gamma, self.lambda) = (gamma, lambda);
        self
    }

    /// Set Actor and Critic AdamW learning rates.
    pub fn with_lrs(mut self, actor_lr: f64, critic_lr: f64) -> Self {
        (self.actor_lr, self.critic_lr) = (actor_lr, critic_lr);
        self
    }

    /// Configure PPO multi-epoch reuse (`epochs >= 1`) and clip range (`clip_eps in [0.0, 1.0)`).
    pub fn with_ppo(mut self, epochs: usize, clip_eps: f32) -> Self {
        (self.ppo_epochs, self.ppo_clip_eps) = (epochs, clip_eps);
        self
    }

    /// Enable periodic MPC-to-policy expert distillation with loss `weight`, cadence `every`, and
    /// planner configuration `planner`.
    pub fn with_mpc_distill(mut self, weight: f32, every: usize, planner: OmniPlannerConfig) -> Self {
        self.mpc_distill_weight = weight;
        self.mpc_distill_every = every;
        self.mpc_distill_planner = Some(planner);
        self
    }

    /// Validate all training hyperparameters.
    pub fn validate(&self) -> Result<()> {
        const C: &str = "OmniRlTrainConfig";
        check_fields!(
            self, C,
            ge1: [iterations, batch_size, imagination_horizon, ppo_epochs, mpc_distill_every, mpc_distill_batch_size],
            prob: [gamma, lambda, iou_alpha],
            pos_f64: [actor_lr, critic_lr],
            nonneg_f64: [weight_decay],
            pos: [grad_clip, return_scale_floor],
            unit_open_lo: [critic_ema_tau],
            unit_open_hi: [return_ema_decay, ppo_clip_eps],
            nonneg: [
                entropy_coef, critic_slow_reg, offline_critic_weight, bc_weight,
                relation_weight, curiosity_beta, prioritized_replay_alpha, mpc_distill_weight,
            ],
        );
        ensure_omni!(
            self.ppo_epochs == 1 || self.ppo_clip_eps > 0.0,
            "{C}: ppo_epochs ({}) > 1 requires ppo_clip_eps > 0.0 to guard multi-epoch policy reuse",
            self.ppo_epochs
        );
        ensure_omni!(
            self.mpc_distill_weight == 0.0 || self.mpc_distill_planner.is_some(),
            "{C}: mpc_distill_weight > 0.0 requires mpc_distill_planner = Some(...)"
        );
        ensure_omni!(
            !self.objectives.is_empty(),
            "{C}: objectives must contain at least one OmniPlanObjective"
        );
        self.sample.validate()?;
        Ok(())
    }
}

folo_data::data_structs! {
    /// Metrics summary returned by [`crate::rl::OmniRlTrainer::train`].
    OmniRlTrainReport {
        @def pub relation_prior_active: bool => "Whether replay provided a usable motion and reward signal for the relation loss.",
        pub iterations_completed: usize => "Total imagination iterations executed.",
        pub actor_steps: u64 => "Total finite Actor optimizer steps applied.",
        pub critic_steps: u64 => "Total finite Critic optimizer steps applied.",
        pub critic_losses: Vec<f32> => "Per-iteration total Critic loss.",
        pub actor_losses: Vec<f32> => "Per-iteration total Actor loss.",
        pub entropies: Vec<f32> => "Per-iteration mean policy entropy across imagined steps.",
        pub mean_imagined_returns: Vec<f32> => "Per-iteration mean imagined TD(λ) return at the root step `h = 0`.",
        pub mean_critic_values: Vec<f32> => "Per-iteration mean predicted live critic value `mean(V(s_h))`.",
        pub return_scale: f32 => "Final `ReturnNormalizer::scale` after training.",
        pub return_ema_lo: f32 => "Final 5th-percentile EMA bound of `ReturnNormalizer`.",
        pub return_ema_hi: f32 => "Final 95th-percentile EMA bound of `ReturnNormalizer`.",
        pub final_critic_loss: f32 => "Last recorded Critic loss (`NaN` if zero iterations).",
        pub final_actor_loss: f32 => "Last recorded Actor loss (`NaN` if zero iterations).",
        pub final_imagined_return: f32 => "Last recorded mean imagined return (`NaN` if zero iterations).",
    }
    /// Summary returned by [`crate::rl::OmniRlTrainer::collect_env_episodes`].
    OmniCollectReport {
        pub episodes_collected: usize => "Number of newly collected episodes appended to the trainer's episode pool.",
        pub transitions_collected: usize => "Total transitions collected across all new episodes.",
        pub mean_episode_return: f32 => "Mean undiscounted environment episode return across collected episodes.",
        pub mean_episode_steps: f32 => "Mean episode length in steps across collected episodes.",
        pub total_pool_episodes: usize => "Total episodes currently in the trainer's replay pool after collection.",
    }
}
