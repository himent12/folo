//! Deterministic unit & integration tests for the `wasm32`-clean GPU MPC Planner Suite
//! (`Exhaustive`, `BeamSearch`, `Cem`, `Mppi`).

mod edge_cases;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_nn::{Module, NamedTensor, Result as NnResult};
use folo_world::{
    BatchedNoiseMode, BatchedRolloutEngine, BranchScoreContext, FlowWorldModel, LatentFlowWorldModel,
    OdeSolver, PlanResult, PlannerConfig, Result, RolloutEngine, SampleConfig, TrajectoryAccumulator,
    VelocityOutput, WorldActionConfig, WorldModel, WorldModelConfig, WorldPlanner, WorldScale, WorldVae,
    WorldVaeConfig, symlog_f32,
};

fn discrete_space(n: usize) -> ActionSpace {
    ActionSpace::Discrete { names: (0..n).map(|i| format!("a{i}")).collect() }
}

fn continuous_space(dim: usize, low: f32, high: f32) -> ActionSpace {
    ActionSpace::Continuous {
        dim,
        names: (0..dim).map(|i| format!("u{i}")).collect(),
        low: vec![low; dim],
        high: vec![high; dim],
    }
}

fn solid_image(w: u32, h: u32, rgb: [u8; 3]) -> Image {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for _ in 0..(w * h) {
        data.extend_from_slice(&rgb);
    }
    Image { width: w, height: h, data }
}

/// Lightweight deterministic discrete mock [`WorldModel`]:
/// - Encodes `(step_index, combo_level, trapped)` in channels `0, 1, 2` of pixel `(0, 0)`.
/// - Optimal 3-step combo sequence is `[2, 1, 3]` (`+2.0 -> +4.0 -> +8.0`).
/// - Action `0` at step `0` is a deadly trap (`done_prob ≈ 0.99`, immediate reward `+1.0`, followed
///   by a huge hallucinated `+50.0` reward on step `1` that survival-weighting suppresses).
struct MockDiscreteWorld {
    cfg: WorldModelConfig,
    emit_heads: bool,
}

impl MockDiscreteWorld {
    fn new(emit_heads: bool) -> Self {
        let cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            1,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_reward_done(emit_heads);
        Self { cfg, emit_heads }
    }
}

impl Module for MockDiscreteWorld {
    fn named_tensors(&self) -> Vec<NamedTensor> {
        Vec::new()
    }
    fn to_device(&mut self, _device: Device) -> NnResult<()> {
        Ok(())
    }
    fn to_dtype(&mut self, _dtype: DType) -> NnResult<()> {
        Ok(())
    }
    fn eval(&self) {}
    fn train(&self) {}
}

impl WorldModel for MockDiscreteWorld {
    fn config(&self) -> &WorldModelConfig {
        &self.cfg
    }

    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        _t: &Tensor,
        _tau: &Tensor,
        action: &Tensor,
    ) -> Result<VelocityOutput> {
        let (b, c, h, w) = context.dims4()?;
        let ctx_vals = context.to_dtype(DType::F32)?.to_vec::<f32>()?;
        let acts = action.to_vec::<u32>()?;
        let plane = h * w;
        let stride = c * plane;

        let mut target_next = vec![0.0f32; b * stride];
        let mut rew_symlog = Vec::with_capacity(b);
        let mut done_logits = Vec::with_capacity(b * 2);

        for (bi, &act) in acts.iter().enumerate().take(b) {
            let base = bi * stride;
            // Decode state stored in pixel (0, 0) of the 3 channels (scaled to [-1, 1]).
            let step_idx = (ctx_vals[base] * 10.0).round() as i32;
            let combo = (ctx_vals[base + plane] * 10.0).round() as i32;
            let trapped = ctx_vals[base + 2 * plane] > 0.5;

            let (next_combo, next_trapped, reward, done_p) = if trapped {
                // Hallucinated huge post-death reward to test survival weighting!
                (0, true, 50.0f32, 0.0f32)
            } else if step_idx == 0 && act == 0 {
                // Deadly trap action: p_done = 0.99.
                (0, true, 1.0f32, 0.99f32)
            } else if step_idx == 0 && act == 2 {
                (1, false, 2.0f32, 0.0f32)
            } else if step_idx == 1 && combo == 1 && act == 1 {
                (2, false, 4.0f32, 0.0f32)
            } else if step_idx == 2 && combo == 2 && act == 3 {
                (3, false, 8.0f32, 0.0f32)
            } else if act == 2 {
                (combo, false, 0.25f32, 0.0f32)
            } else {
                (0, false, -0.1f32, 0.0f32)
            };

            let next_step_enc = ((step_idx + 1).clamp(0, 9) as f32) * 0.1;
            let next_combo_enc = (next_combo.clamp(0, 9) as f32) * 0.1;
            let next_trap_enc = if next_trapped { 1.0f32 } else { 0.0f32 };
            for px in 0..plane {
                target_next[base + px] = next_step_enc;
                target_next[base + plane + px] = next_combo_enc;
                target_next[base + 2 * plane + px] = next_trap_enc;
            }
            rew_symlog.push(symlog_f32(reward));
            // 2-class logits: softmax([0, logit])[1] = done_p => logit = ln(p / (1 - p)).
            let logit = if done_p <= 1e-6 {
                -15.0f32
            } else if done_p >= 1.0 - 1e-6 {
                15.0f32
            } else {
                (done_p / (1.0 - done_p)).ln()
            };
            done_logits.push(0.0f32);
            done_logits.push(logit);
        }

        let target_t = Tensor::from_vec(target_next, [b, c, h, w])?;
        let velocity = target_t.sub(x_t)?;
        let (reward, done) = if self.emit_heads {
            (Some(Tensor::from_vec(rew_symlog, [b, 1])?), Some(Tensor::from_vec(done_logits, [b, 2])?))
        } else {
            (None, None)
        };
        Ok(VelocityOutput { velocity, reward, done_logits: done, memory_out: None })
    }
}

/// Lightweight deterministic 2-D continuous mock [`WorldModel`]:
/// - Step-dependent quadratic reward peaking at `targets[step % 3]`.
/// - Entering the bottom-left hazard corner (`u0 < -0.65 && u1 < -0.65`) triggers `done_prob = 0.99`.
struct MockContinuousWorld {
    cfg: WorldModelConfig,
}

impl MockContinuousWorld {
    const TARGETS: [[f32; 2]; 3] = [[0.75, -0.55], [-0.45, 0.80], [0.55, 0.60]];

    fn new() -> Self {
        let cfg =
            WorldModelConfig::new(WorldScale::TinyTest, [8, 8], 1, WorldActionConfig::Continuous { dim: 2 })
                .with_reward_done(true);
        Self { cfg }
    }
}

impl Module for MockContinuousWorld {
    fn named_tensors(&self) -> Vec<NamedTensor> {
        Vec::new()
    }
    fn to_device(&mut self, _device: Device) -> NnResult<()> {
        Ok(())
    }
    fn to_dtype(&mut self, _dtype: DType) -> NnResult<()> {
        Ok(())
    }
    fn eval(&self) {}
    fn train(&self) {}
}

impl WorldModel for MockContinuousWorld {
    fn config(&self) -> &WorldModelConfig {
        &self.cfg
    }

    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        _t: &Tensor,
        _tau: &Tensor,
        action: &Tensor,
    ) -> Result<VelocityOutput> {
        let (b, c, h, w) = context.dims4()?;
        let ctx_vals = context.to_dtype(DType::F32)?.to_vec::<f32>()?;
        let act_vals = action.to_dtype(DType::F32)?.to_vec::<f32>()?;
        let plane = h * w;
        let stride = c * plane;

        let mut target_next = vec![0.0f32; b * stride];
        let mut rew_symlog = Vec::with_capacity(b);
        let mut done_logits = Vec::with_capacity(b * 2);

        for bi in 0..b {
            let base = bi * stride;
            let step_idx = ((ctx_vals[base] * 10.0).round() as usize).min(9);
            let u0 = act_vals[bi * 2];
            let u1 = act_vals[bi * 2 + 1];
            let [tx, ty] = Self::TARGETS[step_idx % Self::TARGETS.len()];
            let dist2 = (u0 - tx) * (u0 - tx) + (u1 - ty) * (u1 - ty);
            let hazard = u0 < -0.65 && u1 < -0.65;
            let reward = if hazard { 0.0 } else { 3.0 - 2.5 * dist2 };
            let done_p = if hazard { 0.99f32 } else { 0.0f32 };

            let next_step_enc = ((step_idx + 1).min(9) as f32) * 0.1;
            for px in 0..plane {
                target_next[base + px] = next_step_enc;
            }
            rew_symlog.push(symlog_f32(reward));
            let logit = if done_p > 0.5 { (done_p / (1.0 - done_p)).ln() } else { -15.0f32 };
            done_logits.push(0.0);
            done_logits.push(logit);
        }

        let target_t = Tensor::from_vec(target_next, [b, c, h, w])?;
        let velocity = target_t.sub(x_t)?;
        Ok(VelocityOutput {
            velocity,
            reward: Some(Tensor::from_vec(rew_symlog, [b, 1])?),
            done_logits: Some(Tensor::from_vec(done_logits, [b, 2])?),
            memory_out: None,
        })
    }
}

fn zero_rollout_state<W: WorldModel>(model: W) -> folo_world::RolloutState {
    let mut eng = RolloutEngine::new(model, SampleConfig::new(OdeSolver::Euler, 1), 42).unwrap();
    let ctx = Tensor::zeros([1, 3, 8, 8]);
    eng.reset_tensor(ctx, Some(42)).unwrap();
    eng.fork_state()
}

#[test]
fn config_validation_rejects_invalid_and_non_finite_values() {
    let disc = discrete_space(4);
    let cont = continuous_space(2, -1.0, 1.0);

    // Valid presets pass.
    PlannerConfig::exhaustive(3).validate(&disc).unwrap();
    PlannerConfig::beam_search(4, 4).validate(&disc).unwrap();
    PlannerConfig::beam_search(4, 4).validate(&cont).unwrap();
    PlannerConfig::cem(4, 16, 4, 2).validate(&disc).unwrap();
    PlannerConfig::cem(4, 16, 4, 2).validate(&cont).unwrap();
    PlannerConfig::mppi(4, 16, 1.0).validate(&disc).unwrap();
    PlannerConfig::mppi(4, 16, 1.0).validate(&cont).unwrap();

    // Horizon & action_repeat.
    assert!(PlannerConfig::cem(0, 16, 4, 2).validate(&disc).is_err());
    assert!(PlannerConfig::cem(3, 16, 4, 2).with_action_repeat(0).validate(&disc).is_err());

    // Discount gamma in (0, 1].
    for bad_gamma in [0.0, -0.5, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(PlannerConfig::cem(3, 16, 4, 2).with_discount(bad_gamma).validate(&disc).is_err());
    }

    // Terminal penalty >= 0 and finite.
    for bad_pen in [-0.1, f32::NAN, f32::INFINITY] {
        assert!(PlannerConfig::cem(3, 16, 4, 2).with_terminal_penalty(bad_pen).validate(&disc).is_err());
    }

    // Temperature > 0 and finite.
    for bad_temp in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(PlannerConfig::mppi(3, 16, bad_temp).validate(&disc).is_err());
    }

    // Elites > samples for CEM, or 0 elites/samples/iterations/beam_width.
    assert!(PlannerConfig::cem(3, 8, 9, 2).validate(&disc).is_err());
    assert!(PlannerConfig::cem(3, 8, 0, 2).validate(&disc).is_err());
    assert!(PlannerConfig::cem(3, 0, 1, 2).validate(&disc).is_err());
    assert!(PlannerConfig::cem(3, 8, 4, 0).validate(&disc).is_err());
    assert!(PlannerConfig::beam_search(3, 0).validate(&disc).is_err());

    // Std and momentum bounds.
    assert!(PlannerConfig::cem(3, 8, 4, 2).with_std(0.0, 0.0).validate(&cont).is_err());
    assert!(PlannerConfig::cem(3, 8, 4, 2).with_std(0.2, 0.5).validate(&cont).is_err());
    assert!(PlannerConfig::cem(3, 8, 4, 2).with_std(f32::NAN, 0.05).validate(&cont).is_err());
    assert!(PlannerConfig::cem(3, 8, 4, 2).with_momentum(-0.1).validate(&cont).is_err());
    assert!(PlannerConfig::cem(3, 8, 4, 2).with_momentum(1.0).validate(&cont).is_err());
    assert!(PlannerConfig::cem(3, 8, 4, 2).with_momentum(f32::NAN).validate(&cont).is_err());

    // Exhaustive rejects continuous space and trees exceeding max_branches.
    assert!(PlannerConfig::exhaustive(2).validate(&cont).is_err());
    assert!(PlannerConfig::exhaustive(4).with_max_branches(64).validate(&disc).is_err()); // 4^4 = 256 > 64

    // ActionSpace / WorldModel mismatch rejected by WorldPlanner::new.
    let err = WorldPlanner::new(
        MockDiscreteWorld::new(true),
        SampleConfig::new(OdeSolver::Euler, 1),
        continuous_space(2, -1.0, 1.0),
        PlannerConfig::cem(2, 8, 2, 1),
    );
    assert!(err.is_err());

    // Serde round-trip for PlannerConfig and PlanResult.
    let cfg = PlannerConfig::mppi(5, 24, 0.75)
        .with_discount(0.95)
        .with_terminal_penalty(4.0)
        .with_noise_mode(BatchedNoiseMode::Independent)
        .with_action_repeat(2);
    let json = serde_json::to_string(&cfg).unwrap();
    let parsed: PlannerConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(cfg, parsed);
}

#[test]
fn survival_weighted_return_scoring_is_exact_and_suppresses_post_death_rewards() {
    // Branch 0: dies immediately (done_prob = 1.0) at step 0, then hallucinates +100.0 at step 1.
    // Branch 1: survives (done_prob = 0.0) and collects +2.0 at step 0 and +3.0 at step 1.
    // Branch 2: partial risk (done_prob = 0.5) at step 0 with +1.0, then +4.0 at step 1.
    let gamma = 0.9f32;
    let penalty = 10.0f32;

    let mut acc = TrajectoryAccumulator::new(3, gamma, penalty, true);
    acc.accumulate_values(0, &[1.0, 2.0, 1.0], &[1.0, 0.0, 0.5]).unwrap();
    acc.accumulate_values(1, &[100.0, 3.0, 4.0], &[0.0, 0.0, 0.2]).unwrap();
    let (rets, survs) = acc.finish().unwrap();

    // Branch 0: 1.0 * (1*1 - 10*1*1) + 0.9 * (0*100 - 0) = -9.0, surv = 0.0.
    assert!((rets[0] - (-9.0)).abs() < 1e-5, "rets[0]={}", rets[0]);
    assert_eq!(survs[0], 0.0);

    // Branch 1: 2.0 + 0.9 * 3.0 = 4.7, surv = 1.0.
    assert!((rets[1] - 4.7).abs() < 1e-5, "rets[1]={}", rets[1]);
    assert_eq!(survs[1], 1.0);

    // Branch 2: step 0: 1*(1*1 - 10*1*0.5) = -4.0, surv -> 0.5;
    //           step 1: 0.9 * (0.5*4.0 - 10*0.5*0.2) = 0.9 * (2.0 - 1.0) = 0.9, surv -> 0.4;
    //           total = -3.1.
    assert!((rets[2] - (-3.1)).abs() < 1e-5, "rets[2]={}", rets[2]);
    assert!((survs[2] - 0.4).abs() < 1e-5, "survs[2]={}", survs[2]);

    // Without survival weighting, branch 0 would wrongly collect 0.9 * 100.0 = +90.0!
    let mut unwt = TrajectoryAccumulator::new(1, gamma, penalty, false);
    unwt.accumulate_values(0, &[1.0], &[1.0]).unwrap();
    unwt.accumulate_values(1, &[100.0], &[0.0]).unwrap();
    let (ur, us) = unwt.finish().unwrap();
    assert!((ur[0] - 81.0).abs() < 1e-4, "ur[0]={}", ur[0]);
    assert_eq!(us[0], 0.0);
}

#[test]
fn all_four_planners_find_optimal_discrete_sequence_and_avoid_trap() {
    let space = discrete_space(4);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1);
    let root = zero_rollout_state(MockDiscreteWorld::new(true));
    let expected_opt = vec![Action::Discrete(2), Action::Discrete(1), Action::Discrete(3)];
    // Exact optimal discounted return: 2.0 + 0.95 * 4.0 + 0.95^2 * 8.0 = 13.02.
    let expected_opt_ret = 2.0 + 0.95 * 4.0 + 0.95 * 0.95 * 8.0;

    // Evaluate random baseline over 64 random trajectories via the same world model.
    let mut rand_eng = BatchedRolloutEngine::new(MockDiscreteWorld::new(true), sample_cfg, 64, 99).unwrap();
    rand_eng.reset_from_rollout_state(&root).unwrap();
    let mut rng = Rng::seed(1234);
    let mut rand_acc = TrajectoryAccumulator::new(64, 0.95, 10.0, true);
    for t in 0..3 {
        let acts: Vec<Action> = (0..64).map(|_| Action::Discrete(rng.below(4) as u32)).collect();
        let step = rand_eng.step_batch_latents(&acts).unwrap();
        rand_acc.accumulate_step(&step, 64, t, 0, t, &acts, None).unwrap();
    }
    let (rand_rets, _) = rand_acc.finish().unwrap();
    let random_mean = rand_rets.iter().sum::<f32>() / rand_rets.len() as f32;

    let configs = [
        (
            "Exhaustive",
            PlannerConfig::exhaustive(3).with_discount(0.95).with_terminal_penalty(10.0).with_seed(7),
        ),
        (
            "BeamSearch",
            PlannerConfig::beam_search(3, 4).with_discount(0.95).with_terminal_penalty(10.0).with_seed(7),
        ),
        ("Cem", PlannerConfig::cem(3, 48, 8, 4).with_discount(0.95).with_terminal_penalty(10.0).with_seed(7)),
        (
            "Mppi",
            PlannerConfig::mppi(3, 64, 0.5)
                .with_iterations(3)
                .with_discount(0.95)
                .with_terminal_penalty(10.0)
                .with_seed(7),
        ),
    ];

    for (name, cfg) in configs {
        let mut planner =
            WorldPlanner::new(MockDiscreteWorld::new(true), sample_cfg, space.clone(), cfg).unwrap();
        let res = planner.plan_from_state(&root).unwrap();
        assert_eq!(res.action_sequence, expected_opt, "{name} missed optimal discrete sequence");
        assert_eq!(res.best_action, Action::Discrete(2), "{name} chose wrong first action");
        assert!(res.survival_prob > 0.99, "{name} entered trap: surv={}", res.survival_prob);
        assert!(
            res.expected_return > random_mean + 8.0,
            "{name} return {} did not beat random baseline {random_mean}",
            res.expected_return
        );
        if name != "Mppi" {
            assert!(
                (res.expected_return - expected_opt_ret).abs() < 1e-3,
                "{name} expected_return {} != {expected_opt_ret}",
                res.expected_return
            );
        }
        assert!(res.branches_evaluated > 0 && res.imagined_steps > 0);
    }

    // Verify chunked BeamSearch (batch_size = 2) matches in-place BeamSearch (batch_size = 16) identically under CRN.
    let beam_cfg =
        PlannerConfig::beam_search(3, 4).with_discount(0.95).with_terminal_penalty(10.0).with_seed(7);
    let mut fast_beam =
        WorldPlanner::new(MockDiscreteWorld::new(true), sample_cfg, space.clone(), beam_cfg.clone()).unwrap();
    let small_eng = BatchedRolloutEngine::new(MockDiscreteWorld::new(true), sample_cfg, 2, 7).unwrap();
    let mut chunked_beam = WorldPlanner::from_engine(small_eng, space, beam_cfg).unwrap();
    assert_eq!(
        fast_beam.plan_from_state(&root).unwrap(),
        chunked_beam.plan_from_state(&root).unwrap(),
        "chunked BeamSearch must match in-place select_branches BeamSearch under Shared CRN"
    );
}

#[test]
fn continuous_planners_discover_high_return_actions_within_bounds_and_beat_random() {
    let space = continuous_space(2, -1.0, 1.0);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1);
    let root = zero_rollout_state(MockContinuousWorld::new());

    // Random continuous baseline over 64 trajectories.
    let mut rand_eng = BatchedRolloutEngine::new(MockContinuousWorld::new(), sample_cfg, 64, 99).unwrap();
    rand_eng.reset_from_rollout_state(&root).unwrap();
    let mut rng = Rng::seed(555);
    let mut rand_acc = TrajectoryAccumulator::new(64, 0.95, 10.0, true);
    for t in 0..3 {
        let acts: Vec<Action> = (0..64)
            .map(|_| Action::Continuous(vec![rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)]))
            .collect();
        let step = rand_eng.step_batch_latents(&acts).unwrap();
        rand_acc.accumulate_step(&step, 64, t, 0, t, &acts, None).unwrap();
    }
    let (rand_rets, _) = rand_acc.finish().unwrap();
    let random_mean = rand_rets.iter().sum::<f32>() / rand_rets.len() as f32;

    let configs = [
        (
            "BeamSearch",
            PlannerConfig::beam_search(3, 6)
                .with_continuous_branch_factor(16)
                .with_std(0.7, 0.05)
                .with_discount(0.95)
                .with_terminal_penalty(10.0)
                .with_seed(11),
        ),
        (
            "Cem",
            PlannerConfig::cem(3, 48, 8, 5)
                .with_std(0.7, 0.05)
                .with_discount(0.95)
                .with_terminal_penalty(10.0)
                .with_seed(11),
        ),
        (
            "Mppi",
            PlannerConfig::mppi(3, 64, 0.5)
                .with_iterations(4)
                .with_std(0.7, 0.05)
                .with_discount(0.95)
                .with_terminal_penalty(10.0)
                .with_seed(11),
        ),
    ];

    for (name, cfg) in configs {
        let mut planner =
            WorldPlanner::new(MockContinuousWorld::new(), sample_cfg, space.clone(), cfg).unwrap();
        let res = planner.plan_from_state(&root).unwrap();
        assert_eq!(res.action_sequence.len(), 3);
        for act in &res.action_sequence {
            assert!(space.contains(act), "{name} produced out-of-bounds action {act:?}");
        }
        assert!(res.survival_prob > 0.95, "{name} hit hazard: surv={}", res.survival_prob);
        // Max possible return is 3.0 * (1 + 0.95 + 0.9025) = 8.5575.
        assert!(
            res.expected_return > random_mean + 3.0 && res.expected_return > 6.5,
            "{name} return {} did not strongly beat random {random_mean}",
            res.expected_return
        );
        // Verify first action moves accurately toward target[0] = [0.75, -0.55].
        let u = res.best_action.as_continuous().unwrap();
        let err = ((u[0] - 0.75).powi(2) + (u[1] - (-0.55)).powi(2)).sqrt();
        let max_err = if name == "BeamSearch" { 0.65 } else { 0.30 };
        assert!(err < max_err, "{name} first action {u:?} too far from [0.75, -0.55] (err={err})");
    }
}

#[test]
fn planners_are_deterministic_and_warm_start_shifts_cleanly() {
    let space = discrete_space(4);
    let cont_space = continuous_space(2, -1.0, 1.0);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1);
    let root_d = zero_rollout_state(MockDiscreteWorld::new(true));
    let root_c = zero_rollout_state(MockContinuousWorld::new());

    // 1. Determinism: identical seeds -> bit-identical PlanResult across all 4 kinds.
    let discrete_cfgs = [
        PlannerConfig::exhaustive(2).with_seed(777),
        PlannerConfig::beam_search(3, 4).with_seed(777),
        PlannerConfig::cem(3, 16, 4, 2).with_seed(777),
        PlannerConfig::mppi(3, 16, 0.8).with_iterations(2).with_seed(777),
    ];
    for cfg in discrete_cfgs {
        let mut p1 =
            WorldPlanner::new(MockDiscreteWorld::new(true), sample_cfg, space.clone(), cfg.clone()).unwrap();
        let mut p2 = WorldPlanner::new(MockDiscreteWorld::new(true), sample_cfg, space.clone(), cfg).unwrap();
        assert_eq!(p1.plan_from_state(&root_d).unwrap(), p2.plan_from_state(&root_d).unwrap());
    }

    // 2. Warm-start shifting (discrete CEM & continuous MPPI).
    let mut cem = WorldPlanner::new(
        MockDiscreteWorld::new(true),
        sample_cfg,
        space.clone(),
        PlannerConfig::cem(3, 48, 8, 4).with_terminal_penalty(10.0).with_seed(19),
    )
    .unwrap();
    assert!(cem.warm_start_sequence().is_none());
    let r1 = cem.plan_from_state(&root_d).unwrap();
    assert_eq!(r1.action_sequence, vec![Action::Discrete(2), Action::Discrete(1), Action::Discrete(3)]);
    let ws_before = cem.warm_start_sequence().unwrap();
    assert_eq!(ws_before, vec![Action::Discrete(2), Action::Discrete(1), Action::Discrete(3)]);

    // Explicit shift moves step t+1 -> step t and resets tail to uniform (argmax = 0).
    cem.advance_warm_start();
    let ws_after = cem.warm_start_sequence().unwrap();
    assert_eq!(ws_after[0], ws_before[1]);
    assert_eq!(ws_after[1], ws_before[2]);
    assert_eq!(ws_after[2], Action::Discrete(0));

    // Reset clears warm start and restores cold-start determinism.
    cem.reset_warm_start();
    assert!(cem.warm_start_sequence().is_none());
    let r1_again = cem.plan_from_state(&root_d).unwrap();
    assert_eq!(r1, r1_again);

    // Continuous MPPI warm-start shift & consecutive automatic shift (no double-shift).
    let mut mppi_auto = WorldPlanner::new(
        MockContinuousWorld::new(),
        sample_cfg,
        cont_space.clone(),
        PlannerConfig::mppi(3, 32, 0.5).with_iterations(2).with_seed(23),
    )
    .unwrap();
    let mut mppi_explicit = WorldPlanner::new(
        MockContinuousWorld::new(),
        sample_cfg,
        cont_space,
        PlannerConfig::mppi(3, 32, 0.5).with_iterations(2).with_seed(23),
    )
    .unwrap();
    let a1 = mppi_auto.plan_from_state(&root_c).unwrap();
    let e1 = mppi_explicit.plan_from_state(&root_c).unwrap();
    assert_eq!(a1, e1);
    mppi_explicit.advance_warm_start();
    // Auto shifts once on next plan; explicit already shifted once -> must match identically!
    let a2 = mppi_auto.plan_from_state(&root_c).unwrap();
    let e2 = mppi_explicit.plan_from_state(&root_c).unwrap();
    assert_eq!(a2, e2);
}

#[test]
fn custom_branch_scorer_and_action_repeat_work_without_reward_done_heads() {
    let space = discrete_space(4);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1);
    let root = zero_rollout_state(MockDiscreteWorld::new(false)); // NO reward/done heads!

    // Without a custom scorer, model without reward/done heads returns 0.0 reward and 1.0 survival cleanly.
    let mut plain = WorldPlanner::new(
        MockDiscreteWorld::new(false),
        sample_cfg,
        space.clone(),
        PlannerConfig::exhaustive(2).with_action_repeat(2),
    )
    .unwrap();
    let plain_res = plain.plan_from_state(&root).unwrap();
    assert_eq!(plain_res.expected_return, 0.0);
    assert_eq!(plain_res.survival_prob, 1.0);
    // 4^2 = 16 branches * 2 horizon * 2 action_repeat = 64 imagined steps.
    assert_eq!(plain_res.branches_evaluated, 16);
    assert_eq!(plain_res.imagined_steps, 64);

    // With a custom closure BranchScorer rewarding action 3 and penalizing action 1 as terminal:
    let mut scorer = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        // Verify step_batch_latents did not decode RGB frames!
        assert!(ctx.step.frames.is_none());
        let mut rews = Vec::with_capacity(ctx.active_branches);
        let mut dones = Vec::with_capacity(ctx.active_branches);
        for act in ctx.actions.iter().take(ctx.active_branches) {
            match act {
                Action::Discrete(3) => {
                    rews.push(5.0);
                    dones.push(0.0);
                }
                Action::Discrete(1) => {
                    rews.push(1.0);
                    dones.push(1.0);
                }
                _ => {
                    rews.push(0.0);
                    dones.push(0.0);
                }
            }
        }
        Ok((rews, dones))
    };
    let res = plain.plan_from_state_with_scorer(&root, &mut scorer).unwrap();
    assert_eq!(res.action_sequence, vec![Action::Discrete(3), Action::Discrete(3)]);
    // 4 total repeated steps (h=0 r=0,1; h=1 r=0,1) with discount = 0.99:
    let g = 0.99f32;
    let expected = 5.0 * (1.0 + g + g * g + g * g * g);
    assert!((res.expected_return - expected).abs() < 1e-3, "got {} vs {expected}", res.expected_return);
    assert_eq!(res.survival_prob, 1.0);
}

#[test]
fn real_flow_and_latent_world_models_plan_end_to_end_cpu() {
    // 1. Pixel-space FlowWorldModel (TinyTest 16x16).
    let space = discrete_space(3);
    let mcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_reward_done(true);
    let model = FlowWorldModel::new(mcfg, &mut Rng::seed(1)).unwrap();
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1);
    let frames = vec![solid_image(16, 16, [20, 40, 80]), solid_image(16, 16, [40, 80, 120])];

    let mut planner =
        WorldPlanner::new(model, sample_cfg, space.clone(), PlannerConfig::beam_search(2, 2).with_seed(5))
            .unwrap();
    let res: PlanResult = planner.plan_from_context_frames(&frames).unwrap();
    assert_eq!(res.action_sequence.len(), 2);
    assert!(space.contains(&res.best_action));
    assert!(res.expected_return.is_finite());
    assert!((0.0..=1.0).contains(&res.survival_prob));

    // Switch planner config to CEM and MPPI reusing the same engine cleanly.
    planner.set_config(PlannerConfig::cem(2, 6, 2, 2).with_seed(5)).unwrap();
    let cem_res = planner.plan_from_context_frames_with_actions(&frames, &[Action::Discrete(1)]).unwrap();
    assert!(space.contains(&cem_res.best_action));
    assert!(cem_res.expected_return.is_finite());

    planner.set_config(PlannerConfig::mppi(2, 6, 1.0).with_seed(5)).unwrap();
    let mppi_res = planner.plan_from_context_frames(&frames).unwrap();
    assert!(space.contains(&mppi_res.best_action));
    assert!(mppi_res.expected_return.is_finite());

    // 2. LatentFlowWorldModel (TinyTest + WorldVae d4c4 @ 32x32 -> 8x8x4 latent) using step_batch_latents.
    let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(4);
    let fcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_latent_channels(4)
    .with_reward_done(true);
    let latent_model = LatentFlowWorldModel::new(
        FlowWorldModel::new(fcfg, &mut Rng::seed(2)).unwrap(),
        WorldVae::new(vcfg, &mut Rng::seed(3)).unwrap(),
    )
    .unwrap();
    let mut latent_planner = WorldPlanner::new(
        latent_model,
        sample_cfg,
        space.clone(),
        PlannerConfig::cem(2, 4, 2, 1).with_seed(9),
    )
    .unwrap();
    let lat_frames = vec![solid_image(32, 32, [60, 100, 140]), solid_image(32, 32, [70, 110, 150])];
    let mut saw_no_decoded_frames = false;
    let mut check_latents = |ctx: &BranchScoreContext<'_>| -> Result<(Vec<f32>, Vec<f32>)> {
        assert!(ctx.step.frames.is_none(), "Latent MPC must skip VAE decode via step_batch_latents");
        saw_no_decoded_frames = true;
        Ok((ctx.model_rewards.to_vec(), ctx.model_done_probs.to_vec()))
    };
    let lat_res =
        latent_planner.plan_from_context_frames_with_scorer(&lat_frames, &[], &mut check_latents).unwrap();
    assert!(saw_no_decoded_frames);
    assert!(space.contains(&lat_res.best_action));
    assert!(lat_res.expected_return.is_finite());
}

#[test]
fn real_latent_world_model_plans_on_gpu_with_forward_plans() {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU planner test (no GPU adapter): {e}");
            return;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("skipping GPU planner test on software adapter {}", ctx.summary().name);
        return;
    }
    let dev = folo_gpu::init().expect("init folo-gpu");

    let space = discrete_space(4);
    let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(4);
    let fcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_latent_channels(4)
    .with_reward_done(true);
    let mut model = LatentFlowWorldModel::new(
        FlowWorldModel::new(fcfg, &mut Rng::seed(11)).unwrap(),
        WorldVae::new(vcfg, &mut Rng::seed(12)).unwrap(),
    )
    .unwrap();
    model.to_device(dev).unwrap();
    model.eval();

    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1);
    let mut planner =
        WorldPlanner::new(model, sample_cfg, space.clone(), PlannerConfig::beam_search(3, 2).with_seed(17))
            .unwrap();

    // Build a single-stream RolloutState on GPU directly (zero host pixel encode in planning loop).
    let init_ctx = Tensor::randn([1, 8, 8, 8], 0.0, 0.5, &mut Rng::seed(3)).to_device(dev).unwrap();
    planner.engine_mut().reset_tensor_broadcast(init_ctx, Some(17)).unwrap();
    let root = planner.engine().state().branch_state(0).unwrap();

    // Warmup + timed decision; second decision must replay cached GPU ForwardPlans!
    let r1 = planner.plan_from_state(&root).unwrap();
    let replays_before = planner.engine().plan_replays();
    let r2 = planner.plan_from_state(&root).unwrap();
    let replays_after = planner.engine().plan_replays();

    assert!(space.contains(&r1.best_action) && space.contains(&r2.best_action));
    assert!(r1.expected_return.is_finite() && r2.expected_return.is_finite());
    assert!(
        replays_after > replays_before,
        "GPU latent planner should replay ForwardPlans (before={replays_before}, after={replays_after}, refusal={:?})",
        planner.engine().plan_refusal()
    );
}
