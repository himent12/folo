//! Integration tests for [`RolloutStep::done_prob`] and terminal-aligned evaluation probes in
//! [`WorldEvaluator::evaluate_dataset`].

use std::sync::atomic::{AtomicUsize, Ordering};

use folo_core::{DType, Tensor};
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset,
};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_world::{
    FlowWorldModel, OdeSolver, RolloutEngine, RolloutStep, SampleConfig, VelocityOutput, WorldActionConfig,
    WorldEvalConfig, WorldEvaluator, WorldModel, WorldModelConfig, WorldScale, symlog_f32,
};

fn make_step_with_done_logits(done_logits: Option<Tensor>) -> RolloutStep {
    let dummy = Tensor::zeros([1, 3, 8, 8]);
    RolloutStep { frame: dummy.clone(), raw_latent: dummy, reward_tensor: None, done_logits, step: 1 }
}

fn solid_red_frame(r: u8) -> Image {
    Image::new(16, 16, [r, 0, 0])
}

/// Deterministic synthetic world model whose pixels encode integer frame index `k` in channel R
/// (`R = k`). Each 1-step Euler call advances `k -> k + 1` (with an optional pixel perturbation for
/// `k >= perturb_from_k` to confirm horizon visual metrics exclude terminal probes) and emits
/// controllable reward and done logits.
struct PhaseWorldModel {
    cfg: WorldModelConfig,
    emit_done: bool,
    emit_reward: bool,
    /// Frame indices `k` (source frame of transition `k -> k + 1`) at which the model predicts `Terminated`.
    pred_done_at: Vec<usize>,
    /// Fixed scalar reward predicted on every step.
    pred_reward: f32,
    /// Optional frame index threshold at which predicted frames become solid green (testing isolation of
    /// horizon visual metrics from terminal probes).
    perturb_from_k: Option<usize>,
    /// Total `predict_velocity` invocations observed.
    calls: AtomicUsize,
}

impl PhaseWorldModel {
    fn new(
        ctx_len: usize,
        predict_reward_done: bool,
        emit_done: bool,
        emit_reward: bool,
        pred_done_at: Vec<usize>,
        pred_reward: f32,
    ) -> Self {
        let cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [16, 16],
            ctx_len,
            WorldActionConfig::Discrete { num_actions: 2 },
        )
        .with_reward_done(predict_reward_done);
        Self {
            cfg,
            emit_done,
            emit_reward,
            pred_done_at,
            pred_reward,
            perturb_from_k: None,
            calls: AtomicUsize::new(0),
        }
    }

    fn with_perturb_from(mut self, k: usize) -> Self {
        self.perturb_from_k = Some(k);
        self
    }
}

impl Module for PhaseWorldModel {}

impl WorldModel for PhaseWorldModel {
    fn config(&self) -> &WorldModelConfig {
        &self.cfg
    }

    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        _t: &Tensor,
        _tau: &Tensor,
        _action: &Tensor,
    ) -> folo_world::Result<VelocityOutput> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let c_last = context.narrow(1, 3 * (self.cfg.context_len - 1), 3)?;
        let vals = c_last.to_vec::<f32>()?;
        let r_neg1_1 = vals[0];
        let k = ((r_neg1_1 + 1.0) * 127.5).round().clamp(0.0, 255.0) as usize;
        let next_r = (k + 1).min(255) as f32 / 127.5 - 1.0;

        let hw = 16 * 16;
        let mut target = vec![-1.0f32; 3 * hw];
        for px in &mut target[..hw] {
            *px = next_r;
        }
        if self.perturb_from_k.is_some_and(|thr| k >= thr) {
            // Perturb green channel to 255 while keeping red channel `k + 1` intact so autoregressive
            // phase tracking continues while visual PSNR/SSIM would drop sharply if scored.
            for px in &mut target[hw..2 * hw] {
                *px = 1.0;
            }
        }
        let x1 = Tensor::from_vec(target, [1, 3, 16, 16])?;
        let velocity = x1.sub(x_t)?;

        let reward = self
            .emit_reward
            .then(|| Tensor::from_slice(&[symlog_f32(self.pred_reward)], [1, 1]))
            .transpose()?;
        let done_logits = if self.emit_done {
            let logits = if self.pred_done_at.contains(&k) { [-4.0f32, 4.0] } else { [4.0f32, -4.0] };
            Some(Tensor::from_slice(&logits, [1, 2])?)
        } else {
            None
        };
        Ok(VelocityOutput { velocity, reward, done_logits, memory_out: None })
    }
}

fn make_phase_dataset(
    num_frames: usize,
    dones: Option<Vec<DoneFlag>>,
    rewards: Option<Vec<f32>>,
) -> InMemoryWorldDataset {
    let frames: Vec<Image> = (0..num_frames).map(|k| solid_red_frame(k as u8)).collect();
    let n_trans = num_frames - 1;
    InMemoryWorldDataset {
        split: Split::Val,
        action_space: ActionSpace::Discrete { names: vec!["a".into(), "b".into()] },
        fps: 15.0,
        resolution: [16, 16],
        has_rewards: rewards.is_some(),
        has_dones: dones.is_some(),
        episodes: vec![InMemoryEpisode {
            id: "ep0".into(),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete: vec![0; n_trans],
                actions_continuous: Vec::new(),
                rewards,
                dones,
            },
            meta_json: None,
        }],
    }
}

fn eval_cfg(horizon: usize) -> WorldEvalConfig {
    WorldEvalConfig {
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        horizon,
        max_episodes: 4,
        counterfactual_pairs: 1,
        counterfactual_horizon: 1,
        entity_color_tol: 36,
        seed: 19,
    }
}

#[test]
fn rollout_step_done_prob_matches_stable_softmax_and_handles_extremes() {
    // Absent done_logits -> Ok(None).
    let none_step = make_step_with_done_logits(None);
    assert_eq!(none_step.done().unwrap(), None);
    assert_eq!(none_step.done_prob().unwrap(), None);

    // Balanced & asymmetric finite logits (including F16 storage).
    let cases: &[([f32; 2], f32, DoneFlag)] = &[
        ([0.0, 0.0], 0.5, DoneFlag::Running),
        ([-1.0, 2.5], (1.0 / (1.0 + (-3.5f64).exp())) as f32, DoneFlag::Terminated),
        ([2.0, -1.0], ((-3.0f64).exp() / (1.0 + (-3.0f64).exp())) as f32, DoneFlag::Running),
        // Extreme shifted magnitudes where naive `exp(x)` overflows or underflows to `0/0 = NaN`.
        ([1000.0, 1002.0], (1.0 / (1.0 + (-2.0f64).exp())) as f32, DoneFlag::Terminated),
        ([-1000.0, -1002.0], ((-2.0f64).exp() / (1.0 + (-2.0f64).exp())) as f32, DoneFlag::Running),
        ([1e38, 1e38], 0.5, DoneFlag::Running),
        ([-1e38, -1e38], 0.5, DoneFlag::Running),
        ([-1e38, 1e38], 1.0, DoneFlag::Terminated),
        ([1e38, -1e38], 0.0, DoneFlag::Running),
        ([f32::MAX, f32::MAX], 0.5, DoneFlag::Running),
        ([-f32::MAX, f32::MAX], 1.0, DoneFlag::Terminated),
        ([f32::MAX, -f32::MAX], 0.0, DoneFlag::Running),
        // One-sided / opposite-sign infinities resolve unambiguously to 0 or 1.
        ([0.0, f32::INFINITY], 1.0, DoneFlag::Terminated),
        ([0.0, f32::NEG_INFINITY], 0.0, DoneFlag::Running),
        ([f32::NEG_INFINITY, 0.0], 1.0, DoneFlag::Terminated),
        ([f32::INFINITY, 0.0], 0.0, DoneFlag::Running),
        ([f32::NEG_INFINITY, f32::INFINITY], 1.0, DoneFlag::Terminated),
        ([f32::INFINITY, f32::NEG_INFINITY], 0.0, DoneFlag::Running),
    ];
    for &(logits, expected_p, expected_flag) in cases {
        let step = make_step_with_done_logits(Some(Tensor::from_slice(&logits, [1, 2]).unwrap()));
        let p = step.done_prob().unwrap().expect("some prob");
        assert!(p.is_finite() && (0.0..=1.0).contains(&p), "out-of-range prob {p} for {logits:?}");
        assert!((p - expected_p).abs() < 1e-6, "logits {logits:?}: got {p}, expected {expected_p}");
        assert_eq!(step.done().unwrap(), Some(expected_flag), "done flag mismatch for {logits:?}");
    }

    // F16 done_logits tensor downloads and casts to F32 cleanly.
    let f16_logits = Tensor::from_slice(&[-1.0f32, 1.0], [1, 2]).unwrap().to_dtype(DType::F16).unwrap();
    let f16_step = make_step_with_done_logits(Some(f16_logits));
    let f16_p = f16_step.done_prob().unwrap().expect("some f16 prob");
    let expected_f16 = (1.0 / (1.0 + (-2.0f64).exp())) as f32;
    assert!((f16_p - expected_f16).abs() < 1e-3, "f16 prob {f16_p} vs {expected_f16}");

    // Indeterminate logits (NaN or matching-sign infinities) return an error rather than NaN.
    for bad in [
        [f32::NAN, 0.0],
        [0.0, f32::NAN],
        [f32::INFINITY, f32::INFINITY],
        [f32::NEG_INFINITY, f32::NEG_INFINITY],
    ] {
        let step = make_step_with_done_logits(Some(Tensor::from_slice(&bad, [1, 2]).unwrap()));
        assert!(step.done_prob().is_err(), "expected error for indeterminate logits {bad:?}");
    }

    // Wrong tensor lengths fail cleanly.
    for bad_shape in [vec![0.0f32], vec![0.0, 1.0, 2.0]] {
        let len = bad_shape.len();
        let step = make_step_with_done_logits(Some(Tensor::from_vec(bad_shape, [1, len]).unwrap()));
        assert!(step.done_prob().is_err(), "expected error for len {len}");
        assert!(step.done().is_err(), "expected error for len {len}");
    }

    // End-to-end check on a real FlowWorldModel (with and without reward/done heads).
    let cfg_rd = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 2 },
    )
    .with_reward_done(true);
    let model_rd = FlowWorldModel::new(cfg_rd, &mut folo_core::rng::Rng::seed(11)).unwrap();
    let mut eng_rd = RolloutEngine::new(model_rd, SampleConfig::new(OdeSolver::Euler, 1), 3).unwrap();
    let step_rd = eng_rd.step(&Action::Discrete(0)).unwrap();
    let p_rd = step_rd.done_prob().unwrap().expect("FlowWorldModel with reward_done emits done_prob");
    assert!(p_rd.is_finite() && (0.0..=1.0).contains(&p_rd));

    let cfg_no_rd = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 2 },
    );
    let model_no_rd = FlowWorldModel::new(cfg_no_rd, &mut folo_core::rng::Rng::seed(11)).unwrap();
    let mut eng_no_rd = RolloutEngine::new(model_no_rd, SampleConfig::new(OdeSolver::Euler, 1), 3).unwrap();
    let step_no_rd = eng_no_rd.step(&Action::Discrete(0)).unwrap();
    assert_eq!(step_no_rd.done_prob().unwrap(), None);
}

#[test]
fn evaluate_dataset_terminal_aligned_probe_scores_late_episode_done_f1_and_reward() {
    // 32-frame episode (transitions 0..31), ctx_len=2, horizon=4:
    //   Initial rollout scores transitions 1..=4 (`initial_end_t = 5`).
    //   First natural termination occurs late at `term_t = 30` with a terminal reward of 8.0.
    //   Terminal probe starts at `ctx = [26, 27]` and rolls out `27..=30` (disjoint from `1..=4`).
    let mut dones = vec![DoneFlag::Running; 31];
    dones[30] = DoneFlag::Terminated;
    let mut rewards = vec![0.0f32; 31];
    rewards[30] = 8.0;
    let ds = make_phase_dataset(32, Some(dones), Some(rewards));
    let cfg = eval_cfg(4);

    // 1. Accurate late-episode termination head achieves `done_f1 == Some(1.0)`, while horizon visual
    //    metrics remain completely untouched even when late frames are heavily perturbed.
    let model_ok = PhaseWorldModel::new(2, true, true, true, vec![30], 0.0).with_perturb_from(25);
    let mut eng_ok = RolloutEngine::new(model_ok, cfg.sample, 7).unwrap();
    let res_ok = WorldEvaluator::evaluate_dataset(&mut eng_ok, &ds, &cfg).unwrap();
    assert_eq!(res_ok.report.done_f1, Some(1.0));
    // 4 initial steps (err 0.0) + 4 probe steps (0, 0, 0, 8.0) -> MAE = 8.0 / 8 = 1.0.
    assert!(
        (res_ok.report.reward_mae.unwrap() - 1.0).abs() < 1e-4,
        "expected terminal reward MAE 1.0, got {:?}",
        res_ok.report.reward_mae
    );

    // Compare horizon visual metrics against an identical dataset without any `Terminated` flag
    // (no terminal probe runs): PSNR/SSIM/MSE/ACS must be bit-exact.
    let ds_no_term = make_phase_dataset(32, Some(vec![DoneFlag::Running; 31]), Some(vec![0.0; 31]));
    let model_ref = PhaseWorldModel::new(2, true, true, true, vec![30], 0.0).with_perturb_from(25);
    let mut eng_ref = RolloutEngine::new(model_ref, cfg.sample, 7).unwrap();
    let res_ref = WorldEvaluator::evaluate_dataset(&mut eng_ref, &ds_no_term, &cfg).unwrap();
    assert_eq!(res_ok.report.psnr_1step, res_ref.report.psnr_1step);
    assert_eq!(res_ok.report.ssim_1step, res_ref.report.ssim_1step);
    assert_eq!(res_ok.report.copy_last_delta_psnr, res_ref.report.copy_last_delta_psnr);
    assert_eq!(res_ok.report.rollout, res_ref.report.rollout);
    assert_eq!(res_ok.report.acs_acc, res_ref.report.acs_acc);
    assert_eq!(res_ok.report.acs_div, res_ref.report.acs_div);
    assert_eq!(res_ok.mean_motion_delta_error, res_ref.mean_motion_delta_error);
    // Zero GT terminals & zero predicted terminals -> `done_f1 == None` (not misleading 0.0).
    assert_eq!(res_ref.report.done_f1, None);

    // 2. Model that never predicts `Terminated` gets `done_f1 == Some(0.0)` (FN = 1 on `term_t = 30`).
    let model_miss = PhaseWorldModel::new(2, true, true, true, vec![], 0.0);
    let mut eng_miss = RolloutEngine::new(model_miss, cfg.sample, 7).unwrap();
    let res_miss = WorldEvaluator::evaluate_dataset(&mut eng_miss, &ds, &cfg).unwrap();
    assert_eq!(res_miss.report.done_f1, Some(0.0));

    // 3. Model without reward/done head (`predict_reward_done = false`, emits None) skips the terminal
    //    probe completely (only 4 initial rollout steps + 1 ACS step = 5 velocity calls).
    let model_plain = PhaseWorldModel::new(2, false, false, false, vec![], 0.0);
    let mut eng_plain = RolloutEngine::new(model_plain, cfg.sample, 7).unwrap();
    let res_plain = WorldEvaluator::evaluate_dataset(&mut eng_plain, &ds, &cfg).unwrap();
    assert_eq!(res_plain.report.done_f1, None);
    assert_eq!(res_plain.report.reward_mae, None);
    assert_eq!(eng_plain.model().calls.load(Ordering::Relaxed), 5);
}

#[test]
fn evaluate_dataset_terminal_probe_dedups_overlap_and_respects_done_f1_semantics() {
    let cfg = eval_cfg(4);

    // 1. Overlapping terminal probe: n=10, ctx_len=2, horizon=4 -> initial rollout scores `1..=4`
    //    (`initial_end_t = 5`). Terminal at `term_t = 6` -> probe rolls out `3..=6` (overlapping `3, 4`).
    //    Only `5, 6` should be newly scored in `reward_acc` (no double-counting of `3, 4`).
    let mut dones = vec![DoneFlag::Running; 9];
    dones[6] = DoneFlag::Terminated;
    let mut rewards = vec![0.0f32; 9];
    rewards[3] = 1.0;
    rewards[4] = 1.0;
    let ds_overlap = make_phase_dataset(10, Some(dones), Some(rewards));

    // Model falsely predicts `Terminated` at `t=3` (in overlap) and accurately at `t=6`:
    // With deduplication: tp=1, fp=1, fn=0 -> F1 = 2/3 (NOT 2/4 from double-counting t=3).
    // Rewards: 6 unique scored transitions (`1..=6`), sum abs err = 2.0 -> MAE = 2/6 = 1/3.
    let model_ov = PhaseWorldModel::new(2, true, true, true, vec![3, 6], 0.0);
    let mut eng_ov = RolloutEngine::new(model_ov, cfg.sample, 7).unwrap();
    let res_ov = WorldEvaluator::evaluate_dataset(&mut eng_ov, &ds_overlap, &cfg).unwrap();
    assert!(
        (res_ov.report.done_f1.unwrap() - (2.0 / 3.0)).abs() < 1e-5,
        "expected deduplicated done_f1 = 2/3, got {:?}",
        res_ov.report.done_f1
    );
    assert!(
        (res_ov.report.reward_mae.unwrap() - (2.0 / 6.0)).abs() < 1e-5,
        "expected deduplicated reward_mae = 1/3, got {:?}",
        res_ov.report.reward_mae
    );

    // 2. Post-terminal frozen tail (`Terminated` at both `t=20` and `t=21..30`) aligns to the FIRST
    //    natural termination (`t=20`) and never scores the post-terminal tail.
    let mut tail_dones = vec![DoneFlag::Running; 31];
    for flag in &mut tail_dones[20..] {
        *flag = DoneFlag::Terminated;
    }
    let ds_tail = make_phase_dataset(32, Some(tail_dones), None);
    let model_tail = PhaseWorldModel::new(2, true, true, false, vec![20], 0.0);
    let mut eng_tail = RolloutEngine::new(model_tail, cfg.sample, 7).unwrap();
    let res_tail = WorldEvaluator::evaluate_dataset(&mut eng_tail, &ds_tail, &cfg).unwrap();
    assert_eq!(res_tail.report.done_f1, Some(1.0));

    // 3. `DoneFlag::Truncated` (time limit) is NOT treated as natural termination:
    //    - Zero predicted terminals -> `done_f1 == None` (no extra probe).
    //    - Hallucinated terminal -> `done_f1 == Some(0.0)`.
    let mut trunc_dones = vec![DoneFlag::Running; 31];
    trunc_dones[30] = DoneFlag::Truncated;
    let ds_trunc = make_phase_dataset(32, Some(trunc_dones), None);

    let model_clean = PhaseWorldModel::new(2, true, true, false, vec![], 0.0);
    let mut eng_clean = RolloutEngine::new(model_clean, cfg.sample, 7).unwrap();
    let res_clean = WorldEvaluator::evaluate_dataset(&mut eng_clean, &ds_trunc, &cfg).unwrap();
    assert_eq!(res_clean.report.done_f1, None);
    assert_eq!(eng_clean.model().calls.load(Ordering::Relaxed), 5);

    let model_fp = PhaseWorldModel::new(2, true, true, false, vec![2], 0.0);
    let mut eng_fp = RolloutEngine::new(model_fp, cfg.sample, 7).unwrap();
    let res_fp = WorldEvaluator::evaluate_dataset(&mut eng_fp, &ds_trunc, &cfg).unwrap();
    assert_eq!(res_fp.report.done_f1, Some(0.0));

    // 4. Episode whose first termination is ALREADY inside the initial window (`t=3` in `1..=4`)
    //    does NOT run an extra terminal probe.
    let mut early_dones = vec![DoneFlag::Running; 31];
    early_dones[3] = DoneFlag::Terminated;
    let ds_early = make_phase_dataset(32, Some(early_dones), None);
    let model_early = PhaseWorldModel::new(2, true, true, false, vec![3], 0.0);
    let mut eng_early = RolloutEngine::new(model_early, cfg.sample, 7).unwrap();
    let res_early = WorldEvaluator::evaluate_dataset(&mut eng_early, &ds_early, &cfg).unwrap();
    assert_eq!(res_early.report.done_f1, Some(1.0));
    assert_eq!(eng_early.model().calls.load(Ordering::Relaxed), 5);
}
