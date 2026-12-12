//! Integration tests for [`RolloutStep::done_prob`] and terminal-aligned evaluation probes in
//! [`WorldEvaluator::evaluate_dataset`].

#[path = "common/mod.rs"]
mod common;

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use folo_core::{DType, Tensor};
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset,
};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_world::{
    FlowWorldModel, OdeSolver, RolloutEngine, RolloutStep, SampleConfig, VelocityOutput, WorldEvalConfig,
    WorldEvaluator, WorldModel, WorldModelConfig, symlog_f32,
};

use common::tiny_cfg;

fn step_with_logits(done_logits: Option<Tensor>) -> RolloutStep {
    let dummy = Tensor::zeros([1, 3, 8, 8]);
    RolloutStep { frame: dummy.clone(), raw_latent: dummy, reward_tensor: None, done_logits, step: 1 }
}

struct PhaseWorldModel {
    cfg: WorldModelConfig,
    emit_done: bool,
    emit_reward: bool,
    pred_done_at: Vec<usize>,
    pred_reward: f32,
    perturb_from_k: Option<usize>,
    nan_done_at: Option<usize>,
    calls: AtomicUsize,
    seen: Mutex<Vec<(usize, Vec<u32>, f32)>>,
}

impl PhaseWorldModel {
    fn new(
        ctx_len: usize,
        num_actions: usize,
        rd: bool,
        emit_done: bool,
        emit_rew: bool,
        pred_done_at: Vec<usize>,
    ) -> Self {
        Self {
            cfg: tiny_cfg(16, ctx_len, num_actions).with_reward_done(rd),
            emit_done,
            emit_reward: emit_rew,
            pred_done_at,
            pred_reward: 0.0,
            perturb_from_k: None,
            nan_done_at: None,
            calls: AtomicUsize::new(0),
            seen: Mutex::new(Vec::new()),
        }
    }
}

impl Module for PhaseWorldModel {}
impl WorldModel for PhaseWorldModel {
    fn config(&self) -> &WorldModelConfig {
        &self.cfg
    }
    fn supports_action_history(&self) -> bool {
        self.cfg.memory_channels > 0
    }
    fn memory_shape(&self, b: usize, hw: [usize; 2]) -> Option<[usize; 4]> {
        (self.cfg.memory_channels > 0).then_some([b, self.cfg.memory_channels, hw[0] / 8, hw[1] / 8])
    }
    fn predict_velocity(
        &self,
        x: &Tensor,
        c: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        a: &Tensor,
    ) -> folo_world::Result<VelocityOutput> {
        self.predict_velocity_with_memory(x, c, t, tau, a, None)
    }
    fn predict_velocity_with_memory(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        _: &Tensor,
        _: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
    ) -> folo_world::Result<VelocityOutput> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let c_last = context.narrow(1, 3 * (self.cfg.context_len - 1), 3)?;
        let k = ((c_last.to_vec::<f32>()?[0] + 1.0) * 127.5).round().clamp(0.0, 255.0) as usize;
        let mem_val = memory.map(|m| m.to_vec::<f32>().unwrap()[0]).unwrap_or(0.0);
        self.seen.lock().unwrap().push((k, action.to_vec::<u32>()?, mem_val));
        let hw = 256usize;
        let mut target = vec![-1.0f32; 3 * hw];
        target[..hw].fill((k + 1).min(255) as f32 / 127.5 - 1.0);
        if self.perturb_from_k.is_some_and(|thr| k >= thr) {
            target[hw..2 * hw].fill(1.0);
        }
        let velocity = Tensor::from_vec(target, [1, 3, 16, 16])?.sub(x_t)?;
        let reward = self
            .emit_reward
            .then(|| Tensor::from_slice(&[symlog_f32(self.pred_reward)], [1, 1]))
            .transpose()?;
        let done_logits = if self.emit_done {
            let l = if self.nan_done_at == Some(k) {
                [0.0f32, f32::NAN]
            } else if self.pred_done_at.contains(&k) {
                [-4.0f32, 4.0]
            } else {
                [4.0f32, -4.0]
            };
            Some(Tensor::from_slice(&l, [1, 2])?)
        } else {
            None
        };
        let memory_out = memory
            .map(|m| Tensor::full_with(m.dims(), f64::from(mem_val + 1.0), m.dtype(), m.device()))
            .transpose()?;
        Ok(VelocityOutput { velocity, reward, done_logits, memory_out })
    }
}

fn make_phase_ds(
    n_frames: usize,
    actions: Vec<u32>,
    dones: Option<Vec<DoneFlag>>,
    rewards: Option<Vec<f32>>,
    num_actions: usize,
) -> InMemoryWorldDataset {
    InMemoryWorldDataset {
        split: Split::Val,
        action_space: ActionSpace::Discrete { names: (0..num_actions).map(|i| format!("a{i}")).collect() },
        fps: 15.0,
        resolution: [16, 16],
        has_rewards: rewards.is_some(),
        has_dones: dones.is_some(),
        episodes: vec![InMemoryEpisode {
            id: "ep0".into(),
            frames: (0..n_frames).map(|k| Image::new(16, 16, [k as u8, 0, 0])).collect(),
            transitions: EpisodeTransitions {
                actions_discrete: actions,
                actions_continuous: Vec::new(),
                rewards,
                dones,
            },
            meta_json: None,
        }],
    }
}

fn ecfg(horizon: usize, cf: usize) -> WorldEvalConfig {
    WorldEvalConfig {
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        horizon,
        max_episodes: 4,
        counterfactual_pairs: cf,
        counterfactual_horizon: 1,
        entity_color_tol: 36,
        seed: 19,
        ..Default::default()
    }
}

#[test]
fn rollout_step_done_prob_stable_softmax_extremes_and_errors() {
    assert_eq!(
        (step_with_logits(None).done().unwrap(), step_with_logits(None).done_prob().unwrap()),
        (None, None)
    );
    let cases: &[([f32; 2], f32, DoneFlag)] = &[
        ([0.0, 0.0], 0.5, DoneFlag::Running),
        ([-1.0, 2.5], (1.0 / (1.0 + (-3.5f64).exp())) as f32, DoneFlag::Terminated),
        ([1000.0, 1002.0], (1.0 / (1.0 + (-2.0f64).exp())) as f32, DoneFlag::Terminated),
        ([-1000.0, -1002.0], ((-2.0f64).exp() / (1.0 + (-2.0f64).exp())) as f32, DoneFlag::Running),
        ([f32::MAX, f32::MAX], 0.5, DoneFlag::Running),
        ([-f32::MAX, f32::MAX], 1.0, DoneFlag::Terminated),
        ([f32::MAX, -f32::MAX], 0.0, DoneFlag::Running),
        ([0.0, f32::INFINITY], 1.0, DoneFlag::Terminated),
        ([f32::INFINITY, 0.0], 0.0, DoneFlag::Running),
        ([f32::NEG_INFINITY, f32::INFINITY], 1.0, DoneFlag::Terminated),
        ([f32::INFINITY, f32::NEG_INFINITY], 0.0, DoneFlag::Running),
    ];
    for &(logits, want_p, want_f) in cases {
        let s = step_with_logits(Some(Tensor::from_slice(&logits, [1, 2]).unwrap()));
        assert!((s.done_prob().unwrap().unwrap() - want_p).abs() < 1e-6 && s.done().unwrap() == Some(want_f));
    }
    let f16_p = step_with_logits(Some(
        Tensor::from_slice(&[-1.0f32, 1.0], [1, 2]).unwrap().to_dtype(DType::F16).unwrap(),
    ))
    .done_prob()
    .unwrap()
    .unwrap();
    assert!((f16_p - (1.0 / (1.0 + (-2.0f64).exp())) as f32).abs() < 1e-3);
    assert_eq!(
        step_with_logits(Some(Tensor::from_slice(&[0.0f32, 1e-10], [1, 2]).unwrap())).done().unwrap(),
        Some(DoneFlag::Terminated)
    );

    for bad in [
        [f32::NAN, 0.0],
        [0.0, f32::NAN],
        [f32::INFINITY, f32::INFINITY],
        [f32::NEG_INFINITY, f32::NEG_INFINITY],
    ] {
        let s = step_with_logits(Some(Tensor::from_slice(&bad, [1, 2]).unwrap()));
        assert!(
            s.done().unwrap() == Some(DoneFlag::Running)
                && s.done_prob().is_err()
                && RolloutStep::done_prob_from_logits(bad[0], bad[1]).is_err()
        );
    }
    for bad_len in [1usize, 3] {
        let s = step_with_logits(Some(Tensor::zeros([1, bad_len])));
        assert!(s.done_prob().is_err() && s.done().is_err());
    }
    for rd in [true, false] {
        let mut e = RolloutEngine::new(
            FlowWorldModel::new(tiny_cfg(16, 2, 2).with_reward_done(rd), &mut folo_core::rng::Rng::seed(11))
                .unwrap(),
            SampleConfig::new(OdeSolver::Euler, 1),
            3,
        )
        .unwrap();
        let p = e.step(&Action::Discrete(0)).unwrap().done_prob().unwrap();
        assert_eq!(p.is_some(), rd);
    }
}

#[test]
fn evaluate_dataset_terminal_aligned_probes_dedup_semantics_and_validation() {
    // 1. Late-episode termination (t=30) scores done_f1=1.0 & reward_mae=1.0 without altering visual metrics.
    let (mut dones, mut rews) = (vec![DoneFlag::Running; 31], vec![0.0f32; 31]);
    dones[30] = DoneFlag::Terminated;
    rews[30] = 8.0;
    let ds = make_phase_ds(32, vec![0; 31], Some(dones), Some(rews), 2);
    let cfg = ecfg(4, 1);

    let mut m_ok = PhaseWorldModel::new(2, 2, true, true, true, vec![30]);
    m_ok.perturb_from_k = Some(25);
    let res_ok =
        WorldEvaluator::evaluate_dataset(&mut RolloutEngine::new(m_ok, cfg.sample, 7).unwrap(), &ds, &cfg)
            .unwrap();
    assert_eq!(res_ok.report.done_f1, Some(1.0));
    assert!((res_ok.report.reward_mae.unwrap() - 1.0).abs() < 1e-4);

    let ds_noterm = make_phase_ds(32, vec![0; 31], Some(vec![DoneFlag::Running; 31]), Some(vec![0.0; 31]), 2);
    let mut m_ref = PhaseWorldModel::new(2, 2, true, true, true, vec![30]);
    m_ref.perturb_from_k = Some(25);
    let res_ref = WorldEvaluator::evaluate_dataset(
        &mut RolloutEngine::new(m_ref, cfg.sample, 7).unwrap(),
        &ds_noterm,
        &cfg,
    )
    .unwrap();
    assert_eq!(
        (res_ok.report.psnr_1step, res_ok.report.ssim_1step, res_ok.report.rollout, res_ref.report.done_f1),
        (res_ref.report.psnr_1step, res_ref.report.ssim_1step, res_ref.report.rollout, None)
    );

    // Missed terminal -> 0.0; plain model skips probe completely (5 calls = 4 horizon + 1 ACS).
    let res_miss = WorldEvaluator::evaluate_dataset(
        &mut RolloutEngine::new(PhaseWorldModel::new(2, 2, true, true, true, vec![]), cfg.sample, 7).unwrap(),
        &ds,
        &cfg,
    )
    .unwrap();
    assert_eq!(res_miss.report.done_f1, Some(0.0));
    let mut eng_plain =
        RolloutEngine::new(PhaseWorldModel::new(2, 2, false, false, false, vec![]), cfg.sample, 7).unwrap();
    let res_plain = WorldEvaluator::evaluate_dataset(&mut eng_plain, &ds, &cfg).unwrap();
    assert!(res_plain.report.done_f1.is_none() && eng_plain.model().calls.load(Ordering::Relaxed) == 5);

    // 2. Overlap deduplication (`term_t = 6`, probe `3..=6`), post-terminal frozen tail, Truncated ignored, early term skips probe.
    let (mut ov_d, mut ov_r) = (vec![DoneFlag::Running; 9], vec![0.0f32; 9]);
    ov_d[6] = DoneFlag::Terminated;
    ov_r[3] = 1.0;
    ov_r[4] = 1.0;
    let res_ov = WorldEvaluator::evaluate_dataset(
        &mut RolloutEngine::new(PhaseWorldModel::new(2, 2, true, true, true, vec![3, 6]), cfg.sample, 7)
            .unwrap(),
        &make_phase_ds(10, vec![0; 9], Some(ov_d), Some(ov_r), 2),
        &cfg,
    )
    .unwrap();
    assert!(
        (res_ov.report.done_f1.unwrap() - 2.0 / 3.0).abs() < 1e-5
            && (res_ov.report.reward_mae.unwrap() - 1.0 / 3.0).abs() < 1e-5
    );

    let mut tail_d = vec![DoneFlag::Running; 31];
    tail_d[20..].fill(DoneFlag::Terminated);
    assert_eq!(
        WorldEvaluator::evaluate_dataset(
            &mut RolloutEngine::new(PhaseWorldModel::new(2, 2, true, true, false, vec![20]), cfg.sample, 7)
                .unwrap(),
            &make_phase_ds(32, vec![0; 31], Some(tail_d), None, 2),
            &cfg
        )
        .unwrap()
        .report
        .done_f1,
        Some(1.0)
    );

    let mut trunc_d = vec![DoneFlag::Running; 31];
    trunc_d[30] = DoneFlag::Truncated;
    let ds_trunc = make_phase_ds(32, vec![0; 31], Some(trunc_d), None, 2);
    let mut e_clean =
        RolloutEngine::new(PhaseWorldModel::new(2, 2, true, true, false, vec![]), cfg.sample, 7).unwrap();
    assert_eq!(WorldEvaluator::evaluate_dataset(&mut e_clean, &ds_trunc, &cfg).unwrap().report.done_f1, None);
    assert_eq!(e_clean.model().calls.load(Ordering::Relaxed), 5);
    assert_eq!(
        WorldEvaluator::evaluate_dataset(
            &mut RolloutEngine::new(PhaseWorldModel::new(2, 2, true, true, false, vec![2]), cfg.sample, 7)
                .unwrap(),
            &ds_trunc,
            &cfg
        )
        .unwrap()
        .report
        .done_f1,
        Some(0.0)
    );

    let mut early_d = vec![DoneFlag::Running; 31];
    early_d[3] = DoneFlag::Terminated;
    let mut e_early =
        RolloutEngine::new(PhaseWorldModel::new(2, 2, true, true, false, vec![3]), cfg.sample, 7).unwrap();
    assert_eq!(
        WorldEvaluator::evaluate_dataset(
            &mut e_early,
            &make_phase_ds(32, vec![0; 31], Some(early_d), None, 2),
            &cfg
        )
        .unwrap()
        .report
        .done_f1,
        Some(1.0)
    );
    assert_eq!(e_early.model().calls.load(Ordering::Relaxed), 5);

    // 3. Action-history + recurrent memory reset at `term_t == initial_end_t` + ctx_len=1 + NaN/short-buffer validation.
    let mut bd = vec![DoneFlag::Running; 7];
    bd[5] = DoneFlag::Terminated;
    let mut ds_b = make_phase_ds(8, vec![0, 1, 2, 3, 1, 2, 3], Some(bd), None, 4);
    ds_b.episodes[0].transitions.rewards = Some(Vec::new()); // has_rewards=false safely ignores empty vec
    let mut m_mem = PhaseWorldModel::new(2, 4, true, true, true, vec![5]);
    m_mem.cfg.memory_channels = 4;
    let cfg0 = ecfg(4, 0);
    let mut e_mem = RolloutEngine::new(m_mem, cfg0.sample, 7).unwrap();
    assert_eq!(WorldEvaluator::evaluate_dataset(&mut e_mem, &ds_b, &cfg0).unwrap().report.done_f1, Some(1.0));
    let seen = e_mem.model().seen.lock().unwrap();
    assert_eq!(seen.len(), 8);
    for (idx, &(ek, eh, em)) in
        [(2, &[1u32, 2][..], 0.0f32), (3, &[2, 3], 1.0), (4, &[3, 1], 2.0), (5, &[1, 2], 3.0)]
            .iter()
            .enumerate()
    {
        assert_eq!((seen[4 + idx].0, seen[4 + idx].1.as_slice(), seen[4 + idx].2), (ek, eh, em));
    }

    assert_eq!(
        WorldEvaluator::evaluate_dataset(
            &mut RolloutEngine::new(PhaseWorldModel::new(1, 2, true, true, false, vec![1]), cfg.sample, 7)
                .unwrap(),
            &make_phase_ds(3, vec![0, 0], Some(vec![DoneFlag::Running, DoneFlag::Terminated]), None, 2),
            &ecfg(1, 1)
        )
        .unwrap()
        .report
        .done_f1,
        Some(1.0)
    );

    let mut m_nan = PhaseWorldModel::new(2, 4, true, true, true, vec![5]);
    m_nan.nan_done_at = Some(2);
    assert_eq!(
        WorldEvaluator::evaluate_dataset(
            &mut RolloutEngine::new(m_nan, cfg0.sample, 7).unwrap(),
            &ds_b,
            &cfg0
        )
        .unwrap()
        .report
        .done_f1,
        None
    );

    let mut ds_short = make_phase_ds(10, vec![0; 9], Some(vec![DoneFlag::Running; 9]), Some(vec![0.0; 5]), 2);
    ds_short.episodes[0].id = "short_rew_ep".into();
    let mut e_short =
        RolloutEngine::new(PhaseWorldModel::new(2, 2, true, true, true, vec![]), cfg0.sample, 7).unwrap();
    assert!(
        WorldEvaluator::evaluate_dataset(&mut e_short, &ds_short, &cfg0)
            .unwrap_err()
            .to_string()
            .contains("short_rew_ep")
    );
}
