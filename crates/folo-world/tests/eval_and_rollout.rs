//! Integration tests for [`RolloutStep::done_prob`] and terminal-aligned evaluation probes in
//! [`WorldEvaluator::evaluate_dataset`].

#[path = "common/mod.rs"]
mod common;

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use folo_core::{DType, Tensor};
use folo_data::world::{Action, DoneFlag, InMemoryWorldDataset};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_world::{
    OdeSolver, RolloutStep, SampleConfig, VelocityOutput, WorldEvalConfig, WorldEvaluator, WorldModel,
    WorldModelConfig, symlog_f32,
};

use common::{
    build_dataset, build_episode, discrete_space, flow_raw, rollout_e, t_f32, test_eval_cfg, tiny_cfg,
};

fn step_with_logits(done_logits: Option<Tensor>) -> RolloutStep {
    let dummy = Tensor::zeros([1, 3, 8, 8]);
    RolloutStep { frame: dummy.clone(), raw_latent: dummy, reward_tensor: None, done_logits, step: 1 }
}

struct PhaseWorldModel {
    cfg: WorldModelConfig,
    emit_done: bool,
    emit_reward: bool,
    pred_done_at: Vec<usize>,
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
        let mut target = vec![-1.0f32; 3 * 256];
        target[..256].fill((k + 1).min(255) as f32 / 127.5 - 1.0);
        if self.perturb_from_k.is_some_and(|thr| k >= thr) {
            target[256..512].fill(1.0);
        }
        let velocity = Tensor::from_vec(target, [1, 3, 16, 16])?.sub(x_t)?;
        let reward = self.emit_reward.then(|| Tensor::from_slice(&[symlog_f32(0.0)], [1, 1])).transpose()?;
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
    let frames = (0..n_frames).map(|k| Image::new(16, 16, [k as u8, 0, 0])).collect();
    build_dataset(
        Split::Val,
        discrete_space(num_actions),
        16,
        vec![build_episode("ep0", frames, actions, rewards, dones)],
    )
}

fn eval_phase(
    m: PhaseWorldModel,
    ds: &InMemoryWorldDataset,
    cfg: &WorldEvalConfig,
) -> folo_world::WorldEvalResult {
    WorldEvaluator::evaluate_dataset(&mut rollout_e(m, cfg.sample, 7), ds, cfg).unwrap()
}

#[test]
fn rollout_step_done_prob_stable_softmax_extremes_and_errors() {
    assert_eq!(
        (step_with_logits(None).done().unwrap(), step_with_logits(None).done_prob().unwrap()),
        (None, None)
    );
    for &(logits, want_p, want_f) in &[
        ([0.0f32, 0.0], 0.5f32, DoneFlag::Running),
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
    ] {
        let s = step_with_logits(Some(t_f32(&logits, [1, 2])));
        assert!((s.done_prob().unwrap().unwrap() - want_p).abs() < 1e-6 && s.done().unwrap() == Some(want_f));
    }
    let f16_p = step_with_logits(Some(t_f32(&[-1.0, 1.0], [1, 2]).to_dtype(DType::F16).unwrap()))
        .done_prob()
        .unwrap()
        .unwrap();
    assert!((f16_p - (1.0 / (1.0 + (-2.0f64).exp())) as f32).abs() < 1e-3);
    assert_eq!(
        step_with_logits(Some(t_f32(&[0.0, 1e-10], [1, 2]))).done().unwrap(),
        Some(DoneFlag::Terminated)
    );
    for bad in [
        [f32::NAN, 0.0],
        [0.0, f32::NAN],
        [f32::INFINITY, f32::INFINITY],
        [f32::NEG_INFINITY, f32::NEG_INFINITY],
    ] {
        let s = step_with_logits(Some(t_f32(&bad, [1, 2])));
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
        let mut e = rollout_e(
            flow_raw(tiny_cfg(16, 2, 2).with_reward_done(rd), 11),
            SampleConfig::new(OdeSolver::Euler, 1),
            3,
        );
        assert_eq!(e.step(&Action::Discrete(0)).unwrap().done_prob().unwrap().is_some(), rd);
    }
}

#[test]
fn single_stream_scores_the_terminal_probe_before_the_next_episode() {
    let cfg = test_eval_cfg(SampleConfig::new(OdeSolver::Euler, 1), 1, 2, 0, 1, 19);
    let episode = |rewards| {
        make_phase_ds(3, vec![0; 2], Some(vec![DoneFlag::Running, DoneFlag::Terminated]), Some(rewards), 2)
    };
    // The two tiny residuals must add before 1.0. Scoring all initial windows first
    // drops both at the f64 rounding boundary and changes the final f32 MAE by one ulp.
    let mut ds = episode(vec![2.0f32.powi(-53); 2]);
    let mut second = episode(vec![1.0, 2.0f32.powi(-24)]).episodes.remove(0);
    second.id = "ep1".into();
    ds.episodes.push(second);
    let res = eval_phase(PhaseWorldModel::new(1, 2, true, true, true, vec![1]), &ds, &cfg);
    assert_eq!(res.episodes_evaluated, 2);
    assert_eq!(res.report.reward_mae.unwrap().to_bits(), 0x3e80_0001);
}

#[test]
fn evaluate_dataset_terminal_aligned_probes_dedup_semantics_and_validation() {
    let sc = SampleConfig::new(OdeSolver::Euler, 1);
    let (cfg, cfg0) = (test_eval_cfg(sc, 4, 4, 1, 1, 19), test_eval_cfg(sc, 4, 4, 0, 1, 19));
    let mk_d = |len: usize, at: usize, f: DoneFlag| {
        let mut d = vec![DoneFlag::Running; len];
        d[at] = f;
        d
    };
    let eval_calls = |m: PhaseWorldModel, ds: &InMemoryWorldDataset, c: &WorldEvalConfig| {
        let mut e = rollout_e(m, sc, 7);
        let r = WorldEvaluator::evaluate_dataset(&mut e, ds, c).unwrap();
        (r, e.model().calls.load(Ordering::Relaxed))
    };

    // 1. Late-episode termination (t=30) scores done_f1=1.0 & reward_mae=1.0 without altering visual metrics.
    let mut rews = vec![0.0f32; 31];
    rews[30] = 8.0;
    let ds = make_phase_ds(32, vec![0; 31], Some(mk_d(31, 30, DoneFlag::Terminated)), Some(rews), 2);
    let mut m_ok = PhaseWorldModel::new(2, 2, true, true, true, vec![30]);
    m_ok.perturb_from_k = Some(25);
    let res_ok = eval_phase(m_ok, &ds, &cfg);
    assert!(res_ok.report.done_f1 == Some(1.0) && (res_ok.report.reward_mae.unwrap() - 1.0).abs() < 1e-4);

    let ds_noterm = make_phase_ds(32, vec![0; 31], Some(vec![DoneFlag::Running; 31]), Some(vec![0.0; 31]), 2);
    let mut m_ref = PhaseWorldModel::new(2, 2, true, true, true, vec![30]);
    m_ref.perturb_from_k = Some(25);
    let res_ref = eval_phase(m_ref, &ds_noterm, &cfg);
    assert_eq!(
        (res_ok.report.psnr_1step, res_ok.report.ssim_1step, res_ok.report.rollout, res_ref.report.done_f1),
        (res_ref.report.psnr_1step, res_ref.report.ssim_1step, res_ref.report.rollout, None)
    );

    // Missed terminal -> 0.0; plain model skips probe completely (5 calls = 4 horizon + 1 ACS).
    assert_eq!(
        eval_phase(PhaseWorldModel::new(2, 2, true, true, true, vec![]), &ds, &cfg).report.done_f1,
        Some(0.0)
    );
    let (res_plain, calls_plain) =
        eval_calls(PhaseWorldModel::new(2, 2, false, false, false, vec![]), &ds, &cfg);
    assert!(res_plain.report.done_f1.is_none() && calls_plain == 5);

    // 2. Overlap deduplication (`term_t = 6`, probe `3..=6`), post-terminal frozen tail, Truncated ignored, early term skips probe.
    let (ov_d, mut ov_r) = (mk_d(9, 6, DoneFlag::Terminated), vec![0.0f32; 9]);
    (ov_r[3], ov_r[4]) = (1.0, 1.0);
    let res_ov = eval_phase(
        PhaseWorldModel::new(2, 2, true, true, true, vec![3, 6]),
        &make_phase_ds(10, vec![0; 9], Some(ov_d), Some(ov_r), 2),
        &cfg,
    );
    assert!(
        (res_ov.report.done_f1.unwrap() - 2.0 / 3.0).abs() < 1e-5
            && (res_ov.report.reward_mae.unwrap() - 1.0 / 3.0).abs() < 1e-5
    );

    let mut tail_d = vec![DoneFlag::Running; 31];
    tail_d[20..].fill(DoneFlag::Terminated);
    let ds_tail = make_phase_ds(32, vec![0; 31], Some(tail_d), None, 2);
    assert_eq!(
        eval_phase(PhaseWorldModel::new(2, 2, true, true, false, vec![20]), &ds_tail, &cfg).report.done_f1,
        Some(1.0)
    );

    let ds_trunc = make_phase_ds(32, vec![0; 31], Some(mk_d(31, 30, DoneFlag::Truncated)), None, 2);
    let (r_clean, c_clean) =
        eval_calls(PhaseWorldModel::new(2, 2, true, true, false, vec![]), &ds_trunc, &cfg);
    assert!(r_clean.report.done_f1.is_none() && c_clean == 5);
    assert_eq!(
        eval_phase(PhaseWorldModel::new(2, 2, true, true, false, vec![2]), &ds_trunc, &cfg).report.done_f1,
        Some(0.0)
    );

    let ds_early = make_phase_ds(32, vec![0; 31], Some(mk_d(31, 3, DoneFlag::Terminated)), None, 2);
    let (r_early, c_early) =
        eval_calls(PhaseWorldModel::new(2, 2, true, true, false, vec![3]), &ds_early, &cfg);
    assert!(r_early.report.done_f1 == Some(1.0) && c_early == 5);

    // 3. Action-history + recurrent memory reset at `term_t == initial_end_t` + ctx_len=1 + NaN/short-buffer validation.
    let mut ds_b =
        make_phase_ds(8, vec![0, 1, 2, 3, 1, 2, 3], Some(mk_d(7, 5, DoneFlag::Terminated)), None, 4);
    ds_b.episodes[0].transitions.rewards = Some(Vec::new());
    let mut m_mem = PhaseWorldModel::new(2, 4, true, true, true, vec![5]);
    m_mem.cfg.memory_channels = 4;
    let mut e_mem = rollout_e(m_mem, sc, 7);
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

    let ds_ctx1 = make_phase_ds(3, vec![0, 0], Some(vec![DoneFlag::Running, DoneFlag::Terminated]), None, 2);
    assert_eq!(
        eval_phase(
            PhaseWorldModel::new(1, 2, true, true, false, vec![1]),
            &ds_ctx1,
            &test_eval_cfg(sc, 1, 4, 1, 1, 19)
        )
        .report
        .done_f1,
        Some(1.0)
    );
    let mut m_nan = PhaseWorldModel::new(2, 4, true, true, true, vec![5]);
    m_nan.nan_done_at = Some(2);
    assert_eq!(eval_phase(m_nan, &ds_b, &cfg0).report.done_f1, None);

    let mut ds_short = make_phase_ds(10, vec![0; 9], Some(vec![DoneFlag::Running; 9]), Some(vec![0.0; 5]), 2);
    ds_short.episodes[0].id = "short_rew_ep".into();
    let mut e_short = rollout_e(PhaseWorldModel::new(2, 2, true, true, true, vec![]), sc, 7);
    assert!(
        WorldEvaluator::evaluate_dataset(&mut e_short, &ds_short, &cfg0)
            .unwrap_err()
            .to_string()
            .contains("short_rew_ep")
    );
}
