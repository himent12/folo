//! Integration tests for [`RolloutStep::done_prob`] and terminal-aligned evaluation probes in
//! [`WorldEvaluator::evaluate_dataset`].

#[path = "common/mod.rs"]
mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use folo_core::{DType, Tensor};
use folo_data::world::{Action, DoneFlag, InMemoryWorldDataset};
use folo_data::{Image, Split};
use folo_world::{RolloutStep, VelocityOutput, WorldEvalConfig, WorldEvaluator, WorldModel, symlog_f32};

use common::{
    FnMemWorldModel, build_dataset, build_episode, discrete_space, euler, flow_raw, rollout_e, t_f32,
    test_eval_cfg, tiny_cfg,
};

fn step_with_logits(done_logits: Option<Tensor>) -> RolloutStep {
    let dummy = Tensor::zeros([1, 3, 8, 8]);
    RolloutStep { frame: dummy.clone(), raw_latent: dummy, reward_tensor: None, done_logits, step: 1 }
}

type SeenLog = Arc<Mutex<Vec<(usize, Vec<u32>, f32)>>>;

struct PhaseSpec {
    ctx_len: usize,
    num_actions: usize,
    rd: bool,
    emit_reward: bool,
    pred_done_at: &'static [usize],
    perturb_from_k: Option<usize>,
    nan_done_at: Option<usize>,
    with_memory: bool,
}

impl Default for PhaseSpec {
    fn default() -> Self {
        Self {
            ctx_len: 2,
            num_actions: 2,
            rd: true,
            emit_reward: true,
            pred_done_at: &[],
            perturb_from_k: None,
            nan_done_at: None,
            with_memory: false,
        }
    }
}

impl PhaseSpec {
    fn build(self) -> (impl WorldModel, Arc<AtomicUsize>, SeenLog) {
        let cfg = tiny_cfg(16, self.ctx_len, self.num_actions)
            .with_reward_done(self.rd)
            .with_memory_channels(if self.with_memory { 4 } else { 0 });
        let (calls, seen) = (Arc::new(AtomicUsize::new(0)), SeenLog::default());
        let (c_ref, s_ref) = (calls.clone(), seen.clone());
        let mut m = FnMemWorldModel::new(cfg, move |x_t, context, _, _, action, memory| {
            c_ref.fetch_add(1, Ordering::Relaxed);
            let k = ((context.narrow(1, 3 * (self.ctx_len - 1), 3)?.to_vec::<f32>()?[0] + 1.0) * 127.5)
                .round()
                .clamp(0.0, 255.0) as usize;
            let mem_val = memory.map(|m| m.to_vec::<f32>().unwrap()[0]).unwrap_or(0.0);
            s_ref.lock().unwrap().push((k, action.to_vec::<u32>()?, mem_val));
            let mut target = vec![-1.0f32; 3 * 256];
            target[..256].fill((k + 1).min(255) as f32 / 127.5 - 1.0);
            if self.perturb_from_k.is_some_and(|thr| k >= thr) {
                target[256..512].fill(1.0);
            }
            let velocity = Tensor::from_vec(target, [1, 3, 16, 16])?.sub(x_t)?;
            let reward =
                self.emit_reward.then(|| Tensor::from_slice(&[symlog_f32(0.0)], [1, 1])).transpose()?;
            let done_logits = self
                .rd
                .then(|| {
                    let l = if self.nan_done_at == Some(k) {
                        [0.0f32, f32::NAN]
                    } else if self.pred_done_at.contains(&k) {
                        [-4.0f32, 4.0]
                    } else {
                        [4.0f32, -4.0]
                    };
                    Tensor::from_slice(&l, [1, 2])
                })
                .transpose()?;
            let memory_out = memory
                .map(|m| Tensor::full_with(m.dims(), f64::from(mem_val + 1.0), m.dtype(), m.device()))
                .transpose()?;
            Ok(VelocityOutput { velocity, reward, done_logits, memory_out })
        });
        if self.with_memory {
            m.action_history = true;
            m = m.with_mem_shape(|b, hw| [b, 4, hw[0] / 8, hw[1] / 8]);
        }
        (m, calls, seen)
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
    spec: PhaseSpec,
    ds: &InMemoryWorldDataset,
    cfg: &WorldEvalConfig,
) -> folo_world::WorldEvalResult {
    WorldEvaluator::evaluate_dataset(&mut rollout_e(spec.build().0, cfg.sample, 7), ds, cfg).unwrap()
}

#[test]
fn rollout_step_done_prob_stable_softmax_and_terminal_probe_eval() {
    assert_eq!(
        (step_with_logits(None).done().unwrap(), step_with_logits(None).done_prob().unwrap()),
        (None, None)
    );
    for &(logits, want_p, want_f) in &[
        ([0.0f32, 0.0], 0.5f32, DoneFlag::Running),
        ([1000.0, 1002.0], (1.0 / (1.0 + (-2.0f64).exp())) as f32, DoneFlag::Terminated),
        ([-f32::MAX, f32::MAX], 1.0, DoneFlag::Terminated),
        ([f32::INFINITY, 0.0], 0.0, DoneFlag::Running),
        ([f32::NEG_INFINITY, f32::INFINITY], 1.0, DoneFlag::Terminated),
    ] {
        let s = step_with_logits(Some(t_f32(&logits, [1, 2])));
        assert!((s.done_prob().unwrap().unwrap() - want_p).abs() < 1e-6 && s.done().unwrap() == Some(want_f));
    }
    let f16_p = step_with_logits(Some(t_f32(&[-1.0, 1.0], [1, 2]).to_dtype(DType::F16).unwrap()))
        .done_prob()
        .unwrap()
        .unwrap();
    assert!((f16_p - (1.0 / (1.0 + (-2.0f64).exp())) as f32).abs() < 1e-3);
    for bad in [[f32::NAN, 0.0], [f32::INFINITY, f32::INFINITY], [f32::NEG_INFINITY, f32::NEG_INFINITY]] {
        let s = step_with_logits(Some(t_f32(&bad, [1, 2])));
        assert!(s.done().unwrap() == Some(DoneFlag::Running) && s.done_prob().is_err());
    }
    assert!(step_with_logits(Some(Tensor::zeros([1, 3]))).done_prob().is_err());
    let mut e_rd = rollout_e(flow_raw(tiny_cfg(16, 2, 2).with_reward_done(true), 11), euler(1), 3);
    assert!(e_rd.step(&Action::Discrete(0)).unwrap().done_prob().unwrap().is_some());

    // Ordering regression: single stream scores terminal probe before next episode (f64 ULP).
    let sc = euler(1);
    let ep_fn = |rewards| {
        make_phase_ds(3, vec![0; 2], Some(vec![DoneFlag::Running, DoneFlag::Terminated]), Some(rewards), 2)
    };
    let mut ds_ord = ep_fn(vec![2.0f32.powi(-53); 2]);
    let mut second = ep_fn(vec![1.0, 2.0f32.powi(-24)]).episodes.remove(0);
    second.id = "ep1".into();
    ds_ord.episodes.push(second);
    let r_ord = eval_phase(
        PhaseSpec { ctx_len: 1, pred_done_at: &[1], ..Default::default() },
        &ds_ord,
        &test_eval_cfg(sc, 1, 2, 0, 1, 19),
    );
    assert_eq!((r_ord.episodes_evaluated, r_ord.report.reward_mae.unwrap().to_bits()), (2, 0x3e80_0001));

    // Terminal-aligned probe semantics, overlap dedup, Truncated ignored, action-history+memory reset, NaN & short buffer.
    let (cfg, cfg0) = (test_eval_cfg(sc, 4, 4, 1, 1, 19), test_eval_cfg(sc, 4, 4, 0, 1, 19));
    let mk_d = |len: usize, at: usize, f: DoneFlag| {
        let mut d = vec![DoneFlag::Running; len];
        d[at] = f;
        d
    };
    let eval_calls = |spec: PhaseSpec, ds: &InMemoryWorldDataset, c: &WorldEvalConfig| {
        let (m, calls, _) = spec.build();
        (
            WorldEvaluator::evaluate_dataset(&mut rollout_e(m, sc, 7), ds, c).unwrap(),
            calls.load(Ordering::Relaxed),
        )
    };

    let mut rews = vec![0.0f32; 31];
    rews[30] = 8.0;
    let ds = make_phase_ds(32, vec![0; 31], Some(mk_d(31, 30, DoneFlag::Terminated)), Some(rews), 2);
    let p_spec = || PhaseSpec { pred_done_at: &[30], perturb_from_k: Some(25), ..Default::default() };
    let res_ok = eval_phase(p_spec(), &ds, &cfg);
    let res_ref = eval_phase(
        p_spec(),
        &make_phase_ds(32, vec![0; 31], Some(vec![DoneFlag::Running; 31]), Some(vec![0.0; 31]), 2),
        &cfg,
    );
    assert!(
        res_ok.report.done_f1 == Some(1.0)
            && (res_ok.report.reward_mae.unwrap() - 1.0).abs() < 1e-4
            && res_ok.report.psnr_1step == res_ref.report.psnr_1step
            && res_ref.report.done_f1.is_none()
    );
    let (res_plain, calls_plain) =
        eval_calls(PhaseSpec { rd: false, emit_reward: false, ..Default::default() }, &ds, &cfg);
    assert!(res_plain.report.done_f1.is_none() && calls_plain == 5);

    let (ov_d, mut ov_r) = (mk_d(9, 6, DoneFlag::Terminated), vec![0.0f32; 9]);
    (ov_r[3], ov_r[4]) = (1.0, 1.0);
    let res_ov = eval_phase(
        PhaseSpec { pred_done_at: &[3, 6], ..Default::default() },
        &make_phase_ds(10, vec![0; 9], Some(ov_d), Some(ov_r), 2),
        &cfg,
    );
    assert!(
        (res_ov.report.done_f1.unwrap() - 2.0 / 3.0).abs() < 1e-5
            && (res_ov.report.reward_mae.unwrap() - 1.0 / 3.0).abs() < 1e-5
    );

    let ds_trunc = make_phase_ds(32, vec![0; 31], Some(mk_d(31, 30, DoneFlag::Truncated)), None, 2);
    let (r_clean, c_clean) =
        eval_calls(PhaseSpec { emit_reward: false, ..Default::default() }, &ds_trunc, &cfg);
    assert!(r_clean.report.done_f1.is_none() && c_clean == 5);

    let mut ds_b =
        make_phase_ds(8, vec![0, 1, 2, 3, 1, 2, 3], Some(mk_d(7, 5, DoneFlag::Terminated)), None, 4);
    ds_b.episodes[0].transitions.rewards = Some(Vec::new());
    let (mem_m, _, seen_log) =
        PhaseSpec { num_actions: 4, pred_done_at: &[5], with_memory: true, ..Default::default() }.build();
    assert_eq!(
        WorldEvaluator::evaluate_dataset(&mut rollout_e(mem_m, sc, 7), &ds_b, &cfg0).unwrap().report.done_f1,
        Some(1.0)
    );
    let seen = seen_log.lock().unwrap();
    assert!(
        seen.len() == 8
            && (seen[4].0, seen[4].1.as_slice(), seen[4].2) == (2, &[1, 2], 0.0)
            && (seen[7].0, seen[7].1.as_slice(), seen[7].2) == (5, &[1, 2], 3.0)
    );
    assert!(
        eval_phase(
            PhaseSpec { num_actions: 4, pred_done_at: &[5], nan_done_at: Some(2), ..Default::default() },
            &ds_b,
            &cfg0
        )
        .report
        .done_f1
        .is_none()
    );

    let mut ds_short = make_phase_ds(10, vec![0; 9], Some(vec![DoneFlag::Running; 9]), Some(vec![0.0; 5]), 2);
    ds_short.episodes[0].id = "short_rew_ep".into();
    assert!(
        WorldEvaluator::evaluate_dataset(
            &mut rollout_e(PhaseSpec::default().build().0, sc, 7),
            &ds_short,
            &cfg0
        )
        .unwrap_err()
        .to_string()
        .contains("short_rew_ep")
    );
}
