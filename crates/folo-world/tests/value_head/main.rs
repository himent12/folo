//! Tests for `SymlogTwoHot`, `WorldValueHead`, `compute_lambda_returns`, `ValueHeadTrainer`,
//! and `ValueBootstrappedScorer` across all 4 MPC planners.

#[path = "../common/mod.rs"]
pub(crate) mod common;
mod regressions;

use common::*;
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{Action, DoneFlag, InMemoryWorldDataset};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::{
    BranchScoreContext, OdeSolver, PlannerConfig, SampleConfig, SymlogTwoHot, ValueBootstrappedScorer,
    ValueHeadLrSchedule, ValueHeadTrainConfig, ValueHeadTrainer, WorldModel, WorldPlanner, WorldValueHead,
    WorldValueHeadConfig, compute_lambda_returns, inspect_world_value_head_meta, symexp_f32, symlog_f32,
};

// Reading a value-head output must fail on an unexpected dtype.
#[track_caller]
fn output_f32(t: &Tensor) -> Vec<f32> {
    t.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap()
}

#[test]
fn symlog_twohot_roundtrip_and_grad_checks() {
    for (k, m) in [(2, 20.0), (254, 20.0), (255, 0.0), (255, -5.0), (255, f32::NAN), (255, 100.0)] {
        assert!(SymlogTwoHot::new(k, m).is_err());
    }
    let codec = SymlogTwoHot::default();
    let centers = codec.bin_centers();
    assert_eq!(
        (codec.num_bins, codec.max_symlog, centers.len(), centers[0], centers[127], centers[254]),
        (255, 20.0, 255, -20.0, 0.0, 20.0)
    );

    let targets = [-1e6f32, -100.0, -1.0, 0.0, 1.0, 100.0, 1e6];
    let t = t_f32(&targets, [targets.len()]);
    let twohot = codec.encode_twohot(&t).unwrap();
    assert_eq!(
        output_f32(&twohot),
        output_f32(&codec.encode_twohot(&t.reshape([targets.len(), 1]).unwrap()).unwrap())
    );
    let rows = output_f32(&twohot);
    for (b, &want) in targets.iter().enumerate() {
        let row = &rows[b * 255..(b + 1) * 255];
        assert_close_f32(row.iter().sum(), 1.0, 1e-5, 0.0, "sum");
        let nz: Vec<(usize, f32)> = row.iter().copied().enumerate().filter(|&(_, w)| w > 0.0).collect();
        assert!(nz.len() == 1 || (nz.len() == 2 && nz[1].0 == nz[0].0 + 1));
        if want == 0.0 {
            assert_eq!(nz, vec![(127, 1.0)]);
        }
        assert_close_f32(
            symexp_f32(row.iter().zip(&centers).map(|(&w, &c)| w * c).sum()),
            want,
            1e-4,
            1e-4,
            "roundtrip",
        );
    }

    let ext = output_f32(&codec.encode_twohot(&t_f32(&[-1e20, 1e20], [2])).unwrap());
    assert!(
        ext[0] == 1.0
            && ext[1..255].iter().all(|&w| w == 0.0)
            && ext[509] == 1.0
            && ext[255..509].iter().all(|&w| w == 0.0)
    );
    assert!(
        output_f32(&codec.decode_expectation(&Tensor::zeros([3, 255])).unwrap())
            .iter()
            .all(|&v| v.abs() < 1e-5)
    );

    let mut peaked = vec![-30.0f32; 255];
    peaked[200] = 30.0;
    let (pf32, want_v) = (Tensor::from_vec(peaked, [1, 255]).unwrap(), symexp_f32(centers[200]));
    assert_close_f32(
        output_f32(&codec.decode_expectation(&pf32).unwrap())[0],
        want_v,
        1e-2,
        1e-4,
        "peaked f32",
    );
    assert_close_f32(
        output_f32(&codec.decode_expectation(&pf32.to_dtype(DType::F16).unwrap()).unwrap())[0],
        want_v,
        1e-1,
        1e-3,
        "peaked f16",
    );

    let small = SymlogTwoHot::new(11, 5.0).unwrap();
    let (logits, tgts) =
        (Tensor::randn([3, 11], 0.0, 1.0, &mut Rng::seed(1234)), t_f32(&[-25.0, 0.0, 17.5], [3]));
    grad_check_with(
        |xs| small.loss(&xs[0], &tgts).map_err(|e| folo_core::Error::Autograd(e.to_string())),
        &[logits],
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 1e-2, max_checks: 0, seed: 77 },
    )
    .unwrap();

    let head = WorldValueHead::new(tiny_value_cfg(3, vec![4, 8], 8, 11, 5.0), &mut Rng::seed(99)).unwrap();
    let x = Tensor::randn([2, 3, 8, 8], 0.0, 1.0, &mut Rng::seed(11));
    assert!(output_f32(&head.forward_logits(&x).unwrap()).iter().all(|&v| v == 0.0));
    assert!(output_f32(&head.predict_value(&x).unwrap()).iter().all(|&v| v.abs() < 1e-5));
    perturb_layers(&head, 555, 0.2, &["out.weight"]);
    let y = t_f32(&[-3.5, 12.0], [2]);
    grad_check_with(
        |xs| {
            let l = head.forward_logits(&xs[0]).map_err(|e| folo_core::Error::Autograd(e.to_string()))?;
            small.loss(&l, &y).map_err(|e| folo_core::Error::Autograd(e.to_string()))
        },
        std::slice::from_ref(&x),
        &GradCheck { eps: 2e-3, atol: 5e-3, rtol: 2e-2, max_checks: 24, seed: 88 },
    )
    .unwrap();
    let grads = small.loss(&head.forward_logits(&x).unwrap(), &y).unwrap().backward().unwrap();
    for (name, p) in head.named_parameters() {
        let gv = output_f32(grads.get(&p).unwrap());
        assert!(gv.iter().all(|v| v.is_finite()) && gv.iter().any(|&v| v.abs() > 1e-9), "{name}");
    }
}

#[test]
fn compute_lambda_returns_analytical_and_validation() {
    let (gamma, rewards, boot) = (0.9f32, [1.0f32, 2.0, 3.0, 4.0], [10.0f32, 20.0, 30.0, 40.0, 50.0]);
    let flags = [DoneFlag::Running, DoneFlag::Truncated, DoneFlag::Running, DoneFlag::Terminated];
    let (g, l) = (0.9f64, 0.95f64);
    let (g2, g1) = (3.0 + g * ((1.0 - l) * 40.0 + l * 4.0), 2.0 + g * 30.0);
    for (lam, want) in [
        (0.0f32, [19.0f64, 29.0, 39.0, 4.0]),
        (1.0, [27.1, 29.0, 6.6, 4.0]),
        (0.95, [1.0 + g * ((1.0 - l) * 20.0 + l * g1), g1, g2, 4.0]),
    ] {
        let got = compute_lambda_returns(&rewards, &flags, &boot, gamma, lam).unwrap();
        assert_slice_close(&got, &want.map(|v| v as f32), 1e-5, 0.0, "td");
    }
    let run_mc = compute_lambda_returns(&rewards, &[DoneFlag::Running; 4], &boot, gamma, 1.0).unwrap();
    let e3 = 4.0 + 0.9 * 50.0;
    let e2 = 3.0 + 0.9 * e3;
    let e1 = 2.0 + 0.9 * e2;
    assert_slice_close(
        &run_mc,
        &[(1.0 + 0.9 * e1) as f32, e1 as f32, e2 as f32, e3 as f32],
        1e-4,
        0.0,
        "open",
    );
    assert!(compute_lambda_returns(&rewards, &flags[..3], &boot, gamma, 0.95).is_err());
    assert!(compute_lambda_returns(&rewards, &flags, &boot[..4], gamma, 0.95).is_err());
    assert!(compute_lambda_returns(&rewards, &flags, &boot, 1.1, 0.95).is_err());
    assert!(compute_lambda_returns(&rewards, &flags, &boot, gamma, -0.1).is_err());
    assert!(compute_lambda_returns(&[f32::NAN], &[DoneFlag::Running], &[0.0, 0.0], 0.99, 0.95).is_err());
    assert!(compute_lambda_returns(&[], &[], &[], 0.99, 0.95).unwrap().is_empty());
}

#[test]
fn world_value_head_io_bytes_f16_and_gpu_parity() {
    let dir = TestDir::new("folo-value-head-io");
    let cfg = tiny_value_cfg(4, vec![8, 16], 16, 51, 12.0);
    let head = WorldValueHead::new(cfg.clone(), &mut Rng::seed(42)).unwrap();
    perturb_layers(&head, 7, 0.25, &["out."]);
    head.eval();
    let x = Tensor::randn([3, 4, 8, 8], 0.0, 1.0, &mut Rng::seed(100));
    let (ref_l, ref_v) =
        (output_f32(&head.forward_logits(&x).unwrap()), output_f32(&head.predict_value(&x).unwrap()));

    let path = dir.path().join("critic.folo");
    head.save_folo(&path).unwrap();
    assert_eq!(inspect_world_value_head_meta(&path).unwrap().value_head, cfg);
    for loaded in [
        WorldValueHead::load_folo(&path, Device::Cpu).unwrap(),
        WorldValueHead::from_bytes(head.to_bytes().unwrap(), Device::Cpu).unwrap(),
    ] {
        assert_eq!(
            (
                loaded.config(),
                output_f32(&loaded.forward_logits(&x).unwrap()),
                output_f32(&loaded.predict_value(&x).unwrap())
            ),
            (&cfg, ref_l.clone(), ref_v.clone())
        );
    }
    let f16_path = dir.path().join("critic_f16.folo");
    head.export_f16(&f16_path).unwrap();
    assert_slice_close(
        &output_f32(&WorldValueHead::load_folo(&f16_path, Device::Cpu).unwrap().predict_value(&x).unwrap()),
        &ref_v,
        5e-2,
        2e-2,
        "f16 reload",
    );

    let Some(dev) = gpu() else { return };
    let gcfg = WorldValueHeadConfig::new(8)
        .with_channels(vec![16, 32])
        .with_hidden_dim(32)
        .with_groups(8)
        .with_num_bins(65)
        .with_max_symlog(15.0);
    let cpu_h = WorldValueHead::new(gcfg, &mut Rng::seed(314)).unwrap();
    perturb_layers(&cpu_h, 271, 0.2, &["out."]);
    cpu_h.eval();
    let mut gpu_h = cpu_h.clone_weights().unwrap();
    gpu_h.to_device(dev).unwrap();
    gpu_h.eval();
    let (xc, tc) = (
        Tensor::randn([4, 8, 16, 16], 0.0, 1.0, &mut Rng::seed(999)),
        t_f32(&[-50.0, -1.0, 0.0, 120.0], [4]),
    );
    let (xg, tg, _ng) = (to_dev(&xc, dev), to_dev(&tc, dev), no_grad());
    let (cl, cv) = (cpu_h.forward_logits(&xc).unwrap(), cpu_h.predict_value(&xc).unwrap());
    let cc = cpu_h.dist().loss(&cl, &tc).unwrap().item::<f32>().unwrap();
    let (gl, gv) = (gpu_h.forward_logits(&xg).unwrap(), gpu_h.predict_value(&xg).unwrap());
    let gc = gpu_h.dist().loss(&gl, &tg).unwrap().to_device(Device::Cpu).unwrap().item::<f32>().unwrap();
    assert_close(&gl, &cl, 2e-3, 1e-3, "gpu logit");
    assert_close(&gv, &cv, 5e-3, 1e-3, "gpu val");
    assert_close_f32(gc, cc, 2e-3, 1e-3, "gpu ce");
    gpu_h.to_dtype(DType::F16).unwrap();
    assert_close(
        &gpu_h.predict_value(&xg.to_dtype(DType::F16).unwrap()).unwrap(),
        &cv,
        5e-2,
        2e-2,
        "gpu f16 val",
    );
}

fn step_marked_image(w: u32, h: u32, bg: [u8; 3], step: usize) -> Image {
    let mut img = Image::new(w, h, bg);
    let x0 = (step as u32 * 3).min(w.saturating_sub(3));
    for y in 2..h.saturating_sub(2) {
        for x in x0..(x0 + 3).min(w) {
            let idx = ((y * w + x) * 3) as usize;
            img.data[idx..idx + 3].copy_from_slice(&[240, 240, 240]);
        }
    }
    img
}

pub(crate) fn build_synthetic_value_dataset() -> InMemoryWorldDataset {
    let episodes = (0..14)
        .map(|i| {
            let (hi, trunc) = (i % 2 == 0, i >= 12);
            let bg = if hi { [20, 220, 40] } else { [220, 25, 25] };
            build_episode(
                format!("ep_{i:02}"),
                (0..5).map(|t| step_marked_image(16, 16, bg, t)).collect(),
                vec![0, 1, 0, 1],
                Some(if hi { vec![1.0, 1.0, 2.0, 6.0] } else { vec![-1.0, -1.0, -1.0, -2.0] }),
                Some(vec![
                    DoneFlag::Running,
                    DoneFlag::Running,
                    DoneFlag::Running,
                    if trunc { DoneFlag::Truncated } else { DoneFlag::Terminated },
                ]),
            )
        })
        .collect();
    build_dataset(Split::Train, discrete_space(2), 16, episodes)
}

#[test]
fn value_head_trainer_converges_is_deterministic_and_supports_latent_codec() {
    let ds = build_synthetic_value_dataset();
    let cfg = ValueHeadTrainConfig::new(tiny_value_cfg(3, vec![8, 16], 32, 51, 6.0), [16, 16])
        .with_epochs(25)
        .with_batch_size(16)
        .with_td_lambda(0.95, 0.95)
        .with_target_ema_decay(0.98)
        .with_lr(3e-3, ValueHeadLrSchedule::Cosine)
        .with_seed(2026);
    let mut ta = ValueHeadTrainer::new(cfg.clone(), &ds, None).unwrap();
    let ra = ta.train().unwrap();
    assert!(
        ra.epoch_losses.len() == 25
            && ra.steps_completed > 0
            && *ra.epoch_losses.last().unwrap() < ra.epoch_losses[0] * 0.6
            && ra.final_twohot_ce.is_finite()
            && ra.final_mse < 4.0
            && ra.final_mae < 2.0
    );
    let head = ta.into_model();
    let pair = Tensor::cat(
        &[
            folo_world::image_to_neg_one_tensor(
                &step_marked_image(16, 16, [20, 220, 40], 0),
                Device::Cpu,
                DType::F32,
            )
            .unwrap(),
            folo_world::image_to_neg_one_tensor(
                &step_marked_image(16, 16, [220, 25, 25], 0),
                Device::Cpu,
                DType::F32,
            )
            .unwrap(),
        ],
        0,
    )
    .unwrap();
    let preds = folo_core::with_no_grad(|| output_f32(&head.predict_value(&pair).unwrap()));
    assert!(preds[0] > 3.0 && preds[1] < -1.0 && preds[0] - preds[1] > 5.0, "{preds:?}");
    assert_eq!(ra.epoch_losses, ValueHeadTrainer::new(cfg, &ds, None).unwrap().train().unwrap().epoch_losses);

    let vae = tiny_vae_eval(4, 4, 1.0, 17);
    let lcfg = ValueHeadTrainConfig::new(tiny_value_cfg(4, vec![8], 16, 31, 6.0), [16, 16])
        .with_epochs(3)
        .with_batch_size(16)
        .with_lr(2e-3, ValueHeadLrSchedule::Constant)
        .with_seed(99);
    let lr = ValueHeadTrainer::new(lcfg, &ds, Some(&vae)).unwrap().train().unwrap();
    assert!(lr.epoch_losses.len() == 3 && lr.final_twohot_ce.is_finite());
}

fn terminal_value_world(step_rewards: Vec<f32>, step_done_probs: Vec<f32>) -> impl WorldModel {
    FnWorldModel::new(tiny_cfg(8, 1, 2).with_reward_done(true), move |x_t, context, _, _, action| {
        let (b, c, h, w) = context.dims4()?;
        let (ctx_vals, acts, plane) =
            (context.to_dtype(DType::F32)?.to_vec::<f32>()?, action.to_vec::<u32>()?, h * w);
        let stride = c * plane;
        let (mut next, mut rews, mut dones) =
            (vec![0.0f32; b * stride], Vec::with_capacity(b), Vec::with_capacity(b * 2));
        for (bi, &act) in acts.iter().enumerate().take(b) {
            let base = bi * stride;
            let s = (ctx_vals[base] * 10.0).round().max(0.0) as usize;
            let ns = (ctx_vals[base + plane] + if act == 1 { 0.4 } else { -0.4 }).clamp(-1.0, 1.0);
            next[base..base + plane].fill(((s + 1).min(9) as f32) * 0.1);
            next[base + plane..base + 3 * plane].fill(ns);
            rews.push(symlog_f32(step_rewards[s.min(step_rewards.len() - 1)]));
            dones.extend_from_slice(&[
                0.0,
                done_logit(step_done_probs[s.min(step_done_probs.len() - 1)], 30.0),
            ]);
        }
        step_world_velocity(x_t, [b, c, h, w], next, Some(rews), Some(dones))
    })
}

pub(crate) fn build_trained_mock_value_head() -> WorldValueHead {
    let episodes = [-0.8f32, -0.4, 0.0, 0.4, 0.8]
        .into_iter()
        .map(|s| {
            let frames = [0.2f32, 0.3]
                .into_iter()
                .flat_map(|se| {
                    let mut f = vec![0.0f32; 3 * 64];
                    f[..64].fill(se);
                    f[64..192].fill(s);
                    f
                })
                .collect();
            folo_world::ValueEpisode {
                num_frames: 2,
                frame_shape: [3, 8, 8],
                frames,
                rewards: vec![s * 10.0],
                dones: vec![DoneFlag::Terminated],
            }
        })
        .collect();
    let cfg = ValueHeadTrainConfig::new(tiny_value_cfg(3, vec![8], 16, 41, 6.0), [8, 8])
        .with_epochs(40)
        .with_batch_size(5)
        .with_td_lambda(0.95, 1.0)
        .with_lr(1e-2, ValueHeadLrSchedule::Cosine)
        .with_seed(123);
    let mut t = ValueHeadTrainer::from_episodes(cfg, episodes).unwrap();
    t.train().unwrap();
    t.into_model()
}

#[test]
fn value_bootstrapped_scorer_flips_all_four_planners_with_exact_math() {
    let (head, space) = (build_trained_mock_value_head(), discrete_space(2));
    let mut scfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    scfg.clamp_output = false;
    let init = Image::new(8, 8, [128, 128, 128]);
    let (rews, dones, gamma, pen, vw) = (vec![0.5f32, 0.5], vec![0.20f32, 0.10], 0.9f32, 0.25f32, 1.5f32);
    let tune = |c: PlannerConfig| {
        c.with_discount(gamma).with_terminal_penalty(pen).with_survival_weighting(true).with_seed(7)
    };
    let base_cfg = tune(PlannerConfig::exhaustive(2));
    let mut bp = WorldPlanner::new(
        terminal_value_world(rews.clone(), dones.clone()),
        scfg,
        space.clone(),
        base_cfg.clone(),
    )
    .unwrap();
    assert_eq!(
        bp.plan_from_context_frames(std::slice::from_ref(&init)).unwrap().best_action,
        Action::Discrete(0)
    );

    let mut term = vec![0.0f32; 3 * 64];
    term[..64].fill(0.2);
    term[64..192].fill((128.0f32 * (2.0 / 255.0) - 1.0 + 0.8).clamp(-1.0, 1.0));
    let v_high = folo_core::with_no_grad(|| {
        output_f32(&head.predict_value(&Tensor::from_vec(term, [1, 3, 8, 8]).unwrap()).unwrap())[0]
    });
    assert!(v_high > 4.0);
    let (g, p, s1, s2) = (f64::from(gamma), f64::from(pen), 0.80f64, 0.72f64);
    let want_total =
        (0.5 - p * 0.20) + g * (s1 * 0.5 - p * s1 * 0.10) + g * g * s2 * f64::from(vw) * f64::from(v_high);

    for cfg in [
        base_cfg,
        tune(PlannerConfig::beam_search(2, 4)),
        tune(PlannerConfig::cem(2, 16, 4, 3)),
        tune(PlannerConfig::mppi(2, 16, 0.25).with_iterations(2)),
    ] {
        let mut pl = WorldPlanner::new(
            terminal_value_world(rews.clone(), dones.clone()),
            scfg,
            space.clone(),
            cfg.clone(),
        )
        .unwrap();
        let mut sc =
            ValueBootstrappedScorer::from_planner_config(&head, &cfg).unwrap().with_value_weight(vw).unwrap();
        let res = pl.plan_from_context_frames_with_scorer(std::slice::from_ref(&init), &[], &mut sc).unwrap();
        assert_eq!(res.action_sequence, disc_acts(&[1, 1]));
        assert_close_f32(res.expected_return, want_total as f32, 2e-3, 1e-4, "bootstrapped return");
        assert_close_f32(res.survival_prob, s2 as f32, 1e-4, 0.0, "surv");
    }

    let rcfg = PlannerConfig::exhaustive(1)
        .with_action_repeat(2)
        .with_discount(gamma)
        .with_terminal_penalty(0.0)
        .with_survival_weighting(true)
        .with_seed(7);
    let mut rp =
        WorldPlanner::new(terminal_value_world(vec![0.0, 0.0], vec![0.0, 0.0]), scfg, space, rcfg.clone())
            .unwrap();
    let mut dsc = ValueBootstrappedScorer::from_planner_config(&head, &rcfg).unwrap().with_inner(
        |ctx: &BranchScoreContext<'_>| {
            Ok((
                vec![if ctx.rollout_step == 0 { 1.0 } else { 2.0 }; ctx.active_branches],
                vec![if ctx.rollout_step == 0 { 0.0 } else { 1.0 }; ctx.active_branches],
            ))
        },
    );
    let dres = rp.plan_from_context_frames_with_scorer(std::slice::from_ref(&init), &[], &mut dsc).unwrap();
    assert_close_f32(dres.expected_return, 1.0 + 0.9 * 2.0, 1e-5, 0.0, "death zeroes bootstrap");
    assert_close_f32(dres.survival_prob, 0.0, 1e-6, 0.0, "death surv");
}
