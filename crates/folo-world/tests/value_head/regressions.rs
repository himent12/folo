//! Edge-case & regression tests for `SymlogTwoHot`, `WorldValueHead`, `ValueHeadTrainer`,
//! and `ValueBootstrappedScorer`.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::{Action, DoneFlag};
use folo_nn::io::{
    BestState, CheckpointParts, CustomMetadata, FileKind, FileMetadata, RngState, TaskKind,
    checkpoint_contents_any, safetensors, write_weights_any,
};
use folo_nn::optim::{AdamW, StandardGroups};
use folo_nn::{DecayKind, LrSchedule, ModelEma, Module};
use folo_world::{
    BranchScoreContext, BranchScorer, LatentEpisodeCache, OdeSolver, PlannerConfig, SampleConfig,
    SymlogTwoHot, ValueBootstrappedScorer, ValueEpisode, ValueHeadLrSchedule, ValueHeadTrainConfig,
    ValueHeadTrainer, VelocityOutput, WORLD_VALUE_FAMILY, WORLD_VALUE_FORMAT_SPEC, WorldModel, WorldPlanner,
    WorldValueHead, WorldValueHeadConfig, WorldValueHeadMeta, symlog_f32, world_value_task_kind,
};

use super::common::{
    FnWorldModel, assert_close_f32, discrete_space, gpu, perturb_layers, tiny_cfg, tiny_vae_eval,
    tiny_value_cfg,
};
use super::{build_synthetic_value_dataset, build_trained_mock_value_head};

#[test]
fn symlog_twohot_nan_inf_scale_and_antisymmetry_cpu_and_gpu() {
    assert!(SymlogTwoHot::new(255, 1e-38).is_err() && SymlogTwoHot::new(3, 1e-8).is_err());
    let deg = SymlogTwoHot { num_bins: 0, max_symlog: 1.0 };
    assert!(deg.bin_step() == 0.0 && deg.bin_centers().is_empty());

    for &(k, m) in &[(255usize, 20.0f32), (51, 3.0), (11, 6.0)] {
        let c = SymlogTwoHot::new(k, m).unwrap().bin_centers();
        assert_eq!(c[k / 2], 0.0);
        for i in 0..(k / 2) {
            assert_eq!(c[i].to_bits(), (-c[k - 1 - i]).to_bits());
        }
    }

    let check = |dev: Device, label: &str| {
        let codec = SymlogTwoHot::new(11, 6.0).unwrap();
        let td = |t: Tensor| if dev.is_cpu() { t } else { t.to_device(dev).unwrap() };
        let tc = |t: Tensor| if t.device().is_cpu() { t } else { t.to_device(Device::Cpu).unwrap() };

        let w = tc(codec
            .encode_twohot(&td(
                Tensor::from_vec(vec![f32::NAN, f32::NEG_INFINITY, 0.0, f32::INFINITY], [4]).unwrap()
            ))
            .unwrap())
        .to_vec::<f32>()
        .unwrap();
        assert!(
            w[0..11].iter().all(|v| v.is_nan())
                && w[11] == 1.0
                && w[12..22].iter().all(|&v| v == 0.0)
                && w[27] == 1.0
                && w[43] == 1.0
                && w[33..43].iter().all(|&v| v == 0.0),
            "{label}"
        );

        let mut bad = vec![0.0f32; 44];
        bad[3] = f32::NAN;
        bad[13] = f32::INFINITY;
        bad[22..33].fill(f32::NEG_INFINITY);
        let dec = tc(codec.decode_expectation(&td(Tensor::from_vec(bad, [4, 11]).unwrap())).unwrap())
            .to_vec::<f32>()
            .unwrap();
        assert!(dec[0].is_nan() && dec[1].is_nan() && dec[2].is_nan());
        assert_close_f32(dec[3], 0.0, 1e-5, 0.0, label);

        let mut mask = vec![0.0f32; 11];
        mask[0] = f32::NEG_INFINITY;
        let ml = td(Tensor::from_vec(mask, [1, 11]).unwrap()).requires_grad_();
        let ce = codec.loss(&ml, &td(Tensor::from_vec(vec![0.0f32], [1]).unwrap())).unwrap();
        assert_close_f32(tc(ce.clone()).item::<f32>().unwrap(), 10.0f32.ln(), 1e-4, 0.0, label);
        assert!(
            tc(ce.backward().unwrap().get(&ml).unwrap().clone())
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );

        let ok_l = td(Tensor::zeros([2, 11])).requires_grad_();
        let nce = codec.loss(&ok_l, &td(Tensor::from_vec(vec![f32::NAN, 0.0], [2]).unwrap())).unwrap();
        assert!(tc(nce.clone()).item::<f32>().unwrap().is_nan());
        assert!(
            tc(nce.backward().unwrap().get(&ok_l).unwrap().clone()).to_vec::<f32>().unwrap()[0..11]
                .iter()
                .all(|v| v.is_nan())
        );
    };
    check(Device::Cpu, "cpu");
    if let Some(dev) = gpu() {
        check(dev, "gpu");
    }
}

struct DummyModule(Vec<(String, Tensor)>);
impl Module for DummyModule {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, folo_nn::TensorKind)) {
        for (n, t) in &self.0 {
            f(n, t, folo_nn::TensorKind::Parameter);
        }
    }
}

#[test]
fn world_value_head_rejects_malformed_headers_and_corrupt_ema_shapes() {
    assert!(WorldValueHeadConfig::new(3).with_channels(vec![usize::MAX / 2 + 1]).validate().is_err());
    let dummy = DummyModule(vec![("stages.0.conv.weight".into(), Tensor::zeros([1]))]);
    let write_bad = |cm: CustomMetadata| {
        let mut buf = Vec::new();
        write_weights_any(&mut buf, &FileMetadata::from(cm), &dummy).unwrap();
        buf
    };
    let ovf_meta = serde_json::json!({ "family": WORLD_VALUE_FAMILY, "spec": WORLD_VALUE_FORMAT_SPEC, "value_head": { "in_channels": 3, "channels": [usize::MAX / 2 + 1], "hidden_dim": 16, "groups": 1, "dist": { "num_bins": 11, "max_symlog": 5.0 } } });
    let cfg = tiny_value_cfg(3, vec![4], 8, 11, 20.0);
    let meta = WorldValueHeadMeta::new(cfg.clone()).unwrap();
    for cm in [
        CustomMetadata::new(world_value_task_kind(), FileKind::Weights, "bad", &ovf_meta).unwrap(),
        CustomMetadata::new(TaskKind::Other("world-vae".into()), FileKind::Weights, "w", &meta).unwrap(),
        meta.to_custom_metadata(FileKind::Weights, None).unwrap(),
    ] {
        assert!(WorldValueHead::from_bytes(write_bad(cm), Device::Cpu).is_err());
    }

    // Valid EMA checkpoint loads; mismatched EMA tensor shape rejected by header validation.
    let head = WorldValueHead::new(cfg, &mut Rng::seed(5)).unwrap();
    let ema = ModelEma::new(head.clone_structure(6).unwrap(), &head).unwrap();
    let optim = AdamW::new(StandardGroups::from_module(&head).into_groups(1e-3, 0.9, 0.0)).unwrap();
    let sched = LrSchedule::with_warmup_iters(DecayKind::Linear, 1, 1, 1.0, 0, 0.0, 0.9).unwrap();
    let fm = FileMetadata::from(meta.to_custom_metadata(FileKind::Checkpoint, None).unwrap());
    let (rng_s, empty) = (RngState::default(), serde_json::json!({}));
    let (cm, ct) = checkpoint_contents_any(
        &fm,
        &CheckpointParts {
            model: &head,
            ema: Some(&ema),
            optimizer: &optim,
            schedule: &sched,
            epoch: 0,
            best: BestState::default(),
            rng: &rng_s,
            train_config: &empty,
        },
    )
    .unwrap();
    let mut ok_buf = Vec::new();
    safetensors::write(&mut ok_buf, Some(&cm), &ct).unwrap();
    assert!(WorldValueHead::from_bytes(ok_buf, Device::Cpu).is_ok());

    let bad_ct: Vec<_> = ct
        .into_iter()
        .map(|(n, t)| {
            if n == "stages.0.conv.weight" || n == "ema.stages.0.conv.weight" {
                (n, Tensor::zeros([1]))
            } else {
                (n, t)
            }
        })
        .collect();
    let mut bad_buf = Vec::new();
    safetensors::write(&mut bad_buf, Some(&cm), &bad_ct).unwrap();
    assert!(
        WorldValueHead::from_bytes(bad_buf, Device::Cpu)
            .err()
            .unwrap()
            .to_string()
            .contains("world-value tensor `ema.stages.0.conv.weight` has shape [1]")
    );
}

fn precision_world(
    ctx_len: usize,
    immediate_reward: f32,
    done_logits_per_step: Vec<[f32; 2]>,
    unclamped_overshoot: bool,
) -> impl WorldModel {
    let cfg = tiny_cfg(8, ctx_len, 2).with_reward_done(true);
    let channels = cfg.latent_channels;
    FnWorldModel::new(cfg, move |x_t, context, _, _, action| {
        let (b, ctx_c, h, w) = context.dims4()?;
        let (c, plane, last_off) = (channels, h * w, ctx_c - channels);
        let (ctx_vals, acts) = (context.to_dtype(DType::F32)?.to_vec::<f32>()?, action.to_vec::<u32>()?);
        let (mut next, mut rew, mut dones) =
            (vec![0.0f32; b * c * plane], Vec::with_capacity(b), Vec::with_capacity(b * 2));
        for (bi, &act) in acts.iter().enumerate().take(b) {
            let s = (ctx_vals[bi * ctx_c * plane + last_off * plane] * 10.0).round().max(0.0) as usize;
            let val = if act == 1 { if unclamped_overshoot { 3.0 } else { 0.9 } } else { -0.9 };
            let dst = &mut next[bi * c * plane..(bi + 1) * c * plane];
            dst[..plane].fill(((s + 1).min(9) as f32) * 0.1);
            dst[plane..3 * plane].fill(val);
            rew.push(symlog_f32(immediate_reward));
            dones.extend_from_slice(&done_logits_per_step[s.min(done_logits_per_step.len() - 1)]);
        }
        Ok(VelocityOutput {
            velocity: Tensor::from_vec(next, [b, c, h, w])?.sub(x_t)?,
            reward: Some(Tensor::from_vec(rew, [b, 1])?),
            done_logits: Some(Tensor::from_vec(dones, [b, 2])?),
            memory_out: None,
        })
    })
}

fn make_peaked_bias_value_head(
    in_ch: usize,
    target_bin: usize,
    num_bins: usize,
    max_symlog: f32,
) -> WorldValueHead {
    let head =
        WorldValueHead::new(tiny_value_cfg(in_ch, vec![4], 4, num_bins, max_symlog), &mut Rng::seed(1))
            .unwrap();
    let _ng = no_grad();
    let mut bias = vec![-40.0f32; num_bins];
    bias[target_bin] = 40.0;
    for (n, p) in head.named_parameters() {
        if n == "out.bias" {
            p.copy_from(&Tensor::from_vec(bias.clone(), [num_bins]).unwrap()).unwrap();
        }
    }
    head.eval();
    head
}

#[test]
fn value_bootstrapped_scorer_f64_precision_survival_flags_multiframe_and_nesting() {
    let space = discrete_space(2);
    let scfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let init = Image::new(8, 8, [128, 128, 128]);
    let mk_p = |w, cfg: PlannerConfig| WorldPlanner::new(w, scfg, space.clone(), cfg).unwrap();

    // 1. Extreme alive_prob * symexp(20) preserved in f64 (~1.0, never 0.0).
    let hi_h = make_peaked_bias_value_head(3, 254, 255, 20.0);
    let cfg_hi = PlannerConfig::exhaustive(1)
        .with_discount(1.0)
        .with_terminal_penalty(0.0)
        .with_survival_weighting(true);
    let mut p_hi = mk_p(precision_world(1, 0.0, vec![[0.0, 20.0]], false), cfg_hi.clone());
    let mut sc_hi = ValueBootstrappedScorer::from_planner_config(&hi_h, &cfg_hi).unwrap();
    let want_boot = (1.0 / (1.0 + 20.0f64.exp())) * f64::from(folo_world::symexp_f32(20.0));
    assert_close_f32(
        p_hi.plan_from_context_frames_with_scorer(std::slice::from_ref(&init), &[], &mut sc_hi)
            .unwrap()
            .expected_return,
        want_boot as f32,
        1e-2,
        1e-3,
        "f64 alive",
    );

    // 2. f64 return accumulation avoids f32 cancellation beside 1e8 immediate reward.
    let small_h = build_trained_mock_value_head();
    let cfg_big = PlannerConfig::exhaustive(1).with_discount(0.1).with_survival_weighting(true);
    let mut p_big = mk_p(precision_world(1, 1e8, vec![[20.0, 0.0]], false), cfg_big.clone());
    let mut sc_big = ValueBootstrappedScorer::from_planner_config(&small_h, &cfg_big).unwrap();
    assert_eq!(
        p_big
            .plan_from_context_frames_with_scorer(std::slice::from_ref(&init), &[], &mut sc_big)
            .unwrap()
            .best_action,
        Action::Discrete(1)
    );

    // 3. survival_weighting=false vs true vs value_weight=0.0 with action_repeat=2.
    let cfg_ns = PlannerConfig::exhaustive(1)
        .with_action_repeat(2)
        .with_discount(0.9)
        .with_terminal_penalty(0.5)
        .with_survival_weighting(false);
    let cv_h = make_peaked_bias_value_head(3, 8, 11, 5.0);
    let v_const = cv_h.predict_value(&Tensor::zeros([1, 3, 8, 8])).unwrap().to_vec::<f32>().unwrap()[0];
    let mut p_ns = mk_p(precision_world(1, 0.0, vec![[0.0, 0.0]], false), cfg_ns.clone());
    let mk_in = || {
        |ctx: &BranchScoreContext<'_>| {
            Ok((
                vec![1.0; ctx.active_branches],
                vec![if ctx.rollout_step == 0 { 1.0 } else { 0.0 }; ctx.active_branches],
            ))
        }
    };
    let mut sc_u = ValueBootstrappedScorer::from_planner_config(&cv_h, &cfg_ns).unwrap().with_inner(mk_in());
    assert!(!sc_u.survival_weighting());
    let mut sc_s = ValueBootstrappedScorer::from_planner_config(&cv_h, &cfg_ns)
        .unwrap()
        .with_survival_weighting(true)
        .with_inner(mk_in());
    let mut sc_z = ValueBootstrappedScorer::from_planner_config(&cv_h, &cfg_ns)
        .unwrap()
        .with_value_weight(0.0)
        .unwrap()
        .with_inner(mk_in());
    for (sc, want, tol, lbl) in [
        (&mut sc_u, 1.4 + 0.81 * v_const, 1e-3, "unweighted"),
        (&mut sc_s, 1.4, 1e-4, "full S_H"),
        (&mut sc_z, 1.4, 1e-4, "zero w"),
    ] {
        assert_close_f32(
            p_ns.plan_from_context_frames_with_scorer(std::slice::from_ref(&init), &[], sc)
                .unwrap()
                .expected_return,
            want,
            tol,
            1e-4,
            lbl,
        );
    }

    // 4. Multi-frame context_len=2 (6-ch) clamped post-step context + context_len=1 rejection.
    let h6 = WorldValueHead::new(tiny_value_cfg(6, vec![8], 16, 21, 6.0), &mut Rng::seed(13)).unwrap();
    perturb_layers(&h6, 29, 0.5, &["out."]);
    h6.eval();
    let cfg2 = PlannerConfig::exhaustive(1).with_discount(0.95);
    let mut sc6 = ValueBootstrappedScorer::from_planner_config(&h6, &cfg2).unwrap();
    let mut p1 = mk_p(precision_world(1, 0.0, vec![[20.0, 0.0]], false), cfg2.clone());
    assert!(p1.plan_from_context_frames_with_scorer(std::slice::from_ref(&init), &[], &mut sc6).is_err());

    let prev_f = Image::new(8, 8, [64, 192, 32]);
    let mut p2 = mk_p(precision_world(2, 0.0, vec![[20.0, 0.0]], true), cfg2);
    let res2 =
        p2.plan_from_context_frames_with_scorer(&[init.clone(), prev_f.clone()], &[], &mut sc6).unwrap();
    let prev_t = folo_world::image_to_neg_one_tensor(&prev_f, Device::Cpu, DType::F32).unwrap();
    let ns_e =
        (((prev_t.to_vec::<f32>().unwrap()[0] * 10.0).round().max(0.0) as usize + 1).min(9) as f32) * 0.1;
    let eval_nf = |v: f32| {
        let mut b = vec![0.0f32; 192];
        b[..64].fill(ns_e);
        b[64..192].fill(v);
        let _ng = no_grad();
        h6.predict_value(
            &Tensor::cat(&[prev_t.clone(), Tensor::from_vec(b, [1, 3, 8, 8]).unwrap()], 1).unwrap(),
        )
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0]
    };
    let (v0, v1c, v1u) = (eval_nf(-0.9), eval_nf(1.0), eval_nf(3.0));
    assert!((v0 - v1c).abs() > 1e-4 && (v1c - v1u).abs() > 1e-4);
    assert_close_f32(
        res2.expected_return,
        (0.95 * (1.0 / (1.0 + (-20.0f64).exp())) * f64::from(v0.max(v1c))) as f32,
        1e-3,
        1e-4,
        "6-ch clamped",
    );

    // 5. Direct score_step length guard, mixed nested scorers (both orders), and stale set_config rejection.
    let step = folo_world::BatchedRolloutStep {
        frames: None,
        raw_latents: Tensor::zeros([2, 3, 8, 8]),
        reward_tensor: None,
        done_logits: None,
        step: 1,
    };
    let bad = BranchScoreContext {
        step: &step,
        active_branches: 2,
        horizon_step: 0,
        repeat_step: 0,
        rollout_step: 0,
        actions: &[Action::Discrete(0), Action::Discrete(1)],
        model_rewards: &[0.0],
        model_done_probs: &[0.0, 0.0],
    };
    assert!(ValueBootstrappedScorer::new(&cv_h, 1, 0.99).unwrap().score_step(&bad).is_err());

    // A unit terminal value nearly cancels this immediate reward. The public f32
    // scorer applies continuation before value_weight, unlike the f64 scorer.
    let unit = make_peaked_bias_value_head(3, 2, 3, std::f32::consts::LN_2);
    let ctx = BranchScoreContext {
        model_rewards: &[-0.692_999_96; 2],
        model_done_probs: &[5.441_600_6e-8; 2],
        ..bad
    };
    let mut scorer = ValueBootstrappedScorer::new(&unit, 1, 0.99).unwrap().with_value_weight(0.7).unwrap();
    let (rewards, _) = scorer.score_step(&ctx).unwrap();
    assert_eq!(rewards[0].to_bits(), 0xb0fb_4771);

    let cfg_n = PlannerConfig::exhaustive(1).with_discount(1.0).with_survival_weighting(true);
    let mut pn = mk_p(precision_world(1, 0.0, vec![[0.0, 0.0]], false), cfg_n.clone());
    for (w_in, s_in, w_out, s_out) in [(2.0, false, 10.0, true), (10.0, true, 2.0, false)] {
        let inner = ValueBootstrappedScorer::new(&cv_h, 1, 1.0)
            .unwrap()
            .with_value_weight(w_in / v_const)
            .unwrap()
            .with_survival_weighting(s_in);
        let mut outer = ValueBootstrappedScorer::new(&cv_h, 1, 1.0)
            .unwrap()
            .with_value_weight(w_out / v_const)
            .unwrap()
            .with_survival_weighting(s_out)
            .with_inner(inner);
        assert_close_f32(
            pn.plan_from_context_frames_with_scorer(std::slice::from_ref(&init), &[], &mut outer)
                .unwrap()
                .expected_return,
            7.0,
            1e-3,
            1e-4,
            "nested",
        );
    }
    let mut stale = ValueBootstrappedScorer::from_planner_config(&cv_h, &cfg_n).unwrap();
    for bad_cfg in
        [PlannerConfig::exhaustive(2).with_discount(1.0), PlannerConfig::exhaustive(1).with_discount(0.85)]
    {
        pn.set_config(bad_cfg).unwrap();
        assert!(
            pn.plan_from_context_frames_with_scorer(std::slice::from_ref(&init), &[], &mut stale).is_err()
        );
    }
    let mut tiny_sc = ValueBootstrappedScorer::new(&cv_h, 1, 9e-7).unwrap();
    pn.set_config(PlannerConfig::exhaustive(1).with_discount(1e-8)).unwrap();
    assert!(pn.plan_from_context_frames_with_scorer(std::slice::from_ref(&init), &[], &mut tiny_sc).is_err());
}

#[test]
#[cfg(target_pointer_width = "64")]
fn rgb_size_overflow_is_reported_before_reserving_latents() {
    let mut ds = build_synthetic_value_dataset();
    ds.episodes.truncate(1);
    ds.episodes[0].frames.truncate(2);
    let vae = tiny_vae_eval(4, 4, 1.0, 77);
    // The latent element count fits usize, but width * height * 3 does not.
    let size = [3 << 30; 2];
    let cfg = ValueHeadTrainConfig::new(tiny_value_cfg(4, vec![8], 16, 11, 5.0), size).with_context_len(1);
    let cache = LatentEpisodeCache::build(&ds, &vae, size, 1).expect_err("RGB overflow");
    let value = ValueHeadTrainer::new(cfg, &ds, Some(&vae)).err().expect("RGB overflow");
    for (err, op) in [(cache, "LatentEpisodeCache"), (value, "ValueHeadTrainer")] {
        assert!(
            matches!(err, folo_world::WorldError::Invalid(ref msg) if msg == &format!("{op}: RGB frame size overflow")),
            "{err}"
        );
    }
}

#[test]
fn value_head_trainer_reset_boundary_latent_cache_amp_and_cross_device() {
    // Episode reset boundary clamping for context_len=2.
    let pat = |ch: usize| {
        let mut f = vec![-0.8f32; 192];
        for px in 0..64 {
            f[ch * 64 + px] = if px % 2 == 0 { 1.0 } else { 0.4 };
        }
        f
    };
    let (f0, f1, f2) = (pat(0), pat(1), pat(2));
    let ep = ValueEpisode {
        num_frames: 3,
        frame_shape: [3, 8, 8],
        frames: [f0.as_slice(), &f1, &f2].concat(),
        rewards: vec![-5.0, 5.0],
        dones: vec![DoneFlag::Terminated; 2],
    };
    let rcfg = ValueHeadTrainConfig::new(tiny_value_cfg(6, vec![8], 16, 11, 5.0), [8, 8])
        .with_context_len(2)
        .with_epochs(40)
        .with_batch_size(2)
        .with_td_lambda(0.9, 0.95)
        .with_lr(1e-2, ValueHeadLrSchedule::Cosine)
        .with_seed(42);
    let mut rt = ValueHeadTrainer::from_episodes(rcfg, vec![ep]).unwrap();
    rt.train().unwrap();
    let rh = rt.into_model();
    let pv = |f: &[f32]| {
        rh.predict_value(&Tensor::from_vec([f, f].concat(), [1, 6, 8, 8]).unwrap())
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0]
    };
    let (v_post, v_pre) = (pv(&f1), pv(&f0));
    assert!(v_post > 2.5 && v_pre < -2.5, "v_post={v_post}, v_pre={v_pre}");

    // LatentEpisodeCache + context_len=2 + AMP + GPU cross-device CPU codec fallback.
    let ds = build_synthetic_value_dataset();
    let vae = tiny_vae_eval(4, 4, 1.0, 77);
    let cache = LatentEpisodeCache::build(&ds, &vae, [16, 16], 16).unwrap();
    let rep = ValueHeadTrainer::from_latent_cache(
        ValueHeadTrainConfig::new(tiny_value_cfg(8, vec![8], 16, 31, 6.0), [16, 16])
            .with_context_len(2)
            .with_epochs(3)
            .with_batch_size(16)
            .with_amp(true)
            .with_lr(2e-3, ValueHeadLrSchedule::Cosine)
            .with_seed(55),
        &cache,
    )
    .unwrap()
    .train()
    .unwrap();
    assert!(rep.epoch_losses.len() == 3 && rep.final_twohot_ce.is_finite() && rep.final_mse.is_finite());

    if let Some(dev) = gpu() {
        let gcfg = ValueHeadTrainConfig::new(tiny_value_cfg(4, vec![8], 16, 31, 6.0), [16, 16])
            .with_device(dev)
            .with_epochs(2)
            .with_batch_size(16)
            .with_amp(true)
            .with_lr(2e-3, ValueHeadLrSchedule::Constant)
            .with_seed(88);
        let gr = ValueHeadTrainer::new(gcfg, &ds, Some(&vae)).unwrap().train().unwrap();
        assert!(gr.epoch_losses.len() == 2 && gr.final_twohot_ce.is_finite() && gr.final_mae.is_finite());
    }
}
