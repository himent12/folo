//! Edge-case & regression tests for `SymlogTwoHot`, `WorldValueHead`, `ValueHeadTrainer`,
//! and `ValueBootstrappedScorer`.

use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::DoneFlag;
use folo_nn::Module;
use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, TaskKind, write_weights_any};
use folo_world::{
    BranchScoreContext, LatentEpisodeCache, PlannerConfig, SymlogTwoHot, ValueBootstrappedScorer,
    ValueEpisode, ValueHeadLrSchedule, ValueHeadTrainConfig, ValueHeadTrainer, WORLD_VALUE_FAMILY,
    WORLD_VALUE_FORMAT_SPEC, WorldModel, WorldPlanner, WorldValueHead, WorldValueHeadConfig,
    WorldValueHeadMeta, world_value_task_kind,
};

use super::common::*;
use super::{build_synthetic_value_dataset, mock_value_world, output_f32};

#[test]
fn symlog_twohot_nan_inf_scale_and_header_validation_cpu_and_gpu() {
    for (k, m) in [(255usize, 1e-38f32), (3, 1e-8), (4, 10.0), (11, 100.0)] {
        assert!(SymlogTwoHot::new(k, m).is_err(), "expected invalid SymlogTwoHot({k}, {m})");
    }
    let deg = SymlogTwoHot { num_bins: 0, max_symlog: 1.0 };
    assert!(deg.bin_step() == 0.0 && deg.bin_centers().is_empty());
    for &(k, m) in &[(255usize, 20.0f32), (51, 3.0), (11, 6.0)] {
        let c = SymlogTwoHot::new(k, m).unwrap().bin_centers();
        assert_eq!(c[k / 2].to_bits(), 0.0f32.to_bits());
        for i in 0..(k / 2) {
            assert_eq!(c[i].to_bits(), (-c[k - 1 - i]).to_bits());
        }
    }

    let check = |dev: Device, label: &str| {
        let codec = SymlogTwoHot::new(11, 6.0).unwrap();
        let w = output_f32(
            &codec
                .encode_twohot(&to_dev(&t_f32(&[f32::NAN, f32::NEG_INFINITY, 0.0, f32::INFINITY], [4]), dev))
                .unwrap(),
        );
        assert!(
            w[0..11].iter().all(|v| v.is_nan()) && w[11] == 1.0 && w[27] == 1.0 && w[43] == 1.0,
            "{label}"
        );

        let mut bad = vec![0.0f32; 44];
        (bad[3], bad[13]) = (f32::NAN, f32::INFINITY);
        bad[22..33].fill(f32::NEG_INFINITY);
        let dec = output_f32(
            &codec.decode_expectation(&to_dev(&Tensor::from_vec(bad, [4, 11]).unwrap(), dev)).unwrap(),
        );
        assert!(dec[0].is_nan() && dec[1].is_nan() && dec[2].is_nan() && dec[3].abs() < 1e-5, "{label}");

        let mut mask = vec![0.0f32; 11];
        mask[0] = f32::NEG_INFINITY;
        let ml = to_dev(&Tensor::from_vec(mask, [1, 11]).unwrap(), dev).requires_grad_();
        let ce = codec.loss(&ml, &to_dev(&t_f32(&[0.0], [1]), dev)).unwrap();
        assert_close_f32(
            ce.to_device(Device::Cpu).unwrap().item::<f32>().unwrap(),
            10.0f32.ln(),
            1e-4,
            0.0,
            label,
        );
        assert!(
            output_f32(ce.backward().unwrap().get(&ml).unwrap()).iter().all(|v| v.is_finite()),
            "{label}"
        );

        let ok_l = to_dev(&Tensor::zeros([2, 11]), dev).requires_grad_();
        let nce = codec.loss(&ok_l, &to_dev(&t_f32(&[f32::NAN, 0.0], [2]), dev)).unwrap();
        assert!(
            nce.to_device(Device::Cpu).unwrap().item::<f32>().unwrap().is_nan()
                && output_f32(nce.backward().unwrap().get(&ok_l).unwrap())[0..11].iter().all(|v| v.is_nan())
        );
    };
    check(Device::Cpu, "cpu");
    if let Some(dev) = gpu() {
        check(dev, "gpu");
    }

    // Malformed headers & corrupt EMA tensor shapes.
    struct Dummy(Vec<(String, Tensor)>);
    impl Module for Dummy {
        fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, folo_nn::TensorKind)) {
            self.0.iter().for_each(|(n, t)| f(n, t, folo_nn::TensorKind::Parameter));
        }
    }
    assert!(WorldValueHeadConfig::new(3).with_channels(vec![usize::MAX / 2 + 1]).validate().is_err());
    let dummy = Dummy(vec![("stages.0.conv.weight".into(), Tensor::zeros([1]))]);
    let ovf_meta = serde_json::json!({ "family": WORLD_VALUE_FAMILY, "spec": WORLD_VALUE_FORMAT_SPEC, "value_head": { "in_channels": 3, "channels": [usize::MAX / 2 + 1], "hidden_dim": 16, "groups": 1, "dist": { "num_bins": 11, "max_symlog": 5.0 } } });
    let cfg = tiny_value_cfg(3, vec![4], 8, 11, 20.0);
    let meta = WorldValueHeadMeta::new(cfg.clone()).unwrap();
    for cm in [
        CustomMetadata::new(world_value_task_kind(), FileKind::Weights, "bad", &ovf_meta).unwrap(),
        CustomMetadata::new(TaskKind::Other("world-vae".into()), FileKind::Weights, "w", &meta).unwrap(),
    ] {
        let mut buf = Vec::new();
        write_weights_any(&mut buf, &FileMetadata::from(cm), &dummy).unwrap();
        assert!(WorldValueHead::from_bytes(buf, Device::Cpu).is_err());
    }
}

fn precision_world(
    ctx_len: usize,
    immediate_reward: f32,
    done_logits_per_step: Vec<[f32; 2]>,
    overshoot: bool,
) -> impl WorldModel {
    mock_value_world(ctx_len, vec![immediate_reward], done_logits_per_step, move |_, act| {
        if act == 1 { if overshoot { 3.0 } else { 0.9 } } else { -0.9 }
    })
}

fn make_peaked_bias_value_head(
    in_ch: usize,
    target_bin: usize,
    num_bins: usize,
    max_symlog: f32,
) -> WorldValueHead {
    let head = make_value_head(tiny_value_cfg(in_ch, vec![4], 4, num_bins, max_symlog), 1, None, false);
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
    let (space, scfg, init) =
        (discrete_space(2), euler(1).with_deterministic_init(true), Image::new(8, 8, [128, 128, 128]));
    let f1 = std::slice::from_ref(&init);
    let mk_p = |w, cfg: PlannerConfig| WorldPlanner::new(w, scfg, space.clone(), cfg).unwrap();
    fn mk_sc<'a>(h: &'a WorldValueHead, cfg: &PlannerConfig) -> ValueBootstrappedScorer<'a> {
        ValueBootstrappedScorer::from_planner_config(h, cfg).unwrap()
    }

    let hi_h = make_peaked_bias_value_head(3, 254, 255, 20.0);
    let cfg_hi = PlannerConfig::exhaustive(1)
        .with_discount(1.0)
        .with_terminal_penalty(0.0)
        .with_survival_weighting(true);
    let want_boot = (1.0 / (1.0 + 20.0f64.exp())) * f64::from(folo_world::symexp_f32(20.0));
    assert_close_f32(
        mk_p(precision_world(1, 0.0, vec![[0.0, 20.0]], false), cfg_hi.clone())
            .plan_from_context_frames_with_scorer(f1, &[], &mut mk_sc(&hi_h, &cfg_hi))
            .unwrap()
            .expected_return,
        want_boot as f32,
        1e-2,
        1e-3,
        "f64 alive",
    );

    let cfg_ns = PlannerConfig::exhaustive(1)
        .with_action_repeat(2)
        .with_discount(0.9)
        .with_terminal_penalty(0.5)
        .with_survival_weighting(false);
    let cv_h = make_peaked_bias_value_head(3, 8, 11, 5.0);
    let v_const = output_f32(&cv_h.predict_value(&Tensor::zeros([1, 3, 8, 8])).unwrap())[0];
    let mut p_ns = mk_p(precision_world(1, 0.0, vec![[0.0, 0.0]], false), cfg_ns.clone());
    let mk_in = || {
        |ctx: &BranchScoreContext<'_>| {
            Ok((
                vec![1.0; ctx.active_branches],
                vec![if ctx.rollout_step == 0 { 1.0 } else { 0.0 }; ctx.active_branches],
            ))
        }
    };
    let mut sc_u = mk_sc(&cv_h, &cfg_ns).with_inner(mk_in());
    let mut sc_s = mk_sc(&cv_h, &cfg_ns).with_survival_weighting(true).with_inner(mk_in());
    let mut sc_z = mk_sc(&cv_h, &cfg_ns).with_value_weight(0.0).unwrap().with_inner(mk_in());
    for (sc, want, tol, lbl) in [
        (&mut sc_u, 1.4 + 0.81 * v_const, 1e-3, "unweighted"),
        (&mut sc_s, 1.4, 1e-4, "full S_H"),
        (&mut sc_z, 1.4, 1e-4, "zero w"),
    ] {
        assert_close_f32(
            p_ns.plan_from_context_frames_with_scorer(f1, &[], sc).unwrap().expected_return,
            want,
            tol,
            1e-4,
            lbl,
        );
    }

    // 6-ch multi-frame clamping & channel mismatch rejection.
    let h6 = make_value_head(tiny_value_cfg(6, vec![8], 16, 21, 6.0), 13, Some((29, 0.5)), true);
    let cfg2 = PlannerConfig::exhaustive(1).with_discount(0.95);
    let mut sc6 = mk_sc(&h6, &cfg2);
    assert!(
        mk_p(precision_world(1, 0.0, vec![[20.0, 0.0]], false), cfg2.clone())
            .plan_from_context_frames_with_scorer(f1, &[], &mut sc6)
            .is_err()
    );
    let prev_f = Image::new(8, 8, [64, 192, 32]);
    let res2 = mk_p(precision_world(2, 0.0, vec![[20.0, 0.0]], true), cfg2)
        .plan_from_context_frames_with_scorer(&[init.clone(), prev_f.clone()], &[], &mut sc6)
        .unwrap();
    let prev_t = folo_world::image_to_neg_one_tensor(&prev_f, Device::Cpu, DType::F32).unwrap();
    let ns_e = (((output_f32(&prev_t)[0] * 10.0).round().max(0.0) as usize + 1).min(9) as f32) * 0.1;
    let eval_nf = |v: f32| {
        let mut b = vec![0.0f32; 192];
        b[..64].fill(ns_e);
        b[64..192].fill(v);
        folo_core::with_no_grad(|| {
            output_f32(
                &h6.predict_value(
                    &Tensor::cat(&[prev_t.clone(), Tensor::from_vec(b, [1, 3, 8, 8]).unwrap()], 1).unwrap(),
                )
                .unwrap(),
            )[0]
        })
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

    // Nesting & stale config error.
    let cfg_n = PlannerConfig::exhaustive(1).with_discount(1.0).with_survival_weighting(true);
    let mut pn = mk_p(precision_world(1, 0.0, vec![[0.0, 0.0]], false), cfg_n.clone());
    let mk_n = |w: f32, s: bool| {
        ValueBootstrappedScorer::new(&cv_h, 1, 1.0)
            .unwrap()
            .with_value_weight(w / v_const)
            .unwrap()
            .with_survival_weighting(s)
    };
    for (w_in, s_in, w_out, s_out) in [(2.0, false, 10.0, true), (10.0, true, 2.0, false)] {
        assert_close_f32(
            pn.plan_from_context_frames_with_scorer(
                f1,
                &[],
                &mut mk_n(w_out, s_out).with_inner(mk_n(w_in, s_in)),
            )
            .unwrap()
            .expected_return,
            7.0,
            1e-3,
            1e-4,
            "nested",
        );
    }
    let mut stale = mk_sc(&cv_h, &cfg_n);
    pn.set_config(PlannerConfig::exhaustive(1).with_discount(0.85)).unwrap();
    assert!(pn.plan_from_context_frames_with_scorer(f1, &[], &mut stale).is_err());
}

#[test]
#[cfg(target_pointer_width = "64")]
fn rgb_size_overflow_is_reported_before_reserving_latents() {
    let mut ds = build_synthetic_value_dataset();
    ds.episodes.truncate(1);
    ds.episodes[0].frames.truncate(2);
    let vae = tiny_vae_eval(4, 4, 1.0, 77);
    let size = [3 << 30; 2];
    let cfg = ValueHeadTrainConfig::new(tiny_value_cfg(4, vec![8], 16, 11, 5.0), size).with_context_len(1);
    for (err, op) in [
        (LatentEpisodeCache::build(&ds, &vae, size, 1).unwrap_err(), "LatentEpisodeCache"),
        (ValueHeadTrainer::new(cfg, &ds, Some(&vae)).err().unwrap(), "ValueHeadTrainer"),
    ] {
        assert!(
            matches!(err, folo_world::WorldError::Invalid(ref msg) if msg == &format!("{op}: RGB frame size overflow")),
            "{err}"
        );
    }
}

#[test]
fn value_head_trainer_reset_boundary_latent_cache_amp_and_cross_device() {
    let pat = |ch: usize| {
        let mut f = vec![-0.8f32; 192];
        (0..64).for_each(|px| f[ch * 64 + px] = if px % 2 == 0 { 1.0 } else { 0.4 });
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
    let mut rt = ValueHeadTrainer::from_episodes(
        ValueHeadTrainConfig::new(tiny_value_cfg(6, vec![8], 16, 11, 5.0), [8, 8])
            .with_context_len(2)
            .with_epochs(40)
            .with_batch_size(2)
            .with_td_lambda(0.9, 0.95)
            .with_lr(1e-2, ValueHeadLrSchedule::Cosine)
            .with_seed(42),
        vec![ep],
    )
    .unwrap();
    rt.train().unwrap();
    let rh = rt.into_model();
    let pv = |f: &[f32]| {
        output_f32(&rh.predict_value(&Tensor::from_vec([f, f].concat(), [1, 6, 8, 8]).unwrap()).unwrap())[0]
    };
    assert!(pv(&f1) > 2.5 && pv(&f0) < -2.5);

    let (ds, vae) = (build_synthetic_value_dataset(), tiny_vae_eval(4, 4, 1.0, 77));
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
    assert!(rep.epoch_losses.len() == 3 && rep.final_twohot_ce.is_finite());

    if let Some(dev) = gpu() {
        let gcfg = ValueHeadTrainConfig::new(tiny_value_cfg(4, vec![8], 16, 31, 6.0), [16, 16])
            .with_device(dev)
            .with_epochs(2)
            .with_batch_size(16)
            .with_amp(true)
            .with_lr(2e-3, ValueHeadLrSchedule::Constant)
            .with_seed(88);
        let gr = ValueHeadTrainer::new(gcfg, &ds, Some(&vae)).unwrap().train().unwrap();
        assert!(gr.epoch_losses.len() == 2 && gr.final_twohot_ce.is_finite());
    }
}
