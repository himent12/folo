//! Tests for sustained-occlusion BPTT curriculum, O(1)-VRAM detached gap-carry, differentiable
//! causal temporal prior (`temporal_prior_grad`), config guards, and multi-horizon occlusion
//! persistence evaluation (`evaluate_occlusion_persistence`).

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_omni::{
    OcclusionPersistenceConfig, OmniObjective, OmniObjectiveConfig, OmniTrainConfig, OmniTrainer,
    corrupt_span_with_fixed_rects, evaluate_occlusion_persistence, frame_box_to_occlusion_rect,
};
use folo_test_support::TestDir;
use folo_vision::nms::NmsConfig;

use crate::common::{assert_bits_eq, max_abs_diff, to_cpu_f32};
use crate::{
    assert_grad_nonzero, find_param, joint_cfg, joint_step_opt, make_arena_world_ds, mk_box, new_model,
    new_world_tr, perturb_zero_inits, tiny_arena_model_cfg,
};

#[test]
fn temporal_prior_grad_flows_into_memory_and_future_adapter_with_zero_x1_leakage() {
    let mcfg = tiny_arena_model_cfg(2, 8)
        .with_reward_done(false)
        .with_object_prior(true)
        .with_predictive_fusion(true);
    let model = new_model(mcfg, 9101);
    perturb_zero_inits(&model, 9102);

    let mut rng = Rng::seed(9103);
    let x1_a = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let x1_b = x1_a.mul_scalar(-1.8).unwrap().add_scalar(0.45).unwrap().clamp(-1.0, 1.0).unwrap();
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng).clamp(-1.0, 1.0).unwrap();
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
    let mem = Tensor::randn([2, 8, 4, 4], 0.0, 0.35, &mut rng);
    let boxes = vec![vec![mk_box(0, 0.45, 0.45, 0.25, 0.25)], vec![mk_box(1, 0.6, 0.55, 0.25, 0.25)]];

    let mk_obj = |temporal_prior_grad: bool, temporal_det_weight: f32| {
        OmniObjective::new(OmniObjectiveConfig {
            t_zero_prob: 0.5,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            det_loss_weight: 0.0,
            future_feat_weight: 0.0,
            future_det_weight: 0.0,
            temporal_corrupt_prob: 1.0,
            context_corrupt_prob: 0.5,
            temporal_det_weight,
            temporal_prior_grad,
            prior_grad_scale: 0.25,
            ..OmniObjectiveConfig::default()
        })
        .unwrap()
    };

    let obj_grad = mk_obj(true, 0.5);
    let obj_detached = mk_obj(false, 0.5);
    let obj_no_temp = mk_obj(true, 0.0);

    let loss_a =
        joint_step_opt(&obj_grad, &model, None, &x1_a, &ctx, &act, Some(&boxes), Some(&mem), 9104).unwrap();
    let loss_b =
        joint_step_opt(&obj_grad, &model, None, &x1_b, &ctx, &act, Some(&boxes), Some(&mem), 9104).unwrap();
    let loss_det =
        joint_step_opt(&obj_detached, &model, None, &x1_a, &ctx, &act, Some(&boxes), Some(&mem), 9104)
            .unwrap();
    let loss_nt =
        joint_step_opt(&obj_no_temp, &model, None, &x1_a, &ctx, &act, Some(&boxes), Some(&mem), 9104)
            .unwrap();

    assert!(loss_a.is_finite() && loss_a.temporal_det > 0.0);

    // 1. Zero x1 leakage & exact forward bit-identity vs detached temporal prior.
    let (pa, pb, pd) = (
        loss_a.temporal_prior.as_ref().unwrap(),
        loss_b.temporal_prior.as_ref().unwrap(),
        loss_det.temporal_prior.as_ref().unwrap(),
    );
    for (ta, tb, td, lbl) in
        [(&pa.f3, &pb.f3, &pd.f3, "f3"), (&pa.f4, &pb.f4, &pd.f4, "f4"), (&pa.f5, &pb.f5, &pd.f5, "f5")]
    {
        assert_bits_eq(ta, tb, &format!("temporal_prior.{lbl} leaked x1"));
        assert_bits_eq(ta, td, &format!("temporal_prior.{lbl} grad vs detached forward mismatch"));
    }

    // 2. Gradient-flow proof: solely from `temporal_det_loss`, non-zero finite gradients reach
    //    `dynamics.mid.memory.gates_conv.weight` and `future_adapter.*`.
    let g_on = loss_a.total.backward().unwrap();
    let g_off = loss_det.total.backward().unwrap();
    let g_nt = loss_nt.total.backward().unwrap();

    for name in [
        "future_adapter.proj3.conv.weight",
        "future_adapter.down4.conv.weight",
        "future_adapter.down5.conv.weight",
    ] {
        let p = find_param(&model, name);
        assert_grad_nonzero(&g_on, &p, 1e-8, name);
        assert!(g_off.get(&p).is_none(), "`{name}` must get zero grad when temporal_prior_grad = false");
        assert!(g_nt.get(&p).is_none(), "`{name}` must get zero grad when temporal_det_weight = 0.0");
    }

    for mem_name in ["dynamics.mid.memory.gates_conv.weight", "dynamics.mid.memory.cand_conv.weight"] {
        let p = find_param(&model, mem_name);
        assert_grad_nonzero(&g_on, &p, 1e-8, mem_name);
        let diff_vs_det =
            max_abs_diff(&to_cpu_f32(g_on.get(&p).unwrap()), &to_cpu_f32(g_off.get(&p).unwrap()));
        let diff_vs_nt = max_abs_diff(&to_cpu_f32(g_on.get(&p).unwrap()), &to_cpu_f32(g_nt.get(&p).unwrap()));
        assert!(
            diff_vs_det > 1e-7 && diff_vs_nt > 1e-7,
            "`{mem_name}` did not receive gradient contribution from temporal_det_loss (diff_vs_det={diff_vs_det}, diff_vs_nt={diff_vs_nt})"
        );
    }

    // 3. Deterministic `corrupt_span_with_fixed_rects` across pixel (-1.0 / 0.0) & latent (0.0) spaces.
    let rect = frame_box_to_occlusion_rect(&mk_box(0, 0.5, 0.5, 0.25, 0.25), 16, 16, 1.0).unwrap();
    let ctx2 = Tensor::full([2, 6, 16, 16], 0.75);
    let slot_masks = vec![vec![true, false], vec![false, true]];
    let (px_m, did_px) =
        corrupt_span_with_fixed_rects(&ctx2, 3, &[Some(rect), Some(rect)], &slot_masks, true, -1.0).unwrap();
    assert!(did_px);
    let (lat_m, did_lat) =
        corrupt_span_with_fixed_rects(&ctx2, 3, &[Some(rect), None], &slot_masks, false, -1.0).unwrap();
    assert!(did_lat);
    // Lane 0 slot 1 is unmasked in `px_m`, while slot 0 inside rect is -1.0.
    assert_bits_eq(
        &px_m.narrow(0, 0, 1).unwrap().narrow(1, 3, 3).unwrap(),
        &Tensor::full([1, 3, 16, 16], 0.75),
        "unmasked slot preserved",
    );
    let l0_s0 = to_cpu_f32(&px_m.narrow(0, 0, 1).unwrap().narrow(1, 0, 3).unwrap());
    assert!((l0_s0[8 * 16 + 8] + 1.0).abs() < 1e-6);
    assert!((l0_s0[0] - 0.75).abs() < 1e-6);
    // Latent space always fills 0.0 regardless of pixel_fill, and lane 1 (`None`) is untouched.
    let lat_l0_s0 = to_cpu_f32(&lat_m.narrow(0, 0, 1).unwrap().narrow(1, 0, 3).unwrap());
    assert!(lat_l0_s0[8 * 16 + 8].abs() < 1e-6);
    assert_bits_eq(
        &lat_m.narrow(0, 1, 1).unwrap(),
        &Tensor::full([1, 6, 16, 16], 0.75),
        "unmasked lane preserved",
    );
}

#[test]
fn sustained_occlusion_config_guards_presets_and_resume_compat() {
    let legacy: OmniObjectiveConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(legacy.sustained_occlusion_prob, 0.0);
    assert_eq!(legacy.memory_gap_steps_min, 0);
    assert_eq!(legacy.memory_gap_steps_max, 0);
    assert!(!legacy.temporal_prior_grad);

    let lhm = OmniObjectiveConfig::long_horizon_memory();
    lhm.validate().unwrap();
    assert!((lhm.sustained_occlusion_prob - 0.50).abs() < 1e-6);
    assert_eq!((lhm.memory_gap_steps_min, lhm.memory_gap_steps_max), (16, 64));
    assert!(lhm.temporal_prior_grad);

    for bad_obj in [
        OmniObjectiveConfig { sustained_occlusion_prob: -0.1, ..legacy.clone() },
        OmniObjectiveConfig { sustained_occlusion_prob: 1.1, ..legacy.clone() },
        OmniObjectiveConfig { sustained_occlusion_prob: f32::NAN, ..legacy.clone() },
        OmniObjectiveConfig { memory_gap_steps_min: 10, memory_gap_steps_max: 4, ..legacy.clone() },
        OmniObjectiveConfig { memory_gap_steps_min: 0, memory_gap_steps_max: 513, ..legacy.clone() },
    ] {
        assert!(bad_obj.validate().is_err());
    }

    let mcfg_mem = tiny_arena_model_cfg(2, 8);
    let mcfg_nomem = tiny_arena_model_cfg(2, 0);
    let base = OmniTrainConfig::default();

    // Reject sustained_occlusion_prob > 0 or memory_gap_steps_max > 0 when bptt_steps == 1 or memory_channels == 0.
    let occ_obj = OmniObjectiveConfig { sustained_occlusion_prob: 0.5, ..legacy.clone() };
    let gap_obj = OmniObjectiveConfig { memory_gap_steps_min: 4, memory_gap_steps_max: 8, ..legacy };
    for obj in [occ_obj, gap_obj] {
        assert!(
            OmniTrainConfig { bptt_steps: 1, objective: obj.clone(), ..base.clone() }
                .validate(&mcfg_mem)
                .is_err()
        );
        assert!(
            OmniTrainConfig { bptt_steps: 2, objective: obj.clone(), ..base.clone() }
                .validate(&mcfg_nomem)
                .is_err()
        );
        OmniTrainConfig { bptt_steps: 2, objective: obj, ..base.clone() }.validate(&mcfg_mem).unwrap();
    }

    // Resume compatibility rejects mismatched sustained_occlusion_prob / temporal_prior_grad / gap steps.
    let ds_dir = TestDir::new("omni-occ-resume-ds");
    let run_dir = TestDir::new("omni-occ-resume-run");
    let ds = make_arena_world_ds(&ds_dir, 2, 6, true, 9201);
    let mut tcfg = joint_cfg(1, 2, 9202);
    tcfg.bptt_steps = 2;
    tcfg.objective.sustained_occlusion_prob = 0.5;
    tcfg.objective.memory_gap_steps_min = 2;
    tcfg.objective.memory_gap_steps_max = 4;
    tcfg.objective.temporal_prior_grad = true;
    let mut tr = new_world_tr(mcfg_mem, 9203, ds.clone(), None, tcfg.clone(), Some(&run_dir)).unwrap();
    tr.run(None, None).unwrap();
    let ckpt = run_dir.path().join("weights").join("last.folo");

    let mut bad_prob = tcfg.clone();
    bad_prob.objective.sustained_occlusion_prob = 0.25;
    assert!(
        OmniTrainer::resume_with_config(
            &ckpt,
            bad_prob,
            ds.clone(),
            None,
            Some(run_dir.path().to_path_buf())
        )
        .is_err()
    );
    let mut bad_grad = tcfg.clone();
    bad_grad.objective.temporal_prior_grad = false;
    assert!(
        OmniTrainer::resume_with_config(
            &ckpt,
            bad_grad,
            ds.clone(),
            None,
            Some(run_dir.path().to_path_buf())
        )
        .is_err()
    );
    let mut bad_gap = tcfg.clone();
    bad_gap.objective.memory_gap_steps_max = 8;
    assert!(
        OmniTrainer::resume_with_config(&ckpt, bad_gap, ds.clone(), None, Some(run_dir.path().to_path_buf()))
            .is_err()
    );
    OmniTrainer::resume_with_config(&ckpt, tcfg, ds, None, Some(run_dir.path().to_path_buf())).unwrap();
}

#[test]
fn gap_carry_bptt_and_occlusion_persistence_eval_smoke() {
    let ds_dir = TestDir::new("omni-occ-smoke-ds");
    let ds = make_arena_world_ds(&ds_dir, 2, 8, true, 9301);

    let mcfg = tiny_arena_model_cfg(2, 8)
        .with_reward_done(false)
        .with_object_prior(true)
        .with_predictive_fusion(true);
    let model = new_model(mcfg, 9302);
    perturb_zero_inits(&model, 9303);
    let mem_w_before = to_cpu_f32(&find_param(&model, "dynamics.mid.memory.gates_conv.weight"));

    let mut tcfg = joint_cfg(1, 2, 9304);
    tcfg.bptt_steps = 2;
    tcfg.objective = OmniObjectiveConfig {
        t_zero_prob: 0.5,
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        temporal_corrupt_prob: 1.0,
        temporal_det_weight: 0.25,
        future_det_weight: 0.25,
        sustained_occlusion_prob: 1.0,
        memory_gap_steps_min: 4,
        memory_gap_steps_max: 8,
        temporal_prior_grad: true,
        ..OmniObjectiveConfig::default()
    };

    let mut trainer = OmniTrainer::new_world(model, ds.clone(), None, tcfg, None).unwrap();
    let outcome = trainer.run_steps(2, None, None).unwrap();
    assert_eq!(outcome.steps_taken, 2);
    assert!(outcome.final_train_loss.is_finite());
    assert!(outcome.final_train_loss.temporal_det > 0.0 && outcome.final_train_loss.future_det > 0.0);

    let mem_w_after = to_cpu_f32(&find_param(trainer.model(), "dynamics.mid.memory.gates_conv.weight"));
    assert!(
        max_abs_diff(&mem_w_before, &mem_w_after) > 1e-7,
        "SpatialMemoryCell weights must update during gap-carry BPTT"
    );

    let eval_cfg = OcclusionPersistenceConfig {
        horizons: vec![4, 16, 50],
        episodes: 1,
        seed: 9305,
        nms: NmsConfig::val(),
    };
    let rep1 = evaluate_occlusion_persistence(trainer.model(), ds.as_ref(), &eval_cfg).unwrap();
    let rep2 = evaluate_occlusion_persistence(trainer.model(), ds.as_ref(), &eval_cfg).unwrap();
    assert_eq!(rep1, rep2, "evaluate_occlusion_persistence must be deterministic");
    assert_eq!(rep1.episodes_evaluated, 1);
    assert_eq!(rep1.horizons.iter().map(|h| h.gap_frames).collect::<Vec<_>>(), vec![4, 16, 50]);
    for h in &rep1.horizons {
        assert!(h.in_occlusion_recall.is_finite() && (0.0..=1.0).contains(&h.in_occlusion_recall));
        assert!(h.reappearance_recall.is_finite() && (0.0..=1.0).contains(&h.reappearance_recall));
        assert!(h.memory_snr.is_finite() && h.memory_snr >= 0.0);
    }
    assert!(
        rep1.horizons[0].memory_snr > 0.0,
        "stateful model must have strictly positive counterfactual slow-memory SNR at gap=4, got {}",
        rep1.horizons[0].memory_snr
    );

    // Stateless model reports exact 0.0 memory_snr while still completing cleanly.
    let stateless =
        new_model(tiny_arena_model_cfg(2, 0).with_reward_done(false).with_predictive_fusion(true), 9306);
    let rep_stateless = evaluate_occlusion_persistence(
        &stateless,
        ds.as_ref(),
        &OcclusionPersistenceConfig { horizons: vec![4], episodes: 1, seed: 9307, nms: NmsConfig::val() },
    )
    .unwrap();
    assert_eq!(rep_stateless.horizons.len(), 1);
    assert_eq!(rep_stateless.horizons[0].memory_snr, 0.0);

    // Mismatched class_names must be rejected via `validate_dataset_classes`.
    let bad_cls_cfg = tiny_arena_model_cfg(2, 0).with_reward_done(false).with_class_names(vec![
        "wrong_a".into(),
        "wrong_b".into(),
        "wrong_c".into(),
        "wrong_d".into(),
    ]);
    let bad_cls_model = new_model(bad_cls_cfg, 9308);
    assert!(
        evaluate_occlusion_persistence(&bad_cls_model, ds.as_ref(), &eval_cfg).is_err(),
        "mismatched dataset class_names must fail evaluate_occlusion_persistence"
    );
}
