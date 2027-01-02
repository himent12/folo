//! Tests for sustained-occlusion BPTT curriculum, O(1)-VRAM detached gap-carry, differentiable
//! causal temporal prior (`temporal_prior_grad`), config guards, and multi-horizon occlusion
//! persistence evaluation (`evaluate_occlusion_persistence`).

use crate::prelude::*;
use crate::{set_fields, *};

#[test]
fn temporal_prior_grad_flows_into_memory_and_future_adapter_with_zero_x1_leakage() {
    let model = new_model(
        tiny_arena_model_cfg(2, 8)
            .with_reward_done(false)
            .with_object_prior(true)
            .with_predictive_fusion(true),
        9101,
    );
    perturb_zero_inits(&model, 9102);

    let mut rng = Rng::seed(9103);
    let (x1_a, ctx, act, _) = step_inputs(2, 2, 0, &mut rng);
    let x1_b = x1_a.mul_scalar(-1.8).unwrap().add_scalar(0.45).unwrap().clamp(-1.0, 1.0).unwrap();
    let mem = randn([2, 8, 4, 4], 0.35, &mut rng);
    let boxes = tiny_boxes(&[(0, 0.45, 0.45, 0.25, 0.25), (1, 0.6, 0.55, 0.25, 0.25)]);

    let mk_obj = |temporal_prior_grad: bool, temporal_det_weight: f32| {
        OmniObjective::new(set_fields!(zero_aux_obj_cfg();
            t_zero_prob = 0.5, temporal_corrupt_prob = 1.0, context_corrupt_prob = 0.5,
            temporal_det_weight = temporal_det_weight, temporal_prior_grad = temporal_prior_grad, prior_grad_scale = 0.25,
        ))
        .unwrap()
    };
    let step = |obj: &OmniObjective, x1: &Tensor| {
        joint_step_opt(obj, &model, None, x1, &ctx, &act, Some(&boxes), Some(&mem), 9104).unwrap()
    };
    let (la, lb, ldet, lnt) = (
        step(&mk_obj(true, 0.5), &x1_a),
        step(&mk_obj(true, 0.5), &x1_b),
        step(&mk_obj(false, 0.5), &x1_a),
        step(&mk_obj(true, 0.0), &x1_a),
    );
    assert!(la.is_finite() && la.temporal_det > 0.0);

    let (pa, pb, pd) = (
        la.temporal_prior.as_ref().unwrap(),
        lb.temporal_prior.as_ref().unwrap(),
        ldet.temporal_prior.as_ref().unwrap(),
    );
    assert_fp_bits_eq(pa, pb, "temporal_prior leaked x1");
    assert_fp_bits_eq(pa, pd, "temporal_prior grad vs detached");

    let (g_on, g_off, g_nt) =
        (la.total.backward().unwrap(), ldet.total.backward().unwrap(), lnt.total.backward().unwrap());
    for name in [
        "future_adapter.proj3.conv.weight",
        "future_adapter.down4.conv.weight",
        "future_adapter.down5.conv.weight",
    ] {
        let p = find_param(&model, name);
        assert_grad_nonzero(&g_on, &p, 1e-8, name);
        assert!(g_off.get(&p).is_none() && g_nt.get(&p).is_none(), "{name}");
    }
    for mem_name in ["dynamics.mid.memory.gates_conv.weight", "dynamics.mid.memory.cand_conv.weight"] {
        let p = find_param(&model, mem_name);
        assert_grad_nonzero(&g_on, &p, 1e-8, mem_name);
        assert!(
            max_abs_diff(&to_cpu_f32(g_on.get(&p).unwrap()), &to_cpu_f32(g_off.get(&p).unwrap())) > 1e-7
                && max_abs_diff(&to_cpu_f32(g_on.get(&p).unwrap()), &to_cpu_f32(g_nt.get(&p).unwrap()))
                    > 1e-7
        );
    }

    let rect = frame_box_to_occlusion_rect(&mk_box(0, 0.5, 0.5, 0.25, 0.25), 16, 16, 1.0).unwrap();
    let ctx2 = Tensor::full([2, 6, 16, 16], 0.75);
    let slot_masks = vec![vec![true, false], vec![false, true]];
    let (px_m, did_px) =
        corrupt_span_with_fixed_rects(&ctx2, 3, &[Some(rect), Some(rect)], &slot_masks, true, -1.0).unwrap();
    let (lat_m, did_lat) =
        corrupt_span_with_fixed_rects(&ctx2, 3, &[Some(rect), None], &slot_masks, false, -1.0).unwrap();
    assert!(did_px && did_lat);
    let slice = |t: &Tensor, b, c0, c| t.narrow(0, b, 1).unwrap().narrow(1, c0, c).unwrap();
    assert_bits_eq(&slice(&px_m, 0, 3, 3), &Tensor::full([1, 3, 16, 16], 0.75), "unmasked slot");
    let l0 = to_cpu_f32(&slice(&px_m, 0, 0, 3));
    assert!(
        (l0[8 * 16 + 8] + 1.0).abs() < 1e-6
            && (l0[0] - 0.75).abs() < 1e-6
            && to_cpu_f32(&slice(&lat_m, 0, 0, 3))[8 * 16 + 8].abs() < 1e-6
    );
    assert_bits_eq(&lat_m.narrow(0, 1, 1).unwrap(), &Tensor::full([1, 6, 16, 16], 0.75), "unmasked lane");
}

#[test]
fn sustained_occlusion_config_guards_presets_and_resume_compat() {
    let legacy: OmniObjectiveConfig = serde_json::from_str("{}").unwrap();
    assert_eq!((legacy.sustained_occlusion_prob, legacy.temporal_prior_grad), (0.0, false));
    OmniObjectiveConfig::long_horizon_memory().validate().unwrap();
    let mcfg_mem = tiny_arena_model_cfg(2, 8);

    let (ds_dir, run_dir) = (TestDir::new("omni-occ-resume-ds"), TestDir::new("omni-occ-resume-run"));
    let ds = make_arena_world_ds(&ds_dir, 2, 6, true, 9201);
    let tcfg = set_fields!(joint_cfg(1, 2, 9202);
        bptt_steps = 2, objective.sustained_occlusion_prob = 0.5,
        objective.memory_gap_steps_min = 2, objective.memory_gap_steps_max = 4, objective.temporal_prior_grad = true,
    );
    new_world_tr(mcfg_mem, 9203, ds.clone(), None, tcfg.clone(), Some(&run_dir))
        .unwrap()
        .run(None, None)
        .unwrap();
    let ckpt = run_dir.join("weights/last.folo");
    let resume = |cfg| {
        OmniTrainer::resume_with_config(&ckpt, cfg, ds.clone(), None, Some(run_dir.path().to_path_buf()))
    };
    assert!(resume(set_fields!(tcfg.clone(); objective.temporal_prior_grad = false)).is_err());
    resume(tcfg).unwrap();
}

#[test]
fn gap_carry_bptt_and_occlusion_persistence_eval_smoke() {
    let ds_dir = TestDir::new("omni-occ-smoke-ds");
    let ds = make_arena_world_ds(&ds_dir, 2, 8, true, 9301);
    let model = new_model(
        tiny_arena_model_cfg(2, 8)
            .with_reward_done(false)
            .with_object_prior(true)
            .with_predictive_fusion(true),
        9302,
    );
    perturb_zero_inits(&model, 9303);
    let mem_w_before = to_cpu_f32(&find_param(&model, "dynamics.mid.memory.gates_conv.weight"));

    let tcfg = set_fields!(joint_cfg(1, 2, 9304);
        bptt_steps = 2,
        objective = set_fields!(clean_obj_cfg();
            t_zero_prob = 0.5, temporal_corrupt_prob = 1.0, temporal_det_weight = 0.25, future_det_weight = 0.25,
            sustained_occlusion_prob = 1.0, memory_gap_steps_min = 4, memory_gap_steps_max = 8, temporal_prior_grad = true,
        ),
    );
    let mut trainer = OmniTrainer::new_world(model, ds.clone(), None, tcfg, None).unwrap();
    let outcome = trainer.run_steps(2, None, None).unwrap();
    assert!(
        outcome.steps_taken == 2
            && outcome.final_train_loss.is_finite()
            && outcome.final_train_loss.temporal_det > 0.0
            && outcome.final_train_loss.future_det > 0.0
    );
    assert!(
        max_abs_diff(
            &mem_w_before,
            &to_cpu_f32(&find_param(trainer.model(), "dynamics.mid.memory.gates_conv.weight"))
        ) > 1e-7
    );

    let eval_cfg = OcclusionPersistenceConfig {
        horizons: vec![4, 16, 50],
        episodes: 1,
        seed: 9305,
        nms: NmsConfig::val(),
    };
    let rep1 = evaluate_occlusion_persistence(trainer.model(), ds.as_ref(), &eval_cfg).unwrap();
    assert_eq!(rep1, evaluate_occlusion_persistence(trainer.model(), ds.as_ref(), &eval_cfg).unwrap());
    assert_eq!(
        (rep1.episodes_evaluated, rep1.horizons.iter().map(|h| h.gap_frames).collect::<Vec<_>>()),
        (1, vec![4, 16, 50])
    );
    assert!(rep1.horizons.iter().all(|h| (0.0..=1.0).contains(&h.in_occlusion_recall)
        && (0.0..=1.0).contains(&h.reappearance_recall)
        && h.memory_snr.is_finite()
        && h.memory_snr >= 0.0));
    assert!(rep1.horizons[0].memory_snr > 0.0);

    let stateless =
        new_model(tiny_arena_model_cfg(2, 0).with_reward_done(false).with_predictive_fusion(true), 9306);
    let rep_sl = evaluate_occlusion_persistence(
        &stateless,
        ds.as_ref(),
        &OcclusionPersistenceConfig { horizons: vec![4], seed: 9307, ..eval_cfg.clone() },
    )
    .unwrap();
    assert_eq!((rep_sl.horizons.len(), rep_sl.horizons[0].memory_snr), (1, 0.0));

    let bad_cls = new_model(
        tiny_arena_model_cfg(2, 0)
            .with_reward_done(false)
            .with_class_names(["wrong_a", "wrong_b", "wrong_c", "wrong_d"].map(Into::into).into()),
        9308,
    );
    assert!(evaluate_occlusion_persistence(&bad_cls, ds.as_ref(), &eval_cfg).is_err());
}
