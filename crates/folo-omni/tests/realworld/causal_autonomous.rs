//! Integration tests for causal prediction (`ActionPriorHead`), suffix-only current-action dropout,
//! unconditioned CFG null bypass, autonomous rollouts, `.folo` persistence, and convergence.

use folo_core::testing::{GradCheck, grad_check_with};

use crate::common::{prelude::*, set_fields, *};

#[test]
fn action_prior_head_finite_diff_grad_check_and_zero_leakage() {
    let mut rng = Rng::seed(5101);
    let gc = GradCheck { eps: 5e-3, rtol: 3e-2, atol: 3e-3, max_checks: 8, seed: 5102 };

    // 1. Discrete ActionPriorHead: zero-leakage of slot L-1 + finite-diff grad check.
    let disc_cfg = tiny_disc_cfg([32, 32], 3, 3, 5).with_memory_channels(8).with_action_prior_head(true);
    let disc_head = ActionPriorHead::new(&disc_cfg, &mut rng).unwrap();
    let (ctx_d, mem_d) = (make_synthetic_ctx(&disc_cfg, 2, &mut rng), randn([2, 8, 4, 4], 0.4, &mut rng));
    let (act_a, act_b, act_c) = (
        t_u32(&[0, 2, 4, 1, 3, 0], [2, 3]),
        t_u32(&[0, 2, 1, 1, 3, 4], [2, 3]),
        t_u32(&[3, 2, 4, 1, 3, 0], [2, 3]),
    );
    folo_core::with_no_grad(|| {
        let logits = |a: &Tensor| match disc_head.forward(&ctx_d, Some(&mem_d), Some(a)).unwrap() {
            ActionPriorOutput::Discrete { logits } => logits,
            _ => unreachable!(),
        };
        let (la, lb, lc) = (logits(&act_a), logits(&act_b), logits(&act_c));
        assert_bits_eq(&la, &lb, "disc zero-leakage");
        assert!(tensor_max_abs(&la, &lc) > 1e-6);
    });
    let w_disc = randn([2, 5], 0.5, &mut rng);
    let mut disc_in = vec![
        ctx_d.n3.clone().requires_grad_(),
        ctx_d.delta_n3.clone().requires_grad_(),
        mem_d.clone().requires_grad_(),
    ];
    disc_in.extend(disc_head.named_parameters().into_iter().map(|(_, p)| p));
    grad_check_with(
        |ins| {
            let mut c = ctx_d.clone();
            (c.n3, c.delta_n3) = (ins[0].clone(), ins[1].clone());
            let ActionPriorOutput::Discrete { logits } =
                disc_head.forward(&c, Some(&ins[2]), Some(&act_a)).map_err(|e| map_err("ap_disc", e))?
            else {
                unreachable!()
            };
            logits.mul(&w_disc)?.sum_all()
        },
        &disc_in,
        &gc,
    )
    .unwrap();

    // 2. Continuous ActionPriorHead: zero-leakage of slot L-1 + finite-diff grad check.
    let cont_cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 2, 3, cont_act(2))
        .with_memory_channels(4)
        .with_action_prior_head(true);
    let cont_head = ActionPriorHead::new(&cont_cfg, &mut rng).unwrap();
    let (ctx_c, mem_c) = (make_synthetic_ctx(&cont_cfg, 2, &mut rng), randn([2, 4, 4, 4], 0.4, &mut rng));
    let cont_a = t_f32(
        &[0.2, -0.4, 1.0, -0.1, 0.5, 1.0, 0.9, -0.9, 1.0, -0.3, 0.1, 1.0, 0.4, -0.2, 1.0, -0.8, 0.8, 1.0],
        [2, 3, 3],
    );
    let cont_b = t_f32(
        &[0.2, -0.4, 1.0, -0.1, 0.5, 1.0, -0.5, 0.3, 1.0, -0.3, 0.1, 1.0, 0.4, -0.2, 1.0, 0.7, -0.6, 1.0],
        [2, 3, 3],
    );
    folo_core::with_no_grad(|| {
        let out = |a: &Tensor| match cont_head.forward(&ctx_c, Some(&mem_c), Some(a)).unwrap() {
            ActionPriorOutput::Continuous { mean, log_std } => (mean, log_std),
            _ => unreachable!(),
        };
        let ((ma, sa), (mb, sb)) = (out(&cont_a), out(&cont_b));
        assert_pairs_bits_eq(&[(&ma, &mb, "cont mean"), (&sa, &sb, "cont std")]);
    });
    let (w_m, w_s) = (randn([2, 2], 0.5, &mut rng), randn([2, 2], 0.5, &mut rng));
    let mut cont_in = vec![
        ctx_c.n3.clone().requires_grad_(),
        mem_c.clone().requires_grad_(),
        cont_a.narrow(1, 0, 2).unwrap().contiguous().unwrap().requires_grad_(),
    ];
    cont_in.extend(cont_head.named_parameters().into_iter().map(|(_, p)| p));
    grad_check_with(
        |ins| {
            let mut c = ctx_c.clone();
            c.n3 = ins[0].clone();
            let ActionPriorOutput::Continuous { mean, log_std } =
                cont_head.forward(&c, Some(&ins[1]), Some(&ins[2])).map_err(|e| map_err("ap_cont", e))?
            else {
                unreachable!()
            };
            mean.mul(&w_m)?.sum_all()?.add(&log_std.mul(&w_s)?.sum_all()?)
        },
        &cont_in,
        &gc,
    )
    .unwrap();
}

#[test]
fn suffix_dropout_cfg_bypass_folo_io_and_autonomous_isolation() {
    // 1. Suffix-only action dropout (discrete + continuous).
    let disc_in = t_u32(&[0, 1, 2, 3, 4, 0, 2, 1, 4, 1, 3, 2], [4, 3]);
    let (mut ra, mut rb) = (Rng::seed(99), Rng::seed(99));
    assert_eq!(
        u32_vec(
            &apply_current_action_dropout(&disc_in, &disc_act(5), 4, 3, 0.0, Device::Cpu, &mut ra).unwrap()
        ),
        u32_vec(&disc_in)
    );
    assert_eq!(ra.next_u64(), rb.next_u64());
    assert_eq!(
        u32_vec(
            &apply_current_action_dropout(
                &disc_in,
                &disc_act(5),
                4,
                3,
                1.0,
                Device::Cpu,
                &mut Rng::seed(123)
            )
            .unwrap()
        ),
        vec![0, 1, 5, 3, 4, 5, 2, 1, 5, 1, 3, 5]
    );
    let cont_drop = apply_current_action_dropout(
        &t_f32(&[0.25, -0.5, 0.75, 0.1, -0.8, 0.9, -0.2, 0.6, 0.3, -0.4, 0.5, -0.7], [2, 3, 2]),
        &cont_act(2),
        2,
        3,
        1.0,
        Device::Cpu,
        &mut Rng::seed(456),
    )
    .unwrap();
    assert!(
        max_abs_diff(
            &to_cpu_f32(&cont_drop),
            &[0.25, -0.5, 1.0, 0.75, 0.1, 1.0, 0.0, 0.0, 0.0, -0.2, 0.6, 1.0, 0.3, -0.4, 1.0, 0.0, 0.0, 0.0]
        ) < 1e-6
    );

    // 2. Unconditioned CFG null bypass + .folo roundtrip & missing-sentinel rejection.
    let cfg = tiny_disc_cfg([32, 32], 3, 2, 4)
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_action_prior_head(true);
    let model = new_perturbed_model(cfg.clone(), 5201);
    model.eval();
    let (loaded, lmeta) = roundtrip_omni_bytes(&model, OdeSolver::Euler, 4, Some(disc_space(4)));
    assert!(lmeta.model.action_prior_head && loaded.action_prior.is_some());
    assert_named_tensors_close(&loaded.named_tensors(), &model.named_tensors(), 1e-7, "ap io");
    let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 4, Some(disc_space(4))).unwrap();
    let (bmd, bts) = unpack_safetensors(&write_omni_weights_to_bytes(&model, &meta, None).unwrap());
    let missing: Vec<_> = bts.iter().filter(|(n, _)| n != "action_prior.fc1.weight").cloned().collect();
    assert!(load_omni_weights_from_bytes(pack_safetensors(&bmd, &missing)).is_err());

    let frames = test_images(32, 32, &[1, 2]);
    let (sc1, sc2) = (
        SampleConfig::new(OdeSolver::Midpoint, 2),
        SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(2.0).with_cfg_rescale(0.7),
    );
    let mk_ro = |sc| {
        let mut e = OmniRolloutEngine::new(clone_w(&model), sc, 42).unwrap();
        e.reset_frames_with_actions(&frames, &[act_d(2)], Some(42)).unwrap();
        e
    };
    assert_bits_eq(
        &mk_ro(sc1).step_unconditioned().unwrap().frame,
        &mk_ro(sc2).step_unconditioned().unwrap().frame,
        "uncond cfg bypass",
    );

    // 3. TemporalDetectEngine::anticipate_autonomous isolates live state across all modes.
    let mut td = td_eng(clone_w(&model), &NmsConfig::default(), 0.5);
    let _ = (td.reset(&frames[0], 77).unwrap(), td.detect_next(&frames[1], Some(&act_d(1))).unwrap());
    let before = td.rollout_state().clone();
    for mode in [
        AutonomousForecastMode::Unconditioned,
        AutonomousForecastMode::ActionPriorGreedy,
        AutonomousForecastMode::ActionPriorSample { temperature: 0.8 },
        AutonomousForecastMode::Auto,
    ] {
        assert_eq!(td.anticipate_autonomous(2, mode).unwrap().len(), 2);
        assert_bits_eq(&td.rollout_state().context, &before.context, "ant ctx");
        assert_bits_eq(
            td.rollout_state().memory.as_ref().unwrap(),
            before.memory.as_ref().unwrap(),
            "ant mem",
        );
    }
    let mut no_ap = td_eng(new_model(tiny_disc_cfg([32, 32], 3, 2, 4), 5402), &NmsConfig::default(), 0.5);
    no_ap.reset(&frames[0], 1).unwrap();
    assert!(
        no_ap.anticipate_autonomous(2, AutonomousForecastMode::ActionPriorGreedy).is_err()
            && no_ap.anticipate_autonomous(2, AutonomousForecastMode::Auto).is_ok()
    );

    // 4. GPU ForwardPlans alternation across guided, unconditioned, and autonomous.
    let Some(dev) = gpu() else { return };
    let _lock = gpu_plan_lock();
    let gm = clone_eval_on(&model, dev, DType::F32);
    let mut g_ro = OmniRolloutEngine::new(clone_w(&gm), sc2, 91).unwrap();
    g_ro.reset_frames_with_actions(&frames, &[act_d(1)], Some(91)).unwrap();
    for st in [
        g_ro.step(&act_d(2)).unwrap(),
        g_ro.step_unconditioned().unwrap(),
        g_ro.step_autonomous(AutonomousForecastMode::Auto).unwrap().0,
        g_ro.step_unconditioned().unwrap(),
    ] {
        assert_all_finite(&st.frame, "gpu auto");
    }
}

#[test]
fn action_prior_convergence_and_autonomous_rollout() {
    let dir = TestDir::new("omni-causal-arena-conv");
    let ds = make_arena_world_ds(&dir, 4, 8, true, 5501);
    let mcfg = tiny_arena_model_cfg(2, 0).with_reward_done(true).with_action_prior_head(true);
    let tcfg = set_fields!(joint_cfg(6, 4, 5503);
        lr0 = 3e-3, weight_decay = 1e-2, self_forcing_prob = 0.5, self_forcing_action_drop_prob = 0.25,
        terminal_oversample = 4, objective.current_action_drop_prob = 0.25,
        objective.action_prior_loss_weight = 1.0, objective.det_loss_weight = 0.1,
        objective.future_feat_weight = 0.0, objective.future_det_weight = 0.0, objective.temporal_det_weight = 0.0,
    );
    let mut tr = new_world_tr(mcfg, 5502, ds, None, tcfg, None).unwrap();
    let ap_losses: Vec<f32> = (0..6u32).map(|ep| run_epoch(&mut tr, ep).train_loss.action_prior).collect();
    assert!(ap_losses.last().unwrap() < ap_losses.first().unwrap(), "{ap_losses:?}");

    let trained = clone_eval_on(tr.model(), Device::Cpu, DType::F32);
    let frames = test_images(32, 32, &[3, 4]);
    assert_eq!(
        rollout_reset(clone_w(&trained), &frames, 2, true, 77)
            .rollout_autonomous(2, AutonomousForecastMode::Auto)
            .unwrap()
            .len(),
        2
    );
    let mut bat = batched_eng(trained, 2, 2, true, 77);
    bat.reset_broadcast(&frames, &[], Some(77)).unwrap();
    assert_eq!(
        bat.rollout_batch_autonomous(2, AutonomousForecastMode::ActionPriorSample { temperature: 0.9 })
            .unwrap()
            .len(),
        2
    );
}
