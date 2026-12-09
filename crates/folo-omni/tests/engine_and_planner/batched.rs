//! Tests for `BatchedOmniRolloutEngine`: exact CPU & GPU parity vs `B` independent
//! `OmniRolloutEngine` streams (`Shared` CRN & `Independent` noise), `select_branches`,
//! `step_batch_latents`, `decode_branch_detections`, `LatentOmniModel`, and GPU `ForwardPlans` replays.

use folo_core::Tensor;
use folo_data::world::Action;
use folo_nn::Module;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{BatchedNoiseMode, OdeSolver, SampleConfig, WorldActionConfig};

use folo_omni::{BatchedOmniRolloutEngine, FuturePyramid, OmniRolloutEngine};

use super::{assert_close, gpu, make_test_image, make_tiny_latent_model, make_tiny_model};

#[test]
fn batched_omni_cpu_parity_shared_crn_independent_select_and_latent() {
    const B: usize = 4;
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 501);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.5);
    let frames = [make_test_image(32, 32, 7), make_test_image(32, 32, 8)];
    let ctx_actions = [Action::Discrete(1)];

    // 1. Exact parity in `BatchedNoiseMode::Shared` (CRN) vs B independent `OmniRolloutEngine` streams.
    let mut singles: Vec<_> = (0..B)
        .map(|_| {
            let mut e = OmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, 888).unwrap();
            e.reset_frames_with_actions(&frames, &ctx_actions, Some(888)).unwrap();
            e
        })
        .collect();

    let mut batched =
        BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, B, 888).unwrap();
    assert_eq!(batched.noise_mode(), BatchedNoiseMode::Shared);
    batched.reset_broadcast(&frames, &ctx_actions, Some(888)).unwrap();

    let step_actions = [
        [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)],
        [Action::Discrete(3), Action::Discrete(0), Action::Discrete(1), Action::Discrete(2)],
    ];
    let nms = NmsConfig { conf: 0.05, ..NmsConfig::default() };

    for (t, acts) in step_actions.iter().enumerate() {
        let bs = if t == 0 {
            batched.step_batch(acts).unwrap()
        } else {
            batched.step_batch_latents(acts).unwrap()
        };
        let b_rewards = bs.rewards().unwrap().unwrap();
        let b_done_probs = bs.done_probs().unwrap().unwrap();
        let b_dones = bs.dones().unwrap().unwrap();
        let b_dets = batched
            .decode_branch_detections(bs.future_pyramid.as_ref().unwrap(), &nms, DEFAULT_IOU_FUSION_ALPHA)
            .unwrap();
        assert_eq!(b_dets.len(), B);

        if t == 0 {
            assert!(bs.frames.is_some());
            assert_eq!(bs.frame_images().unwrap().len(), B);
        } else {
            assert!(bs.frames.is_none());
        }

        for branch in 0..B {
            let ss = singles[branch].step(&acts[branch]).unwrap();
            let raw_b = bs.raw_latents.narrow(0, branch, 1).unwrap();
            assert_close(&raw_b, &ss.raw_latent, 1e-4, 1e-4, &format!("t={t} branch={branch} raw_latent"));
            if let Some(ref bf) = bs.frames {
                assert_close(&bf.narrow(0, branch, 1).unwrap(), &ss.frame, 1e-4, 1e-4, "batched frame");
            }
            assert!((b_rewards[branch] - ss.reward().unwrap().unwrap()).abs() < 1e-4);
            assert!((b_done_probs[branch] - ss.done_prob().unwrap().unwrap()).abs() < 1e-4);
            assert_eq!(b_dones[branch], ss.done().unwrap().unwrap());
            let fp_b = bs.future_pyramid.as_ref().unwrap();
            let fp_s = ss.future_pyramid.as_ref().unwrap();
            assert_close(&fp_b.f3.narrow(0, branch, 1).unwrap(), &fp_s.f3, 1e-4, 1e-4, "future f3");
            let s_dets = ss
                .anticipated_detections(singles[branch].omni_model(), &nms, DEFAULT_IOU_FUSION_ALPHA)
                .unwrap();
            assert_eq!(b_dets[branch].len(), s_dets.len());
        }
    }

    // 2. `select_branches`: gather [2, 0, 2, 1] and verify each slot matches its source branch.
    let pre = batched.fork_state();
    batched.select_branches(&[2, 0, 2, 1]).unwrap();
    for (dst, &src) in [2usize, 0, 2, 1].iter().enumerate() {
        assert_close(
            &batched.state().context.narrow(0, dst, 1).unwrap(),
            &pre.context.narrow(0, src, 1).unwrap(),
            0.0,
            0.0,
            "select_branches context",
        );
        assert_close(
            &batched.state().memory.as_ref().unwrap().narrow(0, dst, 1).unwrap(),
            &pre.memory.as_ref().unwrap().narrow(0, src, 1).unwrap(),
            0.0,
            0.0,
            "select_branches memory",
        );
        assert_close(
            &batched.state().last_future.as_ref().unwrap().f3.narrow(0, dst, 1).unwrap(),
            &pre.last_future.as_ref().unwrap().f3.narrow(0, src, 1).unwrap(),
            0.0,
            0.0,
            "select_branches last_future.f3",
        );
    }

    // 3. `reset_from_rollout_state` + `BatchedNoiseMode::Independent`: identical actions get distinct draws.
    let single_snap = singles[0].fork_state();
    batched.reset_from_rollout_state(&single_snap).unwrap();
    batched.set_noise_mode(BatchedNoiseMode::Independent);
    let same_acts = vec![Action::Discrete(1); B];
    let ind_step = batched.step_batch_latents(&same_acts).unwrap();
    let r0 = ind_step.raw_latents.narrow(0, 0, 1).unwrap().to_vec::<f32>().unwrap();
    let r1 = ind_step.raw_latents.narrow(0, 1, 1).unwrap().to_vec::<f32>().unwrap();
    assert!(
        r0.iter().zip(&r1).any(|(a, b)| (a - b).abs() > 1e-4),
        "Independent noise mode must produce distinct noise draws across branches"
    );

    // 4. LatentOmniModel batched latents + lazy decode_latents.
    let latent = make_tiny_latent_model(509);
    let mut lat_batched =
        BatchedOmniRolloutEngine::new(latent, SampleConfig::new(OdeSolver::Euler, 1), 2, 33).unwrap();
    let lat_frames = [make_test_image(128, 128, 3), make_test_image(128, 128, 4)];
    lat_batched.reset_broadcast(&lat_frames, &[], Some(33)).unwrap();
    let lstep = lat_batched.step_batch_latents(&[Action::Discrete(0), Action::Discrete(2)]).unwrap();
    assert!(lstep.frames.is_none());
    assert_eq!(lstep.raw_latents.dims(), [2, 4, 32, 32]);
    let decoded = lat_batched.decode_latents(&lstep.raw_latents.narrow(0, 1, 1).unwrap()).unwrap();
    assert_eq!(decoded.dims(), [1, 3, 128, 128]);

    // 5. Upfront validation in `reset_tensor_broadcast` and `decode_active_branch_detections`.
    assert!(batched.reset_tensor_broadcast(Tensor::zeros([6, 32, 32]), None).is_err());
    assert!(batched.reset_tensor_broadcast(Tensor::zeros([2, 6, 32, 32]), None).is_err());
    assert!(batched.reset_tensor_broadcast(Tensor::zeros([1, 3, 32, 32]), None).is_err());
    let bad_fp = FuturePyramid {
        f3: Tensor::zeros([4, 4, 4]),
        f4: Tensor::zeros([1, 4, 2, 2]),
        f5: Tensor::zeros([1, 4, 1, 1]),
    };
    assert!(
        batched.decode_active_branch_detections(&bad_fp, 0, &nms, DEFAULT_IOU_FUSION_ALPHA).is_err(),
        "malformed 3-D f3 must be rejected even when active_branches == 0"
    );
}

#[test]
fn gpu_batched_omni_parity_and_plan_replays() {
    let Some(dev) = gpu() else { return };
    let _gpu_guard = crate::gpu_plan_lock();
    const B: usize = 4;
    let cpu_model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 601);
    let mut gpu_model = cpu_model.clone_weights().unwrap();
    gpu_model.to_device(dev).unwrap();
    gpu_model.eval();

    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 2);
    let mut cpu_eng = BatchedOmniRolloutEngine::new(cpu_model, sample_cfg, B, 909).unwrap();
    let mut gpu_eng = BatchedOmniRolloutEngine::new(gpu_model, sample_cfg, B, 909).unwrap();

    let frames = [make_test_image(32, 32, 11), make_test_image(32, 32, 12)];
    cpu_eng.reset_broadcast(&frames, &[], Some(909)).unwrap();
    gpu_eng.reset_broadcast(&frames, &[], Some(909)).unwrap();

    let seq = [
        [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)],
        [Action::Discrete(2), Action::Discrete(3), Action::Discrete(0), Action::Discrete(1)],
        [Action::Discrete(1), Action::Discrete(0), Action::Discrete(3), Action::Discrete(2)],
        [Action::Discrete(3), Action::Discrete(2), Action::Discrete(1), Action::Discrete(0)],
    ];

    for (t, acts) in seq.iter().enumerate() {
        let sc = cpu_eng.step_batch_latents(acts).unwrap();
        let sg = gpu_eng.step_batch_latents(acts).unwrap();
        assert_close(&sg.raw_latents, &sc.raw_latents, 6e-3, 6e-3, &format!("gpu batched step {t} latents"));
        assert_close(
            &sg.future_pyramid.as_ref().unwrap().f3,
            &sc.future_pyramid.as_ref().unwrap().f3,
            6e-3,
            6e-3,
            &format!("gpu batched step {t} f3"),
        );
        let rc = sc.rewards().unwrap().unwrap();
        let rg = sg.rewards().unwrap().unwrap();
        for b in 0..B {
            assert!((rg[b] - rc[b]).abs() < 2e-2, "t={t} b={b} reward mismatch gpu={} cpu={}", rg[b], rc[b]);
        }
    }

    // ForwardPlans warms up on step 0, records on step 1, and replays 100% on steps 2 & 3!
    assert_eq!(
        gpu_eng.plan_replays(),
        2,
        "expected 100% ForwardPlans replays on GPU BatchedOmniRolloutEngine (2 of 2 post-record), refusal={:?}",
        gpu_eng.plan_refusal()
    );

    // On-device `select_branches` also keeps GPU vs CPU parity intact and replays on the next step!
    cpu_eng.select_branches(&[3, 1, 0, 3]).unwrap();
    gpu_eng.select_branches(&[3, 1, 0, 3]).unwrap();
    assert_close(&gpu_eng.state().context, &cpu_eng.state().context, 6e-3, 6e-3, "gpu select_branches ctx");
    let sc_post = cpu_eng.step_batch_latents(&seq[0]).unwrap();
    let sg_post = gpu_eng.step_batch_latents(&seq[0]).unwrap();
    assert_close(&sg_post.raw_latents, &sc_post.raw_latents, 8e-3, 8e-3, "gpu post-select step");
    assert_eq!(gpu_eng.plan_replays(), 3);
}
