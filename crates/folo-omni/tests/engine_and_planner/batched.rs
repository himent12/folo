//! Tests for `BatchedOmniRolloutEngine`: CPU & GPU parity vs independent streams, CRN &
//! `Independent` noise, `select_branches`, `step_batch_latents`, `decode_branch_detections`,
//! `LatentOmniModel`, validation, and GPU `ForwardPlans` replays.

use folo_core::{DType, Tensor};
use folo_data::world::Action;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{BatchedNoiseMode, OdeSolver, SampleConfig, WorldActionConfig};

use folo_omni::{BatchedOmniRolloutEngine, FuturePyramid, OmniRolloutEngine};

use super::{
    assert_close, clone_eval_on, gpu, gpu_plan_lock, make_test_image, make_tiny_latent_model, make_tiny_model,
};

#[test]
fn batched_omni_cpu_parity_shared_crn_independent_select_and_latent() {
    const B: usize = 4;
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 501);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.5);
    let frames = [make_test_image(32, 32, 7), make_test_image(32, 32, 8)];
    let ctx_actions = [Action::Discrete(1)];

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
        let (b_rew, b_dp, b_done) =
            (bs.rewards().unwrap().unwrap(), bs.done_probs().unwrap().unwrap(), bs.dones().unwrap().unwrap());
        let b_dets = batched
            .decode_branch_detections(bs.future_pyramid.as_ref().unwrap(), &nms, DEFAULT_IOU_FUSION_ALPHA)
            .unwrap();
        assert_eq!(b_dets.len(), B);
        if t == 0 {
            assert_eq!(bs.frame_images().unwrap().len(), B);
        } else {
            assert!(bs.frames.is_none());
        }

        for br in 0..B {
            let ss = singles[br].step(&acts[br]).unwrap();
            assert_close(&bs.raw_latents.narrow(0, br, 1).unwrap(), &ss.raw_latent, 1e-4, 1e-4, "raw_latent");
            if let Some(ref bf) = bs.frames {
                assert_close(&bf.narrow(0, br, 1).unwrap(), &ss.frame, 1e-4, 1e-4, "frame");
            }
            assert!((b_rew[br] - ss.reward().unwrap().unwrap()).abs() < 1e-4);
            assert!((b_dp[br] - ss.done_prob().unwrap().unwrap()).abs() < 1e-4);
            assert_eq!(b_done[br], ss.done().unwrap().unwrap());
            assert_close(
                &bs.future_pyramid.as_ref().unwrap().f3.narrow(0, br, 1).unwrap(),
                &ss.future_pyramid.as_ref().unwrap().f3,
                1e-4,
                1e-4,
                "f3",
            );
            assert_eq!(
                b_dets[br].len(),
                ss.anticipated_detections(singles[br].omni_model(), &nms, DEFAULT_IOU_FUSION_ALPHA)
                    .unwrap()
                    .len()
            );
        }
    }

    // select_branches gather
    let pre = batched.fork_state();
    batched.select_branches(&[2, 0, 2, 1]).unwrap();
    for (dst, &src) in [2usize, 0, 2, 1].iter().enumerate() {
        assert_close(
            &batched.state().context.narrow(0, dst, 1).unwrap(),
            &pre.context.narrow(0, src, 1).unwrap(),
            0.0,
            0.0,
            "sel ctx",
        );
        assert_close(
            &batched.state().memory.as_ref().unwrap().narrow(0, dst, 1).unwrap(),
            &pre.memory.as_ref().unwrap().narrow(0, src, 1).unwrap(),
            0.0,
            0.0,
            "sel mem",
        );
        assert_close(
            &batched.state().last_future.as_ref().unwrap().f3.narrow(0, dst, 1).unwrap(),
            &pre.last_future.as_ref().unwrap().f3.narrow(0, src, 1).unwrap(),
            0.0,
            0.0,
            "sel f3",
        );
    }

    // Independent noise draws diverge
    batched.reset_from_rollout_state(&singles[0].fork_state()).unwrap();
    batched.set_noise_mode(BatchedNoiseMode::Independent);
    let ind = batched.step_batch_latents(&vec![Action::Discrete(1); B]).unwrap();
    let r0 = ind.raw_latents.narrow(0, 0, 1).unwrap().to_vec::<f32>().unwrap();
    let r1 = ind.raw_latents.narrow(0, 1, 1).unwrap().to_vec::<f32>().unwrap();
    assert!(r0.iter().zip(&r1).any(|(a, b)| (a - b).abs() > 1e-4));

    // LatentOmniModel batched + lazy decode_latents
    let mut lat_bat = BatchedOmniRolloutEngine::new(
        make_tiny_latent_model(509),
        SampleConfig::new(OdeSolver::Euler, 1),
        2,
        33,
    )
    .unwrap();
    lat_bat
        .reset_broadcast(&[make_test_image(128, 128, 3), make_test_image(128, 128, 4)], &[], Some(33))
        .unwrap();
    let lstep = lat_bat.step_batch_latents(&[Action::Discrete(0), Action::Discrete(2)]).unwrap();
    assert!(lstep.frames.is_none() && lstep.raw_latents.dims() == [2, 4, 32, 32]);
    assert_eq!(
        lat_bat.decode_latents(&lstep.raw_latents.narrow(0, 1, 1).unwrap()).unwrap().dims(),
        [1, 3, 128, 128]
    );

    // Upfront validation
    for bad in [Tensor::zeros([6, 32, 32]), Tensor::zeros([2, 6, 32, 32]), Tensor::zeros([1, 3, 32, 32])] {
        assert!(batched.reset_tensor_broadcast(bad, None).is_err());
    }
    let bad_fp = FuturePyramid {
        f3: Tensor::zeros([4, 4, 4]),
        f4: Tensor::zeros([1, 4, 2, 2]),
        f5: Tensor::zeros([1, 4, 1, 1]),
    };
    assert!(batched.decode_active_branch_detections(&bad_fp, 0, &nms, DEFAULT_IOU_FUSION_ALPHA).is_err());
}

#[test]
fn gpu_batched_omni_parity_and_plan_replays() {
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    const B: usize = 4;
    let cpu_model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 601);
    let gpu_model = clone_eval_on(&cpu_model, dev, DType::F32);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 2);
    let (mut cpu_eng, mut gpu_eng) = (
        BatchedOmniRolloutEngine::new(cpu_model, sample_cfg, B, 909).unwrap(),
        BatchedOmniRolloutEngine::new(gpu_model, sample_cfg, B, 909).unwrap(),
    );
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
        let (sc, sg) = (cpu_eng.step_batch_latents(acts).unwrap(), gpu_eng.step_batch_latents(acts).unwrap());
        assert_close(&sg.raw_latents, &sc.raw_latents, 6e-3, 6e-3, &format!("bat step {t} latents"));
        assert_close(
            &sg.future_pyramid.as_ref().unwrap().f3,
            &sc.future_pyramid.as_ref().unwrap().f3,
            6e-3,
            6e-3,
            "f3",
        );
        for (rg, rc) in sg.rewards().unwrap().unwrap().iter().zip(sc.rewards().unwrap().unwrap()) {
            assert!((rg - rc).abs() < 2e-2);
        }
    }
    assert_eq!(gpu_eng.plan_replays(), 2, "refusal={:?}", gpu_eng.plan_refusal());

    cpu_eng.select_branches(&[3, 1, 0, 3]).unwrap();
    gpu_eng.select_branches(&[3, 1, 0, 3]).unwrap();
    assert_close(&gpu_eng.state().context, &cpu_eng.state().context, 6e-3, 6e-3, "select ctx");
    assert_close(
        &gpu_eng.step_batch_latents(&seq[0]).unwrap().raw_latents,
        &cpu_eng.step_batch_latents(&seq[0]).unwrap().raw_latents,
        8e-3,
        8e-3,
        "post-select",
    );
    assert_eq!(gpu_eng.plan_replays(), 3);
    // A latents-only step must still correct the newest RGB context. Raw
    // endpoint decoding has no history and applies only the pixel clamp.
    let _ng = folo_core::no_grad();
    let cfg = sample_cfg.with_color_feedback(true);
    let before = gpu_eng.plan_replays();
    for acts in &seq[..3] {
        let prev = gpu_eng.state().context.clone();
        let s = gpu_eng.step_batch_latents_with_config(acts, &cfg).unwrap();
        assert!(s.frames.is_none());
        let (frame, raw) = cfg.finish_frame(s.raw_latents.clone(), &prev, true).unwrap();
        let last = gpu_eng.state().context.narrow(1, 3, 3).unwrap();
        assert_close(&last, &frame, 2e-6, 0., "feedback in branch state");
        let decoded = gpu_eng.decode_latents_with_config(&raw, &cfg).unwrap();
        assert_close(&decoded, &raw.clamp(-1., 1.).unwrap(), 0., 0., "decode without history");
    }
    assert!(gpu_eng.plan_replays() > before);
}
