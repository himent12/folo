//! GPU parity, `ForwardPlans::run_many` replay, autocast-safe `reset_broadcast`, tight
//! `branch_state` / `narrow()` slice replays, `B = 1, L = 1` shared-slot modes, `Independent`
//! noise, and `F16` tests for [`BatchedRolloutEngine`].

use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, with_autocast};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{
    BatchedNoiseMode, BatchedRolloutEngine, FlowWorldModel, LatentFlowWorldModel, OdeSolver, RolloutEngine,
    SampleConfig,
};

use super::SchemaFlipWorldModel;
use super::common::{
    assert_close, assert_slice_close, assert_tight_dense, clone_flow_model, clone_latent_model, gpu, gpu_f16,
    randomize_zero_init_layers, synth_image, tiny_cfg, tiny_vae,
};

#[test]
fn gpu_batched_rollout_parity_and_forward_plans_replay() {
    let Some(dev) = gpu() else { return };
    let cpu_model = FlowWorldModel::new(
        tiny_cfg(32, 2, 5).with_memory_channels(8).with_reward_done(true),
        &mut Rng::seed(71),
    )
    .unwrap();
    randomize_zero_init_layers(&cpu_model, 707, 0.15);
    let (gpu_model, gpu_single_model) =
        (clone_flow_model(&cpu_model, dev), clone_flow_model(&cpu_model, dev));

    let (batch, sc) = (4usize, SampleConfig::new(OdeSolver::Midpoint, 2));
    let mut cpu_eng = BatchedRolloutEngine::new(cpu_model, sc, batch, 909).unwrap();
    let mut gpu_eng = BatchedRolloutEngine::new(gpu_model, sc, batch, 909).unwrap();
    let (frames, init_a) = ([synth_image(32, 32, 12), synth_image(32, 32, 13)], [Action::Discrete(2)]);
    cpu_eng.reset_broadcast(&frames, &init_a, Some(909)).unwrap();
    gpu_eng.reset_broadcast(&frames, &init_a, Some(909)).unwrap();

    let sched = [
        [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)],
        [Action::Discrete(4), Action::Discrete(3), Action::Discrete(2), Action::Discrete(1)],
        [Action::Discrete(1), Action::Discrete(4), Action::Discrete(0), Action::Discrete(2)],
        [Action::Discrete(2), Action::Discrete(0), Action::Discrete(3), Action::Discrete(4)],
    ];
    for (t, acts) in sched.iter().enumerate() {
        let (sc_s, sg_s) = (cpu_eng.step_batch(acts).unwrap(), gpu_eng.step_batch(acts).unwrap());
        assert_close(
            sg_s.frames.as_ref().unwrap(),
            sc_s.frames.as_ref().unwrap(),
            5e-3,
            5e-3,
            &format!("t={t}"),
        );
        assert_slice_close(
            &sg_s.rewards().unwrap().unwrap(),
            &sc_s.rewards().unwrap().unwrap(),
            5e-3,
            0.0,
            "rew",
        );
        assert_slice_close(
            &sg_s.done_probs().unwrap().unwrap(),
            &sc_s.done_probs().unwrap().unwrap(),
            5e-3,
            0.0,
            "done",
        );
    }
    assert!(gpu_eng.plan_replays() >= 2 && gpu_eng.plan_refusal().is_none());

    let mut single_gpu = RolloutEngine::new(gpu_single_model, sc, 1).unwrap();
    single_gpu.reset_frames_with_actions(&frames, &init_a, Some(909)).unwrap();
    for _ in 0..3 {
        single_gpu.step(&Action::Discrete(1)).unwrap();
    }
    assert!(single_gpu.plan_replays() >= 1);
    for branch in [0usize, 2] {
        let bs = gpu_eng.state().branch_state(branch).unwrap();
        assert_tight_dense(&bs.context, "branch ctx");
        single_gpu.restore_state(bs).unwrap();
        let before = single_gpu.plan_replays();
        single_gpu.step(&Action::Discrete(0)).unwrap();
        assert_eq!(single_gpu.plan_replays(), before + 1);
    }

    cpu_eng.select_branches(&[3, 1, 1, 0]).unwrap();
    gpu_eng.select_branches(&[3, 1, 1, 0]).unwrap();
    assert_close(&gpu_eng.state().context, &cpu_eng.state().context, 5e-3, 5e-3, "sel ctx");
    assert_close(
        gpu_eng.state().memory.as_ref().unwrap(),
        cpu_eng.state().memory.as_ref().unwrap(),
        5e-3,
        5e-3,
        "sel mem",
    );

    let offset_slice = Tensor::randn([6, 6, 32, 32], 0.0, 0.5, &mut Rng::seed(77))
        .to_device(dev)
        .unwrap()
        .narrow(0, 1, batch)
        .unwrap();
    gpu_eng.reset_tensor(offset_slice, Some(909)).unwrap();
    let r0 = gpu_eng.plan_replays();
    gpu_eng.step_batch(&sched[0]).unwrap();
    assert_eq!(gpu_eng.plan_replays(), r0 + 1);

    gpu_eng.set_noise_mode(BatchedNoiseMode::Independent);
    let r1 = gpu_eng.plan_replays();
    for acts in &sched[..3] {
        gpu_eng.step_batch(acts).unwrap();
    }
    assert!(gpu_eng.plan_replays() > r1 && gpu_eng.plan_refusal().is_none());
    // A latents-only step must still correct the newest RGB context. Raw
    // endpoint decoding has no history and applies only the pixel clamp.
    let _ng = folo_core::no_grad();
    let cfg = sc.with_color_feedback(true);
    let before = gpu_eng.plan_replays();
    for acts in &sched[..3] {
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

#[test]
fn gpu_batched_latent_autocast_shared_slot_and_schema_flip() {
    let Some(dev) = gpu() else { return };

    // 1. LatentFlowWorldModel: autocast-safe reset_broadcast + interleaved step_batch_latents / step_batch.
    let flow = FlowWorldModel::new(
        tiny_cfg(32, 2, 4).with_latent_channels(4).with_memory_channels(8).with_reward_done(true),
        &mut Rng::seed(82),
    )
    .unwrap();
    randomize_zero_init_layers(&flow, 808, 0.15);
    let cpu_m = LatentFlowWorldModel::new(flow, tiny_vae(4, 4, 81)).unwrap();
    let gpu_m = clone_latent_model(&cpu_m, dev);
    let frames = [synth_image(32, 32, 12), synth_image(32, 32, 13)];
    let mut cl = BatchedRolloutEngine::new(cpu_m, SampleConfig::new(OdeSolver::Euler, 1), 4, 1234).unwrap();
    let mut gl = BatchedRolloutEngine::new(gpu_m, SampleConfig::new(OdeSolver::Euler, 1), 4, 1234).unwrap();
    cl.reset_broadcast(&frames, &[Action::Discrete(1)], Some(1234)).unwrap();
    with_autocast(true, || gl.reset_broadcast(&frames, &[Action::Discrete(1)], Some(1234))).unwrap();
    assert_eq!(gl.state().context.dtype(), DType::F32);

    let sched = [
        [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)],
        [Action::Discrete(3), Action::Discrete(2), Action::Discrete(1), Action::Discrete(0)],
        [Action::Discrete(1), Action::Discrete(0), Action::Discrete(3), Action::Discrete(2)],
        [Action::Discrete(2), Action::Discrete(3), Action::Discrete(0), Action::Discrete(1)],
    ];
    for acts in &sched {
        let (sc, sg) = (cl.step_batch_latents(acts).unwrap(), gl.step_batch_latents(acts).unwrap());
        assert!(sg.frames.is_none());
        assert_close(&sg.raw_latents, &sc.raw_latents, 5e-3, 5e-3, "lat-only");
    }
    let r_lat = gl.plan_replays();
    assert!(r_lat >= 2);
    for acts in &sched {
        assert_close(
            gl.step_batch(acts).unwrap().frames.as_ref().unwrap(),
            cl.step_batch(acts).unwrap().frames.as_ref().unwrap(),
            5e-3,
            5e-3,
            "lat-dec",
        );
    }
    assert!(gl.plan_replays() >= r_lat + 2 && gl.plan_refusal().is_none());

    // 2. B=1, L=1 replay-vs-eager parity across clamp={true,false}, decoded/latents, Independent, F32/F16.
    for &dt in if gpu_f16().is_some() { &[DType::F32, DType::F16][..] } else { &[DType::F32][..] } {
        let base =
            FlowWorldModel::new(tiny_cfg(16, 1, 4).with_reward_done(true), &mut Rng::seed(95)).unwrap();
        randomize_zero_init_layers(&base, 955, 0.15);
        let (mut pm, mut em) = (
            clone_flow_model(&base, folo_core::Device::Cpu),
            clone_flow_model(&base, folo_core::Device::Cpu),
        );
        for m in [&mut pm, &mut em] {
            if dt != DType::F32 {
                m.to_dtype(dt).unwrap();
            }
            m.to_device(dev).unwrap();
        }
        let mut planned =
            BatchedRolloutEngine::new(pm, SampleConfig::new(OdeSolver::Euler, 1), 1, 515).unwrap();
        let mut eager =
            BatchedRolloutEngine::new(em, SampleConfig::new(OdeSolver::Euler, 1), 1, 515).unwrap();
        eager.set_plans_enabled(false);
        let img = [synth_image(16, 16, 21)];
        planned.reset_broadcast(&img, &[], Some(515)).unwrap();
        eager.reset_broadcast(&img, &[], Some(515)).unwrap();
        let tol = if dt == DType::F16 { 5e-3 } else { 1e-4 };
        for clamp in [true, false] {
            let mut sc = SampleConfig::new(OdeSolver::Euler, 1);
            sc.clamp_output = clamp;
            planned.set_sample_config(sc).unwrap();
            eager.set_sample_config(sc).unwrap();
            let r0 = planned.plan_replays();
            for i in 0..3u32 {
                let a = [Action::Discrete(i % 4)];
                let (sp, se) = (planned.step_batch(&a).unwrap(), eager.step_batch(&a).unwrap());
                assert_close(sp.frames.as_ref().unwrap(), se.frames.as_ref().unwrap(), tol, tol, "b1 dec");
                assert_close(&sp.raw_latents, &se.raw_latents, tol, tol, "b1 raw");
            }
            assert!(planned.plan_replays() > r0);
            let r1 = planned.plan_replays();
            for i in 0..3u32 {
                let a = [Action::Discrete((i + 1) % 4)];
                assert_close(
                    &planned.step_batch_latents(&a).unwrap().raw_latents,
                    &eager.step_batch_latents(&a).unwrap().raw_latents,
                    tol,
                    tol,
                    "b1 lat",
                );
            }
            assert!(planned.plan_replays() > r1);
        }
        planned.set_noise_mode(BatchedNoiseMode::Independent);
        eager.set_noise_mode(BatchedNoiseMode::Independent);
        let r2 = planned.plan_replays();
        for i in 0..3u32 {
            let a = [Action::Discrete(i % 4)];
            let (sp, se) = (planned.step_batch(&a).unwrap(), eager.step_batch(&a).unwrap());
            assert_close(sp.frames.as_ref().unwrap(), se.frames.as_ref().unwrap(), tol, tol, "b1 ind");
            assert_slice_close(
                &sp.rewards().unwrap().unwrap(),
                &se.rewards().unwrap().unwrap(),
                tol,
                0.0,
                "b1 ind rew",
            );
            assert_slice_close(
                &sp.done_probs().unwrap().unwrap(),
                &se.done_probs().unwrap().unwrap(),
                tol,
                0.0,
                "b1 ind done",
            );
        }
        assert!(planned.plan_replays() > r2 && planned.plan_refusal().is_none());
    }

    // 3. GPU schema flip during ForwardPlans recording aborts cleanly without poisoning plan cache.
    let mut f_eng = BatchedRolloutEngine::new(
        SchemaFlipWorldModel {
            cfg: tiny_cfg(8, 1, 2).with_reward_done(true),
            dev,
            emit_reward: AtomicBool::new(true),
        },
        SampleConfig::new(OdeSolver::Euler, 1),
        2,
        77,
    )
    .unwrap();
    let acts = [Action::Discrete(0), Action::Discrete(1)];
    assert!(f_eng.step_batch(&acts).unwrap().reward_tensor.is_some());
    f_eng.model().emit_reward.store(false, Ordering::Relaxed);
    assert!(f_eng.step_batch(&acts).is_err() && f_eng.state().step == 1);
    f_eng.model().emit_reward.store(true, Ordering::Relaxed);
    for _ in 0..3 {
        assert!(f_eng.step_batch(&acts).unwrap().reward_tensor.is_some());
    }
    assert!(f_eng.plan_replays() >= 1);
}
