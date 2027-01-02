//! GPU parity, `ForwardPlans::run_many` replay, autocast-safe `reset_broadcast`, tight
//! `branch_state` / `narrow()` slice replays, `B = 1, L = 1` shared-slot modes, `Independent`
//! noise, and `F16` tests for [`BatchedRolloutEngine`].

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, with_autocast};
use folo_data::world::Action;
use folo_world::{BatchedNoiseMode, BatchedRolloutStep, LatentFlowWorldModel, OdeSolver, SampleConfig};

use super::common::{
    assert_close, assert_slice_close, assert_tight_dense, batched_e, clone_flow_model, clone_latent_model,
    disc_acts, euler, flow_raw, gpu, gpu_dtypes, prep_gpu, randomize_zero_init_layers, rollout_e,
    synth_image, tiny_cfg, tiny_vae,
};
use super::schema_flip_model;

#[track_caller]
fn assert_step_pair_close(got: &BatchedRolloutStep, want: &BatchedRolloutStep, tol: f32, lbl: &str) {
    assert_close(got.frames.as_ref().unwrap(), want.frames.as_ref().unwrap(), tol, tol, lbl);
    assert_slice_close(&got.rewards().unwrap().unwrap(), &want.rewards().unwrap().unwrap(), tol, 0.0, lbl);
    assert_slice_close(
        &got.done_probs().unwrap().unwrap(),
        &want.done_probs().unwrap().unwrap(),
        tol,
        0.0,
        lbl,
    );
}

#[test]
fn gpu_batched_rollout_parity_latent_autocast_shared_slot_and_schema_flip() {
    let Some(dev) = gpu() else { return };
    let cpu_model = flow_raw(tiny_cfg(32, 2, 5).with_memory_channels(8).with_reward_done(true), 71);
    randomize_zero_init_layers(&cpu_model, 707, 0.15);
    let (gpu_model, gpu_single_model) =
        (clone_flow_model(&cpu_model, dev), clone_flow_model(&cpu_model, dev));
    let (batch, sc) = (4usize, SampleConfig::new(OdeSolver::Midpoint, 2));
    let (mut cpu_eng, mut gpu_eng) =
        (batched_e(cpu_model, sc, batch, 909), batched_e(gpu_model, sc, batch, 909));
    let (frames, init_a) = ([synth_image(32, 32, 12), synth_image(32, 32, 13)], [Action::Discrete(2)]);
    cpu_eng.reset_broadcast(&frames, &init_a, Some(909)).unwrap();
    gpu_eng.reset_broadcast(&frames, &init_a, Some(909)).unwrap();

    let sched = [[0u32, 1, 2, 3], [4, 3, 2, 1], [1, 4, 0, 2], [2, 0, 3, 4]].map(|r| disc_acts(&r));
    for (t, acts) in sched.iter().enumerate() {
        assert_step_pair_close(
            &gpu_eng.step_batch(acts).unwrap(),
            &cpu_eng.step_batch(acts).unwrap(),
            5e-3,
            &format!("t={t}"),
        );
    }
    assert!(gpu_eng.plan_replays() >= 2 && gpu_eng.plan_refusal().is_none());

    let mut single_gpu = rollout_e(gpu_single_model, sc, 1);
    single_gpu.reset_frames_with_actions(&frames, &init_a, Some(909)).unwrap();
    (0..3).for_each(|_| {
        single_gpu.step(&Action::Discrete(1)).unwrap();
    });
    let bs = gpu_eng.state().branch_state(2).unwrap();
    assert_tight_dense(&bs.context, "branch ctx");
    single_gpu.restore_state(bs).unwrap();
    let before = single_gpu.plan_replays();
    single_gpu.step(&Action::Discrete(0)).unwrap();
    assert_eq!(single_gpu.plan_replays(), before + 1);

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
    let _ng = folo_core::no_grad();
    let fcfg = sc.with_color_feedback(true);
    let before_fb = gpu_eng.plan_replays();
    for acts in &sched[..3] {
        let prev = gpu_eng.state().context.clone();
        let s = gpu_eng.step_batch_latents_with_config(acts, &fcfg).unwrap();
        let (frame, _) = fcfg.finish_frame(s.raw_latents.clone(), &prev, true).unwrap();
        assert_close(&gpu_eng.state().context.narrow(1, 3, 3).unwrap(), &frame, 2e-6, 0., "feedback");
    }
    assert!(gpu_eng.plan_replays() > before_fb);

    // LatentFlowWorldModel autocast-safe reset_broadcast + interleaved latents/decoded replay.
    let flow = flow_raw(
        tiny_cfg(32, 2, 4).with_latent_channels(4).with_memory_channels(8).with_reward_done(true),
        82,
    );
    randomize_zero_init_layers(&flow, 808, 0.15);
    let cpu_m = LatentFlowWorldModel::new(flow, tiny_vae(4, 4, 81)).unwrap();
    let gpu_m = clone_latent_model(&cpu_m, dev);
    let (mut cl, mut gl) = (batched_e(cpu_m, euler(1), 4, 1234), batched_e(gpu_m, euler(1), 4, 1234));
    cl.reset_broadcast(&frames, &[Action::Discrete(1)], Some(1234)).unwrap();
    with_autocast(true, || gl.reset_broadcast(&frames, &[Action::Discrete(1)], Some(1234))).unwrap();
    assert_eq!(gl.state().context.dtype(), DType::F32);
    for acts in &sched[..3] {
        assert_close(
            &gl.step_batch_latents(acts).unwrap().raw_latents,
            &cl.step_batch_latents(acts).unwrap().raw_latents,
            5e-3,
            5e-3,
            "lat-only",
        );
    }
    let r_lat = gl.plan_replays();
    for acts in &sched[..3] {
        assert_close(
            gl.step_batch(acts).unwrap().frames.as_ref().unwrap(),
            cl.step_batch(acts).unwrap().frames.as_ref().unwrap(),
            5e-3,
            5e-3,
            "lat-dec",
        );
    }
    assert!(r_lat >= 1 && gl.plan_replays() > r_lat && gl.plan_refusal().is_none());

    // B=1, L=1 replay-vs-eager parity across F32/F16 + GPU schema flip abort.
    for &dt in gpu_dtypes(dev) {
        let base = flow_raw(tiny_cfg(16, 1, 4).with_reward_done(true), 95);
        randomize_zero_init_layers(&base, 955, 0.15);
        let mk_m = || prep_gpu(clone_flow_model(&base, folo_core::Device::Cpu), dev, dt, false);
        let (mut planned, mut eager) =
            (batched_e(mk_m(), euler(1), 1, 515), batched_e(mk_m(), euler(1), 1, 515));
        eager.set_plans_enabled(false);
        let img = [synth_image(16, 16, 21)];
        planned.reset_broadcast(&img, &[], Some(515)).unwrap();
        eager.reset_broadcast(&img, &[], Some(515)).unwrap();
        let tol = if dt == DType::F16 { 5e-3 } else { 1e-4 };
        for i in 0..3u32 {
            let a = [Action::Discrete(i % 4)];
            assert_step_pair_close(
                &planned.step_batch(&a).unwrap(),
                &eager.step_batch(&a).unwrap(),
                tol,
                "b1",
            );
        }
        assert!(planned.plan_replays() >= 1 && planned.plan_refusal().is_none());
    }

    let emit_reward = Arc::new(AtomicBool::new(true));
    let mut f_eng = batched_e(schema_flip_model(dev, emit_reward.clone()), euler(1), 2, 77);
    let acts = disc_acts(&[0, 1]);
    assert!(f_eng.step_batch(&acts).unwrap().reward_tensor.is_some());
    emit_reward.store(false, Ordering::Relaxed);
    assert!(f_eng.step_batch(&acts).is_err() && f_eng.state().step == 1);
    emit_reward.store(true, Ordering::Relaxed);
    (0..3).for_each(|_| {
        assert!(f_eng.step_batch(&acts).unwrap().reward_tensor.is_some());
    });
    assert!(f_eng.plan_replays() >= 1);
}
