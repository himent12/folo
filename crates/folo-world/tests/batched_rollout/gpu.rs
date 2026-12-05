//! GPU parity, `ForwardPlans::run_many` replay, autocast-safe `reset_broadcast`, tight
//! `branch_state` / `narrow()` slice replays, `B = 1, L = 1` shared-slot modes, `Independent`
//! noise, and `F16` tests for [`BatchedRolloutEngine`].

use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_autocast};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{
    BatchedNoiseMode, BatchedRolloutEngine, FlowWorldModel, LatentFlowWorldModel, OdeSolver, RolloutEngine,
    SampleConfig, WorldActionConfig, WorldModelConfig, WorldScale, WorldVae, WorldVaeConfig,
};

use super::{
    SchemaFlipWorldModel, assert_close, clone_flow_model, clone_latent_model, randomize_zero_init_layers,
    synth_image,
};

fn gpu() -> Option<(Device, bool)> {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    let has_f16 = ctx.caps().shader_f16;
    folo_gpu::init().ok().map(|d| (d, has_f16))
}

#[test]
fn gpu_batched_rollout_parity_and_forward_plans_replay() {
    let Some((dev, _)) = gpu() else { return };

    // 1. Pixel-space with recurrent memory + reward/done: GPU vs CPU parity & ForwardPlans replay.
    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_memory_channels(8)
    .with_reward_done(true);
    let cpu_model = FlowWorldModel::new(cfg, &mut Rng::seed(71)).unwrap();
    randomize_zero_init_layers(&cpu_model, 707);
    let mut gpu_model = clone_flow_model(&cpu_model);
    gpu_model.to_device(dev).unwrap();
    gpu_model.eval();

    let mut gpu_single_model = clone_flow_model(&cpu_model);
    gpu_single_model.to_device(dev).unwrap();
    gpu_single_model.eval();

    let batch = 4usize;
    let sample_cfg = SampleConfig::new(OdeSolver::Midpoint, 2);
    let mut cpu_eng = BatchedRolloutEngine::new(cpu_model, sample_cfg, batch, 909).unwrap();
    let mut gpu_eng = BatchedRolloutEngine::new(gpu_model, sample_cfg, batch, 909).unwrap();

    let frames = vec![synth_image(32, 32, 12), synth_image(32, 32, 13)];
    let init_acts = vec![Action::Discrete(2)];
    cpu_eng.reset_broadcast(&frames, &init_acts, Some(909)).unwrap();
    gpu_eng.reset_broadcast(&frames, &init_acts, Some(909)).unwrap();

    let schedule = [
        vec![Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)],
        vec![Action::Discrete(4), Action::Discrete(3), Action::Discrete(2), Action::Discrete(1)],
        vec![Action::Discrete(1), Action::Discrete(4), Action::Discrete(0), Action::Discrete(2)],
        vec![Action::Discrete(2), Action::Discrete(0), Action::Discrete(3), Action::Discrete(4)],
    ];
    for (t, acts) in schedule.iter().enumerate() {
        let sc = cpu_eng.step_batch(acts).unwrap();
        let sg = gpu_eng.step_batch(acts).unwrap();
        assert_close(
            sg.frames.as_ref().unwrap(),
            sc.frames.as_ref().unwrap(),
            5e-3,
            5e-3,
            &format!("gpu pixel step {t} frames"),
        );
        let rc = sc.rewards().unwrap().unwrap();
        let rg = sg.rewards().unwrap().unwrap();
        for b in 0..batch {
            assert!((rg[b] - rc[b]).abs() < 5e-3, "gpu reward mismatch t={t} b={b}: {} vs {}", rg[b], rc[b]);
        }
        let pc = sc.done_probs().unwrap().unwrap();
        let pg = sg.done_probs().unwrap().unwrap();
        for b in 0..batch {
            assert!(
                (pg[b] - pc[b]).abs() < 5e-3,
                "gpu done_prob mismatch t={t} b={b}: {} vs {}",
                pg[b],
                pc[b]
            );
        }
    }
    assert!(
        gpu_eng.plan_replays() >= 2,
        "expected ForwardPlans replays on GPU pixel BatchedRolloutEngine (replays={}, refusal={:?})",
        gpu_eng.plan_replays(),
        gpu_eng.plan_refusal()
    );
    assert!(gpu_eng.plan_refusal().is_none(), "unexpected plan refusal: {:?}", gpu_eng.plan_refusal());

    // Verify `branch_state(0)` AND `branch_state(2)` (non-zero offset before materialization)
    // restore into a GPU `RolloutEngine` and hit cached `ForwardPlans` replays cleanly!
    let mut single_gpu = RolloutEngine::new(gpu_single_model, sample_cfg, 1).unwrap();
    single_gpu.reset_frames_with_actions(&frames, &init_acts, Some(909)).unwrap();
    for _ in 0..3 {
        let _ = single_gpu.step(&Action::Discrete(1)).unwrap();
    }
    let single_replays_0 = single_gpu.plan_replays();
    assert!(single_replays_0 >= 1, "warmup single GPU RolloutEngine plan");
    for branch in [0usize, 2usize] {
        let bs = gpu_eng.state().branch_state(branch).unwrap();
        assert_eq!(bs.context.layout().offset(), 0, "branch_state({branch}) context must be zero-offset");
        assert_eq!(
            bs.context.with_view(|v| v.storage.len()),
            bs.context.numel(),
            "branch_state({branch}) context must not retain B-sized GPU buffer"
        );
        single_gpu.restore_state(bs).unwrap();
        let rep_before = single_gpu.plan_replays();
        let _ = single_gpu.step(&Action::Discrete(0)).unwrap();
        assert_eq!(
            single_gpu.plan_replays(),
            rep_before + 1,
            "branch_state({branch}) must replay existing B=1 ForwardPlans entry immediately (refusal={:?})",
            single_gpu.plan_refusal()
        );
    }

    // GPU select_branches parity vs CPU.
    cpu_eng.select_branches(&[3, 1, 1, 0]).unwrap();
    gpu_eng.select_branches(&[3, 1, 1, 0]).unwrap();
    assert_close(&gpu_eng.state().context, &cpu_eng.state().context, 5e-3, 5e-3, "gpu select_branches ctx");
    assert_close(
        gpu_eng.state().memory.as_ref().unwrap(),
        cpu_eng.state().memory.as_ref().unwrap(),
        5e-3,
        5e-3,
        "gpu select_branches mem",
    );

    // Verify passing a non-zero-offset narrow() slice to reset_tensor / restore_state still replays!
    let big_ctx = Tensor::randn([6, 6, 32, 32], 0.0, 0.5, &mut Rng::seed(77)).to_device(dev).unwrap();
    let offset_slice = big_ctx.narrow(0, 1, batch).unwrap();
    assert!(offset_slice.layout().offset() > 0);
    gpu_eng.reset_tensor(offset_slice, Some(909)).unwrap();
    let rep_before_slice = gpu_eng.plan_replays();
    let _ = gpu_eng.step_batch(&schedule[0]).unwrap();
    assert_eq!(
        gpu_eng.plan_replays(),
        rep_before_slice + 1,
        "reset_tensor with offset narrow slice must still hit ForwardPlans replay"
    );

    // Verify BatchedNoiseMode::Independent at B = 4 hits ForwardPlans replay cleanly.
    gpu_eng.set_noise_mode(BatchedNoiseMode::Independent);
    let rep_before_ind = gpu_eng.plan_replays();
    for acts in &schedule[..3] {
        let _ = gpu_eng.step_batch(acts).unwrap();
    }
    assert!(
        gpu_eng.plan_replays() > rep_before_ind,
        "expected ForwardPlans replay for B=4 Independent mode (refusal={:?})",
        gpu_eng.plan_refusal()
    );
    assert!(gpu_eng.plan_refusal().is_none(), "unexpected plan refusal: {:?}", gpu_eng.plan_refusal());
}

#[test]
fn gpu_batched_latent_autocast_and_shared_slot_modes() {
    let Some((dev, has_f16)) = gpu() else { return };

    // 1. LatentFlowWorldModel on GPU: reset_broadcast under with_autocast(true) stays F32,
    //    and interleaved step_batch_latents / step_batch both match CPU & hit ForwardPlans replays.
    let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(4);
    let fcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_latent_channels(4)
    .with_memory_channels(8)
    .with_reward_done(true);
    let vae = WorldVae::new(vcfg, &mut Rng::seed(81)).unwrap();
    let flow = FlowWorldModel::new(fcfg, &mut Rng::seed(82)).unwrap();
    randomize_zero_init_layers(&flow, 808);
    let cpu_lat_model = LatentFlowWorldModel::new(flow, vae).unwrap();
    let mut gpu_lat_model = clone_latent_model(&cpu_lat_model);
    gpu_lat_model.to_device(dev).unwrap();
    gpu_lat_model.eval();

    let batch = 4usize;
    let frames = vec![synth_image(32, 32, 12), synth_image(32, 32, 13)];
    let lat_cfg = SampleConfig::new(OdeSolver::Euler, 1);
    let mut cpu_lat = BatchedRolloutEngine::new(cpu_lat_model, lat_cfg, batch, 1234).unwrap();
    let mut gpu_lat = BatchedRolloutEngine::new(gpu_lat_model, lat_cfg, batch, 1234).unwrap();
    cpu_lat.reset_broadcast(&frames, &[Action::Discrete(1)], Some(1234)).unwrap();

    // Regression: calling reset_broadcast inside with_autocast(true) on an F32 LatentFlowWorldModel
    // must keep context in F32 so subsequent steps do not hit DTypeMismatch!
    with_autocast(true, || gpu_lat.reset_broadcast(&frames, &[Action::Discrete(1)], Some(1234))).unwrap();
    assert_eq!(gpu_lat.state().context.dtype(), DType::F32);

    let lat_schedule = [
        vec![Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)],
        vec![Action::Discrete(3), Action::Discrete(2), Action::Discrete(1), Action::Discrete(0)],
        vec![Action::Discrete(1), Action::Discrete(0), Action::Discrete(3), Action::Discrete(2)],
        vec![Action::Discrete(2), Action::Discrete(3), Action::Discrete(0), Action::Discrete(1)],
    ];
    for (t, acts) in lat_schedule.iter().enumerate() {
        let sc = cpu_lat.step_batch_latents(acts).unwrap();
        let sg = gpu_lat.step_batch_latents(acts).unwrap();
        assert!(sg.frames.is_none());
        assert_close(&sg.raw_latents, &sc.raw_latents, 5e-3, 5e-3, &format!("gpu latent-only t={t}"));
    }
    let replays_lat_only = gpu_lat.plan_replays();
    assert!(
        replays_lat_only >= 2,
        "expected ForwardPlans replays for GPU step_batch_latents (replays={replays_lat_only}, refusal={:?})",
        gpu_lat.plan_refusal()
    );

    for (t, acts) in lat_schedule.iter().enumerate() {
        let sc = cpu_lat.step_batch(acts).unwrap();
        let sg = gpu_lat.step_batch(acts).unwrap();
        assert_close(
            sg.frames.as_ref().unwrap(),
            sc.frames.as_ref().unwrap(),
            5e-3,
            5e-3,
            &format!("gpu latent-decoded t={t}"),
        );
    }
    assert!(
        gpu_lat.plan_replays() >= replays_lat_only + 2,
        "expected ForwardPlans replays for GPU latent step_batch (before={replays_lat_only}, after={}, refusal={:?})",
        gpu_lat.plan_replays(),
        gpu_lat.plan_refusal()
    );
    assert!(gpu_lat.plan_refusal().is_none(), "unexpected latent plan refusal: {:?}", gpu_lat.plan_refusal());

    // 2. B = 1, L = 1 replay-vs-eager parity switching decoded & latents-only with clamp on/off,
    //    plus Independent noise mode, and F16 when supported by the adapter.
    let dtypes: &[DType] = if has_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
    for &dtype in dtypes {
        let l1_cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [16, 16],
            1,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_reward_done(true);
        let base = FlowWorldModel::new(l1_cfg, &mut Rng::seed(95)).unwrap();
        randomize_zero_init_layers(&base, 955);

        let mut planned_model = clone_flow_model(&base);
        let mut eager_model = clone_flow_model(&base);
        if dtype != DType::F32 {
            planned_model.to_dtype(dtype).unwrap();
            eager_model.to_dtype(dtype).unwrap();
        }
        planned_model.to_device(dev).unwrap();
        eager_model.to_device(dev).unwrap();
        planned_model.eval();
        eager_model.eval();

        let mut planned =
            BatchedRolloutEngine::new(planned_model, SampleConfig::new(OdeSolver::Euler, 1), 1, 515).unwrap();
        let mut eager =
            BatchedRolloutEngine::new(eager_model, SampleConfig::new(OdeSolver::Euler, 1), 1, 515).unwrap();
        eager.set_plans_enabled(false);

        let f16_img = [synth_image(16, 16, 21)];
        planned.reset_broadcast(&f16_img, &[], Some(515)).unwrap();
        eager.reset_broadcast(&f16_img, &[], Some(515)).unwrap();

        let tol = if dtype == DType::F16 { 5e-3 } else { 1e-4 };
        for clamp in [true, false] {
            let mut scfg = SampleConfig::new(OdeSolver::Euler, 1);
            scfg.clamp_output = clamp;
            planned.set_sample_config(scfg).unwrap();
            eager.set_sample_config(scfg).unwrap();

            // 3 decoded steps -> warmup + record + replay.
            let rep_before_dec = planned.plan_replays();
            for i in 0..3u32 {
                let a = [Action::Discrete(i % 4)];
                let sp = planned.step_batch(&a).unwrap();
                let se = eager.step_batch(&a).unwrap();
                assert_close(
                    sp.frames.as_ref().unwrap(),
                    se.frames.as_ref().unwrap(),
                    tol,
                    tol,
                    &format!("B=1 L=1 {dtype} clamp={clamp} dec step {i}"),
                );
                assert_close(
                    &sp.raw_latents,
                    &se.raw_latents,
                    tol,
                    tol,
                    &format!("B=1 L=1 {dtype} clamp={clamp} dec raw {i}"),
                );
            }
            assert!(
                planned.plan_replays() > rep_before_dec,
                "expected replay for B=1 L=1 {dtype} clamp={clamp} decoded (refusal={:?})",
                planned.plan_refusal()
            );

            // 3 latents-only steps -> warmup + record + replay.
            let rep_before_lat = planned.plan_replays();
            for i in 0..3u32 {
                let a = [Action::Discrete((i + 1) % 4)];
                let sp = planned.step_batch_latents(&a).unwrap();
                let se = eager.step_batch_latents(&a).unwrap();
                assert!(sp.frames.is_none());
                assert_close(
                    &sp.raw_latents,
                    &se.raw_latents,
                    tol,
                    tol,
                    &format!("B=1 L=1 {dtype} clamp={clamp} lat raw {i}"),
                );
            }
            assert!(
                planned.plan_replays() > rep_before_lat,
                "expected replay for B=1 L=1 {dtype} clamp={clamp} latents-only (refusal={:?})",
                planned.plan_refusal()
            );
        }

        // Independent noise mode on GPU replays cleanly and matches eager.
        planned.set_noise_mode(BatchedNoiseMode::Independent);
        eager.set_noise_mode(BatchedNoiseMode::Independent);
        let rep_before_ind = planned.plan_replays();
        for i in 0..3u32 {
            let a = [Action::Discrete(i % 4)];
            let sp = planned.step_batch(&a).unwrap();
            let se = eager.step_batch(&a).unwrap();
            assert_close(
                sp.frames.as_ref().unwrap(),
                se.frames.as_ref().unwrap(),
                tol,
                tol,
                &format!("B=1 L=1 {dtype} indep step {i}"),
            );
            assert!(sp.rewards().unwrap().unwrap()[0].is_finite());
            assert!(sp.done_probs().unwrap().unwrap()[0].is_finite());
        }
        assert!(
            planned.plan_replays() > rep_before_ind,
            "expected replay for B=1 L=1 {dtype} independent (refusal={:?})",
            planned.plan_refusal()
        );
        assert!(
            planned.plan_refusal().is_none(),
            "unexpected refusal in {dtype}: {:?}",
            planned.plan_refusal()
        );
    }

    // 3. GPU schema-flip on step 2 (the ForwardPlans recording sighting) must fail inside the
    //    closure WITHOUT caching a poisoned plan so reverting to the original schema succeeds and
    //    replays cleanly on subsequent steps.
    let flip_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [8, 8],
        1,
        WorldActionConfig::Discrete { num_actions: 2 },
    )
    .with_reward_done(true);
    let flip_model = SchemaFlipWorldModel { cfg: flip_cfg, dev, emit_reward: AtomicBool::new(true) };
    let mut flip_eng =
        BatchedRolloutEngine::new(flip_model, SampleConfig::new(OdeSolver::Euler, 1), 2, 77).unwrap();
    let flip_acts = [Action::Discrete(0), Action::Discrete(1)];

    // Step 1 (first sighting, eager): records expected schema (reward + done).
    let fs1 = flip_eng.step_batch(&flip_acts).unwrap();
    assert!(fs1.reward_tensor.is_some());
    assert!(fs1.done_logits.is_some());

    // Step 2 (second sighting, plan recording): flip schema -> must error & NOT poison plan cache.
    flip_eng.model().emit_reward.store(false, Ordering::Relaxed);
    assert!(flip_eng.step_batch(&flip_acts).is_err(), "GPU recording schema flip must fail");
    assert_eq!(flip_eng.state().step, 1);

    // Steps 3–5 (revert to original schema): step 3 re-arms sighting, step 4 records the valid
    // plan, and step 5 replays it cleanly with both reward & done intact.
    flip_eng.model().emit_reward.store(true, Ordering::Relaxed);
    for _ in 0..3 {
        let fs = flip_eng.step_batch(&flip_acts).unwrap();
        assert!(fs.reward_tensor.is_some());
        assert!(fs.done_logits.is_some());
    }
    assert!(
        flip_eng.plan_replays() >= 1,
        "expected clean GPU replay after aborted schema-flip recording (replays={}, refusal={:?})",
        flip_eng.plan_replays(),
        flip_eng.plan_refusal()
    );
}
