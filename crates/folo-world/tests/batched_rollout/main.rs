//! CPU & GPU tests for [`BatchedRolloutEngine`], [`BatchedRolloutState`], and [`BatchedRolloutStep`].

#[path = "../common/mod.rs"]
pub(crate) mod common;
mod gpu;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::{DType, Device, Tensor};
use folo_data::world::{Action, DoneFlag};
use folo_world::{
    BatchedNoiseMode, BatchedRolloutEngine, BatchedRolloutStep, LatentFlowWorldModel, OdeSolver,
    SampleConfig, VelocityOutput, WorldModel,
};

use common::{
    FnMemWorldModel, assert_all_err, assert_batched_vs_singles, assert_close, assert_tight_dense, batched_e,
    clone_flow_model, clone_latent_model, cont_acts, disc_acts, euler, flow_raw, make_singles, max_abs_diff,
    randomize_zero_init_layers, rollout_e, row, synth_image, t_f32, tiny_cfg, tiny_cont_cfg, tiny_vae,
};

/// Mock [`WorldModel`] that toggles reward-head emission mid-stream via `emit_reward`.
pub(crate) fn schema_flip_model(dev: Device, emit_reward: Arc<AtomicBool>) -> impl WorldModel {
    FnMemWorldModel::new(tiny_cfg(8, 1, 2).with_reward_done(true), move |x, _, _, _, _, _| {
        let b = x.dims4()?.0;
        let reward = emit_reward
            .load(Ordering::Relaxed)
            .then(|| Tensor::zeros_with([b, 1], x.dtype(), x.device()))
            .transpose()?;
        Ok(VelocityOutput {
            velocity: Tensor::zeros_like(x)?,
            reward,
            done_logits: Some(Tensor::zeros_with([b, 2], x.dtype(), x.device())?),
            memory_out: None,
        })
    })
    .with_device(dev)
}

#[test]
fn batched_parity_discrete_continuous_memory_and_latent_planning() {
    for mem_ch in [0usize, 8] {
        let base = flow_raw(tiny_cfg(16, 2, 5).with_reward_done(true).with_memory_channels(mem_ch), 11);
        randomize_zero_init_layers(&base, 101, 0.15);
        let (batch, sc, seed) =
            (4usize, SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.5), 777u64);
        let (frames, init_a) = ([synth_image(16, 16, 1), synth_image(16, 16, 2)], [Action::Discrete(3)]);
        let mut batched = batched_e(clone_flow_model(&base, Device::Cpu), sc, batch, seed);
        batched.reset_broadcast(&frames, &init_a, Some(seed)).unwrap();
        let mut singles =
            make_singles(|| clone_flow_model(&base, Device::Cpu), batch, sc, &frames, &init_a, seed);
        for raw_a in [[0u32, 1, 2, 4], [4, 3, 1, 0]] {
            let acts = disc_acts(&raw_a);
            let bs = batched.step_batch(&acts).unwrap();
            let (b_rews, b_dones) = (bs.rewards().unwrap().unwrap(), bs.dones().unwrap().unwrap());
            for b in 0..batch {
                let ss = singles[b].step(&acts[b]).unwrap();
                assert_close(&row(bs.frames.as_ref().unwrap(), b), &ss.frame, 1e-4, 1e-4, "frame");
                assert_close(&row(&bs.raw_latents, b), &ss.raw_latent, 1e-4, 1e-4, "raw");
                assert!(
                    (b_rews[b] - ss.reward().unwrap().unwrap()).abs() < 1e-4
                        && b_dones[b] == ss.done().unwrap().unwrap()
                );
            }
        }
        let extracted = batched.state().branch_state(2).unwrap();
        assert_tight_dense(&extracted.context, "ctx");
        let mut cont = rollout_e(clone_flow_model(&base, Device::Cpu), sc, 1);
        cont.restore_state(extracted).unwrap();
        assert_close(
            &row(batched.step_batch(&disc_acts(&[0, 3, 1, 4])).unwrap().frames.as_ref().unwrap(), 2),
            &cont.step(&Action::Discrete(1)).unwrap().frame,
            1e-4,
            1e-4,
            "cont",
        );

        let root = singles[1].fork_state();
        batched.reset_from_rollout_state(&root).unwrap();
        let fs = singles[1].step(&Action::Discrete(4)).unwrap();
        let fb = batched.step_batch(&disc_acts(&[4, 0, 4, 2])).unwrap();
        assert_close(&row(fb.frames.as_ref().unwrap(), 0), &fs.frame, 1e-4, 1e-4, "rf");
    }

    // Continuous actions (L=2 clamped, L=1 unclamped).
    for (ctx_len, clamp) in [(2usize, true), (1usize, false)] {
        let base = flow_raw(tiny_cont_cfg(16, ctx_len, 3).with_reward_done(true), 23 + ctx_len as u64);
        randomize_zero_init_layers(&base, 202 + ctx_len as u64, 0.15);
        let mut sc = SampleConfig::new(OdeSolver::Heun, 2).with_cfg_scale(1.4);
        sc.clamp_output = clamp;
        let frames: Vec<_> = (0..ctx_len).map(|i| synth_image(16, 16, 5 + i as u8)).collect();
        let init_a = if ctx_len == 1 { vec![] } else { cont_acts(&[&[0.25, -0.5, 0.75]]) };
        let mut batched = batched_e(clone_flow_model(&base, Device::Cpu), sc, 3, 314);
        batched.reset_broadcast(&frames, &init_a, Some(314)).unwrap();
        let mut singles = make_singles(|| clone_flow_model(&base, Device::Cpu), 3, sc, &frames, &init_a, 314);
        assert_batched_vs_singles(
            &mut batched,
            &mut singles,
            &[&cont_acts(&[&[0.0, 0.0, 0.0], &[1.0, -0.5, 0.25], &[-0.75, 0.5, -1.0]])],
            true,
            1e-4,
            "cont",
        );
    }

    // LatentFlowWorldModel step_batch vs step_batch_latents parity.
    let flow = flow_raw(
        tiny_cfg(32, 2, 4).with_latent_channels(4).with_memory_channels(8).with_reward_done(true),
        32,
    );
    randomize_zero_init_layers(&flow, 303, 0.15);
    let base = LatentFlowWorldModel::new(flow, tiny_vae(4, 4, 31)).unwrap();
    let (frames, init_a) = ([synth_image(32, 32, 9), synth_image(32, 32, 10)], disc_acts(&[1]));
    let (mut b_dec, mut b_lat) = (
        batched_e(clone_latent_model(&base, Device::Cpu), euler(2), 3, 888),
        batched_e(clone_latent_model(&base, Device::Cpu), euler(2), 3, 888),
    );
    b_dec.reset_broadcast(&frames, &init_a, Some(888)).unwrap();
    b_lat.reset_broadcast(&frames, &init_a, Some(888)).unwrap();
    let mut singles =
        make_singles(|| clone_latent_model(&base, Device::Cpu), 3, euler(2), &frames, &init_a, 888);
    let acts = disc_acts(&[0, 2, 3]);
    let (ds, ls) = (b_dec.step_batch(&acts).unwrap(), b_lat.step_batch_latents(&acts).unwrap());
    assert!(ls.frames.is_none() && ls.frame_image(0).is_err());
    assert_close(&ls.raw_latents, &ds.raw_latents, 1e-6, 1e-6, "raw");
    assert_close(
        &b_lat.decode_latents(&ls.raw_latents).unwrap(),
        ds.frames.as_ref().unwrap(),
        1e-5,
        1e-5,
        "decode",
    );
    assert_close(
        &row(ds.frames.as_ref().unwrap(), 1),
        &singles[1].step(&acts[1]).unwrap().frame,
        1e-4,
        1e-4,
        "lat single",
    );
}

#[test]
fn batched_fork_select_noise_helpers_validation_and_schema_flip() {
    let m = flow_raw(tiny_cfg(16, 2, 4).with_memory_channels(8), 51);
    randomize_zero_init_layers(&m, 505, 0.15);
    let mut eng = batched_e(m, euler(2), 4, 42);
    let frames = [synth_image(16, 16, 3), synth_image(16, 16, 4)];
    eng.reset_broadcast(&frames, &[Action::Discrete(1)], Some(42)).unwrap();
    let same = vec![Action::Discrete(2); 4];
    let f0 = eng.step_batch(&same).unwrap().frames.unwrap();
    assert_close(&row(&f0, 3), &row(&f0, 0), 1e-6, 1e-6, "shared");

    let fork = eng.fork_state();
    let oa1 = eng.step_batch(&disc_acts(&[0, 1, 2, 3])).unwrap().frames.unwrap();
    eng.restore_state(fork.clone()).unwrap();
    assert!(
        max_abs_diff(
            &row(&oa1, 0),
            &row(&eng.step_batch(&disc_acts(&[3, 2, 1, 0])).unwrap().frames.unwrap(), 0)
        ) > 1e-4
    );
    eng.restore_state(fork).unwrap();
    assert_close(
        &eng.step_batch(&disc_acts(&[0, 1, 2, 3])).unwrap().frames.unwrap(),
        &oa1,
        0.0,
        0.0,
        "fork replay",
    );

    let (pre_ctx, pre_mem) = (eng.state().context.clone(), eng.state().memory.clone().unwrap());
    eng.select_branches(&[3, 3, 0, 1]).unwrap();
    assert_close(&row(&eng.state().context, 0), &row(&pre_ctx, 3), 0.0, 0.0, "sel ctx");
    assert_close(&row(eng.state().memory.as_ref().unwrap(), 0), &row(&pre_mem, 3), 0.0, 0.0, "sel mem");

    eng.reset_broadcast(&frames, &[Action::Discrete(1)], Some(42)).unwrap();
    eng.set_noise_mode(BatchedNoiseMode::Independent);
    let ind = eng.step_batch(&same).unwrap().raw_latents;
    assert!(max_abs_diff(&row(&ind, 0), &row(&ind, 1)) > 1e-3);

    let mk_step = |frames, raw_latents, reward_tensor, done_logits| BatchedRolloutStep {
        frames,
        raw_latents,
        reward_tensor,
        done_logits,
        step: 1,
    };
    let step = mk_step(
        Some(Tensor::zeros([4, 3, 4, 4])),
        Tensor::zeros([4, 3, 4, 4]),
        Some(t_f32(&[0.0, 1.0, -1.0, 2.0], [4, 1])),
        Some(t_f32(&[0.0, 0.0, 1e38, -1e38, -1e38, 1e38, 1000.0, 1001.0], [4, 2])),
    );
    assert!(
        (step.rewards().unwrap().unwrap()[1] - 1.0f32.exp_m1()).abs() < 1e-5
            && step.dones().unwrap().unwrap()
                == [DoneFlag::Running, DoneFlag::Running, DoneFlag::Terminated, DoneFlag::Terminated]
    );
    assert_all_err([[0.0f32, f32::NAN], [0.0, 100.0]], |r| {
        mk_step(None, Tensor::zeros([2, 3, 4, 4]), Some(t_f32(&r, [2, 1])), None).rewards()
    });
    assert!(
        mk_step(None, Tensor::zeros([2, 3, 4, 4]), None, Some(t_f32(&[f32::NAN, 0.0, 0.0, 1.0], [2, 2])))
            .done_probs()
            .is_err()
    );

    let mut raw_bad = vec![0.0f32; 2 * 3 * 16];
    raw_bad[53] = f32::NAN;
    let chk = mk_step(
        Some(Tensor::zeros([2, 3, 4, 4])),
        Tensor::from_vec(raw_bad, [2, 3, 4, 4]).unwrap(),
        None,
        None,
    );
    assert!(chk.frame_image_checked(0).unwrap().is_some() && chk.frame_image_checked(1).unwrap().is_none());

    let m2 = flow_raw(tiny_cfg(16, 2, 3).with_memory_channels(4), 7);
    assert!(
        BatchedRolloutEngine::new(clone_flow_model(&m2, Device::Cpu), SampleConfig::default(), 0, 1).is_err()
    );
    let mut e2 = batched_e(m2, euler(1), 2, 1);
    assert!(
        e2.step_batch(&[Action::Discrete(0)]).is_err()
            && e2.step_batch(&disc_acts(&[0, 3])).is_err()
            && e2.select_branches(&[0, 2]).is_err()
            && e2.state().branch_state(2).is_err()
    );
    let z = Tensor::full_with([1, 3, 16, 16], 2.5, DType::F32, Device::Cpu).unwrap();
    let mut uc = euler(1);
    uc.clamp_output = false;
    assert!(
        (e2.decode_latents(&z).unwrap().to_vec::<f32>().unwrap()[0] - 1.0).abs() < 1e-6
            && (e2.decode_latents_with_config(&z, &uc).unwrap().to_vec::<f32>().unwrap()[0] - 2.5).abs()
                < 1e-6
    );

    let (mut bad_s, mut no_m) = (e2.fork_state(), e2.fork_state());
    (bad_s.batch_size, no_m.memory) = (3, None);
    assert_all_err([bad_s, no_m], |s| e2.restore_state(s));

    let emit_reward = Arc::new(AtomicBool::new(true));
    let mut sf = batched_e(schema_flip_model(Device::Cpu, emit_reward.clone()), euler(1), 2, 1);
    let acts = disc_acts(&[0, 1]);
    assert!(sf.step_batch(&acts).unwrap().reward_tensor.is_some());
    emit_reward.store(false, Ordering::Relaxed);
    assert!(sf.step_batch(&acts).is_err() && sf.state().step == 1);
    emit_reward.store(true, Ordering::Relaxed);
    assert_eq!(sf.step_batch(&acts).unwrap().step, 2);
}
