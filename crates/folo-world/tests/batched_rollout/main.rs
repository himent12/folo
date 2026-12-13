//! CPU & GPU tests for [`BatchedRolloutEngine`], [`BatchedRolloutState`], and [`BatchedRolloutStep`].

#[path = "../common/mod.rs"]
pub(crate) mod common;
mod gpu;

use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::world::{Action, DoneFlag};
use folo_nn::Module;
use folo_world::{
    BatchedNoiseMode, BatchedRolloutEngine, BatchedRolloutStep, FlowWorldModel, LatentFlowWorldModel,
    OdeSolver, RolloutEngine, SampleConfig, VelocityOutput, WorldActionConfig, WorldModel, WorldModelConfig,
    WorldScale,
};

use common::{
    assert_close, assert_tight_dense, clone_flow_model, clone_latent_model, randomize_zero_init_layers,
    synth_image, tiny_cfg, tiny_vae,
};

pub(crate) struct SchemaFlipWorldModel {
    pub(crate) cfg: WorldModelConfig,
    pub(crate) dev: Device,
    pub(crate) emit_reward: AtomicBool,
}
impl Module for SchemaFlipWorldModel {}
impl WorldModel for SchemaFlipWorldModel {
    fn config(&self) -> &WorldModelConfig {
        &self.cfg
    }
    fn device(&self) -> Device {
        self.dev
    }
    fn predict_velocity(
        &self,
        x: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
    ) -> folo_world::Result<VelocityOutput> {
        let b = x.dims4()?.0;
        let reward = self
            .emit_reward
            .load(Ordering::Relaxed)
            .then(|| Tensor::zeros_with([b, 1], x.dtype(), x.device()))
            .transpose()?;
        Ok(VelocityOutput {
            velocity: Tensor::zeros_like(x)?,
            reward,
            done_logits: Some(Tensor::zeros_with([b, 2], x.dtype(), x.device())?),
            memory_out: None,
        })
    }
}

#[test]
fn batched_parity_discrete_continuous_and_memory() {
    // 1. Discrete pixel-space stateless & recurrent memory + branch_state + reset_from_rollout_state.
    for mem_ch in [0usize, 8] {
        let base = FlowWorldModel::new(
            tiny_cfg(16, 2, 5).with_reward_done(true).with_memory_channels(mem_ch),
            &mut Rng::seed(11),
        )
        .unwrap();
        randomize_zero_init_layers(&base, 101, 0.15);
        let (batch, sc, seed) =
            (4usize, SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.5), 777u64);
        let (frames, init_a) =
            (vec![synth_image(16, 16, 1), synth_image(16, 16, 2)], vec![Action::Discrete(3)]);
        let mut batched =
            BatchedRolloutEngine::new(clone_flow_model(&base, Device::Cpu), sc, batch, seed).unwrap();
        batched.reset_broadcast(&frames, &init_a, Some(seed)).unwrap();
        let mut singles: Vec<_> = (0..batch)
            .map(|_| {
                let mut e = RolloutEngine::new(clone_flow_model(&base, Device::Cpu), sc, seed).unwrap();
                e.reset_frames_with_actions(&frames, &init_a, Some(seed)).unwrap();
                e
            })
            .collect();
        let sched = [
            vec![Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(4)],
            vec![Action::Discrete(4), Action::Discrete(3), Action::Discrete(1), Action::Discrete(0)],
            vec![Action::Discrete(2), Action::Discrete(2), Action::Discrete(0), Action::Discrete(3)],
        ];
        for (t, acts) in sched.iter().enumerate() {
            let bs = batched.step_batch(acts).unwrap();
            let (b_rews, b_probs, b_dones, b_imgs) = (
                bs.rewards().unwrap().unwrap(),
                bs.done_probs().unwrap().unwrap(),
                bs.dones().unwrap().unwrap(),
                bs.frame_images().unwrap(),
            );
            for b in 0..batch {
                let ss = singles[b].step(&acts[b]).unwrap();
                assert_close(
                    &bs.frames.as_ref().unwrap().narrow(0, b, 1).unwrap(),
                    &ss.frame,
                    1e-4,
                    1e-4,
                    &format!("m={mem_ch} t={t} b={b} f"),
                );
                assert_close(
                    &bs.raw_latents.narrow(0, b, 1).unwrap(),
                    &ss.raw_latent,
                    1e-4,
                    1e-4,
                    &format!("m={mem_ch} t={t} b={b} r"),
                );
                assert!(
                    (b_rews[b] - ss.reward().unwrap().unwrap()).abs() < 1e-4
                        && (0.0..=1.0).contains(&b_probs[b])
                );
                assert_eq!(
                    (b_dones[b], bs.frame_image(b).unwrap(), bs.frame_image_checked(b).unwrap()),
                    (ss.done().unwrap().unwrap(), ss.frame_image().unwrap(), Some(b_imgs[b].clone()))
                );
            }
        }
        // branch_state(2) tightness & continuation + reset_from_rollout_state parity.
        let extracted = batched.state().branch_state(2).unwrap();
        assert_tight_dense(&extracted.context, "ctx");
        assert_tight_dense(&extracted.action_history, "ah");
        if let Some(ref m) = extracted.memory {
            assert_tight_dense(m, "mem");
        }
        let mut cont = RolloutEngine::new(clone_flow_model(&base, Device::Cpu), sc, 1).unwrap();
        cont.restore_state(extracted).unwrap();
        let sn = cont.step(&Action::Discrete(1)).unwrap();
        let bn = batched
            .step_batch(&[Action::Discrete(0), Action::Discrete(3), Action::Discrete(1), Action::Discrete(4)])
            .unwrap();
        assert_close(
            &bn.frames.as_ref().unwrap().narrow(0, 2, 1).unwrap(),
            &sn.frame,
            1e-4,
            1e-4,
            "branch cont",
        );

        let root = singles[1].fork_state();
        batched.reset_from_rollout_state(&root).unwrap();
        assert_eq!(
            (batched.state().step, batched.state().rng_counter, batched.state().seed),
            (root.step, root.rng_counter, root.seed)
        );
        let fs = singles[1].step(&Action::Discrete(4)).unwrap();
        let fb = batched
            .step_batch(&[Action::Discrete(4), Action::Discrete(0), Action::Discrete(4), Action::Discrete(2)])
            .unwrap();
        assert_close(
            &fb.frames.as_ref().unwrap().narrow(0, 0, 1).unwrap(),
            &fs.frame,
            1e-4,
            1e-4,
            "reset_from b0",
        );
        assert_close(
            &fb.frames.as_ref().unwrap().narrow(0, 2, 1).unwrap(),
            &fs.frame,
            1e-4,
            1e-4,
            "reset_from b2",
        );
    }

    // 2. Continuous actions with context_len in {2, 1} & clamp_output in {true, false}.
    for (ctx_len, clamp) in [(2usize, true), (1usize, true), (1usize, false)] {
        let base = FlowWorldModel::new(
            WorldModelConfig::new(
                WorldScale::TinyTest,
                [16, 16],
                ctx_len,
                WorldActionConfig::Continuous { dim: 3 },
            )
            .with_reward_done(true),
            &mut Rng::seed(23 + ctx_len as u64),
        )
        .unwrap();
        randomize_zero_init_layers(&base, 202 + ctx_len as u64, 0.15);
        let mut sc = SampleConfig::new(OdeSolver::Heun, 2).with_cfg_scale(1.4);
        sc.clamp_output = clamp;
        let frames = if ctx_len == 1 {
            vec![synth_image(16, 16, 5)]
        } else {
            vec![synth_image(16, 16, 5), synth_image(16, 16, 6)]
        };
        let init_a = if ctx_len == 1 { vec![] } else { vec![Action::Continuous(vec![0.25, -0.5, 0.75])] };
        let mut batched =
            BatchedRolloutEngine::new(clone_flow_model(&base, Device::Cpu), sc, 3, 314).unwrap();
        batched.reset_broadcast(&frames, &init_a, Some(314)).unwrap();
        let mut singles: Vec<_> = (0..3)
            .map(|_| {
                let mut e = RolloutEngine::new(clone_flow_model(&base, Device::Cpu), sc, 314).unwrap();
                e.reset_frames_with_actions(&frames, &init_a, Some(314)).unwrap();
                e
            })
            .collect();
        for acts in [
            vec![
                Action::Continuous(vec![0.0, 0.0, 0.0]),
                Action::Continuous(vec![1.0, -0.5, 0.25]),
                Action::Continuous(vec![-0.75, 0.5, -1.0]),
            ],
            vec![
                Action::Continuous(vec![0.3, -0.2, 0.8]),
                Action::Continuous(vec![-0.1, 0.9, -0.4]),
                Action::Continuous(vec![0.5, 0.5, 0.5]),
            ],
        ] {
            let bs = batched.step_batch(&acts).unwrap();
            let brew = bs.rewards().unwrap().unwrap();
            for b in 0..3 {
                let ss = singles[b].step(&acts[b]).unwrap();
                assert_close(
                    &bs.frames.as_ref().unwrap().narrow(0, b, 1).unwrap(),
                    &ss.frame,
                    1e-4,
                    1e-4,
                    "cont frame",
                );
                assert_close(
                    &bs.raw_latents.narrow(0, b, 1).unwrap(),
                    &ss.raw_latent,
                    1e-4,
                    1e-4,
                    "cont raw",
                );
                assert!((brew[b] - ss.reward().unwrap().unwrap()).abs() < 1e-4);
            }
        }
    }
}

#[test]
fn batched_parity_latent_flow_and_latents_only_planning() {
    for ctx_len in [2usize, 1usize] {
        let vae = tiny_vae(4, 4, 31);
        let flow = FlowWorldModel::new(
            tiny_cfg(32, ctx_len, 4).with_latent_channels(4).with_memory_channels(8).with_reward_done(true),
            &mut Rng::seed(32),
        )
        .unwrap();
        randomize_zero_init_layers(&flow, 303, 0.15);
        let base = LatentFlowWorldModel::new(flow, vae).unwrap();
        let sc = SampleConfig::new(OdeSolver::Euler, 2);
        let frames = if ctx_len == 1 {
            vec![synth_image(32, 32, 9)]
        } else {
            vec![synth_image(32, 32, 9), synth_image(32, 32, 10)]
        };
        let init_a = if ctx_len == 1 { vec![] } else { vec![Action::Discrete(1)] };
        let mut b_dec =
            BatchedRolloutEngine::new(clone_latent_model(&base, Device::Cpu), sc, 3, 888).unwrap();
        let mut b_lat =
            BatchedRolloutEngine::new(clone_latent_model(&base, Device::Cpu), sc, 3, 888).unwrap();
        b_dec.reset_broadcast(&frames, &init_a, Some(888)).unwrap();
        b_lat.reset_broadcast(&frames, &init_a, Some(888)).unwrap();
        let mut singles: Vec<_> = (0..3)
            .map(|_| {
                let mut e = RolloutEngine::new(clone_latent_model(&base, Device::Cpu), sc, 888).unwrap();
                e.reset_frames_with_actions(&frames, &init_a, Some(888)).unwrap();
                e
            })
            .collect();
        for acts in [
            vec![Action::Discrete(0), Action::Discrete(2), Action::Discrete(3)],
            vec![Action::Discrete(3), Action::Discrete(1), Action::Discrete(0)],
        ] {
            let ds = b_dec.step_batch(&acts).unwrap();
            let ls = b_lat.step_batch_latents(&acts).unwrap();
            assert!(ds.frames.is_some() && ls.frames.is_none() && ls.frame_image(0).is_err());
            assert_close(&ls.raw_latents, &ds.raw_latents, 1e-6, 1e-6, "raw");
            assert_close(&b_lat.state().context, &b_dec.state().context, 1e-6, 1e-6, "ctx");
            assert_close(
                b_lat.state().memory.as_ref().unwrap(),
                b_dec.state().memory.as_ref().unwrap(),
                1e-6,
                1e-6,
                "mem",
            );
            assert_eq!(
                (ls.rewards().unwrap(), ls.done_probs().unwrap(), ls.dones().unwrap()),
                (ds.rewards().unwrap(), ds.done_probs().unwrap(), ds.dones().unwrap())
            );
            assert_close(
                &b_lat.decode_latents(&ls.raw_latents).unwrap(),
                ds.frames.as_ref().unwrap(),
                1e-5,
                1e-5,
                "decode",
            );
            for b in 0..3 {
                let ss = singles[b].step(&acts[b]).unwrap();
                assert_close(
                    &ds.frames.as_ref().unwrap().narrow(0, b, 1).unwrap(),
                    &ss.frame,
                    1e-4,
                    1e-4,
                    "lat single",
                );
            }
        }
    }
}

#[test]
fn batched_fork_select_noise_helpers_validation_and_schema_flip() {
    // 1. Shared vs Independent noise, fork/restore determinism, and select_branches.
    let m = FlowWorldModel::new(tiny_cfg(16, 2, 4).with_memory_channels(8), &mut Rng::seed(51)).unwrap();
    randomize_zero_init_layers(&m, 505, 0.15);
    let mut eng = BatchedRolloutEngine::new(m, SampleConfig::new(OdeSolver::Euler, 2), 4, 42).unwrap();
    let frames = vec![synth_image(16, 16, 3), synth_image(16, 16, 4)];
    eng.reset_broadcast(&frames, &[Action::Discrete(1)], Some(42)).unwrap();
    let same = vec![Action::Discrete(2); 4];
    let f0 = eng.step_batch(&same).unwrap().frames.unwrap();
    for b in 1..4 {
        assert_close(&f0.narrow(0, b, 1).unwrap(), &f0.narrow(0, 0, 1).unwrap(), 1e-6, 1e-6, "shared");
    }

    let fork = eng.fork_state();
    let aa = [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)];
    let ab = [Action::Discrete(3), Action::Discrete(2), Action::Discrete(1), Action::Discrete(0)];
    let oa1 = eng.step_batch(&aa).unwrap().frames.unwrap();
    eng.restore_state(fork.clone()).unwrap();
    let ob = eng.step_batch(&ab).unwrap().frames.unwrap();
    assert!(
        oa1.narrow(0, 0, 1)
            .unwrap()
            .sub(&ob.narrow(0, 0, 1).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .fold(0.0f32, f32::max)
            > 1e-4
    );
    eng.restore_state(fork).unwrap();
    assert_close(&eng.step_batch(&aa).unwrap().frames.unwrap(), &oa1, 0.0, 0.0, "fork replay");

    let (pre_ctx, pre_mem) = (eng.state().context.clone(), eng.state().memory.clone().unwrap());
    eng.select_branches(&[3, 3, 0, 1]).unwrap();
    for (dst, src) in [(0, 3), (1, 3), (2, 0), (3, 1)] {
        assert_close(
            &eng.state().context.narrow(0, dst, 1).unwrap(),
            &pre_ctx.narrow(0, src, 1).unwrap(),
            0.0,
            0.0,
            "sel ctx",
        );
    }
    assert_close(
        &eng.state().memory.as_ref().unwrap().narrow(0, 0, 1).unwrap(),
        &pre_mem.narrow(0, 3, 1).unwrap(),
        0.0,
        0.0,
        "sel mem",
    );

    eng.reset_broadcast(&frames, &[Action::Discrete(1)], Some(42)).unwrap();
    eng.set_noise_mode(BatchedNoiseMode::Independent);
    let ind = eng.step_batch(&same).unwrap().raw_latents;
    assert!(
        ind.narrow(0, 0, 1)
            .unwrap()
            .sub(&ind.narrow(0, 1, 1).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .fold(0.0f32, f32::max)
            > 1e-3
    );

    // 2. Step helpers & validation errors.
    let step = BatchedRolloutStep {
        frames: Some(Tensor::zeros([4, 3, 4, 4])),
        raw_latents: Tensor::zeros([4, 3, 4, 4]),
        reward_tensor: Some(Tensor::from_slice(&[0.0f32, 1.0, -1.0, 2.0], [4, 1]).unwrap()),
        done_logits: Some(
            Tensor::from_slice(&[0.0f32, 0.0, 1e38, -1e38, -1e38, 1e38, 1000.0, 1001.0], [4, 2]).unwrap(),
        ),
        step: 1,
    };
    let (rews, probs, dones) = (
        step.rewards().unwrap().unwrap(),
        step.done_probs().unwrap().unwrap(),
        step.dones().unwrap().unwrap(),
    );
    assert!(
        (rews[1] - 1.0f32.exp_m1()).abs() < 1e-5
            && (probs[0] - 0.5).abs() < 1e-6
            && probs[1] == 0.0
            && probs[2] == 1.0
    );
    assert_eq!(dones, vec![DoneFlag::Running, DoneFlag::Running, DoneFlag::Terminated, DoneFlag::Terminated]);
    assert!(step.frame_image(4).is_err());

    for bad_r in [vec![0.0f32, f32::NAN], vec![0.0, f32::INFINITY], vec![0.0, 100.0]] {
        assert!(
            BatchedRolloutStep {
                frames: None,
                raw_latents: Tensor::zeros([2, 3, 4, 4]),
                reward_tensor: Some(Tensor::from_vec(bad_r, [2, 1]).unwrap()),
                done_logits: None,
                step: 1
            }
            .rewards()
            .is_err()
        );
    }
    for bad_d in [vec![f32::NAN, 0.0, 0.0, 1.0], vec![0.0, f32::INFINITY, 0.0, 1.0]] {
        let s = BatchedRolloutStep {
            frames: None,
            raw_latents: Tensor::zeros([2, 3, 4, 4]),
            reward_tensor: None,
            done_logits: Some(Tensor::from_vec(bad_d, [2, 2]).unwrap()),
            step: 1,
        };
        assert!(s.done_probs().is_err() && s.dones().is_err());
    }
    assert!(
        BatchedRolloutStep {
            frames: Some(Tensor::zeros([1, 3, 0, 4])),
            raw_latents: Tensor::zeros([1, 3, 4, 4]),
            reward_tensor: None,
            done_logits: None,
            step: 1
        }
        .frame_images()
        .is_err()
    );
    let mut raw_bad = vec![0.0f32; 2 * 3 * 16];
    raw_bad[53] = f32::NAN;
    let chk = BatchedRolloutStep {
        frames: Some(Tensor::zeros([2, 3, 4, 4])),
        raw_latents: Tensor::from_vec(raw_bad, [2, 3, 4, 4]).unwrap(),
        reward_tensor: None,
        done_logits: None,
        step: 1,
    };
    assert!(chk.frame_image_checked(0).unwrap().is_some() && chk.frame_image_checked(1).unwrap().is_none());

    let m2 = FlowWorldModel::new(tiny_cfg(16, 2, 3).with_memory_channels(4), &mut Rng::seed(7)).unwrap();
    assert!(
        BatchedRolloutEngine::new(clone_flow_model(&m2, Device::Cpu), SampleConfig::default(), 0, 1).is_err()
    );
    assert!(
        BatchedRolloutEngine::new(clone_flow_model(&m2, Device::Cpu), SampleConfig::default(), usize::MAX, 1)
            .is_err()
    );
    let mut e2 = BatchedRolloutEngine::new(m2, SampleConfig::new(OdeSolver::Euler, 1), 2, 1).unwrap();
    assert!(e2.step_batch(&[Action::Discrete(0)]).is_err());
    assert!(e2.step_batch(&[Action::Discrete(0), Action::Discrete(3)]).is_err());
    assert!(
        e2.select_branches(&[0]).is_err()
            && e2.select_branches(&[0, 2]).is_err()
            && e2.state().branch_state(2).is_err()
    );
    let z = Tensor::full_with([1, 3, 16, 16], 2.5, DType::F32, Device::Cpu).unwrap();
    let mut uc = SampleConfig::new(OdeSolver::Euler, 1);
    uc.clamp_output = false;
    assert!((e2.decode_latents(&z).unwrap().to_vec::<f32>().unwrap()[0] - 1.0).abs() < 1e-6);
    assert!((e2.decode_latents_with_config(&z, &uc).unwrap().to_vec::<f32>().unwrap()[0] - 2.5).abs() < 1e-6);

    let mut bad_s = e2.fork_state();
    bad_s.batch_size = 3;
    assert!(e2.restore_state(bad_s).is_err());
    let mut no_m = e2.fork_state();
    no_m.memory = None;
    assert!(e2.restore_state(no_m).is_err());
    let mut tiny_hw = e2.fork_state();
    tiny_hw.context = Tensor::zeros([2, 6, 4, 4]);
    tiny_hw.memory = Some(Tensor::zeros([2, 4, 0, 0]));
    assert!(e2.restore_state(tiny_hw).is_err());

    let mut ce = BatchedRolloutEngine::new(
        FlowWorldModel::new(
            WorldModelConfig::new(
                WorldScale::TinyTest,
                [16, 16],
                2,
                WorldActionConfig::Continuous { dim: 2 },
            ),
            &mut Rng::seed(8),
        )
        .unwrap(),
        SampleConfig::new(OdeSolver::Euler, 1),
        2,
        1,
    )
    .unwrap();
    assert!(
        ce.step_batch(&[Action::Continuous(vec![0.0, f32::NAN]), Action::Continuous(vec![0.0, 0.0])])
            .is_err()
    );

    // 3. Mid-stream schema flip rejected without mutating state.
    let mut sf = BatchedRolloutEngine::new(
        SchemaFlipWorldModel {
            cfg: tiny_cfg(8, 1, 2).with_reward_done(true),
            dev: Device::Cpu,
            emit_reward: AtomicBool::new(true),
        },
        SampleConfig::new(OdeSolver::Euler, 1),
        2,
        1,
    )
    .unwrap();
    let acts = [Action::Discrete(0), Action::Discrete(1)];
    assert!(sf.step_batch(&acts).unwrap().reward_tensor.is_some());
    sf.model().emit_reward.store(false, Ordering::Relaxed);
    assert!(sf.step_batch(&acts).is_err() && sf.state().step == 1);
    sf.model().emit_reward.store(true, Ordering::Relaxed);
    assert_eq!(sf.step_batch(&acts).unwrap().step, 2);
}
