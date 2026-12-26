//! Tests for recurrent spatial memory ([`SpatialMemoryCell`]), truncated BPTT training,
//! delayed-cue long-horizon recall, `.folo` IO / bit-exact resume, O(1) `RolloutState` branching,
//! and GPU `ForwardPlans::run_many` parity & replay.

mod bptt_self_forcing;
#[path = "../common/mod.rs"]
pub(crate) mod common;
#[path = "../common/memory.rs"]
mod memory_fixture;
mod rollout_and_contracts;

use memory_fixture::{assert_memory_swap, delayed_cue_dataset, eval_delayed_cue, train_delayed_cue};
use std::sync::Mutex;

use common::{
    assert_close, bits, gpu_f16, perturb_layers, state_bits, stop_after_epoch, tiny_cfg, tiny_train_cfg,
};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::Module;
use folo_nn::io::FoloFile;
use folo_test_support::TestDir;
use folo_world::{
    FlowWorldModel, OdeSolver, SampleConfig, SpatialMemoryCell, VelocityOutput, WorldActionConfig,
    WorldModel, WorldModelConfig, WorldScale, WorldTrainConfig, WorldTrainer, WorldWeightsMeta,
    export_world_f16, load_world_weights, load_world_weights_from_bytes,
    sample_next_frame_from_noise_with_memory, save_world_weights, write_world_weights_to_bytes,
};

#[test]
fn config_memory_channels_cell_finite_diff_and_ode_substep_contract() {
    let base_cfg =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 });
    let bj = serde_json::to_string(&base_cfg).unwrap();
    assert!(
        !bj.contains("memory_channels")
            && serde_json::from_str::<WorldModelConfig>(&bj).unwrap().memory_channels == 0
    );
    for v in [0usize, 4, 8, 16, 32, 64, 512] {
        assert!(base_cfg.clone().with_memory_channels(v).validate().is_ok());
    }
    for inv in [1usize, 2, 3, 5, 6, 7, 12, 520, 1024, usize::MAX] {
        assert!(base_cfg.clone().with_memory_channels(inv).validate().is_err());
    }
    for (fc, mc) in [(8, 520), (usize::MAX, 16), (1_000_000, 64)] {
        assert!(SpatialMemoryCell::new(fc, mc, &mut Rng::seed(1)).is_err());
    }
    let mem_cfg = base_cfg.clone().with_memory_channels(64);
    assert!(!base_cfg.same_architecture(&mem_cfg));
    assert_eq!(
        serde_json::from_str::<WorldModelConfig>(&serde_json::to_string(&mem_cfg).unwrap()).unwrap(),
        mem_cfg
    );

    // SpatialMemoryCell zero-init + 2-step ConvGRU finite-difference gradient check.
    let mut rng = Rng::seed(17);
    let cell = SpatialMemoryCell::new(8, 4, &mut rng).unwrap();
    let (feat, h0) =
        (Tensor::randn([1, 8, 2, 2], 0.0, 0.5, &mut rng), Tensor::randn([1, 4, 2, 2], 0.0, 0.5, &mut rng));
    let (fo, h1) = cell.forward(&feat, &h0).unwrap();
    assert_close(&fo, &feat, 1e-6, 1e-6, "zero-init");
    assert!(h1.dims() == [1, 4, 2, 2] && bits(&h1) != bits(&h0));
    {
        let _g = no_grad();
        cell.fuse_out.weight.copy_from(&Tensor::randn([8, 4, 1, 1], 0.0, 0.4, &mut rng)).unwrap();
        if let Some(ref b) = cell.fuse_out.bias {
            b.copy_from(&Tensor::randn([8], 0.0, 0.2, &mut rng)).unwrap();
        }
    }
    let (f1, f2, h_in) = (
        Tensor::randn([1, 8, 2, 2], 0.0, 0.4, &mut rng).requires_grad_(),
        Tensor::randn([1, 8, 2, 2], 0.0, 0.4, &mut rng).requires_grad_(),
        Tensor::randn([1, 4, 2, 2], 0.0, 0.4, &mut rng).requires_grad_(),
    );
    let (wp, wh) =
        (Tensor::randn([1, 8, 2, 2], 0.0, 0.5, &mut rng), Tensor::randn([1, 4, 2, 2], 0.0, 0.5, &mut rng));
    let eval = |a: &Tensor, b: &Tensor, h: &Tensor| {
        let (y1, h1s) = cell.forward(a, h).unwrap();
        let (y2, h2s) = cell.forward(b, &h1s).unwrap();
        y1.mul(&wp)
            .unwrap()
            .sum_all()
            .unwrap()
            .add(&y2.mul(&wp).unwrap().sum_all().unwrap())
            .unwrap()
            .add(&h2s.mul(&wh).unwrap().sum_all().unwrap())
            .unwrap()
    };
    let grads = eval(&f1, &f2, &h_in).backward().unwrap();
    for (n, p) in cell.named_parameters() {
        let v = grads.get(&p).unwrap().to_vec::<f32>().unwrap();
        assert!(v.iter().all(|x| x.is_finite()) && v.iter().any(|x| x.abs() > 1e-6), "{n}");
    }
    for (label, target, is_h) in [("h_in", &h_in, true), ("f1", &f1, false)] {
        let (ana, base) =
            (grads.get(target).unwrap().to_vec::<f32>().unwrap(), target.detach().to_vec::<f32>().unwrap());
        for idx in 0..base.len().min(8) {
            let (mut p, mut m) = (base.clone(), base.clone());
            p[idx] += 1e-3;
            m[idx] -= 1e-3;
            let (tp, tm) =
                (Tensor::from_vec(p, target.dims()).unwrap(), Tensor::from_vec(m, target.dims()).unwrap());
            let (lp, lm) = if is_h {
                (
                    eval(&f1.detach(), &f2.detach(), &tp).item::<f32>().unwrap(),
                    eval(&f1.detach(), &f2.detach(), &tm).item::<f32>().unwrap(),
                )
            } else {
                (
                    eval(&tp, &f2.detach(), &h_in.detach()).item::<f32>().unwrap(),
                    eval(&tm, &f2.detach(), &h_in.detach()).item::<f32>().unwrap(),
                )
            };
            let fd = (lp - lm) / 2e-3;
            assert!((ana[idx] - fd).abs() < 5e-3 + 2e-2 * fd.abs(), "{label}[{idx}]: {} vs {fd}", ana[idx]);
        }
    }

    // ODE substeps all read identical incoming h_{t-1} and emit final conditioned memory_out.
    struct Spy {
        cfg: WorldModelConfig,
        seen: Mutex<Vec<f32>>,
        calls: Mutex<u32>,
    }
    impl Module for Spy {}
    impl WorldModel for Spy {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn memory_shape(&self, b: usize, hw: [usize; 2]) -> Option<[usize; 4]> {
            Some([b, 4, hw[0] / 8, hw[1] / 8])
        }
        fn predict_velocity(
            &self,
            x: &Tensor,
            c: &Tensor,
            t: &Tensor,
            u: &Tensor,
            a: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            self.predict_velocity_with_memory(x, c, t, u, a, None)
        }
        fn predict_velocity_with_memory(
            &self,
            x: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            a: &Tensor,
            mem: Option<&Tensor>,
        ) -> folo_world::Result<VelocityOutput> {
            self.seen.lock().unwrap().push(mem.unwrap().to_vec::<f32>()?[0]);
            let mut c = self.calls.lock().unwrap();
            *c += 1;
            let (_, _, h, w) = x.dims4()?;
            let tag = (*c as f32) * 100.0 + (a.to_vec::<u32>()?[0] as f32);
            Ok(VelocityOutput {
                velocity: Tensor::zeros_like(x)?,
                reward: None,
                done_logits: None,
                memory_out: Some(Tensor::full_with(
                    [1, 4, h / 8, w / 8],
                    tag as f64,
                    DType::F32,
                    x.device(),
                )?),
            })
        }
    }
    let scfg = tiny_cfg(16, 2, 4).with_memory_channels(4);
    let (ctx, z0, act, hp) = (
        Tensor::zeros([1, 6, 16, 16]),
        Tensor::zeros([1, 3, 16, 16]),
        Tensor::from_slice(&[2u32], [1]).unwrap(),
        Tensor::full_with([1, 4, 2, 2], 7.25, DType::F32, Device::Cpu).unwrap(),
    );
    for (solver, steps, cfg_s, calls, tag) in [
        (OdeSolver::Euler, 3, 1.0, 3, 302.0),
        (OdeSolver::Euler, 3, 1.5, 6, 502.0),
        (OdeSolver::Midpoint, 2, 1.0, 4, 402.0),
        (OdeSolver::Heun, 2, 1.0, 3, 302.0),
    ] {
        let spy = Spy { cfg: scfg.clone(), seen: Mutex::new(Vec::new()), calls: Mutex::new(0) };
        let out = sample_next_frame_from_noise_with_memory(
            &spy,
            &ctx,
            &act,
            &z0,
            Some(&hp),
            &SampleConfig::new(solver, steps).with_cfg_scale(cfg_s),
        )
        .unwrap();
        let seen = spy.seen.lock().unwrap();
        assert!(seen.len() == calls && seen.iter().all(|&v| (v - 7.25).abs() < 1e-6));
        assert!((out.memory.unwrap().to_vec::<f32>().unwrap()[0] - tag).abs() < 1e-5);
    }
}

#[test]
fn delayed_cue_memory_recall_beats_stateless_and_passes_pure_memory_control() {
    let (ds, red, blue, gray) = delayed_cue_dataset(8, "noop");
    let baseline = tiny_cfg(8, 2, 2).with_memory_channels(0);
    let (smse, spsnr, _, _) = eval_delayed_cue(&train_delayed_cue(&ds, baseline, 85), &red, &blue);
    let mem_model = train_delayed_cue(&ds, tiny_cfg(8, 2, 2).with_memory_channels(16), 85);
    let (mmse, mpsnr, mred, mblue) = eval_delayed_cue(&mem_model, &red, &blue);
    assert!(
        mmse < smse * 0.5 && mpsnr > spsnr + 3.0 && mred > 60.0 && mblue < -60.0,
        "mmse={mmse} smse={smse} mpsnr={mpsnr} spsnr={spsnr}"
    );

    assert_memory_swap(&mem_model, &red, &blue, &gray, [1, 16, 1, 1]);
}

#[test]
fn weights_io_f16_and_bit_exact_bptt_resume() {
    let dir = TestDir::new("world-memory-io");
    let cfg = tiny_cfg(16, 2, 4).with_memory_channels(16).with_reward_done(true);
    let mut rng = Rng::seed(77);
    let model = FlowWorldModel::new(cfg.clone(), &mut rng).unwrap();
    perturb_layers(&model, 77, 0.2, &["out_conv.", "fuse_out"]);
    let meta = WorldWeightsMeta::new(cfg, OdeSolver::Euler, 2, None).unwrap();

    let (x, ctx, t, tau, act, h_in) = (
        Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng),
        Tensor::randn([1, 6, 16, 16], 0.0, 0.5, &mut rng),
        Tensor::from_slice(&[0.25f32], [1]).unwrap(),
        Tensor::from_slice(&[0.0f32], [1]).unwrap(),
        Tensor::from_slice(&[1u32, 3], [1, 2]).unwrap(),
        Tensor::randn([1, 16, 2, 2], 0.0, 0.5, &mut rng),
    );
    let want = model.predict_velocity_with_memory(&x, &ctx, &t, &tau, &act, Some(&h_in)).unwrap();

    let w_path = dir.path().join("mem.folo");
    save_world_weights(&w_path, &model, &meta, None).unwrap();
    for (loaded, lm) in [
        load_world_weights(&w_path).unwrap(),
        load_world_weights_from_bytes(write_world_weights_to_bytes(&model, &meta, None).unwrap()).unwrap(),
    ] {
        assert_eq!(lm.model.memory_channels, 16);
        let got = loaded.predict_velocity_with_memory(&x, &ctx, &t, &tau, &act, Some(&h_in)).unwrap();
        assert_eq!(
            (bits(&got.velocity), bits(got.memory_out.as_ref().unwrap())),
            (bits(&want.velocity), bits(want.memory_out.as_ref().unwrap()))
        );
    }

    let f16_path = dir.path().join("mem_f16.folo");
    export_world_f16(&f16_path, &model, &meta, None).unwrap();
    assert!(!FoloFile::open(&f16_path).unwrap().file_metadata().fused());
    let (mut f16_m, f16_meta) = load_world_weights(&f16_path).unwrap();
    assert_eq!(f16_meta.model.memory_channels, 16);
    let up = f16_m.predict_velocity_with_memory(&x, &ctx, &t, &tau, &act, Some(&h_in)).unwrap();
    assert_close(&up.velocity, &want.velocity, 2e-2, 2e-2, "f16 vel");
    assert_close(up.memory_out.as_ref().unwrap(), want.memory_out.as_ref().unwrap(), 2e-2, 2e-2, "f16 mem");
    if let Some(dev) = gpu_f16() {
        f16_m.to_dtype(DType::F16).unwrap();
        f16_m.to_device(dev).unwrap();
        let gf = f16_m
            .predict_velocity_with_memory(
                &x.to_dtype(DType::F16).unwrap().to_device(dev).unwrap(),
                &ctx.to_dtype(DType::F16).unwrap().to_device(dev).unwrap(),
                &t.to_dtype(DType::F16).unwrap().to_device(dev).unwrap(),
                &tau.to_dtype(DType::F16).unwrap().to_device(dev).unwrap(),
                &act.to_device(dev).unwrap(),
                Some(&h_in.to_dtype(DType::F16).unwrap().to_device(dev).unwrap()),
            )
            .unwrap();
        assert_close(&gf.velocity, &want.velocity, 3e-2, 3e-2, "gpu f16 vel");
        assert_close(
            gf.memory_out.as_ref().unwrap(),
            want.memory_out.as_ref().unwrap(),
            3e-2,
            3e-2,
            "gpu f16 mem",
        );
    }

    // Bit-exact WorldTrainer::resume with memory_channels=16 + bptt_steps=4 + mismatch rejection.
    let (ds, _, _, _) = delayed_cue_dataset(16, "noop");
    let bcfg = WorldTrainConfig {
        model: tiny_cfg(16, 2, 2).with_memory_channels(16),
        lr0: 1e-3,
        bptt_steps: 4,
        seed: 123,
        ..tiny_train_cfg(16, 2, 2, 2)
    };
    let mut full = WorldTrainer::new(bcfg.clone(), ds.clone(), None).unwrap();
    let sfull = full.train().unwrap();

    let rdir = dir.path().join("resume_run");
    let s1 = stop_after_epoch(
        WorldTrainer::new(
            WorldTrainConfig { save_dir: Some(rdir.clone()), ..bcfg.clone() },
            ds.clone(),
            None,
        )
        .unwrap(),
        1,
    );
    assert!(s1.epochs_completed == 1 && s1.stopped);
    let ckpt = rdir.join("weights/last.folo");
    assert!(
        WorldTrainer::resume(&ckpt, WorldTrainConfig { bptt_steps: 2, ..bcfg.clone() }, ds.clone(), None)
            .is_err()
    );
    let mut bad_mem = bcfg.clone();
    bad_mem.model.memory_channels = 8;
    assert!(WorldTrainer::resume(&ckpt, bad_mem, ds.clone(), None).is_err());
    let mut res = WorldTrainer::resume(&ckpt, bcfg, ds, None).unwrap();
    assert_eq!(
        (res.train().unwrap().final_train_loss.total.to_bits(), state_bits(res.model())),
        (sfull.final_train_loss.total.to_bits(), state_bits(full.model()))
    );
}

#[test]
fn chrono_horizon_and_write_gate_retention() {
    let cell_chrono = SpatialMemoryCell::new_with_horizon(16, 16, 900, &mut Rng::seed(5101)).unwrap();
    let cell_legacy = SpatialMemoryCell::new(16, 16, &mut Rng::seed(5101)).unwrap();
    assert_eq!((cell_chrono.max_horizon_steps(), cell_legacy.max_horizon_steps()), (900, 0));
    assert!(SpatialMemoryCell::new_with_horizon(16, 16, 2, &mut Rng::seed(1)).is_err());

    {
        let _ng = no_grad();
        for c in [&cell_chrono, &cell_legacy] {
            if let Some(ref b) = c.proj_in.bias {
                b.copy_from(&Tensor::zeros(b.dims())).unwrap();
            }
            if let Some(ref b) = c.cand_conv.bias {
                b.copy_from(&Tensor::zeros(b.dims())).unwrap();
            }
        }
    }
    let mut rng = Rng::seed(5102);
    let h0 = Tensor::randn([1, 16, 2, 2], 0.0, 1.0, &mut rng);
    let blank = Tensor::zeros([1, 16, 2, 2]);
    let gate_05 = Tensor::full_with([1, 1, 2, 2], 0.05, DType::F32, Device::Cpu).unwrap();

    let (mut hl, mut hc, mut hg) = (h0.clone(), h0.clone(), h0.clone());
    {
        let _ng = no_grad();
        for _ in 0..300 {
            hl = cell_legacy.forward(&blank, &hl).unwrap().1;
            hc = cell_chrono.forward_gated(&blank, Some(&hc), None).unwrap().1;
            hg = cell_chrono.forward_gated(&blank, Some(&hg), Some(&gate_05)).unwrap().1;
        }
    }
    let slow = |t: &Tensor| t.narrow(1, 8, 8).unwrap().to_vec::<f32>().unwrap();
    let cos = |a: &[f32], b: &[f32]| -> f32 {
        let (dot, na, nb) = a.iter().zip(b).fold((0.0f64, 0.0f64, 0.0f64), |(d, x, y), (&u, &v)| {
            (d + f64::from(u) * f64::from(v), x + f64::from(u).powi(2), y + f64::from(v).powi(2))
        });
        let denom = na.sqrt() * nb.sqrt();
        if denom == 0.0 { 0.0 } else { (dot / denom) as f32 }
    };
    let h0_s = slow(&h0);
    let leg_ratio =
        slow(&hl).iter().map(|v| v * v).sum::<f32>().sqrt() / h0_s.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(leg_ratio < 1e-5, "legacy decayed ratio {leg_ratio} >= 1e-5");
    assert!(cos(&h0_s, &slow(&hc)) > 0.50, "chrono 300-step slow-lane cos <= 0.50");
    assert!(cos(&h0_s, &slow(&hg)) > 0.90, "chrono + write_gate=0.05 slow-lane cos <= 0.90");
}
