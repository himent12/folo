//! Tests for device-resident recurrent spatial memory ([`SpatialMemoryCell`]), truncated BPTT
//! training, delayed-cue long-horizon recall, `.folo` IO / bit-exact resume, O(1) `RolloutState`
//! branching, and GPU `ForwardPlans::run_many` parity & replay.

mod bptt_self_forcing;
mod rollout_and_contracts;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{Action, ActionSpace, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_nn::io::FoloFile;
use folo_test_support::TestDir;
use folo_world::{
    FlowObjectiveConfig, FlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, SpatialMemoryCell,
    VelocityOutput, WorldActionConfig, WorldModel, WorldModelConfig, WorldOptimizerChoice, WorldScale,
    WorldTrainConfig, WorldTrainer, WorldWeightsMeta, export_world_f16, load_world_weights,
    load_world_weights_from_bytes, sample_next_frame_from_noise_with_memory, save_world_weights,
    write_world_weights_to_bytes,
};

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_device(Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let g = got.to_device(Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
    let w = want.to_device(Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        assert!(
            (a - b).abs() <= atol + rtol * b.abs(),
            "{label}[{i}]: got {a}, want {b} (atol {atol}, rtol {rtol})"
        );
    }
}

fn gpu() -> Option<Device> {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU memory test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU memory test on software adapter {}", ctx.summary().name);
        return None;
    }
    folo_gpu::init().ok()
}

#[test]
fn config_memory_channels_validation_serde_and_cell_finite_diff() {
    // Default memory_channels == 0 must omit field from JSON (100% backwards-compatible).
    let base_cfg =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 });
    assert_eq!(base_cfg.memory_channels, 0);
    let base_json = serde_json::to_string(&base_cfg).unwrap();
    assert!(!base_json.contains("memory_channels"), "zero memory_channels should be skipped in JSON");
    let parsed: WorldModelConfig = serde_json::from_str(&base_json).unwrap();
    assert_eq!(parsed.memory_channels, 0);

    // Valid memory_channels values pass; invalid or oversized values fail cleanly before allocation.
    for valid in [0usize, 4, 8, 16, 32, 64, 512] {
        assert!(base_cfg.clone().with_memory_channels(valid).validate().is_ok(), "valid={valid}");
    }
    for invalid in [1usize, 2, 3, 5, 6, 7, 12, 520, 1024, usize::MAX] {
        assert!(
            base_cfg.clone().with_memory_channels(invalid).validate().is_err(),
            "invalid={invalid} should be rejected for Nano"
        );
    }
    assert!(SpatialMemoryCell::new(8, 520, &mut Rng::seed(1)).is_err());
    assert!(SpatialMemoryCell::new(usize::MAX, 16, &mut Rng::seed(1)).is_err());
    assert!(SpatialMemoryCell::new(1_000_000, 64, &mut Rng::seed(1)).is_err());

    let mem_cfg = base_cfg.clone().with_memory_channels(64);
    assert!(!base_cfg.same_architecture(&mem_cfg));
    let mem_json = serde_json::to_string(&mem_cfg).unwrap();
    assert!(mem_json.contains("\"memory_channels\":64"));
    let back: WorldModelConfig = serde_json::from_str(&mem_json).unwrap();
    assert_eq!(back, mem_cfg);

    // SpatialMemoryCell: zero-init fuse_out preserves feat exactly at step 0.
    let mut rng = Rng::seed(17);
    let cell = SpatialMemoryCell::new(8, 4, &mut rng).unwrap();
    let feat = Tensor::randn([1, 8, 2, 2], 0.0, 0.5, &mut rng);
    let h0 = Tensor::randn([1, 4, 2, 2], 0.0, 0.5, &mut rng);
    let (feat_out, h1) = cell.forward(&feat, &h0).unwrap();
    assert_close(&feat_out, &feat, 1e-6, 1e-6, "zero-init fuse_out must preserve feat");
    assert_eq!(h1.dims(), [1, 4, 2, 2]);
    assert_ne!(bits(&h1), bits(&h0), "ConvGRU must update h_next");

    // Finite-difference gradient check across a 2-step ConvGRU unroll (`h0 -> h1 -> h2`).
    {
        let _g = no_grad();
        cell.fuse_out.weight.copy_from(&Tensor::randn([8, 4, 1, 1], 0.0, 0.4, &mut rng)).unwrap();
        if let Some(ref b) = cell.fuse_out.bias {
            b.copy_from(&Tensor::randn([8], 0.0, 0.2, &mut rng)).unwrap();
        }
    }
    let f1 = Tensor::randn([1, 8, 2, 2], 0.0, 0.4, &mut rng).requires_grad_();
    let f2 = Tensor::randn([1, 8, 2, 2], 0.0, 0.4, &mut rng).requires_grad_();
    let h_in = Tensor::randn([1, 4, 2, 2], 0.0, 0.4, &mut rng).requires_grad_();
    let w_probe = Tensor::randn([1, 8, 2, 2], 0.0, 0.5, &mut rng);
    let w_h = Tensor::randn([1, 4, 2, 2], 0.0, 0.5, &mut rng);

    let eval_scalar = |feat1: &Tensor, feat2: &Tensor, h_prev: &Tensor| -> Tensor {
        let (y1, h1_s) = cell.forward(feat1, h_prev).unwrap();
        let (y2, h2_s) = cell.forward(feat2, &h1_s).unwrap();
        y1.mul(&w_probe)
            .unwrap()
            .sum_all()
            .unwrap()
            .add(&y2.mul(&w_probe).unwrap().sum_all().unwrap())
            .unwrap()
            .add(&h2_s.mul(&w_h).unwrap().sum_all().unwrap())
            .unwrap()
    };

    let loss = eval_scalar(&f1, &f2, &h_in);
    let grads = loss.backward().unwrap();

    // Every parameter of SpatialMemoryCell must receive non-zero finite gradients.
    for (name, p) in cell.named_parameters() {
        let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad for {name}"));
        let vals = g.to_vec::<f32>().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()), "non-finite grad in {name}");
        assert!(vals.iter().any(|v| v.abs() > 1e-6), "zero grad in {name}");
    }

    // Central finite differences on h_in and f1 (proves gradients flow back through h2 -> h1 -> h0 and f1).
    let eps = 1e-3f32;
    for (label, target, is_h) in [("h_in", &h_in, true), ("f1", &f1, false)] {
        let analytic = grads.get(target).unwrap().to_vec::<f32>().unwrap();
        let base = target.detach().to_vec::<f32>().unwrap();
        for idx in 0..base.len().min(8) {
            let mut plus = base.clone();
            let mut minus = base.clone();
            plus[idx] += eps;
            minus[idx] -= eps;
            let tp = Tensor::from_vec(plus, target.dims()).unwrap();
            let tm = Tensor::from_vec(minus, target.dims()).unwrap();
            let (lp, lm) = if is_h {
                (
                    eval_scalar(&f1.detach(), &f2.detach(), &tp).item::<f32>().unwrap(),
                    eval_scalar(&f1.detach(), &f2.detach(), &tm).item::<f32>().unwrap(),
                )
            } else {
                (
                    eval_scalar(&tp, &f2.detach(), &h_in.detach()).item::<f32>().unwrap(),
                    eval_scalar(&tm, &f2.detach(), &h_in.detach()).item::<f32>().unwrap(),
                )
            };
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (analytic[idx] - fd).abs() < 5e-3 + 2e-2 * fd.abs(),
                "finite-diff mismatch {label}[{idx}]: analytic={}, fd={fd}",
                analytic[idx]
            );
        }
    }
}

#[test]
fn ode_substeps_read_same_incoming_memory_and_emit_final_conditioned_memory() {
    struct SpyMemoryModel {
        cfg: WorldModelConfig,
        seen_in: Mutex<Vec<f32>>,
        call_counter: Mutex<u32>,
    }
    impl Module for SpyMemoryModel {}
    impl WorldModel for SpyMemoryModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
            Some([batch, 4, latent_hw[0] / 8, latent_hw[1] / 8])
        }
        fn predict_velocity(
            &self,
            x_t: &Tensor,
            context: &Tensor,
            t: &Tensor,
            tau: &Tensor,
            action: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            self.predict_velocity_with_memory(x_t, context, t, tau, action, None)
        }
        fn predict_velocity_with_memory(
            &self,
            x_t: &Tensor,
            _context: &Tensor,
            _t: &Tensor,
            _tau: &Tensor,
            action: &Tensor,
            memory: Option<&Tensor>,
        ) -> folo_world::Result<VelocityOutput> {
            let in_val = memory.expect("incoming memory").to_vec::<f32>()?[0];
            self.seen_in.lock().unwrap().push(in_val);
            let mut c = self.call_counter.lock().unwrap();
            *c += 1;
            let act_id = action.to_vec::<u32>()?[0];
            // Encode `(call_index, act_id)` so we can verify conditioned vs unconditioned and final step.
            let tag = (*c as f32) * 100.0 + (act_id as f32);
            let (_, _, h, w) = x_t.dims4()?;
            let mem_out = Tensor::full_with([1, 4, h / 8, w / 8], tag as f64, DType::F32, x_t.device())?;
            Ok(VelocityOutput {
                velocity: Tensor::zeros_like(x_t)?,
                reward: None,
                done_logits: None,
                memory_out: Some(mem_out),
            })
        }
    }

    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_memory_channels(4);
    let ctx = Tensor::zeros([1, 6, 16, 16]);
    let z0 = Tensor::zeros([1, 3, 16, 16]);
    let act = Tensor::from_slice(&[2u32], [1]).unwrap();
    let h_prev = Tensor::full_with([1, 4, 2, 2], 7.25, DType::F32, Device::Cpu).unwrap();

    for (solver, steps, cfg_scale, expect_calls, expect_final_tag) in [
        // 3-step Euler without CFG: 3 calls, final conditioned is call #3 with act=2 -> 302.0.
        (OdeSolver::Euler, 3, 1.0f32, 3usize, 302.0f32),
        // 3-step Euler with CFG=1.5: 6 calls (cond=1,3,5; uncond=2,4,6), final cond is call #5 -> 502.0.
        (OdeSolver::Euler, 3, 1.5f32, 6usize, 502.0f32),
        // 2-step Midpoint without CFG: 4 calls, final cond is call #4 -> 402.0.
        (OdeSolver::Midpoint, 2, 1.0f32, 4usize, 402.0f32),
        // 2-step Heun without CFG: 3 calls (step0=2, final step1=1 Euler), final cond is call #3 -> 302.0.
        (OdeSolver::Heun, 2, 1.0f32, 3usize, 302.0f32),
    ] {
        let spy =
            SpyMemoryModel { cfg: cfg.clone(), seen_in: Mutex::new(Vec::new()), call_counter: Mutex::new(0) };
        let scfg = SampleConfig::new(solver, steps).with_cfg_scale(cfg_scale);
        let out =
            sample_next_frame_from_noise_with_memory(&spy, &ctx, &act, &z0, Some(&h_prev), &scfg).unwrap();
        let seen = spy.seen_in.lock().unwrap().clone();
        assert_eq!(seen.len(), expect_calls, "{solver:?} steps={steps} cfg={cfg_scale}");
        assert!(
            seen.iter().all(|&v| (v - 7.25).abs() < 1e-6),
            "every ODE substep must read the SAME incoming h_{{t-1}}=7.25, got {seen:?}"
        );
        let got_tag = out.memory.expect("memory_out").to_vec::<f32>().unwrap()[0];
        assert!(
            (got_tag - expect_final_tag).abs() < 1e-5,
            "{solver:?} steps={steps} cfg={cfg_scale}: got final memory tag {got_tag}, expected {expect_final_tag}"
        );
    }
}

/// Build the delayed-cue recall dataset:
/// - `f0`: cue frame (bright RED or bright BLUE)
/// - `f1..=f6`: 6 identical neutral gray frames (longer than `context_len = 2`, so stateless models
///   cannot know which cue appeared at `f0` when predicting `f7` from `[f5, f6]`)
/// - `f7`: reveal frame matching the `f0` cue color (RED or BLUE)
/// - `f8..=f9`: neutral gray frames
fn build_delayed_cue_dataset(size: u32) -> (Arc<InMemoryWorldDataset>, Image, Image, Image) {
    let red = Image::new(size, size, [230, 30, 30]);
    let blue = Image::new(size, size, [30, 30, 230]);
    let gray = Image::new(size, size, [128, 128, 128]);

    let make_ep = |id: &str, cue: &Image| InMemoryEpisode {
        id: id.into(),
        frames: vec![
            cue.clone(),  // f0: cue
            gray.clone(), // f1: neutral
            gray.clone(), // f2: neutral
            gray.clone(), // f3: neutral
            gray.clone(), // f4: neutral
            gray.clone(), // f5: neutral
            gray.clone(), // f6: neutral
            cue.clone(),  // f7: reveal! (5 frames past context_len=2 window!)
            gray.clone(), // f8: neutral
            gray.clone(), // f9: neutral
        ],
        transitions: EpisodeTransitions {
            // Identical action sequence for RED and BLUE episodes: `0` during the 6-frame neutral
            // corridor and `1` ("reveal") at transition 6 (`f6 -> f7`). Because `[f5, f6]` and `[0, 1]`
            // are bit-identical for RED and BLUE, a stateless Markov model is information-theoretically
            // blind to the cue at `f0` and must guess the 50/50 average.
            actions_discrete: vec![0, 0, 0, 0, 0, 0, 1, 0, 0],
            actions_continuous: Vec::new(),
            rewards: None,
            dones: None,
        },
        meta_json: None,
    };

    let ds = Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: ActionSpace::Discrete { names: vec!["step".into(), "noop".into()] },
        fps: 10.0,
        resolution: [size, size],
        has_rewards: false,
        has_dones: false,
        episodes: vec![make_ep("red_0", &red), make_ep("blue_0", &blue)],
    });
    (ds, red, blue, gray)
}

fn frame_mse_and_psnr(pred: &Image, target: &Image) -> (f64, f64) {
    assert_eq!(pred.data.len(), target.data.len());
    let mut sum_sq = 0.0f64;
    for (&a, &b) in pred.data.iter().zip(&target.data) {
        let d = (a as f64 - b as f64) / 255.0;
        sum_sq += d * d;
    }
    let mse = sum_sq / (pred.data.len() as f64);
    let psnr = if mse <= 1e-12 { 100.0 } else { -10.0 * mse.log10() };
    (mse, psnr)
}

fn eval_delayed_cue_rollout(model: &FlowWorldModel, red: &Image, blue: &Image) -> (f64, f64, f32, f32) {
    let clone_m = {
        let m = model.clone_structure(1).unwrap();
        let _g = no_grad();
        for (d, s) in m.named_tensors().iter().zip(model.named_tensors()) {
            d.tensor.copy_from(&s.tensor).unwrap();
        }
        m
    };
    let mut engine = RolloutEngine::new(clone_m, SampleConfig::new(OdeSolver::Euler, 1), 9001).unwrap();
    let mut total_mse = 0.0f64;
    let mut rb_diffs = [0.0f32; 2];

    for (idx, cue) in [red, blue].iter().enumerate() {
        engine.reset_frames(std::slice::from_ref(*cue), Some(9001)).unwrap();
        let mut f7_img = None;
        for step in 0..7 {
            let act = if step == 6 { Action::Discrete(1) } else { Action::Discrete(0) };
            let out = engine.step(&act).unwrap();
            if step == 6 {
                f7_img = Some(out.frame_image().unwrap());
            }
        }
        let pred7 = f7_img.expect("frame 7");
        let (mse, _) = frame_mse_and_psnr(&pred7, cue);
        total_mse += mse;
        let pixels = (pred7.width * pred7.height) as f32;
        let mut r_sum = 0.0f32;
        let mut b_sum = 0.0f32;
        for rgb in pred7.data.as_chunks::<3>().0 {
            r_sum += rgb[0] as f32;
            b_sum += rgb[2] as f32;
        }
        rb_diffs[idx] = (r_sum - b_sum) / pixels;
    }
    let mean_mse = total_mse * 0.5;
    let psnr = if mean_mse <= 1e-12 { 100.0 } else { -10.0 * mean_mse.log10() };
    (mean_mse, psnr, rb_diffs[0], rb_diffs[1])
}

#[test]
fn delayed_cue_memory_recall_beats_stateless_baseline() {
    let t_start = std::time::Instant::now();
    let (ds, red, blue, gray) = build_delayed_cue_dataset(8);

    let train_variant = |memory_channels: usize| -> (FlowWorldModel, f32) {
        let model_cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            2,
            WorldActionConfig::Discrete { num_actions: 2 },
        )
        .with_memory_channels(memory_channels);
        let flow_cfg = FlowObjectiveConfig {
            t_zero_prob: 1.0,
            x1_loss_weighting: true,
            l1_loss_weight: 0.0,
            edge_loss_weight: 0.0,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            ..FlowObjectiveConfig::default()
        };
        let train_cfg = WorldTrainConfig {
            model: model_cfg,
            flow: flow_cfg,
            sample: SampleConfig::new(OdeSolver::Euler, 1),
            optimizer: WorldOptimizerChoice::MuSgd,
            epochs: 85,
            batch_size: 2,
            lr0: 7e-2,
            lrf: 0.2,
            weight_decay: 0.0,
            warmup_iters: 2,
            bptt_steps: 9,
            self_forcing_prob: 0.0,
            use_ema: false,
            seed: 42,
            device: Device::Cpu,
            eval_every: 0,
            loader_workers: 0,
            ..WorldTrainConfig::default()
        };
        let mut trainer = WorldTrainer::new(train_cfg, ds.clone(), None).unwrap();
        let summary = trainer.train().unwrap();
        (trainer.into_model(), summary.final_train_loss.total)
    };

    let (stateless_model, stateless_loss) = train_variant(0);
    let (memory_model, memory_loss) = train_variant(16);

    let (stateless_mse, stateless_psnr, s_red_rb, s_blue_rb) =
        eval_delayed_cue_rollout(&stateless_model, &red, &blue);
    let (memory_mse, memory_psnr, m_red_rb, m_blue_rb) = eval_delayed_cue_rollout(&memory_model, &red, &blue);

    eprintln!(
        "delayed-cue ({:.1}s CPU, ctx=2, gap=6, bptt=9): stateless loss={stateless_loss:.4} f7_mse={stateless_mse:.4} f7_psnr={stateless_psnr:.2} dB (R-B red={s_red_rb:+.1}, blue={s_blue_rb:+.1}) | memory(16ch) loss={memory_loss:.4} f7_mse={memory_mse:.4} f7_psnr={memory_psnr:.2} dB (R-B red={m_red_rb:+.1}, blue={m_blue_rb:+.1})",
        t_start.elapsed().as_secs_f32()
    );

    assert!(
        memory_mse < stateless_mse * 0.5,
        "recurrent memory must halve frame-7 MSE vs stateless baseline (memory_mse={memory_mse:.4}, stateless_mse={stateless_mse:.4})"
    );
    assert!(
        memory_psnr > stateless_psnr + 3.0,
        "recurrent memory must beat stateless frame-7 PSNR by >3 dB (memory={memory_psnr:.2} dB, stateless={stateless_psnr:.2} dB)"
    );
    assert!(
        m_red_rb > 60.0 && m_blue_rb < -60.0,
        "recurrent memory must recall RED (R-B={m_red_rb:+.1}) vs BLUE (R-B={m_blue_rb:+.1}) at frame 7"
    );

    // Pure-memory counterfactual control: feed identical teacher-forced neutral gray context through
    // the gap `f1..=f6`, then hold `(context = [gray, gray], action = [0, 1], z0)` bit-identical at
    // step 7 while swapping ONLY the recurrent memory tensor (`h_red` vs `h_blue` vs `h_zero`).
    memory_model.eval();
    let _ng = no_grad();
    let scfg = SampleConfig::new(OdeSolver::Euler, 1);
    let z0_fixed = Tensor::randn([1, 3, 8, 8], 0.0, 1.0, &mut Rng::seed(707));
    let act_corridor = Tensor::from_slice(&[0u32, 0], [1, 2]).unwrap();
    let act_reveal = Tensor::from_slice(&[0u32, 1], [1, 2]).unwrap();
    let ctx_gray_gray = folo_world::images_to_context_tensor(
        &[gray.clone(), gray.clone()],
        2,
        [8, 8],
        Device::Cpu,
        DType::F32,
    )
    .unwrap();
    let harvest_memory = |cue: &Image| -> Tensor {
        let c0 = folo_world::images_to_context_tensor(
            std::slice::from_ref(cue),
            2,
            [8, 8],
            Device::Cpu,
            DType::F32,
        )
        .unwrap();
        let c1 = folo_world::images_to_context_tensor(
            &[cue.clone(), gray.clone()],
            2,
            [8, 8],
            Device::Cpu,
            DType::F32,
        )
        .unwrap();
        let mut h: Option<Tensor> = None;
        for step in 0..6 {
            let ctx = match step {
                0 => &c0,
                1 => &c1,
                _ => &ctx_gray_gray,
            };
            let out = sample_next_frame_from_noise_with_memory(
                &memory_model,
                ctx,
                &act_corridor,
                &z0_fixed,
                h.as_ref(),
                &scfg,
            )
            .unwrap();
            h = out.memory;
        }
        h.expect("harvested memory")
    };
    let h_red = harvest_memory(&red);
    let h_blue = harvest_memory(&blue);
    let h_zero = Tensor::zeros([1, 16, 1, 1]);
    let eval_mem = |h: &Tensor| -> (Image, f32) {
        let out = sample_next_frame_from_noise_with_memory(
            &memory_model,
            &ctx_gray_gray,
            &act_reveal,
            &z0_fixed,
            Some(h),
            &scfg,
        )
        .unwrap();
        let img = folo_world::neg_one_tensor_to_image(&out.frame).unwrap();
        let (r, b) = img
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .fold((0.0f32, 0.0f32), |(rs, bs), p| (rs + p[0] as f32, bs + p[2] as f32));
        let rb = (r - b) / ((img.width * img.height) as f32);
        (img, rb)
    };
    let (img_red, ctrl_red) = eval_mem(&h_red);
    let (img_blue, ctrl_blue) = eval_mem(&h_blue);
    let (img_zero, ctrl_zero) = eval_mem(&h_zero);
    assert!(
        ctrl_red > 60.0 && ctrl_blue < -60.0 && (ctrl_red - ctrl_blue) > 140.0,
        "pure-memory control failed under identical gray context: red={ctrl_red:+.1}, blue={ctrl_blue:+.1}, zero={ctrl_zero:+.1}"
    );
    let mem_mean_mse = 0.5 * (frame_mse_and_psnr(&img_red, &red).0 + frame_mse_and_psnr(&img_blue, &blue).0);
    let zero_mean_mse =
        0.5 * (frame_mse_and_psnr(&img_zero, &red).0 + frame_mse_and_psnr(&img_zero, &blue).0);
    assert!(
        mem_mean_mse < zero_mean_mse * 0.25,
        "zeroed memory must fail to recall both cues (mem_mse={mem_mean_mse:.4}, zero_mse={zero_mean_mse:.4}, zero_rb={ctrl_zero:+.1})"
    );
}

#[test]
fn weights_io_f16_and_bit_exact_bptt_resume() {
    let dir = TestDir::new("world-memory-io");
    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_memory_channels(16)
    .with_reward_done(true);

    let mut rng = Rng::seed(77);
    let model = FlowWorldModel::new(cfg.clone(), &mut rng).unwrap();
    {
        let _g = no_grad();
        for (name, p) in model.named_parameters() {
            if name.starts_with("out_conv.") || name.contains("fuse_out") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.2, &mut rng)).unwrap();
            }
        }
    }
    let meta = WorldWeightsMeta::new(cfg.clone(), OdeSolver::Euler, 2, None).unwrap();

    let x = Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng);
    let ctx = Tensor::randn([1, 6, 16, 16], 0.0, 0.5, &mut rng);
    let t = Tensor::from_slice(&[0.25f32], [1]).unwrap();
    let tau = Tensor::from_slice(&[0.0f32], [1]).unwrap();
    let act = Tensor::from_slice(&[1u32, 3], [1, 2]).unwrap();
    let h_in = Tensor::randn([1, 16, 2, 2], 0.0, 0.5, &mut rng);
    let want = model.predict_velocity_with_memory(&x, &ctx, &t, &tau, &act, Some(&h_in)).unwrap();

    // Save/load disk round-trip.
    let w_path = dir.path().join("mem.folo");
    save_world_weights(&w_path, &model, &meta, None).unwrap();
    let (loaded, loaded_meta) = load_world_weights(&w_path).unwrap();
    assert_eq!(loaded_meta.model.memory_channels, 16);
    let got = loaded.predict_velocity_with_memory(&x, &ctx, &t, &tau, &act, Some(&h_in)).unwrap();
    assert_eq!(bits(&got.velocity), bits(&want.velocity));
    assert_eq!(bits(got.memory_out.as_ref().unwrap()), bits(want.memory_out.as_ref().unwrap()));

    // Byte round-trip (wasm32-safe path).
    let bytes = write_world_weights_to_bytes(&model, &meta, None).unwrap();
    let (from_bytes, fb_meta) = load_world_weights_from_bytes(bytes).unwrap();
    assert_eq!(fb_meta.model.memory_channels, 16);
    let got_b = from_bytes.predict_velocity_with_memory(&x, &ctx, &t, &tau, &act, Some(&h_in)).unwrap();
    assert_eq!(bits(&got_b.velocity), bits(&want.velocity));
    assert_eq!(bits(got_b.memory_out.as_ref().unwrap()), bits(want.memory_out.as_ref().unwrap()));

    // F16 export round-trip (`fuse = false`, `folo.fused` stays unset).
    let f16_path = dir.path().join("mem_f16.folo");
    export_world_f16(&f16_path, &model, &meta, None).unwrap();
    let f16_file = FoloFile::open(&f16_path).unwrap();
    assert!(!f16_file.file_metadata().fused());
    drop(f16_file);
    let (mut f16_model, f16_meta) = load_world_weights(&f16_path).unwrap();
    assert_eq!(f16_meta.model.memory_channels, 16);
    let got_f16_upcast =
        f16_model.predict_velocity_with_memory(&x, &ctx, &t, &tau, &act, Some(&h_in)).unwrap();
    assert_close(&got_f16_upcast.velocity, &want.velocity, 2e-2, 2e-2, "f16 export velocity");
    assert_close(
        got_f16_upcast.memory_out.as_ref().unwrap(),
        want.memory_out.as_ref().unwrap(),
        2e-2,
        2e-2,
        "f16 export memory_out",
    );
    if let Some(dev) = gpu()
        && folo_gpu::GpuContext::shared().is_ok_and(|c| c.caps().shader_f16)
    {
        f16_model.to_dtype(DType::F16).unwrap();
        f16_model.to_device(dev).unwrap();
        let got_f16 = f16_model
            .predict_velocity_with_memory(
                &x.to_dtype(DType::F16).unwrap().to_device(dev).unwrap(),
                &ctx.to_dtype(DType::F16).unwrap().to_device(dev).unwrap(),
                &t.to_dtype(DType::F16).unwrap().to_device(dev).unwrap(),
                &tau.to_dtype(DType::F16).unwrap().to_device(dev).unwrap(),
                &act.to_device(dev).unwrap(),
                Some(&h_in.to_dtype(DType::F16).unwrap().to_device(dev).unwrap()),
            )
            .unwrap();
        assert_close(&got_f16.velocity, &want.velocity, 3e-2, 3e-2, "gpu f16 velocity");
        assert_close(
            got_f16.memory_out.as_ref().unwrap(),
            want.memory_out.as_ref().unwrap(),
            3e-2,
            3e-2,
            "gpu f16 memory_out",
        );
    }

    // Bit-exact WorldTrainer::resume with memory_channels = 16 + bptt_steps = 4.
    let (ds, _, _, _) = build_delayed_cue_dataset(16);
    let base_train_cfg = WorldTrainConfig {
        model: WorldModelConfig::new(
            WorldScale::TinyTest,
            [16, 16],
            2,
            WorldActionConfig::Discrete { num_actions: 2 },
        )
        .with_memory_channels(16),
        optimizer: WorldOptimizerChoice::AdamW,
        epochs: 2,
        batch_size: 4,
        lr0: 1e-3,
        bptt_steps: 4,
        use_ema: true,
        seed: 123,
        device: Device::Cpu,
        eval_every: 0,
        loader_workers: 0,
        ..WorldTrainConfig::default()
    };

    let mut full = WorldTrainer::new(base_train_cfg.clone(), ds.clone(), None).unwrap();
    let sum_full = full.train().unwrap();

    let run_dir = dir.path().join("resume_run");
    // Keep the exact same 2-epoch WSD schedule by stopping cleanly after epoch 1.
    let part1_cfg = WorldTrainConfig { save_dir: Some(run_dir.clone()), ..base_train_cfg.clone() };
    let stop = Arc::new(AtomicBool::new(false));
    let stop_cb = stop.clone();
    let mut part1 = WorldTrainer::new(part1_cfg, ds.clone(), None)
        .unwrap()
        .with_stop_flag(stop)
        .with_event_callback(move |ev| {
            if let folo_api::WorldEvent::Epoch(ep) = ev
                && ep.epoch == 1
            {
                stop_cb.store(true, Ordering::Release);
            }
        });
    let s1 = part1.train().unwrap();
    assert_eq!(s1.epochs_completed, 1);
    assert!(s1.stopped);
    let ckpt = run_dir.join("weights").join("last.folo");

    // Resume must reject mismatched bptt_steps or memory_channels.
    let bad_bptt = WorldTrainConfig { bptt_steps: 2, ..base_train_cfg.clone() };
    assert!(WorldTrainer::resume(&ckpt, bad_bptt, ds.clone(), None).is_err());
    let mut bad_mem = base_train_cfg.clone();
    bad_mem.model.memory_channels = 8;
    assert!(WorldTrainer::resume(&ckpt, bad_mem, ds.clone(), None).is_err());

    let mut resumed = WorldTrainer::resume(&ckpt, base_train_cfg, ds, None).unwrap();
    let sum_resumed = resumed.train().unwrap();
    assert_eq!(sum_resumed.final_train_loss.total.to_bits(), sum_full.final_train_loss.total.to_bits());
    for ((n1, p1), (n2, p2)) in
        full.model().named_parameters().into_iter().zip(resumed.model().named_parameters())
    {
        assert_eq!(n1, n2);
        assert_eq!(bits(&p1), bits(&p2), "resume weight mismatch on {n1}");
    }
}
