//! Real GPU & numerical benchmarks for `omni/twolane-looped-kalman`:
//! 1. Two-lane batched opposite-noise GPU rollouts vs sequential opposite-noise (ms/frame, speedup,
//!    `ForwardPlans` replays, and max absolute parity diff across frame/reward/done/memory/FuturePyramid).
//! 2. Looped bidirectional equilibrium bridge (`bridge_loops = 1, 2, 3`) timing & convergence.
//! 3. Precision-weighted Kalman temporal box fusion occlusion-recovery MAE & teleportation gating.
//! 4. Quasi-Monte-Carlo (Halton) vs pseudo-random continuous `OmniPlanner` (CEM & MPPI) variance & return.

use std::time::Instant;

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_vision::boxes::Xyxy;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::sampler::trajectory_midpoint;
use folo_world::{OdeSolver, PlannerConfig, PlannerKind, SampleConfig, WorldActionConfig};

use folo_omni::{
    FoloOmniModel, GaussianBox, KalmanBoxFusionConfig, OmniModelConfig, OmniPlanner, OmniPlannerConfig,
    OmniRolloutEngine, OmniScale, TemporalFusionSource, fuse_temporal_gaussian_boxes, sample_next_frame_omni,
    set_fused_omni_ops_enabled,
};

fn sync_gpu(dev: Device) {
    if let Some(ctx) = folo_gpu::context_for(dev) {
        ctx.sync().unwrap();
    }
}

fn to_f32_vec(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap()
}

fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
    to_f32_vec(a).into_iter().zip(to_f32_vec(b)).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn make_image(w: u32, h: u32, phase: u8) -> Image {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            data.push(((x * 7 + phase as u32 * 19) & 0xFF) as u8);
            data.push(((y * 11 + phase as u32 * 31) & 0xFF) as u8);
            data.push((((x + y) * 5 + phase as u32 * 13) & 0xFF) as u8);
        }
    }
    Image { width: w, height: h, data }
}

fn build_nano_model(size: [usize; 2], dev: Device, dt: DType, seed: u64) -> FoloOmniModel {
    build_nano_model_opts(size, dev, dt, seed, false)
}

fn build_nano_model_opts(
    size: [usize; 2],
    dev: Device,
    dt: DType,
    seed: u64,
    diff_attn: bool,
) -> FoloOmniModel {
    let mut rng = Rng::seed(seed);
    let cfg =
        OmniModelConfig::new(OmniScale::Nano, size, 4, 3, WorldActionConfig::Discrete { num_actions: 4 })
            .with_memory_channels(16)
            .with_reward_done(true)
            .with_object_prior(true)
            .with_predictive_fusion(true)
            .with_diff_attn(diff_attn);
    let mut m = FoloOmniModel::new(cfg, &mut rng).unwrap();
    {
        let _ng = no_grad();
        for (name, p) in m.named_parameters() {
            if name.contains("spatial_proj.")
                || name.contains("cond_fc2.")
                || name.contains("out_conv.")
                || name.contains("film.proj.")
                || name.ends_with(".gamma")
            {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.02, &mut rng)).unwrap();
            }
        }
    }
    if dt != DType::F32 {
        m.to_dtype(dt).unwrap();
    }
    if !dev.is_cpu() {
        m.to_device(dev).unwrap();
    }
    m.eval();
    m
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn bench_twolane_gpu(dev: Device) {
    println!("=== 1. Two-Lane Batched Opposite-Noise vs Sequential Antithetic (Nano, GPU) ===");
    let f16_ok = folo_gpu::context_for(dev).is_some_and(|c| c.caps().shader_f16);
    let configs = [("64x64", [64usize, 64usize]), ("192x192", [192, 192]), ("320x96", [320, 96])];
    let solvers = [
        ("Euler x1", SampleConfig::new(OdeSolver::Euler, 1)),
        ("Euler x2", SampleConfig::new(OdeSolver::Euler, 2)),
        ("Midpoint x2", SampleConfig::new(OdeSolver::Midpoint, 2)),
    ];

    let _ng = no_grad();
    for (res_lbl, hw) in configs {
        for (dt_lbl, dt) in [("F32", DType::F32), ("F16", DType::F16)] {
            if dt == DType::F16 && !f16_ok {
                continue;
            }
            let model = build_nano_model(hw, dev, dt, 2316);
            let mut rng = Rng::seed(42);
            let ctx = Tensor::randn([1, 9, hw[1], hw[0]], 0.0, 0.35, &mut rng)
                .clamp(-1.0, 1.0)
                .unwrap()
                .to_dtype(dt)
                .unwrap()
                .to_device(dev)
                .unwrap();
            let z0 = Tensor::randn([1, 3, hw[1], hw[0]], 0.0, 1.0, &mut rng)
                .to_dtype(dt)
                .unwrap()
                .to_device(dev)
                .unwrap();
            let mem = Tensor::randn([1, 16, hw[1] / 8, hw[0] / 8], 0.0, 0.25, &mut rng)
                .to_dtype(dt)
                .unwrap()
                .to_device(dev)
                .unwrap();
            let act = Tensor::from_slice(&[0u32, 1, 2], [1, 3]).unwrap().to_device(dev).unwrap();
            let pctx = model.extract_perception_context(&ctx).unwrap();

            for (sol_lbl, base_cfg) in &solvers {
                let pair_cfg = base_cfg.with_antithetic_mean(true);
                // Parity check: paired two-lane vs sequential (+z0, -z0) + trajectory_midpoint.
                let paired_out =
                    sample_next_frame_omni(&model, &ctx, &act, &z0, Some(&mem), Some(&pctx), &pair_cfg, true)
                        .unwrap();
                let pos_out =
                    sample_next_frame_omni(&model, &ctx, &act, &z0, Some(&mem), Some(&pctx), base_cfg, true)
                        .unwrap();
                let neg_out = sample_next_frame_omni(
                    &model,
                    &ctx,
                    &act,
                    &z0.mul_scalar(-1.0).unwrap(),
                    Some(&mem),
                    Some(&pctx),
                    base_cfg,
                    true,
                )
                .unwrap();
                let raw_ref = trajectory_midpoint(&pos_out.raw_frame, &neg_out.raw_frame).unwrap();
                let f3_ref = trajectory_midpoint(
                    &pos_out.future_pyramid.as_ref().unwrap().f3,
                    &neg_out.future_pyramid.as_ref().unwrap().f3,
                )
                .unwrap();
                let max_raw_diff = max_diff(&paired_out.raw_frame, &raw_ref);
                let max_f3_diff = max_diff(&paired_out.future_pyramid.as_ref().unwrap().f3, &f3_ref);
                let max_mem_diff = max_diff(
                    paired_out.memory.as_ref().unwrap(),
                    &trajectory_midpoint(pos_out.memory.as_ref().unwrap(), neg_out.memory.as_ref().unwrap())
                        .unwrap(),
                );

                // Alternating A/B timing (eager sampler, sharing exact same prepared context once).
                let warmup = 3usize;
                let iters = 9usize;
                for _ in 0..warmup {
                    let _ = sample_next_frame_omni(
                        &model,
                        &ctx,
                        &act,
                        &z0,
                        Some(&mem),
                        Some(&pctx),
                        &pair_cfg,
                        true,
                    )
                    .unwrap();
                    let a = sample_next_frame_omni(
                        &model,
                        &ctx,
                        &act,
                        &z0,
                        Some(&mem),
                        Some(&pctx),
                        base_cfg,
                        true,
                    )
                    .unwrap();
                    let b = sample_next_frame_omni(
                        &model,
                        &ctx,
                        &act,
                        &z0.mul_scalar(-1.0).unwrap(),
                        Some(&mem),
                        Some(&pctx),
                        base_cfg,
                        true,
                    )
                    .unwrap();
                    let _ = trajectory_midpoint(&a.raw_frame, &b.raw_frame).unwrap();
                    sync_gpu(dev);
                }

                let mut seq_ms = Vec::with_capacity(iters);
                let mut two_ms = Vec::with_capacity(iters);
                let batch_reps = 4usize;
                for i in 0..iters {
                    let run_seq = || -> f64 {
                        sync_gpu(dev);
                        let t0 = Instant::now();
                        for _ in 0..batch_reps {
                            let a = sample_next_frame_omni(
                                &model,
                                &ctx,
                                &act,
                                &z0,
                                Some(&mem),
                                Some(&pctx),
                                base_cfg,
                                true,
                            )
                            .unwrap();
                            let b = sample_next_frame_omni(
                                &model,
                                &ctx,
                                &act,
                                &z0.mul_scalar(-1.0).unwrap(),
                                Some(&mem),
                                Some(&pctx),
                                base_cfg,
                                true,
                            )
                            .unwrap();
                            let _ = trajectory_midpoint(&a.raw_frame, &b.raw_frame).unwrap();
                            let _ =
                                trajectory_midpoint(a.reward.as_ref().unwrap(), b.reward.as_ref().unwrap())
                                    .unwrap();
                            let _ = trajectory_midpoint(
                                a.done_logits.as_ref().unwrap(),
                                b.done_logits.as_ref().unwrap(),
                            )
                            .unwrap();
                            let _ =
                                trajectory_midpoint(a.memory.as_ref().unwrap(), b.memory.as_ref().unwrap())
                                    .unwrap();
                            let fa = a.future_pyramid.unwrap();
                            let fb = b.future_pyramid.unwrap();
                            let _ = trajectory_midpoint(&fa.f3, &fb.f3).unwrap();
                            let _ = trajectory_midpoint(&fa.f4, &fb.f4).unwrap();
                            let _ = trajectory_midpoint(&fa.f5, &fb.f5).unwrap();
                        }
                        sync_gpu(dev);
                        t0.elapsed().as_secs_f64() * 1e3 / batch_reps as f64
                    };
                    let run_two = || -> f64 {
                        sync_gpu(dev);
                        let t0 = Instant::now();
                        for _ in 0..batch_reps {
                            let _ = sample_next_frame_omni(
                                &model,
                                &ctx,
                                &act,
                                &z0,
                                Some(&mem),
                                Some(&pctx),
                                &pair_cfg,
                                true,
                            )
                            .unwrap();
                        }
                        sync_gpu(dev);
                        t0.elapsed().as_secs_f64() * 1e3 / batch_reps as f64
                    };
                    if i % 2 == 0 {
                        seq_ms.push(run_seq());
                        two_ms.push(run_two());
                    } else {
                        two_ms.push(run_two());
                        seq_ms.push(run_seq());
                    }
                }
                let m_seq = median_ms(&mut seq_ms);
                let m_two = median_ms(&mut two_ms);
                let speedup = m_seq / m_two;
                println!(
                    "  {res_lbl:7} {dt_lbl:3} {sol_lbl:11} | seq={m_seq:7.3} ms | two-lane={m_two:7.3} ms | speedup={speedup:.2}x | max_diff(raw={max_raw_diff:.2e}, f3={max_f3_diff:.2e}, mem={max_mem_diff:.2e})"
                );
            }

            // Also measure full OmniRolloutEngine with ForwardPlans replay on 1-step Euler.
            let frames = [
                make_image(hw[0] as u32, hw[1] as u32, 3),
                make_image(hw[0] as u32, hw[1] as u32, 7),
                make_image(hw[0] as u32, hw[1] as u32, 13),
            ];
            let pair_e1 = SampleConfig::new(OdeSolver::Euler, 1).with_antithetic_mean(true);
            let mut eng = OmniRolloutEngine::new(model, pair_e1, 101).unwrap();
            eng.reset_frames(&frames, Some(101)).unwrap();
            for s in 0..4u32 {
                let _ = eng.step(&Action::Discrete(s % 4)).unwrap();
            }
            sync_gpu(dev);
            let t0 = Instant::now();
            for s in 0..8u32 {
                let _ = eng.step(&Action::Discrete(s % 4)).unwrap();
            }
            sync_gpu(dev);
            let plan_ms = t0.elapsed().as_secs_f64() * 1e3 / 8.0;
            println!(
                "  {res_lbl:7} {dt_lbl:3} RolloutPlan | two-lane ForwardPlans={plan_ms:7.3} ms/frame | replays={} | refusal={:?}",
                eng.plan_replays(),
                eng.plan_refusal()
            );
        }
    }
}

fn bench_bridge_loops(dev: Device) {
    println!("\n=== 2. Looped Bidirectional Equilibrium Bridge (Nano 64x64, GPU F32) ===");
    let _ng = no_grad();
    let model = build_nano_model([64, 64], dev, DType::F32, 2317);
    let mut rng = Rng::seed(77);
    let ctx =
        Tensor::randn([1, 9, 64, 64], 0.0, 0.35, &mut rng).clamp(-1.0, 1.0).unwrap().to_device(dev).unwrap();
    let z0 = Tensor::zeros_with([1, 3, 64, 64], DType::F32, dev).unwrap();
    let t0 = Tensor::zeros_with([1], DType::F32, dev).unwrap();
    let tau = Tensor::zeros_with([1], DType::F32, dev).unwrap();
    let act = Tensor::from_slice(&[0u32, 1, 2], [1, 3]).unwrap().to_device(dev).unwrap();
    let mem = Tensor::randn([1, 16, 8, 8], 0.0, 0.25, &mut rng).to_device(dev).unwrap();
    let pctx = model.extract_perception_context(&ctx).unwrap();

    let mut prev_n3: Option<Tensor> = None;
    for loops in [1usize, 2, 3] {
        // Warmup
        let out = model
            .refine_bridge_equilibrium_with_loops(&pctx, &z0, &ctx, &t0, &tau, &act, Some(&mem), loops)
            .unwrap();
        sync_gpu(dev);
        let t_start = Instant::now();
        let reps = 10usize;
        for _ in 0..reps {
            let _ = model
                .refine_bridge_equilibrium_with_loops(&pctx, &z0, &ctx, &t0, &tau, &act, Some(&mem), loops)
                .unwrap();
        }
        sync_gpu(dev);
        let ms = t_start.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let delta_prev = prev_n3.as_ref().map_or(0.0, |p| max_diff(&out.neck.n3, p));
        let delta_raw = max_diff(&out.neck.n3, &pctx.n3);
        println!(
            "  bridge_loops={loops} | {ms:6.3} ms | max|n3 - n3_raw|={delta_raw:.4e} | max|n3^(k) - n3^(k-1)|={delta_prev:.4e} | params={}",
            model.num_parameters()
        );
        prev_n3 = Some(out.neck.n3);
    }
}

fn bench_kalman_occlusion() {
    println!("\n=== 3. Information-Filter Kalman Temporal Box Fusion (Occlusion Stress) ===");
    let mut rng = Rng::seed(2316);
    let cfg = KalmanBoxFusionConfig::default();
    let (mut obs_l1, mut fused_l1, mut n_partial, mut n_full_rec, mut n_teleport_clean) =
        (0.0f64, 0.0f64, 0usize, 0usize, 0usize);
    let mut x = 30.0f32;
    let mut y = 40.0f32;
    for f in 0..100usize {
        let teleport = f == 50 || f == 80;
        if teleport {
            x += 110.0;
        } else if f > 0 {
            x += 2.0;
            y += 0.4;
        }
        let gt = Xyxy::new(x, y, x + 28.0, y + 28.0);
        let px = if teleport { x - 110.0 + 2.0 } else { x };
        let pred_box = Xyxy::new(
            px + rng.normal() * 1.3,
            y + rng.normal() * 1.3,
            px + 28.0 + rng.normal() * 1.3,
            y + 28.0 + rng.normal() * 1.3,
        );
        let pred =
            GaussianBox::from_std(Detection { bbox: pred_box, score: 0.9, class: 0 }, [1.5; 4], 1.0).unwrap();
        if (30..40).contains(&f) {
            let out = fuse_temporal_gaussian_boxes(&[], &[pred], &cfg).unwrap();
            if out.coasted_count == 1 {
                n_full_rec += 1;
            }
        } else if teleport {
            let obs =
                GaussianBox::from_std(Detection { bbox: gt, score: 0.95, class: 0 }, [1.2; 4], 1.0).unwrap();
            let out = fuse_temporal_gaussian_boxes(&[obs], &[pred], &cfg).unwrap();
            if out.gated_out_count == 1
                && out.boxes.iter().any(|b| {
                    matches!(b.source, TemporalFusionSource::ObservedOnly { gated_out: true, .. })
                        && b.gaussian.det.bbox == gt
                })
            {
                n_teleport_clean += 1;
            }
        } else if (10..30).contains(&f) || (60..75).contains(&f) {
            let ob = Xyxy::new(
                x + rng.normal() * 6.5,
                y + rng.normal() * 6.5,
                x + 28.0 + rng.normal() * 6.5,
                y + 28.0 + rng.normal() * 6.5,
            );
            if ob.x1 < ob.x2 && ob.y1 < ob.y2 {
                let obs = GaussianBox::from_std(Detection { bbox: ob, score: 0.2, class: 0 }, [6.5; 4], 1.0)
                    .unwrap();
                let out = fuse_temporal_gaussian_boxes(&[obs], &[pred], &cfg).unwrap();
                let fb = out.boxes[0].gaussian.det.bbox;
                let l1 = |a: Xyxy, b: Xyxy| -> f64 {
                    a.to_array()
                        .into_iter()
                        .zip(b.to_array())
                        .map(|(u, v)| (f64::from(u) - f64::from(v)).abs())
                        .sum::<f64>()
                        * 0.25
                };
                obs_l1 += l1(ob, gt);
                fused_l1 += l1(fb, gt);
                n_partial += 1;
            }
        }
    }
    let m_obs = obs_l1 / n_partial as f64;
    let m_fused = fused_l1 / n_partial as f64;
    println!(
        "  partial occlusion MAE: obs={m_obs:.3} px -> fused={m_fused:.3} px ({:.2}x error reduction) | full-occlusion recall={n_full_rec}/10 | teleport zero-smear={n_teleport_clean}/2",
        m_obs / m_fused
    );
}

fn bench_qmc_planner(dev: Device) {
    println!("\n=== 4. QMC Halton vs Pseudo-Random Continuous OmniPlanner (GPU) ===");
    let mut rng = Rng::seed(2318);
    let cfg =
        OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, 2, WorldActionConfig::Continuous { dim: 2 })
            .with_memory_channels(4)
            .with_reward_done(true)
            .with_object_prior(true)
            .with_predictive_fusion(true);
    let mut model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    {
        let _ng = no_grad();
        for (n, p) in model.named_parameters() {
            if n.contains("out_conv.") || n.contains("reward_out.") || n.contains("spatial_proj.") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.15, &mut rng)).unwrap();
            }
        }
    }
    model.to_device(dev).unwrap();
    model.eval();

    let space = ActionSpace::Continuous {
        dim: 2,
        low: vec![-1.0, -1.0],
        high: vec![1.0, 1.0],
        names: vec!["ax".into(), "ay".into()],
    };
    let frames = [make_image(32, 32, 4), make_image(32, 32, 12)];
    let scfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let trials = 16usize;

    for kind in [PlannerKind::Cem, PlannerKind::Mppi] {
        let mut mc_rets = Vec::with_capacity(trials);
        let mut qmc_rets = Vec::with_capacity(trials);
        let mut mc_a0 = Vec::with_capacity(trials);
        let mut qmc_a0 = Vec::with_capacity(trials);

        for t in 0..trials {
            let base_p = PlannerConfig {
                kind,
                horizon: 2,
                num_samples: 16,
                num_elites: 4,
                iterations: 2,
                seed: 500 + t as u64,
                ..PlannerConfig::default()
            };
            let cfg_mc =
                OmniPlannerConfig::new(base_p.clone(), vec![OmniPlanObjective::NeuralReward { weight: 1.0 }])
                    .with_nms(NmsConfig::default())
                    .with_qmc_sampling(false);
            let cfg_qmc = cfg_mc.clone().with_qmc_sampling(true);

            let mut p_mc =
                OmniPlanner::new(model.clone_weights().unwrap(), scfg, space.clone(), cfg_mc).unwrap();
            let mut p_qmc =
                OmniPlanner::new(model.clone_weights().unwrap(), scfg, space.clone(), cfg_qmc).unwrap();
            let r_mc = p_mc.plan_from_context_frames(&frames).unwrap();
            let r_qmc = p_qmc.plan_from_context_frames(&frames).unwrap();
            mc_rets.push(f64::from(r_mc.expected_return));
            qmc_rets.push(f64::from(r_qmc.expected_return));
            if let Action::Continuous(v) = r_mc.best_action {
                mc_a0.push(f64::from(v[0]));
            }
            if let Action::Continuous(v) = r_qmc.best_action {
                qmc_a0.push(f64::from(v[0]));
            }
        }
        let mean_std = |xs: &[f64]| -> (f64, f64) {
            let mu = xs.iter().sum::<f64>() / xs.len() as f64;
            let var = xs.iter().map(|&x| (x - mu) * (x - mu)).sum::<f64>() / xs.len() as f64;
            (mu, var.sqrt())
        };
        let (mc_mu, mc_sd) = mean_std(&mc_rets);
        let (qmc_mu, qmc_sd) = mean_std(&qmc_rets);
        let (_, mc_asd) = mean_std(&mc_a0);
        let (_, qmc_asd) = mean_std(&qmc_a0);
        println!(
            "  {kind:?} (N=16, H=2, 16 seeds) | MC return={mc_mu:.5} +- {mc_sd:.5} (a0_std={mc_asd:.4}) | QMC return={qmc_mu:.5} +- {qmc_sd:.5} (a0_std={qmc_asd:.4})"
        );
    }
}

fn bench_fused_wgsl_ab(dev: Device) {
    println!(
        "\n=== 5. Fused WGSL (adagn_act + qk_rmsnorm_rope2d) Paired A/B Rollout Latency (Nano, GPU) ==="
    );
    let gctx = folo_gpu::context_for(dev).expect("gpu context");
    let f16_ok = gctx.caps().shader_f16;
    let configs = [("64x64", [64usize, 64usize]), ("192x192", [192, 192]), ("320x96", [320, 96])];
    let _ng = no_grad();

    for diff_attn in [false, true] {
        let mode_lbl = if diff_attn { "DiffAttn" } else { "StdAttn" };
        println!("  -- {mode_lbl} (Euler x2, alternated paired rounds, same binary) --");
        println!(
            "  {:<7} {:<3} {:<10} {:>10} {:>10} {:>8} {:>9} {:>10} {:>9}",
            "res", "dt", "lane", "base_ms", "fused_ms", "speedup", "fused_Hz", "dispatches", "max_diff"
        );
        for (res_lbl, hw) in configs {
            for (dt_lbl, dt) in [("F32", DType::F32), ("F16", DType::F16)] {
                if dt == DType::F16 && !f16_ok {
                    continue;
                }
                let model = build_nano_model_opts(hw, dev, dt, 2320, diff_attn);
                let mut rng = Rng::seed(55);
                let ctx = Tensor::randn([1, 9, hw[1], hw[0]], 0.0, 0.35, &mut rng)
                    .clamp(-1.0, 1.0)
                    .unwrap()
                    .to_dtype(dt)
                    .unwrap()
                    .to_device(dev)
                    .unwrap();
                let z0 = Tensor::randn([1, 3, hw[1], hw[0]], 0.0, 1.0, &mut rng)
                    .to_dtype(dt)
                    .unwrap()
                    .to_device(dev)
                    .unwrap();
                let mem = Tensor::randn([1, 16, hw[1] / 8, hw[0] / 8], 0.0, 0.25, &mut rng)
                    .to_dtype(dt)
                    .unwrap()
                    .to_device(dev)
                    .unwrap();
                let act = Tensor::from_slice(&[0u32, 1, 2], [1, 3]).unwrap().to_device(dev).unwrap();

                let lanes = [
                    ("Single", SampleConfig::new(OdeSolver::Euler, 2)),
                    ("Antithetic", SampleConfig::new(OdeSolver::Euler, 2).with_antithetic_mean(true)),
                ];
                for (lane_lbl, scfg) in &lanes {
                    set_fused_omni_ops_enabled(false);
                    gctx.trace_begin();
                    let pctx_b = model.extract_perception_context(&ctx).unwrap();
                    let out_b = sample_next_frame_omni(
                        &model,
                        &ctx,
                        &act,
                        &z0,
                        Some(&mem),
                        Some(&pctx_b),
                        scfg,
                        true,
                    )
                    .unwrap();
                    let disp_b = gctx.trace_end().len();

                    set_fused_omni_ops_enabled(true);
                    gctx.trace_begin();
                    let pctx_f = model.extract_perception_context(&ctx).unwrap();
                    let out_f = sample_next_frame_omni(
                        &model,
                        &ctx,
                        &act,
                        &z0,
                        Some(&mem),
                        Some(&pctx_f),
                        scfg,
                        true,
                    )
                    .unwrap();
                    let disp_f = gctx.trace_end().len();
                    let diff = max_diff(&out_b.raw_frame, &out_f.raw_frame);

                    let warmup = 3usize;
                    let pairs = 9usize;
                    let reps = if hw[0] * hw[1] <= 64 * 64 { 6usize } else { 3usize };
                    for _ in 0..warmup {
                        for &on in &[false, true] {
                            set_fused_omni_ops_enabled(on);
                            let pctx = model.extract_perception_context(&ctx).unwrap();
                            let _ = sample_next_frame_omni(
                                &model,
                                &ctx,
                                &act,
                                &z0,
                                Some(&mem),
                                Some(&pctx),
                                scfg,
                                true,
                            )
                            .unwrap();
                        }
                        sync_gpu(dev);
                    }
                    let mut base_ms = Vec::with_capacity(pairs);
                    let mut fused_ms = Vec::with_capacity(pairs);
                    for i in 0..pairs {
                        for j in 0..2 {
                            let on = (i + j) % 2 == 1;
                            set_fused_omni_ops_enabled(on);
                            sync_gpu(dev);
                            let t0 = Instant::now();
                            for _ in 0..reps {
                                let pctx = model.extract_perception_context(&ctx).unwrap();
                                let _ = sample_next_frame_omni(
                                    &model,
                                    &ctx,
                                    &act,
                                    &z0,
                                    Some(&mem),
                                    Some(&pctx),
                                    scfg,
                                    true,
                                )
                                .unwrap();
                            }
                            sync_gpu(dev);
                            let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
                            if on {
                                fused_ms.push(ms);
                            } else {
                                base_ms.push(ms);
                            }
                        }
                    }
                    let mb = median_ms(&mut base_ms);
                    let mf = median_ms(&mut fused_ms);
                    let dstr = format!("{disp_b}->{disp_f}");
                    println!(
                        "  {res_lbl:<7} {dt_lbl:<3} {lane_lbl:<10} {:>10.3} {:>10.3} {:>7.2}x {:>9.1} {:>10} {:>9.2e}",
                        mb,
                        mf,
                        mb / mf,
                        1000.0 / mf,
                        dstr,
                        diff
                    );
                }

                // Also measure ForwardPlans steady-state rollout replay A/B (Euler x2, Single & Antithetic).
                let frames = [
                    make_image(hw[0] as u32, hw[1] as u32, 3),
                    make_image(hw[0] as u32, hw[1] as u32, 7),
                    make_image(hw[0] as u32, hw[1] as u32, 13),
                ];
                for (lane_lbl, anti) in [("PlanSgl", false), ("PlanAnti", true)] {
                    let scfg = SampleConfig::new(OdeSolver::Euler, 2).with_antithetic_mean(anti);
                    let run_plan = |on: bool| -> (f64, u64) {
                        set_fused_omni_ops_enabled(on);
                        let mut eng =
                            OmniRolloutEngine::new(model.clone_weights().unwrap(), scfg, 101).unwrap();
                        eng.reset_frames(&frames, Some(101)).unwrap();
                        for s in 0..4u32 {
                            let _ = eng.step(&Action::Discrete(s % 4)).unwrap();
                        }
                        sync_gpu(dev);
                        let reps_p = if hw[0] * hw[1] <= 64 * 64 { 12u32 } else { 6u32 };
                        let t0 = Instant::now();
                        for s in 0..reps_p {
                            let _ = eng.step(&Action::Discrete(s % 4)).unwrap();
                        }
                        sync_gpu(dev);
                        (t0.elapsed().as_secs_f64() * 1e3 / reps_p as f64, eng.plan_replays())
                    };
                    let mut b_s = Vec::with_capacity(5);
                    let mut f_s = Vec::with_capacity(5);
                    let mut replays_f = 0u64;
                    for i in 0..5 {
                        if i % 2 == 0 {
                            b_s.push(run_plan(false).0);
                            let (ms, r) = run_plan(true);
                            f_s.push(ms);
                            replays_f = r;
                        } else {
                            let (ms, r) = run_plan(true);
                            f_s.push(ms);
                            replays_f = r;
                            b_s.push(run_plan(false).0);
                        }
                    }
                    let mb = median_ms(&mut b_s);
                    let mf = median_ms(&mut f_s);
                    println!(
                        "  {res_lbl:<7} {dt_lbl:<3} {lane_lbl:<10} {:>10.3} {:>10.3} {:>7.2}x {:>9.1} replays={replays_f}",
                        mb,
                        mf,
                        mb / mf,
                        1000.0 / mf,
                    );
                }
            }
        }
    }
    set_fused_omni_ops_enabled(true);
}

fn main() {
    let dev = folo_gpu::init().expect("GPU required for twolane_bench");
    if let Ok(ctx) = folo_gpu::GpuContext::shared() {
        let s = ctx.summary();
        println!("GPU adapter: {} ({}, shader_f16={})", s.name, s.backend, ctx.caps().shader_f16);
    }
    if std::env::var_os("FOLO_BENCH_FUSED_ONLY").is_some() {
        bench_fused_wgsl_ab(dev);
        return;
    }
    bench_twolane_gpu(dev);
    bench_bridge_loops(dev);
    bench_kalman_occlusion();
    bench_qmc_planner(dev);
    bench_fused_wgsl_ab(dev);
}
