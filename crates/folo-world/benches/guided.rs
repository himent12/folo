//! Reproducible whole-step timing and rollout fingerprints across revisions.

#[cfg(not(target_arch = "wasm32"))]
mod common;

fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    native::run();
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::common::{
        GpuBenchEnv, env_flag, hash_rollout_step, load_dit_weights, median_f64, perturb_named, prep_eval,
        sync, trace_ops,
    };
    use folo_core::{DType, Device, Tensor, no_grad, rng::Rng};
    use folo_data::world::{Action, EnvConfig, create_env};
    use folo_world::{
        DiTScale, DiTWorldConfig, DiTWorldModel, FlowWorldModel, OdeSolver, RolloutEngine, SampleConfig,
        WorldActionConfig, WorldModel, WorldModelConfig, WorldScale, image_to_neg_one_tensor,
        load_world_weights,
    };
    use std::time::Instant;

    const ROUNDS: usize = 7;
    const STEPS: usize = 16;

    fn exercise<W: WorldModel>(name: &str, game: &str, model: W, dtype: DType, dev: Device) {
        let WorldActionConfig::Discrete { num_actions } = model.config().action else {
            panic!("discrete only")
        };
        let [w, h] = model.config().image_size;
        let dims = [1, model.config().context_channels(), h as usize, w as usize];
        let ctx = Tensor::randn_on(dims, 0., 0.3, dtype, dev, &mut Rng::seed(17)).unwrap();
        let action = |i| Action::Discrete((i % num_actions) as u32);
        let mut frames = Vec::new();
        let mut history = Vec::new();
        let mut targets = Vec::new();
        if std::env::var("FOLO_BENCH_GAMES").as_deref() == Ok("1") {
            let cfg = EnvConfig { resolution: [w, h], continuous: Some(false), ..Default::default() };
            let mut env = create_env(game, cfg).unwrap();
            assert_eq!(env.action_space().size(), num_actions, "incompatible {game} checkpoint");
            frames.push(env.reset(2316).frame);
            for i in 1..model.config().context_len {
                history.push(action(i - 1));
                let step = env.step(history.last().unwrap());
                assert!(!step.done.is_done());
                frames.push(step.frame);
            }
            for i in 0..STEPS {
                let step = env.step(&action(i));
                assert!(!step.done.is_done() || i + 1 == STEPS);
                let rgb = image_to_neg_one_tensor(&step.frame, Device::Cpu, DType::F32).unwrap();
                targets.push(rgb.to_vec::<f32>().unwrap());
            }
        }
        let mut engine =
            RolloutEngine::new(prep_eval(model, dtype, dev), SampleConfig::default(), 32).unwrap();
        let reset = |engine: &mut RolloutEngine<W>| {
            if frames.is_empty() {
                engine.reset_tensor(ctx.clone(), Some(32)).unwrap();
            } else {
                engine.reset_frames_with_actions(&frames, &history, Some(32)).unwrap();
            }
        };
        let opposite = env_flag("FOLO_BENCH_OPPOSITE");
        let cases = if opposite {
            [
                SampleConfig::new(OdeSolver::Euler, 1),
                SampleConfig::new(OdeSolver::Euler, 2),
                SampleConfig::new(OdeSolver::Midpoint, 2).with_context_noise_level(0.12),
            ]
            .map(|cfg| cfg.with_antithetic_mean(true))
        } else {
            [
                SampleConfig::new(OdeSolver::Euler, 2),
                SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.8),
                SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.8).with_context_noise_level(0.12),
            ]
        };
        for cfg in cases {
            engine.set_sample_config(cfg).unwrap();
            reset(&mut engine);
            let (_, ops) = trace_ops(dev, || engine.step(&action(0)).unwrap());
            for i in 0..4 {
                engine.step(&action(i)).unwrap();
            }
            reset(&mut engine);
            let mut hash = 0xcbf29ce484222325u64;
            let mut squared_error = 0.;
            for i in 0..STEPS {
                let out = engine.step(&action(i)).unwrap();
                hash_rollout_step(&mut hash, out, &engine, |values| {
                    if let Some(truth) = targets.get(i) {
                        assert_eq!(values.len(), truth.len());
                        for (&x, &y) in values.iter().zip(truth) {
                            squared_error += (f64::from(x) - f64::from(y)).powi(2);
                        }
                    }
                });
            }
            let before = engine.plan_replays();
            let mut ms = [0.; ROUNDS];
            for elapsed in &mut ms {
                reset(&mut engine);
                sync(dev);
                let start = Instant::now();
                for i in 0..STEPS {
                    engine.step(&action(i)).unwrap();
                }
                sync(dev);
                *elapsed = start.elapsed().as_secs_f64() * 1000. / STEPS as f64;
            }
            let replays = engine.plan_replays() - before;
            assert_eq!(replays, (ROUNDS * STEPS) as u64, "{:?}", engine.plan_refusal());
            let mut quality = String::new();
            if let Some(first) = targets.first() {
                let mse = squared_error / (targets.len() * first.len()) as f64;
                quality = format!(" {game} PSNR={:.5} dB", 10. * (4. / mse).log10());
            }
            println!(
                "{name} {dtype:?} {:?} x{} CFG={} {:.3} ms/step ops={ops} hash={hash:016x} replays={replays}{quality}",
                cfg.solver,
                cfg.num_steps,
                cfg.cfg_scale,
                median_f64(&mut ms),
            );
        }
    }

    const PERTURB_PATS: &[&str] = &["out_conv.", "film.proj.", "final_proj.", "adaln.proj.", "fuse_out."];

    pub(super) fn run() {
        let Some(env) = GpuBenchEnv::init() else { return };
        let _guard = no_grad();
        env.print_adapter();
        if env_flag("FOLO_BENCH_OPPOSITE") {
            println!("Average two opposite starts at each rollout step");
        }
        println!("B=1, median of {ROUNDS} rounds of {STEPS} RolloutEngine steps");
        for (_, dtype) in env.dtypes() {
            let mut rng = Rng::seed(42);
            let unet = if let Some(file) = std::env::var_os("FOLO_BENCH_UNET") {
                load_world_weights(file).unwrap().0
            } else {
                let cfg = WorldModelConfig::new(
                    WorldScale::Nano,
                    [64, 64],
                    2,
                    WorldActionConfig::Discrete { num_actions: 3 },
                )
                .with_reward_done(true)
                .with_memory_channels(24);
                let m = FlowWorldModel::new(cfg, &mut rng).unwrap();
                perturb_named(&m, PERTURB_PATS, 0.01, &mut rng);
                m
            };
            let unet_game = std::env::var("FOLO_BENCH_GAME").unwrap_or_else(|_| "pong".to_owned());
            exercise("UNet", &unet_game, unet, dtype, env.dev);
            let mut rng = Rng::seed(43);
            let dit = if let Some(path) = std::env::var_os("FOLO_BENCH_DIT") {
                load_dit_weights(path, &mut rng)
            } else {
                let cfg = DiTWorldConfig::from_scale(
                    DiTScale::Nano,
                    [64, 64],
                    2,
                    WorldActionConfig::Discrete { num_actions: 6 },
                )
                .with_patch_size(4)
                .with_reward_done(true)
                .with_memory_channels(24);
                let m = DiTWorldModel::new(cfg, &mut rng).unwrap();
                perturb_named(&m, PERTURB_PATS, 0.01, &mut rng);
                m
            };
            exercise("DiT", "shooter", dit, dtype, env.dev);
        }
    }
}
