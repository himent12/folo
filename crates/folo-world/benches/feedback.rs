//! Paired, free-running tests of local color feedback on 64×64 pixel models.
//! Set FOLO_BENCH_UNET or FOLO_BENCH_DIT, plus either FOLO_BENCH_DATA (validation
//! episodes) or FOLO_BENCH_GAME (a discrete simulator). Set FOLO_BENCH_CPU_CHECK to a
//! window count for short CPU timing and a rollout fingerprint. FOLO_BENCH_CPU_HEUN
//! selects Heun instead of Euler for that check. Set FOLO_BENCH_CPU_DUMP
//! to a new file to compare predicted frames between builds. Set FOLO_BENCH_CONTROLS
//! for matched noise and evaluation-budget controls. FOLO_BENCH_MOTION selects
//! learned feedback. FOLO_BENCH_MOTION_DUMP exports training pairs to a new
//! file. See docs/WORLD.md and bench/motion/README.md.

#[cfg(not(target_arch = "wasm32"))]
mod common;

fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    native::run();
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::common::{
        GpuBenchEnv, alternating_timed, env_flag, env_parse, hash_rollout_step, load_dit_weights, median_f64,
        prep_eval, sync, to_cpu_f32,
    };
    use folo_core::{DType, Device, Tensor, no_grad, rng::Rng};
    use folo_data::{
        Image,
        world::{Action, EnvConfig, WorldDataset, create_env, open_world},
    };
    use folo_world::{
        OdeSolver, RolloutEngine, SampleConfig, WorldActionConfig, WorldModel, image_to_neg_one_tensor,
        load_world_weights,
    };
    use std::time::Instant;

    const HORIZON: usize = 16;
    const TRIALS: usize = 48;
    const SIDE: usize = 64;
    const HW: usize = SIDE * SIDE;

    struct Trial {
        seed: u64,
        frames: Vec<Image>,
        steps: Vec<Action>,
        rewards: Option<Vec<f32>>,
        terminal: Option<bool>,
    }

    fn trials(ctx: usize, nact: usize) -> Vec<Trial> {
        let k = ctx + HORIZON;
        let mut cases = Vec::new();
        if let Some(path) = std::env::var_os("FOLO_BENCH_DATA") {
            let data = open_world(std::path::Path::new(&path)).unwrap();
            let split = &data.val;
            assert_eq!(split.action_space().size(), nact);
            for ep in 0..split.len() {
                if split.episode_len(ep) < k {
                    continue;
                }
                let pos = (ep * 97 + 27) % (split.episode_len(ep) - k + 1);
                let tr = split.get_transitions(ep).unwrap();
                cases.push(Trial {
                    seed: 421 + ep as u64,
                    terminal: None,
                    frames: (pos..pos + k).map(|i| split.get_frame(ep, i).unwrap()).collect(),
                    steps: tr.actions_discrete[pos..pos + k - 1]
                        .iter()
                        .copied()
                        .map(Action::Discrete)
                        .collect(),
                    rewards: tr.rewards.map(|t| t[pos + ctx - 1..pos + k - 1].to_vec()),
                });
                if cases.len() == TRIALS {
                    break;
                }
            }
        } else {
            let game = std::env::var("FOLO_BENCH_GAME").expect("set FOLO_BENCH_GAME or FOLO_BENCH_DATA");
            let cfg = EnvConfig { resolution: [64, 64], continuous: Some(false), ..Default::default() };
            let mut env = create_env(&game, cfg).unwrap();
            let seed0: u64 = env_parse("FOLO_BENCH_SEED", 700_212);
            assert_eq!(env.action_space().size(), nact);
            for i in 0..TRIALS * 4 {
                let seed = seed0.checked_add(i as u64).unwrap();
                let (mut state, mut frames, mut steps, mut rewards, mut terminal) =
                    (seed, vec![env.reset(seed).frame], Vec::new(), Vec::new(), false);
                let burn = (i * 7) % 32;
                for _ in 0..burn + k - 1 {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let act = Action::Discrete(((state >> 32) as usize % nact) as u32);
                    let out = env.step(&act);
                    steps.push(act);
                    frames.push(out.frame);
                    rewards.push(out.reward);
                    if out.done.is_done() {
                        terminal = true;
                        break;
                    }
                }
                if frames.len() < burn + k {
                    continue;
                }
                cases.push(Trial {
                    seed,
                    frames: frames.split_off(burn),
                    steps: steps.split_off(burn),
                    rewards: Some(rewards.split_off(burn + ctx - 1)),
                    terminal: Some(terminal),
                });
                if cases.len() == TRIALS {
                    break;
                }
            }
        }
        assert!(!cases.is_empty(), "no complete validation windows");
        cases
    }

    fn pixels(img: &Image) -> Vec<f32> {
        let v = to_cpu_f32(&image_to_neg_one_tensor(img, Device::Cpu, DType::F32).unwrap());
        assert_eq!(v.len(), 3 * HW);
        v
    }

    // 7×7 uniform windows in [0,1], all channels, population moments. Measure
    // floating-point images before any conversion to display bytes.
    fn ssim(p: &[f32], gt: &[f32]) -> f64 {
        let mut sum = 0.;
        for c in 0..3 {
            for y in 0..SIDE - 6 {
                for x in 0..SIDE - 6 {
                    let (mut a, mut b, mut a2, mut b2, mut ab) = (0., 0., 0., 0., 0.);
                    for j in 0..7 {
                        let i = c * HW + (y + j) * SIDE + x;
                        for k in i..i + 7 {
                            let u = (f64::from(p[k]) + 1.) / 2.;
                            let v = (f64::from(gt[k]) + 1.) / 2.;
                            a += u;
                            b += v;
                            a2 += u * u;
                            b2 += v * v;
                            ab += u * v;
                        }
                    }
                    let (u, v) = (a / 49., b / 49.);
                    let var = (a2 + b2) / 49. - u * u - v * v;
                    let cov = ab / 49. - u * v;
                    sum += (2. * u * v + 0.0001) * (2. * cov + 0.0009)
                        / ((u * u + v * v + 0.0001) * (var + 0.0009));
                }
            }
        }
        sum / (3 * (SIDE - 6).pow(2)) as f64
    }

    fn psnr(mse: f64) -> f64 {
        -10. * (mse / 4.).max(1e-12).log10()
    }

    #[derive(Default)]
    struct Summary {
        first: f64,
        quality: f64,
        similarity: f64,
        moving_error: f64,
        moving: usize,
        temporal: f64,
        reward: f64,
        n_rewards: usize,
    }

    impl Summary {
        fn observe(&mut self, p: &[f32], gt: &[f32], prev: &[f32], prev_gt: &[f32], first: bool) {
            let mut sq = 0.;
            let mut delta = 0.;
            for i in 0..HW {
                let mut moved = false;
                let mut err = 0.;
                for c in 0..3 {
                    let j = i + c * HW;
                    let change = gt[j] - prev_gt[j];
                    moved |= change.abs() > 0.1;
                    err += f64::from(p[j] - gt[j]).powi(2);
                    delta += f64::from((p[j] - prev[j] - change).abs());
                }
                sq += err;
                if moved {
                    self.moving_error += err;
                    self.moving += 3;
                }
            }
            assert!(sq.is_finite());
            let db = psnr(sq / (3 * HW) as f64);
            if first {
                self.first += db;
            }
            self.quality += db;
            self.temporal += delta / (3 * HW) as f64;
            self.similarity += ssim(p, gt);
        }
        fn observe_reward(&mut self, pred: Option<f32>, truth: Option<&[f32]>, j: usize) {
            if let (Some(r), Some(rs)) = (pred, truth) {
                self.reward += f64::from((r - rs[j]).abs());
                self.n_rewards += 1;
            }
        }

        fn csv_prefix(&self, seed: u64) -> String {
            let n = HORIZON as f64;
            format!(
                "{seed},{},{},{},{},{},{},{},{}",
                self.first,
                self.quality / n,
                self.similarity / n,
                self.moving_error,
                self.moving,
                self.temporal / n,
                self.reward,
                self.n_rewards
            )
        }
    }

    fn mse_psnr(a: &[f32], b: &[f32]) -> f64 {
        let sq: f64 = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum();
        assert!(sq.is_finite());
        psnr(sq / b.len() as f64)
    }

    fn write_f32s(w: &mut std::io::BufWriter<std::fs::File>, vals: &[f32]) {
        use std::io::Write;
        for &x in vals {
            w.write_all(&x.to_le_bytes()).unwrap();
        }
    }

    fn reset<W: WorldModel>(engine: &mut RolloutEngine<W>, t: &Trial, ctx: usize) {
        engine.reset_frames_with_actions(&t.frames[..ctx], &t.steps[..ctx - 1], Some(t.seed)).unwrap();
    }

    // A short, CPU-only measurement for comparing revisions. The fingerprint
    // covers what flows into the next step as well as the displayed result.
    fn check_cpu<W: WorldModel>(engine: &mut RolloutEngine<W>, cases: &[Trial], ctx: usize, count: usize) {
        use std::io::{BufWriter, Write};
        assert!((1..=cases.len()).contains(&count), "choose 1..={} windows", cases.len());
        reset(engine, &cases[0], ctx);
        for a in &cases[0].steps[ctx - 1..ctx + 1] {
            std::hint::black_box(engine.step(a).unwrap());
        }
        let mut dump = std::env::var_os("FOLO_BENCH_CPU_DUMP").map(|p| {
            BufWriter::new(std::fs::File::create_new(p).expect("choose a fresh FOLO_BENCH_CPU_DUMP"))
        });
        let mut hash = 0xcbf29ce484222325u64;
        for t in &cases[..count] {
            reset(engine, t, ctx);
            for a in &t.steps[ctx - 1..] {
                let out = engine.step(a).unwrap();
                hash_rollout_step(&mut hash, out, engine, |vals| {
                    if let Some(w) = &mut dump {
                        write_f32s(w, vals);
                    }
                });
            }
        }
        if let Some(mut w) = dump {
            w.flush().unwrap();
        }
        let mut ms = [0.; 7];
        for (i, t) in ms.iter_mut().enumerate() {
            let trial = &cases[i % cases.len()];
            reset(engine, trial, ctx);
            let start = Instant::now();
            for a in &trial.steps[ctx - 1..] {
                std::hint::black_box(engine.step(a).unwrap());
            }
            *t = start.elapsed().as_secs_f64() * 1000. / HORIZON as f64;
        }
        println!(
            "CPU {count} × {HORIZON} steps, hash={hash:016x}, median {:.5} ms/step",
            median_f64(&mut ms)
        );
    }

    // Matched eager controls. Each method receives the same contexts at reset,
    // then consumes only its own outputs and the recorded action sequence.
    fn controls<W: WorldModel>(model: &W, cases: &[Trial], ctx: usize, dev: Device) {
        use folo_world::{sample_next_frame_from_noise_with_memory, sampler::OdeEndpoint};
        assert!(model.codec().is_pixel_identity());
        let history = ctx > 1 && model.supports_action_history();
        println!(
            "mode,seed,step1,psnr,ssim,moving_sse,moving,temporal,reward,n_rewards,n_done,done,hits,positives,brier_sum"
        );
        use std::io::{BufWriter, Write};

        let mut dump = std::env::var_os("FOLO_BENCH_MOTION_DUMP")
            .map(|path| BufWriter::new(std::fs::File::create_new(path).unwrap()));
        let settings: &[&str] = if dump.is_some() {
            assert!(
                ctx >= 2 && cases.len() == TRIALS,
                "training export expects two prior frames and 48 windows"
            );
            &["raw", "rawmean", "zero", "raw-f", "rawmean-f"]
        } else if env_flag("FOLO_BENCH_MOTION") {
            &["raw", "raw-f", "raw-m", "rawmean", "rawmean-f", "rawmean-m", "zero", "zero-f", "zero-m"]
        } else {
            &["raw", "rawmean", "indraw", "zero", "two"]
        };
        for &setting in settings {
            let mode = setting.split_once('-').map_or(setting, |(mode, _)| mode);
            let cfg = SampleConfig::new(OdeSolver::Euler, if mode == "two" { 2 } else { 1 })
                .with_deterministic_init(mode == "zero")
                .with_antithetic_mean(mode == "rawmean")
                .with_color_feedback(setting.ends_with("-f"))
                .with_motion_feedback(setting.ends_with("-m"));
            for t in cases {
                let frames = t.frames[..ctx].iter().flat_map(pixels).collect();
                let mut context =
                    Tensor::from_vec(frames, [1, 3 * ctx, SIDE, SIDE]).unwrap().to_device(dev).unwrap();
                let mut memory = None;
                let mut prev = pixels(&t.frames[ctx - 1]);
                let mut older = dump.as_ref().map(|_| pixels(&t.frames[ctx - 2]));
                let mut prev_gt = prev.clone();
                let mut s = Summary::default();
                let (mut decisions, mut done, mut hits, mut positives, mut brier) = (0, 0, 0, 0, 0.);
                for j in 0..HORIZON {
                    let noise = |seed| {
                        let mut rng = Rng::seed(folo_data::mix_seed(&[seed, j as u64, 0x574F_524C]));
                        Tensor::randn_on([1, 3, SIDE, SIDE], 0., 1., DType::F32, dev, &mut rng).unwrap()
                    };
                    let n = if history { ctx } else { 1 };
                    let ids: Vec<_> = t.steps[j + ctx - n..j + ctx]
                        .iter()
                        .map(|a| {
                            let Action::Discrete(id) = a else { panic!("expected discrete actions") };
                            *id
                        })
                        .collect();
                    let action =
                        if history { Tensor::from_vec(ids, [1, n]) } else { Tensor::from_vec(ids, [1]) }
                            .unwrap()
                            .to_device(dev)
                            .unwrap();
                    let z = if cfg.deterministic_init {
                        Tensor::zeros_with([1, 3, SIDE, SIDE], DType::F32, dev).unwrap()
                    } else {
                        noise(t.seed)
                    };
                    let solve = |z: &Tensor| {
                        sample_next_frame_from_noise_with_memory(
                            model,
                            &context,
                            &action,
                            z,
                            memory.as_ref(),
                            &cfg,
                        )
                        .unwrap()
                    };
                    let first = solve(&z);
                    let out = if mode == "indraw" {
                        let endpoint = |v: folo_world::SampleOutput| OdeEndpoint {
                            raw_frame: v.raw_frame,
                            reward: v.reward,
                            done_logits: v.done_logits,
                            memory: v.memory,
                        };
                        let second = solve(&noise(t.seed.wrapping_add(1 << 32)));
                        endpoint(first)
                            .midpoint(endpoint(second))
                            .unwrap()
                            .finish(&cfg, &context, true)
                            .unwrap()
                    } else {
                        first
                    };
                    let pred = to_cpu_f32(&out.frame);
                    assert!(to_cpu_f32(&out.raw_frame).iter().all(|v| v.is_finite()));
                    let gt = pixels(&t.frames[ctx + j]);
                    if let (Some(w), Some(past)) = (&mut dump, &mut older) {
                        let original = to_cpu_f32(&out.raw_frame.clamp(-1., 1.).unwrap());
                        for frame in [&*past, &prev, &original, &gt] {
                            write_f32s(w, frame);
                        }
                        past.copy_from_slice(&prev);
                    }
                    s.observe(&pred, &gt, &prev, &prev_gt, j == 0);
                    let pred_r = out.reward.as_ref().map(|r| folo_world::symexp_f32(to_cpu_f32(r)[0]));
                    s.observe_reward(pred_r, t.rewards.as_deref(), j);
                    if let (Some(d), Some(terminal)) = (out.done_logits.as_ref(), t.terminal) {
                        let d = to_cpu_f32(d);
                        let (running, end) = (d[0], d[1]);
                        assert!(running.is_finite() && end.is_finite());
                        let p = 1. / (1. + (f64::from(running) - f64::from(end)).exp());
                        let truth = terminal && j + 1 == HORIZON;
                        decisions += 1;
                        done += i32::from(end > running);
                        hits += i32::from(end > running && truth);
                        positives += i32::from(truth);
                        brier += (p - f64::from(u8::from(truth))).powi(2);
                    }
                    (prev, prev_gt, memory) = (pred, gt, out.memory);
                    context = if ctx == 1 {
                        out.frame
                    } else {
                        Tensor::cat(&[context.narrow(1, 3, 3 * (ctx - 1)).unwrap(), out.frame], 1).unwrap()
                    };
                }
                println!("{setting},{},{decisions},{done},{hits},{positives},{brier}", s.csv_prefix(t.seed));
            }
        }
        if let Some(mut w) = dump {
            w.flush().unwrap();
        }
    }

    fn exercise<W: WorldModel>(model: W, dev: Device) {
        assert_eq!(model.config().image_size, [64, 64]);
        let WorldActionConfig::Discrete { num_actions } = model.config().action else {
            panic!("expected discrete actions");
        };
        let ctx = model.config().context_len;
        let cases = trials(ctx, num_actions);
        let model = prep_eval(model, DType::F32, dev);
        if env_flag("FOLO_BENCH_CONTROLS") || env_flag("FOLO_BENCH_MOTION_DUMP") {
            controls(&model, &cases, ctx, dev);
            return;
        }
        let mut engine = RolloutEngine::new(model, SampleConfig::default(), 42).unwrap();
        let base = SampleConfig::new(OdeSolver::Euler, env_parse("FOLO_BENCH_STEPS", 1))
            .with_deterministic_init(env_flag("FOLO_BENCH_ZERO_INIT"))
            .with_antithetic_mean(env_flag("FOLO_BENCH_ANTITHETIC"));
        if let Ok(count) = std::env::var("FOLO_BENCH_CPU_CHECK") {
            let mut sample = base.with_cfg_scale(env_parse("FOLO_BENCH_CFG", 1.));
            if env_flag("FOLO_BENCH_CPU_HEUN") {
                sample.solver = OdeSolver::Heun;
            }
            engine.set_sample_config(sample).unwrap();
            check_cpu(&mut engine, &cases, ctx, count.parse().unwrap());
            return;
        }
        let motion = env_flag("FOLO_BENCH_MOTION");
        if motion {
            eprintln!("feedback=true selects the learned motion correction");
        }
        let config = |on| if motion { base.with_motion_feedback(on) } else { base.with_color_feedback(on) };
        // No ground-truth frames after the reset enter the model.
        println!(
            "feedback,seed,first_db,mean_db,ssim,moving_sse,moving_channels,temporal_mae,reward_abs,rewards,copy_db,corrected_db"
        );
        for on in [false, true] {
            engine.set_sample_config(config(on)).unwrap();
            for t in &cases {
                reset(&mut engine, t, ctx);
                let mut prev = pixels(&t.frames[ctx - 1]);
                let mut older = pixels(&t.frames[ctx.saturating_sub(2)]);
                let initial = prev.clone();
                let mut copy = 0.;
                let mut corrected = 0.;
                let mut prev_gt = prev.clone();
                let mut s = Summary::default();
                for j in 0..HORIZON {
                    let out = engine.step(&t.steps[ctx - 1 + j]).unwrap();
                    let gt = pixels(&t.frames[ctx + j]);
                    assert!(to_cpu_f32(&out.raw_latent).iter().all(|x| x.is_finite()));
                    let pred = to_cpu_f32(&out.frame);
                    s.observe(&pred, &gt, &prev, &prev_gt, j == 0);
                    copy += mse_psnr(&initial, &gt);
                    // Isolate the value of feeding the correction back. When
                    // disabled, project only the frame shown to the observer.
                    // The engine and its next input receive the original frame.
                    if !on {
                        let history = if motion && ctx > 1 {
                            [older.as_slice(), prev.as_slice()].concat()
                        } else {
                            prev.clone()
                        };
                        let ch = history.len() / HW;
                        let prior =
                            Tensor::from_vec(history, [1, ch, SIDE, SIDE]).unwrap().to_device(dev).unwrap();
                        let shown = config(true).finish_frame(out.frame.clone(), &prior, true).unwrap().0;
                        corrected += mse_psnr(&to_cpu_f32(&shown), &gt);
                    }
                    s.observe_reward(out.reward().unwrap(), t.rewards.as_deref(), j);
                    (older, prev, prev_gt) = (prev, pred, gt);
                }
                let n = HORIZON as f64;
                println!(
                    "{on},{},{},{}",
                    s.csv_prefix(t.seed),
                    copy / n,
                    if on { s.quality / n } else { corrected / n }
                );
            }
        }
        let mut replays = [0u64; 2];
        let mut timed = alternating_timed(22, |i, mode| {
            let trial = &cases[i % cases.len()];
            engine.set_sample_config(config(mode == 1)).unwrap();
            reset(&mut engine, trial, ctx);
            sync(dev);
            let before = engine.plan_replays();
            let start = Instant::now();
            for a in &trial.steps[ctx - 1..] {
                std::hint::black_box(engine.step(a).unwrap());
            }
            sync(dev);
            if i != 0 {
                replays[mode] += engine.plan_replays() - before;
            }
            start.elapsed().as_secs_f64() * 1000. / HORIZON as f64
        });
        let [base, active] = [median_f64(&mut timed[0][1..]), median_f64(&mut timed[1][1..])];
        eprintln!(
            "{} trials, median ms/step over 21 pairs, ordinary={base:.5} feedback={active:.5}, timed GPU replays {replays:?}",
            cases.len()
        );
    }

    pub(super) fn run() {
        let _guard = no_grad();
        let dev = if env_flag("FOLO_BENCH_CPU") || env_flag("FOLO_BENCH_CPU_CHECK") {
            Device::Cpu
        } else {
            let Some(env) = GpuBenchEnv::init() else { return };
            env.dev
        };
        if let Some(path) = std::env::var_os("FOLO_BENCH_DIT") {
            exercise(load_dit_weights(path, &mut Rng::seed(42)), dev);
        } else if let Some(path) = std::env::var_os("FOLO_BENCH_UNET") {
            exercise(load_world_weights(path).unwrap().0, dev);
        } else {
            eprintln!("Set FOLO_BENCH_UNET or FOLO_BENCH_DIT to a trained 64×64 checkpoint.");
        }
    }
}
