//! Compare RGB feedback on free-running Omni forecasts. Read a pixel-space
//! checkpoint from OMNI_WEIGHTS and raw RGB24 video from OMNI_RGB. Each
//! disjoint window contains the context followed by OMNI_HORIZON targets.
//! Use a zero action throughout. OMNI_MOTION enables learned feedback.
//! OMNI_MOTION_DUMP exports the uncorrected training windows to a new file.
//! See docs/OMNI.md and bench/motion/README.md for the input protocol.

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use folo_core::{DType, Device, Tensor, no_grad};
    use folo_data::{Image, world::Action};
    use folo_nn::Module;
    use folo_omni::{OmniRolloutEngine, load_omni_weights};
    use folo_vision::{model::v2::DEFAULT_IOU_FUSION_ALPHA, nms::NmsConfig};
    use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, image_to_neg_one_tensor};
    use std::io::{BufWriter, Write};

    let (Some(weights), Some(video)) = (std::env::var_os("OMNI_WEIGHTS"), std::env::var_os("OMNI_RGB"))
    else {
        eprintln!("Set OMNI_WEIGHTS and OMNI_RGB to a checkpoint and RGB24 video.");
        return;
    };
    let _ng = no_grad();
    let number = |key, fallback| std::env::var(key).map_or(fallback, |s| s.parse::<usize>().unwrap());
    let steps = number("OMNI_STEPS", 1);
    let horizon = number("OMNI_HORIZON", 6);
    assert!(horizon > 0 && steps > 0);
    let dev = if std::env::var_os("OMNI_CPU").is_some() { Device::Cpu } else { folo_gpu::init().unwrap() };
    let (mut model, _) = load_omni_weights(weights).unwrap();
    let cfg = model.config();
    assert!(!cfg.latent_space && model.weight_dtype() == DType::F32);
    let [w, h] = cfg.image_size;
    let l = cfg.context_len;
    let action = match cfg.action {
        WorldActionConfig::Discrete { .. } => Action::Discrete(0),
        WorldActionConfig::Continuous { dim } => Action::Continuous(vec![0.; dim]),
    };
    let past = vec![action.clone(); l - 1];
    model.to_device(dev).unwrap();
    model.eval();
    let base = SampleConfig::new(OdeSolver::Euler, steps)
        .with_deterministic_init(std::env::var_os("OMNI_ZERO_INIT").is_some())
        .with_antithetic_mean(std::env::var_os("OMNI_ANTITHETIC").is_some());
    base.validate().unwrap();
    let mut engine = OmniRolloutEngine::new(model, base, 42).unwrap();
    let rgb = std::fs::read(video).unwrap();
    let hw = h * w;
    let size = hw * 3;
    let span = l.checked_add(horizon).unwrap().checked_mul(size).unwrap();
    assert!(
        rgb.len().is_multiple_of(size) && rgb.len() >= span,
        "need at least one complete window of RGB24 frames"
    );
    let mut boxes = std::env::var_os("OMNI_BOXES")
        .map(|path| BufWriter::new(std::fs::File::create_new(path).expect("choose a new OMNI_BOXES path")));
    let motion = std::env::var_os("OMNI_MOTION").is_some();
    if motion {
        eprintln!("feedback=true selects the learned motion correction");
    }
    let config = |on| if motion { base.with_motion_feedback(on) } else { base.with_color_feedback(on) };
    let mut dump = std::env::var_os("OMNI_MOTION_DUMP").map(|path| {
        assert!(
            l >= 2 && horizon == 6 && rgb.len() == 20 * span,
            "training export expects two prior frames and 20 six-step windows"
        );
        BufWriter::new(std::fs::File::create_new(path).unwrap())
    });
    fn save(out: &mut impl Write, frame: &[f32]) {
        for v in frame {
            out.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    let nms = NmsConfig { conf: 0.001, ..NmsConfig::default() };
    let data = |t: &Tensor| t.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    let db = |sse: f64| -10. * (sse / (4. * size as f64)).max(1e-12).log10();
    println!("feedback,seed,j,psnr,copy_db,mae,temporal_mae,moving_sse,moving_channels,corrected_db");
    for (idx, window) in rgb.chunks_exact(span).enumerate() {
        let imgs: Vec<_> = window
            .chunks_exact(size)
            .map(|x| Image::from_raw(w as u32, h as u32, x.to_vec()).unwrap())
            .collect();
        let frames: Vec<_> = imgs
            .iter()
            .map(|img| data(&image_to_neg_one_tensor(img, Device::Cpu, DType::F32).unwrap()))
            .collect();
        let seed = 8100 + idx as u64;
        let orig = &frames[l - 1];
        for feedback in [false, true] {
            if let Some(out) = &mut dump {
                if feedback {
                    break;
                }
                save(out, &frames[l - 2]);
                save(out, orig);
            }
            engine.set_sample_config(config(feedback)).unwrap();
            engine.reset_frames_with_actions(&imgs[..l], &past, Some(seed)).unwrap();
            let mut prev = orig.clone();
            let mut older = frames[l.saturating_sub(2)].clone();
            for j in 0..horizon {
                let next = engine.step(&action).unwrap();
                assert!(data(&next.raw_latent).iter().all(|x| x.is_finite()));
                if let Some(out) = &mut boxes {
                    assert!(next.future_pyramid.is_some(), "model has no future pyramid");
                    let detections = next
                        .anticipated_detections(engine.omni_model(), &nms, DEFAULT_IOU_FUSION_ALPHA)
                        .unwrap();
                    let row = serde_json::json!({
                        "feedback": feedback, "seed": seed, "frame": idx * (l + horizon) + l + j,
                        "step": j + 1, "detections": detections
                    });
                    writeln!(out, "{row}").unwrap();
                }
                let pred = data(&next.frame);
                if let Some(out) = &mut dump {
                    save(out, &pred);
                    save(out, &frames[l + j]);
                    continue;
                }
                // Display-only control. Its projection never enters the engine.
                let shown = if feedback {
                    None
                } else {
                    let history = if motion && l > 1 {
                        [older.as_slice(), prev.as_slice()].concat()
                    } else {
                        prev.clone()
                    };
                    let channels = history.len() / hw;
                    let prior =
                        Tensor::from_vec(history, [1, channels, h, w]).unwrap().to_device(dev).unwrap();
                    let frame = config(true).finish_frame(next.frame, &prior, true).unwrap().0;
                    Some(data(&frame))
                };
                let (gt, last) = (&frames[l + j], &frames[l + j - 1]);
                let (mut err, mut copy, mut abs, mut temporal, mut moving) = (0., 0., 0., 0., 0.);
                let mut count = 0;
                for i in 0..hw {
                    let mut sq = 0.;
                    let mut moved = false;
                    for c in 0..3 {
                        let k = i + c * hw;
                        let change = gt[k] - last[k];
                        moved |= change.abs() > 0.1;
                        let d = f64::from(pred[k] - gt[k]);
                        sq += d * d;
                        abs += d.abs();
                        copy += f64::from(orig[k] - gt[k]).powi(2);
                        temporal += f64::from((pred[k] - prev[k] - change).abs());
                    }
                    err += sq;
                    if moved {
                        moving += sq;
                        count += 3;
                    }
                }
                let corrected = shown
                    .as_ref()
                    .map_or(err, |p| p.iter().zip(gt).map(|(a, b)| f64::from(a - b).powi(2)).sum());
                assert!(err.is_finite() && corrected.is_finite());
                println!(
                    "{feedback},{seed},{j},{},{},{},{},{moving},{count},{}",
                    db(err),
                    db(copy),
                    abs / size as f64,
                    temporal / size as f64,
                    db(corrected)
                );
                older = prev;
                prev = pred;
            }
        }
    }
    eprintln!(
        "{} windows, horizon {horizon}, Euler {steps}, {} GPU plan replays",
        rgb.len() / span,
        engine.plan_replays()
    );
    if let Some(out) = &mut boxes {
        out.flush().unwrap();
    }
    if let Some(mut out) = dump {
        out.flush().unwrap();
        return;
    }
    if let Some(pairs) = std::env::var_os("OMNI_TIME_PAIRS") {
        let pairs = pairs.to_str().unwrap().parse::<usize>().unwrap();
        assert!(!pairs.is_multiple_of(2), "choose an odd number of timing pairs");
        let sync = || {
            if let Some(ctx) = folo_gpu::context_for(dev) {
                ctx.sync().unwrap();
            }
        };
        let mut times = [Vec::new(), Vec::new()];
        let mut replays = [0u64; 2];
        // Warm a pair, then time the same context, solver and noise in
        // alternating order. Exclude reset, scoring and frame readback.
        for i in 0..=pairs {
            let idx = i % (rgb.len() / span);
            let imgs: Vec<_> = rgb[idx * span..idx * span + l * size]
                .chunks_exact(size)
                .map(|x| Image::from_raw(w as u32, h as u32, x.to_vec()).unwrap())
                .collect();
            for j in 0..2 {
                let mode = (i + j) % 2;
                engine.set_sample_config(config(mode == 1)).unwrap();
                engine.reset_frames_with_actions(&imgs, &past, Some(8100 + idx as u64)).unwrap();
                sync();
                let before = engine.plan_replays();
                let start = std::time::Instant::now();
                for _ in 0..horizon {
                    std::hint::black_box(engine.step(&action).unwrap());
                }
                sync();
                if i > 0 {
                    times[mode].push(start.elapsed().as_secs_f64() * 1000. / horizon as f64);
                    replays[mode] += engine.plan_replays() - before;
                }
            }
        }
        let [plain, active] = times.map(|mut ts| {
            ts.sort_by(f64::total_cmp);
            ts[pairs / 2]
        });
        eprintln!(
            "median ms/step over {pairs} pairs, ordinary={plain:.5} feedback={active:.5}, timed GPU replays {replays:?}"
        );
    }
}
