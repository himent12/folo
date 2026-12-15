//! CPU forecast latency and output fingerprints for a pixel-space model.
//! Defaults to a seeded Nano. OMNI_WEIGHTS, OMNI_RGB and OMNI_HORIZON override
//! the model, starting context and number of autoregressive frames.

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use folo_core::{DType, Tensor, rng::Rng};
    use folo_data::world::Action;
    use folo_omni::{FoloOmniModel, OmniModelConfig, OmniRolloutEngine, load_omni_weights};
    use folo_world::{OdeSolver, SampleConfig, WorldActionConfig};
    use std::io::{BufWriter, Write};
    use std::time::Instant;

    let model = if let Some(weights) = std::env::var_os("OMNI_WEIGHTS") {
        load_omni_weights(weights).unwrap().0
    } else {
        eprintln!("Using an untrained Nano with seed 2316");
        let cfg = OmniModelConfig { image_size: [320, 96], context_len: 3, ..Default::default() };
        FoloOmniModel::new(cfg, &mut Rng::seed(2316)).unwrap()
    };
    let cfg = model.config();
    assert!(!cfg.latent_space, "expected a pixel-space checkpoint");
    assert_eq!(model.weight_dtype(), DType::F32, "expected F32 arithmetic after loading");
    let [w, h] = cfg.image_size;
    let l = cfg.context_len;
    let context = if let Some(path) = std::env::var_os("OMNI_RGB") {
        let pixels = std::fs::read(path).unwrap();
        let values = pixels.into_iter().map(|v| v as f32 / 127.5 - 1.0).collect();
        Tensor::from_vec(values, [l, h, w, 3])
            .unwrap()
            .permute([0, 3, 1, 2])
            .unwrap()
            .contiguous()
            .unwrap()
            .reshape([1, 3 * l, h, w])
            .unwrap()
    } else {
        Tensor::randn([1, 3 * l, h, w], 0., 0.4, &mut Rng::seed(42)).clamp(-1., 1.).unwrap()
    };
    let action = match cfg.action {
        WorldActionConfig::Discrete { .. } => Action::Discrete(0),
        WorldActionConfig::Continuous { dim } => Action::Continuous(vec![0.; dim]),
    };
    let mut engine = OmniRolloutEngine::new(model, SampleConfig::new(OdeSolver::Euler, 1), 42).unwrap();
    engine.reset_tensor(context, Some(42)).unwrap();
    let root = engine.fork_state();
    let horizon = std::env::var("OMNI_HORIZON").map_or(3, |s| s.parse().expect("integer horizon"));
    assert!(horizon > 0, "OMNI_HORIZON must be positive");
    let actions = vec![action; horizon];
    for steps in [1, 4] {
        engine.set_sample_config(SampleConfig::new(OdeSolver::Euler, steps)).unwrap();
        let mut times = Vec::new();
        let mut fingerprint = None;
        for i in 0..4 {
            engine.restore_state(&root).unwrap();
            let start = Instant::now();
            let outputs = engine.rollout(&actions).unwrap();
            let ms = start.elapsed().as_secs_f64() * 1000. / actions.len() as f64;
            if i > 0 {
                times.push(ms);
            }
            // Keep validation and optional cross-revision comparisons outside the timed loop.
            let mut dump = std::env::var_os("OMNI_DUMP_DIR").filter(|_| i == 0).map(|path| {
                let file = std::path::PathBuf::from(path).join(format!("euler-{steps}.f32"));
                BufWriter::new(std::fs::File::create_new(file).expect("choose a fresh dump directory"))
            });
            let mut hash = 0xcbf29ce484222325u64;
            let mut digest = |x: &Tensor| {
                x.with_f32_slice(|v| {
                    for f in v {
                        if let Some(w) = &mut dump {
                            w.write_all(&f.to_le_bytes()).unwrap();
                        }
                        assert!(f.is_finite());
                        hash = (hash ^ u64::from(f.to_bits())).wrapping_mul(0x100000001b3);
                    }
                })
                .unwrap()
            };
            for out in outputs {
                digest(&out.frame);
                digest(&out.raw_latent);
                let pyramid = out.future_pyramid.unwrap();
                for t in [&pyramid.f3, &pyramid.f4, &pyramid.f5]
                    .into_iter()
                    .chain(out.reward_tensor.iter())
                    .chain(out.done_logits.iter())
                {
                    digest(t);
                }
            }
            if let Some(memory) = &engine.state().memory {
                digest(memory);
            }
            if let Some(mut writer) = dump {
                writer.flush().unwrap();
            }
            assert_eq!(*fingerprint.get_or_insert(hash), hash);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "{w}x{h} L={l} horizon={horizon} Euler {steps} median {:.3} ms/frame fingerprint {:016x} samples {times:.2?}",
            times[1],
            fingerprint.unwrap()
        );
    }
}
