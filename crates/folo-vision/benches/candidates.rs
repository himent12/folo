//! Candidate-first prediction (docs/MODEL.md §9.5) on real images with trained weights.
//! Run with `cargo bench -p folo-vision --bench candidates` (`FOLO_BENCH_WEIGHTS`, `FOLO_BENCH_IMAGES`,
//! `FOLO_BENCH_IMAGES_N`, `FOLO_BENCH_CONF`, `FOLO_BENCH_FUSION`, `FOLO_BENCH_VERIFY`, `FOLO_BENCH_SWEEP`,
//! `FOLO_BENCH_SWEEP_N`, `FOLO_BENCH_ROUNDS`, `FOLO_BENCH_DEVICE`, `FOLO_BENCH_PRECISION`).

mod common;

use std::hint::black_box;
use std::time::Instant;

use common::{cand_bits, det_bits, env, env_opt, list_image_paths, median, ms, quantile_usize};
use folo_core::{Device, Tensor, no_grad};
use folo_vision::fusion::BoxFusion;
use folo_vision::nms::NmsConfig;
use folo_vision::predict::{Precision, PredictConfig, Predictor};

/// Fixed-input, weights-free timing of the V2 IoU predictor, including decode and readback.
fn bench_iou_replay() {
    use folo_core::rng::Rng;
    use folo_nn::Module;
    use folo_vision::model::v2::{FoloV2Config, FoloV2Model};

    folo_gpu::request_tensor_cores();
    let dev = folo_gpu::init().expect("IoU replay bench requires a GPU");
    let image = folo_data::Image::new(256, 256, [67, 121, 102]);
    let rounds = env("FOLO_BENCH_ROUNDS", 80usize).max(1);
    for prec in [Precision::F32, Precision::F16] {
        let cfg = FoloV2Config::new("n", 4).unwrap().with_iou_head(true);
        let mut model = FoloV2Model::with_rng(cfg, &mut Rng::seed(71)).unwrap();
        model.eval();
        model.fuse().unwrap();
        model.to_device(dev).unwrap();
        let pred = Predictor::from_detector_with_precision(
            model.into(),
            PredictConfig { imgsz: 256, conf: 0.25, ..Default::default() },
            prec,
        )
        .unwrap();
        if pred.precision() != prec {
            continue;
        }
        for _ in 0..12 {
            black_box(pred.predict(&image).unwrap());
        }
        let start = pred.detector().plan_replays();
        let mut times = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let now = Instant::now();
            black_box(pred.predict(&image).unwrap());
            times.push(ms(now.elapsed()));
        }
        let replays = pred.detector().plan_replays() - start;
        times.sort_unstable_by(f64::total_cmp);
        println!(
            "folo2-n 4 classes + IoU 256x256 {prec:?} median {:.3} ms p90 {:.3} ms replays {replays}/{rounds} refusal {:?}",
            times[rounds / 2],
            times[9 * rounds / 10],
            pred.detector().plan_refusal(),
        );
    }
}

fn main() {
    if std::env::args().any(|arg| arg == "--iou-replay") {
        return bench_iou_replay();
    }
    let (Some(weights), Some(dir)) =
        (env_opt::<String>("FOLO_BENCH_WEIGHTS"), env_opt::<String>("FOLO_BENCH_IMAGES"))
    else {
        return println!(
            "candidates bench skipped: set FOLO_BENCH_WEIGHTS (a .folo file) and FOLO_BENCH_IMAGES (an image folder)"
        );
    };
    let conf: f32 = env("FOLO_BENCH_CONF", 0.25);
    let paths = list_image_paths(&dir, env("FOLO_BENCH_IMAGES_N", usize::MAX));
    let gpu = env_opt::<String>("FOLO_BENCH_DEVICE").is_some_and(|d| d == "gpu");
    let prec: Precision = env("FOLO_BENCH_PRECISION", Precision::F32);
    let dev =
        if gpu { folo_gpu::init().expect("FOLO_BENCH_DEVICE=gpu: no GPU adapter") } else { Device::Cpu };
    let pred = Predictor::open_on(&weights, PredictConfig::default(), dev, prec).expect("weights");
    let model = pred.model();
    let fusion = match env_opt::<String>("FOLO_BENCH_FUSION").as_deref() {
        None | Some("none") => BoxFusion::None,
        Some("vote") => BoxFusion::Vote,
        Some("dfl") => BoxFusion::Dfl,
        Some("sebf") => BoxFusion::Sebf,
        Some(f) => panic!("FOLO_BENCH_FUSION: {f} is not none, vote, dfl or sebf"),
    };
    let nms = NmsConfig { conf, fusion, ..NmsConfig::default() };
    let vmode = env_opt::<String>("FOLO_BENCH_VERIFY");
    let verify = vmode.as_deref() == Some("1");
    let unplanned = (vmode.as_deref() == Some("plan")).then(|| {
        let p = Predictor::open_on(&weights, PredictConfig::default(), dev, prec).expect("weights");
        p.model().set_forward_plans(false);
        p
    });
    println!(
        "candidates bench: {weights} ({}, head {}) on {dev:?} {prec:?}{}, {} images from {dir}, conf {conf}, fusion {}, {} threads",
        model.arch(),
        model.head_mode(),
        if gpu {
            format!(" ({})", folo_gpu::GpuContext::shared().expect("context").tensor_cores_status())
        } else {
            String::new()
        },
        paths.len(),
        fusion.as_str(),
        rayon::current_num_threads()
    );
    let prepare = |p: &std::path::Path| -> Tensor {
        let img = folo_data::read_image(p).expect("image");
        pred.prepare(std::slice::from_ref(&img), true).expect("prepare").input
    };

    let _g = no_grad();
    let (mut per_level, mut total, mut mismatched): ([Vec<usize>; 3], Vec<usize>, usize) = Default::default();
    for p in &paths {
        let x = prepare(p);
        let (h, w) = (x.dims()[2], x.dims()[3]);
        let anchors = model.anchors(h, w);
        let cands = model.predict_candidates(&x, &nms).expect("candidates");
        let c = &cands[0];
        for (l, lv) in anchors.levels.iter().enumerate() {
            let range = lv.start as u32..(lv.start + lv.height * lv.width) as u32;
            per_level[l].push(c.cands.iter().filter(|c| range.contains(&c.anchor)).count());
        }
        total.push(c.cands.len());
        if let Some(u) = &unplanned {
            let want = u.model().predict_candidates(&x, &nms).expect("candidates");
            if cand_bits(c) != cand_bits(&want[0]) {
                mismatched += 1;
                println!("MISMATCH {} ({}x{})", p.display(), w, h);
            }
        }
        if verify {
            let lazy = model.finish_candidates(c, &nms);
            let dense = model.forward(&x).expect("forward").detections(&nms).expect("detections");
            if det_bits(&lazy) != det_bits(&dense[0]) {
                mismatched += 1;
                println!("MISMATCH {}", p.display());
            }
        }
    }
    for (name, v) in ["P3", "P4", "P5", "total"].iter().zip(per_level.iter_mut().chain([&mut total])) {
        let mean = v.iter().sum::<usize>() as f64 / v.len() as f64;
        println!(
            "candidates {name:<5} median {:>5}   p90 {:>5}   p99 {:>5}   max {:>5}   mean {mean:>7.1}",
            quantile_usize(v, 0.5),
            quantile_usize(v, 0.9),
            quantile_usize(v, 0.99),
            quantile_usize(v, 1.0),
        );
    }
    if unplanned.is_some() {
        println!(
            "verified {} images against plans off: {mismatched} mismatched; {} answered from a plan (last refusal: {:?})",
            paths.len(),
            model.plan_replays(),
            model.plan_refusal()
        );
        assert_eq!(mismatched, 0, "planned candidates differ from the unplanned ones");
    }
    if verify {
        println!("verified {} images against the dense path: {mismatched} mismatched", paths.len());
        assert_eq!(mismatched, 0, "candidate-first detections differ from the dense path's");
    }

    if env_opt::<String>("FOLO_BENCH_SWEEP").as_deref() == Some("1") {
        let n = env("FOLO_BENCH_SWEEP_N", 32usize).min(paths.len());
        let rounds: usize = env("FOLO_BENCH_ROUNDS", 3);
        let inputs: Vec<Tensor> = paths[..n].iter().map(|p| prepare(p)).collect();
        println!("sweep: {n} images, {rounds} rounds, times are the median per image of the model step");
        for conf in [0.5f32, 0.25, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001] {
            let nms = NmsConfig { conf, fusion, ..NmsConfig::default() };
            let (mut lazy_t, mut dense_t, mut counts) = (Vec::new(), Vec::new(), [0usize; 3]);
            for r in 0..rounds {
                for (i, x) in inputs.iter().enumerate() {
                    let run_lazy = || {
                        let s = Instant::now();
                        let c = model.predict_candidates(x, &nms).expect("candidates");
                        let d = model.finish_candidates(&c[0], &nms);
                        (ms(s.elapsed()), c, d)
                    };
                    let run_dense = || {
                        let s = Instant::now();
                        let d = model.forward(x).expect("forward").detections(&nms).expect("detections");
                        (ms(s.elapsed()), d)
                    };
                    let ((tl, c, dl), (td, dd)) = if (r + i) % 2 == 0 {
                        let l = run_lazy();
                        (l, run_dense())
                    } else {
                        let d = run_dense();
                        (run_lazy(), d)
                    };
                    assert_eq!(
                        det_bits(&dl),
                        det_bits(&dd[0]),
                        "conf {conf}: candidate-first and dense differ"
                    );
                    if r == 0 {
                        let (h, w) = (x.dims()[2], x.dims()[3]);
                        for (l, lv) in model.anchors(h, w).levels.iter().enumerate() {
                            let range = lv.start as u32..(lv.start + lv.height * lv.width) as u32;
                            counts[l] += c[0].cands.iter().filter(|c| range.contains(&c.anchor)).count();
                        }
                    }
                    lazy_t.push(black_box(tl));
                    dense_t.push(td);
                }
            }
            let (l, d) = (median(&mut lazy_t), median(&mut dense_t));
            let c = counts.map(|c| c as f64 / n as f64);
            println!(
                "conf {conf:<6} candidates P3 {:>7.1} P4 {:>6.1} P5 {:>6.1}   candidate-first {l:>6.2} ms   dense {d:>6.2} ms   ratio {:.3}",
                c[0],
                c[1],
                c[2],
                l / d
            );
        }
    }
}
