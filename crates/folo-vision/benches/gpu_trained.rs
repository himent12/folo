//! End-to-end GPU prediction with trained weights on real images (docs/BENCHMARKS.md).
//! Run with `cargo bench -p folo-vision --bench gpu_trained` (`FOLO_BENCH_WEIGHTS`, `FOLO_BENCH_IMAGES`,
//! `FOLO_BENCH_IMAGES_N`, `FOLO_BENCH_SCALES`, `FOLO_BENCH_PRECISION`, `FOLO_BENCH_ITERS`,
//! `FOLO_BENCH_PLANS=toggle`, `FOLO_BENCH_ROUNDS`, `FOLO_BENCH_VIEWS=1`).

mod common;

use std::hint::black_box;
use std::time::Duration;

use common::{
    env, env_list, env_opt, env_weights_images, gpu_calls, gpu_init, gpu_latency, gpu_prec_ready,
    load_images, parse_precisions, pct_ref, range_summary, resize_all,
};
use folo_core::Device;
use folo_data::Image;
use folo_vision::nms::NmsConfig;
use folo_vision::predict::{Precision, PredictConfig, Predictor};

fn toggle(dev: Device, path: &str, prec: Precision, label: &str, images: &[Image], iters: usize) {
    let rounds: usize = env("FOLO_BENCH_ROUNDS", 6);
    let on = Predictor::open_on(path, PredictConfig::default(), dev, prec).expect("predictor");
    let off = Predictor::open_on(path, PredictConfig::default(), dev, prec).expect("predictor");
    off.model().set_forward_plans(false);
    let nms = NmsConfig { conf: on.config().conf, ..NmsConfig::default() };
    let x = on.prepare(std::slice::from_ref(&images[0]), true).expect("prepare").input;
    const ROWS: [&str; 3] = ["b1", "b1 one", "step"];
    let mut all: [[Vec<f64>; 2]; 3] = Default::default();
    let mut med: [[Vec<f64>; 2]; 3] = Default::default();
    for r in 0..rounds {
        for k in 0..2 {
            let side = (r + k) % 2;
            let pred = if side == 0 { &on } else { &off };
            let mut next = 0;
            let v = [
                gpu_calls(dev, 20, iters, || {
                    black_box(pred.predict(&images[next % images.len()]).expect("predict"));
                    next += 1;
                }),
                gpu_calls(dev, 20, iters, || drop(black_box(pred.predict(&images[0]).expect("predict")))),
                gpu_calls(dev, 20, iters, || {
                    drop(black_box(pred.model().predict_candidates(&x, &nms).expect("candidates")))
                }),
            ];
            for (row, v) in v.into_iter().enumerate() {
                med[row][side].push(pct_ref(&v, 0.5));
                all[row][side].extend(v);
            }
        }
    }
    println!(
        "trained {label}: plans answered {} calls (last refusal {:?}); the plans-off side {}",
        on.model().plan_replays(),
        on.model().plan_refusal(),
        off.model().plan_replays()
    );
    for (row, name) in ROWS.iter().enumerate() {
        let side = |s: usize| {
            let (a, m) = (&all[row][s], &med[row][s]);
            format!(
                "p50 {:>6.3} p90 {:>6.3} p99 {:>6.3} rounds {}",
                pct_ref(a, 0.5),
                pct_ref(a, 0.9),
                pct_ref(a, 0.99),
                range_summary(m)
            )
        };
        let (a, b) = (pct_ref(&all[row][0], 0.5), pct_ref(&all[row][1], 0.5));
        println!("  {name:<7} on  {}", side(0));
        println!("  {name:<7} off {}   on vs off p50 {:+.1}%", side(1), (a / b - 1.0) * 100.0);
    }
}

// Predecode once. Time predict-only wall clock. Hash each image's detections
// outside the timed interval, with a length prefix to preserve batch boundaries.
fn views(
    dev: Device,
    path: &str,
    prec: Precision,
    label: &str,
    images: &[Image],
    hd: &[Image],
    iters: usize,
) {
    use folo_vision::fusion::{BoxFusion, ScoreRule};
    const SIDES: [u32; 4] = [576, 640, 832, 1152];
    let cfg = PredictConfig {
        imgsz: 640,
        conf: 0.25,
        iou: 0.78,
        max_det: 1000,
        fusion: BoxFusion::Sebf,
        score: ScoreRule::DflRank,
        ..Default::default()
    };
    let pred = Predictor::open_on(path, cfg, dev, prec).expect("predictor");
    for (data, src) in [("original", images), ("720p", hd)] {
        for n in [1, 4] {
            let chunks = src.chunks_exact(n);
            if chunks.len() == 0 {
                continue;
            }
            for mode in ["pair", "pyramid", "refined"] {
                let mut wall = Vec::new();
                let mut pre = Vec::new();
                let mut hash = 0xcbf29ce484222325u64;
                let mut boxes = 0usize;
                for (i, batch) in chunks.clone().cycle().take(8 + iters).enumerate() {
                    let start = std::time::Instant::now();
                    let out = match mode {
                        "pair" => pred.predict_batch_paired(batch, 960),
                        "pyramid" => pred.predict_batch_pyramid(batch, SIDES),
                        _ => pred.predict_batch_refined_pyramid(batch, SIDES),
                    }
                    .expect("multi-view prediction");
                    folo_core::backend::synchronize(dev).expect("sync");
                    let ms = common::ms(start.elapsed()) / n as f64;
                    assert_eq!(out.len(), n);
                    if i < 8 {
                        continue;
                    }
                    wall.push(ms);
                    pre.push(out[0].timing.preprocess_ms);
                    for p in out {
                        let bits = common::detections::det_bits(&p.detections);
                        boxes += bits.len();
                        for word in std::iter::once(bits.len() as u32).chain(bits.into_iter().flatten()) {
                            hash = (hash ^ u64::from(word)).wrapping_mul(0x100000001b3);
                        }
                    }
                }
                let times = common::stats_f64(&mut wall);
                let prep = common::stats_f64(&mut pre);
                println!(
                    "views {label} {data} {mode} {n} {iters} {:.5} {:.5} {:.5} {boxes} {hash:016x}",
                    times.median, times.p90, prep.median
                );
            }
        }
    }
}

fn main() {
    let Some((weights, dir)) = env_weights_images(
        "gpu_trained bench skipped: set FOLO_BENCH_WEIGHTS (with {scale}) and FOLO_BENCH_IMAGES",
    ) else {
        return;
    };
    let Some((dev, ctx)) = gpu_init("benchmark") else { return };
    let s = ctx.summary();
    let images = load_images(&dir, env("FOLO_BENCH_IMAGES_N", 16));
    let (hd, sq) = (resize_all(&images, 1280, 720), resize_all(&images, 640, 640));
    let iters: usize = env("FOLO_BENCH_ITERS", 100);
    assert!(iters > 0 && !images.is_empty(), "expected positive iteration count and at least one image");
    println!(
        "gpu_trained bench on {} ({}, driver {}): {} images from {dir}",
        s.name,
        s.backend,
        s.driver,
        images.len()
    );
    let tc = ctx.tensor_cores();
    let warm = Duration::from_secs(1);
    for scale in env_list("FOLO_BENCH_SCALES", "n,s") {
        let path = weights.replace("{scale}", &scale);
        for (p, prec, on) in parse_precisions("f32,f16,f16tc") {
            if !gpu_prec_ready(dev, &ctx, &format!("folo-{scale} "), prec, on) {
                continue;
            }
            ctx.set_tensor_cores(on);
            if env("FOLO_BENCH_VIEWS", 0) == 1 {
                views(dev, &path, prec, &format!("folo-{scale} {p}"), &images, &hd, iters);
                assert_eq!(ctx.tensor_cores(), on, "folo-{scale} {p}: {}", ctx.tensor_cores_status());
                continue;
            }
            if env_opt::<String>("FOLO_BENCH_PLANS").as_deref() == Some("toggle") {
                toggle(dev, &path, prec, &format!("folo-{scale} {p}"), &images, iters);
                assert_eq!(ctx.tensor_cores(), on, "folo-{scale} {p}: {}", ctx.tensor_cores_status());
                continue;
            }
            let pred = Predictor::open_on(&path, PredictConfig::default(), dev, prec).expect("predictor");
            let single = |set: &[Image]| {
                let (mut next, mut dets) = (0usize, 0usize);
                let st = gpu_latency(dev, 0, warm, iters, || {
                    let r = pred.predict(&set[next % set.len()]).expect("predict");
                    next += 1;
                    dets += r.detections.len();
                    black_box(r);
                });
                (st, 1usize, dets as f64 / next as f64)
            };
            let batched = |set: &[Image]| {
                let mut last = 0usize;
                let st = gpu_latency(dev, 0, warm, iters.div_ceil(3), || {
                    let r = pred.predict_batch(set).expect("predict");
                    last = r.iter().map(|r| r.detections.len()).sum();
                    black_box(r);
                });
                (st, set.len(), last as f64 / set.len() as f64)
            };
            let rows = [
                ("b1", single(&images)),
                ("b1 one", single(&images[..1])),
                ("b1 640", single(&sq)),
                ("b16", batched(&images)),
                ("b16 640", batched(&sq)),
                ("b16 hd", batched(&hd)),
            ];
            assert_eq!(ctx.tensor_cores(), on, "folo-{scale} {p}: {}", ctx.tensor_cores_status());
            for (name, (st, batch, d)) in rows {
                println!(
                    "trained folo-{scale} {p:<6} predict {name:<6} median {:>8.2} ms  p90 {:>8.2}  min {:>8.2}  \
                     ({:>6.0} img/s, {d:.1} det/img)",
                    st.median,
                    st.p90,
                    st.min,
                    batch as f64 * 1e3 / st.median
                );
            }
        }
    }
    ctx.set_tensor_cores(tc);
}
