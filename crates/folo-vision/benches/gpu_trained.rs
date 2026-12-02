//! End-to-end GPU prediction with trained weights on real images (docs/BENCHMARKS.md).
//! Run with `cargo bench -p folo-vision --bench gpu_trained` (`FOLO_BENCH_WEIGHTS`, `FOLO_BENCH_IMAGES`,
//! `FOLO_BENCH_IMAGES_N`, `FOLO_BENCH_SCALES`, `FOLO_BENCH_PRECISION`, `FOLO_BENCH_ITERS`,
//! `FOLO_BENCH_PLANS=toggle`, `FOLO_BENCH_ROUNDS`).

mod common;

use std::hint::black_box;
use std::time::Duration;

use common::{
    env, env_list, env_opt, gpu_calls, gpu_init, gpu_latency, load_images, parse_precisions, pct_ref,
    range_summary, resize_all,
};
use folo_core::Device;
use folo_data::Image;
use folo_vision::nms::NmsConfig;
use folo_vision::predict::{Precision, PredictConfig, Predictor, f16_unavailable};

fn toggle(dev: Device, path: &str, prec: Precision, label: &str, images: &[Image], iters: usize) {
    let rounds: usize = env("FOLO_BENCH_ROUNDS", 6);
    let on = Predictor::open_on(path, PredictConfig::default(), dev, prec).expect("predictor");
    let off = Predictor::open_on(path, PredictConfig::default(), dev, prec).expect("predictor");
    off.model().set_forward_plans(false);
    let nms = NmsConfig { conf: on.config().conf, ..NmsConfig::default() };
    let x = on.prepare(std::slice::from_ref(&images[0]), true).expect("prepare").input;
    const ROWS: [&str; 3] = ["b1", "b1 one", "step"];
    let mut all: Vec<[Vec<f64>; 2]> = (0..3).map(|_| Default::default()).collect();
    let mut med: Vec<[Vec<f64>; 2]> = (0..3).map(|_| Default::default()).collect();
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

fn main() {
    let (Some(weights), Some(dir)) =
        (env_opt::<String>("FOLO_BENCH_WEIGHTS"), env_opt::<String>("FOLO_BENCH_IMAGES"))
    else {
        return println!(
            "gpu_trained bench skipped: set FOLO_BENCH_WEIGHTS (with {{scale}}) and FOLO_BENCH_IMAGES"
        );
    };
    let Some((dev, ctx)) = gpu_init("benchmark") else { return };
    let s = ctx.summary();
    let images = load_images(&dir, env("FOLO_BENCH_IMAGES_N", 16));
    let (hd, sq) = (resize_all(&images, 1280, 720), resize_all(&images, 640, 640));
    let iters: usize = env("FOLO_BENCH_ITERS", 100);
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
            if prec == Precision::F16
                && let Some(why) = f16_unavailable(dev)
            {
                println!("folo-{scale} {p}: skipped ({why})");
                continue;
            }
            if on && !ctx.caps().coop_f16 {
                println!("folo-{scale} {p}: skipped ({})", ctx.tensor_cores_status());
                continue;
            }
            ctx.set_tensor_cores(on);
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
