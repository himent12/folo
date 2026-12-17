//! CPU predictor end to end at batch 1 (docs/BENCHMARKS.md row 8). Run with
//! `cargo bench -p folo-vision --bench cpu_e2e` (`FOLO_BENCH_ITERS`, `FOLO_BENCH_SCALE`, `FOLO_BENCH_BATCH`,
//! `FOLO_BENCH_LAYERS=1`, `FOLO_BENCH_UNTRAINED=0`, `FOLO_BENCH_WEIGHTS`, `FOLO_BENCH_IMAGES`, `FOLO_BENCH_IMAGES_N`).
//! Set `FOLO_BENCH_EDGES=1` with trained weights and images to time single-pass edge refinement.

mod common;

use std::hint::black_box;
use std::time::{Duration, Instant};

use common::{
    env, env_opt, env_str, env_weights_images, layer_times, load_images, median, ms, resize_all, stats_f64,
    synth_image, time_ms,
};
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::Image;
use folo_nn::Module;
use folo_vision::Prediction;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::{FoloModel, ModelConfig};
use folo_vision::predict::{PredictConfig, Predictor};

fn bench_batch(pred: &Predictor, label: &str, set: &[Image], iters: usize) {
    let st = time_ms(3, iters.div_ceil(4), || pred.predict_batch(set).expect("predict"));
    println!(
        "{label:<38} median {:>7.2} ms   min {:>7.2}   {:>6.1} img/s (best {:.1})",
        st.median,
        st.min,
        set.len() as f64 * 1e3 / st.median,
        set.len() as f64 * 1e3 / st.min,
    );
}

fn bench_single(
    name: &str,
    set: &[Image],
    iters: usize,
    idle: bool,
    show_dets: bool,
    predict: impl Fn(&Image) -> Prediction,
) {
    let (mut wall, mut pre, mut inf, mut post, mut dets) = (vec![], vec![], vec![], vec![], 0usize);
    for i in 0..iters {
        if idle {
            std::thread::sleep(Duration::from_millis(20));
        }
        let s = Instant::now();
        let p = black_box(predict(&set[i % set.len()]));
        wall.push(ms(s.elapsed()));
        pre.push(p.timing.preprocess_ms);
        inf.push(p.timing.inference_ms);
        post.push(p.timing.postprocess_ms);
        dets += p.detections.len();
    }
    let st = stats_f64(&mut wall);
    let tail =
        if show_dets { format!("   {:.1} det/img", dets as f64 / iters as f64) } else { String::new() };
    println!(
        "{name:<38} median {:>7.2} ms   p90 {:>7.2}   min {:>7.2}   pre {:>5.2} / inf {:>6.2} / post {:>5.2}{tail}",
        st.median,
        st.p90,
        st.min,
        median(&mut pre),
        median(&mut inf),
        median(&mut post),
    );
}

fn main() {
    let iters: usize = env("FOLO_BENCH_ITERS", 100);
    let scale = env_str("FOLO_BENCH_SCALE", "n");
    let batch: usize = env("FOLO_BENCH_BATCH", 0);
    let layers = env_opt::<String>("FOLO_BENCH_LAYERS").as_deref() == Some("1");
    println!(
        "folo-vision cpu_e2e bench, folo-{scale}, {} rayon threads, {iters} iters",
        rayon::current_num_threads()
    );
    let model = || FoloModel::new(ModelConfig::new(&scale, 80).expect("config")).expect("model");
    if env_opt::<String>("FOLO_BENCH_EDGES").as_deref() == Some("1")
        || env_opt::<String>("FOLO_BENCH_UNTRAINED").as_deref() == Some("0")
    {
        return trained(iters, batch);
    }

    let mut fwd = model();
    fwd.eval();
    fwd.fuse().expect("fuse");
    let x = Tensor::rand_uniform([1, 3, 640, 640], 0.0, 1.0, &mut Rng::seed(0));
    {
        let _g = no_grad();
        for _ in 0..5 {
            black_box(fwd.forward(&x).expect("forward"));
        }
        let mut t: Vec<f64> = (0..iters)
            .map(|_| {
                let s = Instant::now();
                black_box(fwd.forward(&x).expect("forward"));
                ms(s.elapsed())
            })
            .collect();
        let med = median(&mut t);
        println!(
            "{:<38} median {med:>7.2} ms   p10 {:>7.2}   min {:>7.2}",
            "forward 640 b1 (fused)",
            t[t.len() / 10],
            t[0]
        );
        if layers {
            layer_times(&fwd, &x, 0, iters, true);
        }
    }
    drop(fwd);

    let pred = Predictor::new(model(), PredictConfig::default()).expect("predictor");
    for (name, img, idle) in [
        ("predict 640x640 u8", synth_image(640, 640, 1), false),
        ("predict 1280x720 u8", synth_image(1280, 720, 2), false),
        ("predict 640x640 u8, 20 ms idle first", synth_image(640, 640, 1), true),
    ] {
        for _ in 0..5 {
            black_box(pred.predict(&img).expect("predict"));
        }
        bench_single(name, &[img], iters, idle, false, |x| pred.predict(x).expect("predict"));
    }
    type Shape = fn(usize) -> (u32, u32);
    let sets: [(&str, Shape); 3] = [
        ("640x640", |_| (640, 640)),
        ("1280x720", |_| (1280, 720)),
        ("mixed", |i| [(1280, 720), (720, 1280), (640, 480), (640, 640)][i % 4]),
    ];
    for (shape, wh) in sets.into_iter().filter(|_| batch > 0) {
        let imgs: Vec<Image> = (0..batch)
            .map(|i| {
                let (w, h) = wh(i);
                synth_image(w, h, 10 + i as u64)
            })
            .collect();
        bench_batch(&pred, &format!("predict_batch {batch} x {shape} u8"), &imgs, iters);
    }
    trained(iters, batch);
}

fn trained(iters: usize, batch: usize) {
    let Some((weights, dir)) = env_weights_images(
        "trained rows skipped: set FOLO_BENCH_WEIGHTS (a .folo file) and FOLO_BENCH_IMAGES (an image folder)",
    ) else {
        return;
    };
    let imgs = load_images(&dir, env("FOLO_BENCH_IMAGES_N", 16));
    assert!(!imgs.is_empty(), "no images in {dir}");
    let mut pred = Predictor::open(&weights, PredictConfig::default()).expect("weights");
    println!("trained: {weights}, {} images from {dir}", imgs.len());
    if env_opt::<String>("FOLO_BENCH_EDGES").as_deref() == Some("1") {
        pred.set_config(PredictConfig {
            rect: false,
            iou: 0.78,
            fusion: BoxFusion::Sebf,
            score: ScoreRule::DflRank,
            ..PredictConfig::default()
        })
        .expect("edge config");
        let run = |x: &Image| pred.predict_refined_edges(x).expect("predict with edge refinement");
        for img in &imgs {
            black_box(run(img));
        }
        return bench_single("trained 640x640 (refined edges)", &imgs, iters, false, true, run);
    }
    let hd = resize_all(&imgs, 1280, 720);
    for (name, set, rect, clear) in [
        ("trained 640x640 (square)", &imgs, false, false),
        ("trained 1280x720 (rect 640x384)", &hd, true, false),
        ("trained 1280x720, buffer cache cleared", &hd, true, true),
    ] {
        pred.set_config(PredictConfig { rect, ..PredictConfig::default() }).expect("config");
        if clear {
            folo_core::cpu::clear_buffer_cache();
        }
        for img in set.iter() {
            black_box(pred.predict(img).expect("predict"));
        }
        bench_single(name, set, iters, false, true, |x| pred.predict(x).expect("predict"));
    }
    for (shape, src) in [("640x640", &imgs), ("1280x720", &hd)].into_iter().filter(|_| batch > 0) {
        let set: Vec<Image> = (0..batch).map(|i| src[i % src.len()].clone()).collect();
        bench_batch(&pred, &format!("trained predict_batch {batch} x {shape}"), &set, iters);
    }
}
