//! Where `folo quantize` spends its time after decoding: the observed `f32` forwards, the range search, the
//! sensitivity analysis and the weight fingerprint.
//!
//! Run with `cargo bench -p folo-vision --bench calibrate` (`FOLO_BENCH_WEIGHTS`, `FOLO_BENCH_IMAGES`,
//! `FOLO_BENCH_IMAGES_N=8`, `FOLO_BENCH_BATCH=1`, `FOLO_BENCH_IMGSZ=640`, `FOLO_BENCH_ITERS=5`). Without weights it
//! calibrates random `folo-n` and `folo2-n` models on synthetic images.
//!
//! `forward (+head)` is the whole model, for scale. An observed pass runs the backbone and neck only, so the cost of
//! the statistics is more than the difference between the two.
//!
//! The `digest` lines hash the serialized calibration, so two builds that print the same digest chose bit-identical
//! ranges.

mod common;

use std::hash::{Hash, Hasher};

use common::{
    build_fused_v1_n, build_fused_v2_n, env, env_opt, load_images, synth_image, time_ms, time_ms_last,
};
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::{Image, Letterbox};
use folo_nn::io::ModelFile;
use folo_vision::model::Detector;
use folo_vision::model::quant::{self, Calibration, Method, SensitivityPolicy, calib::Calibrator};
use folo_vision::predict::letterbox_on_host;

fn digest(cal: &Calibration) -> u64 {
    // `DefaultHasher::new` uses fixed keys, so equal calibrations hash alike in every process.
    let mut h = std::hash::DefaultHasher::new();
    serde_json::to_string(cal).expect("json").hash(&mut h);
    h.finish()
}

fn run(tag: &str, model: &Detector, batches: &[Tensor], images: usize, iters: usize) {
    let per_image = |ms: f64| ms / images as f64;
    let forward = time_ms(1, iters, || {
        let _g = no_grad();
        batches.iter().map(|x| model.forward(x).expect("forward")).collect::<Vec<_>>()
    });
    println!("{tag:<8} forward (+head)       {:>8.2} ms/img", per_image(forward.median));

    let observe = |c: &mut Calibrator| {
        batches.iter().for_each(|x| c.observe_detector(model, x).expect("observe"));
    };
    let range_pass = time_ms(1, iters, || {
        let mut c = Calibrator::new();
        observe(&mut c);
        c
    });
    println!("{tag:<8} pass 1 (min / max)    {:>8.2} ms/img", per_image(range_pass.median));
    let mut full = Calibrator::new();
    observe(&mut full);
    full.next_pass();
    observe(&mut full);
    let hist_pass = {
        let mut times: Vec<f64> = (0..iters)
            .map(|_| {
                let mut c = Calibrator::new();
                observe(&mut c);
                c.next_pass();
                let t = std::time::Instant::now();
                observe(&mut c);
                common::ms(t.elapsed())
            })
            .collect();
        common::median(&mut times)
    };
    println!("{tag:<8} pass 2 (histograms)   {:>8.2} ms/img", per_image(hist_pass));

    let mut last = None;
    for (name, method) in
        [("minmax", Method::MinMax), ("percentile", Method::Percentile { p: 1e-4 }), ("mse", Method::Mse)]
    {
        let (s, cal) = time_ms_last(1, iters, || full.finish(method).expect("finish"));
        println!("{tag:<8} finish {name:<14} {:>8.2} ms      digest {:016x}", s.median, digest(&cal));
        last = Some(cal);
    }
    let cal = last.expect("three methods");
    let sens = time_ms(1, iters, || {
        cal.clone().with_sensitivity_f32_detector(model, SensitivityPolicy::default()).expect("sensitivity")
    });
    println!("{tag:<8} sensitivity           {:>8.2} ms", sens.median);
    let fp = time_ms(1, iters, || quant::fingerprint_detector(model).expect("fingerprint"));
    println!("{tag:<8} fingerprint           {:>8.2} ms", fp.median);
}

fn main() {
    let (n, batch, imgsz, iters): (usize, usize, u32, usize) = (
        env("FOLO_BENCH_IMAGES_N", 8),
        env("FOLO_BENCH_BATCH", 1),
        env("FOLO_BENCH_IMGSZ", 640),
        env("FOLO_BENCH_ITERS", 5),
    );
    let iters = iters.max(1);
    let images: Vec<Image> = match env_opt::<String>("FOLO_BENCH_IMAGES") {
        Some(dir) => load_images(dir, n),
        None => (0..n as u64).map(|i| synth_image(640, 480, i)).collect(),
    };
    assert!(!images.is_empty(), "no calibration images");
    let batches: Vec<Tensor> = images
        .chunks(batch.max(1))
        .map(|set| {
            let boxes: Vec<Letterbox> = set
                .iter()
                .map(|i| Letterbox::compute(i.width, i.height, imgsz, imgsz, &Default::default()))
                .collect();
            letterbox_on_host(set, &boxes).expect("letterbox")
        })
        .collect();
    println!(
        "calibrate: {} images at {imgsz}, batch {batch}, {} threads, median of {iters}",
        images.len(),
        rayon::current_num_threads()
    );
    if let Some(weights) = env_opt::<String>("FOLO_BENCH_WEIGHTS") {
        let file = ModelFile::open(&weights).expect("weights");
        let mut model =
            Detector::from_file_for_inference(&file, Device::Cpu, DType::F32).expect("load weights");
        model.fuse().expect("fuse");
        run(&model.arch(), &model, &batches, images.len(), iters);
    } else {
        run("folo-n", &Detector::from(build_fused_v1_n().0), &batches, images.len(), iters);
        run("folo2-n", &Detector::from(build_fused_v2_n().0), &batches, images.len(), iters);
    }
}
