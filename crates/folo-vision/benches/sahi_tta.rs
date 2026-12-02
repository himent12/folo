//! SAHI tiled inference and Test-Time Augmentation (TTA) benchmark on CPU (int8) and GPU (f16).
//! Run with `cargo bench -p folo-vision --bench sahi_tta` (`FOLO_BENCH_ITERS`, `FOLO_BENCH_MODE=all|gpu|cpu`).

mod common;

use common::{build_fused_v1_n, build_fused_v2_n, calibrate_v1_n, env, env_str, synth_image, time_ms_last};
use folo_core::Device;
use folo_data::Image;
use folo_gpu::GpuContext;
use folo_vision::model::Detector;
use folo_vision::predict::{Precision, PredictConfig, Predictor};
use folo_vision::{TileConfig, TtaConfig};

fn bench_predictor(
    label: &str,
    pred: &Predictor,
    img_hd: &Image,
    batch_sq: &[Image],
    batch_hd: &[Image],
    iters: usize,
) {
    let tile = TileConfig {
        tile_width: 640,
        tile_height: 640,
        overlap_x: 0.2,
        overlap_y: 0.2,
        full_image: true,
        tile_batch: 8,
        ..Default::default()
    };
    let tile_nf = TileConfig { full_image: false, ..tile.clone() };
    let tta = TtaConfig::default();

    let report = |tag: &str, per_img: bool, s: common::Stats, t: folo_vision::predict::Timing| {
        let pfx = if per_img { "per-img " } else { "" };
        println!(
            "{label:<18} {tag:<24} median {:>7.2} ms  min {:>7.2}  ({pfx}pre {:.2} inf {:.2} post {:.2})",
            s.median, s.min, t.preprocess_ms, t.inference_ms, t.postprocess_ms
        );
    };
    let (s, p) = time_ms_last(2, iters, || pred.predict_tiled(img_hd, &tile).expect("tiled"));
    report("sahi 1x1920x1080 (full)", false, s, p.timing);
    let (s, ps) =
        time_ms_last(2, iters, || pred.predict_batch_tiled(batch_sq, &tile).expect("batch tiled sq"));
    report("sahi 4x1280x1280 (full)", true, s, ps[0].timing);
    let (s, ps) =
        time_ms_last(2, iters, || pred.predict_batch_tiled(batch_sq, &tile_nf).expect("batch tiled nf"));
    report("sahi 4x1280x1280 (tiles)", true, s, ps[0].timing);
    let (s, p) = time_ms_last(2, iters, || pred.predict_tta(img_hd, &tta).expect("tta"));
    report("tta  1x1920x1080 (3s+hf)", false, s, p.timing);
    let (s, ps) = time_ms_last(2, iters, || pred.predict_batch_tta(batch_hd, &tta).expect("batch tta"));
    report("tta  4x1920x1080 (3s+hf)", true, s, ps[0].timing);
}

fn main() {
    let mode = env_str("FOLO_BENCH_MODE", "all");
    let img_hd = synth_image(1920, 1080, 10);
    let batch_sq: Vec<Image> = (0..4).map(|i| synth_image(1280, 1280, 20 + i)).collect();
    let batch_hd: Vec<Image> = (0..4).map(|i| synth_image(1920, 1080, 30 + i)).collect();

    if mode == "all" || mode == "cpu" {
        let iters = env("FOLO_BENCH_ITERS", 5usize);
        println!("sahi_tta CPU int8 ({} threads, {iters} iters):", rayon::current_num_threads());
        let (mut m, cal) = calibrate_v1_n();
        m.set_int8(Some(cal)).expect("set_int8");
        let p_cpu = Predictor::new(m, PredictConfig::default()).expect("predictor");
        bench_predictor("folo-n cpu-int8", &p_cpu, &img_hd, &batch_sq, &batch_hd, iters);
    }

    if mode == "all" || mode == "gpu" {
        let iters = env("FOLO_BENCH_ITERS", 10usize);
        if let Ok(ctx) = GpuContext::new() {
            let dev = Device::Gpu(0);
            folo_gpu::register(ctx, dev).expect("register gpu");
            println!("sahi_tta GPU f16 ({iters} iters):");
            let (mut v1, _) = build_fused_v1_n();
            v1.to_device(dev).expect("to_device");
            let p_v1 = Predictor::with_precision(v1, PredictConfig::default(), Precision::F16).expect("pred");
            bench_predictor("folo-n gpu-f16", &p_v1, &img_hd, &batch_sq, &batch_hd, iters);
            let (mut v2, _) = build_fused_v2_n();
            v2.to_device(dev).expect("to_device");
            let p_v2 = Predictor::from_detector_with_precision(
                Detector::from(v2),
                PredictConfig::default(),
                Precision::F16,
            )
            .expect("pred");
            bench_predictor("folo2-n gpu-f16", &p_v2, &img_hd, &batch_sq, &batch_hd, iters);
        } else {
            println!("sahi_tta GPU: skipped (no GPU adapter)");
        }
    }
}
