//! SAHI tiled inference and TTA benchmark on CPU (int8) and GPU (f16) (`cargo bench -p folo-vision --bench sahi_tta`).
//! Env: `FOLO_BENCH_ITERS`, `FOLO_BENCH_MODE=all|gpu|cpu`.

mod common;

use common::{
    build_fused_v1_n, build_fused_v2_n, calibrate_v1_n, env, env_str, gpu_init, rgb_to_rgba, synth_image,
    time_ms_last,
};
use folo_data::Image;
use folo_vision::model::Detector;
use folo_vision::predict::{ImageView, Precision, PredictConfig, Predictor};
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
    let (tile_nf, tta) = (TileConfig { full_image: false, ..tile.clone() }, TtaConfig::default());
    let report = |tag: &str, per_img: bool, s: common::Stats, t: folo_vision::predict::Timing| {
        let pfx = if per_img { "per-img " } else { "" };
        println!(
            "{label:<18} {tag:<24} median {:>7.2} ms  min {:>7.2}  ({pfx}pre {:.2} inf {:.2} post {:.2})",
            s.median, s.min, t.preprocess_ms, t.inference_ms, t.postprocess_ms
        );
    };
    let rgba = rgb_to_rgba(&synth_image(3840, 2160, 40));
    let frame = ImageView::rgba(3840, 2160, &rgba).expect("view");
    let (s, p) = time_ms_last(2, iters, || pred.predict_tiled(img_hd, &tile).expect("tiled"));
    report("sahi 1x1920x1080 (full)", false, s, p.timing);
    let (s, ps) =
        time_ms_last(2, iters, || pred.predict_batch_tiled(batch_sq, &tile).expect("batch tiled sq"));
    report("sahi 4x1280x1280 (full)", true, s, ps[0].timing);
    let (s, ps) =
        time_ms_last(2, iters, || pred.predict_batch_tiled(batch_sq, &tile_nf).expect("batch tiled nf"));
    report("sahi 4x1280x1280 (tiles)", true, s, ps[0].timing);
    let (s, p) = time_ms_last(2, iters, || pred.predict_tiled(&frame.to_image(), &tile).expect("tiled copy"));
    report("sahi 4K RGBA (copied)", false, s, p.timing);
    let (s, p) = time_ms_last(2, iters, || pred.predict_tiled_view(frame, &tile).expect("tiled view"));
    report("sahi 4K RGBA (borrowed)", false, s, p.timing);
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
        let Some((dev, _)) = gpu_init("benchmark sahi_tta GPU") else { return };
        println!("sahi_tta GPU f16 ({iters} iters):");
        for (tag, mut det) in [
            ("folo-n gpu-f16", Detector::from(build_fused_v1_n().0)),
            ("folo2-n gpu-f16", build_fused_v2_n().0.into()),
        ] {
            det.to_device(dev).expect("to_device");
            let pred = Predictor::from_detector_with_precision(det, PredictConfig::default(), Precision::F16)
                .expect("pred");
            bench_predictor(tag, &pred, &img_hd, &batch_sq, &batch_hd, iters);
        }
    }
}
