//! int8 against `f32` CPU prediction end to end at batch 1 (docs/BENCHMARKS.md rows 7 and 8).
//! Run with `FOLO_BENCH_WEIGHTS=<folo quantize output> FOLO_BENCH_IMAGES=<image folder> cargo bench -p folo-vision --bench int8_e2e`
//! (`FOLO_BENCH_IMAGES_N`, `FOLO_BENCH_ITERS`, `FOLO_BENCH_ROUNDS`, `FOLO_BENCH_SIDE=int8|f32`).

mod common;

use std::hint::black_box;
use std::time::Instant;

use common::{
    calibrate_v1_n, calibrate_v2_n, env, env_opt, load_images, median, ms, resize_all, synth_image, time_ms,
};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_nn::io::ModelFile;
use folo_vision::model::Detector;
use folo_vision::model::quant::{self, Calibration, Int8Plan};
use folo_vision::predict::{PredictConfig, Predictor};

fn print_t(label: &str, s: common::Stats) {
    println!("{label:<32} median {:>6.2} ms  min {:>6.2}  p90 {:>6.2}", s.median, s.min, s.p90);
}

fn bench_synth_preds(tag: &str, p_f32: &Predictor, p_q8: &Predictor, imgs: &[(&str, &Image)], iters: usize) {
    for &(label, img) in imgs {
        for (prec, pred) in [("f32 ", p_f32), ("int8", p_q8)] {
            let sample = pred.predict(img).expect("predict");
            let (s, _) = time_ms(8, iters, || pred.predict(img).expect("predict"));
            println!(
                "{tag} {prec} predict {label:<12} median {:>6.2} ms  min {:>6.2}  p90 {:>6.2}  (pre {:.2} inf {:.2} post {:.2} det {})",
                s.median,
                s.min,
                s.p90,
                sample.timing.preprocess_ms,
                sample.timing.inference_ms,
                sample.timing.postprocess_ms,
                sample.detections.len()
            );
        }
    }
}

fn run_synthetic(iters: usize) {
    println!(
        "int8_e2e (synthetic, uses_vnni={}, {} threads, {iters} iters):",
        quant::uses_vnni(),
        rayon::current_num_threads()
    );
    let x1 = Tensor::rand_uniform([1, 3, 640, 640], 0.0, 1.0, &mut Rng::seed(3));
    let rgb0 = vec![0x0080_8080u32; 640 * 640 + 64];
    let (img640, img720) = (synth_image(640, 640, 10), synth_image(1280, 720, 11));
    let imgs = [("640x640", &img640), ("1280x720", &img720)];

    let (m_f32, cal) = calibrate_v1_n();
    let mut m_q8 = m_f32.fused_eval_clone().expect("clone");
    m_q8.set_int8(Some(cal.clone())).expect("set_int8");
    let plan = Int8Plan::new(cal);
    {
        let _g = no_grad();
        print_t("folo-n f32  forward 640 b1", time_ms(8, iters, || m_f32.forward(&x1).expect("fwd")).0);
        print_t("folo-n int8 forward 640 b1", time_ms(8, iters, || m_q8.forward(&x1).expect("fwd")).0);
        print_t(
            "folo-n int8 features(f32 in) 640",
            time_ms(8, iters, || {
                folo_core::cpu::in_pool(|| quant::exec::features(&m_f32, &plan, &x1).expect("feats"))
            })
            .0,
        );
        print_t(
            "folo-n int8 features(u8  in) 640",
            time_ms(8, iters, || {
                folo_core::cpu::in_pool(|| {
                    quant::exec::features_rgb0_u8(&m_f32, &plan, &rgb0, 1, 640, 640).expect("feats")
                })
            })
            .0,
        );
        let feats = folo_core::cpu::in_pool(|| quant::exec::features(&m_f32, &plan, &x1).expect("feats"));
        print_t(
            "folo-n f32  head(dense) 640",
            time_ms(8, iters, || {
                folo_core::cpu::in_pool(|| {
                    m_f32.head.forward([&feats[0], &feats[1], &feats[2]]).expect("head")
                })
            })
            .0,
        );
    }
    let p_f32 = Predictor::new(m_f32, PredictConfig::default()).expect("pred");
    let p_q8 = Predictor::new(m_q8, PredictConfig::default()).expect("pred");
    bench_synth_preds("folo-n", &p_f32, &p_q8, &imgs, iters);

    let (v2_f32, v2_cal) = calibrate_v2_n();
    let mut v2_q8 = v2_f32.fused_eval_clone().expect("v2 clone");
    v2_q8.set_int8(Some(v2_cal.clone())).expect("v2 set_int8");
    let v2_plan = Int8Plan::new(v2_cal);
    {
        let _g = no_grad();
        print_t("folo2-n f32  forward 640 b1", time_ms(8, iters, || v2_f32.forward(&x1).expect("v2 fwd")).0);
        print_t(
            "folo2-n int8 forward 640 b1",
            time_ms(8, iters, || v2_q8.forward(&x1).expect("v2 q8 fwd")).0,
        );
        print_t(
            "folo2-n int8 features(f32 in)640",
            time_ms(8, iters, || {
                folo_core::cpu::in_pool(|| {
                    quant::exec::features_v2(&v2_f32, &v2_plan, &x1).expect("v2 feats")
                })
            })
            .0,
        );
        print_t(
            "folo2-n int8 features(u8  in)640",
            time_ms(8, iters, || {
                folo_core::cpu::in_pool(|| {
                    quant::exec::features_v2_rgb0_u8(&v2_f32, &v2_plan, &rgb0, 1, 640, 640).expect("v2 feats")
                })
            })
            .0,
        );
        let feats =
            folo_core::cpu::in_pool(|| quant::exec::features_v2(&v2_f32, &v2_plan, &x1).expect("v2 feats"));
        print_t(
            "folo2-n f32  head(dense) 640",
            time_ms(8, iters, || {
                folo_core::cpu::in_pool(|| {
                    v2_f32.head.forward([&feats[0], &feats[1], &feats[2]]).expect("v2 head")
                })
            })
            .0,
        );
    }
    let p_v2_f32 = Predictor::new_v2(v2_f32, PredictConfig::default()).expect("pred v2");
    let p_v2_q8 = Predictor::new_v2(v2_q8, PredictConfig::default()).expect("pred v2 q8");
    bench_synth_preds("folo2-n", &p_v2_f32, &p_v2_q8, &imgs, iters);
}

fn main() {
    let (Some(weights), Some(dir)) =
        (env_opt::<String>("FOLO_BENCH_WEIGHTS"), env_opt::<String>("FOLO_BENCH_IMAGES"))
    else {
        return run_synthetic(env("FOLO_BENCH_ITERS", 80));
    };
    let (n, iters, rounds): (usize, usize, usize) =
        (env("FOLO_BENCH_IMAGES_N", 16), env("FOLO_BENCH_ITERS", 100), env("FOLO_BENCH_ROUNDS", 4));
    let only = env_opt::<String>("FOLO_BENCH_SIDE");
    let imgs = load_images(&dir, n);
    assert!(!imgs.is_empty(), "no images in {dir}");
    let hd = resize_all(&imgs, 1280, 720);

    let file = ModelFile::open(&weights).expect("weights");
    let cal = Calibration::from_metadata(file.metadata()).expect("folo.quant").expect("no int8 calibration");
    let open = |int8: bool| {
        let mut m = Detector::from_file_for_inference(&file, Device::Cpu, DType::F32).expect("weights");
        if int8 {
            m.set_int8(Some(cal.clone())).expect("int8");
        }
        Predictor::from_detector(m, PredictConfig::default()).expect("predictor")
    };
    let mut sides: Vec<(&str, Predictor)> = [("f32", false), ("int8", true)]
        .into_iter()
        .filter(|(name, _)| only.as_deref().is_none_or(|o| o == *name))
        .map(|(name, int8)| (name, open(int8)))
        .collect();
    println!(
        "int8_e2e: {weights}, {} images from {dir}, {} threads, {rounds} rounds x {iters} calls per side",
        imgs.len(),
        rayon::current_num_threads()
    );
    for (row, set, rect) in
        [("row 8: 640x640 (square)", &imgs, false), ("row 7: 1280x720 (rect 640x384)", &hd, true)]
    {
        let (mut calls, mut rounds_med, mut dets) =
            (vec![Vec::new(); sides.len()], vec![Vec::new(); sides.len()], vec![0usize; sides.len()]);
        for (_, p) in sides.iter_mut() {
            p.set_config(PredictConfig { rect, ..PredictConfig::default() }).expect("config");
            for img in set.iter() {
                black_box(p.predict(img).expect("predict"));
            }
        }
        for _ in 0..rounds {
            for (s, (_, p)) in sides.iter().enumerate() {
                let mut t = Vec::with_capacity(iters);
                for i in 0..iters {
                    let start = Instant::now();
                    let r = black_box(p.predict(&set[i % set.len()]).expect("predict"));
                    t.push(ms(start.elapsed()));
                    dets[s] += r.detections.len();
                }
                calls[s].extend_from_slice(&t);
                rounds_med[s].push(median(&mut t));
            }
        }
        for (s, (name, _)) in sides.iter().enumerate() {
            let lo = rounds_med[s].iter().copied().fold(f64::INFINITY, f64::min);
            let hi = rounds_med[s].iter().copied().fold(0.0, f64::max);
            println!(
                "{row:<32} {name:<4} median {:>7.2} ms   rounds {lo:>6.2}-{hi:<6.2}   {:.1} det/img",
                median(&mut calls[s]),
                dets[s] as f64 / (rounds * iters) as f64
            );
        }
    }
}
