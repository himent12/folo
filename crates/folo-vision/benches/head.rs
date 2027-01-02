//! End-to-end o2o (top-k) vs o2m (+NMS) head benchmark (`cargo bench -p folo-vision --bench head`).
//! Env: `FOLO_BENCH_WEIGHTS`, `FOLO_BENCH_IMAGES`, `FOLO_BENCH_DEVICE=cpu,gpu`, `FOLO_BENCH_IMGSZ=640`.

mod common;

use std::time::Instant;

use common::{env, env_list, env_weights_images, load_images, median, ms};
use folo_core::Device;
use folo_vision::model::{FoloModel, HeadMode};
use folo_vision::predict::{PredictConfig, Predictor};

fn main() {
    let Some((weights, dir)) =
        env_weights_images("set FOLO_BENCH_WEIGHTS (an o2o .folo) and FOLO_BENCH_IMAGES; skipping")
    else {
        return;
    };
    let (imgsz, imgs): (u32, _) = (env("FOLO_BENCH_IMGSZ", 640), load_images(&dir, 16));
    assert_eq!(imgs.len(), 16, "FOLO_BENCH_IMAGES needs at least 16 images");
    for dev in env_list("FOLO_BENCH_DEVICE", "cpu,gpu") {
        let device = match dev.as_str() {
            "cpu" => Device::Cpu,
            "gpu" => match folo_gpu::init() {
                Ok(d) => d,
                Err(e) => {
                    println!("gpu: {e}; skipping");
                    continue;
                }
            },
            other => panic!("unknown device {other}"),
        };
        let model = FoloModel::open_on(&weights, device).expect("weights");
        assert!(model.has_o2o(), "FOLO_BENCH_WEIGHTS must be an o2o model");
        println!(
            "{device} ({} rayon threads), imgsz {imgsz}, {} classes",
            rayon::current_num_threads(),
            model.num_classes()
        );
        let cfg = PredictConfig { imgsz, ..PredictConfig::default() };
        let mut pred = Predictor::new(model, cfg.clone()).expect("predictor");
        for (batch, iters) in [(1usize, 60usize), (16, 12)] {
            let (mut wall, mut post, mut boxes) =
                ([Vec::new(), Vec::new()], [Vec::new(), Vec::new()], [0usize; 2]);
            for it in 0..iters + 3 {
                for (k, head) in [HeadMode::O2o, HeadMode::O2m].into_iter().enumerate() {
                    pred.set_config(PredictConfig { head: Some(head), ..cfg.clone() }).expect("config");
                    let t = Instant::now();
                    let out = if batch == 1 {
                        vec![pred.predict(&imgs[it % 16]).expect("predict")]
                    } else {
                        pred.predict_batch(&imgs).expect("predict")
                    };
                    let dt = ms(t.elapsed());
                    if it >= 3 {
                        wall[k].push(dt);
                        post[k].push(out.iter().map(|p| p.timing.postprocess_ms).sum::<f64>() / batch as f64);
                        boxes[k] += out.iter().map(|p| p.detections.len()).sum::<usize>();
                    }
                }
            }
            for (k, name) in ["o2o (top-k, no NMS)", "o2m + NMS"].into_iter().enumerate() {
                let (n, w, p) = (wall[k].len(), median(&mut wall[k]), median(&mut post[k]));
                println!(
                    "  b{batch:<2} {name:<20} median {w:>8.2} ms/call ({:>6.1} img/s)  postprocess {p:>6.3} ms/img  {:>5.1} boxes/img",
                    1e3 * batch as f64 / w,
                    boxes[k] as f64 / (n * batch) as f64
                );
            }
        }
    }
}
