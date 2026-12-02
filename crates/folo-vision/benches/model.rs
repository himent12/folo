//! Detector forward-pass benchmarks. Run with `cargo bench -p folo-vision --bench model`.
//! Set `RAYON_NUM_THREADS` to pin the thread count.

mod common;

use common::{bench_med_p90_min as bench, layer_times, synth_image};
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_nn::Module;
use folo_vision::model::{FoloModel, ModelConfig};
use folo_vision::nms::NmsConfig;
use folo_vision::predict::{PredictConfig, Predictor};

fn main() {
    println!("folo-vision model bench, {} rayon threads", rayon::current_num_threads());
    let mut model = FoloModel::new(ModelConfig::new("n", 80).expect("config")).expect("model");
    model.eval();
    let _g = no_grad();
    let mut rng = Rng::seed(0);
    let x1 = Tensor::rand_uniform([1, 3, 640, 640], 0.0, 1.0, &mut rng);
    let x8 = Tensor::rand_uniform([8, 3, 640, 640], 0.0, 1.0, &mut rng);

    bench("folo-n forward 640 b1 (unfused)", 30, || model.forward(&x1).expect("forward"));
    bench("folo-n forward 640 b8 (unfused)", 10, || model.forward(&x8).expect("forward"));
    model.fuse().expect("fuse");
    assert!(!model.is_training());
    bench("folo-n forward 640 b1 (fused)", 50, || model.forward(&x1).expect("forward"));
    bench("folo-n forward 640 b8 (fused)", 15, || model.forward(&x8).expect("forward"));
    let cfg = NmsConfig::default();
    bench("folo-n predict_raw 640 b1 (fused, decode+NMS)", 50, || {
        model.predict_raw(&x1, &cfg).expect("predict")
    });
    let img = synth_image(640, 640, 1);
    let pred = Predictor::new(
        FoloModel::new(ModelConfig::new("n", 80).expect("config")).expect("model"),
        PredictConfig::default(),
    )
    .expect("predictor");
    bench("folo-n predictor 640 b1 (e2e, u8 image in)", 50, || pred.predict(&img).expect("predict"));
    layer_times(&model, &x1, 3, 30, false);
}
