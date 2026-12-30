//! Training-step benchmark: folo-n (4 classes) at 320x320, batch 16, on the CPU.
//! Run with `cargo bench -p folo-vision --bench train_step` (`FOLO_BENCH_SIZE`, `FOLO_BENCH_BATCH`,
//! `FOLO_BENCH_STEPS`). Backward consumes the graph as the trainer does; `FOLO_BENCH_GRAPH=keep` keeps it until the
//! step ends, and `ab` alternates the two and reports each.

mod common;

use std::time::Instant;

use common::{
    detections::{Rng, targets},
    env, env_str, median, ms,
};
use folo_core::Tensor;
use folo_nn::Module;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_vision::loss::{LossConfig, detection_loss};
use folo_vision::model::{FoloModel, ModelConfig};

fn main() {
    let threads = rayon::current_num_threads();
    let (s, b, nc): (usize, usize, usize) = (env("FOLO_BENCH_SIZE", 320), env("FOLO_BENCH_BATCH", 16), 4);
    println!("folo-vision train-step bench, {threads} rayon threads, folo-n nc {nc}, {s}x{s}, batch {b}");
    let model = FoloModel::new(ModelConfig::new("n", nc).expect("config")).expect("model");
    let mut opt =
        AdamW::new(StandardGroups::from_module(&model).into_groups(0.00125, 0.9, 5e-4)).expect("opt");
    let mut acc = GradAccumulator::new(&model.parameters());
    let mut rng = Rng::new(7);
    let x = Tensor::from_vec((0..b * 3 * s * s).map(|_| rng.f32()).collect(), [b, 3, s, s]).expect("input");
    let targets = targets(&mut rng, std::iter::repeat_n(4, b), nc, s as f32, 20.0, 110.0);
    let cfg = LossConfig::default();
    let graph = env_str("FOLO_BENCH_GRAPH", "consume");
    let modes: &[&str] = match graph.as_str() {
        "consume" => &["consume"],
        "keep" => &["keep"],
        "ab" => &["keep", "consume"],
        other => panic!("unknown FOLO_BENCH_GRAPH `{other}`"),
    };
    let mut times = vec![[Vec::new(), Vec::new(), Vec::new()]; modes.len()];
    let (warmup, steps) = (2 * modes.len(), env("FOLO_BENCH_STEPS", 6usize) * modes.len());
    for i in 0..warmup + steps {
        let m = i % modes.len();
        let t0 = Instant::now();
        let out = model.forward(&x).expect("forward");
        let loss = detection_loss(&out.box_raw, &out.cls_raw, &out.anchors, &targets, &cfg).expect("loss");
        let t1 = Instant::now();
        let grads = if modes[m] == "keep" {
            let grads = loss.total.backward().expect("backward");
            drop((loss, out));
            grads
        } else {
            drop(out);
            loss.total.backward_consuming().expect("backward")
        };
        acc.add(&grads).expect("acc");
        drop(grads);
        let t2 = Instant::now();
        opt.step(&acc).expect("step");
        acc.zero();
        let t3 = Instant::now();
        if i >= warmup {
            for (v, d) in times[m].iter_mut().zip([t1 - t0, t2 - t1, t3 - t2]) {
                v.push(ms(d));
            }
        }
    }
    for (mode, t) in modes.iter().zip(&mut times) {
        let [f, bw, st] = [0, 1, 2].map(|k| median(&mut t[k]));
        let total = f + bw + st;
        println!(
            "graph: {mode}\nforward + loss {f:>8.1} ms\nbackward       {bw:>8.1} ms\nAdamW step     {st:>8.1} ms"
        );
        println!("total          {total:>8.1} ms   = {:.1} imgs/s", b as f64 * 1e3 / total);
    }
}
