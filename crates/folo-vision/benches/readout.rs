//! Single-pass readout after the forward pass: fused SEBF + DFL-Rank, then RGB Box-Edges.
//! Run with `cargo bench -p folo-vision --bench readout`. Every row prints a digest of its output bits,
//! so two builds can be compared for parity as well as time.
//!
//! `FOLO_BENCH_ROUNDS` sets the samples per row (default 41) and `FOLO_BENCH_ONLY=edges` keeps the rows whose
//! printed name contains that text. `RAYON_NUM_THREADS=1` times one core.
//!
//! Set `FOLO_BENCH_WEIGHTS` and `FOLO_BENCH_IMAGES` to add `Predictor` rows at batch 1, 8 and 24 with the Balanced
//! post-processing, and `FOLO_BENCH_GPU=1` to run those on the GPU instead. Every batch size goes through the same
//! first 24 images of the folder. The rounds are rounded up so that each image is timed equally often.

mod common;

use std::hash::{DefaultHasher, Hash, Hasher};
use std::hint::black_box;
use std::time::Instant;

use common::{
    detections::{Rng, bbox, det_bits, jitter},
    env, env_flag, env_str, env_weights_images, load_images, stats_f64, synth_image,
};
use folo_core::Device;
use folo_data::{Image, Letterbox};
use folo_vision::edges::{refine_image_boxes, refine_planar_f32_boxes};
use folo_vision::fusion::{BoxFusion, LoadedRankTable, RankTable, ScoreRule};
use folo_vision::nms::{DflInputs, non_max_suppression_with_inputs};
use folo_vision::predict::{Precision, PredictConfig, Predictor};
use folo_vision::{Detection, NmsConfig, Xyxy};
use rayon::prelude::*;

const SIZE: u32 = 640;
const CLASSES: usize = 80;

fn selected(name: &str) -> bool {
    name.contains(&env_str("FOLO_BENCH_ONLY", ""))
}

/// Median and minimum microseconds per call. Fast rows repeat inside a sample to stay above timer noise.
fn row(name: &str, rounds: usize, mut run: impl FnMut() -> Vec<Vec<Detection>>) {
    if !selected(name) {
        return;
    }
    let mut digest = DefaultHasher::new();
    run().iter().for_each(|image| det_bits(image).hash(&mut digest));
    let start = Instant::now();
    black_box(run());
    let repeats = (400e-6 / start.elapsed().as_secs_f64().max(1e-9)).clamp(1., 200.) as usize;
    let mut times: Vec<f64> = (0..rounds)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..repeats {
                black_box(run());
            }
            start.elapsed().as_secs_f64() * 1e6 / repeats as f64
        })
        .collect();
    let s = stats_f64(&mut times);
    println!(
        "{name:<46} median {:>9.2} us   min {:>9.2} us   bits {:016x}",
        s.median,
        s.min,
        digest.finish()
    );
}

fn main() {
    let rounds = env("FOLO_BENCH_ROUNDS", 41usize).max(1);
    println!("folo-vision readout bench, {} rayon threads, {rounds} rounds", rayon::current_num_threads());
    edges(rounds);
    fused(rounds);
    predictor(rounds);
}

fn boxes(rng: &mut Rng, lb: &Letterbox, n: usize) -> Vec<Detection> {
    let [rw, rh] = lb.resized.map(|v| v as f32);
    (0..n)
        .map(|i| {
            let (w, h) = (rng.range(8., 256.), rng.range(8., 256.));
            let (x, y) = (lb.pad[0] + rng.range(0., rw - w), lb.pad[1] + rng.range(0., rh - h));
            Detection {
                bbox: Xyxy::new(x, y, x + w, y + h),
                score: 0.98 - 0.9 * i as f32 / n as f32,
                class: (i % CLASSES) as u32,
            }
        })
        .collect()
}

/// RGB refinement from the CPU network input and, as after GPU inference, from the decoded image.
fn edges(rounds: usize) {
    let mut rng = Rng::new(74123);
    for (w, h) in [(SIZE, SIZE), (1280, 720)] {
        let image = synth_image(w, h, 7);
        let lb = Letterbox::compute(w, h, SIZE, SIZE, &Default::default());
        let mut planar = vec![0f32; 3 * (SIZE * SIZE) as usize];
        lb.apply_planar_f32(&image, folo_data::PAD_VALUE, 1.0 / 255.0, &mut planar);
        for n in [1, 8, 32, 300] {
            let seed = boxes(&mut rng, &lb, n);
            row(&format!("edges planar f32, {w}x{h}, {n} boxes"), rounds, || {
                let mut dets = seed.clone();
                refine_planar_f32_boxes(&planar, SIZE as usize, SIZE as usize, &lb, &mut dets);
                vec![dets]
            });
            row(&format!("edges decoded RGB, {w}x{h}, {n} boxes"), rounds, || {
                let mut dets = seed.clone();
                refine_image_boxes(&image, &lb, &mut dets);
                vec![dets]
            });
        }
    }
}

/// Decoded anchors of one image: five overlapping proposals per object with their DFL statistics.
struct Scene {
    boxes: Vec<Xyxy>,
    scores: Vec<f32>,
    precision: Vec<[f32; 4]>,
    entropy: Vec<f32>,
    strides: Vec<f32>,
    iou: Vec<f32>,
}

impl Scene {
    fn new(objects: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let n = objects * 5;
        let mut s = Scene {
            boxes: Vec::with_capacity(n),
            scores: vec![0.; n * CLASSES],
            precision: (0..n).map(|_| std::array::from_fn(|_| rng.range(0.02, 4.))).collect(),
            entropy: (0..n).map(|_| rng.range(0.3, 2.4)).collect(),
            strides: (0..n).map(|_| [8., 16., 32.][rng.below(3)]).collect(),
            iou: (0..n).map(|_| rng.range(-3., 3.)).collect(),
        };
        for i in 0..objects {
            let (base, class) = (bbox(&mut rng, SIZE as f32, 14., 180.), rng.below(CLASSES));
            for j in 0..5 {
                s.scores[(i * 5 + j) * CLASSES + class] =
                    if j == 0 { rng.range(0.5, 0.95) } else { rng.range(0.05, 0.5) };
                s.boxes.push(if j == 0 { base } else { jitter(&mut rng, &base, 0.06) });
            }
        }
        s
    }

    fn finish(&self, cfg: &NmsConfig) -> Vec<Detection> {
        let dfl = DflInputs {
            precision: Some(&self.precision),
            entropy: Some(&self.entropy),
            strides: Some(&self.strides),
            iou_logits: Some(&self.iou),
            ..Default::default()
        };
        non_max_suppression_with_inputs(&self.boxes, &self.scores, dfl, CLASSES, cfg)
    }
}

/// A well-conditioned table of `F` features. The coefficients only need realistic magnitudes.
fn table<const F: usize>() -> Box<RankTable<F>> {
    let mut rng = Rng::new(0x7AB1E);
    let mut v = |lo, hi| rng.range(lo, hi);
    Box::new(RankTable {
        center: std::array::from_fn(|_| v(-1., 1.)),
        gain: std::array::from_fn(|_| v(0.3, 2.)),
        bias: std::array::from_fn(|_| v(-1., 1.)),
        output: std::array::from_fn(|_| v(-0.4, 0.4)),
        linear: std::array::from_fn(|_| v(-0.1, 0.1)),
        shift: v(-0.1, 0.1),
        input: std::array::from_fn(|_| std::array::from_fn(|_| v(-0.5, 0.5))),
    })
}

/// NMS, SEBF and DFL-Rank with the compiled-in, embedded 25-feature and embedded IoU tables.
fn fused(rounds: usize) {
    let cfg = |rank_table: Option<LoadedRankTable>| NmsConfig {
        conf: 0.04,
        iou: 0.78,
        fusion: BoxFusion::Sebf,
        score: ScoreRule::DflRank,
        rank_table: rank_table.map(Into::into),
        ..NmsConfig::default()
    };
    let tables = [
        ("built-in", cfg(None)),
        ("embedded 25", cfg(Some(LoadedRankTable::Base(table())))),
        ("embedded 27", cfg(Some(LoadedRankTable::Iou(table())))),
    ];
    for (name, cfg) in &tables {
        for n in [100, 300] {
            let scene = Scene::new(n, 0xF05E + n as u64);
            row(&format!("NMS + SEBF + DFL-Rank {name}, {n} objects"), rounds, || vec![scene.finish(cfg)]);
        }
    }
    let scenes: Vec<Scene> = (0..24).map(|i| Scene::new(300, 0xBA7C + i)).collect();
    for b in [8, 24] {
        row(&format!("NMS + SEBF + DFL-Rank embedded 25, batch {b}"), rounds, || {
            scenes[..b].par_iter().map(|s| s.finish(&tables[1].1)).collect()
        });
    }
}

/// The complete predictor with SEBF, DFL-Rank and Box-Edges.
fn predictor(rounds: usize) {
    // The low threshold of validation fills the 32 refined boxes of every image.
    const CONFS: [f32; 2] = [0.25, 0.001];
    const BATCHES: [usize; 3] = [1, 8, 24];
    let gpu = env_flag("FOLO_BENCH_GPU");
    let name =
        |conf: f32, b: usize| format!("predict {}, conf {conf}, batch {b}", if gpu { "GPU" } else { "CPU" });
    let wanted = |conf: f32| BATCHES.into_iter().filter(move |&b| selected(&name(conf, b)));
    if CONFS.into_iter().all(|conf| wanted(conf).next().is_none()) {
        return;
    }
    let Some((weights, dir)) = env_weights_images(
        "predictor rows skipped: set FOLO_BENCH_WEIGHTS (a .folo file) and FOLO_BENCH_IMAGES (an image folder)",
    ) else {
        return;
    };
    let images: Vec<Image> = load_images(&dir, 24);
    assert!(!images.is_empty(), "no images in {dir}");
    let device = if gpu { folo_gpu::init().expect("GPU") } else { Device::Cpu };
    for conf in CONFS.into_iter().filter(|&conf| wanted(conf).next().is_some()) {
        let cfg = PredictConfig {
            rect: false,
            conf,
            iou: 0.78,
            fusion: BoxFusion::Sebf,
            score: ScoreRule::DflRank,
            ..PredictConfig::default()
        };
        let mut pred = Predictor::open_on(&weights, cfg, device, Precision::F32).expect("weights");
        pred.set_refine_edges(true).expect("RGB model");
        for b in wanted(conf).filter(|&b| b <= images.len()) {
            let sets: Vec<&[Image]> = images.chunks_exact(b).collect();
            let mut digest = DefaultHasher::new();
            for set in &sets {
                for p in pred.predict_batch(set).expect("predict") {
                    det_bits(&p.detections).hash(&mut digest);
                }
            }
            let calls = rounds.next_multiple_of(sets.len());
            let mut times = [const { Vec::new() }; 3];
            for set in sets.iter().cycle().take(calls) {
                let start = Instant::now();
                let out = black_box(pred.predict_batch(set).expect("predict"));
                times[0].push(start.elapsed().as_secs_f64() * 1e3 / b as f64);
                times[1].push(out.iter().map(|p| p.timing.preprocess_ms).sum::<f64>() / b as f64);
                times[2].push(out.iter().map(|p| p.timing.postprocess_ms).sum::<f64>() / b as f64);
            }
            let [wall, pre, post] = times.map(|mut t| stats_f64(&mut t).median);
            println!(
                "{:<34} {:>2} images, {calls:>3} calls   median wall {wall:>7.3}   pre {pre:>6.3}   post {post:>6.3} ms/img   bits {:016x}",
                name(conf, b),
                sets.len() * b,
                digest.finish()
            );
        }
    }
}
