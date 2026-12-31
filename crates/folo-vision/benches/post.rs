//! Post-processing and evaluation benchmarks. Run with `cargo bench -p folo-vision --bench post`.
//! Append `-- --edges` to isolate RGB box refinement with and without resizing.
//! Append `-- --masks` to time only the class masks of semantic segmentation.
//! Append `-- --dense` to replay CPU multi-label detection on trained 640px outputs
//! (`FOLO_BENCH_WEIGHTS`, `FOLO_BENCH_IMAGES`, optional `FOLO_BENCH_IMAGES_N`, `FOLO_BENCH_ROUNDS`).
//! Set `FOLO_BENCH_E2E=1` to also time the full multi-label predictor with SEBF and DFL-Rank.

mod common;

use common::{
    bench_med_min as bench,
    detections::{Rng, bbox, jitter},
};
use folo_vision::assign::{TalConfig, assign};
use folo_vision::cocoeval::{CocoEval, CocoTruth};
use folo_vision::decode::{decode_head, make_anchors, sigmoid};
use folo_vision::fusion;
use folo_vision::nms::{batched_nms, non_max_suppression, topk_detections};
use folo_vision::{Detection, EvalConfig, Evaluator, NmsConfig, Truth, Xyxy};

fn main() {
    if std::env::args().any(|arg| arg == "--dense") {
        return dense_cpu();
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    println!("folo-vision post bench, {threads} threads available");
    if std::env::args().any(|arg| arg == "--masks") {
        return class_masks();
    }
    rgb_edges();
    if std::env::args().any(|arg| arg == "--edges") {
        return;
    }
    class_masks();
    clustered_fusion();
    dense_feedback();
    let mut rng = Rng::new(0xBE7C);
    let (nc, reg_max) = (80usize, 16usize);
    let anchors = make_anchors(640, 640, &[8, 16, 32], 0.5);
    let a = anchors.len();

    let mut reg = vec![0.0f32; a * 4 * reg_max];
    for row in reg.chunks_exact_mut(reg_max) {
        let peak = rng.below(reg_max);
        for (i, v) in row.iter_mut().enumerate() {
            *v = -((i as f32 - peak as f32).powi(2)) * 0.5 + rng.range(-0.2, 0.2);
        }
    }
    let cls: Vec<f32> = (0..a * nc)
        .map(|_| if rng.below(200) == 0 { rng.range(-2.0, 4.0) } else { rng.range(-12.0, -4.0) })
        .collect();

    bench("decode_head (8400 x (64 + 80))", 50, || decode_head(&reg, &cls, &anchors, reg_max, nc));
    let (boxes, scores) = decode_head(&reg, &cls, &anchors, reg_max, nc);
    let (predict, val) = (NmsConfig::default(), NmsConfig::val());
    let uniform: Vec<f32> = (0..a * nc).map(|_| rng.f32()).collect();

    for (label, sc, cfg, iters, o2o) in [
        ("nms predict (conf 0.25, best class)", &scores, &predict, 50, false),
        ("nms val (conf 0.001, multi-label)", &scores, &val, 50, false),
        ("nms val, uniform scores (672k pairs -> 30k)", &uniform, &val, 20, false),
        ("o2o top-k predict (conf 0.25, best class)", &scores, &predict, 50, true),
        ("o2o top-k val (conf 0.001, pairs)", &scores, &val, 50, true),
        ("o2o top-k val, uniform scores", &uniform, &val, 20, true),
    ] {
        let run = || {
            if o2o { topk_detections(&boxes, sc, nc, cfg) } else { non_max_suppression(&boxes, sc, nc, cfg) }
        };
        bench(&format!("{label} -> {}", run().len()), iters, run);
    }

    let rb: Vec<Xyxy> = (0..a).map(|_| bbox(&mut rng, 640.0, 8.0, 160.0)).collect();
    let rs: Vec<f32> = (0..a).map(|_| rng.f32()).collect();
    let rc: Vec<u32> = (0..a).map(|_| rng.below(nc) as u32).collect();
    for (label, max_det, agnostic) in [
        ("batched_nms 8400 boxes, 80 classes, max_det 300", 300, false),
        ("batched_nms 8400 boxes, agnostic, max_det 300", 300, true),
        ("batched_nms 8400 boxes, 80 classes, no max_det", usize::MAX, false),
    ] {
        bench(label, 50, || batched_nms(&rb, &rs, &rc, 0.7, max_det, agnostic));
    }

    let gts: Vec<Xyxy> = (0..20).map(|_| bbox(&mut rng, 640.0, 16.0, 320.0)).collect();
    let labels: Vec<u32> = (0..20).map(|_| rng.below(nc) as u32).collect();
    let pts = anchors.points_px();
    let probs: Vec<f32> = cls.iter().map(|&x| sigmoid(x)).collect();
    bench("TAL assign 8400 anchors x 20 gts", 50, || {
        assign(&probs, nc, &boxes, &pts, &gts, &labels, &TalConfig::default())
    });

    let images: Vec<(Vec<Detection>, Vec<Truth>)> = (0..5000)
        .map(|_| {
            let truths: Vec<Truth> = (0..1 + rng.below(12))
                .map(|_| Truth { bbox: bbox(&mut rng, 640.0, 8.0, 300.0), class: rng.below(nc) as u32 })
                .collect();
            let mut preds: Vec<Detection> = Vec::new();
            for t in &truths {
                for _ in 0..3 {
                    preds.push(Detection {
                        bbox: jitter(&mut rng, &t.bbox, 0.1),
                        score: rng.f32(),
                        class: t.class,
                    });
                }
            }
            preds.extend((0..rng.below(80)).map(|_| Detection {
                bbox: bbox(&mut rng, 640.0, 8.0, 300.0),
                score: rng.f32() * 0.5,
                class: rng.below(nc) as u32,
            }));
            (preds, truths)
        })
        .collect();
    let total_preds: usize = images.iter().map(|i| i.0.len()).sum();
    let total_truths: usize = images.iter().map(|i| i.1.len()).sum();
    println!("evaluator data: 5000 images, {total_preds} preds, {total_truths} truths");
    let feed = |cfg| {
        let mut ev = Evaluator::with_config(nc, cfg);
        for (p, t) in &images {
            ev.add_image(p, t);
        }
        ev
    };
    bench("evaluator add_image x 5000", 10, || feed(EvalConfig::default()));
    bench("evaluator add_image x 5000 (coco_compatible)", 10, || feed(EvalConfig::coco()));
    let ev = feed(EvalConfig::default());
    bench("evaluator compute (5000 images)", 10, || ev.compute());
    let r = ev.compute();
    println!("  map50 {:.4}  map50_95 {:.4}  P {:.4}  R {:.4}", r.map50, r.map50_95, r.precision, r.recall);

    let coco_truths: Vec<Vec<CocoTruth>> = images
        .iter()
        .map(|(_, ts)| ts.iter().map(|t| CocoTruth::from_box(t.bbox, t.class)).collect())
        .collect();
    let feed_coco = || {
        let mut cev = CocoEval::new(nc);
        for (i, ((p, _), t)) in images.iter().zip(&coco_truths).enumerate() {
            cev.add_image(i as u64 + 1, p, t);
        }
        cev
    };
    bench("cocoeval add_image x 5000", 10, feed_coco);
    let cev = feed_coco();
    bench("cocoeval compute (5000 images)", 10, || cev.compute());
    let cs = cev.compute();
    println!("  coco ap {:.4}  ap50 {:.4}  ar100 {:.4}", cs.ap, cs.ap50, cs.ar100);
}

// Replay the interleaved RGB path used by GPU prediction after readback. The
// boxes are in letterbox coordinates, entirely inside the visible image.
fn rgb_edges() {
    use folo_data::{Image, Letterbox};
    use folo_vision::edges::refine_image_boxes;

    let mut rng = Rng::new(74123);
    for (w, h) in [(640, 427), (853, 569), (1280, 720)] {
        let mut image = Image::new(w, h, [0; 3]);
        for v in &mut image.data {
            *v = rng.below(256) as u8;
        }
        let lb = Letterbox::compute(w, h, 640, 640, &Default::default());
        let [rw, rh] = lb.resized.map(|n| n as f32);
        let seed: [Detection; 32] = std::array::from_fn(|i| {
            let (bw, bh) = (rng.range(8., 256.), rng.range(8., 256.));
            let x = lb.pad[0] + rng.range(0., rw - bw);
            let y = lb.pad[1] + rng.range(0., rh - bh);
            Detection {
                bbox: Xyxy::new(x, y, x + bw, y + bh),
                score: 0.98 - 0.03 * i as f32,
                class: i as u32,
            }
        });
        for n in [1, 4, 8, 16, 32] {
            let mut boxes = seed[..n].to_vec();
            bench(&format!("RGB box edges {w}x{h}, {n} boxes"), 31, || {
                boxes.copy_from_slice(&seed[..n]);
                refine_image_boxes(&image, &lb, &mut boxes);
                std::hint::black_box(&boxes);
            });
        }
    }
}

/// Masks of a 1280 x 720 image from the logits of a 640 px input. In a trained model's logits one class leads inside each
/// region. Pure noise has no such places and is the worst case.
fn class_masks() {
    use folo_core::Tensor;
    use folo_data::Letterbox;

    let lb = Letterbox::compute(1280, 720, 640, 640, &Default::default());
    let mut rng = Rng::new(0x5E6);
    for (nc, stride) in [(80, 8), (80, 4), (19, 4)] {
        let n = 640 / stride;
        let centers: [[usize; 2]; 14] = std::array::from_fn(|_| [rng.below(n), rng.below(n)]);
        let region = |i: usize| {
            let away = |c: &[usize; 2]| (i % n).abs_diff(c[0]).pow(2) + (i / n).abs_diff(c[1]).pow(2);
            (0..centers.len()).min_by_key(|r| away(&centers[*r])).expect("centers") * 5 % nc
        };
        let regions: Vec<usize> = (0..n * n).map(region).collect();
        for (label, lead) in [("regions", 6.0), ("noise", 0.0)] {
            let values = (0..nc * n * n)
                .map(|i| rng.range(-2.0, 2.0) + if regions[i % (n * n)] == i / (n * n) { lead } else { 0.0 });
            let logits = Tensor::from_vec(values.collect(), [1, nc, n, n]).expect("logits");
            bench(&format!("class masks 1280x720, {nc} classes, stride {stride}, {label}"), 15, || {
                folo_vision::semseg::class_masks(&logits, &[lb]).expect("masks")
            });
        }
    }
}

fn dense_cpu() {
    use std::hash::{DefaultHasher, Hash, Hasher};

    use common::{detections::det_bits, env, env_weights_images, load_images, time_ms};
    use folo_vision::fusion::{BoxFusion, ScoreRule};
    use folo_vision::predict::{PredictConfig, Predictor};

    let Some((weights, dir)) = env_weights_images("set FOLO_BENCH_WEIGHTS and FOLO_BENCH_IMAGES") else {
        return;
    };
    let mut pred = Predictor::open(
        &weights,
        PredictConfig {
            rect: false,
            conf: 0.001,
            iou: 0.78,
            fusion: BoxFusion::Sebf,
            score: ScoreRule::DflRank,
            ..PredictConfig::default()
        },
    )
    .expect("weights");
    pred.set_multi_label(true);
    let images = load_images(dir, env("FOLO_BENCH_IMAGES_N", 16));
    let heads: Vec<_> = images
        .iter()
        .map(|img| {
            let batch = pred.prepare(std::slice::from_ref(img), false).expect("prepare");
            pred.forward_detector(&batch).expect("forward")
        })
        .collect();
    assert!(!heads.is_empty(), "no images");
    let n = heads.len();
    let rounds = env("FOLO_BENCH_ROUNDS", 10usize).max(1);
    println!(
        "dense CPU post, {weights}, {n} images, {rounds} rounds, {} threads",
        rayon::current_num_threads()
    );
    let report_dense = |name: &str, run: &dyn Fn() -> Vec<Vec<Detection>>| {
        let mut digest = DefaultHasher::new();
        for image in run() {
            det_bits(&image).hash(&mut digest);
        }
        let t = time_ms(1, rounds, run);
        println!(
            "{name:<36} median {:.3} ms/image  p90 {:.3}  bits {:016x}",
            t.median / n as f64,
            t.p90 / n as f64,
            digest.finish()
        );
    };
    let rank =
        NmsConfig { iou: 0.78, fusion: BoxFusion::Sebf, score: ScoreRule::DflRank, ..NmsConfig::val() };
    // Count pre-NMS pairs outside the timed section. Use the same images
    // for both thresholds, including when replaying a fine-tuned head.
    let mut counts = [0usize; 2];
    for head in &heads {
        for (_, scores) in head.decode_images(0.5).expect("decode") {
            for (count, conf) in counts.iter_mut().zip([0.25, 0.001]) {
                *count += scores.iter().filter(|&&s| s > conf).count();
            }
        }
    }
    println!(
        "{} classes, pairs/image at 0.25 and 0.001: {:?}",
        heads[0].head.num_classes,
        counts.map(|c| c as f64 / n as f64)
    );
    for (name, cfg) in [
        ("multi-label 0.25", NmsConfig { multi_label: true, ..NmsConfig::default() }),
        ("val", NmsConfig::val()),
        ("val + SEBF + DFL-Rank", rank.clone()),
        ("multi-label 0.25 + SEBF + DFL-Rank", NmsConfig { conf: 0.25, ..rank }),
    ] {
        report_dense(name, &|| {
            heads.iter().flat_map(|h| h.detections(&cfg, 0.5).expect("detections")).collect()
        });
    }
    if common::env_flag("FOLO_BENCH_E2E") {
        report_dense("predict 0.001 + SEBF + DFL-Rank", &|| {
            images.iter().map(|img| pred.predict(img).expect("predict").detections).collect()
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn bench_dfl_scores(
    label: &str,
    iters: usize,
    kept: &[usize],
    boxes: &[Xyxy],
    selected: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    owners: &[u32],
    iou: f32,
    stride: &dyn Fn(usize) -> f32,
) {
    let one = |_: usize| 1.;
    bench(&format!("DFL-CGR-DIoU {label}"), iters, || {
        fusion::dfl_cgr_diou_scores(kept, boxes, selected, scores, classes, Some(owners), iou, None, None)
    });
    for (name, f) in [
        (
            "DFL-Rank",
            fusion::dfl_rank_scores
                as fn(
                    &[usize],
                    &[Xyxy],
                    &[Xyxy],
                    &[f32],
                    &[u32],
                    Option<&[u32]>,
                    f32,
                    Option<&dyn Fn(usize) -> f32>,
                    Option<&dyn Fn(usize) -> f32>,
                ) -> Vec<f32>,
        ),
        ("DFL-Loop", fusion::dfl_loop_scores),
    ] {
        bench(&format!("{name} {label}"), iters, || {
            f(kept, boxes, selected, scores, classes, Some(owners), iou, Some(&one), Some(stride))
        });
    }
}

fn dense_feedback() {
    // With NMS at 1.0 all 1,000 single-class boxes survive. Every pair
    // is eligible, even though each receiver keeps only eight neighbors.
    let boxes: Vec<_> =
        (0..1000).map(|i| Xyxy::new(i as f32 * 0.01, 0., i as f32 * 0.01 + 100., 100.)).collect();
    let scores: Vec<_> = (0..1000).map(|i| 0.95 - i as f32 * 0.0005).collect();
    let classes = vec![0; boxes.len()];
    let (kept, owners) = folo_vision::nms::nms_sorted_with_owner(&boxes, 1., 1000);
    assert_eq!(kept.len(), boxes.len());
    let s8 = |_: usize| 8.;
    bench_dfl_scores(
        "1000 overlapping, 1000 kept, 1 class",
        21,
        &kept,
        &boxes,
        &boxes,
        &scores,
        &classes,
        &owners,
        1.,
        &s8,
    );
}

fn clustered_fusion() {
    // One kept detection and four nearby proposals per cluster. Use a
    // separate seed so adding fixtures does not change the evaluation bench.
    for (count, nc) in [(20, 4), (500, 4), (500, 1)] {
        let (mut rng, mut boxes, mut scores, mut classes, mut owners, mut kept) =
            (Rng::new(0xF053), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..count {
            let base = bbox(&mut rng, 640., 14., 105.);
            let class = rng.below(nc) as u32;
            kept.push(boxes.len());
            for j in 0..5 {
                boxes.push(if j == 0 { base } else { jitter(&mut rng, &base, 0.09) });
                scores.push(if j == 0 { rng.range(0.7, 1.) } else { rng.range(0.1, 0.65) });
                classes.push(class);
                owners.push(i as u32);
            }
        }
        let label = format!("{} boxes, {count} kept, {nc} classes", boxes.len());
        bench(&format!("vote {label}"), 51, || {
            fusion::fuse_boxes(&kept, &boxes, &scores, &classes, false, 0.75, None)
        });
        bench(&format!("exclusive {label}"), 51, || {
            fusion::fuse_boxes_sebf(&kept, &boxes, &scores, &classes, false, 0.75, Some(&owners), 0.75, None)
        });
        bench(&format!("consensus {label}"), 51, || {
            fusion::consensus_scores(&kept, &boxes, &scores, &classes)
        });
        let selected: Vec<_> = kept.iter().map(|&k| boxes[k]).collect();
        bench_dfl_scores(&label, 51, &kept, &boxes, &selected, &scores, &classes, &owners, 0.75, &|j| {
            if j % 5 == 1 { 16. } else { 8. }
        });
    }
}
