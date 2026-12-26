//! Post-processing and evaluation benchmarks. Run with `cargo bench -p folo-vision --bench post`.
//! Append `-- --dense` to replay CPU multi-label detection on trained 640px outputs
//! (`FOLO_BENCH_WEIGHTS`, `FOLO_BENCH_IMAGES`, optional `FOLO_BENCH_IMAGES_N`, `FOLO_BENCH_ROUNDS`).
//! Set `FOLO_BENCH_E2E=1` to also time the full multi-label predictor with SEBF and DFL-Rank.

mod common;

use common::{Rng, bench_med_min as bench};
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

    let rb: Vec<Xyxy> = (0..a).map(|_| rng.bbox(640.0, 8.0, 160.0)).collect();
    let rs: Vec<f32> = (0..a).map(|_| rng.f32()).collect();
    let rc: Vec<u32> = (0..a).map(|_| rng.below(nc) as u32).collect();
    for (label, max_det, agnostic) in [
        ("batched_nms 8400 boxes, 80 classes, max_det 300", 300, false),
        ("batched_nms 8400 boxes, agnostic, max_det 300", 300, true),
        ("batched_nms 8400 boxes, 80 classes, no max_det", usize::MAX, false),
    ] {
        bench(label, 50, || batched_nms(&rb, &rs, &rc, 0.7, max_det, agnostic));
    }

    let gts: Vec<Xyxy> = (0..20).map(|_| rng.bbox(640.0, 16.0, 320.0)).collect();
    let labels: Vec<u32> = (0..20).map(|_| rng.below(nc) as u32).collect();
    let pts = anchors.points_px();
    let probs: Vec<f32> = cls.iter().map(|&x| sigmoid(x)).collect();
    bench("TAL assign 8400 anchors x 20 gts", 50, || {
        assign(&probs, nc, &boxes, &pts, &gts, &labels, &TalConfig::default())
    });

    let images: Vec<(Vec<Detection>, Vec<Truth>)> = (0..5000)
        .map(|_| {
            let truths: Vec<Truth> = (0..1 + rng.below(12))
                .map(|_| Truth { bbox: rng.bbox(640.0, 8.0, 300.0), class: rng.below(nc) as u32 })
                .collect();
            let mut preds: Vec<Detection> = Vec::new();
            for t in &truths {
                for _ in 0..3 {
                    preds.push(Detection {
                        bbox: rng.jitter(&t.bbox, 0.1),
                        score: rng.f32(),
                        class: t.class,
                    });
                }
            }
            preds.extend((0..rng.below(80)).map(|_| Detection {
                bbox: rng.bbox(640.0, 8.0, 300.0),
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

fn dense_cpu() {
    use std::hash::{DefaultHasher, Hash, Hasher};

    use common::{det_bits, env, env_weights_images, load_images, time_ms};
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
    let rank =
        NmsConfig { iou: 0.78, fusion: BoxFusion::Sebf, score: ScoreRule::DflRank, ..NmsConfig::val() };
    for (name, cfg) in [
        ("val", NmsConfig::val()),
        ("val + SEBF + DFL-Rank", rank.clone()),
        ("multi-label 0.25 + SEBF + DFL-Rank", NmsConfig { conf: 0.25, ..rank }),
    ] {
        let run = || heads.iter().map(|h| h.detections(&cfg, 0.5).expect("detections")).collect::<Vec<_>>();
        let mut digest = DefaultHasher::new();
        for image in run().iter().flatten() {
            det_bits(image).hash(&mut digest);
        }
        let t = time_ms(1, rounds, run);
        println!(
            "{name:<36} median {:.3} ms/image  p90 {:.3}  bits {:016x}",
            t.median / n as f64,
            t.p90 / n as f64,
            digest.finish()
        );
    }
    if common::env_flag("FOLO_BENCH_E2E") {
        let run = || images.iter().map(|img| pred.predict(img).expect("predict")).collect::<Vec<_>>();
        let mut digest = DefaultHasher::new();
        for p in run() {
            det_bits(&p.detections).hash(&mut digest);
        }
        let t = time_ms(1, rounds, run);
        println!(
            "predict 0.001 + SEBF + DFL-Rank       median {:.3} ms/image  p90 {:.3}  bits {:016x}",
            t.median / n as f64,
            t.p90 / n as f64,
            digest.finish()
        );
    }
}

fn dense_feedback() {
    // With NMS at 1.0 all 1,000 single-class boxes survive. Every pair
    // is eligible, even though each receiver keeps only eight neighbors.
    let boxes: Vec<_> = (0..1000)
        .map(|i| {
            let x = i as f32 * 0.01;
            Xyxy::new(x, 0., x + 100., 100.)
        })
        .collect();
    let scores: Vec<_> = (0..1000).map(|i| 0.95 - i as f32 * 0.0005).collect();
    let classes = vec![0; boxes.len()];
    let (kept, owners) = folo_vision::nms::nms_sorted_with_owner(&boxes, 1., 1000);
    assert_eq!(kept.len(), boxes.len());
    bench("DFL-CGR-DIoU 1000 overlapping, 1000 kept, 1 class", 21, || {
        fusion::dfl_cgr_diou_scores(&kept, &boxes, &boxes, &scores, &classes, Some(&owners), 1., None, None)
    });
    bench("DFL-Rank 1000 overlapping, 1000 kept, 1 class", 21, || {
        fusion::dfl_rank_scores(
            &kept,
            &boxes,
            &boxes,
            &scores,
            &classes,
            Some(&owners),
            1.,
            Some(&|_| 1.),
            Some(&|_| 8.),
        )
    });
    bench("DFL-Loop 1000 overlapping, 1000 kept, 1 class", 21, || {
        fusion::dfl_loop_scores(
            &kept,
            &boxes,
            &boxes,
            &scores,
            &classes,
            Some(&owners),
            1.,
            Some(&|_| 1.),
            Some(&|_| 8.),
        )
    });
}

fn clustered_fusion() {
    // One kept detection and four nearby proposals per cluster. Use a
    // separate seed so adding fixtures does not change the evaluation bench.
    for (count, nc) in [(20, 4), (500, 4), (500, 1)] {
        let (mut rng, mut boxes, mut scores, mut classes, mut owners, mut kept) =
            (Rng::new(0xF053), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..count {
            let base = rng.bbox(640., 14., 105.);
            let class = rng.below(nc) as u32;
            kept.push(boxes.len());
            for j in 0..5 {
                boxes.push(if j == 0 { base } else { rng.jitter(&base, 0.09) });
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
        bench(&format!("DFL-CGR-DIoU {label}"), 51, || {
            fusion::dfl_cgr_diou_scores(
                &kept,
                &boxes,
                &selected,
                &scores,
                &classes,
                Some(&owners),
                0.75,
                None,
                None,
            )
        });
        bench(&format!("DFL-Rank {label}"), 51, || {
            fusion::dfl_rank_scores(
                &kept,
                &boxes,
                &selected,
                &scores,
                &classes,
                Some(&owners),
                0.75,
                Some(&|_| 1.),
                Some(&|j| if j % 5 == 1 { 16. } else { 8. }),
            )
        });
        bench(&format!("DFL-Loop {label}"), 51, || {
            fusion::dfl_loop_scores(
                &kept,
                &boxes,
                &selected,
                &scores,
                &classes,
                Some(&owners),
                0.75,
                Some(&|_| 1.),
                Some(&|j| if j % 5 == 1 { 16. } else { 8. }),
            )
        });
    }
}
