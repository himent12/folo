//! COCO-scale Evaluator (`add_image` vs `add_batch_par` + `compute`) and Soft-NMS / DIoU-NMS
//! microbenchmarks on spread-out and clustered boxes. Run with `cargo bench -p folo-vision --bench eval_bench`.

mod common;

use common::{
    bench_med_min as bench,
    detections::{Rng, bbox, jitter},
};
use folo_vision::nms::{batched_nms_with_kind, diou_nms_sorted, soft_nms_sorted};
use folo_vision::{Detection, EvalConfig, Evaluator, NmsKind, Truth, Xyxy};

fn main() {
    let threads = rayon::current_num_threads();
    println!("folo-vision eval_bench, {threads} rayon threads");

    let mut rng = Rng::new(0xE7A1_2017);
    let (n_images, nc) = (5000usize, 80usize);
    let images: Vec<(String, Vec<Detection>, Vec<Truth>)> = (0..n_images)
        .map(|i| {
            let truths: Vec<Truth> = (0..1 + rng.below(14))
                .map(|_| Truth { bbox: bbox(&mut rng, 640.0, 8.0, 300.0), class: rng.below(nc) as u32 })
                .collect();
            let mut preds: Vec<Detection> = Vec::with_capacity(240);
            for t in &truths {
                for _ in 0..4 {
                    preds.push(Detection {
                        bbox: jitter(&mut rng, &t.bbox, 0.12),
                        score: rng.range(0.15, 0.98),
                        class: t.class,
                    });
                }
            }
            // Fill to realistic COCO val2017 density (~180–260 detections/image at conf=0.001).
            let target = 180 + rng.below(81);
            while preds.len() < target {
                preds.push(Detection {
                    bbox: bbox(&mut rng, 640.0, 8.0, 300.0),
                    score: rng.f32() * 0.45,
                    class: rng.below(nc) as u32,
                });
            }
            (format!("val2017/{i:06}.jpg"), preds, truths)
        })
        .collect();
    let total_preds: usize = images.iter().map(|(_, p, _)| p.len()).sum();
    let total_truths: usize = images.iter().map(|(_, _, t)| t.len()).sum();
    println!(
        "COCO-scale dataset: {n_images} images, {total_preds} preds ({:.1}/img), {total_truths} truths ({:.1}/img)",
        total_preds as f64 / n_images as f64,
        total_truths as f64 / n_images as f64
    );

    let run_serial = |cfg: EvalConfig, with_id: bool| {
        let mut ev = Evaluator::with_config(nc, cfg);
        for (id, p, t) in &images {
            if with_id {
                ev.add_image_with_id(id.as_str(), p, t);
            } else {
                ev.add_image(p, t);
            }
        }
        ev
    };
    let run_par = |cfg: EvalConfig, batch_size: usize, with_id: bool| {
        let mut ev = Evaluator::with_config(nc, cfg);
        let mut batch = Vec::with_capacity(batch_size);
        for chunk in images.chunks(batch_size) {
            batch.clear();
            batch.extend(
                chunk.iter().map(|(id, p, t)| (with_id.then_some(id.as_str()), p.as_slice(), t.as_slice())),
            );
            ev.add_batch_par(&batch);
        }
        ev
    };

    for (tag, cfg, with_id) in [
        ("default", EvalConfig::default(), false),
        ("coco_compatible", EvalConfig::coco(), false),
        ("record_diagnostics", EvalConfig::with_diagnostics(), true),
    ] {
        let ser_rep = run_serial(cfg.clone(), with_id).compute();
        let par32_rep = run_par(cfg.clone(), 32, with_id).compute();
        let par_all_rep = run_par(cfg.clone(), n_images, with_id).compute();
        assert_eq!(ser_rep, par32_rep, "{tag}: batch=32 parity mismatch");
        assert_eq!(ser_rep, par_all_rep, "{tag}: full-split parity mismatch");

        bench(&format!("eval serial add_image ({tag})"), 7, || run_serial(cfg.clone(), with_id));
        bench(&format!("eval add_batch_par b=32 ({tag})"), 7, || run_par(cfg.clone(), 32, with_id));
        bench(&format!("eval add_batch_par b=5000 ({tag})"), 7, || run_par(cfg.clone(), n_images, with_id));
    }

    let ev = run_par(EvalConfig::default(), n_images, false);
    bench("eval compute (5000 images, ~1.1M preds)", 10, || ev.compute());

    // Dense Soft-NMS and DIoU-NMS benchmarks.
    for n in [300usize, 1000usize] {
        let boxes: Vec<Xyxy> = (0..n).map(|_| bbox(&mut rng, 640.0, 12.0, 180.0)).collect();
        let scores: Vec<f32> = (0..n).map(|_| rng.range(0.05, 0.99)).collect();
        let classes: Vec<u32> = (0..n).map(|_| rng.below(nc) as u32).collect();
        bench(&format!("soft_nms linear ({n} boxes, 1 cls)"), 31, || {
            soft_nms_sorted(&boxes, &scores, 0.5, 0.001, None, 300)
        });
        bench(&format!("soft_nms gaussian ({n} boxes, 1 cls)"), 31, || {
            soft_nms_sorted(&boxes, &scores, 0.5, 0.001, Some(0.5), 300)
        });
        bench(&format!("batched soft_nms linear ({n}, 80 cls)"), 31, || {
            batched_nms_with_kind(&boxes, &scores, &classes, 0.5, 0.001, 300, false, NmsKind::SoftLinear)
        });
        bench(&format!("diou_nms_sorted ({n} boxes, 1 cls)"), 51, || diou_nms_sorted(&boxes, 0.7, 300));
    }
    let boxes_8400: Vec<Xyxy> = (0..8400).map(|_| bbox(&mut rng, 640.0, 8.0, 160.0)).collect();
    let scores_8400: Vec<f32> = (0..8400).map(|_| rng.f32()).collect();
    let classes_8400: Vec<u32> = (0..8400).map(|_| rng.below(nc) as u32).collect();
    bench("diou_nms batched 8400 boxes, 80 cls, max 300", 51, || {
        batched_nms_with_kind(&boxes_8400, &scores_8400, &classes_8400, 0.7, 0.0, 300, false, NmsKind::Diou)
    });
    bench("diou_nms batched 8400 boxes, agnostic, max 300", 51, || {
        batched_nms_with_kind(&boxes_8400, &scores_8400, &classes_8400, 0.7, 0.0, 300, true, NmsKind::Diou)
    });

    // Clusters of 20 near-duplicates, like raw detector output around each object. Most pairs in the boxes
    // above are disjoint and skip the decay. Here every winner decays its whole cluster.
    for n in [300usize, 1000usize] {
        let mut boxes: Vec<Xyxy> = Vec::with_capacity(n);
        while boxes.len() < n {
            let object = bbox(&mut rng, 640.0, 40.0, 240.0);
            boxes.extend((0..20).map(|_| jitter(&mut rng, &object, 0.1)));
        }
        let scores: Vec<f32> = (0..n).map(|_| rng.range(0.05, 0.99)).collect();
        for (kind, sigma) in [("linear", None), ("gaussian", Some(0.5))] {
            let kept = soft_nms_sorted(&boxes, &scores, 0.5, 0.001, sigma, n);
            let decayed = kept.iter().filter(|&&(i, s)| s < scores[i]).count();
            assert!(decayed * 2 > kept.len(), "{kind}: only {decayed} of {} boxes decayed", kept.len());
            bench(&format!("soft_nms {kind} ({n} clustered, 1 cls)"), 31, || {
                soft_nms_sorted(&boxes, &scores, 0.5, 0.001, sigma, 300)
            });
        }
        bench(&format!("diou_nms_sorted ({n} clustered, 1 cls)"), 51, || diou_nms_sorted(&boxes, 0.7, 300));
    }
}
