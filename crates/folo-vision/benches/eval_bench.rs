//! COCO-scale Evaluator (`add_image` vs `add_batch_par` + `compute`) and Soft-NMS / DIoU-NMS
//! microbenchmarks on spread-out and clustered boxes. Run with `cargo bench -p folo-vision --bench eval_bench`.
//!
//! Append `-- --real` to replay a trained detector on a dataset's val split: `validate_detector` end to end, NMS on
//! its decoded candidates and the evaluator on its detections. Those lines end in a digest of the output bits, so two
//! builds can be compared for speed and for equality. The load and forward stages only give a time. Needs
//! `FOLO_BENCH_WEIGHTS` and `FOLO_BENCH_DATA` (a dataset path); optional `FOLO_BENCH_DEVICE` (`gpu:0`),
//! `FOLO_BENCH_IMAGES_N` (512), `FOLO_BENCH_BATCH` (32) and `FOLO_BENCH_ROUNDS` (7).

mod common;

use common::{
    bench_med_min as bench,
    detections::{Rng, bbox, jitter},
};
use folo_data::Dataset;
use folo_vision::metrics::EvalReport;
use folo_vision::model::Detector;
use folo_vision::nms::{
    batched_nms_with_kind, diou_nms_sorted, non_max_suppression, non_max_suppression_pairs, soft_nms_sorted,
};
use folo_vision::val::{ValConfig, validate_detector};
use folo_vision::{Detection, EvalConfig, Evaluator, NmsConfig, NmsKind, Truth, Xyxy};
use std::sync::Arc;

fn main() {
    let threads = rayon::current_num_threads();
    println!("folo-vision eval_bench, {threads} rayon threads");
    if std::env::args().any(|arg| arg == "--real") {
        return real();
    }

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

/// Time `f` and print its digest: equal digests mean equal output bits.
fn bench_bits<T>(name: &str, iters: usize, digest: impl Fn(&T) -> u64, f: impl FnMut() -> T) {
    let (s, last) = common::time_ms_last(1, iters, f);
    println!("{name:<52} median {:>9.3} ms   min {:>9.3} ms   bits {:016x}", s.median, s.min, digest(&last));
}

fn hash_of(v: &impl std::hash::Hash) -> u64 {
    use std::hash::{DefaultHasher, Hasher};
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

fn dets_digest(images: &[Vec<Detection>]) -> u64 {
    hash_of(&images.iter().map(|d| common::detections::det_bits(d)).collect::<Vec<_>>())
}

fn report_digest(r: &EvalReport) -> u64 {
    hash_of(&serde_json::to_string(r).expect("report"))
}

fn real() {
    use common::{env, env_opt, env_str};

    let (Some(weights), Some(data)) =
        (env_opt::<String>("FOLO_BENCH_WEIGHTS"), env_opt::<String>("FOLO_BENCH_DATA"))
    else {
        println!("set FOLO_BENCH_WEIGHTS and FOLO_BENCH_DATA");
        return;
    };
    let (n, batch) = (env("FOLO_BENCH_IMAGES_N", 512usize), env("FOLO_BENCH_BATCH", 32usize));
    let rounds = env("FOLO_BENCH_ROUNDS", 7usize).max(1);
    let device = env_str("FOLO_BENCH_DEVICE", "gpu:0");
    if device.starts_with("gpu") {
        folo_gpu::init().expect("GPU");
    }
    let device = folo_vision::train::resolve_device(&device).expect("device");
    let file = folo_nn::io::ModelFile::open(&weights).expect("weights");
    let model = Detector::from_file_for_inference(&file, device, folo_core::DType::F32).expect("model");
    let split = folo_data::Split::Val;
    let all = folo_data::open_splits(&data, &Default::default(), &[split]).expect("dataset");
    let val = all.split(split);
    let entries = val.entries()[..n.min(val.entries().len())].to_vec();
    let n = entries.len();
    if n == 0 {
        println!("no images to replay: FOLO_BENCH_IMAGES_N is 0 or the val split of {data} is empty");
        return;
    }
    let ds: Arc<dyn Dataset> =
        Arc::new(folo_data::FileDataset::new(split, val.class_names().to_vec(), entries));
    println!("{weights} on {device}, {n} images, batch {batch}");

    let cfg = ValConfig { samples: 0, ..ValConfig::new(model.imgsz(), batch) };
    let validate = |cfg: &ValConfig| validate_detector(&model, ds.clone(), cfg).expect("validate");
    bench_bits(&format!("validate_detector ({n} images)"), rounds, report_digest, || validate(&cfg).report);

    // The stages behind that number, one at a time. They overlap in `validate_detector`, so the slowest one bounds it.
    let load = folo_data::LoaderConfig {
        workers: cfg.workers,
        u8_images: device.is_gpu(),
        ..folo_data::LoaderConfig::val(batch, cfg.imgsz)
    };
    let loader = folo_data::DataLoader::new(ds.clone(), load).expect("loader");
    bench(&format!("stage: load and decode ({n} images)"), rounds, || {
        loader.epoch(0).map(|b| b.expect("batch").len()).sum::<usize>()
    });
    let side = cfg.imgsz as usize;
    let x = folo_core::Tensor::zeros([batch, 3, side, side]).to_device(device).expect("input");
    bench(&format!("stage: forward, batch by batch ({n} images)"), rounds, || {
        let _g = folo_core::no_grad();
        for _ in 0..n.div_ceil(batch) {
            // Reading one image's boxes back waits for the batch.
            let boxes = model.forward(&x).expect("forward").head.box_raw;
            boxes.narrow(0, 0, 1).and_then(|b| b.to_device(folo_core::Device::Cpu)).expect("wait");
        }
    });

    // The first images' decoded heads, and every image's detections and truths in original pixels.
    let loader =
        folo_data::DataLoader::new(ds.clone(), folo_data::LoaderConfig::val(8, cfg.imgsz)).expect("loader");
    let mut decoded = Vec::new();
    for b in loader.epoch(0).take(16) {
        let b = b.expect("batch");
        let x =
            folo_core::Tensor::from_vec(b.images, b.shape).expect("input").to_device(device).expect("upload");
        let _g = folo_core::no_grad();
        decoded.extend(model.forward(&x).expect("forward").decode_images(cfg.iou_alpha).expect("decode"));
    }
    let nc = model.num_classes();
    let (val_nms, mut rng) = (NmsConfig::val(), Rng::new(0x6B0));
    let pairs: Vec<Vec<(u32, u32, f32)>> = decoded
        .iter()
        .map(|(_, scores)| {
            // Shuffled within a few thousand invocations, about how a GPU's workgroups append them.
            let keep = scores.iter().enumerate().filter(|&(_, &s)| s > val_nms.conf);
            let mut pairs: Vec<_> = keep.map(|(i, &s)| (i + rng.below(4096), i, s)).collect();
            pairs.sort_unstable_by_key(|&(at, i, _)| (at, i));
            pairs.into_iter().map(|(_, i, s)| ((i / nc) as u32, (i % nc) as u32, s)).collect()
        })
        .collect();
    let imgs = decoded.len();
    let total: usize = pairs.iter().map(Vec::len).sum();
    println!("{imgs} decoded images, {:.0} pairs/image above {}", total as f64 / imgs as f64, val_nms.conf);
    let iters = rounds * 3;
    let nms_pairs = |i: usize, cfg: &NmsConfig| {
        non_max_suppression_pairs(pairs[i].clone(), |j| decoded[i].0[j as usize], cfg)
    };
    let nms_dense = |i: usize, cfg: &NmsConfig| non_max_suppression(&decoded[i].0, &decoded[i].1, nc, cfg);
    let diou = NmsConfig { nms_kind: NmsKind::Diou, ..val_nms.clone() };
    bench_bits(
        &format!("nms val pairs ({imgs} images)"),
        iters,
        |d: &Vec<_>| dets_digest(d),
        || (0..imgs).map(|i| nms_pairs(i, &val_nms)).collect(),
    );
    bench_bits(
        &format!("nms val pairs, DIoU ({imgs} images)"),
        iters,
        |d: &Vec<_>| dets_digest(d),
        || (0..imgs).map(|i| nms_pairs(i, &diou)).collect(),
    );
    bench_bits(
        &format!("nms val dense scores ({imgs} images)"),
        iters,
        |d: &Vec<_>| dets_digest(d),
        || (0..imgs).map(|i| nms_dense(i, &val_nms)).collect(),
    );
    bench_bits(
        &format!("nms predict dense scores ({imgs} images)"),
        iters,
        |d: &Vec<_>| dets_digest(d),
        || (0..imgs).map(|i| nms_dense(i, &NmsConfig::default())).collect(),
    );

    let samples = validate(&ValConfig { samples: n, sample_conf: 0.0, ..cfg.clone() }).samples;
    let images: Vec<(Option<&str>, &[Detection], &[Truth])> = (0..5000usize.next_multiple_of(n))
        .map(|i| (None, samples[i % n].pred.as_slice(), samples[i % n].truth.as_slice()))
        .collect();
    let dets: usize = images.iter().map(|i| i.1.len()).sum();
    println!(
        "evaluator replay: {} images, {:.0} detections/image",
        images.len(),
        dets as f64 / images.len() as f64
    );
    for (tag, eval) in [
        ("default", EvalConfig::default()),
        ("coco", EvalConfig::coco()),
        ("diagnostics", EvalConfig::with_diagnostics()),
    ] {
        let feed = |b: usize| {
            let mut ev = Evaluator::with_config(nc, eval.clone());
            images
                .chunks(b)
                .for_each(|c| if b == 1 { ev.add_image(c[0].1, c[0].2) } else { ev.add_batch_par(c) });
            ev
        };
        let digest = |ev: &Evaluator| report_digest(&ev.compute());
        bench_bits(&format!("evaluator serial ({tag})"), rounds, digest, || feed(1));
        bench_bits(&format!("evaluator batch {batch} ({tag})"), rounds, digest, || feed(batch));
        let ev = feed(batch);
        bench_bits(&format!("evaluator compute ({tag})"), rounds, report_digest, || ev.compute());
    }
}
