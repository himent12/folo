//! Evaluator (`add_image` vs `add_batch_par` + `compute`) and Soft/DIoU-NMS benchmarks
//! (`cargo bench -p folo-vision --bench eval_bench`; `-- --real` replays `FOLO_BENCH_WEIGHTS` + `FOLO_BENCH_DATA`).

mod common;

use std::sync::Arc;

use common::{
    bench_bits, bench_med_min as bench,
    detections::{Rng, bbox, det_bits, jitter},
    env, env_opt, env_str, hash_of, rand_boxes,
};
use folo_data::Dataset;
use folo_vision::metrics::EvalReport;
use folo_vision::model::Detector;
use folo_vision::nms::{
    batched_nms_with_kind, diou_nms_sorted, non_max_suppression, non_max_suppression_pairs, soft_nms_sorted,
};
use folo_vision::val::{ValConfig, validate_detector};
use folo_vision::{Detection, EvalConfig, Evaluator, NmsConfig, NmsKind, Truth, Xyxy};

fn main() {
    println!("folo-vision eval_bench, {} rayon threads", rayon::current_num_threads());
    if std::env::args().any(|arg| arg == "--real") {
        return real();
    }
    let (mut rng, n_images, nc) = (Rng::new(0xE7A1_2017), 5000usize, 80usize);
    let images: Vec<(String, Vec<Detection>, Vec<Truth>)> = (0..n_images)
        .map(|i| {
            let truths: Vec<Truth> = (0..1 + rng.below(14))
                .map(|_| Truth { bbox: bbox(&mut rng, 640.0, 8.0, 300.0), class: rng.below(nc) as u32 })
                .collect();
            let mut preds: Vec<Detection> = Vec::with_capacity(240);
            for t in &truths {
                preds.extend((0..4).map(|_| Detection {
                    bbox: jitter(&mut rng, &t.bbox, 0.12),
                    score: rng.range(0.15, 0.98),
                    class: t.class,
                }));
            }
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
    let (total_preds, total_truths): (usize, usize) =
        (images.iter().map(|(_, p, _)| p.len()).sum(), images.iter().map(|(_, _, t)| t.len()).sum());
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
        let (mut ev, mut batch) = (Evaluator::with_config(nc, cfg), Vec::with_capacity(batch_size));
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
        assert_eq!(ser_rep, run_par(cfg.clone(), 32, with_id).compute(), "{tag}: batch=32 parity");
        assert_eq!(ser_rep, run_par(cfg.clone(), n_images, with_id).compute(), "{tag}: full-split parity");
        bench(&format!("eval serial add_image ({tag})"), 7, || run_serial(cfg.clone(), with_id));
        bench(&format!("eval add_batch_par b=32 ({tag})"), 7, || run_par(cfg.clone(), 32, with_id));
        bench(&format!("eval add_batch_par b=5000 ({tag})"), 7, || run_par(cfg.clone(), n_images, with_id));
    }
    let ev = run_par(EvalConfig::default(), n_images, false);
    bench("eval compute (5000 images, ~1.1M preds)", 10, || ev.compute());

    for n in [300usize, 1000] {
        let (boxes, scores, classes) = rand_boxes(&mut rng, n, nc, 12.0, 180.0, Some((0.05, 0.99)));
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
    let (b8, s8, c8) = rand_boxes(&mut rng, 8400, nc, 8.0, 160.0, None);
    for (tag, agnostic) in [("80 cls", false), ("agnostic", true)] {
        bench(&format!("diou_nms batched 8400 boxes, {tag}, max 300"), 51, || {
            batched_nms_with_kind(&b8, &s8, &c8, 0.7, 0.0, 300, agnostic, NmsKind::Diou)
        });
    }
    for n in [300usize, 1000] {
        let mut boxes: Vec<Xyxy> = Vec::with_capacity(n);
        while boxes.len() < n {
            let object = bbox(&mut rng, 640.0, 40.0, 240.0);
            boxes.extend((0..20).map(|_| jitter(&mut rng, &object, 0.1)));
        }
        let scores: Vec<f32> = (0..n).map(|_| rng.range(0.05, 0.99)).collect();
        for (kind, sigma) in [("linear", None), ("gaussian", Some(0.5))] {
            let kept = soft_nms_sorted(&boxes, &scores, 0.5, 0.001, sigma, n);
            let decayed = kept.iter().filter(|&&(i, s)| s < scores[i]).count();
            assert!(decayed * 2 > kept.len(), "{kind}: only {decayed} of {} decayed", kept.len());
            bench(&format!("soft_nms {kind} ({n} clustered, 1 cls)"), 31, || {
                soft_nms_sorted(&boxes, &scores, 0.5, 0.001, sigma, 300)
            });
        }
        bench(&format!("diou_nms_sorted ({n} clustered, 1 cls)"), 51, || diou_nms_sorted(&boxes, 0.7, 300));
    }
}

fn report_digest(r: &EvalReport) -> u64 {
    hash_of(&serde_json::to_string(r).expect("report"))
}

fn real() {
    let (Some(weights), Some(data)) =
        (env_opt::<String>("FOLO_BENCH_WEIGHTS"), env_opt::<String>("FOLO_BENCH_DATA"))
    else {
        return println!("set FOLO_BENCH_WEIGHTS and FOLO_BENCH_DATA");
    };
    let (n, batch, rounds) = (
        env("FOLO_BENCH_IMAGES_N", 512usize),
        env("FOLO_BENCH_BATCH", 32usize),
        env("FOLO_BENCH_ROUNDS", 7usize).max(1),
    );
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
        return println!("no images to replay: FOLO_BENCH_IMAGES_N is 0 or val split of {data} is empty");
    }
    let ds: Arc<dyn Dataset> =
        Arc::new(folo_data::FileDataset::new(split, val.class_names().to_vec(), entries));
    println!("{weights} on {device}, {n} images, batch {batch}");

    let cfg = ValConfig { samples: 0, ..ValConfig::new(model.imgsz(), batch) };
    let validate = |cfg: &ValConfig| validate_detector(&model, ds.clone(), cfg).expect("validate");
    bench_bits(&format!("validate_detector ({n} images)"), rounds, report_digest, || validate(&cfg).report);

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
            let boxes = model.forward(&x).expect("forward").head.box_raw;
            boxes.narrow(0, 0, 1).and_then(|b| b.to_device(folo_core::Device::Cpu)).expect("wait");
        }
    });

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
    let (nc, val_nms, mut rng) = (model.num_classes(), NmsConfig::val(), Rng::new(0x6B0));
    let pairs: Vec<Vec<(u32, u32, f32)>> = decoded
        .iter()
        .map(|(_, scores)| {
            let mut ps: Vec<_> = scores
                .iter()
                .enumerate()
                .filter(|&(_, &s)| s > val_nms.conf)
                .map(|(i, &s)| (i + rng.below(4096), i, s))
                .collect();
            ps.sort_unstable_by_key(|&(at, i, _)| (at, i));
            ps.into_iter().map(|(_, i, s)| ((i / nc) as u32, (i % nc) as u32, s)).collect()
        })
        .collect();
    let imgs = decoded.len();
    println!(
        "{imgs} decoded images, {:.0} pairs/image above {}",
        pairs.iter().map(Vec::len).sum::<usize>() as f64 / imgs as f64,
        val_nms.conf
    );
    let iters = rounds * 3;
    let nms_pairs = |i: usize, cfg: &NmsConfig| {
        non_max_suppression_pairs(pairs[i].clone(), |j| decoded[i].0[j as usize], cfg)
    };
    let nms_dense = |i: usize, cfg: &NmsConfig| non_max_suppression(&decoded[i].0, &decoded[i].1, nc, cfg);
    let diou = NmsConfig { nms_kind: NmsKind::Diou, ..val_nms.clone() };
    let dd = |images: &Vec<Vec<Detection>>| hash_of(&images.iter().map(|d| det_bits(d)).collect::<Vec<_>>());
    bench_bits(&format!("nms val pairs ({imgs} images)"), iters, dd, || {
        (0..imgs).map(|i| nms_pairs(i, &val_nms)).collect()
    });
    bench_bits(&format!("nms val pairs, DIoU ({imgs} images)"), iters, dd, || {
        (0..imgs).map(|i| nms_pairs(i, &diou)).collect()
    });
    bench_bits(&format!("nms val dense scores ({imgs} images)"), iters, dd, || {
        (0..imgs).map(|i| nms_dense(i, &val_nms)).collect()
    });
    bench_bits(&format!("nms predict dense scores ({imgs} images)"), iters, dd, || {
        (0..imgs).map(|i| nms_dense(i, &NmsConfig::default())).collect()
    });

    let samples = validate(&ValConfig { samples: n, sample_conf: 0.0, ..cfg.clone() }).samples;
    let images: Vec<(Option<&str>, &[Detection], &[Truth])> = (0..5000usize.next_multiple_of(n))
        .map(|i| (None, samples[i % n].pred.as_slice(), samples[i % n].truth.as_slice()))
        .collect();
    println!(
        "evaluator replay: {} images, {:.0} detections/image",
        images.len(),
        images.iter().map(|i| i.1.len()).sum::<usize>() as f64 / images.len() as f64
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
