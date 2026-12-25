use super::*;
use folo_data::Split;
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_nn::io::ModelConfig;

fn gpu() -> Option<Device> {
    let ctx = folo_gpu::GpuContext::shared().ok()?;
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        return None;
    }
    Some(folo_gpu::init().unwrap())
}

fn untrained(device: Device) -> (FoloModel, Arc<dyn Dataset>) {
    let cfg = SyntheticConfig {
        images: 10,
        classes: vec!["circle".into(), "square".into()],
        imgsz: 64,
        seed: 5,
        val_fraction: 0.0,
        ..SyntheticConfig::default()
    };
    let ds: Arc<dyn Dataset> = Arc::new(SyntheticDataset::new(cfg, Split::Train).unwrap());
    let model = crate::train::place_model(FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap(), device)
        .unwrap();
    model.eval();
    (model, ds)
}

fn check_against_serial(
    model: &FoloModel,
    ds: &Arc<dyn Dataset>,
    conf: f32,
    fusion: BoxFusion,
    score: crate::fusion::ScoreRule,
) -> usize {
    let (device, dtype) = (model.device(), model.dtype());
    let mut vc = ValConfig { samples: 5, keep_detections: true, workers: 2, ..ValConfig::new(64, 4) };
    (vc.nms.fusion, vc.nms.score, vc.nms.conf, vc.sample_conf) = (fusion, score, conf, conf);
    let (got, from_pairs) = validate_counted(model, ds.clone(), &vc).unwrap();

    let loader = DataLoader::new(
        ds.clone(),
        LoaderConfig { workers: 0, u8_images: !device.is_cpu(), ..LoaderConfig::val(4, 64) },
    )
    .unwrap();
    let (mut ev, mut samples, mut kept, mut index) = (Evaluator::new(2), Vec::new(), Vec::new(), 0);
    for batch in loader.epoch(0) {
        let mut batch = batch.unwrap();
        let truths = batch_truths(&batch);
        let pred = model.predict_raw(&batch_tensor(&mut batch, device, dtype).unwrap(), &vc.nms).unwrap();
        for (i, img) in pred.images.iter().enumerate() {
            let meta = &batch.meta[i];
            ev.add_image(&clipped_to_image(&img.detections, meta), &truths[i]);
            let unmap = |b: &Xyxy| {
                let [x1, y1, x2, y2] = meta.unmap_xyxy([b.x1, b.y1, b.x2, b.y2]);
                Xyxy::new(x1, y1, x2, y2)
            };
            if index < vc.samples {
                samples.push(ValSample {
                    index: meta.index,
                    file: None,
                    width: meta.orig_size[0],
                    height: meta.orig_size[1],
                    truth: truths[i].iter().map(|t| Truth { bbox: unmap(&t.bbox), class: t.class }).collect(),
                    pred: img
                        .detections
                        .iter()
                        .filter(|d| d.score >= vc.sample_conf)
                        .map(|d| Detection { bbox: unmap(&d.bbox), ..*d })
                        .collect(),
                });
            }
            kept.push((
                meta.index,
                img.detections.iter().map(|d| Detection { bbox: unmap(&d.bbox), ..*d }).collect::<Vec<_>>(),
            ));
            index += 1;
        }
    }
    let boxes: usize = kept.iter().map(|k| k.1.len()).sum();
    assert!(boxes > if conf == 0.0 { 100 } else { 20 });
    assert_eq!((got.report, got.samples, got.detections), (ev.compute(), samples, kept));
    from_pairs
}

#[test]
fn refined_edges_reach_scoring_samples_and_kept_detections() {
    let (_, ds) = untrained(Device::Cpu);
    let meta = folo_data::ImageMeta { index: 0, orig_size: [32, 24], ratio: [2., 2.], pad: [0., 8.] };
    let pixels = vec![41; 3 * 64 * 64];
    let b = Xyxy::new(13., 18., 33., 35.);
    let mut expected = [Detection { bbox: b, score: 0.75, class: 0 }];
    crate::edges::refine_planar(&pixels, 64, &meta, &mut expected, None, None);
    assert_ne!(expected[0].bbox, b);
    let most = AtomicUsize::new(0);
    let mut post = Post::new(Evaluator::new(1), &most);
    let cfg = ValConfig { keep_detections: true, ..ValConfig::new(64, 1) };
    post.add(
        Decoded {
            images: Outputs::Host(vec![(vec![b], vec![0.75])]),
            edge_pixels: Some(([64, 64], pixels)),
            aux: DflAuxOutputs::Host(DflAux::default()),
            nc: 1,
            mode: HeadMode::O2m,
            truths: vec![vec![Truth { bbox: expected[0].bbox, class: 0 }]],
            meta: vec![meta],
            mirrored_width: None,
        },
        &*ds,
        &cfg,
    )
    .unwrap();
    expected[0].bbox = unmap_box(&meta, &expected[0].bbox);
    assert_eq!(post.samples[0].pred, expected);
    assert_eq!(post.kept[0].1, expected);
    assert_eq!(post.ev.compute().map50_95, 1.);
}

#[test]
fn clipping_pair_capacity_and_config_validation() {
    let meta = folo_data::ImageMeta { index: 0, orig_size: [320, 240], ratio: [2.0, 2.0], pad: [0.0, 80.0] };
    let d = |x1, y1, x2, y2| Detection { bbox: Xyxy::new(x1, y1, x2, y2), score: 0.5, class: 1 };
    let got =
        clipped_to_image(&[d(-5., 70., 100., 200.), d(10., 90., 650., 600.), d(1., 81., 2., 82.)], &meta);
    assert_eq!(got, [d(0., 80., 100., 200.), d(10., 90., 640., 560.), d(1., 81., 2., 82.)]);
    for (g, o) in got.iter().zip([d(-5., 70., 100., 200.), d(10., 90., 650., 600.)]) {
        assert_eq!(meta.unmap_xyxy(g.bbox.to_array()), meta.unmap_xyxy(o.bbox.to_array()));
    }

    let (model, ds) = untrained(Device::Cpu);
    let most = AtomicUsize::new(0);
    let mut post = Post::new(Evaluator::new(1), &most);
    post.add(
        Decoded {
            images: Outputs::Host(vec![(vec![Xyxy::new(0., 60., 100., 200.)], vec![0.9])]),
            edge_pixels: None,
            aux: DflAuxOutputs::Host(DflAux::default()),
            nc: 1,
            mode: HeadMode::O2m,
            truths: vec![vec![Truth { bbox: Xyxy::new(0., 80., 100., 200.), class: 0 }]],
            meta: vec![meta],
            mirrored_width: None,
        },
        &*ds,
        &ValConfig { samples: 0, ..ValConfig::new(640, 1) },
    )
    .unwrap();
    assert_eq!(post.ev.compute().map50_95, 1.0);

    for (conf, iou, fusion_iou) in
        [(f32::NAN, 0.7, 0.75), (0.001, 1.5, 0.75), (0.001, 0.7, f32::NAN), (0.001, 0.7, 1.5)]
    {
        let mut vc = ValConfig::new(64, 4);
        (vc.nms.fusion, vc.nms.conf, vc.nms.iou, vc.nms.fusion_iou) = (BoxFusion::Dfl, conf, iou, fusion_iou);
        assert!(matches!(validate(&model, ds.clone(), &vc), Err(Error::Config(_))));
    }
    for bad_sigma in [0.0f32, -0.5, f32::NAN, f32::INFINITY] {
        for kind in [
            crate::nms::NmsKind::SoftGaussian { sigma: bad_sigma },
            crate::nms::NmsKind::MatrixGaussian { sigma: bad_sigma },
        ] {
            let mut vc = ValConfig::new(64, 2);
            vc.nms.nms_kind = kind;
            assert!(matches!(check_config(&model, 2, &vc), Err(Error::Config(_))));
        }
    }
    for kind in [crate::nms::NmsKind::SoftLinear, crate::nms::NmsKind::MatrixLinear] {
        let mut vc = ValConfig::new(64, 2);
        (vc.nms.nms_kind, vc.nms.score) = (kind, crate::fusion::ScoreRule::Elc);
        assert!(matches!(check_config(&model, 2, &vc), Err(Error::Config(_))));
        (vc.nms.score, vc.nms.fusion) = (crate::fusion::ScoreRule::None, BoxFusion::Sebf);
        assert!(matches!(check_config(&model, 2, &vc), Err(Error::Config(_))));
    }
    for bad_alpha in [-0.1f32, 1.1, f32::NAN, f32::INFINITY] {
        let vc = ValConfig::new(64, 2).with_iou_alpha(bad_alpha);
        assert!(matches!(check_config(&model, 2, &vc), Err(Error::Config(_))));
    }
    let vc_builders = ValConfig::new(64, 2).with_iou_alpha(0.25).with_nms_kind(crate::nms::NmsKind::Diou);
    assert_eq!((vc_builders.iou_alpha, vc_builders.nms.nms_kind), (0.25, crate::nms::NmsKind::Diou));

    assert_eq!(pair_capacity(0, 8400, 80), Some(MIN_PAIRS));
    assert_eq!(pair_capacity(20_000, 8400, 80), Some(25 * 1024));
    assert_eq!(pair_capacity(94_000, 8400, 80), Some(117_599));
    assert_eq!(pair_capacity(94_100, 8400, 80), None);
    assert_eq!(pair_capacity(8400 * 400, 8400, 400), None);
    assert_eq!((pair_capacity(0, 84, 2), pair_capacity(0, 1, 1)), (Some(83), None));
    for (m, a, nc) in [(0, 84, 2), (60, 84, 2), (1000, 8400, 400), (300_000, 8400, 80)] {
        if let Some(cap) = pair_capacity(m, a, nc) {
            assert!(cap >= 1 && 2 * (1 + 3 * cap) <= (4 + nc) * a);
        }
    }
}

#[test]
fn validate_matches_serial_cpu_and_gpu() {
    use crate::fusion::ScoreRule;
    const CASES: [(BoxFusion, ScoreRule); 5] = [
        (BoxFusion::None, ScoreRule::None),
        (BoxFusion::Dfl, ScoreRule::None),
        (BoxFusion::Dfl, ScoreRule::DflRepulse),
        (BoxFusion::Sebf, ScoreRule::DflLoop),
        (BoxFusion::Sebf, ScoreRule::DflRank),
    ];
    let (model, ds) = untrained(Device::Cpu);
    for (fusion, score) in CASES {
        check_against_serial(&model, &ds, 0.0, fusion, score);
    }

    let Some(device) = gpu() else { return };
    let (mut gmodel, gds) = untrained(device);
    let conf = NmsConfig::val().conf;
    for (fusion, score) in CASES {
        assert_eq!(check_against_serial(&gmodel, &gds, 0.0, fusion, score), 0);
        assert_eq!(check_against_serial(&gmodel, &gds, conf, fusion, score), 10);
    }
    if folo_core::backend::computes_f16(device) {
        gmodel.to_dtype(DType::F16).unwrap();
        for (fusion, score) in [CASES[0], CASES[2]] {
            assert_eq!(check_against_serial(&gmodel, &gds, conf, fusion, score), 10);
        }
    }
}

#[test]
fn device_pairs_match_full_rows_nms() {
    let Some(device) = gpu() else { return };
    let (b, nc, a, conf) = (3usize, 5usize, 700usize, 0.25f32);
    let mut rng = folo_data::Rng::new(11);
    let mut host = vec![0f32; b * (4 + nc) * a];
    for i in 0..b {
        for j in 0..a {
            let at = |r: usize| (i * (4 + nc) + r) * a + j;
            let (x, y, w, h) =
                (rng.uniform(0., 60.), rng.uniform(0., 60.), rng.uniform(1., 30.), rng.uniform(1., 30.));
            (host[at(0)], host[at(1)], host[at(2)], host[at(3)]) = (x, y, x + w, y + h);
            for c in 0..nc {
                host[at(4 + c)] = match (j + c) % 23 {
                    0 => conf,
                    1 => f32::NAN,
                    2 => f32::from_bits(conf.to_bits() + 1),
                    _ => rng.uniform(0., 1.),
                };
            }
        }
    }
    for j in 0..a {
        if j % 9 != 0 {
            for c in 0..nc {
                host[(4 + nc + 4 + c) * a + j] = 0.0;
            }
        }
    }
    let decoded = Tensor::from_vec(host.clone(), [b, 4 + nc, a]).unwrap().to_device(device).unwrap();
    let rows_of = |i: usize| -> Vec<f32> {
        let h = host.as_slice();
        (0..a).flat_map(|j| (0..4 + nc).map(move |r| h[(i * (4 + nc) + r) * a + j])).collect()
    };
    let nms = NmsConfig { conf, max_det: 40, max_candidates: 900, ..NmsConfig::val() };
    let dfl = NmsConfig { fusion: BoxFusion::Dfl, fusion_iou: 0.5, ..nms.clone() };
    let consensus = NmsConfig { score: crate::fusion::ScoreRule::Consensus, ..nms.clone() };
    let prec: Vec<Vec<[f32; 4]>> =
        (0..b).map(|_| (0..a).map(|_| std::array::from_fn(|_| rng.uniform(0.01, 4.0))).collect()).collect();
    let want: Vec<_> = (0..b).map(|i| crate::nms::non_max_suppression_rows(&rows_of(i), nc, &nms)).collect();
    let want_dfl: Vec<_> = (0..b)
        .map(|i| crate::nms::non_max_suppression_rows_with(&rows_of(i), Some(&prec[i]), nc, &dfl))
        .collect();
    let want_cons: Vec<_> =
        (0..b).map(|i| crate::nms::non_max_suppression_rows(&rows_of(i), nc, &consensus)).collect();
    assert!(want.iter().all(|d| !d.is_empty()) && want_cons != want);
    assert!(want_dfl.iter().zip(&want).any(|(f, w)| f.iter().zip(w).any(|(f, w)| f.bbox != w.bbox)));

    let counts: Vec<usize> = (0..b)
        .map(|i| host[(i * (4 + nc) + 4) * a..][..nc * a].iter().filter(|&&s| s > conf).count())
        .collect();
    assert!(counts[1] < 1024 && counts[0] > 1024 && counts[2] > 1024);
    let (most, boxes) = (AtomicUsize::new(0), decoded.narrow(1, 0, 4).unwrap());
    let (empty_aux, dfl_aux) = (DflAux::default(), DflAux { precision: Some(prec), ..DflAux::default() });
    for (cap, served) in [(a * nc, 3), (1024, 1), (200, 0)] {
        let mut post = Post::new(Evaluator::new(nc), &most);
        let pairs = folo_gpu::detect::multi_label_candidates(&decoded, conf, cap).unwrap();
        let (words, region) = (pairs.to_vec::<u32>().unwrap(), folo_gpu::detect::candidate_region_words(cap));
        assert_eq!((0..b).map(|i| words[i * region] as usize).collect::<Vec<_>>(), counts);
        assert_eq!(post.pairs_nms(&pairs, &boxes, &decoded, cap, a, nc, &nms, &empty_aux).unwrap(), want);
        assert_eq!(post.from_pairs, served);
        assert_eq!(post.pairs_nms(&pairs, &boxes, &decoded, cap, a, nc, &dfl, &dfl_aux).unwrap(), want_dfl);
        assert_eq!(
            post.pairs_nms(&pairs, &boxes, &decoded, cap, a, nc, &consensus, &empty_aux).unwrap(),
            want_cons
        );
    }
    assert_eq!(most.load(Ordering::Relaxed), *counts.iter().max().unwrap());
}

#[test]
fn validate_v2_respects_iou_alpha_and_nms_kind() {
    use crate::model::v2::FoloV2Config;
    let cfg = SyntheticConfig {
        images: 4,
        classes: vec!["circle".into(), "square".into()],
        imgsz: 64,
        seed: 9,
        val_fraction: 0.0,
        ..SyntheticConfig::default()
    };
    let ds: Arc<dyn Dataset> = Arc::new(SyntheticDataset::new(cfg, Split::Train).unwrap());
    let mut v2_cfg = FoloV2Config::new("n", 2).unwrap();
    v2_cfg.iou_head = true;
    let model = FoloV2Model::new(v2_cfg).unwrap();
    model.eval();
    {
        let _g = folo_core::no_grad();
        for lv in &model.head.levels {
            if let Some(iou_out) = &lv.box_branch.iou_out
                && let Some(bias) = &iou_out.bias
            {
                bias.copy_from(&Tensor::from_vec(vec![4.0f32], [1]).unwrap()).unwrap();
            }
        }
    }
    let run = |alpha: f32, kind: crate::nms::NmsKind| {
        let mut vc = ValConfig { samples: 0, keep_detections: true, workers: 0, ..ValConfig::new(64, 2) }
            .with_iou_alpha(alpha)
            .with_nms_kind(kind);
        vc.nms.conf = 0.0;
        vc.nms.max_det = 5;
        validate_v2(&model, ds.clone(), &vc).unwrap()
    };
    let r0 = run(0.0, crate::nms::NmsKind::Standard);
    let r5 = run(0.5, crate::nms::NmsKind::Diou);
    let r9 = run(0.9, crate::nms::NmsKind::SoftLinear);
    let top = |r: &ValResult| r.detections[0].1[0].score;
    assert!(
        top(&r0) < top(&r5) && top(&r5) < top(&r9),
        "expected iou_alpha ordering: a0={} a0.5={} a0.9={}",
        top(&r0),
        top(&r5),
        top(&r9)
    );
    assert!(validate_v2(&model, ds, &ValConfig::new(64, 2).with_iou_alpha(1.0)).is_err());
}

#[test]
fn paired_validation_preserves_image_order_and_handles_a_short_final_batch() {
    for device in std::iter::once(Device::Cpu).chain(gpu()) {
        check_paired_loader_order(device);
    }
}

fn check_paired_loader_order(device: Device) {
    let (model, ds) = untrained(device);
    let model = Detector::from(model);
    let mut cfg = ValConfig {
        samples: ds.len(),
        sample_conf: 0.,
        keep_detections: true,
        workers: 1,
        ..ValConfig::new(64, 4)
    };
    cfg.nms.max_det = 12;
    cfg.nms.conf = 0.;
    cfg.nms.fusion = BoxFusion::Sebf;
    cfg.nms.score = crate::fusion::ScoreRule::DflRank;
    let result = validate_paired_detector(&model, ds.clone(), &cfg, 96).unwrap();
    for workers in [0, 3] {
        cfg.workers = workers;
        let other = validate_paired_detector(&model, ds.clone(), &cfg, 96).unwrap();
        assert_eq!(result.detections, other.detections);
    }
    assert_eq!(result.report.num_images, ds.len() as u64);
    assert_eq!(result.detections.len(), ds.len());
    assert_eq!(result.samples.len(), ds.len());
    for (i, (sample, (index, dets))) in result.samples.iter().zip(result.detections).enumerate() {
        assert_eq!((sample.index, index), (i, i));
        assert!(!dets.is_empty() && dets.len() <= 12);
        assert_eq!(sample.pred, dets);
    }
}

#[test]
fn pyramid_validation_preserves_image_order_and_short_batches() {
    let (model, ds) = untrained(Device::Cpu);
    let model = Detector::from(model);
    let mut cfg = ValConfig {
        samples: ds.len(),
        sample_conf: 0.,
        keep_detections: true,
        workers: 0,
        ..ValConfig::new(128, 4)
    };
    cfg.nms.max_det = 12;
    cfg.nms.conf = 0.;
    cfg.nms.fusion = BoxFusion::Sebf;
    cfg.nms.score = crate::fusion::ScoreRule::DflRank;
    let sides = [64, 96, 64, 96];
    let result = validate_pyramid_detector(&model, ds.clone(), &cfg, sides).unwrap();
    cfg.workers = 3;
    let other = validate_pyramid_detector(&model, ds.clone(), &cfg, sides).unwrap();
    assert_eq!(other.detections, result.detections);
    assert_eq!(result.report.num_images, ds.len() as u64);
    assert_eq!(result.detections.len(), ds.len());
    assert_eq!(result.samples.len(), ds.len());
    for (i, (sample, (index, dets))) in result.samples.iter().zip(result.detections).enumerate() {
        assert_eq!((sample.index, index), (i, i));
        assert!(!dets.is_empty() && dets.len() <= 12);
        assert_eq!(sample.pred, dets);
    }
}

#[test]
fn adaptive_validation_without_confident_candidates_runs_all_views() {
    let (model, ds) = untrained(Device::Cpu);
    let model = Detector::from(model);
    let mut cfg = ValConfig { keep_detections: true, workers: 0, ..ValConfig::new(64, 4) };
    cfg.nms.conf = 0.001;
    cfg.nms.max_det = 12;
    let sides = [32, 64, 64, 96];
    let (active, count) = validate_adaptive_pyramid_detector(&model, ds.clone(), &cfg, sides).unwrap();
    assert_eq!(count, ds.len());
    cfg.workers = 2;
    let reference = validate_refined_pyramid_detector(&model, ds, &cfg, sides).unwrap();
    assert!(reference.detections.iter().any(|(_, ds)| !ds.is_empty()));
    assert_eq!(active.detections, reference.detections);
}

#[test]
fn adaptive_pair_uses_one_more_pass_on_each_untrained_image() {
    let (model, ds) = untrained(Device::Cpu);
    let model = Detector::from(model);
    let mut cfg = ValConfig { keep_detections: true, workers: 0, ..ValConfig::new(64, 3) };
    cfg.nms.conf = 0.001;
    cfg.nms.max_det = 12;
    let sides = [32, 64, 96, 128];
    let (a, choices) = validate_adaptive_pair_detector(&model, ds.clone(), &cfg, sides).unwrap();
    assert_eq!(choices, [0, 0, ds.len()]);
    cfg.workers = 2;
    cfg.batch = 1;
    let (b, singles) = validate_adaptive_pair_detector(&model, ds, &cfg, sides).unwrap();
    assert_eq!(choices, singles);
    assert!(a.detections.iter().any(|(_, ds)| !ds.is_empty()));
    assert_eq!(a.detections, b.detections);
}

#[test]
fn v2_iou_head_gpu_validation_uses_pairs_and_matches_serial() {
    let Some(dev) = gpu() else { return };
    let cfg = SyntheticConfig {
        images: 6,
        classes: vec!["circle".into(), "square".into()],
        imgsz: 64,
        seed: 2316,
        val_fraction: 0.0,
        grain: 12.0,
        ..SyntheticConfig::default()
    };
    let ds: Arc<dyn Dataset> = Arc::new(SyntheticDataset::new(cfg, Split::Train).unwrap());
    let v2_cfg = crate::model::v2::FoloV2Config::new("n", 2)
        .unwrap()
        .with_plus(true)
        .with_iou_head(true)
        .with_fdr_loops(1)
        .with_mhc_neck(true);
    let mut gpu_model = FoloV2Model::with_rng(v2_cfg, &mut folo_core::rng::Rng::seed(2316)).unwrap();
    // Give each class distinct head biases so GPU/CPU score ties cannot flip NMS sort order, and
    // raise P5 so its 4 anchors (8 pairs <= pair_capacity) survive conf = 0.08 with non-empty
    // detections on Outputs::Pairs, while P3+P4 (~0.05..0.07) still overflow at conf = 0.001.
    for (lvl, vals) in [(0, [-4.65f32, -5.25]), (1, [-4.55, -5.15]), (2, [0.5, -0.5])] {
        if let Some(bias) = &gpu_model.head.levels[lvl].cls_branch.out.bias {
            let _g = folo_core::no_grad();
            bias.copy_from(&folo_core::Tensor::from_slice(&vals, [2]).unwrap()).unwrap();
        }
    }
    gpu_model.to_device(dev).unwrap();
    gpu_model.fuse().unwrap();
    gpu_model.eval();

    let mut vc = ValConfig { samples: 0, keep_detections: true, workers: 0, ..ValConfig::new(64, 3) };
    vc.nms.iou = 0.78;
    vc.nms.fusion = BoxFusion::W2;
    let dtype = gpu_model.dtype();
    for (conf, want_pairs) in [(0.08f32, 6usize), (0.001f32, 0usize)] {
        vc.nms.conf = conf;
        let (gpu_res, gpu_pairs) = validate_counted_inner(ValModel::V2(&gpu_model), ds.clone(), &vc).unwrap();
        assert_eq!(gpu_pairs, want_pairs, "conf={conf}: expected {want_pairs} Outputs::Pairs images");

        let loader = DataLoader::new(
            ds.clone(),
            LoaderConfig { workers: 0, u8_images: true, ..LoaderConfig::val(3, 64) },
        )
        .unwrap();
        let mut expected = Vec::new();
        for batch in loader.epoch(0) {
            let mut batch = batch.unwrap();
            let x = batch_tensor(&mut batch, dev, dtype).unwrap();
            let out = {
                let _g = folo_core::no_grad();
                gpu_model.forward(&x).unwrap()
            };
            let head = out.clone().into_head_output();
            let aux = head.dfl_aux_outputs(&vc.nms).unwrap().download().unwrap();
            let decoded = out.decode_images(vc.iou_alpha).unwrap();
            for (i, meta) in batch.meta.iter().enumerate() {
                let (boxes, scores) = &decoded[i];
                let mut dets = crate::nms::postprocess_with_inputs(
                    boxes,
                    scores,
                    aux.inputs(i),
                    head.num_classes,
                    &vc.nms,
                    head.mode,
                );
                for d in &mut dets {
                    d.bbox = unmap_box(meta, &d.bbox);
                }
                expected.push((meta.index, dets));
            }
        }
        assert_eq!(gpu_res.detections.len(), expected.len());
        assert!(
            gpu_res.detections.iter().any(|(_, d)| !d.is_empty()),
            "conf={conf}: expected at least one non-empty detection"
        );
        for ((gi, gd), (ei, ed)) in gpu_res.detections.iter().zip(&expected) {
            assert_eq!(gi, ei);
            assert_eq!(gd.len(), ed.len(), "conf={conf} image {gi}: len mismatch");
            for (idx, (a, b)) in gd.iter().zip(ed).enumerate() {
                assert_eq!(a.class, b.class, "conf={conf} image {gi} det {idx}: gpu={a:?} cpu={b:?}");
                assert!((a.score - b.score).abs() < 1e-5, "score {} vs {}", a.score, b.score);
                for (ca, cb) in [
                    (a.bbox.x1, b.bbox.x1),
                    (a.bbox.y1, b.bbox.y1),
                    (a.bbox.x2, b.bbox.x2),
                    (a.bbox.y2, b.bbox.y2),
                ] {
                    assert!(
                        (ca - cb).abs() < 1e-4,
                        "conf={conf} image {gi}: bbox {:?} vs {:?}",
                        a.bbox,
                        b.bbox
                    );
                }
            }
        }
    }
}

#[test]
fn pairs_overflow_device_iou_matches_serial_bit_exact() {
    let Some(dev) = gpu() else { return };
    let cfg = SyntheticConfig {
        images: 6,
        classes: vec!["circle".into(), "square".into()],
        imgsz: 64,
        seed: 2316,
        val_fraction: 0.0,
        grain: 12.0,
        ..SyntheticConfig::default()
    };
    let ds: Arc<dyn Dataset> = Arc::new(SyntheticDataset::new(cfg, Split::Train).unwrap());
    let v2_cfg = crate::model::v2::FoloV2Config::new("n", 2)
        .unwrap()
        .with_plus(true)
        .with_iou_head(true)
        .with_fdr_loops(1)
        .with_mhc_neck(true);
    let mut model = FoloV2Model::with_rng(v2_cfg, &mut folo_core::rng::Rng::seed(2316)).unwrap();
    for (lvl, vals) in [(0, [-4.65f32, -5.25]), (1, [-4.55, -5.15]), (2, [0.5, -0.5])] {
        if let Some(bias) = &model.head.levels[lvl].cls_branch.out.bias {
            let _g = folo_core::no_grad();
            bias.copy_from(&folo_core::Tensor::from_slice(&vals, [2]).unwrap()).unwrap();
        }
    }
    model.to_device(dev).unwrap();
    model.fuse().unwrap();
    model.eval();

    let mut vc = ValConfig { samples: 0, keep_detections: true, workers: 0, ..ValConfig::new(64, 3) };
    vc.nms.conf = 0.001;
    vc.nms.iou = 0.78;
    vc.nms.fusion = BoxFusion::W2;
    let loader =
        DataLoader::new(ds, LoaderConfig { workers: 0, u8_images: true, ..LoaderConfig::val(3, 64) })
            .unwrap();
    let dtype = model.dtype();
    for batch in loader.epoch(0) {
        let mut batch = batch.unwrap();
        let x = batch_tensor(&mut batch, dev, dtype).unwrap();
        let out = {
            let _g = folo_core::no_grad();
            model.forward(&x).unwrap()
        };
        let head = out.clone().into_head_output();
        let iou_raw = out.iou_raw.as_ref().expect("iou_raw");
        let (nc, a) = (head.num_classes, head.num_anchors());
        let cap = pair_capacity(0, a, nc).expect("initial pair capacity");
        let aux = head.dfl_aux_outputs(&vc.nms).unwrap().download().unwrap();

        // Force every batch through Outputs::Pairs with cap=83 so every image (including image 5)
        // deterministically overflows and executes the PairsOverflow::DeviceIou fallback.
        let decoded_ca = {
            let _g = folo_core::no_grad();
            head.decoded_on_device().unwrap().transpose(1, 2).unwrap()
        };
        assert!(decoded_ca.is_contiguous(), "decoded_on_device().transpose(1, 2) must be contiguous");
        let conf_guard =
            iou_pairs_conf_guard(&vc.nms, vc.iou_alpha, head.mode, dev).expect("conf=0.001 uses pairs");
        let pairs =
            folo_gpu::detect::multi_label_candidates_iou(&decoded_ca, iou_raw, conf_guard, cap).unwrap();
        let boxes = decoded_ca.narrow(1, 0, 4).unwrap();
        let overflow = PairsOverflow::DeviceIou {
            decoded: decoded_ca,
            iou_raw: iou_raw.clone(),
            iou_alpha: vc.iou_alpha,
        };
        let most = AtomicUsize::new(0);
        let mut post = Post::new(Evaluator::new(nc), &most);
        let got = post.pairs_nms_with_overflow(&pairs, &boxes, &overflow, cap, a, nc, &vc.nms, &aux).unwrap();
        assert_eq!(post.from_pairs, 0, "expected all images in batch to overflow cap={cap}");

        let ref_decoded = out.decode_images(vc.iou_alpha).unwrap();
        for (i, meta) in batch.meta.iter().enumerate() {
            let (ref_boxes, ref_scores) = &ref_decoded[i];
            let want = crate::nms::postprocess_with_inputs(
                ref_boxes,
                ref_scores,
                aux.inputs(i),
                nc,
                &vc.nms,
                head.mode,
            );
            assert_eq!(
                got[i], want,
                "image {}: Outputs::Pairs IoU overflow fallback must match serial decode bit-exact",
                meta.index
            );
        }
    }
}

#[test]
fn iou_pairs_and_device_iou_agree_bit_exact_at_conf_boundary() {
    let Some(dev) = gpu() else { return };
    let (_, ds) = untrained(Device::Cpu);
    let (a, nc, conf, alpha) = (84usize, 2usize, 0.25f32, DEFAULT_IOU_FUSION_ALPHA);
    let sigm = |z: f32| if z >= 0.0 { 1.0 / (1.0 + (-z).exp()) } else { z.exp() / (1.0 + z.exp()) };
    let mut cfg = ValConfig { samples: 0, keep_detections: true, workers: 0, ..ValConfig::new(64, 1) };
    cfg.nms.conf = conf;
    cfg.iou_alpha = alpha;

    let dtypes =
        if folo_core::backend::computes_f16(dev) { vec![DType::F32, DType::F16] } else { vec![DType::F32] };
    for dt in dtypes {
        // Sparse 84-anchor, 2-class IoU-head image (~10 candidates << cap=83) with scores engineered right
        // at the strict `conf` cutoff (exact, +/-1 ULP, +/-2 ULP) plus NaN cls and NaN iou_z guards.
        let mut dec = vec![0.0f32; a * (4 + nc)];
        let mut iou = vec![-12.0f32; a];
        for j in 0..a {
            let r = j * (4 + nc);
            dec[r] = (j % 8) as f32 * 6.0;
            dec[r + 1] = (j / 8) as f32 * 5.0;
            dec[r + 2] = dec[r] + 4.0;
            dec[r + 3] = dec[r + 1] + 4.0;
        }
        let boundary_z = [-2.7f32, -0.9, 0.3, 1.7, -4.3, 3.1, -1.5, 0.8];
        for (k, &z_raw) in boundary_z.iter().enumerate() {
            let z = if dt == DType::F16 {
                Tensor::scalar(z_raw)
                    .to_dtype(DType::F16)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .item::<f32>()
                    .unwrap()
            } else {
                z_raw
            };
            let p_iou = sigm(z);
            let cls_exact = (conf * conf) / p_iou;
            let cls_at = match k % 5 {
                0 => cls_exact,
                1 => cls_exact.next_up(),
                2 => cls_exact.next_down(),
                3 => cls_exact.next_up().next_up(),
                _ => cls_exact.next_down().next_down(),
            };
            let an = 2 + k * 4;
            iou[an] = z;
            dec[an * (4 + nc) + 4] = cls_at.clamp(0.0, 1.0);
            dec[an * (4 + nc) + 5] = (cls_exact * 1.15).clamp(0.0, 1.0);
        }
        // Explicitly place NaN, +Inf, and -Inf IoU logit / class score guards.
        iou[60] = 2.0;
        dec[60 * (4 + nc) + 4] = f32::NAN;
        dec[60 * (4 + nc) + 5] = 0.9;
        iou[61] = f32::NAN;
        dec[61 * (4 + nc) + 4] = 0.95;
        iou[62] = f32::INFINITY;
        dec[62 * (4 + nc) + 4] = 0.9;
        iou[63] = f32::NEG_INFINITY;
        dec[63 * (4 + nc) + 4] = 0.95;

        let dec_gpu = Tensor::from_vec(dec.clone(), [1, a, 4 + nc]).unwrap().to_device(dev).unwrap();
        let dec_ca = dec_gpu.transpose(1, 2).unwrap().contiguous().unwrap();
        let iou_cpu = Tensor::from_vec(iou.clone(), [1, 1, a]).unwrap();
        let iou_gpu = if dt == DType::F16 {
            iou_cpu.to_dtype(DType::F16).unwrap().to_device(dev).unwrap()
        } else {
            iou_cpu.to_device(dev).unwrap()
        };
        let meta =
            vec![folo_data::ImageMeta { index: 0, orig_size: [64, 64], ratio: [1.0, 1.0], pad: [0.0, 0.0] }];

        // Reference: serial CPU decode + fuse_cls_iou_scores + postprocess_with_inputs.
        let mut ref_imgs = crate::model::HeadOutput::split_decoded(&dec, a, nc);
        crate::model::v2::fuse_cls_iou_scores(&mut ref_imgs[0].1, &iou, nc, alpha);
        let serial_dets = crate::nms::postprocess_with_inputs(
            &ref_imgs[0].0,
            &ref_imgs[0].1,
            crate::nms::DflInputs::default(),
            nc,
            &cfg.nms,
            HeadMode::O2m,
        );
        assert!(!serial_dets.is_empty(), "{dt:?}: expected non-empty boundary detections");

        // Schedule A (`most = 0` -> `cap = 83` -> non-overflow `Outputs::Pairs` with `from_pairs == 1`).
        let cap = pair_capacity(0, a, nc).expect("most=0 fits pair_capacity");
        let conf_guard =
            iou_pairs_conf_guard(&cfg.nms, cfg.iou_alpha, HeadMode::O2m, dev).expect("conf=0.25 uses pairs");
        let pairs = folo_gpu::detect::multi_label_candidates_iou(&dec_ca, &iou_gpu, conf_guard, cap).unwrap();
        let boxes = dec_ca.narrow(1, 0, 4).unwrap();
        let most_zero = AtomicUsize::new(0);
        let mut post_pairs = Post::new(Evaluator::new(nc), &most_zero);
        post_pairs
            .add(
                Decoded {
                    images: Outputs::Pairs {
                        pairs,
                        boxes,
                        overflow: PairsOverflow::DeviceIou {
                            decoded: dec_ca,
                            iou_raw: iou_gpu.clone(),
                            iou_alpha: alpha,
                        },
                        cap,
                        anchors: a,
                    },
                    edge_pixels: None,
                    aux: DflAuxOutputs::Host(DflAux::default()),
                    nc,
                    mode: HeadMode::O2m,
                    truths: vec![Vec::new()],
                    meta: meta.clone(),
                    mirrored_width: None,
                },
                &*ds,
                &cfg,
            )
            .unwrap();
        assert_eq!(post_pairs.from_pairs, 1, "{dt:?}: sparse image must stay on Outputs::Pairs");

        // Schedule B (`most = 100` -> `pair_capacity == None` -> `Outputs::DeviceIou` with `from_pairs == 0`).
        assert_eq!(pair_capacity(100, a, nc), None);
        let most_high = AtomicUsize::new(100);
        let mut post_dev = Post::new(Evaluator::new(nc), &most_high);
        post_dev
            .add(
                Decoded {
                    images: Outputs::DeviceIou { decoded: dec_gpu, iou_raw: iou_gpu, anchors: a },
                    edge_pixels: None,
                    aux: DflAuxOutputs::Host(DflAux::default()),
                    nc,
                    mode: HeadMode::O2m,
                    truths: vec![Vec::new()],
                    meta,
                    mirrored_width: None,
                },
                &*ds,
                &cfg,
            )
            .unwrap();
        assert_eq!(post_dev.from_pairs, 0);

        assert_eq!(
            post_pairs.kept[0].1, post_dev.kept[0].1,
            "{dt:?}: Outputs::Pairs and Outputs::DeviceIou must match bit-exact at conf cutoff"
        );
        assert_eq!(
            post_pairs.kept[0].1, serial_dets,
            "{dt:?}: Outputs::Pairs must match serial CPU fuse_cls_iou_scores bit-exact"
        );
    }
}

#[test]
fn iou_pairs_subnormal_floor_falls_back_to_device_iou_bit_exact() {
    let Some(dev) = gpu() else { return };
    let (_, ds) = untrained(Device::Cpu);
    let (a, nc, alpha) = (84usize, 2usize, DEFAULT_IOU_FUSION_ALPHA);
    let tiny_conf = f32::MIN_POSITIVE.sqrt().next_up();
    let mut cfg = ValConfig { samples: 0, keep_detections: true, workers: 0, ..ValConfig::new(64, 1) };
    cfg.nms.conf = tiny_conf;
    cfg.iou_alpha = alpha;

    // Below `conf_guard^2 >= 4 * f32::MIN_POSITIVE`, GPU IoU compaction must fall back to dense DeviceIou
    // so FTZ subnormal flush on `p_iou` cannot drop a true CPU candidate (`iou_raw = 0xc2aeac4f`, `cls = 1.0`).
    assert_eq!(iou_pairs_conf_guard(&cfg.nms, alpha, HeadMode::O2m, dev), None);

    let mut dec = vec![0.0f32; a * (4 + nc)];
    let mut iou = vec![-120.0f32; a];
    for j in 0..a {
        let r = j * (4 + nc);
        dec[r] = 4.0;
        dec[r + 1] = 4.0;
        dec[r + 2] = 20.0;
        dec[r + 3] = 20.0;
    }
    iou[5] = f32::from_bits(0xc2aeac4f);
    dec[5 * (4 + nc) + 4] = 1.0;

    let mut ref_imgs = crate::model::HeadOutput::split_decoded(&dec, a, nc);
    crate::model::v2::fuse_cls_iou_scores(&mut ref_imgs[0].1, &iou, nc, alpha);
    let serial_dets = crate::nms::postprocess_with_inputs(
        &ref_imgs[0].0,
        &ref_imgs[0].1,
        crate::nms::DflInputs::default(),
        nc,
        &cfg.nms,
        HeadMode::O2m,
    );
    assert_eq!(serial_dets.len(), 1, "CPU reference must keep the 0xc2aeac4f anchor above tiny_conf");

    let dec_gpu = Tensor::from_vec(dec, [1, a, 4 + nc]).unwrap().to_device(dev).unwrap();
    let iou_gpu = Tensor::from_vec(iou, [1, 1, a]).unwrap().to_device(dev).unwrap();
    let most = AtomicUsize::new(0);
    let mut post = Post::new(Evaluator::new(nc), &most);
    post.add(
        Decoded {
            images: Outputs::DeviceIou { decoded: dec_gpu, iou_raw: iou_gpu, anchors: a },
            edge_pixels: None,
            aux: DflAuxOutputs::Host(DflAux::default()),
            nc,
            mode: HeadMode::O2m,
            truths: vec![Vec::new()],
            meta: vec![folo_data::ImageMeta {
                index: 0,
                orig_size: [64, 64],
                ratio: [1.0, 1.0],
                pad: [0.0, 0.0],
            }],
            mirrored_width: None,
        },
        &*ds,
        &cfg,
    )
    .unwrap();
    assert_eq!(post.from_pairs, 0);
    assert_eq!(post.kept[0].1, serial_dets);

    // End-to-end GPU validate_counted_inner at `tiny_conf` must also take DeviceIou (`from_pairs == 0`).
    let v2_cfg = crate::model::v2::FoloV2Config::new("n", 2).unwrap().with_iou_head(true);
    let mut model = FoloV2Model::with_rng(v2_cfg, &mut folo_core::rng::Rng::seed(2317)).unwrap();
    model.to_device(dev).unwrap();
    model.eval();
    let ds_small: Arc<dyn Dataset> = Arc::new(
        SyntheticDataset::new(
            SyntheticConfig {
                images: 2,
                classes: vec!["circle".into(), "square".into()],
                imgsz: 64,
                seed: 2317,
                val_fraction: 0.0,
                ..SyntheticConfig::default()
            },
            Split::Train,
        )
        .unwrap(),
    );
    let (_, from_pairs) = validate_counted_inner(ValModel::V2(&model), ds_small, &cfg).unwrap();
    assert_eq!(from_pairs, 0, "tiny_conf below FTZ floor must stay on Outputs::DeviceIou");
}
