use super::*;
use crate::test_util::{assert_dets_close, set_v2_iou_bias, test_gpu as gpu, tiny_synth_dataset};
use folo_data::Split;
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_nn::io::ModelConfig;

fn dataset_n(images: usize, seed: u64) -> Arc<dyn Dataset> {
    tiny_synth_dataset(images, &["circle", "square"], 64, seed)
}

fn untrained(device: Device) -> (FoloModel, Arc<dyn Dataset>) {
    let ds = dataset_n(10, 5);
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
            let unmap = |b: &Xyxy| unmap_box(meta, b);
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

fn make_decoded(
    images: Outputs,
    edge_pixels: Option<([usize; 2], Vec<u8>)>,
    nc: usize,
    truths: Vec<Vec<Truth>>,
    meta: folo_data::ImageMeta,
) -> Decoded {
    Decoded {
        images,
        edge_pixels,
        aux: DflAuxOutputs::Host(DflAux::default()),
        nc,
        mode: HeadMode::O2m,
        truths,
        meta: vec![meta],
        mirrored_width: None,
    }
}

fn val_cfg(imgsz: u32, batch: usize, workers: usize, conf: f32, max_det: Option<usize>) -> ValConfig {
    let mut cfg = ValConfig { samples: 0, keep_detections: true, workers, ..ValConfig::new(imgsz, batch) };
    cfg.nms.conf = conf;
    if let Some(m) = max_det {
        cfg.nms.max_det = m;
    }
    cfg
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
    let dec = make_decoded(
        Outputs::Host(vec![(vec![b], vec![0.75])]),
        Some(([64, 64], pixels)),
        1,
        vec![vec![Truth { bbox: expected[0].bbox, class: 0 }]],
        meta,
    );
    post.add(dec, &*ds, &cfg).unwrap();
    expected[0].bbox = unmap_box(&meta, &expected[0].bbox);
    assert_eq!(
        (post.samples[0].pred.as_slice(), post.kept[0].1.as_slice(), post.ev.compute().map50_95),
        (&expected[..], &expected[..], 1.)
    );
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
    let dec = make_decoded(
        Outputs::Host(vec![(vec![Xyxy::new(0., 60., 100., 200.)], vec![0.9])]),
        None,
        1,
        vec![vec![Truth { bbox: Xyxy::new(0., 80., 100., 200.), class: 0 }]],
        meta,
    );
    post.add(dec, &*ds, &ValConfig { samples: 0, ..ValConfig::new(640, 1) }).unwrap();
    assert_eq!(post.ev.compute().map50_95, 1.0);

    for (conf, iou, fusion_iou) in
        [(f32::NAN, 0.7, 0.75), (0.001, 1.5, 0.75), (0.001, 0.7, f32::NAN), (0.001, 0.7, 1.5)]
    {
        let mut vc = ValConfig::new(64, 4);
        (vc.nms.fusion, vc.nms.conf, vc.nms.iou, vc.nms.fusion_iou) = (BoxFusion::Dfl, conf, iou, fusion_iou);
        assert!(matches!(validate(&model, ds.clone(), &vc), Err(Error::Config(_))));
    }
    use crate::nms::NmsKind;
    let bad_cfg = |vc: ValConfig| assert!(matches!(check_config(&model, 2, &vc), Err(Error::Config(_))));
    for bad in [0.0f32, -0.5, f32::NAN, f32::INFINITY] {
        for kind in [NmsKind::SoftGaussian { sigma: bad }, NmsKind::MatrixGaussian { sigma: bad }] {
            bad_cfg(ValConfig::new(64, 2).with_nms_kind(kind));
        }
    }
    for kind in [NmsKind::SoftLinear, NmsKind::MatrixLinear] {
        let mut vc = ValConfig::new(64, 2).with_nms_kind(kind);
        vc.nms.score = crate::fusion::ScoreRule::Elc;
        bad_cfg(vc.clone());
        (vc.nms.score, vc.nms.fusion) = (crate::fusion::ScoreRule::None, BoxFusion::Sebf);
        bad_cfg(vc);
    }
    for bad in [-0.1f32, 1.1, f32::NAN, f32::INFINITY] {
        bad_cfg(ValConfig::new(64, 2).with_iou_alpha(bad));
    }
    let vc_b = ValConfig::new(64, 2).with_iou_alpha(0.25).with_nms_kind(NmsKind::Diou);
    assert_eq!((vc_b.iou_alpha, vc_b.nms.nms_kind), (0.25, NmsKind::Diou));

    for ((m, a, nc), want) in [
        ((0, 8400, 80), Some(MIN_PAIRS)),
        ((20_000, 8400, 80), Some(25 * 1024)),
        ((94_000, 8400, 80), Some(117_599)),
        ((94_100, 8400, 80), None),
        ((8400 * 400, 8400, 400), None),
        ((0, 84, 2), Some(83)),
        ((0, 1, 1), None),
    ] {
        assert_eq!(pair_capacity(m, a, nc), want);
    }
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

    let conf = NmsConfig::val().conf;
    check_against_serial(&model, &ds, conf, BoxFusion::Sebf, ScoreRule::DflRank);

    // Make P3 survive and P4/P5 fall below the floor, independent of the random features.
    for (i, level) in model.head.levels.iter().enumerate() {
        let cls = &level.cls_branch.out;
        folo_nn::init::constant_(&cls.weight, 0.0).unwrap();
        folo_nn::init::constant_(cls.bias.as_ref().unwrap(), if i == 0 { 1.0 } else { -8.0 }).unwrap();
    }
    check_against_serial(&model, &ds, 0.5, BoxFusion::None, ScoreRule::None);

    let Some(device) = gpu() else { return };
    let (mut gmodel, gds) = untrained(device);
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
    let most = AtomicUsize::new(0);
    let empty_aux = || DflAuxOutputs::Host(DflAux::default());
    for (cap, served) in [(a * nc, 3), (1024, 1), (200, 0)] {
        let mut post = Post::new(Evaluator::new(nc), &most);
        let pairs = PairBatch::extract(decoded.clone(), conf, cap, None).unwrap();
        assert_eq!(
            pairs.finish::<crate::Error>(&nms, empty_aux(), |got, _| assert_eq!(got, counts)).unwrap(),
            want
        );
        let dfl_aux = DflAuxOutputs::Host(DflAux { precision: Some(prec.clone()), ..DflAux::default() });
        assert_eq!(post.pairs_nms(&pairs, &dfl, dfl_aux).unwrap(), want_dfl);
        assert_eq!(post.from_pairs, served);
        assert_eq!(post.pairs_nms(&pairs, &consensus, empty_aux()).unwrap(), want_cons);
    }
    assert_eq!(most.load(Ordering::Relaxed), *counts.iter().max().unwrap());
}

#[test]
fn validate_v2_respects_iou_alpha_and_nms_kind() {
    use crate::nms::NmsKind;
    let ds = dataset_n(4, 9);
    let model =
        FoloV2Model::new(crate::model::v2::FoloV2Config::new("n", 2).unwrap().with_iou_head(true)).unwrap();
    model.eval();
    set_v2_iou_bias(&model, 4.0);
    let top = |alpha, kind| {
        let vc = val_cfg(64, 2, 0, 0.0, Some(5)).with_iou_alpha(alpha).with_nms_kind(kind);
        validate_v2(&model, ds.clone(), &vc).unwrap().detections[0].1[0].score
    };
    let (s0, s5, s9) = (top(0.0, NmsKind::Standard), top(0.5, NmsKind::Diou), top(0.9, NmsKind::SoftLinear));
    assert!(s0 < s5 && s5 < s9, "expected iou_alpha ordering: a0={s0} a0.5={s5} a0.9={s9}");
    assert!(validate_v2(&model, ds, &ValConfig::new(64, 2).with_iou_alpha(1.0)).is_err());
}

#[test]
fn paired_validation_preserves_image_order_and_handles_a_short_final_batch() {
    for device in std::iter::once(Device::Cpu).chain(gpu()) {
        check_loader_order(device, 64, &[1, 0, 3], |m, ds, cfg| validate_paired_detector(m, ds, cfg, 96));
    }
}

fn check_loader_order(
    device: Device,
    imgsz: u32,
    workers: &[usize],
    run: impl Fn(&Detector, Arc<dyn Dataset>, &ValConfig) -> Result<ValResult>,
) {
    let (model, ds) = untrained(device);
    let model = Detector::from(model);
    let mut cfg = val_cfg(imgsz, 4, workers[0], 0., Some(12));
    (cfg.samples, cfg.sample_conf, cfg.nms.fusion, cfg.nms.score) =
        (ds.len(), 0., BoxFusion::Sebf, crate::fusion::ScoreRule::DflRank);
    let result = run(&model, ds.clone(), &cfg).unwrap();
    for &n in &workers[1..] {
        cfg.workers = n;
        assert_eq!(
            result.detections,
            run(&model, ds.clone(), &cfg).unwrap().detections,
            "{device:?} workers={n}"
        );
    }
    assert_eq!(
        (result.report.num_images, result.detections.len(), result.samples.len()),
        (ds.len() as u64, ds.len(), ds.len())
    );
    for (i, (sample, (index, dets))) in result.samples.iter().zip(result.detections).enumerate() {
        assert_eq!((sample.index, index), (i, i));
        assert!(!dets.is_empty() && dets.len() <= 12 && sample.pred == dets);
    }
}

#[test]
fn pyramid_validation_preserves_image_order_and_short_batches() {
    check_loader_order(Device::Cpu, 128, &[0, 3], |m, ds, cfg| {
        validate_pyramid_detector(m, ds, cfg, [64, 96, 64, 96])
    });
}

#[test]
fn adaptive_validation_without_confident_candidates_runs_all_views() {
    let (model, ds) = untrained(Device::Cpu);
    let model = Detector::from(model);
    let mut cfg = val_cfg(64, 4, 0, 0.001, Some(12));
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
    let mut cfg = val_cfg(64, 3, 0, 0.001, Some(12));
    let sides = [32, 64, 96, 128];
    let (a, choices) = validate_adaptive_pair_detector(&model, ds.clone(), &cfg, sides).unwrap();
    assert_eq!(choices, [0, 0, ds.len()]);
    (cfg.workers, cfg.batch) = (2, 1);
    let (b, singles) = validate_adaptive_pair_detector(&model, ds, &cfg, sides).unwrap();
    assert_eq!(choices, singles);
    assert!(a.detections.iter().any(|(_, ds)| !ds.is_empty()));
    assert_eq!(a.detections, b.detections);
}

fn iou_fixture(dev: Device) -> (FoloV2Model, Arc<dyn Dataset>, ValConfig) {
    let ds = Arc::new(
        SyntheticDataset::new(
            SyntheticConfig {
                images: 6,
                seed: 2316,
                classes: vec!["circle".into(), "square".into()],
                imgsz: 64,
                val_fraction: 0.0,
                grain: 12.0,
                ..SyntheticConfig::default()
            },
            Split::Train,
        )
        .unwrap(),
    ) as Arc<dyn Dataset>;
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

    let mut vc = val_cfg(64, 3, 0, 0.001, None);
    (vc.nms.iou, vc.nms.fusion) = (0.78, BoxFusion::W2);
    (gpu_model, ds, vc)
}

fn serial_batches(
    model: &FoloV2Model,
    ds: Arc<dyn Dataset>,
    dev: Device,
    mut check: impl FnMut(Batch, crate::model::v2::HeadOutputV2),
) {
    let loader =
        DataLoader::new(ds, LoaderConfig { workers: 0, u8_images: true, ..LoaderConfig::val(3, 64) })
            .unwrap();
    for batch in loader.epoch(0) {
        let mut batch = batch.unwrap();
        let x = batch_tensor(&mut batch, dev, model.dtype()).unwrap();
        let out = {
            let _g = folo_core::no_grad();
            model.forward(&x).unwrap()
        };
        check(batch, out);
    }
}

fn serial_postprocess_batch(
    out: &crate::model::v2::HeadOutputV2,
    aux: &DflAux,
    vc: &ValConfig,
    nc: usize,
    mode: HeadMode,
) -> Vec<Vec<Detection>> {
    out.decode_images(vc.iou_alpha)
        .unwrap()
        .into_iter()
        .enumerate()
        .map(|(i, (boxes, scores))| {
            crate::nms::postprocess_with_inputs(&boxes, &scores, aux.inputs(i), nc, &vc.nms, mode)
        })
        .collect()
}

fn make_iou_pairs(
    dec_ca: &Tensor,
    iou_raw: &Tensor,
    cfg: &ValConfig,
    mode: HeadMode,
    dev: Device,
    cap: usize,
) -> PairBatch {
    let conf_guard = iou_pairs_conf_guard(&cfg.nms, cfg.iou_alpha, mode, dev).expect("uses pairs");
    PairBatch::extract(dec_ca.clone(), conf_guard, cap, Some((iou_raw.clone(), cfg.iou_alpha))).unwrap()
}

#[test]
fn v2_iou_head_gpu_validation_uses_pairs_and_matches_serial() {
    let Some(dev) = gpu() else { return };
    let (gpu_model, ds, mut vc) = iou_fixture(dev);
    for (conf, want_pairs) in [(0.08f32, 6usize), (0.001f32, 0usize)] {
        vc.nms.conf = conf;
        let (gpu_res, gpu_pairs) = validate_counted_inner(ValModel::V2(&gpu_model), ds.clone(), &vc).unwrap();
        assert_eq!(gpu_pairs, want_pairs, "conf={conf}: expected {want_pairs} Outputs::Pairs images");
        let mut expected = Vec::new();
        serial_batches(&gpu_model, ds.clone(), dev, |batch, out| {
            let head = out.clone().into_head_output();
            let aux = head.dfl_aux_outputs(&vc.nms).unwrap().download().unwrap();
            for (meta, mut dets) in
                batch.meta.iter().zip(serial_postprocess_batch(&out, &aux, &vc, head.num_classes, head.mode))
            {
                dets.iter_mut().for_each(|d| d.bbox = unmap_box(meta, &d.bbox));
                expected.push((meta.index, dets));
            }
        });
        assert_eq!(gpu_res.detections.len(), expected.len());
        assert!(gpu_res.detections.iter().any(|(_, d)| !d.is_empty()), "conf={conf}: empty detections");
        for ((gi, gd), (ei, ed)) in gpu_res.detections.iter().zip(&expected) {
            assert_eq!(gi, ei);
            assert_dets_close(gd, ed, 1e-5, 1e-4, &format!("conf={conf} image {gi}"));
        }
    }
}

#[test]
fn pairs_overflow_device_iou_matches_serial_bit_exact() {
    let Some(dev) = gpu() else { return };
    let (model, ds, vc) = iou_fixture(dev);
    serial_batches(&model, ds, dev, |batch, out| {
        let head = out.clone().into_head_output();
        let iou_raw = out.iou_raw.as_ref().expect("iou_raw");
        let (nc, a) = (head.num_classes, head.num_anchors());
        let cap = pair_capacity(0, a, nc).expect("initial pair capacity");
        let aux = head.dfl_aux_outputs(&vc.nms).unwrap().download().unwrap();
        let decoded_ca = {
            let _g = folo_core::no_grad();
            head.decoded_on_device().unwrap().transpose(1, 2).unwrap()
        };
        assert!(decoded_ca.is_contiguous());
        let pairs = make_iou_pairs(&decoded_ca, iou_raw, &vc, head.mode, dev, cap);
        let most = AtomicUsize::new(0);
        let mut post = Post::new(Evaluator::new(nc), &most);
        let got = post.pairs_nms(&pairs, &vc.nms, head.dfl_aux_outputs(&vc.nms).unwrap()).unwrap();
        assert_eq!(post.from_pairs, 0, "expected all images in batch to overflow cap={cap}");
        for ((meta, got_i), want_i) in
            batch.meta.iter().zip(got).zip(serial_postprocess_batch(&out, &aux, &vc, nc, head.mode))
        {
            assert_eq!(got_i, want_i, "image {} IoU overflow fallback mismatch", meta.index);
        }
    });
}

fn serial_iou(dec: &[f32], iou: &[f32], cfg: &ValConfig) -> Vec<Detection> {
    let mut imgs = crate::model::HeadOutput::split_decoded(dec, iou.len(), 2);
    let (boxes, scores) = &mut imgs[0];
    crate::model::v2::fuse_cls_iou_scores(scores, iou, 2, cfg.iou_alpha);
    crate::nms::postprocess_with_inputs(boxes, scores, Default::default(), 2, &cfg.nms, HeadMode::O2m)
}

// One 64px image, no padding. Check which path served it as well as the kept detections.
fn post_iou(
    images: Outputs,
    ds: &dyn Dataset,
    cfg: &ValConfig,
    most: usize,
    expected_pairs: usize,
) -> Vec<Detection> {
    let most = AtomicUsize::new(most);
    let mut post = Post::new(Evaluator::new(2), &most);
    let meta = folo_data::ImageMeta { index: 0, orig_size: [64, 64], ratio: [1., 1.], pad: [0., 0.] };
    post.add(make_decoded(images, None, 2, vec![Vec::new()], meta), ds, cfg).unwrap();
    assert_eq!(post.from_pairs, expected_pairs, "conf={}", cfg.nms.conf);
    post.kept.remove(0).1
}
fn make_iou_dec_buf(
    a: usize,
    nc: usize,
    init_iou: f32,
    mut box_of: impl FnMut(usize) -> [f32; 4],
) -> (Vec<f32>, Vec<f32>) {
    let (mut dec, iou) = (vec![0.0f32; a * (4 + nc)], vec![init_iou; a]);
    for j in 0..a {
        dec[j * (4 + nc)..j * (4 + nc) + 4].copy_from_slice(&box_of(j));
    }
    (dec, iou)
}

#[test]
fn iou_pairs_and_device_iou_agree_bit_exact_at_conf_boundary() {
    let Some(dev) = gpu() else { return };
    let (_, ds) = untrained(Device::Cpu);
    let (a, nc, conf, alpha) = (84usize, 2usize, 0.25f32, DEFAULT_IOU_FUSION_ALPHA);
    let sigm = |z: f32| if z >= 0.0 { 1.0 / (1.0 + (-z).exp()) } else { z.exp() / (1.0 + z.exp()) };
    let cfg = val_cfg(64, 1, 0, conf, None).with_iou_alpha(alpha);
    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };
    for &dt in dtypes {
        // Sparse 84-anchor, 2-class IoU-head image (~10 candidates << cap=83) with scores engineered right
        // at the strict `conf` cutoff (exact, +/-1 ULP, +/-2 ULP) plus NaN cls and NaN iou_z guards.
        let (mut dec, mut iou) = make_iou_dec_buf(a, nc, -12.0, |j| {
            let (x, y) = ((j % 8) as f32 * 6.0, (j / 8) as f32 * 5.0);
            [x, y, x + 4.0, y + 4.0]
        });
        for (k, &z_raw) in [-2.7f32, -0.9, 0.3, 1.7, -4.3, 3.1, -1.5, 0.8].iter().enumerate() {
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
            let cls_exact = (conf * conf) / sigm(z);
            let cls_at = match k % 5 {
                0 => cls_exact,
                1 => cls_exact.next_up(),
                2 => cls_exact.next_down(),
                3 => cls_exact.next_up().next_up(),
                _ => cls_exact.next_down().next_down(),
            };
            let an = 2 + k * 4;
            iou[an] = z;
            (dec[an * (4 + nc) + 4], dec[an * (4 + nc) + 5]) =
                (cls_at.clamp(0.0, 1.0), (cls_exact * 1.15).clamp(0.0, 1.0));
        }
        // Explicitly place NaN, +Inf, and -Inf IoU logit / class score guards.
        for (an, iz, c0, c1) in [
            (60, 2.0, f32::NAN, Some(0.9)),
            (61, f32::NAN, 0.95, None),
            (62, f32::INFINITY, 0.9, None),
            (63, f32::NEG_INFINITY, 0.95, None),
        ] {
            iou[an] = iz;
            dec[an * (4 + nc) + 4] = c0;
            if let Some(v) = c1 {
                dec[an * (4 + nc) + 5] = v;
            }
        }
        let dec_gpu = Tensor::from_vec(dec.clone(), [1, a, 4 + nc]).unwrap().to_device(dev).unwrap();
        let dec_ca = dec_gpu.transpose(1, 2).unwrap().contiguous().unwrap();
        let iou_cpu = Tensor::from_vec(iou.clone(), [1, 1, a]).unwrap();
        let iou_gpu = if dt == DType::F16 { iou_cpu.to_dtype(DType::F16).unwrap() } else { iou_cpu }
            .to_device(dev)
            .unwrap();
        let serial_dets = serial_iou(&dec, &iou, &cfg);
        assert!(!serial_dets.is_empty(), "{dt:?}: expected non-empty boundary detections");

        let cap = pair_capacity(0, a, nc).expect("most=0 fits pair_capacity");
        let pairs = make_iou_pairs(&dec_ca, &iou_gpu, &cfg, HeadMode::O2m, dev, cap);
        let from_pairs = post_iou(Outputs::Pairs(pairs), &*ds, &cfg, 0, 1);
        assert_eq!(pair_capacity(100, a, nc), None);
        let from_device = post_iou(
            Outputs::DeviceIou { decoded: dec_gpu, iou_raw: iou_gpu, anchors: a },
            &*ds,
            &cfg,
            100,
            0,
        );
        assert_eq!(
            (from_pairs.as_slice(), from_pairs.as_slice()),
            (from_device.as_slice(), serial_dets.as_slice()),
            "{dt:?}"
        );
    }
}

#[test]
fn iou_pairs_subnormal_floor_falls_back_to_device_iou_bit_exact() {
    let Some(dev) = gpu() else { return };
    let (_, ds) = untrained(Device::Cpu);
    let (a, nc, alpha) = (84usize, 2usize, DEFAULT_IOU_FUSION_ALPHA);
    let cfg = val_cfg(64, 1, 0, f32::MIN_POSITIVE.sqrt().next_up(), None).with_iou_alpha(alpha);
    // Below `conf_guard^2 >= 4 * f32::MIN_POSITIVE`, GPU IoU compaction must fall back to dense DeviceIou
    // so FTZ subnormal flush on `p_iou` cannot drop a true CPU candidate (`iou_raw = 0xc2aeac4f`, `cls = 1.0`).
    assert_eq!(iou_pairs_conf_guard(&cfg.nms, alpha, HeadMode::O2m, dev), None);

    let (mut dec, mut iou) = make_iou_dec_buf(a, nc, -120.0, |_| [4.0, 4.0, 20.0, 20.0]);
    iou[5] = f32::from_bits(0xc2aeac4f);
    dec[5 * (4 + nc) + 4] = 1.0;

    let serial_dets = serial_iou(&dec, &iou, &cfg);
    assert_eq!(serial_dets.len(), 1, "CPU reference must keep the 0xc2aeac4f anchor above tiny_conf");
    let dec_gpu = Tensor::from_vec(dec, [1, a, 4 + nc]).unwrap().to_device(dev).unwrap();
    let iou_gpu = Tensor::from_vec(iou, [1, 1, a]).unwrap().to_device(dev).unwrap();
    assert_eq!(
        post_iou(Outputs::DeviceIou { decoded: dec_gpu, iou_raw: iou_gpu, anchors: a }, &*ds, &cfg, 0, 0),
        serial_dets
    );

    // End-to-end GPU validate_counted_inner at `tiny_conf` must also take DeviceIou (`from_pairs == 0`).
    let mut model = FoloV2Model::with_rng(
        crate::model::v2::FoloV2Config::new("n", 2).unwrap().with_iou_head(true),
        &mut folo_core::rng::Rng::seed(2317),
    )
    .unwrap();
    model.to_device(dev).unwrap();
    model.eval();
    assert_eq!(validate_counted_inner(ValModel::V2(&model), dataset_n(2, 2317), &cfg).unwrap().1, 0);
}

/// Results must not depend on how images fall into batches: `batch` images at a time with loader
/// workers against one at a time without them.
fn batch_parity<R: PartialEq + std::fmt::Debug>(
    images: usize,
    cfg: &ValConfig,
    run: impl Fn(&Detector, Arc<dyn Dataset>, &ValConfig) -> R,
) -> R {
    let ds = dataset_n(images, 42);
    let model = FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap();
    model.eval();
    let detector = Detector::from(model);
    let batched = run(&detector, ds.clone(), cfg);
    let single = run(&detector, ds, &ValConfig { batch: 1, workers: 0, ..cfg.clone() });
    assert_eq!(batched, single);
    batched
}

#[test]
fn batched_validation_with_diagnostics_matches_batch_one() {
    // Without suppression, and with a threshold below the untrained scores of the finest level, the first eight images
    // have enough boxes for the parallel path of `add_batch_par`. The last two are a batch for the serial one.
    let mut cfg = val_cfg(64, 8, 2, 1e-4, None);
    (cfg.nms.iou, cfg.samples, cfg.eval) = (1.0, 3, EvalConfig::with_diagnostics());
    let (report, samples, detections) = batch_parity(10, &cfg, |m, ds, cfg| {
        let r = validate_detector(m, ds, cfg).unwrap();
        (r.report, r.samples, r.detections)
    });
    assert!(report.image_diagnostics.iter().map(|d| d.image_index).eq(0..10));
    assert_eq!((samples.len(), detections.len()), (3, 10));
    let boxes = |images: &[(usize, Vec<Detection>)]| images.iter().map(|(_, d)| d.len()).sum::<usize>();
    assert!(
        boxes(&detections[..8]) >= crate::metrics::PAR_EVAL_DIAG_MIN_WORK,
        "too few for the parallel path"
    );
}

#[test]
fn batched_hflip_validation_matches_batch_one() {
    let cfg = val_cfg(64, 2, 2, 0.001, Some(12)).with_tta_hflip(true);
    batch_parity(4, &cfg, |m, ds, cfg| {
        let r = validate_detector(m, ds, cfg).unwrap();
        (r.report, r.detections)
    });
}

#[test]
fn batched_edge_validation_matches_batch_one() {
    batch_parity(4, &val_cfg(64, 2, 2, 0.001, Some(12)), |m, ds, cfg| {
        let r = validate_refined_edges_detector(m, ds, cfg).unwrap();
        (r.report, r.detections)
    });
}

#[test]
fn batched_adaptive_pyramid_validation_matches_batch_one() {
    let cfg = val_cfg(64, 2, 2, 0.001, Some(12)).with_tta_hflip(true);
    batch_parity(4, &cfg, |m, ds, cfg| {
        let (r, full) = validate_adaptive_pyramid_detector(m, ds, cfg, [32, 64, 96, 128]).unwrap();
        (r.report, r.detections, full)
    });
}

#[test]
fn batched_adaptive_pair_validation_matches_batch_one() {
    let cfg = val_cfg(64, 2, 2, 0.001, Some(12)).with_tta_hflip(true);
    batch_parity(4, &cfg, |m, ds, cfg| {
        let (r, used) = validate_adaptive_pair_detector(m, ds, cfg, [32, 64, 96, 128]).unwrap();
        (r.report, r.detections, used)
    });
}

#[test]
fn post_rejects_a_batch_whose_lists_disagree() {
    let (ds, cfg) = (dataset_n(1, 5), val_cfg(64, 1, 0, 0.25, None));
    let meta = folo_data::ImageMeta { index: 0, orig_size: [64, 64], ratio: [1., 1.], pad: [0., 0.] };
    for truths in [vec![], vec![Vec::new(); 2]] {
        let most = AtomicUsize::new(0);
        let mut post = Post::new(Evaluator::new(2), &most);
        let images = Outputs::Host(vec![(Vec::new(), Vec::new())]);
        let err = post.add(make_decoded(images, None, 2, truths, meta), &*ds, &cfg).unwrap_err();
        assert!(matches!(err, Error::Dataset(_)), "{err}");
        assert_eq!(post.ev.num_images(), 0);
    }
}
