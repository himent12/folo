//! Model ensembles: WBF reference parity (`tests/fixtures/fusion/wbf.json`), fusion math, and `EnsemblePredictor`.

use std::path::Path;

use folo_data::Image;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::predict::{ImageView, merge_ensemble_detections};
use folo_vision::{EnsembleConfig, EnsembleFusion, EnsemblePredictor, NmsConfig, NmsKind};
use serde_json::Value;

use crate::common::gpu::with_locked_gpu;
use crate::*;

const NMS: EnsembleFusion = nms(NmsKind::Standard, BoxFusion::None);
const NAMES: [&str; 3] = ["cls0", "cls1", "cls2"];

const fn nms(nms_kind: NmsKind, box_fusion: BoxFusion) -> EnsembleFusion {
    EnsembleFusion::Nms { nms_kind, box_fusion }
}

fn cfg(fusion: EnsembleFusion, weights: Option<Vec<f32>>) -> EnsembleConfig {
    EnsembleConfig { fusion, weights, conf: 0.0, ..EnsembleConfig::default() }
}

fn merge(dets: &[Vec<Detection>], cfg: &EnsembleConfig) -> Vec<Detection> {
    merge_ensemble_detections(dets, cfg).unwrap()
}

fn v1(seed: u64, cfg: PredictConfig) -> Predictor {
    v1_pred(3, HeadMode::O2m, seed, true, cfg)
}

fn v2(names: [&str; 3], cfg: PredictConfig) -> Predictor {
    let mut model = build_v2_biased(5, 3, HeadMode::O2m, false);
    model.set_classes(names.map(String::from).to_vec()).unwrap();
    Predictor::new_v2(model, cfg).unwrap()
}

#[track_caller]
fn assert_close(got: &[Detection], want: &[Detection]) {
    assert_eq!(got.len(), want.len(), "{got:?} != {want:?}");
    for (g, w) in got.iter().zip(want) {
        let near = g.bbox.to_array().iter().zip(w.bbox.to_array()).all(|(a, b)| (a - b).abs() < 5e-3);
        assert!(g.class == w.class && near && (g.score - w.score).abs() < 2e-6, "{g:?} != {w:?}");
    }
}

#[test]
fn wbf_and_nms_fusion_math_filters_and_validation() {
    // 1. Frozen 12-case `ensemble-boxes` WBF fixture
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fusion/wbf.json");
    let fixture: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let parse = |rows: &Value| -> Vec<Detection> {
        rows.as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let r = json_f32s(r);
                det(r[0], r[1], r[2], r[3], r[4], r[5] as u32)
            })
            .collect()
    };
    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 12);
    for c in cases {
        let models: Vec<_> = c["models"].as_array().unwrap().iter().map(parse).collect();
        let ecfg = EnsembleConfig {
            iou: c["iou"].as_f64().unwrap() as f32,
            ..cfg(EnsembleFusion::Wbf, Some(json_f32s(&c["weights"])))
        };
        assert_close(&merge(&models, &ecfg), &parse(&c["want"]));
    }

    let dets = [vec![det(0., 0., 100., 100., 0.8, 1)], vec![det(10., 0., 110., 100., 0.4, 1)]];
    let sh = |x: f32, score: f32| det(x, 0., 100. + x, 100., score, 1);
    let wbf = EnsembleFusion::Wbf;
    for (c, want) in [
        (cfg(wbf, None), vec![sh(10. / 3., 0.6)]),
        (cfg(NMS, None), vec![sh(0., 0.8)]),
        (cfg(nms(NmsKind::Standard, BoxFusion::Vote), None), vec![sh(10. / 3., 0.8)]),
        (
            cfg(nms(NmsKind::SoftLinear, BoxFusion::None), None),
            vec![sh(0., 0.8), sh(10., 0.4 * (1. - 90. / 110.))],
        ),
        (cfg(wbf, Some(vec![1., 3.])), vec![sh(6., 0.5)]),
        (cfg(NMS, Some(vec![1., 4.])), vec![sh(10., 0.4)]),
    ] {
        assert_close(&merge(&dets, &c), &want);
    }
    assert!((merge(&[dets[0].clone(), vec![]], &cfg(wbf, Some(vec![3., 1.])))[0].score - 0.6).abs() < 1e-6);

    let (left, right) = (det(0., 0., 100., 100., 0.8, 0), det(17., 0., 117., 100., 0.8, 0));
    let (low, pair) = (0.8 * (1.0 - 83.0 / 117.0), [vec![left], vec![right]]);
    for boxes in [BoxFusion::None, BoxFusion::Vote, BoxFusion::Sebf, BoxFusion::W2] {
        let diou = EnsembleConfig { conf: 0.1, ..cfg(nms(NmsKind::Diou, boxes), None) };
        assert_close(&merge(&pair, &diou), &[left, right]);
        let soft = EnsembleConfig { conf: 0.1, ..cfg(nms(NmsKind::SoftLinear, boxes), None) };
        if matches!(boxes, BoxFusion::Sebf | BoxFusion::W2) {
            assert!(merge_ensemble_detections(&pair, &soft).is_err());
        } else {
            assert_close(&merge(&pair, &soft), &[left, Detection { score: low, ..right }]);
        }
    }

    // 3. Filters, max_candidates cap, model-order invariance, NaN safety, validation errors
    let f_dets = [
        vec![det(0., 0., 100., 100., 0.8, 0), det(200., 0., 260., 60., 0.9, 2)],
        vec![det(0., 0., 100., 100., 0.6, 1), det(200., 0., 260., 60., 0.7, 2)],
    ];
    let cls = |d: &[Detection]| d.iter().map(|d| d.class).collect::<Vec<_>>();
    for f in [wbf, NMS] {
        let base = cfg(f, None);
        let ag = EnsembleConfig { agnostic: true, ..base.clone() };
        let c1 = EnsembleConfig { classes: Some(vec![1]), ..ag.clone() };
        let m1 = EnsembleConfig { max_det: 1, ..base.clone() };
        assert_eq!(
            (
                cls(&merge(&f_dets, &base)),
                cls(&merge(&f_dets, &ag)),
                cls(&merge(&f_dets, &c1)),
                cls(&merge(&f_dets, &m1))
            ),
            (vec![2, 0, 1], vec![2, 0], vec![1], vec![2])
        );
    }
    let limit = NmsConfig::default().max_candidates;
    let d_lim = [vec![det(0., 0., 10., 10., 0.9, 0); limit], vec![det(50., 0., 60., 10., 0.8, 1)]];
    let v_cfg = EnsembleConfig { max_det: 2, ..cfg(nms(NmsKind::Standard, BoxFusion::Vote), None) };
    assert_eq!(cls(&merge(&d_lim, &v_cfg)), [0]);

    let mut models: Vec<Vec<Detection>> = (0..3u32)
        .map(|m| {
            (0..10)
                .map(|i| {
                    let x = i as f32 * 37. + m as f32 * 3.;
                    det(x, 10., x + 60., 70., 0.05 + ((i * 7 + m * 5) % 18) as f32 * 0.05, i % 2)
                })
                .collect()
        })
        .collect();
    for f in [wbf, NMS] {
        let want = merge(&models, &cfg(f, Some(vec![1.0, 2.0, 0.7])));
        let swapped = [models[2].clone(), models[0].clone(), models[1].clone()];
        assert_eq!(det_bits(&merge(&swapped, &cfg(f, Some(vec![0.7, 1.0, 2.0])))), det_bits(&want));
    }
    let want_clean = det_bits(&merge(&models, &cfg(wbf, None)));
    models[1].push(det(0., 0., 50., 50., f32::NAN, 0));
    models[2].extend([det(0., f32::INFINITY, 50., 50., 0.9, 0), det(0., 0., 50., 50., 0.0, 0)]);
    assert_eq!(det_bits(&merge(&models, &cfg(wbf, None))), want_clean);

    let two = [vec![], vec![]];
    let bad_sg = nms(NmsKind::SoftGaussian { sigma: 0.0 }, BoxFusion::None);
    for bad in [
        EnsembleConfig { weights: Some(vec![1.0]), ..Default::default() },
        EnsembleConfig { weights: Some(vec![1.0, 0.0]), ..Default::default() },
        EnsembleConfig { conf: f32::NAN, ..Default::default() },
        EnsembleConfig { iou: 1.1, ..Default::default() },
        EnsembleConfig { max_det: 0, ..Default::default() },
        EnsembleConfig { fusion: bad_sg, ..Default::default() },
    ] {
        assert!(merge_ensemble_detections(&two, &bad).is_err());
    }
    assert!(EnsemblePredictor::new(vec![], EnsembleConfig::default()).is_err());
}

#[test]
fn ensemble_predictor_single_mixed_classes_partial_and_devices() {
    let img = rand_image(120, 80, 1);
    let rules = PredictConfig { score: ScoreRule::Elc, fusion: BoxFusion::Vote, ..pcfg(96, 0.05, 50) };
    let wbf = EnsembleFusion::Wbf;
    for mk in [
        &(|| v1(3, rules.clone())) as &dyn Fn() -> Predictor,
        &|| v1_pred(3, HeadMode::O2o, 3, true, pcfg(64, 0.05, 30)),
        &|| v2(NAMES, pcfg(64, 0.05, 30)),
    ] {
        let want = mk().predict(&img).unwrap();
        assert!(want.detections.len() > 3);
        let ens = EnsemblePredictor::new(vec![mk()], cfg(wbf, Some(vec![0.3]))).unwrap();
        assert_eq!(pred_bits(&ens.predict(&img).unwrap()), pred_bits(&want));
    }

    // 2. Mixed v1 + v2 with owned batch & strided RGBA borrowed views
    let [a, b] = [pcfg(64, 0.01, 60), PredictConfig { rect: false, ..pcfg(96, 0.02, 40) }];
    let imgs: Vec<Image> =
        [(120, 80), (64, 64)].iter().zip(7..).map(|(&(w, h), s)| rand_image(w, h, s)).collect();
    let (single, other) = (v1(3, a.clone()), v2(NAMES, b.clone()));
    let mut ens = EnsemblePredictor::new(vec![v1(3, a), v2(NAMES, b)], EnsembleConfig::default()).unwrap();
    let (w, h) = (imgs[1].width, imgs[1].height);
    let stride = w as usize * 4 + 12;
    let mut rgba = vec![0xAB; stride * h as usize];
    for (row, src) in rgba.chunks_exact_mut(stride).zip(imgs[1].data.chunks_exact(w as usize * 3)) {
        for (dst, px) in row.as_chunks_mut::<4>().0.iter_mut().zip(src.as_chunks::<3>().0) {
            dst[..3].copy_from_slice(px);
        }
    }
    let views = [
        ImageView::rgb(imgs[0].width, imgs[0].height, &imgs[0].data).unwrap(),
        ImageView::rgba_with_stride(w, h, &rgba, stride).unwrap(),
    ];
    for c in [cfg(wbf, Some(vec![1.0, 2.5])), cfg(NMS, Some(vec![2.0, 1.0]))] {
        ens.set_config(c.clone()).unwrap();
        let batch = ens.predict_batch(&imgs).unwrap();
        for (im, ob) in imgs.iter().zip(&batch) {
            let parts = [&single, &other].map(|p| p.predict(im).unwrap().detections);
            let got = ens.predict(im).unwrap();
            let exp = det_bits(&merge(&parts, &c));
            assert_eq!((pred_bits(&got), pred_bits(ob)), (exp.clone(), exp));
            assert_timing_sum(&got.timing);
        }
        for (got, want) in ens.predict_batch_views(&views).unwrap().iter().zip(&batch) {
            assert_eq!(pred_bits(got), pred_bits(want));
        }
    }

    // 3. Permuted class-name matching, filter propagation/rollback, partial-class expert
    let base = pcfg(64, 0.01, 300);
    let ml = |names| {
        let mut p = v2(names, base.clone());
        p.set_multi_label(true);
        p
    };
    let straight = EnsemblePredictor::new(vec![v1(3, base.clone()), ml(NAMES)], cfg(NMS, None)).unwrap();
    let mut turned =
        EnsemblePredictor::new(vec![v1(3, base.clone()), ml(["cls2", "cls0", "cls1"])], cfg(NMS, None))
            .unwrap();
    let img5 = rand_image(90, 70, 5);
    let mut want: Vec<_> = straight.models().iter().map(|m| m.predict(&img5).unwrap().detections).collect();
    want[1].iter_mut().for_each(|d| d.class = [2, 0, 1][d.class as usize]);
    assert_eq!(pred_bits(&turned.predict(&img5).unwrap()), det_bits(&merge(&want, &cfg(NMS, None))));
    let only1 = EnsembleConfig { classes: Some(vec![1]), ..cfg(wbf, None) };
    turned.set_config(only1.clone()).unwrap();
    assert_eq!(
        (turned.models()[1].config().classes.as_deref(), pred_bits(&turned.predict(&img5).unwrap())),
        (Some(&[2][..]), det_bits(&merge(&want, &only1)))
    );
    assert!(
        turned.set_config(EnsembleConfig { classes: Some(vec![3]), ..cfg(NMS, None) }).is_err()
            && turned.config() == &only1
    );
    assert!(
        EnsemblePredictor::new(
            vec![v1(3, base.clone()), v2(["cls0", "car", "cls2"], base)],
            EnsembleConfig::default()
        )
        .is_err()
    );

    let (b60, heavy) = (pcfg(64, 0.01, 60), Some(vec![1.0, 2.0]));
    let mut partial = EnsemblePredictor::new(
        vec![v1(3, b60.clone()), v2(NAMES, PredictConfig { classes: Some(vec![1]), ..b60.clone() })],
        cfg(NMS, heavy.clone()),
    )
    .unwrap();
    let others = |d: Vec<Detection>| d.into_iter().filter(|d| d.class != 1).collect::<Vec<_>>();
    let general = others(v1(3, b60).predict(&img5).unwrap().detections);
    for f in [wbf, NMS] {
        let c = cfg(f, heavy.clone());
        partial.set_config(c.clone()).unwrap();
        let mut w = merge(&[general.clone(), vec![]], &c);
        w.iter_mut().for_each(|d| d.score /= if f == NMS { 0.5 } else { 1.0 / 3.0 });
        assert_close(&others(partial.predict(&img5).unwrap().detections), &w);
    }

    // 4. Mixed CPU + GPU devices
    with_locked_gpu(|dev, _| {
        let base = pcfg(64, 0.01, 40);
        let on_gpu = || {
            let mut m = fused_v2(FoloV2Config::new("n", 3).unwrap(), 11, None);
            m.set_classes(NAMES.map(String::from).to_vec()).unwrap();
            m.to_device(dev).unwrap();
            Predictor::new_v2(m, base.clone()).unwrap()
        };
        let on_cpu = || Predictor::new(fused_v1("n", 3, HeadMode::O2m, 3, true), base.clone()).unwrap();
        let c = cfg(wbf, None);
        let ens = EnsemblePredictor::new(vec![on_cpu(), on_gpu()], c.clone()).unwrap();
        let parts = [on_cpu(), on_gpu()].map(|p| p.predict(&img).unwrap().detections);
        assert_eq!(pred_bits(&ens.predict(&img).unwrap()), det_bits(&merge(&parts, &c)));
    });
}
