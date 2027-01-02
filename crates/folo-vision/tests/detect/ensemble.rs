//! Model ensembles: WBF reference parity (`tests/fixtures/fusion/wbf.json`), fusion math, and `EnsemblePredictor`.

use std::path::Path;

use folo_data::Image;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::model::v2::FoloV2Config;
use folo_vision::predict::{ImageView, merge_ensemble_detections};
use folo_vision::{
    Detection, EnsembleConfig, EnsembleFusion, EnsemblePredictor, NmsConfig, NmsKind, PredictConfig,
    Prediction, Predictor,
};
use serde_json::Value;

use crate::common::{
    det, det_bits, fused_v1, fused_v2, gpu::with_locked_gpu, json_f32s, pcfg, rand_image, v1_pred,
};
use crate::{assert_timing_sum, build_v2_biased};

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

fn bits(p: &Prediction) -> Vec<[u32; 6]> {
    det_bits(&p.detections)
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

    // 2. WBF / NMS / Vote / SoftLinear / DIoU / SEBF / W2 math, weights, missed-model share
    let dets = [vec![det(0., 0., 100., 100., 0.8, 1)], vec![det(10., 0., 110., 100., 0.4, 1)]];
    let shift = |x: f32, score: f32| [det(x, 0., 100. + x, 100., score, 1)];
    assert_close(&merge(&dets, &cfg(EnsembleFusion::Wbf, None)), &shift(10.0 / 3.0, 0.6));
    assert_close(&merge(&dets, &cfg(NMS, None)), &shift(0.0, 0.8));
    assert_close(&merge(&dets, &cfg(nms(NmsKind::Standard, BoxFusion::Vote), None)), &shift(10.0 / 3.0, 0.8));
    assert_close(
        &merge(&dets, &cfg(nms(NmsKind::SoftLinear, BoxFusion::None), None)),
        &[shift(0.0, 0.8)[0], shift(10.0, 0.4 * (1.0 - 90.0 / 110.0))[0]],
    );
    assert_close(&merge(&dets, &cfg(EnsembleFusion::Wbf, Some(vec![1.0, 3.0]))), &shift(6.0, 0.5));
    assert_close(&merge(&dets, &cfg(NMS, Some(vec![1.0, 4.0]))), &shift(10.0, 0.4));
    assert!(
        (merge(&[dets[0].clone(), vec![]], &cfg(EnsembleFusion::Wbf, Some(vec![3.0, 1.0])))[0].score - 0.6)
            .abs()
            < 1e-6
    );

    let (left, right) = (det(0., 0., 100., 100., 0.8, 0), det(17., 0., 117., 100., 0.8, 0));
    let low = 0.8 * (1.0 - 83.0 / 117.0);
    let pair = [vec![left], vec![right]];
    for boxes in [BoxFusion::None, BoxFusion::Vote, BoxFusion::Sebf, BoxFusion::W2] {
        assert_close(
            &merge(&pair, &EnsembleConfig { conf: 0.1, ..cfg(nms(NmsKind::Diou, boxes), None) }),
            &[left, right],
        );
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
    for f in [EnsembleFusion::Wbf, NMS] {
        let base = cfg(f, None);
        assert_eq!(cls(&merge(&f_dets, &base)), [2, 0, 1]);
        assert_eq!(cls(&merge(&f_dets, &EnsembleConfig { agnostic: true, ..base.clone() })), [2, 0]);
        assert_eq!(
            cls(&merge(&f_dets, &EnsembleConfig { classes: Some(vec![1]), agnostic: true, ..base.clone() })),
            [1]
        );
        assert_eq!(cls(&merge(&f_dets, &EnsembleConfig { max_det: 1, ..base })), [2]);
    }
    let limit = NmsConfig::default().max_candidates;
    let d_lim = [vec![det(0., 0., 10., 10., 0.9, 0); limit], vec![det(50., 0., 60., 10., 0.8, 1)]];
    assert_eq!(
        cls(&merge(
            &d_lim,
            &EnsembleConfig { max_det: 2, ..cfg(nms(NmsKind::Standard, BoxFusion::Vote), None) }
        )),
        [0]
    );

    let mut models: Vec<Vec<Detection>> = (0..3u32)
        .map(|m| {
            (0..10)
                .map(|i| {
                    det(
                        i as f32 * 37. + m as f32 * 3.,
                        10.,
                        i as f32 * 37. + m as f32 * 3. + 60.,
                        70.,
                        0.05 + ((i * 7 + m * 5) % 18) as f32 * 0.05,
                        i % 2,
                    )
                })
                .collect()
        })
        .collect();
    for f in [EnsembleFusion::Wbf, NMS] {
        let want = merge(&models, &cfg(f, Some(vec![1.0, 2.0, 0.7])));
        let swapped = [models[2].clone(), models[0].clone(), models[1].clone()];
        assert_eq!(det_bits(&merge(&swapped, &cfg(f, Some(vec![0.7, 1.0, 2.0])))), det_bits(&want));
    }
    let want_clean = det_bits(&merge(&models, &cfg(EnsembleFusion::Wbf, None)));
    models[1].push(det(0., 0., 50., 50., f32::NAN, 0));
    models[2].extend([det(0., f32::INFINITY, 50., 50., 0.9, 0), det(0., 0., 50., 50., 0.0, 0)]);
    assert_eq!(det_bits(&merge(&models, &cfg(EnsembleFusion::Wbf, None))), want_clean);

    let two = [vec![], vec![]];
    for bad in [
        EnsembleConfig { weights: Some(vec![1.0]), ..Default::default() },
        EnsembleConfig { weights: Some(vec![1.0, 0.0]), ..Default::default() },
        EnsembleConfig { conf: f32::NAN, ..Default::default() },
        EnsembleConfig { iou: 1.1, ..Default::default() },
        EnsembleConfig { max_det: 0, ..Default::default() },
        EnsembleConfig {
            fusion: nms(NmsKind::SoftGaussian { sigma: 0.0 }, BoxFusion::None),
            ..Default::default()
        },
    ] {
        assert!(merge_ensemble_detections(&two, &bad).is_err());
    }
    assert!(EnsemblePredictor::new(vec![], EnsembleConfig::default()).is_err());
}

#[test]
fn ensemble_predictor_single_mixed_classes_partial_and_devices() {
    // 1. Single-model identity (v1 rules, v1 o2o, v2)
    let img = rand_image(120, 80, 1);
    let rules = PredictConfig { score: ScoreRule::Elc, fusion: BoxFusion::Vote, ..pcfg(96, 0.05, 50) };
    for mk in [
        &(|| v1(3, rules.clone())) as &dyn Fn() -> Predictor,
        &|| v1_pred(3, HeadMode::O2o, 3, true, pcfg(64, 0.05, 30)),
        &|| v2(NAMES, pcfg(64, 0.05, 30)),
    ] {
        let want = mk().predict(&img).unwrap();
        assert!(want.detections.len() > 3);
        let got = EnsemblePredictor::new(vec![mk()], cfg(EnsembleFusion::Wbf, Some(vec![0.3])))
            .unwrap()
            .predict(&img)
            .unwrap();
        assert_eq!(bits(&got), bits(&want));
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
    for c in [cfg(EnsembleFusion::Wbf, Some(vec![1.0, 2.5])), cfg(NMS, Some(vec![2.0, 1.0]))] {
        ens.set_config(c.clone()).unwrap();
        let batch = ens.predict_batch(&imgs).unwrap();
        for (im, ob) in imgs.iter().zip(&batch) {
            let parts = [&single, &other].map(|p| p.predict(im).unwrap().detections);
            let got = ens.predict(im).unwrap();
            assert_eq!((bits(&got), bits(ob)), (det_bits(&merge(&parts, &c)), det_bits(&merge(&parts, &c))));
            assert_timing_sum(&got.timing);
        }
        for (got, want) in ens.predict_batch_views(&views).unwrap().iter().zip(&batch) {
            assert_eq!(bits(got), bits(want));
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
    assert_eq!(bits(&turned.predict(&img5).unwrap()), det_bits(&merge(&want, &cfg(NMS, None))));
    let only1 = EnsembleConfig { classes: Some(vec![1]), ..cfg(EnsembleFusion::Wbf, None) };
    turned.set_config(only1.clone()).unwrap();
    assert_eq!(
        (turned.models()[1].config().classes.as_deref(), bits(&turned.predict(&img5).unwrap())),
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

    let b60 = pcfg(64, 0.01, 60);
    let heavy = Some(vec![1.0, 2.0]);
    let mut partial = EnsemblePredictor::new(
        vec![v1(3, b60.clone()), v2(NAMES, PredictConfig { classes: Some(vec![1]), ..b60.clone() })],
        cfg(NMS, heavy.clone()),
    )
    .unwrap();
    let others = |d: Vec<Detection>| d.into_iter().filter(|d| d.class != 1).collect::<Vec<_>>();
    let general = others(v1(3, b60).predict(&img5).unwrap().detections);
    for f in [EnsembleFusion::Wbf, NMS] {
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
        let c = cfg(EnsembleFusion::Wbf, None);
        let ens = EnsemblePredictor::new(vec![on_cpu(), on_gpu()], c.clone()).unwrap();
        let parts = [on_cpu(), on_gpu()].map(|p| p.predict(&img).unwrap().detections);
        assert_eq!(bits(&ens.predict(&img).unwrap()), det_bits(&merge(&parts, &c)));
    });
}
