//! Candidate-first prediction on the GPU (v1 & v2, `docs/MODEL.md` §9.5), fused `dfl_stats.wgsl`,
//! `per_class_conf` / `conf_inclusive`, v2 dense `ForwardPlans` + `iou_head` + `Predictor`, and v2 GPU distillation.

use std::collections::BTreeMap;

use crate::common::gpu::{
    det_bits, f32s, folo_infer, gpu_modes, gpu_train_cfg, gpu_with_tc, on_dev, rand_input, synth_data,
};
use crate::common::{assert_batch_det_bits_eq, assert_dets_close, save_v2_iou_seed_checkpoint};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_nn::Module;
use folo_nn::io::ModelFile;
use folo_test_support::{TestDir, TestFile};
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, FoloV2Config, FoloV2Model};
use folo_vision::model::{FoloModel, HeadMode, HeadOutput, ImageCandidates};
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::predict::{PredictConfig, Predictor};
use folo_vision::train::ResumeOverrides;
use folo_vision::{DistillConfig, TrainConfig, TrainOptions, Trainer};

fn finish_all(m: &FoloModel, cands: &[ImageCandidates], nms: &NmsConfig) -> Vec<Vec<Detection>> {
    cands.iter().map(|c| m.finish_candidates(c, nms)).collect()
}
fn nms_full(conf: f32, fusion: BoxFusion, score: ScoreRule) -> NmsConfig {
    NmsConfig {
        conf,
        iou: 1.0,
        max_det: usize::MAX,
        max_candidates: usize::MAX,
        fusion,
        score,
        ..NmsConfig::default()
    }
}
fn sorted_scores_desc(cls: &[f32], img: usize, nc: usize, an: usize, limit: usize) -> Vec<f32> {
    let mut best: Vec<f32> = (0..limit)
        .map(|j| (0..nc).map(|c| cls[(img * nc + c) * an + j]).fold(f32::NEG_INFINITY, f32::max))
        .map(|l| 1.0 / (1.0 + (-l).exp()))
        .collect();
    best.sort_by(|u, v| v.total_cmp(u));
    best
}

#[track_caller]
fn check_precisions(
    m: &FoloModel,
    got: &[ImageCandidates],
    dense: &[Vec<[f32; 4]>],
    nms: &NmsConfig,
    what: &str,
) {
    assert_eq!(got.len(), dense.len(), "{what}: batch length");
    let dfl = nms.fusion.wants_side_precision() && m.head_mode() == HeadMode::O2m;
    for (i, c) in got.iter().enumerate() {
        if !dfl {
            assert_eq!(c.precisions, None, "{what}: img {i}");
            continue;
        }
        let p = c.precisions.as_ref().unwrap_or_else(|| panic!("{what}: img {i} missing precisions"));
        assert_eq!(p.len(), c.cands.len());
        for (c, p) in c.cands.iter().zip(p) {
            assert_eq!(p.map(f32::to_bits), dense[i][c.anchor as usize].map(f32::to_bits), "{what}");
        }
    }
}

#[track_caller]
fn assert_matches_dense(
    m: &FoloModel,
    x: &Tensor,
    dense: &HeadOutput,
    nms: &NmsConfig,
    what: &str,
) -> Vec<ImageCandidates> {
    let (got, want) = (m.predict_candidates(x, nms).unwrap(), dense.detections(nms).unwrap());
    assert_batch_det_bits_eq(&finish_all(m, &got, nms), &want, what);
    got
}

fn lowered_by_consensus(on: &[Detection], off: &[Detection]) -> usize {
    let key = |d: &Detection| {
        let [x1, y1, x2, y2] = d.bbox.to_array().map(f32::to_bits);
        ([d.class, x1, y1, x2, y2], d.score.to_bits())
    };
    let (mut a, mut b): (Vec<_>, Vec<_>) = (on.iter().map(key).collect(), off.iter().map(key).collect());
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(a.len(), b.len());
    a.iter().zip(&b).fold(0, |acc, ((ka, sa), (kb, sb))| {
        assert_eq!(ka, kb);
        let (s, was) = (f32::from_bits(*sa), f32::from_bits(*sb));
        assert!(s <= was && f64::from(s) >= f64::from(was) / 10f64.sqrt() * (1.0 - 1e-6), "{s} from {was}");
        acc + usize::from(s < was)
    })
}

fn check(m: &FoloModel, x: &Tensor, what: &str, fusion: BoxFusion, score: ScoreRule) -> usize {
    let _g = no_grad();
    let dense = m.forward(x).unwrap();
    let (b, nc, a) = (dense.batch(), dense.num_classes, dense.num_anchors());
    let cls = f32s(&dense.cls_raw.to_dtype(DType::F32).unwrap());
    let mut best: Vec<f32> = (0..b).flat_map(|img| sorted_scores_desc(&cls, img, nc, a, a)).collect();
    best.sort_by(f32::total_cmp);
    let at = |q: f64| best[((best.len() as f64 * q) as usize).min(best.len() - 1)];
    let (mut compared, mut changed) = (0, 0);
    let mut confs = vec![best[best.len() - 1] + 1e-3, at(0.99), at(0.95), at(0.7), best[0] - 1e-3];
    if score.is_calibrated() {
        confs.extend([0.15, 0.05]);
    }
    for conf in confs {
        let nms = nms_full(conf, fusion, score);
        assert!(m.candidates_first_applies(x.device(), &nms), "{what}");
        let want = dense.detections(&nms).unwrap();
        let cands = m.predict_candidates(x, &nms).unwrap();
        if fusion.wants_side_precision() {
            check_precisions(m, &cands, &dense.side_precisions().unwrap(), &nms, &format!("{what} {conf}"));
        }
        let got = finish_all(m, &cands, &nms);
        assert_batch_det_bits_eq(&got, &want, &format!("{what} conf {conf}"));
        compared += want.iter().map(Vec::len).sum::<usize>();
        if score != ScoreRule::None {
            let off = dense.detections(&NmsConfig { score: ScoreRule::None, ..nms.clone() }).unwrap();
            changed += match score {
                ScoreRule::Consensus => {
                    got.iter().zip(&off).map(|(on, off)| lowered_by_consensus(on, off)).sum()
                }
                _ => got.iter().zip(&off).filter(|(on, off)| det_bits(on) != det_bits(off)).count(),
            };
        }
    }
    assert!(score == ScoreRule::None || changed > 0, "{what}: {score:?} changed nothing");
    compared
}

#[test]
fn gpu_candidates_first_matches_dense_bit_for_bit() {
    let Some((dev, ctx, _g)) = gpu_with_tc(true) else { return };
    for head in ["o2m", "o2o"] {
        for (dt, on) in gpu_modes(&ctx, None) {
            let m = folo_infer(3, head, dev, dt, 0.0, "lazy-gpu");
            ctx.set_tensor_cores(on);
            for (dims, seed) in [([2, 3, 320, 320], 1), ([1, 3, 384, 640], 2), ([3, 3, 128, 96], 3)] {
                let x = rand_input(dims, seed, dev, dt);
                let what = format!("{head} {dt:?} tc {on} {dims:?}");
                assert!(check(&m, &x, &what, BoxFusion::None, ScoreRule::None) > 0, "{what}");
            }
            assert_eq!(ctx.tensor_cores(), on, "{}", ctx.tensor_cores_status());
        }
    }
    ctx.set_tensor_cores(true);
}

#[test]
fn gpu_box_fusion_matches_dense_bit_for_bit() {
    let Some((dev, ctx, _g)) = gpu_with_tc(true) else { return };
    let rules = [
        ScoreRule::None,
        ScoreRule::Consensus,
        ScoreRule::Elc,
        ScoreRule::DflConsensus,
        ScoreRule::DflRepulse,
        ScoreRule::DflCgr,
    ];
    for (dt, on) in gpu_modes(&ctx, None) {
        let m = folo_infer(3, "o2m", dev, dt, 0.0, "lazy-gpu");
        ctx.set_tensor_cores(on);
        for fusion in [BoxFusion::Vote, BoxFusion::Dfl, BoxFusion::Sebf] {
            for (dims, seed) in [([2, 3, 320, 320], 4), ([1, 3, 384, 640], 5)] {
                let x = rand_input(dims, seed, dev, dt);
                let what = format!("{fusion:?} {dt:?} tc {on} {dims:?}");
                for rule in rules {
                    assert!(check(&m, &x, &what, fusion, rule) > 0, "{what} {rule:?}");
                }
            }
        }
        let x = rand_input([1, 3, 384, 640], 5, dev, dt);
        assert!(check(&m, &x, "None+DflRepulse", BoxFusion::None, ScoreRule::DflRepulse) > 0);
        let _g = no_grad();
        let out = m.forward(&x).unwrap();
        let dets = |fusion| {
            det_bits(&out.detections(&NmsConfig { conf: 0.3, fusion, ..NmsConfig::default() }).unwrap()[0])
        };
        assert_ne!(dets(BoxFusion::Dfl), dets(BoxFusion::Vote));
        for (fusion, score, iou) in [
            (BoxFusion::Dfl, ScoreRule::Elc, 0.70),
            (BoxFusion::Dfl, ScoreRule::DflConsensus, 0.70),
            (BoxFusion::Dfl, ScoreRule::DflRepulse, 0.75),
            (BoxFusion::Sebf, ScoreRule::DflCgr, 0.78),
        ] {
            let cfg = NmsConfig { conf: 0.3, iou, fusion, score, ..NmsConfig::default() };
            assert_matches_dense(&m, &x, &out, &cfg, &format!("{dt:?} tc {on} {fusion:?}+{score:?}"));
        }
        assert_eq!(ctx.tensor_cores(), on, "{}", ctx.tensor_cores_status());
    }
    ctx.set_tensor_cores(true);
}

#[test]
fn a_batch_mixing_overflow_and_fit_matches_dense_per_image() {
    let Some((dev, ctx, _g)) = gpu_with_tc(true) else { return };
    ctx.set_tensor_cores(false);
    let _g = no_grad();
    let m = folo_infer(3, "o2m", dev, DType::F32, 0.0, "lazy-gpu");
    let a = Tensor::rand_uniform([1, 3, 320, 320], -40.0, 40.0, &mut Rng::seed(11));
    let x = on_dev(&Tensor::cat(&[&a, &a.zeros_like().unwrap().add_scalar(0.5).unwrap()], 0).unwrap(), dev);
    let p3 = 40 * 40;
    let split = |d: &HeadOutput| {
        let cls = f32s(&d.cls_raw);
        let kth: Vec<f32> =
            (0..2).map(|i| sorted_scores_desc(&cls, i, d.num_classes, d.num_anchors(), p3)[1024]).collect();
        ((kth[0] + kth[1]) / 2.0, if kth[0] > kth[1] { (0, 1) } else { (1, 0) })
    };
    let assert_mixed = |got: &[ImageCandidates], (over, fit): (usize, usize), tag: &str| {
        let n = |i: usize| got[i].cands.iter().filter(|c| (c.anchor as usize) < p3).count();
        assert!(n(over) > 1024 && n(fit) <= 1024, "{tag}: {} and {}", n(0), n(1));
    };

    let dense = m.forward(&x).unwrap();
    let (conf, order) = split(&dense);
    assert!(conf > 0.10, "expected zero-bias threshold > 0.10, got {conf}");
    let got =
        assert_matches_dense(&m, &x, &dense, &nms_full(conf, BoxFusion::None, ScoreRule::None), "plain");
    assert_mixed(&got, order, "plain");

    let m_low = folo_infer(3, "o2m", dev, DType::F32, -2.6, "lazy-gpu-low");
    let dense_low = m_low.forward(&x).unwrap();
    let (conf_low, order_low) = split(&dense_low);
    assert!(conf_low <= 0.10, "expected <= 0.10, got {conf_low}");
    let nms_low = nms_full(conf_low, BoxFusion::Dfl, ScoreRule::DflConsensus);
    let got_low = assert_matches_dense(&m_low, &x, &dense_low, &nms_low, "DFL-consensus low");
    assert_mixed(&got_low, order_low, "DflConsensus");
    check_precisions(&m_low, &got_low, &dense_low.side_precisions().unwrap(), &nms_low, "low DFL");
    let (raw_box, rm, an) = (f32s(&dense_low.box_raw), dense_low.reg_max, dense_low.num_anchors());
    for (img, ic) in got_low.iter().enumerate() {
        let bp = ic.bin_precisions.as_ref().expect("bin_precisions");
        assert_eq!(bp.len(), ic.cands.len());
        let rg = &raw_box[img * 4 * rm * an..(img + 1) * 4 * rm * an];
        for (c, &p) in ic.cands.iter().zip(bp) {
            let row: Vec<f32> = (0..4 * rm).map(|k| rg[k * an + c.anchor as usize]).collect();
            let want_bp = folo_vision::decode::bin_precisions(&row, rm);
            assert!((0..4).all(|s| (p[s] - want_bp[s]).abs() <= 1e-3 * want_bp[s].max(1.0)));
        }
    }

    let nms_dfl = nms_full(conf, BoxFusion::Dfl, ScoreRule::DflConsensus);
    let got_dfl = assert_matches_dense(&m, &x, &dense, &nms_dfl, "DFL-consensus");
    check_precisions(&m, &got_dfl, &dense.side_precisions().unwrap(), &nms_dfl, "mixed batch, DFL");
    let got_rep = assert_matches_dense(
        &m_low,
        &x,
        &dense_low,
        &nms_full(conf_low, BoxFusion::Dfl, ScoreRule::DflRepulse),
        "DFL-repulse",
    );
    for ic in &got_rep {
        assert_eq!(
            (ic.entropies.as_ref().unwrap().len(), ic.strides.as_ref().unwrap().len()),
            (ic.cands.len(), ic.cands.len())
        );
    }

    let x1 = on_dev(&a, dev);
    let dense1 = m_low.forward(&x1).unwrap();
    let dense1_side = dense1.side_precisions().unwrap();
    let top = sorted_scores_desc(&f32s(&dense1.cls_raw), 0, dense1.num_classes, an, an);
    let conf_one = (top[0] + top[1]) * 0.5;
    assert!(top[0] > conf_one && conf_one > top[1]);
    for rule in [ScoreRule::None, ScoreRule::DflRepulse] {
        let nms_one = nms_full(conf_one, BoxFusion::Dfl, rule);
        let got_one = assert_matches_dense(&m_low, &x1, &dense1, &nms_one, "1-cand");
        if rule == ScoreRule::None || conf_one <= 0.10 {
            assert_eq!(got_one[0].cands.len(), 1);
            check_precisions(&m_low, &got_one, &dense1_side, &nms_one, "1-cand");
        }
    }

    let m_o2o = folo_infer(3, "o2o", dev, DType::F32, 0.0, "lazy-gpu");
    let pred_o2o =
        |score| m_o2o.predict_raw(&x, &NmsConfig { conf: 0.25, score, ..NmsConfig::default() }).unwrap();
    let d_none = pred_o2o(ScoreRule::None);
    for rule in [ScoreRule::DflConsensus, ScoreRule::DflRepulse] {
        let d_sc = pred_o2o(rule);
        (0..2).for_each(|i| {
            assert_eq!(det_bits(&d_none.images[i].detections), det_bits(&d_sc.images[i].detections))
        });
    }
    ctx.set_tensor_cores(true);
}

#[test]
fn gpu_dfl_stats_matches_cpu_reference() {
    let Some((dev, ctx, _g)) = gpu_with_tc(true) else { return };
    let _g = no_grad();
    let (b, rm, a) = (2usize, 16usize, 137usize);
    let mut raw = f32s(&Tensor::rand_uniform([b, 4 * rm, a], -6.0, 6.0, &mut Rng::seed(91)));
    let idx = |img: usize, side: usize, bin: usize, anc: usize| ((img * 4 + side) * rm + bin) * a + anc;
    (raw[idx(0, 1, 4, 3)], raw[idx(1, 2, 2, 5)], raw[idx(0, 0, 0, 7)]) =
        (f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
    let raw_cpu = Tensor::from_vec(raw, [b, 4 * rm, a]).unwrap();
    let mut dtypes = vec![DType::F32];
    if ctx.caps().shader_f16 {
        dtypes.push(DType::F16);
    }
    for dt in dtypes {
        let raw_dt = raw_cpu.to_dtype(dt).unwrap();
        let (ref_f32, raw_gpu) = (f32s(&raw_dt.to_dtype(DType::F32).unwrap()), on_dev(&raw_dt, dev));
        for (want_m, want_e) in [(true, false), (false, true), (true, true)] {
            let out = folo_gpu::detect::dfl_stats(&raw_gpu, rm, want_m, want_e).unwrap().expect("dfl_stats");
            let ch = (if want_m { 8 } else { 0 }) + usize::from(want_e);
            assert_eq!(out.dims(), &[b, ch, a]);
            let got = f32s(&out);
            for img in 0..b {
                for anc in 0..a {
                    let (mut ent_sum, mut ent_nan) = (0.0f32, false);
                    for side in 0..4 {
                        let logits: Vec<f32> = (0..rm).map(|k| ref_f32[idx(img, side, k, anc)]).collect();
                        let (mean, var, ent) = folo_vision::decode::softmax_moments_and_entropy(&logits);
                        if want_m {
                            let (gm, gm2) =
                                (got[(img * ch + side) * a + anc], got[(img * ch + 4 + side) * a + anc]);
                            assert!(if mean.is_nan() {
                                gm.is_nan()
                            } else {
                                (gm - mean).abs() <= 2e-5 && ((gm2 - gm * gm).max(0.0) - var).abs() <= 1e-4
                            });
                        }
                        if ent.is_nan() {
                            ent_nan = true;
                        } else {
                            ent_sum += ent;
                        }
                    }
                    if want_e {
                        let ge = got[(img * ch + if want_m { 8 } else { 0 }) * a + anc];
                        assert!(if ent_nan { ge.is_nan() } else { (ge - 0.25 * ent_sum).abs() <= 3e-5 });
                    }
                }
            }
        }
    }
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}

#[test]
fn gpu_per_class_conf_and_inclusive_match_dense_bit_for_bit() {
    let Some((dev, ctx, _lock)) = gpu_with_tc(true) else { return };
    let x = rand_input([2, 3, 128, 128], 77, dev, DType::F32);
    let map = BTreeMap::from([(0, 0.58), (1, 0.42)]);
    for head in ["o2m", "o2o"] {
        let m = folo_infer(3, head, dev, DType::F32, 0.0, "lazy-gpu");
        m.set_forward_plans(true);
        let _g = no_grad();
        let dense_out = m.forward(&x).unwrap();
        for inclusive in [false, true] {
            let nms = NmsConfig {
                conf: 0.50,
                iou: 0.65,
                max_det: 12,
                per_class_conf: Some(map.clone()),
                conf_inclusive: inclusive,
                ..NmsConfig::default()
            };
            assert_matches_dense(&m, &x, &dense_out, &nms, &format!("{head} inc={inclusive}"));
            for d in dense_out.detections(&nms).unwrap() {
                assert!(d.iter().all(|det| nms.score_passes(det.score, nms.conf_for_class(det.class))));
            }
        }
    }
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}

// ---- FOLO v2-Iso GPU parity ----

fn v2_model(nc: usize, head: HeadMode, iou_head: bool, dev: Device, dt: DType, cls_bias: f32) -> FoloV2Model {
    let cfg = FoloV2Config::new("n", nc).unwrap().with_head(head).with_iou_head(iou_head);
    let m = FoloV2Model::with_rng(cfg, &mut Rng::seed(13)).unwrap();
    let rng = &mut Rng::seed(29);
    {
        let _g = no_grad();
        for t in m.named_tensors() {
            let n = t.tensor.numel();
            if t.name.ends_with("running_mean") {
                t.tensor.copy_from(&Tensor::rand_uniform([n], -0.2, 0.2, rng)).unwrap();
            } else if t.name.ends_with("running_var") {
                t.tensor.copy_from(&Tensor::rand_uniform([n], 0.5, 1.5, rng)).unwrap();
            } else if t.name.contains("pad_p") && t.name.ends_with(".weight") {
                t.tensor
                    .copy_from(&Tensor::rand_uniform(t.tensor.shape().clone(), -0.15, 0.15, rng))
                    .unwrap();
            } else if (t.name.contains("head.cls.") || t.name.contains("head.o2o."))
                && t.name.ends_with(".out.bias")
            {
                t.tensor.copy_from(&t.tensor.zeros_like().unwrap().add_scalar(cls_bias).unwrap()).unwrap();
            }
        }
    }
    let path = TestFile::new(&format!("v2-gpu-{}-{nc}-{iou_head}", head.as_str()), "m.folo");
    m.save(&path).unwrap();
    FoloV2Model::from_file_for_inference(&ModelFile::open(&path).unwrap(), dev, dt).unwrap()
}

fn finish_v2(m: &FoloV2Model, x: &Tensor, nms: &NmsConfig) -> Vec<Vec<Detection>> {
    m.predict_candidates(x, nms).unwrap().iter().map(|c| m.finish_candidates(c, nms)).collect()
}

#[track_caller]
fn check_v2_lazy_vs_dense(m: &FoloV2Model, x: &Tensor, nms: &NmsConfig, what: &str) {
    assert!(m.candidates_first_applies(x.device(), nms), "{what}");
    let want = {
        let _g = no_grad();
        m.forward(x).unwrap().detections(nms, 0.0).unwrap()
    };
    assert_batch_det_bits_eq(&finish_v2(m, x, nms), &want, what);
}

#[test]
fn v2_gpu_lazy_head_matches_dense_bit_for_bit_f32_and_f16() {
    let Some((dev, ctx, _guard)) = gpu_with_tc(true) else { return };
    let mut dtypes = vec![DType::F32];
    if ctx.caps().shader_f16 {
        dtypes.push(DType::F16);
    }
    for dt in dtypes {
        for head in [HeadMode::O2m, HeadMode::O2o] {
            let m = v2_model(5, head, false, dev, dt, -0.4);
            let mut rng = Rng::seed(7);
            let x = on_dev(&Tensor::rand_uniform([2, 3, 160, 160], 0.0, 1.0, &mut rng), dev)
                .to_dtype(dt)
                .unwrap();
            for conf in [0.9999, 0.45, 0.35, 0.001] {
                let nms =
                    NmsConfig { conf, iou: 1.0, max_det: 1000, multi_label: false, ..NmsConfig::default() };
                check_v2_lazy_vs_dense(&m, &x, &nms, &format!("{dt:?} {} conf={conf}", head.as_str()));
            }
            for (fusion, score) in [
                (BoxFusion::Dfl, ScoreRule::None),
                (BoxFusion::Sebf, ScoreRule::Elc),
                (BoxFusion::Dfl, ScoreRule::DflConsensus),
            ] {
                let nms = NmsConfig {
                    conf: 0.38,
                    iou: 0.7,
                    max_det: 100,
                    multi_label: false,
                    fusion,
                    score,
                    ..NmsConfig::default()
                };
                check_v2_lazy_vs_dense(
                    &m,
                    &x,
                    &nms,
                    &format!("{dt:?} {} {fusion:?} {score:?}", head.as_str()),
                );
            }
            let x_big = on_dev(&Tensor::rand_uniform([1, 3, 320, 320], 0.0, 1.0, &mut rng), dev)
                .to_dtype(dt)
                .unwrap();
            let ovf =
                NmsConfig { conf: 0.0, iou: 0.7, max_det: 300, multi_label: false, ..NmsConfig::default() };
            check_v2_lazy_vs_dense(&m, &x_big, &ovf, &format!("{dt:?} {} ovf", head.as_str()));

            assert_eq!(m.plan_replays(), 0);
            m.set_forward_plans(true);
            let plan_nms = NmsConfig {
                conf: 0.38,
                iou: 0.7,
                max_det: 100,
                multi_label: false,
                fusion: BoxFusion::Sebf,
                score: ScoreRule::DflConsensus,
                ..NmsConfig::default()
            };
            let want = {
                let _g = no_grad();
                m.forward(&x).unwrap().detections(&plan_nms, 0.0).unwrap()
            };
            let before = m.plan_replays();
            for step in 0..4 {
                assert_batch_det_bits_eq(
                    &finish_v2(&m, &x, &plan_nms),
                    &want,
                    &format!("{dt:?} {} step {step}", head.as_str()),
                );
            }
            assert!(m.plan_replays() - before >= 2, "{:?}", m.plan_refusal());
        }
    }
}

#[test]
fn quality_decode_keeps_finite_soft_winners_and_tiny_fused_probabilities() {
    use folo_vision::model::v2::HeadOutputV2;
    use folo_vision::nms::NmsKind;

    let Some((dev, _, _guard)) = gpu_with_tc(false) else { return };
    let _g = no_grad();
    let x = rand_input([1, 3, 64, 64], 182, dev, DType::F32);
    let m = v2_model(2, HeadMode::O2m, true, dev, DType::F32, 0.0);
    let mut out = m.forward(&x).unwrap();
    let a = out.num_anchors();
    let mut cls = vec![-1000.0f32; 2 * a];
    cls[0] = f32::NAN;
    cls[a] = 0.0;
    out.cls_raw = on_dev(&Tensor::from_vec(cls, [1, 2, a]).unwrap(), dev);
    out.iou_raw = Some(on_dev(&Tensor::from_vec(vec![0.0f32; a], [1, 1, a]).unwrap(), dev));
    let alpha = DEFAULT_IOU_FUSION_ALPHA;
    for nms_kind in [NmsKind::SoftLinear, NmsKind::MatrixLinear] {
        let nms =
            NmsConfig { conf: 0.7, per_class_conf: Some([(1, 0.4)].into()), nms_kind, ..Default::default() };
        assert!(!HeadOutputV2::gpu_iou_candidates_apply(out.mode, &nms, alpha));
        let detections = out.detections(&nms, alpha).unwrap();
        assert_eq!(detections[0].len(), 1);
        assert_eq!((detections[0][0].class, detections[0][0].score), (1, 0.5));
        assert_batch_det_bits_eq(
            &finish_v2(&m, &x, &nms),
            &m.forward(&x).unwrap().detections(&nms, alpha).unwrap(),
            "soft fallback",
        );
    }
    let mut cls = vec![-1000.0f32; 2 * a];
    cls[0] = 0.0;
    out.cls_raw = on_dev(&Tensor::from_vec(cls, [1, 2, a]).unwrap(), dev);
    out.iou_raw = Some(on_dev(&Tensor::from_vec(vec![-90.0f32; a], [1, 1, a]).unwrap(), dev));
    let nms = NmsConfig { conf: 1e-21, ..Default::default() };
    let dets = out.detections(&nms, alpha).unwrap();
    assert_eq!(dets[0].len(), 1);
    assert!(dets[0][0].score > 1e-20);

    // An inclusive calibration cutoff can equal the exact validation score.
    // For this logit the compact shader rounds two ULPs lower on some devices.
    out.iou_raw = Some(on_dev(&Tensor::from_vec(vec![-0.1875f32; a], [1, 1, a]).unwrap(), dev));
    let score = out.decode_images(alpha).unwrap()[0].1[0];
    let inclusive = NmsConfig {
        conf: 0.7,
        per_class_conf: Some([(0, score)].into()),
        conf_inclusive: true,
        ..Default::default()
    };
    assert!(!HeadOutputV2::gpu_iou_candidates_apply(out.mode, &inclusive, alpha));
    let dets = out.detections(&inclusive, alpha).unwrap();
    assert_eq!(dets[0].len(), 1);
    assert_eq!((dets[0][0].class, dets[0][0].score), (0, score));
}

#[test]
fn quality_candidates_apply_class_filters_before_returning_parallel_statistics() {
    let Some((dev, _, _guard)) = gpu_with_tc(false) else { return };
    let _g = no_grad();
    let m = v2_model(4, HeadMode::O2m, true, dev, DType::F32, 0.0);
    m.set_forward_plans(true);
    // The larger P3 level has 1,296 sites for 1,024 slots, forcing dense recovery.
    for side in [128, 288] {
        let x = rand_input([1, 3, side, side], 32, dev, DType::F32);
        let nms = NmsConfig {
            conf: 0.01,
            fusion: BoxFusion::Sebf,
            score: ScoreRule::DflRepulse,
            ..Default::default()
        };
        let all = m.predict_candidates(&x, &nms).unwrap().pop().unwrap();
        assert_eq!(all.cands.len(), 21 * (side / 32).pow(2));
        let first = all.cands[0].class;
        let other = all.cands.iter().find(|c| c.class != first).unwrap().class;
        for filtered in [
            NmsConfig { classes: Some(vec![other]), ..nms.clone() },
            // Calibrated scoring intentionally caps pre-NMS thresholds at 0.10.
            NmsConfig { per_class_conf: Some([(first, 1.0)].into()), score: ScoreRule::None, ..nms.clone() },
        ] {
            let out = m.predict_candidates(&x, &filtered).unwrap().pop().unwrap();
            let indices: Vec<_> = all
                .cands
                .iter()
                .enumerate()
                .filter_map(|(i, c)| {
                    let allowed = filtered.classes.as_ref().is_none_or(|ids| ids.contains(&c.class));
                    (allowed && c.score > filtered.candidate_conf_for_class(c.class)).then_some(i)
                })
                .collect();
            assert!(!indices.is_empty() && indices.len() < all.cands.len());
            assert_eq!(out.cands, indices.iter().map(|&i| all.cands[i]).collect::<Vec<_>>());
            macro_rules! aligned {
                ($field:ident) => {{
                    let before = all.$field.as_ref().unwrap();
                    assert_eq!(
                        out.$field.as_ref().unwrap(),
                        &indices.iter().map(|&i| before[i]).collect::<Vec<_>>()
                    );
                }};
            }
            aligned!(precisions);
            if filtered.score == ScoreRule::DflRepulse {
                aligned!(entropies);
                aligned!(strides);
            }
        }
    }
}

#[test]
fn small_iou_heads_replay_dense_scores_at_class_cutoffs() {
    let Some((dev, _, _guard)) = gpu_with_tc(false) else { return };
    let _g = no_grad();
    let x = on_dev(&Tensor::rand_uniform([1, 3, 128, 128], 0.0, 1.0, &mut Rng::seed(92)), dev);
    for mode in [HeadMode::O2m, HeadMode::O2o] {
        let m = v2_model(4, mode, true, dev, DType::F32, 0.0);
        m.set_forward_plans(true);
        let dense = m.forward(&x).unwrap();
        let alpha = DEFAULT_IOU_FUSION_ALPHA;
        let mut nms = NmsConfig { conf: 0.01, max_det: 40, ..NmsConfig::default() };
        let probe = dense.detections(&nms, alpha).unwrap();
        let best = &probe[0][0];
        nms.per_class_conf = Some([(best.class, best.score)].into());
        for inclusive in [false, true, false] {
            nms.conf_inclusive = inclusive;
            let want = dense.detections(&nms, alpha).unwrap();
            // Exercise both compact and validation-compatible dense replay, including
            // the return to the original strict floor.
            let before = m.plan_replays();
            for _ in 0..3 {
                assert_batch_det_bits_eq(&finish_v2(&m, &x, &nms), &want, "small IoU head");
            }
            assert!(m.plan_replays() > before, "{:?}", m.plan_refusal());
        }
        if mode == HeadMode::O2m {
            // Switching DFL statistics changes the recorded output layout.
            let stats = NmsConfig { fusion: BoxFusion::Sebf, score: ScoreRule::DflConsensus, ..nms.clone() };
            let want = dense.detections(&stats, alpha).unwrap();
            let before = m.plan_replays();
            for _ in 0..3 {
                assert_batch_det_bits_eq(&finish_v2(&m, &x, &stats), &want, "planned IoU and DFL");
            }
            assert!(m.plan_replays() > before, "{:?}", m.plan_refusal());
            let plain = dense.detections(&nms, alpha).unwrap();
            assert_batch_det_bits_eq(&finish_v2(&m, &x, &nms), &plain, "restored plain IoU");
        }
    }
}

#[test]
fn v2_gpu_forward_plans_dense_iou_head_and_predictor_parity() {
    let Some((dev, _, _guard)) = gpu_with_tc(true) else { return };
    let m_gpu = v2_model(4, HeadMode::O2o, true, dev, DType::F32, -0.2);
    let mut m_cpu = m_gpu.fused_eval_clone().unwrap();
    m_cpu.to_device(Device::Cpu).unwrap();
    assert!(m_gpu.candidates_first_applies(dev, &NmsConfig::default()));

    let x_cpu = Tensor::rand_uniform([1, 3, 128, 128], 0.0, 1.0, &mut Rng::seed(91));
    let x_gpu = on_dev(&x_cpu, dev);
    let eval_tri = |m: &FoloV2Model, x: &Tensor| -> [Vec<f32>; 3] {
        let _g = no_grad();
        let o = m.forward(x).unwrap();
        [f32s(&o.box_raw), f32s(&o.cls_raw), f32s(o.iou_raw.as_ref().unwrap())]
    };
    let (ref_gpu, ref_cpu) = (eval_tri(&m_gpu, &x_gpu), eval_tri(&m_cpu, &x_cpu));
    for (g, c) in ref_gpu.iter().zip(&ref_cpu) {
        assert_eq!(g.len(), c.len());
        assert!(g.iter().zip(c).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) < 2e-3);
    }
    assert_eq!(m_gpu.plan_replays(), 0);
    m_gpu.set_forward_plans(true);
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    for _ in 0..4 {
        let got = eval_tri(&m_gpu, &x_gpu);
        (0..3).for_each(|k| assert_eq!(bits(&got[k]), bits(&ref_gpu[k])));
    }
    assert!(m_gpu.plan_replays() >= 2, "{:?}", m_gpu.plan_refusal());

    let mut m_mut = v2_model(3, HeadMode::O2m, false, dev, DType::F32, -0.3);
    m_mut.set_forward_plans(true);
    let mut_nms = NmsConfig { conf: 0.35, iou: 0.7, max_det: 100, ..NmsConfig::default() };
    let eval_both = |m: &FoloV2Model| {
        let _g = no_grad();
        (f32s(&m.forward(&x_gpu).unwrap().box_raw), finish_v2(m, &x_gpu, &mut_nms))
    };
    (0..3).for_each(|_| {
        let _ = eval_both(&m_mut);
    });
    let (b0, c0) = eval_both(&m_mut);
    m_mut.head.levels[0].box_branch.conv0.act = folo_nn::Activation::Identity;
    let (bp, cp) = eval_both(&m_mut);
    m_mut.set_forward_plans(false);
    let (bu, cu) = eval_both(&m_mut);
    assert!(
        b0 != bu && bp == bu && det_bits(&c0[0]) != det_bits(&cu[0]) && det_bits(&cp[0]) == det_bits(&cu[0])
    );

    let img = Image::new(128, 96, [120, 120, 120]);
    let pcfg = PredictConfig { imgsz: 128, conf: 0.35, ..PredictConfig::default() };
    for iou_head in [false, true] {
        let mg = v2_model(3, HeadMode::O2m, iou_head, dev, DType::F32, -0.3);
        let mut mc = mg.fused_eval_clone().unwrap();
        mc.to_device(Device::Cpu).unwrap();
        let (pg, pc) =
            (Predictor::new_v2(mg, pcfg.clone()).unwrap(), Predictor::new_v2(mc, pcfg.clone()).unwrap());
        let (ref_pred, first) = (pc.predict(&img).unwrap(), pg.predict(&img).unwrap());
        for _ in 1..4 {
            assert_eq!(det_bits(&pg.predict(&img).unwrap().detections), det_bits(&first.detections));
        }
        assert!(pg.detector().plan_replays() >= 2, "{:?}", pg.detector().plan_refusal());
        let top_k = first.detections.len().min(ref_pred.detections.len()).min(5);
        assert!(top_k > 0);
        assert_dets_close(
            &first.detections[..top_k],
            &ref_pred.detections[..top_k],
            2e-3,
            0.25,
            "v2 gpu vs cpu",
        );
        let _ = DEFAULT_IOU_FUSION_ALPHA;
    }
}

#[test]
fn v2_gpu_distillation_with_iou_head_and_teacher_plans() {
    let Some((_, _, _guard)) = gpu_with_tc(true) else { return };
    let dir = TestDir::new("gpu-v2-distill");
    let data = || synth_data(10, 2, 64, 5, 3);

    let t_cfg = FoloV2Config::new("n", 2).unwrap().with_head(HeadMode::O2o).with_iou_head(true);
    let mut t_model = FoloV2Model::with_rng(t_cfg, &mut Rng::seed(41)).unwrap();
    t_model.set_classes(vec!["circle".into(), "square".into()]).unwrap();
    let t_path = dir.join("v2-teacher.folo");
    t_model.save(&t_path).unwrap();
    let t_str = t_path.to_string_lossy().into_owned();

    let base = TrainConfig {
        arch: "folo2-n".into(),
        imgsz: 64,
        device: "gpu".into(),
        workers: 1,
        ..gpu_train_cfg(1, 2, 2, false)
    };
    let ckpt_seed = dir.join("v2-iou-seed.folo");
    save_v2_iou_seed_checkpoint(&ckpt_seed, &base, &data());

    let run = |bckd_gamma: f32, gt_verify: bool| -> Vec<f32> {
        let mut d = DistillConfig::new(&t_str);
        (d.bckd_gamma, d.gt_verify) = (bckd_gamma, gt_verify);
        let over = ResumeOverrides { distill: Some(d), ..ResumeOverrides::default() };
        let mut tr = Trainer::resume(&ckpt_seed, data(), TrainOptions::default(), over).unwrap();
        assert!(tr.model_v2().unwrap().config().iou_head && tr.run().unwrap().epochs_completed == 1);
        f32s(&tr.detector().named_tensors()[0].tensor)
    };
    let (w_plain, w_ctx) = (run(0.0, false), run(0.5, true));
    assert!(w_plain.iter().all(|v| v.is_finite()) && w_ctx.iter().all(|v| v.is_finite()) && w_plain != w_ctx);
}
