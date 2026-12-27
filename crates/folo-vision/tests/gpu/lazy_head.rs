//! Candidate-first prediction on the GPU (v1 & v2, `docs/MODEL.md` §9.5), fused `dfl_stats.wgsl`,
//! `per_class_conf` / `conf_inclusive`, v2 dense `ForwardPlans` + `iou_head` + `Predictor`, and v2 GPU distillation.

use std::collections::BTreeMap;

use crate::common::gpu::{
    det_bits, f32s, folo_infer, gpu_modes, gpu_train_cfg, gpu_with_tc, on_dev, rand_input, synth_data,
};
use crate::common::{
    assert_batch_det_bits_eq, assert_bits_eq, assert_dets_close, lazy_dets_v2 as finish_v2,
    save_v2_iou_seed_checkpoint,
};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_nn::Module;
use folo_nn::io::ModelFile;
use folo_test_support::{TestDir, TestFile};
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, FoloV2Config, FoloV2Model, HeadOutputV2};
use folo_vision::model::{FoloModel, HeadMode, HeadOutput, ImageCandidates};
use folo_vision::nms::{Detection, NmsConfig, NmsKind};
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
        ..Default::default()
    }
}
fn sorted_scores_desc(cls: &[f32], img: usize, nc: usize, an: usize, limit: usize) -> Vec<f32> {
    let mut best: Vec<f32> = (0..limit)
        .map(|j| {
            1.0 / (1.0
                + (-(0..nc).map(|c| cls[(img * nc + c) * an + j]).fold(f32::NEG_INFINITY, f32::max)).exp())
        })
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
    let dfl = nms.fusion.wants_side_precision() && m.head_mode() == HeadMode::O2m;
    for (i, c) in got.iter().enumerate() {
        if !dfl {
            assert_eq!(c.precisions, None, "{what}");
            continue;
        }
        let p = c.precisions.as_ref().unwrap();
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

fn check(m: &FoloModel, x: &Tensor, what: &str, fusion: BoxFusion, score: ScoreRule) -> usize {
    let _g = no_grad();
    let dense = m.forward(x).unwrap();
    let (b, nc, a) = (dense.batch(), dense.num_classes, dense.num_anchors());
    let cls = f32s(&dense.cls_raw.to_dtype(DType::F32).unwrap());
    let mut best: Vec<f32> = (0..b).flat_map(|img| sorted_scores_desc(&cls, img, nc, a, a)).collect();
    best.sort_by(f32::total_cmp);
    let at = |q: f64| best[((best.len() as f64 * q) as usize).min(best.len() - 1)];
    let (mut compared, mut changed) = (0, 0);
    let mut confs = vec![best[best.len() - 1] + 1e-3, at(0.95), at(0.7), best[0] - 1e-3];
    if score.is_calibrated() {
        confs.push(0.05);
    }
    for conf in confs {
        let nms = nms_full(conf, fusion, score);
        assert!(m.candidates_first_applies(x.device(), &nms), "{what}");
        let want = dense.detections(&nms).unwrap();
        let cands = m.predict_candidates(x, &nms).unwrap();
        if fusion.wants_side_precision() {
            check_precisions(m, &cands, &dense.side_precisions().unwrap(), &nms, what);
        }
        let got = finish_all(m, &cands, &nms);
        assert_batch_det_bits_eq(&got, &want, what);
        compared += want.iter().map(Vec::len).sum::<usize>();
        if score != ScoreRule::None {
            let off = dense.detections(&NmsConfig { score: ScoreRule::None, ..nms }).unwrap();
            changed += got.iter().zip(&off).filter(|(on, off)| det_bits(on) != det_bits(off)).count();
        }
    }
    assert!(score == ScoreRule::None || changed > 0, "{what}: {score:?} changed nothing");
    compared
}

#[test]
fn v1_gpu_candidates_first_fusion_dfl_stats_per_class_and_mixed_overflow() {
    let Some((dev, ctx, _g)) = gpu_with_tc(true) else { return };

    // 1. O2M + O2O across f32/f16/TC + BoxFusion + ScoreRule
    for (dt, on) in gpu_modes(&ctx, None) {
        ctx.set_tensor_cores(on);
        for head in ["o2m", "o2o"] {
            let m = folo_infer(3, head, dev, dt, 0.0, "lazy-gpu");
            for (dims, seed) in [([2, 3, 320, 320], 1), ([1, 3, 384, 640], 2)] {
                let x = rand_input(dims, seed, dev, dt);
                assert!(
                    check(&m, &x, &format!("{head} {dt:?} tc={on}"), BoxFusion::None, ScoreRule::None) > 0
                );
            }
        }
        let m = folo_infer(3, "o2m", dev, dt, 0.0, "lazy-gpu");
        let x = rand_input([1, 3, 384, 640], 5, dev, dt);
        for (fusion, score) in [
            (BoxFusion::Vote, ScoreRule::Consensus),
            (BoxFusion::Dfl, ScoreRule::Elc),
            (BoxFusion::Dfl, ScoreRule::DflConsensus),
            (BoxFusion::Dfl, ScoreRule::DflRepulse),
            (BoxFusion::Sebf, ScoreRule::DflCgr),
            (BoxFusion::Sebf, ScoreRule::DflLoop),
            (BoxFusion::Sebf, ScoreRule::DflRank),
        ] {
            assert!(check(&m, &x, &format!("{dt:?} {fusion:?}+{score:?}"), fusion, score) > 0);
        }
        assert_eq!(ctx.tensor_cores(), on);
    }
    ctx.set_tensor_cores(false);

    // 2. Mixed overflow/fit batch + 1-cand + O2O invariance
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
    let m_low = folo_infer(3, "o2m", dev, DType::F32, -2.6, "lazy-gpu-low");
    let dense_low = m_low.forward(&x).unwrap();
    let (conf_low, (over, fit)) = split(&dense_low);
    let nms_low = nms_full(conf_low, BoxFusion::Dfl, ScoreRule::DflConsensus);
    let got_low = assert_matches_dense(&m_low, &x, &dense_low, &nms_low, "mixed DFL-consensus");
    let cnt = |i: usize| got_low[i].cands.iter().filter(|c| (c.anchor as usize) < p3).count();
    assert!(cnt(over) > 1024 && cnt(fit) <= 1024);
    check_precisions(&m_low, &got_low, &dense_low.side_precisions().unwrap(), &nms_low, "low DFL");
    let got_rep = assert_matches_dense(
        &m_low,
        &x,
        &dense_low,
        &nms_full(conf_low, BoxFusion::Dfl, ScoreRule::DflRepulse),
        "DFL-repulse",
    );
    assert!(got_rep.iter().all(|ic| ic.entropies.as_ref().unwrap().len() == ic.cands.len()
        && ic.strides.as_ref().unwrap().len() == ic.cands.len()));
    let m_o2o = folo_infer(3, "o2o", dev, DType::F32, 0.0, "lazy-gpu");
    let d0 = m_o2o.predict_raw(&x, &NmsConfig { conf: 0.25, ..Default::default() }).unwrap();
    let d1 = m_o2o
        .predict_raw(&x, &NmsConfig { conf: 0.25, score: ScoreRule::DflRepulse, ..Default::default() })
        .unwrap();
    assert_eq!(det_bits(&d0.images[0].detections), det_bits(&d1.images[0].detections));

    // 3. per_class_conf & conf_inclusive bit-exact parity
    let x128 = rand_input([2, 3, 128, 128], 77, dev, DType::F32);
    let map = BTreeMap::from([(0, 0.58), (1, 0.42)]);
    for (tag, md) in [("o2m", &m), ("o2o", &m_o2o)] {
        md.set_forward_plans(true);
        let dense = md.forward(&x128).unwrap();
        for inc in [false, true] {
            let nms = NmsConfig {
                conf: 0.50,
                iou: 0.65,
                max_det: 12,
                per_class_conf: Some(map.clone()),
                conf_inclusive: inc,
                ..Default::default()
            };
            assert_matches_dense(md, &x128, &dense, &nms, &format!("{tag} inc={inc}"));
        }
    }

    // 4. Fused dfl_stats.wgsl parity vs CPU (including NaN/Inf)
    let (b, rm, an) = (2usize, 16usize, 137usize);
    let mut raw = f32s(&Tensor::rand_uniform([b, 4 * rm, an], -6.0, 6.0, &mut Rng::seed(91)));
    let idx = |img: usize, side: usize, bin: usize, anc: usize| ((img * 4 + side) * rm + bin) * an + anc;
    (raw[idx(0, 1, 4, 3)], raw[idx(1, 2, 2, 5)], raw[idx(0, 0, 0, 7)]) =
        (f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
    let raw_cpu = Tensor::from_vec(raw, [b, 4 * rm, an]).unwrap();
    let mut dtypes = vec![DType::F32];
    if ctx.caps().shader_f16 {
        dtypes.push(DType::F16);
    }
    for dt in dtypes {
        let raw_dt = raw_cpu.to_dtype(dt).unwrap();
        let (ref_f32, raw_gpu) = (f32s(&raw_dt.to_dtype(DType::F32).unwrap()), on_dev(&raw_dt, dev));
        for (want_m, want_e) in [(true, false), (false, true), (true, true)] {
            let out = folo_gpu::detect::dfl_stats(&raw_gpu, rm, want_m, want_e).unwrap().unwrap();
            let (ch, got) = ((if want_m { 8 } else { 0 }) + usize::from(want_e), f32s(&out));
            for img in 0..b {
                for anc in 0..an {
                    let (mut esum, mut enan) = (0.0f32, false);
                    for side in 0..4 {
                        let logits: Vec<f32> = (0..rm).map(|k| ref_f32[idx(img, side, k, anc)]).collect();
                        let (mean, var, ent) = folo_vision::decode::softmax_moments_and_entropy(&logits);
                        if want_m {
                            let (gm, gm2) =
                                (got[(img * ch + side) * an + anc], got[(img * ch + 4 + side) * an + anc]);
                            assert!(if mean.is_nan() {
                                gm.is_nan()
                            } else {
                                (gm - mean).abs() <= 2e-5 && ((gm2 - gm * gm).max(0.0) - var).abs() <= 1e-4
                            });
                        }
                        if ent.is_nan() {
                            enan = true;
                        } else {
                            esum += ent;
                        }
                    }
                    if want_e {
                        let ge = got[(img * ch + if want_m { 8 } else { 0 }) * an + anc];
                        assert!(if enan { ge.is_nan() } else { (ge - 0.25 * esum).abs() <= 3e-5 });
                    }
                }
            }
        }
    }
    // 5. Verify inline DFL stats eliminate `det_dfl_stats` on both candidate-first and dense decode.
    {
        let _g = no_grad();
        let nms_sebf = NmsConfig {
            conf: 0.25,
            iou: 0.78,
            fusion: BoxFusion::Sebf,
            score: ScoreRule::DflRank,
            ..Default::default()
        };
        let x160 = rand_input([2, 3, 160, 160], 103, dev, DType::F32);
        let dense = m.forward(&x160).unwrap();
        let (cands, lazy_ops) = trace_ops(&ctx, || m.predict_candidates(&x160, &nms_sebf).unwrap());
        assert!(
            lazy_ops.contains(&"sites_decode") && !lazy_ops.contains(&"det_dfl_stats"),
            "candidate-first SEBF+DFL-Rank should inline DFL stats: {lazy_ops:?}"
        );
        let (dense_dets, dense_ops) = trace_ops(&ctx, || dense.detections(&nms_sebf).unwrap());
        assert!(
            dense_ops.contains(&"detect") && !dense_ops.contains(&"det_dfl_stats"),
            "dense SEBF+DFL-Rank should inline DFL stats: {dense_ops:?}"
        );
        assert_batch_det_bits_eq(&finish_all(&m, &cands, &nms_sebf), &dense_dets, "inline SEBF+DFL-Rank");
    }

    ctx.set_tensor_cores(true);
    assert!(ctx.kernels_without_registry().is_empty());
}

fn trace_ops<T>(ctx: &folo_gpu::GpuContext, f: impl FnOnce() -> T) -> (T, Vec<&'static str>) {
    ctx.trace_begin();
    let out = f();
    let ops = ctx.trace_end().into_iter().map(|o| o.name).collect();
    (out, ops)
}

// ---- FOLO v2-Iso GPU parity ----

fn v2_model(nc: usize, head: HeadMode, iou_head: bool, dev: Device, dt: DType, cls_bias: f32) -> FoloV2Model {
    let mut cfg = FoloV2Config::new("n", nc).unwrap().with_head(head).with_iou_head(iou_head);
    // Exercise signed distances through sparse, overflow and dense decode on the dual head.
    if head == HeadMode::O2o && !iou_head {
        cfg.dfl_margin = 4;
    }
    let m = FoloV2Model::with_rng(cfg, &mut Rng::seed(13)).unwrap();
    let mut rng = Rng::seed(29);
    {
        let _g = no_grad();
        for t in m.named_tensors() {
            let fill = if t.name.ends_with("running_mean") {
                Some((-0.2, 0.2))
            } else if t.name.ends_with("running_var") {
                Some((0.5, 1.5))
            } else if t.name.contains("pad_p") && t.name.ends_with(".weight") {
                Some((-0.15, 0.15))
            } else {
                None
            };
            if let Some((lo, hi)) = fill {
                t.tensor
                    .copy_from(&Tensor::rand_uniform(t.tensor.shape().clone(), lo, hi, &mut rng))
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
fn v2_gpu_lazy_head_iou_head_plans_predictor_and_distillation() {
    let Some((dev, ctx, _guard)) = gpu_with_tc(true) else { return };
    let mut dtypes = vec![DType::F32];
    if ctx.caps().shader_f16 {
        dtypes.push(DType::F16);
    }

    // 1. v2 lazy head f32/f16 + O2M/O2O + fusion/score + overflow + ForwardPlans replay
    for dt in dtypes {
        for head in [HeadMode::O2m, HeadMode::O2o] {
            let m = v2_model(5, head, false, dev, dt, -0.4);
            let x = rand_input([2, 3, 160, 160], 7, dev, dt);
            for conf in [0.9999, 0.45, 0.001] {
                check_v2_lazy_vs_dense(
                    &m,
                    &x,
                    &NmsConfig { conf, iou: 1.0, max_det: 1000, ..Default::default() },
                    &format!("{dt:?} {head:?}"),
                );
            }
            for (fusion, score) in [
                (BoxFusion::Dfl, ScoreRule::None),
                (BoxFusion::Sebf, ScoreRule::Elc),
                (BoxFusion::Dfl, ScoreRule::DflConsensus),
            ] {
                check_v2_lazy_vs_dense(
                    &m,
                    &x,
                    &NmsConfig { conf: 0.38, iou: 0.7, max_det: 100, fusion, score, ..Default::default() },
                    "v2 fusion",
                );
            }
            let x_big = rand_input([1, 3, 320, 320], 8, dev, dt);
            check_v2_lazy_vs_dense(
                &m,
                &x_big,
                &NmsConfig { conf: 0.0, iou: 0.7, max_det: 300, ..Default::default() },
                "v2 ovf",
            );

            m.set_forward_plans(true);
            let plan_nms = NmsConfig {
                conf: 0.38,
                iou: 0.7,
                max_det: 100,
                fusion: BoxFusion::Sebf,
                score: ScoreRule::DflConsensus,
                ..Default::default()
            };
            let want = {
                let _g = no_grad();
                m.forward(&x).unwrap().detections(&plan_nms, 0.0).unwrap()
            };
            let before = m.plan_replays();
            (0..4).for_each(|_| assert_batch_det_bits_eq(&finish_v2(&m, &x, &plan_nms), &want, "v2 plan"));
            assert!(m.plan_replays() - before >= 2);
        }
    }

    // 2. Quality/IoU-head decode edge cases (NaN soft/matrix winner, tiny prob, inclusive ULP cutoff, class-filtered parallel stats, small IoU plan replay)
    {
        let _g = no_grad();
        let x64 = rand_input([1, 3, 64, 64], 182, dev, DType::F32);
        let mq = v2_model(2, HeadMode::O2m, true, dev, DType::F32, 0.0);
        let mut out = mq.forward(&x64).unwrap();
        let a = out.num_anchors();
        let mut cls = vec![-1000.0f32; 2 * a];
        (cls[0], cls[a]) = (f32::NAN, 0.0);
        out.cls_raw = on_dev(&Tensor::from_vec(cls, [1, 2, a]).unwrap(), dev);
        out.iou_raw = Some(on_dev(&Tensor::from_vec(vec![0.0f32; a], [1, 1, a]).unwrap(), dev));
        let alpha = DEFAULT_IOU_FUSION_ALPHA;
        for nms_kind in [NmsKind::SoftLinear, NmsKind::MatrixLinear] {
            let nms = NmsConfig {
                conf: 0.7,
                per_class_conf: Some([(1, 0.4)].into()),
                nms_kind,
                ..Default::default()
            };
            assert!(!HeadOutputV2::gpu_iou_candidates_apply(out.mode, &nms, alpha));
            let dets = out.detections(&nms, alpha).unwrap();
            assert_eq!((dets[0].len(), dets[0][0].class, dets[0][0].score), (1, 1, 0.5));
            assert_batch_det_bits_eq(
                &finish_v2(&mq, &x64, &nms),
                &mq.forward(&x64).unwrap().detections(&nms, alpha).unwrap(),
                "soft fallback",
            );
        }
        let mut cls2 = vec![-1000.0f32; 2 * a];
        cls2[0] = 0.0;
        out.cls_raw = on_dev(&Tensor::from_vec(cls2, [1, 2, a]).unwrap(), dev);
        out.iou_raw = Some(on_dev(&Tensor::from_vec(vec![-90.0f32; a], [1, 1, a]).unwrap(), dev));
        assert!(
            out.detections(&NmsConfig { conf: 1e-21, ..Default::default() }, alpha).unwrap()[0][0].score
                > 1e-20
        );
        out.iou_raw = Some(on_dev(&Tensor::from_vec(vec![-0.1875f32; a], [1, 1, a]).unwrap(), dev));
        let sc0 = out.decode_images(alpha).unwrap()[0].1[0];
        let inc = NmsConfig {
            conf: 0.7,
            per_class_conf: Some([(0, sc0)].into()),
            conf_inclusive: true,
            ..Default::default()
        };
        assert!(
            !HeadOutputV2::gpu_iou_candidates_apply(out.mode, &inc, alpha)
                && out.detections(&inc, alpha).unwrap()[0][0].score == sc0
        );

        // Class filters + parallel stats alignment on both compact (128) & dense-overflow (288)
        let mf = v2_model(4, HeadMode::O2m, true, dev, DType::F32, 0.0);
        mf.set_forward_plans(true);
        for side in [128, 288] {
            let xs = rand_input([1, 3, side, side], 32, dev, DType::F32);
            let nms = NmsConfig {
                conf: 0.01,
                fusion: BoxFusion::Sebf,
                score: ScoreRule::DflRepulse,
                ..Default::default()
            };
            let all = mf.predict_candidates(&xs, &nms).unwrap().pop().unwrap();
            let first = all.cands[0].class;
            let other = all.cands.iter().find(|c| c.class != first).unwrap().class;
            for filtered in [
                NmsConfig { classes: Some(vec![other]), ..nms.clone() },
                NmsConfig {
                    per_class_conf: Some([(first, 1.0)].into()),
                    score: ScoreRule::None,
                    ..nms.clone()
                },
            ] {
                let out = mf.predict_candidates(&xs, &filtered).unwrap().pop().unwrap();
                let idx: Vec<_> = all
                    .cands
                    .iter()
                    .enumerate()
                    .filter_map(|(i, c)| {
                        (filtered.classes.as_ref().is_none_or(|ids| ids.contains(&c.class))
                            && c.score > filtered.candidate_conf_for_class(c.class))
                        .then_some(i)
                    })
                    .collect();
                assert_eq!(out.cands, idx.iter().map(|&i| all.cands[i]).collect::<Vec<_>>());
                assert_eq!(
                    out.precisions.as_ref().unwrap(),
                    &idx.iter().map(|&i| all.precisions.as_ref().unwrap()[i]).collect::<Vec<_>>()
                );
            }
        }

        // Small IoU-head dense replay across strict/inclusive/DFL transitions
        let x128 = on_dev(&Tensor::rand_uniform([1, 3, 128, 128], 0.0, 1.0, &mut Rng::seed(92)), dev);
        for mode in [HeadMode::O2m, HeadMode::O2o] {
            let mi = v2_model(4, mode, true, dev, DType::F32, 0.0);
            mi.set_forward_plans(true);
            let dense = mi.forward(&x128).unwrap();
            let mut nms = NmsConfig { conf: 0.01, max_det: 40, ..Default::default() };
            let best = &dense.detections(&nms, alpha).unwrap()[0][0];
            nms.per_class_conf = Some([(best.class, best.score)].into());
            for inc in [false, true, false] {
                nms.conf_inclusive = inc;
                let want = dense.detections(&nms, alpha).unwrap();
                let b0 = mi.plan_replays();
                (0..3)
                    .for_each(|_| assert_batch_det_bits_eq(&finish_v2(&mi, &x128, &nms), &want, "small IoU"));
                assert!(mi.plan_replays() > b0);
            }
        }
    }

    // 3. Dense v2 ForwardPlans (incl. O2O + IoU-head raw tensors) + activation mutation invalidation + Predictor GPU-vs-CPU parity
    {
        let _g = no_grad();
        let mo = v2_model(3, HeadMode::O2o, true, dev, DType::F32, -0.3);
        let mut mo_cpu = mo.fused_eval_clone().unwrap();
        mo_cpu.to_device(Device::Cpu).unwrap();
        let x_cpu = Tensor::rand_uniform([1, 3, 128, 128], 0.0, 1.0, &mut Rng::seed(90));
        let x_gpu = on_dev(&x_cpu, dev);
        let ref_c = mo_cpu.forward(&x_cpu).unwrap();
        mo.set_forward_plans(false);
        let unpl = mo.forward(&x_gpu).unwrap();
        for (tag, g, w) in [
            ("dense o2o iou box cpu", &unpl.box_raw, &ref_c.box_raw),
            ("dense o2o iou cls cpu", &unpl.cls_raw, &ref_c.cls_raw),
            ("dense o2o iou raw cpu", unpl.iou_raw.as_ref().unwrap(), ref_c.iou_raw.as_ref().unwrap()),
        ] {
            crate::common::gpu::close_slice(&f32s(g), &f32s(w), 2e-3, 1e-2, tag);
        }
        mo.set_forward_plans(true);
        let b0 = mo.plan_replays();
        for _ in 0..3 {
            let pl = mo.forward(&x_gpu).unwrap();
            assert_bits_eq(&pl.box_raw, &unpl.box_raw, "plan box");
            assert_bits_eq(&pl.cls_raw, &unpl.cls_raw, "plan cls");
            assert_bits_eq(pl.iou_raw.as_ref().unwrap(), unpl.iou_raw.as_ref().unwrap(), "plan iou");
        }
        assert!(mo.plan_replays() > b0);
    }
    let mut m_mut = v2_model(3, HeadMode::O2m, false, dev, DType::F32, -0.3);
    m_mut.set_forward_plans(true);
    let xg = rand_input([1, 3, 128, 128], 91, dev, DType::F32);
    let mut_nms = NmsConfig { conf: 0.35, iou: 0.7, max_det: 100, ..Default::default() };
    let eval_both = |m: &FoloV2Model| {
        let _g = no_grad();
        (f32s(&m.forward(&xg).unwrap().box_raw), finish_v2(m, &xg, &mut_nms))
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

    let img = Image::new(128, 96, [120; 3]);
    let pcfg = PredictConfig { imgsz: 128, conf: 0.35, ..Default::default() };
    for iou_head in [false, true] {
        let mg = v2_model(3, HeadMode::O2m, iou_head, dev, DType::F32, -0.3);
        let mut mc = mg.fused_eval_clone().unwrap();
        mc.to_device(Device::Cpu).unwrap();
        let (pg, pc) =
            (Predictor::new_v2(mg, pcfg.clone()).unwrap(), Predictor::new_v2(mc, pcfg.clone()).unwrap());
        let (ref_p, first) = (pc.predict(&img).unwrap(), pg.predict(&img).unwrap());
        (1..4).for_each(|_| {
            assert_eq!(det_bits(&pg.predict(&img).unwrap().detections), det_bits(&first.detections))
        });
        assert!(pg.detector().plan_replays() >= 2);
        let k = first.detections.len().min(ref_p.detections.len()).min(5);
        assert!(k > 0);
        assert_dets_close(&first.detections[..k], &ref_p.detections[..k], 2e-3, 0.25, "v2 gpu vs cpu");
    }

    // 4. v2 GPU distillation with iou_head & BCKD/GT-verify
    let dir = TestDir::new("gpu-v2-distill");
    let data = || synth_data(10, 2, 64, 5, 3);
    let mut tm = FoloV2Model::with_rng(
        FoloV2Config::new("n", 2).unwrap().with_head(HeadMode::O2o).with_iou_head(true),
        &mut Rng::seed(41),
    )
    .unwrap();
    tm.set_classes(vec!["circle".into(), "square".into()]).unwrap();
    let t_path = dir.join("v2-teacher.folo");
    tm.save(&t_path).unwrap();
    let base = TrainConfig {
        arch: "folo2-n".into(),
        imgsz: 64,
        device: "gpu".into(),
        workers: 1,
        ..gpu_train_cfg(1, 2, 2, false)
    };
    let ckpt = dir.join("v2-iou-seed.folo");
    save_v2_iou_seed_checkpoint(&ckpt, &base, &data());
    let run_kd = |g: f32, gv: bool| {
        let mut d = DistillConfig::new(t_path.to_string_lossy());
        (d.bckd_gamma, d.gt_verify) = (g, gv);
        let mut tr = Trainer::resume(
            &ckpt,
            data(),
            TrainOptions::default(),
            ResumeOverrides { distill: Some(d), ..Default::default() },
        )
        .unwrap();
        assert!(tr.model_v2().unwrap().config().iou_head && tr.run().unwrap().epochs_completed == 1);
        f32s(&tr.detector().named_tensors()[0].tensor)
    };
    let (wp, wc) = (run_kd(0.0, false), run_kd(0.5, true));
    assert!(wp.iter().all(|v| v.is_finite()) && wc.iter().all(|v| v.is_finite()) && wp != wc);
}

#[test]
fn v2_iou_inline_dfl_stats_and_batched_model_project_upcat2x_dispatch() {
    let Some((dev, ctx, _guard)) = gpu_with_tc(false) else { return };
    let _g = no_grad();
    let prev_tc = ctx.tensor_cores();
    ctx.set_tensor_cores(false);

    // 1. v2 iou_head SEBF+DFL-Rank runs `sites_decode_iou` inline without `det_dfl_stats`.
    let mi = v2_model(4, HeadMode::O2m, true, dev, DType::F32, 0.0);
    let x160 = rand_input([2, 3, 160, 160], 119, dev, DType::F32);
    let nms_sebf = NmsConfig {
        conf: 0.25,
        iou: 0.78,
        fusion: BoxFusion::Sebf,
        score: ScoreRule::DflRank,
        ..Default::default()
    };
    if mi.candidates_first_applies(dev, &nms_sebf) {
        let want_v2 = mi.forward(&x160).unwrap().detections(&nms_sebf, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        let (cands_v2, ops_v2) = trace_ops(&ctx, || mi.predict_candidates(&x160, &nms_sebf).unwrap());
        assert!(
            ops_v2.contains(&"sites_decode_iou") && !ops_v2.contains(&"det_dfl_stats"),
            "v2 iou_head SEBF+DFL-Rank should inline DFL stats: {ops_v2:?}"
        );
        let got_v2: Vec<_> = cands_v2.iter().map(|c| mi.finish_candidates(c, &nms_sebf)).collect();
        assert_batch_det_bits_eq(&got_v2, &want_v2, "v2 iou_head inline SEBF+DFL-Rank");
    }

    // 2. Model-level `project_upcat2x` & `sppf_maxpool3` dispatch at B = 2
    //    (384x384 -> coarse 12x12=144 & 24x24=576 >= 128 sites).
    let x384 = rand_input([2, 3, 384, 384], 121, dev, DType::F32);
    let check_neck_sppf = |tag: &str, run: &dyn Fn()| {
        let (_, ops) = trace_ops(&ctx, run);
        assert_eq!(
            ops.iter().filter(|&&n| n == "project_upcat2x").count(),
            2,
            "{tag} project_upcat2x: {ops:?}"
        );
        assert_eq!(ops.iter().filter(|&&n| n == "sppf_maxpool3").count(), 1, "{tag} sppf_maxpool3: {ops:?}");
    };
    let mut ms = FoloModel::new(folo_vision::model::ModelConfig::new("s", 4).unwrap()).unwrap();
    ms.eval();
    ms.fuse().unwrap();
    ms.to_device(dev).unwrap();
    check_neck_sppf("folo-s", &|| {
        let _ = ms.forward(&x384).unwrap();
    });
    for (tag, plus) in [("folo2-n", false), ("folo2-n-plus", true)] {
        let mut cfg = FoloV2Config::new("n", 4).unwrap();
        cfg.plus = plus;
        let mut mv2 = FoloV2Model::with_rng(cfg, &mut Rng::seed(123 + u64::from(plus))).unwrap();
        mv2.eval();
        mv2.fuse().unwrap();
        mv2.to_device(dev).unwrap();
        check_neck_sppf(tag, &|| {
            let _ = mv2.forward(&x384).unwrap();
        });
    }

    ctx.set_tensor_cores(prev_tc);
}

struct PreflightCapGuard(Option<u64>);

impl PreflightCapGuard {
    fn set(cap: u64) -> Self {
        Self(folo_gpu::set_storage_preflight_cap(Some(cap)))
    }
}

impl Drop for PreflightCapGuard {
    fn drop(&mut self) {
        folo_gpu::set_storage_preflight_cap(self.0);
    }
}

#[test]
fn tight_storage_limit_declines_inline_and_runs_chunked_fallbacks() {
    let Some((dev, ctx, _guard)) = gpu_with_tc(false) else { return };
    let _g = no_grad();
    let prev_tc = ctx.tensor_cores();
    ctx.set_tensor_cores(false);

    // 1. Dense fallback with tight cap (32 KiB):
    //    B = 2, A = 525 (160x160), conf = 0.0 -> all 1050 candidates survive (dense stats path).
    //    Compact 7-word = 29,408 B (class 32 KiB) fits; wide 16-word = 67,208 B declines;
    //    unchunked 9-ch F32 stats = 37,800 B (class 40 KiB) > 32 KiB -> splits into 2 x [1, 9, 525] chunks!
    let m = folo_infer(3, "o2m", dev, DType::F32, 0.0, "lazy-gpu-cap");
    let x2 = rand_input([2, 3, 160, 160], 211, dev, DType::F32);
    let dense_out = m.forward(&x2).unwrap();
    let nms_sebf = |conf| NmsConfig {
        conf,
        iou: 0.78,
        fusion: BoxFusion::Sebf,
        score: ScoreRule::DflRank,
        ..Default::default()
    };
    let nms_dense = nms_sebf(0.0);
    let want_dense = dense_out.detections(&nms_dense).unwrap();
    {
        let _cap = PreflightCapGuard::set(32 * 1024);
        let (got_dense, ops) = trace_ops(&ctx, || dense_out.detections(&nms_dense).unwrap());
        let dfl_dispatches = ops.iter().filter(|&&n| n == "det_dfl_stats").count();
        assert!(
            dfl_dispatches >= 2,
            "expected chunked dense det_dfl_stats fallback (>=2 dispatches), got {dfl_dispatches}: {ops:?}"
        );
        assert_batch_det_bits_eq(&got_dense, &want_dense, "dense chunked fallback parity");
    }

    // 2. Site decode fallback with tight cap (64 KiB):
    //    B = 4, 160x160 (caps [400, 100, 25], sum=525): compact 7-word = 58,832 B (class 64 KiB) fits;
    //    inline 8-word (entropy-only) = 67,232 B (class 80 KiB) declines, and old concatenated [out, sites]
    //    would have been 67,280 B (class 80 KiB > 64 KiB). New separate-buffer + chunked fallback fits cleanly!
    let x4 = rand_input([4, 3, 160, 160], 213, dev, DType::F32);
    let nms_sebf35 = nms_sebf(0.35);
    let nms_ent = NmsConfig { fusion: BoxFusion::None, score: ScoreRule::DflRepulse, ..nms_sebf35.clone() };
    if m.candidates_first_applies(dev, &nms_sebf35) {
        for (tag, nms) in [("v1 entropy-only", &nms_ent), ("v1 sebf+dfl-rank", &nms_sebf35)] {
            let want = finish_all(&m, &m.predict_candidates(&x4, nms).unwrap(), nms);
            let _cap = PreflightCapGuard::set(64 * 1024);
            let (cands, ops) = trace_ops(&ctx, || m.predict_candidates(&x4, nms).unwrap());
            assert!(
                ops.contains(&"sites_decode") && ops.contains(&"det_dfl_stats"),
                "{tag}: expected sites_decode + det_dfl_stats fallback under 64 KiB cap, got {ops:?}"
            );
            assert_batch_det_bits_eq(&finish_all(&m, &cands, nms), &want, tag);
        }

        // Also test FoloV2Model (iou_head = true) site decode fallback under 64 KiB cap.
        let mi = v2_model(4, HeadMode::O2m, true, dev, DType::F32, 0.0);
        let want_v2 = finish_v2(&mi, &x4, &nms_sebf35);
        let _cap = PreflightCapGuard::set(64 * 1024);
        let (got_v2, ops_v2) = trace_ops(&ctx, || finish_v2(&mi, &x4, &nms_sebf35));
        assert!(
            ops_v2.contains(&"sites_decode_iou") && ops_v2.contains(&"det_dfl_stats"),
            "v2 iou fallback expected sites_decode_iou + det_dfl_stats under 64 KiB cap, got {ops_v2:?}"
        );
        assert_batch_det_bits_eq(&got_v2, &want_v2, "v2 iou site fallback parity");
    }

    ctx.set_tensor_cores(prev_tc);
}

#[test]
fn v2_rank_iou_uses_class_only_gpu_candidates_and_original_anchor_logits() {
    use folo_vision::decode::make_anchors;
    use folo_vision::fusion::{LoadedRankTable, RankTable};
    use std::sync::Arc;

    let _lock = crate::common::gpu::gpu_lock();
    let Some((dev, ctx)) = crate::common::gpu::gpu() else { return };
    let _g = no_grad();
    let anchors = make_anchors(264, 264, &[8], 0.5);
    let (b, a) = (3, anchors.len());
    assert!(a > 1024);
    // Sparse, empty, then overflow. Class 1 fills the last image's records before the host
    // class filter. Only well-separated winners and one overlapping pair survive that filter.
    let mut cls = vec![-1000f32; b * 2 * a];
    cls[5 * a..].fill(-1.);
    let mut iou = vec![0f32; b * (a + 2)];
    for img in [0, 2] {
        let c = &mut cls[img * 2 * a..][..2 * a];
        let z = &mut iou[img * (a + 2) + 1..][..a];
        c[0] = f32::NAN;
        c[a] = 3.;
        c[7] = 2.;
        c[a + 7] = f32::NAN;
        c[8] = 1.;
        c[a - 1] = 1.5;
        c[540] = 0.25;
        z[7] = if img == 0 { 2. } else { -2. };
        z[8] = -0.5;
        z[a - 1] = -z[7];
        z[540] = f32::NAN;
    }
    let mut linear = [0.; 27];
    linear[25] = 0.5;
    linear[26] = 0.25;
    let rank = NmsConfig {
        conf: 0.05,
        iou: 0.78,
        fusion: BoxFusion::Sebf,
        score: ScoreRule::DflRank,
        classes: Some(vec![0]),
        rank_table: Some(Arc::new(LoadedRankTable::Iou(Box::new(RankTable {
            center: [0.; 27],
            gain: [1.; 27],
            bias: [0.; 12],
            output: [0.; 12],
            linear,
            shift: 0.,
            input: [[0.; 12]; 27],
        })))),
        ..Default::default()
    };
    let blend = NmsConfig {
        score: ScoreRule::Elc,
        fusion: BoxFusion::None,
        rank_table: None,
        iou_rank_blend: 0.5,
        ..rank.clone()
    };
    let cpu = HeadOutputV2 {
        box_raw: Tensor::zeros([b, 64, a]),
        cls_raw: Tensor::from_vec(cls, [b, 2, a]).unwrap(),
        iou_raw: Some(Tensor::from_vec(iou, [b, 1, a + 2]).unwrap()),
        aux_box_raw: vec![],
        mode: HeadMode::O2m,
        o2o: None,
        anchors,
        reg_max: 16,
        num_classes: 2,
    };
    let make_head = |device, dt| {
        let upload = |t: &Tensor| t.to_dtype(dt).unwrap().to_device(device).unwrap();
        HeadOutputV2 {
            box_raw: upload(&cpu.box_raw),
            cls_raw: upload(&cpu.cls_raw),
            iou_raw: Some(upload(cpu.iou_raw.as_ref().unwrap()).narrow(2, 1, a).unwrap()),
            ..cpu.clone()
        }
    };
    let reference = make_head(Device::Cpu, DType::F32);
    let check = |head: &HeadOutputV2, nms: &NmsConfig, compact: bool| {
        let want = HeadOutputV2 { mode: head.mode, ..reference.clone() }.detections(nms, 0.).unwrap();
        if compact && head.mode == HeadMode::O2m {
            assert_eq!(want.iter().map(Vec::len).collect::<Vec<_>>(), [3, 0, 3]);
            assert_ne!(want[0], want[2], "IoU logits must affect ranking");
        }
        ctx.trace_begin();
        let got = head.detections(nms, 0.).unwrap();
        let ops: Vec<_> = ctx.trace_end().iter().map(|op| op.name).collect();
        assert_eq!(ops.contains(&"detect"), compact, "{ops:?}");
        if compact {
            assert!(!ops.contains(&"softmax") && !ops.contains(&"det_dfl_stats"), "{ops:?}");
        }
        assert_eq!(got.len(), b);
        for (g, w) in got.iter().zip(&want) {
            assert_dets_close(g, w, 1e-4, 2e-2, "IoU ranking");
        }
    };
    for dt in [DType::F32, DType::F16] {
        if dt == DType::F16 && !ctx.caps().shader_f16 {
            continue;
        }
        let head = make_head(dev, dt);
        check(&head, &rank, true);
        check(&head, &blend, true);
        check(&HeadOutputV2 { mode: HeadMode::O2o, ..head }, &rank, true);
    }
    let head = make_head(dev, DType::F32);
    {
        // Even the seven-word records exceed this cap.
        let _cap = PreflightCapGuard::set(64 * 1024);
        check(&head, &rank, false);
    }
    check(&HeadOutputV2 { iou_raw: reference.iou_raw.clone(), ..head.clone() }, &rank, false);
    for nms in [
        NmsConfig { multi_label: true, ..rank.clone() },
        NmsConfig { conf_inclusive: true, ..rank.clone() },
        NmsConfig { conf: f32::MIN_POSITIVE, ..rank.clone() },
        NmsConfig { per_class_conf: Some([(1, f32::NAN)].into()), ..rank },
    ] {
        check(&head, &nms, false);
    }
}
