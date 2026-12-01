//! Candidate-first prediction on the GPU (docs/MODEL.md §9.5) against the dense GPU path, bit for bit: f32/f16
//! (regular & tensor cores), `o2m` and `o2o`, DFL box fusion & calibrated score rules, mixed fit/overflow batches,
//! 1-candidate sparse gather, fused `dfl_stats.wgsl`, and `per_class_conf` / `conf_inclusive`.

mod common;

use std::collections::BTreeMap;

use common::gpu::{det_bits, f32s, folo_infer, gpu_modes, gpu_with_tc, on_dev, rand_input};
use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::{FoloModel, HeadMode, HeadOutput, ImageCandidates};
use folo_vision::nms::{Detection, NmsConfig};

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
    let finished = finish_all(m, &got, nms);
    assert_eq!(finished.len(), want.len(), "{what}: batch length");
    for (i, (g, w)) in finished.iter().zip(&want).enumerate() {
        assert_eq!(det_bits(g), det_bits(w), "{what} img {i}");
    }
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
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(det_bits(g), det_bits(w), "{what}: img {i} conf {conf}");
            compared += w.len();
        }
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

    // Genuine mixed fit/overflow batch under `DflConsensus` with `conf_low <= 0.10` (`candidate_conf == conf_low`).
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

    // Single-label post-filtered (`conf > 0.10`) DFL-consensus parity on the zero-bias model.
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
                            let ok = if mean.is_nan() {
                                gm.is_nan()
                            } else {
                                (gm - mean).abs() <= 2e-5 && ((gm2 - gm * gm).max(0.0) - var).abs() <= 1e-4
                            };
                            assert!(ok);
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
