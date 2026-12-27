//! Integration tests for FOLO v2 next-gen architecture & training math:
//! - Looped Fine-Grained Distribution Refinement (`LoopedFdrHead`),
//! - Birkhoff doubly-stochastic multi-scale neck mixing (`BirkhoffNeckMix`),
//! - Global Optimal Localization Self-Distillation (`go_lsd_loss`),
//! - Small-Target-Aware Label Assignment (`TalConfig::stal_min_px`),
//! - Wasserstein-2 Gaussian Box Barycenter Fusion (`BoxFusion::W2` / `fuse_boxes_w2`),
//! - `.folo` save/load/export/inference round-trip, `fuse()` parity, ONNX export, and `Trainer` wiring.

use folo_api::RunStatus;
use folo_core::Device;
use folo_nn::io::{FloatDType, ModelFile, Purpose};
use folo_test_support::TestDir;
use folo_vision::assign::{TalConfig, assign};
use folo_vision::boxes::Xyxy;
use folo_vision::decode::make_anchors;
use folo_vision::export::onnx::{DynamicAxes, OnnxOptions};
use folo_vision::fusion::BoxFusion;
use folo_vision::loss::{ImageTargets, LossConfig, assign_batch, detection_loss, go_lsd_loss};
use folo_vision::nms::non_max_suppression_with;
use folo_vision::train::{AutoBatchRequest, estimate_training_footprint};
use folo_vision::{Detector, PredictConfig, Predictor, TrainConfig, Trainer};

use crate::*;

/// YOLO26n fused parameter ceiling that compact Nano (`folo2-n` + Looped-FDR + Birkhoff-mHC) must beat.
const YOLO26N_FUSED_PARAMS: usize = 2_408_932;

fn activate_zero_inits(m: &FoloV2Model, seed: u64) {
    activate_mhc_fdr(m, &mut CoreRng::seed(seed), 1.5, 0.15);
}

fn count_gt(asg: &folo_vision::Assignment, g: usize, positive_score: bool) -> usize {
    asg.fg_mask
        .iter()
        .enumerate()
        .filter(|&(a, &fg)| fg && asg.target_gt[a] == g && (!positive_score || asg.target_scores[a] > 0.0))
        .count()
}

#[test]
fn folo2_nano_fdr_mhc_param_budget_serde_and_step0_identity() {
    let base_cfg = v2_cfg("n", 80);
    let base_json = serde_json::to_string(&base_cfg).unwrap();
    let base_mc_json = serde_json::to_string(&base_cfg.to_model_config().unwrap()).unwrap();
    assert!(
        !base_json.contains("fdr_loops")
            && !base_json.contains("mhc_neck")
            && !base_mc_json.contains("fdr_loops")
            && !base_mc_json.contains("mhc_neck")
    );

    let mut base = v2_model(base_cfg.clone(), Some(7));
    base.fuse().unwrap();
    let base_fused = base.num_parameters();

    let next_cfg = base_cfg.clone().with_fdr_loops(1).with_mhc_neck(true);
    let next_json = serde_json::to_string(&next_cfg).unwrap();
    assert!(next_json.contains("\"fdr_loops\":1") && next_json.contains("\"mhc_neck\":true"));
    assert_eq!(serde_json::from_str::<FoloV2Config>(&next_json).unwrap(), next_cfg);
    assert_eq!(FoloV2Config::from_model_config(&next_cfg.to_model_config().unwrap()).unwrap(), next_cfg);

    let mut fdr_only = v2_model(base_cfg.clone().with_fdr_loops(1), Some(7));
    fdr_only.fuse().unwrap();
    let fdr_delta = fdr_only.num_parameters() - base_fused;
    assert!(fdr_delta < 18_000, "LoopedFdrHead added {fdr_delta} fused params");

    let mut next = v2_model(next_cfg.clone(), Some(7));
    let sg = folo_nn::optim::StandardGroups::from_module(&next);
    assert!(
        sg.bn.iter().any(|(n, _)| n.ends_with(".step_gamma"))
            && sg.bn.iter().any(|(n, _)| n.ends_with(".mix_logits"))
            && sg.depthwise.iter().any(|n| n == "head.fdr.dw_conv.weight")
    );
    next.fuse().unwrap();
    let next_fused = next.num_parameters();
    println!(
        "folo2-n nc=80 fused params: base={base_fused}, +fdr(1)={} (+{fdr_delta}), +fdr(1)+mhc={next_fused}",
        fdr_only.num_parameters()
    );
    assert!(next_fused < 2_380_000.min(YOLO26N_FUSED_PARAMS), "{next_fused}");

    let mut next_iou = v2_model(next_cfg.with_iou_head(true), Some(7));
    next_iou.fuse().unwrap();
    assert!(next_iou.num_parameters() < YOLO26N_FUSED_PARAMS);

    // Zero-initialized step-0 identity
    let (x, base_eval, next_eval) = (
        rand_img_tensor(1, 64, 64, 19),
        v2_model(v2_cfg("n", 4), Some(13)),
        v2_model(v2_cfg("n", 4).with_fdr_loops(1).with_mhc_neck(true), Some(13)),
    );
    {
        let _g = no_grad();
        let src: std::collections::HashMap<_, _> = base_eval.state().into_iter().collect();
        for (name, dst) in next_eval.state() {
            if let Some(s) = src.get(&name) {
                dst.copy_from(s).unwrap();
            }
        }
    }
    base_eval.eval();
    next_eval.eval();
    let (_g, o_base, o_next) = (no_grad(), base_eval.forward(&x).unwrap(), next_eval.forward(&x).unwrap());
    assert!(
        o_next.aux_box_raw.is_empty()
            && f32s(&o_base.box_raw) == f32s(&o_next.box_raw)
            && f32s(&o_base.cls_raw) == f32s(&o_next.cls_raw)
    );
}

#[test]
fn fdr_mhc_fuse_parity_folo_io_roundtrip_and_onnx_export() {
    let dir = TestDir::new("v2-fdr-mhc");
    let cfg =
        v2_cfg("n", 5).with_head(HeadMode::O2o).with_iou_head(true).with_fdr_loops(2).with_mhc_neck(true);
    let mut m = v2_model(cfg.clone(), Some(42));
    randomize_bn_params(&m, 91, (0.75, 1.35), (-0.15, 0.15));
    activate_zero_inits(&m, 107);
    m.set_classes((0..5).map(|i| format!("obj{i}")).collect()).unwrap();
    m.set_imgsz(64);
    m.eval();

    let x = rand_img_tensor(1, 64, 64, 55);
    let h0 = run_v2_both_heads(&m, &x);
    assert!(h0.0.aux_box_raw.is_empty() && h0.1.aux_box_raw.is_empty());

    let unfused_path = dir.path().join("unfused.folo");
    m.save(&unfused_path).unwrap();
    let (reloaded, rep) =
        FoloV2Model::from_file(&ModelFile::open(&unfused_path).unwrap(), Purpose::Training).unwrap();
    assert!(rep.skipped.is_empty() && rep.missing.is_empty() && reloaded.config() == &cfg);
    reloaded.eval();
    assert_v2_heads_close(&h0, &run_v2_both_heads(&reloaded, &x), 1e-6, "reload");

    let mut dst_other = v2_model(cfg, Some(99));
    dst_other.set_classes((0..5).map(|i| format!("alt{i}")).collect()).unwrap();
    let trep = dst_other.transfer_from(&ModelFile::open(&unfused_path).unwrap()).unwrap();
    assert!(
        trep.missing.iter().any(|n| n == "head.fdr.cls_delta.weight")
            && trep.loaded.iter().any(|n| n == "head.fdr.box_delta.weight")
            && trep.loaded.iter().any(|n| n == "neck.mhc_mix.mix_logits")
    );

    m.fuse().unwrap();
    assert!(!m.candidates_first_applies(Device::Cpu, &NmsConfig::default()));
    let h1 = run_v2_both_heads(&m, &x);
    assert_v2_heads_close(&h0, &h1, 1e-4, "fuse");

    let fused_path = dir.path().join("fused.folo");
    m.export(&fused_path, FloatDType::F32).unwrap();
    let inf =
        FoloV2Model::from_file_for_inference(&ModelFile::open(&fused_path).unwrap(), Device::Cpu, DType::F32)
            .unwrap();
    assert!(inf.is_fused() && inf.config().fdr_loops == 2 && inf.config().mhc_neck);
    assert_v2_heads_close(&h1, &run_v2_both_heads(&inf, &x), 1e-5, "infer");

    let _ = Predictor::new_v2(inf, PredictConfig { imgsz: 64, ..Default::default() })
        .unwrap()
        .predict(&folo_data::Image::new(64, 64, [128u8; 3]))
        .unwrap();

    let mut m_o2m = m.fused_eval_clone().unwrap();
    m_o2m.set_head_mode(HeadMode::O2m).unwrap();
    let onnx_raw = m_o2m.to_onnx(&OnnxOptions::new(64)).unwrap();
    assert_eq!(
        (
            onnx_raw.metadata.get("folo.v2.fdr_loops").map(String::as_str),
            onnx_raw.metadata.get("folo.v2.mhc_neck").map(String::as_str)
        ),
        (Some("2"), Some("true"))
    );
    assert!(onnx_raw.ops.iter().any(|o| o == "LogSoftmax"));
    let dec = OnnxOptions { decode: true, ..OnnxOptions::new(64) };
    assert_eq!(
        m_o2m.to_onnx_with_axes(&dec, DynamicAxes { batch: true, hw: true }).unwrap().outputs.len(),
        1
    );
    assert_eq!(m.to_onnx(&dec).unwrap().outputs[0].name, "detections");
}

#[test]
fn fdr_aux_box_raw_golsd_gradients_and_auto_batch_param_parity() {
    let cfg = v2_cfg("n", 4).with_fdr_loops(2).with_mhc_neck(true).with_iou_head(true);
    let m = v2_model(cfg.clone(), Some(31));
    activate_zero_inits(&m, 33);
    let out = m.forward(&rand_img_tensor(2, 64, 64, 37)).unwrap();
    assert!(out.aux_box_raw.len() == 2 && out.aux_box_raw.iter().all(|a| a.dims() == out.box_raw.dims()));
    let targets = [
        ImageTargets { boxes: vec![Xyxy::new(10., 10., 36., 36.)], labels: vec![0], weights: None },
        ImageTargets { boxes: vec![Xyxy::new(20., 20., 26., 26.)], labels: vec![2], weights: None },
    ];
    let lcfg = LossConfig {
        tal: TalConfig { stal_min_px: 16.0, ..TalConfig::default() },
        golsd_weight: 0.5,
        golsd_temp: 2.0,
        ..LossConfig::default()
    };
    let det_loss = detection_loss(&out.box_raw, &out.cls_raw, &out.anchors, &targets, &lcfg).unwrap();
    let asg = assign_batch(&out.box_raw, &out.cls_raw, &out.anchors, &targets, &lcfg).unwrap();
    let mut fg_data = vec![0.0f32; 2 * out.num_anchors()];
    for k in 0..asg.num_fg() {
        fg_data[asg.image[k] as usize * out.num_anchors() + asg.anchor[k] as usize] = asg.score[k];
    }
    let l_golsd = go_lsd_loss(
        &out.aux_box_raw[0],
        &out.box_raw,
        &Tensor::from_vec(fg_data, [2, out.num_anchors()]).unwrap(),
        2.0,
    )
    .unwrap();
    assert!(l_golsd.item::<f32>().unwrap().is_finite() && l_golsd.item::<f32>().unwrap() >= 0.0);
    let grads = det_loss.total.add(&l_golsd).unwrap().backward().unwrap();
    for key in [
        "backbone.stem.conv.conv.weight",
        "neck.mhc_mix.mix_logits",
        "head.fdr.box_delta.weight",
        "head.fdr.in_proj.weight",
    ] {
        let (_, p) = m.named_parameters().into_iter().find(|(n, _)| n == key).unwrap();
        let g = f32s(grads.get(&p).unwrap_or_else(|| panic!("missing grad for {key}")));
        assert!(g.iter().all(|v| v.is_finite()) && g.iter().any(|v| v.abs() > 1e-8), "bad grad on {key}");
    }

    let mc = cfg.to_model_config().unwrap();
    assert_eq!(Detector::new(&mc).unwrap().num_parameters(), m.num_parameters());
    let tcfg = TrainConfig {
        imgsz: 64,
        v2_fdr_loops: Some(2),
        v2_mhc_neck: Some(true),
        v2_iou_head: Some(true),
        ..TrainConfig::for_arch("folo2-n")
    };
    let req =
        AutoBatchRequest::from_train_config(&tcfg, 4, 8, None, None, None).unwrap().with_model_config(mc);
    assert_eq!(estimate_training_footprint(&req).unwrap().model_params, m.num_parameters());
}

#[test]
fn stal_assigns_4px_and_8px_boxes_when_standard_tal_misses_them() {
    let anchors = make_anchors(128, 128, &[8, 16, 32], 0.5);
    let (pts, n_a, nc) = (anchors.points_px(), anchors.len(), 3usize);
    let pd_scores = vec![0.35f32; n_a * nc];
    let pd_bboxes: Vec<Xyxy> =
        pts.iter().map(|&[px, py]| Xyxy::new(px - 2., py - 2., px + 2., py + 2.)).collect();

    let (tiny_4px, tiny_8px) = (Xyxy::new(30., 30., 34., 34.), Xyxy::new(92., 92., 100., 100.));
    let (gts, labels) = ([tiny_4px, tiny_8px], [0u32, 1]);
    let std_asg = assign(
        &pd_scores,
        nc,
        &pd_bboxes,
        &pts,
        &gts,
        &labels,
        &TalConfig { min_box_size: 0.0, stal_min_px: 0.0, ..TalConfig::default() },
    );
    assert_eq!((count_gt(&std_asg, 0, true), count_gt(&std_asg, 1, true)), (0, 0));
    assert_eq!(
        count_gt(&assign(&pd_scores, nc, &pd_bboxes, &pts, &gts, &labels, &TalConfig::default()), 0, true),
        0
    );
    let stal_asg = assign(
        &pd_scores,
        nc,
        &pd_bboxes,
        &pts,
        &gts,
        &labels,
        &TalConfig { min_box_size: 0.0, stal_min_px: 16.0, ..TalConfig::default() },
    );
    assert!(count_gt(&stal_asg, 0, true) >= 2 && count_gt(&stal_asg, 1, true) >= 2);

    // Case 2: 4px box occluded INSIDE a large 100x100 box
    let (large_box, inner_4px) = (Xyxy::new(10., 10., 110., 110.), Xyxy::new(50., 50., 54., 54.));
    let pd_large: Vec<Xyxy> =
        pts.iter().map(|&[px, py]| Xyxy::new(px - 28., py - 28., px + 28., py + 28.)).collect();
    let (occ_gts, occ_labels) = ([large_box, inner_4px], [0u32, 2]);
    assert_eq!(
        count_gt(
            &assign(&pd_scores, nc, &pd_large, &pts, &occ_gts, &occ_labels, &TalConfig::default()),
            1,
            true
        ),
        0
    );
    let stal_occ = assign(
        &pd_scores,
        nc,
        &pd_large,
        &pts,
        &occ_gts,
        &occ_labels,
        &TalConfig { stal_min_px: 16.0, ..TalConfig::default() },
    );
    assert!(count_gt(&stal_occ, 1, true) >= 1 && count_gt(&stal_occ, 0, true) >= 1);

    // Case 3: Grid-indexed `assign_batch` matches brute-force `assign` bit-for-bit under STAL
    let mut rng = CoreRng::seed(601);
    let (bx, cx) = (
        Tensor::rand_uniform([1, 64, n_a], -1.5, 2.5, &mut rng),
        Tensor::rand_uniform([1, nc, n_a], -3.0, 2.0, &mut rng),
    );
    let targs =
        [ImageTargets { boxes: vec![large_box, tiny_4px, tiny_8px], labels: vec![0, 1, 2], weights: None }];
    let lcfg = LossConfig {
        tal: TalConfig { min_box_size: 0.0, stal_min_px: 16.0, ..TalConfig::default() },
        ..LossConfig::default()
    };
    let got_grid = assign_batch(&bx, &cx, &anchors, &targs, &lcfg).unwrap();
    let mut irreg = anchors;
    irreg.levels.clear();
    let got_gen = assign_batch(&bx, &cx, &irreg, &targs, &lcfg).unwrap();
    assert_eq!(
        (
            &got_grid.anchor,
            &got_grid.label,
            &got_grid.target,
            got_grid.score.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        ),
        (
            &got_gen.anchor,
            &got_gen.label,
            &got_gen.target,
            got_gen.score.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        )
    );
    assert!(got_grid.target.iter().zip(&got_grid.score).any(|(b, &s)| *b == tiny_4px && s > 0.0));
    assert!(got_grid.target.iter().zip(&got_grid.score).any(|(b, &s)| *b == tiny_8px && s > 0.0));
}

#[test]
fn w2_fusion_nms_pipeline_and_tiny_trainer_end_to_end() {
    let boxes = [Xyxy::new(50., 50., 90., 90.), Xyxy::new(52., 48., 92., 88.), Xyxy::new(49., 51., 89., 91.)];
    let nms =
        NmsConfig { conf: 0.25, iou: 0.6, fusion: BoxFusion::W2, fusion_iou: 0.6, ..NmsConfig::default() };
    let dets = non_max_suppression_with(
        &boxes,
        &[0.90, 0.75, 0.80],
        Some(&[[10.0; 4], [2.0; 4], [6.0; 4]]),
        1,
        &nms,
    );
    assert!(dets.len() == 1 && dets[0].bbox.x2 > dets[0].bbox.x1 && dets[0].bbox.y2 > dets[0].bbox.y1);

    let (dir, ds_cfg) = (TestDir::new("v2-fdr-train"), shapes_cfg(4, 2, 64, 12, &["circle", "square"]));
    let mut cfg = TrainConfig { seed: 42, v2_fdr_loops: Some(1), v2_mhc_neck: Some(true), ..tiny_v2(1, 2) };
    (cfg.loss.golsd_weight, cfg.loss.tal.stal_min_px) = (0.5, 16.0);
    let mut trainer = Trainer::new(cfg, synth_train_data(&ds_cfg), train_opts(Some(&dir)).0).unwrap();
    assert_eq!((trainer.run().unwrap().status, trainer.epochs_completed()), (RunStatus::Completed, 1));
    let mc = ModelFile::open(dir.join("weights/last.folo")).unwrap().metadata().config.clone();
    assert_eq!((mc.fdr_loops, mc.mhc_neck), (Some(1), Some(true)));
}

#[test]
fn review_regressions_birkhoff_fdr_stal_golsd_w2_serde_and_same_seed_identity() {
    use folo_vision::fusion::wasserstein::{w2_barycenter, w2_barycenter_precision};
    use folo_vision::model::v2::{fdr_summary, sinkhorn_knopp_3x3};
    use folo_vision::nms::NmsKind;

    // 1. Saturated rank-1 logits still produce exact doubly-stochastic H under autocast.
    let sat = Tensor::from_slice(&[1000.0f32, 0., 0., 1000., 0., 0., 1000., 0., 0.], [3, 3]).unwrap();
    let h_t = folo_core::with_autocast(true, || sinkhorn_knopp_3x3(&sat)).unwrap();
    assert_eq!(h_t.dtype(), folo_core::DType::F32);
    let h = h_t.to_vec::<f32>().unwrap();
    assert!(h.iter().all(|v| v.is_finite() && *v >= -1e-6));
    for r in 0..3 {
        assert!(((0..3).map(|c| h[r * 3 + c]).sum::<f32>() - 1.0).abs() < 1e-4);
        assert!(((0..3).map(|c| h[c * 3 + r]).sum::<f32>() - 1.0).abs() < 1e-4);
    }

    // 2. Same-seed step-0 outputs match WITHOUT copying weights.
    let (base, next) = (
        v2_model(v2_cfg("n", 4), Some(123)),
        v2_model(v2_cfg("n", 4).with_mhc_neck(true).with_fdr_loops(1), Some(123)),
    );
    base.eval();
    next.eval();
    let (yb, yn) = {
        let (x, _g) = (rand_img_tensor(1, 64, 64, 7), no_grad());
        (base.forward(&x).unwrap(), next.forward(&x).unwrap())
    };
    assert_eq!((f32s(&yn.box_raw), f32s(&yn.cls_raw)), (f32s(&yb.box_raw), f32s(&yb.cls_raw)));

    // 3. FDR entropy zero-probability bins stay finite in forward and backward.
    let mut extreme = vec![0.0f32; 16];
    (extreme[1], extreme[4], extreme[5]) = (f32::NEG_INFINITY, 500.0, -500.0);
    let l_ext = Tensor::from_vec(extreme, [1, 16, 1, 1]).unwrap().requires_grad_();
    let bins = Tensor::from_slice(&[0.0f32, 1.0 / 3.0, 2.0 / 3.0, 1.0], [1, 1, 4, 1, 1]).unwrap();
    let sum = fdr_summary(&l_ext, 4, &bins).unwrap();
    assert!(f32s(&sum).iter().all(|v| v.is_finite()));
    assert!(
        f32s(sum.sum_all().unwrap().backward().unwrap().get(&l_ext).unwrap()).iter().all(|v| v.is_finite())
    );

    // 4. LoopedFdrHead with iou_delta = None preserves Some(iou_logits) unchanged.
    let fdr_no_iou = next.head.fdr.as_ref().unwrap();
    assert!(fdr_no_iou.iou_delta.is_none());
    let (feat, bx, cls, iou_in) = (
        Tensor::zeros([1, fdr_no_iou.c_box, 2, 2]),
        Tensor::zeros([1, 4 * fdr_no_iou.reg_max, 2, 2]),
        Tensor::zeros([1, fdr_no_iou.num_classes, 2, 2]),
        Tensor::ones([1, 1, 2, 2]),
    );
    assert!(
        fdr_no_iou.refine_level(&feat, bx.clone(), cls, Some(iou_in.clone()), false).unwrap().2.is_some()
    );
    assert!(fdr_no_iou.refine_box_only(&feat, bx, Some(iou_in)).unwrap().1.is_some());

    // 5. Default TrainConfig serde omits stal_min_px, golsd_weight, golsd_temp.
    let def_json = serde_json::to_value(TrainConfig::for_arch("folo2-n")).unwrap();
    assert!(
        def_json["loss"].get("golsd_weight").is_none()
            && def_json["loss"].get("golsd_temp").is_none()
            && def_json["loss"]["tal"].get("stal_min_px").is_none()
    );

    // 6. GO-LSD rejects overflowing and subnormal temperatures.
    for bad_t in [1e20f32, 1e-40f32] {
        assert!(LossConfig { golsd_temp: bad_t, ..LossConfig::default() }.validate_params().is_err());
        assert!(
            go_lsd_loss(&Tensor::zeros([1, 16, 2]), &Tensor::zeros([1, 16, 2]), &Tensor::ones([1, 2]), bad_t)
                .is_err()
        );
    }

    // 7. STAL rejects degenerate GTs, transfers 2 matches from large donor, and checks free anchors beyond probe_k.
    let (pts, pds) = ([[4., 4.], [12., 4.], [20., 4.]], [Xyxy::new(0., 0., 24., 8.); 3]);
    let (scores, tal) = (
        [0.95f32, 0.05, 0.95, 0.05, 0.95, 0.05],
        TalConfig { min_box_size: 0.0, stal_min_px: 16.0, ..TalConfig::default() },
    );
    let bad_gts = [Xyxy::new(f32::NAN, 0., 4., 4.), Xyxy::new(4., 4., 4., 8.), Xyxy::new(8., 8., 4., 4.)];
    assert_eq!(assign(&scores, 2, &pds, &pts, &bad_gts, &[0, 0, 1], &tal).num_fg, 0);
    let steal_asg = assign(
        &scores,
        2,
        &[Xyxy::new(0., 0., 24., 24.); 3],
        &pts,
        &[Xyxy::new(0., 0., 24., 24.), Xyxy::new(2., 2., 6., 6.)],
        &[0, 1],
        &tal,
    );
    assert_eq!((count_gt(&steal_asg, 0, false), count_gt(&steal_asg, 1, false)), (1, 2));

    let pts10: Vec<[f32; 2]> = (0..10).map(|i| [4. + i as f32 * 8., 4.]).collect();
    let pds10: Vec<Xyxy> = pts10.iter().map(|&[x, _]| Xyxy::new(x - 2., 2., x + 2., 6.)).collect();
    let gts5 = [
        Xyxy::new(2., 2., 14., 6.),
        Xyxy::new(18., 2., 30., 6.),
        Xyxy::new(34., 2., 46., 6.),
        Xyxy::new(50., 2., 62., 6.),
        Xyxy::new(3., 2.5, 5., 5.5),
    ];
    let mut scores10 = vec![0.01f32; 50];
    for g in 0..4 {
        (scores10[(2 * g) * 5 + g], scores10[(2 * g + 1) * 5 + g]) = (0.99, 0.99);
    }
    let wide_asg = assign(&scores10, 5, &pds10, &pts10, &gts5, &[0, 1, 2, 3, 4], &tal);
    assert_eq!((0..5).map(|g| count_gt(&wide_asg, g, false)).collect::<Vec<_>>(), vec![2; 5]);

    // 7c. BirkhoffNeckMix::forward stays finite under active autocast.
    let mhc_amp = next.neck.mhc_mix.as_ref().unwrap();
    let amp_in = [
        Tensor::zeros([1, mhc_amp.channels[0], 4, 4]),
        Tensor::zeros([1, mhc_amp.channels[1], 2, 2]),
        Tensor::zeros([1, mhc_amp.channels[2], 1, 1]),
    ];
    assert!(
        folo_core::with_autocast(true, || mhc_amp.forward(amp_in))
            .unwrap()
            .iter()
            .all(|t| f32s(t).iter().all(|v| v.is_finite()))
    );

    // 8. W2 barycenter huge weights & Soft-NMS rejection.
    let bx1 = Xyxy::new(90., 90., 110., 110.);
    for got in [
        w2_barycenter(&[bx1], &[f64::MAX / 2.0]).unwrap(),
        w2_barycenter_precision(&[bx1], &[f64::MAX / 2.0], &[[10.0; 4]]).unwrap(),
    ] {
        assert!(
            got.to_array().iter().all(|v| v.is_finite())
                && (got.x1 - 90.0).abs() < 1e-4
                && (got.x2 - 110.0).abs() < 1e-4
        );
    }
    assert!(
        Predictor::new_v2(
            base,
            PredictConfig {
                nms_kind: NmsKind::SoftLinear,
                fusion: BoxFusion::W2,
                ..PredictConfig::default()
            }
        )
        .is_err()
    );
}

#[test]
fn mhc_fullpad_int8_folded_dequant_matches_fake_quant() {
    let cfg = v2_cfg("n", 4).with_fdr_loops(1).with_mhc_neck(true).with_iou_head(true);
    let mut m = v2_model(cfg, Some(77));
    randomize_bn_params(&m, 79, (0.8, 1.25), (-0.1, 0.1));
    activate_zero_inits(&m, 83);
    m.eval();
    m.fuse().unwrap();

    let imgs: Vec<Tensor> = (0..3).map(|i| rand_img_tensor(1, 64, 64, 100 + i)).collect();
    let x = rand_img_tensor(2, 64, 64, 123);
    check_v2_int8_fake_quant_parity(&mut m, &imgs, &x, 5e-2, "int8 FullPad x mHC");
}
