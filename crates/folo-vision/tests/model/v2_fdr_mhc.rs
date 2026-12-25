//! Integration tests for FOLO v2 next-gen architecture & training math:
//! - Looped Fine-Grained Distribution Refinement (`LoopedFdrHead`),
//! - Birkhoff doubly-stochastic multi-scale neck mixing (`BirkhoffNeckMix`),
//! - Global Optimal Localization Self-Distillation (`go_lsd_loss`),
//! - Small-Target-Aware Label Assignment (`TalConfig::stal_min_px`),
//! - Wasserstein-2 Gaussian Box Barycenter Fusion (`BoxFusion::W2` / `fuse_boxes_w2`),
//! - `.folo` save/load/export/inference round-trip, `fuse()` parity, ONNX export, and `Trainer` wiring.

use folo_api::RunStatus;
use folo_core::Device;
use folo_data::AugmentConfig;
use folo_nn::init;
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
    let mut rng = CoreRng::seed(seed);
    if let Some(mhc) = &m.neck.mhc_mix {
        init::copy_(&mhc.mix_logits, &unif(&mut rng, [9], 1.5)).unwrap();
        for lin in &mhc.proj_out {
            init::copy_(&lin.weight, &unif(&mut rng, lin.weight.shape().clone(), 0.15)).unwrap();
            init::copy_(
                lin.bias.as_ref().unwrap(),
                &unif(&mut rng, lin.bias.as_ref().unwrap().shape().clone(), 0.1),
            )
            .unwrap();
        }
    }
    if let Some(fdr) = &m.head.fdr {
        for t in [
            &fdr.box_delta.weight,
            fdr.box_delta.bias.as_ref().unwrap(),
            &fdr.cls_delta.weight,
            fdr.cls_delta.bias.as_ref().unwrap(),
        ] {
            init::copy_(t, &unif(&mut rng, t.shape().clone(), 0.12)).unwrap();
        }
        if let Some(iou_d) = &fdr.iou_delta {
            init::copy_(&iou_d.weight, &unif(&mut rng, iou_d.weight.shape().clone(), 0.12)).unwrap();
            init::copy_(
                iou_d.bias.as_ref().unwrap(),
                &unif(&mut rng, iou_d.bias.as_ref().unwrap().shape().clone(), 0.1),
            )
            .unwrap();
        }
        for s in fdr.steps.items() {
            init::copy_(&s.step_gamma, &unif(&mut rng, s.step_gamma.shape().clone(), 0.25)).unwrap();
            init::copy_(&s.bias, &unif(&mut rng, s.bias.shape().clone(), 0.1)).unwrap();
        }
    }
}

#[test]
fn folo2_nano_fdr_mhc_param_budget_serde_and_step0_identity() {
    // 1. Default config omits fdr_loops and mhc_neck on serde (100% legacy compatible)
    let base_cfg = v2_cfg("n", 80);
    let base_json = serde_json::to_string(&base_cfg).unwrap();
    assert!(!base_json.contains("fdr_loops") && !base_json.contains("mhc_neck"));
    let base_mc = base_cfg.to_model_config().unwrap();
    let base_mc_json = serde_json::to_string(&base_mc).unwrap();
    assert!(!base_mc_json.contains("fdr_loops") && !base_mc_json.contains("mhc_neck"));

    let mut base = v2_model(base_cfg.clone(), Some(7));
    base.fuse().unwrap();
    let base_fused = base.num_parameters();

    // 2. Opt-in fdr_loops=1 + mhc_neck=true stays strictly under 2,380,000 and YOLO26n (2,408,932)
    let next_cfg = base_cfg.clone().with_fdr_loops(1).with_mhc_neck(true);
    let next_json = serde_json::to_string(&next_cfg).unwrap();
    assert!(next_json.contains("\"fdr_loops\":1") && next_json.contains("\"mhc_neck\":true"));
    assert_eq!(serde_json::from_str::<FoloV2Config>(&next_json).unwrap(), next_cfg);
    assert_eq!(FoloV2Config::from_model_config(&next_cfg.to_model_config().unwrap()).unwrap(), next_cfg);

    let mut fdr_only = v2_model(base_cfg.clone().with_fdr_loops(1), Some(7));
    fdr_only.fuse().unwrap();
    let fdr_delta = fdr_only.num_parameters() - base_fused;
    assert!(fdr_delta < 18_000, "LoopedFdrHead added {fdr_delta} fused params (limit < 18,000)");

    let mut next = v2_model(next_cfg.clone(), Some(7));
    let sg = folo_nn::optim::StandardGroups::from_module(&next);
    assert!(sg.bn.iter().any(|(n, _)| n.ends_with(".step_gamma")));
    assert!(sg.bn.iter().any(|(n, _)| n.ends_with(".mix_logits")));
    assert!(sg.depthwise.iter().any(|n| n == "head.fdr.dw_conv.weight"));
    next.fuse().unwrap();
    let next_fused = next.num_parameters();
    println!(
        "folo2-n nc=80 fused params: base={base_fused}, +fdr(1)={} (+{fdr_delta}), +fdr(1)+mhc={next_fused} (+{}, margin under YOLO26n={})",
        fdr_only.num_parameters(),
        next_fused - base_fused,
        YOLO26N_FUSED_PARAMS as isize - next_fused as isize
    );
    assert!(
        next_fused < 2_380_000,
        "folo2-n (fdr_loops=1, mhc_neck=true) fused params {next_fused} must be < 2,380,000"
    );
    assert!(
        next_fused < YOLO26N_FUSED_PARAMS,
        "folo2-n (fdr_loops=1, mhc_neck=true) fused params {next_fused} must be < {YOLO26N_FUSED_PARAMS}"
    );

    // Also verify with iou_head=true and o2o head
    let mut next_iou = v2_model(next_cfg.clone().with_iou_head(true), Some(7));
    next_iou.fuse().unwrap();
    assert!(next_iou.num_parameters() < YOLO26N_FUSED_PARAMS);

    // 3. Zero-initialized step-0 identity: copying shared weights from baseline yields identical eval outputs
    let x = rand_img_tensor(1, 64, 64, 19);
    let base_eval = v2_model(v2_cfg("n", 4), Some(13));
    let next_eval = v2_model(v2_cfg("n", 4).with_fdr_loops(1).with_mhc_neck(true), Some(13));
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
    let _g = no_grad();
    let o_base = base_eval.forward(&x).unwrap();
    let o_next = next_eval.forward(&x).unwrap();
    assert!(o_next.aux_box_raw.is_empty());
    assert_eq!(f32s(&o_base.box_raw), f32s(&o_next.box_raw));
    assert_eq!(f32s(&o_base.cls_raw), f32s(&o_next.cls_raw));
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
    let run_both = |model: &FoloV2Model| {
        let _g = no_grad();
        (model.forward_head(&x, HeadMode::O2m).unwrap(), model.forward_head(&x, HeadMode::O2o).unwrap())
    };
    let (m0, o0) = run_both(&m);
    assert!(m0.aux_box_raw.is_empty() && o0.aux_box_raw.is_empty());

    // Save unfused .folo checkpoint/weights and reload for training
    let unfused_path = dir.path().join("unfused.folo");
    m.save(&unfused_path).unwrap();
    let (reloaded, rep) =
        FoloV2Model::from_file(&ModelFile::open(&unfused_path).unwrap(), Purpose::Training).unwrap();
    assert!(rep.skipped.is_empty() && rep.missing.is_empty() && reloaded.config() == &cfg);
    reloaded.eval();
    let (mr, or) = run_both(&reloaded);
    assert_rel_close(&f32s(&m0.box_raw), &f32s(&mr.box_raw), 1e-6, "reload box");
    assert_rel_close(&f32s(&m0.cls_raw), &f32s(&mr.cls_raw), 1e-6, "reload cls");
    assert_rel_close(&f32s(&o0.cls_raw), &f32s(&or.cls_raw), 1e-6, "reload o2o");

    // Transfer learning to a different class list skips head.fdr.cls_delta.* cleanly
    let mut dst_other = v2_model(cfg.clone(), Some(99));
    dst_other.set_classes((0..5).map(|i| format!("alt{i}")).collect()).unwrap();
    let trep = dst_other.transfer_from(&ModelFile::open(&unfused_path).unwrap()).unwrap();
    assert!(trep.missing.iter().any(|n| n == "head.fdr.cls_delta.weight"));
    assert!(trep.loaded.iter().any(|n| n == "head.fdr.box_delta.weight"));
    assert!(trep.loaded.iter().any(|n| n == "neck.mhc_mix.mix_logits"));

    // Fuse and verify < 1e-4 eval parity across o2m, o2o, and iou_head
    m.fuse().unwrap();
    assert!(!m.candidates_first_applies(Device::Cpu, &NmsConfig::default()));
    let (m1, o1) = run_both(&m);
    for (tag, a, b) in [
        ("fuse box", &m0.box_raw, &m1.box_raw),
        ("fuse cls", &m0.cls_raw, &m1.cls_raw),
        ("fuse iou", m0.iou_raw.as_ref().unwrap(), m1.iou_raw.as_ref().unwrap()),
        ("fuse o2o_box", &o0.box_raw, &o1.box_raw),
        ("fuse o2o_cls", &o0.cls_raw, &o1.cls_raw),
    ] {
        assert_rel_close(&f32s(a), &f32s(b), 1e-4, tag);
    }

    // Export fused .folo and load via FoloV2Model::from_file_for_inference + Predictor
    let fused_path = dir.path().join("fused.folo");
    m.export(&fused_path, FloatDType::F32).unwrap();
    let inf =
        FoloV2Model::from_file_for_inference(&ModelFile::open(&fused_path).unwrap(), Device::Cpu, DType::F32)
            .unwrap();
    assert!(inf.is_fused() && inf.config().fdr_loops == 2 && inf.config().mhc_neck);
    let (mi, oi) = run_both(&inf);
    assert_rel_close(&f32s(&m1.box_raw), &f32s(&mi.box_raw), 1e-5, "infer box");
    assert_rel_close(&f32s(&m1.cls_raw), &f32s(&mi.cls_raw), 1e-5, "infer cls");
    assert_rel_close(&f32s(&o1.cls_raw), &f32s(&oi.cls_raw), 1e-5, "infer o2o");

    // Predictor runs cleanly via dense fallback when fdr_loops >= 1
    let pred_cfg = PredictConfig { imgsz: 64, ..Default::default() };
    let predictor = Predictor::new_v2(inf, pred_cfg).unwrap();
    let img = folo_data::Image::new(64, 64, [128u8; 3]);
    let _ = predictor.predict(&img).unwrap();

    // ONNX opset-17 export: O2m + O2o, static & dynamic, raw & decode
    let mut m_o2m = m.fused_eval_clone().unwrap();
    m_o2m.set_head_mode(HeadMode::O2m).unwrap();
    let onnx_raw = m_o2m.to_onnx(&OnnxOptions::new(64)).unwrap();
    assert_eq!(onnx_raw.metadata.get("folo.v2.fdr_loops").map(String::as_str), Some("2"));
    assert_eq!(onnx_raw.metadata.get("folo.v2.mhc_neck").map(String::as_str), Some("true"));
    assert!(onnx_raw.ops.iter().any(|o| o == "LogSoftmax"));
    let onnx_dyn = m_o2m
        .to_onnx_with_axes(
            &OnnxOptions { decode: true, ..OnnxOptions::new(64) },
            DynamicAxes { batch: true, hw: true },
        )
        .unwrap();
    assert_eq!(onnx_dyn.outputs.len(), 1);
    let onnx_o2o = m.to_onnx(&OnnxOptions { decode: true, ..OnnxOptions::new(64) }).unwrap();
    assert_eq!(onnx_o2o.outputs[0].name, "detections");
}

#[test]
fn fdr_aux_box_raw_golsd_gradients_and_auto_batch_param_parity() {
    let cfg = v2_cfg("n", 4).with_fdr_loops(2).with_mhc_neck(true).with_iou_head(true);
    let m = v2_model(cfg.clone(), Some(31));
    activate_zero_inits(&m, 33);
    let x = rand_img_tensor(2, 64, 64, 37);
    let out = m.forward(&x).unwrap();
    assert_eq!(out.aux_box_raw.len(), 2);
    for aux in &out.aux_box_raw {
        assert_eq!(aux.dims(), out.box_raw.dims());
    }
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
    let fg_mask = Tensor::from_vec(fg_data, [2, out.num_anchors()]).unwrap();
    let l_golsd = go_lsd_loss(&out.aux_box_raw[0], &out.box_raw, &fg_mask, 2.0).unwrap();
    assert!(l_golsd.item::<f32>().unwrap().is_finite() && l_golsd.item::<f32>().unwrap() >= 0.0);
    let total = det_loss.total.add(&l_golsd).unwrap();
    let grads = total.backward().unwrap();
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

    // Verify Detector::from_model_config and auto_batch footprint exact param count parity
    let mc = cfg.to_model_config().unwrap();
    let det = Detector::new(&mc).unwrap();
    assert_eq!(det.num_parameters(), m.num_parameters());
    let mut tcfg = TrainConfig::for_arch("folo2-n");
    tcfg.imgsz = 64;
    tcfg.v2_fdr_loops = Some(2);
    tcfg.v2_mhc_neck = Some(true);
    tcfg.v2_iou_head = Some(true);
    let req =
        AutoBatchRequest::from_train_config(&tcfg, 4, 8, None, None, None).unwrap().with_model_config(mc);
    let fp = estimate_training_footprint(&req).unwrap();
    assert_eq!(fp.model_params, m.num_parameters());
}

#[test]
fn stal_assigns_4px_and_8px_boxes_when_standard_tal_misses_them() {
    let anchors = make_anchors(128, 128, &[8, 16, 32], 0.5);
    let pts = anchors.points_px();
    let n_a = anchors.len();
    let nc = 3usize;
    let pd_scores = vec![0.35f32; n_a * nc];
    // Predicted boxes initially far from tiny boxes (zero overlap -> CIoU <= 0)
    let pd_bboxes: Vec<Xyxy> =
        pts.iter().map(|&[px, py]| Xyxy::new(px - 2.0, py - 2.0, px + 2.0, py + 2.0)).collect();

    // Case 1: 4px box [30, 30, 34, 34] and 8px box [92, 92, 100, 100] both sit strictly between ALL
    // stride-8 (28/36, 92/100), stride-16 (24/40, 88/104), and stride-32 (16/48, 80/112) anchor centers.
    let tiny_4px = Xyxy::new(30.0, 30.0, 34.0, 34.0);
    let tiny_8px = Xyxy::new(92.0, 92.0, 100.0, 100.0);
    let gts = [tiny_4px, tiny_8px];
    let labels = [0u32, 1];

    let std_cfg = TalConfig { min_box_size: 0.0, stal_min_px: 0.0, ..TalConfig::default() };
    let std_asg = assign(&pd_scores, nc, &pd_bboxes, &pts, &gts, &labels, &std_cfg);
    let count_gt = |asg: &folo_vision::Assignment, g: usize| {
        (0..n_a).filter(|&a| asg.fg_mask[a] && asg.target_gt[a] == g && asg.target_scores[a] > 0.0).count()
    };
    assert_eq!(count_gt(&std_asg, 0), 0, "standard TAL misses 4px box between anchors");
    assert_eq!(count_gt(&std_asg, 1), 0, "standard TAL misses 8px box between anchors");

    // Even with default min_box_size=16, non-overlapping predictions yield zero positive score under standard TAL
    let std_def_asg = assign(&pd_scores, nc, &pd_bboxes, &pts, &gts, &labels, &TalConfig::default());
    assert_eq!(
        count_gt(&std_def_asg, 0),
        0,
        "standard TAL (default min_box_size) gives 0 positive score to disjoint 4px box"
    );

    let stal_cfg = TalConfig { min_box_size: 0.0, stal_min_px: 16.0, ..TalConfig::default() };
    let stal_asg = assign(&pd_scores, nc, &pd_bboxes, &pts, &gts, &labels, &stal_cfg);
    assert!(count_gt(&stal_asg, 0) >= 2, "STAL must assign >= 2 anchors to 4px box");
    assert!(count_gt(&stal_asg, 1) >= 2, "STAL must assign >= 2 anchors to 8px box");

    // Case 2: 4px box occluded INSIDE a large 100x100 box (default min_box_size = 16.0)
    // Large box overlaps predicted boxes with positive CIoU and steals all anchors under standard TAL.
    let large_box = Xyxy::new(10.0, 10.0, 110.0, 110.0);
    let inner_4px = Xyxy::new(50.0, 50.0, 54.0, 54.0);
    let pd_large: Vec<Xyxy> =
        pts.iter().map(|&[px, py]| Xyxy::new(px - 28.0, py - 28.0, px + 28.0, py + 28.0)).collect();
    let occ_gts = [large_box, inner_4px];
    let occ_labels = [0u32, 2];

    let std_occ = assign(&pd_scores, nc, &pd_large, &pts, &occ_gts, &occ_labels, &TalConfig::default());
    assert_eq!(count_gt(&std_occ, 1), 0, "standard TAL starves occluded 4px box");

    let stal_occ_cfg = TalConfig { stal_min_px: 16.0, ..TalConfig::default() };
    let stal_occ = assign(&pd_scores, nc, &pd_large, &pts, &occ_gts, &occ_labels, &stal_occ_cfg);
    assert!(count_gt(&stal_occ, 1) >= 1, "STAL must rescue occluded 4px box");
    assert!(count_gt(&stal_occ, 0) >= 1, "STAL must preserve large box positives");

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
    let mut irreg = anchors.clone();
    irreg.levels.clear();
    let got_gen = assign_batch(&bx, &cx, &irreg, &targs, &lcfg).unwrap();
    assert_eq!(got_grid.anchor, got_gen.anchor);
    assert_eq!(got_grid.label, got_gen.label);
    assert_eq!(got_grid.target, got_gen.target);
    assert_eq!(
        got_grid.score.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        got_gen.score.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    // Every tiny box in targs is present in got_grid with positive target score
    assert!(got_grid.target.iter().zip(&got_grid.score).any(|(b, &s)| *b == tiny_4px && s > 0.0));
    assert!(got_grid.target.iter().zip(&got_grid.score).any(|(b, &s)| *b == tiny_8px && s > 0.0));
}

#[test]
fn w2_fusion_nms_pipeline_and_tiny_trainer_end_to_end() {
    // 1. BoxFusion::W2 wired through NmsConfig
    let boxes = [
        Xyxy::new(50.0, 50.0, 90.0, 90.0),
        Xyxy::new(52.0, 48.0, 92.0, 88.0),
        Xyxy::new(49.0, 51.0, 89.0, 91.0),
    ];
    let scores = [0.90f32, 0.75, 0.80];
    let precs = [[10.0f32; 4], [2.0; 4], [6.0; 4]];
    let nms =
        NmsConfig { conf: 0.25, iou: 0.6, fusion: BoxFusion::W2, fusion_iou: 0.6, ..NmsConfig::default() };
    let dets = non_max_suppression_with(&boxes, &scores, Some(&precs), 1, &nms);
    assert_eq!(dets.len(), 1);
    assert!(dets[0].bbox.x2 > dets[0].bbox.x1 && dets[0].bbox.y2 > dets[0].bbox.y1);

    // 2. End-to-end Trainer run with v2_fdr_loops=1, v2_mhc_neck=true, GO-LSD, and STAL
    let dir = TestDir::new("v2-fdr-train");
    let ds_cfg = shapes_cfg(4, 2, 64, 12, &["circle", "square"]);
    let mut cfg = TrainConfig::for_arch("folo2-n");
    cfg.epochs = 1;
    cfg.batch = 2;
    cfg.nbs = 2;
    cfg.imgsz = 64;
    cfg.device = "cpu".into();
    cfg.workers = 0;
    cfg.warmup_epochs = 0.0;
    cfg.augment = AugmentConfig::none();
    cfg.seed = 42;
    cfg.v2_fdr_loops = Some(1);
    cfg.v2_mhc_neck = Some(true);
    cfg.loss.golsd_weight = 0.5;
    cfg.loss.tal.stal_min_px = 16.0;
    let mut trainer = Trainer::new(cfg, synth_train_data(&ds_cfg), train_opts(Some(&dir)).0).unwrap();
    assert_eq!((trainer.run().unwrap().status, trainer.epochs_completed()), (RunStatus::Completed, 1));
    let saved = ModelFile::open(dir.join("weights/last.folo")).unwrap();
    assert_eq!(saved.metadata().config.fdr_loops, Some(1));
    assert_eq!(saved.metadata().config.mhc_neck, Some(true));
}

#[test]
fn review_regressions_birkhoff_fdr_stal_golsd_w2_serde_and_same_seed_identity() {
    use folo_vision::fusion::wasserstein::{w2_barycenter, w2_barycenter_precision};
    use folo_vision::model::v2::{fdr_summary, sinkhorn_knopp_3x3};
    use folo_vision::nms::NmsKind;

    // 1. Saturated rank-1 logits `[[1000, 0, 0]; 3]` still produce exact doubly-stochastic H with ||H||_2 <= 1,
    //    and stay F32/finite under active `with_autocast(true, ...)`.
    let sat = Tensor::from_slice(&[1000.0f32, 0.0, 0.0, 1000.0, 0.0, 0.0, 1000.0, 0.0, 0.0], [3, 3]).unwrap();
    let h_t = folo_core::with_autocast(true, || sinkhorn_knopp_3x3(&sat)).unwrap();
    assert_eq!(h_t.dtype(), folo_core::DType::F32);
    let h = h_t.to_vec::<f32>().unwrap();
    assert!(h.iter().all(|v| v.is_finite() && *v >= -1e-6));
    for r in 0..3 {
        let rs: f32 = (0..3).map(|c| h[r * 3 + c]).sum();
        let cs: f32 = (0..3).map(|c| h[c * 3 + r]).sum();
        assert!((rs - 1.0).abs() < 1e-4, "row {r} sum = {rs}, h = {h:?}");
        assert!((cs - 1.0).abs() < 1e-4, "col {r} sum = {cs}, h = {h:?}");
    }

    // 2. Same-seed step-0 outputs match WITHOUT copying weights when enabling mhc_neck and fdr_loops.
    let base = v2_model(v2_cfg("n", 4), Some(123));
    let next = v2_model(v2_cfg("n", 4).with_mhc_neck(true).with_fdr_loops(1), Some(123));
    base.eval();
    next.eval();
    let x = rand_img_tensor(1, 64, 64, 7);
    let (yb, yn) = {
        let _g = no_grad();
        (base.forward(&x).unwrap(), next.forward(&x).unwrap())
    };
    assert_eq!(f32s(&yn.box_raw), f32s(&yb.box_raw));
    assert_eq!(f32s(&yn.cls_raw), f32s(&yb.cls_raw));

    // 3. FDR entropy zero-probability bins (`[0, -inf]` and large logit spread) stay finite in forward and backward.
    let mut extreme = vec![0.0f32; 4 * 4];
    extreme[1] = f32::NEG_INFINITY;
    extreme[4] = 500.0;
    extreme[5] = -500.0;
    let l_ext = Tensor::from_vec(extreme, [1, 16, 1, 1]).unwrap().requires_grad_();
    let bins = Tensor::from_slice(&[0.0f32, 1.0 / 3.0, 2.0 / 3.0, 1.0], [1, 1, 4, 1, 1]).unwrap();
    let sum = fdr_summary(&l_ext, 4, &bins).unwrap();
    let sv = sum.to_vec::<f32>().unwrap();
    assert!(sv.iter().all(|v| v.is_finite()), "fdr_summary produced non-finite: {sv:?}");
    let g_ext = sum.sum_all().unwrap().backward().unwrap();
    let gv = g_ext.get(&l_ext).unwrap().to_vec::<f32>().unwrap();
    assert!(gv.iter().all(|v| v.is_finite()), "fdr_summary backward produced non-finite: {gv:?}");

    // 4. LoopedFdrHead with iou_delta = None preserves Some(iou_logits) unchanged.
    let fdr_no_iou = next.head.fdr.as_ref().unwrap();
    assert!(fdr_no_iou.iou_delta.is_none());
    let feat = Tensor::zeros([1, fdr_no_iou.c_box, 2, 2]);
    let bx = Tensor::zeros([1, 4 * fdr_no_iou.reg_max, 2, 2]);
    let cls = Tensor::zeros([1, fdr_no_iou.num_classes, 2, 2]);
    let iou_in = Tensor::ones([1, 1, 2, 2]);
    let (_, _, iou_out, _) =
        fdr_no_iou.refine_level(&feat, bx.clone(), cls, Some(iou_in.clone()), false).unwrap();
    assert!(iou_out.is_some(), "refine_level dropped Some(iou_logits) when iou_delta=None");
    let (_, iou_out2) = fdr_no_iou.refine_box_only(&feat, bx, Some(iou_in)).unwrap();
    assert!(iou_out2.is_some(), "refine_box_only dropped Some(iou_logits) when iou_delta=None");

    // 5. Default TrainConfig / LossConfig / TalConfig serde omits stal_min_px, golsd_weight, golsd_temp.
    let def_json = serde_json::to_value(TrainConfig::for_arch("folo2-n")).unwrap();
    assert!(def_json["loss"].get("golsd_weight").is_none());
    assert!(def_json["loss"].get("golsd_temp").is_none());
    assert!(def_json["loss"]["tal"].get("stal_min_px").is_none());

    // 6. GO-LSD rejects overflowing (`1e20`) and subnormal (`1e-40`) temperatures in both config and loss entry points.
    for bad_t in [1e20f32, 1e-40f32] {
        let bad_loss = LossConfig { golsd_temp: bad_t, ..LossConfig::default() };
        assert!(bad_loss.validate_params().is_err(), "expected validate_params err for temp={bad_t}");
        let z = Tensor::zeros([1, 16, 2]);
        let m = Tensor::ones([1, 2]);
        assert!(go_lsd_loss(&z, &z, &m, bad_t).is_err(), "expected go_lsd_loss err for temp={bad_t}");
    }

    // 7. STAL rejects NaN / zero-area / inverted GT boxes and transfers 2 matches when large GT owns 3 anchors.
    let pts = [[4.0, 4.0], [12.0, 4.0], [20.0, 4.0]];
    let pds =
        [Xyxy::new(0.0, 0.0, 24.0, 8.0), Xyxy::new(0.0, 0.0, 24.0, 8.0), Xyxy::new(0.0, 0.0, 24.0, 8.0)];
    let scores = [0.95f32, 0.05, 0.95, 0.05, 0.95, 0.05];
    let tal = TalConfig { min_box_size: 0.0, stal_min_px: 16.0, ..TalConfig::default() };
    let bad_asg = assign(
        &scores,
        2,
        &pds,
        &pts,
        &[Xyxy::new(f32::NAN, 0.0, 4.0, 4.0), Xyxy::new(4.0, 4.0, 4.0, 8.0), Xyxy::new(8.0, 8.0, 4.0, 4.0)],
        &[0, 0, 1],
        &tal,
    );
    assert_eq!(bad_asg.num_fg, 0, "STAL must never rescue NaN/zero-area/inverted GT boxes");
    // Large GT (24x24, sqrt(area)=24 >= 16) owns all 3 anchors initially; tiny GT (4x4) needs 2 matches
    // -> steals 2 while large keeps 1.
    let pds_large =
        [Xyxy::new(0.0, 0.0, 24.0, 24.0), Xyxy::new(0.0, 0.0, 24.0, 24.0), Xyxy::new(0.0, 0.0, 24.0, 24.0)];
    let steal_asg = assign(
        &scores,
        2,
        &pds_large,
        &pts,
        &[Xyxy::new(0.0, 0.0, 24.0, 24.0), Xyxy::new(2.0, 2.0, 6.0, 6.0)],
        &[0, 1],
        &tal,
    );
    let large_n =
        steal_asg.fg_mask.iter().enumerate().filter(|&(i, &f)| f && steal_asg.target_gt[i] == 0).count();
    let tiny_n =
        steal_asg.fg_mask.iter().enumerate().filter(|&(i, &f)| f && steal_asg.target_gt[i] == 1).count();
    assert_eq!(
        (large_n, tiny_n),
        (1, 2),
        "tiny GT should receive full 2-match guarantee while large keeps 1"
    );

    // 7b. STAL checks unassigned anchors beyond `probe_k` before last-resort stealing from a `min_k` small donor.
    let pts10: Vec<[f32; 2]> = (0..10).map(|i| [4.0 + i as f32 * 8.0, 4.0]).collect();
    let pds10: Vec<Xyxy> = (0..10)
        .map(|i| {
            let x = 4.0 + i as f32 * 8.0;
            Xyxy::new(x - 2.0, 2.0, x + 2.0, 6.0)
        })
        .collect();
    // 5 small GTs: g0..g3 cover pairs (0,1), (2,3), (4,5), (6,7) cleanly; g4 sits near anchor 0
    // (losing conflicts inside `probe_k = 8`) while anchors 8 and 9 remain unassigned.
    let gts5 = [
        Xyxy::new(2.0, 2.0, 14.0, 6.0),
        Xyxy::new(18.0, 2.0, 30.0, 6.0),
        Xyxy::new(34.0, 2.0, 46.0, 6.0),
        Xyxy::new(50.0, 2.0, 62.0, 6.0),
        Xyxy::new(3.0, 2.5, 5.0, 5.5),
    ];
    let mut scores10 = vec![0.01f32; 10 * 5];
    for g in 0..4 {
        scores10[(2 * g) * 5 + g] = 0.99;
        scores10[(2 * g + 1) * 5 + g] = 0.99;
    }
    let wide_asg = assign(&scores10, 5, &pds10, &pts10, &gts5, &[0, 1, 2, 3, 4], &tal);
    let counts5: Vec<usize> = (0..5)
        .map(|g| {
            wide_asg.fg_mask.iter().enumerate().filter(|&(i, &f)| f && wide_asg.target_gt[i] == g).count()
        })
        .collect();
    assert_eq!(
        counts5,
        vec![2, 2, 2, 2, 2],
        "g4 must take free anchors 8..9 instead of robbing g0 below min_k"
    );

    // 7c. BirkhoffNeckMix::forward stays finite under active `with_autocast(true, ...)`.
    let mhc_amp = next.neck.mhc_mix.as_ref().unwrap();
    let amp_in = [
        Tensor::zeros([1, mhc_amp.channels[0], 4, 4]),
        Tensor::zeros([1, mhc_amp.channels[1], 2, 2]),
        Tensor::zeros([1, mhc_amp.channels[2], 1, 1]),
    ];
    let amp_out = folo_core::with_autocast(true, || mhc_amp.forward(amp_in)).unwrap();
    assert!(amp_out.iter().all(|t| f32s(t).iter().all(|v| v.is_finite())));

    // 8. W2 barycenter handles huge finite weights (f64::MAX / 2) without overflow, and Soft-NMS rejects W2.
    let bx1 = Xyxy::new(90.0, 90.0, 110.0, 110.0);
    let w_big = w2_barycenter(&[bx1], &[f64::MAX / 2.0]).unwrap();
    assert!(
        [w_big.x1, w_big.y1, w_big.x2, w_big.y2].iter().all(|v| v.is_finite())
            && (w_big.x1 - 90.0).abs() < 1e-4
            && (w_big.x2 - 110.0).abs() < 1e-4
    );
    let wp_big = w2_barycenter_precision(&[bx1], &[f64::MAX / 2.0], &[[10.0; 4]]).unwrap();
    assert!(
        [wp_big.x1, wp_big.y1, wp_big.x2, wp_big.y2].iter().all(|v| v.is_finite())
            && (wp_big.x1 - 90.0).abs() < 1e-4
    );
    let bad_pred =
        PredictConfig { nms_kind: NmsKind::SoftLinear, fusion: BoxFusion::W2, ..PredictConfig::default() };
    assert!(Predictor::new_v2(base, bad_pred).is_err(), "Soft-NMS + BoxFusion::W2 must be rejected");
}

#[test]
fn mhc_fullpad_int8_folded_dequant_matches_fake_quant() {
    use folo_vision::model::quant::{FakeQuant, Method, calibrate_v2};

    let cfg = v2_cfg("n", 4).with_fdr_loops(1).with_mhc_neck(true).with_iou_head(true);
    let mut m = v2_model(cfg, Some(77));
    randomize_bn_params(&m, 79, (0.8, 1.25), (-0.1, 0.1));
    activate_zero_inits(&m, 83);
    m.eval();
    m.fuse().unwrap();

    let imgs: Vec<Tensor> = (0..3).map(|i| rand_img_tensor(1, 64, 64, 100 + i)).collect();
    let cal = calibrate_v2(&m, || imgs.iter().cloned().map(Ok), Method::MinMax).unwrap();
    let x = rand_img_tensor(2, 64, 64, 123);

    let fake_feats = {
        let _g = no_grad();
        FakeQuant::new(&cal).features_v2(&m, &x).unwrap()
    };
    m.set_int8(Some(cal)).unwrap();
    let int8_feats = {
        let _g = no_grad();
        m.forward_features(&x).unwrap()
    };
    for l in 0..3 {
        let a = f32s(&int8_feats[l]);
        let b = f32s(&fake_feats[l]);
        assert_eq!(a.len(), b.len());
        let max_diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 5e-2, "int8 FullPad x mHC level {l} max_diff={max_diff}");
    }
}
