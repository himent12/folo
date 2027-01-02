//! FOLO v2 next-gen architecture & training math: `LoopedFdrHead`, `BirkhoffNeckMix`, `go_lsd_loss`,
//! STAL (`stal_min_px`), Wasserstein-2 fusion (`BoxFusion::W2`), IO, ONNX, int8, and `Trainer`.

use folo_api::RunStatus;
use folo_core::Device;
use folo_nn::io::ModelFile;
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

const YOLO26N_FUSED_PARAMS: usize = 2_408_932;

fn count_gt(asg: &folo_vision::Assignment, g: usize, pos: bool) -> usize {
    asg.fg_mask
        .iter()
        .enumerate()
        .filter(|&(a, &fg)| fg && asg.target_gt[a] == g && (!pos || asg.target_scores[a] > 0.0))
        .count()
}

#[test]
fn fdr_mhc_budget_io_onnx_gradients_and_int8() {
    // 1. Param budgets, StandardGroups, and step-0 identity
    let next_cfg = v2_cfg("n", 80).with_fdr_loops(1).with_mhc_neck(true).with_iou_head(true);
    let mut next = v2_model(next_cfg.clone(), Some(7));
    let sg = folo_nn::optim::StandardGroups::from_module(&next);
    assert!(
        sg.bn.iter().any(|(n, _)| n.ends_with(".step_gamma"))
            && sg.bn.iter().any(|(n, _)| n.ends_with(".mix_logits"))
            && sg.depthwise.iter().any(|n| n == "head.fdr.dw_conv.weight")
    );
    next.fuse().unwrap();
    assert!(next.num_parameters() < YOLO26N_FUSED_PARAMS);

    let (x, b123, n123) = (
        rand_img_tensor(1, 64, 64, 19),
        v2_model(v2_cfg("n", 4), Some(123)),
        v2_model(v2_cfg("n", 4).with_mhc_neck(true).with_fdr_loops(1), Some(123)),
    );
    b123.eval();
    n123.eval();
    {
        let _g = no_grad();
        let (ob, on) = (b123.forward(&x).unwrap(), n123.forward(&x).unwrap());
        assert!(
            on.aux_box_raw.is_empty()
                && f32s(&ob.box_raw) == f32s(&on.box_raw)
                && f32s(&ob.cls_raw) == f32s(&on.cls_raw)
        );
    }

    // 2. Fuse parity, .folo IO, transfer, ONNX export, int8 FakeQuant parity
    let dir = TestDir::new("v2-fdr-mhc");
    let cfg =
        v2_cfg("n", 5).with_head(HeadMode::O2o).with_iou_head(true).with_fdr_loops(2).with_mhc_neck(true);
    let mut m = v2_model(cfg.clone(), Some(42));
    randomize_bn_params(&m, 91, (0.75, 1.35), (-0.15, 0.15));
    activate_mhc_fdr(&m, &mut CoreRng::seed(107), 1.5, 0.15);
    m.set_classes((0..5).map(|i| format!("obj{i}")).collect()).unwrap();
    m.set_imgsz(64);
    m.eval();
    let (up, fp, m_fused, _) = check_v2_io_and_fuse(&dir, "fdr_mhc", &m, &x);
    assert!(!m_fused.candidates_first_applies(Device::Cpu, &NmsConfig::default()));
    let mut dst_o = v2_model(cfg, Some(99));
    dst_o.set_classes((0..5).map(|i| format!("alt{i}")).collect()).unwrap();
    let trep = dst_o.transfer_from(&ModelFile::open(&up).unwrap()).unwrap();
    assert!(
        trep.missing.iter().any(|n| n == "head.fdr.cls_delta.weight")
            && trep.loaded.iter().any(|n| n == "neck.mhc_mix.mix_logits")
    );
    let inf = FoloV2Model::from_file_for_inference(&ModelFile::open(&fp).unwrap(), Device::Cpu, DType::F32)
        .unwrap();
    let _ = Predictor::new_v2(inf, PredictConfig { imgsz: 64, ..Default::default() })
        .unwrap()
        .predict(&folo_data::Image::new(64, 64, [128u8; 3]))
        .unwrap();

    let mut m_o2m = m_fused.fused_eval_clone().unwrap();
    m_o2m.set_head_mode(HeadMode::O2m).unwrap();
    let oraw = m_o2m.to_onnx(&OnnxOptions::new(64)).unwrap();
    assert_eq!(
        (
            oraw.metadata.get("folo.v2.fdr_loops").map(String::as_str),
            oraw.metadata.get("folo.v2.mhc_neck").map(String::as_str)
        ),
        (Some("2"), Some("true"))
    );
    let dec = OnnxOptions { decode: true, ..OnnxOptions::new(64) };
    assert!(
        oraw.ops.iter().any(|o| o == "LogSoftmax")
            && m_o2m.to_onnx_with_axes(&dec, DynamicAxes::ALL).unwrap().outputs.len() == 1
            && m_fused.to_onnx(&dec).unwrap().outputs[0].name == "detections"
    );

    let mut m_q8 =
        v2_model(v2_cfg("n", 4).with_fdr_loops(1).with_mhc_neck(true).with_iou_head(true), Some(77));
    randomize_bn_params(&m_q8, 79, (0.8, 1.25), (-0.1, 0.1));
    activate_mhc_fdr(&m_q8, &mut CoreRng::seed(83), 1.5, 0.15);
    m_q8.eval();
    m_q8.fuse().unwrap();
    let imgs: Vec<Tensor> = (0..3).map(|i| rand_img_tensor(1, 64, 64, 100 + i)).collect();
    check_v2_int8_fake_quant_parity(
        &mut m_q8,
        &imgs,
        &rand_img_tensor(2, 64, 64, 123),
        5e-2,
        "int8 FullPad x mHC",
    );

    // 3. aux_box_raw GO-LSD gradients + auto_batch param parity
    let gcfg = v2_cfg("n", 4).with_fdr_loops(2).with_mhc_neck(true).with_iou_head(true);
    let mg = v2_model(gcfg.clone(), Some(31));
    activate_mhc_fdr(&mg, &mut CoreRng::seed(33), 1.5, 0.15);
    let out = mg.forward(&rand_img_tensor(2, 64, 64, 37)).unwrap();
    assert_eq!(out.aux_box_raw.len(), 2);
    let targets = [
        ImageTargets { boxes: vec![Xyxy::new(10., 10., 36., 36.)], labels: vec![0], weights: None },
        ImageTargets { boxes: vec![Xyxy::new(20., 20., 26., 26.)], labels: vec![2], weights: None },
    ];
    let lcfg = LossConfig {
        tal: TalConfig { stal_min_px: 16.0, ..Default::default() },
        golsd_weight: 0.5,
        golsd_temp: 2.0,
        ..Default::default()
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
    let grads = det_loss.total.add(&l_golsd).unwrap().backward().unwrap();
    for key in [
        "backbone.stem.conv.conv.weight",
        "neck.mhc_mix.mix_logits",
        "head.fdr.box_delta.weight",
        "head.fdr.in_proj.weight",
    ] {
        let p = mg.named_parameters().into_iter().find(|(n, _)| n == key).unwrap().1;
        let g = f32s(grads.get(&p).unwrap());
        assert!(g.iter().all(|v| v.is_finite()) && g.iter().any(|v| v.abs() > 1e-8), "{key}");
    }
    let mc = gcfg.to_model_config().unwrap();
    let tc = TrainConfig {
        imgsz: 64,
        v2_fdr_loops: Some(2),
        v2_mhc_neck: Some(true),
        v2_iou_head: Some(true),
        ..TrainConfig::for_arch("folo2-n")
    };
    assert_eq!(Detector::new(&mc).unwrap().num_parameters(), mg.num_parameters());
    assert_eq!(
        estimate_training_footprint(
            &AutoBatchRequest::from_train_config(&tc, 4, 8, None, None, None).unwrap().with_model_config(mc)
        )
        .unwrap()
        .model_params,
        mg.num_parameters()
    );
}

#[test]
fn stal_w2_barycenter_trainer_and_review_regressions() {
    use folo_vision::fusion::wasserstein::{w2_barycenter, w2_barycenter_precision};
    use folo_vision::model::v2::{fdr_summary, sinkhorn_knopp_3x3};
    use folo_vision::nms::NmsKind;

    // 1. STAL: 4px/8px, occluded inside 100x100, grid vs brute-force bit-exact, degenerate/steal/wide-fallback
    let anchors = make_anchors(128, 128, &[8, 16, 32], 0.5);
    let (pts, n_a, nc) = (anchors.points_px(), anchors.len(), 3usize);
    let pd_scores = vec![0.35f32; n_a * nc];
    let pd_b: Vec<Xyxy> = pts.iter().map(|&[px, py]| Xyxy::new(px - 2., py - 2., px + 2., py + 2.)).collect();
    let run = |pds: &[Xyxy], gts: &[Xyxy], lbls: &[u32], tal: TalConfig| {
        assign(&pd_scores, nc, pds, &pts, gts, lbls, &tal)
    };
    let (t4, t8, big, inner) = (
        Xyxy::new(30., 30., 34., 34.),
        Xyxy::new(92., 92., 100., 100.),
        Xyxy::new(10., 10., 110., 110.),
        Xyxy::new(50., 50., 54., 54.),
    );
    let stal16 = TalConfig { min_box_size: 0.0, stal_min_px: 16.0, ..Default::default() };
    assert_eq!(count_gt(&run(&pd_b, &[t4, t8], &[0, 1], TalConfig::default()), 0, true), 0);
    let sa = run(&pd_b, &[t4, t8], &[0, 1], stal16);
    assert!(count_gt(&sa, 0, true) >= 2 && count_gt(&sa, 1, true) >= 2);
    let pd_big: Vec<Xyxy> =
        pts.iter().map(|&[px, py]| Xyxy::new(px - 28., py - 28., px + 28., py + 28.)).collect();
    assert_eq!(count_gt(&run(&pd_big, &[big, inner], &[0, 2], TalConfig::default()), 1, true), 0);
    let occ = run(&pd_big, &[big, inner], &[0, 2], TalConfig { stal_min_px: 16.0, ..Default::default() });
    assert!(count_gt(&occ, 1, true) >= 1 && count_gt(&occ, 0, true) >= 1);

    let mut rng = CoreRng::seed(601);
    let (bx, cx) = (
        Tensor::rand_uniform([1, 64, n_a], -1.5, 2.5, &mut rng),
        Tensor::rand_uniform([1, nc, n_a], -3., 2., &mut rng),
    );
    let targs = [ImageTargets { boxes: vec![big, t4, t8], labels: vec![0, 1, 2], weights: None }];
    let lcfg = LossConfig { tal: stal16, ..Default::default() };
    let gg = assign_batch(&bx, &cx, &anchors, &targs, &lcfg).unwrap();
    let mut irreg = anchors;
    irreg.levels.clear();
    let general = assign_batch(&bx, &cx, &irreg, &targs, &lcfg).unwrap();
    assert_eq!(
        (&gg.anchor, &gg.label, &gg.target, gg.score.iter().map(|v| v.to_bits()).collect::<Vec<_>>()),
        (
            &general.anchor,
            &general.label,
            &general.target,
            general.score.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        )
    );

    let (pts3, sc3) = ([[4., 4.], [12., 4.], [20., 4.]], [0.95f32, 0.05, 0.95, 0.05, 0.95, 0.05]);
    assert_eq!(
        assign(
            &sc3,
            2,
            &[Xyxy::new(0., 0., 24., 8.); 3],
            &pts3,
            &[Xyxy::new(f32::NAN, 0., 4., 4.), Xyxy::new(4., 4., 4., 8.), Xyxy::new(8., 8., 4., 4.)],
            &[0, 0, 1],
            &stal16
        )
        .num_fg,
        0
    );
    let steal = assign(
        &sc3,
        2,
        &[Xyxy::new(0., 0., 24., 24.); 3],
        &pts3,
        &[Xyxy::new(0., 0., 24., 24.), Xyxy::new(2., 2., 6., 6.)],
        &[0, 1],
        &stal16,
    );
    assert_eq!((count_gt(&steal, 0, false), count_gt(&steal, 1, false)), (1, 2));
    let pts10: Vec<[f32; 2]> = (0..10).map(|i| [4. + i as f32 * 8., 4.]).collect();
    let pds10: Vec<Xyxy> = pts10.iter().map(|&[x, _]| Xyxy::new(x - 2., 2., x + 2., 6.)).collect();
    let mut sc10 = vec![0.01f32; 50];
    for g in 0..4 {
        (sc10[(2 * g) * 5 + g], sc10[(2 * g + 1) * 5 + g]) = (0.99, 0.99);
    }
    let wide = assign(
        &sc10,
        5,
        &pds10,
        &pts10,
        &[
            Xyxy::new(2., 2., 14., 6.),
            Xyxy::new(18., 2., 30., 6.),
            Xyxy::new(34., 2., 46., 6.),
            Xyxy::new(50., 2., 62., 6.),
            Xyxy::new(3., 2.5, 5., 5.5),
        ],
        &[0, 1, 2, 3, 4],
        &stal16,
    );
    assert_eq!((0..5).map(|g| count_gt(&wide, g, false)).collect::<Vec<_>>(), [2; 5]);

    // 2. W2 NMS + huge weights + Soft-NMS rejection + Trainer e2e
    let dets = non_max_suppression_with(
        &[Xyxy::new(50., 50., 90., 90.), Xyxy::new(52., 48., 92., 88.), Xyxy::new(49., 51., 89., 91.)],
        &[0.90, 0.75, 0.80],
        Some(&[[10.; 4], [2.; 4], [6.; 4]]),
        1,
        &NmsConfig { conf: 0.25, iou: 0.6, fusion: BoxFusion::W2, fusion_iou: 0.6, ..Default::default() },
    );
    assert!(dets.len() == 1 && dets[0].bbox.x2 > dets[0].bbox.x1);
    let bx1 = Xyxy::new(90., 90., 110., 110.);
    for got in [
        w2_barycenter(&[bx1], &[f64::MAX / 2.0]).unwrap(),
        w2_barycenter_precision(&[bx1], &[f64::MAX / 2.0], &[[10.; 4]]).unwrap(),
    ] {
        assert!(
            got.to_array().iter().all(|v| v.is_finite())
                && (got.x1 - 90.).abs() < 1e-4
                && (got.x2 - 110.).abs() < 1e-4
        );
    }
    assert!(
        Predictor::new_v2(
            v2_model(v2_cfg("n", 4), Some(1)),
            PredictConfig { nms_kind: NmsKind::SoftLinear, fusion: BoxFusion::W2, ..Default::default() }
        )
        .is_err()
    );

    let (dir, ds_cfg) = (TestDir::new("v2-fdr-train"), shapes_cfg(4, 2, 64, 12, &["circle", "square"]));
    let mut tcfg = TrainConfig { seed: 42, v2_fdr_loops: Some(1), v2_mhc_neck: Some(true), ..tiny_v2(1, 2) };
    (tcfg.loss.golsd_weight, tcfg.loss.tal.stal_min_px) = (0.5, 16.0);
    let mut tr = Trainer::new(tcfg, synth_train_data(&ds_cfg), train_opts(Some(&dir)).0).unwrap();
    assert_eq!((tr.run().unwrap().status, tr.epochs_completed()), (RunStatus::Completed, 1));
    let mc = ModelFile::open(dir.join("weights/last.folo")).unwrap().metadata().config.clone();
    assert_eq!((mc.fdr_loops, mc.mhc_neck), (Some(1), Some(true)));

    // 3. Sinkhorn autocast, FDR extreme entropy, iou_delta=None passthrough, Birkhoff autocast, bad GO-LSD temps
    let h_t = folo_core::with_autocast(true, || {
        sinkhorn_knopp_3x3(
            &Tensor::from_slice(&[1000.0f32, 0., 0., 1000., 0., 0., 1000., 0., 0.], [3, 3]).unwrap(),
        )
    })
    .unwrap();
    let h = h_t.to_vec::<f32>().unwrap();
    assert!(
        h_t.dtype() == DType::F32
            && (0..3).all(|r| ((0..3).map(|c| h[r * 3 + c]).sum::<f32>() - 1.0).abs() < 1e-4
                && ((0..3).map(|c| h[c * 3 + r]).sum::<f32>() - 1.0).abs() < 1e-4)
    );

    let mut ext = vec![0.0f32; 16];
    (ext[1], ext[4], ext[5]) = (f32::NEG_INFINITY, 500.0, -500.0);
    let l_ext = Tensor::from_vec(ext, [1, 16, 1, 1]).unwrap().requires_grad_();
    let sum = fdr_summary(
        &l_ext,
        4,
        &Tensor::from_slice(&[0.0f32, 1. / 3., 2. / 3., 1.], [1, 1, 4, 1, 1]).unwrap(),
    )
    .unwrap();
    assert!(
        f32s(&sum).iter().all(|v| v.is_finite())
            && f32s(sum.sum_all().unwrap().backward().unwrap().get(&l_ext).unwrap())
                .iter()
                .all(|v| v.is_finite())
    );

    let m_ni = v2_model(v2_cfg("n", 4).with_mhc_neck(true).with_fdr_loops(1), Some(5));
    let fdr = m_ni.head.fdr.as_ref().unwrap();
    let (ft, b0, c0, io) = (
        Tensor::zeros([1, fdr.c_box, 2, 2]),
        Tensor::zeros([1, 4 * fdr.reg_max, 2, 2]),
        Tensor::zeros([1, fdr.num_classes, 2, 2]),
        Tensor::ones([1, 1, 2, 2]),
    );
    assert!(
        fdr.iou_delta.is_none()
            && fdr.refine_level(&ft, b0.clone(), c0, Some(io.clone()), false).unwrap().2.is_some()
            && fdr.refine_box_only(&ft, b0, Some(io)).unwrap().1.is_some()
    );
    let mhc = m_ni.neck.mhc_mix.as_ref().unwrap();
    assert!(
        folo_core::with_autocast(true, || mhc.forward([
            Tensor::zeros([1, mhc.channels[0], 4, 4]),
            Tensor::zeros([1, mhc.channels[1], 2, 2]),
            Tensor::zeros([1, mhc.channels[2], 1, 1])
        ]))
        .unwrap()
        .iter()
        .all(|t| f32s(t).iter().all(|v| v.is_finite()))
    );
    for bad_t in [1e20f32, 1e-40f32] {
        assert!(
            LossConfig { golsd_temp: bad_t, ..Default::default() }.validate_params().is_err()
                && go_lsd_loss(
                    &Tensor::zeros([1, 16, 2]),
                    &Tensor::zeros([1, 16, 2]),
                    &Tensor::ones([1, 2]),
                    bad_t
                )
                .is_err()
        );
    }
}
