//! GPU parity tests for FOLO v2-Iso ([`FoloV2Model`]): candidate-first GPU head vs dense (`F32`/`F16`, `o2m`/`o2o`,
//! DFL fusion & score rules, overflow, `ForwardPlans`), dense `ForwardPlans` + `iou_head` + `Predictor::new_v2` parity,
//! and GPU dense distillation (`--teacher`) with a `folo2-n` teacher.

mod common;

use common::gpu::{det_bits, f32s, gpu_train_cfg, gpu_with_tc, on_dev, synth_data};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_nn::Module;
use folo_nn::io::ModelFile;
use folo_test_support::{TestDir, TestFile};
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, FoloV2Config, FoloV2Model};
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::predict::{PredictConfig, Predictor};
use folo_vision::train::ResumeOverrides;
use folo_vision::{DistillConfig, TrainConfig, TrainOptions, Trainer};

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
fn check_lazy_vs_dense(m: &FoloV2Model, x: &Tensor, nms: &NmsConfig, what: &str) {
    assert!(m.candidates_first_applies(x.device(), nms), "{what}");
    let want = {
        let _g = no_grad();
        m.forward(x).unwrap().detections(nms, 0.0).unwrap()
    };
    let got = finish_v2(m, x, nms);
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(det_bits(g), det_bits(w), "{what} img {i}");
    }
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
                check_lazy_vs_dense(&m, &x, &nms, &format!("{dt:?} {} conf={conf}", head.as_str()));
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
                check_lazy_vs_dense(&m, &x, &nms, &format!("{dt:?} {} {fusion:?} {score:?}", head.as_str()));
            }
            let x_big = on_dev(&Tensor::rand_uniform([1, 3, 320, 320], 0.0, 1.0, &mut rng), dev)
                .to_dtype(dt)
                .unwrap();
            let ovf =
                NmsConfig { conf: 0.0, iou: 0.7, max_det: 300, multi_label: false, ..NmsConfig::default() };
            check_lazy_vs_dense(&m, &x_big, &ovf, &format!("{dt:?} {} ovf", head.as_str()));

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
                let got = finish_v2(&m, &x, &plan_nms);
                assert_eq!(got.len(), want.len(), "{dt:?} {} step {step}: batch length", head.as_str());
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(det_bits(g), det_bits(w), "{dt:?} {} step {step} img {i}", head.as_str());
                }
            }
            assert!(m.plan_replays() - before >= 2, "{:?}", m.plan_refusal());
        }
    }
}

#[test]
fn v2_gpu_forward_plans_dense_iou_head_and_predictor_parity() {
    let Some((dev, _, _guard)) = gpu_with_tc(true) else { return };
    let m_gpu = v2_model(4, HeadMode::O2o, true, dev, DType::F32, -0.2);
    let mut m_cpu = m_gpu.fused_eval_clone().unwrap();
    m_cpu.to_device(Device::Cpu).unwrap();
    assert!(!m_gpu.candidates_first_applies(dev, &NmsConfig::default()));

    let x_cpu = Tensor::rand_uniform([1, 3, 128, 128], 0.0, 1.0, &mut Rng::seed(91));
    let x_gpu = on_dev(&x_cpu, dev);
    let eval_tri = |m: &FoloV2Model, x: &Tensor| -> [Vec<f32>; 3] {
        let _g = no_grad();
        let o = m.forward(x).unwrap();
        [f32s(&o.box_raw), f32s(&o.cls_raw), f32s(o.iou_raw.as_ref().unwrap())]
    };
    let (ref_gpu, ref_cpu) = (eval_tri(&m_gpu, &x_gpu), eval_tri(&m_cpu, &x_cpu));
    for (g, c) in ref_gpu.iter().zip(&ref_cpu) {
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

    // Mutating a public layer activation must never replay stale dispatches.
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

    // End-to-end `Predictor::new_v2` GPU vs CPU.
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
        for (g, c) in first.detections[..top_k].iter().zip(&ref_pred.detections[..top_k]) {
            assert_eq!(g.class, c.class);
            assert!((g.score - c.score).abs() < 2e-3);
            assert!(g.bbox.to_array().iter().zip(c.bbox.to_array()).all(|(a, b)| (a - b).abs() < 0.25));
        }
        let _ = DEFAULT_IOU_FUSION_ALPHA;
    }
}

#[test]
fn v2_gpu_distillation_with_iou_head_and_teacher_plans() {
    use folo_nn::io::{BestState, CheckpointParts, FileKind, Metadata, RngState, save_checkpoint};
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
    {
        let d0 = data();
        let v2_cfg = FoloV2Config::new("n", 2).unwrap().with_iou_head(true);
        let make = || {
            let mut m = FoloV2Model::new(v2_cfg.clone()).unwrap();
            m.set_classes(d0.classes.clone()).unwrap();
            m.set_imgsz(base.imgsz);
            m
        };
        let (v2, shadow) = (make(), make());
        let mc = v2.config().to_model_config().unwrap();
        let meta = Metadata::new(FileKind::Checkpoint, mc, d0.classes.clone(), base.imgsz).unwrap();
        let mut train_json = serde_json::to_value(&base).unwrap();
        train_json.as_object_mut().unwrap().insert("train_images".into(), serde_json::json!(d0.train.len()));
        let groups = folo_nn::optim::StandardGroups::from_module(&v2).into_groups(
            base.lr0,
            base.momentum,
            base.weight_decay,
        );
        let opt = folo_nn::optim::AdamW::new(groups).unwrap();
        let sched = folo_nn::LrSchedule::new(folo_nn::DecayKind::Linear, 1, 4, 0.01, 0.0, 0.1, 0.8).unwrap();
        let ema = folo_nn::ModelEma::with_params(shadow, &v2, 0.9999, 2000.0).unwrap();
        let rng = RngState { seed: base.seed, streams: Default::default() };
        let parts = CheckpointParts {
            model: &v2,
            ema: Some(&ema),
            optimizer: &opt,
            schedule: &sched,
            rng: &rng,
            epoch: 0,
            best: BestState::default(),
            train_config: &train_json,
        };
        save_checkpoint(&ckpt_seed, &meta, &parts).unwrap();
    }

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
