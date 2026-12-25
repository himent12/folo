//! Unit tests for [`Teacher`], multi-teacher ensembles, weighted averaging, CrossKD, and IoU-head KD.

use super::*;
use crate::model::v2::{FoloV2Config, FoloV2Model};
use folo_core::rng::Rng;
use folo_test_support::TestDir;

fn f32_bits(t: &Tensor) -> Vec<u32> {
    t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    let (av, bv) = (a.to_vec::<f32>().unwrap(), b.to_vec::<f32>().unwrap());
    assert_eq!(av.len(), bv.len());
    av.iter().zip(&bv).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn retired_teachers_resolve_only_from_the_original_cached_file() {
    let cache = TestDir::new("teacher-cache");
    for name in ["folo-s-coco", "folo-n-coco-v6-f16", "folo2-s-plus-coco"] {
        assert!(folo_api::weights::find(name).is_none());
        assert!(resolve_teacher_in(name, &cache).unwrap_err().to_string().contains("retired"));
        let saved = cache.join(format!("{name}.folo"));
        std::fs::write(&saved, []).unwrap();
        assert_eq!(resolve_teacher_in(name, &cache).unwrap(), saved);
    }
    std::fs::write(cache.join("folo-n-coco-v7.folo"), []).unwrap();
    assert!(resolve_teacher_in("folo-n-coco-v7", &cache).is_err());
}

#[test]
fn teacher_supports_cross_kd_and_cross_forward_grad_flow() {
    use crate::loss::distill::DistillAdapters;
    use crate::model::FoloModel;

    let dir = TestDir::new("teacher-cross-kd");
    let mut rng = Rng::seed(77);
    let teacher_v2 = FoloV2Model::with_rng(FoloV2Config::new("s", 3).unwrap(), &mut rng).unwrap();
    let t_path = dir.join("folo2-s.folo");
    teacher_v2.save(&t_path).unwrap();

    let student_v2 = FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap(), &mut rng).unwrap();
    let student_det =
        Detector::from(FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap(), &mut rng).unwrap());
    let mut cfg = DistillConfig::new(t_path.to_string_lossy().as_ref());
    cfg.cross_kd_gain = 0.5;
    let (teacher, logs) = Teacher::load(&cfg, &student_det, Device::Cpu, false, false, None).unwrap();
    assert!(logs.iter().any(|(_, m)| m.contains("cross_kd_gain 0.5") && !m.contains("1x1 adapted")));
    assert!(teacher.supports_cross_kd(student_v2.head.c_box, student_v2.head.c_cls));
    assert!(!teacher.supports_cross_kd(48, 96));

    // Non-v2 student is still rejected when cross_kd_gain > 0.
    let v1_det = Detector::from(
        FoloModel::with_rng(folo_nn::io::ModelConfig::new("n", 3).unwrap(), &mut rng).unwrap(),
    );
    assert!(Teacher::load(&cfg, &v1_det, Device::Cpu, false, false, None).is_err());

    // Zero-adapter fast path (`folo2-s` -> `folo2-n`, both c_box=32, c_cls=64).
    let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng);
    let t_batch = teacher.batch(&x).unwrap();
    let (out, cross_feats) = student_v2.forward_with_cross_features(&x).unwrap();
    let cross_out = teacher.cross_forward(&cross_feats).unwrap();
    let loss = t_batch.cross_loss(&cross_out, &out.anchors, 4.0, &cfg, None).unwrap();
    assert!(loss.is_finite() && (loss.cls > 0.0 || loss.dfl > 0.0));
    let grads = loss.total.backward().unwrap();
    assert!(grads.get(&student_v2.backbone.stem.conv.conv.weight).is_some());
    for m in &teacher.models {
        for p in m.parameters() {
            assert!(grads.get(&p).is_none(), "teacher parameters must never accumulate grads");
        }
    }

    // Cross-scale adapted CrossKD (`folo2-l` c_box=64, c_cls=128 -> `folo2-n` c_box=32, c_cls=64).
    let mut teacher_l = FoloV2Model::with_rng(FoloV2Config::new("l", 3).unwrap(), &mut rng).unwrap();
    teacher_l.fuse().unwrap();
    let tl_path = dir.join("folo2-l.folo");
    teacher_l.save(&tl_path).unwrap();
    let mut l_cfg = DistillConfig::new(tl_path.to_string_lossy().as_ref());
    l_cfg.cross_kd_gain = 0.5;
    let (l_teacher, l_logs) = Teacher::load(&l_cfg, &student_det, Device::Cpu, false, false, None).unwrap();
    assert!(l_logs.iter().any(|(_, m)| m.contains("cross_kd_gain 0.5 (1x1 adapted)")));
    let adapters = DistillAdapters::new(
        None,
        Some(((student_v2.head.c_box, student_v2.head.c_cls), l_teacher.primary_v2_head_widths().unwrap())),
        &mut rng,
    )
    .unwrap();
    let l_batch = l_teacher.batch(&x).unwrap();
    let (l_out, s_cross) = student_v2.forward_with_cross_features(&x).unwrap();
    let adapted = adapters.project_cross_features(&s_cross).unwrap();
    let l_cross_out = l_teacher.cross_forward(&adapted).unwrap();
    let l_loss = l_batch.cross_loss(&l_cross_out, &l_out.anchors, 4.0, &l_cfg, None).unwrap();
    assert!(l_loss.is_finite() && (l_loss.cls > 0.0 || l_loss.dfl > 0.0));
    let l_grads = l_loss.total.backward().unwrap();
    assert!(l_grads.get(&student_v2.backbone.stem.conv.conv.weight).is_some());
    for p in adapters.parameters() {
        assert!(l_grads.get(&p).is_some(), "CrossKD adapter param must receive gradients");
    }
    for m in &l_teacher.models {
        for p in m.parameters() {
            assert!(l_grads.get(&p).is_none(), "teacher parameters must never accumulate grads");
        }
    }
}

#[test]
fn multi_teacher_ensemble_resolves_and_averages_raw_logits_in_f32() {
    let dir = TestDir::new("teacher-ensemble");
    let mut rng = Rng::seed(99);
    let t1 = FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap(), &mut rng).unwrap();
    let t2 = FoloV2Model::with_rng(FoloV2Config::new("s", 3).unwrap(), &mut rng).unwrap();
    let p1 = dir.join("t1.folo");
    let p2 = dir.join("t2.folo");
    t1.save(&p1).unwrap();
    t2.save(&p2).unwrap();

    // Comma-separated parsing, whitespace trimming, empty-entry rejection, and literal comma file.
    let list = format!("{}, {}", p1.display(), p2.display());
    assert_eq!(resolve_teachers_in(&list, &dir).unwrap(), vec![p1.clone(), p2.clone()]);
    assert!(resolve_teachers_in(&format!("{},", p1.display()), &dir).is_err());
    assert!(resolve_teachers_in(&format!(",{}", p2.display()), &dir).is_err());
    let comma_file = dir.join("a,b.folo");
    t1.save(&comma_file).unwrap();
    assert_eq!(resolve_teachers_in(comma_file.to_string_lossy().as_ref(), &dir).unwrap(), vec![comma_file]);

    let student_det =
        Detector::from(FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap(), &mut rng).unwrap());
    let mut cfg = DistillConfig::new(format!("{},{}", p1.display(), p2.display()));
    cfg.cwd_gain = 0.5;
    let (ens, logs) = Teacher::load(&cfg, &student_det, Device::Cpu, false, false, None).unwrap();
    assert_eq!(ens.num_teachers(), 2);
    assert_eq!(ens.weights(), &[0.5, 0.5]);
    assert!(logs.iter().any(|(_, m)| m.contains("2-teacher ensemble") && !m.contains("w=")));
    assert!(logs.iter().any(|(_, m)| m.contains("CWD target primary teacher 0")));

    // Verify exact F32 raw logit averaging against manually averaged individual teachers.
    let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng);
    let batch = ens.batch(&x).unwrap();
    let (o1, pyr1, o2) = {
        let _g = no_grad();
        let (o1, pyr1) = ens.models[0].forward_head_with_pyramid(&x, HeadMode::O2m).unwrap();
        let o2 = ens.models[1].forward_head(&x, HeadMode::O2m).unwrap();
        (o1, pyr1, o2)
    };
    let avg_box = o1.head.box_raw.add(&o2.head.box_raw).unwrap().mul_scalar(0.5).unwrap();
    let avg_cls = o1.head.cls_raw.add(&o2.head.cls_raw).unwrap().mul_scalar(0.5).unwrap();
    let want_targets =
        DistillTargets::new(&TeacherView::new(&avg_box, &avg_cls, o1.head.reg_max, cfg.temperature).unwrap())
            .unwrap();

    // `teacher_weights: None` matches manual equal `1/M` averaging bit-for-bit.
    let TeacherBatchKind::Targets { targets: got_targets, .. } = &batch.kind else {
        panic!("expected host targets on CPU");
    };
    assert_eq!(f32_bits(&got_targets.cls_prob), f32_bits(&want_targets.cls_prob));
    assert_eq!(f32_bits(&got_targets.box_prob), f32_bits(&want_targets.box_prob));

    let (sb, sc) = (
        Tensor::randn(o1.head.box_raw.shape().clone(), 0.0, 1.0, &mut rng),
        Tensor::randn(o1.head.cls_raw.shape().clone(), 0.0, 1.0, &mut rng),
    );
    let got_loss = batch.loss(&sb, &sc, &o1.head.anchors, 4.0, &cfg, None).unwrap();
    let want_loss = crate::loss::distill::distill_loss(&sb, &sc, &want_targets, 4.0, &cfg).unwrap();
    assert_eq!(got_loss.cls.to_bits(), want_loss.cls.to_bits());
    assert_eq!(got_loss.dfl.to_bits(), want_loss.dfl.to_bits());

    // Pyramid targets primary teacher 0 identically.
    let got_pyr = batch.pyramid().expect("CWD enabled returns primary teacher 0 pyramid");
    for l in 0..3 {
        assert_eq!(got_pyr[l].to_vec::<f32>().unwrap(), pyr1[l].to_vec::<f32>().unwrap());
    }
}

#[test]
fn multi_scale_splits_teacher_plan_limit_across_ensemble() {
    let dir = TestDir::new("teacher-ms-plan-limit");
    let mut rng = Rng::seed(123);
    let mut m = FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap(), &mut rng).unwrap();
    m.fuse().unwrap();
    let p = dir.join("t.folo");
    m.save(&p).unwrap();
    let ps = p.to_string_lossy().into_owned();
    let student =
        Detector::from(FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap(), &mut rng).unwrap());

    // Fixed scale leaves plan limit unbounded (`None`).
    let (fixed, _) =
        Teacher::load(&DistillConfig::new(&ps), &student, Device::Cpu, false, false, None).unwrap();
    assert_eq!(fixed.models[0].forward_plan_limit(), None);

    // Multi-scale divides `MAX_MULTISCALE_TEACHER_PLANS` evenly across K teachers, floored at 1.
    for (k, want) in [
        (1usize, MAX_MULTISCALE_TEACHER_PLANS),
        (2, (MAX_MULTISCALE_TEACHER_PLANS / 2).max(1)),
        (3, (MAX_MULTISCALE_TEACHER_PLANS / 3).max(1)),
        (MAX_MULTISCALE_TEACHER_PLANS + 2, 1),
    ] {
        let spec = vec![ps.as_str(); k].join(",");
        let (t, _) =
            Teacher::load(&DistillConfig::new(spec), &student, Device::Cpu, false, true, None).unwrap();
        assert_eq!(t.num_teachers(), k);
        for model in &t.models {
            assert_eq!(model.forward_plan_limit(), Some(want), "K={k}");
        }
    }
}

#[test]
fn teacher_iou_distill_validation_and_multi_teacher_averaging() {
    let dir = TestDir::new("teacher-iou-distill");
    let mut rng = Rng::seed(141);
    let t_iou1 =
        FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap().with_iou_head(true), &mut rng).unwrap();
    let t_iou2 =
        FoloV2Model::with_rng(FoloV2Config::new("s", 3).unwrap().with_iou_head(true), &mut rng).unwrap();
    let t_no_iou =
        FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap().with_iou_head(false), &mut rng).unwrap();
    let (p1, p2, p_no) = (dir.join("t_iou1.folo"), dir.join("t_iou2.folo"), dir.join("t_no_iou.folo"));
    t_iou1.save(&p1).unwrap();
    t_iou2.save(&p2).unwrap();
    t_no_iou.save(&p_no).unwrap();

    let s_iou = Detector::from(
        FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap().with_iou_head(true), &mut rng).unwrap(),
    );
    let s_no_iou = Detector::from(
        FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap().with_iou_head(false), &mut rng).unwrap(),
    );

    // Fail closed when student lacks iou_head or none of the teachers have iou_head.
    let mut bad_s_cfg = DistillConfig::new(p1.to_string_lossy().as_ref());
    bad_s_cfg.iou_gain = 1.0;
    let err_s = Teacher::load(&bad_s_cfg, &s_no_iou, Device::Cpu, false, false, None)
        .err()
        .expect("student without iou_head must fail")
        .to_string();
    assert!(err_s.contains("distill.iou_gain") && err_s.contains("v2_iou_head"));

    let mut bad_t_cfg = DistillConfig::new(p_no.to_string_lossy().as_ref());
    bad_t_cfg.iou_gain = 1.0;
    let err_t = Teacher::load(&bad_t_cfg, &s_iou, Device::Cpu, false, false, None)
        .err()
        .expect("teacher without iou_head must fail")
        .to_string();
    assert!(err_t.contains("distill.iou_gain") && err_t.contains("iou_head"));

    // Zero gain skips iou batch computation even when both have iou_head.
    let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng);
    let s_iou_raw = Tensor::randn([2, 1, 84], 0.0, 1.0, &mut rng).requires_grad_();
    let zero_cfg = DistillConfig::new(p1.to_string_lossy().as_ref());
    let (t_zero, _) = Teacher::load(&zero_cfg, &s_iou, Device::Cpu, false, false, None).unwrap();
    let b_zero = t_zero.batch(&x).unwrap();
    assert!(b_zero.iou.is_none());
    assert!(b_zero.iou_loss(&s_iou_raw, 4.0, &zero_cfg).unwrap().is_none());

    // Multi-teacher ensemble (both with iou_head) averages sigmoid(iou_raw_t) in F32.
    let mut ens_cfg = DistillConfig::new(format!("{},{}", p1.display(), p2.display()));
    ens_cfg.iou_gain = 0.75;
    let (ens, logs) = Teacher::load(&ens_cfg, &s_iou, Device::Cpu, false, false, None).unwrap();
    assert!(logs.iter().any(|(_, m)| m.contains("iou_gain 0.75 (2/2 teachers)")));
    let ens_batch = ens.batch(&x).unwrap();
    let (o1, o2) = {
        let _g = no_grad();
        (
            ens.models[0].forward_head(&x, HeadMode::O2m).unwrap(),
            ens.models[1].forward_head(&x, HeadMode::O2m).unwrap(),
        )
    };
    let want_p_iou = o1
        .iou_raw
        .as_ref()
        .unwrap()
        .sigmoid()
        .unwrap()
        .add(&o2.iou_raw.as_ref().unwrap().sigmoid().unwrap())
        .unwrap()
        .div_scalar(2.0)
        .unwrap();
    let avg_cls = o1.head.cls_raw.add(&o2.head.cls_raw).unwrap().mul_scalar(0.5).unwrap();
    let want_w = avg_cls.sigmoid().unwrap().max(1, false).unwrap().reshape([2, 1, 84]).unwrap();
    let got_l = ens_batch.iou_loss(&s_iou_raw, 4.0, &ens_cfg).unwrap().unwrap();
    let want_l = iou_distill_loss(&s_iou_raw, &want_p_iou, &want_w, 4.0, ens_cfg.iou_gain).unwrap();
    assert!((got_l.item::<f32>().unwrap() - want_l.item::<f32>().unwrap()).abs() < 1e-6);

    // Mixed ensemble (1 teacher with iou_head + 1 without): averages only over teachers with iou_raw.
    let mut mix_cfg = DistillConfig::new(format!("{},{}", p_no.display(), p1.display()));
    mix_cfg.iou_gain = 1.0;
    let (mix, mix_logs) = Teacher::load(&mix_cfg, &s_iou, Device::Cpu, false, false, None).unwrap();
    assert!(mix_logs.iter().any(|(_, m)| m.contains("iou_gain 1 (1/2 teachers)")));
    let mix_batch = mix.batch(&x).unwrap();
    let (m0, m1) = {
        let _g = no_grad();
        (
            mix.models[0].forward_head(&x, HeadMode::O2m).unwrap(),
            mix.models[1].forward_head(&x, HeadMode::O2m).unwrap(),
        )
    };
    let mix_p_iou = m1.iou_raw.as_ref().unwrap().sigmoid().unwrap();
    let mix_cls = m0.head.cls_raw.add(&m1.head.cls_raw).unwrap().mul_scalar(0.5).unwrap();
    let mix_w = mix_cls.sigmoid().unwrap().max(1, false).unwrap().reshape([2, 1, 84]).unwrap();
    let got_mix = mix_batch.iou_loss(&s_iou_raw, 4.0, &mix_cfg).unwrap().unwrap();
    let want_mix = iou_distill_loss(&s_iou_raw, &mix_p_iou, &mix_w, 4.0, mix_cfg.iou_gain).unwrap();
    assert!((got_mix.item::<f32>().unwrap() - want_mix.item::<f32>().unwrap()).abs() < 1e-6);
}

#[test]
fn weighted_multi_teacher_ensemble_parity_mixed_iou_single_teacher_and_fast_fail() {
    let dir = TestDir::new("teacher-weighted-ensemble");
    let mut rng = Rng::seed(211);
    let t_iou1 =
        FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap().with_iou_head(true), &mut rng).unwrap();
    let t_no_iou =
        FoloV2Model::with_rng(FoloV2Config::new("s", 3).unwrap().with_iou_head(false), &mut rng).unwrap();
    let t_iou2 =
        FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap().with_iou_head(true), &mut rng).unwrap();
    let (p1, p_no, p2) = (dir.join("t1.folo"), dir.join("t_no.folo"), dir.join("t2.folo"));
    t_iou1.save(&p1).unwrap();
    t_no_iou.save(&p_no).unwrap();
    t_iou2.save(&p2).unwrap();

    let student = Detector::from(
        FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap().with_iou_head(true), &mut rng).unwrap(),
    );

    // 1. Fail fast on length mismatch BEFORE opening any teacher checkpoint (proven with non-folo dummy files).
    let (bad1, bad2) = (dir.join("dummy1.folo"), dir.join("dummy2.folo"));
    std::fs::write(&bad1, b"not a valid folo checkpoint").unwrap();
    std::fs::write(&bad2, b"not a valid folo checkpoint").unwrap();
    let mut bad_len = DistillConfig::new(format!("{},{}", bad1.display(), bad2.display()));
    bad_len.teacher_weights = Some(vec![0.5, 0.3, 0.2]);
    let err = Teacher::load(&bad_len, &student, Device::Cpu, false, false, None)
        .err()
        .expect("length mismatch must fail before opening ModelFile");
    assert_eq!(err.code(), "invalid_config");
    let msg = err.to_string();
    assert!(msg.contains("3 weight(s)") && msg.contains("expected 2"), "got: {msg}");

    // 2. Single-teacher with `teacher_weights: Some(vec![2.5])` matches unweighted single-teacher bit-for-bit.
    let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng);
    let mut single_plain = DistillConfig::new(p1.to_string_lossy().as_ref());
    single_plain.iou_gain = 1.0;
    single_plain.gt_verify = true;
    let mut single_weighted = single_plain.clone();
    single_weighted.teacher_weights = Some(vec![2.5]);
    let (t_sp, _) = Teacher::load(&single_plain, &student, Device::Cpu, false, false, None).unwrap();
    let (t_sw, _) = Teacher::load(&single_weighted, &student, Device::Cpu, false, false, None).unwrap();
    assert_eq!(t_sw.weights(), &[1.0]);
    let (b_sp, b_sw) = (t_sp.batch(&x).unwrap(), t_sw.batch(&x).unwrap());
    let (
        TeacherBatchKind::Targets { targets: tp, raw_box: rb_p, .. },
        TeacherBatchKind::Targets { targets: tw, raw_box: rb_w, .. },
    ) = (&b_sp.kind, &b_sw.kind)
    else {
        panic!("expected host targets on CPU");
    };
    assert_eq!(f32_bits(&tp.cls_prob), f32_bits(&tw.cls_prob));
    assert_eq!(f32_bits(&tp.box_prob), f32_bits(&tw.box_prob));
    assert_eq!(f32_bits(rb_p.as_ref().unwrap()), f32_bits(rb_w.as_ref().unwrap()));
    assert_eq!(f32_bits(&b_sp.iou.as_ref().unwrap().0), f32_bits(&b_sw.iou.as_ref().unwrap().0));
    assert_eq!(f32_bits(&b_sp.iou.as_ref().unwrap().1), f32_bits(&b_sw.iou.as_ref().unwrap().1));

    // 3. 2-teacher weighted ensemble `[3.0, 1.0]` -> exact `0.75 * t0 + 0.25 * t1` for box_raw, cls_raw, iou_prob.
    let mut w2_cfg = DistillConfig::new(format!("{},{}", p1.display(), p2.display()));
    w2_cfg.teacher_weights = Some(vec![3.0, 1.0]);
    w2_cfg.iou_gain = 0.8;
    w2_cfg.gt_verify = true;
    let (w2, w2_logs) = Teacher::load(&w2_cfg, &student, Device::Cpu, false, false, None).unwrap();
    assert_eq!(w2.weights(), &[0.75, 0.25]);
    assert!(w2_logs.iter().any(|(_, m)| m.contains("w=0.750") && m.contains("w=0.250")), "logs: {w2_logs:?}");
    let w2_batch = w2.batch(&x).unwrap();
    let (o1, o2) = {
        let _g = no_grad();
        (
            w2.models[0].forward_head(&x, HeadMode::O2m).unwrap(),
            w2.models[1].forward_head(&x, HeadMode::O2m).unwrap(),
        )
    };
    let want_box2 =
        o1.head.box_raw.mul_scalar(0.75).unwrap().add(&o2.head.box_raw.mul_scalar(0.25).unwrap()).unwrap();
    let want_cls2 =
        o1.head.cls_raw.mul_scalar(0.75).unwrap().add(&o2.head.cls_raw.mul_scalar(0.25).unwrap()).unwrap();
    let want_iou2 = o1
        .iou_raw
        .as_ref()
        .unwrap()
        .sigmoid()
        .unwrap()
        .mul_scalar(0.75)
        .unwrap()
        .add(&o2.iou_raw.as_ref().unwrap().sigmoid().unwrap().mul_scalar(0.25).unwrap())
        .unwrap();
    let TeacherBatchKind::Targets { targets: got2, raw_box: rb2, .. } = &w2_batch.kind else {
        panic!("expected host targets on CPU");
    };
    let want_t2 = DistillTargets::new(
        &TeacherView::new(&want_box2, &want_cls2, o1.head.reg_max, w2_cfg.temperature).unwrap(),
    )
    .unwrap();
    assert!(max_abs_diff(rb2.as_ref().unwrap(), &want_box2) < 1e-6);
    assert!(max_abs_diff(&got2.cls_prob, &want_t2.cls_prob) < 1e-6);
    assert!(max_abs_diff(&got2.box_prob, &want_t2.box_prob) < 1e-6);
    assert!(max_abs_diff(&w2_batch.iou.as_ref().unwrap().0, &want_iou2) < 1e-6);

    // 4. 3-teacher mixed IoU-head ensemble `[0.5, 0.35, 0.15]` where teacher 1 lacks `iou_head`:
    //    `box_raw` and `cls_raw` use `[0.5, 0.35, 0.15]`, while `iou_prob` renormalizes over teachers {0, 2}
    //    to `0.5 / 0.65` and `0.15 / 0.65`.
    let mut w3_cfg = DistillConfig::new(format!("{},{},{}", p1.display(), p_no.display(), p2.display()));
    w3_cfg.teacher_weights = Some(vec![0.5, 0.35, 0.15]);
    w3_cfg.iou_gain = 1.0;
    w3_cfg.gt_verify = true;
    let (w3, w3_logs) = Teacher::load(&w3_cfg, &student, Device::Cpu, false, false, None).unwrap();
    assert!(
        w3_logs.iter().any(|(_, m)| m.contains("w=0.500") && m.contains("w=0.350") && m.contains("w=0.150")),
        "logs: {w3_logs:?}"
    );
    assert!(w3_logs.iter().any(|(_, m)| m.contains("iou_gain 1 (2/3 teachers)")));
    let w3_batch = w3.batch(&x).unwrap();
    let (m0, m1, m2) = {
        let _g = no_grad();
        (
            w3.models[0].forward_head(&x, HeadMode::O2m).unwrap(),
            w3.models[1].forward_head(&x, HeadMode::O2m).unwrap(),
            w3.models[2].forward_head(&x, HeadMode::O2m).unwrap(),
        )
    };
    let want_box3 = m0
        .head
        .box_raw
        .mul_scalar(0.5)
        .unwrap()
        .add(&m1.head.box_raw.mul_scalar(0.35).unwrap())
        .unwrap()
        .add(&m2.head.box_raw.mul_scalar(0.15).unwrap())
        .unwrap();
    let want_cls3 = m0
        .head
        .cls_raw
        .mul_scalar(0.5)
        .unwrap()
        .add(&m1.head.cls_raw.mul_scalar(0.35).unwrap())
        .unwrap()
        .add(&m2.head.cls_raw.mul_scalar(0.15).unwrap())
        .unwrap();
    let want_iou3 = m0
        .iou_raw
        .as_ref()
        .unwrap()
        .sigmoid()
        .unwrap()
        .mul_scalar(0.5 / 0.65)
        .unwrap()
        .add(&m2.iou_raw.as_ref().unwrap().sigmoid().unwrap().mul_scalar(0.15 / 0.65).unwrap())
        .unwrap();
    let TeacherBatchKind::Targets { targets: got3, raw_box: rb3, .. } = &w3_batch.kind else {
        panic!("expected host targets on CPU");
    };
    let want_t3 = DistillTargets::new(
        &TeacherView::new(&want_box3, &want_cls3, m0.head.reg_max, w3_cfg.temperature).unwrap(),
    )
    .unwrap();
    assert!(max_abs_diff(rb3.as_ref().unwrap(), &want_box3) < 1e-6);
    assert!(max_abs_diff(&got3.cls_prob, &want_t3.cls_prob) < 1e-6);
    assert!(max_abs_diff(&got3.box_prob, &want_t3.box_prob) < 1e-6);
    assert!(max_abs_diff(&w3_batch.iou.as_ref().unwrap().0, &want_iou3) < 1e-6);

    // 5. Mixed ensemble where ONLY 1 teacher has `iou_head` (with non-trivial weight 0.3):
    //    `iou_prob` is bit-identical to that single teacher's `sigmoid(iou_raw)` (zero `w_k / w_k` rounding).
    let mut single_iou_cfg = DistillConfig::new(format!("{},{}", p_no.display(), p1.display()));
    single_iou_cfg.teacher_weights = Some(vec![0.7, 0.3]);
    single_iou_cfg.iou_gain = 1.0;
    let (single_iou, _) = Teacher::load(&single_iou_cfg, &student, Device::Cpu, false, false, None).unwrap();
    let single_iou_batch = single_iou.batch(&x).unwrap();
    let exact_p_iou = {
        let _g = no_grad();
        single_iou.models[1].forward_head(&x, HeadMode::O2m).unwrap().iou_raw.unwrap().sigmoid().unwrap()
    };
    assert_eq!(f32_bits(&single_iou_batch.iou.as_ref().unwrap().0), f32_bits(&exact_p_iou));

    // 6. Reject subnormal normalized weights and `-0.0` upfront, while extreme-but-normal mixed-IoU
    //    weights `[1.0, 1e-30, 1e-30]` pre-normalize the IoU subset in f64 to `[None, Some(0.5), Some(0.5)]`
    //    so `iou_prob` equals `0.5 * p1 + 0.5 * p2` with zero underflow.
    let mix3_spec = format!("{},{},{}", p_no.display(), p1.display(), p2.display());
    for bad_ws in [vec![1.0, 1e-45, 1e-45], vec![1.0, 1e-40, 1e-40], vec![-0.0, 1.0, 1.0]] {
        let mut bad_cfg = DistillConfig::new(&mix3_spec);
        bad_cfg.teacher_weights = Some(bad_ws.clone());
        bad_cfg.iou_gain = 1.0;
        assert!(bad_cfg.validate().is_err(), "validate must reject {bad_ws:?}");
        assert_eq!(
            Teacher::load(&bad_cfg, &student, Device::Cpu, false, false, None).err().unwrap().code(),
            "invalid_config",
            "Teacher::load must reject {bad_ws:?}"
        );
    }

    let mut tiny_iou_cfg = DistillConfig::new(&mix3_spec);
    tiny_iou_cfg.teacher_weights = Some(vec![1.0, 1e-30, 1e-30]);
    tiny_iou_cfg.iou_gain = 1.0;
    assert!(tiny_iou_cfg.validate().is_ok());
    let (tiny_iou, _) = Teacher::load(&tiny_iou_cfg, &student, Device::Cpu, false, false, None).unwrap();
    assert_eq!(tiny_iou.iou_weights(), &[None, Some(0.5), Some(0.5)]);
    let tiny_batch = tiny_iou.batch(&x).unwrap();
    let (p1_iou, p2_iou) = {
        let _g = no_grad();
        (
            tiny_iou.models[1].forward_head(&x, HeadMode::O2m).unwrap().iou_raw.unwrap().sigmoid().unwrap(),
            tiny_iou.models[2].forward_head(&x, HeadMode::O2m).unwrap().iou_raw.unwrap().sigmoid().unwrap(),
        )
    };
    let want_tiny_iou = p1_iou.mul_scalar(0.5).unwrap().add(&p2_iou.mul_scalar(0.5).unwrap()).unwrap();
    let got_tiny_iou = &tiny_batch.iou.as_ref().unwrap().0;
    assert!(got_tiny_iou.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite() && *v > 0.0));
    assert!(max_abs_diff(got_tiny_iou, &want_tiny_iou) < 1e-6);
}
