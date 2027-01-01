//! Unit tests for [`Teacher`], multi-teacher ensembles, weighted averaging, CrossKD, and IoU-head KD.

use super::*;
use crate::model::v2::{FoloV2Config, FoloV2Model};
use crate::test_util::{f32v, max_abs_diff as slice_max_abs_diff};
use folo_core::rng::Rng;
use folo_test_support::TestDir;

fn f32_bits(t: &Tensor) -> Vec<u32> {
    f32v(t).into_iter().map(f32::to_bits).collect()
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    slice_max_abs_diff(&f32v(a), &f32v(b))
}

fn v2(rng: &mut Rng, scale: &str, iou: bool) -> FoloV2Model {
    let cfg = FoloV2Config::new(scale, 3).unwrap().with_iou_head(iou);
    FoloV2Model::with_rng(cfg, rng).unwrap()
}

fn teacher_files(dir: &TestDir, rng: &mut Rng, configs: [(&str, bool); 3]) -> [std::path::PathBuf; 3] {
    std::array::from_fn(|index| {
        let (scale, iou) = configs[index];
        let path = dir.join(format!("t{index}.folo"));
        v2(rng, scale, iou).save(&path).unwrap();
        path
    })
}

fn load_cpu(cfg: &DistillConfig, student: &Detector) -> Result<(Teacher, Vec<(folo_api::LogLevel, String)>)> {
    Teacher::load(cfg, student, Device::Cpu, false, false, None)
}

fn forward_heads<const N: usize>(teacher: &Teacher, x: &Tensor) -> [crate::model::DetectorOutput; N] {
    let _g = no_grad();
    assert_eq!(teacher.num_teachers(), N);
    std::array::from_fn(|i| teacher.models[i].forward_head(x, HeadMode::O2m).unwrap())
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
    let t_path = dir.join("folo2-s.folo");
    v2(&mut rng, "s", false).save(&t_path).unwrap();

    let student_v2 = v2(&mut rng, "n", false);
    let student_det = Detector::from(v2(&mut rng, "n", false));
    let mut cfg = DistillConfig::new(t_path.to_string_lossy().as_ref());
    cfg.cross_kd_gain = 0.5;
    let (teacher, logs) = load_cpu(&cfg, &student_det).unwrap();
    assert!(logs.iter().any(|(_, m)| m.contains("cross_kd_gain 0.5") && !m.contains("1x1 adapted")));
    assert!(teacher.supports_cross_kd(student_v2.head.c_box, student_v2.head.c_cls));
    assert!(!teacher.supports_cross_kd(48, 96));

    // FOLO v1 teacher is rejected when cross_kd_gain > 0.
    let v1_t_path = dir.join("folo-n.folo");
    let v1_model = FoloModel::with_rng(folo_nn::io::ModelConfig::new("n", 3).unwrap(), &mut rng).unwrap();
    v1_model.save(&v1_t_path).unwrap();
    let mut v1_t_cfg = DistillConfig::new(v1_t_path.to_string_lossy().as_ref());
    v1_t_cfg.cross_kd_gain = 0.5;
    let err = load_cpu(&v1_t_cfg, &student_det).err().unwrap().to_string();
    assert!(err.contains("requires a FOLO v2 teacher"), "{err}");

    // FOLO v1 student (compact_box=true) supports adapted CrossKD from a FOLO v2 teacher.
    let mut compact_mc = folo_nn::io::ModelConfig::new("n", 3).unwrap();
    compact_mc.compact_box = true;
    let v1_compact = FoloModel::with_rng(compact_mc, &mut rng).unwrap();
    assert_eq!(v1_compact.head.cross_kd_widths(), (24, 64));
    let v1_compact_det = Detector::from(v1_compact);
    let (v1_teacher, v1_logs) = load_cpu(&cfg, &v1_compact_det).unwrap();
    assert!(v1_logs.iter().any(|(_, m)| m.contains("cross_kd_gain 0.5 (1x1 adapted)")));
    let v1_adapters = DistillAdapters::new(
        None,
        Some((v1_compact_det.cross_kd_widths(), v1_teacher.primary_v2_head_widths().unwrap())),
        &mut rng,
    )
    .unwrap();
    let x_v1 = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng);
    let (v1_out, _, v1_cross) = v1_compact_det.forward_with_pyramid_and_cross_features(&x_v1).unwrap();
    let v1_cross_out =
        v1_teacher.cross_forward(&v1_adapters.project_cross_features(&v1_cross).unwrap()).unwrap();
    let v1_loss = v1_teacher
        .batch(&x_v1)
        .unwrap()
        .cross_loss(&v1_cross_out, &v1_out.head.anchors, 4.0, &cfg, None)
        .unwrap();
    assert!(v1_loss.is_finite() && (v1_loss.cls > 0.0 || v1_loss.dfl > 0.0));
    let v1_grads = v1_loss.total.backward().unwrap();
    let v1_ref = v1_compact_det.as_v1().unwrap();
    assert!(v1_grads.get(&v1_ref.backbone.stem.conv.weight).is_some());
    assert!(v1_grads.get(&v1_ref.head.levels[0].box_branch.conv0.conv.weight).is_some());
    assert!(v1_grads.get(&v1_ref.head.levels[0].cls_branch.pw0.conv.weight).is_some());
    for p in v1_adapters.parameters() {
        assert!(v1_grads.get(&p).is_some(), "v1 CrossKD adapter param must receive gradients");
    }
    for p in v1_teacher.models.iter().flat_map(|m| m.parameters()) {
        assert!(v1_grads.get(&p).is_none(), "teacher parameters must never accumulate grads");
    }

    let assert_no_teacher_grads = |t: &Teacher, g: &folo_core::Grads| {
        assert!(g.get(student_v2.backbone.first_weight()).is_some());
        for p in t.models.iter().flat_map(|m| m.parameters()) {
            assert!(g.get(&p).is_none(), "teacher parameters must never accumulate grads");
        }
    };

    // Zero-adapter fast path (`folo2-s` -> `folo2-n`, both c_box=32, c_cls=64).
    let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng);
    let (out, cross_feats) = student_v2.forward_with_cross_features(&x).unwrap();
    let loss = teacher
        .batch(&x)
        .unwrap()
        .cross_loss(&teacher.cross_forward(&cross_feats).unwrap(), &out.anchors, 4.0, &cfg, None)
        .unwrap();
    assert!(loss.is_finite() && (loss.cls > 0.0 || loss.dfl > 0.0));
    assert_no_teacher_grads(&teacher, &loss.total.backward().unwrap());

    // Cross-scale adapted CrossKD (`folo2-l` c_box=64, c_cls=128 -> `folo2-n` c_box=32, c_cls=64).
    let mut teacher_l = v2(&mut rng, "l", false);
    teacher_l.fuse().unwrap();
    let tl_path = dir.join("folo2-l.folo");
    teacher_l.save(&tl_path).unwrap();
    let mut l_cfg = DistillConfig::new(tl_path.to_string_lossy().as_ref());
    l_cfg.cross_kd_gain = 0.5;
    let (l_teacher, l_logs) = load_cpu(&l_cfg, &student_det).unwrap();
    assert!(l_logs.iter().any(|(_, m)| m.contains("cross_kd_gain 0.5 (1x1 adapted)")));
    let adapters = DistillAdapters::new(
        None,
        Some(((student_v2.head.c_box, student_v2.head.c_cls), l_teacher.primary_v2_head_widths().unwrap())),
        &mut rng,
    )
    .unwrap();
    let (l_out, s_cross) = student_v2.forward_with_cross_features(&x).unwrap();
    let l_cross_out = l_teacher.cross_forward(&adapters.project_cross_features(&s_cross).unwrap()).unwrap();
    let l_loss =
        l_teacher.batch(&x).unwrap().cross_loss(&l_cross_out, &l_out.anchors, 4.0, &l_cfg, None).unwrap();
    assert!(l_loss.is_finite() && (l_loss.cls > 0.0 || l_loss.dfl > 0.0));
    let l_grads = l_loss.total.backward().unwrap();
    assert_no_teacher_grads(&l_teacher, &l_grads);
    for p in adapters.parameters() {
        assert!(l_grads.get(&p).is_some(), "CrossKD adapter param must receive gradients");
    }
}

#[test]
fn multi_teacher_ensemble_resolves_and_averages_raw_logits_in_f32() {
    let dir = TestDir::new("teacher-ensemble");
    let mut rng = Rng::seed(99);
    let (t1, t2) = (v2(&mut rng, "n", false), v2(&mut rng, "s", false));
    let (p1, p2) = (dir.join("t1.folo"), dir.join("t2.folo"));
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

    let student_det = Detector::from(v2(&mut rng, "n", false));
    let mut cfg = DistillConfig::new(format!("{},{}", p1.display(), p2.display()));
    cfg.cwd_gain = 0.5;
    let (ens, logs) = load_cpu(&cfg, &student_det).unwrap();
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
    let mut m = v2(&mut rng, "n", false);
    m.fuse().unwrap();
    let p = dir.join("t.folo");
    m.save(&p).unwrap();
    let ps = p.to_string_lossy().into_owned();
    let student = Detector::from(v2(&mut rng, "n", false));

    // Fixed scale leaves plan limit unbounded (`None`).
    let (fixed, _) = load_cpu(&DistillConfig::new(&ps), &student).unwrap();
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
    let [p1, p2, p_no] = teacher_files(&dir, &mut rng, [("n", true), ("s", true), ("n", false)]);
    let s_iou = Detector::from(v2(&mut rng, "n", true));
    let s_no_iou = Detector::from(v2(&mut rng, "n", false));

    for (student, path, expected) in [(&s_no_iou, &p1, "v2_iou_head"), (&s_iou, &p_no, "iou_head")] {
        let mut cfg = DistillConfig::new(path.to_string_lossy());
        cfg.iou_gain = 1.0;
        let err = load_cpu(&cfg, student).err().expect("missing IoU head").to_string();
        assert!(err.contains("distill.iou_gain") && err.contains(expected), "{err}");
    }

    // Zero gain skips iou batch computation even when both have iou_head.
    let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng);
    let s_iou_raw = Tensor::randn([2, 1, 84], 0.0, 1.0, &mut rng).requires_grad_();
    let zero_cfg = DistillConfig::new(p1.to_string_lossy().as_ref());
    let (t_zero, _) = load_cpu(&zero_cfg, &s_iou).unwrap();
    let b_zero = t_zero.batch(&x).unwrap();
    assert!(b_zero.iou.is_none());
    assert!(b_zero.iou_loss(&s_iou_raw, 4.0, &zero_cfg).unwrap().is_none());

    // Average class logits over both teachers, IoU probabilities only over IoU heads.
    for (first, second, gain, log) in
        [(&p1, &p2, 0.75, "iou_gain 0.75 (2/2 teachers)"), (&p_no, &p1, 1.0, "iou_gain 1 (1/2 teachers)")]
    {
        let mut cfg = DistillConfig::new(format!("{},{}", first.display(), second.display()));
        cfg.iou_gain = gain;
        let (ens, logs) = load_cpu(&cfg, &s_iou).unwrap();
        assert!(logs.iter().any(|(_, m)| m.contains(log)), "{logs:?}");
        let batch = ens.batch(&x).unwrap();
        let [a, b] = forward_heads(&ens, &x);
        let p = b.iou_raw.unwrap().sigmoid().unwrap();
        let prob = if first == &p_no {
            p
        } else {
            a.iou_raw.unwrap().sigmoid().unwrap().add(&p).unwrap().div_scalar(2.0).unwrap()
        };
        let cls = a.head.cls_raw.add(&b.head.cls_raw).unwrap().mul_scalar(0.5).unwrap();
        let w = cls.sigmoid().unwrap().max(1, false).unwrap().reshape([2, 1, 84]).unwrap();
        let got = batch.iou_loss(&s_iou_raw, 4.0, &cfg).unwrap().unwrap();
        let want = iou_distill_loss(&s_iou_raw, &prob, &w, 4.0, gain).unwrap();
        assert!((got.item::<f32>().unwrap() - want.item::<f32>().unwrap()).abs() < 1e-6, "{log}");
    }
}

#[test]
fn weighted_multi_teacher_ensemble_parity_mixed_iou_single_teacher_and_fast_fail() {
    let dir = TestDir::new("teacher-weighted-ensemble");
    let mut rng = Rng::seed(211);
    let [p1, p_no, p2] = teacher_files(&dir, &mut rng, [("n", true), ("s", false), ("n", true)]);
    let student = Detector::from(v2(&mut rng, "n", true));

    // 1. Fail fast on length mismatch BEFORE opening any teacher checkpoint (proven with non-folo dummy files).
    let (bad1, bad2) = (dir.join("dummy1.folo"), dir.join("dummy2.folo"));
    std::fs::write(&bad1, b"not a valid folo checkpoint").unwrap();
    std::fs::write(&bad2, b"not a valid folo checkpoint").unwrap();
    let mut bad_len = DistillConfig::new(format!("{},{}", bad1.display(), bad2.display()));
    bad_len.teacher_weights = Some(vec![0.5, 0.3, 0.2]);
    let err = load_cpu(&bad_len, &student).err().expect("length mismatch must fail before opening ModelFile");
    assert_eq!(err.code(), "invalid_config");
    let msg = err.to_string();
    assert!(msg.contains("3 weight(s)") && msg.contains("expected 2"), "got: {msg}");

    // A broken second teacher is named, and only a damaged one is to be copied again.
    let (broken, whole) = (dir.join("broken.folo"), std::fs::read(&p2).unwrap());
    let version = br#""folo.format":"1""#;
    let at = whole.windows(version.len()).position(|w| w == version).unwrap();
    let mut newer = whole.clone();
    newer[at + version.len() - 2] = b'2';
    // The file is whole, but one of its tensors has a name that the model doesn't know.
    let weight = br#".weight":{"#;
    let at = whole.windows(weight.len()).position(|w| w == weight).unwrap();
    let mut renamed = whole.clone();
    renamed[at + 1] = b'W';
    let half = &whole[..whole.len() / 2];
    for (content, damaged) in [(half, true), (&newer[..], false), (&renamed[..], false)] {
        std::fs::write(&broken, content).unwrap();
        let both = DistillConfig::new(format!("{},{}", p1.display(), broken.display()));
        let err = load_cpu(&both, &student).err().expect("a broken second teacher");
        let msg = err.to_string();
        assert!(err.code() == "invalid_weights" && msg.contains(&folo_api::json::path(&broken)), "{msg}");
        assert_eq!(msg.contains("copy it again"), damaged, "{msg}");
    }

    // 2. Single-teacher with `teacher_weights: Some(vec![2.5])` matches unweighted single-teacher bit-for-bit.
    let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng);
    let mut single_plain = DistillConfig::new(p1.to_string_lossy().as_ref());
    (single_plain.iou_gain, single_plain.gt_verify) = (1.0, true);
    let mut single_weighted = single_plain.clone();
    single_weighted.teacher_weights = Some(vec![2.5]);
    let (t_sp, _) = load_cpu(&single_plain, &student).unwrap();
    let (t_sw, _) = load_cpu(&single_weighted, &student).unwrap();
    assert_eq!(t_sw.weights(), &[1.0]);
    let (b_sp, b_sw) = (t_sp.batch(&x).unwrap(), t_sw.batch(&x).unwrap());
    let (
        TeacherBatchKind::Targets { targets: tp, raw_box: rb_p, .. },
        TeacherBatchKind::Targets { targets: tw, raw_box: rb_w, .. },
    ) = (&b_sp.kind, &b_sw.kind)
    else {
        panic!("expected host targets on CPU");
    };
    for (a, b) in [
        (&tp.cls_prob, &tw.cls_prob),
        (&tp.box_prob, &tw.box_prob),
        (rb_p.as_ref().unwrap(), rb_w.as_ref().unwrap()),
        (&b_sp.iou.as_ref().unwrap().0, &b_sw.iou.as_ref().unwrap().0),
        (&b_sp.iou.as_ref().unwrap().1, &b_sw.iou.as_ref().unwrap().1),
    ] {
        assert_eq!(f32_bits(a), f32_bits(b));
    }

    // IoU uses the two equipped teachers, renormalized independently of the raw logits.
    let pair = format!("{},{}", p1.display(), p2.display());
    let mixed = format!("{},{},{}", p1.display(), p_no.display(), p2.display());
    for (spec, weights, gain, normalized, iou_weights) in [
        (pair, vec![3.0, 1.0], 0.8, vec![0.75, 0.25], [0.75, 0.25]),
        (mixed, vec![0.5, 0.35, 0.15], 1.0, vec![0.5, 0.35, 0.15], [0.5 / 0.65, 0.15 / 0.65]),
    ] {
        let mut cfg = DistillConfig::new(spec);
        (cfg.teacher_weights, cfg.iou_gain, cfg.gt_verify) = (Some(weights), gain, true);
        let (ens, logs) = load_cpu(&cfg, &student).unwrap();
        assert_eq!(ens.weights(), normalized);
        let labels: Vec<_> = normalized.iter().map(|w| format!("w={w:.3}")).collect();
        assert!(logs.iter().any(|(_, m)| labels.iter().all(|s| m.contains(s))), "logs: {logs:?}");
        if normalized.len() == 3 {
            assert!(logs.iter().any(|(_, m)| m.contains("iou_gain 1 (2/3 teachers)")));
        }
        let batch = ens.batch(&x).unwrap();
        let TeacherBatchKind::Targets { targets, raw_box, .. } = &batch.kind else {
            panic!("expected host targets on CPU")
        };
        let outputs: Vec<_> = {
            let _g = no_grad();
            ens.models.iter().map(|m| m.forward_head(&x, HeadMode::O2m).unwrap()).collect()
        };
        let weighted = |field: fn(&crate::model::DetectorOutput) -> &Tensor| {
            outputs
                .iter()
                .zip(&normalized)
                .map(|(o, &w)| field(o).mul_scalar(w).unwrap())
                .reduce(|a, b| a.add(&b).unwrap())
                .unwrap()
        };
        let boxes = weighted(|o| &o.head.box_raw);
        let classes = weighted(|o| &o.head.cls_raw);
        let view = TeacherView::new(&boxes, &classes, outputs[0].head.reg_max, cfg.temperature).unwrap();
        let want = DistillTargets::new(&view).unwrap();
        let iou =
            |i: usize, w| outputs[i].iou_raw.as_ref().unwrap().sigmoid().unwrap().mul_scalar(w).unwrap();
        let prob = iou(0, iou_weights[0]).add(&iou(outputs.len() - 1, iou_weights[1])).unwrap();
        for (label, got, expected) in [
            ("raw box", raw_box.as_ref().unwrap(), &boxes),
            ("class probability", &targets.cls_prob, &want.cls_prob),
            ("box probability", &targets.box_prob, &want.box_prob),
            ("IoU probability", &batch.iou.as_ref().unwrap().0, &prob),
        ] {
            let diff = max_abs_diff(got, expected);
            assert!(diff < 1e-6, "{normalized:?} {label} max difference {diff}");
        }
    }

    // 5. Mixed ensemble where ONLY 1 teacher has `iou_head` (with non-trivial weight 0.3):
    //    `iou_prob` is bit-identical to that single teacher's `sigmoid(iou_raw)` (zero `w_k / w_k` rounding).
    let mut single_iou_cfg = DistillConfig::new(format!("{},{}", p_no.display(), p1.display()));
    (single_iou_cfg.teacher_weights, single_iou_cfg.iou_gain) = (Some(vec![0.7, 0.3]), 1.0);
    let (single_iou, _) = load_cpu(&single_iou_cfg, &student).unwrap();
    let single_iou_batch = single_iou.batch(&x).unwrap();
    let [_, exact_h1] = forward_heads(&single_iou, &x);
    let exact_p_iou = exact_h1.iou_raw.unwrap().sigmoid().unwrap();
    assert_eq!(f32_bits(&single_iou_batch.iou.as_ref().unwrap().0), f32_bits(&exact_p_iou));

    // 6. Reject subnormal normalized weights and `-0.0` upfront, while extreme-but-normal mixed-IoU
    //    weights `[1.0, 1e-30, 1e-30]` pre-normalize the IoU subset in f64 to `[None, Some(0.5), Some(0.5)]`
    //    so `iou_prob` equals `0.5 * p1 + 0.5 * p2` with zero underflow.
    let mix3_spec = format!("{},{},{}", p_no.display(), p1.display(), p2.display());
    for bad_ws in [vec![1.0, 1e-45, 1e-45], vec![1.0, 1e-40, 1e-40], vec![-0.0, 1.0, 1.0]] {
        let mut bad_cfg = DistillConfig::new(&mix3_spec);
        (bad_cfg.teacher_weights, bad_cfg.iou_gain) = (Some(bad_ws.clone()), 1.0);
        assert!(bad_cfg.validate().is_err(), "validate must reject {bad_ws:?}");
        assert_eq!(load_cpu(&bad_cfg, &student).err().unwrap().code(), "invalid_config", "reject {bad_ws:?}");
    }

    let mut tiny_iou_cfg = DistillConfig::new(&mix3_spec);
    (tiny_iou_cfg.teacher_weights, tiny_iou_cfg.iou_gain) = (Some(vec![1.0, 1e-30, 1e-30]), 1.0);
    assert!(tiny_iou_cfg.validate().is_ok());
    let (tiny_iou, _) = load_cpu(&tiny_iou_cfg, &student).unwrap();
    assert_eq!(tiny_iou.iou_weights(), &[None, Some(0.5), Some(0.5)]);
    let tiny_batch = tiny_iou.batch(&x).unwrap();
    let [_, h1, h2] = forward_heads(&tiny_iou, &x);
    let p1_iou = h1.iou_raw.unwrap().sigmoid().unwrap();
    let p2_iou = h2.iou_raw.unwrap().sigmoid().unwrap();
    let want_tiny_iou = p1_iou.mul_scalar(0.5).unwrap().add(&p2_iou.mul_scalar(0.5).unwrap()).unwrap();
    let got_tiny_iou = &tiny_batch.iou.as_ref().unwrap().0;
    assert!(f32v(got_tiny_iou).iter().all(|v| v.is_finite() && *v > 0.0));
    assert!(max_abs_diff(got_tiny_iou, &want_tiny_iou) < 1e-6);
}
