//! Backwards-compatible `folo.task` v1 format extension: detection byte-identity, `CustomMetadata`
//! validation, `ModelFile` rejection of non-detection tasks, and full `FoloFile` round-trips.

use std::collections::BTreeMap;

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_nn::io::*;
use folo_nn::optim::*;
use folo_nn::*;
use folo_test_support::TestDir;
use serde::{Deserialize, Serialize};

use crate::checkpoint::{Run, default_sched, snapshot, with_parts};
use crate::{
    assert_max_diff, assert_snapshots_eq, bits, classes, meta, net, parse_independently, perturb, state_bits,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct WorldConfig {
    family: String,
    spec: u32,
    latent_dim: usize,
}

fn world_cfg() -> WorldConfig {
    WorldConfig { family: "folo-world".into(), spec: 1, latent_dim: 16 }
}

fn world_meta(kind: FileKind) -> CustomMetadata {
    let mut m = CustomMetadata::new(TaskKind::World, kind, "folo-world-tiny", world_cfg()).unwrap();
    m.metrics = Some(serde_json::json!({ "psnr": 29.5 }));
    m.extra.insert("folo.world_fps".into(), "30".into());
    m
}

fn world_net(hidden: usize, rng: &mut Rng) -> Sequential {
    Sequential::new()
        .push_named("enc", Conv2d::new(Conv2dConfig::new(3, hidden, 3).padding(1), rng))
        .push_named("act", Activation::Silu)
        .push_named("proj", Conv2d::new(Conv2dConfig::new(hidden, 3, 1), rng))
}

fn new_world_run(kind: OptimKind, seed: u64) -> Run {
    let model = world_net(4, &mut Rng::seed(seed));
    let ema = ModelEma::new(world_net(4, &mut Rng::seed(seed + 100)), &model).unwrap();
    let gs = StandardGroups::from_module(&model).into_groups(0.01, 0.9, 5e-4);
    let opt: Box<dyn Optimizer> = match kind {
        OptimKind::AdamW => Box::new(AdamW::new(gs).unwrap()),
        OptimKind::MuSgd => Box::new(MuSgd::new(gs).unwrap()),
        OptimKind::Sgd => Box::new(Sgd::new(gs).unwrap()),
    };
    Run {
        acc: GradAccumulator::new(&model.parameters()),
        model,
        opt,
        sched: default_sched(),
        ema,
        rng: RngState { seed, streams: [("data".into(), Rng::seed(seed ^ 0x5eed))].into() },
    }
}

fn step_world(r: &mut Run, steps: usize) {
    for _ in 0..steps {
        let x = Tensor::randn([2, 3, 6, 6], 0.0, 1.0, r.rng.streams.get_mut("data").unwrap());
        let loss = r.model.forward(&x).unwrap().square().unwrap().mean_all().unwrap();
        r.acc.add(&loss.backward().unwrap()).unwrap();
        r.sched.apply(r.opt.as_mut());
        r.acc.clip_grad_norm(10.0).unwrap();
        r.opt.step(&r.acc).unwrap();
        r.ema.update(&r.model).unwrap();
        r.sched.advance();
        r.acc.zero();
    }
}

#[test]
fn detection_byte_identity_and_custom_metadata_validation() {
    let mut rng = Rng::seed(42);
    let model = net(3, &mut rng);
    perturb(&model, &mut rng);
    let md = meta(FileKind::Weights, 3);
    let map = md.to_map();
    assert!(!map.contains_key("folo.task") && map["folo.arch"] == "folo-n");

    let (mut b1, mut b2) = (Vec::new(), Vec::new());
    write_weights(&mut b1, &md, &model).unwrap();
    write_weights_any(&mut b2, &FileMetadata::from(md.clone()), &model).unwrap();
    assert_eq!(b1, b2);

    let mut with_detect = map.clone();
    with_detect.insert("folo.task".into(), "detect".into());
    let parsed = Metadata::from_map(&with_detect).unwrap();
    assert_eq!(
        (parsed.clone(), parsed.to_map(), parsed.extra.contains_key("folo.task")),
        (md.clone(), map.clone(), false)
    );
    assert_eq!(FileMetadata::from_map(&with_detect).unwrap(), FileMetadata::Detect(md));

    let ff = FoloFile::from_bytes(b1).unwrap();
    assert!(
        ff.task() == TaskKind::Detect
            && ff.as_detect_metadata().is_some()
            && ff.as_custom_metadata().is_none()
    );
    assert_eq!(ff.into_model_file().unwrap().metadata().arch, "folo-n");

    // Pin exact v1 detection metadata keys & config JSON for folo and folo2.
    let v1_json = r#"{"family":"folo","spec":1,"scale":"n","depth":0.5,"width":0.25,"max_channels":1024,"num_classes":3,"in_channels":3,"strides":[8,16,32],"reg_max":16,"head":"o2m","bn_eps":0.001,"bn_momentum":0.03}"#;
    let v2_json = r#"{"family":"folo2","spec":3,"scale":"n","depth":1.0,"width":0.25,"max_channels":768,"num_classes":3,"in_channels":3,"strides":[8,16,32],"reg_max":16,"head":"o2m","bn_eps":0.001,"bn_momentum":0.03,"iou_head":false,"spd_stem":true,"plus":false,"fullpad":true,"mal_bias_prior":false}"#;
    for (cfg, arch, cfg_json) in [
        (ModelConfig::new("n", 3).unwrap(), "folo-n", v1_json),
        (ModelConfig::new_v2("n", 3).unwrap(), "folo2-n", v2_json),
    ] {
        let mut m = Metadata::new(FileKind::Weights, cfg, classes(3), 64).unwrap();
        m.version = Some("0.1.0".into());
        let mp = m.to_map();
        assert_eq!(
            mp.keys().map(String::as_str).collect::<Vec<_>>(),
            [
                "folo.arch",
                "folo.classes",
                "folo.config",
                "folo.dtype",
                "folo.format",
                "folo.imgsz",
                "folo.kind",
                "folo.version"
            ]
        );
        assert_eq!((mp["folo.arch"].as_str(), mp["folo.config"].as_str()), (arch, cfg_json));
    }

    // ModelFile rejects non-detection tasks (including fail-fast on broken config).
    let dir = TestDir::new("nn-world-reject");
    let path = dir.join("world.folo");
    let valid = world_meta(FileKind::Weights);
    let fm = FileMetadata::from(valid.clone());
    save_weights_any(&path, &fm, &world_net(4, &mut Rng::seed(1))).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let mut malformed = Vec::new();
    let bad_meta = BTreeMap::from([
        ("folo.format".into(), "1".into()),
        ("folo.task".into(), "world".into()),
        ("folo.kind".into(), "weights".into()),
    ]);
    safetensors::write(&mut malformed, Some(&bad_meta), &[("w".into(), Tensor::zeros([1]))]).unwrap();
    for err in [
        ModelFile::open(&path).err().unwrap(),
        ModelFile::from_bytes(bytes.clone()).err().unwrap(),
        FoloFile::from_bytes(bytes).unwrap().into_model_file().err().unwrap(),
        Metadata::from_map(&fm.to_map()).unwrap_err(),
        ModelFile::from_bytes(malformed).err().unwrap(),
    ] {
        let s = err.to_string();
        assert!(matches!(err, Error::Metadata(_)) && s.contains("world") && s.contains("FoloFile"), "{s}");
    }

    // CustomMetadata validation rules.
    let base_map = valid.to_map();
    assert_eq!(valid.parse_config::<WorldConfig>().unwrap(), world_cfg());
    assert_eq!(FileMetadata::from_map(&base_map).unwrap(), FileMetadata::Custom(valid.clone()));
    assert!(TaskKind::Other("detect".into()).is_detect());
    for bad in [
        TaskKind::Detect,
        TaskKind::Other("detect".into()),
        TaskKind::Other("".into()),
        TaskKind::Other("World".into()),
        TaskKind::Other("1world".into()),
        TaskKind::Other("world.v1".into()),
    ] {
        assert!(matches!(
            CustomMetadata::new(bad, FileKind::Weights, "a", world_cfg()),
            Err(Error::Metadata(_))
        ));
    }
    let other = CustomMetadata::new(
        TaskKind::Other("depth_v2-lite".into()),
        FileKind::Weights,
        "depth-s",
        serde_json::json!({ "family": "folo-depth", "spec": 2 }),
    )
    .unwrap();
    assert_eq!(CustomMetadata::from_map(&other.to_map()).unwrap(), other);
    for bad_cfg in [
        serde_json::json!([]),
        serde_json::json!({ "spec": 1 }),
        serde_json::json!({ "family": " folo ", "spec": 1 }),
        serde_json::json!({ "family": "folo", "spec": 1 }),
        serde_json::json!({ "family": "folo2", "spec": 3 }),
        serde_json::json!({ "family": "folo-world", "spec": 0 }),
        serde_json::json!({ "family": "folo-world", "spec": 4_294_967_296u64 }),
    ] {
        assert!(matches!(
            CustomMetadata::new(TaskKind::World, FileKind::Weights, "a", bad_cfg),
            Err(Error::Metadata(_))
        ));
    }
    assert!(CustomMetadata::new(TaskKind::World, FileKind::Weights, "   ", world_cfg()).is_err());

    for mutate in [
        (|m: &mut CustomMetadata| m.family = "other".into()) as fn(&mut CustomMetadata),
        |m| m.spec = 2,
        |m| m.task = TaskKind::Other("world".into()),
        |m| m.metrics = Some(serde_json::json!([1, 2])),
        |m| {
            m.extra.insert("folo.classes".into(), r#"["a"]"#.into());
        },
    ] {
        let mut m = valid.clone();
        mutate(&mut m);
        assert!(matches!(m.validate(), Err(Error::Metadata(_))));
    }
    for (k, v) in [
        ("folo.classes", r#"["a"]"#),
        ("folo.imgsz", "640"),
        ("folo.metrics", "[1,2]"),
        ("folo.task", "detect"),
        ("folo.task", "BAD"),
        ("folo.format", "2"),
    ] {
        let mut m = base_map.clone();
        m.insert(k.into(), v.into());
        assert!(matches!(CustomMetadata::from_map(&m), Err(Error::Metadata(_))), "{k}={v}");
    }
    let mut no_task = base_map;
    no_task.remove("folo.task");
    assert!(matches!(CustomMetadata::from_map(&no_task), Err(Error::Metadata(_))));

    let mut ck = world_meta(FileKind::Checkpoint);
    ck.version = Some("0.0.1".into());
    for k in [
        "folo.train",
        "folo.optim",
        "folo.sched",
        "folo.ema",
        "folo.rng",
        "folo.epoch",
        "folo.best",
        "folo.amp",
    ] {
        ck.extra.insert(k.into(), "1".into());
    }
    let w = ck.for_weights();
    assert_eq!(
        (w.kind, w.version.as_deref(), w.extra.get("folo.world_fps").map(String::as_str), &w.metrics),
        (FileKind::Weights, Some(env!("CARGO_PKG_VERSION")), Some("30"), &ck.metrics)
    );
    assert!(!w.extra.contains_key("folo.optim") && !w.extra.contains_key("folo.amp"));
    let mut smuggled = meta(FileKind::Weights, 2);
    smuggled.extra.insert("folo.task".into(), "world".into());
    assert!(matches!(FileMetadata::from(smuggled).validate(), Err(Error::Metadata(_))));
}

#[test]
fn world_weights_export_import_and_guards() {
    let dir = TestDir::new("nn-world-weights");
    let path = dir.join("world-weights.folo");
    let mut rng = Rng::seed(7);
    let src = world_net(4, &mut rng);
    let x = Tensor::randn([2, 3, 6, 6], 0.0, 1.0, &mut rng);
    let want = src.forward(&x).unwrap().to_vec::<f32>().unwrap();
    let fm = FileMetadata::from(world_meta(FileKind::Weights));
    save_weights_any(&path, &fm, &src).unwrap();

    let raw = parse_independently(&std::fs::read(&path).unwrap());
    let md = raw.header["__metadata__"].as_object().unwrap();
    assert_eq!(
        (&md["folo.task"], &md["folo.dtype"]),
        (&serde_json::json!("world"), &serde_json::json!("F32"))
    );
    assert!(
        !md.contains_key("folo.classes") && !md.contains_key("folo.imgsz") && !md.contains_key("folo.fused")
    );

    let file = FoloFile::open(&path).unwrap();
    assert_eq!(
        (file.task(), file.as_custom_metadata().unwrap().family.as_str()),
        (TaskKind::World, "folo-world")
    );
    let dst = world_net(4, &mut Rng::seed(99));
    for opt in [LoadOptions::strict(Purpose::Inference), LoadOptions::partial(Purpose::Inference)] {
        assert!(matches!(file.load(&dst, &opt.with_classes(classes(3))), Err(Error::Load(_))));
    }
    let rep = file.load_for_inference(&dst).unwrap();
    assert!(rep.skipped.is_empty() && rep.missing.is_empty() && state_bits(&dst) == state_bits(&src));

    let other = world_net(8, &mut Rng::seed(101));
    assert!(file.load(&other, &LoadOptions::strict(Purpose::Training)).is_err());
    let partial = file.load(&other, &LoadOptions::partial(Purpose::Training)).unwrap();
    assert!(
        partial.loaded.contains(&"proj.bias".into())
            && partial.skipped.iter().any(|s| matches!(s.reason, SkipReason::ShapeMismatch { .. }))
    );

    // F16 export with fuse=false keeps folo.fused unset and loads for both inference and training.
    let f16_path = dir.join("world-f16.folo");
    file.export(&f16_path, FloatDType::F16, false).unwrap();
    let f16_file = FoloFile::open(&f16_path).unwrap();
    assert!(!f16_file.file_metadata().fused() && f16_file.file_metadata().dtype() == FloatDType::F16);
    let dst_f16 = world_net(4, &mut Rng::seed(202));
    f16_file.load_for_inference(&dst_f16).unwrap();
    assert_max_diff(&dst_f16.forward(&x).unwrap().to_vec::<f32>().unwrap(), &want, 2e-2, "world F16");
    f16_file.load(&dst_f16, &LoadOptions::strict(Purpose::Training)).unwrap();

    // Plain safetensors import.
    let mut plain_buf = Vec::new();
    let plain_ts: Vec<_> = src.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
    safetensors::write(&mut plain_buf, None, &plain_ts).unwrap();
    assert!(FoloFile::from_bytes(plain_buf.clone()).is_err());
    let dst_imp = world_net(4, &mut Rng::seed(303));
    FoloFile::import(plain_buf.clone(), fm.clone()).unwrap().load_for_inference(&dst_imp).unwrap();
    assert_eq!(state_bits(&dst_imp), state_bits(&src));
    assert!(FoloFile::import(plain_buf, FileMetadata::from(world_meta(FileKind::Checkpoint))).is_err());

    // Reserved prefix, fake fusion on non-BN model, valid Conv+BN fusion + bn_eps validation.
    struct BadPrefix(Conv2d);
    impl Module for BadPrefix {
        fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
            f("ema", &self.0);
        }
    }
    let bad_p = dir.join("bad.folo");
    let bad_m = BadPrefix(Conv2d::new(Conv2dConfig::new(3, 4, 1), &mut rng));
    assert!(matches!(save_weights_any(&bad_p, &fm, &bad_m), Err(Error::Invalid(_))) && !bad_p.exists());
    let fake_p = dir.join("fake-fused.folo");
    assert!(
        matches!(export_module_any(&fake_p, &fm, &src, FloatDType::F32, true), Err(Error::Invalid(_)))
            && !fake_p.exists()
    );

    let bn_model = net(3, &mut Rng::seed(3));
    let mut cfg = serde_json::json!({ "family": "folo-world", "spec": 1, "bn_eps": 1e-4 });
    let fused_p = dir.join("world-fused.folo");
    let bn_meta = FileMetadata::from(
        CustomMetadata::new(TaskKind::World, FileKind::Weights, "w-bn", cfg.clone()).unwrap(),
    );
    export_module_any(&fused_p, &bn_meta, &bn_model, FloatDType::F32, true).unwrap();
    let ff = FoloFile::open(&fused_p).unwrap();
    assert!(
        ff.file_metadata().fused()
            && matches!(ff.load(&bn_model, &LoadOptions::strict(Purpose::Training)), Err(Error::Load(_)))
    );
    let ff16 = dir.join("world-fused-f16.folo");
    ff.export(&ff16, FloatDType::F16, false).unwrap();
    assert!(FoloFile::open(&ff16).unwrap().file_metadata().fused());
    for bad_eps in
        [serde_json::json!(0.0), serde_json::json!(1e-50), serde_json::json!(-1e-3), serde_json::json!("bad")]
    {
        cfg["bn_eps"] = bad_eps;
        let cm = FileMetadata::from(
            CustomMetadata::new(TaskKind::World, FileKind::Weights, "w-bn", cfg.clone()).unwrap(),
        );
        assert!(matches!(
            export_module_any(dir.join("be.folo"), &cm, &bn_model, FloatDType::F32, true),
            Err(Error::Metadata(_))
        ));
    }
}

#[test]
fn world_checkpoint_resume_ema_export_and_non_floating_buffers() {
    let dir = TestDir::new("nn-world-ckpt");
    for kind in [OptimKind::AdamW, OptimKind::MuSgd] {
        let (mut src, mut dst) = (new_world_run(kind, 11), new_world_run(kind, 77));
        step_world(&mut src, 3);
        let ckpt_p = dir.join(format!("world-ckpt-{}.folo", kind.as_str()));
        let fm = FileMetadata::from(world_meta(FileKind::Checkpoint));
        with_parts(&src, |p| save_checkpoint_any(&ckpt_p, &fm, p).unwrap());
        let saved_ema_w = src.ema.module().named_parameters()[0].1.to_vec::<f32>().unwrap();
        step_world(&mut src, 3);
        let want = snapshot(&src);

        assert!(matches!(ModelFile::open(&ckpt_p), Err(Error::Metadata(_))));
        let file = FoloFile::open(&ckpt_p).unwrap();
        let ck = file.checkpoint().unwrap();
        assert_eq!(
            (file.task(), ck.optim.step, ck.sched.step, ck.ema_updates),
            (TaskKind::World, 3, 3, Some(3))
        );

        let exp_p = dir.join(format!("world-from-ckpt-{}.folo", kind.as_str()));
        file.export(&exp_p, FloatDType::F16, false).unwrap();
        let exp = FoloFile::open(&exp_p).unwrap();
        let em = exp.as_custom_metadata().unwrap();
        assert_eq!(
            (em.kind, em.dtype, em.fused, em.extra.get("folo.world_fps").map(String::as_str)),
            (FileKind::Weights, FloatDType::F16, false, Some("30"))
        );
        assert!(!em.extra.contains_key("folo.optim") && em.metrics.is_some());
        let exp_w = exp
            .tensor("enc.weight")
            .unwrap()
            .to_dtype(folo_core::DType::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_max_diff(&exp_w, &saved_ema_w, 2e-3, "world ckpt EMA export");
        assert!(matches!(exp.resume(&dst.model, dst.opt.as_mut(), Some(&mut dst.ema)), Err(Error::Load(_))));

        let res = file.resume(&dst.model, dst.opt.as_mut(), Some(&mut dst.ema)).unwrap();
        assert!(res.report.missing.is_empty());
        (dst.sched, dst.rng) = (res.schedule, res.rng);
        drop(file);
        step_world(&mut dst, 3);
        assert_snapshots_eq(&snapshot(&dst), &want, kind.as_str());
        assert_eq!((dst.opt.step_count(), dst.ema.updates()), (6, 6));
    }

    // Non-floating buffer (U32) carried through EMA checkpoint, inference load, export, and resume.
    struct IntBufMod {
        enc: Conv2d,
        indices: Tensor,
    }
    impl IntBufMod {
        fn new(seed: u64) -> Self {
            let s = seed as u32;
            Self {
                enc: Conv2d::new(Conv2dConfig::new(3, 4, 3), &mut Rng::seed(seed)),
                indices: Tensor::from_vec(vec![s, s + 3, s + 1, s + 2], [4]).unwrap(),
            }
        }
    }
    impl Module for IntBufMod {
        fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
            f("enc", &self.enc);
        }
        fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
            f("indices", &self.indices, TensorKind::Buffer);
        }
    }

    let path = dir.join("ckpt-intbuf.folo");
    let src = IntBufMod::new(5);
    let mut ema = ModelEma::new(IntBufMod::new(6), &src).unwrap();
    let mut opt =
        AdamW::new(vec![ParamGroup::new("all", src.named_parameters()).lr(1e-2).momentum(0.9)]).unwrap();
    let mut acc = GradAccumulator::new(&src.parameters());
    let mut sched = LrSchedule::new(DecayKind::Linear, 2, 2, 0.1, 0.0, 0.0, 0.9).unwrap();
    let mut rng_state = RngState { seed: 5, streams: BTreeMap::from([("main".into(), Rng::seed(5))]) };
    let x = Tensor::randn([1, 3, 4, 4], 0.0, 1.0, rng_state.streams.get_mut("main").unwrap());
    acc.add(&src.enc.forward(&x).unwrap().square().unwrap().mean_all().unwrap().backward().unwrap()).unwrap();
    opt.step(&acc).unwrap();
    ema.update(&src).unwrap();
    sched.advance();
    let tc = serde_json::json!({ "epochs": 2, "task": "world" });
    let parts = CheckpointParts {
        model: &src,
        ema: Some(&ema),
        optimizer: &opt,
        schedule: &sched,
        rng: &rng_state,
        epoch: 1,
        best: BestState::default(),
        train_config: &tc,
    };
    save_checkpoint_any(&path, &FileMetadata::from(world_meta(FileKind::Checkpoint)), &parts).unwrap();

    let file = FoloFile::open(&path).unwrap();
    let infer = IntBufMod::new(99);
    let rep = file.load(&infer, &LoadOptions::strict(Purpose::Inference)).unwrap();
    assert!(
        rep.source == Source::Ema
            && rep.missing.is_empty()
            && infer.indices.to_vec::<u32>().unwrap() == [5, 8, 6, 7]
    );
    assert_eq!(bits(&infer.enc.weight), bits(&ema.module().enc.weight));
    let ep = dir.join("exp-intbuf.folo");
    file.export(&ep, FloatDType::F16, false).unwrap();
    assert_eq!(
        FoloFile::open(&ep).unwrap().tensor("indices").unwrap().to_vec::<u32>().unwrap(),
        [5, 8, 6, 7]
    );
    let dst = IntBufMod::new(100);
    let mut dema = ModelEma::new(IntBufMod::new(101), &dst).unwrap();
    let mut dopt =
        AdamW::new(vec![ParamGroup::new("all", dst.named_parameters()).lr(1e-2).momentum(0.9)]).unwrap();
    assert!(file.resume(&dst, &mut dopt, Some(&mut dema)).unwrap().report.missing.is_empty());
    assert_eq!(dst.indices.to_vec::<u32>().unwrap(), [5, 8, 6, 7]);
}
