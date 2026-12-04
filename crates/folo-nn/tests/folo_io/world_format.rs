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

use crate::{
    assert_max_diff, assert_snapshots_eq, bits, classes, meta, net, parse_independently, perturb, state_bits,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct WorldConfig {
    family: String,
    spec: u32,
    latent_dim: usize,
    action_dim: usize,
    context_frames: usize,
}

fn world_cfg() -> WorldConfig {
    WorldConfig { family: "folo-world".into(), spec: 1, latent_dim: 16, action_dim: 4, context_frames: 8 }
}

fn world_meta(kind: FileKind) -> CustomMetadata {
    let mut m = CustomMetadata::new(TaskKind::World, kind, "folo-world-tiny", world_cfg()).unwrap();
    m.metrics = Some(serde_json::json!({ "psnr": 29.5, "lpips": 0.08 }));
    m.extra.insert("folo.world_fps".into(), "30".into());
    m
}

/// A small BatchNorm-free model (Linear + Conv2d) representative of a world model.
fn world_net(hidden: usize, rng: &mut Rng) -> Sequential {
    Sequential::new()
        .push_named("enc", Conv2d::new(Conv2dConfig::new(3, hidden, 3).padding(1), rng))
        .push_named("act", Activation::Silu)
        .push_named("proj", Conv2d::new(Conv2dConfig::new(hidden, 3, 1), rng))
}

struct WorldRun {
    model: Sequential,
    opt: Box<dyn Optimizer>,
    sched: LrSchedule,
    ema: ModelEma<Sequential>,
    acc: GradAccumulator,
    rng: RngState,
}

fn new_world_run(kind: OptimKind, seed: u64) -> WorldRun {
    let model = world_net(4, &mut Rng::seed(seed));
    let ema = ModelEma::new(world_net(4, &mut Rng::seed(seed + 100)), &model).unwrap();
    let groups = StandardGroups::from_module(&model).into_groups(0.01, 0.9, 5e-4);
    let opt: Box<dyn Optimizer> = match kind {
        OptimKind::AdamW => Box::new(AdamW::new(groups).unwrap()),
        OptimKind::MuSgd => Box::new(MuSgd::new(groups).unwrap()),
        OptimKind::Sgd => Box::new(Sgd::new(groups).unwrap()),
    };
    let mut sc = LrSchedule::new(DecayKind::Cosine, 2, 5, 0.01, 0.0, 0.1, 0.8).unwrap().contract().clone();
    sc.warmup_iters = 3;
    let sched = LrSchedule::from_contract(sc).unwrap();
    let acc = GradAccumulator::new(&model.parameters());
    let rng = RngState { seed, streams: [("data".to_string(), Rng::seed(seed ^ 0x5eed))].into() };
    WorldRun { model, opt, sched, ema, acc, rng }
}

fn step_world(r: &mut WorldRun, steps: usize) {
    for _ in 0..steps {
        let data = r.rng.streams.get_mut("data").unwrap();
        let x = Tensor::randn([2, 3, 6, 6], 0.0, 1.0, data);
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

fn world_snapshot(r: &WorldRun) -> Vec<(String, Vec<u32>)> {
    let mut s = state_bits(&r.model);
    s.extend(state_bits(r.ema.module()).into_iter().map(|(n, b)| (format!("ema.{n}"), b)));
    s.extend(r.opt.state_tensors().unwrap().into_iter().map(|(n, t)| (n, bits(&t))));
    s
}

#[test]
fn detection_metadata_and_bytes_stay_v1_identical() {
    let mut rng = Rng::seed(42);
    let model = net(3, &mut rng);
    perturb(&model, &mut rng);
    let md = meta(FileKind::Weights, 3);
    let map = md.to_map();

    assert!(!map.contains_key("folo.task"), "detection files omit folo.task on write");
    assert_eq!(map["folo.format"], FORMAT_VERSION);
    assert_eq!(map["folo.kind"], "weights");
    assert_eq!(map["folo.arch"], "folo-n");
    assert_eq!(map["folo.imgsz"], "64");
    assert!(map.contains_key("folo.classes") && map.contains_key("folo.config"));

    // write_weights and write_weights_any emit byte-for-byte identical output for detection files.
    let (mut b1, mut b2) = (Vec::new(), Vec::new());
    write_weights(&mut b1, &md, &model).unwrap();
    write_weights_any(&mut b2, &FileMetadata::from(md.clone()), &model).unwrap();
    assert_eq!(b1, b2);

    // Explicit `folo.task = "detect"` is accepted on read and stripped on write.
    let mut with_detect = map.clone();
    with_detect.insert("folo.task".into(), "detect".into());
    let parsed = Metadata::from_map(&with_detect).unwrap();
    assert_eq!(parsed, md);
    assert!(!parsed.extra.contains_key("folo.task"));
    assert_eq!(parsed.to_map(), map);

    // FileMetadata dispatches absent and "detect" to Detect; FoloFile converts into ModelFile.
    assert_eq!(FileMetadata::from_map(&map).unwrap(), FileMetadata::Detect(md.clone()));
    assert_eq!(FileMetadata::from_map(&with_detect).unwrap(), FileMetadata::Detect(md));

    let ff = FoloFile::from_bytes(b1).unwrap();
    assert_eq!(ff.task(), TaskKind::Detect);
    assert!(ff.as_detect_metadata().is_some() && ff.as_custom_metadata().is_none());
    let mf = ff.into_model_file().unwrap();
    assert_eq!(mf.metadata().arch, "folo-n");
}

#[test]
fn model_file_rejects_non_detection_task_with_metadata_error() {
    let dir = TestDir::new("nn-world-reject");
    let path = dir.join("world.folo");
    let model = world_net(4, &mut Rng::seed(1));
    let fm = FileMetadata::from(world_meta(FileKind::Weights));
    save_weights_any(&path, &fm, &model).unwrap();
    let bytes = std::fs::read(&path).unwrap();

    for err in [
        ModelFile::open(&path).err().expect("ModelFile::open must reject world"),
        ModelFile::from_bytes(bytes.clone()).err().expect("ModelFile::from_bytes must reject world"),
        FoloFile::from_bytes(bytes)
            .unwrap()
            .into_model_file()
            .err()
            .expect("into_model_file must reject world"),
        Metadata::from_map(&fm.to_map()).expect_err("Metadata::from_map must reject world"),
    ] {
        assert!(matches!(err, Error::Metadata(_)), "expected Error::Metadata, got {err:?}");
        let msg = err.to_string();
        assert!(msg.contains("world") && msg.contains("FoloFile"), "{msg}");
    }
}

#[test]
fn custom_metadata_validation_rules() {
    let valid = world_meta(FileKind::Weights);
    assert_eq!(valid.parse_config::<WorldConfig>().unwrap(), world_cfg());
    let base_map = valid.to_map();
    assert_eq!(CustomMetadata::from_map(&base_map).unwrap(), valid);
    assert_eq!(FileMetadata::from_map(&base_map).unwrap(), FileMetadata::Custom(valid.clone()));

    // Invalid tasks via CustomMetadata::new.
    for bad_task in [
        TaskKind::Detect,
        TaskKind::Other("detect".into()),
        TaskKind::Other("".into()),
        TaskKind::Other("World".into()),
        TaskKind::Other("1world".into()),
        TaskKind::Other("-world".into()),
        TaskKind::Other("_world".into()),
        TaskKind::Other("world.v1".into()),
        TaskKind::Other("world/1".into()),
    ] {
        let err = CustomMetadata::new(bad_task.clone(), FileKind::Weights, "arch", world_cfg()).unwrap_err();
        assert!(matches!(err, Error::Metadata(_)), "{bad_task:?}: {err:?}");
    }

    // Other valid custom task names are accepted.
    let other = CustomMetadata::new(
        TaskKind::Other("depth_v2-lite".into()),
        FileKind::Weights,
        "depth-s",
        serde_json::json!({ "family": "folo-depth", "spec": 2 }),
    )
    .unwrap();
    assert_eq!(other.task, TaskKind::Other("depth_v2-lite".into()));
    assert_eq!(CustomMetadata::from_map(&other.to_map()).unwrap(), other);

    // Invalid configs via CustomMetadata::new.
    for bad_cfg in [
        serde_json::json!([]),
        serde_json::json!("not-an-object"),
        serde_json::json!(42),
        serde_json::json!({ "spec": 1 }),
        serde_json::json!({ "family": "", "spec": 1 }),
        serde_json::json!({ "family": 7, "spec": 1 }),
        serde_json::json!({ "family": "folo", "spec": 1 }),
        serde_json::json!({ "family": "folo2", "spec": 3 }),
        serde_json::json!({ "family": "folo-world" }),
        serde_json::json!({ "family": "folo-world", "spec": 0 }),
        serde_json::json!({ "family": "folo-world", "spec": -1 }),
        serde_json::json!({ "family": "folo-world", "spec": 1.5 }),
        serde_json::json!({ "family": "folo-world", "spec": "1" }),
        serde_json::json!({ "family": "folo-world", "spec": 4_294_967_296u64 }),
    ] {
        let err =
            CustomMetadata::new(TaskKind::World, FileKind::Weights, "arch", bad_cfg.clone()).unwrap_err();
        assert!(matches!(err, Error::Metadata(_)), "{bad_cfg}: {err:?}");
    }

    // Empty arch rejected.
    assert!(CustomMetadata::new(TaskKind::World, FileKind::Weights, "   ", world_cfg()).is_err());

    // Mutated family/spec mismatch rejected by validate.
    let mut bad_mut = valid.clone();
    bad_mut.family = "other".into();
    assert!(matches!(bad_mut.validate(), Err(Error::Metadata(_))));
    let mut bad_spec = valid.clone();
    bad_spec.spec = 2;
    assert!(matches!(bad_spec.validate(), Err(Error::Metadata(_))));

    // Forbidden keys (folo.classes, folo.imgsz) and non-object folo.metrics rejected in from_map.
    for (k, v) in [
        ("folo.classes", r#"["a"]"#),
        ("folo.imgsz", "640"),
        ("folo.metrics", "[1,2,3]"),
        ("folo.metrics", "42"),
        ("folo.metrics", "\"ok\""),
        ("folo.metrics", "null"),
        ("folo.metrics", "true"),
        ("folo.task", "detect"),
        ("folo.task", "BAD"),
        ("folo.format", "2"),
    ] {
        let mut m = base_map.clone();
        m.insert(k.into(), v.into());
        let err = CustomMetadata::from_map(&m).unwrap_err();
        assert!(matches!(err, Error::Metadata(_)), "{k}={v}: {err:?}");
    }

    // Missing folo.task rejected by CustomMetadata::from_map.
    let mut no_task = base_map.clone();
    no_task.remove("folo.task");
    assert!(matches!(CustomMetadata::from_map(&no_task), Err(Error::Metadata(_))));

    // for_weights drops checkpoint keys and keeps unknown folo.* keys + metrics.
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
    assert_eq!(w.kind, FileKind::Weights);
    assert_eq!(w.version.as_deref(), Some(env!("CARGO_PKG_VERSION")));
    assert_eq!(w.extra.get("folo.world_fps").map(String::as_str), Some("30"));
    assert_eq!(w.metrics, ck.metrics);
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
        assert!(!w.extra.contains_key(k), "checkpoint key `{k}` leaked");
    }

    // Detection metadata also rejects smuggled non-detect folo.task in extra.
    let mut smuggled = meta(FileKind::Weights, 2);
    smuggled.extra.insert("folo.task".into(), "world".into());
    assert!(matches!(FileMetadata::from(smuggled).validate(), Err(Error::Metadata(_))));
}

#[test]
fn world_weights_roundtrip_load_import_and_unfused_f16_export() {
    let dir = TestDir::new("nn-world-weights");
    let path = dir.join("world-weights.folo");

    let mut rng = Rng::seed(7);
    let src = world_net(4, &mut rng);
    let x = Tensor::randn([2, 3, 6, 6], 0.0, 1.0, &mut rng);
    let want = src.forward(&x).unwrap().to_vec::<f32>().unwrap();

    let wm = world_meta(FileKind::Weights);
    let fm = FileMetadata::from(wm.clone());
    save_weights_any(&path, &fm, &src).unwrap();

    // Check raw safetensors header layout.
    let raw = parse_independently(&std::fs::read(&path).unwrap());
    let md = raw.header["__metadata__"].as_object().unwrap();
    assert_eq!(md["folo.format"], "1");
    assert_eq!(md["folo.task"], "world");
    assert_eq!(md["folo.kind"], "weights");
    assert_eq!(md["folo.arch"], "folo-world-tiny");
    assert_eq!(md["folo.dtype"], "F32");
    assert!(!md.contains_key("folo.classes"));
    assert!(!md.contains_key("folo.imgsz"));
    assert!(!md.contains_key("folo.fused"));

    // Open with FoloFile and strict load.
    let file = FoloFile::open(&path).unwrap();
    assert_eq!(file.task(), TaskKind::World);
    assert!(file.as_detect_metadata().is_none());
    let got_meta = file.as_custom_metadata().unwrap();
    assert_eq!(got_meta.family, "folo-world");
    assert_eq!(got_meta.spec, 1);
    assert_eq!(got_meta.parse_config::<WorldConfig>().unwrap(), world_cfg());
    assert_eq!(got_meta.metrics, wm.metrics);

    // Passing classes to FoloFile::load on a non-detection file is an Error::Load.
    let dst = world_net(4, &mut Rng::seed(99));
    let cls_err =
        file.load(&dst, &LoadOptions::strict(Purpose::Inference).with_classes(classes(3))).unwrap_err();
    assert!(matches!(cls_err, Error::Load(_)), "{cls_err:?}");

    let rep = file.load_for_inference(&dst).unwrap();
    assert!(rep.skipped.is_empty() && rep.missing.is_empty());
    assert_eq!(state_bits(&dst), state_bits(&src));

    // Partial load into a model with different hidden width and an extra layer.
    let other = world_net(8, &mut Rng::seed(101));
    assert!(file.load(&other, &LoadOptions::strict(Purpose::Training)).is_err());
    let partial = file.load(&other, &LoadOptions::partial(Purpose::Training)).unwrap();
    assert!(partial.loaded.contains(&"proj.bias".to_string()));
    assert!(partial.skipped.iter().any(|s| matches!(s.reason, SkipReason::ShapeMismatch { .. })));

    // F16 export without Conv+BN fusion (`fuse: false`) leaves `folo.fused` unset.
    let f16_path = dir.join("world-f16.folo");
    file.export(&f16_path, FloatDType::F16, false).unwrap();
    let f16_raw = parse_independently(&std::fs::read(&f16_path).unwrap());
    let f16_md = f16_raw.header["__metadata__"].as_object().unwrap();
    assert_eq!(f16_md["folo.task"], "world");
    assert_eq!(f16_md["folo.dtype"], "F16");
    assert!(!f16_md.contains_key("folo.fused"), "unfused F16 export must not stamp folo.fused");
    assert!(!f16_md.contains_key("folo.classes") && !f16_md.contains_key("folo.imgsz"));

    let f16_file = FoloFile::open(&f16_path).unwrap();
    assert!(!f16_file.file_metadata().fused());
    assert_eq!(f16_file.file_metadata().dtype(), FloatDType::F16);
    let dst_f16 = world_net(4, &mut Rng::seed(202));
    f16_file.load_for_inference(&dst_f16).unwrap();
    assert_max_diff(&dst_f16.forward(&x).unwrap().to_vec::<f32>().unwrap(), &want, 2e-2, "world F16");
    // Unfused F16 file can also be loaded for training (F16 -> F32 conversion allowed).
    f16_file.load(&dst_f16, &LoadOptions::strict(Purpose::Training)).unwrap();

    // Plain safetensors import via FoloFile::import.
    let mut plain_buf = Vec::new();
    let plain_tensors: Vec<_> = src.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
    safetensors::write(&mut plain_buf, None, &plain_tensors).unwrap();
    assert!(FoloFile::from_bytes(plain_buf.clone()).is_err());
    let imported = FoloFile::import(plain_buf.clone(), fm).unwrap();
    let dst_imp = world_net(4, &mut Rng::seed(303));
    imported.load_for_inference(&dst_imp).unwrap();
    assert_eq!(state_bits(&dst_imp), state_bits(&src));
    assert!(FoloFile::import(plain_buf, FileMetadata::from(world_meta(FileKind::Checkpoint))).is_err());
}

#[test]
fn world_checkpoint_save_bit_exact_resume_and_ema_export() {
    let dir = TestDir::new("nn-world-ckpt");

    for kind in [OptimKind::AdamW, OptimKind::MuSgd] {
        let mut src = new_world_run(kind, 11);
        let mut dst = new_world_run(kind, 77);
        step_world(&mut src, 3);

        let ckpt_path = dir.join(format!("world-ckpt-{}.folo", kind.as_str()));
        let train_cfg = serde_json::json!({ "epochs": 2, "batch": 2, "task": "world" });
        let parts = CheckpointParts {
            model: &src.model,
            ema: Some(&src.ema),
            optimizer: src.opt.as_ref(),
            schedule: &src.sched,
            rng: &src.rng,
            epoch: 1,
            best: BestState { epoch: 0, fitness: Some(0.91) },
            train_config: &train_cfg,
        };
        let fm = FileMetadata::from(world_meta(FileKind::Checkpoint));
        save_checkpoint_any(&ckpt_path, &fm, &parts).unwrap();
        let saved_ema_w = src.ema.module().named_parameters()[0].1.to_vec::<f32>().unwrap();

        // Advance `src` 3 more steps to produce the ground-truth post-resume snapshot.
        step_world(&mut src, 3);
        let want = world_snapshot(&src);

        // ModelFile rejects the world checkpoint cleanly.
        assert!(matches!(ModelFile::open(&ckpt_path), Err(Error::Metadata(_))));

        // FoloFile opens it and validates all checkpoint contracts.
        let file = FoloFile::open(&ckpt_path).unwrap();
        assert_eq!(file.task(), TaskKind::World);
        let ck = file.checkpoint().unwrap();
        assert_eq!((ck.epoch, ck.best.epoch, ck.best.fitness), (1, 0, Some(0.91)));
        assert_eq!((ck.optim.step, ck.sched.step, ck.ema_updates), (3, 3, Some(3)));

        // Exporting F16 with fuse=false from the checkpoint uses EMA weights, drops checkpoint keys,
        // preserves folo.metrics and unknown keys, and does not stamp folo.fused.
        let exp_path = dir.join(format!("world-from-ckpt-{}.folo", kind.as_str()));
        export_tensors_any(
            &exp_path,
            file.file_metadata(),
            file.inference_tensors().unwrap(),
            FloatDType::F16,
            false,
        )
        .unwrap();
        let exp = FoloFile::open(&exp_path).unwrap();
        let exp_meta = exp.as_custom_metadata().unwrap();
        assert_eq!(
            (exp_meta.kind, exp_meta.dtype, exp_meta.fused),
            (FileKind::Weights, FloatDType::F16, false)
        );
        assert_eq!(exp_meta.extra.get("folo.world_fps").map(String::as_str), Some("30"));
        assert!(!exp_meta.extra.contains_key("folo.optim") && !exp_meta.extra.contains_key("folo.ema"));
        assert!(exp_meta.metrics.is_some());
        // Exported checkpoint weights come from the EMA namespace, not live training weights.
        let exp_w = exp
            .tensor("enc.weight")
            .unwrap()
            .to_dtype(folo_core::DType::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_max_diff(&exp_w, &saved_ema_w, 2e-3, "checkpoint F16 export matches EMA");
        // Resuming a weights file is rejected cleanly.
        assert!(matches!(exp.resume(&dst.model, dst.opt.as_mut(), Some(&mut dst.ema)), Err(Error::Load(_))));

        // Resume `dst` via FoloFile::resume (no classes argument) and verify bit-exact continuation.
        let res = file.resume(&dst.model, dst.opt.as_mut(), Some(&mut dst.ema)).unwrap();
        assert!(res.report.missing.is_empty() && res.train_config["task"] == "world");
        dst.sched = res.schedule;
        dst.rng = res.rng;
        drop(file);

        step_world(&mut dst, 3);
        assert_snapshots_eq(&world_snapshot(&dst), &want, kind.as_str());
        assert_eq!((dst.opt.step_count(), dst.ema.updates()), (6, 6));
    }

    // Verify `BTreeMap` round-trip preserves unknown non-checkpoint `folo.*` keys verbatim.
    let mut custom = world_meta(FileKind::Weights);
    custom.extra = BTreeMap::from([("folo.custom_tag".into(), "alpha".into())]);
    let back = CustomMetadata::from_map(&custom.to_map()).unwrap();
    assert_eq!(back, custom);
}

struct WorldWithIntBuf {
    enc: Conv2d,
    indices: Tensor,
}

impl WorldWithIntBuf {
    fn new(seed: u64) -> Self {
        let mut rng = Rng::seed(seed);
        let enc = Conv2d::new(Conv2dConfig::new(3, 4, 3).bias(true), &mut rng);
        let s = seed as u32;
        let indices = Tensor::from_vec(vec![s, s + 3, s + 1, s + 2], [4]).unwrap();
        Self { enc, indices }
    }
}

impl Module for WorldWithIntBuf {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("enc", &self.enc);
    }
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, folo_nn::TensorKind)) {
        f("indices", &self.indices, folo_nn::TensorKind::Buffer);
    }
}

struct ReservedPrefixMod {
    bad: Conv2d,
}

impl Module for ReservedPrefixMod {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("ema", &self.bad);
    }
}

#[test]
fn world_ema_checkpoint_handles_non_floating_buffers() {
    let dir = TestDir::new("nn-world-intbuf");
    let path = dir.join("ckpt-intbuf.folo");
    let src = WorldWithIntBuf::new(5);
    let mut ema = ModelEma::new(WorldWithIntBuf::new(6), &src).unwrap();
    let groups =
        vec![ParamGroup::new("all", src.named_parameters()).lr(1e-2).momentum(0.9).weight_decay(0.0)];
    let mut opt = AdamW::new(groups).unwrap();
    let mut acc = GradAccumulator::new(&src.parameters());
    let mut sched = LrSchedule::new(DecayKind::Linear, 2, 2, 0.1, 0.0, 0.0, 0.9).unwrap();
    let mut rng_state = RngState { seed: 5, streams: BTreeMap::from([("main".into(), Rng::seed(5))]) };

    let x = Tensor::randn([1, 3, 4, 4], 0.0, 1.0, rng_state.streams.get_mut("main").unwrap());
    let g = src.enc.forward(&x).unwrap().square().unwrap().mean_all().unwrap().backward().unwrap();
    acc.add(&g).unwrap();
    opt.step(&acc).unwrap();
    ema.update(&src).unwrap();
    sched.advance();

    let train_cfg = serde_json::json!({ "epochs": 2, "task": "world" });
    let fm = FileMetadata::from(world_meta(FileKind::Checkpoint));
    let parts = CheckpointParts {
        model: &src,
        ema: Some(&ema),
        optimizer: &opt,
        schedule: &sched,
        rng: &rng_state,
        epoch: 1,
        best: BestState::default(),
        train_config: &train_cfg,
    };
    save_checkpoint_any(&path, &fm, &parts).unwrap();

    // Open, load for inference (EMA weights + live U32 buffer), export, and resume.
    let file = FoloFile::open(&path).unwrap();
    let infer_dst = WorldWithIntBuf::new(99);
    let rep = file.load(&infer_dst, &LoadOptions::strict(Purpose::Inference)).unwrap();
    assert_eq!(rep.source, Source::Ema);
    assert!(rep.missing.is_empty() && rep.skipped.is_empty());
    assert_eq!(infer_dst.indices.to_vec::<u32>().unwrap(), vec![5, 8, 6, 7]);
    assert_eq!(bits(&infer_dst.enc.weight), bits(&ema.module().enc.weight));

    let exp_path = dir.join("exp-intbuf.folo");
    file.export(&exp_path, FloatDType::F16, false).unwrap();
    let exp = FoloFile::open(&exp_path).unwrap();
    assert_eq!(exp.tensor("indices").unwrap().to_vec::<u32>().unwrap(), vec![5, 8, 6, 7]);

    let resume_dst = WorldWithIntBuf::new(100);
    let mut resume_ema = ModelEma::new(WorldWithIntBuf::new(101), &resume_dst).unwrap();
    let r_groups =
        vec![ParamGroup::new("all", resume_dst.named_parameters()).lr(1e-2).momentum(0.9).weight_decay(0.0)];
    let mut resume_opt = AdamW::new(r_groups).unwrap();
    let resumed = file.resume(&resume_dst, &mut resume_opt, Some(&mut resume_ema)).unwrap();
    assert!(resumed.report.missing.is_empty());
    assert_eq!(resume_dst.indices.to_vec::<u32>().unwrap(), vec![5, 8, 6, 7]);
}

#[test]
fn custom_writers_reject_reserved_prefixes_and_unfused_fake_fusion() {
    let dir = TestDir::new("nn-world-guards");
    let fm = FileMetadata::from(world_meta(FileKind::Weights));

    // Model emitting reserved `ema.*` prefix must be rejected before writing.
    let bad =
        ReservedPrefixMod { bad: Conv2d::new(Conv2dConfig::new(3, 4, 1).bias(true), &mut Rng::seed(1)) };
    let bad_path = dir.join("bad.folo");
    assert!(matches!(save_weights_any(&bad_path, &fm, &bad), Err(Error::Invalid(_))));
    assert!(!bad_path.exists());

    // Custom model without Conv+BN cannot stamp `folo.fused = "true"` with `fuse = true`.
    let plain = world_net(4, &mut Rng::seed(2));
    let fake_fused = dir.join("fake-fused.folo");
    assert!(matches!(
        export_module_any(&fake_fused, &fm, &plain, FloatDType::F32, true),
        Err(Error::Invalid(_))
    ));
    assert!(!fake_fused.exists());

    // Custom model WITH ConvBnAct fuses cleanly with `fuse = true` and honors `folo.config.bn_eps`.
    let bn_model = net(3, &mut Rng::seed(3));
    let mut cfg = serde_json::json!({ "family": "folo-world", "spec": 1, "bn_eps": 1e-4 });
    let cm = CustomMetadata::new(TaskKind::World, FileKind::Weights, "world-bn", cfg.clone()).unwrap();
    let fused_path = dir.join("world-fused.folo");
    export_module_any(&fused_path, &FileMetadata::from(cm), &bn_model, FloatDType::F32, true).unwrap();
    let fused_file = FoloFile::open(&fused_path).unwrap();
    assert!(fused_file.file_metadata().fused());
    assert!(matches!(
        fused_file.load(&bn_model, &LoadOptions::strict(Purpose::Training)),
        Err(Error::Load(_))
    ));
    // Re-exporting an already-fused file with `fuse = false` preserves `folo.fused = "true"`.
    let fused_f16 = dir.join("world-fused-f16.folo");
    fused_file.export(&fused_f16, FloatDType::F16, false).unwrap();
    assert!(FoloFile::open(&fused_f16).unwrap().file_metadata().fused());

    // Invalid `bn_eps` values (including subnormal f64 values that round to 0.0 in f32) are rejected.
    for bad_eps in
        [serde_json::json!(0.0), serde_json::json!(1e-50), serde_json::json!(-1e-3), serde_json::json!("bad")]
    {
        cfg["bn_eps"] = bad_eps;
        let bad_cm =
            CustomMetadata::new(TaskKind::World, FileKind::Weights, "world-bn", cfg.clone()).unwrap();
        assert!(matches!(
            export_module_any(
                dir.join("bad-eps.folo"),
                &FileMetadata::from(bad_cm),
                &bn_model,
                FloatDType::F32,
                true
            ),
            Err(Error::Metadata(_))
        ));
    }

    // Partial load with classes on custom task is also rejected.
    let w_path = dir.join("w.folo");
    save_weights_any(&w_path, &fm, &plain).unwrap();
    let wf = FoloFile::open(&w_path).unwrap();
    assert!(matches!(
        wf.load(&plain, &LoadOptions::partial(Purpose::Inference).with_classes(classes(3))),
        Err(Error::Load(_))
    ));
}

#[test]
fn canonical_task_fail_fast_model_file_and_pinned_v1_detect_headers() {
    // TaskKind::Other("detect") reports is_detect() == true; CustomMetadata::validate rejects non-canonical Other("world").
    assert!(TaskKind::Other("detect".into()).is_detect());
    let mut non_canon = world_meta(FileKind::Weights);
    non_canon.task = TaskKind::Other("world".into());
    assert!(matches!(non_canon.validate(), Err(Error::Metadata(_))));

    // Surrounding whitespace in family rejected; mutated metrics/forbidden extras rejected by validate().
    assert!(matches!(
        CustomMetadata::new(
            TaskKind::World,
            FileKind::Weights,
            "arch",
            serde_json::json!({ "family": " folo ", "spec": 1 }),
        ),
        Err(Error::Metadata(_))
    ));
    let mut bad_metrics = world_meta(FileKind::Weights);
    bad_metrics.metrics = Some(serde_json::json!([1, 2]));
    assert!(matches!(bad_metrics.validate(), Err(Error::Metadata(_))));
    let mut bad_extra = world_meta(FileKind::Weights);
    bad_extra.extra.insert("folo.classes".into(), "[\"a\"]".into());
    assert!(matches!(bad_extra.validate(), Err(Error::Metadata(_))));

    // ModelFile::from_bytes fails fast on `folo.task = "world"` even when the custom config is broken.
    let mut malformed_world = Vec::new();
    let bad_meta = BTreeMap::from([
        ("folo.format".into(), "1".into()),
        ("folo.task".into(), "world".into()),
        ("folo.kind".into(), "weights".into()),
    ]);
    let w = Tensor::zeros([1]);
    safetensors::write(&mut malformed_world, Some(&bad_meta), &[("w".into(), w)]).unwrap();
    let err = ModelFile::from_bytes(malformed_world).err().unwrap().to_string();
    assert!(err.contains("world") && err.contains("FoloFile"), "expected fail-fast task error, got: {err}");

    // Pin exact v1 detection metadata keys & config JSON for both `folo` (v1) and `folo2` (v2).
    for (cfg, expected_arch, expected_cfg) in [
        (
            ModelConfig::new("n", 3).unwrap(),
            "folo-n",
            r#"{"family":"folo","spec":1,"scale":"n","depth":0.5,"width":0.25,"max_channels":1024,"num_classes":3,"in_channels":3,"strides":[8,16,32],"reg_max":16,"head":"o2m","bn_eps":0.001,"bn_momentum":0.03}"#,
        ),
        (
            ModelConfig::new_v2("n", 3).unwrap(),
            "folo2-n",
            r#"{"family":"folo2","spec":3,"scale":"n","depth":1.0,"width":0.25,"max_channels":768,"num_classes":3,"in_channels":3,"strides":[8,16,32],"reg_max":16,"head":"o2m","bn_eps":0.001,"bn_momentum":0.03,"iou_head":false,"spd_stem":true,"plus":false,"fullpad":true,"mal_bias_prior":false}"#,
        ),
    ] {
        let mut md = Metadata::new(FileKind::Weights, cfg, classes(3), 64).unwrap();
        md.version = Some("0.1.0".into());
        let map = md.to_map();
        let keys: Vec<&str> = map.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            vec![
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
        assert_eq!(map["folo.arch"], expected_arch);
        assert_eq!(map["folo.config"], expected_cfg);
    }
}
