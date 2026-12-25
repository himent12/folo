//! Checkpoint save, layout, contracts, bit-exact resume, and mismatch validation.

use std::collections::BTreeMap;
use std::path::Path;

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_nn::io::*;
use folo_nn::optim::*;
use folo_nn::*;
use serde_json::Value;

use crate::{
    assert_optim_err, assert_snapshots_eq, bits, classes, meta, net, parse_independently, patch_optim,
    rewrite, state_bits, tmp,
};

pub(crate) struct Run {
    pub(crate) model: Sequential,
    pub(crate) opt: Box<dyn Optimizer>,
    pub(crate) sched: LrSchedule,
    pub(crate) ema: ModelEma<Sequential>,
    pub(crate) acc: GradAccumulator,
    pub(crate) rng: RngState,
}

pub(crate) fn boosted_groups(model: &dyn Module) -> Vec<ParamGroup> {
    let sg = StandardGroups::from_module(model);
    let last = sg.decay.last().unwrap().0.rsplit_once('.').unwrap().0.to_string() + ".";
    sg.into_boosted_groups(0.01, 0.9, 5e-4, |n| n.starts_with(&last), 3.0)
}

pub(crate) fn default_sched() -> LrSchedule {
    let mut c = LrSchedule::new(DecayKind::Cosine, 2, 5, 0.01, 0.0, 0.1, 0.8).unwrap().contract().clone();
    c.warmup_iters = 4;
    LrSchedule::from_contract(c).unwrap()
}

pub(crate) fn new_run(kind: OptimKind, seed: u64) -> Run {
    new_run_with(kind, seed, MuSgdWeights::default())
}

pub(crate) fn new_run_with(kind: OptimKind, seed: u64, weights: MuSgdWeights) -> Run {
    let model = net(3, &mut Rng::seed(seed));
    let ema = ModelEma::new(net(3, &mut Rng::seed(seed + 100)), &model).unwrap();
    let opt: Box<dyn Optimizer> = match kind {
        OptimKind::Sgd => {
            Box::new(Sgd::new(StandardGroups::from_module(&model).into_groups(0.01, 0.9, 5e-4)).unwrap())
        }
        OptimKind::AdamW => {
            Box::new(AdamW::new(StandardGroups::from_module(&model).into_groups(0.01, 0.9, 5e-4)).unwrap())
        }
        OptimKind::MuSgd => Box::new(MuSgd::with_weights(boosted_groups(&model), weights).unwrap()),
    };
    let acc = GradAccumulator::new(&model.parameters());
    let rng = RngState { seed, streams: [("data".to_string(), Rng::seed(seed ^ 0xda7a))].into() };
    Run { model, opt, sched: default_sched(), ema, acc, rng }
}

pub(crate) fn train_steps(r: &mut Run, n: usize) {
    for _ in 0..n {
        let data = r.rng.streams.get_mut("data").unwrap();
        for _ in 0..2 {
            let x = Tensor::randn([2, 3, 8, 8], 0.0, 1.0, data);
            let loss = r.model.forward(&x).unwrap().square().unwrap().mean_all().unwrap();
            r.acc.add(&loss.backward().unwrap()).unwrap();
        }
        r.sched.apply(r.opt.as_mut());
        r.acc.clip_grad_norm(10.0).unwrap();
        r.opt.step(&r.acc).unwrap();
        r.ema.update(&r.model).unwrap();
        r.sched.advance();
        r.acc.zero();
    }
}

pub(crate) fn with_parts<T>(r: &Run, f: impl FnOnce(&CheckpointParts<'_>) -> T) -> T {
    let train = serde_json::json!({ "epochs": 2, "batch": 2 });
    f(&CheckpointParts {
        model: &r.model,
        ema: Some(&r.ema),
        optimizer: r.opt.as_ref(),
        schedule: &r.sched,
        rng: &r.rng,
        epoch: 1,
        best: BestState { epoch: 0, fitness: Some(0.25) },
        train_config: &train,
    })
}

pub(crate) fn save(r: &Run, path: &Path) {
    with_parts(r, |p| save_checkpoint(path, &meta(FileKind::Checkpoint, 3), p).unwrap());
}

pub(crate) fn snapshot(r: &Run) -> Vec<(String, Vec<u32>)> {
    let mut s = state_bits(&r.model);
    s.extend(state_bits(r.ema.module()).into_iter().map(|(n, b)| (format!("ema.{n}"), b)));
    s.extend(r.opt.state_tensors().unwrap().into_iter().map(|(n, t)| (n, bits(&t))));
    s
}

pub(crate) fn resume_run(f: ModelFile, r: &mut Run) -> Resumed {
    let res = f.resume(&r.model, r.opt.as_mut(), Some(&mut r.ema), Some(classes(3))).unwrap();
    (r.sched, r.rng) = (res.schedule.clone(), res.rng.clone());
    drop(f);
    res
}

pub(crate) fn assert_resume_exact(
    src: &mut Run,
    dst: &mut Run,
    path: &Path,
    label: &str,
    check_open: impl FnOnce(&ModelFile),
    check_resumed: impl FnOnce(&Run, &Resumed),
) -> (FileContents, Vec<(String, Vec<u32>)>) {
    train_steps(src, 3);
    save(src, path);
    let contents = with_parts(src, |p| checkpoint_contents(&meta(FileKind::Checkpoint, 3), p).unwrap());
    train_steps(src, 3);
    let want = snapshot(src);
    let f = ModelFile::open(path).unwrap();
    check_open(&f);
    let res = resume_run(f, dst);
    check_resumed(dst, &res);
    train_steps(dst, 3);
    assert_snapshots_eq(&snapshot(dst), &want, label);
    (contents, want)
}

#[test]
fn checkpoint_resume_and_scaled_ema_are_bit_identical() {
    for kind in [OptimKind::Sgd, OptimKind::AdamW, OptimKind::MuSgd] {
        let (mut a, mut b) = (new_run(kind, 10), new_run(kind, 77));
        let path = tmp(&format!("resume-{}.folo", kind.as_str()));
        assert_resume_exact(
            &mut a,
            &mut b,
            &path,
            kind.as_str(),
            |f| {
                let ck = f.checkpoint().unwrap();
                assert_eq!(
                    (ck.epoch, ck.best.epoch, ck.best.fitness, ck.optim.step, ck.sched.step, ck.ema_updates),
                    (1, 0, Some(0.25), 3, 3, Some(3))
                );
            },
            |_, res| assert!(res.report.missing.is_empty() && res.train_config["batch"] == 2),
        );
        assert_eq!((b.opt.step_count(), b.ema.updates()), (6, 6));
    }

    let (decay, tau) = ema_for_run(44, 0.25);
    assert_eq!((decay, tau), (1.0 - 1.0 / 11.0, 2.2));
    let mut a = new_run(OptimKind::Sgd, 10);
    a.ema = ModelEma::with_params(net(3, &mut Rng::seed(110)), &a.model, decay, tau).unwrap();
    train_steps(&mut a, 3);
    let path = tmp("resume-scaled-ema.folo");
    save(&a, &path);
    let mut b = new_run(OptimKind::Sgd, 77);
    resume_run(ModelFile::open(&path).unwrap(), &mut b);
    let (live, got) = (a.ema.contract(), b.ema.contract());
    assert_eq!((got.decay.to_bits(), got.tau.to_bits()), (live.decay.to_bits(), live.tau.to_bits()));

    for steps in (1..=64).chain((100..=40_000).step_by(397)).chain([39_999, 40_000]) {
        let (d, t) = ema_for_run(steps, 0.25);
        let back: EmaContract = serde_json::from_str(
            &serde_json::to_string(&EmaContract { decay: d, tau: t, power: None }).unwrap(),
        )
        .unwrap();
        assert_eq!((back.decay.to_bits(), back.tau.to_bits()), (d.to_bits(), t.to_bits()));
    }
    let p_c = EmaContract { decay: EMA_DECAY, tau: EMA_TAU, power: Some(EmaPowerConfig::new(12.0)) };
    assert_eq!(serde_json::from_str::<EmaContract>(&serde_json::to_string(&p_c).unwrap()).unwrap(), p_c);
    assert!(serde_json::from_str::<EmaContract>(r#"{"decay":0.99,"tau":1e400}"#).is_err());
}

#[test]
fn checkpoint_layout_and_contracts() {
    let mut r = new_run(OptimKind::Sgd, 1);
    train_steps(&mut r, 2);
    let path = tmp("layout.folo");
    save(&r, &path);
    let p = parse_independently(&std::fs::read(&path).unwrap());
    let entries: Vec<(&String, &Value)> = p.header.iter().filter(|(k, _)| *k != "__metadata__").collect();
    let names: Vec<&str> = entries.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(&names[..3], ["ema.__updates", "optim.__step", "sched.__step"]);
    assert!(
        entries[..3].iter().all(|(_, e)| e["dtype"] == "I64" && e["shape"].as_array().unwrap().is_empty())
    );
    let mut sorted = names[3..].to_vec();
    sorted.sort();
    assert_eq!(&names[3..], sorted.as_slice());

    let md = p.header["__metadata__"].as_object().unwrap();
    let j = |k: &str| serde_json::from_str::<Value>(md[k].as_str().unwrap()).unwrap();
    assert_eq!((&md["folo.kind"], &md["folo.epoch"]), (&Value::from("checkpoint"), &Value::from("1")));
    let (optim, sched, ema, rng) = (j("folo.optim"), j("folo.sched"), j("folo.ema"), j("folo.rng"));
    assert_eq!(
        (optim["type"].as_str(), optim["step"].as_u64(), optim["groups"][0]["nesterov"].as_bool()),
        (Some("sgd"), Some(2), Some(true))
    );
    assert_eq!(
        optim["groups"].as_array().unwrap().iter().map(|g| g["name"].as_str().unwrap()).collect::<Vec<_>>(),
        ["decay", "bn", "bias"]
    );
    assert_eq!(
        (sched["type"].as_str(), sched["unit"].as_str(), sched["step"].as_u64()),
        (Some("cosine"), Some("iteration"), Some(2))
    );
    assert_eq!((ema["decay"].as_f64(), ema["tau"].as_f64()), (Some(0.9999), Some(2000.0)));
    assert_eq!(
        (rng["algo"].as_str(), rng["streams"]["data"].as_str().unwrap().len()),
        (Some("xoshiro256pp"), 64)
    );
    assert_eq!(j("folo.best"), serde_json::json!({ "epoch": 0, "fitness": 0.25 }));
    assert_eq!(
        names.iter().filter(|n| n.starts_with("ema.") && !n.starts_with("ema.__")).count(),
        r.model.named_tensors().len()
    );
    assert_eq!(
        names.iter().filter(|n| n.ends_with(".momentum_buffer")).count(),
        r.model.named_parameters().len()
    );

    let f = ModelFile::open(&path).unwrap();
    let m = net(3, &mut Rng::seed(50));
    assert_eq!(
        (f.load_for_inference(&m).unwrap().source, state_bits(&m)),
        (Source::Ema, state_bits(r.ema.module()))
    );
    assert_eq!(
        (f.load(&m, &LoadOptions::strict(Purpose::Training)).unwrap().source, state_bits(&m)),
        (Source::Model, state_bits(&r.model))
    );
}

#[test]
fn invalid_checkpoints_and_resume_mismatches() {
    let mut r = new_run(OptimKind::Sgd, 2);
    train_steps(&mut r, 1);
    let (map, tensors) = with_parts(&r, |p| checkpoint_contents(&meta(FileKind::Checkpoint, 3), p).unwrap());
    let err = |m: &BTreeMap<String, String>, t: &[(String, Tensor)]| {
        rewrite(m, t).err().expect("rejected").to_string()
    };

    let partial: Vec<_> =
        tensors.iter().filter(|(n, _)| n != "ema.backbone.stem.bn.running_var").cloned().collect();
    assert!(err(&map, &partial).contains("cover the model"));

    let mut bad = tensors.clone();
    let i = bad.iter().position(|(n, _)| n == "sched.__step").unwrap();
    bad[i].1 = Tensor::from_vec(vec![5i64], folo_core::Shape::scalar()).unwrap();
    assert!(err(&map, &bad).contains("disagree"));

    let nostate: Vec<_> =
        tensors.iter().filter(|(n, _)| !n.ends_with("out.weight.momentum_buffer")).cloned().collect();
    let mut b = new_run(OptimKind::Sgd, 3);
    let e = rewrite(&map, &nostate)
        .unwrap()
        .resume(&b.model, b.opt.as_mut(), Some(&mut b.ema), None)
        .unwrap_err()
        .to_string();
    assert!(e.contains("head.cls.p3.out.weight.momentum_buffer") && e.contains("missing"));

    for (k, v, needle) in [
        ("folo.kind", "weights", "only the model namespace"),
        ("folo.format", "2", "not supported"),
        (
            "folo.ema",
            r#"{"decay":0.9999,"tau":2000.0,"power":{"gamma_0":-1.0,"rho":0.25,"lf_min":0.01,"t_0":0.0}}"#,
            "folo.ema",
        ),
        (
            "folo.ema",
            r#"{"decay":0.9999,"tau":2000.0,"power":{"gamma_0":6.94,"rho":0.25,"lf_min":0.0,"t_0":0.0}}"#,
            "folo.ema",
        ),
        (
            "folo.ema",
            r#"{"decay":0.9999,"tau":2000.0,"power":{"gamma_0":6.94,"rho":0.25,"lf_min":0.01,"t_0":-5.0}}"#,
            "folo.ema",
        ),
    ] {
        let mut m = map.clone();
        m.insert(k.into(), v.into());
        assert!(err(&m, &tensors).contains(needle), "{k}={v}");
    }

    let f = rewrite(&map, &tensors).unwrap();
    let (mut c, mut d, mut e2) =
        (new_run(OptimKind::AdamW, 4), new_run(OptimKind::Sgd, 5), new_run(OptimKind::Sgd, 6));
    let em = f.resume(&c.model, c.opt.as_mut(), Some(&mut c.ema), None).unwrap_err().to_string();
    assert!(em.contains("sgd") && em.contains("adamw"));
    assert!(f.resume(&d.model, d.opt.as_mut(), None, None).is_err());

    let mut groups: Vec<ParamGroup> = e2.opt.groups().to_vec();
    let moved = groups[2].params.pop().unwrap();
    groups[0].params.push(moved);
    e2.opt = Box::new(Sgd::new(groups).unwrap());
    assert!(
        f.resume(&e2.model, e2.opt.as_mut(), Some(&mut e2.ema), None)
            .unwrap_err()
            .to_string()
            .contains("parameter set")
    );

    assert_optim_err(
        &map,
        &tensors,
        |o| o["param_steps"] = serde_json::json!({ "backbone.stem.conv.weight": 0 }),
        "param_steps",
    );

    let mut ar = new_run(OptimKind::AdamW, 12);
    train_steps(&mut ar, 2);
    let (amap, atensors) =
        with_parts(&ar, |p| checkpoint_contents(&meta(FileKind::Checkpoint, 3), p).unwrap());
    assert_optim_err(
        &amap,
        &atensors,
        |o| o["param_steps"] = serde_json::json!({ "not.a.param": 0 }),
        "param_steps",
    );
    assert_optim_err(
        &amap,
        &atensors,
        |o| o["param_steps"] = serde_json::json!({ "backbone.stem.conv.weight": 99 }),
        "exceeds optimizer step",
    );
    let opened = patch_optim(&amap, &atensors, |o| {
        o["param_steps"] = serde_json::json!({ "backbone.stem.conv.weight": 0 })
    })
    .unwrap();
    assert_eq!(opened.checkpoint().unwrap().optim.param_steps.get("backbone.stem.conv.weight"), Some(&0));
}

struct FakeAdapters(Conv2d);

impl Module for FakeAdapters {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("distill_adapter.cwd.p3", &self.0);
    }
}

#[test]
fn distill_adapters_checkpoint_resume_and_export_exclusion() {
    let make_run = |seed: u64, with_adapters: bool| {
        let mut rng = Rng::seed(seed);
        let model = net(3, &mut rng);
        let ema = ModelEma::new(net(3, &mut Rng::seed(seed + 100)), &model).unwrap();
        let adapters = with_adapters.then(|| {
            FakeAdapters(Conv2d::try_new(Conv2dConfig::new(3, 3, 1), &mut Rng::seed(seed ^ 99)).unwrap())
        });
        let mut sg = StandardGroups::from_module(&model);
        if let Some(ad) = &adapters {
            let ag = StandardGroups::from_module(ad);
            sg.decay.extend(ag.decay);
            sg.bn.extend(ag.bn);
            sg.bias.extend(ag.bias);
        }
        let opt = AdamW::new(sg.into_groups(0.01, 0.9, 5e-4)).unwrap();
        let mut params = model.parameters();
        if let Some(ad) = &adapters {
            params.extend(ad.parameters());
        }
        let acc = GradAccumulator::new(&params);
        let rng_state = RngState { seed, streams: [("data".to_string(), Rng::seed(seed ^ 0xda7a))].into() };
        (model, adapters, opt, default_sched(), ema, acc, rng_state)
    };
    let step = |model: &Sequential,
                adapters: Option<&FakeAdapters>,
                opt: &mut AdamW,
                sched: &mut LrSchedule,
                ema: &mut ModelEma<Sequential>,
                acc: &mut GradAccumulator,
                rng: &mut RngState,
                n: usize| {
        for _ in 0..n {
            let data = rng.streams.get_mut("data").unwrap();
            let x = Tensor::randn([2, 3, 8, 8], 0.0, 1.0, data);
            let mut loss = model.forward(&x).unwrap().square().unwrap().mean_all().unwrap();
            if let Some(ad) = adapters {
                let al = ad.0.forward(&x).unwrap().square().unwrap().mean_all().unwrap();
                loss = loss.add(&al).unwrap();
            }
            acc.add(&loss.backward().unwrap()).unwrap();
            sched.apply(opt);
            opt.step(acc).unwrap();
            ema.update(model).unwrap();
            sched.advance();
            acc.zero();
        }
    };
    let snap =
        |model: &Sequential, adapters: Option<&FakeAdapters>, opt: &AdamW, ema: &ModelEma<Sequential>| {
            let mut s = state_bits(model);
            if let Some(ad) = adapters {
                s.extend(state_bits(ad));
            }
            s.extend(state_bits(ema.module()).into_iter().map(|(n, b)| (format!("ema.{n}"), b)));
            s.extend(opt.state_tensors().unwrap().into_iter().map(|(n, t)| (n, bits(&t))));
            s
        };

    let (m1, a1, mut o1, mut s1, mut e1, mut acc1, mut r1) = make_run(11, true);
    step(&m1, a1.as_ref(), &mut o1, &mut s1, &mut e1, &mut acc1, &mut r1, 2);
    let train_json = serde_json::json!({ "epochs": 2, "batch": 2 });
    let parts = CheckpointParts {
        model: &m1,
        ema: Some(&e1),
        optimizer: &o1,
        schedule: &s1,
        rng: &r1,
        epoch: 1,
        best: BestState { epoch: 0, fitness: Some(0.25) },
        train_config: &train_json,
    };
    let (map, tensors) = checkpoint_contents_with_adapters(
        &meta(FileKind::Checkpoint, 3),
        &parts,
        a1.as_ref().map(|a| a as &dyn Module),
    )
    .unwrap();
    let ckpt_path = tmp("distill-adapter-ckpt.folo");
    safetensors::write_file(&ckpt_path, Some(&map), &tensors).unwrap();

    // Checkpoint holds distill_adapter.* and optim.distill_adapter.*, never ema.distill_adapter.*.
    let file = ModelFile::open(&ckpt_path).unwrap();
    let names: Vec<&str> = file.tensor_infos().iter().map(|i| i.name.as_str()).collect();
    assert!(names.contains(&"distill_adapter.cwd.p3.weight"));
    assert!(names.contains(&"distill_adapter.cwd.p3.bias"));
    assert!(names.contains(&"optim.distill_adapter.cwd.p3.weight.exp_avg"));
    assert!(!names.iter().any(|n| n.starts_with("ema.distill_adapter.")));

    // Exported inference weights contain ZERO distill_adapter.* tensors.
    let exported = tmp("distill-adapter-export.folo");
    file.export(&exported, FloatDType::F32).unwrap();
    let ef = ModelFile::open(&exported).unwrap();
    assert!(!ef.tensor_infos().iter().any(|i| i.name.starts_with("distill_adapter.")));

    // FileKind::Weights rejects distill_adapter.* tensors.
    let mut bad_w = map.clone();
    bad_w.insert("folo.kind".into(), "weights".into());
    let adapter_only: Vec<_> = tensors
        .iter()
        .filter(|(n, _)| !n.starts_with("ema.") && !n.starts_with("optim.") && !n.starts_with("sched."))
        .cloned()
        .collect();
    assert!(rewrite(&bad_w, &adapter_only).is_err());

    // Strict bit-exact resume restores model, adapters, EMA, and optimizer identically.
    step(&m1, a1.as_ref(), &mut o1, &mut s1, &mut e1, &mut acc1, &mut r1, 2);
    let want = snap(&m1, a1.as_ref(), &o1, &e1);
    let (m2, a2, mut o2, _, mut e2, mut acc2, _) = make_run(77, true);
    let res = file
        .resume_with_distill_adapters(
            &m2,
            a2.as_ref().map(|a| a as &dyn Module),
            &mut o2,
            Some(&mut e2),
            Some(classes(3)),
            false,
        )
        .unwrap();
    let (mut s2, mut r2) = (res.schedule, res.rng);
    step(&m2, a2.as_ref(), &mut o2, &mut s2, &mut e2, &mut acc2, &mut r2, 2);
    assert_snapshots_eq(&snap(&m2, a2.as_ref(), &o2, &e2), &want, "distill adapter strict resume");

    // Without allow_adapter_change, dropping adapters on resume fails; with allow_adapter_change=true it succeeds.
    let (m3, _, mut o3, _, mut e3, _, _) = make_run(88, false);
    assert!(
        file.resume_with_distill_adapters(&m3, None, &mut o3, Some(&mut e3), Some(classes(3)), false)
            .is_err()
    );
    file.resume_with_distill_adapters(&m3, None, &mut o3, Some(&mut e3), Some(classes(3)), true).unwrap();
}

#[test]
fn musgd_distill_adapters_checkpoint_resume_strict_and_change() {
    let make_musgd = |seed: u64, with_adapters: bool, momentum: f64, normuon: bool| {
        let model = net(3, &mut Rng::seed(seed));
        let ema = ModelEma::new(net(3, &mut Rng::seed(seed + 100)), &model).unwrap();
        let adapters = with_adapters.then(|| {
            FakeAdapters(Conv2d::try_new(Conv2dConfig::new(3, 3, 1), &mut Rng::seed(seed ^ 99)).unwrap())
        });
        let mut sg = StandardGroups::from_module(&model);
        if let Some(ad) = &adapters {
            let ag = StandardGroups::from_module(ad);
            sg.decay.extend(ag.decay);
            sg.bn.extend(ag.bn);
            sg.bias.extend(ag.bias);
            sg.depthwise.extend(ag.depthwise);
        }
        let mut opt = MuSgd::new(sg.into_groups(0.01, momentum, 5e-4)).unwrap();
        if normuon {
            opt = opt.with_normuon(0.95).unwrap();
        }
        let mut params = model.parameters();
        if let Some(ad) = &adapters {
            params.extend(ad.parameters());
        }
        let acc = GradAccumulator::new(&params);
        let rng = RngState { seed, streams: [("data".to_string(), Rng::seed(seed ^ 0xda7a))].into() };
        (model, adapters, opt, default_sched(), ema, acc, rng)
    };
    let step = |model: &Sequential,
                adapters: Option<&FakeAdapters>,
                opt: &mut MuSgd,
                sched: &mut LrSchedule,
                ema: &mut ModelEma<Sequential>,
                acc: &mut GradAccumulator,
                rng: &mut RngState,
                n: usize| {
        for _ in 0..n {
            let data = rng.streams.get_mut("data").unwrap();
            let x = Tensor::randn([2, 3, 8, 8], 0.0, 1.0, data);
            let mut loss = model.forward(&x).unwrap().square().unwrap().mean_all().unwrap();
            if let Some(ad) = adapters {
                let al = ad.0.forward(&x).unwrap().square().unwrap().mean_all().unwrap();
                loss = loss.add(&al).unwrap();
            }
            acc.add(&loss.backward().unwrap()).unwrap();
            sched.apply(opt);
            opt.step(acc).unwrap();
            ema.update(model).unwrap();
            sched.advance();
            acc.zero();
        }
    };
    let snap =
        |model: &Sequential, adapters: Option<&FakeAdapters>, opt: &MuSgd, ema: &ModelEma<Sequential>| {
            let mut s = state_bits(model);
            if let Some(ad) = adapters {
                s.extend(state_bits(ad));
            }
            s.extend(state_bits(ema.module()).into_iter().map(|(n, b)| (format!("ema.{n}"), b)));
            s.extend(opt.state_tensors().unwrap().into_iter().map(|(n, t)| (n, bits(&t))));
            s
        };
    let save_ckpt = |path: &Path,
                     model: &Sequential,
                     adapters: Option<&FakeAdapters>,
                     opt: &MuSgd,
                     sched: &LrSchedule,
                     ema: &ModelEma<Sequential>,
                     rng: &RngState| {
        let train_json = serde_json::json!({ "epochs": 2, "batch": 2 });
        let parts = CheckpointParts {
            model,
            ema: Some(ema),
            optimizer: opt,
            schedule: sched,
            rng,
            epoch: 1,
            best: BestState { epoch: 0, fitness: Some(0.25) },
            train_config: &train_json,
        };
        let (map, tensors) = checkpoint_contents_with_adapters(
            &meta(FileKind::Checkpoint, 3),
            &parts,
            adapters.map(|a| a as &dyn Module),
        )
        .unwrap();
        safetensors::write_file(path, Some(&map), &tensors).unwrap();
    };

    // 1. Strict bit-exact resume with MuSGD + NorMuon + DistillAdapters.
    let (m1, a1, mut o1, mut s1, mut e1, mut acc1, mut r1) = make_musgd(21, true, 0.9, true);
    step(&m1, a1.as_ref(), &mut o1, &mut s1, &mut e1, &mut acc1, &mut r1, 2);
    let ckpt_ad = tmp("musgd-distill-adapter-ckpt.folo");
    save_ckpt(&ckpt_ad, &m1, a1.as_ref(), &o1, &s1, &e1, &r1);

    let f_ad = ModelFile::open(&ckpt_ad).unwrap();
    let names: Vec<&str> = f_ad.tensor_infos().iter().map(|i| i.name.as_str()).collect();
    assert!(names.contains(&"distill_adapter.cwd.p3.weight"));
    assert!(names.contains(&"optim.distill_adapter.cwd.p3.weight.momentum_buffer"));
    assert!(names.contains(&"optim.distill_adapter.cwd.p3.weight.muon_buffer"));
    assert!(names.contains(&"optim.distill_adapter.cwd.p3.weight.normuon_v"));
    assert!(names.contains(&"optim.distill_adapter.cwd.p3.bias.momentum_buffer"));
    assert!(!names.iter().any(|n| n.starts_with("ema.distill_adapter.")));

    step(&m1, a1.as_ref(), &mut o1, &mut s1, &mut e1, &mut acc1, &mut r1, 2);
    let want = snap(&m1, a1.as_ref(), &o1, &e1);
    let (m2, a2, mut o2, _, mut e2, mut acc2, _) = make_musgd(77, true, 0.9, true);
    let res = f_ad
        .resume_with_distill_adapters(
            &m2,
            a2.as_ref().map(|a| a as &dyn Module),
            &mut o2,
            Some(&mut e2),
            Some(classes(3)),
            false,
        )
        .unwrap();
    let (mut s2, mut r2) = (res.schedule, res.rng);
    step(&m2, a2.as_ref(), &mut o2, &mut s2, &mut e2, &mut acc2, &mut r2, 2);
    assert_snapshots_eq(&snap(&m2, a2.as_ref(), &o2, &e2), &want, "musgd distill adapter strict resume");

    // 2. Dropping adapters on resume with allow_adapter_change = true.
    let (m_drop, _, mut o_drop, _, mut e_drop, mut acc_drop, _) = make_musgd(88, false, 0.9, true);
    assert!(
        f_ad.resume_with_distill_adapters(
            &m_drop,
            None,
            &mut o_drop,
            Some(&mut e_drop),
            Some(classes(3)),
            false
        )
        .is_err()
    );
    let r_drop = f_ad
        .resume_with_distill_adapters(&m_drop, None, &mut o_drop, Some(&mut e_drop), Some(classes(3)), true)
        .unwrap();
    let (mut s_drop, mut rng_drop) = (r_drop.schedule, r_drop.rng);
    step(&m_drop, None, &mut o_drop, &mut s_drop, &mut e_drop, &mut acc_drop, &mut rng_drop, 1);

    // 3. Adding adapters onto a non-adapter MuSGD+NorMuon checkpoint (both momentum > 0 and momentum == 0).
    for (tag, mom) in [("mom", 0.9), ("zero-mom", 0.0)] {
        let (mp, _, mut op, mut sp, mut ep, mut accp, mut rp) = make_musgd(33, false, mom, true);
        step(&mp, None, &mut op, &mut sp, &mut ep, &mut accp, &mut rp, 2);
        let p = tmp(&format!("musgd-plain-{tag}.folo"));
        save_ckpt(&p, &mp, None, &op, &sp, &ep, &rp);
        let fp = ModelFile::open(&p).unwrap();

        let (ma, aa, mut oa, _, mut ea, mut acca, _) = make_musgd(99, true, mom, true);
        assert!(
            fp.resume_with_distill_adapters(
                &ma,
                aa.as_ref().map(|a| a as &dyn Module),
                &mut oa,
                Some(&mut ea),
                Some(classes(3)),
                false,
            )
            .is_err()
        );
        let ra = fp
            .resume_with_distill_adapters(
                &ma,
                aa.as_ref().map(|a| a as &dyn Module),
                &mut oa,
                Some(&mut ea),
                Some(classes(3)),
                true,
            )
            .unwrap();
        let (mut sa, mut rnga) = (ra.schedule, ra.rng);
        step(&ma, aa.as_ref(), &mut oa, &mut sa, &mut ea, &mut acca, &mut rnga, 2);
    }
}

struct FakeAuxHead(folo_nn::ConvBnAct);
impl Module for FakeAuxHead {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("aux_head.box.p3.conv0", &self.0);
    }
}

#[test]
fn aux_head_namespace_checkpoint_resume_and_weights_rejection() {
    use folo_nn::io::{checkpoint_contents_with_extras, save_weights};

    let make = |seed: u64| {
        let model = net(3, &mut Rng::seed(seed));
        let ema = ModelEma::new(net(3, &mut Rng::seed(seed + 100)), &model).unwrap();
        let aux = FakeAuxHead(folo_nn::ConvBnAct::new(
            3,
            3,
            3,
            1,
            1,
            folo_nn::Activation::Silu,
            &mut Rng::seed(seed ^ 0x55),
        ));
        let mut sg = StandardGroups::from_module(&model);
        let ag = StandardGroups::from_module(&aux);
        sg.decay.extend(ag.decay);
        sg.bn.extend(ag.bn);
        sg.bias.extend(ag.bias);
        sg.depthwise.extend(ag.depthwise);
        let opt = MuSgd::new(sg.into_groups(0.01, 0.9, 5e-4)).unwrap().with_normuon(0.95).unwrap();
        let mut params = model.parameters();
        params.extend(aux.parameters());
        let acc = GradAccumulator::new(&params);
        let rng = RngState { seed, streams: [("data".to_string(), Rng::seed(seed ^ 0xda7a))].into() };
        (model, aux, opt, default_sched(), ema, acc, rng)
    };
    let step = |model: &Sequential,
                aux: &FakeAuxHead,
                opt: &mut MuSgd,
                sched: &mut LrSchedule,
                ema: &mut ModelEma<Sequential>,
                acc: &mut GradAccumulator,
                rng: &mut RngState,
                n: usize| {
        for _ in 0..n {
            let x = Tensor::randn([2, 3, 8, 8], 0.0, 1.0, rng.streams.get_mut("data").unwrap());
            let loss = model
                .forward(&x)
                .unwrap()
                .square()
                .unwrap()
                .mean_all()
                .unwrap()
                .add(&aux.0.forward(&x).unwrap().square().unwrap().mean_all().unwrap())
                .unwrap();
            acc.add(&loss.backward().unwrap()).unwrap();
            sched.apply(opt);
            opt.step(acc).unwrap();
            ema.update(model).unwrap();
            sched.advance();
            acc.zero();
        }
    };
    let snap = |model: &Sequential, aux: &FakeAuxHead, opt: &MuSgd, ema: &ModelEma<Sequential>| {
        let mut s = state_bits(model);
        s.extend(state_bits(aux));
        s.extend(state_bits(ema.module()).into_iter().map(|(n, b)| (format!("ema.{n}"), b)));
        s.extend(opt.state_tensors().unwrap().into_iter().map(|(n, t)| (n, bits(&t))));
        s
    };

    let (m1, a1, mut o1, mut s1, mut e1, mut acc1, mut r1) = make(17);
    step(&m1, &a1, &mut o1, &mut s1, &mut e1, &mut acc1, &mut r1, 2);

    let ckpt = tmp("aux-head-ckpt.folo");
    let train_json = serde_json::json!({ "epochs": 2, "batch": 2 });
    let parts = CheckpointParts {
        model: &m1,
        ema: Some(&e1),
        optimizer: &o1,
        schedule: &s1,
        rng: &r1,
        epoch: 1,
        best: BestState { epoch: 0, fitness: Some(0.25) },
        train_config: &train_json,
    };
    let (map, tensors) =
        checkpoint_contents_with_extras(&meta(FileKind::Checkpoint, 3), &parts, None, Some(&a1)).unwrap();
    safetensors::write_file(&ckpt, Some(&map), &tensors).unwrap();

    let f = ModelFile::open(&ckpt).unwrap();
    let names: Vec<&str> = f.tensor_infos().iter().map(|i| i.name.as_str()).collect();
    assert!(names.contains(&"aux_head.box.p3.conv0.conv.weight"));
    assert!(names.contains(&"aux_head.box.p3.conv0.bn.running_mean"));
    assert!(names.contains(&"aux_head.box.p3.conv0.bn.running_var"));
    assert!(names.contains(&"optim.aux_head.box.p3.conv0.conv.weight.muon_buffer"));
    assert!(names.contains(&"optim.aux_head.box.p3.conv0.conv.weight.normuon_v"));
    assert!(!names.iter().any(|n| n.starts_with("ema.aux_head.")));

    // Strict bit-exact resume (including BN running_mean/running_var and MuSGD+NorMuon state).
    step(&m1, &a1, &mut o1, &mut s1, &mut e1, &mut acc1, &mut r1, 2);
    let want = snap(&m1, &a1, &o1, &e1);
    let (m2, a2, mut o2, _, mut e2, mut acc2, _) = make(99);
    assert!(f.resume_with_extras(&m2, None, None, &mut o2, Some(&mut e2), Some(classes(3)), false).is_err());
    let res =
        f.resume_with_extras(&m2, None, Some(&a2), &mut o2, Some(&mut e2), Some(classes(3)), false).unwrap();
    let (mut s2, mut r2) = (res.schedule, res.rng);
    step(&m2, &a2, &mut o2, &mut s2, &mut e2, &mut acc2, &mut r2, 2);
    assert_snapshots_eq(&snap(&m2, &a2, &o2, &e2), &want, "aux_head strict resume");

    // Weights files strictly forbid aux_head.* tensors, and resume_with_extras reports non-checkpoint kind first.
    let clean_weights = tmp("clean-weights.folo");
    save_weights(&clean_weights, &meta(FileKind::Weights, 3), &m1).unwrap();
    let wf = ModelFile::open(&clean_weights).unwrap();
    let err_kind = wf
        .resume_with_extras(&m2, None, Some(&a2), &mut o2, Some(&mut e2), Some(classes(3)), false)
        .unwrap_err()
        .to_string();
    assert!(err_kind.contains("not a checkpoint"), "unexpected error: {err_kind}");

    // Reverse mismatch: a checkpoint saved without aux_head.* rejects resuming with aux_head = Some(...).
    let no_aux_ckpt = tmp("no-aux-ckpt.folo");
    let (m_na, _, mut o_na, mut s_na, mut e_na, _, r_na) = {
        let m = net(3, &mut Rng::seed(31));
        let e = ModelEma::new(net(3, &mut Rng::seed(131)), &m).unwrap();
        let sg = StandardGroups::from_module(&m);
        let o = MuSgd::new(sg.into_groups(0.01, 0.9, 5e-4)).unwrap();
        let s = LrSchedule::new(DecayKind::Linear, 2, 2, 0.01, 0.0, 0.1, 0.8).unwrap();
        (m, (), o, s, e, (), RngState { seed: 31, streams: Default::default() })
    };
    let parts_na = CheckpointParts {
        model: &m_na,
        ema: Some(&e_na),
        optimizer: &o_na,
        schedule: &s_na,
        rng: &r_na,
        epoch: 1,
        best: BestState::default(),
        train_config: &train_json,
    };
    let (map_na, tensors_na) =
        checkpoint_contents_with_extras(&meta(FileKind::Checkpoint, 3), &parts_na, None, None).unwrap();
    safetensors::write_file(&no_aux_ckpt, Some(&map_na), &tensors_na).unwrap();
    let f_na = ModelFile::open(&no_aux_ckpt).unwrap();
    let err_missing = f_na
        .resume_with_extras(&m2, None, Some(&a2), &mut o2, Some(&mut e2), Some(classes(3)), false)
        .unwrap_err()
        .to_string();
    assert!(err_missing.contains("aux_head mismatch on resume") && err_missing.contains("missing"));
    let _ = (&mut o_na, &mut s_na, &mut e_na);

    let bad_weights = tmp("bad-aux-weights.folo");
    assert!(save_weights(&bad_weights, &meta(FileKind::Weights, 3), &a1).is_err());
    let raw_meta = meta(FileKind::Weights, 3).to_map();
    let raw_t: Vec<(String, Tensor)> = a1.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
    safetensors::write_file(&bad_weights, Some(&raw_meta), &raw_t).unwrap();
    assert!(ModelFile::open(&bad_weights).is_err());
}
