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
    r.sched = res.schedule.clone();
    r.rng = res.rng.clone();
    drop(f);
    res
}

/// Train `src` 3 steps, save to `path`, train 3 more, resume `dst` from `path`, train 3 more, and assert bit-exact equality.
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
fn checkpoint_resume_is_bit_identical() {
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
                assert_eq!((ck.epoch, ck.best.epoch, ck.best.fitness), (1, 0, Some(0.25)));
                assert_eq!((ck.optim.step, ck.sched.step, ck.ema_updates), (3, 3, Some(3)));
            },
            |_, res| assert!(res.report.missing.is_empty() && res.train_config["batch"] == 2),
        );
        assert_eq!((b.opt.step_count(), b.ema.updates()), (6, 6));
    }
}

#[test]
fn a_scaled_ema_resumes_with_the_very_contract_it_saved() {
    let (decay, tau) = ema_for_run(44, 0.25);
    assert_eq!((decay, tau), (1.0 - 1.0 / 11.0, 2.2));
    let mut a = new_run(OptimKind::Sgd, 10);
    a.ema = ModelEma::with_params(net(3, &mut Rng::seed(110)), &a.model, decay, tau).unwrap();
    train_steps(&mut a, 3);
    let path = tmp("resume-scaled-ema.folo");
    save(&a, &path);
    let live = a.ema.contract();

    let mut b = new_run(OptimKind::Sgd, 77);
    resume_run(ModelFile::open(&path).unwrap(), &mut b);
    let got = b.ema.contract();
    assert_eq!((got.decay.to_bits(), got.tau.to_bits()), (live.decay.to_bits(), live.tau.to_bits()));

    for steps in 1..=40_000 {
        let (decay, tau) = ema_for_run(steps, 0.25);
        let c = EmaContract { decay, tau, power: None };
        let back: EmaContract = serde_json::from_str(&serde_json::to_string(&c).unwrap()).unwrap();
        assert_eq!((back.decay.to_bits(), back.tau.to_bits()), (decay.to_bits(), tau.to_bits()), "{steps}");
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
    assert_eq!(f.load_for_inference(&m).unwrap().source, Source::Ema);
    assert_eq!(state_bits(&m), state_bits(r.ema.module()));
    assert_eq!(f.load(&m, &LoadOptions::strict(Purpose::Training)).unwrap().source, Source::Model);
    assert_eq!(state_bits(&m), state_bits(&r.model));
}

#[test]
fn invalid_checkpoints_and_resume_mismatches() {
    let mut r = new_run(OptimKind::Sgd, 2);
    train_steps(&mut r, 1);
    let (map, tensors) = with_parts(&r, |p| checkpoint_contents(&meta(FileKind::Checkpoint, 3), p).unwrap());
    assert!(rewrite(&map, &tensors).is_ok());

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
    assert!(e.contains("head.cls.p3.out.weight.momentum_buffer") && e.contains("missing"), "{e}");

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
    let mut c = new_run(OptimKind::AdamW, 4);
    let e = f.resume(&c.model, c.opt.as_mut(), Some(&mut c.ema), None).unwrap_err().to_string();
    assert!(e.contains("sgd") && e.contains("adamw"), "{e}");
    let mut d = new_run(OptimKind::Sgd, 5);
    assert!(f.resume(&d.model, d.opt.as_mut(), None, None).is_err());

    let mut e2 = new_run(OptimKind::Sgd, 6);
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
