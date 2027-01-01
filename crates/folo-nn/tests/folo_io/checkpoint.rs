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

pub(crate) fn build_opt(
    kind: OptimKind,
    model: &dyn Module,
    weights: MuSgdWeights,
    boosted: bool,
) -> Box<dyn Optimizer> {
    match kind {
        OptimKind::Sgd => {
            Box::new(Sgd::new(StandardGroups::from_module(model).into_groups(0.01, 0.9, 5e-4)).unwrap())
        }
        OptimKind::AdamW => {
            Box::new(AdamW::new(StandardGroups::from_module(model).into_groups(0.01, 0.9, 5e-4)).unwrap())
        }
        OptimKind::MuSgd => {
            let gs = if boosted {
                boosted_groups(model)
            } else {
                StandardGroups::from_module(model).into_groups(0.01, 0.9, 5e-4)
            };
            Box::new(MuSgd::with_weights(gs, weights).unwrap())
        }
    }
}

pub(crate) fn new_run_with(kind: OptimKind, seed: u64, weights: MuSgdWeights) -> Run {
    let model = net(3, &mut Rng::seed(seed));
    let ema = ModelEma::new(net(3, &mut Rng::seed(seed + 100)), &model).unwrap();
    let opt = build_opt(kind, &model, weights, true);
    let acc = GradAccumulator::new(&model.parameters());
    let rng = RngState { seed, streams: [("data".to_string(), Rng::seed(seed ^ 0xda7a))].into() };
    Run { model, opt, sched: default_sched(), ema, acc, rng }
}

pub(crate) fn train_steps_shape(r: &mut Run, shape: [usize; 4], micro: usize, n: usize) {
    for _ in 0..n {
        let data = r.rng.streams.get_mut("data").unwrap();
        for _ in 0..micro {
            let x = Tensor::randn(shape, 0.0, 1.0, data);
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

pub(crate) fn train_steps(r: &mut Run, n: usize) {
    train_steps_shape(r, [2, 3, 8, 8], 2, n);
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

        // Saved after the end of a two-step schedule, which is all warmup as in a short omni run.
        let (mut a, mut b) = (new_run(kind, 10), new_run(kind, 77));
        a.sched = LrSchedule::with_warmup_iters(DecayKind::Wsd, 1, 2, 0.05, 2, 0.0, 0.9).unwrap();
        let label = format!("{} past the schedule", kind.as_str());
        assert_resume_exact(&mut a, &mut b, &path, &label, |_| {}, |_, _| {});
        assert_eq!((b.sched.step(), b.sched.total_iters()), (6, 2));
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

struct FakeAuxHead(ConvBnAct);

impl Module for FakeAuxHead {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("aux_head.box.p3.conv0", &self.0);
    }
}

trait ExtraLoss: Module {
    fn extra_loss(&self, x: &Tensor) -> Tensor;
}
impl ExtraLoss for FakeAdapters {
    fn extra_loss(&self, x: &Tensor) -> Tensor {
        self.0.forward(x).unwrap().square().unwrap().mean_all().unwrap()
    }
}
impl ExtraLoss for FakeAuxHead {
    fn extra_loss(&self, x: &Tensor) -> Tensor {
        self.0.forward(x).unwrap().square().unwrap().mean_all().unwrap()
    }
}

struct ExtraRun<E: ExtraLoss> {
    run: Run,
    extra: Option<E>,
}

impl<E: ExtraLoss> ExtraRun<E> {
    fn new(seed: u64, extra: Option<E>, kind: OptimKind, momentum: f64, normuon: bool) -> Self {
        let model = net(3, &mut Rng::seed(seed));
        let ema = ModelEma::new(net(3, &mut Rng::seed(seed + 100)), &model).unwrap();
        let mut sg = StandardGroups::from_module(&model);
        let mut params = model.parameters();
        if let Some(ex) = &extra {
            let eg = StandardGroups::from_module(ex);
            sg.decay.extend(eg.decay);
            sg.bn.extend(eg.bn);
            sg.bias.extend(eg.bias);
            sg.depthwise.extend(eg.depthwise);
            params.extend(ex.parameters());
        }
        let gs = sg.into_groups(0.01, momentum, 5e-4);
        let opt: Box<dyn Optimizer> = match kind {
            OptimKind::AdamW => Box::new(AdamW::new(gs).unwrap()),
            OptimKind::MuSgd => {
                let mut o = MuSgd::new(gs).unwrap();
                if normuon {
                    o = o.with_normuon(0.95).unwrap();
                }
                Box::new(o)
            }
            OptimKind::Sgd => Box::new(Sgd::new(gs).unwrap()),
        };
        let run = Run {
            acc: GradAccumulator::new(&params),
            model,
            opt,
            sched: default_sched(),
            ema,
            rng: RngState { seed, streams: [("data".to_string(), Rng::seed(seed ^ 0xda7a))].into() },
        };
        Self { run, extra }
    }

    fn step(&mut self, n: usize) {
        for _ in 0..n {
            let x = Tensor::randn([2, 3, 8, 8], 0.0, 1.0, self.run.rng.streams.get_mut("data").unwrap());
            let mut loss = self.run.model.forward(&x).unwrap().square().unwrap().mean_all().unwrap();
            if let Some(ex) = &self.extra {
                loss = loss.add(&ex.extra_loss(&x)).unwrap();
            }
            self.run.acc.add(&loss.backward().unwrap()).unwrap();
            self.run.sched.apply(self.run.opt.as_mut());
            self.run.opt.step(&self.run.acc).unwrap();
            self.run.ema.update(&self.run.model).unwrap();
            self.run.sched.advance();
            self.run.acc.zero();
        }
    }

    fn snap(&self) -> Vec<(String, Vec<u32>)> {
        let mut s = state_bits(&self.run.model);
        if let Some(ex) = &self.extra {
            s.extend(state_bits(ex));
        }
        s.extend(state_bits(self.run.ema.module()).into_iter().map(|(n, b)| (format!("ema.{n}"), b)));
        s.extend(self.run.opt.state_tensors().unwrap().into_iter().map(|(n, t)| (n, bits(&t))));
        s
    }

    fn save(&self, path: &Path, is_aux: bool) -> FileContents {
        let extra = self.extra.as_ref().map(|e| e as &dyn Module);
        let contents = with_parts(&self.run, |p| {
            let m = meta(FileKind::Checkpoint, 3);
            if is_aux {
                checkpoint_contents_with_extras(&m, p, None, extra).unwrap()
            } else {
                checkpoint_contents_with_adapters(&m, p, extra).unwrap()
            }
        });
        safetensors::write_file(path, Some(&contents.0), &contents.1).unwrap();
        contents
    }

    fn resume(&mut self, f: &ModelFile, is_aux: bool, allow_change: bool) -> Result<Resumed> {
        let extra = self.extra.as_ref().map(|e| e as &dyn Module);
        let res = if is_aux {
            f.resume_with_extras(
                &self.run.model,
                None,
                extra,
                self.run.opt.as_mut(),
                Some(&mut self.run.ema),
                Some(classes(3)),
                allow_change,
            )?
        } else {
            f.resume_with_distill_adapters(
                &self.run.model,
                extra,
                self.run.opt.as_mut(),
                Some(&mut self.run.ema),
                Some(classes(3)),
                allow_change,
            )?
        };
        (self.run.sched, self.run.rng) = (res.schedule.clone(), res.rng.clone());
        Ok(res)
    }
}

fn mk_adapter(seed: u64) -> FakeAdapters {
    FakeAdapters(Conv2d::try_new(Conv2dConfig::new(3, 3, 1), &mut Rng::seed(seed ^ 99)).unwrap())
}

fn mk_aux(seed: u64) -> FakeAuxHead {
    FakeAuxHead(ConvBnAct::new(3, 3, 3, 1, 1, Activation::Silu, &mut Rng::seed(seed ^ 0x55)))
}

fn check_extra_ckpt_roundtrip<E: ExtraLoss>(
    mk: impl Fn(u64, bool) -> ExtraRun<E>,
    ckpt_name: &str,
    is_aux: bool,
    must_have: &[&str],
    ema_prefix: &str,
    label: &str,
) -> (ExtraRun<E>, FileContents, ModelFile) {
    let mut r1 = mk(11, true);
    r1.step(2);
    let ckpt_path = tmp(ckpt_name);
    let contents = r1.save(&ckpt_path, is_aux);
    let file = ModelFile::open(&ckpt_path).unwrap();
    let names: Vec<&str> = file.tensor_infos().iter().map(|i| i.name.as_str()).collect();
    for &want in must_have {
        assert!(names.contains(&want), "missing {want}");
    }
    assert!(!names.iter().any(|n| n.starts_with(ema_prefix)));
    r1.step(2);
    let mut r2 = mk(77, true);
    if is_aux {
        assert!(
            file.resume_with_extras(
                &r2.run.model,
                None,
                None,
                r2.run.opt.as_mut(),
                Some(&mut r2.run.ema),
                Some(classes(3)),
                false
            )
            .is_err()
        );
    }
    r2.resume(&file, is_aux, false).unwrap();
    r2.step(2);
    assert_snapshots_eq(&r2.snap(), &r1.snap(), label);
    (r1, contents, file)
}

#[test]
fn distill_adapters_checkpoint_resume_and_export_exclusion() {
    let mk = |seed: u64, with_ad: bool| {
        ExtraRun::new(seed, with_ad.then(|| mk_adapter(seed)), OptimKind::AdamW, 0.9, false)
    };
    let (_, (map, tensors), file) = check_extra_ckpt_roundtrip(
        mk,
        "distill-adapter-ckpt.folo",
        false,
        &[
            "distill_adapter.cwd.p3.weight",
            "distill_adapter.cwd.p3.bias",
            "optim.distill_adapter.cwd.p3.weight.exp_avg",
        ],
        "ema.distill_adapter.",
        "distill adapter strict resume",
    );
    let exported = tmp("distill-adapter-export.folo");
    file.export(&exported, FloatDType::F32).unwrap();
    assert!(
        !ModelFile::open(&exported)
            .unwrap()
            .tensor_infos()
            .iter()
            .any(|i| i.name.starts_with("distill_adapter."))
    );

    let mut bad_w = map;
    bad_w.insert("folo.kind".into(), "weights".into());
    let adapter_only: Vec<_> = tensors
        .into_iter()
        .filter(|(n, _)| !n.starts_with("ema.") && !n.starts_with("optim.") && !n.starts_with("sched."))
        .collect();
    assert!(rewrite(&bad_w, &adapter_only).is_err());

    let mut r3 = mk(88, false);
    assert!(r3.resume(&file, false, false).is_err());
    r3.resume(&file, false, true).unwrap();
}

#[test]
fn musgd_distill_adapters_checkpoint_resume_strict_and_change() {
    let mk = |seed: u64, with_ad: bool, mom: f64| {
        ExtraRun::new(seed, with_ad.then(|| mk_adapter(seed)), OptimKind::MuSgd, mom, true)
    };
    let (_, _, f_ad) = check_extra_ckpt_roundtrip(
        |s, a| mk(s + 10, a, 0.9),
        "musgd-distill-adapter-ckpt.folo",
        false,
        &[
            "distill_adapter.cwd.p3.weight",
            "optim.distill_adapter.cwd.p3.weight.momentum_buffer",
            "optim.distill_adapter.cwd.p3.weight.muon_buffer",
            "optim.distill_adapter.cwd.p3.weight.normuon_v",
            "optim.distill_adapter.cwd.p3.bias.momentum_buffer",
        ],
        "ema.distill_adapter.",
        "musgd distill adapter strict resume",
    );
    let mut r_drop = mk(88, false, 0.9);
    assert!(r_drop.resume(&f_ad, false, false).is_err());
    r_drop.resume(&f_ad, false, true).unwrap();
    r_drop.step(1);

    for (tag, mom) in [("mom", 0.9), ("zero-mom", 0.0)] {
        let mut rp = mk(33, false, mom);
        rp.step(2);
        let p = tmp(&format!("musgd-plain-{tag}.folo"));
        rp.save(&p, false);
        let fp = ModelFile::open(&p).unwrap();
        let mut ra = mk(99, true, mom);
        assert!(ra.resume(&fp, false, false).is_err());
        ra.resume(&fp, false, true).unwrap();
        ra.step(2);
    }
}

#[test]
fn aux_head_namespace_checkpoint_resume_and_weights_rejection() {
    let mk = |seed: u64, with_aux: bool| {
        ExtraRun::new(seed, with_aux.then(|| mk_aux(seed)), OptimKind::MuSgd, 0.9, true)
    };
    let (r1, _, _) = check_extra_ckpt_roundtrip(
        |s, a| mk(s + 6, a),
        "aux-head-ckpt.folo",
        true,
        &[
            "aux_head.box.p3.conv0.conv.weight",
            "aux_head.box.p3.conv0.bn.running_mean",
            "aux_head.box.p3.conv0.bn.running_var",
            "optim.aux_head.box.p3.conv0.conv.weight.muon_buffer",
            "optim.aux_head.box.p3.conv0.conv.weight.normuon_v",
        ],
        "ema.aux_head.",
        "aux_head strict resume",
    );
    let mut r2 = mk(99, true);
    let clean_weights = tmp("clean-weights.folo");
    save_weights(&clean_weights, &meta(FileKind::Weights, 3), &r1.run.model).unwrap();
    let err_kind = r2.resume(&ModelFile::open(&clean_weights).unwrap(), true, false).unwrap_err().to_string();
    assert!(err_kind.contains("not a checkpoint"), "unexpected error: {err_kind}");

    let no_aux_ckpt = tmp("no-aux-ckpt.folo");
    mk(31, false).save(&no_aux_ckpt, true);
    let err_missing =
        r2.resume(&ModelFile::open(&no_aux_ckpt).unwrap(), true, false).unwrap_err().to_string();
    assert!(err_missing.contains("aux_head mismatch on resume") && err_missing.contains("missing"));

    let bad_weights = tmp("bad-aux-weights.folo");
    let aux = r1.extra.as_ref().unwrap();
    assert!(save_weights(&bad_weights, &meta(FileKind::Weights, 3), aux).is_err());
    let raw_t: Vec<(String, Tensor)> = aux.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
    safetensors::write_file(&bad_weights, Some(&meta(FileKind::Weights, 3).to_map()), &raw_t).unwrap();
    assert!(ModelFile::open(&bad_weights).is_err());
}
