//! MuSGD checkpoint contracts and bit-exact resume: step weights, Polar-FOLO schedules, and Conv-GeoMuon.

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_nn::io::*;
use folo_nn::optim::*;
use folo_nn::*;

use crate::checkpoint::{
    Run, assert_resume_exact, boosted_groups, default_sched, new_run, new_run_with, resume_run, save,
    snapshot, train_steps, with_parts,
};
use crate::{
    assert_optim_err, assert_snapshots_eq, classes, meta, optim_json, patch_optim, perturb, rewrite, tmp,
};

#[test]
fn musgd_weights_resume_through_the_checkpoint() {
    let w = MuSgdWeights { muon: 0.5, sgd: 0.5 };
    let path = tmp("resume-musgd-weights.folo");
    let ((map, tensors), _) = assert_resume_exact(
        &mut new_run_with(OptimKind::MuSgd, 10, w),
        &mut new_run(OptimKind::MuSgd, 77),
        &path,
        "MuSgdWeights",
        |_| assert_eq!(optim_json(&path)["musgd"], serde_json::json!({ "muon": 0.5, "sgd": 0.5 })),
        |b, _| assert_eq!(b.opt.contract().musgd, Some(w)),
    );

    let dpath = tmp("resume-musgd-default.folo");
    save(&new_run(OptimKind::MuSgd, 11), &dpath);
    assert!(optim_json(&dpath).get("musgd").is_none());

    let legacy = patch_optim(&map, &tensors, |o| {
        o.as_object_mut().unwrap().remove("musgd");
    })
    .unwrap();
    for (mut c, want) in
        [(new_run_with(OptimKind::MuSgd, 78, w), Some(w)), (new_run(OptimKind::MuSgd, 79), None)]
    {
        legacy.resume(&c.model, c.opt.as_mut(), Some(&mut c.ema), Some(classes(3))).unwrap();
        assert_eq!(c.opt.contract().musgd, want);
    }

    assert_optim_err(
        &map,
        &tensors,
        |o| {
            o["type"] = "sgd".into();
            o["musgd"] = serde_json::json!({ "muon": 0.5, "sgd": 0.5 });
        },
        "musgd",
    );
    assert_optim_err(
        &map,
        &tensors,
        |o| o["musgd"] = serde_json::json!({ "muon": -1.0, "sgd": 0.5 }),
        "weights",
    );
}

#[test]
fn musgd_polar_ortho_resumes_through_the_checkpoint() {
    let new_ortho = |seed: u64, ortho: MuonOrtho| -> Run {
        let mut r = new_run(OptimKind::MuSgd, seed);
        r.opt =
            Box::new(MuSgd::with_ortho(boosted_groups(&r.model), MuSgdWeights::default(), ortho).unwrap());
        r
    };

    let path = tmp("resume-musgd-polar4.folo");
    let ((map, tensors), _) = assert_resume_exact(
        &mut new_run(OptimKind::MuSgd, 21),
        &mut new_ortho(88, MuonOrtho::Ns5),
        &path,
        "Polar4",
        |_| assert_eq!(optim_json(&path)["muon_ortho"], "polar4"),
        |b, _| assert_eq!(b.opt.contract().muon_ortho, Some(MuonOrtho::Polar4)),
    );

    // Legacy Ns5 + synthetic pre-Polar `folo.train` variants.
    let mut leg = new_ortho(22, MuonOrtho::Ns5);
    train_steps(&mut leg, 3);
    let dpath = tmp("resume-musgd-ns5.folo");
    save(&leg, &dpath);
    let (leg_map, leg_tensors) =
        with_parts(&leg, |p| checkpoint_contents(&meta(FileKind::Checkpoint, 3), p).unwrap());
    assert!(optim_json(&dpath).get("muon_ortho").is_none());
    let mut cases: Vec<(&str, ModelFile)> = vec![("saved ns5", ModelFile::open(&dpath).unwrap())];
    for (label, tj) in [
        (
            "pre-polar train with musgd without ortho",
            serde_json::json!({ "epochs": 2, "batch": 2, "musgd": { "muon": 0.2, "sgd": 1.0, "cls_lr": 3.0 } }),
        ),
        ("pre-polar train without musgd", serde_json::json!({ "epochs": 2, "batch": 2 })),
    ] {
        let mut m = leg_map.clone();
        m.insert("folo.train".into(), tj.to_string());
        cases.push((label, rewrite(&m, &leg_tensors).unwrap()));
    }
    train_steps(&mut leg, 3);
    let want_ns5 = snapshot(&leg);
    for (label, f) in cases {
        let mut b_leg = new_run(OptimKind::MuSgd, 89);
        assert_eq!(f.checkpoint().unwrap().optim.muon_ortho, None, "{label}");
        resume_run(f, &mut b_leg);
        assert_eq!(b_leg.opt.contract().muon_ortho, None, "{label}");
        train_steps(&mut b_leg, 3);
        assert_snapshots_eq(&snapshot(&b_leg), &want_ns5, label);
    }

    let p5path = tmp("resume-musgd-polar5.folo");
    assert_resume_exact(
        &mut new_ortho(23, MuonOrtho::Polar5),
        &mut new_run(OptimKind::MuSgd, 90),
        &p5path,
        "Polar5",
        |_| assert_eq!(optim_json(&p5path)["muon_ortho"], "polar5"),
        |b5, _| assert_eq!(b5.opt.contract().muon_ortho, Some(MuonOrtho::Polar5)),
    );
    assert_optim_err(&map, &tensors, |o| o["type"] = "sgd".into(), "muon_ortho");

    // Conv-GeoMuon (`muon_geo: "geo"` + `muon_depthwise`).
    let net_geo = |rng: &mut Rng| -> Sequential {
        let p3 = Sequential::new()
            .push_named("dw0", Conv2d::new(Conv2dConfig { groups: 4, ..Conv2dConfig::new(4, 4, 3) }, rng))
            .push_named("tall", ConvBnAct::new(4, 8, 1, 1, 1, Activation::Silu, rng))
            .push_named("out", Conv2d::new(Conv2dConfig::new(8, 3, 1), rng));
        Sequential::new()
            .push_named(
                "backbone",
                Sequential::new().push_named("stem", ConvBnAct::new(3, 4, 3, 2, 1, Activation::Silu, rng)),
            )
            .push_named("head", Sequential::new().push_named("cls", Sequential::new().push_named("p3", p3)))
    };
    let build_geo_run = |seed: u64, geo: MuonGeoMode, plain_groups: bool| -> Run {
        let mut init = Rng::seed(seed);
        let model = net_geo(&mut init);
        perturb(&model, &mut init);
        let ema = ModelEma::new(net_geo(&mut Rng::seed(seed + 100)), &model).unwrap();
        let mut groups = boosted_groups(&model);
        if plain_groups {
            groups = groups
                .into_iter()
                .map(|g| {
                    ParamGroup::new(g.name, g.params)
                        .lr(g.lr)
                        .momentum(g.momentum)
                        .weight_decay(g.weight_decay)
                })
                .collect();
        }
        let opt = Box::new(
            MuSgd::with_ortho_and_geo(groups, MuSgdWeights::default(), MuonOrtho::Polar4, geo).unwrap(),
        );
        let acc = GradAccumulator::new(&model.parameters());
        let rng = RngState { seed, streams: [("data".to_string(), Rng::seed(seed ^ 0xda7a))].into() };
        Run { model, opt, sched: default_sched(), ema, acc, rng }
    };

    let bad_g = ParamGroup::new(
        "decay",
        vec![(
            "dw.weight".into(),
            Tensor::randn([4, 1, 3, 3], 0.0, 0.1, &mut Rng::seed(25)).requires_grad_(),
        )],
    )
    .with_depthwise(vec![true, false]);
    assert!(MuSgd::new(vec![bad_g]).is_err());

    let mut geo_run = build_geo_run(24, MuonGeoMode::Geo, false);
    let gpath = tmp("resume-musgd-geo.folo");
    let ((gmap, gtensors), want_geo) = assert_resume_exact(
        &mut geo_run,
        &mut build_geo_run(91, MuonGeoMode::Legacy, true),
        &gpath,
        "Conv-GeoMuon",
        |_| {
            let gj = optim_json(&gpath);
            assert_eq!(
                (&gj["muon_geo"], &gj["muon_depthwise"]),
                (&serde_json::json!("geo"), &serde_json::json!(["head.cls.p3.dw0.weight"]))
            );
            assert!(
                optim_json(&path).get("muon_geo").is_none()
                    && optim_json(&path).get("muon_depthwise").is_none()
            );
        },
        |bg, _| {
            assert_eq!(bg.opt.contract().muon_geo, Some(MuonGeoMode::Geo));
            assert_eq!(bg.opt.contract().muon_depthwise, vec!["head.cls.p3.dw0.weight".to_string()]);
        },
    );

    // Non-depthwise / rank-2 weights in `muon_depthwise` rejected everywhere.
    let mut bad_c = geo_run.opt.contract();
    bad_c.muon_depthwise = vec!["head.cls.p3.tall.conv.weight".into()];
    assert!(geo_run.opt.apply_contract(&bad_c).is_err());
    assert_optim_err(
        &gmap,
        &gtensors,
        |o| o["muon_depthwise"] = serde_json::json!(["head.cls.p3.tall.conv.weight"]),
        "depthwise conv weight",
    );

    let lin = Tensor::randn([8, 4], 0.0, 0.1, &mut Rng::seed(26)).requires_grad_();
    let mut opt = MuSgd::with_ortho_and_geo(
        vec![ParamGroup::new("decay", vec![("fc.weight".into(), lin.clone())])],
        MuSgdWeights::default(),
        MuonOrtho::Polar4,
        MuonGeoMode::Geo,
    )
    .unwrap();
    let mut bad_c = opt.contract();
    bad_c.muon_depthwise = vec!["fc.weight".into()];
    assert!(opt.apply_contract(&bad_c).is_err());
    let bad_dw = ParamGroup::new("decay", vec![("fc.weight".into(), lin)]).with_depthwise(vec![true]);
    assert!(
        MuSgd::with_ortho_and_geo(
            vec![bad_dw.clone()],
            MuSgdWeights::default(),
            MuonOrtho::Polar4,
            MuonGeoMode::Geo
        )
        .is_err()
    );
    let mut leg_opt = MuSgd::with_ortho_and_geo(
        vec![bad_dw],
        MuSgdWeights::default(),
        MuonOrtho::Polar4,
        MuonGeoMode::Legacy,
    )
    .unwrap();
    assert!(leg_opt.set_geo_mode(MuonGeoMode::Geo).is_err() && leg_opt.geo_mode() == MuonGeoMode::Legacy);

    for (geo, plain) in [(MuonGeoMode::Legacy, false), (MuonGeoMode::Geo, true)] {
        let mut alt = build_geo_run(24, geo, plain);
        train_steps(&mut alt, 6);
        assert_ne!(snapshot(&alt), want_geo);
    }

    // Legacy checkpoint resume preserves model-derived depthwise masks when switching to Geo.
    let mut leg_src = build_geo_run(24, MuonGeoMode::Legacy, false);
    train_steps(&mut leg_src, 3);
    let lpath = tmp("resume-musgd-legacy-dw.folo");
    save(&leg_src, &lpath);
    let model = net_geo(&mut Rng::seed(92));
    let mut ema = ModelEma::new(net_geo(&mut Rng::seed(192)), &model).unwrap();
    let mut opt = MuSgd::with_ortho_and_geo(
        boosted_groups(&model),
        MuSgdWeights::default(),
        MuonOrtho::Polar4,
        MuonGeoMode::Legacy,
    )
    .unwrap();
    ModelFile::open(&lpath).unwrap().resume(&model, &mut opt, Some(&mut ema), Some(classes(3))).unwrap();
    opt.set_geo_mode(MuonGeoMode::Geo).unwrap();
    assert_eq!(opt.contract().muon_depthwise, vec!["head.cls.p3.dw0.weight".to_string()]);

    assert_optim_err(
        &gmap,
        &gtensors,
        |o| {
            o["type"] = "sgd".into();
            o.as_object_mut().unwrap().remove("muon_ortho");
            o.as_object_mut().unwrap().remove("muon_depthwise");
        },
        "muon_geo",
    );
    assert_optim_err(
        &gmap,
        &gtensors,
        |o| {
            o.as_object_mut().unwrap().remove("muon_geo");
        },
        "muon_depthwise",
    );
    assert_optim_err(
        &gmap,
        &gtensors,
        |o| o["muon_depthwise"] = serde_json::json!(["head.cls.p3.dw0.weight", "head.cls.p3.dw0.weight"]),
        "duplicate",
    );
    assert_optim_err(
        &gmap,
        &gtensors,
        |o| o["muon_depthwise"] = serde_json::json!(["head.cls.p3.dw0.bias"]),
        "muon_depthwise",
    );
}
