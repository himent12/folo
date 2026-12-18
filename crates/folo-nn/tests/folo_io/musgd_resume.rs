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
fn musgd_weights_and_polar_geo_resume_through_checkpoint() {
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

    // Polar4, Polar5, and legacy Ns5 resume.
    let new_ortho = |seed: u64, ortho: MuonOrtho| -> Run {
        let mut r = new_run(OptimKind::MuSgd, seed);
        r.opt =
            Box::new(MuSgd::with_ortho(boosted_groups(&r.model), MuSgdWeights::default(), ortho).unwrap());
        r
    };
    let p4path = tmp("resume-musgd-polar4.folo");
    let ((p4map, p4tensors), _) = assert_resume_exact(
        &mut new_run(OptimKind::MuSgd, 21),
        &mut new_ortho(88, MuonOrtho::Ns5),
        &p4path,
        "Polar4",
        |_| assert_eq!(optim_json(&p4path)["muon_ortho"], "polar4"),
        |b, _| assert_eq!(b.opt.contract().muon_ortho, Some(MuonOrtho::Polar4)),
    );
    let p5path = tmp("resume-musgd-polar5.folo");
    assert_resume_exact(
        &mut new_ortho(23, MuonOrtho::Polar5),
        &mut new_run(OptimKind::MuSgd, 90),
        &p5path,
        "Polar5",
        |_| assert_eq!(optim_json(&p5path)["muon_ortho"], "polar5"),
        |b, _| assert_eq!(b.opt.contract().muon_ortho, Some(MuonOrtho::Polar5)),
    );
    assert_optim_err(&p4map, &p4tensors, |o| o["type"] = "sgd".into(), "muon_ortho");

    let mut leg = new_ortho(22, MuonOrtho::Ns5);
    train_steps(&mut leg, 3);
    let npath = tmp("resume-musgd-ns5.folo");
    save(&leg, &npath);
    let (lmap, ltensors) =
        with_parts(&leg, |p| checkpoint_contents(&meta(FileKind::Checkpoint, 3), p).unwrap());
    assert!(optim_json(&npath).get("muon_ortho").is_none());
    let mut cases = vec![("saved ns5", ModelFile::open(&npath).unwrap())];
    for (lbl, tj) in [
        (
            "pre-polar with musgd",
            serde_json::json!({ "epochs": 2, "batch": 2, "musgd": { "muon": 0.2, "sgd": 1.0, "cls_lr": 3.0 } }),
        ),
        ("pre-polar plain", serde_json::json!({ "epochs": 2, "batch": 2 })),
    ] {
        let mut m = lmap.clone();
        m.insert("folo.train".into(), tj.to_string());
        cases.push((lbl, rewrite(&m, &ltensors).unwrap()));
    }
    train_steps(&mut leg, 3);
    let want_ns5 = snapshot(&leg);
    for (lbl, f) in cases {
        let mut b = new_run(OptimKind::MuSgd, 89);
        assert_eq!(f.checkpoint().unwrap().optim.muon_ortho, None, "{lbl}");
        resume_run(f, &mut b);
        assert_eq!(b.opt.contract().muon_ortho, None, "{lbl}");
        train_steps(&mut b, 3);
        assert_snapshots_eq(&snapshot(&b), &want_ns5, lbl);
    }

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
    let mk_geo = |seed: u64, geo: MuonGeoMode, plain: bool| -> Run {
        let mut init = Rng::seed(seed);
        let model = net_geo(&mut init);
        perturb(&model, &mut init);
        let ema = ModelEma::new(net_geo(&mut Rng::seed(seed + 100)), &model).unwrap();
        let mut gs = boosted_groups(&model);
        if plain {
            gs.iter_mut().for_each(|g| g.depthwise.clear());
        }
        let opt =
            Box::new(MuSgd::with_ortho_and_geo(gs, MuSgdWeights::default(), MuonOrtho::Polar4, geo).unwrap());
        Run {
            acc: GradAccumulator::new(&model.parameters()),
            model,
            opt,
            sched: default_sched(),
            ema,
            rng: RngState { seed, streams: [("data".into(), Rng::seed(seed ^ 0xda7a))].into() },
        }
    };

    assert!(
        MuSgd::new(vec![
            ParamGroup::new(
                "decay",
                vec![(
                    "dw.weight".into(),
                    Tensor::randn([4, 1, 3, 3], 0.0, 0.1, &mut Rng::seed(25)).requires_grad_()
                )]
            )
            .with_depthwise(vec![true, false])
        ])
        .is_err()
    );

    let mut geo_run = mk_geo(24, MuonGeoMode::Geo, false);
    let gpath = tmp("resume-musgd-geo.folo");
    let ((gmap, gtensors), want_geo) = assert_resume_exact(
        &mut geo_run,
        &mut mk_geo(91, MuonGeoMode::Legacy, true),
        &gpath,
        "Conv-GeoMuon",
        |_| {
            let gj = optim_json(&gpath);
            assert_eq!(
                (&gj["muon_geo"], &gj["muon_depthwise"]),
                (&serde_json::json!("geo"), &serde_json::json!(["head.cls.p3.dw0.weight"]))
            );
            assert!(
                optim_json(&p4path).get("muon_geo").is_none()
                    && optim_json(&p4path).get("muon_depthwise").is_none()
            );
        },
        |bg, _| {
            assert_eq!(
                (bg.opt.contract().muon_geo, bg.opt.contract().muon_depthwise),
                (Some(MuonGeoMode::Geo), vec!["head.cls.p3.dw0.weight".into()])
            )
        },
    );

    let mut bad_c = geo_run.opt.contract();
    bad_c.muon_depthwise = vec!["head.cls.p3.tall.conv.weight".into()];
    assert!(geo_run.opt.apply_contract(&bad_c).is_err());

    let lin = Tensor::randn([8, 4], 0.0, 0.1, &mut Rng::seed(26)).requires_grad_();
    let mut opt = MuSgd::with_ortho_and_geo(
        vec![ParamGroup::new("decay", vec![("fc.weight".into(), lin.clone())])],
        MuSgdWeights::default(),
        MuonOrtho::Polar4,
        MuonGeoMode::Geo,
    )
    .unwrap();
    let mut bc = opt.contract();
    bc.muon_depthwise = vec!["fc.weight".into()];
    assert!(opt.apply_contract(&bc).is_err());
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
        let mut alt = mk_geo(24, geo, plain);
        train_steps(&mut alt, 6);
        assert_ne!(snapshot(&alt), want_geo);
    }

    // Legacy checkpoint resume preserves model-derived depthwise masks when switching to Geo.
    let mut leg_src = mk_geo(24, MuonGeoMode::Legacy, false);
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

    for (patch, needle) in [
        (
            &(|o: &mut serde_json::Value| {
                o["muon_depthwise"] = serde_json::json!(["head.cls.p3.tall.conv.weight"])
            }) as &dyn Fn(&mut serde_json::Value),
            "depthwise conv weight",
        ),
        (
            &|o| {
                o["type"] = "sgd".into();
                o.as_object_mut().unwrap().remove("muon_ortho");
                o.as_object_mut().unwrap().remove("muon_depthwise");
            },
            "muon_geo",
        ),
        (
            &|o| {
                o.as_object_mut().unwrap().remove("muon_geo");
            },
            "muon_depthwise",
        ),
        (
            &|o| {
                o["muon_depthwise"] = serde_json::json!(["head.cls.p3.dw0.weight", "head.cls.p3.dw0.weight"])
            },
            "duplicate",
        ),
        (&|o| o["muon_depthwise"] = serde_json::json!(["head.cls.p3.dw0.bias"]), "muon_depthwise"),
    ] {
        assert_optim_err(&gmap, &gtensors, patch, needle);
    }

    // NorMuon and Cautious MuSGD file-level save_checkpoint -> ModelFile::resume bit-exact parity.
    let new_norm_cautious = |seed: u64, norm: MuonNormMode, cautious: bool| -> Run {
        let mut r = new_run(OptimKind::MuSgd, seed);
        let mut gs = boosted_groups(&r.model);
        for g in &mut gs {
            g.cautious = cautious;
        }
        r.opt = Box::new(
            MuSgd::with_weights(gs, MuSgdWeights { muon: 0.5, sgd: 0.5 })
                .unwrap()
                .with_norm_mode(norm)
                .unwrap(),
        );
        r
    };
    let nm_cfg = NorMuonConfig::new(0.95);
    let nm_mode = MuonNormMode::NorMuon(nm_cfg);
    let nm_path = tmp("resume-musgd-normuon.folo");
    let ((nm_map, nm_tensors), _) = assert_resume_exact(
        &mut new_norm_cautious(31, nm_mode, true),
        &mut new_run(OptimKind::MuSgd, 95),
        &nm_path,
        "Cautious NorMuon",
        |_| {
            let j = optim_json(&nm_path);
            assert_eq!(j["muon_norm"], serde_json::json!({ "mode": "normuon", "beta2": 0.95, "eps": 1e-10 }));
            assert!(j["groups"].as_array().unwrap().iter().all(|g| g["cautious"] == true));
            assert!(optim_json(&p4path).get("muon_norm").is_none());
        },
        |b, _| {
            assert_eq!(b.opt.contract().muon_norm, Some(nm_mode));
            assert!(b.opt.groups().iter().all(|g| g.cautious));
        },
    );

    // Invalid muon_norm contract fields rejected at open/validate time.
    for (patch, needle) in [
        (
            &(|o: &mut serde_json::Value| {
                o["type"] = "sgd".into();
                o.as_object_mut().unwrap().remove("musgd");
                o.as_object_mut().unwrap().remove("muon_ortho");
            }) as &dyn Fn(&mut serde_json::Value),
            "muon_norm",
        ),
        (
            &|o| o["muon_norm"] = serde_json::json!({ "mode": "normuon", "beta2": 0.99999999, "eps": 1e-10 }),
            "normuon",
        ),
        (
            &|o| o["muon_norm"] = serde_json::json!({ "mode": "normuon", "beta2": 0.95, "eps": 1e-50 }),
            "normuon",
        ),
    ] {
        assert_optim_err(&nm_map, &nm_tensors, patch, needle);
    }

    // Stray `optim.<param>.normuon_v` must be rejected when NorMuon is disabled or on an ineligible param.
    let mut no_nm_map = nm_map.clone();
    let mut o_val: serde_json::Value = serde_json::from_str(&no_nm_map["folo.optim"]).unwrap();
    o_val.as_object_mut().unwrap().remove("muon_norm");
    no_nm_map.insert("folo.optim".into(), o_val.to_string());
    let f_stray = rewrite(&no_nm_map, &nm_tensors).unwrap();
    let mut r_stray = new_run(OptimKind::MuSgd, 96);
    let err = f_stray
        .resume(&r_stray.model, r_stray.opt.as_mut(), Some(&mut r_stray.ema), Some(classes(3)))
        .unwrap_err();
    assert!(err.to_string().contains("normuon_v"), "expected stray normuon_v error, got: {err}");

    let mut bad_param_tensors = nm_tensors.clone();
    let bias_name = r_stray.opt.groups().iter().find(|g| g.name == "bias").unwrap().params[0].0.clone();
    bad_param_tensors.push((format!("optim.{bias_name}.normuon_v"), Tensor::zeros([1])));
    let f_bad_param = rewrite(&nm_map, &bad_param_tensors).unwrap();
    let mut r_bad_param = new_run(OptimKind::MuSgd, 97);
    let err = f_bad_param
        .resume(&r_bad_param.model, r_bad_param.opt.as_mut(), Some(&mut r_bad_param.ema), Some(classes(3)))
        .unwrap_err();
    assert!(err.to_string().contains("normuon_v"), "expected ineligible normuon_v error, got: {err}");
}
