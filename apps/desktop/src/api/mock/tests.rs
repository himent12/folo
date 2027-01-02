use std::time::Duration;

use crate::arch::ModelArch;

use super::cloud::{
    COLLECT_S, CloudSim, Ended, RELEASE_S, RTX4090_OFFER, RUNPOD_CONNECTION, cloud_providers,
};
use super::training::resolve;
use super::*;

crate::impl_fns! {
    fn edit_sim<R>(m: &MockBackend, id: &str, f: impl FnOnce(&mut CloudSim) -> R) -> R => f(m.runs.lock().unwrap().iter_mut().find(|r| r.run.id == id).and_then(|r| r.cloud.as_mut()).unwrap());
    fn log_lines(m: &MockBackend, id: &str) -> Vec<String> => m.logs(id).unwrap().lines.into_iter().map(|l| l.message).collect();
    fn cloud_cfg(offer: &str, max_hours: f32) -> TrainConfig => {
        let mut c = MockBackend::new(0, true).run("run_7d1e").unwrap().config;
        (c.name, c.device) = ("cloudy".into(), "auto".into());
        c.compute = Some(Compute { connection_id: RUNPOD_CONNECTION.into(), offer_id: offer.into(), max_hours, disk_gb: None, swarm_size: 1 });
        c
    };
    fn new_cloud_run(m: &MockBackend) -> Run => m.create_run(cloud_cfg(RTX4090_OFFER, 12.)).unwrap();
    fn drain_until_stopped(rx: &Subscription) -> (Vec<u64>, bool) => {
        let (mut steps, mut saw_ckpt) = (Vec::new(), false);
        loop {
            match rx.recv_timeout(Duration::from_secs(5)).expect("stream ends with a status") {
                RunEvent::Step(s) => steps.push(s.step),
                RunEvent::Log(l) => saw_ckpt |= l.message.contains("checkpoint"),
                RunEvent::Status(s) if s.status == RunStatus::Stopped => return (steps, saw_ckpt),
                _ => {}
            }
        }
    };
}

#[test]
fn resolve_matches_trainer_v1_and_v2_defaults() {
    let mut cfg: TrainConfig =
        serde_json::from_value(serde_json::json!({ "dataset_id": "ds_8f2c", "batch": 16, "epochs": 30 }))
            .unwrap();
    let v1 = ModelArch::v1(Arch::N);
    for (epochs, expected) in [(30, 39), (10, 39), (1, 0)] {
        cfg.epochs = epochs;
        assert_eq!(resolve(&cfg, v1, 800, 3).warmup_iters, expected);
    }
    (cfg.batch, cfg.epochs) = (8, 30);
    let s1 = resolve(&cfg, v1, 1000, 3);
    assert_eq!(
        (s1.optimizer, s1.momentum, s1.warmup_bias_lr, s1.betas),
        (ResolvedOptimizer::Musgd, 0.937, 0.1, None)
    );
    assert!((s1.lr0 - 0.01).abs() < 1e-12 && (s1.weight_decay - 0.0005).abs() < 1e-12);

    let v2 = ModelArch::v2(Arch::N);
    let scratch = resolve(&cfg, v2, 1000, 3);
    assert!((scratch.lr0 - folo_nn::optim::AUTO_V2_SCRATCH_LR0).abs() < 1e-12);
    assert!((scratch.weight_decay - folo_vision::train::FOLO2_CAUTIOUS_WEIGHT_DECAY).abs() < 1e-12);
    assert_eq!(scratch.musgd.map(|m| (m.muon, m.sgd)), Some((0.5, 0.5)));

    cfg.weights = Some("m_7c12".into());
    let transfer = resolve(&cfg, v2, 1000, 3);
    assert!((transfer.lr0 - 0.01).abs() < 1e-12);
    assert_eq!(transfer.musgd.map(|m| (m.muon, m.sgd)), Some((0.2, 1.0)));

    (cfg.weights, cfg.optimizer) = (None, Optimizer::Adamw);
    let adamw = resolve(&cfg, v2, 1000, 3);
    assert_eq!(adamw.optimizer, ResolvedOptimizer::Adamw);
    assert!((adamw.weight_decay - 0.0005).abs() < 1e-12);

    let req: TrainConfig = serde_json::from_value(
        serde_json::json!({ "dataset_id": "ds_8f2c", "name": "v2-created", "batch": 8, "epochs": 10 }),
    )
    .unwrap();
    let cr =
        MockBackend::new(0, true).create_run_inner(req, Some("folo2-n"), None).unwrap().resolved.unwrap();
    assert!(
        (cr.lr0 - folo_nn::optim::AUTO_V2_SCRATCH_LR0).abs() < 1e-12
            && (cr.weight_decay - folo_vision::train::FOLO2_CAUTIOUS_WEIGHT_DECAY).abs() < 1e-12
    );
}

#[test]
fn mock_eval_operating_points_images_and_stream_stop_flush() {
    let m = MockBackend::new(4200, true);
    let m2 = MockBackend::new(4200, true);
    assert_eq!(
        serde_json::to_string(&m.runs().unwrap()).unwrap(),
        serde_json::to_string(&m2.runs().unwrap()).unwrap()
    );
    assert_eq!(
        serde_json::to_string(&m.models().unwrap()).unwrap(),
        serde_json::to_string(&m2.models().unwrap()).unwrap()
    );
    let mut cfg: TrainConfig = serde_json::from_value(
        serde_json::json!({ "dataset_id": "ds_8f2c", "name": "no-cm", "batch": 8, "epochs": 5, "close_mosaic": 0 }),
    )
    .unwrap();
    let cm_run = m.create_run(cfg.clone()).unwrap();
    let cm_eps = m.metrics(&cm_run.id).unwrap().epochs;
    assert!(cm_eps.iter().all(|e| e.train_loss.total.is_finite() && e.val.map50.is_finite()));
    let _ = &mut cfg;
    let model_id = m.models().unwrap()[0].id.clone();
    let img_id =
        m.images("ds_8f2c", &ImageQuery { limit: 1, ..Default::default() }).unwrap().images[0].id.clone();
    let req = |conf| PredictRequest {
        model_id: model_id.clone(),
        input: PredictInput::Dataset { dataset_id: "ds_8f2c".into(), image_id: img_id.clone() },
        preset: Some(InferencePreset::Balanced),
        conf,
        iou: 0.45,
        iou_override: false,
        max_det: 100,
        per_class_conf: None,
        conf_inclusive: false,
        options: Default::default(),
    };
    let pred_lo = m.predict(&req(0.1)).unwrap();
    assert_eq!(pred_lo.effective.as_ref().and_then(|e| e.preset), Some(InferencePreset::Balanced));
    let (lo, hi) = (pred_lo.boxes, m.predict(&req(0.6)).unwrap().boxes);
    assert!(hi.len() <= lo.len() && lo.iter().all(|b| b.score >= 0.1) && hi.iter().all(|b| b.score >= 0.6));
    // User-created local run `cm_run` is active, so profiling refuses with 409 run_active until stopped.
    let prof_req = InferenceProfileRequest {
        budget_ms: Some(50.0),
        override_preset: Some(InferencePreset::Fast),
        ..Default::default()
    };
    assert_eq!(m.profile_model(&model_id, &prof_req).unwrap_err().code, "run_active");
    let prof = m2.profile_model(&model_id, &prof_req).unwrap();
    assert_eq!((prof.presets.len(), prof.selected, prof.overridden), (3, InferencePreset::Fast, true));
    for r in m.runs().unwrap() {
        for e in m.metrics(&r.id).unwrap().epochs {
            let c = e.val.best_f1_conf.unwrap_or_else(|| panic!("{} ep {}", r.id, e.epoch));
            assert!((0.001..1.0).contains(&c) && (c * 1000.0 - (c * 1000.0).round()).abs() < 1e-3, "{c}");
        }
    }
    for model in m.models().unwrap() {
        let ev = m.model_eval(&model.id).unwrap();
        let run = m.run(model.run_id.as_deref().unwrap()).unwrap();
        let ds = m.fixture(&run.config.dataset_id).unwrap();
        assert_eq!(ev.best_f1_conf, model.metrics.unwrap().best_f1_conf, "{}", model.id);
        if let Some(best) = run.best {
            let best_ep =
                m.metrics(&run.id).unwrap().epochs.into_iter().find(|e| e.epoch == best.epoch).unwrap();
            assert_eq!(ev.best_f1_conf, best_ep.val.best_f1_conf, "{}", model.id);
        }
        assert_eq!(
            (
                ev.dataset_id.as_deref(),
                ev.dataset_name.as_deref(),
                ev.split,
                ev.split_fallback.as_ref(),
                ev.images as u64
            ),
            (Some(&*run.config.dataset_id), Some(&*ds.ds.name), Some(Split::Val), None, ds.ds.splits.val)
        );
        assert_eq!((ev.confusion_conf, ev.confusion_iou), (Some(0.25), Some(0.45)));
    }

    let q = |split, class, limit| ImageQuery { split, class, limit, offset: 0 };
    assert_eq!(m.images("ds_8f2c", &q(None, None, 10)).unwrap().total, 1000);
    assert_eq!(m.images("ds_8f2c", &q(Some(Split::Val), None, 500)).unwrap().total, 200);
    assert!(
        m.images("ds_8f2c", &q(None, Some(1), 5))
            .unwrap()
            .images
            .iter()
            .all(|im| im.boxes.iter().any(|b| b.class == 1))
    );
    assert!(
        matches!(m.image("ds_8f2c", "img_00003", Some(128)).unwrap(), ImageData::Rgba { width: 128, height: 128, pixels } if pixels.len() == 128 * 128 * 4)
    );
    assert!(m.image("ds_8f2c", "img_99999", None).is_err());

    // Stream stop flushes both after a step and immediately.
    for wait_step in [true, false] {
        let m = MockBackend::new(500, false);
        let rx = m.events(LIVE_ID).unwrap();
        let mut last_step = 0;
        while wait_step && last_step == 0 {
            if let RunEvent::Step(s) = rx.recv_timeout(Duration::from_secs(5)).expect("a live step") {
                last_step = s.step;
            }
        }
        let stopped = m.stop_run(LIVE_ID).unwrap();
        let (steps, saw_log) = drain_until_stopped(&rx);
        assert!(steps.iter().all(|&s| s <= stopped.step) && steps.windows(2).all(|w| w[1] == w[0] + 1));
        assert_eq!(
            steps.last().copied().unwrap_or(if wait_step { last_step } else { stopped.step }),
            stopped.step
        );
        if wait_step {
            assert!(saw_log);
        }
    }
}

#[test]
fn demo_cloud_providers_defaults_variants_and_request_checks() {
    let real: Vec<CloudProvider> = folo_cloud::providers().iter().map(|p| p.info()).collect();
    assert_eq!(cloud_providers(), real);

    let m = MockBackend::new(0, true);
    let runs = m.runs().unwrap();
    assert_eq!(
        runs.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
        [
            "run_a19f", "run_b7e2", "run_52e8", "run_e4f0", "run_1a2b", "run_7d1e", "run_c9f1", "run_d204",
            "run_0b5e"
        ]
    );
    assert_eq!(
        (
            runs.iter().filter(|r| r.status.is_active()).count(),
            runs.iter().filter(|r| r.cloud.is_some()).count()
        ),
        (2, 1)
    );
    let rel = m.run("run_c9f1").unwrap();
    let c = rel.cloud.as_ref().unwrap();
    assert_eq!((rel.status, c.phase), (RunStatus::Completed, CloudPhase::Released));
    assert!(rel.model_id.is_some() && rel.device.contains("A100"));
    let ts = |t: &Option<String>| t.as_deref().and_then(time::parse).unwrap();
    assert_eq!(ts(&rel.finished) - ts(&rel.started), 561);
    assert!((0.5..0.6).contains(&c.cost_usd.unwrap()));
    let inst = m.cloud_instances().unwrap();
    assert_eq!(
        (inst.len(), inst[0].status, inst[0].run_id.as_deref()),
        (1, CloudInstanceStatus::Terminated, Some("run_c9f1"))
    );
    assert!(m.system().unwrap().features.iter().any(|f| f == folo_api::FEATURE_CLOUD));
    let log = log_lines(&m, "run_c9f1");
    let at = |s: &str| log.iter().position(|l| l.contains(s)).unwrap();
    let last = log.iter().rposition(|l| l.starts_with("epoch ")).unwrap();
    assert!(
        log[last].starts_with(&format!("epoch {}/", rel.epochs))
            && at("training on the instance") < at("copying its weights")
            && last < at("copying its weights")
            && at("copying its weights") < at("terminating the instance")
    );
    let again = log_lines(&m, "run_c9f1");
    for end in ["copying its weights", "terminating the instance"] {
        assert_eq!(again.iter().filter(|l| l.contains(end)).count(), 1, "{end}");
    }

    // Request validation & auth checks match server rules.
    let mut on_gpu = cloud_cfg(RTX4090_OFFER, 12.);
    on_gpu.device = "gpu:0".into();
    for (cfg, code, substr) in [
        (cloud_cfg("NVIDIA GeForce RTX 4090@community", 12.), "cloud_refused", ""),
        (cloud_cfg(RTX4090_OFFER, 1000.), "invalid_config", "max_hours"),
        (on_gpu, "invalid_config", ""),
        (cloud_cfg("nope", 12.), "offer_not_found", ""),
    ] {
        let e = m.create_run(cfg).unwrap_err();
        assert!(e.code == code && e.message.contains(substr), "{e:?}");
    }
    let run = new_cloud_run(&m);
    assert_eq!((run.status, run.cloud.map(|c| c.phase)), (RunStatus::Queued, Some(CloudPhase::Provisioning)));
    let req = |key: &str| ConnectCloud {
        provider: "runpod".into(),
        name: String::new(),
        values: [("api_key".into(), key.into())].into(),
    };
    assert_eq!(m.connect_cloud(&req("rpa_bad_9")).unwrap_err().code, "cloud_auth_failed");
    assert_eq!(m.connect_cloud(&req("")).unwrap_err().code, "invalid_body");
    let conn = m.connect_cloud(&req("rpa_SECRETa1b2")).unwrap();
    assert_eq!((conn.name.as_str(), conn.values["api_key"].as_str()), ("RunPod 2", "••••a1b2"));
    assert!(!format!("{conn:?}").contains("SECRET"));
    let colab = m
        .connect_cloud(&ConnectCloud {
            provider: "colab".into(),
            name: "Ultra".into(),
            values: [("credentials_key".into(), "ya29.valid_token_9876".into())].into(),
        })
        .unwrap();
    let gcp = m
        .connect_cloud(&ConnectCloud {
            provider: "gcp".into(),
            name: "GCP".into(),
            values: [
                ("project".into(), "folo-dev".into()),
                ("zone".into(), "us-east1-b".into()),
                ("credentials_key".into(), "ya29.valid_token_9876".into()),
            ]
            .into(),
        })
        .unwrap();
    assert_eq!(
        (colab.account.as_deref(), gcp.account.as_deref()),
        (Some("Colab Pro+ / AI Ultra"), Some("folo-dev (us-east1-b)"))
    );
    assert_eq!(m.disconnect_cloud(RUNPOD_CONNECTION).unwrap_err().code, "connection_in_use");
    m.disconnect_cloud(&conn.id).unwrap();
    assert_eq!(m.check_cloud(&conn.id).unwrap_err().code, "connection_not_found");

    // Cloud runs, terminate, without_cloud, and trouble variants.
    let wc = MockBackend::with_cloud_runs(0, true);
    let s = wc.run("run_c1d0").unwrap();
    let sc = s.cloud.as_ref().unwrap();
    assert_eq!((s.status, sc.phase, s.queue_position), (RunStatus::Queued, CloudPhase::Syncing, None));
    assert!(
        (0.2..0.3)
            .contains(&(sc.progress.unwrap().done_bytes as f64 / sc.progress.unwrap().total_bytes as f64))
    );
    let t = wc.run("run_c2e1").unwrap();
    let tc = t.cloud.as_ref().unwrap();
    assert_eq!((t.status, tc.phase, t.step), (RunStatus::Running, CloudPhase::Training, 4400));
    assert!((tc.cost_usd.unwrap() - 0.69 * 2.4).abs() < 0.01 && t.device.contains("RTX 4090"));
    assert_eq!(
        wc.cloud_instances().unwrap().iter().map(|i| i.status.is_alive()).collect::<Vec<_>>(),
        [true, true, false]
    );
    let est = wc.estimate_run(&cloud_cfg(RTX4090_OFFER, 12.)).unwrap();
    let cost = est.cost.unwrap();
    assert!(
        (cost.max_usd - 8.28).abs() < 1e-9
            && cost.est_usd_low < cost.est_usd
            && cost.est_usd < cost.est_usd_high
    );
    assert!(wc.estimate_run(&wc.run("run_7d1e").unwrap().config).unwrap().cost.is_none());

    let iid = tc.instance_id.as_deref().unwrap();
    assert_eq!(wc.terminate_instance(iid).unwrap().status, CloudInstanceStatus::Terminated);
    let failed = wc.run("run_c2e1").unwrap();
    assert_eq!(
        (failed.status, failed.error_code.as_deref()),
        (RunStatus::Failed, Some("cloud_instance_lost"))
    );
    assert_eq!(wc.terminate_instance("ci_nope").unwrap_err().code, "instance_not_found");

    let none = MockBackend::with_cloud_runs(0, true).without_cloud();
    assert!(
        none.cloud_connections().unwrap().is_empty()
            && none.runs().unwrap().iter().all(|r| r.cloud.is_none())
    );
    let trouble = MockBackend::with_cloud_runs(0, true).cloud_trouble();
    let tc0 = &trouble.cloud_connections().unwrap()[0];
    assert_eq!(trouble.cloud_offers(&tc0.id, false).unwrap_err().code, "cloud_auth_failed");
    let stuck = trouble.cloud_instances().unwrap().into_iter().find(|i| i.error.is_some()).unwrap();
    assert_eq!(stuck.status, CloudInstanceStatus::Terminating);
}

#[test]
fn cloud_lifecycle_end_lines_stop_preservation_dedupe_and_phase_stream() {
    for (remote, read_first) in [(true, false), (false, false), (false, true)] {
        let m = MockBackend::new(0, true);
        let run = new_cloud_run(&m);
        let instance = edit_sim(&m, &run.id, |s| {
            (s.pre, s.anchor) = ([0.; 3], (0., s.total));
            s.t0 -= if remote { COLLECT_S + 1. } else { COLLECT_S / 2. };
            if remote {
                s.base.instance_id = None;
            }
            s.base.instance_id.clone()
        });
        if read_first {
            log_lines(&m, &run.id);
        }
        if let Some(id) = &instance {
            m.terminate_instance(id).unwrap();
        }
        let lines = log_lines(&m, &run.id);
        let at = |s: &str| lines.iter().position(|l| l.contains(s));
        assert!(at("copying its weights").is_some() && at("terminating the instance").is_none());
        if !remote {
            assert!(at("copying its weights") < at("terminated by hand"));
        }
    }

    // Terminating a stopped run's instance preserves its stop time.
    let m = MockBackend::new(0, true);
    let run = new_cloud_run(&m);
    let (instance, stop) = edit_sim(&m, &run.id, |s| {
        (s.pre, s.t0) = ([0.; 3], s.t0 - 30.);
        let stop = s.elapsed();
        (s.ended, s.t0) = (Some((stop, Ended::Stopped)), s.t0 - 0.5);
        (s.base.instance_id.clone().unwrap(), stop)
    });
    m.terminate_instance(&instance).unwrap();
    assert_eq!(edit_sim(&m, &run.id, |s| s.ended), Some((stop, Ended::InstanceLost)));
    let i = m.cloud_instances().unwrap().into_iter().find(|i| i.id == instance).unwrap();
    assert_eq!(
        (i.status, i.ended),
        (CloudInstanceStatus::Terminated, Some(edit_sim(&m, &run.id, |s| s.at(stop + 0.5))))
    );

    // Log read as a cloud run ends shows each closing line once.
    use crate::store::{Load, Store};
    let m = MockBackend::new(0, false);
    let run = new_cloud_run(&m);
    let spe = run.steps_per_epoch;
    edit_sim(&m, &run.id, |s| (s.pre, s.anchor) = ([0.; 3], (s.elapsed(), s.total - spe)));
    let rx = m.events(&run.id).unwrap();
    edit_sim(&m, &run.id, |s| s.t0 -= spe as f64 * s.step_dt + COLLECT_S + RELEASE_S + 1.);
    let mut store = Store::new(Arc::new(MockBackend::new(0, true)));
    store.logs.insert(run.id.clone(), Load::Loading);
    let history = m.logs(&run.id);
    while let Ok(ev) = rx.try_recv() {
        store.apply(&run.id, ev);
    }
    store.install_logs(&run.id, history);
    loop {
        match rx.recv_timeout(Duration::from_secs(60)) {
            Ok(ev) => store.apply(&run.id, ev),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("cloud log stream did not close"),
        }
    }
    let log: Vec<&str> =
        store.logs[&run.id].ready().unwrap().lines.iter().map(|l| l.message.as_str()).collect();
    let at = |s: &str| {
        let found: Vec<usize> = (0..log.len()).filter(|&i| log[i].contains(s)).collect();
        assert_eq!(found.len(), 1, "{s}: {log:#?}");
        found[0]
    };
    assert!(
        at(&format!("epoch {}/", run.epochs)) < at("copying its weights")
            && at("copying its weights") < at("terminating the instance")
    );

    // Streaming phases advance monotonically through Syncing -> Training -> Released.
    let m = MockBackend::new(0, false);
    let mut config = cloud_cfg(RTX4090_OFFER, 12.);
    config.epochs = 1;
    let run = m.create_run(config).unwrap();
    edit_sim(&m, &run.id, |s| s.pre = [1e6, 0., 1e6]);
    let rx = m.events(&run.id).unwrap();
    edit_sim(&m, &run.id, |s| (s.pre, s.anchor) = ([0., 0., 1e6], (s.train_at(), 0)));
    let (mut phases, mut statuses, mut uploads) = (Vec::new(), Vec::new(), 0);
    while let Ok(ev) = rx.recv_timeout(Duration::from_secs(5)) {
        match ev {
            RunEvent::Cloud(c) => {
                uploads += usize::from(c.phase == CloudPhase::Syncing && c.progress.is_some());
                if phases.last() != Some(&c.phase) {
                    phases.push(c.phase);
                    match c.phase {
                        CloudPhase::Syncing => edit_sim(&m, &run.id, |s| {
                            (s.pre[2], s.step_dt) = (s.elapsed(), 1e6);
                            s.anchor = (s.train_at(), 0);
                        }),
                        CloudPhase::Training => edit_sim(&m, &run.id, |s| {
                            (s.step_dt, s.anchor, s.t0) =
                                (1e-6, (s.elapsed(), 0), s.t0 - COLLECT_S - RELEASE_S - 1.);
                        }),
                        _ => {}
                    }
                }
            }
            RunEvent::Status(s) => statuses.push(s.status),
            _ => {}
        }
    }
    assert!(
        phases.windows(2).all(|w| w[0] < w[1])
            && phases.contains(&CloudPhase::Training)
            && phases.last() == Some(&CloudPhase::Released)
            && uploads > 0
    );
    assert_eq!((statuses.first(), statuses.last()), (Some(&RunStatus::Queued), Some(&RunStatus::Completed)));
    assert!(statuses.contains(&RunStatus::Running));
}

#[test]
fn mock_presets_raw_legacy_profile_bounds_and_run_active() {
    let m = MockBackend::new(0, true);
    let model_id = "m_31aa"; // custom o2m model
    let img_id =
        m.images("ds_8f2c", &ImageQuery { limit: 1, ..Default::default() }).unwrap().images[0].id.clone();

    for (id, tier, score, iou) in
        [("m_31aa", "custom_o2m", "dfl-loop", 0.78), ("m_7c12", "iou_head", "none", 0.70)]
    {
        let report = m.profile_model(id, &Default::default()).unwrap();
        let e = &report.presets[2].effective;
        assert_eq!((e.checkpoint_profile.as_str(), e.score.as_str(), e.iou), (tier, score, iou));
    }

    let req = InferenceProfileRequest { imgsz: Some(320), rect: Some(false), ..Default::default() };
    let report = m.profile_model(model_id, &req).unwrap();
    assert_eq!(report.presets.len(), 3);
    for preset in &report.presets {
        let e = &preset.effective;
        assert_eq!((e.imgsz, e.rect), (320, false));
        assert_eq!(e.overrides, ["imgsz", "rect"]);
    }

    // Omitting preset with explicit IoU preserves raw legacy semantics (preset: None, fusion: none, score: none).
    let raw = m
        .predict(&PredictRequest {
            model_id: model_id.into(),
            input: PredictInput::Dataset { dataset_id: "ds_8f2c".into(), image_id: img_id.clone() },
            preset: None,
            conf: 0.25,
            iou: 0.70,
            iou_override: false,
            max_det: 300,
            per_class_conf: None,
            conf_inclusive: false,
            options: Default::default(),
        })
        .unwrap();
    let eff = raw.effective.expect("raw effective");
    assert_eq!(
        (eff.preset, eff.fusion.as_str(), eff.score.as_str(), eff.refine_edges, eff.nms_sigma),
        (None, "none", "none", false, None)
    );

    // PR 3 profile request and workload bounds.
    let bad_cases = [
        InferenceProfileRequest { budget_ms: Some(0.0), ..Default::default() },
        InferenceProfileRequest { override_preset: Some(InferencePreset::Unknown), ..Default::default() },
        InferenceProfileRequest { task: Some(InferenceTask::Unknown), ..Default::default() },
        InferenceProfileRequest { imgsz: Some(2080), ..Default::default() },
        InferenceProfileRequest { imgsz: Some(650), ..Default::default() },
        InferenceProfileRequest { conf: Some(1.5), ..Default::default() },
        InferenceProfileRequest { max_det: Some(0), ..Default::default() },
        InferenceProfileRequest { max_det: Some(3001), ..Default::default() },
        InferenceProfileRequest { warmup: Some(21), ..Default::default() },
        InferenceProfileRequest { repeats: Some(0), ..Default::default() },
        InferenceProfileRequest { repeats: Some(101), ..Default::default() },
        InferenceProfileRequest {
            imgsz: Some(2048),
            warmup: Some(10),
            repeats: Some(20),
            ..Default::default()
        },
        InferenceProfileRequest { dataset_id: Some("ds_8f2c".into()), image_id: None, ..Default::default() },
    ];
    for req in bad_cases {
        assert_eq!(m.profile_model(model_id, &req).unwrap_err().code, "invalid_body", "{req:?}");
    }

    // Cloud runs do not block local profiling, whereas an active local user run returns 409 run_active until stopped.
    let _cloud = new_cloud_run(&m);
    assert!(m.profile_model(model_id, &InferenceProfileRequest::default()).is_ok());

    let local_cfg: TrainConfig = serde_json::from_value(
        serde_json::json!({ "dataset_id": "ds_8f2c", "name": "local-active", "batch": 8, "epochs": 5 }),
    )
    .unwrap();
    let local_run = m.create_run(local_cfg).unwrap();
    assert_eq!(
        m.profile_model(model_id, &InferenceProfileRequest::default()).unwrap_err().code,
        "run_active"
    );
    m.stop_run(&local_run.id).unwrap();
    assert!(m.profile_model(model_id, &InferenceProfileRequest::default()).is_ok());
}
