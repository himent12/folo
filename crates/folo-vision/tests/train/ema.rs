//! EMA contract, window scaling, and resume bit-exactness tests (legacy and `PC-PEMA`).

use super::*;

fn start_weights(dir: &str) -> TestFile {
    let start = TestFile::new(dir, "start.folo");
    Trainer::new(micro_config(1), data(&shapes(2, 1, 64)), train_opts(None).0)
        .unwrap()
        .save_checkpoint(&start)
        .unwrap();
    start
}

#[test]
fn fine_tune_ema_window_follows_the_run_length() {
    let start = start_weights("train-ema-window");
    let ckpt = TestFile::new("train-ema-window", "c.folo");
    let saved = |t: &Trainer| -> (u64, u64) {
        t.save_checkpoint(&ckpt).unwrap();
        let c = ModelFile::open(&ckpt).unwrap().checkpoint().unwrap().ema.unwrap();
        (c.decay.to_bits(), c.tau.to_bits())
    };
    let build = |epochs: u32, weights: bool| {
        let cfg = TrainConfig { epochs, nbs: 4, ..micro_config(1) };
        let opts =
            TrainOptions { weights: weights.then(|| start.path().to_path_buf()), ..train_opts(None).0 };
        Trainer::new(cfg, data(&shapes(16, 1, 64)), opts).unwrap()
    };
    let bits = |(d, t): (f64, f64)| (d.to_bits(), t.to_bits());
    let default = bits((folo_nn::EMA_DECAY, folo_nn::EMA_TAU));
    let short = build(100, true);
    assert_eq!((short.schedule().total_iters(), saved(&short)), (400, bits((0.99, 20.0))));
    let r = short.resolved_train();
    assert_eq!((r.ema_decay, r.ema_tau), (Some(0.99), Some(20.0)));
    let coco = build(10_000, true);
    assert_eq!((coco.schedule().total_iters(), saved(&coco)), (40_000, default));
    assert_eq!(saved(&build(100, false)), default);
}

#[test]
fn a_resumed_fine_tune_continues_its_ema() {
    let start = start_weights("train-ema-resume");
    let ds = shapes(4, 1, 64);
    let cfg =
        TrainConfig { batch: 2, nbs: 2, ema_run_fraction: 4.0, device: "cpu".into(), ..micro_config(2) };
    let opts =
        |dir: &Path| TrainOptions { weights: Some(start.path().to_path_buf()), ..train_opts(Some(dir)).0 };
    let (dir_a, dir_b) = (run_dir("ema-a"), run_dir("ema-b"));
    assert_eq!(
        Trainer::new(cfg.clone(), data(&ds), opts(&dir_a)).unwrap().run().unwrap().status,
        RunStatus::Completed
    );
    let stopped = TrainOptions { after_epoch: Some(Box::new(StopAfter(1))), ..opts(&dir_b) };
    let sum = Trainer::new(cfg, data(&ds), stopped).unwrap().run().unwrap();
    assert_eq!((sum.status, sum.epochs_completed), (RunStatus::Stopped, 1));

    // Strip `ema_run_fraction` from `folo.train` and confirm resume still reports the stored EMA pair.
    let knob = dir_b.join("knob.folo");
    patch_safetensors_meta(&dir_b.join("weights/last.folo"), &knob, |map| {
        let mut train: serde_json::Value = serde_json::from_str(&map["folo.train"]).unwrap();
        train.as_object_mut().unwrap().remove("ema_run_fraction");
        map.insert("folo.train".into(), train.to_string());
    });
    let k = Trainer::resume(&knob, data(&ds), train_opts(None).0, ResumeOverrides::default()).unwrap();
    assert_eq!((k.resolved_train().ema_decay, k.resolved_train().ema_tau), (Some(0.9375), Some(3.2)));
    drop(k);

    let last_b = dir_b.join("weights/last.folo");
    let mut b =
        Trainer::resume(&last_b, data(&ds), train_opts(Some(&dir_b)).0, ResumeOverrides::default()).unwrap();
    assert_eq!(b.run().unwrap().status, RunStatus::Completed);
    let last_a = dir_a.join("weights/last.folo");
    let c = ModelFile::open(&last_a).unwrap().checkpoint().unwrap().ema.unwrap();
    assert_eq!((c.decay, c.tau), (0.9375, 3.2));
    assert!(ckpt_tensors(&last_a).iter().any(|(n, _)| n.starts_with("ema.")));
    assert_ckpts_eq(&last_a, &last_b, "ema resume");
    assert_eq!(ModelFile::open(&last_b).unwrap().checkpoint().unwrap().ema.unwrap(), c);
}

#[test]
fn pc_pema_resumes_bit_exactly() {
    let ds = shapes(4, 1, 64);
    let cfg = TrainConfig {
        batch: 2,
        nbs: 2,
        ema_mode: folo_nn::EmaMode::Power,
        device: "cpu".into(),
        ..micro_config(2)
    };
    let (dir_a, dir_b) = (run_dir("pema-a"), run_dir("pema-b"));
    let (opts_a, log_a) = train_opts(Some(&dir_a));
    assert_eq!(
        Trainer::new(cfg.clone(), data(&ds), opts_a).unwrap().run().unwrap().status,
        RunStatus::Completed
    );
    assert!(log_messages(&log_a).iter().any(|m| m.contains("EMA PC-PEMA")));

    let tr = Trainer::new(cfg.clone(), data(&ds), train_opts(None).0).unwrap();
    assert_eq!((tr.resolved_train().ema_decay, tr.resolved_train().ema_tau), (None, None));
    let api_res = cfg.resolved_train(4, 1);
    assert_eq!((api_res.ema_decay, api_res.ema_tau), (None, None));
    let mut cfg_json =
        serde_json::json!({ "resolved": api_res, "train": serde_json::to_value(&cfg).unwrap() });
    let back = folo_vision::train::ResolvedOptim::from_run_config(&cfg_json).unwrap();
    assert_eq!((back.ema_decay, back.ema_tau), (None, None));
    cfg_json["resolved"].as_object_mut().unwrap().retain(|k, _| !k.starts_with("ema_"));
    let back2 = folo_vision::train::ResolvedOptim::from_run_config(&cfg_json).unwrap();
    assert_eq!((back2.ema_decay, back2.ema_tau), (None, None));

    let stopped = TrainOptions { after_epoch: Some(Box::new(StopAfter(1))), ..train_opts(Some(&dir_b)).0 };
    assert_eq!(Trainer::new(cfg, data(&ds), stopped).unwrap().run().unwrap().status, RunStatus::Stopped);
    let last_b = dir_b.join("weights/last.folo");
    let mut b =
        Trainer::resume(&last_b, data(&ds), train_opts(Some(&dir_b)).0, ResumeOverrides::default()).unwrap();
    assert_eq!(b.run().unwrap().status, RunStatus::Completed);
    let last_a = dir_a.join("weights/last.folo");
    let ca = ModelFile::open(&last_a).unwrap().checkpoint().unwrap().ema.unwrap();
    assert!(ca.power.is_some());
    assert_eq!(ModelFile::open(&last_b).unwrap().checkpoint().unwrap().ema.unwrap(), ca);
    assert_ckpts_eq(&last_a, &last_b, "pc-pema resume");
}
