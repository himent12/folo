//! Unit tests of the `folo train` command of a run.

use super::*;
use folo_test_support::TestDir;
use serde_json::json;

fn cfg() -> TrainConfig {
    serde_json::from_value(json!({ "dataset_id": "ds_1" })).unwrap()
}
fn write_cfg(dir: &std::path::Path, train: serde_json::Value) {
    std::fs::write(dir.join("config.json"), json!({ "train": train }).to_string()).unwrap();
}

#[test]
fn swarm_command_inherits_the_head_of_registered_weights() {
    let dir = TestDir::new("cli-compact-swarm");
    let mut c: TrainConfig = serde_json::from_value(json!({
        "dataset_id":"ds_1", "weights":"m_1",
        "compute":{"connection_id":"cc_1", "offer_id":"L4", "swarm_size":2}
    }))
    .unwrap();
    let arch = Some("folo-n");
    let mut recorded = folo_vision::TrainConfig::from_api_with_arch(&c, arch).unwrap();
    recorded.compact_box = Some(true);
    recorded.cls_channels = Some(80);
    let recipe = |c: &TrainConfig| {
        let base = train_command(c, "/data", DatasetFormat::Auto, None);
        with_recorded_v2_recipe(base, c, arch, &dir)
    };
    // Every run from weights records their DFL margin, 0 for most.
    for margin in [0, 2] {
        recorded.dfl_margin = Some(margin);
        write_cfg(&dir, serde_json::to_value(&recorded).unwrap());
        c.weights = Some("m_1".into());
        let cmd = with_swarm_options(recipe(&c), &c, arch, None).unwrap();
        assert!(cmd.cli.contains("--weights m_1"));
        assert!(!cmd.cli.contains("--set"), "{}", cmd.cli);
        c.weights = None;
        let without_weights = recipe(&c).cli;
        assert!(without_weights.contains("compact_box=true"));
        assert!(without_weights.contains("cls_channels=80"));
        assert_eq!(without_weights.contains("dfl_margin=2"), margin == 2);
        assert!(!without_weights.contains("dfl_margin=0"));
    }
}

#[test]
fn swarm_cli_refuses_settings_that_only_the_api_can_repeat() {
    let c: TrainConfig = serde_json::from_value(serde_json::json!({
        "dataset_id":"ds_1", "compute":{"connection_id":"cc_1", "offer_id":"L4", "swarm_size":2}
    }))
    .unwrap();
    let cli = |c: &TrainConfig, arch| {
        let cmd = train_command(c, "/data", DatasetFormat::Auto, None);
        with_swarm_options(cmd, c, arch, None)
    };
    assert!(cli(&c, None).is_ok());
    assert!(cli(&c, Some("folo2-n")).unwrap_err().body.message.contains("v2"));
    let with_override = TrainConfig { patience: Some(5), ..c.clone() };
    assert!(cli(&with_override, None).unwrap_err().body.message.contains("--patience"));

    let dir = TestDir::new("cli-swarm-classes");
    for names in [["car", "id:3"], ["-1", "car"], ["car", "a,b"]] {
        let run = folo_vision::TrainConfig {
            classes: Some(names.map(String::from).to_vec()),
            ..folo_vision::TrainConfig::for_arch("folo-n")
        };
        write_cfg(&dir, serde_json::to_value(run).unwrap());
        let cmd =
            with_recorded_v2_recipe(train_command(&c, "/data", DatasetFormat::Auto, None), &c, None, &dir);
        assert!(with_swarm_options(cmd, &c, None, None).is_err(), "{names:?}");
    }
}

#[test]
fn defaults_quoting_and_unknown_optimizer() {
    let mut c = cfg();
    assert_eq!(
        train_command(&c, "D:/data/fasteners", DatasetFormat::Auto, None).cli,
        "folo train --data D:/data/fasteners"
    );
    (c.name, c.amp, c.augment.hsv) = ("fasteners n".into(), true, [0.0, 0.5, 0.25]);
    let cmd = train_command(&c, "C:/Users/a b/data", DatasetFormat::Coco, Some("folo-n"));
    assert_eq!(
        cmd.cli,
        "folo train --data 'C:/Users/a b/data' --format coco --weights folo-n --name 'fasteners n' --head o2m --hsv '0,0.5,0.25' --amp"
    );
    assert_eq!(cmd.argv[3], "C:/Users/a b/data");
    c.name = "--amp".into();
    assert!(train_command(&c, "d", DatasetFormat::Auto, None).argv.contains(&"--name=--amp".to_string()));

    let mut sched = cfg();
    (sched.cos_lr, sched.lrf, sched.warmup_epochs, sched.patience) =
        (Some(false), Some(0.01), Some(3.0), Some(100));
    assert_eq!(train_command(&sched, "D:/d", DatasetFormat::Auto, None).cli, "folo train --data D:/d");
    (sched.cos_lr, sched.lrf, sched.warmup_epochs, sched.patience) =
        (Some(true), Some(0.05), Some(1.5), Some(25));
    assert_eq!(
        train_command(&sched, "D:/d", DatasetFormat::Auto, None).cli,
        "folo train --data D:/d --lrf 0.05 --warmup-epochs 1.5 --patience 25 --cos-lr"
    );

    for o in [Optimizer::Auto, Optimizer::Sgd, Optimizer::Adamw, Optimizer::Musgd] {
        c.optimizer = o;
        assert!(check_optimizer(&c).is_ok());
    }
    c.optimizer = serde_json::from_value(json!("lion")).unwrap();
    let e = check_optimizer(&c).unwrap_err().body;
    assert!(e.code == "invalid_config" && e.message.contains("optimizer is unknown"));

    for (raw, want) in [
        ("D:/a-b_c.folo", "D:/a-b_c.folo"),
        ("a b", "'a b'"),
        ("0,0.5", "'0,0.5'"),
        ("O'Brien $HOME", "'O''Brien $HOME'"),
        ("it\u{2019}s", "'it\u{2019}\u{2019}s'"),
        ("", "''"),
    ] {
        assert_eq!(quote(raw), want);
    }
}

#[test]
fn recorded_distillation_annealing_requires_an_active_teacher_or_bank() {
    let dir = TestDir::new("cli-distill-anneal");
    for (distill, expected) in [
        (json!({"teacher":"folo-s", "anneal":"cosine", "close_scale":0.25}), Some("distill.anneal=cosine")),
        (json!({"vfm_dir":"features", "vfm_gain":1.0, "anneal":"linear"}), Some("distill.anneal=linear")),
        (json!({"teacher":"folo-s", "anneal":"none"}), None),
        (json!({"anneal":"cosine"}), None),
    ] {
        write_cfg(&dir, json!({"distill":distill}));
        let base = train_command(&cfg(), "data", DatasetFormat::Auto, None);
        let cmd = with_distill(base, recorded_distill(&dir));
        let settings = cmd.argv.windows(2).filter(|w| w[0] == "--set" && w[1].starts_with("distill.anneal="));
        assert!(settings.map(|w| w[1].as_str()).eq(expected), "{}", cmd.cli);
    }
}

#[test]
fn recorded_pins_and_checkpoint_fallback() {
    let dir = TestDir::new("cli-recorded");
    let mut c = cfg();
    let base = |c: &TrainConfig| train_command(c, "D:/coco", DatasetFormat::Coco, None);
    let tune = || train_command(&c, "D:/bccd", DatasetFormat::Yolo, Some("folo-n"));
    let tv = folo_vision::TrainConfig::default();

    // Missing config.json -> None; legacy config.json -> legacy defaults.
    assert_eq!(
        (recorded_auto_rule(&dir), recorded_warmup_floor(&dir), recorded_ema_run_fraction(&dir)),
        (None, None, None)
    );
    assert_eq!(with_distill(base(&c), recorded_distill(&dir)).cli, base(&c).cli);
    write_cfg(&dir, json!({ "epochs": 300, "transfer": true }));
    assert_eq!(
        (
            recorded_auto_rule(&dir),
            recorded_warmup_floor(&dir),
            recorded_ema_run_fraction(&dir),
            recorded_distill(&dir)
        ),
        (Some(1), Some(100), Some(0.0), None)
    );
    write_cfg(
        &dir,
        json!({ "auto_rule": 2, "ema_run_fraction": 0.1, "distill": { "teacher": "folo-s", "cls_gain": 0.5, "dfl_gain": 1.5, "temperature": 2.0 } }),
    );
    assert_eq!((recorded_auto_rule(&dir), recorded_ema_run_fraction(&dir)), (Some(2), Some(0.1)));
    assert_eq!(
        with_distill(base(&c), recorded_distill(&dir)).cli,
        "folo train --data D:/coco --format coco --teacher folo-s --set distill.temperature=2"
    );
    let mut weighted_d = folo_vision::DistillConfig::new("t1.folo,t2.folo");
    weighted_d.teacher_weights = Some(vec![0.6, 0.4]);
    assert_eq!(
        with_distill(base(&c), Some(weighted_d)).cli,
        "folo train --data D:/coco --format coco --teacher 't1.folo,t2.folo' --set 'distill.teacher_weights=[0.6,0.4]'"
    );
    let pyramid = folo_vision::DistillConfig {
        vfm_p3_gain: 0.25,
        vfm_rel_gain: 0.75,
        ..folo_vision::DistillConfig::new_vfm("D:/vfm", 0.0)
    };
    assert_eq!(
        with_distill(base(&c), Some(pyramid)).cli,
        "folo train --data D:/coco --format coco --vfm-dir D:/vfm --set distill.vfm_gain=0 --set distill.vfm_p3_gain=0.25 --set distill.vfm_rel_gain=0.75"
    );
    assert_eq!(
        with_distill(base(&c), Some(folo_vision::DistillConfig::new_vfm("D:/vfm", 0.5))).cli,
        "folo train --data D:/coco --format coco --vfm-dir D:/vfm --set distill.vfm_gain=0.5"
    );
    assert_eq!(
        with_distill(base(&c), Some(folo_vision::DistillConfig::new_vfm_dual("D:/vfm", 1.0, 0.5))).cli,
        "folo train --data D:/coco --format coco --vfm-dir D:/vfm --set distill.vfm_p4_gain=0.5"
    );
    assert_eq!(
        with_distill(base(&c), Some(folo_vision::DistillConfig::new_vfm_dual("D:/vfm", 0.0, 0.5))).cli,
        "folo train --data D:/coco --format coco --vfm-dir D:/vfm --set distill.vfm_gain=0 --set distill.vfm_p4_gain=0.5"
    );

    // Auto rule, warmup floor, EMA window, and auto-batch pinning.
    assert_eq!(
        with_auto_rule(base(&c), &c, Some(1)).cli,
        "folo train --data D:/coco --format coco --set auto_rule=1"
    );
    assert_eq!(with_auto_rule(base(&c), &c, Some(tv.auto_rule)).cli, base(&c).cli);
    assert_eq!(with_auto_rule(base(&c), &c, None).cli, base(&c).cli);
    assert!(
        with_warmup_floor(base(&c), Some(100)).argv.ends_with(&["--set".into(), "warmup_floor=100".into()])
    );
    assert_eq!(with_warmup_floor(base(&c), Some(tv.warmup_floor)).cli, base(&c).cli);
    assert!(
        with_ema_run_fraction(tune(), Some(0.0))
            .argv
            .ends_with(&["--set".into(), "ema_run_fraction=0".into()])
    );
    assert_eq!(with_ema_run_fraction(tune(), Some(tv.ema_run_fraction)).cli, tune().cli);
    assert_eq!(with_ema_run_fraction(base(&c), Some(0.0)).cli, base(&c).cli);

    let opts = crate::store::AutoBatchOptions { enabled: true, target_utilization: Some(0.75) };
    assert_eq!(
        with_auto_batch(base(&c), &c, Some(opts)).cli,
        "folo train --data D:/coco --format coco --batch auto --auto-batch-target 0.75"
    );
    let mut custom = cfg();
    custom.batch = 24;
    assert_eq!(
        with_auto_batch(base(&custom), &custom, Some(opts)).cli,
        "folo train --data D:/coco --format coco --batch 24 --set auto_batch=true --auto-batch-target 0.75"
    );

    c.optimizer = Optimizer::Sgd;
    assert_eq!(with_auto_rule(base(&c), &c, Some(1)).cli, base(&c).cli);

    // Checkpoint header fallback when config.json is absent.
    let ckpt_dir = TestDir::new("cli-recipe-checkpoint");
    std::fs::create_dir_all(ckpt_dir.join("weights")).unwrap();
    let ckpt = |file: &str, train: serde_json::Value| {
        let meta = std::collections::BTreeMap::from([("folo.train".to_string(), train.to_string())]);
        let t = folo_core::Tensor::from_vec(vec![0f32], [1]).unwrap();
        folo_nn::io::safetensors::write_file(
            &ckpt_dir.join("weights").join(file),
            Some(&meta),
            &[("w".into(), t)],
        )
        .unwrap();
    };
    ckpt("best.folo", json!({ "auto_rule": 2 }));
    assert_eq!((recorded_auto_rule(&ckpt_dir), recorded_warmup_floor(&ckpt_dir)), (Some(2), Some(100)));
    ckpt(
        "last.folo",
        json!({ "auto_rule": 4, "warmup_floor": 0, "distill": {"teacher":"folo-s", "anneal":"cosine"} }),
    );
    assert!(with_distill(base(&c), recorded_distill(&ckpt_dir)).cli.ends_with("--set distill.anneal=cosine"));
    assert_eq!((recorded_auto_rule(&ckpt_dir), recorded_warmup_floor(&ckpt_dir)), (Some(4), Some(0)));
    let mut recipe = folo_vision::TrainConfig::from_api_with_arch(&c, None).unwrap();
    recipe.augment.scale_min = Some(0.2);
    recipe.augment.scale_max = Some(2.0);
    recipe.augment.decay_epochs = 6;
    let recorded = serde_json::to_value(recipe).unwrap();
    ckpt("last.folo", recorded.clone());
    write_cfg(&dir, recorded);
    for source in [&dir, &ckpt_dir] {
        let cmd = with_recorded_v2_recipe(base(&c), &c, None, source);
        assert_eq!(
            cmd.cli,
            format!(
                "{} --set augment.scale_min=0.2 --set augment.scale_max=2 --set augment.decay_epochs=6",
                base(&c).cli
            )
        );
    }
    write_cfg(&ckpt_dir, json!({ "auto_rule": 3, "warmup_floor": 50 }));
    assert_eq!((recorded_auto_rule(&ckpt_dir), recorded_warmup_floor(&ckpt_dir)), (Some(3), Some(50)));
}

// folo-cli's tests change every recorded setting and parse the command.
#[test]
fn recorded_settings_are_pinned_where_they_count() {
    let dir = TestDir::new("cli-recorded-settings");
    let c = cfg();
    let pins = |weights: Option<&str>, change: &dyn Fn(&mut folo_vision::TrainConfig)| {
        let mut run = folo_vision::TrainConfig::for_arch("folo-n");
        change(&mut run);
        write_cfg(&dir, serde_json::to_value(run).unwrap());
        let base = train_command(&c, "D:/coco", DatasetFormat::Coco, weights);
        let cmd = with_recorded_v2_recipe(base.clone(), &c, None, &dir);
        assert_eq!(cmd.cli, shell_join(&cmd.argv));
        cmd.argv[base.argv.len()..].iter().filter(|a| *a != "--set").cloned().collect::<Vec<_>>()
    };
    let set = |r: &mut folo_vision::TrainConfig| {
        (r.nbs, r.clip_grad_norm, r.augment.degrees, r.loss.cls_gain) = (16, 1.0, 5.0, 0.7);
    };
    let want = ["nbs=16", "clip_grad_norm=1", "augment.degrees=5", "loss.cls_gain=0.7"];
    assert_eq!(pins(None, &set), want);

    // Windows PowerShell 5.1 would drop the quotes of `classes=["car","id:3"]`.
    let classes = |names: &'static [&'static str]| {
        move |r: &mut folo_vision::TrainConfig| {
            r.classes = Some(names.iter().map(|n| n.to_string()).collect())
        }
    };
    assert_eq!(pins(None, &classes(&["traffic light", "id:3"])), ["--classes", "traffic light,id:3"]);
    assert_eq!(pins(None, &classes(&["car", "a,b"])), [r#"classes=["car","a,b"]"#]);
    assert_eq!(pins(None, &classes(&["-1", "car"])), ["--classes=-1,car"]);

    // `auto` ignores the MuSGD weights from scratch since rule 5.
    let musgd = |rule| {
        move |r: &mut folo_vision::TrainConfig| (r.auto_rule, r.musgd.muon, r.musgd.sgd) = (rule, 0.3, 0.7)
    };
    let muon = ["musgd.muon=0.3", "musgd.sgd=0.7"];
    assert!(pins(None, &musgd(5)).is_empty());
    assert_eq!(pins(Some("folo-n"), &musgd(5)), muon);
    assert_eq!(pins(None, &musgd(4)), muon);

    // Auto-batch chose this validation batch for the machine of the run.
    assert!(pins(None, &|r| (r.auto_batch, r.val_batch) = (true, 48)).is_empty());
    assert_eq!(pins(None, &|r| r.val_batch = 48), ["val_batch=48"]);
    assert!(
        pins(None, &|r| (r.workers, r.trackers.webhook) = (99, Some("http://h/secret".into()))).is_empty()
    );
}

#[test]
fn settings_that_act_on_weights_need_them() {
    let dir = TestDir::new("cli-weights-settings");
    let mut c = cfg();
    let command_of = |c: &TrainConfig, weights, run: &folo_vision::TrainConfig| {
        write_cfg(&dir, serde_json::to_value(run).unwrap());
        run_command(c, &dir, "data", DatasetFormat::Auto, weights, Some("folo-n"), None)
    };
    let command = |weights, run: &folo_vision::TrainConfig| command_of(&cfg(), weights, run);
    let mut run = folo_vision::TrainConfig::for_arch("folo-n");
    (run.transfer_bias_lr_cap, run.transfer_match_classes) = (Some(0.05), true);
    assert_eq!(command(None, &run).unwrap().cli, "folo train --data data");
    let cmd = command(Some("folo-n"), &run).unwrap();
    assert!(cmd.cli.contains("transfer_bias_lr_cap=0.05") && cmd.cli.contains("transfer_match_classes=true"));

    // The trainer refuses LoRA without weights. A name is not a setting.
    c.name = "lora_rank=4".into();
    assert!(command_of(&c, None, &run).unwrap().cli.ends_with("--name lora_rank=4"));
    run.lora_rank = 4;
    let e = command(None, &run).unwrap_err().body;
    assert!(e.code == "invalid_config" && e.message.contains("LoRA"), "{e:?}");
    assert!(command(Some("folo-n"), &run).unwrap().cli.contains("--set lora_rank=4"));
}

// The API config of a run that continued a checkpoint can differ from what it trained with.
#[test]
fn recorded_flags_replace_the_api_config() {
    let dir = TestDir::new("cli-recorded-flags");
    let mut c = cfg();
    (c.name, c.device, c.batch, c.patience) = ("again".into(), "gpu:1".into(), 24, Some(5));
    let mut run = folo_vision::TrainConfig::for_arch("folo-s");
    (run.epochs, run.batch, run.imgsz, run.seed, run.device) = (30, 8, 320, 42, "cpu".into());
    (run.head, run.augment.translate) = (folo_vision::model::HeadMode::O2o, 0.0);
    let command = |c: &TrainConfig, run: &folo_vision::TrainConfig, auto_batch| {
        write_cfg(&dir, serde_json::to_value(run).unwrap());
        run_command(c, &dir, "data", DatasetFormat::Auto, None, Some(&run.arch), auto_batch).unwrap().cli
    };
    assert_eq!(
        command(&c, &run, None),
        "folo train --data data --model folo-s --name again --epochs 30 --batch 8 --imgsz 320 --device gpu:1 --seed 42 \
         --head o2o --translate 0"
    );

    // Auto-batch starts from the requested batch, not from the one it chose.
    run.auto_batch = true;
    let on = crate::store::AutoBatchOptions { enabled: true, target_utilization: None };
    let cli = command(&c, &run, Some(on));
    assert!(cli.contains("--batch 24") && cli.ends_with("--set auto_batch=true"), "{cli}");

    // An optimizer of a newer FOLO is refused, also for a swarm.
    let swarm = json!({ "connection_id": "cc_1", "offer_id": "L4", "swarm_size": 2 });
    for compute in [None, serde_json::from_value(swarm).unwrap()] {
        c.compute = compute;
        write_cfg(&dir, json!({ "optimizer": "new-opt" }));
        let cmd = run_command(&c, &dir, "data", DatasetFormat::Auto, None, None, None);
        assert!(cmd.unwrap_err().body.message.contains("optimizer is unknown"));
    }
}

#[test]
fn folo2_recorded_recipe_pins_only_legacy_differences() {
    let dir = TestDir::new("cli-folo2-recipe");
    let c = cfg();
    let base = || with_arch(train_command(&c, "D:/coco", DatasetFormat::Coco, None), Some("folo2-n"));

    write_cfg(&dir, serde_json::to_value(folo_vision::TrainConfig::for_arch("folo2-n")).unwrap());
    assert_eq!(with_recorded_v2_recipe(base(), &c, Some("folo2-n"), &dir).cli, base().cli);

    let legacy = folo_vision::TrainConfig { arch: "folo2-n".into(), ..folo_vision::TrainConfig::default() };
    write_cfg(&dir, serde_json::to_value(legacy).unwrap());
    let cmd = with_recorded_v2_recipe(base(), &c, Some("folo2-n"), &dir);
    for needle in [
        "musgd.geo=legacy",
        "loss.tal.eps_free=false",
        "loss.box_loss=ciou",
        "loss.box_gain=7.5",
        "loss.dfl_ot_weight=0",
        "decoupled_wd=false",
        "cautious_wd=false",
        "weight_decay=0.0005",
    ] {
        assert!(cmd.cli.contains(needle), "missing {needle} in: {}", cmd.cli);
    }

    let v1_base = train_command(&c, "D:/coco", DatasetFormat::Coco, None);
    let v1_legacy = with_recorded_v2_recipe(v1_base.clone(), &c, Some("folo-n"), &dir);
    assert!(v1_legacy.cli.contains("loss.box_loss=ciou") && v1_legacy.cli.contains("loss.dfl_ot_weight=0"));
    write_cfg(&dir, serde_json::to_value(folo_vision::TrainConfig::for_arch("folo-n")).unwrap());
    assert_eq!(with_recorded_v2_recipe(v1_base.clone(), &c, Some("folo-n"), &dir).cli, v1_base.cli);

    // The other LoRA keys mean nothing without a rank.
    for (rank, pins) in [
        (0, &[][..]),
        (
            4,
            &[
                "lora_rank=4",
                "lora_alpha=8",
                "lora_target=all_conv1x1",
                "lora_train_bn=true",
                "lora_save_adapter=false",
            ],
        ),
    ] {
        let run = folo_vision::TrainConfig {
            lora_rank: rank,
            lora_alpha: 8.0,
            lora_train_bn: true,
            lora_save_adapter: false,
            lora_target: serde_json::from_value(json!("all_conv1x1")).unwrap(),
            ..folo_vision::TrainConfig::for_arch("folo-n")
        };
        write_cfg(&dir, serde_json::to_value(run).unwrap());
        let cmd = with_recorded_v2_recipe(v1_base.clone(), &c, Some("folo-n"), &dir);
        let added = &cmd.argv[v1_base.argv.len()..];
        assert_eq!(added, pins.iter().flat_map(|p| ["--set", *p]).collect::<Vec<_>>());
    }

    let r5_v2 = with_auto_rule(base(), &c, Some(5));
    assert!(r5_v2.cli.ends_with("--set auto_rule=5"), "{}", r5_v2.cli);
    let r5_v2_t = with_transfer(r5_v2, &c, Some(5), Some(true), None);
    assert_eq!(r5_v2_t.argv.iter().filter(|a| a.starts_with("auto_rule=")).count(), 1);
    assert!(r5_v2_t.cli.ends_with("--set auto_rule=4"), "{}", r5_v2_t.cli);
    assert_eq!(with_auto_rule(v1_base.clone(), &c, Some(5)).cli, v1_base.cli);
    assert_eq!(with_auto_rule(base(), &c, Some(6)).cli, base().cli);
    let mut vit_base = base();
    push_set(&mut vit_base, "v2_vit_backbone", "dinov2_s_reg4");
    let vit_base = refresh_cli(vit_base);
    let mut cnx_base = base();
    push_set(&mut cnx_base, "v2_convnext_backbone", "convnext_s");
    assert!(with_auto_rule(cnx_base, &c, Some(6)).cli.ends_with("--set auto_rule=6"));
    assert!(with_auto_rule(vit_base.clone(), &c, Some(6)).cli.ends_with("--set auto_rule=6"));
    // Transfer from `--weights` never elides rule 5/6 (weights can carry a ViT backbone).
    let xfer_cmd = train_command(&c, "D:/coco", DatasetFormat::Coco, Some("vit.folo"));
    assert!(with_auto_rule(xfer_cmd.clone(), &c, Some(5)).cli.ends_with("--set auto_rule=5"));
    assert!(with_auto_rule(xfer_cmd, &c, Some(6)).cli.ends_with("--set auto_rule=6"));
    // Rule-7 ViT transfer without `--weights` skips rewriting to `auto_rule=4` (would undo AdamW).
    let r7_vit_t = with_transfer(vit_base.clone(), &c, Some(7), Some(true), None);
    assert!(!r7_vit_t.cli.contains("auto_rule=4"), "{}", r7_vit_t.cli);
    let r6_vit_t = with_transfer(with_auto_rule(vit_base, &c, Some(6)), &c, Some(6), Some(true), None);
    assert!(r6_vit_t.cli.ends_with("--set auto_rule=4"), "{}", r6_vit_t.cli);

    // Frontier & Vit recipes emit every non-default recipe pin (including explicit ViT overrides).
    for (recipe, extra) in [
        (folo_vision::TrainRecipe::Frontier, &[][..]),
        (
            folo_vision::TrainRecipe::Vit,
            &[
                "v2_vit_backbone=dinov2_s_reg4",
                "v2_sta_rich=true",
                "grad_checkpoint=true",
                "weight_decay=0.05",
                "backbone_lr_scale=0.5",
                "backbone_layer_decay=0.85",
            ][..],
        ),
        (
            folo_vision::TrainRecipe::ConvNeXt,
            &["v2_convnext_backbone=convnext_s", "grad_checkpoint=true", "weight_decay=0.05"][..],
        ),
    ] {
        let rec = folo_vision::TrainConfig::for_recipe("folo2-l", recipe).unwrap();
        write_cfg(&dir, serde_json::to_value(&rec).unwrap());
        let l_base = with_arch(train_command(&c, "D:/coco", DatasetFormat::Coco, None), Some("folo2-l"));
        let rcmd = with_recorded_v2_recipe(l_base, &c, Some("folo2-l"), &dir);
        for needle in [
            "loss.mal_gamma=1.5",
            "loss.golsd_weight=0.5",
            "loss.tal.stal_min_px=16",
            "multi_scale_interval=16",
            "keep_last_epochs=5",
            "ema_mode=power",
            "lr_schedule=cosine",
            "cos_lr=true",
        ]
        .into_iter()
        .chain(extra.iter().copied())
        {
            assert!(rcmd.cli.contains(needle), "missing {needle} in: {}", rcmd.cli);
        }
    }
    // Explicit ViT override matching CNN/flat defaults (`weight_decay=0.004`, `(1.0, 1.0)`) is pinned too.
    let mut vit_flat =
        folo_vision::TrainConfig::for_recipe("folo2-l", folo_vision::TrainRecipe::Vit).unwrap();
    (vit_flat.weight_decay, vit_flat.backbone_lr_scale, vit_flat.backbone_layer_decay) = (0.004, 1.0, 1.0);
    write_cfg(&dir, serde_json::to_value(&vit_flat).unwrap());
    let l_base = with_arch(train_command(&c, "D:/coco", DatasetFormat::Coco, None), Some("folo2-l"));
    let flat_cmd = with_recorded_v2_recipe(l_base, &c, Some("folo2-l"), &dir);
    for needle in ["weight_decay=0.004", "backbone_lr_scale=1", "backbone_layer_decay=1"] {
        assert!(flat_cmd.cli.contains(needle), "missing {needle} in: {}", flat_cmd.cli);
    }

    let mut frontier = folo_vision::TrainConfig::for_arch("folo2-s");
    frontier.v2_plus = Some(true);
    frontier.v2_fdr_loops = Some(1);
    frontier.v2_mhc_neck = Some(true);
    frontier.v2_wide_p5 = Some(true);
    frontier.v2_spatial_pe = Some(true);
    frontier.v2_area_attn = Some(true);
    frontier.v2_aifi_layers = Some(2);
    frontier.v2_fdr_cls_ctx = Some(true);
    frontier.v2_fdr_edge_sample = Some(true);
    frontier.grad_checkpoint = true;
    frontier.v2_sparse_refine_k = Some(300);
    frontier.v2_sparse_refine_layers = Some(2);
    frontier.v2_sparse_refine_iter = Some(true);
    frontier.sparse_aux_gain = 0.5;
    frontier.sparse_cdn_gain = 0.75;
    frontier.sparse_cdn_groups = 3;
    write_cfg(&dir, serde_json::to_value(frontier).unwrap());
    let s_base = with_arch(train_command(&c, "D:/coco", DatasetFormat::Coco, None), Some("folo2-s"));
    let fcmd = with_recorded_v2_recipe(s_base, &c, Some("folo2-s"), &dir);
    for needle in [
        "v2_plus=true",
        "v2_fdr_loops=1",
        "v2_mhc_neck=true",
        "v2_wide_p5=true",
        "v2_spatial_pe=true",
        "v2_area_attn=true",
        "v2_aifi_layers=2",
        "v2_fdr_cls_ctx=true",
        "v2_fdr_edge_sample=true",
        "grad_checkpoint=true",
        "v2_sparse_refine_k=300",
        "v2_sparse_refine_layers=2",
        "v2_sparse_refine_iter=true",
        "sparse_aux_gain=0.5",
        "sparse_cdn_gain=0.75",
        "sparse_cdn_groups=3",
    ] {
        assert!(fcmd.cli.contains(needle), "missing {needle} in: {}", fcmd.cli);
    }

    // Exact comparison against 0.0: tiny non-zero gains like 1e-7 must not be dropped.
    let mut tiny_sparse = folo_vision::TrainConfig::for_arch("folo2-s");
    tiny_sparse.v2_sparse_refine_k = Some(32);
    tiny_sparse.v2_sparse_refine_layers = Some(2);
    tiny_sparse.sparse_aux_gain = 1e-7;
    tiny_sparse.sparse_cdn_gain = 1e-7;
    write_cfg(&dir, serde_json::to_value(tiny_sparse).unwrap());
    let t_base = with_arch(train_command(&c, "D:/coco", DatasetFormat::Coco, None), Some("folo2-s"));
    let tcmd = with_recorded_v2_recipe(t_base, &c, Some("folo2-s"), &dir);
    assert!(
        tcmd.cli.contains("sparse_aux_gain=0.0000001") && tcmd.cli.contains("sparse_cdn_gain=0.0000001"),
        "tiny sparse gains dropped: {}",
        tcmd.cli
    );
}
