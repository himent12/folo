//! `GET /api/runs/{id}/cli` of runs made under older recipes: the command repeats the `auto` rule and the warmup
//! floor the run trained with, read from its `config.json` or, for a cloud run (no `config.json` here), from its
//! checkpoint's `folo.train`.

use std::collections::BTreeMap;
use std::path::Path;

use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::harness::{app, get, ok, store};

/// A stopped run folder as a server writes it (`run.json`), for a dataset at `data`; no training needed.
fn write_run(dir: &Path, id: &str, data: &Path) {
    write_run_from(dir, id, data, None);
}

/// [`write_run`] of a run that started from `weights` (a published name), when given.
fn write_run_from(dir: &Path, id: &str, data: &Path, weights: Option<&str>) {
    std::fs::create_dir_all(dir.join("weights")).unwrap();
    let config: TrainConfig = serde_json::from_value(
        json!({ "dataset_id": "ds_legacy", "epochs": 3, "imgsz": 64, "weights": weights }),
    )
    .unwrap();
    let run = json!({
        "id": id, "name": id, "status": "stopped", "config": config, "created": "2026-11-01T00:00:00Z",
        "epoch": 1, "epochs": 3, "step": 1, "steps_per_epoch": 1, "device": "cpu",
    });
    let data = folo_api::json::path(data);
    let file = json!({ "run": run, "dataset": { "id": "ds_legacy", "name": "legacy", "path": data, "format": "yolo" } });
    std::fs::write(dir.join("run.json"), file.to_string()).unwrap();
}

/// A checkpoint-shaped file whose header carries `folo.train` (the cloud mirror copies only `weights/*.folo`).
fn write_checkpoint(path: &Path, train: &Value) {
    let meta = BTreeMap::from([("folo.train".to_string(), train.to_string())]);
    let t = folo_core::Tensor::from_vec(vec![0f32], [1]).unwrap();
    folo_nn::io::safetensors::write_file(path, Some(&meta), &[("w".into(), t)]).unwrap();
}

/// A short `auto` run made under rule 3 with a `config.json` from before `warmup_floor` repeats with both
/// `--set auto_rule=3` and `--set warmup_floor=100`; a cloud run with no `config.json` reads the same keys from
/// `weights/last.folo` (missing `auto_rule`: rule 1; its own floor 0: no `--set`).
#[tokio::test(flavor = "multi_thread")]
async fn old_runs_repeat_with_their_recipe() {
    let t = TestDir::new("runs-cli-recipe");
    let home = t.join("home");
    let runs = home.join("runs");
    let data = t.join("data");
    std::fs::create_dir_all(&data).unwrap();

    let legacy = runs.join("run_legacy");
    write_run(&legacy, "run_legacy", &data);
    let config = json!({ "train": { "dataset_id": "ds_legacy", "epochs": 3, "auto_rule": 3 } });
    std::fs::write(legacy.join("config.json"), config.to_string()).unwrap();

    let cloud = runs.join("run_cloud");
    write_run(&cloud, "run_cloud", &data);
    write_checkpoint(&cloud.join("weights").join("last.folo"), &json!({ "epochs": 3, "warmup_floor": 0 }));

    let s = store(&home);
    let app = app(&s);
    let sets = |c: &CliCommand| -> Vec<String> {
        c.argv.windows(2).filter(|w| w[0] == "--set").map(|w| w[1].clone()).collect()
    };
    let c: CliCommand = ok(&app, get("/api/runs/run_legacy/cli")).await;
    assert_eq!(sets(&c), ["auto_rule=3", "warmup_floor=100"], "{}", c.cli);
    let c: CliCommand = ok(&app, get("/api/runs/run_cloud/cli")).await;
    assert_eq!(sets(&c), ["auto_rule=1"], "{}", c.cli);
}

/// A fine-tune recorded before `transfer` and `ema_run_fraction` existed (its config.json has neither) repeats from
/// its weights with `--set ema_run_fraction=0`, the default EMA it trained with; one recorded with today's fraction
/// gets no EMA pin.
#[tokio::test(flavor = "multi_thread")]
async fn old_fine_tunes_repeat_with_the_default_ema() {
    let t = TestDir::new("runs-cli-ema");
    let home = t.join("home");
    let data = t.join("data");
    std::fs::create_dir_all(&data).unwrap();
    for (id, train) in [
        ("run_old", json!({ "dataset_id": "ds_legacy", "epochs": 3, "auto_rule": 5, "warmup_floor": 0 })),
        (
            "run_new",
            json!({ "dataset_id": "ds_legacy", "epochs": 3, "auto_rule": 5, "warmup_floor": 0,
                    "transfer": true, "ema_run_fraction": 0.25 }),
        ),
    ] {
        let dir = home.join("runs").join(id);
        write_run_from(&dir, id, &data, Some("folo-n-coco-v5"));
        std::fs::write(dir.join("config.json"), json!({ "train": train }).to_string()).unwrap();
    }
    let s = store(&home);
    let app = app(&s);
    let sets = |c: &CliCommand| -> Vec<String> {
        c.argv.windows(2).filter(|w| w[0] == "--set").map(|w| w[1].clone()).collect()
    };
    let c: CliCommand = ok(&app, get("/api/runs/run_old/cli")).await;
    assert!(c.argv.iter().any(|a| a == "--weights"), "{}", c.cli);
    assert_eq!(sets(&c), ["ema_run_fraction=0"], "{}", c.cli);
    let c: CliCommand = ok(&app, get("/api/runs/run_new/cli")).await;
    assert!(sets(&c).is_empty(), "{}", c.cli);
}

/// An `auto` rule-5 run that trained as a transfer run but whose command has no `--weights` (continued from an
/// imported checkpoint) repeats with `--set auto_rule=4` (plus its own `musgd` weights when they are not the
/// defaults): the same optimizer with the MuSGD step weights it used, not rule 5's from-scratch ones; a rule-5 run
/// from scratch gets no `--set`.
#[tokio::test(flavor = "multi_thread")]
async fn transfer_runs_without_weights_keep_their_musgd_weights() {
    let t = TestDir::new("runs-cli-transfer");
    let home = t.join("home");
    let data = t.join("data");
    std::fs::create_dir_all(&data).unwrap();
    let custom = json!({ "muon": 0.3, "sgd": 0.7, "cls_lr": 3.0 });
    let default = json!({ "muon": 0.2, "sgd": 1.0, "cls_lr": 3.0 });
    for (id, transfer, musgd) in
        [("run_tuned", true, &default), ("run_custom", true, &custom), ("run_scratch", false, &custom)]
    {
        let dir = home.join("runs").join(id);
        write_run(&dir, id, &data);
        let train = json!({ "dataset_id": "ds_legacy", "epochs": 3, "auto_rule": 5, "warmup_floor": 0,
                            "ema_run_fraction": 0.25, "transfer": transfer, "musgd": musgd });
        std::fs::write(dir.join("config.json"), json!({ "train": train }).to_string()).unwrap();
    }
    let s = store(&home);
    let app = app(&s);
    let sets = |c: &CliCommand| -> Vec<String> {
        c.argv.windows(2).filter(|w| w[0] == "--set").map(|w| w[1].clone()).collect()
    };
    let c: CliCommand = ok(&app, get("/api/runs/run_tuned/cli")).await;
    assert_eq!(sets(&c), ["auto_rule=4"], "{}", c.cli);
    let c: CliCommand = ok(&app, get("/api/runs/run_custom/cli")).await;
    assert_eq!(sets(&c), ["auto_rule=4", "musgd.muon=0.3", "musgd.sgd=0.7"], "{}", c.cli);
    let c: CliCommand = ok(&app, get("/api/runs/run_scratch/cli")).await;
    assert!(sets(&c).is_empty(), "{}", c.cli);
}

/// `GET /api/runs/{id}/cli` on `folo2-*` runs:
/// - legacy scratch/fine-tune runs pin their pre-v2 recipe keys (and `auto_rule=5` only on scratch);
/// - legacy transfer without `--weights` downgrades cleanly to a single `auto_rule=4`;
/// - new v2 runs emit no extra `--set` pins;
/// - continued checkpoints whose request optimizer differs from the recorded optimizer use the recorded
///   optimizer for both `--optimizer` and recipe comparison (never combining `--optimizer adamw` with
///   `--set cautious_wd=true`);
/// - recorded explicit `wd_eff` is preserved via `--set wd_eff=...`.
#[tokio::test(flavor = "multi_thread")]
async fn folo2_runs_repeat_with_recorded_recipe_optimizer_and_wd_eff() {
    let t = TestDir::new("runs-cli-folo2");
    let home = t.join("home");
    let data = t.join("data");
    std::fs::create_dir_all(&data).unwrap();

    let write_run_with = |id: &str, cfg_json: Value, weights_path: Option<&Path>| {
        let dir = home.join("runs").join(id);
        std::fs::create_dir_all(dir.join("weights")).unwrap();
        let config: TrainConfig = serde_json::from_value(cfg_json).unwrap();
        let run = json!({
            "id": id, "name": id, "status": "stopped", "config": config, "created": "2026-11-01T00:00:00Z",
            "epoch": 1, "epochs": 3, "step": 1, "steps_per_epoch": 1, "device": "cpu",
        });
        let data_s = folo_api::json::path(&data);
        let mut file = json!({
            "run": run,
            "dataset": { "id": "ds_legacy", "name": "legacy", "path": data_s, "format": "yolo" },
            "arch_override": "folo2-n",
        });
        if let Some(wp) = weights_path {
            file.as_object_mut().unwrap().insert("weights".into(), json!(folo_api::json::path(wp)));
        }
        std::fs::write(dir.join("run.json"), file.to_string()).unwrap();
        dir
    };

    // 1. Legacy folo2 scratch (rule 5, pre-recipe defaults).
    let d1 = write_run_with(
        "run_v2_legacy_scratch",
        json!({ "dataset_id": "ds_legacy", "epochs": 3, "imgsz": 64 }),
        None,
    );
    let mut legacy =
        folo_vision::TrainConfig { arch: "folo2-n".into(), ..folo_vision::TrainConfig::default() };
    legacy.auto_rule = 5;
    std::fs::write(d1.join("config.json"), json!({ "train": legacy }).to_string()).unwrap();

    // 2. Legacy folo2 fine-tune with `--weights` pointing to a staged v2 fixture (rule 5, pre-recipe defaults).
    let v2_seed = t.join("seed_folo2n.folo");
    write_checkpoint(&v2_seed, &json!({ "arch": "folo2-n" }));
    let d2 = write_run_with(
        "run_v2_legacy_ft",
        json!({ "dataset_id": "ds_legacy", "epochs": 3, "imgsz": 64, "weights": "m_v2seed" }),
        Some(&v2_seed),
    );
    let mut legacy_ft = legacy.clone();
    legacy_ft.transfer = true;
    std::fs::write(d2.join("config.json"), json!({ "train": legacy_ft }).to_string()).unwrap();

    // 3. Legacy folo2 transfer without `--weights` (rule 5 -> single auto_rule=4).
    let d3 = write_run_with(
        "run_v2_legacy_transfer",
        json!({ "dataset_id": "ds_legacy", "epochs": 3, "imgsz": 64 }),
        None,
    );
    std::fs::write(d3.join("config.json"), json!({ "train": legacy_ft }).to_string()).unwrap();

    // 4. Current folo2 scratch (rule 6, new recipe defaults -> no extra --set).
    let d4 =
        write_run_with("run_v2_new", json!({ "dataset_id": "ds_legacy", "epochs": 3, "imgsz": 64 }), None);
    let current = folo_vision::TrainConfig::for_arch("folo2-n");
    std::fs::write(d4.join("config.json"), json!({ "train": current }).to_string()).unwrap();

    // 5. Continued rule-6 Auto checkpoint requested with `optimizer: adamw` (request differs from recorded).
    let d5 = write_run_with(
        "run_v2_cont_opt_mismatch",
        json!({ "dataset_id": "ds_legacy", "epochs": 3, "imgsz": 64, "optimizer": "adamw" }),
        None,
    );
    std::fs::write(d5.join("config.json"), json!({ "train": current }).to_string()).unwrap();

    // 6. Continued v2 checkpoint with explicit `wd_eff=0.006` and `weight_decay=0.0005`.
    let d6 =
        write_run_with("run_v2_wd_eff", json!({ "dataset_id": "ds_legacy", "epochs": 3, "imgsz": 64 }), None);
    let mut with_wd_eff = current.clone();
    with_wd_eff.weight_decay = 0.0005;
    with_wd_eff.wd_eff = Some(0.006);
    std::fs::write(d6.join("config.json"), json!({ "train": with_wd_eff }).to_string()).unwrap();

    // 7. Continued v2 checkpoint trained with named AdamW at `lr0=0.001`, requested with default `auto` / `0.01`.
    let d7 = write_run_with(
        "run_v2_cont_named_lr",
        json!({ "dataset_id": "ds_legacy", "epochs": 3, "imgsz": 64 }),
        None,
    );
    let mut named_adam = folo_vision::TrainConfig::for_arch_and_optimizer(
        "folo2-n",
        folo_vision::train::OptimizerChoice::Adamw,
    );
    named_adam.lr0 = 0.001;
    std::fs::write(d7.join("config.json"), json!({ "train": named_adam }).to_string()).unwrap();

    let s = store(&home);
    let app = app(&s);
    let sets = |c: &CliCommand| -> Vec<String> {
        c.argv.windows(2).filter(|w| w[0] == "--set").map(|w| w[1].clone()).collect()
    };

    let c1: CliCommand = ok(&app, get("/api/runs/run_v2_legacy_scratch/cli")).await;
    assert!(c1.cli.contains("--model folo2-n"), "{}", c1.cli);
    let s1 = sets(&c1);
    for needle in [
        "musgd.geo=legacy",
        "loss.tal.eps_free=false",
        "loss.box_loss=ciou",
        "loss.box_gain=7.5",
        "decoupled_wd=false",
        "cautious_wd=false",
        "weight_decay=0.0005",
        "auto_rule=5",
    ] {
        assert!(s1.iter().any(|x| x == needle), "missing {needle} in {s1:?}");
    }

    let c2: CliCommand = ok(&app, get("/api/runs/run_v2_legacy_ft/cli")).await;
    assert!(
        c2.argv.iter().any(|a| a == "--weights") && !c2.argv.iter().any(|a| a == "--model"),
        "{}",
        c2.cli
    );
    let s2 = sets(&c2);
    assert!(
        !s2.iter().any(|x| x.starts_with("auto_rule=")),
        "transfer with --weights needs no auto_rule=5: {s2:?}"
    );
    assert!(s2.iter().any(|x| x == "loss.box_loss=ciou"), "{s2:?}");

    let c3: CliCommand = ok(&app, get("/api/runs/run_v2_legacy_transfer/cli")).await;
    let s3 = sets(&c3);
    assert_eq!(s3.iter().filter(|x| x.starts_with("auto_rule=")).count(), 1, "{s3:?}");
    assert!(s3.iter().any(|x| x == "auto_rule=4"), "{s3:?}");

    let c4: CliCommand = ok(&app, get("/api/runs/run_v2_new/cli")).await;
    assert!(c4.cli.contains("--model folo2-n"), "{}", c4.cli);
    assert!(sets(&c4).is_empty(), "new v2 run should emit no extra --set: {}", c4.cli);

    let c5: CliCommand = ok(&app, get("/api/runs/run_v2_cont_opt_mismatch/cli")).await;
    assert!(!c5.cli.contains("--optimizer adamw"), "must use recorded auto optimizer: {}", c5.cli);
    assert!(sets(&c5).is_empty(), "recorded rule-6 Auto matches defaults cleanly: {}", c5.cli);

    let c6: CliCommand = ok(&app, get("/api/runs/run_v2_wd_eff/cli")).await;
    let s6 = sets(&c6);
    assert_eq!(s6, ["weight_decay=0.0005", "wd_eff=0.006"], "{}", c6.cli);

    let c7: CliCommand = ok(&app, get("/api/runs/run_v2_cont_named_lr/cli")).await;
    assert!(c7.cli.contains("--optimizer adamw"), "{}", c7.cli);
    assert!(c7.cli.contains("--lr0 0.001"), "{}", c7.cli);
    assert!(sets(&c7).is_empty(), "recorded AdamW matches AdamW v2 defaults: {}", c7.cli);
}
