//! `GET /api/runs/{id}/cli` of runs made under older recipes: the command repeats the `auto` rule and the warmup
//! floor the run trained with, read from its `config.json` or, for a cloud run, from its checkpoint's `folo.train`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::harness::Http;

fn write_run_with(
    home: &Path,
    id: &str,
    data: &Path,
    cfg_json: Value,
    arch_override: Option<&str>,
    weights_path: Option<&Path>,
    train: Option<&Value>,
) -> PathBuf {
    let dir = home.join("runs").join(id);
    std::fs::create_dir_all(dir.join("weights")).unwrap();
    let config: TrainConfig = serde_json::from_value(cfg_json).unwrap();
    let run = json!({
        "id": id, "name": id, "status": "stopped", "config": config, "created": "2026-11-01T00:00:00Z",
        "epoch": 1, "epochs": 3, "step": 1, "steps_per_epoch": 1, "device": "cpu",
    });
    let mut file = json!({
        "run": run,
        "dataset": { "id": "ds_legacy", "name": "legacy", "path": folo_api::json::path(data), "format": "yolo" },
    });
    if let Some(arch) = arch_override {
        file["arch_override"] = json!(arch);
    }
    if let Some(wp) = weights_path {
        file["weights"] = json!(folo_api::json::path(wp));
    }
    std::fs::write(dir.join("run.json"), file.to_string()).unwrap();
    if let Some(tr) = train {
        std::fs::write(dir.join("config.json"), json!({ "train": tr }).to_string()).unwrap();
    }
    dir
}

fn write_run(home: &Path, id: &str, data: &Path, weights: Option<&str>, train: Option<&Value>) -> PathBuf {
    let cfg = json!({ "dataset_id": "ds_legacy", "epochs": 3, "imgsz": 64, "weights": weights });
    write_run_with(home, id, data, cfg, None, None, train)
}

fn write_checkpoint(path: &Path, train: &Value) {
    let meta = BTreeMap::from([("folo.train".to_string(), train.to_string())]);
    let t = folo_core::Tensor::from_vec(vec![0f32], [1]).unwrap();
    folo_nn::io::safetensors::write_file(path, Some(&meta), &[("w".into(), t)]).unwrap();
}

async fn cli(app: &Http, id: &str) -> CliCommand {
    app.get(&format!("/api/runs/{id}/cli")).await
}

fn sets(c: &CliCommand) -> Vec<String> {
    c.argv.windows(2).filter(|w| w[0] == "--set").map(|w| w[1].clone()).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn old_runs_repeat_with_their_recipe() {
    let t = TestDir::new("runs-cli-recipe");
    let (home, data) = (t.join("home"), t.join("data"));
    std::fs::create_dir_all(&data).unwrap();
    let tr = json!({ "dataset_id": "ds_legacy", "epochs": 3, "auto_rule": 3 });
    write_run(&home, "run_legacy", &data, None, Some(&tr));
    let cloud = write_run(&home, "run_cloud", &data, None, None);
    write_checkpoint(&cloud.join("weights/last.folo"), &json!({ "epochs": 3, "warmup_floor": 0 }));

    let (app, _) = Http::real_cpu(&home);
    assert_eq!(sets(&cli(&app, "run_legacy").await), ["auto_rule=3", "warmup_floor=100"]);
    assert_eq!(sets(&cli(&app, "run_cloud").await), ["auto_rule=1"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn old_fine_tunes_repeat_with_the_default_ema() {
    let t = TestDir::new("runs-cli-ema");
    let (home, data) = (t.join("home"), t.join("data"));
    std::fs::create_dir_all(&data).unwrap();
    for (id, train) in [
        ("run_old", json!({ "dataset_id": "ds_legacy", "epochs": 3, "auto_rule": 5, "warmup_floor": 0 })),
        (
            "run_new",
            json!({ "dataset_id": "ds_legacy", "epochs": 3, "auto_rule": 5, "warmup_floor": 0, "transfer": true, "ema_run_fraction": 0.25 }),
        ),
    ] {
        write_run(&home, id, &data, Some("folo-n-coco-v5"), Some(&train));
    }
    let (app, _) = Http::real_cpu(&home);
    let c = cli(&app, "run_old").await;
    assert!(c.argv.iter().any(|a| a == "--weights") && sets(&c) == ["ema_run_fraction=0"]);
    assert!(sets(&cli(&app, "run_new").await).is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn transfer_runs_without_weights_keep_their_musgd_weights() {
    let t = TestDir::new("runs-cli-transfer");
    let (home, data) = (t.join("home"), t.join("data"));
    std::fs::create_dir_all(&data).unwrap();
    let custom = json!({ "muon": 0.3, "sgd": 0.7, "cls_lr": 3.0 });
    let default = json!({ "muon": 0.2, "sgd": 1.0, "cls_lr": 3.0 });
    for (id, transfer, musgd) in
        [("run_tuned", true, &default), ("run_custom", true, &custom), ("run_scratch", false, &custom)]
    {
        let train = json!({ "dataset_id": "ds_legacy", "epochs": 3, "auto_rule": 5, "warmup_floor": 0, "ema_run_fraction": 0.25, "transfer": transfer, "musgd": musgd });
        write_run(&home, id, &data, None, Some(&train));
    }
    let (app, _) = Http::real_cpu(&home);
    assert_eq!(sets(&cli(&app, "run_tuned").await), ["auto_rule=4"]);
    assert_eq!(sets(&cli(&app, "run_custom").await), ["auto_rule=4", "musgd.muon=0.3", "musgd.sgd=0.7"]);
    assert!(sets(&cli(&app, "run_scratch").await).is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn folo2_runs_repeat_with_recorded_recipe_optimizer_and_wd_eff() {
    let t = TestDir::new("runs-cli-folo2");
    let (home, data) = (t.join("home"), t.join("data"));
    std::fs::create_dir_all(&data).unwrap();
    let v2_seed = t.join("seed_folo2n.folo");
    write_checkpoint(&v2_seed, &json!({ "arch": "folo2-n" }));

    let base_cfg = json!({ "dataset_id": "ds_legacy", "epochs": 3, "imgsz": 64 });
    let mut legacy =
        folo_vision::TrainConfig { arch: "folo2-n".into(), ..folo_vision::TrainConfig::default() };
    legacy.auto_rule = 5;
    let mut legacy_ft = legacy.clone();
    legacy_ft.transfer = true;
    let current = folo_vision::TrainConfig::for_arch("folo2-n");
    let mut with_wd_eff = current.clone();
    (with_wd_eff.weight_decay, with_wd_eff.wd_eff) = (0.0005, Some(0.006));
    let mut named_adam = folo_vision::TrainConfig::for_arch_and_optimizer(
        "folo2-n",
        folo_vision::train::OptimizerChoice::Adamw,
    );
    named_adam.lr0 = 0.001;

    for (id, cfg, wp, train) in [
        ("run_v2_legacy_scratch", base_cfg.clone(), None, &legacy),
        (
            "run_v2_legacy_ft",
            json!({ "dataset_id": "ds_legacy", "epochs": 3, "imgsz": 64, "weights": "m_v2seed" }),
            Some(v2_seed.as_path()),
            &legacy_ft,
        ),
        ("run_v2_legacy_transfer", base_cfg.clone(), None, &legacy_ft),
        ("run_v2_new", base_cfg.clone(), None, &current),
        (
            "run_v2_cont_opt_mismatch",
            json!({ "dataset_id": "ds_legacy", "epochs": 3, "imgsz": 64, "optimizer": "adamw" }),
            None,
            &current,
        ),
        ("run_v2_wd_eff", base_cfg.clone(), None, &with_wd_eff),
        ("run_v2_cont_named_lr", base_cfg, None, &named_adam),
    ] {
        write_run_with(
            &home,
            id,
            &data,
            cfg,
            Some("folo2-n"),
            wp,
            Some(&serde_json::to_value(train).unwrap()),
        );
    }

    let (app, _) = Http::real_cpu(&home);
    let c1 = cli(&app, "run_v2_legacy_scratch").await;
    assert!(c1.cli.contains("--model folo2-n"));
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

    let c2 = cli(&app, "run_v2_legacy_ft").await;
    assert!(c2.argv.iter().any(|a| a == "--weights") && !c2.argv.iter().any(|a| a == "--model"));
    let s2 = sets(&c2);
    assert!(!s2.iter().any(|x| x.starts_with("auto_rule=")) && s2.iter().any(|x| x == "loss.box_loss=ciou"));

    let s3 = sets(&cli(&app, "run_v2_legacy_transfer").await);
    assert!(
        s3.iter().filter(|x| x.starts_with("auto_rule=")).count() == 1
            && s3.iter().any(|x| x == "auto_rule=4")
    );

    let c4 = cli(&app, "run_v2_new").await;
    assert!(c4.cli.contains("--model folo2-n") && sets(&c4).is_empty());

    let c5 = cli(&app, "run_v2_cont_opt_mismatch").await;
    assert!(!c5.cli.contains("--optimizer adamw") && sets(&c5).is_empty());

    assert_eq!(sets(&cli(&app, "run_v2_wd_eff").await), ["weight_decay=0.0005", "wd_eff=0.006"]);

    let c7 = cli(&app, "run_v2_cont_named_lr").await;
    assert!(c7.cli.contains("--optimizer adamw") && c7.cli.contains("--lr0 0.001") && sets(&c7).is_empty());
}
