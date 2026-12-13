//! End-to-end CPU integration tests for Wave-2 `folo omni` CLI additions:
//! `--sota-v2`, `--adaptive-task-balance`, Wave-1 objective overrides, `--tensor-cores`,
//! low-coverage transfer warnings, `rl-train --sota` (GeoSpatial + SimNorm + Q-critic),
//! `plan --fast-future-*`, and `detect --no-reward-done`.

mod common;

use common::{
    assert_match, assert_near, cmd_err, cmd_json, cmd_ok, s, save_tiny_model, save_tiny_omni, write_rgb,
};
use folo_test_support::TestDir;
use serde_json::json;

#[test]
fn omni_train_sota_v2_adaptive_balance_and_low_coverage_transfer_warning() {
    let dir = TestDir::new("cli-omni-wave2-train");
    let ds = dir.join("arena_ds");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 2 --steps 5 --size 32 --val-fraction 0.0 --seed 101",
    );

    let run_dir = dir.join("run_v2");
    let done = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_dir)],
        "--scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --context 2 --sota-v2 --adaptive-task-balance --laplacian-flow-weight 0.3 --flow-straightness-weight 0.2 --prior-grad-scale 0.25 --small-entity-knockout-prob 0.3 --tensor-cores --seed 11",
    );
    assert_match(
        &done,
        json!({"event": "done", "sota": true, "sota_v2": true, "adaptive_task_balance": true, "tensor_cores": true}),
    );
    let last_ckpt = run_dir.join("weights/last.folo");
    assert!(last_ckpt.is_file());

    let resumed = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_dir), "--resume", s(&last_ckpt)],
        "--device cpu --steps 1",
    );
    assert_match(&resumed, json!({"event": "done", "sota_v2": true, "adaptive_task_balance": true}));

    // Low-coverage transfer warning surfaced once in stderr + `transfer` event + `done.transfer`.
    let v1_n_path = dir.join("folo_n_coco.folo");
    let coco80: Vec<String> = (0..80).map(|i| format!("c{i}")).collect();
    let coco_refs: Vec<&str> = coco80.iter().map(String::as_str).collect();
    save_tiny_model(&v1_n_path, &coco_refs, None, 102);
    let (code, lines, stderr) = cmd_json(
        &[
            "omni",
            "train",
            "--dataset",
            s(&ds),
            "--transfer-from",
            s(&v1_n_path),
            "--output",
            s(&dir.join("run_xfer")),
        ],
        "--scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --context 2 --no-ema --seed 12",
    );
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(stderr.matches("warning: low warm-start transfer coverage").count(), 1, "{stderr}");
    let xfer = lines.iter().find(|v| v["event"] == "transfer").unwrap();
    assert!(
        xfer["coverage"].as_f64().unwrap() < 0.25
            && xfer["low_coverage_warning"].as_str().is_some_and(|w| w.contains("BatchNorm2d"))
            && lines.last().unwrap()["transfer"]["low_coverage_warning"].is_string()
    );

    for bad in ["--prior-grad-scale 1.5", "--small-entity-knockout-prob -0.1"] {
        cmd_err(
            &["omni", "train", "--dataset", s(&ds)],
            &format!("--scale tiny-test --device cpu --steps 1 {bad}"),
            2,
            "invalid_config",
        );
    }
}

#[test]
fn omni_rl_train_sota_geospatial_q_critic_fast_plan_detect_and_rollout() {
    let dir = TestDir::new("cli-omni-wave2-rl-plan");
    let ds = dir.join("arena_ds");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 2 --steps 5 --size 32 --val-fraction 0.0 --seed 111",
    );
    let model = dir.join("tiny_omni.folo");
    save_tiny_omni(&model, "arena", 2, false, true, true, None, 109);

    let sota_policy = dir.join("sota_policy.folo");
    let rl_sota = cmd_ok(
        &["omni", "rl-train", "--weights", s(&model), "--dataset", s(&ds), "--output", s(&sota_policy)],
        "--sota --iterations 1 --batch-size 2 --horizon 2 --hidden-dim 32 --critics 2 --steps 1 --no-amp --tensor-cores --seed 5 --device cpu",
    );
    assert_match(
        &rl_sota,
        json!({"event": "done", "sota": true, "feature_mode": "geospatial", "use_q_critic": true, "simnorm_groups": 8, "twohot_bins": 65, "tensor_cores": true}),
    );
    assert_near(&rl_sota["actor_lr"], 5e-4, 1e-12);
    assert_near(&rl_sota["critic_lr"], 2e-3, 1e-12);
    assert!(sota_policy.is_file());

    // The ranked preset overrides clap defaults but keeps an explicit rollout budget.
    let ranked = cmd_ok(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&model),
            "--dataset",
            s(&ds),
            "--output",
            s(&dir.join("ranked.folo")),
        ],
        "--ranked --relation-weight 3 --iterations 1 --batch-size 3 --no-amp --seed 5 --device cpu",
    );
    assert_match(
        &ranked,
        json!({"ranked": true, "relation_weight": 3.0, "feature_mode": "relations", "use_q_critic": true,
            "batch_size": 3, "horizon": 2, "hidden_dim": 128, "simnorm_groups": 0}),
    );

    let rl_lr = cmd_ok(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&model),
            "--dataset",
            s(&ds),
            "--output",
            s(&dir.join("sota_lr.folo")),
        ],
        "--sota --actor-lr 0.0001 --critic-lr 0.0007 --iterations 1 --batch-size 2 --horizon 1 --hidden-dim 32 --critics 2 --steps 1 --no-amp --seed 5 --device cpu",
    );
    assert_eq!(rl_lr["event"], "done");
    assert_near(&rl_lr["actor_lr"], 1e-4, 1e-12);
    assert_near(&rl_lr["critic_lr"], 7e-4, 1e-12);

    cmd_err(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&model),
            "--dataset",
            s(&ds),
            "--output",
            s(&dir.join("bad_simnorm.folo")),
        ],
        "--hidden-dim 32 --simnorm-groups 6 --iterations 1 --device cpu",
        2,
        "invalid_config",
    );

    let rl_custom = cmd_ok(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&model),
            "--dataset",
            s(&ds),
            "--output",
            s(&dir.join("custom_policy.folo")),
        ],
        "--feature-mode legacy --q-critic --simnorm-groups 4 --iterations 1 --batch-size 2 --horizon 1 --hidden-dim 16 --critics 2 --steps 1 --no-amp --seed 6 --device cpu",
    );
    assert_match(
        &rl_custom,
        json!({"event": "done", "sota": false, "feature_mode": "legacy", "use_q_critic": true, "simnorm_groups": 4}),
    );

    let bad_out = dir.join("bad_resume.folo");
    for bad in ["--feature-mode legacy", "--no-q-critic", "--simnorm-groups 4"] {
        cmd_err(
            &[
                "omni",
                "rl-train",
                "--weights",
                s(&model),
                "--dataset",
                s(&ds),
                "--resume",
                s(&sota_policy),
                "--output",
                s(&bad_out),
            ],
            &format!("{bad} --iterations 1 --device cpu"),
            2,
            "invalid_config",
        );
    }

    let (cont_ds, cont_model) = (dir.join("drive_cont_ds"), dir.join("tiny_omni_cont.folo"));
    cmd_ok(
        &["omni", "synth", "--env", "drive", "--out", s(&cont_ds)],
        "--continuous --episodes 2 --steps 5 --size 32 --val-fraction 0.0 --seed 112",
    );
    save_tiny_omni(&cont_model, "drive", 2, true, true, true, None, 109);
    cmd_err(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&cont_model),
            "--dataset",
            s(&cont_ds),
            "--output",
            s(&dir.join("bad_cont_q.folo")),
        ],
        "--q-critic --iterations 1 --hidden-dim 32 --device cpu",
        2,
        "invalid_config",
    );

    let plan_base = ["omni", "plan", "--model", s(&model), "--policy", s(&sota_policy), "--env", "arena"];
    let plan_cem = cmd_ok(
        &plan_base,
        "--strategy cem --horizon 2 --samples 4 --iterations 1 --elites 2 --policy-prior-fraction 0.5 --fast-future-prior --fast-future-rl --tensor-cores --denoise-steps 1 --steps 1 --device cpu",
    );
    assert_match(
        &plan_cem,
        json!({"event": "done", "policy_guided": true, "fast_future_prior": true, "fast_future_rl": true, "tensor_cores": true}),
    );
    let plan_beam = cmd_ok(
        &plan_base,
        "--strategy beam --horizon 2 --beam-width 2 --fast-future-prior --fast-future-rl --denoise-steps 1 --steps 1 --device cpu",
    );
    assert_match(
        &plan_beam,
        json!({"event": "done", "policy_guided": true, "fast_future_prior": true, "fast_future_rl": true}),
    );

    let frames_dir = dir.join("frames");
    write_rgb(&frames_dir.join("0000.png"), 32, 32, [40, 120, 200]);
    write_rgb(&frames_dir.join("0001.png"), 32, 32, [45, 130, 210]);
    let (code, lines, stderr) = cmd_json(
        &["omni", "detect", "--model", s(&model), "--frames", s(&frames_dir)],
        "--no-reward-done --tensor-cores --conf 0.001 --device cpu",
    );
    assert_eq!(code, 0, "{stderr}");
    for fe in lines.iter().filter(|v| v["event"] == "frame") {
        assert!(fe["reward"].is_null() && fe["done_prob"].is_null(), "{fe}");
    }
    assert_match(
        lines.last().unwrap(),
        json!({"event": "done", "emit_reward_done": false, "tensor_cores": true}),
    );

    let roll = cmd_ok(
        &["omni", "rollout", "--model", s(&model), "--env", "arena"],
        "--horizon 2 --denoise-steps 1 --tensor-cores --device cpu",
    );
    assert_match(&roll, json!({"event": "done", "tensor_cores": true}));
}
