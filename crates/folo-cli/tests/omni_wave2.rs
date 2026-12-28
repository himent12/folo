//! End-to-end CPU integration tests for Wave-2 `folo omni` CLI additions:
//! `--sota-v2`, `--adaptive-task-balance`, Wave-1 objective overrides, `--tensor-cores`,
//! low-coverage transfer warnings, `rl-train --sota` (GeoSpatial + SimNorm + Q-critic),
//! `plan --fast-future-*`, and `detect --no-reward-done`.

mod common;

use common::{
    Cli, OmniOptions, assert_match, assert_near, events_of, first_event, save_tiny_model, save_tiny_omni, vf,
    write_rgb,
};
use serde_json::json;

#[test]
fn omni_train_sota_v2_adaptive_balance_and_low_coverage_transfer_warning() {
    let t = Cli::new("cli-omni-wave2-train");
    t.ok("omni synth --env arena --out @arena_ds --episodes 2 --steps 5 --size 32 --val-fraction 0.0 --seed 101");

    let tr = t.ok("omni train --dataset @arena_ds --output @run_v2 --scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --context 2 --sota-v2 --adaptive-task-balance --laplacian-flow-weight 0.3 --flow-straightness-weight 0.2 --prior-grad-scale 0.25 --small-entity-knockout-prob 0.3 --tensor-cores --seed 11");
    assert_match(&tr, json!({"event": "done", "sota": true, "sota_v2": true, "adaptive_task_balance": true}));
    assert!(tr["tensor_cores"] == true && t.join("run_v2/weights/last.folo").is_file());
    let res = t.ok("omni train --dataset @arena_ds --output @run_v2 --resume @run_v2/weights/last.folo --device cpu --steps 1");
    assert_match(&res, json!({"event": "done", "sota_v2": true, "adaptive_task_balance": true}));

    let coco80: Vec<String> = (0..80).map(|i| format!("c{i}")).collect();
    save_tiny_model(
        &t.join("folo_n_coco.folo"),
        &coco80.iter().map(String::as_str).collect::<Vec<_>>(),
        None,
        102,
    );
    let (code, lines, stderr) = t.run("omni train --dataset @arena_ds --transfer-from @folo_n_coco.folo --output @run_xfer --scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --context 2 --no-ema --seed 12");
    assert!(
        code == 0 && stderr.matches("warning: low warm-start transfer coverage").count() == 1,
        "{stderr}"
    );
    let xfer = first_event(&lines, "transfer");
    assert!(
        vf(&xfer["coverage"]) < 0.25 && lines.last().unwrap()["transfer"]["low_coverage_warning"].is_string()
    );
    assert!(xfer["low_coverage_warning"].as_str().is_some_and(|w| w.contains("BatchNorm2d")));

    t.bads(&[
        "omni train --dataset @arena_ds --scale tiny-test --device cpu --steps 1 --prior-grad-scale 1.5",
        "omni train --dataset @arena_ds --scale tiny-test --device cpu --steps 1 --small-entity-knockout-prob -0.1",
    ]);
}

#[test]
fn omni_rl_train_sota_geospatial_q_critic_fast_plan_detect_and_rollout() {
    let t = Cli::new("cli-omni-wave2-rl-plan");
    t.ok("omni synth --env arena --out @arena_ds --episodes 2 --steps 5 --size 32 --val-fraction 0.0 --seed 111");
    save_tiny_omni(
        &t.join("tiny_omni.folo"),
        "arena",
        109,
        OmniOptions { object_prior: true, ..Default::default() },
    );

    let rl_sota = t.ok("omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --output @sota_policy.folo --sota --iterations 1 --batch-size 2 --horizon 2 --hidden-dim 32 --critics 2 --steps 1 --no-amp --tensor-cores --seed 5 --device cpu");
    assert_match(
        &rl_sota,
        json!({"event": "done", "sota": true, "feature_mode": "geospatial", "use_q_critic": true}),
    );
    assert_match(&rl_sota, json!({"simnorm_groups": 8, "twohot_bins": 65, "tensor_cores": true}));
    assert_near(&rl_sota["actor_lr"], 5e-4, 1e-12);
    assert_near(&rl_sota["critic_lr"], 2e-3, 1e-12);
    assert!(t.join("sota_policy.folo").is_file());

    let ranked = t.ok("omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --output @ranked.folo --ranked --relation-weight 3 --iterations 1 --batch-size 3 --no-amp --seed 5 --device cpu");
    assert_match(
        &ranked,
        json!({"ranked": true, "relation_weight": 3.0, "feature_mode": "relations", "use_q_critic": true}),
    );
    assert_match(&ranked, json!({"batch_size": 3, "horizon": 2, "hidden_dim": 128, "simnorm_groups": 0}));

    let rl_lr = t.ok("omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --output @sota_lr.folo --sota --actor-lr 0.0001 --critic-lr 0.0007 --iterations 1 --batch-size 2 --horizon 1 --hidden-dim 32 --critics 2 --steps 1 --no-amp --seed 5 --device cpu");
    assert_eq!(rl_lr["event"], "done");
    assert_near(&rl_lr["actor_lr"], 1e-4, 1e-12);
    assert_near(&rl_lr["critic_lr"], 7e-4, 1e-12);

    let cust = t.ok("omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --output @custom_policy.folo --feature-mode legacy --q-critic --simnorm-groups 4 --iterations 1 --batch-size 2 --horizon 1 --hidden-dim 16 --critics 2 --steps 1 --no-amp --seed 6 --device cpu");
    assert_match(
        &cust,
        json!({"event": "done", "sota": false, "feature_mode": "legacy", "use_q_critic": true, "simnorm_groups": 4}),
    );

    t.ok("omni synth --env drive --out @drive_cont_ds --continuous --episodes 2 --steps 5 --size 32 --val-fraction 0.0 --seed 112");
    save_tiny_omni(
        &t.join("tiny_omni_cont.folo"),
        "drive",
        109,
        OmniOptions { continuous: true, object_prior: true, ..Default::default() },
    );
    t.bads(&[
        "omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --output @bad_simnorm.folo --hidden-dim 32 --simnorm-groups 6 --iterations 1 --device cpu",
        "omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --resume @sota_policy.folo --output @bad_resume.folo --feature-mode legacy --iterations 1 --device cpu",
        "omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --resume @sota_policy.folo --output @bad_resume.folo --no-q-critic --iterations 1 --device cpu",
        "omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --resume @sota_policy.folo --output @bad_resume.folo --simnorm-groups 4 --iterations 1 --device cpu",
        "omni rl-train --weights @tiny_omni_cont.folo --dataset @drive_cont_ds --output @bad_cont_q.folo --q-critic --iterations 1 --hidden-dim 32 --device cpu",
    ]);

    let p1 = t.ok("omni plan --model @tiny_omni.folo --policy @sota_policy.folo --env arena --strategy cem --horizon 2 --samples 4 --iterations 1 --elites 2 --policy-prior-fraction 0.5 --fast-future-prior --fast-future-rl --tensor-cores --denoise-steps 1 --steps 1 --device cpu");
    assert_match(
        &p1,
        json!({"event": "done", "policy_guided": true, "fast_future_prior": true, "fast_future_rl": true}),
    );
    assert_eq!(p1["tensor_cores"], true);
    let p2 = t.ok("omni plan --model @tiny_omni.folo --policy @sota_policy.folo --env arena --strategy beam --horizon 2 --beam-width 2 --fast-future-prior --fast-future-rl --denoise-steps 1 --steps 1 --device cpu");
    assert_match(
        &p2,
        json!({"event": "done", "policy_guided": true, "fast_future_prior": true, "fast_future_rl": true}),
    );

    write_rgb(&t.join("frames/0000.png"), 32, 32, [40, 120, 200]);
    write_rgb(&t.join("frames/0001.png"), 32, 32, [45, 130, 210]);
    let lines = t.lines("omni detect --model @tiny_omni.folo --frames @frames --no-reward-done --tensor-cores --conf 0.001 --device cpu");
    assert!(events_of(&lines, "frame").iter().all(|fe| fe["reward"].is_null() && fe["done_prob"].is_null()));
    assert_match(
        lines.last().unwrap(),
        json!({"event": "done", "emit_reward_done": false, "tensor_cores": true}),
    );

    let roll = t.ok("omni rollout --model @tiny_omni.folo --env arena --horizon 2 --denoise-steps 1 --tensor-cores --device cpu");
    assert_match(&roll, json!({"event": "done", "tensor_cores": true}));
}
