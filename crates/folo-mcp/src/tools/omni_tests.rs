//! Deterministic unit & integration tests for `inspect_omni_model` and `check_omni_dataset_compat`.

use std::path::Path;
use std::sync::Arc;

use folo_core::rng::Rng;
use folo_data::world::boxes::{WorldBoxSidecar, load_world_boxes, save_world_boxes};
use folo_data::world::synth::{WorldSynthConfig, write_world_synth};
use folo_data::world::{ActionSpace, open_world};
use folo_omni::{FoloOmniModel, OmniModelConfig, OmniScale, OmniWeightsMeta, save_omni_weights};
use folo_world::{
    FlowWorldModel, OdeSolver, WorldActionConfig, WorldModelConfig, WorldScale, WorldWeightsMeta,
    save_world_weights,
};
use serde_json::{Value, json};

use super::tests::harness::{call_code, call_err, call_ok, mock_mcp, opts};
use super::{find, listed};
use crate::server::FoloMcp;

fn save_omni(path: &Path, cfg: OmniModelConfig, action_space: Option<ActionSpace>) {
    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(0)).unwrap();
    let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 4, action_space).unwrap();
    save_omni_weights(path, &model, &meta, None).unwrap();
}

fn validate_schema(tool: &str, value: &Value) {
    let schema = Value::Object(find(tool).unwrap().output_schema().as_ref().clone());
    let validator = jsonschema::validator_for(&schema).unwrap();
    if let Err(e) = validator.validate(value) {
        panic!("{tool} output failed schema validation: {e}\n{value}");
    }
}

fn synth_arena(dir: &Path, episodes: usize, max_steps: u32, include_boxes: bool) {
    let cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes,
        val_fraction: 0.25,
        resolution: [32, 32],
        fps: 15.0,
        max_steps,
        include_boxes,
        seed: 0,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&cfg, dir).unwrap();
}

#[tokio::test]
async fn inspect_omni_model_architecture_footprint_and_schema() {
    let dir = folo_test_support::TestDir::new("mcp-omni-inspect-ok");
    let weights = dir.join("omni_good.folo");
    let action_names: Vec<String> = (0..9).map(|i| format!("act_{i}")).collect();
    let action_space = ActionSpace::Discrete { names: action_names.clone() };
    let classes: Vec<String> =
        ["player", "bouncer", "star", "obstacle"].into_iter().map(String::from).collect();
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        classes.len(),
        4,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_class_names(classes.clone())
    .with_memory_channels(8)
    .with_reward_done(true)
    .with_iou_head(true)
    .with_o2o_head(true)
    .with_object_prior(true)
    .with_predictive_fusion(true);
    save_omni(&weights, cfg, Some(action_space));

    let mcp = mock_mcp(dir.path(), false);
    let out = call_ok(&mcp, "inspect_omni_model", json!({ "path": weights.to_str().unwrap() })).await;
    validate_schema("inspect_omni_model", &out);

    assert_eq!(out["file_kind"], "weights");
    assert_eq!(out["dtype"], "F32");
    assert_eq!(out["scale"], "folo-omni-tiny");
    assert_eq!(out["image_size"], json!([32, 32]));
    assert_eq!(out["operating_size"], json!([32, 32]));
    assert_eq!(out["num_classes"], 4);
    assert_eq!(out["class_names"], json!(classes));
    assert_eq!(out["context_len"], 4);
    assert_eq!(out["latent_space"], false);
    assert_eq!(out["latent_channels"], 3);
    assert_eq!(out["effective_downsample"], 1);
    assert_eq!(out["memory_channels"], 8);
    assert_eq!(out["has_object_prior"], true);
    assert_eq!(out["has_predictive_fusion"], true);
    assert_eq!(out["has_reward_done"], true);
    assert_eq!(out["has_iou_head"], true);
    assert_eq!(out["has_o2o"], true);
    assert_eq!(out["format_spec"], 1);
    assert_eq!(out["default_solver"], "euler");
    assert_eq!(out["default_denoise_steps"], 4);
    assert_eq!(out["action_space"]["kind"], "discrete");
    assert_eq!(out["action_space"]["size"], 9);
    assert_eq!(out["action_space"]["passive"], false);
    assert_eq!(out["action_space"]["names"], json!(action_names));
    assert!(out["tensor_count"].as_u64().unwrap() > 0);
    assert_eq!(out["model_tensor_count"], out["tensor_count"]);
    assert!(out["approx_weight_bytes"].as_u64().unwrap() > 0);
    assert_eq!(out["estimated_weights_bytes"], out["approx_weight_bytes"]);
    // 4 * 3 * 32 * 32 * 4 + 8 * 4 * 4 * 4 = 49152 + 512 = 49664 bytes
    assert_eq!(out["estimated_context_bytes"], 49_664);
    assert!(out["file_bytes"].as_u64().unwrap() > out["approx_weight_bytes"].as_u64().unwrap());
    assert_eq!(out["readiness_warnings"], json!([]));
    assert_eq!(out["capabilities"]["temporal_memory"], true);
    assert_eq!(out["capabilities"]["occlusion_recovery"], true);
    assert_eq!(out["capabilities"]["object_conditioned_dynamics"], true);
    assert_eq!(out["capabilities"]["action_conditioned"], true);
    assert_eq!(out["capabilities"]["action_kind"], "discrete");
    assert_eq!(out["capabilities"]["nms_free_o2o"], true);
}

#[tokio::test]
async fn inspect_omni_model_readiness_warnings_and_latent_mode() {
    let dir = folo_test_support::TestDir::new("mcp-omni-inspect-warn");
    let mcp = mock_mcp(dir.path(), false);

    // Case A: Pixel-space high-res, disabled SpatialMemoryCell, short context, disabled bridges, passive action.
    let limited = dir.join("limited.folo");
    let cfg_a = OmniModelConfig::new(
        OmniScale::TinyTest,
        [256, 256],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 1 },
    )
    .with_memory_channels(0)
    .with_reward_done(false)
    .with_object_prior(false)
    .with_predictive_fusion(false);
    save_omni(&limited, cfg_a, None);

    let out_a = call_ok(&mcp, "inspect_omni_model", json!({ "path": "limited.folo" })).await;
    validate_schema("inspect_omni_model", &out_a);
    let warns: Vec<&str> =
        out_a["readiness_warnings"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let has = |needle: &str| warns.iter().any(|w| w.contains(needle));
    assert!(has("memory_channels=0") && has("5-30s"), "expected temporal memory warning: {warns:?}");
    assert!(has("context_len=2"), "expected short context warning: {warns:?}");
    assert!(has("256x256") && has("latent_space=true"), "expected high-res pixel warning: {warns:?}");
    assert!(has("predictive_fusion"), "expected predictive_fusion warning: {warns:?}");
    assert!(has("object_prior"), "expected object_prior warning: {warns:?}");
    assert!(has("passive"), "expected passive action warning: {warns:?}");
    assert!(has("predict_reward_done=false"), "expected reward/done warning: {warns:?}");
    assert!(has("class_names"), "expected missing class_names warning: {warns:?}");
    assert_eq!(out_a["capabilities"]["temporal_memory"], false);
    assert_eq!(out_a["capabilities"]["occlusion_recovery"], false);
    assert_eq!(out_a["capabilities"]["object_conditioned_dynamics"], false);
    assert_eq!(out_a["capabilities"]["action_conditioned"], false);
    assert_eq!(out_a["capabilities"]["action_kind"], "passive");

    // Case B: Latent high-res with SpatialMemoryCell + continuous action space.
    let latent = dir.join("latent.folo");
    let cont_space = ActionSpace::Continuous {
        dim: 2,
        names: vec!["steer".into(), "throttle".into()],
        low: vec![-1.0, 0.0],
        high: vec![1.0, 1.0],
    };
    let cfg_b =
        OmniModelConfig::new(OmniScale::TinyTest, [256, 256], 2, 4, WorldActionConfig::Continuous { dim: 2 })
            .with_latent(4, 8)
            .with_class_names(vec!["car".into(), "cone".into()])
            .with_memory_channels(8);
    save_omni(&latent, cfg_b, Some(cont_space));

    let out_b = call_ok(&mcp, "inspect_omni_model", json!({ "path": "latent.folo" })).await;
    validate_schema("inspect_omni_model", &out_b);
    let warns_b: Vec<&str> =
        out_b["readiness_warnings"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(out_b["latent_space"], true);
    assert_eq!(out_b["latent_channels"], 4);
    assert_eq!(out_b["effective_downsample"], 8);
    assert_eq!(out_b["operating_size"], json!([32, 32]));
    assert_eq!(out_b["action_space"]["kind"], "continuous");
    assert_eq!(out_b["capabilities"]["action_kind"], "continuous");
    assert!(
        !warns_b.iter().any(|w| w.contains("pixel-space")),
        "latent mode must not emit pixel-space high-res warning: {warns_b:?}"
    );
    assert!(
        warns_b.iter().any(|w| w.contains("vae_fingerprint")),
        "expected missing VAE fingerprint warning: {warns_b:?}"
    );
}

#[tokio::test]
async fn check_omni_dataset_compat_pass_and_mismatches() {
    let dir = folo_test_support::TestDir::new("mcp-omni-compat");
    let ds_dir = dir.join("arena_ds");
    synth_arena(&ds_dir, 4, 8, true);
    let loaded = open_world(&ds_dir).unwrap();
    let ds_action = loaded.manifest.action_space.clone();
    let ds_classes = load_world_boxes(&ds_dir, "train").unwrap().unwrap().classes;
    assert_eq!(ds_classes, ["player", "bouncer", "star", "obstacle"]);

    let matching_model = dir.join("match.folo");
    let match_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        ds_classes.len(),
        4,
        WorldActionConfig::from_action_space(&ds_action).unwrap(),
    )
    .with_class_names(ds_classes.clone())
    .with_memory_channels(8);
    save_omni(&matching_model, match_cfg, Some(ds_action.clone()));

    let mcp = mock_mcp(dir.path(), false);

    // 1. Fully compatible case.
    let ok = call_ok(
        &mcp,
        "check_omni_dataset_compat",
        json!({ "model_path": "match.folo", "dataset_path": "arena_ds" }),
    )
    .await;
    validate_schema("check_omni_dataset_compat", &ok);
    assert_eq!(ok["compatible"], true);
    assert_eq!(ok["error_count"], 0);
    assert_eq!(ok["warning_count"], 0);
    assert_eq!(ok["checks"]["action_space_ok"], true);
    assert_eq!(ok["checks"]["class_names_ok"], true);
    assert_eq!(ok["checks"]["rewards_dones_ok"], true);
    assert_eq!(ok["checks"]["episodes_ok"], true);
    assert_eq!(ok["checks"]["resolution_ok"], true);
    assert_eq!(ok["dataset"]["episodes"]["train"], 3);
    assert_eq!(ok["dataset"]["episodes"]["val"], 1);
    assert_eq!(ok["dataset"]["box_sidecars"]["train"], true);
    assert_eq!(ok["dataset"]["box_sidecars"]["val"], true);

    // 2. Wrong action space (continuous model vs discrete dataset).
    let wrong_act = dir.join("wrong_act.folo");
    let wrong_act_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        ds_classes.len(),
        4,
        WorldActionConfig::Continuous { dim: 2 },
    )
    .with_class_names(ds_classes.clone());
    save_omni(&wrong_act, wrong_act_cfg, None);
    let res_act = call_ok(
        &mcp,
        "check_omni_dataset_compat",
        json!({ "model_path": "wrong_act.folo", "dataset_path": "arena_ds" }),
    )
    .await;
    validate_schema("check_omni_dataset_compat", &res_act);
    assert_eq!(res_act["compatible"], false);
    assert_eq!(res_act["checks"]["action_space_ok"], false);
    assert!(res_act["issues"].as_array().unwrap().iter().any(|i| {
        i["severity"] == "error"
            && i["category"] == "action_space"
            && !i["fix_hint"].as_str().unwrap().is_empty()
    }));

    // 3. Wrong class order (swapped class_names in checkpoint vs dataset sidecars).
    let wrong_order = dir.join("wrong_order.folo");
    let swapped = vec!["bouncer".into(), "player".into(), "star".into(), "obstacle".into()];
    let wrong_order_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        swapped.len(),
        4,
        WorldActionConfig::from_action_space(&ds_action).unwrap(),
    )
    .with_class_names(swapped);
    save_omni(&wrong_order, wrong_order_cfg, Some(ds_action.clone()));
    let res_order = call_ok(
        &mcp,
        "check_omni_dataset_compat",
        json!({ "model_path": "wrong_order.folo", "dataset_path": "arena_ds" }),
    )
    .await;
    validate_schema("check_omni_dataset_compat", &res_order);
    assert_eq!(res_order["compatible"], false);
    assert_eq!(res_order["checks"]["class_names_ok"], false);
    assert!(res_order["issues"].as_array().unwrap().iter().any(|i| {
        i["severity"] == "error"
            && i["category"] == "class_names"
            && i["message"].as_str().unwrap().contains("order")
    }));

    // 4. Context length longer than all episodes (9 frames vs context_len=16 -> needs 17 frames).
    let long_ctx = dir.join("long_ctx.folo");
    let long_ctx_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        ds_classes.len(),
        16,
        WorldActionConfig::from_action_space(&ds_action).unwrap(),
    )
    .with_class_names(ds_classes.clone());
    save_omni(&long_ctx, long_ctx_cfg, Some(ds_action.clone()));
    let res_ctx = call_ok(
        &mcp,
        "check_omni_dataset_compat",
        json!({ "model_path": "long_ctx.folo", "dataset_path": "arena_ds" }),
    )
    .await;
    validate_schema("check_omni_dataset_compat", &res_ctx);
    assert_eq!(res_ctx["compatible"], false);
    assert_eq!(res_ctx["checks"]["episodes_ok"], false);
    assert!(
        res_ctx["issues"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| { i["severity"] == "error" && i["category"] == "context" })
    );

    // 5. Missing box sidecars produces warning (still compatible for world-only training).
    let nobox_dir = dir.join("arena_nobox");
    synth_arena(&nobox_dir, 4, 8, false);
    let res_nobox = call_ok(
        &mcp,
        "check_omni_dataset_compat",
        json!({ "model_path": "match.folo", "dataset_path": "arena_nobox" }),
    )
    .await;
    validate_schema("check_omni_dataset_compat", &res_nobox);
    assert_eq!(res_nobox["compatible"], true);
    assert_eq!(res_nobox["dataset"]["box_sidecars"]["train"], false);
    assert!(
        res_nobox["issues"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| { i["severity"] == "warning" && i["category"] == "class_names" })
    );

    // 6. Split sidecar disagreement triggers blocking error.
    let mut val_sidecar = load_world_boxes(&ds_dir, "val").unwrap().unwrap();
    val_sidecar.classes = vec!["other0".into(), "other1".into(), "other2".into(), "other3".into()];
    save_world_boxes(
        &ds_dir,
        "val",
        &WorldBoxSidecar { classes: val_sidecar.classes, episodes: val_sidecar.episodes },
    )
    .unwrap();
    let res_split = call_ok(
        &mcp,
        "check_omni_dataset_compat",
        json!({ "model_path": "match.folo", "dataset_path": "arena_ds" }),
    )
    .await;
    assert_eq!(res_split["compatible"], false);
    assert_eq!(res_split["checks"]["class_names_ok"], false);
}

#[tokio::test]
async fn inspect_and_compat_errors_confine_and_read_only() {
    let root = folo_test_support::TestDir::new("mcp-omni-errors");
    let data = root.join("data");
    std::fs::create_dir_all(&data).unwrap();
    let outside_model = root.join("outside.folo");
    let inside_model = data.join("inside.folo");
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        4,
        4,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_class_names(["player", "bouncer", "star", "obstacle"].into_iter().map(String::from).collect());
    save_omni(&outside_model, cfg.clone(), None);
    save_omni(&inside_model, cfg, None);

    let inside_ds = data.join("ds_in");
    let outside_ds = root.join("ds_out");
    synth_arena(&inside_ds, 4, 8, true);
    synth_arena(&outside_ds, 4, 8, true);

    // Non-omni `.folo` (folo.task = "world") and corrupt garbage file.
    let world_weights = data.join("world_only.folo");
    let wcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        4,
        WorldActionConfig::Discrete { num_actions: 9 },
    );
    let wmodel = FlowWorldModel::new(wcfg.clone(), &mut Rng::seed(0)).unwrap();
    let wmeta = WorldWeightsMeta::new(wcfg, OdeSolver::Euler, 4, None).unwrap();
    save_world_weights(&world_weights, &wmodel, &wmeta, None).unwrap();

    let corrupt = data.join("corrupt.folo");
    std::fs::write(&corrupt, b"not a valid safetensors file").unwrap();

    let empty_dir = data.join("not_a_world_ds");
    std::fs::create_dir_all(&empty_dir).unwrap();

    // Unconfined server error checks.
    let mcp = mock_mcp(&data, false);
    assert_eq!(
        call_code(&mcp, "inspect_omni_model", json!({ "path": "missing.folo" })).await,
        "path_not_found"
    );
    assert_eq!(
        call_code(&mcp, "inspect_omni_model", json!({ "path": "not_a_world_ds" })).await,
        "invalid_weights"
    );
    assert_eq!(
        call_code(&mcp, "inspect_omni_model", json!({ "path": "corrupt.folo" })).await,
        "invalid_weights"
    );
    let e_world = call_err(&mcp, "inspect_omni_model", json!({ "path": "world_only.folo" })).await;
    assert_eq!(e_world.body.code, "invalid_weights");
    assert!(e_world.body.message.contains("world"), "{}", e_world.body.message);

    assert_eq!(
        call_code(
            &mcp,
            "check_omni_dataset_compat",
            json!({ "model_path": "inside.folo", "dataset_path": "missing_ds" })
        )
        .await,
        "path_not_found"
    );
    assert_eq!(
        call_code(
            &mcp,
            "check_omni_dataset_compat",
            json!({ "model_path": "inside.folo", "dataset_path": "not_a_world_ds" })
        )
        .await,
        "unknown_format"
    );

    // Confined server blocks path traversal outside --data-dir while allowing relative paths inside.
    let confined = mock_mcp(&data, true);
    let ok = call_ok(&confined, "inspect_omni_model", json!({ "path": "inside.folo" })).await;
    assert_eq!(ok["scale"], "folo-omni-tiny");
    assert_eq!(
        call_code(&confined, "inspect_omni_model", json!({ "path": "../outside.folo" })).await,
        "path_outside_data_dir"
    );
    assert_eq!(
        call_code(
            &confined,
            "check_omni_dataset_compat",
            json!({ "model_path": "inside.folo", "dataset_path": "../ds_out" })
        )
        .await,
        "path_outside_data_dir"
    );

    // Read-only server lists and allows both tools (neither mutates state).
    let ro_names: Vec<&str> = listed(true).map(|t| t.name).collect();
    assert!(ro_names.contains(&"inspect_omni_model") && ro_names.contains(&"check_omni_dataset_compat"));
    let mut ro_opts = opts(&data, false);
    ro_opts.read_only = true;
    let ro_mcp = FoloMcp::new(Arc::new(folo_server::MockStore::new()), None, ro_opts);
    let ro_out = call_ok(
        &ro_mcp,
        "check_omni_dataset_compat",
        json!({ "model_path": "inside.folo", "dataset_path": "ds_in" }),
    )
    .await;
    assert_eq!(ro_out["compatible"], true);
}
