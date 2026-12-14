//! Deterministic unit & integration tests for `inspect_omni_model` and `check_omni_dataset_compat`.

use std::path::Path;
use std::sync::Arc;

use folo_core::rng::Rng;
use folo_data::world::boxes::{WorldBoxSidecar, load_world_boxes, save_world_boxes};
use folo_data::world::synth::{WorldSynthConfig, write_world_synth};
use folo_data::world::{ActionSpace, WorldManifest, open_world};
use folo_nn::io::{FileKind, FileMetadata};
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniScale, OmniWeightsMeta, export_omni_f16, save_omni_weights,
};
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
    assert!(
        has("memory_channels=0") && has("temporal context window"),
        "expected temporal memory warning: {warns:?}"
    );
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

#[tokio::test]
async fn inspect_validates_sentinels_vae_meta_and_f16_runtime_estimates() {
    let dir = folo_test_support::TestDir::new("mcp-omni-header-strict");
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        4,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(vec!["a".into(), "b".into()])
    .with_memory_channels(8);
    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(0)).unwrap();
    let meta = OmniWeightsMeta::new(cfg.clone(), OdeSolver::Euler, 4, None).unwrap();

    // 1. F16 export: runtime estimate reflects F32 native loader (2x stored F16 payload) + F32 context.
    let f16_path = dir.join("model_f16.folo");
    export_omni_f16(&f16_path, &model, &meta, None).unwrap();
    let mcp = mock_mcp(dir.path(), false);
    let f16_out = call_ok(&mcp, "inspect_omni_model", json!({ "path": "model_f16.folo" })).await;
    validate_schema("inspect_omni_model", &f16_out);
    assert_eq!(f16_out["dtype"], "F16");
    let stored = f16_out["approx_weight_bytes"].as_u64().unwrap();
    let runtime = f16_out["estimated_weights_bytes"].as_u64().unwrap();
    assert!(
        stored > 0 && runtime > stored,
        "expected F32 runtime estimate > F16 payload: {runtime} vs {stored}"
    );
    // 4 * 3 * 32 * 32 * 4 + 8 * 4 * 4 * 4 = 49_664 bytes in native F32 runtime precision.
    assert_eq!(f16_out["estimated_context_bytes"], 49_664);

    // 2. Empty tensor list with valid Omni config must fail header validation (matching load_omni_weights).
    let empty_tensors = dir.join("empty_tensors.folo");
    let cm = meta.to_custom_metadata(FileKind::Weights, None).unwrap();
    let fm = FileMetadata::from(cm);
    let header = serde_json::to_vec(&json!({ "__metadata__": fm.to_map() })).unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    std::fs::write(&empty_tensors, bytes).unwrap();
    assert_eq!(
        call_code(&mcp, "inspect_omni_model", json!({ "path": "empty_tensors.folo" })).await,
        "invalid_weights"
    );

    // 3. Non-numeric folo.omni.vae_fingerprint must fail validation rather than suppressing warnings.
    let bad_fp_path = dir.join("bad_vae_fp.folo");
    let mut bad_cm = meta.to_custom_metadata(FileKind::Weights, None).unwrap();
    bad_cm.extra.insert("folo.omni.vae_fingerprint".into(), "not-a-u64".into());
    let mut bad_bytes = Vec::new();
    folo_nn::io::write_weights_any(&mut bad_bytes, &FileMetadata::from(bad_cm), &model).unwrap();
    std::fs::write(&bad_fp_path, bad_bytes).unwrap();
    assert_eq!(
        call_code(&mcp, "inspect_omni_model", json!({ "path": "bad_vae_fp.folo" })).await,
        "invalid_weights"
    );
}

#[tokio::test]
async fn compat_per_split_readiness_sidecar_alignment_actions_and_confine_edges() {
    let root = folo_test_support::TestDir::new("mcp-omni-compat-edges");
    let data = root.join("data");
    std::fs::create_dir_all(&data).unwrap();

    // Base dataset inside data/ with 4 episodes (3 train, 1 val), 9 frames each.
    let ds_dir = data.join("arena");
    synth_arena(&ds_dir, 4, 8, true);
    let loaded = open_world(&ds_dir).unwrap();
    let ds_action = loaded.manifest.action_space.clone();
    let ds_classes = load_world_boxes(&ds_dir, "train").unwrap().unwrap().classes;
    let model_path = data.join("m4.folo");
    let cfg4 = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        ds_classes.len(),
        4,
        WorldActionConfig::from_action_space(&ds_action).unwrap(),
    )
    .with_class_names(ds_classes.clone());
    save_omni(&model_path, cfg4, Some(ds_action.clone()));

    let long_ctx_path = data.join("m16.folo");
    let cfg16 = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        ds_classes.len(),
        16,
        WorldActionConfig::from_action_space(&ds_action).unwrap(),
    )
    .with_class_names(ds_classes.clone());
    save_omni(&long_ctx_path, cfg16, Some(ds_action.clone()));

    let mcp = mock_mcp(&data, true);

    // 1. Train-only 9-frame dataset with context_len=16 succeeds via StartPadding::RepeatFirst.
    let train_only = data.join("train_only");
    synth_arena(&train_only, 4, 8, true);
    let mut m_to = WorldManifest::read_from(&train_only.join("world.yaml")).unwrap();
    m_to.splits.val.clear();
    m_to.write_to(&train_only.join("world.yaml")).unwrap();
    let res_to = call_ok(
        &mcp,
        "check_omni_dataset_compat",
        json!({ "model_path": "m16.folo", "dataset_path": "train_only" }),
    )
    .await;
    assert_eq!(res_to["compatible"], true);
    assert_eq!(res_to["checks"]["episodes_ok"], true);
    assert!(
        res_to["issues"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["severity"] == "warning" && i["category"] == "context")
    );

    // 2. Short val split still fails episodes_ok even when test split has a long 20-frame episode.
    let long_test_src = data.join("long_src");
    synth_arena(&long_test_src, 2, 19, false);
    let long_manifest = WorldManifest::read_from(&long_test_src.join("world.yaml")).unwrap();
    let long_shard = long_test_src.join(&long_manifest.splits.train[0]);
    let short_val_long_test = data.join("short_val_long_test");
    synth_arena(&short_val_long_test, 4, 8, false);
    std::fs::copy(&long_shard, short_val_long_test.join("test_000.fep")).unwrap();
    let mut m_sv = WorldManifest::read_from(&short_val_long_test.join("world.yaml")).unwrap();
    m_sv.splits.test = vec!["test_000.fep".into()];
    m_sv.write_to(&short_val_long_test.join("world.yaml")).unwrap();
    let res_sv = call_ok(
        &mcp,
        "check_omni_dataset_compat",
        json!({ "model_path": "m16.folo", "dataset_path": "short_val_long_test" }),
    )
    .await;
    assert_eq!(res_sv["compatible"], false);
    assert_eq!(res_sv["checks"]["episodes_ok"], false);

    // 3. Train sidecar missing an episode or wrong frame count fails class_names_ok; val-only sidecar warns.
    let bad_sc_dir = data.join("bad_sidecar");
    synth_arena(&bad_sc_dir, 4, 8, true);
    let mut sc = load_world_boxes(&bad_sc_dir, "train").unwrap().unwrap();
    let first_key = sc.episodes.keys().next().unwrap().clone();
    sc.episodes.get_mut(&first_key).unwrap().pop();
    save_world_boxes(&bad_sc_dir, "train", &sc).unwrap();
    let res_sc = call_ok(
        &mcp,
        "check_omni_dataset_compat",
        json!({ "model_path": "m4.folo", "dataset_path": "bad_sidecar" }),
    )
    .await;
    assert_eq!(res_sc["compatible"], false);
    assert_eq!(res_sc["checks"]["class_names_ok"], false);

    std::fs::remove_file(bad_sc_dir.join("train_boxes.json")).unwrap();
    let res_val_only = call_ok(
        &mcp,
        "check_omni_dataset_compat",
        json!({ "model_path": "m4.folo", "dataset_path": "bad_sidecar" }),
    )
    .await;
    assert_eq!(res_val_only["compatible"], true);
    assert!(res_val_only["issues"].as_array().unwrap().iter().any(|i| {
        i["severity"] == "warning"
            && i["category"] == "box_sidecar"
            && i["message"].as_str().unwrap().contains("train_boxes.json")
    }));

    // 4. world.yml manifest is accepted under --confine.
    let yml_dir = data.join("yml_ds");
    synth_arena(&yml_dir, 4, 8, true);
    std::fs::rename(yml_dir.join("world.yaml"), yml_dir.join("world.yml")).unwrap();
    let res_yml = call_ok(
        &mcp,
        "check_omni_dataset_compat",
        json!({ "model_path": "m4.folo", "dataset_path": "yml_ds" }),
    )
    .await;
    assert_eq!(res_yml["compatible"], true);

    // 5. Malformed action metadata (reversed continuous bounds) returns invalid_dataset under --confine.
    let bad_bounds = data.join("bad_bounds");
    std::fs::create_dir_all(&bad_bounds).unwrap();
    std::fs::write(
        bad_bounds.join("world.yaml"),
        "format_version: 1\nstorage: packed\ncodec: png\nresolution: [32, 32]\nfps: 15.0\n\
         action_space:\n  kind: continuous\n  dim: 1\n  names: [steer]\n  low: [1.0]\n  high: [-1.0]\n\
         has_rewards: false\nhas_dones: false\nsplits:\n  train: []\n  val: []\n  test: []\n",
    )
    .unwrap();
    assert_eq!(
        call_code(
            &mcp,
            "check_omni_dataset_compat",
            json!({ "model_path": "m4.folo", "dataset_path": "bad_bounds" })
        )
        .await,
        "invalid_dataset"
    );

    // 6. Whitespace-padded escaping split entry in world.yaml is blocked with path_outside_data_dir.
    let outside_ds = root.join("out_ds");
    synth_arena(&outside_ds, 2, 8, false);
    let pad_ds = data.join("padded_escape");
    std::fs::create_dir_all(&pad_ds).unwrap();
    let mut m_pad = WorldManifest::read_from(&outside_ds.join("world.yaml")).unwrap();
    let out_shard_rel = m_pad.splits.train[0].clone();
    m_pad.splits.train = vec![format!(" ../../out_ds/{out_shard_rel}")];
    m_pad.splits.val.clear();
    m_pad.write_to(&pad_ds.join("world.yaml")).unwrap();
    assert_eq!(
        call_code(
            &mcp,
            "check_omni_dataset_compat",
            json!({ "model_path": "m4.folo", "dataset_path": "padded_escape" })
        )
        .await,
        "path_outside_data_dir"
    );

    // 7. Loose frames dataset with out-of-range recorded action triggers action_space error.
    let loose_dir = data.join("loose_bad_act");
    let ep_frames = loose_dir.join("train").join("ep000").join("frames");
    std::fs::create_dir_all(&ep_frames).unwrap();
    let img = folo_data::Image { width: 32, height: 32, data: vec![0u8; 32 * 32 * 3] };
    let png = folo_data::encode(&img, folo_data::ImageFormat::Png).unwrap();
    for fi in 0..6 {
        std::fs::write(ep_frames.join(format!("{fi:06}.png")), &png).unwrap();
    }
    let steps =
        (0..5).map(|i| if i == 2 { "{\"action\": 99}\n" } else { "{\"action\": 0}\n" }).collect::<String>();
    std::fs::write(loose_dir.join("train").join("ep000").join("steps.jsonl"), steps).unwrap();
    let mut m_loose = WorldManifest::read_from(&ds_dir.join("world.yaml")).unwrap();
    m_loose.storage = folo_data::world::WorldStorage::Frames;
    m_loose.codec = folo_data::world::FrameCodec::Png;
    m_loose.has_rewards = false;
    m_loose.has_dones = false;
    m_loose.splits.train = vec!["train".into()];
    m_loose.splits.val.clear();
    m_loose.splits.test.clear();
    m_loose.write_to(&loose_dir.join("world.yaml")).unwrap();
    let res_loose = call_ok(
        &mcp,
        "check_omni_dataset_compat",
        json!({ "model_path": "m4.folo", "dataset_path": "loose_bad_act" }),
    )
    .await;
    assert_eq!(res_loose["compatible"], false);
    assert_eq!(res_loose["checks"]["action_space_ok"], false);

    // 8. Symlinked model, shard, and box sidecar pointing outside --data-dir are blocked (Unix).
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let outside_model = root.join("secret.folo");
        std::fs::copy(&model_path, &outside_model).unwrap();
        let linked_model = data.join("linked.folo");
        symlink(&outside_model, &linked_model).unwrap();
        assert_eq!(
            call_code(&mcp, "inspect_omni_model", json!({ "path": "linked.folo" })).await,
            "path_outside_data_dir"
        );

        let link_ds = data.join("symlink_sidecar_ds");
        synth_arena(&link_ds, 4, 8, false);
        let outside_sc = root.join("outside_boxes.json");
        std::fs::copy(ds_dir.join("train_boxes.json"), &outside_sc).unwrap();
        symlink(&outside_sc, link_ds.join("train_boxes.json")).unwrap();
        assert_eq!(
            call_code(
                &mcp,
                "check_omni_dataset_compat",
                json!({ "model_path": "m4.folo", "dataset_path": "symlink_sidecar_ds" })
            )
            .await,
            "path_outside_data_dir"
        );
    }
}
