//! Deterministic unit & integration tests for `inspect_omni_model` and `check_omni_dataset_compat`.

use std::path::Path;

use folo_core::rng::Rng;
use folo_data::world::boxes::{load_world_boxes, save_world_boxes};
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

use super::listed;
use crate::server::FoloMcp;
use crate::test_support::{
    assert_fields, call_err, call_ok, expect_code, expect_codes, mock_mcp, png_bytes, read_only_mock,
    validate_output_schema as validate_schema, write_file,
};

const INSPECT: &str = "inspect_omni_model";
const COMPAT: &str = "check_omni_dataset_compat";

async fn inspect(mcp: &FoloMcp, path: &str) -> Value {
    call_ok(mcp, INSPECT, json!({ "path": path })).await
}

fn pair(model: &str, dataset: &str) -> Value {
    json!({ "model_path": model, "dataset_path": dataset })
}

async fn compat(mcp: &FoloMcp, model: &str, dataset: &str) -> Value {
    call_ok(mcp, COMPAT, pair(model, dataset)).await
}

fn warnings(out: &Value) -> Vec<&str> {
    out["readiness_warnings"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect()
}

#[track_caller]
fn assert_capabilities(out: &Value, enabled: bool) {
    for capability in
        ["temporal_memory", "occlusion_recovery", "object_conditioned_dynamics", "action_conditioned"]
    {
        assert_eq!(out["capabilities"][capability], enabled, "{capability}");
    }
}

#[track_caller]
fn assert_mismatch(out: &Value, check: &str) {
    assert_eq!(out["compatible"], false, "{out}");
    assert_eq!(out["checks"][check], false, "{check}: {out}");
}

fn has_issue(out: &Value, severity: &str, category: &str, matches: impl Fn(&Value) -> bool) -> bool {
    out["issues"]
        .as_array()
        .unwrap()
        .iter()
        .any(|i| i["severity"] == severity && i["category"] == category && matches(i))
}

fn tiny_model(classes: usize, context: usize, action: WorldActionConfig) -> OmniModelConfig {
    OmniModelConfig::new(OmniScale::TinyTest, [32, 32], classes, context, action)
}

struct Arena {
    classes: Vec<String>,
    action: ActionSpace,
}

impl Arena {
    fn new(path: &Path) -> Self {
        synth_arena(path, 4, 8, true);
        let action = open_world(path).unwrap().manifest.action_space.clone();
        let classes = load_world_boxes(path, "train").unwrap().unwrap().classes;
        Self { classes, action }
    }

    fn model(&self, context: usize) -> OmniModelConfig {
        let action = WorldActionConfig::from_action_space(&self.action).unwrap();
        tiny_model(self.classes.len(), context, action).with_class_names(self.classes.clone())
    }
}

fn save_omni(path: &Path, cfg: OmniModelConfig, action_space: Option<ActionSpace>) {
    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(0)).unwrap();
    let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 4, action_space).unwrap();
    save_omni_weights(path, &model, &meta, None).unwrap();
}

fn edit_manifest(dir: &Path, f: impl FnOnce(&mut WorldManifest)) {
    let p = dir.join("world.yaml");
    let mut m = WorldManifest::read_from(&p).unwrap();
    f(&mut m);
    m.write_to(&p).unwrap();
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
    let cfg = tiny_model(classes.len(), 4, WorldActionConfig::Discrete { num_actions: 9 })
        .with_class_names(classes.clone())
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_iou_head(true)
        .with_o2o_head(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);
    save_omni(&weights, cfg, Some(action_space));

    let mcp = mock_mcp(dir.path(), false);
    let out = inspect(&mcp, weights.to_str().unwrap()).await;
    validate_schema(INSPECT, &out);

    assert_fields(
        &out,
        json!({
            "file_kind": "weights", "dtype": "F32", "scale": "folo-omni-tiny",
            "image_size": [32, 32], "operating_size": [32, 32], "num_classes": 4,
            "class_names": classes, "context_len": 4, "latent_space": false,
            "latent_channels": 3, "effective_downsample": 1, "memory_channels": 8,
            "has_object_prior": true, "has_predictive_fusion": true, "has_reward_done": true,
            "has_iou_head": true, "has_o2o": true, "format_spec": 1,
            "default_solver": "euler", "default_denoise_steps": 4,
            // 4 * 3 * 32 * 32 * 4 + 8 * 4 * 4 * 4 = 49152 + 512 = 49664 bytes
            "estimated_context_bytes": 49_664, "readiness_warnings": []
        }),
    );
    assert_fields(
        &out["action_space"],
        json!({ "kind": "discrete", "size": 9, "passive": false, "names": action_names }),
    );
    assert!(out["tensor_count"].as_u64().unwrap() > 0);
    assert_eq!(out["model_tensor_count"], out["tensor_count"]);
    assert!(out["approx_weight_bytes"].as_u64().unwrap() > 0);
    assert_eq!(out["estimated_weights_bytes"], out["approx_weight_bytes"]);
    assert!(out["file_bytes"].as_u64().unwrap() > out["approx_weight_bytes"].as_u64().unwrap());
    assert_capabilities(&out, true);
    assert_fields(&out["capabilities"], json!({ "action_kind": "discrete", "nms_free_o2o": true }));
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

    let out_a = inspect(&mcp, "limited.folo").await;
    validate_schema(INSPECT, &out_a);
    let warns = warnings(&out_a);
    for needle in [
        "memory_channels=0",
        "temporal context window",
        "context_len=2",
        "256x256",
        "latent_space=true",
        "predictive_fusion",
        "object_prior",
        "passive",
        "predict_reward_done=false",
        "class_names",
    ] {
        assert!(warns.iter().any(|w| w.contains(needle)), "missing {needle:?} in {warns:?}");
    }
    assert_capabilities(&out_a, false);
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

    let out_b = inspect(&mcp, "latent.folo").await;
    validate_schema(INSPECT, &out_b);
    let warns_b = warnings(&out_b);
    assert_fields(
        &out_b,
        json!({ "latent_space": true, "latent_channels": 4, "effective_downsample": 8, "operating_size": [32, 32] }),
    );
    assert_eq!(
        (&out_b["action_space"]["kind"], &out_b["capabilities"]["action_kind"]),
        (&json!("continuous"), &json!("continuous"))
    );
    assert!(!warns_b.iter().any(|w| w.contains("pixel-space")), "{warns_b:?}");
    assert!(warns_b.iter().any(|w| w.contains("vae_fingerprint")), "{warns_b:?}");
}

#[tokio::test]
async fn check_omni_dataset_compat_pass_and_mismatches() {
    let dir = folo_test_support::TestDir::new("mcp-omni-compat");
    let ds_dir = dir.join("arena_ds");
    let arena = Arena::new(&ds_dir);
    assert_eq!(arena.classes, ["player", "bouncer", "star", "obstacle"]);

    let matching_model = dir.join("match.folo");
    let match_cfg = arena.model(4).with_memory_channels(8);
    save_omni(&matching_model, match_cfg, Some(arena.action.clone()));

    let mcp = mock_mcp(dir.path(), false);

    // 1. Fully compatible case.
    let ok = compat(&mcp, "match.folo", "arena_ds").await;
    validate_schema(COMPAT, &ok);
    assert_fields(&ok, json!({ "compatible": true, "error_count": 0, "warning_count": 0 }));
    for check in ["action_space_ok", "class_names_ok", "rewards_dones_ok", "episodes_ok", "resolution_ok"] {
        assert_eq!(ok["checks"][check], true, "{check}");
    }
    assert_fields(&ok["dataset"]["episodes"], json!({ "train": 3, "val": 1 }));
    assert_fields(&ok["dataset"]["box_sidecars"], json!({ "train": true, "val": true }));

    // 2. Wrong action space (continuous model vs discrete dataset).
    let wrong_act = dir.join("wrong_act.folo");
    let wrong_act_cfg = tiny_model(arena.classes.len(), 4, WorldActionConfig::Continuous { dim: 2 })
        .with_class_names(arena.classes.clone());
    save_omni(&wrong_act, wrong_act_cfg, None);
    let res_act = compat(&mcp, "wrong_act.folo", "arena_ds").await;
    validate_schema(COMPAT, &res_act);
    assert_mismatch(&res_act, "action_space_ok");
    assert!(has_issue(&res_act, "error", "action_space", |i| !i["fix_hint"].as_str().unwrap().is_empty()));

    // 3. Wrong class order (swapped class_names in checkpoint vs dataset sidecars).
    let wrong_order = dir.join("wrong_order.folo");
    let swapped = vec!["bouncer".into(), "player".into(), "star".into(), "obstacle".into()];
    let wrong_order_cfg =
        tiny_model(swapped.len(), 4, WorldActionConfig::from_action_space(&arena.action).unwrap())
            .with_class_names(swapped);
    save_omni(&wrong_order, wrong_order_cfg, Some(arena.action.clone()));
    let res_order = compat(&mcp, "wrong_order.folo", "arena_ds").await;
    validate_schema(COMPAT, &res_order);
    assert_mismatch(&res_order, "class_names_ok");
    assert!(has_issue(&res_order, "error", "class_names", |i| i["message"]
        .as_str()
        .unwrap()
        .contains("order")));

    // 4. Context length longer than all episodes (9 frames vs context_len=16 -> needs 17 frames).
    let long_ctx = dir.join("long_ctx.folo");
    let long_ctx_cfg = arena.model(16);
    save_omni(&long_ctx, long_ctx_cfg, Some(arena.action.clone()));
    let res_ctx = compat(&mcp, "long_ctx.folo", "arena_ds").await;
    validate_schema(COMPAT, &res_ctx);
    assert_mismatch(&res_ctx, "episodes_ok");
    assert!(has_issue(&res_ctx, "error", "context", |_| true));

    // 5. Missing box sidecars produces warning (still compatible for world-only training).
    let nobox_dir = dir.join("arena_nobox");
    synth_arena(&nobox_dir, 4, 8, false);
    let res_nobox = compat(&mcp, "match.folo", "arena_nobox").await;
    validate_schema(COMPAT, &res_nobox);
    assert_eq!(res_nobox["compatible"], true);
    assert_eq!(res_nobox["dataset"]["box_sidecars"]["train"], false);
    assert!(has_issue(&res_nobox, "warning", "class_names", |_| true));

    // 6. Split sidecar disagreement triggers blocking error.
    let mut val_sidecar = load_world_boxes(&ds_dir, "val").unwrap().unwrap();
    val_sidecar.classes = vec!["other0".into(), "other1".into(), "other2".into(), "other3".into()];
    save_world_boxes(&ds_dir, "val", &val_sidecar).unwrap();
    let res_split = compat(&mcp, "match.folo", "arena_ds").await;
    assert_mismatch(&res_split, "class_names_ok");
}

#[tokio::test]
async fn inspect_and_compat_errors_confine_and_read_only() {
    let root = folo_test_support::TestDir::new("mcp-omni-errors");
    let data = root.join("data");
    std::fs::create_dir_all(&data).unwrap();
    let outside_model = root.join("outside.folo");
    let inside_model = data.join("inside.folo");
    let cfg = tiny_model(4, 4, WorldActionConfig::Discrete { num_actions: 9 })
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
    expect_codes(
        &mcp,
        &[
            (INSPECT, json!({ "path": "missing.folo" }), "path_not_found"),
            (INSPECT, json!({ "path": "not_a_world_ds" }), "invalid_weights"),
            (INSPECT, json!({ "path": "corrupt.folo" }), "invalid_weights"),
            (COMPAT, pair("inside.folo", "missing_ds"), "path_not_found"),
            (COMPAT, pair("inside.folo", "not_a_world_ds"), "unknown_format"),
        ],
    )
    .await;
    let e_world = call_err(&mcp, INSPECT, json!({ "path": "world_only.folo" })).await;
    assert_eq!(e_world.body.code, "invalid_weights");
    assert!(e_world.body.message.contains("world"), "{}", e_world.body.message);

    // Confined server blocks path traversal outside --data-dir while allowing relative paths inside.
    let confined = mock_mcp(&data, true);
    assert_eq!(inspect(&confined, "inside.folo").await["scale"], "folo-omni-tiny");
    expect_codes(
        &confined,
        &[
            (INSPECT, json!({ "path": "../outside.folo" }), "path_outside_data_dir"),
            (COMPAT, pair("inside.folo", "../ds_out"), "path_outside_data_dir"),
        ],
    )
    .await;

    // Read-only server lists and allows both tools (neither mutates state).
    let ro_names: Vec<&str> = listed(true).map(|t| t.name).collect();
    assert!(ro_names.contains(&INSPECT) && ro_names.contains(&COMPAT));
    let (_, ro_mcp) = read_only_mock(&data, false);
    let ro_out = compat(&ro_mcp, "inside.folo", "ds_in").await;
    assert_eq!(ro_out["compatible"], true);
}

#[tokio::test]
async fn inspect_validates_sentinels_vae_meta_and_f16_runtime_estimates() {
    let dir = folo_test_support::TestDir::new("mcp-omni-header-strict");
    let cfg = tiny_model(2, 4, WorldActionConfig::Discrete { num_actions: 4 })
        .with_class_names(vec!["a".into(), "b".into()])
        .with_memory_channels(8);
    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(0)).unwrap();
    let meta = OmniWeightsMeta::new(cfg.clone(), OdeSolver::Euler, 4, None).unwrap();

    // 1. F16 export: runtime estimate reflects F32 native loader (2x stored F16 payload) + F32 context.
    let f16_path = dir.join("model_f16.folo");
    export_omni_f16(&f16_path, &model, &meta, None).unwrap();
    let mcp = mock_mcp(dir.path(), false);
    let f16_out = inspect(&mcp, "model_f16.folo").await;
    validate_schema(INSPECT, &f16_out);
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
    expect_code(&mcp, INSPECT, json!({ "path": "empty_tensors.folo" }), "invalid_weights").await;

    // 3. Non-numeric folo.omni.vae_fingerprint must fail validation rather than suppressing warnings.
    let bad_fp_path = dir.join("bad_vae_fp.folo");
    let mut bad_cm = meta.to_custom_metadata(FileKind::Weights, None).unwrap();
    bad_cm.extra.insert("folo.omni.vae_fingerprint".into(), "not-a-u64".into());
    let mut bad_bytes = Vec::new();
    folo_nn::io::write_weights_any(&mut bad_bytes, &FileMetadata::from(bad_cm), &model).unwrap();
    std::fs::write(&bad_fp_path, bad_bytes).unwrap();
    expect_code(&mcp, INSPECT, json!({ "path": "bad_vae_fp.folo" }), "invalid_weights").await;
}

#[tokio::test]
async fn compat_per_split_readiness_sidecar_alignment_actions_and_confine_edges() {
    let root = folo_test_support::TestDir::new("mcp-omni-compat-edges");
    let data = root.join("data");
    std::fs::create_dir_all(&data).unwrap();

    // Base dataset inside data/ with 4 episodes (3 train, 1 val), 9 frames each.
    let ds_dir = data.join("arena");
    let arena = Arena::new(&ds_dir);
    let model_path = data.join("m4.folo");
    save_omni(&model_path, arena.model(4), Some(arena.action.clone()));
    save_omni(&data.join("m16.folo"), arena.model(16), Some(arena.action.clone()));

    let mcp = mock_mcp(&data, true);

    // 1. Train-only 9-frame dataset with context_len=16 succeeds via StartPadding::RepeatFirst.
    let train_only = data.join("train_only");
    synth_arena(&train_only, 4, 8, true);
    edit_manifest(&train_only, |m| m.splits.val.clear());
    let res_to = compat(&mcp, "m16.folo", "train_only").await;
    assert_eq!((&res_to["compatible"], &res_to["checks"]["episodes_ok"]), (&json!(true), &json!(true)));
    assert!(has_issue(&res_to, "warning", "context", |_| true));

    // 2. Short val split still fails episodes_ok even when test split has a long 20-frame episode.
    let long_test_src = data.join("long_src");
    synth_arena(&long_test_src, 2, 19, false);
    let long_shard = long_test_src
        .join(&WorldManifest::read_from(&long_test_src.join("world.yaml")).unwrap().splits.train[0]);
    let short_val_long_test = data.join("short_val_long_test");
    synth_arena(&short_val_long_test, 4, 8, false);
    std::fs::copy(&long_shard, short_val_long_test.join("test_000.fep")).unwrap();
    edit_manifest(&short_val_long_test, |m| m.splits.test = vec!["test_000.fep".into()]);
    assert_mismatch(&compat(&mcp, "m16.folo", "short_val_long_test").await, "episodes_ok");

    // 3. Train sidecar missing an episode or wrong frame count fails class_names_ok; val-only sidecar warns.
    let bad_sc_dir = data.join("bad_sidecar");
    synth_arena(&bad_sc_dir, 4, 8, true);
    let mut sc = load_world_boxes(&bad_sc_dir, "train").unwrap().unwrap();
    let first_key = sc.episodes.keys().next().unwrap().clone();
    sc.episodes.get_mut(&first_key).unwrap().pop();
    save_world_boxes(&bad_sc_dir, "train", &sc).unwrap();
    assert_mismatch(&compat(&mcp, "m4.folo", "bad_sidecar").await, "class_names_ok");

    std::fs::remove_file(bad_sc_dir.join("train_boxes.json")).unwrap();
    let res_val_only = compat(&mcp, "m4.folo", "bad_sidecar").await;
    assert_eq!(res_val_only["compatible"], true);
    assert!(has_issue(&res_val_only, "warning", "box_sidecar", |i| i["message"]
        .as_str()
        .unwrap()
        .contains("train_boxes.json")));

    // 4. world.yml manifest is accepted under --confine.
    let yml_dir = data.join("yml_ds");
    synth_arena(&yml_dir, 4, 8, true);
    std::fs::rename(yml_dir.join("world.yaml"), yml_dir.join("world.yml")).unwrap();
    assert_eq!(compat(&mcp, "m4.folo", "yml_ds").await["compatible"], true);

    // 5. Malformed action metadata (reversed continuous bounds) returns invalid_dataset under --confine.
    write_file(
        &data.join("bad_bounds/world.yaml"),
        b"format_version: 1\nstorage: packed\ncodec: png\nresolution: [32, 32]\nfps: 15.0\n\
         action_space:\n  kind: continuous\n  dim: 1\n  names: [steer]\n  low: [1.0]\n  high: [-1.0]\n\
         has_rewards: false\nhas_dones: false\nsplits:\n  train: []\n  val: []\n  test: []\n",
    );
    expect_code(&mcp, COMPAT, pair("m4.folo", "bad_bounds"), "invalid_dataset").await;

    // 6. Whitespace-padded escaping split entry in world.yaml is blocked with path_outside_data_dir.
    let outside_ds = root.join("out_ds");
    synth_arena(&outside_ds, 2, 8, false);
    let pad_ds = data.join("padded_escape");
    std::fs::create_dir_all(&pad_ds).unwrap();
    let mut m_pad = WorldManifest::read_from(&outside_ds.join("world.yaml")).unwrap();
    m_pad.splits.train = vec![format!(" ../../out_ds/{}", m_pad.splits.train[0])];
    m_pad.splits.val.clear();
    m_pad.write_to(&pad_ds.join("world.yaml")).unwrap();
    expect_code(&mcp, COMPAT, pair("m4.folo", "padded_escape"), "path_outside_data_dir").await;

    // 7. Loose frames dataset with out-of-range recorded action triggers action_space error.
    let loose_dir = data.join("loose_bad_act");
    let png = png_bytes(32, 32, [0; 3]);
    for fi in 0..6 {
        write_file(&loose_dir.join(format!("train/ep000/frames/{fi:06}.png")), &png);
    }
    let steps =
        (0..5).map(|i| if i == 2 { "{\"action\": 99}\n" } else { "{\"action\": 0}\n" }).collect::<String>();
    write_file(&loose_dir.join("train/ep000/steps.jsonl"), steps.as_bytes());
    let mut m_loose = WorldManifest::read_from(&ds_dir.join("world.yaml")).unwrap();
    (m_loose.storage, m_loose.codec, m_loose.has_rewards, m_loose.has_dones) =
        (folo_data::world::WorldStorage::Frames, folo_data::world::FrameCodec::Png, false, false);
    (m_loose.splits.train, m_loose.splits.val, m_loose.splits.test) = (vec!["train".into()], vec![], vec![]);
    m_loose.write_to(&loose_dir.join("world.yaml")).unwrap();
    assert_mismatch(&compat(&mcp, "m4.folo", "loose_bad_act").await, "action_space_ok");

    // 8. Symlinked model, shard, and box sidecar pointing outside --data-dir are blocked (Unix).
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let outside_model = root.join("secret.folo");
        std::fs::copy(&model_path, &outside_model).unwrap();
        let linked_model = data.join("linked.folo");
        symlink(&outside_model, &linked_model).unwrap();
        expect_code(&mcp, INSPECT, json!({ "path": "linked.folo" }), "path_outside_data_dir").await;

        let link_ds = data.join("symlink_sidecar_ds");
        synth_arena(&link_ds, 4, 8, false);
        let outside_sc = root.join("outside_boxes.json");
        std::fs::copy(ds_dir.join("train_boxes.json"), &outside_sc).unwrap();
        symlink(&outside_sc, link_ds.join("train_boxes.json")).unwrap();
        expect_code(&mcp, COMPAT, pair("m4.folo", "symlink_sidecar_ds"), "path_outside_data_dir").await;
    }
}
