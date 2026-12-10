use super::*;
use folo_data::world::FepShard;
use image::{ImageBuffer, Rgb};

fn write_rgb_png(path: &Path, w: u32, h: u32) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let buf: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_pixel(w, h, Rgb([32, 48, 64]));
    buf.save(path).unwrap();
}

fn sample_clip_meta(clip_id: &str, split: &str) -> ClipMeta {
    ClipMeta {
        clip_id: clip_id.into(),
        split: split.into(),
        source_id: "src".into(),
        scenario: "boss".into(),
        title: "t".into(),
        num_frames: 3,
        actions: vec![0, 5],
        hp_pct: vec![0.9, 0.88, 0.86],
        mana_pct: vec![0.8, 0.8, 0.8],
        flow_dx: vec![],
        flow_dy: vec![],
        flow_speed: vec![],
    }
}

fn write_real_fixture(root: &Path, img_size: u32, meta_name: &str, include_meta_img_size: bool) {
    for (split, cid) in [("train", "train_000"), ("val", "val_000")] {
        let clip_dir = root.join(format!("frames_{img_size}")).join(split).join(cid);
        for f in 0..3 {
            write_rgb_png(&clip_dir.join(format!("f{f:03}.png")), img_size, img_size);
        }
        let mut episodes = BTreeMap::new();
        episodes.insert(
            cid.to_string(),
            vec![
                vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.46, w: 0.1, h: 0.1 }],
                vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.46, w: 0.1, h: 0.1 }],
                vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.46, w: 0.1, h: 0.1 }],
            ],
        );
        let sidecar =
            WorldBoxSidecar { classes: CLASS_NAMES.iter().map(|s| (*s).to_string()).collect(), episodes };
        let labels_dir = root.join("labels_v3");
        fs::create_dir_all(&labels_dir).unwrap();
        save_world_boxes(&labels_dir, split, &sidecar).unwrap();
    }

    let mut meta_val = serde_json::to_value(DatasetMetaJson {
        hz: FPS,
        num_frames_per_clip: 3,
        action_names: ACTION_NAMES.iter().map(|s| (*s).to_string()).collect(),
        class_names: CLASS_NAMES.iter().map(|s| (*s).to_string()).collect(),
        train: vec![sample_clip_meta("train_000", "train")],
        val: vec![sample_clip_meta("val_000", "val")],
    })
    .unwrap();
    if include_meta_img_size {
        meta_val.as_object_mut().unwrap().insert("img_size".to_string(), serde_json::Value::from(img_size));
    }
    fs::write(root.join(meta_name), serde_json::to_string_pretty(&meta_val).unwrap()).unwrap();
}

#[test]
fn sanitize_frame_box_clamps_edges_and_rejects_invalid_or_non_finite() {
    let clipped = sanitize_frame_box(FrameBox { class_id: 1, cx: 0.99, cy: 0.01, w: 0.04, h: 0.04 })
        .expect("partially overlapping box should clamp cleanly");
    assert!((clipped.cx - 0.985).abs() < 1e-5);
    assert!((clipped.w - 0.03).abs() < 1e-5);
    assert!((clipped.cy - 0.015).abs() < 1e-5);
    assert!((clipped.h - 0.03).abs() < 1e-5);

    assert!(sanitize_frame_box(FrameBox { class_id: 1, cx: 1.5, cy: 0.5, w: 0.1, h: 0.1 }).is_none());
    assert!(sanitize_frame_box(FrameBox { class_id: 1, cx: f32::NAN, cy: 0.5, w: 0.1, h: 0.1 }).is_none());
    assert!(sanitize_frame_box(FrameBox { class_id: 99, cx: 0.5, cy: 0.5, w: 0.1, h: 0.1 }).is_none());
}

#[test]
fn pack_validators_reject_bad_sim_args_sidecar_and_non_finite_rewards() {
    assert!(validate_sim_pack_args(1, 1, 1, 32, 0.0).is_ok());
    assert!(validate_sim_pack_args(0, 1, 1, 32, 0.0).is_err());
    assert!(validate_sim_pack_args(1, 0, 1, 32, 0.0).is_err());
    assert!(validate_sim_pack_args(1, 1, 0, 32, 0.0).is_err());
    assert!(validate_sim_pack_args(1, 1, 1, 16, 0.0).is_err());
    assert!(validate_sim_pack_args(1, 1, 1, 48, 0.0).is_err());
    assert!(validate_sim_pack_args(1, 1, 1, 32, f32::NAN).is_err());
    assert!(validate_sim_pack_args(1, 1, 1, 32, 1.2).is_err());

    let bad_sidecar =
        WorldBoxSidecar { classes: vec!["player".into(), "enemy".into()], episodes: BTreeMap::new() };
    assert!(validate_boxes_sidecar("train", &bad_sidecar).is_err());

    assert!(compute_poe2_step_reward(0, f32::NAN, 0.8, 0.8, 0.8, 0.1, 0.1, 1, 1).is_err());
    assert!(compute_poe2_step_reward(0, 0.8, 0.8, f32::INFINITY, 0.8, 0.1, 0.1, 1, 1).is_err());
    let (r, died) = compute_poe2_step_reward(0, 0.9, 0.9, 0.9, 0.9, 0.0, 0.0, 1, 1).unwrap();
    assert!(r.is_finite() && !died);
}

#[test]
fn real_clip_validation_and_pack_emit_truncated_and_reject_bad_inputs() {
    let td = folo_test_support::TestDir::new("poe2-pack-real");
    let root = td.path();
    let clip_dir = root.join("frames_192").join("train").join("train_000");
    for f in 0..3 {
        write_rgb_png(&clip_dir.join(format!("f{f:03}.png")), IMG_SIZE, IMG_SIZE);
    }

    let base_clip = sample_clip_meta("train_000", "train");
    assert!(validate_real_clips("train", &[base_clip.clone()], root, IMG_SIZE, "dataset_meta.json").is_ok());

    // Reject out-of-range action (>= 8).
    let mut bad_act = base_clip.clone();
    bad_act.actions[1] = NUM_ACTIONS as u32;
    assert!(validate_real_clips("train", &[bad_act], root, IMG_SIZE, "dataset_meta.json").is_err());

    // Reject non-finite hp_pct.
    let mut bad_hp = base_clip.clone();
    bad_hp.hp_pct[1] = f32::NAN;
    assert!(validate_real_clips("train", &[bad_hp], root, IMG_SIZE, "dataset_meta.json").is_err());

    // Pack and verify DoneFlag::Truncated on final step when !died.
    let mut episodes = BTreeMap::new();
    episodes.insert(
        "train_000".to_string(),
        vec![
            vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.46, w: 0.1, h: 0.1 }],
            vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.46, w: 0.1, h: 0.1 }],
            vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.46, w: 0.1, h: 0.1 }],
        ],
    );
    let sidecar =
        WorldBoxSidecar { classes: CLASS_NAMES.iter().map(|s| (*s).to_string()).collect(), episodes };
    let staging = root.join("staging");
    fs::create_dir_all(&staging).unwrap();
    let mut splits = WorldSplits::default();
    pack_real_split("train", &[base_clip], &sidecar, root, &staging, IMG_SIZE, &mut splits).unwrap();
    let shard = FepShard::open(&staging.join("shards/train-0000.fep")).unwrap();
    let ep = shard.episode(0).unwrap();
    assert_eq!(ep.dones().unwrap(), Some(vec![DoneFlag::Running, DoneFlag::Truncated]));
    assert!(ep.rewards().unwrap().unwrap().iter().all(|r| r.is_finite()));

    // Wrong frame dimensions MUST be rejected.
    write_rgb_png(&clip_dir.join("f000.png"), 64, 64);
    let bad_dim_clip = sample_clip_meta("train_000", "train");
    assert!(
        validate_real_clips("train", &[bad_dim_clip.clone()], root, IMG_SIZE, "dataset_meta.json").is_err()
    );
    let staging2 = root.join("staging2");
    fs::create_dir_all(&staging2).unwrap();
    assert!(
        pack_real_split("train", &[bad_dim_clip], &sidecar, root, &staging2, IMG_SIZE, &mut splits).is_err()
    );
}

#[test]
fn pack_dynamic_img_size_256_and_meta_resolution_fallback() {
    let td = folo_test_support::TestDir::new("poe2-pack-256");
    let root = td.path();
    write_real_fixture(root, 256, "dataset_v3_meta.json", true);

    // 1. Explicit --img-size 256 + --meta-name dataset_v3_meta.json writes 256x256 shard & manifest.
    let args: Vec<String> = [
        "--work-dir",
        &root.display().to_string(),
        "--dataset-subdir",
        "dataset_v3",
        "--boxes-dir",
        &root.join("labels_v3").display().to_string(),
        "--meta-name",
        "dataset_v3_meta.json",
        "--img-size",
        "256",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    run_pack(&args).unwrap();

    let ds_dir = root.join("dataset_v3");
    let manifest = WorldManifest::read_from(&ds_dir.join(WORLD_MANIFEST_FILE)).unwrap();
    assert_eq!(manifest.resolution, [256, 256]);
    assert_eq!(manifest.environment.as_deref(), Some("poe2_real_gameplay_4hz_256"));
    let shard = FepShard::open(&ds_dir.join("shards/train-0000.fep")).unwrap();
    assert_eq!(shard.header().width, 256);
    assert_eq!(shard.header().height, 256);
    let expected_raw_meta = fs::read_to_string(root.join("dataset_v3_meta.json")).unwrap();
    assert_eq!(
        fs::read_to_string(ds_dir.join("dataset_meta.json")).unwrap(),
        expected_raw_meta,
        "dataset_meta.json must be staged atomically inside ds_root"
    );

    // 2. Omitting --img-size automatically infers 256 from dataset_v3_meta.json `"img_size": 256`,
    //    and stages dataset_meta.json inside ds_root without writing an external sibling copy.
    let args_inferred: Vec<String> = [
        "--work-dir",
        &root.display().to_string(),
        "--dataset-subdir",
        "dataset_v3_auto",
        "--boxes-dir",
        &root.join("labels_v3").display().to_string(),
        "--meta-name",
        "dataset_v3_meta.json",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    run_pack(&args_inferred).unwrap();
    let ds_auto = root.join("dataset_v3_auto");
    let manifest_auto = WorldManifest::read_from(&ds_auto.join(WORLD_MANIFEST_FILE)).unwrap();
    assert_eq!(manifest_auto.resolution, [256, 256]);
    assert_eq!(
        fs::read_to_string(ds_auto.join("dataset_meta.json")).unwrap(),
        expected_raw_meta,
        "dataset_meta.json must be atomically committed inside custom dataset_subdir"
    );
    assert!(
        !root.join("dataset_v3_auto_meta.json").exists(),
        "pack must NOT write non-atomic <dataset_subdir>_meta.json outside ds_root"
    );

    // 3. Default --dataset-subdir (`dataset`) + custom --meta-name commits ds_root/dataset_meta.json
    //    atomically without overwriting root/dataset_meta.json.
    fs::write(root.join("dataset_meta.json"), "{\"legacy\":true}").unwrap();
    let args_default_subdir: Vec<String> = [
        "--work-dir",
        &root.display().to_string(),
        "--boxes-dir",
        &root.join("labels_v3").display().to_string(),
        "--meta-name",
        "dataset_v3_meta.json",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    run_pack(&args_default_subdir).unwrap();
    assert_eq!(
        fs::read_to_string(root.join("dataset").join("dataset_meta.json")).unwrap(),
        expected_raw_meta,
        "default dataset_subdir must receive staged dataset_meta.json"
    );
    assert_eq!(
        fs::read_to_string(root.join("dataset_meta.json")).unwrap(),
        "{\"legacy\":true}",
        "root/dataset_meta.json must remain untouched when packing with custom --meta-name"
    );

    // 4. Resolution helper falls back to IMG_SIZE (192) when neither CLI nor meta specifies it.
    assert_eq!(resolve_real_img_size(None, None).unwrap(), IMG_SIZE);
    assert_eq!(resolve_real_img_size(None, Some(256)).unwrap(), 256);
    assert_eq!(resolve_real_img_size(Some(128), Some(256)).unwrap(), 128);
}

#[test]
fn pack_from_sim_stages_dataset_meta_inside_ds_root_atomically() {
    let td = folo_test_support::TestDir::new("poe2-pack-sim-meta");
    let root = td.path();
    let args: Vec<String> = [
        "--work-dir",
        &root.display().to_string(),
        "--from-sim",
        "--sim-train-eps",
        "1",
        "--sim-val-eps",
        "1",
        "--sim-steps",
        "2",
        "--sim-size",
        "32",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    run_pack(&args).unwrap();
    let ds_dir = root.join("sim_dataset");
    assert!(
        ds_dir.join("dataset_meta.json").is_file(),
        "sim pack must stage dataset_meta.json atomically inside ds_root"
    );
    assert!(
        !root.join("sim_dataset_meta.json").exists(),
        "sim pack must not write non-atomic sibling metadata outside ds_root"
    );
    let parsed: DatasetMetaJson =
        serde_json::from_str(&fs::read_to_string(ds_dir.join("dataset_meta.json")).unwrap()).unwrap();
    assert_eq!(parsed.train.len(), 1);
    assert_eq!(parsed.val.len(), 1);
}

#[test]
fn pack_rejects_invalid_img_size_and_meta_name_path_traversal() {
    for bad in [0u32, 31, 100] {
        assert!(validate_img_size("--img-size", bad).is_err(), "expected {bad} to fail");
        assert!(resolve_real_img_size(Some(bad), None).is_err());
        assert!(resolve_real_img_size(None, Some(bad)).is_err());
        let args = vec!["--img-size".to_string(), bad.to_string()];
        assert!(run_pack(&args).is_err(), "run_pack must reject --img-size {bad}");
    }
    assert!(validate_img_size("--img-size", 32).is_ok());
    assert!(validate_img_size("--img-size", 192).is_ok());
    assert!(validate_img_size("--img-size", 256).is_ok());

    for bad_meta in [
        "",
        ".",
        "..",
        "../dataset_meta.json",
        "sub/dataset_meta.json",
        r"sub\dataset_meta.json",
        "/etc/passwd",
        "C:dataset_meta.json",
        "bad\0name.json",
    ] {
        assert!(validate_meta_name("--meta-name", bad_meta).is_err(), "expected `{bad_meta}` to be rejected");
        let args = vec!["--meta-name".to_string(), bad_meta.to_string()];
        assert!(run_pack(&args).is_err(), "run_pack must reject --meta-name `{bad_meta}`");
    }
    assert_eq!(validate_meta_name("--meta-name", "dataset_v3_meta.json").unwrap(), "dataset_v3_meta.json");
}

#[test]
fn pack_flag_validation_accepts_dataset_subdir_img_size_and_meta_name() {
    let ok: Vec<String> = [
        "--work-dir",
        "work-omni-poe2",
        "--dataset-subdir",
        "dataset_v3",
        "--boxes-dir",
        "work-omni-poe2/labels_v3",
        "--img-size",
        "256",
        "--meta-name",
        "dataset_v3_meta.json",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    assert!(validate_pack_flags(&ok).is_ok());
    assert!(validate_pack_flags(&["--dataset-subdir".to_string()]).is_err());
    assert!(validate_pack_flags(&["--img-size".to_string()]).is_err());
    assert!(validate_pack_flags(&["--meta-name".to_string()]).is_err());
    assert!(validate_pack_flags(&["--unknown-pack-flag".to_string()]).is_err());
}

#[test]
fn replace_dir_atomically_preserves_dotted_names_and_rejects_missing_filename() {
    let td = folo_test_support::TestDir::new("poe2-pack-atomic");
    let root = td.path();
    let sibling_bak = root.join("dataset.bak");
    fs::create_dir_all(&sibling_bak).unwrap();
    fs::write(sibling_bak.join("keep.txt"), b"keep").unwrap();

    let dst = root.join("dataset.v2");
    let staging = root.join("dataset.v2.staging");
    fs::create_dir_all(&dst).unwrap();
    fs::write(dst.join("old.txt"), b"old").unwrap();
    fs::create_dir_all(&staging).unwrap();
    fs::write(staging.join("new.txt"), b"new").unwrap();

    replace_dir_atomically(&staging, &dst).unwrap();
    assert!(dst.join("new.txt").is_file());
    assert!(!dst.join("old.txt").exists());
    assert!(sibling_bak.join("keep.txt").is_file(), "sibling dataset.bak must not be touched");
    assert!(!root.join("dataset.v2.bak").exists());
    assert!(replace_dir_atomically(&staging, Path::new("..")).is_err());
}
