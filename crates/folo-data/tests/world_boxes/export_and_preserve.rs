//! Regression tests for safe, atomic, staged `export_world_split_to_yolo` and sidecar preservation
//! across `pack_world`, `packed_world_len`, `pack_frames_to_fep`, and `split_world_dataset`.

use folo_data::check::{CheckOptions, check};
use folo_data::world::{
    FrameBox, FrameCodec, PolicyKind, WorldBoxSidecar, WorldDataset, WorldSplitConfig, WorldSynthConfig,
    export_world_split_to_yolo, load_world_boxes, open_world, pack_frames_to_fep, pack_world,
    packed_world_len, save_world_boxes, split_world_dataset, write_world_synth,
};
use folo_data::{Dataset, Image, ImageFormat, Split, open, write_image};
use folo_test_support::TestDir;
use std::collections::BTreeMap;
use std::path::Path;

fn make_loose_world_with_splits(root: &Path, splits: &[&str]) {
    let mut splits_yaml = String::new();
    for (si, &s) in splits.iter().enumerate() {
        let ep_dir = root.join("episodes").join(s).join(format!("{s}-ep0"));
        let frames_dir = ep_dir.join("frames");
        std::fs::create_dir_all(&frames_dir).unwrap();
        let img0 = Image { width: 32, height: 32, data: vec![40u8 + (si as u8) * 50; 32 * 32 * 3] };
        let img1 = Image { width: 32, height: 32, data: vec![65u8 + (si as u8) * 50; 32 * 32 * 3] };
        write_image(&img0, &frames_dir.join("000000.png"), ImageFormat::Png).unwrap();
        write_image(&img1, &frames_dir.join("000001.png"), ImageFormat::Png).unwrap();
        std::fs::write(ep_dir.join("steps.jsonl"), "{\"action\":0,\"reward\":0.0,\"done\":\"running\"}\n")
            .unwrap();
        splits_yaml.push_str(&format!("  {s}:\n    - episodes/{s}\n"));

        let mut eps = BTreeMap::new();
        eps.insert(
            format!("{s}-ep0"),
            vec![
                vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.25, h: 0.25 }],
                vec![FrameBox { class_id: 1, cx: 0.3, cy: 0.6, w: 0.2, h: 0.3 }],
            ],
        );
        let sc = WorldBoxSidecar { classes: vec!["paddle".into(), "ball".into()], episodes: eps };
        save_world_boxes(root, s, &sc).unwrap();
    }
    let world_yaml = format!(
        "format_version: 1\nstorage: frames\ncodec: png\nfps: 15.0\nresolution: [32, 32]\naction_space:\n  kind: discrete\n  names: [noop]\nhas_rewards: true\nhas_dones: true\nsplits:\n{splits_yaml}"
    );
    std::fs::write(root.join("world.yaml"), world_yaml).unwrap();
}

#[test]
fn export_world_split_to_yolo_opens_and_checks_cleanly_with_zero_issues() {
    let world_dir = TestDir::new("world-boxes-yolo-src");
    let yolo_single = TestDir::new("world-boxes-yolo-single");
    let yolo_multi = TestDir::new("world-boxes-yolo-multi");

    let cfg = WorldSynthConfig {
        environment: "breakout".into(),
        episodes: 5,
        val_fraction: 0.2,
        resolution: [64, 64],
        max_steps: 12,
        codec: FrameCodec::RawRgb24,
        policy: PolicyKind::Expert,
        seed: 123,
        include_boxes: true,
        ..Default::default()
    };
    let written = write_world_synth(&cfg, world_dir.path()).unwrap();

    // Single-split export ("train", frame_stride = 2).
    let n_train = export_world_split_to_yolo(world_dir.path(), "train", yolo_single.path(), 2).unwrap();
    assert!(n_train > 0);

    let ds_single = open(yolo_single.path()).unwrap();
    assert_eq!(ds_single.classes, vec!["paddle", "ball", "brick"]);
    assert_eq!(ds_single.split(Split::Train).len(), n_train);
    assert!(ds_single.report.issues.is_empty(), "open report issues: {:?}", ds_single.report.issues);

    let report_single = check(yolo_single.path(), &CheckOptions::default()).unwrap();
    assert!(
        report_single.issues.is_empty(),
        "expected ZERO check issues on single-split YOLO export, got: {:?}",
        report_single.issues
    );

    // Multi-split export ("train" then "val" into the same output directory).
    let n_tr = export_world_split_to_yolo(world_dir.path(), "train", yolo_multi.path(), 3).unwrap();
    let n_va = export_world_split_to_yolo(world_dir.path(), "val", yolo_multi.path(), 3).unwrap();
    assert!(n_tr > 0 && n_va > 0);
    assert_eq!(written.episodes, [4, 1]);

    // Re-exporting an already-present split into the same folder must be refused.
    assert!(export_world_split_to_yolo(world_dir.path(), "train", yolo_multi.path(), 3).is_err());
    // frame_stride = 0 must be refused.
    assert!(export_world_split_to_yolo(world_dir.path(), "test", yolo_multi.path(), 0).is_err());

    let ds_multi = open(yolo_multi.path()).unwrap();
    assert_eq!(ds_multi.classes, vec!["paddle", "ball", "brick"]);
    assert_eq!(ds_multi.split_sizes(), [n_tr, n_va, 0]);
    assert!(ds_multi.report.issues.is_empty(), "open report issues: {:?}", ds_multi.report.issues);

    let report_multi = check(yolo_multi.path(), &CheckOptions::default()).unwrap();
    assert!(
        report_multi.issues.is_empty(),
        "expected ZERO check issues on multi-split YOLO export, got: {:?}",
        report_multi.issues
    );
}

#[test]
fn export_yolo_failed_export_rolls_back_cleanly_so_retry_succeeds() {
    let world_dir = TestDir::new("world-boxes-export-rollback-src");
    let yolo_dir = TestDir::new("world-boxes-export-rollback-out");
    make_loose_world_with_splits(world_dir.path(), &["train", "val"]);

    // First commit "train" cleanly.
    let n_tr = export_world_split_to_yolo(world_dir.path(), "train", yolo_dir.path(), 1).unwrap();
    assert_eq!(n_tr, 2);
    let yaml_before = std::fs::read_to_string(yolo_dir.path().join("data.yaml")).unwrap();

    // Corrupt frame 1 of "val" so frame decoding fails mid-export (after frame 0 succeeds).
    let val_frame_1 = world_dir.path().join("episodes/val/val-ep0/frames/000001.png");
    let good_bytes = std::fs::read(&val_frame_1).unwrap();
    std::fs::write(&val_frame_1, b"not a valid png").unwrap();

    assert!(
        export_world_split_to_yolo(world_dir.path(), "val", yolo_dir.path(), 1).is_err(),
        "corrupt val frame must fail export"
    );

    // Destination must have NO images/val, NO labels/val, NO leftover .folo-tmp-* dirs, and unchanged data.yaml!
    assert!(!yolo_dir.path().join("images/val").exists());
    assert!(!yolo_dir.path().join("labels/val").exists());
    for sub in ["images", "labels"] {
        let entries: Vec<String> = std::fs::read_dir(yolo_dir.path().join(sub))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["train".to_string()], "leftover entries in {sub}: {entries:?}");
    }
    assert_eq!(std::fs::read_to_string(yolo_dir.path().join("data.yaml")).unwrap(), yaml_before);

    // Restore valid PNG and retry -> must succeed cleanly!
    std::fs::write(&val_frame_1, &good_bytes).unwrap();
    let n_va = export_world_split_to_yolo(world_dir.path(), "val", yolo_dir.path(), 1).unwrap();
    assert_eq!(n_va, 2);
    let ds = open(yolo_dir.path()).unwrap();
    assert_eq!(ds.split_sizes(), [2, 2, 0]);
    assert!(check(yolo_dir.path(), &CheckOptions::default()).unwrap().issues.is_empty());

    // Fresh directory rollback test: corrupt frame 1 of train, fail, restore, retry into same fresh dir!
    let fresh_out = TestDir::new("world-boxes-export-fresh-rollback");
    let train_frame_1 = world_dir.path().join("episodes/train/train-ep0/frames/000001.png");
    let train_good = std::fs::read(&train_frame_1).unwrap();
    std::fs::write(&train_frame_1, b"corrupt png").unwrap();
    assert!(export_world_split_to_yolo(world_dir.path(), "train", fresh_out.path(), 1).is_err());
    std::fs::write(&train_frame_1, &train_good).unwrap();
    let n_retry = export_world_split_to_yolo(world_dir.path(), "train", fresh_out.path(), 1).unwrap();
    assert_eq!(n_retry, 2);
}

#[test]
fn export_yolo_validates_existing_yaml_splits_and_rejects_fresh_test_only_and_unsupported_layouts() {
    let world_dir = TestDir::new("world-boxes-export-yaml-src");
    make_loose_world_with_splits(world_dir.path(), &["train", "val", "test"]);

    // 1. Fresh `test`-only export must be rejected cleanly without creating data.yaml or directories.
    let fresh_test = TestDir::new("world-boxes-fresh-test-only");
    let err =
        export_world_split_to_yolo(world_dir.path(), "test", fresh_test.path(), 1).unwrap_err().to_string();
    assert!(err.contains("test"), "unexpected error: {err}");
    assert!(!fresh_test.path().join("data.yaml").exists());
    assert!(!fresh_test.path().join("images").exists());

    // 2. Incremental export reads committed splits from data.yaml (never probes images/<split>.is_dir()).
    let inc_dir = TestDir::new("world-boxes-incremental-yaml");
    export_world_split_to_yolo(world_dir.path(), "train", inc_dir.path(), 1).unwrap();
    // Create a stray unreferenced `images/val` directory — exporting "test" must NOT commit "val" into data.yaml!
    std::fs::create_dir_all(inc_dir.path().join("images/val")).unwrap();
    export_world_split_to_yolo(world_dir.path(), "test", inc_dir.path(), 1).unwrap();
    let yaml = std::fs::read_to_string(inc_dir.path().join("data.yaml")).unwrap();
    assert!(yaml.contains("train: images/train"));
    assert!(yaml.contains("test: images/test"));
    assert!(!yaml.contains("val:"), "must not infer uncommitted split from stray images/val dir:\n{yaml}");

    // 3. Unsupported existing split layout (`train: train.txt`) must be rejected BEFORE writing any files!
    let custom_dir = TestDir::new("world-boxes-unsupported-yaml");
    std::fs::write(custom_dir.path().join("data.yaml"), "train: train.txt\nnames:\n  0: paddle\n  1: ball\n")
        .unwrap();
    let err_txt =
        export_world_split_to_yolo(world_dir.path(), "val", custom_dir.path(), 1).unwrap_err().to_string();
    assert!(err_txt.contains("unsupported"), "unexpected error: {err_txt}");
    assert!(!custom_dir.path().join("images").exists(), "must reject before creating images/");
    assert!(!custom_dir.path().join("labels").exists(), "must reject before creating labels/");

    // 4. Unsupported `valid:` key and custom `path:` key must also be rejected before writing.
    let valid_key_dir = TestDir::new("world-boxes-valid-key-yaml");
    std::fs::write(
        valid_key_dir.path().join("data.yaml"),
        "train: images/train\nvalid: images/val\nnames: [paddle, ball]\n",
    )
    .unwrap();
    assert!(export_world_split_to_yolo(world_dir.path(), "test", valid_key_dir.path(), 1).is_err());
    assert!(!valid_key_dir.path().join("images").exists());

    let custom_path_dir = TestDir::new("world-boxes-custom-path-yaml");
    std::fs::write(
        custom_path_dir.path().join("data.yaml"),
        "path: ../somewhere_else\ntrain: images/train\nnames: [paddle, ball]\n",
    )
    .unwrap();
    assert!(export_world_split_to_yolo(world_dir.path(), "val", custom_path_dir.path(), 1).is_err());
    assert!(!custom_path_dir.path().join("images").exists());
}

#[test]
fn export_yolo_rejects_duplicate_episode_ids_in_world_split() {
    let world_dir = TestDir::new("world-boxes-dup-ep-export");
    let out_dir = TestDir::new("world-boxes-dup-ep-export-out");
    // Two separate directories listed in `splits.train` both having episode dir name `dup_ep`!
    for sub in ["a", "b"] {
        let ep_dir = world_dir.path().join("episodes").join(sub).join("dup_ep");
        let frames_dir = ep_dir.join("frames");
        std::fs::create_dir_all(&frames_dir).unwrap();
        let img = Image { width: 16, height: 16, data: vec![42u8; 16 * 16 * 3] };
        write_image(&img, &frames_dir.join("000000.png"), ImageFormat::Png).unwrap();
        write_image(&img, &frames_dir.join("000001.png"), ImageFormat::Png).unwrap();
        std::fs::write(ep_dir.join("steps.jsonl"), "{\"action\":0,\"reward\":0.0,\"done\":\"running\"}\n")
            .unwrap();
    }
    let world_yaml = "\
format_version: 1
storage: frames
codec: png
fps: 15.0
resolution: [16, 16]
action_space:
  kind: discrete
  names: [noop]
has_rewards: true
has_dones: true
splits:
  train:
    - episodes/a
    - episodes/b
";
    std::fs::write(world_dir.path().join("world.yaml"), world_yaml).unwrap();
    let mut eps = BTreeMap::new();
    eps.insert("dup_ep".to_string(), vec![vec![], vec![]]);
    save_world_boxes(
        world_dir.path(),
        "train",
        &WorldBoxSidecar { classes: vec!["obj".into()], episodes: eps },
    )
    .unwrap();

    let err =
        export_world_split_to_yolo(world_dir.path(), "train", out_dir.path(), 1).unwrap_err().to_string();
    assert!(err.contains("duplicate episode id"), "unexpected error: {err}");
    assert!(!out_dir.path().join("data.yaml").exists());
}

#[test]
fn sidecars_are_preserved_across_pack_frames_to_fep_pack_world_and_split_world_dataset() {
    // 1. `pack_frames_to_fep` preserves `<split>_boxes.json` sidecars from loose frames -> packed `.fep`.
    let loose_dir = TestDir::new("world-boxes-loose-pack");
    let fep_dir = TestDir::new("world-boxes-fep-pack");
    make_loose_world_with_splits(loose_dir.path(), &["train", "val"]);

    pack_frames_to_fep(loose_dir.path(), fep_dir.path(), FrameCodec::RawRgb24, 90, None).unwrap();
    let packed_ds = open_world(fep_dir.path()).unwrap();
    assert_eq!(packed_ds.train.load_boxes().unwrap(), load_world_boxes(loose_dir.path(), "train").unwrap());
    assert_eq!(packed_ds.val.load_boxes().unwrap(), load_world_boxes(loose_dir.path(), "val").unwrap());

    // 2. `pack_world` and `packed_world_len` include `<split>_boxes.json` in the tar archive.
    let expected_len = packed_world_len(&packed_ds).unwrap();
    let mut tar_bytes = Vec::new();
    let written_len = pack_world(&packed_ds, &mut tar_bytes).unwrap();
    assert_eq!(written_len, expected_len, "pack_world byte count must equal packed_world_len");
    assert_eq!(tar_bytes.len() as u64, expected_len);

    let unpacked_dir = TestDir::new("world-boxes-unpacked-tar");
    let mut archive = tar::Archive::new(tar_bytes.as_slice());
    archive.unpack(unpacked_dir.path()).unwrap();
    let unpacked_ds = open_world(unpacked_dir.path()).unwrap();
    assert_eq!(
        unpacked_ds.train.load_boxes().unwrap(),
        packed_ds.train.load_boxes().unwrap(),
        "train_boxes.json must survive pack_world tar round-trip"
    );
    assert_eq!(
        unpacked_ds.val.load_boxes().unwrap(),
        packed_ds.val.load_boxes().unwrap(),
        "val_boxes.json must survive pack_world tar round-trip"
    );

    // 3. `split_world_dataset` remaps box sidecars accurately across newly split train/val/test splits.
    let synth_dir = TestDir::new("world-boxes-split-src");
    let resplit_dir = TestDir::new("world-boxes-split-dst");
    let synth_cfg = WorldSynthConfig {
        environment: "pong".into(),
        episodes: 6,
        val_fraction: 0.33,
        resolution: [64, 64],
        max_steps: 6,
        codec: FrameCodec::RawRgb24,
        policy: PolicyKind::Expert,
        seed: 55,
        include_boxes: true,
        ..Default::default()
    };
    write_world_synth(&synth_cfg, synth_dir.path()).unwrap();
    let src_ds = open_world(synth_dir.path()).unwrap();
    let orig_train_sc = src_ds.train.load_boxes().unwrap().unwrap();
    let orig_val_sc = src_ds.val.load_boxes().unwrap().unwrap();
    let mut orig_all: BTreeMap<String, Vec<Vec<FrameBox>>> = orig_train_sc.episodes;
    orig_all.extend(orig_val_sc.episodes);

    let split_cfg = WorldSplitConfig { train_ratio: 0.5, val_ratio: 0.33, test_ratio: 0.17, seed: 13 };
    split_world_dataset(&src_ds, resplit_dir.path(), &split_cfg, FrameCodec::RawRgb24, 90, None).unwrap();

    let dst_ds = open_world(resplit_dir.path()).unwrap();
    assert_eq!(dst_ds.train.len() + dst_ds.val.len() + dst_ds.test.len(), 6);
    for split in Split::ALL {
        let sp = dst_ds.split(split);
        if sp.is_empty() {
            continue;
        }
        let sc = sp
            .load_boxes()
            .unwrap()
            .unwrap_or_else(|| panic!("expected {split}_boxes.json after split_world_dataset"));
        assert_eq!(sc.classes, orig_train_sc.classes);
        assert_eq!(sc.episodes.len(), sp.len());
        for ep in 0..sp.len() {
            let id = sp.episode_id(ep);
            assert_eq!(
                sc.episodes.get(id),
                orig_all.get(id),
                "remapped boxes for episode {id:?} in split {split:?} must match source"
            );
        }
    }
}

/// Creates an escaping filesystem link at `link_path` pointing outside the dataset root.
/// Uses a file symlink when permitted, falling back on Windows to an unprivileged directory junction
/// (which `resolve_contained_sidecar` also rejects before checking `is_file`).
fn create_escaping_link(link_path: &Path, outside_file: &Path, outside_dir: &Path) -> bool {
    #[cfg(unix)]
    {
        let _ = outside_dir;
        std::os::unix::fs::symlink(outside_file, link_path).is_ok()
    }
    #[cfg(windows)]
    {
        if std::os::windows::fs::symlink_file(outside_file, link_path).is_ok() {
            return true;
        }
        std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(link_path)
            .arg(outside_dir)
            .output()
            .is_ok_and(|o| o.status.success())
    }
}

#[test]
fn pack_rejects_escaping_sidecar_symlink_outside_dataset_root() {
    let world_dir = TestDir::new("world-boxes-symlink-world");
    let outside_dir = TestDir::new("world-boxes-symlink-outside");
    let fep_out = TestDir::new("world-boxes-symlink-fep-out");
    make_loose_world_with_splits(world_dir.path(), &["train"]);

    let sidecar_path = world_dir.path().join("train_boxes.json");
    let outside_file = outside_dir.path().join("secret_boxes.json");
    std::fs::copy(&sidecar_path, &outside_file).unwrap();
    std::fs::remove_file(&sidecar_path).unwrap();

    assert!(
        create_escaping_link(&sidecar_path, &outside_file, outside_dir.path()),
        "expected to create escaping symlink or Windows junction for containment regression test"
    );

    let ds = open_world(world_dir.path()).unwrap();

    let err_len = packed_world_len(&ds).unwrap_err().to_string();
    assert!(err_len.contains("outside"), "packed_world_len must reject escaping sidecar: {err_len}");

    let mut tar_buf = Vec::new();
    let err_pack = pack_world(&ds, &mut tar_buf).unwrap_err().to_string();
    assert!(err_pack.contains("outside"), "pack_world must reject escaping sidecar: {err_pack}");

    let err_fep = pack_frames_to_fep(world_dir.path(), fep_out.path(), FrameCodec::RawRgb24, 90, None)
        .unwrap_err()
        .to_string();
    assert!(err_fep.contains("outside"), "pack_frames_to_fep must reject escaping sidecar: {err_fep}");

    let err_load = load_world_boxes(world_dir.path(), "train").unwrap_err().to_string();
    assert!(err_load.contains("outside"), "load_world_boxes must reject escaping sidecar: {err_load}");

    // Clean up the link explicitly before TestDir teardown.
    let _ = std::fs::remove_file(&sidecar_path).or_else(|_| std::fs::remove_dir(&sidecar_path));
}

#[test]
fn export_yolo_rejects_test_when_declared_train_dir_is_missing_or_empty() {
    let world_dir = TestDir::new("world-boxes-empty-train-src");
    make_loose_world_with_splits(world_dir.path(), &["train", "test"]);

    // 1. data.yaml declares `train: images/train`, but `images/train` does not exist at all.
    let out_dir = TestDir::new("world-boxes-empty-train-out");
    std::fs::write(out_dir.path().join("data.yaml"), "train: images/train\nnames:\n  0: paddle\n  1: ball\n")
        .unwrap();
    let err_missing =
        export_world_split_to_yolo(world_dir.path(), "test", out_dir.path(), 1).unwrap_err().to_string();
    assert!(err_missing.contains("test"), "unexpected error: {err_missing}");
    assert!(!out_dir.path().join("images/test").exists());
    assert!(!out_dir.path().join(".folo-export.lock").exists());

    // 2. `images/train` exists but contains zero supported image files (only a text file).
    std::fs::create_dir_all(out_dir.path().join("images/train")).unwrap();
    std::fs::write(out_dir.path().join("images/train/README.txt"), "not an image").unwrap();
    let err_empty =
        export_world_split_to_yolo(world_dir.path(), "test", out_dir.path(), 1).unwrap_err().to_string();
    assert!(err_empty.contains("test"), "unexpected error: {err_empty}");
    assert!(!out_dir.path().join("images/test").exists());
    assert!(!out_dir.path().join(".folo-export.lock").exists());

    // 3. Once `images/train` actually holds a supported image, exporting `test` succeeds and opens cleanly.
    let img = Image { width: 16, height: 16, data: vec![80u8; 16 * 16 * 3] };
    write_image(&img, &out_dir.path().join("images/train/sample.png"), ImageFormat::Png).unwrap();
    std::fs::create_dir_all(out_dir.path().join("labels/train")).unwrap();
    std::fs::write(out_dir.path().join("labels/train/sample.txt"), "0 0.5 0.5 0.2 0.2\n").unwrap();

    let n_test = export_world_split_to_yolo(world_dir.path(), "test", out_dir.path(), 1).unwrap();
    assert_eq!(n_test, 2);
    assert!(!out_dir.path().join(".folo-export.lock").exists());
    let ds = open(out_dir.path()).unwrap();
    assert_eq!(ds.split_sizes(), [1, 0, 2]);
}

#[test]
fn export_yolo_enforces_exclusive_lockfile_and_releases_on_success_or_failure() {
    let world_dir = TestDir::new("world-boxes-lock-src");
    let out_dir = TestDir::new("world-boxes-lock-out");
    make_loose_world_with_splits(world_dir.path(), &["train", "val", "test"]);

    // 1. Fresh export acquires and cleanly releases `.folo-export.lock`.
    export_world_split_to_yolo(world_dir.path(), "train", out_dir.path(), 1).unwrap();
    let lock_path = out_dir.path().join(".folo-export.lock");
    assert!(!lock_path.exists(), "lockfile must be removed after successful export");

    // 2. Held lockfile rejects a concurrent export cleanly and does NOT delete the holder's lockfile.
    std::fs::write(&lock_path, "pid=999999\n").unwrap();
    let err = export_world_split_to_yolo(world_dir.path(), "val", out_dir.path(), 1).unwrap_err();
    let err_msg = err.to_string();
    assert!(err_msg.contains(".folo-export.lock"), "expected lock error message, got: {err_msg}");
    assert!(lock_path.exists(), "rejected exporter must never delete another caller's lockfile");
    assert!(!out_dir.path().join("images/val").exists());

    // 3. Releasing the lock allows subsequent export to succeed and clean up its lockfile.
    std::fs::remove_file(&lock_path).unwrap();
    export_world_split_to_yolo(world_dir.path(), "val", out_dir.path(), 1).unwrap();
    assert!(!lock_path.exists(), "lockfile must be removed after incremental export");

    // 4. Failed incremental export (duplicate split) also cleans up its lockfile.
    assert!(export_world_split_to_yolo(world_dir.path(), "val", out_dir.path(), 1).is_err());
    assert!(!lock_path.exists(), "lockfile must be removed after failed incremental export");

    // 5. Concurrent multi-thread race into the same output directory never corrupts data.yaml or leaks lock.
    let race_dir = TestDir::new("world-boxes-lock-race-out");
    export_world_split_to_yolo(world_dir.path(), "train", race_dir.path(), 1).unwrap();
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
    let w1 = world_dir.path().to_path_buf();
    let r1 = race_dir.path().to_path_buf();
    let b1 = barrier.clone();
    let t1 = std::thread::spawn(move || {
        b1.wait();
        export_world_split_to_yolo(&w1, "val", &r1, 1)
    });
    let w2 = world_dir.path().to_path_buf();
    let r2 = race_dir.path().to_path_buf();
    let b2 = barrier;
    let t2 = std::thread::spawn(move || {
        b2.wait();
        export_world_split_to_yolo(&w2, "test", &r2, 1)
    });
    let res1 = t1.join().unwrap();
    let res2 = t2.join().unwrap();
    assert!(
        res1.is_ok() || res2.is_ok(),
        "at least one concurrent exporter must succeed: {res1:?}, {res2:?}"
    );
    assert!(!race_dir.path().join(".folo-export.lock").exists(), "lockfile must not leak after race");
    let ds = open(race_dir.path()).unwrap();
    assert_eq!(ds.split(Split::Train).len(), 2);
    assert!(check(race_dir.path(), &CheckOptions::default()).unwrap().issues.is_empty());
}
