mod common;

use common::world::{synth_frame, train_splits, write_discrete_world_manifest, write_fep_ep, write_loose_ep};
use common::{fep_header, unpack_tar, world_manifest, write, write_png};
use folo_data::world::{
    DoneFlag, EpisodeWrite, FepShard, FepWriter, FrameCodec, WORLD_MANIFEST_FILE, WorldCheckKind,
    WorldCheckOptions, WorldDataset, WorldSplits, WorldStorage, check_world, encode_frame, open_world,
    pack_frames_to_fep, pack_world, packed_world_len,
};
use folo_data::{DataError, Image};
use folo_test_support::TestDir;

#[test]
fn fep_roundtrip_all_codecs_and_zero_copy() {
    let dir = TestDir::new("world-fep-rt");
    let (disc0, cont0) = ([0u32, 2, 3], [0.25f32, -0.5, 0.75, 0.1, -0.9, 1.0]);
    let (rew0, done0) = ([0.0f32, 1.0, -0.5], [DoneFlag::Running, DoneFlag::Running, DoneFlag::Terminated]);
    let frames0: Vec<Image> = (0..4u8).map(|t| synth_frame(32, 24, t + 1)).collect();

    for (codec, continuous) in
        [(FrameCodec::RawRgb24, false), (FrameCodec::Png, false), (FrameCodec::Jpeg, true)]
    {
        let shard_path = dir.join(format!("shard-{codec:?}-{continuous}.fep"));
        let hdr = fep_header(codec, continuous, if continuous { 2 } else { 4 }, 32, 24);
        let mut writer = FepWriter::create(&shard_path, hdr).unwrap();
        let enc0: Vec<Vec<u8>> = frames0.iter().map(|im| encode_frame(im, codec, 95).unwrap()).collect();

        writer
            .write_episode(&EpisodeWrite {
                id: "ep-000",
                width: 32,
                height: 24,
                frames: &enc0,
                actions_discrete: if continuous { &[] } else { &disc0 },
                actions_continuous: if continuous { &cont0 } else { &[] },
                rewards: Some(&rew0),
                dones: Some(&done0),
                meta_json: Some(r#"{"seed":42}"#),
            })
            .unwrap();
        assert_eq!(writer.finish().unwrap().episode_count, 1);

        let shard = FepShard::open(&shard_path).unwrap();
        shard.verify_digest().unwrap();
        assert_eq!(shard.len(), 1);
        let blk = shard.episode(0).unwrap();
        assert_eq!((blk.id, blk.meta_json, blk.num_frames), ("ep-000", r#"{"seed":42}"#, 4));
        assert_eq!(
            (blk.rewards().unwrap(), blk.dones().unwrap()),
            (Some(rew0.to_vec()), Some(done0.to_vec()))
        );
        if continuous {
            assert_eq!(blk.continuous_actions().unwrap(), cont0);
            assert!(blk.discrete_actions().unwrap().is_empty());
        } else {
            assert_eq!(blk.discrete_actions().unwrap(), disc0);
            assert!(blk.continuous_actions().unwrap().is_empty());
        }
        for (t, orig) in frames0.iter().enumerate() {
            let dec = shard.decode_frame(0, t).unwrap();
            assert_eq!((dec.width, dec.height), (32, 24));
            if codec != FrameCodec::Jpeg {
                assert_eq!(dec.data, orig.data, "lossless codec {codec:?} frame {t}");
            }
            if codec == FrameCodec::RawRgb24 {
                assert_eq!(shard.frame_bytes(0, t).unwrap(), orig.data.as_slice());
            }
        }
    }
}

#[test]
fn loose_frames_layout_pack_to_fep_and_tar_stream() {
    let root = TestDir::new("world-loose");
    for (split, ep_id, base) in [("train", "ep_a", 10u8), ("train", "ep_b", 40u8), ("val", "ep_v", 80u8)] {
        let frames: Vec<_> = (0..4u8).map(|f| Some(synth_frame(24, 24, base + f * 5))).collect();
        let meta = format!(r#"{{"id":"{ep_id}"}}"#);
        write_loose_ep(
            &root.join(format!("episodes/{split}/{ep_id}")),
            &frames,
            "{\"action\":0,\"reward\":0.0,\"done\":0}\n{\"action\":1,\"reward\":1.0,\"done\":0}\n{\"action\":2,\"reward\":0.5,\"done\":1}\n",
            Some(&meta),
        );
    }
    let mut manifest = world_manifest(
        WorldStorage::Frames,
        FrameCodec::Png,
        [24, 24],
        &["a", "b", "c"],
        true,
        WorldSplits {
            train: vec!["episodes/train".into()],
            val: vec!["episodes/val".into()],
            test: Vec::new(),
        },
    );
    manifest.fps = 10.0;
    manifest.environment = Some("custom".into());
    manifest.seed = Some(7);
    manifest.write_to(&root.join(WORLD_MANIFEST_FILE)).unwrap();

    let loaded = open_world(root.path()).unwrap();
    assert_eq!(
        (loaded.split_sizes(), loaded.train.episode_id(0), loaded.train.episode_len(0)),
        ([2, 1, 0], "ep_a", 4)
    );
    assert_eq!(loaded.train.get_transitions(0).unwrap().actions_discrete, vec![0, 1, 2]);
    assert_eq!(loaded.train.get_meta_json(0).unwrap().as_deref(), Some(r#"{"id":"ep_a"}"#));

    let packed_dir = TestDir::new("world-packed-out");
    let packed_manifest =
        pack_frames_to_fep(root.path(), packed_dir.path(), FrameCodec::RawRgb24, 90, None).unwrap();
    assert_eq!(packed_manifest.storage, WorldStorage::Packed);
    let reopened = open_world(packed_dir.path()).unwrap();
    assert_eq!(reopened.split_sizes(), [2, 1, 0]);
    for f in 0..4 {
        assert_eq!(reopened.train.get_frame(0, f).unwrap().data, loaded.train.get_frame(0, f).unwrap().data);
        assert!(reopened.train.get_raw_rgb24(0, f).is_some());
    }

    let expected_len = packed_world_len(&reopened).unwrap();
    let (mut tar_a, mut tar_b) = (Vec::new(), Vec::new());
    let (written_a, written_b) =
        (pack_world(&reopened, &mut tar_a).unwrap(), pack_world(&reopened, &mut tar_b).unwrap());
    assert_eq!((written_a, written_a as usize, written_b), (expected_len, tar_a.len(), expected_len));
    assert_eq!(tar_a, tar_b, "pack_world tar bytes must be deterministic");

    let unpacked = TestDir::new("world-unpacked");
    unpack_tar(&tar_a, unpacked.path());
    let after_tar = open_world(unpacked.path()).unwrap();
    assert_eq!(after_tar.split_sizes(), [2, 1, 0]);
    assert_eq!(after_tar.val.get_frame(0, 2).unwrap().data, reopened.val.get_frame(0, 2).unwrap().data);
}

#[test]
fn loose_frame_scan_preserves_order_and_counts_only_episode_files() {
    let root = TestDir::new("world-frame-scan");
    let split = root.join("episodes/train");
    write_discrete_world_manifest(
        root.path(),
        WorldStorage::Frames,
        FrameCodec::Png,
        [16, 16],
        &["noop", "move"],
        false,
        train_splits(&["episodes/train"]),
    );
    write(&split.join("notes.txt"), "not an episode");
    for (name, action) in [("b", 1), ("a", 0)] {
        let ep = split.join(name);
        let frames = ep.join("frames");
        write_png(&frames.join("2.png"), 16, 16, [2, 0, 0]);
        write_png(&frames.join("10.PNG"), 16, 16, [10, 0, 0]);
        write(&frames.join("0.png.txt"), "not an image");
        write(&frames.join("1.jpg/nested.png"), "not a frame");
        write(&ep.join("steps.jsonl"), format!("{{\"action\":{action}}}\n"));
    }
    write(&split.join("a/meta.json"), "{}");
    let expected = [
        "a/steps.jsonl",
        "a/meta.json",
        "a/frames/10.PNG",
        "a/frames/2.png",
        "b/steps.jsonl",
        "b/frames/10.PNG",
        "b/frames/2.png",
    ]
    .map(|name| split.join(name));
    let ds = open_world(root.path()).unwrap();
    assert_eq!(ds.split_sizes(), [2, 0, 0]);
    assert!(ds.loose_episode_files().eq(expected.iter().map(|p| p.as_path())));
    let bytes: u64 = expected.iter().map(|p| p.metadata().unwrap().len()).sum();
    assert_eq!(ds.train.storage_bytes(), bytes);
    let report = check_world(root.path(), &WorldCheckOptions::default()).unwrap();
    assert!(report.is_clean(), "{:?}", report.issues);
    assert_eq!((report.episodes_checked, report.frames_checked, report.transitions_checked), (2, 4, 2));
}

#[test]
fn loose_frame_bytes_follow_changes_through_another_hard_link() {
    let root = TestDir::new("world-frame-hard-link");
    let ep = root.join("episode");
    let frames = ep.join("frames");
    let source = root.join("source.png");
    write(&source, b"");
    std::fs::create_dir_all(&frames).unwrap();
    for i in 0..16 {
        std::fs::hard_link(&source, frames.join(format!("{i:02}.png"))).unwrap();
    }
    // NTFS directory entries for the other names can still report zero bytes.
    write_png(&source, 16, 16, [1, 2, 3]);
    std::fs::create_dir(frames.join("ignored.png")).unwrap();
    let steps = "{\"action\":0}\n".repeat(15);
    write(&ep.join("steps.jsonl"), &steps);
    write_discrete_world_manifest(
        root.path(),
        WorldStorage::Frames,
        FrameCodec::Png,
        [16, 16],
        &["noop"],
        false,
        train_splits(&["episode"]),
    );
    let ds = open_world(root.path()).unwrap();
    assert_eq!(ds.train.episode_len(0), 16);
    assert_eq!(ds.train.storage_bytes(), 16 * source.metadata().unwrap().len() + steps.len() as u64);
}

#[test]
fn loose_frame_links_use_target_sizes_and_ignore_dangling_links() {
    #[cfg(unix)]
    use std::os::unix::fs::symlink as symlink_file;
    #[cfg(windows)]
    use std::os::windows::fs::symlink_file;

    let root = TestDir::new("world-frame-links");
    let ep = root.join("episode");
    let frames = ep.join("frames");
    write_png(&ep.join("target.png"), 16, 16, [1, 2, 3]);
    std::fs::create_dir_all(&frames).unwrap();
    let target = std::path::Path::new("..").join("target.png");
    if let Err(err) = symlink_file(target, frames.join("2.png")) {
        #[cfg(windows)]
        if err.raw_os_error() == Some(windows_sys::Win32::Foundation::ERROR_PRIVILEGE_NOT_HELD as i32) {
            return;
        }
        panic!("failed to create a frame symlink: {err}");
    }
    symlink_file("missing.png", frames.join("0.png")).unwrap();
    write_png(&frames.join("1.png"), 16, 16, [4, 5, 6]);
    write(&ep.join("steps.jsonl"), r#"{"action":0}"#);
    write_discrete_world_manifest(
        root.path(),
        WorldStorage::Frames,
        FrameCodec::Png,
        [16, 16],
        &["noop"],
        false,
        train_splits(&["episode"]),
    );
    let ds = open_world(root.path()).unwrap();
    assert_eq!(ds.train.episode_len(0), 2);
    assert_eq!(ds.loose_episode_files().last().unwrap(), frames.join("2.png"));
    let bytes: u64 = ["steps.jsonl", "frames/1.png", "target.png"]
        .map(|name| ep.join(name).metadata().unwrap().len())
        .iter()
        .sum();
    assert_eq!(ds.train.storage_bytes(), bytes);
    let report = check_world(root.path(), &WorldCheckOptions::default()).unwrap();
    assert!(report.is_clean(), "{:?}", report.issues);
    assert_eq!(report.frames_checked, 2);
}

#[test]
fn unfinished_marker_refused_by_open_world() {
    let dir = TestDir::new("world-unfinished");
    let _claim = folo_data::unfinished::claim(dir.path()).unwrap();
    write_discrete_world_manifest(
        dir.path(),
        WorldStorage::Packed,
        FrameCodec::RawRgb24,
        [32, 32],
        &["noop"],
        false,
        WorldSplits::default(),
    );
    let err = open_world(dir.path()).err().expect("unfinished folder must be refused");
    assert!(matches!(err, DataError::Unfinished(_)), "expected Unfinished, got {err:?}");
}

#[test]
fn corrupt_fep_shards_and_manifest_mismatches_are_rejected() {
    let dir = TestDir::new("world-corrupt-fep");
    let hdr = fep_header(FrameCodec::RawRgb24, false, 3, 4, 4);
    let write_ep = |path: &std::path::Path, fill: u8, act: u32, rew: f32, done: DoneFlag, finish: bool| {
        let mut w = FepWriter::create(path, hdr).unwrap();
        let f = vec![vec![fill; 4 * 4 * 3]; 2];
        write_fep_ep(&mut w, "ep0", [4, 4], &f, &[act], Some(&[rew]), Some(&[done]));
        if finish {
            w.finish().unwrap();
        }
    };

    let wip_path = dir.join("wip.fep");
    write_ep(&wip_path, 0, 0, 1.0, DoneFlag::Terminated, false);
    assert!(FepShard::open(&wip_path).is_err(), "unfinished provisional shard must fail to open");

    let good_path = dir.join("good.fep");
    write_ep(&good_path, 7, 1, 0.5, DoneFlag::Running, true);
    let good_bytes = std::fs::read(&good_path).unwrap();
    FepShard::from_bytes(std::sync::Arc::from(good_bytes.clone())).unwrap().verify_digest().unwrap();

    let mut with_tail = good_bytes.clone();
    with_tail.extend_from_slice(&[0u8; 8]);
    assert!(FepShard::from_bytes(std::sync::Arc::from(with_tail)).is_err());

    let mut tampered_idx = good_bytes;
    let last_idx = tampered_idx.len() - 12;
    tampered_idx[last_idx] ^= 1;
    let s_tampered = FepShard::from_bytes(std::sync::Arc::from(tampered_idx)).unwrap();
    assert!(s_tampered.verify_digest().is_err(), "trailing index tamper must fail verify_digest");

    let ds_dir = dir.join("mismatch_ds");
    std::fs::create_dir_all(ds_dir.join("shards")).unwrap();
    std::fs::copy(&good_path, ds_dir.join("shards/train-0000.fep")).unwrap();
    write_discrete_world_manifest(
        &ds_dir,
        WorldStorage::Packed,
        FrameCodec::RawRgb24,
        [4, 4],
        &["a", "b", "c"],
        false,
        train_splits(&["shards/train-0000.fep"]),
    );
    assert!(open_world(&ds_dir).is_err(), "open_world must reject shard/manifest rewards/dones mismatch");
    let rep = check_world(&ds_dir, &WorldCheckOptions::default()).unwrap();
    assert!(rep.issues.iter().any(|i| i.kind == WorldCheckKind::CorruptShard), "{:?}", rep.issues);
}

/// Shards this large are read, written and hashed on several threads.
#[test]
fn a_large_shard_has_the_byte_by_byte_digest_and_loads_exactly() {
    let dir = TestDir::new("world-fep-large");
    let path = dir.join("large.fep");
    let frames: Vec<Vec<u8>> = (0..80usize)
        .map(|f| (0..320 * 240 * 3).map(|i| (i * (f + 3) + i / 251 + f) as u8).collect())
        .collect();
    let mut writer = FepWriter::create(&path, fep_header(FrameCodec::RawRgb24, false, 4, 320, 240)).unwrap();
    for (id, frames) in [("a", &frames[..2]), ("b", &frames[2..])] {
        let n = frames.len() - 1;
        let (rewards, dones) = (vec![0.5; n], vec![DoneFlag::Running; n]);
        write_fep_ep(&mut writer, id, [320, 240], frames, &vec![1; n], Some(&rewards), Some(&dones));
    }
    let header = writer.finish().unwrap();

    let mut bytes = std::fs::read(&path).unwrap();
    assert!(bytes.len() > 16 << 20);
    let digest = bytes[64..]
        .iter()
        .fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
    assert_eq!(header.payload_hash, digest);
    let shard = FepShard::open(&path).unwrap();
    shard.verify_digest().unwrap();
    for (i, want) in frames.iter().enumerate() {
        let (ep, frame) = if i < 2 { (0, i) } else { (1, i - 2) };
        assert!(shard.frame_bytes(ep, frame).unwrap() == want.as_slice(), "{i}");
    }
    let middle = bytes.len() / 2;
    bytes[middle] ^= 1;
    assert!(FepShard::from_bytes(bytes.into()).unwrap().verify_digest().is_err());
}

#[test]
fn bad_frames_are_reported_in_order_although_frames_are_decoded_in_parallel() {
    let root = TestDir::new("world-bad-frames");
    let bad = [7usize, 20, 31, 95];
    let frames: Vec<_> =
        (0..120).map(|f| (!bad.contains(&f)).then(|| synth_frame(16, 16, f as u8))).collect();
    let steps = "{\"action\":0,\"reward\":0.5,\"done\":0}\n".repeat(119);
    write_loose_ep(&root.join("episodes/train/ep"), &frames, &steps, None);
    write_discrete_world_manifest(
        root.path(),
        WorldStorage::Frames,
        FrameCodec::Png,
        [16, 16],
        &["a", "b", "c"],
        true,
        train_splits(&["episodes/train"]),
    );
    let out = TestDir::new("world-bad-frames-out");
    for codec in [FrameCodec::RawRgb24, FrameCodec::Jpeg] {
        let to = out.join(format!("{codec:?}"));
        let err = pack_frames_to_fep(root.path(), &to, codec, 90, None).unwrap_err().to_string();
        assert!(err.contains("000007.png"), "{err}");
    }
    let report = check_world(root.path(), &WorldCheckOptions::default()).unwrap();
    let found: Vec<String> = report
        .issues
        .iter()
        .filter_map(|i| i.file.file_name()?.to_str()?.strip_suffix(".png").map(str::to_owned))
        .collect();
    assert_eq!(found, bad.map(|f| format!("{f:06}")));
}
