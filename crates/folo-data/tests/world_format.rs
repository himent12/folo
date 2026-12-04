use folo_data::world::{
    ActionSpace, DoneFlag, EpisodeWrite, FepHeader, FepShard, FepWriter, FrameCodec, WORLD_FORMAT_VERSION,
    WORLD_MANIFEST_FILE, WorldDataset, WorldManifest, WorldSplits, WorldStorage, encode_frame, open_world,
    pack_frames_to_fep, pack_world, packed_world_len,
};
use folo_data::{DataError, Image, ImageFormat, write_image};
use folo_test_support::TestDir;
use std::io::Cursor;

fn synthetic_frame(w: u32, h: u32, tag: u8) -> Image {
    let mut img = Image::new(w, h, [tag.wrapping_mul(17), tag.wrapping_mul(53), 255 - tag.wrapping_mul(11)]);
    img.fill_rect(4, 4, (w as i64 - 4).max(5), (h as i64 - 4).max(5), [tag, 128, 255 - tag]);
    img
}

#[test]
fn fep_roundtrip_all_codecs_and_zero_copy() {
    let dir = TestDir::new("world-fep-rt");
    for (codec, continuous) in
        [(FrameCodec::RawRgb24, false), (FrameCodec::Png, false), (FrameCodec::Jpeg, true)]
    {
        let shard_path = dir.join(format!("shard-{codec:?}-{continuous}.fep"));
        let hdr = FepHeader {
            version: 1,
            has_rewards: true,
            has_dones: true,
            continuous_actions: continuous,
            codec,
            action_dim: if continuous { 2 } else { 4 },
            width: 32,
            height: 24,
            fps: 15.0,
            episode_count: 0,
            index_offset: 64,
            payload_hash: 0,
        };
        let mut writer = FepWriter::create(&shard_path, hdr).unwrap();

        let frames0: Vec<Image> = (0..4u8).map(|t| synthetic_frame(32, 24, t + 1)).collect();
        let enc0: Vec<Vec<u8>> = frames0.iter().map(|im| encode_frame(im, codec, 95).unwrap()).collect();
        let disc0 = [0u32, 2, 3];
        let cont0 = [0.25f32, -0.5, 0.75, 0.1, -0.9, 1.0];
        let rew0 = [0.0f32, 1.0, -0.5];
        let done0 = [DoneFlag::Running, DoneFlag::Running, DoneFlag::Terminated];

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
        let final_hdr = writer.finish().unwrap();
        assert_eq!(final_hdr.episode_count, 1);

        let shard = FepShard::open(&shard_path).unwrap();
        shard.verify_digest().unwrap();
        assert_eq!(shard.len(), 1);
        let blk = shard.episode(0).unwrap();
        assert_eq!(blk.id, "ep-000");
        assert_eq!(blk.meta_json, r#"{"seed":42}"#);
        assert_eq!(blk.num_frames, 4);
        assert_eq!(blk.rewards().unwrap(), Some(rew0.to_vec()));
        assert_eq!(blk.dones().unwrap(), Some(done0.to_vec()));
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
        let ep_dir = root.join(format!("episodes/{split}/{ep_id}"));
        let frames_dir = ep_dir.join("frames");
        std::fs::create_dir_all(&frames_dir).unwrap();
        for f in 0..4u8 {
            let im = synthetic_frame(24, 24, base + f * 5);
            write_image(&im, &frames_dir.join(format!("{f:06}.png")), ImageFormat::Png).unwrap();
        }
        let steps = "{\"action\":0,\"reward\":0.0,\"done\":0}\n\
                     {\"action\":1,\"reward\":1.0,\"done\":0}\n\
                     {\"action\":2,\"reward\":0.5,\"done\":1}\n";
        std::fs::write(ep_dir.join("steps.jsonl"), steps).unwrap();
        std::fs::write(ep_dir.join("meta.json"), format!(r#"{{"id":"{ep_id}"}}"#)).unwrap();
    }
    let manifest = WorldManifest {
        format_version: WORLD_FORMAT_VERSION,
        storage: WorldStorage::Frames,
        codec: FrameCodec::Png,
        fps: 10.0,
        resolution: [24, 24],
        environment: Some("custom".into()),
        seed: Some(7),
        action_space: ActionSpace::Discrete { names: vec!["a".into(), "b".into(), "c".into()] },
        has_rewards: true,
        has_dones: true,
        splits: WorldSplits {
            train: vec!["episodes/train".into()],
            val: vec!["episodes/val".into()],
            test: Vec::new(),
        },
    };
    manifest.write_to(&root.join(WORLD_MANIFEST_FILE)).unwrap();

    let loaded = open_world(root.path()).unwrap();
    assert_eq!(loaded.split_sizes(), [2, 1, 0]);
    assert_eq!(loaded.train.episode_id(0), "ep_a");
    assert_eq!(loaded.train.episode_len(0), 4);
    assert_eq!(loaded.train.get_transitions(0).unwrap().actions_discrete, vec![0, 1, 2]);
    assert_eq!(loaded.train.get_meta_json(0).unwrap().as_deref(), Some(r#"{"id":"ep_a"}"#));

    // Pack loose frames -> .fep shards.
    let packed_dir = TestDir::new("world-packed-out");
    let packed_manifest =
        pack_frames_to_fep(root.path(), packed_dir.path(), FrameCodec::RawRgb24, 90, None).unwrap();
    assert_eq!(packed_manifest.storage, WorldStorage::Packed);
    let reopened = open_world(packed_dir.path()).unwrap();
    assert_eq!(reopened.split_sizes(), [2, 1, 0]);
    for f in 0..4 {
        assert_eq!(reopened.train.get_frame(0, f).unwrap().data, loaded.train.get_frame(0, f).unwrap().data);
        // Zero-copy raw RGB24 fast path is active!
        assert!(reopened.train.get_raw_rgb24(0, f).is_some());
    }

    // Deterministic ustar tar packing + length prediction + unpack round-trip.
    let expected_len = packed_world_len(&reopened).unwrap();
    let mut tar_a = Vec::new();
    let written_a = pack_world(&reopened, &mut tar_a).unwrap();
    let mut tar_b = Vec::new();
    let written_b = pack_world(&reopened, &mut tar_b).unwrap();
    assert_eq!(written_a, expected_len);
    assert_eq!(written_a as usize, tar_a.len());
    assert_eq!(written_b, expected_len);
    assert_eq!(tar_a, tar_b, "pack_world tar bytes must be deterministic");

    let unpacked = TestDir::new("world-unpacked");
    let mut archive = tar::Archive::new(Cursor::new(&tar_a));
    archive.unpack(unpacked.path()).unwrap();
    let after_tar = open_world(unpacked.path()).unwrap();
    assert_eq!(after_tar.split_sizes(), [2, 1, 0]);
    assert_eq!(after_tar.val.get_frame(0, 2).unwrap().data, reopened.val.get_frame(0, 2).unwrap().data);
}

#[test]
fn unfinished_marker_refused_by_open_world() {
    let dir = TestDir::new("world-unfinished");
    let _claim = folo_data::unfinished::claim(dir.path()).unwrap();
    let manifest = WorldManifest {
        format_version: WORLD_FORMAT_VERSION,
        storage: WorldStorage::Packed,
        codec: FrameCodec::RawRgb24,
        fps: 15.0,
        resolution: [32, 32],
        environment: None,
        seed: None,
        action_space: ActionSpace::Discrete { names: vec!["noop".into()] },
        has_rewards: false,
        has_dones: false,
        splits: WorldSplits::default(),
    };
    manifest.write_to(&dir.join(WORLD_MANIFEST_FILE)).unwrap();

    let err = open_world(dir.path()).err().expect("unfinished folder must be refused");
    assert!(matches!(err, DataError::Unfinished(_)), "expected Unfinished, got {err:?}");
}

#[test]
fn corrupt_fep_shards_and_manifest_mismatches_are_rejected() {
    let dir = TestDir::new("world-corrupt-fep");
    let hdr = FepHeader {
        version: folo_data::world::FEP_VERSION,
        has_rewards: true,
        has_dones: true,
        continuous_actions: false,
        codec: FrameCodec::RawRgb24,
        action_dim: 3,
        width: 4,
        height: 4,
        fps: 15.0,
        episode_count: 0,
        index_offset: 64,
        payload_hash: 0,
    };

    // 1. Unfinished FepWriter leaves provisional magic `FOLOWIP0` which FepShard::open rejects.
    let wip_path = dir.join("wip.fep");
    {
        let mut w = FepWriter::create(&wip_path, hdr).unwrap();
        let f = vec![vec![0u8; 4 * 4 * 3]; 2];
        w.write_episode(&EpisodeWrite {
            id: "ep0",
            width: 4,
            height: 4,
            frames: &f,
            actions_discrete: &[0],
            actions_continuous: &[],
            rewards: Some(&[1.0]),
            dones: Some(&[DoneFlag::Terminated]),
            meta_json: None,
        })
        .unwrap();
        // Drop without calling finish()!
    }
    assert!(FepShard::open(&wip_path).is_err(), "unfinished provisional shard must fail to open");

    // 2. Finalized shard: trailing bytes fail open; index tamper fails verify_digest().
    let good_path = dir.join("good.fep");
    {
        let mut w = FepWriter::create(&good_path, hdr).unwrap();
        let f = vec![vec![7u8; 4 * 4 * 3]; 2];
        w.write_episode(&EpisodeWrite {
            id: "ep0",
            width: 4,
            height: 4,
            frames: &f,
            actions_discrete: &[1],
            actions_continuous: &[],
            rewards: Some(&[0.5]),
            dones: Some(&[DoneFlag::Running]),
            meta_json: None,
        })
        .unwrap();
        w.finish().unwrap();
    }
    let good_bytes = std::fs::read(&good_path).unwrap();
    let shard = FepShard::from_bytes(std::sync::Arc::from(good_bytes.clone())).unwrap();
    shard.verify_digest().unwrap();

    // Trailing garbage rejected on open.
    let mut with_tail = good_bytes.clone();
    with_tail.extend_from_slice(&[0u8; 8]);
    assert!(FepShard::from_bytes(std::sync::Arc::from(with_tail)).is_err());

    // Tampering with the trailing EpisodeIndex entry (e.g. width field) fails verify_digest().
    let mut tampered_idx = good_bytes.clone();
    let last_idx = tampered_idx.len() - 12; // width u32 inside trailing 32-byte index entry
    tampered_idx[last_idx] ^= 1;
    let s_tampered = FepShard::from_bytes(std::sync::Arc::from(tampered_idx)).unwrap();
    assert!(s_tampered.verify_digest().is_err(), "trailing index tamper must fail verify_digest");

    // 3. Manifest has_rewards/has_dones mismatch is rejected by open_world and reported by check_world.
    let ds_dir = dir.join("mismatch_ds");
    std::fs::create_dir_all(ds_dir.join("shards")).unwrap();
    std::fs::copy(&good_path, ds_dir.join("shards/train-0000.fep")).unwrap();
    let bad_manifest = WorldManifest {
        format_version: WORLD_FORMAT_VERSION,
        storage: WorldStorage::Packed,
        codec: FrameCodec::RawRgb24,
        fps: 15.0,
        resolution: [4, 4],
        environment: None,
        seed: None,
        action_space: ActionSpace::Discrete { names: vec!["a".into(), "b".into(), "c".into()] },
        has_rewards: false, // disagrees with shard header (true)
        has_dones: false,   // disagrees with shard header (true)
        splits: WorldSplits { train: vec!["shards/train-0000.fep".into()], val: vec![], test: vec![] },
    };
    bad_manifest.write_to(&ds_dir.join(WORLD_MANIFEST_FILE)).unwrap();
    assert!(open_world(&ds_dir).is_err(), "open_world must reject shard/manifest rewards/dones mismatch");
    let rep =
        folo_data::world::check_world(&ds_dir, &folo_data::world::WorldCheckOptions::default()).unwrap();
    assert!(
        rep.issues.iter().any(|i| i.kind == folo_data::world::WorldCheckKind::CorruptShard),
        "check_world must flag shard/manifest mismatch: {:?}",
        rep.issues
    );
}
