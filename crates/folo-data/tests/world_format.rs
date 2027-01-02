mod common;

use common::world::{
    synth_frame, train_splits, write_discrete_world_manifest, write_fep_ep, write_loose_ep,
    write_loose_train_manifest,
};
use common::{
    assert_err_contains, fep_header, fnv1a, try_symlink_file, unpack_tar, world_manifest, write, write_png,
};
use folo_data::world::{
    DoneFlag, EpisodeWrite, FepShard, FepWriter, FrameCodec, WORLD_MANIFEST_FILE, WorldCheckKind,
    WorldDataset, WorldSplits, WorldStorage, check_world, encode_frame, open_world, pack_frames_to_fep,
    pack_world, packed_world_len,
};
use folo_data::{DataError, Image};
use folo_test_support::TestDir;

#[test]
fn fep_roundtrip_all_codecs_corrupt_rejection_and_large_shard_digest() {
    let dir = TestDir::new("world-fep");
    let (disc0, cont0) = ([0u32, 2, 3], [0.25f32, -0.5, 0.75, 0.1, -0.9, 1.0]);
    let (rew0, done0) = ([0.0f32, 1.0, -0.5], [DoneFlag::Running, DoneFlag::Running, DoneFlag::Terminated]);
    let frames0: Vec<Image> = (0..4u8).map(|t| synth_frame(32, 24, t + 1)).collect();

    for (codec, continuous) in
        [(FrameCodec::RawRgb24, false), (FrameCodec::Png, false), (FrameCodec::Jpeg, true)]
    {
        let sp = dir.join(format!("s-{codec:?}-{continuous}.fep"));
        let mut w =
            FepWriter::create(&sp, fep_header(codec, continuous, if continuous { 2 } else { 4 }, 32, 24))
                .unwrap();
        let enc: Vec<Vec<u8>> = frames0.iter().map(|im| encode_frame(im, codec, 95).unwrap()).collect();
        w.write_episode(&EpisodeWrite {
            id: "ep-000",
            width: 32,
            height: 24,
            frames: &enc,
            actions_discrete: if continuous { &[] } else { &disc0 },
            actions_continuous: if continuous { &cont0 } else { &[] },
            rewards: Some(&rew0),
            dones: Some(&done0),
            meta_json: Some(r#"{"seed":42}"#),
        })
        .unwrap();
        assert_eq!(w.finish().unwrap().episode_count, 1);

        let shard = FepShard::open(&sp).unwrap();
        shard.verify_digest().unwrap();
        let blk = shard.episode(0).unwrap();
        assert_eq!(
            (blk.id, blk.meta_json, blk.num_frames, blk.rewards().unwrap(), blk.dones().unwrap()),
            ("ep-000", r#"{"seed":42}"#, 4, Some(rew0.to_vec()), Some(done0.to_vec()))
        );
        if continuous {
            assert_eq!(blk.continuous_actions().unwrap(), cont0);
        } else {
            assert_eq!(blk.discrete_actions().unwrap(), disc0);
        }
        for (t, orig) in frames0.iter().enumerate() {
            let dec = shard.decode_frame(0, t).unwrap();
            assert!(
                (dec.width, dec.height) == (32, 24) && (codec == FrameCodec::Jpeg || dec.data == orig.data)
            );
            if codec == FrameCodec::RawRgb24 {
                assert_eq!(shard.frame_bytes(0, t).unwrap(), orig.data.as_slice());
            }
        }
    }

    // Provisional shard, trailing garbage, tampered index, manifest mismatch, unfinished marker.
    let hdr = fep_header(FrameCodec::RawRgb24, false, 3, 4, 4);
    let write_ep = |path: &std::path::Path, finish: bool| {
        let mut w = FepWriter::create(path, hdr).unwrap();
        write_fep_ep(
            &mut w,
            "ep0",
            [4, 4],
            &vec![vec![7; 48]; 2],
            &[1],
            Some(&[0.5]),
            Some(&[DoneFlag::Running]),
        );
        if finish {
            w.finish().unwrap();
        }
    };
    let (wip, good) = (dir.join("wip.fep"), dir.join("good.fep"));
    write_ep(&wip, false);
    assert!(FepShard::open(&wip).is_err());
    write_ep(&good, true);
    let good_b = std::fs::read(&good).unwrap();
    let mut tail = good_b.clone();
    tail.extend_from_slice(&[0u8; 8]);
    assert!(FepShard::from_bytes(tail.into()).is_err());
    let mut tamp = good_b;
    let idx = tamp.len() - 12;
    tamp[idx] ^= 1;
    assert!(FepShard::from_bytes(tamp.into()).unwrap().verify_digest().is_err());

    let mm = dir.join("mm");
    std::fs::create_dir_all(mm.join("shards")).unwrap();
    std::fs::copy(&good, mm.join("shards/train-0000.fep")).unwrap();
    write_discrete_world_manifest(
        &mm,
        WorldStorage::Packed,
        FrameCodec::RawRgb24,
        [4, 4],
        &["a", "b", "c"],
        false,
        train_splits(&["shards/train-0000.fep"]),
    );
    assert!(
        open_world(&mm).is_err()
            && check_world(&mm, &Default::default())
                .unwrap()
                .issues
                .iter()
                .any(|i| i.kind == WorldCheckKind::CorruptShard)
    );

    let unfin = dir.join("unfin");
    let _claim = folo_data::unfinished::claim(&unfin).unwrap();
    write_discrete_world_manifest(
        &unfin,
        WorldStorage::Packed,
        FrameCodec::RawRgb24,
        [32, 32],
        &["noop"],
        false,
        WorldSplits::default(),
    );
    assert!(matches!(open_world(&unfin), Err(DataError::Unfinished(_))));

    // Large (>16 MiB) multi-threaded shard write & digest verification.
    let lg_p = dir.join("large.fep");
    let frames: Vec<Vec<u8>> = (0..80usize)
        .map(|f| (0..320 * 240 * 3).map(|i| (i * (f + 3) + i / 251 + f) as u8).collect())
        .collect();
    let mut w = FepWriter::create(&lg_p, fep_header(FrameCodec::RawRgb24, false, 4, 320, 240)).unwrap();
    for (id, fs) in [("a", &frames[..2]), ("b", &frames[2..])] {
        let n = fs.len() - 1;
        write_fep_ep(
            &mut w,
            id,
            [320, 240],
            fs,
            &vec![1; n],
            Some(&vec![0.5; n]),
            Some(&vec![DoneFlag::Running; n]),
        );
    }
    let header = w.finish().unwrap();
    let mut bytes = std::fs::read(&lg_p).unwrap();
    assert!(bytes.len() > 16 << 20 && header.payload_hash == fnv1a(&bytes[64..]));
    let shard = FepShard::open(&lg_p).unwrap();
    shard.verify_digest().unwrap();
    assert_eq!(shard.frame_bytes(1, 10).unwrap(), frames[12].as_slice());
    let mid = bytes.len() / 2;
    bytes[mid] ^= 1;
    assert!(FepShard::from_bytes(bytes.into()).unwrap().verify_digest().is_err());
}

#[test]
fn loose_frames_pack_tar_scan_links_and_parallel_bad_frame_order() {
    let root = TestDir::new("world-loose");
    for (split, ep_id, base) in [("train", "ep_a", 10u8), ("train", "ep_b", 40), ("val", "ep_v", 80)] {
        let frames: Vec<_> = (0..4u8).map(|f| Some(synth_frame(24, 24, base + f * 5))).collect();
        write_loose_ep(
            &root.join(format!("episodes/{split}/{ep_id}")),
            &frames,
            "{\"action\":0,\"reward\":0.0,\"done\":0}\n{\"action\":1,\"reward\":1.0,\"done\":0}\n{\"action\":2,\"reward\":0.5,\"done\":1}\n",
            Some(&format!(r#"{{"id":"{ep_id}"}}"#)),
        );
    }
    let mut manifest = world_manifest(
        WorldStorage::Frames,
        FrameCodec::Png,
        [24, 24],
        &["a", "b", "c"],
        true,
        WorldSplits { train: vec!["episodes/train".into()], val: vec!["episodes/val".into()], test: vec![] },
    );
    manifest.fps = 10.0;
    manifest.write_to(&root.join(WORLD_MANIFEST_FILE)).unwrap();

    let loaded = open_world(root.path()).unwrap();
    assert_eq!(
        (
            loaded.split_sizes(),
            loaded.train.episode_id(0),
            loaded.train.get_transitions(0).unwrap().actions_discrete
        ),
        ([2, 1, 0], "ep_a", vec![0, 1, 2])
    );
    let packed = TestDir::new("world-packed");
    assert_eq!(
        pack_frames_to_fep(root.path(), packed.path(), FrameCodec::RawRgb24, 90, None).unwrap().storage,
        WorldStorage::Packed
    );
    let reopened = open_world(packed.path()).unwrap();
    assert!(
        reopened.train.get_raw_rgb24(0, 0).is_some()
            && reopened.train.get_frame(0, 2).unwrap().data == loaded.train.get_frame(0, 2).unwrap().data
    );

    let (mut tar_a, mut tar_b) = (vec![], vec![]);
    let elen = packed_world_len(&reopened).unwrap();
    assert_eq!(
        (pack_world(&reopened, &mut tar_a).unwrap(), pack_world(&reopened, &mut tar_b).unwrap()),
        (elen, elen)
    );
    assert_eq!(tar_a, tar_b);
    let unp = TestDir::new("world-unp");
    unpack_tar(&tar_a, unp.path());
    assert_eq!(
        open_world(unp.path()).unwrap().val.get_frame(0, 2).unwrap().data,
        reopened.val.get_frame(0, 2).unwrap().data
    );

    // Loose scan order, hard links, symlinks, and parallel bad-frame reporting order.
    let sc = TestDir::new("world-scan");
    let sp = sc.join("episodes/train");
    write_loose_train_manifest(sc.path(), [16, 16], &["noop", "move"], false, "episodes/train");
    write(&sp.join("notes.txt"), "x");
    for (name, act) in [("b", 1), ("a", 0)] {
        let ep = sp.join(name);
        write_png(&ep.join("frames/2.png"), 16, 16, [2, 0, 0]);
        write_png(&ep.join("frames/10.PNG"), 16, 16, [10, 0, 0]);
        write(&ep.join("frames/0.png.txt"), "x");
        write(&ep.join("steps.jsonl"), format!("{{\"action\":{act}}}\n"));
    }
    let sds = open_world(sc.path()).unwrap();
    assert!(
        sds.split_sizes() == [2, 0, 0] && check_world(sc.path(), &Default::default()).unwrap().is_clean()
    );

    let hl = TestDir::new("world-hl");
    let src = hl.join("source.png");
    write(&src, b"");
    std::fs::create_dir_all(hl.join("ep/frames")).unwrap();
    for i in 0..8 {
        std::fs::hard_link(&src, hl.join(format!("ep/frames/{i:02}.png"))).unwrap();
    }
    write_png(&src, 16, 16, [1, 2, 3]);
    let steps = "{\"action\":0}\n".repeat(7);
    write(&hl.join("ep/steps.jsonl"), &steps);
    write_loose_train_manifest(hl.path(), [16, 16], &["noop"], false, "ep");
    assert_eq!(
        open_world(hl.path()).unwrap().train.storage_bytes(),
        8 * src.metadata().unwrap().len() + steps.len() as u64
    );

    let sl = TestDir::new("world-sl");
    write_png(&sl.join("ep/target.png"), 16, 16, [1, 2, 3]);
    if try_symlink_file("../target.png", &sl.join("ep/frames/2.png")) {
        assert!(try_symlink_file("missing.png", &sl.join("ep/frames/0.png")));
        write_png(&sl.join("ep/frames/1.png"), 16, 16, [4, 5, 6]);
        write(&sl.join("ep/steps.jsonl"), r#"{"action":0}"#);
        write_loose_train_manifest(sl.path(), [16, 16], &["noop"], false, "ep");
        assert!(
            open_world(sl.path()).unwrap().train.episode_len(0) == 2
                && check_world(sl.path(), &Default::default()).unwrap().is_clean()
        );
    }

    let bf = TestDir::new("world-bf");
    let bad = [7usize, 20, 31, 95];
    let fs: Vec<_> = (0..120).map(|f| (!bad.contains(&f)).then(|| synth_frame(16, 16, f as u8))).collect();
    write_loose_ep(
        &bf.join("episodes/train/ep"),
        &fs,
        &"{\"action\":0,\"reward\":0.5,\"done\":0}\n".repeat(119),
        None,
    );
    write_loose_train_manifest(bf.path(), [16, 16], &["a", "b", "c"], true, "episodes/train");
    assert_err_contains(
        pack_frames_to_fep(bf.path(), &bf.join("out_raw"), FrameCodec::RawRgb24, 90, None),
        "000007.png",
    );
    let found: Vec<_> = check_world(bf.path(), &Default::default())
        .unwrap()
        .issues
        .iter()
        .filter_map(|i| i.file.file_name()?.to_str()?.strip_suffix(".png").map(str::to_owned))
        .collect();
    assert_eq!(found, bad.map(|f| format!("{f:06}")));
}
