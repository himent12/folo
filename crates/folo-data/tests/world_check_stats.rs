use folo_data::Image;
use folo_data::world::{
    ActionSpace, ActionStats, DoneFlag, EpisodeWrite, FepHeader, FepWriter, FrameCodec, PolicyKind,
    WORLD_FORMAT_VERSION, WORLD_MANIFEST_FILE, WorldCheckKind, WorldCheckOptions, WorldManifest,
    WorldSplitConfig, WorldSplits, WorldStorage, WorldSynthConfig, check_world, encode_frame,
    normalized_discrete_entropy, open_world, split_world_dataset, write_world_synth,
};
use folo_test_support::TestDir;

#[test]
fn synth_world_passes_check_and_computes_stats_and_resplits() {
    let dir = TestDir::new("world-synth-clean");
    let cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes: 6,
        val_fraction: 0.33,
        resolution: [48, 48],
        fps: 15.0,
        max_steps: 12,
        continuous: Some(false),
        policy: PolicyKind::Mixed { expert_prob: 0.4, sticky_prob: 0.3, edge_probe_prob: 0.2 },
        codec: FrameCodec::RawRgb24,
        jpeg_quality: 90,
        max_shard_bytes: 256 * 1024 * 1024,
        seed: 77,
        ..Default::default()
    };
    let written = write_world_synth(&cfg, dir.path()).unwrap();
    assert_eq!(written.episodes, [4, 2]);

    let report = check_world(dir.path(), &WorldCheckOptions::default()).unwrap();
    assert!(report.is_clean(), "expected clean report, got {:?}", report.issues);
    assert_eq!(report.episodes_checked, 6);

    let ds = open_world(dir.path()).unwrap();
    let stats = ds.stats().unwrap();
    assert_eq!(stats.total_episodes, 6);
    assert_eq!(stats.train.episodes, 4);
    assert_eq!(stats.val.episodes, 2);
    assert_eq!(stats.train.frames, stats.train.transitions + stats.train.episodes);
    assert!(stats.total_bytes > 0);
    assert_eq!(stats.train.episode_len_hist.total(), 4);
    match &stats.train.actions {
        ActionStats::Discrete { counts, normalized_entropy } => {
            assert_eq!(counts.len(), 9);
            assert_eq!(counts.iter().sum::<u64>(), stats.train.transitions);
            assert!(*normalized_entropy > 0.0 && *normalized_entropy <= 1.0);
        }
        other => panic!("expected discrete stats, got {other:?}"),
    }
    assert!(stats.train.rewards.is_some());
    assert!(stats.train.dones.is_some());

    // Continuous stats via drive synth.
    let cdir = TestDir::new("world-synth-cont");
    let ccfg = WorldSynthConfig {
        environment: "drive".into(),
        episodes: 3,
        val_fraction: 0.33,
        resolution: [48, 48],
        max_steps: 10,
        continuous: Some(true),
        seed: 5,
        ..Default::default()
    };
    write_world_synth(&ccfg, cdir.path()).unwrap();
    let cds = open_world(cdir.path()).unwrap();
    let cstats = cds.stats().unwrap();
    match &cstats.train.actions {
        ActionStats::Continuous { dims } => {
            assert_eq!(dims.len(), 2);
            for d in dims {
                assert!(d.min <= d.mean && d.mean <= d.max);
                assert_eq!(d.histogram.total(), cstats.train.transitions);
            }
        }
        other => panic!("expected continuous stats, got {other:?}"),
    }

    // Episode-level re-split preserves total episodes with zero leakage.
    let split_dir = TestDir::new("world-resplit");
    let split_cfg = WorldSplitConfig { train_ratio: 0.5, val_ratio: 0.25, test_ratio: 0.25, seed: 13 };
    split_world_dataset(&ds, split_dir.path(), &split_cfg, FrameCodec::Png, 90, None).unwrap();
    let resplit = open_world(split_dir.path()).unwrap();
    assert_eq!(resplit.split_sizes().iter().sum::<usize>(), 6);
    let r_rep = check_world(split_dir.path(), &WorldCheckOptions::default()).unwrap();
    assert!(!r_rep.has_errors(), "{:?}", r_rep.issues);
}

#[test]
fn check_world_detects_corruptions_leakage_and_degeneracy() {
    let dir = TestDir::new("world-check-bad");
    std::fs::create_dir_all(dir.join("shards")).unwrap();

    // Build two identical frames.
    let f0 = encode_frame(&Image::new(16, 16, [10, 20, 30]), FrameCodec::RawRgb24, 90).unwrap();
    let f1 = encode_frame(&Image::new(16, 16, [40, 50, 60]), FrameCodec::RawRgb24, 90).unwrap();
    let frames =
        vec![f0, f1, encode_frame(&Image::new(16, 16, [70, 80, 90]), FrameCodec::RawRgb24, 90).unwrap()];

    let hdr = FepHeader {
        version: 1,
        has_rewards: true,
        has_dones: true,
        continuous_actions: false,
        codec: FrameCodec::RawRgb24,
        action_dim: 3,
        width: 16,
        height: 16,
        fps: 15.0,
        episode_count: 0,
        index_offset: 64,
        payload_hash: 0,
    };

    // Train shard: duplicate id "ep0", out-of-range action (9 >= 3), non-finite reward (NaN), degenerate valid actions (only 0).
    let train_shard = dir.join("shards/train-0000.fep");
    {
        let mut w = FepWriter::create(&train_shard, hdr).unwrap();
        w.write_episode(&EpisodeWrite {
            id: "ep0",
            width: 16,
            height: 16,
            frames: &frames,
            actions_discrete: &[0, 9],
            actions_continuous: &[],
            rewards: Some(&[1.0, f32::NAN]),
            dones: Some(&[DoneFlag::Running, DoneFlag::Terminated]),
            meta_json: None,
        })
        .unwrap();
        w.write_episode(&EpisodeWrite {
            id: "ep0", // duplicate in same split!
            width: 16,
            height: 16,
            frames: &frames,
            actions_discrete: &[0, 0],
            actions_continuous: &[],
            rewards: Some(&[0.0, 0.0]),
            dones: Some(&[DoneFlag::Running, DoneFlag::Truncated]),
            meta_json: None,
        })
        .unwrap();
        w.finish().unwrap();
    }

    // Val shard: cross-split leakage (identical id AND content to train) + a separate truncated shard.
    let val_shard = dir.join("shards/val-0000.fep");
    {
        let mut w = FepWriter::create(&val_shard, hdr).unwrap();
        w.write_episode(&EpisodeWrite {
            id: "ep0",
            width: 16,
            height: 16,
            frames: &frames,
            actions_discrete: &[0, 0],
            actions_continuous: &[],
            rewards: Some(&[0.0, 0.0]),
            dones: Some(&[DoneFlag::Running, DoneFlag::Truncated]),
            meta_json: None,
        })
        .unwrap();
        w.finish().unwrap();
    }
    let trunc_shard = dir.join("shards/val-0001.fep");
    let raw_val = std::fs::read(&val_shard).unwrap();
    std::fs::write(&trunc_shard, &raw_val[..raw_val.len() - 10]).unwrap();

    // Also add .folo-unfinished marker.
    std::fs::write(dir.join(folo_data::unfinished::MARKER), "wip").unwrap();

    let manifest = WorldManifest {
        format_version: WORLD_FORMAT_VERSION,
        storage: WorldStorage::Packed,
        codec: FrameCodec::RawRgb24,
        fps: 15.0,
        resolution: [16, 16],
        environment: None,
        seed: None,
        action_space: ActionSpace::Discrete { names: vec!["a".into(), "b".into(), "c".into()] },
        has_rewards: true,
        has_dones: true,
        splits: WorldSplits {
            train: vec!["shards/train-0000.fep".into()],
            val: vec!["shards/val-0000.fep".into(), "shards/val-0001.fep".into()],
            test: Vec::new(),
        },
    };
    manifest.write_to(&dir.join(WORLD_MANIFEST_FILE)).unwrap();

    let report = check_world(dir.path(), &WorldCheckOptions::default()).unwrap();
    let has = |k: WorldCheckKind| report.issues.iter().any(|i| i.kind == k);
    assert!(has(WorldCheckKind::Unfinished), "missing Unfinished: {:?}", report.issues);
    assert!(has(WorldCheckKind::OutOfRangeAction), "missing OutOfRangeAction: {:?}", report.issues);
    assert!(has(WorldCheckKind::NonFiniteReward), "missing NonFiniteReward: {:?}", report.issues);
    assert!(has(WorldCheckKind::DuplicateEpisodeId), "missing DuplicateEpisodeId: {:?}", report.issues);
    assert!(has(WorldCheckKind::CrossSplitLeakage), "missing CrossSplitLeakage: {:?}", report.issues);
    assert!(has(WorldCheckKind::DegenerateActions), "missing DegenerateActions: {:?}", report.issues);
    assert!(has(WorldCheckKind::TruncatedShard), "missing TruncatedShard: {:?}", report.issues);

    // Flip a byte inside train shard payload to verify FNV-1a digest mismatch detection.
    let mut bytes = std::fs::read(&train_shard).unwrap();
    bytes[120] ^= 0xFF;
    std::fs::write(&train_shard, &bytes).unwrap();
    let rep2 = check_world(dir.path(), &WorldCheckOptions::default()).unwrap();
    assert!(
        rep2.issues.iter().any(|i| i.kind == WorldCheckKind::CorruptShard),
        "missing CorruptShard on digest tamper: {:?}",
        rep2.issues
    );

    // Verify normalized discrete entropy bounds.
    assert_eq!(normalized_discrete_entropy(&[100, 0, 0]), 0.0);
    assert!((normalized_discrete_entropy(&[25, 25, 25, 25]) - 1.0).abs() < 1e-12);
}
