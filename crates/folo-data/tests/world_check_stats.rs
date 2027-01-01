mod common;

use common::fep_header;
use common::world::{write_discrete_world_manifest, write_fep_ep};
use folo_data::Image;
use folo_data::world::{
    ActionStats, DoneFlag, FepWriter, FrameCodec, PolicyKind, StepsAfterDone, WorldCheckKind,
    WorldCheckOptions, WorldSplitConfig, WorldSplits, WorldStorage, WorldSynthConfig, check_world,
    encode_frame, normalized_discrete_entropy, open_world, split_world_dataset, write_world_synth,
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
        max_steps: 12,
        continuous: Some(false),
        policy: PolicyKind::Mixed { expert_prob: 0.4, sticky_prob: 0.3, edge_probe_prob: 0.2 },
        seed: 77,
        ..Default::default()
    };
    let written = write_world_synth(&cfg, dir.path()).unwrap();
    assert_eq!(written.episodes, [4, 2]);

    let report = check_world(dir.path(), &WorldCheckOptions::default()).unwrap();
    assert!(report.is_clean() && report.episodes_checked == 6, "{:?}", report.issues);

    let ds = open_world(dir.path()).unwrap();
    let stats = ds.stats().unwrap();
    assert_eq!((stats.total_episodes, stats.train.episodes, stats.val.episodes), (6, 4, 2));
    assert_eq!(stats.train.frames, stats.train.transitions + stats.train.episodes);
    assert!(stats.total_bytes > 0 && stats.train.episode_len_hist.total() == 4);
    match &stats.train.actions {
        ActionStats::Discrete { counts, normalized_entropy } => {
            assert_eq!((counts.len(), counts.iter().sum::<u64>()), (9, stats.train.transitions));
            assert!(*normalized_entropy > 0.0 && *normalized_entropy <= 1.0);
        }
        other => panic!("expected discrete stats, got {other:?}"),
    }
    assert!(stats.train.rewards.is_some() && stats.train.dones.is_some());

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
    let cstats = open_world(cdir.path()).unwrap().stats().unwrap();
    match &cstats.train.actions {
        ActionStats::Continuous { dims } => {
            assert_eq!(dims.len(), 2);
            for d in dims {
                assert!(
                    d.min <= d.mean && d.mean <= d.max && d.histogram.total() == cstats.train.transitions
                );
            }
        }
        other => panic!("expected continuous stats, got {other:?}"),
    }

    let split_dir = TestDir::new("world-resplit");
    let split_cfg = WorldSplitConfig { train_ratio: 0.5, val_ratio: 0.25, test_ratio: 0.25, seed: 13 };
    split_world_dataset(&ds, split_dir.path(), &split_cfg, FrameCodec::Png, 90, None).unwrap();
    assert_eq!(open_world(split_dir.path()).unwrap().split_sizes().iter().sum::<usize>(), 6);
    assert!(!check_world(split_dir.path(), &WorldCheckOptions::default()).unwrap().has_errors());
}

#[test]
fn check_world_detects_corruptions_leakage_and_degeneracy() {
    let dir = TestDir::new("world-check-bad");
    std::fs::create_dir_all(dir.join("shards")).unwrap();

    let frames: Vec<Vec<u8>> = [[10, 20, 30], [40, 50, 60], [70, 80, 90]]
        .into_iter()
        .map(|rgb| encode_frame(&Image::new(16, 16, rgb), FrameCodec::RawRgb24, 90).unwrap())
        .collect();
    let hdr = fep_header(FrameCodec::RawRgb24, false, 3, 16, 16);
    let write_ep = |w: &mut FepWriter<_>, a: &[u32], r: &[f32], d: &[DoneFlag]| {
        write_fep_ep(w, "ep0", [16, 16], &frames, a, Some(r), Some(d));
    };

    let train_shard = dir.join("shards/train-0000.fep");
    {
        let mut w = FepWriter::create(&train_shard, hdr).unwrap();
        write_ep(&mut w, &[0, 9], &[1.0, f32::NAN], &[DoneFlag::Running, DoneFlag::Terminated]);
        write_ep(&mut w, &[0, 0], &[0.0, 0.0], &[DoneFlag::Running, DoneFlag::Truncated]);
        w.finish().unwrap();
    }

    let val_shard = dir.join("shards/val-0000.fep");
    {
        let mut w = FepWriter::create(&val_shard, hdr).unwrap();
        write_ep(&mut w, &[0, 0], &[0.0, 0.0], &[DoneFlag::Running, DoneFlag::Truncated]);
        w.finish().unwrap();
    }
    let raw_val = std::fs::read(&val_shard).unwrap();
    common::write(&dir.join("shards/val-0001.fep"), &raw_val[..raw_val.len() - 10]);
    common::write(&dir.join(folo_data::unfinished::MARKER), "wip");

    write_discrete_world_manifest(
        dir.path(),
        WorldStorage::Packed,
        FrameCodec::RawRgb24,
        [16, 16],
        &["a", "b", "c"],
        true,
        WorldSplits {
            train: vec!["shards/train-0000.fep".into()],
            val: vec!["shards/val-0000.fep".into(), "shards/val-0001.fep".into()],
            test: Vec::new(),
        },
    );

    let report = check_world(dir.path(), &WorldCheckOptions::default()).unwrap();
    for kind in [
        WorldCheckKind::Unfinished,
        WorldCheckKind::OutOfRangeAction,
        WorldCheckKind::NonFiniteReward,
        WorldCheckKind::DuplicateEpisodeId,
        WorldCheckKind::CrossSplitLeakage,
        WorldCheckKind::DegenerateActions,
        WorldCheckKind::TruncatedShard,
    ] {
        assert!(report.issues.iter().any(|i| i.kind == kind), "missing {kind:?}: {:?}", report.issues);
    }

    assert!(report.issues.iter().all(|i| i.kind != WorldCheckKind::StepsAfterDone), "{:?}", report.issues);

    let mut bytes = std::fs::read(&train_shard).unwrap();
    bytes[120] ^= 0xFF;
    std::fs::write(&train_shard, &bytes).unwrap();
    let rep2 = check_world(dir.path(), &WorldCheckOptions::default()).unwrap();
    assert!(rep2.issues.iter().any(|i| i.kind == WorldCheckKind::CorruptShard), "{:?}", rep2.issues);

    assert_eq!(normalized_discrete_entropy(&[100, 0, 0]), 0.0);
    assert!((normalized_discrete_entropy(&[25, 25, 25, 25]) - 1.0).abs() < 1e-12);
}

#[test]
fn steps_after_done_are_found_where_a_game_ends_and_the_episode_goes_on() {
    let find = |flags: &[u8]| {
        let dones: Vec<_> = flags.iter().map(|&b| DoneFlag::from_u8(b).unwrap()).collect();
        StepsAfterDone::find("ep", &dones).map(|f| (f.step, f.times))
    };
    // No end, one at the last step, and a flag that stays on until the recording stops.
    for fine in [&[][..], &[0], &[1], &[0, 0, 0], &[0, 0, 1], &[0, 0, 2], &[0, 1, 1, 1], &[1, 1]] {
        assert_eq!(find(fine), None, "{fine:?}");
    }
    // `1` is terminated, `2` truncated. A flag that is held counts once.
    for (flags, want) in [
        (&[1, 0][..], (0, 1)),
        (&[0, 2, 0, 1], (1, 1)),
        (&[0, 1, 1, 0, 1], (2, 1)),
        (&[1, 0, 1, 0, 2, 0], (0, 3)),
    ] {
        assert_eq!(find(flags), Some(want), "{flags:?}");
    }
}
