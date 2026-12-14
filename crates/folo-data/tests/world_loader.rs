use folo_data::world::{
    ActionSpace, DoneFlag, EpisodeTransitions, FlipActionMap, FrameNormalize, InMemoryEpisode,
    InMemoryWorldDataset, ResizeMode, SequenceAugmentConfig, SequenceBatch, SequenceLoader,
    SequenceLoaderConfig, StartPadding, WindowSampling,
};
use folo_data::{CacheMode, Image, Split};
use std::sync::Arc;

fn make_dataset(lengths: &[usize]) -> Arc<InMemoryWorldDataset> {
    let episodes = lengths
        .iter()
        .enumerate()
        .map(|(e, &n)| {
            let frames = (0..n)
                .map(|t| {
                    let mut img =
                        Image::new(24, 16, [(e * 40 + 10) as u8, (t * 20 + 5) as u8, (200 - e * 30) as u8]);
                    img.fill_rect(0, 0, 6, 16, [250, (t * 15) as u8, (e * 50) as u8]);
                    img
                })
                .collect();
            InMemoryEpisode {
                id: format!("ep-{e:02}"),
                frames,
                transitions: EpisodeTransitions {
                    actions_discrete: (0..n - 1).map(|t| ((e + t) % 3) as u32).collect(),
                    actions_continuous: Vec::new(),
                    rewards: Some((0..n - 1).map(|t| (e as f32) * 10.0 + t as f32).collect()),
                    dones: Some(
                        (0..n - 1)
                            .map(|t| if t + 2 == n { DoneFlag::Terminated } else { DoneFlag::Running })
                            .collect(),
                    ),
                },
                meta_json: None,
            }
        })
        .collect();
    Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: ActionSpace::Discrete { names: vec!["stay".into(), "left".into(), "right".into()] },
        fps: 15.0,
        resolution: [24, 16],
        has_rewards: true,
        has_dones: true,
        episodes,
    })
}

fn collect_epoch(loader: &SequenceLoader, epoch: u32) -> Vec<SequenceBatch> {
    loader.epoch(epoch).map(|b| b.unwrap()).collect()
}

fn assert_batches_bit_exact(a: &[SequenceBatch], b: &[SequenceBatch], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: batch count");
    for (bi, (ba, bb)) in a.iter().zip(b).enumerate() {
        let eq_f32 = |x: &[f32], y: &[f32], label: &str| {
            assert_eq!(x.len(), y.len(), "{ctx} batch {bi} {label} len");
            assert!(
                x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()),
                "{ctx} batch {bi} {label} bit mismatch"
            );
        };
        assert_eq!(
            (ba.shape, &ba.frames_u8, &ba.actions_discrete),
            (bb.shape, &bb.frames_u8, &bb.actions_discrete),
            "{ctx} batch {bi}"
        );
        eq_f32(&ba.frames, &bb.frames, "f32");
        eq_f32(&ba.actions_continuous, &bb.actions_continuous, "continuous action");
        eq_f32(&ba.rewards, &bb.rewards, "reward");
        assert_eq!(
            (&ba.dones, &ba.frame_mask, &ba.step_mask, &ba.meta),
            (&bb.dones, &bb.frame_mask, &bb.step_mask, &bb.meta),
            "{ctx} batch {bi}"
        );
    }
}

#[test]
fn deterministic_bit_exact_across_worker_counts() {
    let ds = make_dataset(&[8, 6, 10, 7]);
    let aug = SequenceAugmentConfig {
        hsv: [0.05, 0.3, 0.3],
        flip_lr: 0.5,
        flip_action_map: Some(FlipActionMap::Discrete { perm: vec![0, 2, 1] }),
        ..SequenceAugmentConfig::default()
    };
    for (u8_frames, normalize) in [
        (false, FrameNormalize::ZeroToOne),
        (false, FrameNormalize::NegOneToOne),
        (true, FrameNormalize::ZeroToOne),
    ] {
        let base_cfg = SequenceLoaderConfig {
            batch_size: 4,
            context_len: 3,
            rollout_len: 2,
            size: [24, 16],
            augment: Some(aug.clone()),
            u8_frames,
            normalize,
            workers: 0,
            seed: 12345,
            ..Default::default()
        };
        let ref_batches = collect_epoch(&SequenceLoader::new(ds.clone(), base_cfg.clone()).unwrap(), 2);
        assert!(!ref_batches.is_empty());
        for workers in 1..=16usize {
            let got = collect_epoch(
                &SequenceLoader::new(ds.clone(), SequenceLoaderConfig { workers, ..base_cfg.clone() })
                    .unwrap(),
                2,
            );
            assert_batches_bit_exact(
                &ref_batches,
                &got,
                &format!("u8={u8_frames} norm={normalize:?} workers={workers}"),
            );
        }
    }
}

#[test]
fn stride_padding_continuous_flip_center_crop_and_drop_last() {
    let episodes = (0..2usize)
        .map(|e| {
            let n = 10usize;
            let frames = (0..n)
                .map(|t| {
                    let mut img = Image::new(32, 16, [(e * 50 + 20) as u8, (t * 20) as u8, 120]);
                    img.fill_rect(0, 0, 8, 16, [240, 10, 10]);
                    img
                })
                .collect();
            InMemoryEpisode {
                id: format!("c-{e}"),
                frames,
                transitions: EpisodeTransitions {
                    actions_discrete: Vec::new(),
                    actions_continuous: (0..n - 1).flat_map(|t| [1.0 + t as f32 * 0.1, -0.5]).collect(),
                    rewards: Some((0..n - 1).map(|t| (t + 1) as f32).collect()),
                    dones: None,
                },
                meta_json: None,
            }
        })
        .collect();
    let ds = Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: ActionSpace::Continuous {
            dim: 2,
            names: vec!["steer".into(), "throttle".into()],
            low: vec![-2.0, -1.0],
            high: vec![2.0, 1.0],
        },
        fps: 15.0,
        resolution: [32, 16],
        has_rewards: true,
        has_dones: false,
        episodes,
    });
    let cfg = SequenceLoaderConfig {
        batch_size: 3,
        context_len: 3,
        rollout_len: 2,
        frame_stride: 2,
        size: [16, 16],
        resize_mode: ResizeMode::CenterCrop,
        augment: Some(SequenceAugmentConfig {
            flip_lr: 1.0,
            flip_action_map: Some(FlipActionMap::ContinuousNegate { dims: vec![0] }),
            ..SequenceAugmentConfig::default()
        }),
        workers: 0,
        shuffle: false,
        drop_last: true,
        seed: 7,
        ..Default::default()
    };
    let b0 = collect_epoch(&SequenceLoader::new(ds.clone(), cfg.clone()).unwrap(), 0);
    let b4 = collect_epoch(&SequenceLoader::new(ds, SequenceLoaderConfig { workers: 4, ..cfg }).unwrap(), 0);
    assert_batches_bit_exact(&b0, &b4, "stride=2 padded continuous workers 0 vs 4");
    assert!(b0.iter().all(|b| b.len() == 3), "drop_last must drop incomplete trailing batch");
    assert_eq!((&b0[0].frame_mask[0..5], &b0[0].step_mask[0..4]), (&[0, 0, 1, 1, 1][..], &[0, 0, 1, 1][..]));
    assert_eq!(
        (b0[0].meta[0].start_frame, b0[0].meta[1].start_frame, b0[0].meta[1].padded_prefix),
        (0, 1, 2)
    );
    assert!(b0[0].actions_continuous[4] < 0.0 && b0[0].actions_continuous[5] == -0.5);
    assert_eq!(b0[0].rewards[2], 3.0);
}

#[test]
fn start_padding_modes_and_masks() {
    let ds = make_dataset(&[6]);
    let (t_len, plane) = (5usize, 24 * 16);
    let base = SequenceLoaderConfig {
        batch_size: 8,
        context_len: 3,
        rollout_len: 2,
        size: [24, 16],
        shuffle: false,
        workers: 0,
        ..Default::default()
    };

    let loader_none = SequenceLoader::new(
        ds.clone(),
        SequenceLoaderConfig { start_padding: StartPadding::None, ..base.clone() },
    )
    .unwrap();
    assert_eq!(loader_none.windows_per_epoch(), 2);
    let b_none = collect_epoch(&loader_none, 0).pop().unwrap();
    assert!(b_none.frame_mask.iter().all(|&m| m == 1) && b_none.step_mask.iter().all(|&m| m == 1));
    assert_eq!((b_none.meta[0].padded_prefix, b_none.meta[0].start_frame), (0, 0));

    let loader_rep =
        SequenceLoader::new(ds.clone(), SequenceLoaderConfig { u8_frames: true, ..base.clone() }).unwrap();
    assert_eq!(loader_rep.windows_per_epoch(), 4);
    let b_rep = collect_epoch(&loader_rep, 0).pop().unwrap();
    assert_eq!(
        (&b_rep.frame_mask[0..t_len], &b_rep.step_mask[0..t_len - 1], b_rep.meta[0].padded_prefix),
        (&[0, 0, 1, 1, 1][..], &[0, 0, 1, 1][..], 2)
    );
    let f0_slice = &b_rep.frames_u8[2 * 3 * plane..3 * 3 * plane];
    assert_eq!(
        (&b_rep.frames_u8[0..3 * plane], &b_rep.frames_u8[3 * plane..2 * 3 * plane]),
        (f0_slice, f0_slice)
    );

    let loader_zero = SequenceLoader::new(
        ds,
        SequenceLoaderConfig {
            start_padding: StartPadding::Zero,
            normalize: FrameNormalize::NegOneToOne,
            ..base
        },
    )
    .unwrap();
    let b_zero = collect_epoch(&loader_zero, 0).pop().unwrap();
    assert_eq!(&b_zero.frame_mask[0..t_len], &[0, 0, 1, 1, 1]);
    assert!(b_zero.frames[0..2 * 3 * plane].iter().all(|&v| v == 0.0));
}

#[test]
fn never_crosses_episode_boundaries() {
    let ds = make_dataset(&[5, 5, 5]);
    let cfg = SequenceLoaderConfig {
        batch_size: 4,
        context_len: 2,
        rollout_len: 2,
        size: [24, 16],
        start_padding: StartPadding::None,
        u8_frames: true,
        shuffle: false,
        workers: 2,
        ..Default::default()
    };
    let loader = SequenceLoader::new(ds, cfg).unwrap();
    assert_eq!(loader.windows_per_epoch(), 6);
    let plane = 24 * 16;
    for batch in loader.epoch(0).map(Result::unwrap) {
        for (bi, m) in batch.meta.iter().enumerate() {
            let expected_r = (m.episode_index * 40 + 10) as u8;
            for k in 0..4 {
                assert_eq!(
                    batch.frames_u8[(bi * 4 + k) * 3 * plane + 8 * 24 + 12],
                    expected_r,
                    "window leaked pixels from another episode"
                );
            }
            let expected_base = (m.episode_index as f32) * 10.0;
            for s in 0..3 {
                let r = batch.rewards[bi * 3 + s];
                assert!(
                    r >= expected_base && r < expected_base + 5.0,
                    "reward {r} leaked across episode boundary for ep {}",
                    m.episode_index
                );
            }
        }
    }
}

#[test]
fn ram_cache_parity_and_early_drop_cleanup() {
    let ds = make_dataset(&[9, 7, 11, 8]);
    let base_cfg = SequenceLoaderConfig {
        batch_size: 3,
        context_len: 2,
        rollout_len: 2,
        size: [16, 16],
        resize_mode: ResizeMode::Letterbox,
        sampling: WindowSampling::UniformEpisodes,
        workers: 2,
        seed: 99,
        ..Default::default()
    };
    let uncached = SequenceLoader::new(ds.clone(), base_cfg.clone()).unwrap();
    let cached =
        SequenceLoader::new(ds.clone(), SequenceLoaderConfig { cache: CacheMode::Ram, ..base_cfg }).unwrap();
    assert_eq!(cached.windows_per_epoch(), 4);
    assert_batches_bit_exact(&collect_epoch(&uncached, 1), &collect_epoch(&cached, 1), "RamCache vs None");

    let big = SequenceLoader::new(
        ds,
        SequenceLoaderConfig {
            batch_size: 1,
            context_len: 2,
            rollout_len: 2,
            size: [24, 16],
            workers: 4,
            ..Default::default()
        },
    )
    .unwrap();
    for _ in 0..3 {
        let mut it = big.epoch(0);
        assert_eq!(it.next().unwrap().unwrap().len(), 1);
        drop(it);
    }
}

#[test]
fn terminal_oversample_repeats_only_terminated_and_is_worker_deterministic() {
    let make_ep = |id: &str, last_done: DoneFlag| {
        let mut dones = vec![DoneFlag::Running; 5];
        dones[4] = last_done;
        InMemoryEpisode {
            id: id.into(),
            frames: (0..6).map(|t| Image::new(16, 16, [(t * 30) as u8, 50, 100])).collect(),
            transitions: EpisodeTransitions {
                actions_discrete: vec![0, 1, 2, 1, 0],
                actions_continuous: Vec::new(),
                rewards: Some(vec![0.0, 0.0, 0.0, 0.0, -1.0]),
                dones: Some(dones),
            },
            meta_json: None,
        }
    };
    let ds = Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: ActionSpace::Discrete { names: vec!["stay".into(), "left".into(), "right".into()] },
        fps: 15.0,
        resolution: [16, 16],
        has_rewards: true,
        has_dones: true,
        episodes: vec![make_ep("ep_term", DoneFlag::Terminated), make_ep("ep_trunc", DoneFlag::Truncated)],
    });

    for bad_os in [0usize, 65, usize::MAX] {
        assert!(
            SequenceLoader::new(
                ds.clone(),
                SequenceLoaderConfig { terminal_oversample: bad_os, ..Default::default() }
            )
            .is_err(),
            "terminal_oversample={bad_os} should be rejected"
        );
    }

    let base = SequenceLoaderConfig {
        batch_size: 4,
        context_len: 3,
        rollout_len: 1,
        size: [16, 16],
        workers: 0,
        seed: 77,
        ..Default::default()
    };
    assert_eq!(SequenceLoader::new(ds.clone(), base.clone()).unwrap().windows_per_epoch(), 10);

    let os_cfg = SequenceLoaderConfig { terminal_oversample: 4, ..base.clone() };
    let l4_sync = SequenceLoader::new(ds.clone(), os_cfg.clone()).unwrap();
    let l4_par = SequenceLoader::new(ds.clone(), SequenceLoaderConfig { workers: 4, ..os_cfg }).unwrap();
    assert_eq!(l4_sync.windows_per_epoch(), 13);
    let b_sync = collect_epoch(&l4_sync, 1);
    assert_batches_bit_exact(&b_sync, &collect_epoch(&l4_par, 1), "terminal_oversample=4 workers 0 vs 4");

    let (mut term_count, mut trunc_count) = (0usize, 0usize);
    for batch in &b_sync {
        let [bs, t, _, _, _] = batch.shape;
        for bi in 0..bs {
            match batch.dones[bi * (t - 1) + (t - 2)] {
                1 => term_count += 1,
                2 => trunc_count += 1,
                _ => {}
            }
        }
    }
    assert_eq!((term_count, trunc_count), (4, 1));

    let bptt_base = SequenceLoaderConfig { rollout_len: 2, frame_stride: 2, ..base };
    let bptt_1 = SequenceLoader::new(ds.clone(), bptt_base.clone()).unwrap();
    let bptt_4 =
        SequenceLoader::new(ds, SequenceLoaderConfig { terminal_oversample: 4, ..bptt_base }).unwrap();
    assert_eq!(
        bptt_4.windows_per_epoch(),
        bptt_1.windows_per_epoch() + 3,
        "rollout_len=2, frame_stride=2 must still oversample the episode-final Terminated window 4x"
    );
}
