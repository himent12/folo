mod common;

use common::sequence::{assert_batches_bit_exact, assert_seq_workers_parity, collect_epoch, sequence_config};
use common::world::{cont, discrete_episode, discrete_world_ds};
use folo_data::world::{
    DoneFlag, EpisodeTransitions, FlipActionMap, FrameNormalize, InMemoryEpisode, InMemoryWorldDataset,
    ResizeMode, SequenceAugmentConfig, SequenceLoader, SequenceLoaderConfig, StartPadding, WindowSampling,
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
            discrete_episode(
                format!("ep-{e:02}"),
                frames,
                (0..n - 1).map(|t| ((e + t) % 3) as u32).collect(),
                Some((0..n - 1).map(|t| (e as f32) * 10.0 + t as f32).collect()),
                Some(
                    (0..n - 1)
                        .map(|t| if t + 2 == n { DoneFlag::Terminated } else { DoneFlag::Running })
                        .collect(),
                ),
                None,
            )
        })
        .collect();
    discrete_world_ds([24, 16], &["stay", "left", "right"], true, true, episodes)
}

#[test]
fn workers_determinism_stride_padding_boundaries_ram_cache_and_early_drop() {
    let ds = make_dataset(&[8, 6, 10, 7]);
    let aug = SequenceAugmentConfig {
        hsv: [0.05, 0.3, 0.3],
        flip_lr: 0.5,
        flip_action_map: Some(FlipActionMap::Discrete { perm: vec![0, 2, 1] }),
        ..Default::default()
    };
    for (u8_frames, normalize) in [
        (false, FrameNormalize::ZeroToOne),
        (false, FrameNormalize::NegOneToOne),
        (true, FrameNormalize::ZeroToOne),
    ] {
        let cfg = SequenceLoaderConfig {
            augment: Some(aug.clone()),
            u8_frames,
            normalize,
            seed: 12345,
            ..sequence_config(4, 3, 2, [24, 16])
        };
        assert!(!assert_seq_workers_parity(ds.clone(), cfg, &[1, 4, 8], 2, "workers").is_empty());
    }

    // Continuous flip + frame_stride=2 + CenterCrop + drop_last.
    let c_eps = (0..2usize)
        .map(|e| {
            let frames = (0..10)
                .map(|t| {
                    let mut im = Image::new(32, 16, [(e * 50 + 20) as u8, (t * 20) as u8, 120]);
                    im.fill_rect(0, 0, 8, 16, [240, 10, 10]);
                    im
                })
                .collect();
            InMemoryEpisode {
                id: format!("c-{e}"),
                frames,
                transitions: EpisodeTransitions {
                    actions_discrete: vec![],
                    actions_continuous: (0..9).flat_map(|t| [1.0 + t as f32 * 0.1, -0.5]).collect(),
                    rewards: Some((1..=9).map(|t| t as f32).collect()),
                    dones: None,
                },
                meta_json: None,
            }
        })
        .collect();
    let cds = Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: cont(&["steer", "throttle"], &[-2.0, -1.0], &[2.0, 1.0]),
        fps: 15.0,
        resolution: [32, 16],
        has_rewards: true,
        has_dones: false,
        episodes: c_eps,
    });
    let b0 = assert_seq_workers_parity(
        cds,
        SequenceLoaderConfig {
            frame_stride: 2,
            resize_mode: ResizeMode::CenterCrop,
            augment: Some(SequenceAugmentConfig {
                flip_lr: 1.0,
                flip_action_map: Some(FlipActionMap::ContinuousNegate { dims: vec![0] }),
                ..Default::default()
            }),
            shuffle: false,
            drop_last: true,
            seed: 7,
            ..sequence_config(3, 3, 2, [16, 16])
        },
        &[4],
        0,
        "cont stride",
    );
    assert!(
        b0.iter().all(|b| b.len() == 3)
            && b0[0].frame_mask[0..5] == [0, 0, 1, 1, 1]
            && b0[0].actions_continuous[4] < 0.0
            && b0[0].actions_continuous[5] == -0.5
            && b0[0].rewards[2] == 3.0
    );

    // StartPadding modes & masks.
    let d1 = make_dataset(&[6]);
    let plane = 24 * 16;
    let base = SequenceLoaderConfig { shuffle: false, ..sequence_config(8, 3, 2, [24, 16]) };
    let b_none = collect_epoch(
        &SequenceLoader::new(
            d1.clone(),
            SequenceLoaderConfig { start_padding: StartPadding::None, ..base.clone() },
        )
        .unwrap(),
        0,
    )
    .pop()
    .unwrap();
    assert!(b_none.frame_mask.iter().all(|&m| m == 1) && b_none.meta[0].padded_prefix == 0);
    let b_rep = collect_epoch(
        &SequenceLoader::new(d1.clone(), SequenceLoaderConfig { u8_frames: true, ..base.clone() }).unwrap(),
        0,
    )
    .pop()
    .unwrap();
    assert!(
        b_rep.frame_mask[0..5] == [0, 0, 1, 1, 1]
            && b_rep.frames_u8[0..3 * plane] == b_rep.frames_u8[2 * 3 * plane..3 * 3 * plane]
    );
    let b_zero = collect_epoch(
        &SequenceLoader::new(
            d1,
            SequenceLoaderConfig {
                start_padding: StartPadding::Zero,
                normalize: FrameNormalize::NegOneToOne,
                ..base
            },
        )
        .unwrap(),
        0,
    )
    .pop()
    .unwrap();
    assert!(
        b_zero.frame_mask[0..5] == [0, 0, 1, 1, 1]
            && b_zero.frames[0..2 * 3 * plane].iter().all(|&v| v == 0.0)
    );

    // Episode boundary non-crossing.
    let bds = make_dataset(&[5, 5, 5]);
    let bl = SequenceLoader::new(
        bds,
        SequenceLoaderConfig {
            start_padding: StartPadding::None,
            u8_frames: true,
            shuffle: false,
            workers: 2,
            ..sequence_config(4, 2, 2, [24, 16])
        },
    )
    .unwrap();
    assert_eq!(bl.windows_per_epoch(), 6);
    for batch in bl.epoch(0).map(Result::unwrap) {
        for (bi, m) in batch.meta.iter().enumerate() {
            let (er, eb) = ((m.episode_index * 40 + 10) as u8, m.episode_index as f32 * 10.0);
            assert!((0..4).all(|k| batch.frames_u8[(bi * 4 + k) * 3 * plane + 8 * 24 + 12] == er));
            assert!((0..3).all(|s| {
                let r = batch.rewards[bi * 3 + s];
                r >= eb && r < eb + 5.0
            }));
        }
    }

    // RAM cache parity & early drop cleanup.
    let rcfg = SequenceLoaderConfig {
        resize_mode: ResizeMode::Letterbox,
        sampling: WindowSampling::UniformEpisodes,
        workers: 2,
        seed: 99,
        ..sequence_config(3, 2, 2, [16, 16])
    };
    let (unc, cac) = (
        SequenceLoader::new(ds.clone(), rcfg.clone()).unwrap(),
        SequenceLoader::new(ds.clone(), SequenceLoaderConfig { cache: CacheMode::Ram, ..rcfg }).unwrap(),
    );
    assert_batches_bit_exact(&collect_epoch(&unc, 1), &collect_epoch(&cac, 1), "ram");
    let big =
        SequenceLoader::new(ds, SequenceLoaderConfig { workers: 4, ..sequence_config(1, 2, 2, [24, 16]) })
            .unwrap();
    for _ in 0..2 {
        let mut it = big.epoch(0);
        assert_eq!(it.next().unwrap().unwrap().len(), 1);
        drop(it);
    }
}

#[test]
fn terminal_oversample_repeats_only_terminated_and_is_worker_deterministic() {
    let make_ep = |id: &str, last: DoneFlag| {
        let mut dones = vec![DoneFlag::Running; 5];
        dones[4] = last;
        discrete_episode(
            id,
            (0..6).map(|t| Image::new(16, 16, [(t * 30) as u8, 50, 100])).collect(),
            vec![0, 1, 2, 1, 0],
            Some(vec![0.0, 0.0, 0.0, 0.0, -1.0]),
            Some(dones),
            None,
        )
    };
    let ds = discrete_world_ds(
        [16, 16],
        &["stay", "left", "right"],
        true,
        true,
        vec![make_ep("ep_term", DoneFlag::Terminated), make_ep("ep_trunc", DoneFlag::Truncated)],
    );
    for bad in [0usize, 65] {
        assert!(
            SequenceLoader::new(
                ds.clone(),
                SequenceLoaderConfig { terminal_oversample: bad, ..Default::default() }
            )
            .is_err()
        );
    }
    let base = SequenceLoaderConfig { seed: 77, ..sequence_config(4, 3, 1, [16, 16]) };
    let os_cfg = SequenceLoaderConfig { terminal_oversample: 4, ..base.clone() };
    let (l0, l4) = (
        SequenceLoader::new(ds.clone(), os_cfg.clone()).unwrap(),
        SequenceLoader::new(ds.clone(), SequenceLoaderConfig { workers: 4, ..os_cfg }).unwrap(),
    );
    assert_eq!(l0.windows_per_epoch(), 13);
    let bs = collect_epoch(&l0, 1);
    assert_batches_bit_exact(&bs, &collect_epoch(&l4, 1), "terminal oversample");
    let (mut term, mut trunc) = (0, 0);
    for b in &bs {
        let [n, t, _, _, _] = b.shape;
        for bi in 0..n {
            match b.dones[bi * (t - 1) + (t - 2)] {
                1 => term += 1,
                2 => trunc += 1,
                _ => {}
            }
        }
    }
    assert_eq!((term, trunc), (4, 1));
    let bptt = SequenceLoaderConfig { rollout_len: 2, frame_stride: 2, ..base };
    assert_eq!(
        SequenceLoader::new(ds.clone(), SequenceLoaderConfig { terminal_oversample: 4, ..bptt.clone() })
            .unwrap()
            .windows_per_epoch(),
        SequenceLoader::new(ds, bptt).unwrap().windows_per_epoch() + 3
    );
}
