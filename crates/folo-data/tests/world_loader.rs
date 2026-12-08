use folo_data::world::{
    ActionSpace, DoneFlag, EpisodeTransitions, FlipActionMap, FrameNormalize, InMemoryEpisode,
    InMemoryWorldDataset, ResizeMode, SequenceAugmentConfig, SequenceBatch, SequenceLoader,
    SequenceLoaderConfig, StartPadding, WindowSampling,
};
use folo_data::{CacheMode, Image, Split};
use std::sync::Arc;

/// Builds a multi-episode dataset where episode `e` frame `t` has unique constant RGB `[e*40+10, t*20+5, 180-e*30]`
/// and distinct left/right stripe so horizontal flips and episode boundaries are unambiguously verifiable.
fn make_dataset(lengths: &[usize]) -> Arc<InMemoryWorldDataset> {
    let mut episodes = Vec::with_capacity(lengths.len());
    for (e, &n) in lengths.iter().enumerate() {
        let mut frames = Vec::with_capacity(n);
        for t in 0..n {
            let mut img = Image::new(24, 16, [(e * 40 + 10) as u8, (t * 20 + 5) as u8, (200 - e * 30) as u8]);
            // Distinct left stripe so horizontal flips change pixel x=0 vs x=23.
            img.fill_rect(0, 0, 6, 16, [250, (t * 15) as u8, (e * 50) as u8]);
            frames.push(img);
        }
        let actions_discrete: Vec<u32> = (0..n - 1).map(|t| ((e + t) % 3) as u32).collect();
        let rewards: Vec<f32> = (0..n - 1).map(|t| (e as f32) * 10.0 + t as f32).collect();
        let dones: Vec<DoneFlag> =
            (0..n - 1).map(|t| if t + 2 == n { DoneFlag::Terminated } else { DoneFlag::Running }).collect();
        episodes.push(InMemoryEpisode {
            id: format!("ep-{e:02}"),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete,
                actions_continuous: Vec::new(),
                rewards: Some(rewards),
                dones: Some(dones),
            },
            meta_json: None,
        });
    }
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
    for (bi, (ba, bb)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(ba.shape, bb.shape, "{ctx} batch {bi} shape");
        assert_eq!(ba.frames_u8, bb.frames_u8, "{ctx} batch {bi} frames_u8");
        assert_eq!(ba.frames.len(), bb.frames.len(), "{ctx} batch {bi} frames len");
        assert!(
            ba.frames.iter().zip(&bb.frames).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{ctx} batch {bi} f32 bit mismatch"
        );
        assert_eq!(ba.actions_discrete, bb.actions_discrete, "{ctx} batch {bi} discrete actions");
        assert_eq!(ba.actions_continuous.len(), bb.actions_continuous.len(), "{ctx} batch {bi} cont len");
        assert!(
            ba.actions_continuous.iter().zip(&bb.actions_continuous).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{ctx} batch {bi} continuous action bit mismatch"
        );
        assert_eq!(ba.rewards.len(), bb.rewards.len(), "{ctx} batch {bi} rewards len");
        assert!(
            ba.rewards.iter().zip(&bb.rewards).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{ctx} batch {bi} reward bit mismatch"
        );
        assert_eq!(ba.dones, bb.dones, "{ctx} batch {bi} dones");
        assert_eq!(ba.frame_mask, bb.frame_mask, "{ctx} batch {bi} frame_mask");
        assert_eq!(ba.step_mask, bb.step_mask, "{ctx} batch {bi} step_mask");
        assert_eq!(ba.meta, bb.meta, "{ctx} batch {bi} meta");
    }
}

#[test]
fn deterministic_bit_exact_across_worker_counts() {
    let ds = make_dataset(&[8, 6, 10, 7]);
    let aug = SequenceAugmentConfig {
        hsv: [0.05, 0.3, 0.3],
        flip_lr: 0.5,
        flip_action_map: Some(FlipActionMap::Discrete { perm: vec![0, 2, 1] }),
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
            frame_stride: 1,
            size: [24, 16],
            resize_mode: ResizeMode::Stretch,
            start_padding: StartPadding::RepeatFirst,
            sampling: WindowSampling::AllWindows,
            augment: Some(aug.clone()),
            u8_frames,
            normalize,
            workers: 0,
            shuffle: true,
            drop_last: false,
            seed: 12345,
            prefetch_batches: 2,
            terminal_oversample: 1,
            rare_class_oversample: 1,
            load_boxes: false,
            cache: CacheMode::None,
        };
        let ref_loader = SequenceLoader::new(ds.clone(), base_cfg.clone()).unwrap();
        let ref_batches = collect_epoch(&ref_loader, 2);
        assert!(!ref_batches.is_empty());

        for workers in 1..=16usize {
            let cfg = SequenceLoaderConfig { workers, ..base_cfg.clone() };
            let loader = SequenceLoader::new(ds.clone(), cfg).unwrap();
            let got = collect_epoch(&loader, 2);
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
    // Build a continuous-action dataset to test stride > 1 + padding, ContinuousNegate flip, CenterCrop, drop_last.
    let mut episodes = Vec::new();
    for e in 0..2usize {
        let n = 10usize;
        let frames: Vec<Image> = (0..n)
            .map(|t| {
                let mut img = Image::new(32, 16, [(e * 50 + 20) as u8, (t * 20) as u8, 120]);
                img.fill_rect(0, 0, 8, 16, [240, 10, 10]);
                img
            })
            .collect();
        let actions_continuous: Vec<f32> = (0..n - 1).flat_map(|t| [1.0 + t as f32 * 0.1, -0.5]).collect();
        let rewards: Vec<f32> = (0..n - 1).map(|t| (t + 1) as f32).collect();
        episodes.push(InMemoryEpisode {
            id: format!("c-{e}"),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete: Vec::new(),
                actions_continuous,
                rewards: Some(rewards),
                dones: None,
            },
            meta_json: None,
        });
    }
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
    let aug = SequenceAugmentConfig {
        hsv: [0.0, 0.0, 0.0],
        flip_lr: 1.0, // always flip
        flip_action_map: Some(FlipActionMap::ContinuousNegate { dims: vec![0] }),
    };
    let cfg = SequenceLoaderConfig {
        batch_size: 3,
        context_len: 3,
        rollout_len: 2,
        frame_stride: 2,
        size: [16, 16],
        resize_mode: ResizeMode::CenterCrop,
        start_padding: StartPadding::RepeatFirst,
        sampling: WindowSampling::AllWindows,
        augment: Some(aug),
        u8_frames: false,
        normalize: FrameNormalize::ZeroToOne,
        workers: 0,
        shuffle: false,
        drop_last: true,
        seed: 7,
        prefetch_batches: 2,
        terminal_oversample: 1,
        rare_class_oversample: 1,
        load_boxes: false,
        cache: CacheMode::None,
    };
    let loader0 = SequenceLoader::new(ds.clone(), cfg.clone()).unwrap();
    let loader4 = SequenceLoader::new(ds, SequenceLoaderConfig { workers: 4, ..cfg }).unwrap();
    let b0 = collect_epoch(&loader0, 0);
    let b4 = collect_epoch(&loader4, 0);
    assert_batches_bit_exact(&b0, &b4, "stride=2 padded continuous workers 0 vs 4");
    assert!(b0.iter().all(|b| b.len() == 3), "drop_last must drop incomplete trailing batch");
    // Window 0 has c_last=0, stride=2, context_len=3 => slots [-4, -2, 0, 2, 4] => 2 padded prefix slots!
    assert_eq!(&b0[0].frame_mask[0..5], &[0, 0, 1, 1, 1]);
    assert_eq!(&b0[0].step_mask[0..4], &[0, 0, 1, 1]);
    assert_eq!(b0[0].meta[0].start_frame, 0);
    // Window 1 has c_last=1, stride=2, context_len=3 => slots [-3, -1, 1, 3, 5] => start_frame == 1!
    assert_eq!(b0[0].meta[1].start_frame, 1);
    assert_eq!(b0[0].meta[1].padded_prefix, 2);
    // Flip negated dim 0 of continuous actions (positive steer -> negative) and kept dim 1 (-0.5).
    let step2_off = 2 * 2; // transition k=2 (from frame 0 to frame 2)
    assert!(b0[0].actions_continuous[step2_off] < 0.0);
    assert_eq!(b0[0].actions_continuous[step2_off + 1], -0.5);
    // Strided reward sums substeps [0..2) = 1.0 + 2.0 = 3.0.
    assert_eq!(b0[0].rewards[2], 3.0);
}

#[test]
fn start_padding_modes_and_masks() {
    let ds = make_dataset(&[6]);
    let t_len = 5usize; // C=3, K=2
    let plane = 24 * 16;

    // 1. StartPadding::None -> only unpadded windows (c_last in 2..=3 => 2 windows).
    let cfg_none = SequenceLoaderConfig {
        batch_size: 8,
        context_len: 3,
        rollout_len: 2,
        size: [24, 16],
        start_padding: StartPadding::None,
        shuffle: false,
        workers: 0,
        ..Default::default()
    };
    let loader_none = SequenceLoader::new(ds.clone(), cfg_none).unwrap();
    assert_eq!(loader_none.windows_per_epoch(), 2);
    let b_none = collect_epoch(&loader_none, 0).pop().unwrap();
    assert!(b_none.frame_mask.iter().all(|&m| m == 1));
    assert!(b_none.step_mask.iter().all(|&m| m == 1));
    assert_eq!(b_none.meta[0].padded_prefix, 0);
    assert_eq!(b_none.meta[0].start_frame, 0);

    // 2. StartPadding::RepeatFirst -> c_last in 0..=3 => 4 windows; window 0 has 2 padded slots matching frame 0.
    let cfg_rep = SequenceLoaderConfig {
        batch_size: 8,
        context_len: 3,
        rollout_len: 2,
        size: [24, 16],
        start_padding: StartPadding::RepeatFirst,
        u8_frames: true,
        shuffle: false,
        workers: 0,
        ..Default::default()
    };
    let loader_rep = SequenceLoader::new(ds.clone(), cfg_rep).unwrap();
    assert_eq!(loader_rep.windows_per_epoch(), 4);
    let b_rep = collect_epoch(&loader_rep, 0).pop().unwrap();
    assert_eq!(&b_rep.frame_mask[0..t_len], &[0, 0, 1, 1, 1]);
    assert_eq!(&b_rep.step_mask[0..t_len - 1], &[0, 0, 1, 1]);
    assert_eq!(b_rep.meta[0].padded_prefix, 2);
    let f0_slice = &b_rep.frames_u8[2 * 3 * plane..3 * 3 * plane];
    assert_eq!(&b_rep.frames_u8[0..3 * plane], f0_slice);
    assert_eq!(&b_rep.frames_u8[3 * plane..2 * 3 * plane], f0_slice);

    // 3. StartPadding::Zero -> padded prefix slots are strictly zeroed even with NegOneToOne!
    let cfg_zero = SequenceLoaderConfig {
        batch_size: 8,
        context_len: 3,
        rollout_len: 2,
        size: [24, 16],
        start_padding: StartPadding::Zero,
        normalize: FrameNormalize::NegOneToOne,
        shuffle: false,
        workers: 0,
        ..Default::default()
    };
    let loader_zero = SequenceLoader::new(ds.clone(), cfg_zero).unwrap();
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
    let loader = SequenceLoader::new(ds.clone(), cfg).unwrap();
    // Each 5-frame episode has 2 unpadded 4-frame windows => 6 total.
    assert_eq!(loader.windows_per_epoch(), 6);
    let plane = 24 * 16;
    for batch in loader.epoch(0) {
        let batch = batch.unwrap();
        for (bi, m) in batch.meta.iter().enumerate() {
            let expected_r = (m.episode_index * 40 + 10) as u8;
            for k in 0..4 {
                let off = (bi * 4 + k) * 3 * plane;
                // Pixel at x=12, y=8 is outside the left stripe and encodes episode index in R channel.
                let px_r = batch.frames_u8[off + 8 * 24 + 12];
                assert_eq!(px_r, expected_r, "window leaked pixels from another episode");
            }
            for s in 0..3 {
                let r = batch.rewards[bi * 3 + s];
                let expected_base = (m.episode_index as f32) * 10.0;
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
        size: [16, 16], // triggers resize so RamCache exercises resizing path
        resize_mode: ResizeMode::Letterbox,
        start_padding: StartPadding::RepeatFirst,
        sampling: WindowSampling::UniformEpisodes,
        workers: 2,
        shuffle: true,
        seed: 99,
        cache: CacheMode::None,
        ..Default::default()
    };
    let uncached = SequenceLoader::new(ds.clone(), base_cfg.clone()).unwrap();
    let cached =
        SequenceLoader::new(ds.clone(), SequenceLoaderConfig { cache: CacheMode::Ram, ..base_cfg }).unwrap();
    assert_eq!(cached.windows_per_epoch(), 4);
    let a = collect_epoch(&uncached, 1);
    let b = collect_epoch(&cached, 1);
    assert_batches_bit_exact(&a, &b, "RamCache vs None");

    // Early drop of a multi-worker iterator must stop and join all threads cleanly.
    let big_cfg = SequenceLoaderConfig {
        batch_size: 1,
        context_len: 2,
        rollout_len: 2,
        size: [24, 16],
        workers: 4,
        prefetch_batches: 2,
        ..Default::default()
    };
    let big = SequenceLoader::new(ds, big_cfg).unwrap();
    for _ in 0..3 {
        let mut it = big.epoch(0);
        let first = it.next().unwrap().unwrap();
        assert_eq!(first.len(), 1);
        drop(it);
    }
}

#[test]
fn terminal_oversample_repeats_only_terminated_and_is_worker_deterministic() {
    // Episode 0 (len 6 -> 5 transitions): terminates on last transition (`done[4] = Terminated`).
    // Episode 1 (len 6 -> 5 transitions): truncated on last transition (`done[4] = Truncated`) — must NOT be oversampled.
    let make_ep = |id: &str, last_done: DoneFlag| {
        let frames: Vec<Image> = (0..6).map(|t| Image::new(16, 16, [(t * 30) as u8, 50, 100])).collect();
        let mut dones = vec![DoneFlag::Running; 5];
        dones[4] = last_done;
        InMemoryEpisode {
            id: id.into(),
            frames,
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

    // terminal_oversample = 0 and oversized (> 64) must be rejected cleanly before allocation.
    for bad_os in [0usize, 65, usize::MAX] {
        let bad = SequenceLoader::new(
            ds.clone(),
            SequenceLoaderConfig { terminal_oversample: bad_os, ..Default::default() },
        );
        assert!(bad.is_err(), "terminal_oversample={bad_os} should be rejected");
    }

    let base = SequenceLoaderConfig {
        batch_size: 4,
        context_len: 3,
        rollout_len: 1,
        size: [16, 16],
        workers: 0,
        shuffle: true,
        seed: 77,
        terminal_oversample: 1,
        ..Default::default()
    };
    let l1 = SequenceLoader::new(ds.clone(), base.clone()).unwrap();
    assert_eq!(l1.windows_per_epoch(), 10);

    let os_cfg = SequenceLoaderConfig { terminal_oversample: 4, ..base.clone() };
    let l4_sync = SequenceLoader::new(ds.clone(), os_cfg.clone()).unwrap();
    let l4_par = SequenceLoader::new(ds.clone(), SequenceLoaderConfig { workers: 4, ..os_cfg }).unwrap();
    // Only the 1 Terminated window is repeated 4x (+3 extra windows -> 13 total); Truncated stays 1x.
    assert_eq!(l4_sync.windows_per_epoch(), 13);
    let b_sync = collect_epoch(&l4_sync, 1);
    let b_par = collect_epoch(&l4_par, 1);
    assert_batches_bit_exact(&b_sync, &b_par, "terminal_oversample=4 workers 0 vs 4");

    let mut term_count = 0usize;
    let mut trunc_count = 0usize;
    for batch in &b_sync {
        let [bs, t, _, _, _] = batch.shape;
        let steps = t - 1;
        for bi in 0..bs {
            match batch.dones[bi * steps + (steps - 1)] {
                1 => term_count += 1,
                2 => trunc_count += 1,
                _ => {}
            }
        }
    }
    assert_eq!(term_count, 4, "Terminated transition must appear exactly 4 times per epoch");
    assert_eq!(trunc_count, 1, "Truncated transition must not be oversampled");

    // BPTT / multi-step rollout (`rollout_len = 2`, `frame_stride = 2`): episode-final Terminated
    // transition falls inside rollout step 1 (`[c_last + stride, c_last + 2*stride)`) and must still
    // be oversampled deterministically!
    let bptt_base = SequenceLoaderConfig { rollout_len: 2, frame_stride: 2, terminal_oversample: 1, ..base };
    let bptt_1 = SequenceLoader::new(ds.clone(), bptt_base.clone()).unwrap();
    let bptt_4 =
        SequenceLoader::new(ds, SequenceLoaderConfig { terminal_oversample: 4, ..bptt_base }).unwrap();
    assert_eq!(
        bptt_4.windows_per_epoch(),
        bptt_1.windows_per_epoch() + 3,
        "rollout_len=2, frame_stride=2 must still oversample the episode-final Terminated window 4x"
    );
}
