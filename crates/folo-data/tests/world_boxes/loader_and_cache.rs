//! Regression tests for `SequenceLoader` per-frame dimensions, `WorldRamCache` parity,
//! `frame_stride > 1` + `StartPadding`, `CenterCrop`, sidecar validation, and duplicate episode ID rejection.

use folo_data::world::{
    ActionSpace, EpisodeTransitions, FrameBox, FrameCodec, InMemoryEpisode, InMemoryWorldDataset, PolicyKind,
    ResizeMode, SequenceLoader, SequenceLoaderConfig, StartPadding, WorldBoxSidecar, WorldDataset,
    WorldSynthConfig, open_world, save_world_boxes, write_world_synth,
};
use folo_data::{CacheMode, Image, ImageFormat, Result, Split, write_image};
use folo_test_support::TestDir;
use std::collections::BTreeMap;
use std::sync::Arc;

fn make_frame_with_white_rect(w: u32, h: u32, rect: [u32; 4]) -> Image {
    let mut data = vec![0u8; (w * h * 3) as usize];
    for y in rect[1]..rect[3].min(h) {
        for x in rect[0]..rect[2].min(w) {
            let off = ((y * w + x) * 3) as usize;
            data[off] = 255;
            data[off + 1] = 255;
            data[off + 2] = 255;
        }
    }
    Image { width: w, height: h, data }
}

#[test]
fn loose_episode_varying_frame_dims_resizes_boxes_per_frame_under_letterbox_cached_and_uncached() {
    let dir = TestDir::new("world-boxes-varying-dims");
    let ep_dir = dir.path().join("episodes/train/ep_mixed");
    let frames_dir = ep_dir.join("frames");
    std::fs::create_dir_all(&frames_dir).unwrap();

    // Frame 0: 64x64 with a centered object [16..48, 16..48] -> normalized (0.5, 0.5, 0.5, 0.5).
    // Frame 1: 128x64 with a left-side object [0..32, 16..48] -> normalized (0.125, 0.5, 0.25, 0.5).
    let f0 = make_frame_with_white_rect(64, 64, [16, 16, 48, 48]);
    let f1 = make_frame_with_white_rect(128, 64, [0, 16, 32, 48]);
    write_image(&f0, &frames_dir.join("000000.png"), ImageFormat::Png).unwrap();
    write_image(&f1, &frames_dir.join("000001.png"), ImageFormat::Png).unwrap();
    std::fs::write(ep_dir.join("steps.jsonl"), "{\"action\":0,\"reward\":0.0,\"done\":\"running\"}\n")
        .unwrap();

    let world_yaml = "\
format_version: 1
storage: frames
codec: png
fps: 15.0
resolution: [64, 64]
action_space:
  kind: discrete
  names: [noop]
has_rewards: true
has_dones: true
splits:
  train:
    - episodes/train
";
    std::fs::write(dir.path().join("world.yaml"), world_yaml).unwrap();

    let mut episodes = BTreeMap::new();
    episodes.insert(
        "ep_mixed".to_string(),
        vec![
            vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.5, h: 0.5 }],
            vec![FrameBox { class_id: 0, cx: 0.125, cy: 0.5, w: 0.25, h: 0.5 }],
        ],
    );
    let sidecar = WorldBoxSidecar { classes: vec!["obj".into()], episodes };
    save_world_boxes(dir.path(), "train", &sidecar).unwrap();

    let loaded = open_world(dir.path()).unwrap();
    for cache_mode in [CacheMode::None, CacheMode::Ram] {
        let loader = SequenceLoader::new(
            Arc::new(loaded.train.clone()),
            SequenceLoaderConfig {
                batch_size: 1,
                context_len: 1,
                rollout_len: 1,
                size: [128, 64],
                resize_mode: ResizeMode::Letterbox,
                start_padding: StartPadding::None,
                workers: 0,
                shuffle: false,
                load_boxes: true,
                cache: cache_mode,
                ..Default::default()
            },
        )
        .unwrap();
        let batch = loader.epoch(0).next().unwrap().unwrap();
        let fb = batch.frame_boxes.as_ref().unwrap();
        assert_eq!(fb.len(), 1);
        assert_eq!(fb[0].len(), 2);

        // Slot 0: 64x64 -> 128x64 Letterbox pads 32px left/right -> x in [0.25..0.75], so w halves from 0.5 to 0.25.
        let b0 = fb[0][0][0];
        assert!((b0.cx - 0.5).abs() < 1e-4, "cache={cache_mode:?} slot0: {b0:?}");
        assert!((b0.w - 0.25).abs() < 1e-4, "cache={cache_mode:?} slot0: {b0:?}");
        assert!((b0.cy - 0.5).abs() < 1e-4 && (b0.h - 0.5).abs() < 1e-4);

        // Slot 1: 128x64 -> 128x64 Letterbox is identity (NO horizontal padding!) -> cx stays 0.125, w stays 0.25!
        // (Buggy code assuming frame 0's 64x64 size would wrongly shift cx to 0.3125 and shrink w to 0.125.)
        let b1 = fb[0][1][0];
        assert!((b1.cx - 0.125).abs() < 1e-4, "cache={cache_mode:?} slot1 must use 128x64 dims, got {b1:?}");
        assert!((b1.w - 0.25).abs() < 1e-4, "cache={cache_mode:?} slot1 must preserve width, got {b1:?}");
        assert!((b1.cy - 0.5).abs() < 1e-4 && (b1.h - 0.5).abs() < 1e-4);

        // Verify slot 1's rendered pixels match the box location (white pixels at x=16, y=32, NOT padded grey).
        let plane = 128 * 64;
        let slot1_r = &batch.frames[3 * plane..4 * plane];
        assert!(slot1_r[32 * 128 + 16] > 0.9, "slot1 pixel inside box centre (16,32) must be white");
    }
}

#[test]
fn sequence_loader_stride_gt_1_padding_and_ram_cache_letterbox_centercrop_parity() {
    let dir = TestDir::new("world-boxes-stride-cache");
    let cfg = WorldSynthConfig {
        environment: "breakout".into(),
        episodes: 4,
        val_fraction: 0.25,
        resolution: [64, 64],
        max_steps: 14,
        codec: FrameCodec::RawRgb24,
        policy: PolicyKind::Expert,
        seed: 99,
        include_boxes: true,
        ..Default::default()
    };
    write_world_synth(&cfg, dir.path()).unwrap();
    let ds = open_world(dir.path()).unwrap();
    let train_sidecar = ds.train.load_boxes().unwrap().unwrap();

    // Test frame_stride = 2 with both StartPadding::RepeatFirst and StartPadding::Zero.
    for padding in [StartPadding::RepeatFirst, StartPadding::Zero] {
        let loader = SequenceLoader::new(
            Arc::new(ds.train.clone()),
            SequenceLoaderConfig {
                batch_size: 4,
                context_len: 3,
                rollout_len: 2,
                frame_stride: 2,
                size: [64, 64],
                start_padding: padding,
                workers: 0,
                shuffle: false,
                load_boxes: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mut saw_padded = false;
        for batch in loader.epoch(0) {
            let batch = batch.unwrap();
            let fb = batch.frame_boxes.as_ref().unwrap();
            let t_len = batch.shape[1];
            for (bi, meta) in batch.meta.iter().enumerate() {
                let ep_gt = &train_sidecar.episodes[&meta.episode_id];
                assert_eq!(meta.frame_stride, 2);
                if meta.padded_prefix > 0 {
                    saw_padded = true;
                }
                for slot in 0..meta.padded_prefix {
                    assert_eq!(batch.frame_mask[bi * t_len + slot], 0);
                    match padding {
                        StartPadding::RepeatFirst => assert_eq!(fb[bi][slot], ep_gt[0]),
                        StartPadding::Zero => assert!(fb[bi][slot].is_empty()),
                        StartPadding::None => unreachable!(),
                    }
                }
                for slot in meta.padded_prefix..t_len {
                    assert_eq!(batch.frame_mask[bi * t_len + slot], 1);
                    let fidx = meta.start_frame + (slot - meta.padded_prefix) * 2;
                    assert_eq!(fb[bi][slot], ep_gt[fidx]);
                }
            }
        }
        assert!(saw_padded, "expected start-padded windows under frame_stride=2 for {padding:?}");
    }

    // Verify exact bit-for-bit parity between CacheMode::None and CacheMode::Ram for both Letterbox and CenterCrop.
    for resize_mode in [ResizeMode::Letterbox, ResizeMode::CenterCrop] {
        let base = SequenceLoaderConfig {
            batch_size: 3,
            context_len: 2,
            rollout_len: 2,
            frame_stride: 2,
            size: [96, 64],
            resize_mode,
            start_padding: StartPadding::RepeatFirst,
            workers: 0,
            shuffle: false,
            load_boxes: true,
            cache: CacheMode::None,
            ..Default::default()
        };
        let uncached = SequenceLoader::new(Arc::new(ds.train.clone()), base.clone()).unwrap();
        let cached = SequenceLoader::new(
            Arc::new(ds.train.clone()),
            SequenceLoaderConfig { cache: CacheMode::Ram, ..base },
        )
        .unwrap();
        let b_uncached: Vec<_> = uncached.epoch(0).map(|b| b.unwrap()).collect();
        let b_cached: Vec<_> = cached.epoch(0).map(|b| b.unwrap()).collect();
        assert_eq!(b_uncached, b_cached, "RAM cache must match uncached bit-for-bit under {resize_mode:?}");
    }
}

struct CustomBoxedDataset {
    inner: InMemoryWorldDataset,
    sidecar: WorldBoxSidecar,
}

impl WorldDataset for CustomBoxedDataset {
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn split(&self) -> Split {
        self.inner.split()
    }
    fn action_space(&self) -> &ActionSpace {
        self.inner.action_space()
    }
    fn fps(&self) -> f32 {
        self.inner.fps()
    }
    fn resolution(&self) -> [u32; 2] {
        self.inner.resolution()
    }
    fn has_rewards(&self) -> bool {
        self.inner.has_rewards()
    }
    fn has_dones(&self) -> bool {
        self.inner.has_dones()
    }
    fn episode_len(&self, ep: usize) -> usize {
        self.inner.episode_len(ep)
    }
    fn episode_id(&self, ep: usize) -> &str {
        self.inner.episode_id(ep)
    }
    fn episode_resolution(&self, ep: usize) -> [u32; 2] {
        self.inner.episode_resolution(ep)
    }
    fn get_frame(&self, ep: usize, frame: usize) -> Result<Image> {
        self.inner.get_frame(ep, frame)
    }
    fn get_transitions(&self, ep: usize) -> Result<EpisodeTransitions> {
        self.inner.get_transitions(ep)
    }
    fn get_meta_json(&self, ep: usize) -> Result<Option<String>> {
        self.inner.get_meta_json(ep)
    }
    fn load_boxes(&self) -> Result<Option<WorldBoxSidecar>> {
        Ok(Some(self.sidecar.clone()))
    }
}

fn dummy_ep(id: &str) -> InMemoryEpisode {
    let img = Image { width: 16, height: 16, data: vec![0u8; 16 * 16 * 3] };
    InMemoryEpisode {
        id: id.into(),
        frames: vec![img.clone(), img],
        transitions: EpisodeTransitions {
            actions_discrete: vec![0],
            actions_continuous: Vec::new(),
            rewards: None,
            dones: None,
        },
        meta_json: None,
    }
}

#[test]
fn sequence_loader_validates_custom_sidecar_and_rejects_duplicate_episode_ids() {
    let base_inner = InMemoryWorldDataset {
        split: Split::Train,
        action_space: ActionSpace::Discrete { names: vec!["noop".into()] },
        fps: 15.0,
        resolution: [16, 16],
        has_rewards: false,
        has_dones: false,
        episodes: vec![dummy_ep("ep0")],
    };

    // Invalid sidecar returned from a custom WorldDataset::load_boxes() must be rejected by SequenceLoader::new.
    let mut bad_eps = BTreeMap::new();
    bad_eps.insert(
        "ep0".to_string(),
        vec![vec![FrameBox { class_id: 5, cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 }], vec![]],
    );
    let ds_bad = Arc::new(CustomBoxedDataset {
        inner: base_inner.clone(),
        sidecar: WorldBoxSidecar { classes: vec!["obj".into()], episodes: bad_eps },
    });
    let loader_cfg = SequenceLoaderConfig {
        batch_size: 1,
        context_len: 1,
        rollout_len: 1,
        size: [16, 16],
        workers: 0,
        load_boxes: true,
        ..Default::default()
    };
    let err = match SequenceLoader::new(ds_bad, loader_cfg.clone()) {
        Ok(_) => panic!("expected invalid sidecar to fail SequenceLoader::new"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("class_id 5 out of range"), "unexpected error: {err}");

    // Duplicate episode IDs in dataset must be rejected by SequenceLoader::new when load_boxes=true.
    let mut dup_inner = base_inner;
    dup_inner.episodes.push(dummy_ep("ep0"));
    let mut good_eps = BTreeMap::new();
    good_eps.insert("ep0".to_string(), vec![vec![], vec![]]);
    let ds_dup = Arc::new(CustomBoxedDataset {
        inner: dup_inner,
        sidecar: WorldBoxSidecar { classes: vec!["obj".into()], episodes: good_eps },
    });
    let dup_err = match SequenceLoader::new(ds_dup, loader_cfg) {
        Ok(_) => panic!("expected duplicate episode id to fail SequenceLoader::new"),
        Err(e) => e.to_string(),
    };
    assert!(dup_err.contains("duplicate episode id"), "unexpected error: {dup_err}");
}
