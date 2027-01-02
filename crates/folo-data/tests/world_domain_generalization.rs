//! Integration tests for world domain generalization: window-consistent sequence augmentation & box remapping,
//! deterministic per-reset procedural domain randomization, and multi-domain dataset mixing.

mod common;

use common::assert_f32_bits_eq;
use common::sequence::{assert_seq_workers_parity, collect_epoch, load_epoch, sequence_config};
use common::world::{
    box_sidecar, disc, discrete_episode, discrete_world_ds, fb, find_planar_color_bbox, write_loose_ep,
    write_loose_train_manifest,
};
use common::world_dataset::TestWorld;
use folo_data::world::{
    Action, DomainBalanceMode, DoneFlag, Environment, FlipActionMap, FrameNormalize, InMemoryWorldDataset,
    MultiWorldDataset, ProceduralBackdrop, ProceduralDomainRandConfig, ProceduralEntitySpec, ProceduralEnv,
    ProceduralEnvSpec, ProceduralMotion, ProceduralPlayerSpec, ProceduralRole, ProceduralShape,
    ProceduralTheme, ProceduralWall, SequenceAugmentConfig, SequenceLoader, SequenceLoaderConfig,
    StartPadding, WorldBoxSidecar, WorldDataset, merge_box_sidecars, open_world, save_world_boxes,
};
use folo_data::{CacheMode, Image, Split};
use folo_test_support::TestDir;
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;

fn multi(sources: Vec<Arc<dyn WorldDataset>>, mode: DomainBalanceMode) -> MultiWorldDataset {
    MultiWorldDataset::new(sources, mode).unwrap()
}

fn with_boxes(ds: Arc<InMemoryWorldDataset>, sidecar: WorldBoxSidecar) -> Arc<MultiWorldDataset> {
    Arc::new(multi(vec![ds], DomainBalanceMode::Concat).with_box_sidecars(&[sidecar]).unwrap())
}

fn box_loader(size: u32, batch_size: usize) -> SequenceLoaderConfig {
    SequenceLoaderConfig { load_boxes: true, ..sequence_config(batch_size, 2, 2, [size, size]) }
}

fn make_static_box_dataset(
    w: u32,
    h: u32,
    num_eps: usize,
    ep_len: usize,
) -> (Arc<InMemoryWorldDataset>, WorldBoxSidecar) {
    let (mut episodes, mut box_map) = (Vec::with_capacity(num_eps), BTreeMap::new());
    let (wf, hf) = (w as f32, h as f32);
    for e in 0..num_eps {
        let mut base = Image::new(w, h, [20, 40, 60]);
        base.fill_rect(
            (wf * 0.375) as i64,
            (hf * 0.375) as i64,
            (wf * 0.625) as i64,
            (hf * 0.625) as i64,
            [240, 30, 30],
        );
        base.fill_rect(0, 0, (wf * 0.0625).max(1.0) as i64, (hf * 0.0625).max(1.0) as i64, [30, 30, 240]);
        let id = format!("ep-{e:02}");
        box_map.insert(
            id.clone(),
            vec![vec![fb(0, 0.5, 0.5, 0.25, 0.25), fb(1, 0.03125, 0.03125, 0.0625, 0.0625)]; ep_len],
        );
        episodes.push(discrete_episode(
            id,
            vec![base; ep_len],
            (0..ep_len - 1).map(|t| (t % 5) as u32).collect(),
            Some(vec![0.5; ep_len - 1]),
            Some(vec![DoneFlag::Running; ep_len - 1]),
            None,
        ));
    }
    let ds = discrete_world_ds([w, h], &["stay", "up", "down", "left", "right"], true, true, episodes);
    (ds, WorldBoxSidecar { classes: vec!["center".into(), "corner".into()], episodes: box_map })
}

#[test]
fn sequence_augment_temporal_consistency_crop_box_alignment_and_ram_cache() {
    let (raw, sidecar) = make_static_box_dataset(64, 64, 2, 5);
    let wrapped = with_boxes(raw.clone(), sidecar);
    let aug = SequenceAugmentConfig {
        hsv: [0.04, 0.25, 0.25],
        flip_lr: 0.5,
        flip_action_map: Some(FlipActionMap::Discrete { perm: vec![0, 1, 2, 4, 3] }),
        brightness_contrast: [0.15, 0.2],
        color_temp: 0.15,
        gray_prob: 0.3,
        blur_prob: 0.4,
        noise_std: 0.03,
        crop_scale: [0.75, 0.95],
        translate_frac: 0.10,
    };
    let plane = 64 * 64;
    let base_cfg = SequenceLoaderConfig {
        augment: Some(aug),
        normalize: FrameNormalize::NegOneToOne,
        seed: 777,
        ..box_loader(64, 4)
    };
    let b0 = assert_seq_workers_parity(wrapped.clone(), base_cfg, &[4], 1, "workers");
    for batch in &b0 {
        let [bs, t_len, _, _, _] = batch.shape;
        let fb = batch.frame_boxes.as_ref().unwrap();
        for (bi, win) in fb.iter().enumerate().take(bs) {
            for k in 1..t_len {
                assert_eq!(&win[k], &win[0]);
                assert_f32_bits_eq(
                    &batch.frames[(bi * t_len + k) * 3 * plane..(bi * t_len + k + 1) * 3 * plane],
                    &batch.frames[(bi * t_len) * 3 * plane..(bi * t_len + 1) * 3 * plane],
                    "temporal",
                );
            }
        }
    }

    // Crop+translate aligns boxes tightly with transformed red pixels and drops clipped corner boxes.
    let geom_cfg = SequenceLoaderConfig {
        augment: Some(SequenceAugmentConfig {
            crop_scale: [0.75, 0.85],
            translate_frac: 0.12,
            ..Default::default()
        }),
        u8_frames: true,
        shuffle: false,
        seed: 2026,
        ..box_loader(64, 4)
    };
    let (mut verified, mut saw_drop) = (0usize, false);
    for batch in &load_epoch(wrapped, geom_cfg, 0) {
        let [bs, t_len, _, h, w] = batch.shape;
        for (bi, win) in batch.frame_boxes.as_ref().unwrap().iter().enumerate().take(bs) {
            saw_drop |= !win[0].iter().any(|b| b.class_id == 1);
            if let Some(rb) = win[0].iter().find(|b| b.class_id == 0) {
                let [x0, y0, x1, y1] =
                    find_planar_color_bbox(&batch.frames_u8, (bi * t_len) * 3 * plane, w, h, |r, g, b| {
                        r > 180 && g < 80 && b < 80
                    })
                    .unwrap();
                let (cx, cy, bw, bh) = (
                    (x0 + x1) as f32 / (2.0 * w as f32),
                    (y0 + y1) as f32 / (2.0 * h as f32),
                    (x1 - x0) as f32 / w as f32,
                    (y1 - y0) as f32 / h as f32,
                );
                assert!(
                    (rb.cx - cx).abs() < 0.04
                        && (rb.cy - cy).abs() < 0.04
                        && (rb.w - bw).abs() < 0.05
                        && (rb.h - bh).abs() < 0.05
                );
                verified += 1;
            }
        }
    }
    assert!(verified > 0 && saw_drop);

    // Source-res RAM cache decodes each frame once across cropped epochs.
    let (raw1, _) = make_static_box_dataset(64, 64, 1, 5);
    let counting = TestWorld::new(raw1, None);
    let cl = SequenceLoader::new(
        counting.clone(),
        SequenceLoaderConfig {
            cache: CacheMode::Ram,
            augment: Some(SequenceAugmentConfig { crop_scale: [0.7, 0.9], ..Default::default() }),
            u8_frames: true,
            seed: 123,
            ..sequence_config(2, 2, 2, [32, 32])
        },
    )
    .unwrap();
    let _ = (collect_epoch(&cl, 0), collect_epoch(&cl, 1));
    assert_eq!(counting.get_frame_calls.load(Ordering::Relaxed), 5);
}

#[test]
fn procedural_domain_rand_and_multi_world_dataset_mixing() {
    let dr_spec = ProceduralEnvSpec {
        player: ProceduralPlayerSpec { start_pos: [0.05, 0.5], radius: 0.055, ..Default::default() },
        walls: vec![ProceduralWall { x: 0.125, y: 0.0, w: 0.08, h: 1.0, solid: true, deadly: true }],
        entities: vec![ProceduralEntitySpec {
            class_name: "target".into(),
            role: ProceduralRole::Target,
            shape: ProceduralShape::Circle,
            color: [240, 200, 40],
            radius: 0.06,
            count: 2,
            respawn: true,
            motion: ProceduralMotion::Patrol,
            speed: 0.02,
            ..Default::default()
        }],
        domain_rand: Some(ProceduralDomainRandConfig {
            randomize_backdrop: true,
            bg_rgb_jitter: 40,
            accent_rgb_jitter: 40,
            wall_rgb_jitter: 40,
            entity_rgb_jitter: 40,
            lighting_gain: [0.7, 1.3],
            color_temp_shift: 0.15,
            wall_pos_jitter: 0.08,
            entity_scale_jitter: 0.30,
        }),
        ..Default::default()
    };
    let (mut env, mut dup) =
        (ProceduralEnv::new(dr_spec.clone()).unwrap(), ProceduralEnv::new(dr_spec).unwrap());
    let (mut backdrops, mut bgs, mut walls) = (HashSet::new(), HashSet::new(), HashSet::new());
    for seed in 0..10u64 {
        assert_eq!(
            (env.reset(seed).frame.data, env.render_boxes()),
            (dup.reset(seed).frame.data, dup.render_boxes())
        );
        assert_eq!(env.step(&Action::Discrete(0)).done, DoneFlag::Running);
        let a = env.active_spec();
        backdrops.insert(format!("{:?}", a.theme.style));
        bgs.insert(a.theme.background);
        walls.insert((a.walls[0].x.to_bits(), a.walls[0].y.to_bits()));
    }
    assert!(backdrops.len() >= 3 && bgs.len() >= 5 && walls.len() >= 5);

    // MultiWorldDataset EqualPerDomain balancing + sidecar merging + on-disk sidecar loading.
    let record_room = |name: &str, style: ProceduralBackdrop, eps: usize, seed_base: u64| {
        let spec = ProceduralEnvSpec {
            name: name.into(),
            resolution: [48, 48],
            theme: ProceduralTheme { style, ..Default::default() },
            ..Default::default()
        };
        let mut e = ProceduralEnv::new(spec.clone()).unwrap();
        let (classes, mut episodes, mut box_map) = (e.class_names().to_vec(), Vec::new(), BTreeMap::new());
        for ep in 0..eps {
            let (mut frames, mut eb) = (vec![e.reset(seed_base + ep as u64).frame], vec![e.render_boxes()]);
            let (mut acts, mut rews, mut dones) = (vec![], vec![], vec![]);
            for t in 0..4 {
                let a = ((ep + t) % 5) as u32;
                let o = e.step(&Action::Discrete(a));
                acts.push(a);
                rews.push(o.reward);
                dones.push(o.done);
                frames.push(o.frame);
                eb.push(e.render_boxes());
            }
            let id = format!("ep-{ep:02}");
            box_map.insert(id.clone(), eb);
            episodes.push(discrete_episode(id, frames, acts, Some(rews), Some(dones), None));
        }
        (
            Arc::new(InMemoryWorldDataset {
                split: Split::Train,
                action_space: spec.action_space,
                fps: spec.fps,
                resolution: spec.resolution,
                has_rewards: true,
                has_dones: true,
                episodes,
            }),
            WorldBoxSidecar { classes, episodes: box_map },
        )
    };
    let (r0, b0) = record_room("grid", ProceduralBackdrop::Grid, 1, 100);
    let (r1, b1) = record_room("arena", ProceduralBackdrop::Arena, 3, 200);
    let merged = merge_box_sidecars(&[b0.clone(), b1.clone()]).unwrap();
    assert!(
        merged.episodes.len() == 4
            && merged.episodes.contains_key("0:ep-00")
            && merged.episodes.contains_key("1:ep-00")
    );

    let balanced = Arc::new(
        multi(vec![r0.clone() as Arc<dyn WorldDataset>, r1.clone()], DomainBalanceMode::EqualPerDomain)
            .with_box_sidecars(&[b0, b1])
            .unwrap(),
    );
    assert_eq!((balanced.len(), balanced.domain_count(), balanced.episode_id(2)), (6, 2, "0#2:ep-00"));
    let cfg = SequenceLoaderConfig {
        start_padding: StartPadding::RepeatFirst,
        augment: Some(SequenceAugmentConfig::domain_generalization()),
        seed: 42,
        ..box_loader(48, 4)
    };
    let batches = assert_seq_workers_parity(balanced, cfg, &[2], 0, "multi-world");
    let seen: HashSet<_> = batches
        .iter()
        .flat_map(|b| b.meta.iter().map(|m| m.episode_id.split([':', '#']).next().unwrap().to_string()))
        .collect();
    assert_eq!(seen.len(), 2);

    assert!(MultiWorldDataset::new(vec![], DomainBalanceMode::Concat).is_err());
    let mut bad_r = (*r0).clone();
    bad_r.action_space = disc(&["a", "b"]);
    assert!(MultiWorldDataset::new(vec![r0, Arc::new(bad_r)], DomainBalanceMode::Concat).is_err());

    let (da, db) = (TestDir::new("mw-a"), TestDir::new("mw-b"));
    for (root, rgb) in [(da.path(), [10, 20, 30]), (db.path(), [200, 100, 50])] {
        write_loose_ep(
            &root.join("train/ep0"),
            &vec![Some(Image::new(32, 32, rgb)); 4],
            "{\"action\":0,\"reward\":0.0,\"done\":\"running\"}\n{\"action\":1,\"reward\":1.0,\"done\":\"running\"}\n{\"action\":0,\"reward\":0.0,\"done\":\"terminated\"}\n",
            None,
        );
        write_loose_train_manifest(root, [32, 32], &["stay", "go"], true, "train");
        save_world_boxes(
            root,
            "train",
            &box_sidecar(&["actor"], [("ep0", vec![vec![fb(0, 0.5, 0.5, 0.2, 0.2)]; 4])]),
        )
        .unwrap();
    }
    let disk_m = Arc::new(multi(
        vec![
            Arc::new(open_world(da.path()).unwrap().train) as Arc<dyn WorldDataset>,
            Arc::new(open_world(db.path()).unwrap().train),
        ],
        DomainBalanceMode::EqualPerDomain,
    ));
    let loaded = disk_m.load_boxes().unwrap().unwrap();
    assert!(
        loaded.classes == ["actor"]
            && loaded.episodes.contains_key("0:ep0")
            && loaded.episodes.contains_key("1:ep0")
    );
    assert!(load_epoch(disk_m, box_loader(32, 2), 0)[0].frame_boxes.is_some());
}
