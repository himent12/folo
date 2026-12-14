//! Integration tests for domain generalization at the world data & simulation layer:
//! - Window-consistent photometric, sensor & crop/translate sequence augmentation + exact `FrameBox` remapping
//! - Deterministic per-reset procedural domain randomization (`ProceduralDomainRandConfig`)
//! - Multi-domain dataset mixing (`MultiWorldDataset`, `DomainBalanceMode`, `merge_box_sidecars`)

use folo_data::world::{
    Action, ActionSpace, DomainBalanceMode, DoneFlag, Environment, EpisodeTransitions, FlipActionMap,
    FrameBox, FrameCodec, FrameNormalize, InMemoryEpisode, InMemoryWorldDataset, MultiWorldDataset,
    ProceduralBackdrop, ProceduralDomainRandConfig, ProceduralEntitySpec, ProceduralEnv, ProceduralEnvSpec,
    ProceduralMotion, ProceduralRole, ProceduralShape, ProceduralTheme, ProceduralWall, ResizeMode,
    SequenceAugmentConfig, SequenceBatch, SequenceLoader, SequenceLoaderConfig, StartPadding,
    WorldBoxSidecar, WorldDataset, WorldManifest, WorldSplits, WorldStorage, merge_box_sidecars, open_world,
    save_world_boxes,
};
use folo_data::{CacheMode, Image, ImageFormat, Split, write_image};
use folo_test_support::TestDir;
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

fn collect_epoch(loader: &SequenceLoader, epoch: u32) -> Vec<SequenceBatch> {
    loader.epoch(epoch).map(|b| b.unwrap()).collect()
}

fn assert_batches_bit_exact(a: &[SequenceBatch], b: &[SequenceBatch], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: batch count");
    for (bi, (ba, bb)) in a.iter().zip(b).enumerate() {
        assert_eq!(ba.shape, bb.shape, "{ctx} batch {bi} shape");
        assert_eq!(ba.frames_u8, bb.frames_u8, "{ctx} batch {bi} frames_u8");
        assert_eq!(ba.frames.len(), bb.frames.len(), "{ctx} batch {bi} frames len");
        assert!(
            ba.frames.iter().zip(&bb.frames).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{ctx} batch {bi} frames f32 bit mismatch"
        );
        assert_eq!(ba.actions_discrete, bb.actions_discrete, "{ctx} batch {bi} actions_discrete");
        assert_eq!(ba.meta, bb.meta, "{ctx} batch {bi} meta");
        assert_eq!(ba.frame_boxes, bb.frame_boxes, "{ctx} batch {bi} frame_boxes");
    }
}

/// Builds a deterministic dataset where each episode has identical frames across time so temporal
/// consistency across all `T` window slots is directly verifiable, paired with known colored marker boxes.
fn make_static_box_dataset(
    w: u32,
    h: u32,
    num_eps: usize,
    ep_len: usize,
) -> (Arc<InMemoryWorldDataset>, WorldBoxSidecar) {
    let mut episodes = Vec::with_capacity(num_eps);
    let mut box_map = BTreeMap::new();
    for e in 0..num_eps {
        let mut base = Image::new(w, h, [20, 40, 60]);
        // Bright red target box in the center: [0.375..0.625] x [0.375..0.625]
        let x0 = (w as f32 * 0.375) as i64;
        let y0 = (h as f32 * 0.375) as i64;
        let x1 = (w as f32 * 0.625) as i64;
        let y1 = (h as f32 * 0.625) as i64;
        base.fill_rect(x0, y0, x1, y1, [240, 30, 30]);
        // Small blue corner box near top-left: [0.0..0.0625] x [0.0..0.0625] (4x4 px on 64x64)
        let bx1 = (w as f32 * 0.0625).max(1.0) as i64;
        let by1 = (h as f32 * 0.0625).max(1.0) as i64;
        base.fill_rect(0, 0, bx1, by1, [30, 30, 240]);

        let frame_boxes = vec![
            FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.25, h: 0.25 },
            FrameBox { class_id: 1, cx: 0.03125, cy: 0.03125, w: 0.0625, h: 0.0625 },
        ];
        let id = format!("ep-{e:02}");
        box_map.insert(id.clone(), vec![frame_boxes; ep_len]);
        episodes.push(InMemoryEpisode {
            id,
            frames: vec![base; ep_len],
            transitions: EpisodeTransitions {
                actions_discrete: (0..ep_len - 1).map(|t| (t % 5) as u32).collect(),
                actions_continuous: Vec::new(),
                rewards: Some(vec![0.5; ep_len - 1]),
                dones: Some(vec![DoneFlag::Running; ep_len - 1]),
            },
            meta_json: None,
        });
    }
    let ds = Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: ActionSpace::Discrete {
            names: ["stay", "up", "down", "left", "right"].map(Into::into).to_vec(),
        },
        fps: 15.0,
        resolution: [w, h],
        has_rewards: true,
        has_dones: true,
        episodes,
    });
    let sidecar = WorldBoxSidecar { classes: vec!["center".into(), "corner".into()], episodes: box_map };
    (ds, sidecar)
}

#[test]
fn sequence_augment_config_validation_serde_and_preset() {
    let space = ActionSpace::Discrete { names: ["stay", "left", "right"].map(Into::into).to_vec() };

    // Legacy JSON without new fields deserializes to exact default (all no-ops, crop_scale=[1,1]).
    let legacy: SequenceAugmentConfig = serde_json::from_str(r#"{"hsv":[0.01,0.02,0.03]}"#).unwrap();
    assert_eq!(legacy.brightness_contrast, [0.0, 0.0]);
    assert_eq!(legacy.color_temp, 0.0);
    assert_eq!(legacy.gray_prob, 0.0);
    assert_eq!(legacy.blur_prob, 0.0);
    assert_eq!(legacy.noise_std, 0.0);
    assert_eq!(legacy.crop_scale, [1.0, 1.0]);
    assert_eq!(legacy.translate_frac, 0.0);
    legacy.validate(&space).unwrap();

    // Preset validates without requiring flip_action_map on any action space.
    let preset = SequenceAugmentConfig::domain_generalization();
    assert!(preset.is_active());
    assert!(preset.has_pixel_augment());
    assert_eq!(preset.flip_lr, 0.0);
    assert!(preset.flip_action_map.is_none());
    preset.validate(&space).unwrap();
    preset
        .validate(&ActionSpace::Continuous {
            dim: 2,
            names: vec!["x".into(), "y".into()],
            low: vec![-1.0, -1.0],
            high: vec![1.0, 1.0],
        })
        .unwrap();

    // Invalid parameter ranges fail validation cleanly.
    for bad in [
        SequenceAugmentConfig { brightness_contrast: [-0.1, 0.0], ..Default::default() },
        SequenceAugmentConfig { brightness_contrast: [0.0, 1.5], ..Default::default() },
        SequenceAugmentConfig { color_temp: -0.01, ..Default::default() },
        SequenceAugmentConfig { color_temp: 1.1, ..Default::default() },
        SequenceAugmentConfig { gray_prob: 1.5, ..Default::default() },
        SequenceAugmentConfig { blur_prob: -0.2, ..Default::default() },
        SequenceAugmentConfig { noise_std: f32::NAN, ..Default::default() },
        SequenceAugmentConfig { crop_scale: [0.0, 1.0], ..Default::default() },
        SequenceAugmentConfig { crop_scale: [0.9, 0.8], ..Default::default() },
        SequenceAugmentConfig { crop_scale: [0.5, 1.1], ..Default::default() },
        SequenceAugmentConfig { translate_frac: -0.1, ..Default::default() },
        SequenceAugmentConfig { translate_frac: 1.0, ..Default::default() },
    ] {
        assert!(bad.validate(&space).is_err(), "expected invalid config error for {bad:?}");
    }
}

#[test]
fn sequence_augment_temporal_consistency_workers_determinism_and_ram_cache_parity() {
    let (ds, sidecar) = make_static_box_dataset(64, 64, 3, 6);
    let wrapped = Arc::new(
        MultiWorldDataset::new(vec![ds], DomainBalanceMode::Concat)
            .unwrap()
            .with_box_sidecars(&[sidecar])
            .unwrap(),
    );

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

    for (u8_frames, normalize) in [
        (true, FrameNormalize::ZeroToOne),
        (false, FrameNormalize::ZeroToOne),
        (false, FrameNormalize::NegOneToOne),
    ] {
        let base_cfg = SequenceLoaderConfig {
            batch_size: 4,
            context_len: 2,
            rollout_len: 2,
            size: [64, 64],
            augment: Some(aug.clone()),
            u8_frames,
            normalize,
            load_boxes: true,
            workers: 0,
            seed: 777,
            ..Default::default()
        };
        let b0 = collect_epoch(&SequenceLoader::new(wrapped.clone(), base_cfg.clone()).unwrap(), 1);
        let b4 = collect_epoch(
            &SequenceLoader::new(wrapped.clone(), SequenceLoaderConfig { workers: 4, ..base_cfg.clone() })
                .unwrap(),
            1,
        );
        let b_ram = collect_epoch(
            &SequenceLoader::new(
                wrapped.clone(),
                SequenceLoaderConfig { workers: 4, cache: CacheMode::Ram, ..base_cfg.clone() },
            )
            .unwrap(),
            1,
        );
        assert_batches_bit_exact(&b0, &b4, &format!("workers 0 vs 4 u8={u8_frames} {normalize:?}"));
        assert_batches_bit_exact(&b0, &b_ram, &format!("ram cache parity u8={u8_frames} {normalize:?}"));

        // Temporal consistency across all T slots: since source frames are identical in each episode,
        // every slot k in 0..T of a window must be bit-identical in both pixels and FrameBoxes!
        let plane = 64 * 64 * 3;
        for batch in &b0 {
            let [bs, t_len, _, _, _] = batch.shape;
            let fb = batch.frame_boxes.as_ref().unwrap();
            for bi in 0..bs {
                let b_slot0 = &fb[bi][0];
                for k in 1..t_len {
                    assert_eq!(&fb[bi][k], b_slot0, "FrameBoxes drifted across slots in window");
                    if u8_frames {
                        let s0 = &batch.frames_u8[(bi * t_len) * plane..(bi * t_len + 1) * plane];
                        let sk = &batch.frames_u8[(bi * t_len + k) * plane..(bi * t_len + k + 1) * plane];
                        assert_eq!(sk, s0, "u8 pixels drifted across slots in window");
                    } else {
                        let s0 = &batch.frames[(bi * t_len) * plane..(bi * t_len + 1) * plane];
                        let sk = &batch.frames[(bi * t_len + k) * plane..(bi * t_len + k + 1) * plane];
                        assert!(
                            sk.iter().zip(s0).all(|(x, y)| x.to_bits() == y.to_bits()),
                            "f32 pixels drifted across slots in window"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn sequence_augment_grayscale_blur_crop_and_translate_box_alignment() {
    let (ds, sidecar) = make_static_box_dataset(64, 64, 2, 5);
    let wrapped = Arc::new(
        MultiWorldDataset::new(vec![ds], DomainBalanceMode::Concat)
            .unwrap()
            .with_box_sidecars(&[sidecar])
            .unwrap(),
    );

    // 1. Grayscale produces R == G == B on every pixel.
    let gray_cfg = SequenceLoaderConfig {
        batch_size: 2,
        context_len: 2,
        rollout_len: 2,
        size: [64, 64],
        augment: Some(SequenceAugmentConfig { gray_prob: 1.0, ..Default::default() }),
        u8_frames: true,
        workers: 0,
        shuffle: false,
        ..Default::default()
    };
    let gb = collect_epoch(&SequenceLoader::new(wrapped.clone(), gray_cfg).unwrap(), 0);
    let plane = 64 * 64;
    let frame0 = &gb[0].frames_u8[..3 * plane];
    assert_eq!(&frame0[..plane], &frame0[plane..2 * plane]);
    assert_eq!(&frame0[plane..2 * plane], &frame0[2 * plane..3 * plane]);

    // 2. Crop + translate keeps transformed box tightly aligned with transformed red target pixels.
    let geom_cfg = SequenceLoaderConfig {
        batch_size: 4,
        context_len: 2,
        rollout_len: 2,
        size: [64, 64],
        augment: Some(SequenceAugmentConfig {
            crop_scale: [0.75, 0.85],
            translate_frac: 0.12,
            ..Default::default()
        }),
        u8_frames: true,
        load_boxes: true,
        workers: 0,
        shuffle: false,
        seed: 2026,
        ..Default::default()
    };
    let batches = collect_epoch(&SequenceLoader::new(wrapped.clone(), geom_cfg).unwrap(), 0);
    let mut verified_center_boxes = 0usize;
    let mut saw_corner_dropped = false;
    for batch in &batches {
        let [bs, t_len, _, h, w] = batch.shape;
        let fb = batch.frame_boxes.as_ref().unwrap();
        for (bi, win_boxes) in fb.iter().enumerate().take(bs) {
            let boxes = &win_boxes[0];
            if !boxes.iter().any(|b| b.class_id == 1) {
                saw_corner_dropped = true;
            }
            // Every surviving box must have >= 2 px side and lie inside [0, 1].
            for b in boxes {
                assert!(b.w * w as f32 >= 2.0 - 1e-3 && b.h * h as f32 >= 2.0 - 1e-3, "box too small: {b:?}");
                assert!(b.cx - b.w * 0.5 >= -1e-4 && b.cx + b.w * 0.5 <= 1.0 + 1e-4);
                assert!(b.cy - b.h * 0.5 >= -1e-4 && b.cy + b.h * 0.5 <= 1.0 + 1e-4);
            }
            if let Some(red_box) = boxes.iter().find(|b| b.class_id == 0) {
                // Find the bounding box of bright-red pixels (R > 180, G < 80, B < 80) in slot 0.
                let off = (bi * t_len) * 3 * plane;
                let (r_ch, g_ch, b_ch) = (
                    &batch.frames_u8[off..off + plane],
                    &batch.frames_u8[off + plane..off + 2 * plane],
                    &batch.frames_u8[off + 2 * plane..off + 3 * plane],
                );
                let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0usize, 0usize);
                for y in 0..h {
                    for x in 0..w {
                        let i = y * w + x;
                        if r_ch[i] > 180 && g_ch[i] < 80 && b_ch[i] < 80 {
                            min_x = min_x.min(x);
                            min_y = min_y.min(y);
                            max_x = max_x.max(x + 1);
                            max_y = max_y.max(y + 1);
                        }
                    }
                }
                assert!(max_x > min_x && max_y > min_y, "expected visible red target pixels");
                let px_cx = (min_x + max_x) as f32 * 0.5 / w as f32;
                let px_cy = (min_y + max_y) as f32 * 0.5 / h as f32;
                let px_w = (max_x - min_x) as f32 / w as f32;
                let px_h = (max_y - min_y) as f32 / h as f32;
                assert!(
                    (red_box.cx - px_cx).abs() < 0.04 && (red_box.cy - px_cy).abs() < 0.04,
                    "center mismatch: box={red_box:?} pixels=({px_cx}, {px_cy}, {px_w}, {px_h})"
                );
                assert!(
                    (red_box.w - px_w).abs() < 0.05 && (red_box.h - px_h).abs() < 0.05,
                    "size mismatch: box={red_box:?} pixels=({px_cx}, {px_cy}, {px_w}, {px_h})"
                );
                verified_center_boxes += 1;
            }
        }
    }
    assert!(verified_center_boxes > 0, "must verify center box alignment");
    assert!(saw_corner_dropped, "corner box should be dropped on at least one crop/translate window");

    // 3. RAM cache parity when orig_size != target_size and crop_scale is active.
    let resized_crop_cfg = SequenceLoaderConfig {
        batch_size: 2,
        context_len: 2,
        rollout_len: 2,
        size: [32, 32],
        resize_mode: ResizeMode::Letterbox,
        augment: Some(SequenceAugmentConfig { crop_scale: [0.7, 0.9], ..Default::default() }),
        u8_frames: true,
        load_boxes: true,
        workers: 0,
        seed: 55,
        ..Default::default()
    };
    let uncached = collect_epoch(&SequenceLoader::new(wrapped.clone(), resized_crop_cfg.clone()).unwrap(), 0);
    let cached = collect_epoch(
        &SequenceLoader::new(wrapped, SequenceLoaderConfig { cache: CacheMode::Ram, ..resized_crop_cfg })
            .unwrap(),
        0,
    );
    assert_batches_bit_exact(&uncached, &cached, "crop before resize RAM cache parity");
}

#[test]
fn procedural_domain_rand_diversity_determinism_and_none_bit_identity() {
    let base_spec = ProceduralEnvSpec {
        walls: vec![
            ProceduralWall { x: 0.12, y: 0.15, w: 0.15, h: 0.12, solid: true, deadly: false },
            ProceduralWall { x: 0.72, y: 0.65, w: 0.14, h: 0.16, solid: true, deadly: true },
        ],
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
        ..Default::default()
    };

    // 1. domain_rand: None stays bit-identical across runs and serde omission.
    let json_none = serde_json::to_string(&base_spec).unwrap();
    assert!(!json_none.contains("domain_rand"), "None domain_rand should be skipped in JSON");
    let mut env_none_a = ProceduralEnv::new(base_spec.clone()).unwrap();
    let mut env_none_b = ProceduralEnv::new(serde_json::from_str(&json_none).unwrap()).unwrap();
    assert_eq!(env_none_a.reset(99).frame.data, env_none_b.reset(99).frame.data);
    for a in [1u32, 4, 2, 3, 0] {
        assert_eq!(
            env_none_a.step(&Action::Discrete(a)).frame.data,
            env_none_b.step(&Action::Discrete(a)).frame.data
        );
    }

    // 2. domain_rand: Some(...) validates, serializes, diversifies across seeds, and stays deterministic per seed.
    let mut dr_spec = base_spec.clone();
    dr_spec.domain_rand = Some(ProceduralDomainRandConfig {
        randomize_backdrop: true,
        bg_rgb_jitter: 40,
        accent_rgb_jitter: 40,
        wall_rgb_jitter: 40,
        entity_rgb_jitter: 40,
        lighting_gain: [0.7, 1.3],
        color_temp_shift: 0.15,
        wall_pos_jitter: 0.08,
        entity_scale_jitter: 0.30,
    });
    let roundtrip: ProceduralEnvSpec =
        serde_json::from_str(&serde_json::to_string(&dr_spec).unwrap()).unwrap();
    assert_eq!(roundtrip, dr_spec);

    let mut env = ProceduralEnv::new(dr_spec.clone()).unwrap();
    let mut env_dup = ProceduralEnv::new(dr_spec.clone()).unwrap();
    let mut backdrops = HashSet::new();
    let mut bg_colors = HashSet::new();
    let mut wall_positions = HashSet::new();
    let mut entity_radii = HashSet::new();

    for seed in 0..16u64 {
        let out_a = env.reset(seed);
        let out_b = env_dup.reset(seed);
        assert_eq!(out_a.frame.data, out_b.frame.data, "seed {seed} must be deterministic");
        assert_eq!(env.render_boxes(), env_dup.render_boxes(), "seed {seed} boxes must be deterministic");

        let active = env.active_spec();
        backdrops.insert(format!("{:?}", active.theme.style));
        bg_colors.insert(active.theme.background);
        wall_positions.insert((active.walls[0].x.to_bits(), active.walls[0].y.to_bits()));
        entity_radii.insert(active.entities[0].radius.to_bits());

        // Jittered entity radii must stay strictly within valid bounds and match render_boxes().
        assert!((0.02..=0.20).contains(&active.player.radius));
        assert!((0.015..=0.20).contains(&active.entities[0].radius));
        let boxes = env.render_boxes();
        let res = active.resolution[0] as f32;
        let expected_player_w = (2.0 * (active.player.radius * res).max(2.0)) / res;
        let player_box = boxes.iter().find(|b| b.class_id == 0).unwrap();
        assert!(
            (player_box.w - expected_player_w).abs() < 0.03,
            "player box width {} != expected {expected_player_w} for randomized radius {}",
            player_box.w,
            active.player.radius
        );

        // Smoke test every seed including steps & render_boxes verification.
        env.smoke_test(seed, 15).unwrap();
    }

    assert!(backdrops.len() >= 3, "expected diverse randomized backdrops, got {backdrops:?}");
    assert!(bg_colors.len() >= 8, "expected diverse randomized background palettes");
    assert!(wall_positions.len() >= 8, "expected diverse randomized wall positions");
    assert!(entity_radii.len() >= 8, "expected diverse randomized entity scales");

    // 3. Invalid domain_rand configs are rejected.
    for bad_dr in [
        ProceduralDomainRandConfig { lighting_gain: [0.0, 1.0], ..Default::default() },
        ProceduralDomainRandConfig { lighting_gain: [1.5, 1.0], ..Default::default() },
        ProceduralDomainRandConfig { color_temp_shift: 1.5, ..Default::default() },
        ProceduralDomainRandConfig { wall_pos_jitter: -0.1, ..Default::default() },
        ProceduralDomainRandConfig { entity_scale_jitter: 0.95, ..Default::default() },
    ] {
        let mut s = base_spec.clone();
        s.domain_rand = Some(bad_dr);
        assert!(s.validate().is_err());
    }
}

fn record_procedural_room(
    room_name: &str,
    theme: ProceduralTheme,
    num_episodes: usize,
    steps_per_ep: usize,
    seed_base: u64,
) -> (Arc<InMemoryWorldDataset>, WorldBoxSidecar) {
    let spec =
        ProceduralEnvSpec { name: room_name.into(), resolution: [48, 48], theme, ..Default::default() };
    let mut env = ProceduralEnv::new(spec.clone()).unwrap();
    let classes = env.class_names().to_vec();

    let mut episodes = Vec::with_capacity(num_episodes);
    let mut box_map = BTreeMap::new();
    for ep in 0..num_episodes {
        let out0 = env.reset(seed_base + ep as u64);
        let mut frames = Vec::with_capacity(steps_per_ep + 1);
        let mut ep_boxes = Vec::with_capacity(steps_per_ep + 1);
        let mut actions_discrete = Vec::with_capacity(steps_per_ep);
        let mut rewards = Vec::with_capacity(steps_per_ep);
        let mut dones = Vec::with_capacity(steps_per_ep);
        frames.push(out0.frame);
        ep_boxes.push(env.render_boxes());
        for t in 0..steps_per_ep {
            let act = ((ep + t) % 5) as u32;
            let out = env.step(&Action::Discrete(act));
            actions_discrete.push(act);
            rewards.push(out.reward);
            dones.push(out.done);
            frames.push(out.frame);
            ep_boxes.push(env.render_boxes());
        }
        // Deliberately reuse identical episode IDs ("ep-00", "ep-01", ...) across all 3 rooms
        // to verify collision-free namespacing in MultiWorldDataset and merge_box_sidecars.
        let id = format!("ep-{ep:02}");
        box_map.insert(id.clone(), ep_boxes);
        episodes.push(InMemoryEpisode {
            id,
            frames,
            transitions: EpisodeTransitions {
                actions_discrete,
                actions_continuous: Vec::new(),
                rewards: Some(rewards),
                dones: Some(dones),
            },
            meta_json: Some(format!(r#"{{"room":"{room_name}"}}"#)),
        });
    }
    let ds = Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: spec.action_space,
        fps: spec.fps,
        resolution: spec.resolution,
        has_rewards: true,
        has_dones: true,
        episodes,
    });
    (ds, WorldBoxSidecar { classes, episodes: box_map })
}

#[test]
fn multi_world_dataset_merges_three_procedural_rooms_equal_per_domain_with_boxes_and_loader() {
    let (r0, b0) = record_procedural_room(
        "grid_room",
        ProceduralTheme {
            background: [20, 30, 50],
            accent: [80, 120, 200],
            wall_color: [100, 100, 120],
            style: ProceduralBackdrop::Grid,
        },
        1,
        5,
        100,
    );
    let (r1, b1) = record_procedural_room(
        "arena_room",
        ProceduralTheme {
            background: [45, 25, 25],
            accent: [180, 90, 70],
            wall_color: [140, 110, 90],
            style: ProceduralBackdrop::Arena,
        },
        3,
        5,
        200,
    );
    let (r2, b2) = record_procedural_room(
        "space_room",
        ProceduralTheme {
            background: [12, 18, 28],
            accent: [60, 200, 150],
            wall_color: [90, 120, 110],
            style: ProceduralBackdrop::Space,
        },
        2,
        5,
        300,
    );

    // 1. Standalone merge_box_sidecars namespaces episode IDs without collisions.
    let standalone = merge_box_sidecars(&[b0.clone(), b1.clone(), b2.clone()]).unwrap();
    assert_eq!(standalone.classes, b0.classes);
    assert_eq!(standalone.episodes.len(), 1 + 3 + 2);
    assert!(standalone.episodes.contains_key("0:ep-00"));
    assert!(standalone.episodes.contains_key("1:ep-00"));
    assert!(standalone.episodes.contains_key("2:ep-00"));

    // 2. Concat mode preserves exact counts and namespaced IDs.
    let concat = MultiWorldDataset::new(
        vec![r0.clone() as Arc<dyn WorldDataset>, r1.clone(), r2.clone()],
        DomainBalanceMode::Concat,
    )
    .unwrap();
    assert_eq!(concat.len(), 6);
    assert_eq!(concat.episode_id(0), "0:ep-00");
    assert_eq!(concat.episode_id(1), "1:ep-00");
    assert_eq!(concat.episode_id(4), "2:ep-00");

    // 3. EqualPerDomain balances all 3 rooms to max_len=3 (9 virtual episodes total) + unified boxes + SequenceLoader.
    let balanced = Arc::new(
        MultiWorldDataset::new(
            vec![r0.clone() as Arc<dyn WorldDataset>, r1.clone(), r2.clone()],
            DomainBalanceMode::EqualPerDomain,
        )
        .unwrap()
        .with_box_sidecars(&[b0.clone(), b1.clone(), b2.clone()])
        .unwrap(),
    );
    assert_eq!(balanced.len(), 9);
    assert_eq!(balanced.domain_count(), 3);
    assert_eq!(balanced.balance_mode(), DomainBalanceMode::EqualPerDomain);
    let mut per_domain = [0usize; 3];
    for ep in 0..balanced.len() {
        per_domain[balanced.episode_domain(ep).unwrap()] += 1;
    }
    assert_eq!(per_domain, [3, 3, 3]);
    assert_eq!(balanced.episode_id(0), "0:ep-00");
    assert_eq!(balanced.episode_id(1), "0#1:ep-00");
    assert_eq!(balanced.episode_id(2), "0#2:ep-00");
    assert_eq!(balanced.get_frame(0, 0).unwrap().data, balanced.get_frame(1, 0).unwrap().data);

    // SequenceLoader with load_boxes + domain_generalization augmentation iterates cleanly across all 3 rooms.
    let cfg = SequenceLoaderConfig {
        batch_size: 4,
        context_len: 2,
        rollout_len: 2,
        size: [48, 48],
        start_padding: StartPadding::RepeatFirst,
        augment: Some(SequenceAugmentConfig::domain_generalization()),
        load_boxes: true,
        workers: 0,
        seed: 42,
        ..Default::default()
    };
    let loader0 = SequenceLoader::new(balanced.clone(), cfg.clone()).unwrap();
    let loader2 = SequenceLoader::new(balanced.clone(), SequenceLoaderConfig { workers: 2, ..cfg }).unwrap();
    assert_eq!(loader0.box_classes(), Some(b0.classes.as_slice()));
    let batches0 = collect_epoch(&loader0, 0);
    let batches2 = collect_epoch(&loader2, 0);
    assert_batches_bit_exact(&batches0, &batches2, "MultiWorldDataset SequenceLoader workers 0 vs 2");
    let mut domains_seen = HashSet::new();
    for b in &batches0 {
        let fb = b.frame_boxes.as_ref().unwrap();
        assert_eq!(fb.len(), b.len());
        for m in &b.meta {
            let prefix = m.episode_id.split([':', '#']).next().unwrap().to_string();
            domains_seen.insert(prefix);
        }
    }
    assert_eq!(domains_seen.len(), 3, "loader must yield windows from all 3 rooms");

    // 4. Validation errors: empty sources, mismatched ActionSpace, has_rewards, has_dones, and mismatched classes.
    assert!(MultiWorldDataset::new(vec![], DomainBalanceMode::Concat).is_err());

    let mut diff_action = (*r0).clone();
    diff_action.action_space = ActionSpace::Discrete { names: vec!["a".into(), "b".into()] };
    assert!(
        MultiWorldDataset::new(vec![r0.clone(), Arc::new(diff_action)], DomainBalanceMode::Concat).is_err()
    );

    let mut diff_rew = (*r0).clone();
    diff_rew.has_rewards = false;
    assert!(MultiWorldDataset::new(vec![r0.clone(), Arc::new(diff_rew)], DomainBalanceMode::Concat).is_err());

    let mut diff_done = (*r0).clone();
    diff_done.has_dones = false;
    assert!(
        MultiWorldDataset::new(vec![r0.clone(), Arc::new(diff_done)], DomainBalanceMode::Concat).is_err()
    );

    // Mixed splits (Train + Val) must be rejected so held-out episodes cannot leak into training.
    let mut diff_split = (*r0).clone();
    diff_split.split = Split::Val;
    assert!(
        MultiWorldDataset::new(vec![r0.clone(), Arc::new(diff_split)], DomainBalanceMode::Concat).is_err()
    );

    // Repeat IDs never collide even when a source literally contains both "ep" and "ep#r1".
    let mut tricky_a = (*r0).clone();
    tricky_a.episodes[0].id = "ep".into();
    let mut dup_ep = tricky_a.episodes[0].clone();
    dup_ep.id = "ep#r1".into();
    tricky_a.episodes.push(dup_ep);
    let balanced_tricky = MultiWorldDataset::new(
        vec![Arc::new(tricky_a) as Arc<dyn WorldDataset>, r1.clone()],
        DomainBalanceMode::EqualPerDomain,
    )
    .unwrap();
    assert_eq!(balanced_tricky.len(), 6);
    assert_eq!(balanced_tricky.episode_id(0), "0:ep");
    assert_eq!(balanced_tricky.episode_id(1), "0:ep#r1");
    assert_eq!(balanced_tricky.episode_id(2), "0#1:ep");

    let mut bad_classes = b1.clone();
    bad_classes.classes = vec!["other_player".into(), "target".into()];
    assert!(merge_box_sidecars(&[b0.clone(), bad_classes.clone()]).is_err());
    assert!(concat.merge_box_sidecars(&[b0, bad_classes, b2]).is_err());
}

#[test]
fn review_regressions_spawn_clearance_edge_translate_zero_shift_lut_and_crop_ram_cache() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Wall jitter must never move a nearby wall onto the player spawn circle (even when inside pr + 0.03).
    let near_wall_spec = ProceduralEnvSpec {
        player: folo_data::world::ProceduralPlayerSpec {
            start_pos: [0.05, 0.5],
            radius: 0.055,
            ..Default::default()
        },
        walls: vec![ProceduralWall { x: 0.125, y: 0.0, w: 0.08, h: 1.0, solid: true, deadly: true }],
        domain_rand: Some(ProceduralDomainRandConfig {
            wall_pos_jitter: 0.1,
            entity_scale_jitter: 0.35,
            lighting_gain: [0.2, 0.2],
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut env = ProceduralEnv::new(near_wall_spec).unwrap();
    for seed in 0..16u64 {
        let out = env.reset(seed);
        // Player must not spawn overlapping the deadly wall and must survive a noop step.
        let step1 = env.step(&Action::Discrete(0));
        assert_eq!(step1.done, DoneFlag::Running, "seed {seed} trapped/killed player at spawn");
        // Lighting LUT (gain 0.2) must also apply to state_info() signature RGBs so color tracking matches pixels.
        let player_sig = out.info.entities[0].color_rgb;
        assert!(
            player_sig.iter().all(|&c| c <= 55),
            "expected LUT-darkened signature color <= 55, got {player_sig:?}"
        );
    }

    // 2. Translating an object touching the left/top border uses constant gray padding (no smeared pixels outside box).
    let (ds_edge, sidecar_edge) = make_static_box_dataset(64, 64, 1, 4);
    let edge_wrapped = Arc::new(
        MultiWorldDataset::new(vec![ds_edge], DomainBalanceMode::Concat)
            .unwrap()
            .with_box_sidecars(&[sidecar_edge])
            .unwrap(),
    );
    let edge_loader = SequenceLoader::new(
        edge_wrapped,
        SequenceLoaderConfig {
            batch_size: 4,
            context_len: 1,
            rollout_len: 2,
            size: [64, 64],
            augment: Some(SequenceAugmentConfig { translate_frac: 0.15, ..Default::default() }),
            u8_frames: true,
            load_boxes: true,
            workers: 0,
            shuffle: false,
            seed: 99,
            ..Default::default()
        },
    )
    .unwrap();
    for batch in collect_epoch(&edge_loader, 0) {
        let [bs, t_len, _, h, w] = batch.shape;
        let plane = w * h;
        let fb = batch.frame_boxes.as_ref().unwrap();
        for (bi, win_boxes) in fb.iter().enumerate().take(bs) {
            if let Some(blue_box) = win_boxes[0].iter().find(|b| b.class_id == 1) {
                let off = (bi * t_len) * 3 * plane;
                let (r_ch, g_ch, b_ch) = (
                    &batch.frames_u8[off..off + plane],
                    &batch.frames_u8[off + plane..off + 2 * plane],
                    &batch.frames_u8[off + 2 * plane..off + 3 * plane],
                );
                let (mut min_x, mut max_x) = (w, 0usize);
                for y in 0..h {
                    for x in 0..w {
                        let i = y * w + x;
                        if b_ch[i] > 180 && r_ch[i] < 80 && g_ch[i] < 80 {
                            min_x = min_x.min(x);
                            max_x = max_x.max(x + 1);
                        }
                    }
                }
                assert!(max_x > min_x);
                let px_x0 = min_x as f32 / w as f32;
                let px_x1 = max_x as f32 / w as f32;
                let bx0 = blue_box.cx - blue_box.w * 0.5;
                let bx1 = blue_box.cx + blue_box.w * 0.5;
                assert!(
                    (px_x0 - bx0).abs() < 0.03 && (px_x1 - bx1).abs() < 0.03,
                    "border object smeared outside box: px=[{px_x0}, {px_x1}] vs box=[{bx0}, {bx1}]"
                );
            }
        }
    }

    // 3. A tiny translate_frac that rounds to (0, 0) pixels must NOT drop valid 1-pixel boxes.
    let (ds_tiny, mut sc_tiny) = make_static_box_dataset(64, 64, 1, 4);
    for frames in sc_tiny.episodes.values_mut() {
        for fboxes in frames {
            fboxes.push(FrameBox { class_id: 1, cx: 0.25, cy: 0.25, w: 1.0 / 64.0, h: 1.0 / 64.0 });
        }
    }
    let tiny_wrapped = Arc::new(
        MultiWorldDataset::new(vec![ds_tiny], DomainBalanceMode::Concat)
            .unwrap()
            .with_box_sidecars(&[sc_tiny])
            .unwrap(),
    );
    let tiny_loader = SequenceLoader::new(
        tiny_wrapped,
        SequenceLoaderConfig {
            batch_size: 2,
            context_len: 1,
            rollout_len: 2,
            size: [64, 64],
            augment: Some(SequenceAugmentConfig { translate_frac: 0.001, ..Default::default() }),
            u8_frames: true,
            load_boxes: true,
            workers: 0,
            shuffle: false,
            seed: 7,
            ..Default::default()
        },
    )
    .unwrap();
    let tiny_batches = collect_epoch(&tiny_loader, 0);
    assert_eq!(tiny_batches[0].frame_boxes.as_ref().unwrap()[0][0].len(), 3, "zero-shift must keep 1px box");

    // 4. Counting dataset verifies RAM cache caches source-resolution frames once even when crop_scale is active and orig != target.
    struct CountingWorldDataset {
        inner: Arc<InMemoryWorldDataset>,
        get_frame_calls: AtomicUsize,
    }
    impl WorldDataset for CountingWorldDataset {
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
        fn episode_id(&self, ep: usize) -> &str {
            self.inner.episode_id(ep)
        }
        fn episode_len(&self, ep: usize) -> usize {
            self.inner.episode_len(ep)
        }
        fn episode_resolution(&self, ep: usize) -> [u32; 2] {
            self.inner.episode_resolution(ep)
        }
        fn get_frame(&self, ep: usize, frame_idx: usize) -> folo_data::Result<Image> {
            self.get_frame_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.get_frame(ep, frame_idx)
        }
        fn get_transitions(&self, ep: usize) -> folo_data::Result<EpisodeTransitions> {
            self.inner.get_transitions(ep)
        }
        fn load_boxes(&self) -> folo_data::Result<Option<WorldBoxSidecar>> {
            self.inner.load_boxes()
        }
        fn get_meta_json(&self, ep: usize) -> folo_data::Result<Option<String>> {
            self.inner.get_meta_json(ep)
        }
    }
    let (raw_64, _) = make_static_box_dataset(64, 64, 1, 5);
    let counting = Arc::new(CountingWorldDataset { inner: raw_64, get_frame_calls: AtomicUsize::new(0) });
    let crop_ram_loader = SequenceLoader::new(
        counting.clone(),
        SequenceLoaderConfig {
            batch_size: 2,
            context_len: 2,
            rollout_len: 2,
            size: [32, 32],
            cache: CacheMode::Ram,
            augment: Some(SequenceAugmentConfig { crop_scale: [0.7, 0.9], ..Default::default() }),
            u8_frames: true,
            workers: 0,
            seed: 123,
            ..Default::default()
        },
    )
    .unwrap();
    let _ = collect_epoch(&crop_ram_loader, 0);
    let _ = collect_epoch(&crop_ram_loader, 1);
    assert_eq!(
        counting.get_frame_calls.load(Ordering::Relaxed),
        5,
        "source-res RAM cache must decode each of the 5 frames only once across multiple cropped epochs"
    );
}

#[test]
fn multi_world_dataset_loads_on_disk_world_box_sidecars_automatically() {
    let dir_a = TestDir::new("multi-world-a");
    let dir_b = TestDir::new("multi-world-b");

    let write_loose_room = |root: &std::path::Path, rgb: [u8; 3]| {
        let ep_dir = root.join("train").join("ep0");
        let frames_dir = ep_dir.join("frames");
        std::fs::create_dir_all(&frames_dir).unwrap();
        for f in 0..4usize {
            let img = Image::new(32, 32, rgb);
            write_image(&img, &frames_dir.join(format!("{f:04}.png")), ImageFormat::Png).unwrap();
        }
        std::fs::write(
            ep_dir.join("steps.jsonl"),
            "{\"action\":0,\"reward\":0.0,\"done\":\"running\"}\n\
             {\"action\":1,\"reward\":1.0,\"done\":\"running\"}\n\
             {\"action\":0,\"reward\":0.0,\"done\":\"terminated\"}\n",
        )
        .unwrap();
        let manifest = WorldManifest {
            format_version: folo_data::world::WORLD_FORMAT_VERSION,
            storage: WorldStorage::Frames,
            codec: FrameCodec::Png,
            fps: 15.0,
            resolution: [32, 32],
            environment: Some("procedural".into()),
            seed: Some(0),
            action_space: ActionSpace::Discrete { names: vec!["stay".into(), "go".into()] },
            has_rewards: true,
            has_dones: true,
            splits: WorldSplits { train: vec!["train".into()], val: vec![], test: vec![] },
        };
        manifest.write_to(&root.join("world.yaml")).unwrap();
        let mut episodes = BTreeMap::new();
        episodes
            .insert("ep0".into(), vec![vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 }]; 4]);
        save_world_boxes(root, "train", &WorldBoxSidecar { classes: vec!["actor".into()], episodes })
            .unwrap();
    };

    write_loose_room(dir_a.path(), [10, 20, 30]);
    write_loose_room(dir_b.path(), [200, 100, 50]);

    let ds_a = Arc::new(open_world(dir_a.path()).unwrap().train);
    let ds_b = Arc::new(open_world(dir_b.path()).unwrap().train);
    let multi = Arc::new(
        MultiWorldDataset::new(vec![ds_a as Arc<dyn WorldDataset>, ds_b], DomainBalanceMode::EqualPerDomain)
            .unwrap(),
    );
    let loaded_boxes = multi.load_boxes().unwrap().expect("merged on-disk sidecars");
    assert_eq!(loaded_boxes.classes, vec!["actor"]);
    assert!(loaded_boxes.episodes.contains_key("0:ep0"));
    assert!(loaded_boxes.episodes.contains_key("1:ep0"));

    let loader = SequenceLoader::new(
        multi,
        SequenceLoaderConfig {
            batch_size: 2,
            context_len: 2,
            rollout_len: 2,
            size: [32, 32],
            load_boxes: true,
            workers: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let batches = collect_epoch(&loader, 0);
    assert!(!batches.is_empty());
    assert!(batches[0].frame_boxes.is_some());
}
