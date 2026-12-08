use folo_data::check::{CheckOptions, check};
use folo_data::world::{
    ALL_ENV_NAMES, Action, EntityState, EnvConfig, FlipActionMap, FrameBox, FrameCodec, Policy, PolicyKind,
    ResizeMode, ScriptedPolicy, SequenceAugmentConfig, SequenceLoader, SequenceLoaderConfig, StartPadding,
    WorldBoxSidecar, WorldDataset, WorldSynthConfig, create_env, entities_to_frame_boxes, env_entity_classes,
    export_world_split_to_yolo, load_world_boxes, open_world, render_object_mask, save_world_boxes,
    world_boxes_path, write_world_synth,
};
use folo_data::{Dataset, Rng, Split, open};
use folo_test_support::TestDir;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[test]
fn all_ten_envs_emit_valid_non_empty_boxes_and_cover_every_entity_kind() {
    assert!(env_entity_classes("nonexistent_env").is_none());

    for &env_name in &ALL_ENV_NAMES {
        let classes = env_entity_classes(env_name)
            .unwrap_or_else(|| panic!("missing env_entity_classes entry for {env_name}"));
        assert!(!classes.is_empty(), "{env_name}: class list must not be empty");
        assert_eq!(
            env_entity_classes(&env_name.to_ascii_uppercase()),
            Some(classes),
            "{env_name}: case-insensitive lookup"
        );
        let class_set: BTreeSet<&str> = classes.iter().copied().collect();
        assert_eq!(class_set.len(), classes.len(), "{env_name}: duplicate class names");

        let cfg = EnvConfig { resolution: [64, 64], max_steps: 40, ..Default::default() };
        let mut env = create_env(env_name, cfg).unwrap();
        let space = env.action_space();
        let mut policy = ScriptedPolicy::new(PolicyKind::Expert);
        let mut rng = Rng::new(0xB0C5_0001 ^ env_name.len() as u64);

        let mut seen_any_boxes = false;
        for seed in 0..3u64 {
            policy.reset();
            let first = env.reset(seed);
            let res = env.resolution();

            let check_step = |entities: &[EntityState], step_label: &str| {
                for e in entities {
                    assert!(
                        class_set.contains(e.kind.as_str()),
                        "{env_name} ({step_label}): emitted EntityState::kind {:?} missing from env_entity_classes {:?}",
                        e.kind,
                        classes
                    );
                }
                let boxes = entities_to_frame_boxes(entities, res, classes);
                for b in &boxes {
                    assert!((b.class_id as usize) < classes.len(), "{env_name}: class_id out of bounds");
                    assert!(b.cx.is_finite() && b.cy.is_finite() && b.w.is_finite() && b.h.is_finite());
                    assert!(b.w > 0.0 && b.h > 0.0 && b.w <= 1.0 && b.h <= 1.0);
                    let x0 = b.cx - b.w * 0.5;
                    let x1 = b.cx + b.w * 0.5;
                    let y0 = b.cy - b.h * 0.5;
                    let y1 = b.cy + b.h * 0.5;
                    assert!(
                        x0 >= -1e-5 && y0 >= -1e-5 && x1 <= 1.0 + 1e-5 && y1 <= 1.0 + 1e-5,
                        "{env_name}: box corners out of [0,1]: {b:?}"
                    );
                }
                boxes
            };

            let init_boxes = check_step(&first.info.entities, "reset");
            assert!(!init_boxes.is_empty(), "{env_name} seed {seed}: reset emitted zero boxes");
            seen_any_boxes = true;

            let mut info = first.info;
            for step_i in 0..24 {
                // Mix expert action with fire actions on shooting envs so projectiles/bolts also spawn.
                let act = if env_name == "shooter" && step_i % 4 == 0 {
                    Action::Discrete(3)
                } else if env_name == "flight3d" && step_i % 4 == 0 {
                    Action::Discrete(5)
                } else {
                    policy.act(env.name(), &space, &info, &mut rng)
                };
                let out = env.step(&act);
                let _ = check_step(&out.info.entities, &format!("seed={seed} step={step_i}"));
                info = out.info;
                if out.done.is_done() {
                    break;
                }
            }
        }
        assert!(seen_any_boxes, "{env_name}: expected non-empty boxes");
    }
}

#[test]
fn frame_box_array_flip_and_entity_filtering_edge_cases() {
    let b = FrameBox { class_id: 3, cx: 0.25, cy: 0.6, w: 0.2, h: 0.3 };
    let arr = b.to_array();
    assert_eq!(arr, [3.0, 0.25, 0.6, 0.2, 0.3]);
    assert_eq!(FrameBox::from_array(arr), b);

    let flipped = b.flip_horizontal();
    assert_eq!(flipped.class_id, 3);
    assert!((flipped.cx - 0.75).abs() < 1e-6);
    assert_eq!(flipped.cy, b.cy);
    assert_eq!(flipped.w, b.w);
    assert_eq!(flipped.h, b.h);
    assert!((flipped.flip_horizontal().cx - b.cx).abs() < 1e-6);

    let classes = &["player", "star"];
    let mk = |id, kind: &str, x, y, radius, active| EntityState {
        id,
        kind: kind.into(),
        x,
        y,
        vx: 0.0,
        vy: 0.0,
        radius,
        color_rgb: [255, 255, 255],
        active,
    };
    let entities = vec![
        mk(0, "player", 25.0, 50.0, 10.0, true), // valid: [15..35] x [40..60] in 100x100
        mk(1, "star", 0.0, 100.0, 10.0, true),   // clamped at corner: [0..10] x [90..100]
        mk(2, "player", 50.0, 50.0, 5.0, false), // inactive -> skipped
        mk(3, "unknown", 50.0, 50.0, 5.0, true), // unknown kind -> skipped
        mk(4, "star", -20.0, 50.0, 5.0, true),   // out of frame -> skipped
        mk(5, "star", 50.0, 50.0, 0.0, true),    // zero radius -> skipped
        mk(6, "star", f32::NAN, 50.0, 5.0, true), // NaN -> skipped
    ];
    let boxes = entities_to_frame_boxes(&entities, [100, 100], classes);
    assert_eq!(boxes.len(), 2);
    assert_eq!(boxes[0].class_id, 0);
    assert!((boxes[0].cx - 0.25).abs() < 1e-6 && (boxes[0].cy - 0.50).abs() < 1e-6);
    assert!((boxes[0].w - 0.20).abs() < 1e-6 && (boxes[0].h - 0.20).abs() < 1e-6);

    assert_eq!(boxes[1].class_id, 1);
    assert!((boxes[1].cx - 0.05).abs() < 1e-6 && (boxes[1].cy - 0.95).abs() < 1e-6);
    assert!((boxes[1].w - 0.10).abs() < 1e-6 && (boxes[1].h - 0.10).abs() < 1e-6);

    assert!(entities_to_frame_boxes(&entities, [0, 100], classes).is_empty());
    assert!(entities_to_frame_boxes(&entities, [100, 100], &[]).is_empty());
}

#[test]
fn render_object_mask_bounds_feathering_empty_and_determinism() {
    // Empty box list -> all zeros.
    let empty = render_object_mask(&[], 16, 12, 3.0);
    assert_eq!(empty.len(), 16 * 12);
    assert!(empty.iter().all(|&v| v == 0.0));
    assert!(render_object_mask(&[], 0, 10, 2.0).is_empty());

    // Exact box [4, 8] x [4, 8] in a 16x16 image -> cx = 6/16 = 0.375, w = 4/16 = 0.25.
    let b = FrameBox { class_id: 0, cx: 0.375, cy: 0.375, w: 0.25, h: 0.25 };

    // Zero feather: exact binary 1.0 inside [4..8) x [4..8), 0.0 outside.
    let sharp = render_object_mask(&[b], 16, 16, 0.0);
    assert_eq!(sharp.len(), 256);
    for y in 0..16 {
        for x in 0..16 {
            let inside = (4..8).contains(&x) && (4..8).contains(&y);
            assert_eq!(sharp[y * 16 + x], if inside { 1.0 } else { 0.0 }, "at ({x}, {y})");
        }
    }

    // Feathered mask (feather_px = 4.0): 1.0 inside, strictly monotone falloff in (0, 1) within 4px, 0.0 beyond.
    let feath_a = render_object_mask(&[b], 16, 16, 4.0);
    let feath_b = render_object_mask(&[b], 16, 16, 4.0);
    assert!(
        feath_a.iter().zip(&feath_b).all(|(x, y)| x.to_bits() == y.to_bits()),
        "render_object_mask must be bit-exact deterministic"
    );
    assert!(feath_a.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
    // Interior pixels stay 1.0.
    assert_eq!(feath_a[5 * 16 + 5], 1.0);
    // Pixel (8, 5) has center x=8.5 -> dist = 0.5 from x1=8.0 -> t = 1 - 0.5/4 = 0.875 -> 0.765625.
    let p_near = feath_a[5 * 16 + 8];
    let p_mid = feath_a[5 * 16 + 9]; // center 9.5 -> dist 1.5
    let p_far = feath_a[5 * 16 + 11]; // center 11.5 -> dist 3.5
    let p_out = feath_a[5 * 16 + 12]; // center 12.5 -> dist 4.5 >= 4.0
    assert!((p_near - 0.875 * 0.875).abs() < 1e-6, "got {p_near}");
    assert!(p_near > p_mid && p_mid > p_far && p_far > 0.0);
    assert_eq!(p_out, 0.0);
}

#[test]
fn sidecar_save_load_validation_and_absent_returns_none() {
    let dir = TestDir::new("world-boxes-sidecar");
    assert!(load_world_boxes(dir.path(), "train").unwrap().is_none());
    assert!(load_world_boxes(dir.path(), "../evil").is_err());

    let mut episodes = BTreeMap::new();
    episodes.insert(
        "ep-000".to_string(),
        vec![vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 }], vec![]],
    );
    let sidecar = WorldBoxSidecar { classes: vec!["player".into(), "star".into()], episodes };
    save_world_boxes(dir.path(), "train", &sidecar).unwrap();
    let loaded = load_world_boxes(dir.path(), "train").unwrap().expect("sidecar written");
    assert_eq!(loaded, sidecar);

    // Ensure no leftover atomic temp files exist in directory.
    let names: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, vec!["train_boxes.json".to_string()]);

    // Validation catches out-of-range class_id and invalid coordinates.
    let mut bad_cls = sidecar.clone();
    bad_cls.episodes.get_mut("ep-000").unwrap()[0][0].class_id = 9;
    assert!(save_world_boxes(dir.path(), "val", &bad_cls).is_err());

    let mut bad_coord = sidecar;
    bad_coord.episodes.get_mut("ep-000").unwrap()[0][0].cx = 1.5;
    assert!(save_world_boxes(dir.path(), "val", &bad_coord).is_err());
}

#[test]
fn synth_include_boxes_preserves_fep_bytes_and_loader_padding_flip_parity() {
    let dir_plain = TestDir::new("world-boxes-plain");
    let dir_boxed = TestDir::new("world-boxes-annotated");

    let base_cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes: 5,
        val_fraction: 0.2,
        resolution: [64, 64],
        max_steps: 10,
        codec: FrameCodec::RawRgb24,
        policy: PolicyKind::Expert,
        seed: 42,
        include_boxes: false,
        ..Default::default()
    };
    let w_plain = write_world_synth(&base_cfg, dir_plain.path()).unwrap();
    let w_boxed =
        write_world_synth(&WorldSynthConfig { include_boxes: true, ..base_cfg }, dir_boxed.path()).unwrap();

    // Legacy mode writes no sidecar; annotated mode writes train_boxes.json and val_boxes.json.
    assert!(!world_boxes_path(dir_plain.path(), "train").unwrap().exists());
    assert!(world_boxes_path(dir_boxed.path(), "train").unwrap().exists());
    assert!(world_boxes_path(dir_boxed.path(), "val").unwrap().exists());

    // `.fep` v1 shards must be 100% byte-for-byte identical between include_boxes=false and true!
    for rel in w_plain.manifest.splits.train.iter().chain(&w_plain.manifest.splits.val) {
        let a = std::fs::read(dir_plain.path().join(rel)).unwrap();
        let b = std::fs::read(dir_boxed.path().join(rel)).unwrap();
        assert_eq!(a, b, ".fep shard {rel} bytes must be unchanged when include_boxes=true");
    }
    assert_eq!(w_plain.manifest, w_boxed.manifest);

    // Open both datasets and verify WorldSplitDataset::load_boxes().
    let ds_plain = open_world(dir_plain.path()).unwrap();
    let ds_boxed = open_world(dir_boxed.path()).unwrap();
    assert!(ds_plain.train.load_boxes().unwrap().is_none());
    let train_sidecar = ds_boxed.train.load_boxes().unwrap().expect("train sidecar");
    assert_eq!(
        train_sidecar.classes,
        env_entity_classes("arena").unwrap().iter().map(|s| s.to_string()).collect::<Vec<_>>()
    );
    assert_eq!(train_sidecar.episodes.len(), ds_boxed.train.len());

    // Legacy dataset with load_boxes=true yields frame_boxes=None seamlessly.
    let legacy_loader = SequenceLoader::new(
        Arc::new(ds_plain.train.clone()),
        SequenceLoaderConfig {
            batch_size: 4,
            context_len: 3,
            rollout_len: 2,
            size: [64, 64],
            workers: 0,
            shuffle: false,
            load_boxes: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(legacy_loader.box_classes().is_none());
    for batch in legacy_loader.epoch(0) {
        assert!(batch.unwrap().frame_boxes.is_none());
    }

    // Annotated dataset: load_boxes=false vs load_boxes=true produce bit-exact frames/actions/rewards/dones!
    let cfg_off = SequenceLoaderConfig {
        batch_size: 4,
        context_len: 3,
        rollout_len: 2,
        size: [64, 64],
        start_padding: StartPadding::RepeatFirst,
        workers: 0,
        shuffle: false,
        seed: 7,
        load_boxes: false,
        ..Default::default()
    };
    let loader_off = SequenceLoader::new(Arc::new(ds_boxed.train.clone()), cfg_off.clone()).unwrap();
    let loader_on = SequenceLoader::new(
        Arc::new(ds_boxed.train.clone()),
        SequenceLoaderConfig { load_boxes: true, ..cfg_off.clone() },
    )
    .unwrap();
    let loader_on_par = SequenceLoader::new(
        Arc::new(ds_boxed.train.clone()),
        SequenceLoaderConfig { load_boxes: true, workers: 4, ..cfg_off.clone() },
    )
    .unwrap();
    assert_eq!(loader_on.box_classes(), Some(train_sidecar.classes.as_slice()));

    let batches_off: Vec<_> = loader_off.epoch(0).map(|b| b.unwrap()).collect();
    let batches_on: Vec<_> = loader_on.epoch(0).map(|b| b.unwrap()).collect();
    let batches_par: Vec<_> = loader_on_par.epoch(0).map(|b| b.unwrap()).collect();
    assert_eq!(batches_off.len(), batches_on.len());
    assert_eq!(batches_on, batches_par, "multi-worker SequenceLoader must match workers=0 bit-for-bit");

    let mut checked_padded_window = false;
    for (boff, bon) in batches_off.iter().zip(&batches_on) {
        assert!(boff.frame_boxes.is_none());
        assert_eq!(boff.frames, bon.frames);
        assert_eq!(boff.actions_discrete, bon.actions_discrete);
        assert_eq!(boff.rewards, bon.rewards);
        assert_eq!(boff.dones, bon.dones);
        assert_eq!(boff.frame_mask, bon.frame_mask);
        assert_eq!(boff.meta, bon.meta);

        let fb = bon.frame_boxes.as_ref().expect("frame_boxes populated");
        let [b_sz, t_len, _, _, _] = bon.shape;
        assert_eq!(fb.len(), b_sz);
        for (bi, meta) in bon.meta.iter().enumerate() {
            assert_eq!(fb[bi].len(), t_len);
            let ep_gt = &train_sidecar.episodes[&meta.episode_id];
            if meta.padded_prefix > 0 {
                checked_padded_window = true;
                for slot in 0..meta.padded_prefix {
                    assert_eq!(bon.frame_mask[bi * t_len + slot], 0);
                    assert_eq!(
                        fb[bi][slot], ep_gt[0],
                        "StartPadding::RepeatFirst must repeat frame 0 boxes in padded prefix slots"
                    );
                }
            }
            for slot in meta.padded_prefix..t_len {
                assert_eq!(bon.frame_mask[bi * t_len + slot], 1);
                let frame_idx = meta.start_frame + (slot - meta.padded_prefix) * meta.frame_stride;
                assert_eq!(fb[bi][slot], ep_gt[frame_idx]);
            }
        }
    }
    assert!(checked_padded_window, "expected at least one start-padded window");

    // StartPadding::Zero leaves padded prefix slots empty.
    let loader_zero = SequenceLoader::new(
        Arc::new(ds_boxed.train.clone()),
        SequenceLoaderConfig { start_padding: StartPadding::Zero, load_boxes: true, ..cfg_off.clone() },
    )
    .unwrap();
    let first_zero = loader_zero.epoch(0).next().unwrap().unwrap();
    let fb_zero = first_zero.frame_boxes.as_ref().unwrap();
    assert!(first_zero.meta[0].padded_prefix > 0);
    for slot_boxes in fb_zero[0].iter().take(first_zero.meta[0].padded_prefix) {
        assert!(slot_boxes.is_empty(), "StartPadding::Zero padded slot must have empty boxes");
    }

    // Horizontal flip parity: flip_lr = 1.0 maps every box via cx -> 1.0 - cx!
    // Arena discrete actions: [0:noop, 1:up, 2:down, 3:left, 4:right, 5:ul, 6:ur, 7:dl, 8:dr]
    let arena_flip = FlipActionMap::Discrete { perm: vec![0, 1, 2, 4, 3, 6, 5, 8, 7] };
    let loader_flip = SequenceLoader::new(
        Arc::new(ds_boxed.train.clone()),
        SequenceLoaderConfig {
            load_boxes: true,
            augment: Some(SequenceAugmentConfig {
                hsv: [0.0, 0.0, 0.0],
                flip_lr: 1.0,
                flip_action_map: Some(arena_flip),
            }),
            ..cfg_off
        },
    )
    .unwrap();
    let batches_flip: Vec<_> = loader_flip.epoch(0).map(|b| b.unwrap()).collect();
    assert_eq!(batches_flip.len(), batches_on.len());
    for (orig, flipped) in batches_on.iter().zip(&batches_flip) {
        let fb_orig = orig.frame_boxes.as_ref().unwrap();
        let fb_flip = flipped.frame_boxes.as_ref().unwrap();
        assert_eq!(fb_orig.len(), fb_flip.len());
        for (win_orig, win_flip) in fb_orig.iter().zip(fb_flip) {
            assert_eq!(win_orig.len(), win_flip.len());
            for (slot_orig, slot_flip) in win_orig.iter().zip(win_flip) {
                let expected: Vec<FrameBox> = slot_orig.iter().map(FrameBox::flip_horizontal).collect();
                assert_eq!(slot_flip, &expected, "flip_lr=1.0 must flip every box cx -> 1.0 - cx");
            }
        }
    }

    // ResizeMode::Letterbox transforms boxes cleanly when output aspect differs from source.
    let loader_lb = SequenceLoader::new(
        Arc::new(ds_boxed.train.clone()),
        SequenceLoaderConfig {
            batch_size: 2,
            context_len: 2,
            rollout_len: 1,
            size: [128, 64],
            resize_mode: ResizeMode::Letterbox,
            workers: 0,
            shuffle: false,
            load_boxes: true,
            ..Default::default()
        },
    )
    .unwrap();
    let lb_batch = loader_lb.epoch(0).next().unwrap().unwrap();
    let lb_boxes = lb_batch.frame_boxes.as_ref().unwrap();
    // Source 64x64 letterboxed into 128x64 pads 32px left & 32px right -> every x maps into [0.25, 0.75]!
    for slot_boxes in &lb_boxes[0] {
        for b in slot_boxes {
            assert!(
                b.cx >= 0.25 - 1e-4 && b.cx <= 0.75 + 1e-4,
                "letterboxed 64x64->128x64 box centre x must lie inside [0.25, 0.75], got {b:?}"
            );
        }
    }
}

#[test]
fn export_world_split_to_yolo_opens_and_checks_cleanly_with_zero_issues() {
    let world_dir = TestDir::new("world-boxes-yolo-src");
    let yolo_single = TestDir::new("world-boxes-yolo-single");
    let yolo_multi = TestDir::new("world-boxes-yolo-multi");

    let cfg = WorldSynthConfig {
        environment: "breakout".into(),
        episodes: 5,
        val_fraction: 0.2,
        resolution: [64, 64],
        max_steps: 12,
        codec: FrameCodec::RawRgb24,
        policy: PolicyKind::Expert,
        seed: 123,
        include_boxes: true,
        ..Default::default()
    };
    let written = write_world_synth(&cfg, world_dir.path()).unwrap();

    // Single-split export ("train", frame_stride = 2).
    let n_train = export_world_split_to_yolo(world_dir.path(), "train", yolo_single.path(), 2).unwrap();
    assert!(n_train > 0);

    let ds_single = open(yolo_single.path()).unwrap();
    assert_eq!(ds_single.classes, vec!["paddle", "ball", "brick"]);
    assert_eq!(ds_single.split(Split::Train).len(), n_train);
    assert!(ds_single.report.issues.is_empty(), "open report issues: {:?}", ds_single.report.issues);

    let report_single = check(yolo_single.path(), &CheckOptions::default()).unwrap();
    assert!(
        report_single.issues.is_empty(),
        "expected ZERO check issues on single-split YOLO export, got: {:?}",
        report_single.issues
    );

    // Multi-split export ("train" then "val" into the same output directory).
    let n_tr = export_world_split_to_yolo(world_dir.path(), "train", yolo_multi.path(), 3).unwrap();
    let n_va = export_world_split_to_yolo(world_dir.path(), "val", yolo_multi.path(), 3).unwrap();
    assert!(n_tr > 0 && n_va > 0);
    assert_eq!(written.episodes, [4, 1]);

    // Re-exporting an already-present split into the same folder must be refused.
    assert!(export_world_split_to_yolo(world_dir.path(), "train", yolo_multi.path(), 3).is_err());
    // frame_stride = 0 must be refused.
    assert!(export_world_split_to_yolo(world_dir.path(), "test", yolo_multi.path(), 0).is_err());

    let ds_multi = open(yolo_multi.path()).unwrap();
    assert_eq!(ds_multi.classes, vec!["paddle", "ball", "brick"]);
    assert_eq!(ds_multi.split_sizes(), [n_tr, n_va, 0]);
    assert!(ds_multi.report.issues.is_empty(), "open report issues: {:?}", ds_multi.report.issues);

    let report_multi = check(yolo_multi.path(), &CheckOptions::default()).unwrap();
    assert!(
        report_multi.issues.is_empty(),
        "expected ZERO check issues on multi-split YOLO export, got: {:?}",
        report_multi.issues
    );
}
