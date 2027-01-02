#[path = "../common/mod.rs"]
mod common;
mod export;

use common::sequence::{
    assert_batches_bit_exact, assert_seq_ram_parity, collect_epoch, load_epoch, sequence_config,
};
use common::world::{
    box_rect, box_sidecar, cid, count_box_hits, discrete_episode, discrete_world_ds, env_cfg, fb,
    pixel_bounds, write_discrete_world_manifest, write_loose_ep, write_loose_train_manifest,
};
use common::world_dataset::TestWorld;
use common::{assert_err_contains, assert_f32_bits_eq};
use folo_data::world::{
    ALL_ENV_NAMES, Action, FlipActionMap, FrameBox, FrameCodec, Policy, PolicyKind, ResizeMode,
    ScriptedPolicy, SequenceAugmentConfig, SequenceLoader, SequenceLoaderConfig, StartPadding, WorldDataset,
    WorldSplitConfig, WorldSplits, WorldStorage, WorldSynthConfig, create_env, entities_to_frame_boxes,
    env_entity_classes, export_world_split_to_yolo, load_world_boxes, open_world, pack_frames_to_fep,
    pack_world, packed_world_len, render_object_mask, save_world_boxes, split_world_dataset,
    world_boxes_path, write_world_synth,
};
use folo_data::{CacheMode, Image, Rng, Split, open};
use folo_test_support::TestDir;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

#[track_caller]
fn assert_valid_boxes(env: &str, classes: &[&str], boxes: &[FrameBox]) {
    for b in boxes {
        assert!(
            (b.class_id as usize) < classes.len()
                && [b.cx, b.cy, b.w, b.h].iter().all(|v| v.is_finite())
                && b.w > 0.0
                && b.h > 0.0
                && b.w <= 1.0
                && b.h <= 1.0,
            "{env}: {b:?}"
        );
        assert!(
            b.cx - b.w * 0.5 >= -1e-5
                && b.cy - b.h * 0.5 >= -1e-5
                && b.cx + b.w * 0.5 <= 1.0 + 1e-5
                && b.cy + b.h * 0.5 <= 1.0 + 1e-5
        );
    }
}

fn l1_rgb(a: [u8; 3], b: [u8; 3]) -> i32 {
    (a[0] as i32 - b[0] as i32).abs() + (a[1] as i32 - b[1] as i32).abs() + (a[2] as i32 - b[2] as i32).abs()
}

#[track_caller]
fn assert_box_color(b: &FrameBox, img: &Image, rgb: [u8; 3], dist: i32, y_min: usize, tol: [f32; 4]) {
    let bx = box_rect(b, 128, 128);
    let px = pixel_bounds(img.width as usize, img.height as usize, y_min, |x, y| {
        l1_rgb(img.pixel(x as u32, y as u32), rgb) <= dist
    })
    .unwrap();
    for i in 0..4 {
        assert!((bx[i] - px[i] as f32).abs() <= tol[i], "{bx:?} vs {px:?}");
    }
}

fn make_loose_world(root: &Path, splits: &[&str]) {
    let mut ws = WorldSplits::default();
    for (si, &s) in splits.iter().enumerate() {
        let frames: Vec<_> = (0..2u8)
            .map(|f| {
                Some(Image { width: 32, height: 32, data: vec![40 + (si as u8) * 50 + f * 25; 32 * 32 * 3] })
            })
            .collect();
        write_loose_ep(
            &root.join(format!("episodes/{s}/{s}-ep0")),
            &frames,
            "{\"action\":0,\"reward\":0.0,\"done\":\"running\"}\n",
            None,
        );
        let rel = format!("episodes/{s}");
        match s {
            "train" => ws.train.push(rel),
            "val" => ws.val.push(rel),
            _ => ws.test.push(rel),
        }
        save_world_boxes(
            root,
            s,
            &box_sidecar(
                &["paddle", "ball"],
                [(
                    format!("{s}-ep0"),
                    vec![vec![fb(0, 0.5, 0.5, 0.25, 0.25)], vec![fb(1, 0.3, 0.6, 0.2, 0.3)]],
                )],
            ),
        )
        .unwrap();
    }
    write_discrete_world_manifest(root, WorldStorage::Frames, FrameCodec::Png, [32, 32], &["noop"], true, ws);
}

fn synth_boxed(
    dir: &Path,
    env: &str,
    episodes: usize,
    max_steps: u32,
    seed: u64,
    include_boxes: bool,
) -> folo_data::world::WrittenWorldDataset {
    write_world_synth(
        &WorldSynthConfig {
            environment: env.into(),
            episodes,
            val_fraction: 0.25,
            resolution: [64, 64],
            max_steps,
            codec: FrameCodec::RawRgb24,
            policy: PolicyKind::Expert,
            seed,
            include_boxes,
            ..Default::default()
        },
        dir,
    )
    .unwrap()
}

#[test]
fn all_ten_envs_boxes_mask_sidecar_and_pixel_alignment() {
    assert!(env_entity_classes("nonexistent_env").is_none());
    for &name in &ALL_ENV_NAMES {
        let classes = env_entity_classes(name).unwrap();
        let set: BTreeSet<&str> = classes.iter().copied().collect();
        assert!(
            !classes.is_empty()
                && set.len() == classes.len()
                && env_entity_classes(&name.to_ascii_uppercase()) == Some(classes)
        );
        let mut env = create_env(name, env_cfg([64, 64], 24, None)).unwrap();
        let (space, mut pol, mut rng) = (
            env.action_space(),
            ScriptedPolicy::new(PolicyKind::Expert),
            Rng::new(0xB0C5 ^ name.len() as u64),
        );
        let first = env.reset(0);
        let res = env.resolution();
        assert_valid_boxes(name, classes, &entities_to_frame_boxes(&first.info.entities, res, classes));
        assert_valid_boxes(name, classes, &env.render_boxes());
        let mut info = first.info;
        for _ in 0..10 {
            let out = env.step(&pol.act(name, &space, &info, &mut rng));
            assert_valid_boxes(name, classes, &env.render_boxes());
            info = out.info;
            if out.done.is_done() {
                break;
            }
        }
    }

    // render_object_mask (sharp/feathered/max/NaN) and sidecar IO.
    let (bm, bm2) = (fb(0, 0.375, 0.375, 0.25, 0.25), fb(1, 0.6875, 0.375, 0.25, 0.25));
    let sharp = render_object_mask(&[bm], 16, 16, 0.0);
    assert!(
        (0..256).all(|i| sharp[i] == f32::from((4..8).contains(&(i % 16)) && (4..8).contains(&(i / 16))))
    );
    let (fa, m2, cab) = (
        render_object_mask(&[bm], 16, 16, 4.0),
        render_object_mask(&[bm2], 16, 16, 4.0),
        render_object_mask(&[bm, bm2], 16, 16, 4.0),
    );
    assert_f32_bits_eq(
        &fa,
        &render_object_mask(&[fb(0, f32::NAN, 0.5, 0.2, 0.2), bm], 16, 16, 4.0),
        "feathered",
    );
    assert!(
        (fa[5 * 16 + 8] - 0.875 * 0.875).abs() < 1e-6
            && fa[5 * 16 + 12] == 0.0
            && (0..256).all(|i| cab[i].to_bits() == fa[i].max(m2[i]).to_bits())
    );

    let dir = TestDir::new("world-boxes-sidecar");
    assert!(
        load_world_boxes(dir.path(), "train").unwrap().is_none()
            && load_world_boxes(dir.path(), "../evil").is_err()
    );
    let sc = box_sidecar(&["player", "star"], [("ep-000", vec![vec![fb(0, 0.5, 0.5, 0.2, 0.2)], vec![]])]);
    save_world_boxes(dir.path(), "train", &sc).unwrap();
    assert_eq!(load_world_boxes(dir.path(), "train").unwrap().unwrap(), sc);
    common::write(
        &dir.path().join("test_boxes.json"),
        r#"{"classes":["player"],"episodes":{"ep-000":[[],[]],"ep-000":[[],[]]}}"#,
    );
    assert_err_contains(load_world_boxes(dir.path(), "test"), "duplicate episode key");

    // 2D + 3D screen-space render_boxes pixel alignment (breakout, pong, fps3d occlusion, racer3d car).
    let find_c = |boxes: &[FrameBox], env: &str, cls: &str| {
        *boxes.iter().find(|b| b.class_id == cid(env, cls)).unwrap()
    };
    for (env_name, cls, rgb, dist, y_min, tol) in [
        ("breakout", "paddle", [30, 220, 240], 70, 0, [2.0; 4]),
        ("pong", "paddle", [30, 225, 245], 70, 16, [2.0; 4]),
        ("flight3d", "player", [40, 225, 245], 20, 20, [1.0; 4]),
        ("racer3d", "player", [245, 75, 45], 40, 80, [3.0, 3.0, 3.0, 8.0]),
    ] {
        let mut env = create_env(env_name, env_cfg([128, 128], 20, None)).unwrap();
        let out = env.reset(7);
        assert_box_color(&find_c(&env.render_boxes(), env_name, cls), &out.frame, rgb, dist, y_min, tol);
    }
    let mut fps = create_env("fps3d", env_cfg([128, 128], 64, None)).unwrap();
    let out = fps.reset(0);
    let e_cid = cid("fps3d", "enemy");
    let ib = fps.render_boxes();
    assert!(ib.iter().all(|b| b.class_id != cid("fps3d", "player")));
    let front = ib
        .iter()
        .filter(|b| b.class_id == e_cid)
        .min_by(|a, b| (a.cx - 0.5).abs().total_cmp(&(b.cx - 0.5).abs()))
        .unwrap();
    assert!(
        count_box_hits(&out.frame, front, 12, |[r, g, b]| r > 110
            && r as i32 - g as i32 > 50
            && r as i32 - b as i32 > 50)
            >= 20
    );
    for _ in 0..17 {
        fps.step(&Action::Discrete(4));
    }
    assert!(fps.render_boxes().iter().filter(|b| b.class_id == e_cid).count() < 4);
}

#[test]
fn synth_loader_padding_flip_cache_varying_dims_and_custom_validation() {
    let (d_plain, d_boxed) = (TestDir::new("wb-plain"), TestDir::new("wb-boxed"));
    let (wp, wb) = (
        synth_boxed(d_plain.path(), "arena", 5, 10, 42, false),
        synth_boxed(d_boxed.path(), "arena", 5, 10, 42, true),
    );
    assert!(
        !world_boxes_path(d_plain.path(), "train").unwrap().exists()
            && world_boxes_path(d_boxed.path(), "train").unwrap().exists()
            && wp.manifest == wb.manifest
    );
    let (ds_p, ds_b) = (open_world(d_plain.path()).unwrap(), open_world(d_boxed.path()).unwrap());
    let sc = ds_b.train.load_boxes().unwrap().unwrap();
    let train_arc: Arc<dyn WorldDataset> = Arc::new(ds_b.train.clone());

    let base = SequenceLoaderConfig {
        start_padding: StartPadding::RepeatFirst,
        shuffle: false,
        seed: 7,
        load_boxes: false,
        ..sequence_config(4, 3, 2, [64, 64])
    };
    let boxed_cfg = SequenceLoaderConfig { load_boxes: true, ..base.clone() };
    assert!(SequenceLoader::new(Arc::new(ds_p.train), boxed_cfg.clone()).unwrap().box_classes().is_none());

    let b_off = load_epoch(train_arc.clone(), base, 0);
    let l_on = SequenceLoader::new(train_arc.clone(), boxed_cfg.clone()).unwrap();
    assert_eq!(l_on.box_classes(), Some(sc.classes.as_slice()));
    let b_on = collect_epoch(&l_on, 0);
    assert_batches_bit_exact(
        &b_on,
        &load_epoch(train_arc.clone(), SequenceLoaderConfig { workers: 4, ..boxed_cfg.clone() }, 0),
        "workers",
    );
    assert!(b_off.iter().zip(&b_on).all(|(o, n)| o.frames == n.frames && o.meta == n.meta));
    for padding in [StartPadding::RepeatFirst, StartPadding::Zero] {
        let bs = load_epoch(
            train_arc.clone(),
            SequenceLoaderConfig { frame_stride: 2, start_padding: padding, ..boxed_cfg.clone() },
            0,
        );
        for b in &bs {
            let fb = b.frame_boxes.as_ref().unwrap();
            for (bi, m) in b.meta.iter().enumerate() {
                let gt = &sc.episodes[&m.episode_id];
                for slot in fb[bi].iter().take(m.padded_prefix) {
                    assert!(if padding == StartPadding::Zero { slot.is_empty() } else { slot == &gt[0] });
                }
                for (k, slot) in fb[bi][m.padded_prefix..b.shape[1]].iter().enumerate() {
                    assert_eq!(slot, &gt[m.start_frame + k * m.frame_stride]);
                }
            }
        }
    }
    let flip_bs = load_epoch(
        train_arc.clone(),
        SequenceLoaderConfig {
            augment: Some(SequenceAugmentConfig {
                flip_lr: 1.0,
                flip_action_map: Some(FlipActionMap::Discrete { perm: vec![0, 1, 2, 4, 3, 6, 5, 8, 7] }),
                ..Default::default()
            }),
            ..boxed_cfg.clone()
        },
        0,
    );
    for (o, f) in b_on.iter().zip(flip_bs) {
        for (wo, wf) in o.frame_boxes.as_ref().unwrap().iter().zip(f.frame_boxes.as_ref().unwrap()) {
            for (so, sf) in wo.iter().zip(wf) {
                assert_eq!(sf, &so.iter().map(FrameBox::flip_horizontal).collect::<Vec<_>>());
            }
        }
    }
    assert_seq_ram_parity(
        train_arc,
        SequenceLoaderConfig {
            frame_stride: 2,
            size: [96, 64],
            resize_mode: ResizeMode::Letterbox,
            ..boxed_cfg
        },
        0,
        "ram parity",
    );

    // Per-frame varying dims under Letterbox + custom sidecar validation.
    let d_var = TestDir::new("wb-var-dims");
    let mk_rect = |w, h, r: [i64; 4]| {
        let mut im = Image::new(w, h, [0; 3]);
        im.fill_rect(r[0], r[1], r[2], r[3], [255; 3]);
        Some(im)
    };
    write_loose_ep(
        &d_var.path().join("episodes/train/ep_mixed"),
        &[mk_rect(64, 64, [16, 16, 48, 48]), mk_rect(128, 64, [0, 16, 32, 48])],
        "{\"action\":0,\"reward\":0.0,\"done\":\"running\"}\n",
        None,
    );
    write_loose_train_manifest(d_var.path(), [64, 64], &["noop"], true, "episodes/train");
    save_world_boxes(
        d_var.path(),
        "train",
        &box_sidecar(
            &["obj"],
            [("ep_mixed", vec![vec![fb(0, 0.5, 0.5, 0.5, 0.5)], vec![fb(0, 0.125, 0.5, 0.25, 0.5)]])],
        ),
    )
    .unwrap();
    let loaded = open_world(d_var.path()).unwrap();
    let b = load_epoch(
        Arc::new(loaded.train),
        SequenceLoaderConfig {
            resize_mode: ResizeMode::Letterbox,
            start_padding: StartPadding::None,
            shuffle: false,
            load_boxes: true,
            cache: CacheMode::Ram,
            ..sequence_config(1, 1, 1, [128, 64])
        },
        0,
    )
    .remove(0);
    let bxs = b.frame_boxes.as_ref().unwrap();
    assert!((bxs[0][0][0].w - 0.25).abs() < 1e-4 && (bxs[0][1][0].cx - 0.125).abs() < 1e-4);

    let ep0 = || discrete_episode("ep0", vec![Image::new(16, 16, [0; 3]); 2], vec![0], None, None, None);
    let inner = (*discrete_world_ds([16, 16], &["noop"], false, false, vec![ep0()])).clone();
    let lcfg = SequenceLoaderConfig { load_boxes: true, ..sequence_config(1, 1, 1, [16, 16]) };
    let bad = TestWorld::new(
        Arc::new(inner.clone()),
        Some(box_sidecar(&["obj"], [("ep0", vec![vec![fb(5, 0.5, 0.5, 0.2, 0.2)], vec![]])])),
    );
    assert_err_contains(SequenceLoader::new(bad, lcfg.clone()), "class_id 5");
    let mut dup = inner;
    dup.episodes.push(ep0());
    let dup_ds = TestWorld::new(Arc::new(dup), Some(box_sidecar(&["obj"], [("ep0", vec![vec![], vec![]])])));
    assert_err_contains(SequenceLoader::new(dup_ds, lcfg), "duplicate episode id");
}
