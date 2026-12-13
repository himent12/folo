use folo_data::check::{CheckOptions, check};
use folo_data::world::{
    ALL_ENV_NAMES, Action, ActionSpace, EntityState, EnvConfig, EpisodeTransitions, FlipActionMap, FrameBox,
    FrameCodec, InMemoryEpisode, InMemoryWorldDataset, Policy, PolicyKind, ResizeMode, ScriptedPolicy,
    SequenceAugmentConfig, SequenceLoader, SequenceLoaderConfig, StartPadding, WorldBoxSidecar, WorldDataset,
    WorldSplitConfig, WorldSynthConfig, create_env, entities_to_frame_boxes, env_entity_classes,
    export_world_split_to_yolo, load_world_boxes, open_world, pack_frames_to_fep, pack_world,
    packed_world_len, render_object_mask, save_world_boxes, split_world_dataset, world_boxes_path,
    write_world_synth,
};
use folo_data::{CacheMode, Image, ImageFormat, Result, Rng, Split, open, write_image};
use folo_test_support::TestDir;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

fn assert_valid_boxes(env: &str, classes: &[&str], boxes: &[FrameBox], ctx: &str) {
    for b in boxes {
        assert!((b.class_id as usize) < classes.len(), "{env} ({ctx}): class_id OOB");
        assert!(
            [b.cx, b.cy, b.w, b.h].iter().all(|v| v.is_finite())
                && b.w > 0.0
                && b.h > 0.0
                && b.w <= 1.0
                && b.h <= 1.0
        );
        let (x0, x1, y0, y1) = (b.cx - b.w * 0.5, b.cx + b.w * 0.5, b.cy - b.h * 0.5, b.cy + b.h * 0.5);
        assert!(x0 >= -1e-5 && y0 >= -1e-5 && x1 <= 1.0 + 1e-5 && y1 <= 1.0 + 1e-5, "{env} ({ctx}): {b:?}");
    }
}

fn px_rgb(img: &Image, x: usize, y: usize) -> [u8; 3] {
    let o = (y * img.width as usize + x) * 3;
    [img.data[o], img.data[o + 1], img.data[o + 2]]
}

fn l1_rgb(a: [u8; 3], b: [u8; 3]) -> i32 {
    (a[0] as i32 - b[0] as i32).abs() + (a[1] as i32 - b[1] as i32).abs() + (a[2] as i32 - b[2] as i32).abs()
}

fn color_bbox(img: &Image, rgb: [u8; 3], tol: i32, y_min: usize) -> Option<[usize; 4]> {
    let (w, h) = (img.width as usize, img.height as usize);
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
    for y in y_min..h {
        for x in 0..w {
            if l1_rgb(px_rgb(img, x, y), rgb) <= tol {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    (x0 <= x1 && y0 <= y1).then_some([x0, y0, x1 + 1, y1 + 1])
}

fn box_rect(b: &FrameBox, w: u32, h: u32) -> [f32; 4] {
    let (wf, hf) = (w as f32, h as f32);
    [(b.cx - b.w * 0.5) * wf, (b.cy - b.h * 0.5) * hf, (b.cx + b.w * 0.5) * wf, (b.cy + b.h * 0.5) * hf]
}

fn assert_rect_near(bx: [f32; 4], px: [usize; 4], tol: [f32; 4], ctx: &str) {
    for i in 0..4 {
        assert!((bx[i] - px[i] as f32).abs() <= tol[i], "{ctx}[{i}]: {bx:?} vs {px:?}");
    }
}

fn make_loose_world(root: &Path, splits: &[&str]) {
    let mut sy = String::new();
    for (si, &s) in splits.iter().enumerate() {
        let ep = root.join("episodes").join(s).join(format!("{s}-ep0"));
        std::fs::create_dir_all(ep.join("frames")).unwrap();
        for f in 0..2u8 {
            let img = Image { width: 32, height: 32, data: vec![40 + (si as u8) * 50 + f * 25; 32 * 32 * 3] };
            write_image(&img, &ep.join(format!("frames/{f:06}.png")), ImageFormat::Png).unwrap();
        }
        std::fs::write(ep.join("steps.jsonl"), "{\"action\":0,\"reward\":0.0,\"done\":\"running\"}\n")
            .unwrap();
        sy.push_str(&format!("  {s}:\n    - episodes/{s}\n"));
        let mut eps = BTreeMap::new();
        eps.insert(
            format!("{s}-ep0"),
            vec![
                vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.25, h: 0.25 }],
                vec![FrameBox { class_id: 1, cx: 0.3, cy: 0.6, w: 0.2, h: 0.3 }],
            ],
        );
        save_world_boxes(
            root,
            s,
            &WorldBoxSidecar { classes: vec!["paddle".into(), "ball".into()], episodes: eps },
        )
        .unwrap();
    }
    std::fs::write(
        root.join("world.yaml"),
        format!("format_version: 1\nstorage: frames\ncodec: png\nfps: 15.0\nresolution: [32, 32]\naction_space:\n  kind: discrete\n  names: [noop]\nhas_rewards: true\nhas_dones: true\nsplits:\n{sy}"),
    ).unwrap();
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
fn all_ten_envs_boxes_mask_and_sidecar_validation() {
    assert!(env_entity_classes("nonexistent_env").is_none());
    for &name in &ALL_ENV_NAMES {
        let classes = env_entity_classes(name).unwrap();
        assert!(!classes.is_empty() && env_entity_classes(&name.to_ascii_uppercase()) == Some(classes));
        let set: BTreeSet<&str> = classes.iter().copied().collect();
        assert_eq!(set.len(), classes.len());
        let mut env =
            create_env(name, EnvConfig { resolution: [64, 64], max_steps: 40, ..Default::default() })
                .unwrap();
        let space = env.action_space();
        let mut pol = ScriptedPolicy::new(PolicyKind::Expert);
        let mut rng = Rng::new(0xB0C5_0001 ^ name.len() as u64);
        for seed in 0..3u64 {
            pol.reset();
            let first = env.reset(seed);
            let res = env.resolution();
            let check = |ents: &[EntityState], rb: &[FrameBox], lbl: &str| {
                assert!(ents.iter().all(|e| set.contains(e.kind.as_str())), "{name} {lbl}");
                let b = entities_to_frame_boxes(ents, res, classes);
                assert_valid_boxes(name, classes, &b, lbl);
                assert_valid_boxes(name, classes, rb, lbl);
                b
            };
            assert!(!check(&first.info.entities, &env.render_boxes(), "reset").is_empty());
            assert!(!env.render_boxes().is_empty());
            let mut info = first.info;
            for step in 0..24 {
                let act = if name == "shooter" && step % 4 == 0 {
                    Action::Discrete(3)
                } else if name == "flight3d" && step % 4 == 0 {
                    Action::Discrete(5)
                } else {
                    pol.act(name, &space, &info, &mut rng)
                };
                let out = env.step(&act);
                let _ = check(&out.info.entities, &env.render_boxes(), "step");
                info = out.info;
                if out.done.is_done() {
                    break;
                }
            }
        }
    }

    // FrameBox array/flip & entity filtering edge cases.
    let b = FrameBox { class_id: 3, cx: 0.25, cy: 0.6, w: 0.2, h: 0.3 };
    assert_eq!(FrameBox::from_array(b.to_array()), b);
    let fl = b.flip_horizontal();
    assert!((fl.cx - 0.75).abs() < 1e-6 && (fl.flip_horizontal().cx - b.cx).abs() < 1e-6 && fl.class_id == 3);
    let mk = |id, kind: &str, x, y, radius, active| EntityState {
        id,
        kind: kind.into(),
        x,
        y,
        vx: 0.0,
        vy: 0.0,
        radius,
        color_rgb: [255; 3],
        active,
    };
    let ents = vec![
        mk(0, "player", 25.0, 50.0, 10.0, true),
        mk(1, "star", 0.0, 100.0, 10.0, true),
        mk(2, "player", 50.0, 50.0, 5.0, false),
        mk(3, "unknown", 50.0, 50.0, 5.0, true),
        mk(4, "star", -20.0, 50.0, 5.0, true),
        mk(5, "star", 50.0, 50.0, 0.0, true),
        mk(6, "star", f32::NAN, 50.0, 5.0, true),
    ];
    let boxes = entities_to_frame_boxes(&ents, [100, 100], &["player", "star"]);
    assert_eq!(boxes.len(), 2);
    assert_eq!((boxes[0].class_id, boxes[1].class_id), (0, 1));
    assert!(
        (boxes[0].cx - 0.25).abs() < 1e-6
            && (boxes[1].cx - 0.05).abs() < 1e-6
            && (boxes[1].cy - 0.95).abs() < 1e-6
    );
    assert!(entities_to_frame_boxes(&ents, [0, 100], &["player"]).is_empty());

    // render_object_mask: sharp, feathered determinism, overlap elementwise max, degenerate inputs.
    assert!(render_object_mask(&[], 16, 12, 3.0).iter().all(|&v| v == 0.0));
    assert!(render_object_mask(&[], 0, 10, 2.0).is_empty());
    let bm = FrameBox { class_id: 0, cx: 0.375, cy: 0.375, w: 0.25, h: 0.25 };
    let sharp = render_object_mask(&[bm], 16, 16, 0.0);
    for f in [-5.0, f32::NAN, f32::INFINITY] {
        assert_eq!(sharp, render_object_mask(&[bm], 16, 16, f));
    }
    for y in 0..16 {
        for x in 0..16 {
            assert_eq!(sharp[y * 16 + x], if (4..8).contains(&x) && (4..8).contains(&y) { 1.0 } else { 0.0 });
        }
    }
    let fa = render_object_mask(&[bm], 16, 16, 4.0);
    assert!(fa.iter().zip(render_object_mask(&[bm], 16, 16, 4.0)).all(|(x, y)| x.to_bits() == y.to_bits()));
    assert!(
        (fa[5 * 16 + 8] - 0.875 * 0.875).abs() < 1e-6
            && fa[5 * 16 + 8] > fa[5 * 16 + 9]
            && fa[5 * 16 + 12] == 0.0
    );
    let bm2 = FrameBox { class_id: 1, cx: 0.6875, cy: 0.375, w: 0.25, h: 0.25 };
    let (m1, m2) = (render_object_mask(&[bm], 16, 16, 4.0), render_object_mask(&[bm2], 16, 16, 4.0));
    let (cab, cba) =
        (render_object_mask(&[bm, bm2], 16, 16, 4.0), render_object_mask(&[bm2, bm], 16, 16, 4.0));
    for i in 0..256 {
        let e = m1[i].max(m2[i]).to_bits();
        assert_eq!((cab[i].to_bits(), cba[i].to_bits()), (e, e));
    }
    let deg = [
        FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.0, h: 0.2 },
        FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: -0.2, h: 0.2 },
        FrameBox { class_id: 0, cx: f32::NAN, cy: 0.5, w: 0.2, h: 0.2 },
        FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.2, h: f32::INFINITY },
        FrameBox { class_id: 0, cx: -2.0, cy: 0.5, w: 0.2, h: 0.2 },
    ];
    assert!(render_object_mask(&deg, 16, 16, 3.0).iter().all(|&v| v == 0.0));
    let mut mixed = deg.to_vec();
    mixed.push(bm);
    assert_eq!(render_object_mask(&mixed, 16, 16, 4.0), fa);

    // Sidecar save/load/validation/duplicate keys/traversal.
    let dir = TestDir::new("world-boxes-sidecar");
    assert!(load_world_boxes(dir.path(), "train").unwrap().is_none());
    assert!(load_world_boxes(dir.path(), "../evil").is_err());
    let mut eps = BTreeMap::new();
    eps.insert(
        "ep-000".into(),
        vec![vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 }], vec![]],
    );
    let sc = WorldBoxSidecar { classes: vec!["player".into(), "star".into()], episodes: eps };
    save_world_boxes(dir.path(), "train", &sc).unwrap();
    assert_eq!(load_world_boxes(dir.path(), "train").unwrap().unwrap(), sc);
    let mut bad = sc.clone();
    bad.episodes.get_mut("ep-000").unwrap()[0][0].class_id = 9;
    assert!(save_world_boxes(dir.path(), "val", &bad).is_err());
    let mut bad2 = sc;
    bad2.episodes.get_mut("ep-000").unwrap()[0][0].cx = 1.5;
    assert!(save_world_boxes(dir.path(), "val", &bad2).is_err());
    std::fs::write(
        dir.path().join("test_boxes.json"),
        r#"{"classes":["player"],"episodes":{"ep-000":[[],[]],"ep-000":[[],[]]}}"#,
    )
    .unwrap();
    assert!(load_world_boxes(dir.path(), "test").unwrap_err().to_string().contains("duplicate episode key"));
}

#[test]
fn render_geometry_boxes_match_pixels_for_2d_and_3d_envs() {
    let cid = |env: &str, cls: &str| {
        env_entity_classes(env).unwrap().iter().position(|&c| c == cls).unwrap() as u32
    };

    // breakout: wide paddle, 24 rectangular bricks, square ball.
    let mut env =
        create_env("breakout", EnvConfig { resolution: [128, 128], max_steps: 20, ..Default::default() })
            .unwrap();
    let out = env.reset(7);
    let boxes = env.render_boxes();
    let paddle = boxes.iter().find(|b| b.class_id == cid("breakout", "paddle")).unwrap();
    assert!(paddle.w > paddle.h * 3.0);
    assert_rect_near(
        box_rect(paddle, 128, 128),
        color_bbox(&out.frame, [30, 220, 240], 70, 0).unwrap(),
        [2.0; 4],
        "breakout paddle",
    );
    let bricks: Vec<_> = boxes.iter().filter(|b| b.class_id == cid("breakout", "brick")).collect();
    assert_eq!(bricks.len(), 24);
    assert!(bricks.iter().all(|b| b.w > b.h * 1.5
        && *px_rgb(&out.frame, (b.cx * 128.0) as usize, (b.cy * 128.0) as usize).iter().max().unwrap()
            > 180));
    let ball = boxes.iter().find(|b| b.class_id == cid("breakout", "ball")).unwrap();
    assert!((ball.w - ball.h).abs() < 1e-5);
    assert_rect_near(
        box_rect(ball, 128, 128),
        color_bbox(&out.frame, [250, 240, 180], 70, 0).unwrap(),
        [2.0; 4],
        "breakout ball",
    );

    // pong: tall paddles & ball.
    let mut env =
        create_env("pong", EnvConfig { resolution: [128, 128], max_steps: 20, ..Default::default() })
            .unwrap();
    let out = env.reset(11);
    let boxes = env.render_boxes();
    for (cls, rgb, tall) in [
        ("paddle", [30, 225, 245], true),
        ("opponent", [235, 65, 195], true),
        ("ball", [250, 235, 65], false),
    ] {
        let b = boxes.iter().find(|b| b.class_id == cid("pong", cls)).unwrap();
        if tall {
            assert!(b.h > b.w * 3.0);
        }
        assert_rect_near(box_rect(b, 128, 128), color_bbox(&out.frame, rgb, 70, 16).unwrap(), [2.0; 4], cls);
    }

    // shooter: tall player_bullet, player ship, 8 wide aliens.
    let mut env =
        create_env("shooter", EnvConfig { resolution: [128, 128], max_steps: 40, ..Default::default() })
            .unwrap();
    let _ = env.reset(5);
    let out = env.step(&Action::Discrete(3));
    let boxes = env.render_boxes();
    let bolt = boxes.iter().find(|b| b.class_id == cid("shooter", "player_bullet")).unwrap();
    assert!(bolt.h > bolt.w * 2.0);
    assert_rect_near(
        box_rect(bolt, 128, 128),
        color_bbox(&out.frame, [215, 245, 55], 40, 16).unwrap(),
        [2.0; 4],
        "shooter bolt",
    );
    let ship = boxes.iter().find(|b| b.class_id == cid("shooter", "player")).unwrap();
    assert_rect_near(
        box_rect(ship, 128, 128),
        color_bbox(&out.frame, [30, 225, 245], 70, 16).unwrap(),
        [2.0; 4],
        "shooter ship",
    );
    let aliens: Vec<_> = boxes.iter().filter(|b| b.class_id == cid("shooter", "enemy")).collect();
    assert_eq!(aliens.len(), 8);
    assert!(
        aliens
            .iter()
            .all(|a| a.w > a.h
                && px_rgb(&out.frame, (a.cx * 128.0) as usize, (a.cy * 128.0) as usize)[0] > 180)
    );

    // fps3d: visible enemy matches red pixels, hides when turned away, omits player/aim & HUD band, wall occlusion.
    let mut env =
        create_env("fps3d", EnvConfig { resolution: [128, 128], max_steps: 64, ..Default::default() })
            .unwrap();
    let out = env.reset(0);
    let (e_cid, p_cid, a_cid) = (cid("fps3d", "enemy"), cid("fps3d", "player"), cid("fps3d", "aim"));
    let ib = env.render_boxes();
    assert!(ib.iter().all(|b| b.class_id != p_cid && b.class_id != a_cid));
    let front = ib
        .iter()
        .filter(|b| b.class_id == e_cid)
        .min_by(|a, b| (a.cx - 0.5).abs().total_cmp(&(b.cx - 0.5).abs()))
        .unwrap();
    assert!((front.cx - 0.5).abs() < 0.15 && (front.cy - 0.5).abs() < 0.2);
    let r = box_rect(front, 128, 128);
    let mut red_hits = 0;
    for y in (r[1].floor() as usize).max(12)..(r[3].ceil() as usize).min(128) {
        for x in (r[0].floor() as usize)..(r[2].ceil() as usize).min(128) {
            let [rr, gg, bb] = px_rgb(&out.frame, x, y);
            if rr > 110 && rr as i32 - gg as i32 > 50 && rr as i32 - bb as i32 > 50 {
                red_hits += 1;
            }
        }
    }
    assert!(red_hits >= 20);
    for _ in 0..17 {
        env.step(&Action::Discrete(4));
    }
    assert!(env.render_boxes().iter().filter(|b| b.class_id == e_cid).count() < 4);
    let mut saw_occ = false;
    let hud_cutoff = (128usize / 16 + 2) as f32;
    for seed in 0..6u64 {
        let _ = env.reset(seed);
        let rb = env.render_boxes();
        saw_occ |= rb.len() < 8;
        assert!(rb.len() <= 8 && rb.iter().all(|b| box_rect(b, 128, 128)[1] >= hud_cutoff - 1e-4));
    }
    assert!(saw_occ);

    // flight3d: reticle, tall pillars, fired bolt pixels, and offscreen culling.
    let mut env =
        create_env("flight3d", EnvConfig { resolution: [128, 128], max_steps: 64, ..Default::default() })
            .unwrap();
    let (fp_cid, pil_cid, blt_cid) =
        (cid("flight3d", "player"), cid("flight3d", "pillar"), cid("flight3d", "bolt"));
    let (mut saw_pil, mut saw_blt, mut saw_cull) = (false, false, false);
    for seed in 0..4u64 {
        let init = env.reset(seed);
        let ib = env.render_boxes();
        let ret = ib.iter().find(|b| b.class_id == fp_cid).unwrap();
        assert_rect_near(
            box_rect(ret, 128, 128),
            color_bbox(&init.frame, [40, 225, 245], 20, 20).unwrap(),
            [1.0; 4],
            "reticle",
        );
        for b in ib.iter().filter(|b| b.class_id == pil_cid) {
            let r = box_rect(b, 128, 128);
            if r[0] > 1.0 && r[1] > 1.0 && r[2] < 127.0 && r[3] < 127.0 && b.h > 0.08 {
                assert!(b.h > b.w * 1.8);
                saw_pil = true;
            }
        }
        for s in 0..24 {
            let act = if s == 1 {
                Action::Discrete(5)
            } else if s % 3 != 0 {
                Action::Discrete(1)
            } else {
                Action::Discrete(0)
            };
            let out = env.step(&act);
            let bs = env.render_boxes();
            saw_cull |= bs.len() < out.info.entities.iter().filter(|e| e.active).count();
            for b in &bs {
                if b.class_id == blt_cid && s == 1 {
                    let r = box_rect(b, 128, 128);
                    let hits = ((r[1].floor() as usize)..(r[3].ceil() as usize).min(128))
                        .flat_map(|y| {
                            ((r[0].floor() as usize)..(r[2].ceil() as usize).min(128)).map(move |x| (x, y))
                        })
                        .filter(|&(x, y)| l1_rgb(px_rgb(&out.frame, x, y), [215, 250, 65]) <= 30)
                        .count();
                    assert!(hits > 0);
                    saw_blt = true;
                }
            }
            if out.done.is_done() {
                break;
            }
        }
    }
    assert!(saw_pil && saw_blt && saw_cull);

    // racer3d: omits checkpoint, chase car matches red pixels, rivals & boost pads align.
    let mut env =
        create_env("racer3d", EnvConfig { resolution: [128, 128], max_steps: 80, ..Default::default() })
            .unwrap();
    let (rp_cid, cp_cid, rv_cid, bs_cid) = (
        cid("racer3d", "player"),
        cid("racer3d", "checkpoint"),
        cid("racer3d", "rival"),
        cid("racer3d", "boost"),
    );
    let (mut saw_rv, mut saw_bs) = (false, false);
    for seed in 0..4u64 {
        let init = env.reset(seed);
        let ib = env.render_boxes();
        assert!(
            init.info.entities.iter().any(|e| e.kind == "checkpoint")
                && ib.iter().all(|b| b.class_id != cp_cid)
        );
        let car = ib.iter().find(|b| b.class_id == rp_cid).unwrap();
        assert!(car.w > car.h);
        assert_rect_near(
            box_rect(car, 128, 128),
            color_bbox(&init.frame, [245, 75, 45], 40, 80).unwrap(),
            [3.0, 3.0, 3.0, 8.0],
            "racer car",
        );
        for _ in 0..30 {
            let out = env.step(&Action::Continuous(vec![0.0, 0.8]));
            let bs = env.render_boxes();
            assert!(bs.iter().all(|b| b.class_id != cp_cid));
            for b in &bs {
                if b.class_id == rv_cid {
                    assert!(box_rect(b, 128, 128)[3] > 20.0);
                    saw_rv = true;
                }
                if b.class_id == bs_cid {
                    let r = box_rect(b, 128, 128);
                    let hits = ((r[1].floor() as usize)..(r[3].ceil() as usize).min(128))
                        .flat_map(|y| {
                            ((r[0].floor() as usize)..(r[2].ceil() as usize).min(128)).map(move |x| (x, y))
                        })
                        .filter(|&(x, y)| {
                            let c = px_rgb(&out.frame, x, y);
                            l1_rgb(c, [45, 240, 250]) <= 30 || l1_rgb(c, [252, 224, 65]) <= 30
                        })
                        .count();
                    saw_bs |= hits > 0;
                }
            }
            if out.done.is_done() {
                break;
            }
        }
    }
    assert!(saw_rv && saw_bs);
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
    fn get_frame(&self, ep: usize, f: usize) -> Result<Image> {
        self.inner.get_frame(ep, f)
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

fn load_epoch(ds: Arc<dyn WorldDataset>, cfg: SequenceLoaderConfig) -> Vec<folo_data::world::SequenceBatch> {
    SequenceLoader::new(ds, cfg).unwrap().epoch(0).map(Result::unwrap).collect()
}

#[test]
fn synth_loader_padding_flip_cache_varying_dims_and_custom_validation() {
    let (d_plain, d_boxed) = (TestDir::new("wb-plain"), TestDir::new("wb-boxed"));
    let wp = synth_boxed(d_plain.path(), "arena", 5, 10, 42, false);
    let wb = synth_boxed(d_boxed.path(), "arena", 5, 10, 42, true);
    assert!(!world_boxes_path(d_plain.path(), "train").unwrap().exists());
    assert!(world_boxes_path(d_boxed.path(), "train").unwrap().exists() && wp.manifest == wb.manifest);
    for rel in wp.manifest.splits.train.iter().chain(&wp.manifest.splits.val) {
        assert_eq!(
            std::fs::read(d_plain.path().join(rel)).unwrap(),
            std::fs::read(d_boxed.path().join(rel)).unwrap()
        );
    }
    let (ds_p, ds_b) = (open_world(d_plain.path()).unwrap(), open_world(d_boxed.path()).unwrap());
    assert!(ds_p.train.load_boxes().unwrap().is_none());
    let sc = ds_b.train.load_boxes().unwrap().unwrap();
    let train_arc: Arc<dyn WorldDataset> = Arc::new(ds_b.train.clone());

    let base = SequenceLoaderConfig {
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
    let legacy = SequenceLoader::new(
        Arc::new(ds_p.train.clone()),
        SequenceLoaderConfig { load_boxes: true, ..base.clone() },
    )
    .unwrap();
    assert!(legacy.box_classes().is_none() && legacy.epoch(0).all(|b| b.unwrap().frame_boxes.is_none()));

    let b_off = load_epoch(train_arc.clone(), base.clone());
    let l_on =
        SequenceLoader::new(train_arc.clone(), SequenceLoaderConfig { load_boxes: true, ..base.clone() })
            .unwrap();
    assert_eq!(l_on.box_classes(), Some(sc.classes.as_slice()));
    let b_on: Vec<_> = l_on.epoch(0).map(Result::unwrap).collect();
    assert_eq!(
        b_on,
        load_epoch(train_arc.clone(), SequenceLoaderConfig { load_boxes: true, workers: 4, ..base.clone() })
    );
    for (o, n) in b_off.iter().zip(&b_on) {
        assert!(o.frame_boxes.is_none() && o.frames == n.frames && o.meta == n.meta);
        let fb = n.frame_boxes.as_ref().unwrap();
        for (bi, m) in n.meta.iter().enumerate() {
            let gt = &sc.episodes[&m.episode_id];
            for slot in fb[bi].iter().take(m.padded_prefix) {
                assert_eq!(slot, &gt[0]);
            }
            for (k, slot) in fb[bi][m.padded_prefix..n.shape[1]].iter().enumerate() {
                assert_eq!(slot, &gt[m.start_frame + k * m.frame_stride]);
            }
        }
    }

    for padding in [StartPadding::RepeatFirst, StartPadding::Zero] {
        let mut saw_pad = false;
        for b in load_epoch(
            train_arc.clone(),
            SequenceLoaderConfig {
                frame_stride: 2,
                start_padding: padding,
                load_boxes: true,
                ..base.clone()
            },
        ) {
            let fb = b.frame_boxes.as_ref().unwrap();
            for (bi, m) in b.meta.iter().enumerate() {
                let gt = &sc.episodes[&m.episode_id];
                saw_pad |= m.padded_prefix > 0;
                for slot in fb[bi].iter().take(m.padded_prefix) {
                    if padding == StartPadding::Zero {
                        assert!(slot.is_empty());
                    } else {
                        assert_eq!(slot, &gt[0]);
                    }
                }
                for (k, slot) in fb[bi][m.padded_prefix..b.shape[1]].iter().enumerate() {
                    assert_eq!(slot, &gt[m.start_frame + k * 2]);
                }
            }
        }
        assert!(saw_pad);
    }
    let flip_batches = load_epoch(
        train_arc.clone(),
        SequenceLoaderConfig {
            load_boxes: true,
            augment: Some(SequenceAugmentConfig {
                hsv: [0.0; 3],
                flip_lr: 1.0,
                flip_action_map: Some(FlipActionMap::Discrete { perm: vec![0, 1, 2, 4, 3, 6, 5, 8, 7] }),
            }),
            ..base.clone()
        },
    );
    for (o, f) in b_on.iter().zip(flip_batches) {
        for (wo, wf) in o.frame_boxes.as_ref().unwrap().iter().zip(f.frame_boxes.as_ref().unwrap()) {
            for (so, sf) in wo.iter().zip(wf) {
                assert_eq!(sf, &so.iter().map(FrameBox::flip_horizontal).collect::<Vec<_>>());
            }
        }
    }
    for resize_mode in [ResizeMode::Letterbox, ResizeMode::CenterCrop] {
        let cfg = SequenceLoaderConfig {
            frame_stride: 2,
            size: [96, 64],
            resize_mode,
            load_boxes: true,
            ..base.clone()
        };
        assert_eq!(
            load_epoch(train_arc.clone(), cfg.clone()),
            load_epoch(train_arc.clone(), SequenceLoaderConfig { cache: CacheMode::Ram, ..cfg })
        );
    }

    // Loose episode with per-frame varying dims under Letterbox (cached & uncached).
    let d_var = TestDir::new("wb-var-dims");
    let ep_d = d_var.path().join("episodes/train/ep_mixed");
    std::fs::create_dir_all(ep_d.join("frames")).unwrap();
    let mk_rect = |w, h, r: [i64; 4]| {
        let mut im = Image::new(w, h, [0; 3]);
        im.fill_rect(r[0], r[1], r[2], r[3], [255; 3]);
        im
    };
    write_image(&mk_rect(64, 64, [16, 16, 48, 48]), &ep_d.join("frames/000000.png"), ImageFormat::Png)
        .unwrap();
    write_image(&mk_rect(128, 64, [0, 16, 32, 48]), &ep_d.join("frames/000001.png"), ImageFormat::Png)
        .unwrap();
    std::fs::write(ep_d.join("steps.jsonl"), "{\"action\":0,\"reward\":0.0,\"done\":\"running\"}\n").unwrap();
    std::fs::write(d_var.path().join("world.yaml"), "format_version: 1\nstorage: frames\ncodec: png\nfps: 15.0\nresolution: [64, 64]\naction_space:\n  kind: discrete\n  names: [noop]\nhas_rewards: true\nhas_dones: true\nsplits:\n  train:\n    - episodes/train\n").unwrap();
    let mut eps = BTreeMap::new();
    eps.insert(
        "ep_mixed".into(),
        vec![
            vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.5, h: 0.5 }],
            vec![FrameBox { class_id: 0, cx: 0.125, cy: 0.5, w: 0.25, h: 0.5 }],
        ],
    );
    save_world_boxes(d_var.path(), "train", &WorldBoxSidecar { classes: vec!["obj".into()], episodes: eps })
        .unwrap();
    let loaded = open_world(d_var.path()).unwrap();
    for cache in [CacheMode::None, CacheMode::Ram] {
        let b = SequenceLoader::new(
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
                cache,
                ..Default::default()
            },
        )
        .unwrap()
        .epoch(0)
        .next()
        .unwrap()
        .unwrap();
        let fb = b.frame_boxes.as_ref().unwrap();
        assert!((fb[0][0][0].cx - 0.5).abs() < 1e-4 && (fb[0][0][0].w - 0.25).abs() < 1e-4);
        assert!((fb[0][1][0].cx - 0.125).abs() < 1e-4 && (fb[0][1][0].w - 0.25).abs() < 1e-4);
        assert!(b.frames[3 * 128 * 64 + 32 * 128 + 16] > 0.9);
    }

    // Custom sidecar validation & duplicate episode ID rejection.
    let ep0 = || InMemoryEpisode {
        id: "ep0".into(),
        frames: vec![Image::new(16, 16, [0; 3]); 2],
        transitions: EpisodeTransitions {
            actions_discrete: vec![0],
            actions_continuous: vec![],
            rewards: None,
            dones: None,
        },
        meta_json: None,
    };
    let inner = InMemoryWorldDataset {
        split: Split::Train,
        action_space: ActionSpace::Discrete { names: vec!["noop".into()] },
        fps: 15.0,
        resolution: [16, 16],
        has_rewards: false,
        has_dones: false,
        episodes: vec![ep0()],
    };
    let lcfg = SequenceLoaderConfig {
        batch_size: 1,
        context_len: 1,
        rollout_len: 1,
        size: [16, 16],
        workers: 0,
        load_boxes: true,
        ..Default::default()
    };
    let mut bad_e = BTreeMap::new();
    bad_e
        .insert("ep0".into(), vec![vec![FrameBox { class_id: 5, cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 }], vec![]]);
    assert!(
        SequenceLoader::new(
            Arc::new(CustomBoxedDataset {
                inner: inner.clone(),
                sidecar: WorldBoxSidecar { classes: vec!["obj".into()], episodes: bad_e }
            }),
            lcfg.clone()
        )
        .err()
        .unwrap()
        .to_string()
        .contains("class_id 5")
    );
    let mut dup_inner = inner;
    dup_inner.episodes.push(ep0());
    let mut ok_e = BTreeMap::new();
    ok_e.insert("ep0".into(), vec![vec![], vec![]]);
    assert!(
        SequenceLoader::new(
            Arc::new(CustomBoxedDataset {
                inner: dup_inner,
                sidecar: WorldBoxSidecar { classes: vec!["obj".into()], episodes: ok_e }
            }),
            lcfg
        )
        .err()
        .unwrap()
        .to_string()
        .contains("duplicate episode id")
    );
}

#[test]
fn export_yolo_rollback_validation_locking_and_sidecar_preservation() {
    // 1. Clean single & multi-split YOLO export.
    let (w_dir, y1, y2) = (TestDir::new("wb-y-src"), TestDir::new("wb-y1"), TestDir::new("wb-y2"));
    synth_boxed(w_dir.path(), "breakout", 5, 12, 123, true);
    let n1 = export_world_split_to_yolo(w_dir.path(), "train", y1.path(), 2).unwrap();
    assert!(n1 > 0 && check(y1.path(), &CheckOptions::default()).unwrap().issues.is_empty());
    assert_eq!(open(y1.path()).unwrap().classes, vec!["paddle", "ball", "brick"]);
    let nt = export_world_split_to_yolo(w_dir.path(), "train", y2.path(), 3).unwrap();
    let nv = export_world_split_to_yolo(w_dir.path(), "val", y2.path(), 3).unwrap();
    assert!(export_world_split_to_yolo(w_dir.path(), "train", y2.path(), 3).is_err());
    assert!(export_world_split_to_yolo(w_dir.path(), "test", y2.path(), 0).is_err());
    assert_eq!(open(y2.path()).unwrap().split_sizes(), [nt, nv, 0]);
    assert!(check(y2.path(), &CheckOptions::default()).unwrap().issues.is_empty());

    // 2. Rollback on corrupt frame (incremental + fresh) + retry succeeds.
    let (lw, out_rb) = (TestDir::new("wb-rb-src"), TestDir::new("wb-rb-out"));
    make_loose_world(lw.path(), &["train", "val", "test"]);
    assert_eq!(export_world_split_to_yolo(lw.path(), "train", out_rb.path(), 1).unwrap(), 2);
    let yaml_before = std::fs::read_to_string(out_rb.path().join("data.yaml")).unwrap();
    let vf1 = lw.path().join("episodes/val/val-ep0/frames/000001.png");
    let good = std::fs::read(&vf1).unwrap();
    std::fs::write(&vf1, b"corrupt").unwrap();
    assert!(export_world_split_to_yolo(lw.path(), "val", out_rb.path(), 1).is_err());
    assert!(
        !out_rb.path().join("images/val").exists()
            && std::fs::read_to_string(out_rb.path().join("data.yaml")).unwrap() == yaml_before
    );
    std::fs::write(&vf1, &good).unwrap();
    assert_eq!(export_world_split_to_yolo(lw.path(), "val", out_rb.path(), 1).unwrap(), 2);
    assert!(check(out_rb.path(), &CheckOptions::default()).unwrap().issues.is_empty());

    // 3. Fresh test-only, stray images/val dir, unsupported yaml layouts, empty train dir, lockfile & race.
    let d_test = TestDir::new("wb-fresh-test");
    assert!(
        export_world_split_to_yolo(lw.path(), "test", d_test.path(), 1).is_err()
            && !d_test.path().join("data.yaml").exists()
    );
    let d_inc = TestDir::new("wb-inc");
    export_world_split_to_yolo(lw.path(), "train", d_inc.path(), 1).unwrap();
    std::fs::create_dir_all(d_inc.path().join("images/val")).unwrap();
    export_world_split_to_yolo(lw.path(), "test", d_inc.path(), 1).unwrap();
    assert!(!std::fs::read_to_string(d_inc.path().join("data.yaml")).unwrap().contains("val:"));
    for yaml in [
        "train: train.txt\nnames: [paddle, ball]\n",
        "train: images/train\nvalid: images/val\nnames: [paddle, ball]\n",
        "path: ../x\ntrain: images/train\nnames: [paddle, ball]\n",
    ] {
        let d = TestDir::new("wb-bad-yaml");
        std::fs::write(d.path().join("data.yaml"), yaml).unwrap();
        assert!(
            export_world_split_to_yolo(lw.path(), "val", d.path(), 1).is_err()
                && !d.path().join("images").exists()
        );
    }
    let d_et = TestDir::new("wb-empty-train");
    std::fs::write(d_et.path().join("data.yaml"), "train: images/train\nnames:\n  0: paddle\n  1: ball\n")
        .unwrap();
    assert!(export_world_split_to_yolo(lw.path(), "test", d_et.path(), 1).is_err());
    std::fs::create_dir_all(d_et.path().join("images/train")).unwrap();
    std::fs::write(d_et.path().join("images/train/README.txt"), "x").unwrap();
    assert!(export_world_split_to_yolo(lw.path(), "test", d_et.path(), 1).is_err());
    write_image(&Image::new(16, 16, [80; 3]), &d_et.path().join("images/train/a.png"), ImageFormat::Png)
        .unwrap();
    assert_eq!(export_world_split_to_yolo(lw.path(), "test", d_et.path(), 1).unwrap(), 2);

    // Lockfile enforcement & multi-thread race.
    let d_lk = TestDir::new("wb-lock");
    export_world_split_to_yolo(lw.path(), "train", d_lk.path(), 1).unwrap();
    let lock = d_lk.path().join(".folo-export.lock");
    assert!(!lock.exists());
    std::fs::write(&lock, "pid=999\n").unwrap();
    assert!(
        export_world_split_to_yolo(lw.path(), "val", d_lk.path(), 1)
            .unwrap_err()
            .to_string()
            .contains(".folo-export.lock")
            && lock.exists()
    );
    std::fs::remove_file(&lock).unwrap();
    let bar = Arc::new(std::sync::Barrier::new(2));
    let spawn = |split: &'static str, b: Arc<std::sync::Barrier>| {
        let (src, dst) = (lw.path().to_path_buf(), d_lk.path().to_path_buf());
        std::thread::spawn(move || {
            b.wait();
            export_world_split_to_yolo(&src, split, &dst, 1)
        })
    };
    let (h1, h2) = (spawn("val", bar.clone()), spawn("test", bar));
    let (r1, r2) = (h1.join().unwrap(), h2.join().unwrap());
    assert!((r1.is_ok() || r2.is_ok()) && !lock.exists());
    assert!(check(d_lk.path(), &CheckOptions::default()).unwrap().issues.is_empty());

    // Duplicate episode IDs rejected in export.
    let (d_dup, d_dup_out) = (TestDir::new("wb-dup"), TestDir::new("wb-dup-out"));
    for sub in ["a", "b"] {
        let ep = d_dup.path().join("episodes").join(sub).join("dup_ep");
        std::fs::create_dir_all(ep.join("frames")).unwrap();
        for f in 0..2 {
            write_image(
                &Image::new(16, 16, [42; 3]),
                &ep.join(format!("frames/{f:06}.png")),
                ImageFormat::Png,
            )
            .unwrap();
        }
        std::fs::write(ep.join("steps.jsonl"), "{\"action\":0,\"reward\":0.0,\"done\":\"running\"}\n")
            .unwrap();
    }
    std::fs::write(d_dup.path().join("world.yaml"), "format_version: 1\nstorage: frames\ncodec: png\nfps: 15.0\nresolution: [16, 16]\naction_space:\n  kind: discrete\n  names: [noop]\nhas_rewards: true\nhas_dones: true\nsplits:\n  train:\n    - episodes/a\n    - episodes/b\n").unwrap();
    let mut deps = BTreeMap::new();
    deps.insert("dup_ep".into(), vec![vec![], vec![]]);
    save_world_boxes(d_dup.path(), "train", &WorldBoxSidecar { classes: vec!["obj".into()], episodes: deps })
        .unwrap();
    assert!(
        export_world_split_to_yolo(d_dup.path(), "train", d_dup_out.path(), 1)
            .unwrap_err()
            .to_string()
            .contains("duplicate episode id")
    );

    // 4. Sidecar preservation across pack_frames_to_fep, pack_world, split_world_dataset + escaping symlink rejection.
    let (fep_d, unp_d, resplit_d) =
        (TestDir::new("wb-fep"), TestDir::new("wb-unp"), TestDir::new("wb-split"));
    pack_frames_to_fep(lw.path(), fep_d.path(), FrameCodec::RawRgb24, 90, None).unwrap();
    let pds = open_world(fep_d.path()).unwrap();
    assert_eq!(pds.train.load_boxes().unwrap(), load_world_boxes(lw.path(), "train").unwrap());
    let mut tar_bytes = Vec::new();
    assert_eq!(pack_world(&pds, &mut tar_bytes).unwrap(), packed_world_len(&pds).unwrap());
    tar::Archive::new(tar_bytes.as_slice()).unpack(unp_d.path()).unwrap();
    assert_eq!(open_world(unp_d.path()).unwrap().val.load_boxes().unwrap(), pds.val.load_boxes().unwrap());

    let src_ds = open_world(w_dir.path()).unwrap();
    let mut orig_all = src_ds.train.load_boxes().unwrap().unwrap().episodes;
    orig_all.extend(src_ds.val.load_boxes().unwrap().unwrap().episodes);
    split_world_dataset(
        &src_ds,
        resplit_d.path(),
        &WorldSplitConfig { train_ratio: 0.5, val_ratio: 0.33, test_ratio: 0.17, seed: 13 },
        FrameCodec::RawRgb24,
        90,
        None,
    )
    .unwrap();
    let dst_ds = open_world(resplit_d.path()).unwrap();
    for sp_kind in Split::ALL {
        let sp = dst_ds.split(sp_kind);
        if !sp.is_empty() {
            let sc = sp.load_boxes().unwrap().unwrap();
            for i in 0..sp.len() {
                assert_eq!(sc.episodes.get(sp.episode_id(i)), orig_all.get(sp.episode_id(i)));
            }
        }
    }

    // Escaping symlink/junction rejection.
    let (sym_w, outside, sym_out) =
        (TestDir::new("wb-sym"), TestDir::new("wb-out"), TestDir::new("wb-sym-fep"));
    make_loose_world(sym_w.path(), &["train"]);
    let sc_p = sym_w.path().join("train_boxes.json");
    let out_f = outside.path().join("secret.json");
    std::fs::copy(&sc_p, &out_f).unwrap();
    std::fs::remove_file(&sc_p).unwrap();
    #[cfg(unix)]
    assert!(std::os::unix::fs::symlink(&out_f, &sc_p).is_ok());
    #[cfg(windows)]
    assert!(
        std::os::windows::fs::symlink_file(&out_f, &sc_p).is_ok()
            || std::process::Command::new("cmd")
                .args(["/C", "mklink", "/J"])
                .arg(&sc_p)
                .arg(outside.path())
                .output()
                .is_ok_and(|o| o.status.success())
    );
    let sds = open_world(sym_w.path()).unwrap();
    assert!(packed_world_len(&sds).unwrap_err().to_string().contains("outside"));
    assert!(pack_world(&sds, &mut Vec::new()).unwrap_err().to_string().contains("outside"));
    assert!(
        pack_frames_to_fep(sym_w.path(), sym_out.path(), FrameCodec::RawRgb24, 90, None)
            .unwrap_err()
            .to_string()
            .contains("outside")
    );
    assert!(load_world_boxes(sym_w.path(), "train").unwrap_err().to_string().contains("outside"));
    let _ = std::fs::remove_file(&sc_p).or_else(|_| std::fs::remove_dir(&sc_p));
}
