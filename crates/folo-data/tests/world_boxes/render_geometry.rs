//! Regression tests for screen-space render-geometry boxes in `breakout`, `pong`, `shooter`, `fps3d`,
//! `flight3d`, and `racer3d`.

use folo_data::Image;
use folo_data::world::{Action, EnvConfig, FrameBox, create_env, env_entity_classes};

fn pixel_rgb(img: &Image, x: usize, y: usize) -> [u8; 3] {
    let off = (y * img.width as usize + x) * 3;
    [img.data[off], img.data[off + 1], img.data[off + 2]]
}

fn color_dist_l1(a: [u8; 3], b: [u8; 3]) -> i32 {
    (a[0] as i32 - b[0] as i32).abs() + (a[1] as i32 - b[1] as i32).abs() + (a[2] as i32 - b[2] as i32).abs()
}

/// Finds the tight `[x0, y0, x1, y1]` pixel bounding box matching `target_rgb` within `tol` (L1).
fn find_color_bbox(img: &Image, target_rgb: [u8; 3], tol: i32, y_min: usize) -> Option<[usize; 4]> {
    let (w, h) = (img.width as usize, img.height as usize);
    let (mut min_x, mut min_y) = (usize::MAX, usize::MAX);
    let (mut max_x, mut max_y) = (0usize, 0usize);
    for y in y_min..h {
        for x in 0..w {
            if color_dist_l1(pixel_rgb(img, x, y), target_rgb) <= tol {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    (min_x <= max_x && min_y <= max_y).then_some([min_x, min_y, max_x + 1, max_y + 1])
}

fn box_to_px_rect(b: &FrameBox, w: u32, h: u32) -> [f32; 4] {
    let (wf, hf) = (w as f32, h as f32);
    [(b.cx - b.w * 0.5) * wf, (b.cy - b.h * 0.5) * hf, (b.cx + b.w * 0.5) * wf, (b.cy + b.h * 0.5) * hf]
}

#[test]
fn breakout_render_boxes_match_rectangular_paddle_and_brick_pixels() {
    let cfg = EnvConfig { resolution: [128, 128], max_steps: 20, ..Default::default() };
    let mut env = create_env("breakout", cfg).unwrap();
    let out = env.reset(7);
    let boxes = env.render_boxes();
    let classes = env_entity_classes("breakout").unwrap();
    let paddle_cid = classes.iter().position(|&c| c == "paddle").unwrap() as u32;
    let brick_cid = classes.iter().position(|&c| c == "brick").unwrap() as u32;
    let ball_cid = classes.iter().position(|&c| c == "ball").unwrap() as u32;

    // Paddle is wide and thin (non-square rectangular box) matching rendered cyan pixels.
    let paddle = boxes.iter().find(|b| b.class_id == paddle_cid).expect("paddle box");
    assert!(paddle.w > paddle.h * 3.0, "breakout paddle must be wide rectangular, got {paddle:?}");
    let px_paddle = find_color_bbox(&out.frame, [30, 220, 240], 70, 0).expect("rendered cyan paddle");
    let bx_paddle = box_to_px_rect(paddle, 128, 128);
    assert!((bx_paddle[0] - px_paddle[0] as f32).abs() <= 2.0, "paddle x0 {bx_paddle:?} vs {px_paddle:?}");
    assert!((bx_paddle[1] - px_paddle[1] as f32).abs() <= 2.0, "paddle y0 {bx_paddle:?} vs {px_paddle:?}");
    assert!((bx_paddle[2] - px_paddle[2] as f32).abs() <= 2.0, "paddle x1 {bx_paddle:?} vs {px_paddle:?}");
    assert!((bx_paddle[3] - px_paddle[3] as f32).abs() <= 2.0, "paddle y1 {bx_paddle:?} vs {px_paddle:?}");

    // Every active brick is rectangular (wider than tall) and its centre pixel is bright brick colour.
    let bricks: Vec<&FrameBox> = boxes.iter().filter(|b| b.class_id == brick_cid).collect();
    assert_eq!(bricks.len(), 24, "4x6 brick grid should emit 24 active bricks on reset");
    for brick in &bricks {
        assert!(brick.w > brick.h * 1.5, "breakout brick must be rectangular (w > 1.5*h), got {brick:?}");
        let cx = (brick.cx * 128.0) as usize;
        let cy = (brick.cy * 128.0) as usize;
        let rgb = pixel_rgb(&out.frame, cx, cy);
        let max_ch = rgb[0].max(rgb[1]).max(rgb[2]);
        assert!(max_ch > 180, "brick box centre ({cx},{cy}) should hit bright brick pixel, got {rgb:?}");
    }

    // Ball box is square and hits rendered white-gold ball pixels.
    let ball = boxes.iter().find(|b| b.class_id == ball_cid).expect("ball box");
    assert!((ball.w - ball.h).abs() < 1e-5, "ball box must be square on square frame");
    let px_ball = find_color_bbox(&out.frame, [250, 240, 180], 70, 0).expect("rendered ball");
    let bx_ball = box_to_px_rect(ball, 128, 128);
    assert!((bx_ball[0] - px_ball[0] as f32).abs() <= 2.0);
    assert!((bx_ball[1] - px_ball[1] as f32).abs() <= 2.0);
    assert!((bx_ball[2] - px_ball[2] as f32).abs() <= 2.0);
    assert!((bx_ball[3] - px_ball[3] as f32).abs() <= 2.0);
}

#[test]
fn pong_render_boxes_match_tall_rectangular_paddles_and_ball_pixels() {
    let cfg = EnvConfig { resolution: [128, 128], max_steps: 20, ..Default::default() };
    let mut env = create_env("pong", cfg).unwrap();
    let out = env.reset(11);
    let boxes = env.render_boxes();
    let classes = env_entity_classes("pong").unwrap();
    let paddle_cid = classes.iter().position(|&c| c == "paddle").unwrap() as u32;
    let opp_cid = classes.iter().position(|&c| c == "opponent").unwrap() as u32;
    let ball_cid = classes.iter().position(|&c| c == "ball").unwrap() as u32;

    let player = boxes.iter().find(|b| b.class_id == paddle_cid).expect("player paddle box");
    let opp = boxes.iter().find(|b| b.class_id == opp_cid).expect("opponent paddle box");
    let ball = boxes.iter().find(|b| b.class_id == ball_cid).expect("ball box");

    // Both pong paddles are tall vertical rectangles (h > 3 * w).
    assert!(player.h > player.w * 3.0, "pong player paddle must be tall rectangular, got {player:?}");
    assert!(opp.h > opp.w * 3.0, "pong opponent paddle must be tall rectangular, got {opp:?}");

    let hud_cutoff = 16;
    let px_player = find_color_bbox(&out.frame, [30, 225, 245], 70, hud_cutoff).expect("rendered player");
    let bx_player = box_to_px_rect(player, 128, 128);
    assert!((bx_player[0] - px_player[0] as f32).abs() <= 2.0, "player {bx_player:?} vs {px_player:?}");
    assert!((bx_player[1] - px_player[1] as f32).abs() <= 2.0, "player {bx_player:?} vs {px_player:?}");
    assert!((bx_player[2] - px_player[2] as f32).abs() <= 2.0, "player {bx_player:?} vs {px_player:?}");
    assert!((bx_player[3] - px_player[3] as f32).abs() <= 2.0, "player {bx_player:?} vs {px_player:?}");

    let px_opp = find_color_bbox(&out.frame, [235, 65, 195], 70, hud_cutoff).expect("rendered opponent");
    let bx_opp = box_to_px_rect(opp, 128, 128);
    assert!((bx_opp[0] - px_opp[0] as f32).abs() <= 2.0, "opp {bx_opp:?} vs {px_opp:?}");
    assert!((bx_opp[1] - px_opp[1] as f32).abs() <= 2.0, "opp {bx_opp:?} vs {px_opp:?}");
    assert!((bx_opp[2] - px_opp[2] as f32).abs() <= 2.0, "opp {bx_opp:?} vs {px_opp:?}");
    assert!((bx_opp[3] - px_opp[3] as f32).abs() <= 2.0, "opp {bx_opp:?} vs {px_opp:?}");

    let px_ball = find_color_bbox(&out.frame, [250, 235, 65], 70, hud_cutoff).expect("rendered ball");
    let bx_ball = box_to_px_rect(ball, 128, 128);
    assert!((bx_ball[0] - px_ball[0] as f32).abs() <= 2.0);
    assert!((bx_ball[1] - px_ball[1] as f32).abs() <= 2.0);
}

#[test]
fn fps3d_render_boxes_match_screen_space_sprites_and_hide_when_turned_away_or_occluded() {
    let cfg = EnvConfig { resolution: [128, 128], max_steps: 64, ..Default::default() };
    let mut env = create_env("fps3d", cfg).unwrap();
    let out = env.reset(0);
    let classes = env_entity_classes("fps3d").unwrap();
    let enemy_cid = classes.iter().position(|&c| c == "enemy").unwrap() as u32;
    let player_cid = classes.iter().position(|&c| c == "player").unwrap() as u32;
    let aim_cid = classes.iter().position(|&c| c == "aim").unwrap() as u32;

    let init_boxes = env.render_boxes();
    // Screen-space render_boxes never emit top-down minimap `player` or `aim` markers.
    assert!(init_boxes.iter().all(|b| b.class_id != player_cid && b.class_id != aim_cid));

    // On reset, the lead enemy is placed directly ahead in the player's opening sightline near screen centre.
    let front_enemy = init_boxes
        .iter()
        .filter(|b| b.class_id == enemy_cid)
        .min_by(|a, b| (a.cx - 0.5).abs().total_cmp(&(b.cx - 0.5).abs()))
        .expect("lead enemy should be visible in front of camera on reset");
    assert!(
        (front_enemy.cx - 0.5).abs() < 0.15 && (front_enemy.cy - 0.5).abs() < 0.2,
        "lead enemy box should sit near screen centre, got {front_enemy:?}"
    );
    // Verify the projected enemy box actually contains rendered red enemy pixels (strong R >> G, B).
    let rect = box_to_px_rect(front_enemy, 128, 128);
    let mut red_hits = 0usize;
    for y in (rect[1].floor() as usize).max(12)..(rect[3].ceil() as usize).min(128) {
        for x in (rect[0].floor() as usize)..(rect[2].ceil() as usize).min(128) {
            let [r, g, b] = pixel_rgb(&out.frame, x, y);
            if r > 110 && r as i32 - g as i32 > 50 && r as i32 - b as i32 > 50 {
                red_hits += 1;
            }
        }
    }
    assert!(red_hits >= 20, "expected rendered red enemy pixels inside fps3d box {rect:?}, got {red_hits}");

    // Turning ~180 degrees away (17 discrete turn_right steps * 0.18 rad ~= 3.06 rad) removes the lead enemy
    // from screen-space render_boxes even though `state_info().entities` still lists all 4 alive enemies!
    let mut turned_away_boxes = Vec::new();
    let mut state_enemies_after = 0usize;
    let mut frame_after = out.frame;
    for _ in 0..17 {
        let step = env.step(&Action::Discrete(4)); // turn_right
        frame_after = step.frame;
        state_enemies_after = step.info.entities.iter().filter(|e| e.kind == "enemy" && e.active).count();
        turned_away_boxes = env.render_boxes();
    }
    assert_eq!(state_enemies_after, 4, "all 4 enemies are still alive in world state");
    assert!(
        turned_away_boxes.iter().filter(|b| b.class_id == enemy_cid).count() < state_enemies_after,
        "behind-camera / wall-occluded enemies must be omitted from fps3d render_boxes"
    );
    // Confirm the lead enemy is no longer near screen centre, and no box claims red pixels where none exist.
    for b in turned_away_boxes.iter().filter(|b| b.class_id == enemy_cid) {
        let r = box_to_px_rect(b, 128, 128);
        let mut hits = 0usize;
        for y in (r[1].floor() as usize).max(12)..(r[3].ceil() as usize).min(128) {
            for x in (r[0].floor() as usize)..(r[2].ceil() as usize).min(128) {
                let [rr, gg, bb] = pixel_rgb(&frame_after, x, y);
                if rr > 50 && rr > gg && rr > bb {
                    hits += 1;
                }
            }
        }
        assert!(hits > 0, "every emitted fps3d enemy box {r:?} must match visible rendered sprite pixels");
    }

    // Verify wall occlusion explicitly across seeds: every fps3d reset has 4 alive enemies + 4 pickups = 8
    // world sprites, yet some are behind the camera or occluded by corridor walls, so `render_boxes().len()`
    // is strictly less than 8 and matches only unoccluded visible sprites.
    let mut saw_occluded_reduction = false;
    let hud_cutoff = (128usize / 16 + 2) as f32;
    for seed in 0..6u64 {
        let _ = env.reset(seed);
        let rboxes = env.render_boxes();
        if rboxes.len() < 8 {
            saw_occluded_reduction = true;
        }
        assert!(rboxes.len() <= 8);
        for b in &rboxes {
            let rect = box_to_px_rect(b, 128, 128);
            assert!(
                rect[1] >= hud_cutoff - 1e-4,
                "fps3d render_boxes must exclude top HUD band (< {hud_cutoff}), got {rect:?}"
            );
        }
    }
    assert!(saw_occluded_reduction, "expected walls/FOV to hide off-screen or occluded fps3d sprites");
}

#[test]
fn shooter_render_boxes_match_tall_player_bullets_ship_and_aliens() {
    let cfg = EnvConfig { resolution: [128, 128], max_steps: 40, ..Default::default() };
    let mut env = create_env("shooter", cfg).unwrap();
    let _ = env.reset(5);
    // Fire a laser bolt (Discrete(3) = "fire").
    let out = env.step(&Action::Discrete(3));
    let boxes = env.render_boxes();
    let classes = env_entity_classes("shooter").unwrap();
    let player_cid = classes.iter().position(|&c| c == "player").unwrap() as u32;
    let enemy_cid = classes.iter().position(|&c| c == "enemy").unwrap() as u32;
    let pbolt_cid = classes.iter().position(|&c| c == "player_bullet").unwrap() as u32;

    // Tall rectangular player laser bolt matches rendered yellow-green pixels `[215, 245, 55]`.
    let bolt = boxes.iter().find(|b| b.class_id == pbolt_cid).expect("fired player_bullet box");
    assert!(bolt.h > bolt.w * 2.0, "shooter player_bullet must be tall rectangular (h > 2*w), got {bolt:?}");
    let px_bolt = find_color_bbox(&out.frame, [215, 245, 55], 40, 16).expect("rendered player bolt");
    let bx_bolt = box_to_px_rect(bolt, 128, 128);
    assert!((bx_bolt[0] - px_bolt[0] as f32).abs() <= 2.0, "bolt {bx_bolt:?} vs {px_bolt:?}");
    assert!((bx_bolt[1] - px_bolt[1] as f32).abs() <= 2.0, "bolt {bx_bolt:?} vs {px_bolt:?}");
    assert!((bx_bolt[2] - px_bolt[2] as f32).abs() <= 2.0, "bolt {bx_bolt:?} vs {px_bolt:?}");
    assert!((bx_bolt[3] - px_bolt[3] as f32).abs() <= 2.0, "bolt {bx_bolt:?} vs {px_bolt:?}");

    // Player cyan starship matches rendered cyan pixels `[30, 225, 245]`.
    let player = boxes.iter().find(|b| b.class_id == player_cid).expect("player box");
    let px_player = find_color_bbox(&out.frame, [30, 225, 245], 70, 16).expect("rendered player ship");
    let bx_player = box_to_px_rect(player, 128, 128);
    assert!((bx_player[0] - px_player[0] as f32).abs() <= 2.0, "ship {bx_player:?} vs {px_player:?}");
    assert!((bx_player[1] - px_player[1] as f32).abs() <= 2.0, "ship {bx_player:?} vs {px_player:?}");
    assert!((bx_player[2] - px_player[2] as f32).abs() <= 2.0, "ship {bx_player:?} vs {px_player:?}");
    assert!((bx_player[3] - px_player[3] as f32).abs() <= 2.0, "ship {bx_player:?} vs {px_player:?}");

    // Aliens are wider than tall (`rx = r * 1.1`, `ry = r * 0.9`) and cover bright alien pixels.
    let aliens: Vec<&FrameBox> = boxes.iter().filter(|b| b.class_id == enemy_cid).collect();
    assert_eq!(aliens.len(), 8);
    for a in aliens {
        assert!(a.w > a.h, "shooter alien diamond box should be wider than tall, got {a:?}");
        let cx = (a.cx * 128.0) as usize;
        let cy = (a.cy * 128.0) as usize;
        let rgb = pixel_rgb(&out.frame, cx, cy);
        assert!(rgb[0] > 180, "alien centre pixel ({cx},{cy}) should hit red/orange alien, got {rgb:?}");
    }
}

#[test]
fn flight3d_render_boxes_match_pillar_reticle_bolt_and_drop_offscreen_entities() {
    let cfg = EnvConfig { resolution: [128, 128], max_steps: 64, ..Default::default() };
    let mut env = create_env("flight3d", cfg).unwrap();
    let classes = env_entity_classes("flight3d").unwrap();
    let player_cid = classes.iter().position(|&c| c == "player").unwrap() as u32;
    let pillar_cid = classes.iter().position(|&c| c == "pillar").unwrap() as u32;
    let bolt_cid = classes.iter().position(|&c| c == "bolt").unwrap() as u32;

    let mut saw_pillar = false;
    let mut saw_bolt = false;
    let mut saw_offscreen_cull = false;

    for seed in 0..4u64 {
        let init = env.reset(seed);
        let init_boxes = env.render_boxes();
        let reticle = init_boxes.iter().find(|b| b.class_id == player_cid).expect("reticle player box");
        let px_ret = find_color_bbox(&init.frame, [40, 225, 245], 20, 20).expect("rendered cyan reticle");
        let bx_ret = box_to_px_rect(reticle, 128, 128);
        assert!((bx_ret[0] - px_ret[0] as f32).abs() <= 1.0, "reticle {bx_ret:?} vs {px_ret:?}");
        assert!((bx_ret[1] - px_ret[1] as f32).abs() <= 1.0, "reticle {bx_ret:?} vs {px_ret:?}");
        assert!((bx_ret[2] - px_ret[2] as f32).abs() <= 1.0, "reticle {bx_ret:?} vs {px_ret:?}");
        assert!((bx_ret[3] - px_ret[3] as f32).abs() <= 1.0, "reticle {bx_ret:?} vs {px_ret:?}");

        // On level reset (`roll == 0`), any unclipped pillar must be clearly taller than wide (`h > 1.8 * w`).
        for b in init_boxes.iter().filter(|b| b.class_id == pillar_cid) {
            let r = box_to_px_rect(b, 128, 128);
            if r[1] > 1.0 && r[3] < 127.0 && r[0] > 1.0 && r[2] < 127.0 && b.h > 0.08 {
                assert!(
                    b.h > b.w * 1.8,
                    "level unclipped flight3d pillar box should span floor-to-top height, got {b:?}"
                );
                saw_pillar = true;
            }
        }

        for step_i in 0..24 {
            // Alternate firing and banking hard left so bolts appear and some objects slide off-screen.
            let act = if step_i == 1 {
                Action::Discrete(5) // fire
            } else if step_i % 3 != 0 {
                Action::Discrete(1) // left
            } else {
                Action::Discrete(0)
            };
            let out = env.step(&act);
            let boxes = env.render_boxes();

            let active_state_count = out.info.entities.iter().filter(|e| e.active).count();
            if boxes.len() < active_state_count {
                saw_offscreen_cull = true;
            }
            // No projected box should ever be a degenerate border-clamped sliver with zero width/height.
            for b in &boxes {
                assert!(b.w > 0.0 && b.h > 0.0);
                if b.class_id == pillar_cid {
                    let r = box_to_px_rect(b, 128, 128);
                    if r[1] > 1.0 && r[3] < 127.0 && r[0] > 1.0 && r[2] < 127.0 {
                        let px_h = r[3] - r[1];
                        if px_h >= 8.0 {
                            assert!(
                                b.h > b.w,
                                "unclipped flight3d pillar box should remain taller than wide, got {b:?}"
                            );
                        } else {
                            assert!(
                                b.h >= b.w,
                                "unclipped distant flight3d pillar box should be at least as tall as wide, got {b:?}"
                            );
                        }
                    }
                }
                if b.class_id == bolt_cid && step_i == 1 {
                    let r = box_to_px_rect(b, 128, 128);
                    let mut bolt_px = 0usize;
                    for y in (r[1].floor() as usize)..(r[3].ceil() as usize).min(128) {
                        for x in (r[0].floor() as usize)..(r[2].ceil() as usize).min(128) {
                            if color_dist_l1(pixel_rgb(&out.frame, x, y), [215, 250, 65]) <= 30 {
                                bolt_px += 1;
                            }
                        }
                    }
                    assert!(
                        bolt_px > 0,
                        "freshly fired flight3d bolt box {r:?} must cover rendered bolt pixels"
                    );
                    saw_bolt = true;
                }
            }
            if out.done.is_done() {
                break;
            }
        }
    }
    assert!(saw_pillar, "expected to verify at least one unclipped flight3d pillar box");
    assert!(saw_bolt, "expected to verify at least one rendered flight3d blaster bolt box");
    assert!(
        saw_offscreen_cull,
        "expected unclamped flight3d render_boxes to drop off-screen entities instead of clamping to borders"
    );
}

#[test]
fn racer3d_render_boxes_omit_checkpoint_match_chase_car_and_align_boost_and_rivals() {
    let cfg = EnvConfig { resolution: [128, 128], max_steps: 80, ..Default::default() };
    let mut env = create_env("racer3d", cfg).unwrap();
    let classes = env_entity_classes("racer3d").unwrap();
    let player_cid = classes.iter().position(|&c| c == "player").unwrap() as u32;
    let cp_cid = classes.iter().position(|&c| c == "checkpoint").unwrap() as u32;
    let rival_cid = classes.iter().position(|&c| c == "rival").unwrap() as u32;
    let boost_cid = classes.iter().position(|&c| c == "boost").unwrap() as u32;

    let mut saw_rival = false;
    let mut saw_boost = false;

    for seed in 0..4u64 {
        let init = env.reset(seed);
        let init_boxes = env.render_boxes();

        // State info includes `"checkpoint"`, but render_boxes must NEVER emit unrendered `"checkpoint"`.
        assert!(init.info.entities.iter().any(|e| e.kind == "checkpoint"));
        assert!(init_boxes.iter().all(|b| b.class_id != cp_cid), "checkpoint must be omitted");

        // Player chase car is bottom-anchored and wider than tall, matching rendered red chase car pixels.
        let player = init_boxes.iter().find(|b| b.class_id == player_cid).expect("racer3d player box");
        assert!(player.w > player.h, "racer3d player chase car must be rectangular (w > h), got {player:?}");
        let px_car = find_color_bbox(&init.frame, [245, 75, 45], 40, 80).expect("rendered red chase car");
        let bx_car = box_to_px_rect(player, 128, 128);
        assert!((bx_car[0] - px_car[0] as f32).abs() <= 3.0, "car {bx_car:?} vs {px_car:?}");
        assert!((bx_car[1] - px_car[1] as f32).abs() <= 3.0, "car {bx_car:?} vs {px_car:?}");
        assert!((bx_car[2] - px_car[2] as f32).abs() <= 3.0, "car {bx_car:?} vs {px_car:?}");
        // Bottom of car sprite includes tires below red body; allow a few pixels for tires.
        assert!((bx_car[3] - px_car[3] as f32).abs() <= 8.0, "car {bx_car:?} vs {px_car:?}");

        for _ in 0..30 {
            let out = env.step(&Action::Continuous(vec![0.0, 0.8]));
            let boxes = env.render_boxes();
            assert!(boxes.iter().all(|b| b.class_id != cp_cid), "checkpoint must never be emitted");

            for b in &boxes {
                if b.class_id == rival_cid {
                    saw_rival = true;
                    let r = box_to_px_rect(b, 128, 128);
                    // Rivals are bottom-anchored; their box must sit below the sky horizon band.
                    assert!(r[3] > 20.0, "rival box should lie below top HUD, got {r:?}");
                }
                if b.class_id == boost_cid {
                    let r = box_to_px_rect(b, 128, 128);
                    let mut pad_hits = 0usize;
                    for y in (r[1].floor() as usize)..(r[3].ceil() as usize).min(128) {
                        for x in (r[0].floor() as usize)..(r[2].ceil() as usize).min(128) {
                            let rgb = pixel_rgb(&out.frame, x, y);
                            if color_dist_l1(rgb, [45, 240, 250]) <= 30
                                || color_dist_l1(rgb, [252, 224, 65]) <= 30
                            {
                                pad_hits += 1;
                            }
                        }
                    }
                    // If the pad isn't occluded by a foreground car sprite, it contains boost pixels.
                    if pad_hits > 0 {
                        saw_boost = true;
                    }
                }
            }
            if out.done.is_done() {
                break;
            }
        }
    }
    assert!(saw_rival, "expected to observe at least one visible racer3d rival box");
    assert!(saw_boost, "expected to observe at least one rendered racer3d boost pad matching its pixels");
}
