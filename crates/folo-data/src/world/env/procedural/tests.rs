//! Unit tests for the deterministic procedural RL environment engine.

use super::*;
use crate::world::env::Environment;
use crate::world::types::{Action, ActionSpace, DoneFlag, event};

fn discrete(names: &[&str]) -> ActionSpace {
    ActionSpace::Discrete { names: names.iter().map(|&s| s.into()).collect() }
}

fn cont2(names: [&str; 2]) -> ActionSpace {
    ActionSpace::Continuous {
        dim: 2,
        names: names.map(Into::into).to_vec(),
        low: vec![-1.0; 2],
        high: vec![1.0; 2],
    }
}

fn wall(x: f32, y: f32, w: f32, h: f32, solid: bool, deadly: bool) -> ProceduralWall {
    ProceduralWall { x, y, w, h, solid, deadly }
}
fn no_rules() -> ProceduralRules {
    ProceduralRules { approach_class: None, contacts: Vec::new(), ..Default::default() }
}
fn single_spec(ent: ProceduralEntitySpec, rules: ProceduralRules) -> ProceduralEnvSpec {
    ProceduralEnvSpec { entities: vec![ent], rules, ..Default::default() }
}
fn run_env(spec: ProceduralEnvSpec, seed: u64) -> ProceduralEnv {
    let mut env = ProceduralEnv::new(spec).unwrap();
    env.reset(seed);
    env
}
fn ent(cls: &str, spawn_region: ProceduralSpawnRegion) -> ProceduralEntitySpec {
    ProceduralEntitySpec { class_name: cls.into(), count: 1, spawn_region, ..Default::default() }
}
fn black_theme() -> ProceduralTheme {
    ProceduralTheme {
        style: ProceduralBackdrop::Plain,
        background: [0; 3],
        accent: [0; 3],
        wall_color: [0; 3],
    }
}
fn has_ev(out: &StepOut, mask: u32) -> bool {
    (out.info.events & mask) == mask
}

fn wall_spec(start_pos: [f32; 2], radius: f32, speed: f32, hp: u32) -> ProceduralEnvSpec {
    let mut spec = single_spec(ent("marker", ProceduralSpawnRegion::Bottom), no_rules());
    (spec.player.start_pos, spec.player.radius, spec.player.speed, spec.player.hp) =
        (start_pos, radius, speed, hp);
    spec
}

fn box_px_bounds(b: crate::world::boxes::FrameBox, w: u32, h: u32) -> [f32; 4] {
    let (wf, hf) = (w as f32, h as f32);
    [(b.cx - b.w * 0.5) * wf, (b.cy - b.h * 0.5) * hf, (b.cx + b.w * 0.5) * wf, (b.cy + b.h * 0.5) * hf]
}

#[track_caller]
fn assert_pixels_in_box(
    img: &crate::image::Image,
    x_range: std::ops::Range<usize>,
    [x0, y0, x1, y1]: [f32; 4],
    pred: impl Fn(u8, u8, u8) -> bool,
    label: &str,
) -> usize {
    let mut count = 0usize;
    for py in 0..img.height as usize {
        for px in x_range.clone() {
            let off = (py * img.width as usize + px) * 3;
            if pred(img.data[off], img.data[off + 1], img.data[off + 2]) {
                count += 1;
                let (cx, cy) = (px as f32 + 0.5, py as f32 + 0.5);
                assert!(
                    cx >= x0 - 1e-3 && cx <= x1 + 1e-3 && cy >= y0 - 1e-3 && cy <= y1 + 1e-3,
                    "{label} pixel ({cx}, {cy}) outside FrameBox [{x0}, {y0}, {x1}, {y1}]"
                );
            }
        }
    }
    count
}

fn drive_to_contact(env: &mut ProceduralEnv, max_steps: usize) -> StepOut {
    let mut last = env.step(&Action::Discrete(0));
    let mask = event::COLLECT | event::COLLISION | event::GOAL | event::MISS;
    for _ in 0..max_steps {
        if last.done.is_done() || (last.info.events & mask) != 0 {
            return last;
        }
        let info = env.state_info();
        let (dx, dy) = (info.entities[1].x - info.entities[0].x, info.entities[1].y - info.entities[0].y);
        let act = if dx.abs() >= dy.abs() {
            if dx > 0.0 { 4 } else { 3 }
        } else if dy > 0.0 {
            2
        } else {
            1
        };
        last = env.step(&Action::Discrete(act));
    }
    last
}

#[test]
fn determinism_identical_pixels_rewards_and_boxes() {
    let spec = ProceduralEnvSpec::default_demo(
        "det_test",
        &["hero".into(), "gem".into(), "drone".into()],
        discrete(&["stay", "up", "down", "left", "right", "fire"]),
        [64, 64],
    );
    let (mut a, mut b) = (ProceduralEnv::new(spec.clone()).unwrap(), ProceduralEnv::new(spec).unwrap());
    assert_eq!(a.name(), "procedural");
    let (ra, rb) = (a.reset(42), b.reset(42));
    assert_eq!((&ra.frame.data, &ra.info, a.render_boxes()), (&rb.frame.data, &rb.info, b.render_boxes()));
    for act in [1u32, 4, 5, 2, 3, 5, 0, 4, 4, 1, 5, 2] {
        let (sa, sb) = (a.step(&Action::Discrete(act)), b.step(&Action::Discrete(act)));
        assert_eq!(
            (&sa.frame.data, sa.reward.to_bits(), sa.done, &sa.info, a.render_boxes()),
            (&sb.frame.data, sb.reward.to_bits(), sb.done, &sb.info, b.render_boxes())
        );
    }
}

#[test]
fn clone_box_counterfactual_equivalence_and_divergence() {
    let mut env = run_env(ProceduralEnvSpec::default(), 123);
    for act in [4, 1, 4, 2] {
        env.step(&Action::Discrete(act));
    }
    let (mut same, mut diff) = (env.clone_box(), env.clone_box());
    let (s1, s2, s3) =
        (env.step(&Action::Discrete(4)), same.step(&Action::Discrete(4)), diff.step(&Action::Discrete(3)));
    assert_eq!(
        (&s1.frame.data, s1.reward.to_bits(), env.render_boxes()),
        (&s2.frame.data, s2.reward.to_bits(), same.render_boxes())
    );
    assert_ne!(s1.frame.data, s3.frame.data);
}

#[test]
fn discrete_auto_bindings_and_continuous_modes() {
    let steer_spec = ProceduralEnvSpec {
        action_space: discrete(&["noop", "forward", "back", "steer_left", "steer_right", "dash", "fire"]),
        ..Default::default()
    };
    let b = steer_spec.effective_bindings();
    assert!(matches!(
        b.as_slice(),
        [
            ProceduralActionBinding::Noop,
            ProceduralActionBinding::Thrust { .. },
            ProceduralActionBinding::Thrust { .. },
            ProceduralActionBinding::Turn { radians: l },
            ProceduralActionBinding::Turn { radians: r },
            ProceduralActionBinding::Dash { .. },
            ProceduralActionBinding::Fire { .. },
        ] if *l < 0.0 && *r > 0.0
    ));
    assert!(steer_spec.class_names().iter().any(|c| c == "projectile"));
    ProceduralEnv::new(steer_spec).unwrap().smoke_test(7, 25).unwrap();

    let mut vel_env = run_env(
        ProceduralEnvSpec {
            action_space: cont2(["vx", "vy"]),
            continuous_mode: ContinuousControlMode::VelocityXy,
            ..Default::default()
        },
        9,
    );
    let x0 = vel_env.state_info().entities[0].x;
    assert!(
        vel_env.step(&Action::Continuous(vec![1.0, 0.0])).info.entities[0].x > x0
            && vel_env.step(&Action::Continuous(vec![f32::NAN, f32::INFINITY])).reward.is_finite()
    );
    vel_env.smoke_test(11, 20).unwrap();

    let mut car_spec = ProceduralEnvSpec {
        action_space: cont2(["steer", "throttle"]),
        continuous_mode: ContinuousControlMode::SteerThrottle,
        ..Default::default()
    };
    car_spec.player.shape = ProceduralShape::Car;
    let mut car_env = run_env(car_spec, 13);
    let y0 = car_env.state_info().entities[0].y;
    assert!(car_env.step(&Action::Continuous(vec![0.0, 1.0])).info.entities[0].y < y0);
    car_env.smoke_test(14, 20).unwrap();
}

#[test]
fn dense_shaping_approach_avoid_and_align() {
    let mut spec = single_spec(
        ent("goal", ProceduralSpawnRegion::Right),
        ProceduralRules { approach_class: Some("goal".into()), approach_weight: 2.0, ..no_rules() },
    );
    (spec.player.start_pos, spec.player.speed) = ([0.2, 0.5], 0.05);
    let mut env = run_env(spec, 1);
    assert!(env.step(&Action::Discrete(4)).reward > 0.0 && env.step(&Action::Discrete(3)).reward < 0.0);

    let mut avoid_env = run_env(
        single_spec(
            ProceduralEntitySpec {
                role: ProceduralRole::Hazard,
                ..ent("mine", ProceduralSpawnRegion::Center)
            },
            ProceduralRules {
                avoid_class: Some("mine".into()),
                avoid_min_dist: 0.6,
                avoid_penalty: 1.0,
                ..no_rules()
            },
        ),
        2,
    );
    assert!(avoid_env.step(&Action::Discrete(0)).reward < 0.0);

    let mut align = single_spec(
        ent("beacon", ProceduralSpawnRegion::Top),
        ProceduralRules {
            align_class: Some("beacon".into()),
            align_axis: Some("x".into()),
            align_weight: 1.0,
            ..no_rules()
        },
    );
    align.player.start_pos = [0.5, 0.85];
    let r = run_env(align, 3).step(&Action::Discrete(0)).reward;
    assert!(r > 0.0 && r <= 1.0, "expected align reward in (0, 1], got {r}");
}

#[test]
fn contact_effects_collect_damage_terminate_and_goal_score() {
    use ProceduralContactEffect::*;
    use ProceduralRole::{Hazard, Target};
    let contact_env = |cls: &str, role, reward, effect, goal_score, hp, seed| {
        let mut e = ent(cls, ProceduralSpawnRegion::Anywhere);
        (e.role, e.radius) = (role, 0.07);
        let rules = ProceduralRules {
            contacts: vec![ProceduralContactRule { with_class: cls.into(), reward, effect }],
            goal_score,
            ..no_rules()
        };
        let mut spec = single_spec(e, rules);
        (spec.player.speed, spec.player.hp) = (0.08, hp);
        run_env(spec, seed)
    };

    let out = drive_to_contact(&mut contact_env("coin", Target, 2.0, CollectRespawn, Some(2.0), 1, 5), 40);
    assert!(
        out.done == DoneFlag::Terminated
            && has_ev(&out, event::COLLECT | event::GOAL)
            && out.info.entities[1].active
    );

    let out = drive_to_contact(&mut contact_env("orb", Target, 1.5, CollectRemove, None, 1, 6), 40);
    assert!(has_ev(&out, event::COLLECT) && !out.info.entities[1].active);

    let mut dmg = contact_env("spike", Hazard, -1.0, Damage, None, 2, 7);
    let (hit1, hit2) = (drive_to_contact(&mut dmg, 40), drive_to_contact(&mut dmg, 40));
    assert!(hit1.done == DoneFlag::Running && has_ev(&hit1, event::COLLISION));
    assert!(hit2.done == DoneFlag::Terminated && has_ev(&hit2, event::MISS));

    for (effect, flag) in [(TerminateWin, event::GOAL), (TerminateLoss, event::MISS)] {
        let out = drive_to_contact(&mut contact_env("portal", Target, 5.0, effect, None, 1, 8), 40);
        assert!(out.done == DoneFlag::Terminated && has_ev(&out, flag));
    }
}

#[test]
fn fire_projectile_hits_hazard_and_emits_projectile_box() {
    let alien = ProceduralEntitySpec {
        role: ProceduralRole::Hazard,
        shape: ProceduralShape::Triangle,
        radius: 0.12,
        count: 6,
        respawn: false,
        ..ent("alien", ProceduralSpawnRegion::Top)
    };
    let rules = ProceduralRules {
        contacts: vec![ProceduralContactRule {
            with_class: "alien".into(),
            reward: -1.0,
            effect: ProceduralContactEffect::Damage,
        }],
        ..no_rules()
    };
    let mut spec = single_spec(alien, rules);
    (spec.player.start_pos, spec.player.shape, spec.action_space) =
        ([0.5, 0.85], ProceduralShape::Ship, discrete(&["stay", "left", "right", "fire"]));

    let mut env = run_env(spec, 42);
    assert_eq!(env.class_names(), &["player", "alien", "projectile"]);
    let out1 = env.step(&Action::Discrete(3));
    assert!(
        env.render_boxes().iter().filter(|b| b.class_id == 2).count() == 1
            && out1.info.entities.iter().any(|e| e.kind == "projectile")
            && (0..30).any(|s| {
                let o = env.step(&Action::Discrete(if s % 3 == 0 { 3 } else { 0 }));
                o.info.score > 0.0 && has_ev(&o, event::COLLECT)
            })
    );
}

#[test]
fn solid_walls_block_and_deadly_walls_terminate() {
    let mut solid =
        ProceduralEnvSpec { walls: vec![wall(0.40, 0.20, 0.10, 0.60, true, false)], ..Default::default() };
    (solid.player.start_pos, solid.player.radius, solid.player.speed) = ([0.30, 0.50], 0.05, 0.06);
    let mut env = run_env(solid.clone(), 1);
    (0..10).for_each(|_| {
        env.step(&Action::Discrete(4));
    });
    assert!(env.state_info().entities[0].x / env.resolution()[0] as f32 <= 0.36);

    let mut deadly = solid;
    (deadly.player.speed, deadly.walls[0].deadly) = (0.08, true);
    let mut deadly_env = run_env(deadly, 1);
    assert!((0..5).any(|_| {
        let o = deadly_env.step(&Action::Discrete(4));
        o.done == DoneFlag::Terminated && has_ev(&o, event::MISS)
    }));
}

#[test]
fn render_boxes_class_id_matches_class_names_exactly() {
    let spec = ProceduralEnvSpec::default_demo(
        "box_check",
        &["agent".into(), "gold".into(), "turret".into(), "crate".into()],
        discrete(&["stay", "up", "fire"]),
        [96, 64],
    );
    let mut env = run_env(spec, 10);
    assert_eq!(env.class_names(), &["agent", "gold", "turret", "crate", "projectile"]);
    env.step(&Action::Discrete(2));
    let (info, boxes) = (env.state_info(), env.render_boxes());
    assert_eq!(boxes.len(), info.entities.iter().filter(|e| e.active).count());
    for (ent, fb) in info.entities.iter().filter(|e| e.active).zip(&boxes) {
        assert_eq!(env.class_names()[fb.class_id as usize], ent.kind);
        assert!(fb.cx.is_finite() && fb.cy.is_finite() && fb.w > 0.0 && fb.h > 0.0);
    }
}

#[test]
fn all_backdrops_shapes_motions_and_spawn_regions_render_cleanly() {
    use ProceduralBackdrop::*;
    use ProceduralMotion::*;
    use ProceduralShape::{Car, Circle, Diamond, Rect, Ship, Triangle};
    use ProceduralSpawnRegion::{Anywhere, Bottom, Center, Edges, Left, Right, Top};
    let shapes = [Circle, Rect, Triangle, Diamond, ProceduralShape::Ring, Ship, Car];
    let motions =
        [Static, Patrol, Wander, ChasePlayer, FleePlayer, Orbit, ScrollDown, ScrollLeft, Bounce, SineWave];
    let regions = [Anywhere, Edges, Top, Bottom, Left, Right, Center, ProceduralSpawnRegion::Ring];

    for (bi, style) in [Grid, Arena, Road, Corridor, Space, Plain].into_iter().enumerate() {
        let mut spec = ProceduralEnvSpec::default();
        (spec.theme.style, spec.player.shape, spec.player.hp) = (style, shapes[bi % shapes.len()], 3);
        spec.entities = motions
            .iter()
            .enumerate()
            .map(|(mi, &motion)| ProceduralEntitySpec {
                class_name: format!("e_{mi}"),
                role: if mi % 2 == 0 { ProceduralRole::Target } else { ProceduralRole::Hazard },
                shape: shapes[mi % shapes.len()],
                color: [((mi * 37) % 255) as u8, 180, 90],
                radius: 0.04,
                count: 1,
                respawn: true,
                motion,
                speed: 0.03,
                spawn_region: regions[mi % regions.len()],
            })
            .collect();
        ProceduralEnv::new(spec).unwrap().smoke_test(bi as u64 + 1, 15).unwrap();
    }
}

#[test]
fn serde_json_roundtrip_and_invalid_specs() {
    let spec = ProceduralEnvSpec::default_demo(
        "json_roundtrip",
        &["runner".into(), "star".into(), "ghost".into()],
        discrete(&["stay", "up", "down", "left", "right"]),
        [64, 64],
    );
    let parsed: ProceduralEnvSpec = serde_json::from_str(&serde_json::to_string(&spec).unwrap()).unwrap();
    assert_eq!(spec, parsed);
    parsed.validate().unwrap();
    let sparse: ProceduralEnvSpec = serde_json::from_str(r#"{"name":"sparse_env"}"#).unwrap();
    assert_eq!(sparse.name, "sparse_env");
    sparse.validate().unwrap();

    let cases: [fn(&mut ProceduralEnvSpec); 14] = [
        |s| s.name = "   ".into(),
        |s| s.name = "a".repeat(81),
        |s| s.description = "d".repeat(501),
        |s| s.resolution = [16, 64],
        |s| s.resolution = [64, 1024],
        |s| s.fps = 0.0,
        |s| s.max_steps = 4,
        |s| s.entities.clear(),
        |s| s.walls = vec![ProceduralWall::default(); 25],
        |s| s.walls = vec![wall(0.9, 0.0, 0.5, 0.1, true, false)],
        |s| s.player.radius = f32::NAN,
        |s| s.rules.align_axis = Some("z".into()),
        |s| s.action_bindings = vec![ProceduralActionBinding::Noop],
        |s| s.rules.goal_score = Some(-1.0),
    ];
    for mutate in cases {
        let mut bad = ProceduralEnvSpec::default();
        mutate(&mut bad);
        assert!(ProceduralEnv::new(bad).is_err());
    }
}

#[test]
fn dash_cannot_tunnel_through_thin_solid_or_deadly_walls() {
    use std::f32::consts::FRAC_PI_2;
    let run_dash = |w: ProceduralWall, hp: u32, turn_rad: f32, seed: u64| {
        let mut spec = wall_spec([0.25, 0.50], 0.03, 0.12, hp);
        spec.action_space = discrete(&["turn", "dash"]);
        spec.action_bindings = vec![
            ProceduralActionBinding::Turn { radians: turn_rad },
            ProceduralActionBinding::Dash { speed_mult: 6.0 },
        ];
        spec.walls = vec![w];
        let mut env = run_env(spec, seed);
        env.step(&Action::Discrete(0));
        let out = env.step(&Action::Discrete(1));
        let [rw, rh] = env.resolution();
        (out.info.entities[0].x / rw as f32, out.info.entities[0].y / rh as f32, out)
    };

    let solid = wall(0.45, 0.0, 0.01, 1.0, true, false);
    let (px, _, out) = run_dash(solid.clone(), 1, FRAC_PI_2, 1);
    assert!(px <= 0.42 + 1e-3 && has_ev(&out, event::WALL_BOUNCE));
    let (dx, dy, _) = run_dash(solid, 1, FRAC_PI_2 * 1.5, 2);
    assert!(dx <= 0.42 + 1e-3 && dy > 0.55);

    let deadly = wall(0.45, 0.0, 0.01, 1.0, false, true);
    let (lx, _, lethal) = run_dash(deadly.clone(), 1, FRAC_PI_2, 3);
    assert!(
        lethal.done == DoneFlag::Terminated
            && has_ev(&lethal, event::MISS | event::COLLISION)
            && lethal.reward <= -1.0
            && lx < 0.46
    );
    let (_, _, hit) = run_dash(deadly, 2, FRAC_PI_2, 4);
    assert!(
        hit.done == DoneFlag::Running
            && (hit.info.score + 1.0).abs() < 1e-5
            && has_ev(&hit, event::COLLISION)
    );
}

#[test]
fn render_boxes_covers_small_resolution_minimum_radius_silhouettes() {
    use ProceduralShape::{Car, Circle, Diamond, Rect, Ring, Ship, Triangle};
    for (idx, shape) in [Circle, Rect, Triangle, Diamond, Ring, Ship, Car].into_iter().enumerate() {
        let mut e = ent("tiny", ProceduralSpawnRegion::Right);
        (e.shape, e.color, e.radius, e.respawn) = (shape, [255, 0, 0], 0.015, false);
        let mut spec = single_spec(e, no_rules());
        (spec.resolution, spec.theme, spec.action_space) =
            ([32, 32], black_theme(), discrete(&["stay", "fire"]));
        (spec.player.color, spec.player.radius, spec.player.speed, spec.player.start_pos) =
            ([0, 255, 0], 0.02, 0.05, [0.15, 0.15]);

        let mut env = run_env(spec, 100 + idx as u64);
        let out = env.step(&Action::Discrete(1));
        let boxes = env.render_boxes();
        assert_eq!(boxes.len(), 3);
        for (fb, min) in boxes.iter().zip([3.5, 2.4, 2.0]) {
            assert!(fb.w * 32.0 >= min && fb.h * 32.0 >= min);
        }
        assert!(
            assert_pixels_in_box(
                &out.frame,
                16..32,
                box_px_bounds(boxes[1], 32, 32),
                |r, g, b| r.max(g).max(b) >= 145,
                &format!("{shape:?}")
            ) > 0
        );
    }
}

#[test]
fn render_boxes_encloses_rotated_ship_and_triangle_vertices() {
    use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_4};
    for shape in [ProceduralShape::Ship, ProceduralShape::Triangle] {
        let mut b = ent("beacon", ProceduralSpawnRegion::Top);
        (b.color, b.radius) = ([0, 0, 255], 0.02);
        let mut spec = single_spec(b, no_rules());
        (spec.resolution, spec.theme, spec.action_space, spec.action_bindings) = (
            [128, 128],
            black_theme(),
            discrete(&["turn_45"]),
            vec![ProceduralActionBinding::Turn { radians: FRAC_PI_4 }],
        );
        spec.player = ProceduralPlayerSpec {
            class_name: "craft".into(),
            shape,
            color: [255, 80, 40],
            radius: 0.10,
            speed: 0.05,
            start_pos: [0.5, 0.5],
            hp: 1,
        };

        let mut env = run_env(spec, 7);
        let out = env.step(&Action::Discrete(0));
        let bounds = box_px_bounds(env.render_boxes()[0], 128, 128);
        let [x0, y0, x1, y1] = bounds;
        let (cx, cy, r, fx, fy) = (64.0f32, 64.0f32, 12.8f32, FRAC_1_SQRT_2, -FRAC_1_SQRT_2);
        let pt = |a: f32, b: f32| [cx + fx * a - fy * b, cy + fy * a + fx * b];
        let verts = match shape {
            ProceduralShape::Ship => {
                vec![pt(r, 0.0), pt(-r * 0.78, r * 0.90), pt(-r * 0.35, 0.0), pt(-r * 0.78, -r * 0.90)]
            }
            _ => vec![pt(r, 0.0), pt(-r * 0.82, r * 0.82), pt(-r * 0.82, -r * 0.82)],
        };
        assert!(verts.iter().any(|v| (v[0] - cx).abs() > r + 1.0 || (v[1] - cy).abs() > r + 1.0));
        assert!(
            verts
                .iter()
                .all(|v| v[0] >= x0 - 1e-3 && v[0] <= x1 + 1e-3 && v[1] >= y0 - 1e-3 && v[1] <= y1 + 1e-3)
        );
        assert_pixels_in_box(
            &out.frame,
            0..128,
            bounds,
            |cr, cg, cb| cr >= 145 && cb < 100 && cg < 100,
            &format!("{shape:?}"),
        );
    }
}

#[test]
fn swept_ccd_catches_grazing_deadly_and_solid_wall_contacts() {
    let run_graze = |start_pos: [f32; 2], walls: Vec<ProceduralWall>, hp: u32, seed: u64| {
        let mut spec = wall_spec(start_pos, 0.02, 0.25, hp);
        (spec.action_space, spec.action_bindings, spec.walls) =
            (discrete(&["right"]), vec![ProceduralActionBinding::Move { dx: 1.0, dy: 0.0 }], walls);
        let mut env = run_env(spec, seed);
        let out = env.step(&Action::Discrete(0));
        let ([w, h], p) = (env.resolution(), &out.info.entities[0]);
        (p.x / w as f32, p.y / h as f32, p.vy / h as f32, out)
    };

    let deadly_thin = wall(0.5044, 0.5, 0.0005, 0.02, false, true);
    let (hit_x, _, _, out) = run_graze([0.5, 0.48001], vec![deadly_thin.clone()], 1, 1);
    assert!(
        out.done == DoneFlag::Terminated
            && has_ev(&out, event::MISS | event::COLLISION)
            && out.reward <= -1.0
            && (hit_x - 0.50377).abs() < 1e-3
    );
    let (_, _, _, hp2) = run_graze([0.5, 0.48001], vec![deadly_thin.clone()], 2, 2);
    assert!(
        hp2.done == DoneFlag::Running
            && (hp2.info.score + 1.0).abs() < 1e-5
            && has_ev(&hp2, event::COLLISION)
    );
    let (_, _, _, miss) = run_graze([0.5, 0.47999], vec![deadly_thin], 1, 3);
    assert!(miss.done == DoneFlag::Running && (miss.info.events & (event::COLLISION | event::MISS)) == 0);

    let (_, py, pvy, solid_out) =
        run_graze([0.5, 0.48001], vec![wall(0.5044, 0.5, 0.0005, 0.02, true, false)], 1, 4);
    assert!(has_ev(&solid_out, event::WALL_BOUNCE) && py < 0.48 && pvy < 0.0);

    let (sx, _, _, sh) = run_graze(
        [0.50, 0.50],
        vec![wall(0.60, 0.40, 0.01, 0.20, false, true), wall(0.55, 0.40, 0.01, 0.20, true, false)],
        1,
        5,
    );
    assert!(
        sh.done == DoneFlag::Running
            && !has_ev(&sh, event::MISS)
            && has_ev(&sh, event::WALL_BOUNCE)
            && sx <= 0.53 + 1e-3
    );
}
