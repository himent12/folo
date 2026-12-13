//! Unit tests for the deterministic procedural RL environment engine.

use super::*;
use crate::world::env::Environment;
use crate::world::types::{Action, ActionSpace, DoneFlag, event};

fn minimal_spec() -> ProceduralEnvSpec {
    ProceduralEnvSpec::default()
}

fn drive_to_contact(env: &mut ProceduralEnv, max_steps: usize) -> StepOut {
    let mut last = env.step(&Action::Discrete(0));
    let mask = event::COLLECT | event::COLLISION | event::GOAL | event::MISS;
    for _ in 0..max_steps {
        if last.done.is_done() || (last.info.events & mask) != 0 {
            return last;
        }
        let info = env.state_info();
        let (p, t) = (&info.entities[0], &info.entities[1]);
        let (dx, dy) = (t.x - p.x, t.y - p.y);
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
        ActionSpace::Discrete {
            names: ["stay", "up", "down", "left", "right", "fire"].map(Into::into).to_vec(),
        },
        [64, 64],
    );
    let mut a = ProceduralEnv::new(spec.clone()).unwrap();
    let mut b = ProceduralEnv::new(spec).unwrap();
    assert_eq!(a.name(), "procedural");

    let (ra, rb) = (a.reset(42), b.reset(42));
    assert_eq!(ra.frame.data, rb.frame.data);
    assert_eq!(ra.info, rb.info);
    assert_eq!(a.render_boxes(), b.render_boxes());

    for act in [1u32, 4, 5, 2, 3, 5, 0, 4, 4, 1, 5, 2] {
        let (sa, sb) = (a.step(&Action::Discrete(act)), b.step(&Action::Discrete(act)));
        assert_eq!(sa.frame.data, sb.frame.data);
        assert_eq!(sa.reward.to_bits(), sb.reward.to_bits());
        assert_eq!(sa.done, sb.done);
        assert_eq!(sa.info, sb.info);
        assert_eq!(a.render_boxes(), b.render_boxes());
    }
}

#[test]
fn clone_box_counterfactual_equivalence_and_divergence() {
    let mut env = ProceduralEnv::new(minimal_spec()).unwrap();
    env.reset(123);
    for act in [4, 1, 4, 2] {
        env.step(&Action::Discrete(act));
    }
    let (mut same_branch, mut diff_branch) = (env.clone_box(), env.clone_box());
    let s1 = env.step(&Action::Discrete(4));
    let s2 = same_branch.step(&Action::Discrete(4));
    let s3 = diff_branch.step(&Action::Discrete(3));
    assert_eq!(s1.frame.data, s2.frame.data);
    assert_eq!(s1.reward.to_bits(), s2.reward.to_bits());
    assert_eq!(env.render_boxes(), same_branch.render_boxes());
    assert_ne!(s1.frame.data, s3.frame.data);
}

#[test]
fn discrete_auto_bindings_and_continuous_modes() {
    let mut steer_spec = minimal_spec();
    steer_spec.action_space = ActionSpace::Discrete {
        names: ["noop", "forward", "back", "steer_left", "steer_right", "dash", "fire"]
            .map(Into::into)
            .to_vec(),
    };
    let b = steer_spec.effective_bindings();
    assert!(matches!(b[0], ProceduralActionBinding::Noop));
    assert!(matches!(b[1], ProceduralActionBinding::Thrust { .. }));
    assert!(matches!(b[2], ProceduralActionBinding::Thrust { .. }));
    assert!(matches!(b[3], ProceduralActionBinding::Turn { radians } if radians < 0.0));
    assert!(matches!(b[4], ProceduralActionBinding::Turn { radians } if radians > 0.0));
    assert!(matches!(b[5], ProceduralActionBinding::Dash { .. }));
    assert!(matches!(b[6], ProceduralActionBinding::Fire { .. }));
    assert!(steer_spec.class_names().iter().any(|c| c == "projectile"));
    ProceduralEnv::new(steer_spec).unwrap().smoke_test(7, 25).unwrap();

    // Continuous VelocityXy with NaN sanitization.
    let mut vel_spec = minimal_spec();
    vel_spec.action_space = ActionSpace::Continuous {
        dim: 2,
        names: vec!["vx".into(), "vy".into()],
        low: vec![-1.0, -1.0],
        high: vec![1.0, 1.0],
    };
    vel_spec.continuous_mode = ContinuousControlMode::VelocityXy;
    let mut vel_env = ProceduralEnv::new(vel_spec).unwrap();
    vel_env.reset(9);
    let x0 = vel_env.state_info().entities[0].x;
    assert!(vel_env.step(&Action::Continuous(vec![1.0, 0.0])).info.entities[0].x > x0);
    assert!(vel_env.step(&Action::Continuous(vec![f32::NAN, f32::INFINITY])).reward.is_finite());
    vel_env.smoke_test(11, 20).unwrap();

    // Continuous SteerThrottle.
    let mut car_spec = minimal_spec();
    car_spec.player.shape = ProceduralShape::Car;
    car_spec.action_space = ActionSpace::Continuous {
        dim: 2,
        names: vec!["steer".into(), "throttle".into()],
        low: vec![-1.0, -1.0],
        high: vec![1.0, 1.0],
    };
    car_spec.continuous_mode = ContinuousControlMode::SteerThrottle;
    let mut car_env = ProceduralEnv::new(car_spec).unwrap();
    car_env.reset(13);
    let y0 = car_env.state_info().entities[0].y;
    assert!(car_env.step(&Action::Continuous(vec![0.0, 1.0])).info.entities[0].y < y0);
    car_env.smoke_test(14, 20).unwrap();
}

#[test]
fn dense_shaping_approach_avoid_and_align() {
    // 1. Approach shaping.
    let mut spec = minimal_spec();
    spec.player.start_pos = [0.2, 0.5];
    spec.player.speed = 0.05;
    spec.entities = vec![ProceduralEntitySpec {
        class_name: "goal".into(),
        count: 1,
        spawn_region: ProceduralSpawnRegion::Right,
        ..Default::default()
    }];
    spec.rules = ProceduralRules {
        approach_class: Some("goal".into()),
        approach_weight: 2.0,
        contacts: Vec::new(),
        ..Default::default()
    };
    let mut env = ProceduralEnv::new(spec).unwrap();
    env.reset(1);
    assert!(env.step(&Action::Discrete(4)).reward > 0.0);
    assert!(env.step(&Action::Discrete(3)).reward < 0.0);

    // 2. Avoid penalty inside avoid_min_dist.
    let mut avoid = minimal_spec();
    avoid.entities = vec![ProceduralEntitySpec {
        class_name: "mine".into(),
        role: ProceduralRole::Hazard,
        count: 1,
        spawn_region: ProceduralSpawnRegion::Center,
        ..Default::default()
    }];
    avoid.rules = ProceduralRules {
        approach_class: None,
        avoid_class: Some("mine".into()),
        avoid_min_dist: 0.6,
        avoid_penalty: 1.0,
        contacts: Vec::new(),
        ..Default::default()
    };
    let mut avoid_env = ProceduralEnv::new(avoid).unwrap();
    avoid_env.reset(2);
    assert!(avoid_env.step(&Action::Discrete(0)).reward < 0.0);

    // 3. Align shaping along x axis.
    let mut align = minimal_spec();
    align.player.start_pos = [0.5, 0.85];
    align.entities = vec![ProceduralEntitySpec {
        class_name: "beacon".into(),
        count: 1,
        spawn_region: ProceduralSpawnRegion::Top,
        ..Default::default()
    }];
    align.rules = ProceduralRules {
        approach_class: None,
        align_class: Some("beacon".into()),
        align_axis: Some("x".into()),
        align_weight: 1.0,
        contacts: Vec::new(),
        ..Default::default()
    };
    let mut align_env = ProceduralEnv::new(align).unwrap();
    align_env.reset(3);
    let r = align_env.step(&Action::Discrete(0)).reward;
    assert!(r > 0.0 && r <= 1.0, "expected align reward in (0, 1], got {r}");
}

#[test]
fn contact_effects_collect_damage_terminate_and_goal_score() {
    // CollectRespawn + goal_score.
    let mut spec = minimal_spec();
    spec.player.speed = 0.08;
    spec.entities = vec![ProceduralEntitySpec {
        class_name: "coin".into(),
        count: 1,
        radius: 0.07,
        ..Default::default()
    }];
    spec.rules = ProceduralRules {
        approach_class: None,
        contacts: vec![ProceduralContactRule {
            with_class: "coin".into(),
            reward: 2.0,
            effect: ProceduralContactEffect::CollectRespawn,
        }],
        goal_score: Some(2.0),
        ..Default::default()
    };
    let mut env = ProceduralEnv::new(spec).unwrap();
    env.reset(5);
    let out = drive_to_contact(&mut env, 40);
    assert_eq!(out.done, DoneFlag::Terminated);
    assert_ne!(out.info.events & event::COLLECT, 0);
    assert_ne!(out.info.events & event::GOAL, 0);
    assert!(out.info.entities[1].active);

    // CollectRemove deactivates entity.
    let mut rem_spec = minimal_spec();
    rem_spec.player.speed = 0.08;
    rem_spec.entities =
        vec![ProceduralEntitySpec { class_name: "orb".into(), count: 1, radius: 0.07, ..Default::default() }];
    rem_spec.rules = ProceduralRules {
        approach_class: None,
        contacts: vec![ProceduralContactRule {
            with_class: "orb".into(),
            reward: 1.5,
            effect: ProceduralContactEffect::CollectRemove,
        }],
        ..Default::default()
    };
    let mut rem_env = ProceduralEnv::new(rem_spec).unwrap();
    rem_env.reset(6);
    let out = drive_to_contact(&mut rem_env, 40);
    assert_ne!(out.info.events & event::COLLECT, 0);
    assert!(!out.info.entities[1].active);

    // Damage with hp = 2 survives first hit, terminates on second.
    let mut dmg_spec = minimal_spec();
    dmg_spec.player.hp = 2;
    dmg_spec.player.speed = 0.08;
    dmg_spec.entities = vec![ProceduralEntitySpec {
        class_name: "spike".into(),
        role: ProceduralRole::Hazard,
        count: 1,
        radius: 0.07,
        ..Default::default()
    }];
    dmg_spec.rules = ProceduralRules {
        approach_class: None,
        contacts: vec![ProceduralContactRule {
            with_class: "spike".into(),
            reward: -1.0,
            effect: ProceduralContactEffect::Damage,
        }],
        ..Default::default()
    };
    let mut dmg_env = ProceduralEnv::new(dmg_spec).unwrap();
    dmg_env.reset(7);
    let hit1 = drive_to_contact(&mut dmg_env, 40);
    assert_eq!(hit1.done, DoneFlag::Running);
    assert_ne!(hit1.info.events & event::COLLISION, 0);
    let hit2 = drive_to_contact(&mut dmg_env, 40);
    assert_eq!(hit2.done, DoneFlag::Terminated);
    assert_ne!(hit2.info.events & event::MISS, 0);

    // TerminateWin and TerminateLoss.
    for (effect, flag) in [
        (ProceduralContactEffect::TerminateWin, event::GOAL),
        (ProceduralContactEffect::TerminateLoss, event::MISS),
    ] {
        let mut tspec = minimal_spec();
        tspec.player.speed = 0.08;
        tspec.entities = vec![ProceduralEntitySpec {
            class_name: "portal".into(),
            count: 1,
            radius: 0.07,
            ..Default::default()
        }];
        tspec.rules = ProceduralRules {
            approach_class: None,
            contacts: vec![ProceduralContactRule { with_class: "portal".into(), reward: 5.0, effect }],
            ..Default::default()
        };
        let mut tenv = ProceduralEnv::new(tspec).unwrap();
        tenv.reset(8);
        let out = drive_to_contact(&mut tenv, 40);
        assert_eq!(out.done, DoneFlag::Terminated);
        assert_ne!(out.info.events & flag, 0);
    }
}

#[test]
fn fire_projectile_hits_hazard_and_emits_projectile_box() {
    let mut spec = minimal_spec();
    spec.player.start_pos = [0.5, 0.85];
    spec.player.shape = ProceduralShape::Ship;
    spec.action_space =
        ActionSpace::Discrete { names: ["stay", "left", "right", "fire"].map(Into::into).to_vec() };
    spec.entities = vec![ProceduralEntitySpec {
        class_name: "alien".into(),
        role: ProceduralRole::Hazard,
        shape: ProceduralShape::Triangle,
        radius: 0.12,
        count: 6,
        respawn: false,
        spawn_region: ProceduralSpawnRegion::Top,
        ..Default::default()
    }];
    spec.rules = ProceduralRules {
        approach_class: None,
        contacts: vec![ProceduralContactRule {
            with_class: "alien".into(),
            reward: -1.0,
            effect: ProceduralContactEffect::Damage,
        }],
        ..Default::default()
    };

    let mut env = ProceduralEnv::new(spec).unwrap();
    assert_eq!(env.class_names(), &["player", "alien", "projectile"]);
    env.reset(42);

    let out1 = env.step(&Action::Discrete(3));
    assert_eq!(env.render_boxes().iter().filter(|b| b.class_id == 2).count(), 1);
    assert!(out1.info.entities.iter().any(|e| e.kind == "projectile"));

    let mut scored = false;
    for step in 0..30 {
        let out = env.step(&Action::Discrete(if step % 3 == 0 { 3 } else { 0 }));
        if out.info.score > 0.0 && (out.info.events & event::COLLECT) != 0 {
            scored = true;
            break;
        }
    }
    assert!(scored, "player projectile should hit an alien and score");
}

#[test]
fn solid_walls_block_and_deadly_walls_terminate() {
    let mut solid = minimal_spec();
    solid.player.start_pos = [0.30, 0.50];
    solid.player.radius = 0.05;
    solid.player.speed = 0.06;
    solid.walls = vec![ProceduralWall { x: 0.40, y: 0.20, w: 0.10, h: 0.60, solid: true, deadly: false }];
    let mut env = ProceduralEnv::new(solid).unwrap();
    env.reset(1);
    for _ in 0..10 {
        env.step(&Action::Discrete(4));
    }
    let px = env.state_info().entities[0].x / env.resolution()[0] as f32;
    assert!(px <= 0.36, "solid wall must block player at x<=0.35, got {px}");

    let mut deadly = minimal_spec();
    deadly.player.start_pos = [0.30, 0.50];
    deadly.player.radius = 0.05;
    deadly.player.speed = 0.08;
    deadly.walls = vec![ProceduralWall { x: 0.40, y: 0.20, w: 0.10, h: 0.60, solid: true, deadly: true }];
    let mut deadly_env = ProceduralEnv::new(deadly).unwrap();
    deadly_env.reset(1);
    let died = (0..5).any(|_| {
        let out = deadly_env.step(&Action::Discrete(4));
        out.done == DoneFlag::Terminated && (out.info.events & event::MISS) != 0
    });
    assert!(died, "deadly wall must terminate player when hp reaches 0");
}

#[test]
fn render_boxes_class_id_matches_class_names_exactly() {
    let spec = ProceduralEnvSpec::default_demo(
        "box_check",
        &["agent".into(), "gold".into(), "turret".into(), "crate".into()],
        ActionSpace::Discrete { names: ["stay", "up", "fire"].map(Into::into).to_vec() },
        [96, 64],
    );
    let mut env = ProceduralEnv::new(spec).unwrap();
    assert_eq!(env.class_names(), &["agent", "gold", "turret", "crate", "projectile"]);
    env.reset(10);
    env.step(&Action::Discrete(2));

    let info = env.state_info();
    let boxes = env.render_boxes();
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
    let backdrops = [Grid, Arena, Road, Corridor, Space, Plain];
    let shapes = [Circle, Rect, Triangle, Diamond, ProceduralShape::Ring, Ship, Car];
    let motions =
        [Static, Patrol, Wander, ChasePlayer, FleePlayer, Orbit, ScrollDown, ScrollLeft, Bounce, SineWave];
    let regions = [Anywhere, Edges, Top, Bottom, Left, Right, Center, ProceduralSpawnRegion::Ring];

    for (bi, &style) in backdrops.iter().enumerate() {
        let mut spec = minimal_spec();
        spec.theme.style = style;
        spec.player.shape = shapes[bi % shapes.len()];
        spec.player.hp = 3;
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
        ActionSpace::Discrete { names: ["stay", "up", "down", "left", "right"].map(Into::into).to_vec() },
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
        |s| s.walls = vec![ProceduralWall { x: 0.9, y: 0.0, w: 0.5, h: 0.1, solid: true, deadly: false }],
        |s| s.player.radius = f32::NAN,
        |s| s.rules.align_axis = Some("z".into()),
        |s| s.action_bindings = vec![ProceduralActionBinding::Noop],
        |s| s.rules.goal_score = Some(-1.0),
    ];
    for mutate in cases {
        let mut bad = minimal_spec();
        mutate(&mut bad);
        assert!(ProceduralEnv::new(bad).is_err());
    }
}

#[test]
fn dash_cannot_tunnel_through_thin_solid_or_deadly_walls() {
    use std::f32::consts::FRAC_PI_2;

    let make_dash_spec = |wall: ProceduralWall, hp: u32, turn_rad: f32| {
        let mut spec = minimal_spec();
        spec.player.start_pos = [0.25, 0.50];
        spec.player.radius = 0.03;
        spec.player.speed = 0.12;
        spec.player.hp = hp;
        spec.action_space = ActionSpace::Discrete { names: ["turn", "dash"].map(Into::into).to_vec() };
        spec.action_bindings = vec![
            ProceduralActionBinding::Turn { radians: turn_rad },
            ProceduralActionBinding::Dash { speed_mult: 6.0 },
        ];
        spec.walls = vec![wall];
        spec.entities = vec![ProceduralEntitySpec {
            class_name: "marker".into(),
            count: 1,
            motion: ProceduralMotion::Static,
            spawn_region: ProceduralSpawnRegion::Bottom,
            ..Default::default()
        }];
        spec.rules = ProceduralRules { approach_class: None, contacts: Vec::new(), ..Default::default() };
        spec
    };

    // 1. Single high-speed Dash (dx = 0.72) crossing a thin solid wall (w = 0.01) is blocked on the near side.
    let solid_wall = ProceduralWall { x: 0.45, y: 0.0, w: 0.01, h: 1.0, solid: true, deadly: false };
    let mut solid_env = ProceduralEnv::new(make_dash_spec(solid_wall.clone(), 1, FRAC_PI_2)).unwrap();
    solid_env.reset(1);
    solid_env.step(&Action::Discrete(0)); // Turn right (+x).
    let out = solid_env.step(&Action::Discrete(1)); // Single Dash with dx = 0.72.
    let px = out.info.entities[0].x / solid_env.resolution()[0] as f32;
    assert!(
        px <= 0.45 - 0.03 + 1e-3,
        "high-speed dash must be blocked before thin solid wall (x<=0.42), got {px}"
    );
    assert_ne!(out.info.events & event::WALL_BOUNCE, 0, "expected WALL_BOUNCE on thin solid wall");

    // 2. Diagonal Dash slides cleanly along thin solid wall without tunneling across it.
    let mut diag_env = ProceduralEnv::new(make_dash_spec(solid_wall, 1, FRAC_PI_2 * 1.5)).unwrap();
    diag_env.reset(2);
    diag_env.step(&Action::Discrete(0)); // Turn down-right (+x, +y).
    let diag_out = diag_env.step(&Action::Discrete(1));
    let diag_x = diag_out.info.entities[0].x / diag_env.resolution()[0] as f32;
    let diag_y = diag_out.info.entities[0].y / diag_env.resolution()[1] as f32;
    assert!(diag_x <= 0.45 - 0.03 + 1e-3, "diagonal dash tunneled past solid wall: x={diag_x}");
    assert!(diag_y > 0.55, "diagonal dash should slide along wall in +y, got y={diag_y}");

    // 3. Single Dash crossing a thin deadly non-solid wall triggers immediate damage & termination.
    let deadly_wall = ProceduralWall { x: 0.45, y: 0.0, w: 0.01, h: 1.0, solid: false, deadly: true };
    let mut deadly_env = ProceduralEnv::new(make_dash_spec(deadly_wall.clone(), 1, FRAC_PI_2)).unwrap();
    deadly_env.reset(3);
    deadly_env.step(&Action::Discrete(0));
    let lethal = deadly_env.step(&Action::Discrete(1));
    let lethal_x = lethal.info.entities[0].x / deadly_env.resolution()[0] as f32;
    assert_eq!(lethal.done, DoneFlag::Terminated, "single dash across thin deadly wall must terminate");
    assert_ne!(lethal.info.events & event::MISS, 0);
    assert_ne!(lethal.info.events & event::COLLISION, 0);
    assert!(lethal.reward <= -1.0, "expected deadly wall penalty, got {}", lethal.reward);
    assert!(
        lethal_x < 0.46,
        "player should stop on lethal contact rather than landing on far side: {lethal_x}"
    );

    // 4. Multi-HP player crossing a thin deadly non-solid wall in one Dash takes damage exactly once.
    let mut hp2_env = ProceduralEnv::new(make_dash_spec(deadly_wall, 2, FRAC_PI_2)).unwrap();
    hp2_env.reset(4);
    hp2_env.step(&Action::Discrete(0));
    let hit = hp2_env.step(&Action::Discrete(1));
    assert_eq!(hit.done, DoneFlag::Running, "hp=2 player should survive one crossing of deadly wall");
    assert!((hit.info.score - (-1.0)).abs() < 1e-5, "expected single -1.0 hit, got score {}", hit.info.score);
    assert_ne!(hit.info.events & event::COLLISION, 0);
}

#[test]
fn render_boxes_covers_small_resolution_minimum_radius_silhouettes() {
    let shapes = [
        ProceduralShape::Circle,
        ProceduralShape::Rect,
        ProceduralShape::Triangle,
        ProceduralShape::Diamond,
        ProceduralShape::Ring,
        ProceduralShape::Ship,
        ProceduralShape::Car,
    ];

    for (idx, &shape) in shapes.iter().enumerate() {
        let mut spec = minimal_spec();
        spec.resolution = [32, 32];
        spec.theme = ProceduralTheme {
            style: ProceduralBackdrop::Plain,
            background: [0, 0, 0],
            accent: [0, 0, 0],
            wall_color: [0, 0, 0],
        };
        spec.action_space = ActionSpace::Discrete { names: ["stay", "fire"].map(Into::into).to_vec() };
        spec.player = ProceduralPlayerSpec {
            class_name: "player".into(),
            shape: ProceduralShape::Circle,
            color: [0, 255, 0],
            radius: 0.02, // minimum valid player radius (0.64 px raw -> rendered at 2.0 px floor)
            speed: 0.05,
            start_pos: [0.15, 0.15],
            hp: 1,
        };
        spec.entities = vec![ProceduralEntitySpec {
            class_name: "tiny".into(),
            role: ProceduralRole::Target,
            shape,
            color: [255, 0, 0],
            radius: 0.015, // minimum valid entity radius (0.48 px raw -> rendered at 1.5 px floor)
            count: 1,
            respawn: false,
            motion: ProceduralMotion::Static,
            speed: 0.0,
            spawn_region: ProceduralSpawnRegion::Right,
        }];
        spec.rules = ProceduralRules { approach_class: None, contacts: Vec::new(), ..Default::default() };

        let mut env = ProceduralEnv::new(spec).unwrap();
        env.reset(100 + idx as u64);
        let out = env.step(&Action::Discrete(1)); // Fire a projectile too.
        let boxes = env.render_boxes();
        assert_eq!(boxes.len(), 3, "expected player + tiny entity + projectile boxes for {shape:?}");

        let (wf, hf) = (32.0f32, 32.0f32);
        // Player box at 32x32 uses rendered radius floor (2.0 px -> 4.0 px wide).
        let pb = boxes[0];
        assert!(pb.w * wf >= 3.5 && pb.h * hf >= 3.5, "player box too small at 32x32: {pb:?}");

        // Entity box at 32x32 with minimum radius 0.015 must reflect rendered silhouette (>= 2.4 px, not < 1 px).
        let eb = boxes[1];
        let (ew, eh) = (eb.w * wf, eb.h * hf);
        assert!(ew >= 2.4 && eh >= 2.4, "entity {shape:?} box underlabeled at 32x32: {ew:.2}x{eh:.2} px");

        // Projectile box at 32x32 uses 1.2 px floor (>= 2.0 px).
        let proj_b = boxes[2];
        assert!(
            proj_b.w * wf >= 2.0 && proj_b.h * hf >= 2.0,
            "projectile box underlabeled at 32x32: {proj_b:?}"
        );

        // Verify every strongly rendered silhouette pixel of the entity (spawned in Right region,
        // x >= 24 px, well clear of the player & projectile at x ~= 5 px) lies inside its FrameBox.
        let x0 = (eb.cx - eb.w * 0.5) * wf;
        let x1 = (eb.cx + eb.w * 0.5) * wf;
        let y0 = (eb.cy - eb.h * 0.5) * hf;
        let y1 = (eb.cy + eb.h * 0.5) * hf;
        let mut core_pixels = 0usize;
        for py in 0..32usize {
            for px in 16..32usize {
                let off = (py * 32 + px) * 3;
                let (r, g, b) = (out.frame.data[off], out.frame.data[off + 1], out.frame.data[off + 2]);
                if r.max(g).max(b) >= 145 {
                    core_pixels += 1;
                    let (cx, cy) = (px as f32 + 0.5, py as f32 + 0.5);
                    assert!(
                        cx >= x0 - 1e-3 && cx <= x1 + 1e-3 && cy >= y0 - 1e-3 && cy <= y1 + 1e-3,
                        "{shape:?} silhouette pixel ({cx}, {cy}) outside FrameBox [{x0}, {y0}, {x1}, {y1}]"
                    );
                }
            }
        }
        assert!(core_pixels > 0, "expected visible rendered silhouette pixels for {shape:?} at 32x32");
    }
}

#[test]
fn render_boxes_encloses_rotated_ship_and_triangle_vertices() {
    use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_4};

    for shape in [ProceduralShape::Ship, ProceduralShape::Triangle] {
        let mut spec = minimal_spec();
        spec.resolution = [128, 128];
        spec.theme = ProceduralTheme {
            style: ProceduralBackdrop::Plain,
            background: [0, 0, 0],
            accent: [0, 0, 0],
            wall_color: [0, 0, 0],
        };
        spec.player = ProceduralPlayerSpec {
            class_name: "craft".into(),
            shape,
            color: [255, 80, 40],
            radius: 0.10,
            speed: 0.05,
            start_pos: [0.50, 0.50],
            hp: 1,
        };
        spec.action_space = ActionSpace::Discrete { names: ["turn_45"].map(Into::into).to_vec() };
        spec.action_bindings = vec![ProceduralActionBinding::Turn { radians: FRAC_PI_4 }];
        spec.entities = vec![ProceduralEntitySpec {
            class_name: "beacon".into(),
            color: [0, 0, 255],
            radius: 0.02,
            count: 1,
            motion: ProceduralMotion::Static,
            spawn_region: ProceduralSpawnRegion::Top,
            ..Default::default()
        }];
        spec.rules = ProceduralRules { approach_class: None, contacts: Vec::new(), ..Default::default() };

        let mut env = ProceduralEnv::new(spec).unwrap();
        env.reset(7);
        let out = env.step(&Action::Discrete(0)); // Rotate 45 deg: facing = [FRAC_1_SQRT_2, -FRAC_1_SQRT_2].
        let pb = env.render_boxes()[0];

        let (wf, hf) = (128.0f32, 128.0f32);
        let (cx, cy, r) = (64.0f32, 64.0f32, 12.8f32);
        let (fx, fy) = (FRAC_1_SQRT_2, -FRAC_1_SQRT_2);
        let (px, py) = (-fy, fx);
        let verts: Vec<[f32; 2]> = match shape {
            ProceduralShape::Ship => vec![
                [cx + fx * r, cy + fy * r],
                [cx - fx * r * 0.78 + px * r * 0.90, cy - fy * r * 0.78 + py * r * 0.90],
                [cx - fx * r * 0.35, cy - fy * r * 0.35],
                [cx - fx * r * 0.78 - px * r * 0.90, cy - fy * r * 0.78 - py * r * 0.90],
            ],
            ProceduralShape::Triangle => vec![
                [cx + fx * r, cy + fy * r],
                [cx - fx * r * 0.82 + px * r * 0.82, cy - fy * r * 0.82 + py * r * 0.82],
                [cx - fx * r * 0.82 - px * r * 0.82, cy - fy * r * 0.82 - py * r * 0.82],
            ],
            _ => unreachable!(),
        };

        // Sanity check: rotated shape genuinely extends beyond naive cx ± r / cy ± r square.
        assert!(
            verts.iter().any(|v| (v[0] - cx).abs() > r + 1.0 || (v[1] - cy).abs() > r + 1.0),
            "expected rotated {shape:?} vertices to protrude beyond naive ±r box"
        );

        let x0 = (pb.cx - pb.w * 0.5) * wf;
        let x1 = (pb.cx + pb.w * 0.5) * wf;
        let y0 = (pb.cy - pb.h * 0.5) * hf;
        let y1 = (pb.cy + pb.h * 0.5) * hf;
        for v in &verts {
            assert!(
                v[0] >= x0 - 1e-3 && v[0] <= x1 + 1e-3 && v[1] >= y0 - 1e-3 && v[1] <= y1 + 1e-3,
                "rotated {shape:?} vertex {v:?} outside FrameBox [{x0}, {y0}, {x1}, {y1}]"
            );
        }

        // Also confirm every strongly rendered orange-red craft pixel lies within the exported box.
        for py_i in 0..128usize {
            for px_i in 0..128usize {
                let off = (py_i * 128 + px_i) * 3;
                let (cr, cg, cb) = (out.frame.data[off], out.frame.data[off + 1], out.frame.data[off + 2]);
                if cr >= 145 && cb < 100 && cg < 100 {
                    let (vx, vy) = (px_i as f32 + 0.5, py_i as f32 + 0.5);
                    assert!(
                        vx >= x0 - 1e-3 && vx <= x1 + 1e-3 && vy >= y0 - 1e-3 && vy <= y1 + 1e-3,
                        "rotated {shape:?} rendered pixel ({vx}, {vy}) outside FrameBox [{x0}, {y0}, {x1}, {y1}]"
                    );
                }
            }
        }
    }
}

#[test]
fn swept_ccd_catches_grazing_deadly_and_solid_wall_contacts() {
    let make_graze_spec = |start_pos: [f32; 2], walls: Vec<ProceduralWall>, hp: u32| {
        let mut spec = minimal_spec();
        spec.player.start_pos = start_pos;
        spec.player.radius = 0.02;
        spec.player.speed = 0.25;
        spec.player.hp = hp;
        spec.action_space = ActionSpace::Discrete { names: ["right"].map(Into::into).to_vec() };
        spec.action_bindings = vec![ProceduralActionBinding::Move { dx: 1.0, dy: 0.0 }];
        spec.walls = walls;
        spec.entities = vec![ProceduralEntitySpec {
            class_name: "marker".into(),
            count: 1,
            motion: ProceduralMotion::Static,
            spawn_region: ProceduralSpawnRegion::Bottom,
            ..Default::default()
        }];
        spec.rules = ProceduralRules { approach_class: None, contacts: Vec::new(), ..Default::default() };
        spec
    };

    // 1. Exact grazing deadly wall scenario (substepping at 0.45*r completely skips this overlap):
    //    r = 0.02, start (0.5, 0.48001), dx = 0.25 past deadly wall at (0.5044, 0.5, w=0.0005, h=0.02).
    let deadly_thin = ProceduralWall { x: 0.5044, y: 0.5, w: 0.0005, h: 0.02, solid: false, deadly: true };
    let mut deadly_env =
        ProceduralEnv::new(make_graze_spec([0.5, 0.48001], vec![deadly_thin.clone()], 1)).unwrap();
    deadly_env.reset(1);
    let out = deadly_env.step(&Action::Discrete(0));
    let hit_x = out.info.entities[0].x / deadly_env.resolution()[0] as f32;
    assert_eq!(out.done, DoneFlag::Terminated, "grazing contact with thin deadly wall must terminate");
    assert_ne!(out.info.events & event::MISS, 0);
    assert_ne!(out.info.events & event::COLLISION, 0);
    assert!(out.reward <= -1.0, "expected deadly wall penalty, got {}", out.reward);
    assert!(
        (hit_x - 0.50377).abs() < 1e-3,
        "player should stop at exact grazing contact (~0.50377), got {hit_x}"
    );

    // 2. Multi-HP player grazing the same deadly non-solid wall takes exactly one hit and continues.
    let mut hp2_env =
        ProceduralEnv::new(make_graze_spec([0.5, 0.48001], vec![deadly_thin.clone()], 2)).unwrap();
    hp2_env.reset(2);
    let hp2_out = hp2_env.step(&Action::Discrete(0));
    assert_eq!(hp2_out.done, DoneFlag::Running);
    assert!(
        (hp2_out.info.score - (-1.0)).abs() < 1e-5,
        "expected single -1.0 hit, got {}",
        hp2_out.info.score
    );
    assert_ne!(hp2_out.info.events & event::COLLISION, 0);

    // 3. True near-miss (y = 0.47999 -> clearance 0.02001 > r = 0.02) must NOT falsely trigger a hit.
    let mut miss_env = ProceduralEnv::new(make_graze_spec([0.5, 0.47999], vec![deadly_thin], 1)).unwrap();
    miss_env.reset(3);
    let miss_out = miss_env.step(&Action::Discrete(0));
    assert_eq!(miss_out.done, DoneFlag::Running, "near-miss outside radius must not hit deadly wall");
    assert_eq!(miss_out.info.events & (event::COLLISION | event::MISS), 0);

    // 4. Grazing contact with a thin solid wall must detect contact, emit WALL_BOUNCE, and deflect cleanly.
    let solid_thin = ProceduralWall { x: 0.5044, y: 0.5, w: 0.0005, h: 0.02, solid: true, deadly: false };
    let mut solid_env = ProceduralEnv::new(make_graze_spec([0.5, 0.48001], vec![solid_thin], 1)).unwrap();
    solid_env.reset(4);
    let solid_out = solid_env.step(&Action::Discrete(0));
    let py = solid_out.info.entities[0].y / solid_env.resolution()[1] as f32;
    let pvy = solid_out.info.entities[0].vy / solid_env.resolution()[1] as f32;
    assert_ne!(
        solid_out.info.events & event::WALL_BOUNCE,
        0,
        "grazing thin solid wall must trigger WALL_BOUNCE"
    );
    assert!(py < 0.48, "grazing thin solid wall must deflect player upward past corner (y<0.48), got {py}");
    assert!(pvy < 0.0, "grazing thin solid wall must impart upward deflection velocity, got vy={pvy}");

    // 5. Chronological ordering: a solid wall in front of a deadly wall blocks the player before the deadly wall.
    let shield_solid = ProceduralWall { x: 0.55, y: 0.40, w: 0.01, h: 0.20, solid: true, deadly: false };
    let behind_deadly = ProceduralWall { x: 0.60, y: 0.40, w: 0.01, h: 0.20, solid: false, deadly: true };
    let mut shielded_env =
        ProceduralEnv::new(make_graze_spec([0.50, 0.50], vec![behind_deadly, shield_solid], 1)).unwrap();
    shielded_env.reset(5);
    let shielded_out = shielded_env.step(&Action::Discrete(0));
    let sx = shielded_out.info.entities[0].x / shielded_env.resolution()[0] as f32;
    assert_eq!(
        shielded_out.done,
        DoneFlag::Running,
        "solid wall must shield player from deadly wall behind it"
    );
    assert_eq!(shielded_out.info.events & event::MISS, 0);
    assert_ne!(shielded_out.info.events & event::WALL_BOUNCE, 0);
    assert!(sx <= 0.55 - 0.02 + 1e-3, "expected player stopped before solid shield (x<=0.53), got {sx}");
}
