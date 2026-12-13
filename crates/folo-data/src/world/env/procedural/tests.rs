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
