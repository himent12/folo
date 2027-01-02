mod common;

use common::fnv1a_step;
use common::world::{cont, disc, env_cfg};
use folo_data::Rng;
use folo_data::world::{
    ALL_ENV_NAMES, ARCADE_ENV_NAMES, Action, DoneFlag, ENV_NAMES, Environment, FlipActionMap, FrameCodec,
    GAME_3D_ENV_NAMES, Policy, PolicyKind, ScriptedPolicy, StepOut, WorldSynthConfig, check_world,
    create_env, event, infer_flip_action_map, l1, mean_tracking_error, motion_delta_l1, mse, open_world,
    psnr, ssim, track_entities_by_color, visibility_recall, write_world_synth,
};
use folo_test_support::TestDir;
use std::collections::HashSet;

const ARCADE_AND_3D_CASES: &[(&str, Option<bool>)] = &[
    ("pong", Some(false)),
    ("pong", Some(true)),
    ("snake", None),
    ("shooter", None),
    ("pacman", None),
    ("fps3d", Some(false)),
    ("fps3d", Some(true)),
    ("flight3d", Some(false)),
    ("flight3d", Some(true)),
    ("racer3d", Some(false)),
    ("racer3d", Some(true)),
];

fn mk_env(name: &str, res: [u32; 2], max_steps: u32, continuous: Option<bool>) -> Box<dyn Environment> {
    create_env(name, env_cfg(res, max_steps, continuous)).unwrap()
}

#[track_caller]
fn assert_frozen(env: &mut dyn Environment, last: &StepOut, want: DoneFlag) {
    let noop = env.action_space().default_action();
    let after = env.step(&noop);
    assert_eq!(
        (after.reward, after.done, after.info, after.frame.data),
        (0.0, want, last.info.clone(), last.frame.data.clone())
    );
}

fn step_n(env: &mut dyn Environment, act: &Action, n: usize) -> StepOut {
    (0..n).map(|_| env.step(act)).last().unwrap()
}

fn run_policy(
    name: &str,
    res: [u32; 2],
    cont: Option<bool>,
    kind: PolicyKind,
    seed: u64,
    rng_mask: u64,
    steps: u32,
) -> (f32, StepOut, u32, Vec<StepOut>) {
    let mut env = mk_env(name, res, steps, cont);
    let (space, mut pol, mut rng) =
        (env.action_space(), ScriptedPolicy::new(kind), Rng::new(seed ^ rng_mask));
    let mut out = env.reset(seed);
    let (mut total_r, mut events, mut trace) = (0.0f32, 0u32, vec![out.clone()]);
    for _ in 0..steps {
        let act = pol.act(name, &space, &out.info, &mut rng);
        assert!(space.contains(&act), "{name} out-of-range {act:?}");
        out = env.step(&act);
        total_r += out.reward;
        events |= out.info.events;
        trace.push(out.clone());
        if out.done.is_done() {
            break;
        }
    }
    (total_r, out, events, trace)
}

#[test]
fn registry_golden_digests_clone_resolutions_tracking_and_metrics() {
    assert_eq!(
        (ENV_NAMES, ARCADE_ENV_NAMES, GAME_3D_ENV_NAMES),
        (
            ["arena", "breakout", "drive"],
            ["pong", "snake", "shooter", "pacman"],
            ["fps3d", "flight3d", "racer3d"]
        )
    );

    // Bit-exact golden digests for core envs (never change hashes).
    let core_pol = PolicyKind::Mixed { expert_prob: 0.5, sticky_prob: 0.5, edge_probe_prob: 0.15 };
    for (name, c, want_px, want_info) in [
        ("arena", Some(false), 0x19ef_1906_4edc_f41b, 0x0a23_d807_94c5_af43),
        ("arena", Some(true), 0xef61_f7ed_9b73_1387, 0xe05c_f181_6dc9_baf3),
        ("breakout", Some(false), 0xca3c_a4dd_5001_1f2a, 0x6253_7ca1_4964_5518),
        ("breakout", Some(true), 0x4ffc_6402_fd6a_95f7, 0xab0f_88e7_6e68_cfd6),
        ("drive", Some(false), 0x4287_8f11_f206_bb02, 0x3022_fbf9_99ca_fade),
        ("drive", Some(true), 0xa4cc_775a_7c61_65b0, 0xbd56_5cb4_1b13_3c33),
    ] {
        let digest = |seed| {
            run_policy(name, [64, 64], c, core_pol.clone(), seed, 0x1234_5678, 24).3.iter().fold(
                (0xcbf2_9ce4_8422_2325, 0xcbf2_9ce4_8422_2325),
                |(ph, ih), o| {
                    (
                        fnv1a_step(ph, &o.frame.data),
                        fnv1a_step(ih, serde_json::to_string(&o.info).unwrap().as_bytes()),
                    )
                },
            )
        };
        let a = digest(42);
        assert_eq!((a, a), (digest(42), (want_px, want_info)), "{name} {c:?}");
        assert_ne!(a.0, digest(43).0);
    }

    for &name in &ALL_ENV_NAMES {
        let mut env = mk_env(name, [64, 64], 64, None);
        assert_eq!(env.name(), name);
        env.action_space().validate().unwrap();
        assert!(
            create_env(name, env_cfg([31, 64], 64, None)).is_err()
                && create_env(name, env_cfg([8192, 8192], 64, None)).is_err()
        );

        // Clone-box branching parity & divergence.
        let noop = env.action_space().default_action();
        let _ = env.reset(7);
        assert!(!step_n(&mut *env, &noop, 2).done.is_done());
        let (mut same, mut diff) = (env.clone_box(), env.clone_box());
        let (act_a, act_b) = match name {
            "arena" => (Action::Discrete(4), Action::Discrete(3)),
            "breakout" | "pong" | "flight3d" => (Action::Discrete(1), Action::Discrete(2)),
            "drive" => (Action::Continuous(vec![1.0, 1.0]), Action::Continuous(vec![-1.0, -0.5])),
            "snake" => {
                if env.state_info().entities.iter().find(|e| e.kind == "head").unwrap().vx.abs() > 0.1 {
                    (Action::Discrete(1), Action::Discrete(2))
                } else {
                    (Action::Discrete(3), Action::Discrete(4))
                }
            }
            "shooter" => (Action::Discrete(4), Action::Discrete(5)),
            "pacman" | "fps3d" => (Action::Discrete(3), Action::Discrete(4)),
            _ => (Action::Continuous(vec![-0.9, 1.0]), Action::Continuous(vec![0.9, 1.0])),
        };
        for _ in 0..5 {
            let (o1, o2, _) = (env.step(&act_a), same.step(&act_a), diff.step(&act_b));
            assert_eq!(
                (o1.frame.data, o1.reward, o1.done, o1.info),
                (o2.frame.data, o2.reward, o2.done, o2.info)
            );
        }
        assert_ne!(env.render().data, diff.render().data, "{name}");

        let is_3d = GAME_3D_ENV_NAMES.contains(&name);
        for &res in if is_3d { &[[33, 33], [160, 96]][..] } else { &[[32, 32], [160, 96]] } {
            let mut er = mk_env(name, res, 32, None);
            let s0 = er.reset(11);
            assert_eq!(
                (s0.frame.width, s0.frame.height, !s0.info.entities.is_empty()),
                (res[0], res[1], true)
            );
            if is_3d {
                let colors: HashSet<_> = s0.frame.data.as_chunks::<3>().0.iter().copied().collect();
                let act = match name {
                    "fps3d" => Action::Discrete(4),
                    "flight3d" => Action::Discrete(2),
                    _ => Action::Continuous(vec![0.8, 1.0]),
                };
                let s2 = step_n(&mut *er, &act, 2);
                assert!(colors.len() >= 16 && l1(&s0.frame, &s2.frame).unwrap() > 0.015);
            }
        }
        if !is_3d {
            let tr = run_policy(name, [96, 96], None, PolicyKind::Expert, 11, 0, 2).3;
            let tracks = track_entities_by_color(&tr[1].frame, &tr[1].info.entities, 40);
            assert!(
                visibility_recall(&tracks) >= 0.85 && mean_tracking_error(&tracks).unwrap() < 3.0,
                "{name}"
            );
            if name == "arena" {
                let (cm, cl, cp, cs, cd) = (
                    mse(&tr[0].frame, &tr[2].frame).unwrap(),
                    l1(&tr[0].frame, &tr[2].frame).unwrap(),
                    psnr(&tr[0].frame, &tr[2].frame).unwrap(),
                    ssim(&tr[0].frame, &tr[2].frame).unwrap(),
                    motion_delta_l1(&tr[0].frame, &tr[2].frame).unwrap(),
                );
                assert!(
                    cm > 0.0 && cl > 0.0 && cd == cl && (5.0..80.0).contains(&cp) && (0.0..1.0).contains(&cs)
                );
            }
        }
    }
}

#[test]
fn sanitize_malformed_actions_termination_freeze_and_fep_roundtrip() {
    let malformed = [
        Action::Continuous(vec![f32::NAN; 4]),
        Action::Continuous(vec![f32::INFINITY, f32::NEG_INFINITY]),
        Action::Continuous(vec![]),
        Action::Discrete(999),
    ];
    for &(name, c) in ARCADE_AND_3D_CASES {
        let mut env = mk_env(name, [48, 48], 20, c);
        let _ = env.reset(13);
        for act in &malformed {
            let out = env.step(act);
            assert!(
                out.reward.is_finite()
                    && out.info.entities.iter().all(|e| [e.x, e.y, e.vx, e.vy].iter().all(|v| v.is_finite()))
            );
        }
        let mut env_t = mk_env(name, [48, 48], 3, c);
        let _ = env_t.reset(4);
        let noop = env_t.action_space().default_action();
        let mut last = env_t.step(&noop);
        while !last.done.is_done() {
            last = env_t.step(&noop);
        }
        assert_eq!(last.done, DoneFlag::Truncated);
        assert_frozen(&mut *env_t, &last, DoneFlag::Truncated);
    }

    let tmp = TestDir::new("world-envs-synth");
    for &name in ARCADE_ENV_NAMES.iter().chain(GAME_3D_ENV_NAMES.iter()) {
        let mut term = None;
        'seeds: for seed in 0..12u64 {
            let mut env = mk_env(name, [48, 48], 220, None);
            let _ = env.reset(seed);
            let act = if name == "racer3d" {
                Action::Continuous(vec![0.0, 1.0])
            } else {
                env.action_space().default_action()
            };
            for _ in 0..220 {
                let out = env.step(&act);
                if out.done == DoneFlag::Terminated {
                    term = Some((env, out));
                    break 'seeds;
                }
                if out.done.is_done() {
                    break;
                }
            }
        }
        let (mut env, last) = term.unwrap_or_else(|| panic!("{name} did not terminate"));
        assert_frozen(&mut *env, &last, DoneFlag::Terminated);

        let out_dir = tmp.path().join(name);
        let written = write_world_synth(
            &WorldSynthConfig {
                environment: name.into(),
                episodes: 4,
                val_fraction: 0.25,
                resolution: [48, 48],
                max_steps: 24,
                codec: FrameCodec::RawRgb24,
                seed: 99,
                ..Default::default()
            },
            &out_dir,
        )
        .unwrap();
        assert_eq!(
            (written.episodes, open_world(&out_dir).unwrap().manifest.environment.as_deref()),
            ([3, 1], Some(name))
        );
        assert!(!check_world(&out_dir, &Default::default()).unwrap().has_errors());
    }
}

#[test]
fn paired_and_expert_policies_and_physics_regressions() {
    let space = cont(&["angle", "fixed", "wide"], &[-3., 2., -f32::MAX], &[1., 2., f32::MAX]);
    let (mut pol, mut rng, info) =
        (ScriptedPolicy::new(PolicyKind::Paired), Rng::new(42), Default::default());
    let take = |p: &mut ScriptedPolicy, r: &mut Rng| {
        let a = p.act("", &space, &info, r);
        assert!(space.contains(&a));
        a.as_continuous().unwrap()[0]
    };
    let (first, second) = (take(&mut pol, &mut rng), take(&mut pol, &mut rng));
    let mean = (first + second) * 0.5;
    let third = take(&mut pol, &mut rng);
    assert!(
        (mean + 1.).abs() >= 0.5
            && first != third
            && (mean - 0.5 * (third + take(&mut pol, &mut rng))).abs() < 1e-6
    );
    pol.reset();
    assert_eq!(take(&mut pol, &mut Rng::new(42)), first);
    pol.reset();
    let discrete = disc(&["L", "R"]);
    assert_eq!(pol.act("", &discrete, &info, &mut rng), pol.act("", &discrete, &info, &mut rng));

    // Expert beats random across arcade & 3D envs and reaches core/3D objectives.
    for (name, res, c, max_steps, margin) in [
        ("arena", [96, 96], None, 90, 0.0),
        ("breakout", [96, 96], None, 90, 0.0),
        ("drive", [96, 96], None, 120, 0.0),
        ("pong", [96, 96], None, 120, 0.0),
        ("snake", [96, 96], None, 120, 0.0),
        ("shooter", [96, 96], None, 120, 0.0),
        ("pacman", [96, 96], None, 120, 0.0),
        ("fps3d", [64, 64], Some(false), 110, 1.5),
        ("fps3d", [64, 64], Some(true), 110, 1.5),
        ("flight3d", [64, 64], Some(false), 110, 1.5),
        ("flight3d", [64, 64], Some(true), 110, 1.5),
        ("racer3d", [64, 64], Some(false), 110, 1.5),
        ("racer3d", [64, 64], Some(true), 110, 1.5),
    ] {
        let (mut exp_r, mut rnd_r) = (0.0, 0.0);
        for seed in 1..=3u64 {
            exp_r += run_policy(name, res, c, PolicyKind::Expert, seed, 0xA11CE, max_steps).0;
            rnd_r +=
                run_policy(name, res, c, PolicyKind::Random { sticky_prob: 0.25 }, seed, 0xB0B0, max_steps).0;
        }
        assert!(exp_r / 3.0 > rnd_r / 3.0 + margin, "{name} {c:?}: {exp_r:.2} vs {rnd_r:.2}");
    }

    // Physics, occlusion, velocity, and 3D flip regressions.
    let (d, cv) = (Action::Discrete, |v: &[f32]| Action::Continuous(v.to_vec()));
    let mut snake = mk_env("snake", [64, 64], 32, None);
    let head = snake.reset(5).info.entities.into_iter().find(|e| e.kind == "head").unwrap();
    let opp = match (head.vx > 0.1, head.vx < -0.1, head.vy > 0.1) {
        (true, _, _) => 3,
        (_, true, _) => 4,
        (_, _, true) => 1,
        _ => 2,
    };
    assert_eq!(snake.step(&d(opp)).done, DoneFlag::Running);

    let mut sh = mk_env("shooter", [96, 256], 40, None);
    let _ = sh.reset(6);
    assert!(sh.step(&d(3)).reward + (0..6).map(|_| sh.step(&d(0)).reward).sum::<f32>() >= 1.0);
    let tr = run_policy("shooter", [64, 160], None, PolicyKind::Expert, 2, 33, 240).3;
    let mut seen: HashSet<u32> = tr[0].info.entities.iter().map(|e| e.id).collect();
    let (mut saw_desc, mut saw_clear) = (false, false);
    for o in &tr[1..] {
        if (o.info.events & event::GOAL) != 0 {
            saw_clear = true;
            assert!(
                o.info
                    .entities
                    .iter()
                    .filter(|e| e.kind == "enemy" && e.active)
                    .all(|e| !seen.contains(&e.id))
            );
        }
        for e in &o.info.entities {
            seen.insert(e.id);
            if e.kind == "enemy" && e.active && e.vy > 0.0 {
                assert_eq!(e.vx, 0.0);
                saw_desc = true;
            }
            if e.kind == "enemy" && !e.active {
                assert_eq!((e.vx, e.vy), (0.0, 0.0));
            }
        }
    }
    assert!(saw_desc && saw_clear);

    let mut pm = mk_env("pacman", [64, 64], 20, None);
    let _ = pm.reset(0);
    assert!(step_n(&mut *pm, &d(3), 4).reward >= 1.0);
    let fright: Vec<_> = pm
        .step(&d(1))
        .info
        .entities
        .into_iter()
        .filter(|e| e.kind == "frightened_ghost" && e.active)
        .collect();
    assert!(fright.len() == 2 && fright.iter().all(|g| (g.vx, g.vy) == (0.0, 0.0)));
    assert_eq!(
        run_policy("pacman", [32, 256], None, PolicyKind::Expert, 31, 90, 120).2 & event::WALL_BOUNCE,
        0
    );

    let mut fps = mk_env("fps3d", [32, 32], 64, None);
    let _ = fps.reset(16);
    step_n(&mut *fps, &d(4), 2);
    let (s1, _, s2) = (fps.step(&d(7)), fps.step(&d(0)), fps.step(&d(7)));
    assert!(
        s2.info.entities.iter().find(|e| e.id == 12).unwrap().active && s1.reward == 0.0 && s2.reward == 0.0
    );

    let mut flt = mk_env("flight3d", [32, 32], 64, Some(true));
    let _ = flt.reset(4);
    step_n(&mut *flt, &cv(&[0.0, 0.0, -1.0]), 11);
    assert_eq!(flt.step(&cv(&[-1.0, 1.0, -1.0])).info.events & event::GOAL, 0);
    let _ = flt.reset(0);
    let (b1, b2) = (flt.step(&cv(&[1.0, 0.0, 1.0])), flt.step(&cv(&[1.0, 0.0, -1.0])));
    let bolt1 = b1.info.entities.iter().find(|e| e.kind == "bolt").unwrap();
    let bolt2 = b2.info.entities.iter().find(|e| e.id == bolt1.id).unwrap();
    assert!((bolt2.vx - (bolt2.x - bolt1.x)).abs() < 1e-4 && (bolt2.vy - (bolt2.y - bolt1.y)).abs() < 1e-4);

    let mut rcr = mk_env("racer3d", [64, 64], 90, Some(true));
    let mut prev = rcr.reset(0).info;
    for _ in 0..20 {
        let cur = rcr.step(&cv(&[0.15, 0.9])).info;
        for e in &cur.entities {
            if let Some(pe) = prev.entities.iter().find(|p| p.id == e.id) {
                assert!((e.vx - (e.x - pe.x)).abs() < 1e-3 && (e.vy - (e.y - pe.y)).abs() < 1e-3);
            }
        }
        prev = cur;
    }

    for (name, dims) in [("fps3d", vec![1, 2]), ("flight3d", vec![0]), ("racer3d", vec![0])] {
        assert_eq!(
            infer_flip_action_map(&mk_env(name, [64, 64], 64, Some(true)).action_space()),
            Some(FlipActionMap::ContinuousNegate { dims })
        );
        assert!(matches!(
            infer_flip_action_map(&mk_env(name, [64, 64], 64, Some(false)).action_space()),
            Some(FlipActionMap::Discrete { .. })
        ));
    }
}
