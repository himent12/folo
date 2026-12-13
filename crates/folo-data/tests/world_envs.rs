use folo_data::Rng;
use folo_data::world::{
    ALL_ENV_NAMES, ARCADE_ENV_NAMES, Action, ActionSpace, DoneFlag, ENV_NAMES, EnvConfig, FlipActionMap,
    FrameCodec, GAME_3D_ENV_NAMES, Policy, PolicyKind, ScriptedPolicy, StepOut, WorldDataset,
    WorldSynthConfig, check_world, create_env, event, infer_flip_action_map, l1, mean_tracking_error,
    motion_delta_error, motion_delta_l1, mse, open_world, psnr, ssim, track_entities_by_color,
    visibility_recall, write_world_synth,
};
use folo_test_support::TestDir;
use std::collections::HashSet;

fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn run_policy(
    name: &str,
    res: [u32; 2],
    cont: Option<bool>,
    kind: PolicyKind,
    seed: u64,
    rng_mask: u64,
    steps: u32,
) -> (f32, u32, StepOut, u32, Vec<StepOut>) {
    let mut env = create_env(
        name,
        EnvConfig { resolution: res, max_steps: steps, continuous: cont, ..Default::default() },
    )
    .unwrap();
    let space = env.action_space();
    let mut pol = ScriptedPolicy::new(kind);
    let mut rng = Rng::new(seed ^ rng_mask);
    let mut out = env.reset(seed);
    let (mut total_r, mut n_steps, mut events) = (0.0f32, 0u32, 0u32);
    let mut trace = vec![out.clone()];
    for _ in 0..steps {
        let act = pol.act(name, &space, &out.info, &mut rng);
        assert!(space.contains(&act), "{name} out-of-range action {act:?}");
        out = env.step(&act);
        total_r += out.reward;
        n_steps += 1;
        events |= out.info.events;
        trace.push(out.clone());
        if out.done.is_done() {
            break;
        }
    }
    (total_r, n_steps, out, events, trace)
}

#[test]
fn registry_golden_digests_and_byte_exact_determinism() {
    assert_eq!(ENV_NAMES, ["arena", "breakout", "drive"]);
    assert_eq!(ARCADE_ENV_NAMES, ["pong", "snake", "shooter", "pacman"]);
    assert_eq!(GAME_3D_ENV_NAMES, ["fps3d", "flight3d", "racer3d"]);
    assert_eq!(
        ALL_ENV_NAMES,
        ["arena", "breakout", "drive", "pong", "snake", "shooter", "pacman", "fps3d", "flight3d", "racer3d"]
    );
    for &name in &ALL_ENV_NAMES {
        let env = create_env(name, EnvConfig { resolution: [64, 64], ..Default::default() }).unwrap();
        assert_eq!(env.name(), name);
        env.action_space().validate().unwrap();
        for bad in [[u32::MAX, u32::MAX], [8192, 8192], [31, 64]] {
            assert!(create_env(name, EnvConfig { resolution: bad, ..Default::default() }).is_err());
        }
    }
    for &name in &GAME_3D_ENV_NAMES {
        for cont in [Some(false), Some(true)] {
            let sp =
                create_env(name, EnvConfig { resolution: [64, 64], continuous: cont, ..Default::default() })
                    .unwrap()
                    .action_space();
            assert_eq!(matches!(sp, ActionSpace::Continuous { .. }), cont == Some(true));
        }
    }
    assert!(matches!(
        create_env("pong", EnvConfig { resolution: [64, 64], continuous: Some(true), ..Default::default() })
            .unwrap()
            .action_space(),
        ActionSpace::Continuous { dim: 1, .. }
    ));

    // Golden digests for core envs (must stay bit-exact across runs and platforms).
    let core_golden: [(&str, Option<bool>, u64, u64); 6] = [
        ("arena", Some(false), 0x19ef_1906_4edc_f41b, 0x0a23_d807_94c5_af43),
        ("arena", Some(true), 0xef61_f7ed_9b73_1387, 0xe05c_f181_6dc9_baf3),
        ("breakout", Some(false), 0xca3c_a4dd_5001_1f2a, 0x6253_7ca1_4964_5518),
        ("breakout", Some(true), 0x4ffc_6402_fd6a_95f7, 0xab0f_88e7_6e68_cfd6),
        ("drive", Some(false), 0x4287_8f11_f206_bb02, 0x3022_fbf9_99ca_fade),
        ("drive", Some(true), 0xa4cc_775a_7c61_65b0, 0xbd56_5cb4_1b13_3c33),
    ];
    let core_pol = PolicyKind::Mixed { expert_prob: 0.5, sticky_prob: 0.5, edge_probe_prob: 0.15 };
    for (name, cont, want_px, want_info) in core_golden {
        let digest = |seed| {
            let (_, _, _, _, tr) = run_policy(name, [64, 64], cont, core_pol.clone(), seed, 0x1234_5678, 24);
            tr.iter().fold((0xcbf2_9ce4_8422_2325, 0xcbf2_9ce4_8422_2325), |(ph, ih), o| {
                (fnv1a(ph, &o.frame.data), fnv1a(ih, serde_json::to_string(&o.info).unwrap().as_bytes()))
            })
        };
        let a = digest(42);
        assert_eq!(a, digest(42), "{name} {cont:?} determinism");
        assert_eq!(a, (want_px, want_info), "{name} {cont:?} golden digest mismatch");
        assert_ne!(a.0, digest(43).0, "{name} seed divergence");
    }

    // Byte-exact determinism & seed divergence across arcade + 3D envs.
    let det_cases: &[(&str, Option<bool>)] = &[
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
    let mixed = PolicyKind::Mixed { expert_prob: 0.55, sticky_prob: 0.45, edge_probe_prob: 0.15 };
    for &(name, cont) in det_cases {
        let trace = |seed| {
            let (_, _, _, _, tr) = run_policy(name, [64, 64], cont, mixed.clone(), seed, 0x55AA_1234, 24);
            tr.into_iter().map(|o| (o.frame.data, o.reward, o.done)).collect::<Vec<_>>()
        };
        let a = trace(42);
        let b = trace(43);
        assert_eq!(a, trace(42), "{name} {cont:?} byte-exact determinism");
        assert!(a.iter().zip(&b).any(|(x, y)| x.0 != y.0), "{name} {cont:?} seed pixel divergence");
    }
}

#[test]
fn all_envs_clone_box_branching_resolutions_tracking_and_metrics() {
    for &name in &ALL_ENV_NAMES {
        let mut env =
            create_env(name, EnvConfig { resolution: [64, 64], max_steps: 64, ..Default::default() })
                .unwrap();
        let noop = env.action_space().default_action();
        let _ = env.reset(7);
        for _ in 0..2 {
            assert!(!env.step(&noop).done.is_done(), "{name} done too early");
        }
        let (mut same, mut diff) = (env.clone_box(), env.clone_box());
        let (act_a, act_b) = match name {
            "arena" => (Action::Discrete(4), Action::Discrete(3)),
            "breakout" | "pong" | "flight3d" => (Action::Discrete(1), Action::Discrete(2)),
            "drive" => (Action::Continuous(vec![1.0, 1.0]), Action::Continuous(vec![-1.0, -0.5])),
            "snake" => {
                let h = env.state_info().entities.into_iter().find(|e| e.kind == "head").unwrap();
                if h.vx.abs() > 0.1 {
                    (Action::Discrete(1), Action::Discrete(2))
                } else {
                    (Action::Discrete(3), Action::Discrete(4))
                }
            }
            "shooter" => (Action::Discrete(4), Action::Discrete(5)),
            "pacman" | "fps3d" => (Action::Discrete(3), Action::Discrete(4)),
            "racer3d" => (Action::Continuous(vec![-0.9, 1.0]), Action::Continuous(vec![0.9, 1.0])),
            _ => unreachable!(),
        };
        for _ in 0..5 {
            let (o1, o2, _) = (env.step(&act_a), same.step(&act_a), diff.step(&act_b));
            assert_eq!(
                (o1.frame.data, o1.reward, o1.done, o1.info),
                (o2.frame.data, o2.reward, o2.done, o2.info)
            );
        }
        assert_ne!(env.render().data, diff.render().data, "{name} counterfactual must diverge");
    }

    // Resolutions, 3D visual richness + action responsiveness, and 2D entity tracking + IEEE metrics.
    for &name in &ALL_ENV_NAMES {
        let is_3d = GAME_3D_ENV_NAMES.contains(&name);
        let res_list: &[[u32; 2]] = if is_3d {
            &[[32, 32], [33, 33], [64, 64], [128, 128], [160, 96], [96, 160], [32, 256], [256, 32]]
        } else {
            &[[32, 32], [64, 64], [128, 128], [160, 96]]
        };
        for &res in res_list {
            let mut env =
                create_env(name, EnvConfig { resolution: res, max_steps: 32, ..Default::default() }).unwrap();
            let s0 = env.reset(11);
            assert_eq!(
                (s0.frame.width, s0.frame.height, s0.frame.data.len()),
                (res[0], res[1], (res[0] * res[1] * 3) as usize)
            );
            assert!(!s0.info.entities.is_empty());
            if is_3d {
                let mut colors = HashSet::new();
                for px in s0.frame.data.as_chunks::<3>().0 {
                    colors.insert(*px);
                    if colors.len() >= 16 {
                        break;
                    }
                }
                assert!(colors.len() >= 16, "{name} at {res:?} not visually rich");
                let act = match name {
                    "fps3d" => Action::Discrete(4),
                    "flight3d" => Action::Discrete(2),
                    _ => Action::Continuous(vec![0.8, 1.0]),
                };
                let s1 = env.step(&act);
                let s2 = env.step(&act);
                assert!(l1(&s0.frame, &s2.frame).unwrap() > 0.015, "{name} at {res:?} unresponsive");
                assert!(
                    s1.info
                        .entities
                        .iter()
                        .all(|e| [e.x, e.y, e.vx, e.vy, e.radius].iter().all(|v| v.is_finite()))
                );
            }
        }
        if !is_3d {
            let (_, _, _, _, tr) = run_policy(name, [96, 96], None, PolicyKind::Expert, 11, 0, 2);
            let (s0, s1, s2) = (&tr[0], &tr[1], &tr[2]);
            let tracks = track_entities_by_color(&s1.frame, &s1.info.entities, 40);
            assert!(visibility_recall(&tracks) >= 0.85, "{name} recall too low");
            assert!(mean_tracking_error(&tracks).unwrap() < 3.0, "{name} tracking err too high");
            if ENV_NAMES.contains(&name) {
                assert_eq!(mse(&s1.frame, &s1.frame).unwrap(), 0.0);
                assert_eq!(l1(&s1.frame, &s1.frame).unwrap(), 0.0);
                assert!(psnr(&s1.frame, &s1.frame).unwrap().is_infinite());
                assert!((ssim(&s1.frame, &s1.frame).unwrap() - 1.0).abs() < 1e-12);
                assert_eq!(motion_delta_error(&s0.frame, &s1.frame, &s0.frame, &s1.frame).unwrap(), 0.0);
                let (cm, cl, cp, cs, cd) = (
                    mse(&s0.frame, &s2.frame).unwrap(),
                    l1(&s0.frame, &s2.frame).unwrap(),
                    psnr(&s0.frame, &s2.frame).unwrap(),
                    ssim(&s0.frame, &s2.frame).unwrap(),
                    motion_delta_l1(&s0.frame, &s2.frame).unwrap(),
                );
                assert!(
                    cm > 0.0
                        && cl > 0.0
                        && cd == cl
                        && cp.is_finite()
                        && (5.0..80.0).contains(&cp)
                        && (0.0..1.0).contains(&cs)
                );
            }
        }
    }
}

#[test]
fn sanitize_malformed_actions_termination_freeze_and_fep_roundtrip() {
    let malformed = [
        Action::Continuous(vec![f32::NAN; 4]),
        Action::Continuous(vec![f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY]),
        Action::Continuous(vec![]),
        Action::Discrete(999),
    ];
    let cases: &[(&str, Option<bool>)] = &[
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
    for &(name, cont) in cases {
        let mut env = create_env(
            name,
            EnvConfig { resolution: [48, 48], max_steps: 20, continuous: cont, ..Default::default() },
        )
        .unwrap();
        let _ = env.reset(13);
        for act in &malformed {
            let out = env.step(act);
            assert!(
                out.reward.is_finite()
                    && out.info.entities.iter().all(|e| [e.x, e.y, e.vx, e.vy].iter().all(|v| v.is_finite()))
            );
        }
        // Post-Truncated freeze.
        let mut env_t = create_env(
            name,
            EnvConfig { resolution: [48, 48], max_steps: 3, continuous: cont, ..Default::default() },
        )
        .unwrap();
        let _ = env_t.reset(4);
        let noop = env_t.action_space().default_action();
        let mut last = env_t.step(&noop);
        while !last.done.is_done() {
            last = env_t.step(&noop);
        }
        assert_eq!(last.done, DoneFlag::Truncated);
        for _ in 0..2 {
            let after = env_t.step(&noop);
            assert_eq!(
                (after.reward, after.done, after.info, after.frame.data),
                (0.0, DoneFlag::Truncated, last.info.clone(), last.frame.data.clone())
            );
        }
    }

    // Genuine DoneFlag::Terminated reachability + post-Terminated freeze + .fep synth round-trip.
    let tmp = TestDir::new("world-envs-synth");
    for &name in ARCADE_ENV_NAMES.iter().chain(GAME_3D_ENV_NAMES.iter()) {
        let mut term = None;
        'seeds: for seed in 0..12u64 {
            let mut env =
                create_env(name, EnvConfig { resolution: [48, 48], max_steps: 220, ..Default::default() })
                    .unwrap();
            let _ = env.reset(seed);
            let act = if name == "racer3d" {
                Action::Continuous(vec![0.0, 1.0])
            } else {
                env.action_space().default_action()
            };
            let mut neg_r = false;
            for _ in 0..220 {
                let out = env.step(&act);
                neg_r |= out.reward < 0.0;
                if out.done == DoneFlag::Terminated {
                    term = Some((env, out, neg_r));
                    break 'seeds;
                }
                if out.done.is_done() {
                    break;
                }
            }
        }
        let (mut env, last, neg_r) = term.unwrap_or_else(|| panic!("{name} did not reach Terminated"));
        if ARCADE_ENV_NAMES.contains(&name) {
            assert!(neg_r, "{name} expected negative terminal penalty");
        }
        let noop = env.action_space().default_action();
        for _ in 0..2 {
            let after = env.step(&noop);
            assert_eq!(
                (after.reward, after.done, after.info, after.frame.data),
                (0.0, DoneFlag::Terminated, last.info.clone(), last.frame.data.clone())
            );
        }

        let out_dir = tmp.path().join(name);
        let cfg = WorldSynthConfig {
            environment: name.into(),
            episodes: 4,
            val_fraction: 0.25,
            resolution: [48, 48],
            max_steps: 24,
            codec: FrameCodec::RawRgb24,
            seed: 99,
            ..Default::default()
        };
        let written = write_world_synth(&cfg, &out_dir).unwrap();
        assert_eq!(written.episodes, [3, 1]);
        let ds = open_world(&out_dir).unwrap();
        assert_eq!(
            (ds.manifest.environment.as_deref(), ds.train.len(), ds.train.episode_resolution(0)),
            (Some(name), 3, [48, 48])
        );
        assert!(!check_world(&out_dir, &Default::default()).unwrap().has_errors());
    }
}

#[test]
fn paired_exploration_changes_controls_but_preserves_each_pair_mean() {
    let space = ActionSpace::Continuous {
        dim: 3,
        names: vec!["angle".into(), "fixed".into(), "wide".into()],
        low: vec![-3., 2., -f32::MAX],
        high: vec![1., 2., f32::MAX],
    };
    let mut pol = ScriptedPolicy::new(PolicyKind::Paired);
    let mut rng = Rng::new(42);
    let info = Default::default();
    let take = |p: &mut ScriptedPolicy, rng: &mut Rng| {
        let act = p.act("", &space, &info, rng);
        assert!(space.contains(&act));
        act.as_continuous().unwrap()[0]
    };
    // Random warm-ups must also respect the wide bounds and retain the
    // seeded draw on the ordinary axis.
    let mut warm = ScriptedPolicy::new(PolicyKind::Random { sticky_prob: 0.2 });
    assert_eq!(take(&mut warm, &mut Rng::new(42)), Rng::new(42).uniform(-3., 1.));
    let first = take(&mut pol, &mut rng);
    let second = take(&mut pol, &mut rng);
    let mean = (first + second) * 0.5;
    assert!((mean + 1.).abs() >= 0.5);
    let third = take(&mut pol, &mut rng);
    assert_ne!(first, third);
    assert!((mean - 0.5 * (third + take(&mut pol, &mut rng))).abs() < 1e-6);
    // Reset in the middle of a pair. Neither the direction nor its partner should leak.
    take(&mut pol, &mut rng);
    pol.reset();
    assert_eq!(take(&mut pol, &mut Rng::new(42)), first);
    pol.reset();
    let discrete = ActionSpace::Discrete { names: vec!["L".into(), "R".into()] };
    assert_eq!(pol.act("", &discrete, &info, &mut rng), pol.act("", &discrete, &info, &mut rng));
}

#[test]
fn expert_policies_outperform_random_and_hit_game_objectives() {
    // Core experts score + random/mixed action coverage.
    for (name, seed, steps) in [("arena", 3, 90), ("breakout", 5, 90), ("drive", 9, 120)] {
        let (_, _, out, _, _) = run_policy(name, [96, 96], None, PolicyKind::Expert, seed, 1, steps);
        assert!(out.info.score >= 1.0, "{name} expert score {}", out.info.score);
    }
    let mut rng = Rng::new(7);
    let mut rand_pol = ScriptedPolicy::new(PolicyKind::Random { sticky_prob: 0.4 });
    let mut a_env =
        create_env("arena", EnvConfig { resolution: [48, 48], max_steps: 60, ..Default::default() }).unwrap();
    let a_sp = a_env.action_space();
    let mut a_out = a_env.reset(21);
    let disc: HashSet<_> = (0..60)
        .map(|_| {
            let act = rand_pol.act("arena", &a_sp, &a_out.info, &mut rng);
            a_out = a_env.step(&act);
            act.as_discrete().unwrap()
        })
        .collect();
    assert!(disc.len() >= 5);
    let mut mix_pol = ScriptedPolicy::new(PolicyKind::default());
    let mut d_env =
        create_env("drive", EnvConfig { resolution: [48, 48], max_steps: 50, ..Default::default() }).unwrap();
    let d_sp = d_env.action_space();
    let mut d_out = d_env.reset(22);
    let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
    for _ in 0..50 {
        let act = mix_pol.act("drive", &d_sp, &d_out.info, &mut rng);
        let v = act.as_continuous().unwrap()[0];
        mn = mn.min(v);
        mx = mx.max(v);
        d_out = d_env.step(&act);
    }
    assert!(mx - mn > 0.5);

    // Arcade + 3D: expert outperforms random across 6 seeds.
    type CmpCase = (&'static str, [u32; 2], Option<bool>, u32, f32);
    let cmp_cases: &[CmpCase] = &[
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
    ];
    for &(name, res, cont, max_steps, margin) in cmp_cases {
        let (mut exp_r, mut exp_s, mut rnd_r, mut rnd_s) = (0.0, 0, 0.0, 0);
        for seed in 1..=6u64 {
            let (r, s, _, _, _) = run_policy(name, res, cont, PolicyKind::Expert, seed, 0xA11CE, max_steps);
            exp_r += r;
            exp_s += s;
            let (r, s, _, _, _) = run_policy(
                name,
                res,
                cont,
                PolicyKind::Random { sticky_prob: 0.25 },
                seed,
                0xB0B0,
                max_steps,
            );
            rnd_r += r;
            rnd_s += s;
        }
        assert!(exp_r / 6.0 > rnd_r / 6.0 + margin, "{name} {cont:?}: exp={exp_r:.2} vs rnd={rnd_r:.2}");
        if margin == 0.0 {
            assert!(exp_s >= rnd_s || exp_r > rnd_r + 2.0);
        }
    }

    // Specific mechanics & objectives across arcade & 3D suites.
    let (_, _, p_out, _, p_tr) = run_policy("pong", [96, 96], None, PolicyKind::Expert, 3, 777, 120);
    assert!(p_tr.iter().any(|o| o.reward >= 1.0) && p_out.info.score >= 1.0);
    let (_, _, s_out, _, s_tr) = run_policy("snake", [96, 96], None, PolicyKind::Expert, 5, 777, 120);
    let body = |o: &StepOut| o.info.entities.iter().filter(|e| e.kind == "body").count();
    assert!(s_tr.iter().any(|o| o.reward >= 1.0) && body(&s_out) > body(&s_tr[0]));
    let (_, _, _, _, sh_tr) = run_policy("shooter", [96, 96], None, PolicyKind::Expert, 7, 777, 120);
    assert!(sh_tr.iter().any(|o| o.info.entities.iter().any(|e| e.kind == "player_bullet" && e.active)));
    assert!(sh_tr.iter().any(|o| o.reward >= 1.0));
    let (_, _, pm_out, _, pm_tr) = run_policy("pacman", [96, 96], None, PolicyKind::Expert, 9, 777, 150);
    assert!(pm_tr.iter().any(|o| o.reward >= 0.19) && pm_out.info.score >= 2.0);
    let (_, _, fps_out, fps_ev, _) = run_policy("fps3d", [64, 64], None, PolicyKind::Expert, 2, 777, 180);
    assert!(
        (fps_ev & event::BRICK_BREAK) != 0
            && (fps_ev & event::GOAL) != 0
            && fps_out.done == DoneFlag::Terminated
    );
    let (_, _, flt_out, flt_ev, _) = run_policy("flight3d", [64, 64], None, PolicyKind::Expert, 4, 777, 120);
    assert!((flt_ev & event::GOAL) != 0 && flt_out.info.score >= 2.0);
    let (_, _, rcr_out, rcr_ev, _) = run_policy("racer3d", [64, 64], None, PolicyKind::Expert, 3, 777, 240);
    assert!((rcr_ev & event::COLLECT) != 0 && (rcr_ev & event::GOAL) != 0 && rcr_out.info.score >= 5.0);
}

#[test]
fn arcade_and_3d_physics_occlusion_velocity_and_flip_regressions() {
    // Snake ignores 180-degree self-reversal, avoids wall traps (seed 90 & rectangular [32,256] seed 4).
    let mut snake =
        create_env("snake", EnvConfig { resolution: [64, 64], max_steps: 32, ..Default::default() }).unwrap();
    let head = snake.reset(5).info.entities.into_iter().find(|e| e.kind == "head").unwrap();
    let opp = if head.vx > 0.1 {
        3
    } else if head.vx < -0.1 {
        4
    } else if head.vy > 0.1 {
        1
    } else {
        2
    };
    assert_eq!(snake.step(&Action::Discrete(opp)).done, DoneFlag::Running);
    let (_, steps, s_out, _, _) = run_policy("snake", [96, 96], None, PolicyKind::Expert, 90, 0, 80);
    assert!(steps > 15 && s_out.info.score >= 1.0);
    let mut s_rect =
        create_env("snake", EnvConfig { resolution: [32, 256], max_steps: 60, ..Default::default() })
            .unwrap();
    let (sr_sp, mut sr_pol, mut rng) =
        (s_rect.action_space(), ScriptedPolicy::new(PolicyKind::Expert), Rng::new(4));
    let mut sr_out = s_rect.reset(4);
    for a in [1, 1, 1, 1, 1, 1, 1, 4, 4] {
        let _ = sr_pol.act("snake", &sr_sp, &sr_out.info, &mut rng);
        sr_out = s_rect.step(&Action::Discrete(a));
    }
    let next_act = sr_pol.act("snake", &sr_sp, &sr_out.info, &mut rng);
    assert_eq!(s_rect.step(&next_act).done, DoneFlag::Running);

    // Shooter: swept bullet hits at [96,256] seed 6; wave clears use fresh IDs; descent vx==0; inactive vel==0.
    let mut sh =
        create_env("shooter", EnvConfig { resolution: [96, 256], max_steps: 40, ..Default::default() })
            .unwrap();
    let _ = sh.reset(6);
    let r: f32 = sh.step(&Action::Discrete(3)).reward
        + (0..6).map(|_| sh.step(&Action::Discrete(0)).reward).sum::<f32>();
    assert!(r >= 1.0);
    let (_, _, _, _, tr) = run_policy("shooter", [64, 160], None, PolicyKind::Expert, 2, 33, 240);
    let mut seen: HashSet<u32> = tr[0].info.entities.iter().map(|e| e.id).collect();
    let (mut saw_desc, mut saw_clear, mut saw_inact) = (false, false, false);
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
                saw_inact = true;
            }
        }
    }
    assert!(saw_desc && saw_clear && saw_inact);

    // Pac-Man: power pellet frightens ghosts (zero vel on odd step) & zero WALL_BOUNCE on [32,256] seeds 0, 31.
    let mut pm =
        create_env("pacman", EnvConfig { resolution: [64, 64], max_steps: 20, ..Default::default() })
            .unwrap();
    let _ = pm.reset(0);
    let mut p4 = pm.step(&Action::Discrete(3));
    for _ in 0..3 {
        p4 = pm.step(&Action::Discrete(3));
    }
    assert!(p4.reward >= 1.0);
    let p5 = pm.step(&Action::Discrete(1));
    let fright: Vec<_> =
        p5.info.entities.iter().filter(|e| e.kind == "frightened_ghost" && e.active).collect();
    assert_eq!(fright.len(), 2);
    assert!(fright.iter().all(|g| (g.vx, g.vy) == (0.0, 0.0)));
    for (seed, steps) in [(0, 60), (31, 120)] {
        let (_, _, _, ev, _) = run_policy("pacman", [32, 256], None, PolicyKind::Expert, seed, 90, steps);
        assert_eq!(ev & event::WALL_BOUNCE, 0, "pacman seed {seed} wall bounce");
    }

    // fps3d: wall occlusion protects enemy 12 & stationary player has zero vel.
    let mut fps = create_env("fps3d", EnvConfig { resolution: [32, 32], ..Default::default() }).unwrap();
    let _ = fps.reset(16);
    for a in [4, 4] {
        fps.step(&Action::Discrete(a));
    }
    let s1 = fps.step(&Action::Discrete(7));
    let _ = fps.step(&Action::Discrete(0));
    let s2 = fps.step(&Action::Discrete(7));
    assert!(
        s2.info.entities.iter().find(|e| e.id == 12).unwrap().active && s1.reward == 0.0 && s2.reward == 0.0
    );
    let _ = fps.reset(0);
    let pn = fps.step(&Action::Discrete(0)).info.entities.into_iter().find(|e| e.kind == "player").unwrap();
    assert_eq!((pn.vx, pn.vy), (0.0, 0.0));

    // flight3d: swept ring miss, bolt velocity matches screen delta, no behind-camera ghost collision.
    let mut flt = create_env(
        "flight3d",
        EnvConfig { resolution: [32, 32], continuous: Some(true), ..Default::default() },
    )
    .unwrap();
    let _ = flt.reset(4);
    for _ in 0..11 {
        flt.step(&Action::Continuous(vec![0.0, 0.0, -1.0]));
    }
    assert_eq!(flt.step(&Action::Continuous(vec![-1.0, 1.0, -1.0])).info.events & event::GOAL, 0);
    let _ = flt.reset(0);
    let b1 = flt.step(&Action::Continuous(vec![1.0, 0.0, 1.0]));
    let b2 = flt.step(&Action::Continuous(vec![1.0, 0.0, -1.0]));
    let bolt1 = b1.info.entities.iter().find(|e| e.kind == "bolt").unwrap();
    let bolt2 = b2.info.entities.iter().find(|e| e.id == bolt1.id).unwrap();
    assert!((bolt2.vx - (bolt2.x - bolt1.x)).abs() < 1e-4 && (bolt2.vy - (bolt2.y - bolt1.y)).abs() < 1e-4);
    let _ = flt.reset(0);
    for _ in 0..8 {
        flt.step(&Action::Continuous(vec![1.0, 0.0, -1.0]));
    }
    assert_eq!(flt.step(&Action::Continuous(vec![-1.0, 0.0, -1.0])).info.events & event::COLLISION, 0);

    // racer3d: parked boost pad no double harvest & entity velocity matches screen displacement.
    let mut rcr = create_env(
        "racer3d",
        EnvConfig { resolution: [64, 64], max_steps: 90, continuous: Some(true), ..Default::default() },
    )
    .unwrap();
    let _ = rcr.reset(5);
    for i in 0..55 {
        let out = rcr.step(&Action::Continuous(if i < 20 { vec![0.42, 1.0] } else { vec![0.0, -1.0] }));
        if i >= 28 {
            assert_eq!(out.info.events & event::COLLECT, 0);
        }
    }
    let mut prev = rcr.reset(0).info;
    for _ in 0..60 {
        let cur = rcr.step(&Action::Continuous(vec![0.15, 0.9])).info;
        for e in &cur.entities {
            if let Some(pe) = prev.entities.iter().find(|p| p.id == e.id) {
                assert!((e.vx - (e.x - pe.x)).abs() < 1e-3 && (e.vy - (e.y - pe.y)).abs() < 1e-3);
            } else {
                assert_eq!((e.vx, e.vy), (0.0, 0.0));
            }
        }
        prev = cur;
    }

    // 3D flip action map inference (flight3d pitch must NOT negate).
    for (name, dims) in [("fps3d", vec![1, 2]), ("flight3d", vec![0]), ("racer3d", vec![0])] {
        let c = create_env(name, EnvConfig { continuous: Some(true), ..Default::default() }).unwrap();
        assert_eq!(infer_flip_action_map(&c.action_space()), Some(FlipActionMap::ContinuousNegate { dims }));
        let d = create_env(name, EnvConfig { continuous: Some(false), ..Default::default() }).unwrap();
        assert!(matches!(infer_flip_action_map(&d.action_space()), Some(FlipActionMap::Discrete { .. })));
    }
}
