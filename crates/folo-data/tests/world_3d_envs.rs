use folo_data::Rng;
use folo_data::world::{
    ALL_ENV_NAMES, ARCADE_ENV_NAMES, Action, ActionSpace, DoneFlag, ENV_NAMES, EnvConfig, FlipActionMap,
    FrameCodec, GAME_3D_ENV_NAMES, Policy, PolicyKind, ScriptedPolicy, WorldDataset, WorldSynthConfig,
    check_world, create_env, infer_flip_action_map, l1, open_world, write_world_synth,
};
use folo_test_support::TestDir;
use std::collections::HashSet;

fn rollout_trace(
    env_name: &str,
    continuous: Option<bool>,
    seed: u64,
    steps: usize,
) -> (Vec<Vec<u8>>, Vec<f32>, Vec<DoneFlag>) {
    let cfg = EnvConfig { resolution: [64, 64], fps: 15.0, max_steps: steps as u32 + 10, continuous };
    let mut env = create_env(env_name, cfg).unwrap();
    let space = env.action_space();
    let mut policy = ScriptedPolicy::new(PolicyKind::Mixed {
        expert_prob: 0.55,
        sticky_prob: 0.40,
        edge_probe_prob: 0.15,
    });
    let mut rng = Rng::new(seed ^ 0x3D3D_1234);

    let first = env.reset(seed);
    let mut frames = vec![first.frame.data];
    let mut rewards = vec![first.reward];
    let mut dones = vec![first.done];
    let mut info = first.info;

    for _ in 0..steps {
        let act = policy.act(env.name(), &space, &info, &mut rng);
        assert!(space.contains(&act), "{env_name} policy produced out-of-range action {act:?}");
        let out = env.step(&act);
        frames.push(out.frame.data);
        rewards.push(out.reward);
        dones.push(out.done);
        info = out.info;
        if out.done.is_done() {
            break;
        }
    }
    (frames, rewards, dones)
}

#[test]
fn env_registry_preserves_backwards_compat_and_exposes_3d_suite() {
    assert_eq!(ENV_NAMES, ["arena", "breakout", "drive"]);
    assert_eq!(ARCADE_ENV_NAMES, ["pong", "snake", "shooter", "pacman"]);
    assert_eq!(GAME_3D_ENV_NAMES, ["fps3d", "flight3d", "racer3d"]);
    assert_eq!(
        ALL_ENV_NAMES,
        ["arena", "breakout", "drive", "pong", "snake", "shooter", "pacman", "fps3d", "flight3d", "racer3d"]
    );

    for &name in &GAME_3D_ENV_NAMES {
        for cont in [Some(false), Some(true), None] {
            let env =
                create_env(name, EnvConfig { resolution: [64, 64], continuous: cont, ..Default::default() })
                    .unwrap();
            assert_eq!(env.name(), name);
            env.action_space().validate().unwrap();
            if cont == Some(true) {
                assert!(matches!(env.action_space(), ActionSpace::Continuous { .. }));
            } else if cont == Some(false) {
                assert!(matches!(env.action_space(), ActionSpace::Discrete { .. }));
            }
        }
    }
}

#[test]
fn game_3d_envs_are_byte_exact_deterministic_in_discrete_and_continuous_modes() {
    for &name in &GAME_3D_ENV_NAMES {
        for cont in [Some(false), Some(true)] {
            let a = rollout_trace(name, cont, 42, 24);
            let b = rollout_trace(name, cont, 42, 24);
            assert_eq!(a, b, "{name} (continuous={cont:?}) must be byte-exact deterministic");

            let c = rollout_trace(name, cont, 43, 24);
            assert_ne!(
                a.0, c.0,
                "{name} (continuous={cont:?}) different seeds should yield distinct trajectories"
            );
        }
    }
}

#[test]
fn game_3d_envs_support_exact_clone_box_counterfactual_branching() {
    for &name in &GAME_3D_ENV_NAMES {
        let cfg = EnvConfig { resolution: [64, 64], fps: 15.0, max_steps: 64, continuous: None };
        let mut env = create_env(name, cfg).unwrap();
        let space = env.action_space();
        let _ = env.reset(7);

        let base_act = space.default_action();
        for _ in 0..2 {
            let out = env.step(&base_act);
            assert!(!out.done.is_done(), "{name} should still be running after 2 default steps");
        }

        let mut branch_same = env.clone_box();
        let mut branch_diff = env.clone_box();

        let (act_a, act_b) = match name {
            "fps3d" => (Action::Discrete(3), Action::Discrete(4)), // turn_left vs turn_right
            "flight3d" => (Action::Discrete(1), Action::Discrete(2)), // left vs right
            "racer3d" => (Action::Continuous(vec![-0.9, 1.0]), Action::Continuous(vec![0.9, 1.0])),
            _ => unreachable!(),
        };

        for _ in 0..4 {
            let o1 = env.step(&act_a);
            let o2 = branch_same.step(&act_a);
            let _o3 = branch_diff.step(&act_b);
            assert_eq!(o1.frame.data, o2.frame.data, "{name} clone_box same action must match bit-exact");
            assert_eq!(o1.reward, o2.reward);
            assert_eq!(o1.done, o2.done);
            assert_eq!(o1.info, o2.info);
        }
        assert_ne!(
            env.render().data,
            branch_diff.render().data,
            "{name} counterfactual branch with contrasting action must diverge"
        );
    }
}

#[test]
fn game_3d_envs_support_resolutions_and_render_rich_responsive_frames() {
    let resolutions =
        [[32, 32], [33, 33], [64, 64], [128, 128], [256, 256], [160, 96], [96, 160], [32, 256], [256, 32]];
    for &name in &GAME_3D_ENV_NAMES {
        for &res in &resolutions {
            let mut env =
                create_env(name, EnvConfig { resolution: res, fps: 15.0, max_steps: 32, continuous: None })
                    .unwrap();
            let s0 = env.reset(11);
            assert_eq!(s0.frame.width, res[0]);
            assert_eq!(s0.frame.height, res[1]);
            assert_eq!(s0.frame.data.len(), (res[0] * res[1] * 3) as usize);
            assert!(!s0.info.entities.is_empty(), "{name} at {res:?} should emit tracked entities");

            // Visual richness: frame should contain many distinct RGB tones (non-flat 3D scene).
            let mut unique_colors: HashSet<[u8; 3]> = HashSet::new();
            for px in s0.frame.data.as_chunks::<3>().0 {
                unique_colors.insert(*px);
                if unique_colors.len() >= 24 {
                    break;
                }
            }
            assert!(
                unique_colors.len() >= 16,
                "{name} at {res:?} should be visually rich, only saw {} distinct colors",
                unique_colors.len()
            );

            // Stepping with an active turning/moving action should produce meaningful pixel motion.
            let act = match name {
                "fps3d" => Action::Discrete(4),    // turn_right
                "flight3d" => Action::Discrete(2), // bank right
                "racer3d" => Action::Continuous(vec![0.8, 1.0]),
                _ => unreachable!(),
            };
            let s1 = env.step(&act);
            let s2 = env.step(&act);
            assert_eq!(s2.frame.width, res[0]);
            assert_eq!(s2.frame.height, res[1]);
            let delta = l1(&s0.frame, &s2.frame).unwrap();
            assert!(
                delta > 0.015,
                "{name} at {res:?} frame should respond visibly to actions, L1 delta={delta:.4}"
            );
            for e in &s1.info.entities {
                assert!(
                    e.x.is_finite()
                        && e.y.is_finite()
                        && e.vx.is_finite()
                        && e.vy.is_finite()
                        && e.radius.is_finite(),
                    "{name} at {res:?} emitted non-finite entity {e:?}"
                );
            }
        }
    }
}

#[test]
fn game_3d_envs_sanitize_malformed_actions_and_freeze_when_done() {
    let malformed = [
        Action::Continuous(vec![f32::NAN, f32::NAN, f32::NAN, f32::NAN]),
        Action::Continuous(vec![f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY]),
        Action::Continuous(vec![]),
        Action::Discrete(999),
    ];

    for &name in &GAME_3D_ENV_NAMES {
        for cont in [Some(false), Some(true)] {
            let mut env = create_env(
                name,
                EnvConfig { resolution: [64, 64], fps: 15.0, max_steps: 20, continuous: cont },
            )
            .unwrap();
            let _ = env.reset(13);
            for act in &malformed {
                let out = env.step(act);
                assert!(out.reward.is_finite(), "{name} non-finite reward on {act:?}");
                for e in &out.info.entities {
                    assert!(
                        e.x.is_finite() && e.y.is_finite() && e.vx.is_finite() && e.vy.is_finite(),
                        "{name} non-finite entity {e:?} after {act:?}"
                    );
                }
            }

            // Freeze check after Truncated.
            let mut env_t = create_env(
                name,
                EnvConfig { resolution: [48, 48], fps: 15.0, max_steps: 3, continuous: cont },
            )
            .unwrap();
            let _ = env_t.reset(4);
            let noop = env_t.action_space().default_action();
            let mut last = env_t.step(&noop);
            while !last.done.is_done() {
                last = env_t.step(&noop);
            }
            assert_eq!(last.done, DoneFlag::Truncated);
            for _ in 0..3 {
                let after = env_t.step(&noop);
                assert_eq!(after.reward, 0.0, "{name} post-truncated reward must be 0");
                assert_eq!(after.done, DoneFlag::Truncated);
                assert_eq!(after.info, last.info, "{name} post-truncated info must stay frozen");
                assert_eq!(after.frame.data, last.frame.data, "{name} post-truncated frame must stay frozen");
            }
        }
    }
}

#[test]
fn scripted_expert_policy_significantly_outperforms_random_across_all_3d_games() {
    let seeds = [1u64, 2, 3, 4, 5, 6];
    let max_steps = 110u32;

    for &name in &GAME_3D_ENV_NAMES {
        for cont in [Some(false), Some(true)] {
            let mut expert_total = 0.0f32;
            let mut random_total = 0.0f32;

            for &seed in &seeds {
                // Expert rollout.
                let mut env = create_env(
                    name,
                    EnvConfig { resolution: [64, 64], max_steps, continuous: cont, ..Default::default() },
                )
                .unwrap();
                let space = env.action_space();
                let mut pol = ScriptedPolicy::new(PolicyKind::Expert);
                let mut rng = Rng::new(seed ^ 0xA11CE);
                let mut out = env.reset(seed);
                for _ in 0..max_steps {
                    let act = pol.act(name, &space, &out.info, &mut rng);
                    assert!(space.contains(&act), "{name} expert produced out-of-range action {act:?}");
                    out = env.step(&act);
                    expert_total += out.reward;
                    if out.done.is_done() {
                        break;
                    }
                }

                // Random rollout.
                let mut env_r = create_env(
                    name,
                    EnvConfig { resolution: [64, 64], max_steps, continuous: cont, ..Default::default() },
                )
                .unwrap();
                let mut rpol = ScriptedPolicy::new(PolicyKind::Random { sticky_prob: 0.25 });
                let mut rrng = Rng::new(seed ^ 0xB0B0);
                let mut out_r = env_r.reset(seed);
                for _ in 0..max_steps {
                    let act = rpol.act(name, &space, &out_r.info, &mut rrng);
                    assert!(space.contains(&act));
                    out_r = env_r.step(&act);
                    random_total += out_r.reward;
                    if out_r.done.is_done() {
                        break;
                    }
                }
            }

            let mean_expert = expert_total / seeds.len() as f32;
            let mean_random = random_total / seeds.len() as f32;
            assert!(
                mean_expert > mean_random + 1.5,
                "{name} (continuous={cont:?}): expert mean return ({mean_expert:.2}) should significantly \
                 outperform random ({mean_random:.2})"
            );
        }
    }
}

#[test]
fn game_3d_envs_reach_genuine_termination_freeze_and_round_trip_fep() {
    // 1. Verify genuine DoneFlag::Terminated is reachable and freezes state in all 3 games.
    for &name in &GAME_3D_ENV_NAMES {
        let mut term_env = None;
        let mut term_out = None;
        'seed_loop: for seed in 0u64..12 {
            let mut env =
                create_env(name, EnvConfig { resolution: [48, 48], max_steps: 220, ..Default::default() })
                    .unwrap();
            let space = env.action_space();
            let _ = env.reset(seed);
            // Drive toward termination: idle/noop in fps3d/flight3d; full-throttle straight into traffic in racer3d.
            let act = match name {
                "racer3d" => Action::Continuous(vec![0.0, 1.0]),
                _ => space.default_action(),
            };
            for _ in 0..220 {
                let out = env.step(&act);
                if out.done == DoneFlag::Terminated {
                    term_out = Some(out);
                    term_env = Some(env);
                    break 'seed_loop;
                }
                if out.done.is_done() {
                    break;
                }
            }
        }
        let mut env = term_env.unwrap_or_else(|| panic!("{name} must reach genuine DoneFlag::Terminated"));
        let term = term_out.unwrap();
        let noop = env.action_space().default_action();
        for _ in 0..2 {
            let after = env.step(&noop);
            assert_eq!(after.reward, 0.0, "{name} post-terminated reward must be 0");
            assert_eq!(after.done, DoneFlag::Terminated);
            assert_eq!(after.info, term.info, "{name} post-terminated info must stay frozen");
            assert_eq!(after.frame.data, term.frame.data, "{name} post-terminated frame must stay frozen");
        }
    }

    // 2. End-to-end write_world_synth -> .fep shard -> open_world + check_world round-trip.
    let tmp = TestDir::new("game3d-synth");
    for &name in &GAME_3D_ENV_NAMES {
        let out_dir = tmp.path().join(name);
        let cfg = WorldSynthConfig {
            environment: name.into(),
            episodes: 4,
            val_fraction: 0.25,
            resolution: [48, 48],
            fps: 15.0,
            max_steps: 24,
            continuous: None,
            policy: PolicyKind::default(),
            codec: FrameCodec::RawRgb24,
            jpeg_quality: 90,
            max_shard_bytes: 16 * 1024 * 1024,
            seed: 99,
            ..Default::default()
        };
        let written = write_world_synth(&cfg, &out_dir).unwrap();
        assert_eq!(written.episodes, [3, 1]);
        assert!(written.frames[0] >= 3);

        let ds = open_world(&out_dir).unwrap();
        assert_eq!(ds.manifest.environment.as_deref(), Some(name));
        assert_eq!(ds.train.len(), 3);
        assert_eq!(ds.train.episode_resolution(0), [48, 48]);
        let f0 = ds.train.get_frame(0, 0).unwrap();
        assert_eq!((f0.width, f0.height), (48, 48));

        let report = check_world(&out_dir, &Default::default()).unwrap();
        assert!(!report.has_errors(), "{name} generated dataset failed check_world: {:?}", report.issues);
    }
}

#[test]
fn game_3d_mechanics_events_and_objectives() {
    use folo_data::world::event;
    let mut pol = ScriptedPolicy::new(PolicyKind::Expert);
    let mut rng = Rng::new(777);

    // fps3d: expert scores kills and clears wave (+GOAL + Terminated).
    let mut fps =
        create_env("fps3d", EnvConfig { resolution: [64, 64], max_steps: 180, ..Default::default() })
            .unwrap();
    let f_space = fps.action_space();
    let mut f_out = fps.reset(2);
    let mut saw_kill = false;
    let mut saw_clear = false;
    for _ in 0..180 {
        let act = pol.act("fps3d", &f_space, &f_out.info, &mut rng);
        f_out = fps.step(&act);
        if (f_out.info.events & event::BRICK_BREAK) != 0 {
            saw_kill = true;
        }
        if (f_out.info.events & event::GOAL) != 0 {
            saw_clear = true;
        }
        if f_out.done.is_done() {
            break;
        }
    }
    let alive_enemies = f_out.info.entities.iter().filter(|e| e.kind == "enemy" && e.active).count();
    assert!(
        saw_kill,
        "fps3d expert should kill enemies (+BRICK_BREAK); done={:?} step={} score={:.2} alive={}",
        f_out.done, f_out.info.step, f_out.info.score, alive_enemies
    );
    assert!(
        saw_clear,
        "fps3d expert should clear the wave (+GOAL); done={:?} step={} score={:.2} alive={}",
        f_out.done, f_out.info.step, f_out.info.score, alive_enemies
    );
    assert_eq!(f_out.done, DoneFlag::Terminated, "fps3d wave clear should terminate cleanly");

    // flight3d: expert flies through glowing 3D rings (+COLLECT | +GOAL) and scores positively.
    let mut flt =
        create_env("flight3d", EnvConfig { resolution: [64, 64], max_steps: 120, ..Default::default() })
            .unwrap();
    let fl_space = flt.action_space();
    let mut fl_out = flt.reset(4);
    let mut saw_ring = false;
    for _ in 0..120 {
        let act = pol.act("flight3d", &fl_space, &fl_out.info, &mut rng);
        fl_out = flt.step(&act);
        if (fl_out.info.events & event::GOAL) != 0 {
            saw_ring = true;
        }
        if fl_out.done.is_done() {
            break;
        }
    }
    assert!(saw_ring, "flight3d expert should fly through at least one 3D ring");
    assert!(fl_out.info.score >= 2.0, "flight3d expert should score >= 2.0, got {}", fl_out.info.score);

    // racer3d: expert completes a full lap (+GOAL) and triggers overtake/boost (+COLLECT).
    let mut rcr =
        create_env("racer3d", EnvConfig { resolution: [64, 64], max_steps: 240, ..Default::default() })
            .unwrap();
    let r_space = rcr.action_space();
    let mut r_out = rcr.reset(3);
    let mut saw_collect = false;
    let mut saw_lap = false;
    for _ in 0..240 {
        let act = pol.act("racer3d", &r_space, &r_out.info, &mut rng);
        r_out = rcr.step(&act);
        if (r_out.info.events & event::COLLECT) != 0 {
            saw_collect = true;
        }
        if (r_out.info.events & event::GOAL) != 0 {
            saw_lap = true;
        }
        if r_out.done.is_done() {
            break;
        }
    }
    assert!(saw_collect, "racer3d expert should overtake rivals or hit boost pads (+COLLECT)");
    assert!(saw_lap, "racer3d expert should complete a lap (+GOAL)");
    assert!(r_out.info.score >= 5.0, "racer3d expert should accumulate high score, got {}", r_out.info.score);
}

#[test]
fn review_r1_regressions_occlusion_velocities_swept_crossings_and_flip_maps() {
    use folo_data::world::event;

    // 1. Oversized / overflow resolutions must be rejected by EnvConfig::validate without panicking.
    for bad in [[u32::MAX, u32::MAX], [8192, 8192], [31, 64]] {
        for &name in &GAME_3D_ENV_NAMES {
            assert!(
                create_env(name, EnvConfig { resolution: bad, ..Default::default() }).is_err(),
                "{name} must reject invalid resolution {bad:?}"
            );
        }
    }

    // 2. fps3d wall occlusion: seed 16 at 32x32, turn right twice, fire twice -> enemy 12 behind wall (3, 3) stays alive.
    {
        let mut fps = create_env("fps3d", EnvConfig { resolution: [32, 32], ..Default::default() }).unwrap();
        let _ = fps.reset(16);
        let _ = fps.step(&Action::Discrete(4));
        let _ = fps.step(&Action::Discrete(4));
        let s1 = fps.step(&Action::Discrete(7));
        let _ = fps.step(&Action::Discrete(0)); // pass 1-step fire cooldown
        let s2 = fps.step(&Action::Discrete(7));
        let e12 = s2.info.entities.iter().find(|e| e.id == 12).expect("enemy 12 present");
        assert!(e12.active, "fps3d must not kill occluded enemy 12 through wall cell (3,3)");
        assert_eq!(s1.reward, 0.0, "fps3d must not award hit reward through solid wall");
        assert_eq!(s2.reward, 0.0, "fps3d must not award kill reward through solid wall");

        // Player velocity on a no-op step must be strictly zero.
        let s0 = fps.reset(0);
        let sn = fps.step(&Action::Discrete(0));
        let p0 = s0.info.entities.iter().find(|e| e.kind == "player").unwrap();
        let pn = sn.info.entities.iter().find(|e| e.kind == "player").unwrap();
        assert_eq!((pn.x, pn.y), (p0.x, p0.y));
        assert_eq!((pn.vx, pn.vy), (0.0, 0.0), "fps3d stationary player must report zero velocity");
    }

    // 3. flight3d: swept ring crossing interpolation + bolt velocity + zero behind-camera ghost hazard hits.
    {
        // Sol #3 repro: 32x32, seed 4, 11 no-ops, then [-1, 1, 0] misses ring at crossing plane.
        let mut flt = create_env(
            "flight3d",
            EnvConfig { resolution: [32, 32], continuous: Some(true), ..Default::default() },
        )
        .unwrap();
        let _ = flt.reset(4);
        let noop = Action::Continuous(vec![0.0, 0.0, -1.0]);
        for _ in 0..11 {
            let _ = flt.step(&noop);
        }
        let cross = flt.step(&Action::Continuous(vec![-1.0, 1.0, -1.0]));
        assert_eq!(
            cross.info.events & event::GOAL,
            0,
            "flight3d must not award ring pass when crossing point is outside ring radius"
        );

        // Sol #2 repro: bolt velocity matches frame-to-frame projected screen motion.
        let _ = flt.reset(0);
        let b1 = flt.step(&Action::Continuous(vec![1.0, 0.0, 1.0]));
        let b2 = flt.step(&Action::Continuous(vec![1.0, 0.0, -1.0]));
        let bolt1 = b1.info.entities.iter().find(|e| e.kind == "bolt").expect("bolt spawned");
        let bolt2 = b2.info.entities.iter().find(|e| e.id == bolt1.id).expect("bolt still visible");
        assert!((bolt2.vx - (bolt2.x - bolt1.x)).abs() < 1e-4, "bolt vx must match dx");
        assert!((bolt2.vy - (bolt2.y - bolt1.y)).abs() < 1e-4, "bolt vy must match dy");

        // Neon #1 repro: dodge first hazard at z=11.5 (crossed on step 8), steer back on step 9 -> zero ghost hit.
        let _ = flt.reset(0);
        for _ in 0..8 {
            let _ = flt.step(&Action::Continuous(vec![1.0, 0.0, -1.0]));
        }
        let step9 = flt.step(&Action::Continuous(vec![-1.0, 0.0, -1.0]));
        assert_eq!(
            step9.info.events & event::COLLISION,
            0,
            "flight3d must never collide with a dodged hazard behind the camera"
        );
    }

    // 4. racer3d: parked boost pad must not pay out twice, and velocities match screen motion without entry spikes.
    {
        let mut rcr = create_env(
            "racer3d",
            EnvConfig { resolution: [64, 64], max_steps: 90, continuous: Some(true), ..Default::default() },
        )
        .unwrap();
        let _ = rcr.reset(5);
        // Drive right toward boost pad lane (0.62) for 20 steps, then brake to a halt for 35 steps.
        let mut boost_events_while_braking = 0u32;
        for step_i in 0..55 {
            let act = if step_i < 20 {
                Action::Continuous(vec![0.42, 1.0])
            } else {
                Action::Continuous(vec![0.0, -1.0])
            };
            let out = rcr.step(&act);
            if step_i >= 28 && (out.info.events & event::COLLECT) != 0 {
                boost_events_while_braking += 1;
            }
        }
        assert_eq!(
            boost_events_while_braking, 0,
            "racer3d parked car must not repeatedly harvest the same boost pad"
        );

        // Verify StepInfo velocity matches actual screen displacement across consecutive steps.
        let mut prev = rcr.reset(0).info;
        for _ in 0..60 {
            let cur = rcr.step(&Action::Continuous(vec![0.15, 0.9])).info;
            for e in &cur.entities {
                if let Some(pe) = prev.entities.iter().find(|p| p.id == e.id) {
                    assert!(
                        (e.vx - (e.x - pe.x)).abs() < 1e-3 && (e.vy - (e.y - pe.y)).abs() < 1e-3,
                        "racer3d entity {} ({}) vel ({:.3},{:.3}) must match delta ({:.3},{:.3})",
                        e.id,
                        e.kind,
                        e.vx,
                        e.vy,
                        e.x - pe.x,
                        e.y - pe.y
                    );
                } else {
                    assert_eq!(
                        (e.vx, e.vy),
                        (0.0, 0.0),
                        "racer3d newly entering entity {} ({}) must not emit stale velocity spike",
                        e.id,
                        e.kind
                    );
                }
            }
            prev = cur;
        }
    }

    // 5. Flip action map inference across all 3D envs (discrete & continuous) — flight3d pitch must NOT negate!
    let fps_c = create_env("fps3d", EnvConfig { continuous: Some(true), ..Default::default() }).unwrap();
    assert_eq!(
        infer_flip_action_map(&fps_c.action_space()),
        Some(FlipActionMap::ContinuousNegate { dims: vec![1, 2] })
    );
    let flt_c = create_env("flight3d", EnvConfig { continuous: Some(true), ..Default::default() }).unwrap();
    assert_eq!(
        infer_flip_action_map(&flt_c.action_space()),
        Some(FlipActionMap::ContinuousNegate { dims: vec![0] })
    );
    let rcr_c = create_env("racer3d", EnvConfig { continuous: Some(true), ..Default::default() }).unwrap();
    assert_eq!(
        infer_flip_action_map(&rcr_c.action_space()),
        Some(FlipActionMap::ContinuousNegate { dims: vec![0] })
    );
    for &name in &GAME_3D_ENV_NAMES {
        let env_d = create_env(name, EnvConfig { continuous: Some(false), ..Default::default() }).unwrap();
        assert!(
            matches!(infer_flip_action_map(&env_d.action_space()), Some(FlipActionMap::Discrete { .. })),
            "{name} discrete action space must infer a valid horizontal FlipActionMap"
        );
    }
}
