use folo_data::Rng;
use folo_data::world::{
    ALL_ENV_NAMES, ARCADE_ENV_NAMES, Action, ActionSpace, DoneFlag, ENV_NAMES, EnvConfig, FrameCodec, Policy,
    PolicyKind, ScriptedPolicy, WorldDataset, WorldSynthConfig, check_world, create_env, mean_tracking_error,
    open_world, track_entities_by_color, visibility_recall, write_world_synth,
};
use folo_test_support::TestDir;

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
        sticky_prob: 0.45,
        edge_probe_prob: 0.15,
    });
    let mut rng = Rng::new(seed ^ 0x55AA_1234);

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
fn env_name_constants_preserve_compatibility_and_expose_arcade_suite() {
    assert_eq!(ENV_NAMES, ["arena", "breakout", "drive"]);
    assert_eq!(ARCADE_ENV_NAMES, ["pong", "snake", "shooter", "pacman"]);
    assert_eq!(
        ALL_ENV_NAMES,
        ["arena", "breakout", "drive", "pong", "snake", "shooter", "pacman", "fps3d", "flight3d", "racer3d"]
    );

    for &name in &ALL_ENV_NAMES {
        let env = create_env(name, EnvConfig { resolution: [64, 64], ..Default::default() }).unwrap();
        assert_eq!(env.name(), name);
        env.action_space().validate().unwrap();
    }
}

#[test]
fn arcade_envs_are_byte_exact_deterministic_over_30_steps() {
    let cases: [(&str, Option<bool>); 5] =
        [("pong", Some(false)), ("pong", Some(true)), ("snake", None), ("shooter", None), ("pacman", None)];
    for (name, cont) in cases {
        let a = rollout_trace(name, cont, 42, 30);
        let b = rollout_trace(name, cont, 42, 30);
        assert_eq!(a, b, "{name} (continuous={cont:?}) must be byte-exact deterministic");

        let c = rollout_trace(name, cont, 43, 30);
        assert_ne!(
            a.0, c.0,
            "{name} (continuous={cont:?}) different seeds should yield distinct trajectories"
        );
    }
}

#[test]
fn arcade_envs_support_exact_clone_box_counterfactual_branching() {
    for &name in &ARCADE_ENV_NAMES {
        let cfg = EnvConfig { resolution: [64, 64], fps: 15.0, max_steps: 64, continuous: None };
        let mut env = create_env(name, cfg).unwrap();
        let space = env.action_space();
        let _ = env.reset(7);

        let base_act = space.default_action();
        for _ in 0..2 {
            let out = env.step(&base_act);
            assert!(!out.done.is_done(), "{name} should still be running after 2 noop steps");
        }

        let mut branch_same = env.clone_box();
        let mut branch_diff = env.clone_box();

        let (act_a, act_b) = match name {
            "pong" => (Action::Discrete(1), Action::Discrete(2)), // up vs down
            "snake" => {
                // Pick two perpendicular moves so neither is a blocked 180-degree reversal.
                let head = env.state_info().entities.into_iter().find(|e| e.kind == "head").unwrap();
                if head.vx.abs() > 0.1 {
                    (Action::Discrete(1), Action::Discrete(2)) // up vs down
                } else {
                    (Action::Discrete(3), Action::Discrete(4)) // left vs right
                }
            }
            "shooter" => (Action::Discrete(4), Action::Discrete(5)), // left_fire vs right_fire
            "pacman" => (Action::Discrete(3), Action::Discrete(4)),  // left vs right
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
fn arcade_envs_render_cleanly_across_resolutions_and_track_entities() {
    let resolutions = [[32, 32], [64, 64], [128, 128], [160, 96]];
    for &name in &ARCADE_ENV_NAMES {
        for &res in &resolutions {
            let mut env =
                create_env(name, EnvConfig { resolution: res, fps: 15.0, max_steps: 32, continuous: None })
                    .unwrap();
            let s0 = env.reset(11);
            assert_eq!(s0.frame.width, res[0]);
            assert_eq!(s0.frame.height, res[1]);
            assert_eq!(s0.frame.data.len(), (res[0] * res[1] * 3) as usize);
            assert!(!s0.info.entities.is_empty(), "{name} at {res:?} should emit tracked entities");

            let space = env.action_space();
            let mut pol = ScriptedPolicy::new(PolicyKind::Expert);
            let mut rng = Rng::new(11);
            let act = pol.act(name, &space, &s0.info, &mut rng);
            let s1 = env.step(&act);
            assert_eq!(s1.frame.width, res[0]);
            assert_eq!(s1.frame.height, res[1]);
        }

        // Axis 3 entity colour tracking check at 96x96.
        let mut env =
            create_env(name, EnvConfig { resolution: [96, 96], fps: 15.0, max_steps: 40, continuous: None })
                .unwrap();
        let space = env.action_space();
        let mut pol = ScriptedPolicy::new(PolicyKind::Expert);
        let mut rng = Rng::new(19);
        let s0 = env.reset(19);
        let act = pol.act(name, &space, &s0.info, &mut rng);
        let s1 = env.step(&act);
        let tracks = track_entities_by_color(&s1.frame, &s1.info.entities, 40);
        assert!(!tracks.is_empty(), "{name} should produce entity tracks");
        let recall = visibility_recall(&tracks);
        assert!(recall >= 0.85, "{name} visibility recall too low: {recall} ({tracks:?})");
        let err = mean_tracking_error(&tracks).unwrap();
        assert!(err < 3.0, "{name} mean tracking error too high: {err} px");
    }
}

#[test]
fn scripted_expert_policy_outperforms_random_across_all_arcade_games() {
    let seeds = [1u64, 2, 3, 4, 5, 6];
    let max_steps = 120u32;

    for &name in &ARCADE_ENV_NAMES {
        let mut expert_total_reward = 0.0f32;
        let mut expert_total_steps = 0u32;
        let mut random_total_reward = 0.0f32;
        let mut random_total_steps = 0u32;

        for &seed in &seeds {
            // Expert rollout.
            let mut env =
                create_env(name, EnvConfig { resolution: [96, 96], max_steps, ..Default::default() })
                    .unwrap();
            let space = env.action_space();
            let mut pol = ScriptedPolicy::new(PolicyKind::Expert);
            let mut rng = Rng::new(seed ^ 0xA11CE);
            let mut out = env.reset(seed);
            for _ in 0..max_steps {
                let act = pol.act(name, &space, &out.info, &mut rng);
                assert!(space.contains(&act));
                out = env.step(&act);
                expert_total_reward += out.reward;
                expert_total_steps += 1;
                if out.done.is_done() {
                    break;
                }
            }

            // Random rollout.
            let mut env_r =
                create_env(name, EnvConfig { resolution: [96, 96], max_steps, ..Default::default() })
                    .unwrap();
            let mut rpol = ScriptedPolicy::new(PolicyKind::Random { sticky_prob: 0.25 });
            let mut rrng = Rng::new(seed ^ 0xB0B0);
            let mut out_r = env_r.reset(seed);
            for _ in 0..max_steps {
                let act = rpol.act(name, &space, &out_r.info, &mut rrng);
                assert!(space.contains(&act));
                out_r = env_r.step(&act);
                random_total_reward += out_r.reward;
                random_total_steps += 1;
                if out_r.done.is_done() {
                    break;
                }
            }
        }

        assert!(
            expert_total_reward > random_total_reward,
            "{name}: expert total reward ({expert_total_reward:.2}, steps={expert_total_steps}) \
             should beat random ({random_total_reward:.2}, steps={random_total_steps})"
        );
        assert!(
            expert_total_steps >= random_total_steps || expert_total_reward > random_total_reward + 2.0,
            "{name}: expert survival ({expert_total_steps}) should match or beat random ({random_total_steps})"
        );
    }
}

#[test]
fn arcade_envs_reach_genuine_termination_and_round_trip_fep_dataset() {
    // 1. Verify genuine DoneFlag::Terminated is reachable for every arcade game.
    for &name in &ARCADE_ENV_NAMES {
        let mut terminated = false;
        let mut saw_negative_reward = false;
        'seed_loop: for seed in 0u64..12 {
            let mut env =
                create_env(name, EnvConfig { resolution: [64, 64], max_steps: 220, ..Default::default() })
                    .unwrap();
            let _ = env.reset(seed);
            // Stationary / noop policy reliably triggers natural death or miss across all 4 games.
            let noop = Action::Discrete(0);
            for _ in 0..220 {
                let out = env.step(&noop);
                if out.reward < 0.0 {
                    saw_negative_reward = true;
                }
                if out.done == DoneFlag::Terminated {
                    terminated = true;
                    break 'seed_loop;
                }
                if out.done.is_done() {
                    break;
                }
            }
        }
        assert!(terminated, "{name} should reach genuine DoneFlag::Terminated under noop/idle play");
        assert!(saw_negative_reward, "{name} should emit negative terminal penalty on failure");
    }

    // 2. Verify game-specific mechanics: snake prevents instant 180-degree self-reversal.
    {
        let mut snake =
            create_env("snake", EnvConfig { resolution: [64, 64], max_steps: 32, ..Default::default() })
                .unwrap();
        let s0 = snake.reset(5);
        let head = s0.info.entities.iter().find(|e| e.kind == "head").unwrap();
        let opposite = if head.vx > 0.1 {
            Action::Discrete(3) // left
        } else if head.vx < -0.1 {
            Action::Discrete(4) // right
        } else if head.vy > 0.1 {
            Action::Discrete(1) // up
        } else {
            Action::Discrete(2) // down
        };
        let s1 = snake.step(&opposite);
        assert_eq!(s1.done, DoneFlag::Running, "snake must ignore instant 180-degree self-reversal");
    }

    // 3. Verify pong continuous action space mode.
    {
        let pong = create_env(
            "pong",
            EnvConfig { resolution: [64, 64], continuous: Some(true), ..Default::default() },
        )
        .unwrap();
        assert!(matches!(pong.action_space(), ActionSpace::Continuous { dim: 1, .. }));
    }

    // 4. End-to-end write_world_synth -> .fep shard -> open_world + check_world round-trip.
    let tmp = TestDir::new("arcade-synth");
    for &name in &ARCADE_ENV_NAMES {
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
fn arcade_game_mechanics_rewards_and_events() {
    let mut pol = ScriptedPolicy::new(PolicyKind::Expert);
    let mut rng = Rng::new(777);

    // Pong: expert rallies (+1.0) and scores positive cumulative score.
    let mut pong =
        create_env("pong", EnvConfig { resolution: [96, 96], max_steps: 120, ..Default::default() }).unwrap();
    let p_space = pong.action_space();
    let mut p_out = pong.reset(3);
    let mut saw_rally_reward = false;
    for _ in 0..120 {
        let act = pol.act("pong", &p_space, &p_out.info, &mut rng);
        p_out = pong.step(&act);
        if p_out.reward >= 1.0 {
            saw_rally_reward = true;
        }
        if p_out.done.is_done() {
            break;
        }
    }
    assert!(saw_rally_reward, "pong expert should achieve at least one +1.0 rally hit");
    assert!(p_out.info.score >= 1.0, "pong expert score should be >= 1.0, got {}", p_out.info.score);

    // Snake: expert eats apples (+1.0) and grows body segments.
    let mut snake =
        create_env("snake", EnvConfig { resolution: [96, 96], max_steps: 120, ..Default::default() })
            .unwrap();
    let s_space = snake.action_space();
    let mut s_out = snake.reset(5);
    let init_body = s_out.info.entities.iter().filter(|e| e.kind == "body").count();
    let mut saw_apple_eat = false;
    for _ in 0..120 {
        let act = pol.act("snake", &s_space, &s_out.info, &mut rng);
        s_out = snake.step(&act);
        if s_out.reward >= 1.0 {
            saw_apple_eat = true;
        }
        if s_out.done.is_done() {
            break;
        }
    }
    let final_body = s_out.info.entities.iter().filter(|e| e.kind == "body").count();
    assert!(saw_apple_eat, "snake expert should eat at least one apple (+1.0)");
    assert!(final_body > init_body, "snake should grow after eating apple ({init_body} -> {final_body})");

    // Shooter: expert fires lasers and destroys aliens (+1.0).
    let mut shooter =
        create_env("shooter", EnvConfig { resolution: [96, 96], max_steps: 120, ..Default::default() })
            .unwrap();
    let sh_space = shooter.action_space();
    let mut sh_out = shooter.reset(7);
    let mut saw_laser = false;
    let mut saw_kill = false;
    for _ in 0..120 {
        let act = pol.act("shooter", &sh_space, &sh_out.info, &mut rng);
        sh_out = shooter.step(&act);
        if sh_out.info.entities.iter().any(|e| e.kind == "player_bullet" && e.active) {
            saw_laser = true;
        }
        if sh_out.reward >= 1.0 {
            saw_kill = true;
        }
        if sh_out.done.is_done() {
            break;
        }
    }
    assert!(saw_laser, "shooter expert should fire player laser bolts");
    assert!(saw_kill, "shooter expert should destroy aliens for +1.0 reward");

    // Pac-Man: expert eats pellets (+0.2) and power pellets (+1.0, frightens ghosts).
    let mut pacman =
        create_env("pacman", EnvConfig { resolution: [96, 96], max_steps: 150, ..Default::default() })
            .unwrap();
    let pm_space = pacman.action_space();
    let mut pm_out = pacman.reset(9);
    let mut saw_pellet = false;
    let mut saw_frightened = false;
    for _ in 0..150 {
        let act = pol.act("pacman", &pm_space, &pm_out.info, &mut rng);
        pm_out = pacman.step(&act);
        if pm_out.reward >= 0.19 {
            saw_pellet = true;
        }
        if pm_out.info.entities.iter().any(|e| e.kind == "frightened_ghost" && e.active) {
            saw_frightened = true;
        }
        if pm_out.done.is_done() {
            break;
        }
    }
    assert!(saw_pellet, "pacman expert should collect pellets (+0.2)");
    assert!(
        pm_out.info.score >= 2.0,
        "pacman expert should accumulate >= 2.0 score, got {}",
        pm_out.info.score
    );
    // Also explicitly verify eating the bottom-left power pellet at (1, 9) frightens both ghosts.
    if !saw_frightened {
        let mut pm2 =
            create_env("pacman", EnvConfig { resolution: [64, 64], max_steps: 30, ..Default::default() })
                .unwrap();
        let _ = pm2.reset(0);
        // Pac-Man starts at (5, 9); 4 steps left reaches power pellet at (1, 9).
        let mut out = pm2.step(&Action::Discrete(3));
        for _ in 0..3 {
            out = pm2.step(&Action::Discrete(3));
        }
        assert!(out.reward >= 1.0, "eating corner power pellet should award +1.0, got {}", out.reward);
        assert!(
            out.info.entities.iter().any(|e| e.kind == "frightened_ghost" && e.active),
            "power pellet should turn ghosts into frightened_ghost"
        );
    }
}

#[test]
fn arcade_envs_sanitize_malformed_actions_and_freeze_when_done() {
    let malformed = [
        Action::Continuous(vec![f32::NAN, f32::NAN]),
        Action::Continuous(vec![f32::INFINITY, f32::NEG_INFINITY]),
        Action::Continuous(vec![]),
        Action::Discrete(999),
    ];

    for &(name, cont) in
        &[("pong", Some(false)), ("pong", Some(true)), ("snake", None), ("shooter", None), ("pacman", None)]
    {
        let mut env =
            create_env(name, EnvConfig { resolution: [64, 64], fps: 15.0, max_steps: 20, continuous: cont })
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
        let mut env_t =
            create_env(name, EnvConfig { resolution: [48, 48], fps: 15.0, max_steps: 3, continuous: cont })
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

        // Freeze check after Terminated.
        let mut env_d =
            create_env(name, EnvConfig { resolution: [64, 64], fps: 15.0, max_steps: 240, continuous: cont })
                .unwrap();
        let mut term_out = None;
        'find_term: for seed in 0u64..12 {
            let _ = env_d.reset(seed);
            for _ in 0..240 {
                let out = env_d.step(&noop);
                if out.done == DoneFlag::Terminated {
                    term_out = Some(out);
                    break 'find_term;
                }
                if out.done.is_done() {
                    break;
                }
            }
        }
        let term = term_out.expect("arcade env must reach Terminated");
        for _ in 0..3 {
            let after = env_d.step(&noop);
            assert_eq!(after.reward, 0.0, "{name} post-terminated reward must be 0");
            assert_eq!(after.done, DoneFlag::Terminated);
            assert_eq!(after.info, term.info, "{name} post-terminated info must stay frozen");
            assert_eq!(after.frame.data, term.frame.data, "{name} post-terminated frame must stay frozen");
        }
    }
}

#[test]
fn shooter_swept_bullets_tall_res_and_entity_metadata_regressions() {
    // Regression: tall [96, 256], seed 6, fire + 5 noops must hit alien without tunneling.
    let mut env = create_env(
        "shooter",
        EnvConfig { resolution: [96, 256], fps: 15.0, max_steps: 40, continuous: None },
    )
    .unwrap();
    let _ = env.reset(6);
    let mut total_reward = env.step(&Action::Discrete(3)).reward;
    for _ in 0..6 {
        total_reward += env.step(&Action::Discrete(0)).reward;
    }
    assert!(
        total_reward >= 1.0,
        "shooter player bolt must hit alien without tunneling at [96, 256] seed 6, got reward {total_reward}"
    );

    // Verify wave clears allocate strictly fresh alien IDs (never reusing prior wave or bullet IDs),
    // descent frames report vx == 0 and vy > 0, and inactive aliens emit zero velocity.
    let mut env2 = create_env(
        "shooter",
        EnvConfig { resolution: [64, 160], fps: 15.0, max_steps: 260, continuous: None },
    )
    .unwrap();
    let space = env2.action_space();
    let mut pol = ScriptedPolicy::new(PolicyKind::Expert);
    let mut rng = Rng::new(33);
    let mut out = env2.reset(2);
    let mut wave1_ids: std::collections::HashSet<u32> =
        out.info.entities.iter().filter(|e| e.kind == "enemy").map(|e| e.id).collect();
    let mut seen_all_ids: std::collections::HashSet<u32> = out.info.entities.iter().map(|e| e.id).collect();
    let mut saw_descent_vel = false;
    let mut saw_wave_clear = false;
    let mut saw_inactive_zero_vel = false;
    for _ in 0..240 {
        let act = pol.act("shooter", &space, &out.info, &mut rng);
        out = env2.step(&act);
        if (out.info.events & folo_data::world::event::GOAL) != 0 {
            saw_wave_clear = true;
            // New wave's alien IDs must never overlap wave 1 or any prior bullet ID.
            for e in out.info.entities.iter().filter(|e| e.kind == "enemy" && e.active) {
                assert!(!wave1_ids.contains(&e.id), "wave 2+ reused wave 1 enemy id {}", e.id);
                assert!(!seen_all_ids.contains(&e.id), "wave 2+ reused earlier entity id {}", e.id);
            }
            wave1_ids.extend(out.info.entities.iter().filter(|e| e.kind == "enemy").map(|e| e.id));
        }
        for e in &out.info.entities {
            seen_all_ids.insert(e.id);
            if e.kind == "enemy" && e.active && e.vy > 0.0 {
                assert_eq!(e.vx, 0.0, "alien descent frame must report vx == 0.0");
                saw_descent_vel = true;
            }
            if e.kind == "enemy" && !e.active {
                assert_eq!((e.vx, e.vy), (0.0, 0.0), "inactive alien must report zero velocity");
                saw_inactive_zero_vel = true;
            }
        }
        if out.done.is_done() {
            break;
        }
    }
    assert!(saw_descent_vel, "should observe at least one alien descent frame");
    assert!(saw_wave_clear, "shooter expert should clear at least one wave to verify fresh wave IDs");
    assert!(saw_inactive_zero_vel, "should observe inactive alien with zero velocity");
}

#[test]
fn snake_and_pacman_experts_avoid_wall_traps_and_match_ghost_velocity() {
    // Regression: Snake [96, 96] seed 90 must not drive into right wall on step 5.
    let mut snake =
        create_env("snake", EnvConfig { resolution: [96, 96], fps: 15.0, max_steps: 80, continuous: None })
            .unwrap();
    let s_space = snake.action_space();
    let mut pol = ScriptedPolicy::new(PolicyKind::Expert);
    let mut rng = Rng::new(90);
    let mut s_out = snake.reset(90);
    let mut steps = 0u32;
    for _ in 0..80 {
        let act = pol.act("snake", &s_space, &s_out.info, &mut rng);
        s_out = snake.step(&act);
        steps += 1;
        if s_out.done.is_done() {
            break;
        }
    }
    assert!(steps > 15, "snake expert on [96, 96] seed 90 should not die at wall early, survived {steps}");
    assert!(s_out.info.score >= 1.0, "snake expert on seed 90 should eat apples, got {}", s_out.info.score);

    // Regression: Pac-Man [32, 256] seed 0 must route around walls cleanly (zero WALL_BOUNCE).
    let mut pm =
        create_env("pacman", EnvConfig { resolution: [32, 256], fps: 15.0, max_steps: 60, continuous: None })
            .unwrap();
    let p_space = pm.action_space();
    let mut p_out = pm.reset(0);
    for step_idx in 1..=60 {
        let act = pol.act("pacman", &p_space, &p_out.info, &mut rng);
        p_out = pm.step(&act);
        assert_eq!(
            p_out.info.events & folo_data::world::event::WALL_BOUNCE,
            0,
            "pacman expert at [32, 256] seed 0 hit a wall on step {step_idx}"
        );
        if p_out.done.is_done() {
            break;
        }
    }
    assert!(
        p_out.info.score >= 2.0,
        "pacman expert at [32, 256] seed 0 should collect pellets cleanly, got {}",
        p_out.info.score
    );

    // Verify frightened ghosts report zero velocity on odd steps when stationary.
    let mut pm2 =
        create_env("pacman", EnvConfig { resolution: [64, 64], fps: 15.0, max_steps: 20, continuous: None })
            .unwrap();
    let _ = pm2.reset(0);
    // 4 steps left reaches power pellet at (1, 9) on step 4; step 5 is odd -> frightened ghosts do not move.
    for _ in 0..4 {
        pm2.step(&Action::Discrete(3));
    }
    let step5 = pm2.step(&Action::Discrete(1));
    let fright: Vec<_> =
        step5.info.entities.iter().filter(|e| e.kind == "frightened_ghost" && e.active).collect();
    assert_eq!(fright.len(), 2);
    for g in fright {
        assert_eq!(
            (g.vx, g.vy),
            (0.0, 0.0),
            "frightened ghost must report zero velocity on odd stationary step"
        );
    }

    // Regression: Pac-Man [32, 256] seed 31 stays wall-bounce-free even late in the episode (sparse pellets).
    let mut pm_sparse = create_env(
        "pacman",
        EnvConfig { resolution: [32, 256], fps: 15.0, max_steps: 120, continuous: None },
    )
    .unwrap();
    let mut ps_out = pm_sparse.reset(31);
    for step_idx in 1..=120 {
        let act = pol.act("pacman", &p_space, &ps_out.info, &mut rng);
        ps_out = pm_sparse.step(&act);
        assert_eq!(
            ps_out.info.events & folo_data::world::event::WALL_BOUNCE,
            0,
            "pacman expert at [32, 256] seed 31 hit wall on step {step_idx}"
        );
        if ps_out.done.is_done() {
            break;
        }
    }

    // Regression: Snake [32, 256] seed 4 under ScriptedPolicy avoids top wall on rectangular board.
    let mut snake_rect =
        create_env("snake", EnvConfig { resolution: [32, 256], fps: 15.0, max_steps: 60, continuous: None })
            .unwrap();
    let sr_space = snake_rect.action_space();
    let mut sr_pol = ScriptedPolicy::new(PolicyKind::Expert);
    let mut sr_out = snake_rect.reset(4);
    let manual = [1u32, 1, 1, 1, 1, 1, 1, 4, 4];
    for &a in &manual {
        let _ = sr_pol.act("snake", &sr_space, &sr_out.info, &mut rng);
        sr_out = snake_rect.step(&Action::Discrete(a));
        assert_eq!(sr_out.done, DoneFlag::Running);
    }
    let next_act = sr_pol.act("snake", &sr_space, &sr_out.info, &mut rng);
    let after = snake_rect.step(&next_act);
    assert_eq!(
        after.done,
        DoneFlag::Running,
        "snake expert on [32, 256] top row must turn Down instead of hitting top wall (chose {next_act:?})"
    );
}
