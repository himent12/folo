use folo_data::Rng;
use folo_data::world::{
    Action, ENV_NAMES, EnvConfig, Policy, PolicyKind, ScriptedPolicy, create_env, l1, mean_tracking_error,
    motion_delta_error, motion_delta_l1, mse, psnr, ssim, track_entities_by_color, visibility_recall,
};

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn rollout_digest(env_name: &str, continuous: Option<bool>, seed: u64, steps: usize) -> (u64, u64) {
    let cfg = EnvConfig { resolution: [64, 64], fps: 15.0, max_steps: steps as u32 + 10, continuous };
    let mut env = create_env(env_name, cfg).unwrap();
    let space = env.action_space();
    let mut policy =
        ScriptedPolicy::new(PolicyKind::Mixed { expert_prob: 0.5, sticky_prob: 0.5, edge_probe_prob: 0.15 });
    let mut rng = Rng::new(seed ^ 0x1234_5678);

    let first = env.reset(seed);
    let mut px_hash = fnv1a_update(0xcbf2_9ce4_8422_2325, &first.frame.data);
    let mut info_hash =
        fnv1a_update(0xcbf2_9ce4_8422_2325, serde_json::to_string(&first.info).unwrap().as_bytes());
    let mut info = first.info;
    for _ in 0..steps {
        let act = policy.act(env.name(), &space, &info, &mut rng);
        assert!(space.contains(&act), "{env_name} policy produced out-of-range action {act:?}");
        let out = env.step(&act);
        px_hash = fnv1a_update(px_hash, &out.frame.data);
        info_hash = fnv1a_update(info_hash, serde_json::to_string(&out.info).unwrap().as_bytes());
        info = out.info;
        if out.done.is_done() {
            break;
        }
    }
    (px_hash, info_hash)
}

#[test]
fn envs_are_deterministic_and_match_golden_digests() {
    let expected: [(&str, Option<bool>, u64, u64); 6] = [
        ("arena", Some(false), 0x19ef_1906_4edc_f41b, 0x0a23_d807_94c5_af43),
        ("arena", Some(true), 0xef61_f7ed_9b73_1387, 0xe05c_f181_6dc9_baf3),
        ("breakout", Some(false), 0xca3c_a4dd_5001_1f2a, 0x6253_7ca1_4964_5518),
        ("breakout", Some(true), 0x4ffc_6402_fd6a_95f7, 0xab0f_88e7_6e68_cfd6),
        ("drive", Some(false), 0x4287_8f11_f206_bb02, 0x3022_fbf9_99ca_fade),
        ("drive", Some(true), 0xa4cc_775a_7c61_65b0, 0xbd56_5cb4_1b13_3c33),
    ];
    for (name, cont, want_px, want_info) in expected {
        let a = rollout_digest(name, cont, 42, 24);
        let b = rollout_digest(name, cont, 42, 24);
        assert_eq!(a, b, "{name} continuous={cont:?} must be bit-identical across runs");
        assert_eq!(a, (want_px, want_info), "{name} continuous={cont:?} golden digest mismatch");
        let c = rollout_digest(name, cont, 43, 24);
        assert_ne!(a.0, c.0, "{name} different seeds should yield different frames");
    }
}

#[test]
fn clone_box_supports_exact_counterfactual_branching() {
    for &name in &ENV_NAMES {
        let cfg = EnvConfig { resolution: [64, 64], fps: 15.0, max_steps: 64, continuous: None };
        let mut env = create_env(name, cfg).unwrap();
        let space = env.action_space();
        let _ = env.reset(7);
        // Advance 5 shared steps.
        let base_act = space.default_action();
        for _ in 0..5 {
            env.step(&base_act);
        }
        let mut branch_same = env.clone_box();
        let mut branch_diff = env.clone_box();

        let (act_a, act_b) = match name {
            "arena" => (Action::Discrete(4), Action::Discrete(3)), // right vs left
            "breakout" => (Action::Discrete(2), Action::Discrete(1)), // right vs left
            "drive" => (Action::Continuous(vec![1.0, 1.0]), Action::Continuous(vec![-1.0, -0.5])),
            _ => unreachable!(),
        };

        for _ in 0..6 {
            let o1 = env.step(&act_a);
            let o2 = branch_same.step(&act_a);
            let o3 = branch_diff.step(&act_b);
            assert_eq!(
                o1.frame.data, o2.frame.data,
                "{name} cloned env with same action must match bit-exact"
            );
            assert_eq!(o1.info, o2.info);
            // At least on later steps the counterfactual branch must diverge.
            let _ = o3;
        }
        assert_ne!(
            env.render().data,
            branch_diff.render().data,
            "{name} counterfactual action branch must diverge"
        );
    }
}

#[test]
fn policies_exercise_action_spaces_and_expert_makes_progress() {
    // Arena expert collects stars.
    let mut arena =
        create_env("arena", EnvConfig { resolution: [96, 96], max_steps: 90, ..Default::default() }).unwrap();
    let space = arena.action_space();
    let mut pol = ScriptedPolicy::new(PolicyKind::Expert);
    let mut rng = Rng::new(1);
    let mut out = arena.reset(3);
    for _ in 0..90 {
        let act = pol.act("arena", &space, &out.info, &mut rng);
        out = arena.step(&act);
    }
    assert!(out.info.score >= 1.0, "arena expert should collect at least 1 star, got {}", out.info.score);

    // Breakout expert breaks bricks without immediately missing.
    let mut brk =
        create_env("breakout", EnvConfig { resolution: [96, 96], max_steps: 90, ..Default::default() })
            .unwrap();
    let bspace = brk.action_space();
    let mut out = brk.reset(5);
    for _ in 0..90 {
        let act = pol.act("breakout", &bspace, &out.info, &mut rng);
        out = brk.step(&act);
        if out.done.is_done() {
            break;
        }
    }
    assert!(out.info.score >= 1.0, "breakout expert should break bricks, got {}", out.info.score);

    // Drive expert reaches checkpoint gates.
    let mut drv =
        create_env("drive", EnvConfig { resolution: [96, 96], max_steps: 120, ..Default::default() })
            .unwrap();
    let dspace = drv.action_space();
    let mut out = drv.reset(9);
    for _ in 0..120 {
        let act = pol.act("drive", &dspace, &out.info, &mut rng);
        out = drv.step(&act);
    }
    assert!(out.info.score >= 1.0, "drive expert should hit checkpoints, got {}", out.info.score);

    // Random and Mixed policies exercise diverse in-bounds actions across discrete and continuous envs.
    let mut disc_seen = std::collections::HashSet::new();
    let mut rand_pol = ScriptedPolicy::new(PolicyKind::Random { sticky_prob: 0.4 });
    let mut a_env =
        create_env("arena", EnvConfig { resolution: [48, 48], max_steps: 60, ..Default::default() }).unwrap();
    let a_space = a_env.action_space();
    let mut a_out = a_env.reset(21);
    for _ in 0..60 {
        let act = rand_pol.act("arena", &a_space, &a_out.info, &mut rng);
        assert!(a_space.contains(&act));
        disc_seen.insert(act.as_discrete().unwrap());
        a_out = a_env.step(&act);
    }
    assert!(disc_seen.len() >= 5, "random policy should cover >=5 arena actions, got {disc_seen:?}");

    let mut mix_pol = ScriptedPolicy::new(PolicyKind::default());
    let mut d_env =
        create_env("drive", EnvConfig { resolution: [48, 48], max_steps: 50, ..Default::default() }).unwrap();
    let d_space = d_env.action_space();
    let mut d_out = d_env.reset(22);
    let (mut min_s, mut max_s) = (f32::INFINITY, f32::NEG_INFINITY);
    for _ in 0..50 {
        let act = mix_pol.act("drive", &d_space, &d_out.info, &mut rng);
        assert!(d_space.contains(&act));
        let v = act.as_continuous().unwrap();
        min_s = min_s.min(v[0]);
        max_s = max_s.max(v[0]);
        d_out = d_env.step(&act);
    }
    assert!(max_s - min_s > 0.5, "mixed policy should span continuous steering range: [{min_s}, {max_s}]");
}

#[test]
fn ieee_metrics_oracle_copy_last_and_entity_tracking() {
    for &name in &ENV_NAMES {
        let mut env =
            create_env(name, EnvConfig { resolution: [96, 96], max_steps: 40, ..Default::default() })
                .unwrap();
        let space = env.action_space();
        let mut pol = ScriptedPolicy::new(PolicyKind::Expert);
        let mut rng = Rng::new(11);

        let s0 = env.reset(11);
        let act = pol.act(name, &space, &s0.info, &mut rng);
        let s1 = env.step(&act);
        let act2 = pol.act(name, &space, &s1.info, &mut rng);
        let s2 = env.step(&act2);

        // Oracle (identical frames).
        assert_eq!(mse(&s1.frame, &s1.frame).unwrap(), 0.0);
        assert_eq!(l1(&s1.frame, &s1.frame).unwrap(), 0.0);
        assert!(psnr(&s1.frame, &s1.frame).unwrap().is_infinite());
        assert!((ssim(&s1.frame, &s1.frame).unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(motion_delta_error(&s0.frame, &s1.frame, &s0.frame, &s1.frame).unwrap(), 0.0);

        // Copy-last baseline (s0 vs s2 after motion).
        let copy_mse = mse(&s0.frame, &s2.frame).unwrap();
        let copy_l1 = l1(&s0.frame, &s2.frame).unwrap();
        let copy_psnr = psnr(&s0.frame, &s2.frame).unwrap();
        let copy_ssim = ssim(&s0.frame, &s2.frame).unwrap();
        let delta = motion_delta_l1(&s0.frame, &s2.frame).unwrap();
        assert!(copy_mse > 0.0 && copy_l1 > 0.0 && delta == copy_l1);
        assert!(copy_psnr.is_finite() && copy_psnr > 5.0 && copy_psnr < 80.0);
        assert!(copy_ssim > 0.0 && copy_ssim < 1.0);

        // Entity color tracking against ground-truth StepInfo.
        let tracks = track_entities_by_color(&s1.frame, &s1.info.entities, 40);
        assert!(!tracks.is_empty());
        let recall = visibility_recall(&tracks);
        assert!(recall >= 0.85, "{name} visibility recall too low: {recall} ({tracks:?})");
        let err = mean_tracking_error(&tracks).unwrap();
        assert!(err < 3.0, "{name} mean tracking error too high: {err} px");
    }
}
