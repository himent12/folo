//! Focused regression tests for DiT multi-step Self-Forcing boundary isolation, DreamerV3
//! value-head provenance & discount validation, and zero-weight MPC reporting.

use folo_core::{Device, rng::Rng as CoreRng};
use folo_data::world::SequenceBatch;
use folo_test_support::TestDir;
use folo_world::{
    DiTScale, DiTWorldConfig, DiTWorldModel, OdeSolver, WorldActionConfig, WorldVae, WorldVaeConfig,
    WorldVaeMeta, WorldValueHead, WorldValueHeadConfig, save_world_vae,
};

use crate::args::{
    Backbone, DemoArgs, DeviceChoice, DreamArgs, DreamControl, ModelMode, ModelSize, PlannerArgs,
    PlannerChoice, PlayArgs, SamplingArgs, TrainArgs,
};
use crate::dit_batch::{unpack_self_force_chain, unpack_step};
use crate::dit_train::apply_multistep_self_forcing;
use crate::dream::run_dream;
use crate::model_io::{DiTWeightsMeta, compute_vae_fingerprint, load_any_world_model, save_dit_weights};
use crate::play::run_play;
use crate::run_demo;
use crate::train::run_train;
use crate::value_io::load_and_validate_value_head;

#[test]
fn dit_multistep_self_forcing_isolates_terminated_and_truncated_boundaries() {
    // L = 3, K = 2 (`prefix_offset = 2`), T = L + K + 1 = 6, steps = 5, B = 3 (discrete 4 actions):
    // - Lane 0: all running -> 2-step chain eligible on both steps, supervised actions/frames intact.
    // - Lane 1: interior Terminated (dones[3] = 1, i.e., slot 1 of target window offset=2) ->
    //           pre-reset frames (slots 0..2) must RepeatFirst(frame 4) and pre-reset actions (slots 0..2)
    //           must be masked to null token (4) in BOTH `unpack_step` and `apply_multistep_self_forcing`.
    // - Lane 2: interior Truncated (dones[2] = 2, i.e., slot 0 of target window offset=2) ->
    //           slot 0 repeats frame 3 and action slot 0 is null (4), while step k=1 runs cleanly from
    //           post-reset RepeatFirst(frame 3).
    let l = 3usize;
    let k_steps = 2usize;
    let t = l + k_steps + 1;
    let steps = t - 1;
    let c_z = 4usize;
    let plane = c_z * 4 * 4;
    let mut frames = Vec::with_capacity(3 * t * plane);
    for bi in 0..3 {
        for fi in 0..t {
            let val = (bi as f32) * 1.0 + (fi as f32) * 0.1;
            frames.extend(std::iter::repeat_n(val, plane));
        }
    }
    let batch = SequenceBatch {
        frames,
        frames_u8: Vec::new(),
        shape: [3, t, c_z, 4, 4],
        actions_discrete: vec![
            0, 1, 2, 3, 1, // lane 0
            3, 2, 1, 2, 0, // lane 1 (Terminated at step 3)
            3, 2, 1, 2, 0, // lane 2 (Truncated at step 2)
        ],
        actions_continuous: Vec::new(),
        action_dim: 0,
        rewards: vec![0.0; 3 * steps],
        dones: vec![
            0, 0, 0, 0, 0, // lane 0: all running
            0, 0, 0, 1, 0, // lane 1: Terminated at step 3 (last chain step)
            0, 0, 2, 0, 0, // lane 2: Truncated at step 2 (first chain step)
        ],
        frame_mask: vec![1; 3 * t],
        step_mask: vec![1; 3 * steps],
        meta: Vec::new(),
        frame_boxes: None,
    };

    let dit_cfg = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [16, 16],
        l,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_patch_size(2)
    .with_latent_channels(c_z);
    let model = DiTWorldModel::new(dit_cfg.clone(), &mut CoreRng::seed(7)).expect("dit");

    let (_x1, gt_ctx, act, _rew, _done) = unpack_step(&batch, k_steps, &dit_cfg.base, Device::Cpu).unwrap();
    let act_vals = act.to_vec::<u32>().unwrap();
    assert_eq!(&act_vals[0..3], &[2, 3, 1], "lane 0 keeps full running action history");
    assert_eq!(&act_vals[3..6], &[4, 4, 0], "lane 1 masks pre-Terminated action slots 0..2 to null (4)");
    assert_eq!(&act_vals[6..9], &[4, 2, 0], "lane 2 masks pre-Truncated action slot 0 to null (4)");

    let gt_vals = gt_ctx.to_vec::<f32>().unwrap();
    let lane1_f4 = 1.0 + 4.0 * 0.1;
    let lane2_f3 = 2.0 + 3.0 * 0.1;
    let lane2_f4 = 2.0 + 4.0 * 0.1;
    for slot in 0..3 {
        assert!((gt_vals[(l + slot) * plane] - lane1_f4).abs() < 1e-6, "lane 1 gt_ctx slot {slot} = f4");
    }
    assert!((gt_vals[(2 * l) * plane] - lane2_f3).abs() < 1e-6, "lane 2 gt_ctx slot 0 = RepeatFirst(f3)");
    assert!((gt_vals[(2 * l + 1) * plane] - lane2_f3).abs() < 1e-6, "lane 2 gt_ctx slot 1 = f3");
    assert!((gt_vals[(2 * l + 2) * plane] - lane2_f4).abs() < 1e-6, "lane 2 gt_ctx slot 2 = f4");

    let chain = unpack_self_force_chain(&batch, &dit_cfg.base, k_steps, Device::Cpu)
        .unwrap()
        .expect("lane 0 & lane 2 eligible");
    assert_eq!(chain.masks, vec![vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 1.0]]);
    assert_eq!(chain.reset_lanes, vec![vec![2], vec![1]]);

    let sf_ctx =
        apply_multistep_self_forcing(&model, &gt_ctx, &chain, false, &mut CoreRng::seed(11)).unwrap();
    let sf_vals = sf_ctx.to_vec::<f32>().unwrap();
    for slot in 0..3 {
        assert!(
            (sf_vals[(l + slot) * plane] - lane1_f4).abs() < 1e-6,
            "lane 1 post-Terminated sf_ctx slot {slot} stays RepeatFirst(f4)"
        );
    }
    assert!(
        (sf_vals[(2 * l) * plane] - lane2_f3).abs() < 1e-6
            && (sf_vals[(2 * l + 1) * plane] - lane2_f3).abs() < 1e-6,
        "lane 2 post-Truncated sf_ctx slots 0..2 stay RepeatFirst(f3)"
    );
    assert!(
        (sf_vals[(2 * l + 2) * plane] - lane2_f4).abs() > 1e-4,
        "lane 2 eligible final slot receives self-forced prediction"
    );

    // Single-step (`K = 1`, default `--self-forcing-steps 1`) mixed-lane batch must ALSO isolate
    // Terminated and Truncated interior boundaries without re-injecting pre-reset frames!
    let t1 = l + 2; // L = 3, prefix_offset = 1, rollout_len = 1 => T = 5, steps = 4
    let steps1 = t1 - 1;
    let mut frames1 = Vec::with_capacity(3 * t1 * plane);
    for bi in 0..3 {
        for fi in 0..t1 {
            let val = (bi as f32) * 1.0 + (fi as f32) * 0.1;
            frames1.extend(std::iter::repeat_n(val, plane));
        }
    }
    let batch_k1 = SequenceBatch {
        frames: frames1,
        frames_u8: Vec::new(),
        shape: [3, t1, c_z, 4, 4],
        actions_discrete: vec![
            0, 1, 2, 3, // lane 0: running
            3, 2, 1, 0, // lane 1: Terminated at step 2 (l - 1)
            3, 2, 1, 0, // lane 2: Truncated at step 2 (l - 1)
        ],
        actions_continuous: Vec::new(),
        action_dim: 0,
        rewards: vec![0.0; 3 * steps1],
        dones: vec![
            0, 0, 0, 0, // lane 0: running
            0, 0, 1, 0, // lane 1: Terminated right before f3
            0, 0, 2, 0, // lane 2: Truncated right before f3
        ],
        frame_mask: vec![1; 3 * t1],
        step_mask: vec![1; 3 * steps1],
        meta: Vec::new(),
        frame_boxes: None,
    };
    let (_x1_k1, gt_ctx_k1, act_k1, _, _) = unpack_step(&batch_k1, 1, &dit_cfg.base, Device::Cpu).unwrap();
    assert_eq!(act_k1.to_vec::<u32>().unwrap(), vec![1, 2, 3, 4, 4, 0, 4, 4, 0]);
    let chain_k1 = unpack_self_force_chain(&batch_k1, &dit_cfg.base, 1, Device::Cpu)
        .unwrap()
        .expect("lane 0 eligible for K=1");
    assert_eq!(chain_k1.masks, vec![vec![1.0, 0.0, 0.0]]);
    assert_eq!(chain_k1.reset_lanes, vec![vec![1, 2]]);
    let sf_ctx_k1 =
        apply_multistep_self_forcing(&model, &gt_ctx_k1, &chain_k1, false, &mut CoreRng::seed(19)).unwrap();
    let sf_k1_vals = sf_ctx_k1.to_vec::<f32>().unwrap();
    for bi in [1usize, 2usize] {
        let want = (bi as f32) + 3.0 * 0.1;
        for slot in 0..3 {
            assert!(
                (sf_k1_vals[(bi * l + slot) * plane] - want).abs() < 1e-6,
                "K=1 lane {bi} slot {slot} must stay RepeatFirst(f3={want}), got {}",
                sf_k1_vals[(bi * l + slot) * plane]
            );
        }
    }

    // When EVERY lane hits an interior boundary on the final chain step, `unpack_self_force_chain`
    // returns `Ok(None)`, and `unpack_step` MUST still isolate both frames and actions cleanly.
    let mut all_done = batch;
    all_done.dones = vec![
        0, 0, 0, 1, 0, // lane 0 Terminated at step 3
        0, 0, 0, 2, 0, // lane 1 Truncated at step 3
        0, 0, 0, 1, 0, // lane 2 Terminated at step 3
    ];
    assert!(unpack_self_force_chain(&all_done, &dit_cfg.base, k_steps, Device::Cpu).unwrap().is_none());
    let (_x1_d, ctx_d, act_d, _, _) = unpack_step(&all_done, k_steps, &dit_cfg.base, Device::Cpu).unwrap();
    assert_eq!(act_d.to_vec::<u32>().unwrap(), vec![4, 4, 1, 4, 4, 0, 4, 4, 0]);
    let ctx_d_vals = ctx_d.to_vec::<f32>().unwrap();
    for bi in 0..3 {
        let want = (bi as f32) + 4.0 * 0.1;
        for slot in 0..3 {
            assert!((ctx_d_vals[(bi * l + slot) * plane] - want).abs() < 1e-6);
        }
    }
}

#[test]
fn value_head_provenance_discount_and_zero_weight_checks() {
    let dir = TestDir::new("wgp-vh-checks");
    let train_args = TrainArgs {
        game: "pong".into(),
        mode: ModelMode::Pixel,
        backbone: Backbone::Unet,
        size: ModelSize::Tiny,
        width: Some(32),
        height: Some(32),
        episodes: 2,
        val_episodes: 0,
        episode_len: Some(6),
        context_len: 2,
        memory_channels: 8,
        continuous: Some(false),
        epochs: 1,
        batch_size: 4,
        value_head: true,
        value_epochs: 1,
        value_gamma: 0.99,
        value_lambda: 0.95,
        device: DeviceChoice::Cpu,
        out: dir.path().to_path_buf(),
        seed: 31,
        ..TrainArgs::default()
    };

    // 1. Demo must reject mismatched `--value-gamma` vs `--discount` BEFORE running training.
    let bad_demo = DemoArgs {
        train: TrainArgs { value_gamma: 0.5, ..train_args.clone() },
        planner: PlannerArgs { discount: 0.99, ..PlannerArgs::default() },
        ..DemoArgs::default()
    };
    assert!(run_demo(&bad_demo).is_err(), "demo must reject --value-gamma != --discount up front");
    assert!(!dir.path().join("model.folo").exists(), "failed demo pre-check must not train");

    // Train a real tiny pixel model + value head at gamma = 0.99.
    let train_rep = run_train(&train_args).expect("pixel train + value head");
    let vh_path = train_rep.value_head_path.expect("value_head.folo");

    // 2. Loading value head with mismatched `--discount 0.5` must fail in both play and dream.
    let mismatch_planner = PlannerArgs {
        planner: PlannerChoice::Exhaustive,
        horizon: Some(2),
        branches: Some(16),
        discount: 0.5,
        terminal_penalty: Some(1.0),
        ..PlannerArgs::default()
    };
    let bad_play = PlayArgs {
        model: train_rep.model_path.clone(),
        value_head: Some(vh_path.clone()),
        game: "pong".into(),
        continuous: Some(false),
        planner: mismatch_planner,
        steps: 2,
        episodes: 1,
        device: DeviceChoice::Cpu,
        sampling: SamplingArgs { ode_steps: 1, deterministic_init: true, ..Default::default() },
        out: dir.path().to_path_buf(),
        ..PlayArgs::default()
    };
    assert!(run_play(&bad_play).is_err(), "play must reject value head trained with different gamma");

    let bad_dream = DreamArgs {
        model: train_rep.model_path.clone(),
        value_head: Some(vh_path.clone()),
        game: "pong".into(),
        continuous: Some(false),
        control: DreamControl::Mpc,
        planner: mismatch_planner,
        steps: 2,
        device: DeviceChoice::Cpu,
        sampling: bad_play.sampling,
        out: dir.path().to_path_buf(),
        ..DreamArgs::default()
    };
    assert!(run_dream(&bad_dream).is_err(), "dream must reject value head trained with different gamma");

    // 3. Zero-weight baseline (`--value-weight 0.0`) must report `value_bootstrapped_mpc = false`
    //    in both JSON reports and HTML5 viewer badges.
    let ok_planner = PlannerArgs { discount: 0.99, ..mismatch_planner };
    let zero_play_html = dir.path().join("zero_play.html");
    let zero_play = PlayArgs {
        planner: ok_planner,
        value_weight: 0.0,
        html_out: Some(zero_play_html.clone()),
        ..bad_play.clone()
    };
    let zero_play_rep = run_play(&zero_play).expect("zero-weight play succeeds");
    assert!(!zero_play_rep.value_bootstrapped_mpc);
    let zero_play_html_str = std::fs::read_to_string(&zero_play_html).unwrap();
    assert!(zero_play_html_str.contains("Standard Horizon MPC"));
    assert!(!zero_play_html_str.contains("DreamerV3 Value-Bootstrapped MPC"));

    let zero_dream_html = dir.path().join("zero_dream.html");
    let zero_dream = DreamArgs {
        planner: ok_planner,
        value_weight: 0.0,
        html_out: Some(zero_dream_html.clone()),
        sheet_out: Some(dir.path().join("zero_dream.png")),
        ..bad_dream
    };
    let zero_dream_rep = run_dream(&zero_dream).expect("zero-weight dream succeeds");
    assert!(!zero_dream_rep.value_bootstrapped_mpc);
    let zero_dream_html_str = std::fs::read_to_string(&zero_dream_html).unwrap();
    assert!(!zero_dream_html_str.contains("DreamerV3 Value-Bootstrapped MPC"));

    // 4. Missing provenance metadata (bare `WorldValueHead::save_folo`) must be rejected.
    let (model, info) = load_any_world_model(&train_rep.model_path, None, Device::Cpu).unwrap();
    let spec = crate::games::find_game("pong").unwrap();
    let space = spec.make_env(Some([32, 32]), 4, Some(false)).unwrap().action_space();
    let pcfg = spec
        .planner_config(&space, PlannerChoice::Exhaustive, Some(2), Some(16), None, None, 0.99, Some(1.0), 1)
        .unwrap();
    let bare_vh = WorldValueHead::new(
        WorldValueHeadConfig::new(6).with_channels(vec![16]).with_hidden_dim(32).with_groups(8),
        &mut CoreRng::seed(1),
    )
    .unwrap();
    let bare_path = dir.path().join("bare_vh.folo");
    bare_vh.save_folo(&bare_path).unwrap();
    assert!(
        load_and_validate_value_head(&bare_path, Device::Cpu, "pong", &model, &info, &pcfg, 1.0).is_err(),
        "value head without provenance metrics must be rejected"
    );

    // Malformed non-null `vae_fingerprint` (e.g. integer or empty string) on a pixel head must fail.
    let bad_px_fp = dir.path().join("bad_px_fp.folo");
    bare_vh
        .save_folo_with_metrics(
            &bad_px_fp,
            Some(serde_json::json!({
                "game": "pong",
                "mode": "pixel",
                "gamma": 0.99,
                "vae_fingerprint": 12345,
            })),
        )
        .unwrap();
    assert!(
        load_and_validate_value_head(&bad_px_fp, Device::Cpu, "pong", &model, &info, &pcfg, 1.0).is_err(),
        "pixel value head with non-null malformed vae_fingerprint must be rejected"
    );

    // 5. Latent model WITHOUT `vae_fingerprint` in model metadata still fingerprints the loaded
    //    rollout VAE and rejects a latent value head trained against a different VAE.
    let lat_dir = TestDir::new("wgp-vh-latent-fp");
    let vae_a =
        WorldVae::new(WorldVaeConfig::new(8, 4).with_base_channels(16).with_groups(8), &mut CoreRng::seed(1))
            .unwrap();
    let vae_b =
        WorldVae::new(WorldVaeConfig::new(8, 4).with_base_channels(16).with_groups(8), &mut CoreRng::seed(2))
            .unwrap();
    let vae_a_path = lat_dir.path().join("vae.folo");
    save_world_vae(&vae_a_path, &vae_a, &WorldVaeMeta::from_model(&vae_a).unwrap(), None).unwrap();
    let dit_cfg = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_patch_size(2)
    .with_latent_channels(8);
    let dit = DiTWorldModel::new(dit_cfg.clone(), &mut CoreRng::seed(3)).unwrap();
    let dit_path = lat_dir.path().join("model.folo");
    let dit_meta = DiTWeightsMeta::new(dit_cfg, OdeSolver::Euler, 2, Some(space.clone())).unwrap();
    save_dit_weights(&dit_path, &dit, &dit_meta, None).unwrap(); // deliberately NO metrics/vae_fingerprint!

    let (lat_model, lat_info) = load_any_world_model(&dit_path, Some(&vae_a_path), Device::Cpu).unwrap();
    let fp_a = compute_vae_fingerprint(&vae_a).unwrap();
    let fp_b = compute_vae_fingerprint(&vae_b).unwrap();
    assert_eq!(lat_info.vae_fingerprint.as_deref(), Some(fp_a.as_str()));

    let lat_vh = WorldValueHead::new(
        WorldValueHeadConfig::new(16).with_channels(vec![16]).with_hidden_dim(32).with_groups(8),
        &mut CoreRng::seed(4),
    )
    .unwrap();
    let wrong_fp_vh = lat_dir.path().join("vh_wrong_fp.folo");
    lat_vh
        .save_folo_with_metrics(
            &wrong_fp_vh,
            Some(serde_json::json!({
                "game": "pong",
                "mode": "latent",
                "gamma": 0.99,
                "vae_fingerprint": fp_b,
            })),
        )
        .unwrap();
    assert!(
        load_and_validate_value_head(&wrong_fp_vh, Device::Cpu, "pong", &lat_model, &lat_info, &pcfg, 1.0)
            .is_err(),
        "latent value head from a different VAE must be rejected even when model metadata omits vae_fingerprint"
    );

    let good_fp_vh = lat_dir.path().join("vh_good_fp.folo");
    lat_vh
        .save_folo_with_metrics(
            &good_fp_vh,
            Some(serde_json::json!({
                "game": "pong",
                "mode": "latent",
                "gamma": 0.99,
                "vae_fingerprint": fp_a,
            })),
        )
        .unwrap();
    assert!(
        load_and_validate_value_head(&good_fp_vh, Device::Cpu, "pong", &lat_model, &lat_info, &pcfg, 1.0)
            .is_ok(),
        "matching loaded VAE fingerprint, game, mode, and gamma must succeed"
    );
}
