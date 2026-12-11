//! CPU unit & end-to-end RPC smoke tests for `omni-poe2 live`.

use std::io::{self, Cursor, Write};

use folo_core::rng::Rng;
use folo_omni::{
    BatchedPriorMode, FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniModelConfig, OmniScale,
};
use folo_world::WorldActionConfig;

use super::bench::synthetic_live_frame;
use super::protocol::{
    FLAG_FAST_ACTOR_ONLY, FLAG_REFLEX_ONLY, FLAG_WANT_IMAGINED_RGB, LiveActionBranch, LiveCommand,
    LiveControlResponse, LiveReadyResponse, LiveRequest, LiveTickResponse, read_response, write_request,
};
use super::scoring::{build_live_callout_banner, score_mpc_branches};
use super::{LiveInferParams, LiveMode, LiveSession, LiveSessionOptions, parse_live_cli, serve_stdin_rpc};
use crate::{CLASS_NAMES, NUM_ACTIONS, NUM_CLASSES, action_space};

#[test]
fn live_cli_flag_validation_accepts_valid_and_rejects_bad_ranges_or_unknown() {
    let ok_stdin: Vec<String> = [
        "--work-dir",
        "work-omni-poe2",
        "--device",
        "cpu",
        "--out-subdir",
        "out_v2",
        "--horizon",
        "2",
        "--sample-steps",
        "2",
        "--tensor-cores",
        "--f16",
        "--full-encode-prior",
        "--stdin-frames",
        "--fast-actor-only",
        "--no-imagined-rgb",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    let parsed = parse_live_cli(&ok_stdin).unwrap();
    assert_eq!(parsed.horizon, 2);
    assert_eq!(parsed.sample_steps, 2);
    assert!(parsed.stdin_frames);
    assert!(parsed.fast_actor_only);
    assert!(parsed.no_imagined_rgb);

    let ok_bench: Vec<String> =
        ["--device", "cpu", "--horizon", "4", "--sample-steps", "8", "--benchmark-ticks", "5"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
    let pb = parse_live_cli(&ok_bench).unwrap();
    assert_eq!(pb.benchmark_ticks, 5);
    assert_eq!(pb.horizon, 4);
    assert_eq!(pb.sample_steps, 8);
    assert_eq!(pb.mode, LiveMode::Mpc);

    let ok_reflex: Vec<String> =
        ["--device", "cpu", "--mode", "reflex", "--benchmark-ticks", "4", "--warmup", "1"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
    let pr = parse_live_cli(&ok_reflex).unwrap();
    assert_eq!(pr.mode, LiveMode::Reflex);
    assert_eq!(pr.warmup_ticks, 1);

    let ok_hybrid: Vec<String> =
        ["--device", "cpu", "--mode", "hybrid", "--reflex-stride", "6", "--stdin-frames"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
    let ph = parse_live_cli(&ok_hybrid).unwrap();
    assert_eq!(ph.mode, LiveMode::Hybrid);
    assert_eq!(ph.reflex_stride, 6);
    assert!(
        parse_live_cli(&[
            "--stdin-frames".into(),
            "--mode".into(),
            "hybrid".into(),
            "--reflex-stride".into(),
            "1".into()
        ])
        .is_err()
    );
    assert!(parse_live_cli(&["--stdin-frames".into(), "--mode".into(), "turbo".into()]).is_err());

    // Neither --stdin-frames nor --benchmark-ticks > 0
    assert!(parse_live_cli(&["--device".into(), "cpu".into()]).is_err());
    // Both --stdin-frames and --benchmark-ticks > 0
    assert!(parse_live_cli(&["--stdin-frames".into(), "--benchmark-ticks".into(), "3".into()]).is_err());
    // Out-of-range --horizon (0 and 5)
    assert!(parse_live_cli(&["--stdin-frames".into(), "--horizon".into(), "0".into()]).is_err());
    assert!(parse_live_cli(&["--stdin-frames".into(), "--horizon".into(), "5".into()]).is_err());
    // Out-of-range --sample-steps (0 and 9)
    assert!(parse_live_cli(&["--stdin-frames".into(), "--sample-steps".into(), "0".into()]).is_err());
    assert!(parse_live_cli(&["--stdin-frames".into(), "--sample-steps".into(), "9".into()]).is_err());
    // Unknown flag
    assert!(parse_live_cli(&["--stdin-frames".into(), "--inject-input".into()]).is_err());
    // Invalid device
    assert!(parse_live_cli(&["--stdin-frames".into(), "--device".into(), "tpu".into()]).is_err());
}

#[test]
fn live_session_cpu_tinytest_64_mem8_infer_reset_fast_actor_and_rpc() {
    let action_cfg = WorldActionConfig::from_action_space(&action_space()).unwrap();
    let mcfg = OmniModelConfig::new(OmniScale::TinyTest, [64, 64], NUM_CLASSES, 2, action_cfg)
        .with_class_names(CLASS_NAMES.iter().map(|s| (*s).to_string()).collect())
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_iou_head(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(21)).unwrap();
    let ac_cfg = OmniActorCriticConfig::sota_for_model(&mcfg).with_hidden_dim(32).with_num_critics(2);
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(22)).unwrap();

    let mut session = LiveSession::new(
        model.clone_weights().unwrap(),
        Some(ac),
        None,
        LiveSessionOptions {
            prior_mode: BatchedPriorMode::FuturePyramidReuse,
            precision: "F32".into(),
            default_horizon: 2,
            default_sample_steps: 1,
            default_fast_actor_only: false,
            no_imagined_rgb: false,
            ..LiveSessionOptions::default()
        },
    )
    .unwrap();

    // Full binary RPC flow:
    // 1. MPC infer (80x48 resized -> 64x64, want_imagined_rgb=true)
    // 2. Fast-Actor-Only infer (flag bit 1)
    // 3. Reset (cmd=1)
    // 4. MPC infer after reset (exact 64x64)
    // 5. Shutdown (cmd=2)
    let mut req_stream = Vec::new();
    let f_80x48 = synthetic_live_frame(80, 48, 0);
    write_request(
        &mut req_stream,
        &LiveRequest {
            cmd: LiveCommand::Infer,
            flags: FLAG_WANT_IMAGINED_RGB,
            horizon: 2,
            sample_steps: 1,
            width: 80,
            height: 48,
            hp_pct: 0.72,
            mana_pct: 0.65,
            obs_action: 0,
            obs_flow: 0.12,
            rgb_payload: f_80x48.data,
        },
    )
    .unwrap();

    let f_64_a = synthetic_live_frame(64, 64, 1);
    write_request(
        &mut req_stream,
        &LiveRequest {
            cmd: LiveCommand::Infer,
            flags: FLAG_WANT_IMAGINED_RGB | FLAG_FAST_ACTOR_ONLY,
            horizon: 0,
            sample_steps: 0,
            width: 64,
            height: 64,
            hp_pct: 0.30,
            mana_pct: 0.50,
            obs_action: 4,
            obs_flow: 0.55,
            rgb_payload: f_64_a.data,
        },
    )
    .unwrap();

    let ctrl_req = LiveRequest {
        cmd: LiveCommand::Reset,
        flags: 0,
        horizon: 0,
        sample_steps: 0,
        width: 0,
        height: 0,
        hp_pct: 0.0,
        mana_pct: 0.0,
        obs_action: 0,
        obs_flow: 0.0,
        rgb_payload: Vec::new(),
    };
    write_request(&mut req_stream, &ctrl_req).unwrap();

    let f_64_b = synthetic_live_frame(64, 64, 2);
    write_request(
        &mut req_stream,
        &LiveRequest {
            cmd: LiveCommand::Infer,
            flags: FLAG_WANT_IMAGINED_RGB,
            horizon: 1,
            sample_steps: 1,
            width: 64,
            height: 64,
            hp_pct: 0.88,
            mana_pct: 0.84,
            obs_action: 2,
            obs_flow: 0.18,
            rgb_payload: f_64_b.data,
        },
    )
    .unwrap();

    write_request(&mut req_stream, &LiveRequest { cmd: LiveCommand::Shutdown, ..ctrl_req }).unwrap();

    let mut resp_stream = Vec::new();
    let mut reader = Cursor::new(req_stream);
    let processed = serve_stdin_rpc(&mut session, &mut reader, &mut resp_stream).unwrap();
    assert_eq!(processed, 3);

    let mut rcur = Cursor::new(resp_stream);
    // Frame 0: Ready handshake
    let r_ready = read_response(&mut rcur).unwrap();
    assert_eq!(r_ready.status, 0);
    assert!(r_ready.imag_rgb.is_empty());
    let ready_json: LiveReadyResponse = serde_json::from_slice(&r_ready.json_bytes).unwrap();
    assert!(ready_json.ready && ready_json.read_only);
    assert_eq!(ready_json.resolution, [64, 64]);
    assert_eq!(ready_json.memory_channels, 8);

    // Frame 1: MPC tick 0 with exact 64x64x3 imagined RGB
    let r_mpc = read_response(&mut rcur).unwrap();
    assert_eq!(r_mpc.status, 0);
    assert_eq!((r_mpc.imag_w, r_mpc.imag_h), (64, 64));
    assert_eq!(r_mpc.imag_rgb.len(), 64 * 64 * 3);
    let mpc_json: LiveTickResponse = serde_json::from_slice(&r_mpc.json_bytes).unwrap();
    assert!(mpc_json.read_only);
    assert_eq!(mpc_json.tick_idx, 0);
    assert_eq!(mpc_json.mode, "mpc");
    assert_eq!(mpc_json.memory_channels, 8);
    assert_eq!(mpc_json.resolution, [64, 64]);
    assert_eq!(mpc_json.action_branches.len(), NUM_ACTIONS);
    assert!(mpc_json.detect_ms.is_finite() && mpc_json.plan_ms.is_finite() && mpc_json.total_ms.is_finite());

    // Frame 2: Fast-Actor-Only tick 1 (no imagined RGB)
    let r_fast = read_response(&mut rcur).unwrap();
    assert_eq!(r_fast.status, 0);
    assert!(r_fast.imag_rgb.is_empty());
    let fast_json: LiveTickResponse = serde_json::from_slice(&r_fast.json_bytes).unwrap();
    assert!(fast_json.read_only);
    assert_eq!(fast_json.tick_idx, 1);
    assert_eq!(fast_json.mode, "fast_actor");
    assert_eq!(fast_json.action_branches.len(), NUM_ACTIONS);
    assert!(!fast_json.callout_banner.is_empty());

    // Frame 3: Reset ack
    let r_reset = read_response(&mut rcur).unwrap();
    assert_eq!(r_reset.status, 0);
    let reset_json: LiveControlResponse = serde_json::from_slice(&r_reset.json_bytes).unwrap();
    assert!(reset_json.ok && reset_json.read_only && reset_json.event == "reset");

    // Frame 4: MPC tick 0 again after reset
    let r_after = read_response(&mut rcur).unwrap();
    assert_eq!(r_after.status, 0);
    assert_eq!(r_after.imag_rgb.len(), 64 * 64 * 3);
    let after_json: LiveTickResponse = serde_json::from_slice(&r_after.json_bytes).unwrap();
    assert!(after_json.read_only && after_json.tick_idx == 0 && after_json.mode == "mpc");

    // Frame 5: Shutdown ack
    let r_shut = read_response(&mut rcur).unwrap();
    assert_eq!(r_shut.status, 0);
    let shut_json: LiveControlResponse = serde_json::from_slice(&r_shut.json_bytes).unwrap();
    assert!(shut_json.ok && shut_json.read_only && shut_json.event == "shutdown");

    // Also smoke-test Fast-Actor-Only fallback when NO critic is attached (critical HP -> Life Flask).
    let mut no_critic = LiveSession::new(
        model,
        None,
        None,
        LiveSessionOptions {
            prior_mode: BatchedPriorMode::FuturePyramidReuse,
            precision: "F32".into(),
            default_horizon: 2,
            default_sample_steps: 1,
            default_fast_actor_only: true,
            no_imagined_rgb: true,
            ..LiveSessionOptions::default()
        },
    )
    .unwrap();
    let (resp_fb, imag_fb) = no_critic
        .infer_frame(
            synthetic_live_frame(64, 64, 9),
            LiveInferParams { hp_pct: 0.22, mana_pct: 0.60, ..LiveInferParams::default() },
        )
        .unwrap();
    assert!(resp_fb.read_only && resp_fb.mode == "fast_actor" && imag_fb.is_none());
    assert!(resp_fb.recommendation_valid);
    assert!(resp_fb.action_branches.iter().all(|b| b.valid));
    assert_eq!(resp_fb.chosen_action_id, 7, "critical HP fallback should recommend Life Flask");
    assert!(!no_critic.td.emit_reward_done(), "TemporalDetectEngine must skip unused reward/done decoding");
}

#[test]
fn score_mpc_branches_marks_invalid_branches_and_handles_all_non_finite() {
    // Partial non-finite with negative valid scores: valid negative branch (-1.0) MUST beat invalid NaN/Inf branches.
    let cum_r = [-2.5, -1.0, -3.0, 0.0, f64::NAN, -1.5, -2.0, -2.2];
    let max_d = [0.0; NUM_ACTIONS];
    let mean_risk = [0.0; NUM_ACTIONS];
    let term_vals = [0.0, 0.0, 0.0, f64::INFINITY, 0.0, 0.0, 0.0, 0.0];
    let branch_ok = [true, true, false, true, true, true, true, true];
    let (branches, best_idx, any_valid) =
        score_mpc_branches(&cum_r, &max_d, &mean_risk, &term_vals, &branch_ok, 0.95, 0.60);
    assert!(any_valid);
    assert_eq!(best_idx, 1, "highest valid negative branch (-1.0) must win");
    assert!(branches[0].valid && branches[1].valid);
    assert!(!branches[2].valid && branches[2].rl_score == 0.0);
    assert!(!branches[3].valid && branches[3].rl_score == 0.0);
    assert!(!branches[4].valid && branches[4].rl_score == 0.0);
    assert!(branches[1].rl_score < 0.0);

    // All non-finite branches -> any_valid == false, all valid == false, clear fallback banner.
    let all_nan = [f64::NAN; NUM_ACTIONS];
    let (bad_branches, _idx, ok) =
        score_mpc_branches(&all_nan, &max_d, &mean_risk, &all_nan, &[true; NUM_ACTIONS], 0.95, 0.80);
    assert!(!ok);
    assert!(bad_branches.iter().all(|b| !b.valid && b.rl_score == 0.0));
    assert_eq!(
        build_live_callout_banner(0, 0.80, 0.2, &[], 0.5, false),
        "HOLD / FALLBACK — NON-FINITE MODEL OUTPUT"
    );
    assert_eq!(
        build_live_callout_banner(7, 0.25, 0.9, &[], 0.5, false),
        "LIFE FLASK / FALLBACK — NON-FINITE MODEL OUTPUT"
    );

    // Serde backward compatibility: missing `valid` defaults to true.
    let legacy_branch_json = r#"{"action_id":0,"action_name":"Hold/Attack","cum_reward":0.1,"threat_risk":0.2,"max_done_prob":0.0,"terminal_value":0.3,"rl_score":0.4}"#;
    let parsed: LiveActionBranch = serde_json::from_str(legacy_branch_json).unwrap();
    assert!(parsed.valid);
}

#[test]
fn live_session_fast_actor_v_critic_and_tick0_error_rollback_and_shutdown_broken_pipe() {
    let action_cfg = WorldActionConfig::from_action_space(&action_space()).unwrap();
    let mcfg = OmniModelConfig::new(OmniScale::TinyTest, [64, 64], NUM_CLASSES, 2, action_cfg.clone())
        .with_class_names(CLASS_NAMES.iter().map(|s| (*s).to_string()).collect())
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_iou_head(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(31)).unwrap();

    // 1. V-critic fast-actor path (`use_q_critic = false`).
    let mut v_ac_cfg = OmniActorCriticConfig::for_model(&mcfg).with_hidden_dim(32).with_num_critics(2);
    v_ac_cfg.use_q_critic = false;
    let v_ac = OmniActorCritic::new(v_ac_cfg, &mut Rng::seed(32)).unwrap();
    let mut v_session = LiveSession::new(
        model.clone_weights().unwrap(),
        Some(v_ac),
        None,
        LiveSessionOptions {
            prior_mode: BatchedPriorMode::FuturePyramidReuse,
            precision: "F32".into(),
            default_horizon: 1,
            default_sample_steps: 1,
            default_fast_actor_only: true,
            no_imagined_rgb: true,
            ..LiveSessionOptions::default()
        },
    )
    .unwrap();
    let (v_resp, v_imag) =
        v_session.infer_frame(synthetic_live_frame(64, 64, 0), LiveInferParams::default()).unwrap();
    assert!(v_imag.is_none() && v_resp.mode == "fast_actor" && v_resp.recommendation_valid);
    assert!(v_resp.action_branches.iter().all(|b| b.valid));

    // 2. Tick-0 planning error must roll back `td_initialized` & ring buffers so `tick_idx == 0` stays consistent.
    let bad_mcfg = OmniModelConfig::new(OmniScale::TinyTest, [64, 64], NUM_CLASSES, 2, action_cfg)
        .with_class_names(CLASS_NAMES.iter().map(|s| (*s).to_string()).collect())
        .with_memory_channels(16);
    let mismatched_ac = OmniActorCritic::new(
        OmniActorCriticConfig::sota_for_model(&bad_mcfg).with_hidden_dim(32).with_num_critics(2),
        &mut Rng::seed(33),
    )
    .unwrap();
    let mut err_session = LiveSession::new(
        model.clone_weights().unwrap(),
        Some(mismatched_ac),
        None,
        LiveSessionOptions {
            prior_mode: BatchedPriorMode::FuturePyramidReuse,
            precision: "F32".into(),
            default_horizon: 1,
            default_sample_steps: 1,
            default_fast_actor_only: true,
            no_imagined_rgb: true,
            ..LiveSessionOptions::default()
        },
    )
    .unwrap();
    assert!(
        err_session.infer_frame(synthetic_live_frame(64, 64, 0), LiveInferParams::default()).is_err(),
        "mismatched critic dim should fail planning on tick 0"
    );
    assert!(!err_session.td_initialized, "tick-0 planning failure must roll back td_initialized");
    assert_eq!(err_session.tick_idx, 0);
    assert!(err_session.frame_ring.is_empty() && err_session.act_ring.is_empty());

    // After removing the mismatched critic, the next frame cleanly executes as tick 0 ("N/A" observed action).
    err_session.ac_opt = None;
    let (ok_resp, _) = err_session
        .infer_frame(
            synthetic_live_frame(64, 64, 1),
            LiveInferParams { obs_action: 5, ..LiveInferParams::default() },
        )
        .unwrap();
    assert_eq!(ok_resp.tick_idx, 0);
    assert_eq!(ok_resp.observed_action, "N/A");
    assert!(err_session.td_initialized && err_session.tick_idx == 1);

    // 3. Shutdown ack encountering BrokenPipe exits cleanly instead of failing the RPC loop.
    struct BrokenPipeAfterReady {
        writes: usize,
    }
    impl Write for BrokenPipeAfterReady {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.writes += 1;
            // First 2 writes are ready header + ready JSON; fail on shutdown ack write.
            if self.writes > 2 {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, "peer closed stdout"));
            }
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut shut_stream = Vec::new();
    write_request(
        &mut shut_stream,
        &LiveRequest {
            cmd: LiveCommand::Shutdown,
            flags: 0,
            horizon: 0,
            sample_steps: 0,
            width: 0,
            height: 0,
            hp_pct: 0.0,
            mana_pct: 0.0,
            obs_action: 0,
            obs_flow: 0.0,
            rgb_payload: Vec::new(),
        },
    )
    .unwrap();
    let mut rdr = Cursor::new(shut_stream);
    let mut wtr = BrokenPipeAfterReady { writes: 0 };
    let processed = serve_stdin_rpc(&mut err_session, &mut rdr, &mut wtr).unwrap();
    assert_eq!(processed, 0);
}

#[test]
fn live_session_reflex_and_hybrid_modes_emit_control_and_keep_batched_lazy() {
    let action_cfg = WorldActionConfig::from_action_space(&action_space()).unwrap();
    let mcfg = OmniModelConfig::new(OmniScale::TinyTest, [64, 64], NUM_CLASSES, 2, action_cfg)
        .with_class_names(CLASS_NAMES.iter().map(|s| (*s).to_string()).collect())
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_iou_head(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(41)).unwrap();
    let ac = OmniActorCritic::new(
        OmniActorCriticConfig::sota_for_model(&mcfg).with_hidden_dim(32).with_num_critics(2),
        &mut Rng::seed(42),
    )
    .unwrap();

    // Pure Reflex mode: never allocates BatchedOmniRolloutEngine and emits valid cursor control.
    let mut reflex_sess = LiveSession::new(
        model.clone_weights().unwrap(),
        Some(ac.clone_weights().unwrap()),
        None,
        LiveSessionOptions {
            default_mode: LiveMode::Reflex,
            no_imagined_rgb: true,
            ..LiveSessionOptions::default()
        },
    )
    .unwrap();
    assert!(reflex_sess.batched.is_none());
    let (r0, imag0) =
        reflex_sess.infer_frame(synthetic_live_frame(64, 64, 0), LiveInferParams::default()).unwrap();
    assert_eq!(r0.mode, "reflex");
    assert!(imag0.is_none());
    assert!(reflex_sess.batched.is_none());
    let ctrl0 = r0.control.as_ref().expect("control emitted");
    assert!((0.0..=1.0).contains(&ctrl0.aim_x) && (0.0..=1.0).contains(&ctrl0.aim_y));

    // Hybrid dual-rate mode (stride = 3): tick 0 refreshes System-2 prior, ticks 1..2 reuse prior on Reflex.
    let mut hybrid_sess = LiveSession::new(
        model,
        Some(ac),
        None,
        LiveSessionOptions {
            default_mode: LiveMode::Hybrid,
            reflex_stride: 3,
            no_imagined_rgb: true,
            ..LiveSessionOptions::default()
        },
    )
    .unwrap();
    for i in 0..4usize {
        let (resp, _) = hybrid_sess
            .infer_frame(
                synthetic_live_frame(64, 64, i),
                LiveInferParams { obs_action: (i % NUM_ACTIONS) as u32, ..LiveInferParams::default() },
            )
            .unwrap();
        assert_eq!(resp.mode, "hybrid");
        assert!(resp.control.is_some());
        if i == 1 || i == 2 {
            assert!(resp.used_prior, "hybrid reflex tick {i} must fuse cached System-2 FuturePyramid prior");
        }
    }
    assert!(hybrid_sess.batched.is_none());

    // FLAG_REFLEX_ONLY on FLV1 request overrides default mode dynamically.
    let mut req_bytes = Vec::new();
    let f = synthetic_live_frame(64, 64, 7);
    write_request(
        &mut req_bytes,
        &LiveRequest {
            cmd: LiveCommand::Infer,
            flags: FLAG_REFLEX_ONLY,
            horizon: 0,
            sample_steps: 0,
            width: 64,
            height: 64,
            hp_pct: 0.70,
            mana_pct: 0.60,
            obs_action: 1,
            obs_flow: 0.2,
            rgb_payload: f.data,
        },
    )
    .unwrap();
    let mut resp_bytes = Vec::new();
    let n = serve_stdin_rpc(&mut hybrid_sess, &mut Cursor::new(req_bytes), &mut resp_bytes).unwrap();
    assert_eq!(n, 1);
    let mut rcur = Cursor::new(resp_bytes);
    let _ready = read_response(&mut rcur).unwrap();
    let r_inf = read_response(&mut rcur).unwrap();
    let tick_json: LiveTickResponse = serde_json::from_slice(&r_inf.json_bytes).unwrap();
    assert_eq!(tick_json.mode, "reflex");
    assert!(tick_json.control.is_some());
}

#[test]
fn live_session_reflex_to_mpc_preserves_ring_and_resyncs_temporal_engine() {
    let action_cfg = WorldActionConfig::from_action_space(&action_space()).unwrap();
    let mcfg = OmniModelConfig::new(OmniScale::TinyTest, [64, 64], NUM_CLASSES, 2, action_cfg)
        .with_class_names(CLASS_NAMES.iter().map(|s| (*s).to_string()).collect())
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(51)).unwrap();
    let ac = OmniActorCritic::new(
        OmniActorCriticConfig::sota_for_model(&mcfg).with_hidden_dim(32).with_num_critics(2),
        &mut Rng::seed(52),
    )
    .unwrap();

    // Start in Reflex mode for 2 ticks (accumulates 2 real frames + 1 action in ring), then switch to MPC.
    let mut sess = LiveSession::new(
        model,
        Some(ac),
        None,
        LiveSessionOptions {
            default_mode: LiveMode::Mpc,
            default_horizon: 1,
            default_sample_steps: 1,
            no_imagined_rgb: true,
            ..LiveSessionOptions::default()
        },
    )
    .unwrap();
    let (r0, _) = sess
        .infer_frame(
            synthetic_live_frame(64, 64, 0),
            LiveInferParams { reflex_only: true, obs_action: 0, ..LiveInferParams::default() },
        )
        .unwrap();
    assert_eq!(r0.mode, "reflex");
    assert!(!sess.td_bootstrapped && !sess.td_in_sync);
    assert_eq!(sess.frame_ring.len(), 1);

    let (r1, _) = sess
        .infer_frame(
            synthetic_live_frame(64, 64, 1),
            LiveInferParams { reflex_only: true, obs_action: 3, ..LiveInferParams::default() },
        )
        .unwrap();
    assert_eq!(r1.mode, "reflex");
    assert_eq!(sess.frame_ring.len(), 2);
    assert_eq!(sess.act_ring.len(), 1);

    // Tick 2 switches to MPC: must preserve prior context ring (len 2) and resync TemporalDetectEngine!
    let (r2, _) = sess
        .infer_frame(
            synthetic_live_frame(64, 64, 2),
            LiveInferParams { obs_action: 5, ..LiveInferParams::default() },
        )
        .unwrap();
    assert_eq!(r2.mode, "mpc");
    assert!(sess.td_bootstrapped && sess.td_in_sync);
    assert_eq!(sess.frame_ring.len(), 2, "switching from reflex to MPC must preserve rolling context ring");
    assert_eq!(sess.act_ring.len(), 1);
    assert_eq!(sess.td.rollout_state().step, 2, "TemporalDetectEngine must replay ring frames causally");
    let mpc_n3 = sess.reflex.prev_n3().expect("MPC tick must sync reflex prev_n3").clone();
    assert_eq!(
        mpc_n3.id(),
        sess.td.latest_prev_n3().expect("td latest prev_n3").id(),
        "MPC -> Reflex handoff must seed reflex prev_n3 from the MPC frame"
    );

    // Tick 3 switches back to Reflex: runs cleanly with freshly synced prev_n3.
    let (r3, _) = sess
        .infer_frame(
            synthetic_live_frame(64, 64, 3),
            LiveInferParams { reflex_only: true, obs_action: 1, ..LiveInferParams::default() },
        )
        .unwrap();
    assert_eq!(r3.mode, "reflex");
}

#[test]
fn live_session_hybrid_strided_refresh_keeps_td_out_of_sync_for_contiguous_handoff() {
    let action_cfg = WorldActionConfig::from_action_space(&action_space()).unwrap();
    let mcfg = OmniModelConfig::new(OmniScale::TinyTest, [64, 64], NUM_CLASSES, 3, action_cfg)
        .with_class_names(CLASS_NAMES.iter().map(|s| (*s).to_string()).collect())
        .with_memory_channels(8)
        .with_object_prior(true)
        .with_predictive_fusion(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(71)).unwrap();
    let ac = OmniActorCritic::new(
        OmniActorCriticConfig::sota_for_model(&mcfg).with_hidden_dim(32).with_num_critics(2),
        &mut Rng::seed(72),
    )
    .unwrap();
    let mut sess = LiveSession::new(
        model,
        Some(ac),
        None,
        LiveSessionOptions {
            default_mode: LiveMode::Hybrid,
            reflex_stride: 3,
            no_imagined_rgb: true,
            ..LiveSessionOptions::default()
        },
    )
    .unwrap();
    // Tick 0 (System-2), Tick 1 (Reflex), Tick 2 (Reflex), Tick 3 (Strided System-2 refresh).
    for i in 0..=3usize {
        let _ = sess
            .infer_frame(
                synthetic_live_frame(64, 64, i),
                LiveInferParams { obs_action: (i % NUM_ACTIONS) as u32, ..LiveInferParams::default() },
            )
            .unwrap();
    }
    assert!(
        !sess.td_in_sync,
        "strided Hybrid refresh skips intervening frames so td_in_sync must remain false for contiguous handoffs"
    );
}

#[test]
fn live_session_hybrid_preserves_prev_n3_when_object_prior_disabled_and_rejects_continuous_ac() {
    let action_cfg = WorldActionConfig::from_action_space(&action_space()).unwrap();
    let mcfg = OmniModelConfig::new(OmniScale::TinyTest, [64, 64], NUM_CLASSES, 2, action_cfg)
        .with_class_names(CLASS_NAMES.iter().map(|s| (*s).to_string()).collect())
        .with_memory_channels(8)
        .with_object_prior(false)
        .with_predictive_fusion(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(61)).unwrap();
    let ac = OmniActorCritic::new(
        OmniActorCriticConfig::sota_for_model(&mcfg).with_hidden_dim(32).with_num_critics(2),
        &mut Rng::seed(62),
    )
    .unwrap();

    let mut hybrid = LiveSession::new(
        model.clone_weights().unwrap(),
        Some(ac),
        None,
        LiveSessionOptions {
            default_mode: LiveMode::Hybrid,
            reflex_stride: 3,
            no_imagined_rgb: true,
            ..LiveSessionOptions::default()
        },
    )
    .unwrap();
    // Tick 0 is Hybrid System-2 refresh on a model with `object_prior = false`: prev_n3 must still be seeded!
    let _ = hybrid.infer_frame(synthetic_live_frame(64, 64, 0), LiveInferParams::default()).unwrap();
    assert!(
        hybrid.reflex.prev_n3().is_some(),
        "Hybrid refresh with object_prior=false must seed reflex prev_n3 for next tick delta_n3"
    );
    // Ticks 1..3 run cleanly (including tick 3 strided refresh without stale action mismatch).
    for i in 1..=3usize {
        let (resp, _) = hybrid
            .infer_frame(
                synthetic_live_frame(64, 64, i),
                LiveInferParams { obs_action: (i % NUM_ACTIONS) as u32, ..LiveInferParams::default() },
            )
            .unwrap();
        assert_eq!(resp.mode, "hybrid");
        assert!(hybrid.reflex.prev_n3().is_some());
    }

    // 8-D Continuous OmniActorCritic must be rejected cleanly by LiveSession (never treated as 8 discrete scores).
    let mut cont_ac_cfg = OmniActorCriticConfig::for_model(&mcfg).with_hidden_dim(32).with_num_critics(2);
    cont_ac_cfg.action = WorldActionConfig::Continuous { dim: NUM_ACTIONS };
    cont_ac_cfg.use_q_critic = false;
    let cont_ac = OmniActorCritic::new(cont_ac_cfg, &mut Rng::seed(63)).unwrap();
    assert!(
        LiveSession::new(
            model,
            Some(cont_ac),
            None,
            LiveSessionOptions { default_mode: LiveMode::Reflex, ..LiveSessionOptions::default() },
        )
        .is_err(),
        "LiveSession must reject continuous OmniActorCritic policies"
    );
}
