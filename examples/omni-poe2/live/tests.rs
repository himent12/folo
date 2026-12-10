//! CPU unit & end-to-end RPC smoke tests for `omni-poe2 live`.

use std::io::Cursor;

use folo_core::rng::Rng;
use folo_omni::{
    BatchedPriorMode, FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniModelConfig, OmniScale,
};
use folo_world::WorldActionConfig;

use super::bench::synthetic_live_frame;
use super::protocol::{
    FLAG_FAST_ACTOR_ONLY, FLAG_WANT_IMAGINED_RGB, LiveCommand, LiveControlResponse, LiveReadyResponse,
    LiveRequest, LiveTickResponse, read_response, write_request,
};
use super::{LiveInferParams, LiveSession, LiveSessionOptions, parse_live_cli, serve_stdin_rpc};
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
    assert_eq!(resp_fb.chosen_action_id, 7, "critical HP fallback should recommend Life Flask");
}
