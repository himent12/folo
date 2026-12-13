//! Unit tests for `folo_api::world`: custom serde, defaults, `WorldEvent::from_sse`,
//! forward-compat `Unknown` variants, error-code invariants, and JSON Schema generation.

use serde_json::json;

use super::*;
use crate::{Optimizer, codes};

#[test]
fn features_enums_and_forward_compat() {
    assert_eq!((FEATURE_WORLD_MODELS, FEATURE_WORLD_WASM), ("world_models", "world_wasm"));
    assert_eq!(FEATURE_WORLD_RL, "world_rl");
    assert_eq!(serde_json::from_str::<WorldRlPhase>(r#""future_stage""#).unwrap(), WorldRlPhase::Unknown);
    assert!(
        serde_json::from_value::<WorldRlConfig>(json!({
            "environment":"arena", "seed":4, "iterations":1, "weights":"unused"
        }))
        .is_err()
    );
    for game in WorldRlEnvironment::ALL {
        assert_eq!(WorldRlEnvironment::parse(game.as_str()), Some(game));
        assert_eq!(serde_json::to_value(game).unwrap(), json!(game.as_str()));
    }
    for arch in WorldArch::ALL {
        assert_eq!(WorldArch::parse(arch.as_str()), Some(arch));
        assert_eq!(serde_json::to_value(arch).unwrap(), json!(arch.as_str()));
    }
    assert_eq!(serde_json::from_value::<WorldArch>(json!("folo-world-xl")).unwrap(), WorldArch::Unknown);
    assert_eq!(WorldArch::Unknown.as_str(), "unknown");
    assert_eq!(serde_json::from_value::<WorldOdeSolver>(json!("rk4")).unwrap(), WorldOdeSolver::Unknown);
    assert_eq!(
        serde_json::from_value::<WorldDatasetFormat>(json!("shards")).unwrap(),
        WorldDatasetFormat::Unknown
    );
    assert_eq!(
        serde_json::from_value::<WorldActionSpace>(json!({"kind": "hybrid"})).unwrap(),
        WorldActionSpace::Unknown
    );

    let models: WorldModelList = serde_json::from_value(json!({"models": [{
        "id": "wm_f", "name": "f", "arch": "folo-world-xxl", "imgsz": 128, "context_frames": 4,
        "denoise_steps": 4, "solver": "rk4", "action_space": {"kind": "hybrid"},
        "params": 1, "bytes": 2, "created": "2026-12-01T00:00:00Z", "run_id": null, "precision": "bf16"
    }]}))
    .unwrap();
    let m = &models.models[0];
    assert_eq!((m.arch, m.solver, m.precision), (WorldArch::Unknown, WorldOdeSolver::Unknown, None));
}

#[test]
fn world_action_and_train_config_custom_serde() {
    assert_eq!(serde_json::to_string(&WorldAction::Discrete(2)).unwrap(), "2");
    for (raw, want) in [("0", 0), ("2.0", 2), ("2e0", 2), ("4294967295", u32::MAX)] {
        assert_eq!(serde_json::from_str::<WorldAction>(raw).unwrap(), WorldAction::Discrete(want));
    }
    for bad in ["4294967296", "2.5", "-1", r#""up""#, "[1e39]", "[-1e39]"] {
        assert!(serde_json::from_str::<WorldAction>(bad).is_err(), "{bad}");
    }
    let act_c = WorldAction::Continuous(vec![0.25, -0.5]);
    assert_eq!(serde_json::to_string(&act_c).unwrap(), "[0.25,-0.5]");
    assert_eq!(serde_json::from_str::<WorldAction>("[0.25,-0.5]").unwrap(), act_c);

    let cfg: WorldTrainConfig = serde_json::from_str(r#"{"dataset_id":"wds_1"}"#).unwrap();
    assert_eq!(
        (cfg.arch, cfg.epochs, cfg.batch, cfg.imgsz, cfg.solver, cfg.optimizer),
        (WorldArch::FoloWorldN, 50, 16, 64, WorldOdeSolver::Euler, Optimizer::Auto)
    );
    assert_eq!((cfg.resolved_size(), cfg.memory_channels, cfg.bptt_steps), ([64, 64], 0, 1));
    let default_json = serde_json::to_string(&cfg).unwrap();
    for omitted in [
        "\"width\"",
        "\"height\"",
        "\"memory_channels\"",
        "\"bptt_steps\"",
        "\"self_forcing_prob\"",
        "\"terminal_oversample\"",
        "\"cache_ram\"",
        "\"flip_augment\"",
        "\"vae_id\"",
        "\"compute\"",
    ] {
        assert!(!default_json.contains(omitted), "should omit {omitted}");
    }
    let rich: WorldTrainConfig = serde_json::from_value(json!({
        "dataset_id": "wds_1", "width": 96, "height": 64, "memory_channels": 16, "bptt_steps": 4,
        "cache_ram": true, "flip_augment": true, "vae_id": "wvae_1",
        "compute": { "connection_id": "cc_1", "offer_id": "gpu@runpod" }
    }))
    .unwrap();
    assert_eq!(
        (rich.resolved_size(), rich.memory_channels, rich.bptt_steps, rich.vae_id.as_deref()),
        ([96, 64], 16, 4, Some("wvae_1"))
    );
}

#[test]
fn sse_events_non_finite_psnr_and_error_codes() {
    for (name, data) in [
        ("status", r#"{"status":"running","error":null,"steps_per_epoch":50,"epochs":50}"#),
        (
            "step",
            r#"{"epoch":1,"step":10,"lr":0.0003,"loss":{"flow":0.12,"total":0.15},"samples_per_s":256.0,"eta_s":42.0}"#,
        ),
        (
            "epoch",
            r#"{"epoch":1,"train_loss":{"flow":0.12,"total":0.15},"val_psnr_1step":28.5,"val_ssim_1step":0.9,"copy_last_delta_psnr":3.2,"acs_acc":0.92,"acs_div":0.08,"rollout":[{"horizon":8,"psnr":24.1,"ssim":0.84,"mse":0.0039,"delta_l1":0.04}],"duration_s":14.3}"#,
        ),
        (
            "sample",
            r#"{"epoch":1,"sample_id":"ws_1","episode_id":"ep_0","start_frame":4,"horizon":8,"psnr_per_step":[29.0,null],"filmstrip_url":"/a.png"}"#,
        ),
        ("log", r#"{"t":"2026-12-01T00:00:06Z","level":"info","message":"done"}"#),
        (
            "cloud",
            r#"{"connection_id":"cc_1","provider":"remote","offer":{"id":"gpu","gpu":"RTX 4090"},"phase":"training","max_hours":12.0}"#,
        ),
    ] {
        let ev = WorldEvent::from_sse(name, data).unwrap().unwrap();
        assert_eq!(ev.name(), name);
        assert_eq!(WorldEvent::from_sse(name, &ev.data_json()).unwrap().unwrap(), ev);
    }
    assert!(WorldEvent::from_sse("future_event", "{}").is_none());
    assert!(WorldEvent::from_sse("step", "{").unwrap().is_err());

    let loss = WorldLoss { flow: 0.0, reward: 0.0, done: 0.0, total: 0.0 };
    let h = |psnr| WorldHorizonMetric { horizon: 1, psnr, ssim: 1.0, mse: 0.0, delta_l1: 0.0 };
    let ev = WorldEvent::Epoch(WorldEpoch {
        epoch: 1,
        train_loss: loss,
        val_psnr_1step: Some(f32::INFINITY),
        val_ssim_1step: 1.0,
        copy_last_delta_psnr: Some(f32::NEG_INFINITY),
        acs_acc: 0.5,
        acs_div: 0.0,
        rollout: vec![h(Some(f32::NAN))],
        duration_s: 1.2,
    });
    let WorldEvent::Epoch(ep) = WorldEvent::from_sse("epoch", &ev.data_json()).unwrap().unwrap() else {
        unreachable!()
    };
    assert_eq!((ep.val_psnr_1step, ep.copy_last_delta_psnr, ep.rollout[0].psnr), (None, None, None));

    let sev = WorldEvent::Sample(WorldSample {
        epoch: 1,
        sample_id: "s".into(),
        episode_id: "e".into(),
        start_frame: 0,
        horizon: 2,
        psnr_per_step: vec![Some(f32::INFINITY), Some(31.5)],
        filmstrip_url: "/s.png".into(),
    });
    let WorldEvent::Sample(sb) = WorldEvent::from_sse("sample", &sev.data_json()).unwrap().unwrap() else {
        unreachable!()
    };
    assert_eq!(sb.psnr_per_step, vec![None, Some(31.5)]);

    let rep = WorldEvalReport {
        psnr_1step: Some(f32::INFINITY),
        ssim_1step: 1.0,
        copy_last_delta_psnr: Some(f32::NEG_INFINITY),
        acs_acc: 0.5,
        acs_div: 0.0,
        rollout: vec![h(Some(f32::INFINITY))],
        step_ms: 4.0,
        fps: 250.0,
        reward_mae: None,
        done_f1: None,
    };
    let rb: WorldEvalReport = serde_json::from_str(&serde_json::to_string(&rep).unwrap()).unwrap();
    assert_eq!((rb.psnr_1step, rb.copy_last_delta_psnr, rb.rollout[0].psnr), (None, None, None));

    for (code, status, exit) in [
        ("invalid_action", 400, 2),
        ("world_env_not_found", 404, 3),
        ("world_dataset_not_found", 404, 3),
        ("world_episode_not_found", 404, 3),
        ("world_run_not_found", 404, 3),
        ("world_model_not_found", 404, 3),
        ("world_session_not_found", 404, 3),
        ("world_rl_not_found", 404, 3),
        ("world_rl_busy", 409, 1),
        ("world_run_active", 409, 1),
        ("world_run_not_active", 409, 1),
        ("world_session_limit", 409, 1),
    ] {
        let entry = codes::find(code).unwrap();
        assert_eq!((entry.status, entry.exit, codes::exit_code(code)), (status, exit, exit), "{code}");
    }
}

#[cfg(feature = "schema")]
#[test]
fn world_schemas_generate_and_leave_unknown_out() {
    macro_rules! s {
        ($t:ty) => {
            serde_json::to_value(schemars::schema_for!($t)).unwrap().to_string()
        };
    }
    for sch in [
        s!(WorldArch),
        s!(WorldOdeSolver),
        s!(WorldDatasetFormat),
        s!(WorldActionSpace),
        s!(WorldTrainConfig),
        s!(WorldRlExperiment),
    ] {
        assert!(!sch.to_ascii_lowercase().contains("\"unknown\""), "leaked unknown: {sch}");
    }
    assert!(s!(WorldAction).contains("4294967295"));
    let splits = s!(WorldSplits);
    assert!(splits.contains("Training episodes") && !splits.contains("Training images"));
    let _ = (
        s!(WorldEnvList),
        s!(WorldDatasetList),
        s!(WorldRunList),
        s!(WorldModelList),
        s!(WorldSession),
        s!(WorldRolloutResponse),
    );
}
