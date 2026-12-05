//! Unit tests for `folo_api::world`: serde round-trips for every type, `WorldEvent::from_sse`,
//! `WorldArch::Unknown` forward-compat, error-code invariants and JSON Schema generation.

use serde::{Serialize, de::DeserializeOwned};
use serde_json::json;

use super::*;
use crate::{LogLevel, LogLine, ModelPrecision, Optimizer, RunStatus, Split, StatusEvent, codes};

fn round_trip<T>(value: &T) -> T
where
    T: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug,
{
    let text = serde_json::to_string(value).unwrap();
    let back: T = serde_json::from_str(&text).unwrap();
    assert_eq!(&back, value, "round-trip mismatch for {text}");
    back
}

fn discrete_space() -> WorldActionSpace {
    WorldActionSpace::Discrete { names: vec!["noop".into(), "up".into(), "down".into()] }
}

fn continuous_space() -> WorldActionSpace {
    WorldActionSpace::Continuous {
        dim: 2,
        names: vec!["steer".into(), "throttle".into()],
        low: vec![-1.0, 0.0],
        high: vec![1.0, 1.0],
    }
}

#[test]
fn feature_constants_and_world_arch_forward_compat() {
    assert_eq!(FEATURE_WORLD_MODELS, "world_models");
    assert_eq!(FEATURE_WORLD_WASM, "world_wasm");

    assert_eq!(WorldArch::ALL, [WorldArch::FoloWorldN, WorldArch::FoloWorldS, WorldArch::FoloWorldM]);
    for arch in WorldArch::ALL {
        let s = arch.as_str();
        assert_eq!(WorldArch::parse(s), Some(arch));
        assert_eq!(serde_json::to_value(arch).unwrap(), json!(s));
        assert_eq!(serde_json::from_value::<WorldArch>(json!(s)).unwrap(), arch);
    }
    assert_eq!(WorldArch::parse("folo-world-xl"), None);
    let unknown: WorldArch = serde_json::from_value(json!("folo-world-xl")).unwrap();
    assert_eq!(unknown, WorldArch::Unknown);
    assert_eq!(unknown.as_str(), "unknown");
    assert_eq!(serde_json::to_value(unknown).unwrap(), json!("unknown"));

    let cfg: WorldTrainConfig =
        serde_json::from_value(json!({"dataset_id": "wds_1", "arch": "folo-world-xl"})).unwrap();
    assert_eq!(cfg.arch, WorldArch::Unknown);
}

#[test]
fn envs_and_action_types_round_trip() {
    round_trip(&discrete_space());
    round_trip(&continuous_space());

    // Continuous action space omitting optional `names`.
    let no_names: WorldActionSpace =
        serde_json::from_str(r#"{"kind":"continuous","dim":1,"low":[-1.0],"high":[1.0]}"#).unwrap();
    assert_eq!(
        no_names,
        WorldActionSpace::Continuous { dim: 1, names: vec![], low: vec![-1.0], high: vec![1.0] }
    );

    let act_d = WorldAction::Discrete(2);
    assert_eq!(serde_json::to_string(&act_d).unwrap(), "2");
    round_trip(&act_d);

    // Integral JSON number spellings and u32 bounds accepted; out-of-range/non-integral rejected.
    assert_eq!(serde_json::from_str::<WorldAction>("0").unwrap(), WorldAction::Discrete(0));
    assert_eq!(serde_json::from_str::<WorldAction>("2.0").unwrap(), WorldAction::Discrete(2));
    assert_eq!(serde_json::from_str::<WorldAction>("2e0").unwrap(), WorldAction::Discrete(2));
    assert_eq!(serde_json::from_str::<WorldAction>("4294967295").unwrap(), WorldAction::Discrete(u32::MAX));
    assert!(serde_json::from_str::<WorldAction>("4294967296").is_err());
    assert!(serde_json::from_str::<WorldAction>("2.5").is_err());
    assert!(serde_json::from_str::<WorldAction>("-1").is_err());
    assert!(serde_json::from_str::<WorldAction>(r#""up""#).is_err());

    let act_c = WorldAction::Continuous(vec![0.25, -0.5]);
    assert_eq!(serde_json::to_string(&act_c).unwrap(), "[0.25,-0.5]");
    round_trip(&act_c);
    // Reject values that overflow f32 to ±inf.
    assert!(serde_json::from_str::<WorldAction>("[1e39]").is_err());
    assert!(serde_json::from_str::<WorldAction>("[-1e39]").is_err());

    let envs = WorldEnvList {
        envs: vec![
            WorldEnvInfo {
                id: "pong".into(),
                name: "Pong".into(),
                description: "2D paddle-and-ball environment.".into(),
                default_resolution: 64,
                fps: 30.0,
                action_space: discrete_space(),
                default_steps: 120,
            },
            WorldEnvInfo {
                id: "orbit".into(),
                name: "Orbit".into(),
                description: "Continuous 2D thruster control.".into(),
                default_resolution: 64,
                fps: 20.0,
                action_space: continuous_space(),
                default_steps: 100,
            },
        ],
    };
    round_trip(&envs);
}

#[test]
fn dataset_types_round_trip_and_defaults() {
    for f in WorldDatasetFormat::ALL {
        assert_eq!(WorldDatasetFormat::parse(f.as_str()), Some(f));
        round_trip(&f);
    }

    let reg: RegisterWorldDataset = serde_json::from_str(r#"{"path":"/data/pong"}"#).unwrap();
    assert_eq!((reg.name.as_deref(), reg.format), (None, WorldDatasetFormat::Auto));
    round_trip(&reg);

    let synth: SyntheticWorldDataset = serde_json::from_str(r#"{"name":"pong-100","env":"pong"}"#).unwrap();
    assert_eq!((synth.episodes, synth.steps, synth.resolution, synth.seed), (100, 64, 64, 0));
    assert!((synth.val_fraction - 0.2).abs() < 1e-6);
    round_trip(&synth);

    let stats = WorldDatasetStats {
        episodes: 100,
        frames: 6400,
        min_episode_len: 64,
        max_episode_len: 64,
        mean_episode_len: 64.0,
        action_counts: vec![2100, 2150, 2150],
        bytes: 4_194_304,
    };
    let ds = WorldDataset {
        id: "wds_1a2b".into(),
        name: "pong-100".into(),
        path: "/data/pong-100".into(),
        format: WorldDatasetFormat::Packed,
        env: Some("pong".into()),
        resolution: 64,
        fps: 30.0,
        action_space: discrete_space(),
        episodes: 100,
        frames: 6400,
        splits: WorldSplits { train: 80, val: 20, test: 0 },
        has_rewards: true,
        has_dones: true,
        created: "2026-12-01T00:00:00Z".into(),
        stats: Some(stats),
    };
    round_trip(&WorldDatasetList { datasets: vec![ds] });

    let page = WorldEpisodePage {
        total: 1,
        episodes: vec![WorldEpisodeSummary {
            id: "ep_0001".into(),
            split: Split::Train,
            frames: 64,
            total_reward: Some(3.0),
            terminated: true,
            thumb_url: Some("/api/world/datasets/wds_1a2b/episodes/ep_0001/frames/0".into()),
        }],
    };
    round_trip(&page);

    let detail = WorldEpisodeDetail {
        id: "ep_0001".into(),
        dataset_id: "wds_1a2b".into(),
        split: Split::Train,
        frames: 3,
        resolution: 64,
        actions: vec![WorldAction::Discrete(1), WorldAction::Discrete(2)],
        rewards: Some(vec![0.0, 1.0]),
        dones: Some(vec![false, true]),
        frame_urls: vec![
            "/api/world/datasets/wds_1a2b/episodes/ep_0001/frames/0".into(),
            "/api/world/datasets/wds_1a2b/episodes/ep_0001/frames/1".into(),
            "/api/world/datasets/wds_1a2b/episodes/ep_0001/frames/2".into(),
        ],
    };
    round_trip(&detail);
}

#[test]
fn run_types_round_trip_and_defaults() {
    for s in WorldOdeSolver::ALL {
        assert_eq!(WorldOdeSolver::parse(s.as_str()), Some(s));
        round_trip(&s);
    }

    let cfg: WorldTrainConfig = serde_json::from_str(r#"{"dataset_id":"wds_1"}"#).unwrap();
    assert_eq!(
        (
            cfg.arch,
            cfg.epochs,
            cfg.batch,
            cfg.imgsz,
            cfg.context_frames,
            cfg.rollout_horizon,
            cfg.denoise_steps,
            cfg.solver,
        ),
        (WorldArch::FoloWorldN, 50, 16, 64, 4, 8, 4, WorldOdeSolver::Euler)
    );
    assert_eq!(
        (cfg.optimizer, cfg.device.as_str(), cfg.amp, cfg.seed, cfg.predict_reward, cfg.predict_done),
        (Optimizer::Auto, "auto", false, 0, false, false)
    );
    assert_eq!(
        (
            cfg.width,
            cfg.height,
            cfg.resolved_size(),
            cfg.memory_channels,
            cfg.bptt_steps,
            cfg.self_forcing_prob,
            cfg.terminal_oversample,
            cfg.cache_ram,
            cfg.flip_augment,
            cfg.vae_id.as_deref(),
            cfg.compute.as_ref(),
        ),
        (None, None, [64, 64], 0, 1, None, None, false, false, None, None)
    );
    assert!((cfg.lr0 - 3e-4).abs() < 1e-7);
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
        assert!(!default_json.contains(omitted), "default config should omit {omitted}: {default_json}");
    }
    round_trip(&cfg);

    let rich_cfg: WorldTrainConfig = serde_json::from_value(json!({
        "dataset_id": "wds_1",
        "width": 96,
        "height": 64,
        "memory_channels": 16,
        "bptt_steps": 4,
        "self_forcing_prob": 0.25,
        "terminal_oversample": 4,
        "cache_ram": true,
        "flip_augment": true,
        "vae_id": "wvae_1",
        "compute": { "connection_id": "cc_1", "offer_id": "gpu@runpod" }
    }))
    .unwrap();
    assert_eq!(rich_cfg.resolved_size(), [96, 64]);
    assert_eq!(rich_cfg.memory_channels, 16);
    assert_eq!(rich_cfg.bptt_steps, 4);
    assert!(rich_cfg.cache_ram && rich_cfg.flip_augment);
    assert_eq!(rich_cfg.vae_id.as_deref(), Some("wvae_1"));
    assert_eq!(rich_cfg.compute.as_ref().map(|c| c.offer_id.as_str()), Some("gpu@runpod"));
    round_trip(&rich_cfg);

    let run = WorldRun {
        id: "wrun_7d1e".into(),
        name: "pong-n".into(),
        status: RunStatus::Running,
        config: cfg,
        created: "2026-12-01T00:00:00Z".into(),
        started: Some("2026-12-01T00:00:05Z".into()),
        finished: None,
        epoch: 3,
        epochs: 50,
        step: 150,
        steps_per_epoch: 50,
        eta_s: Some(120.5),
        best: Some(WorldBestEpoch {
            epoch: 2,
            val_psnr_1step: Some(29.4),
            val_ssim_1step: 0.91,
            acs_acc: 0.94,
        }),
        device: "gpu:0".into(),
        model_id: Some("wm_31aa".into()),
        error: None,
        error_code: None,
        queue_position: None,
        dataset_name: Some("pong-100".into()),
        cloud: None,
        has_checkpoint: true,
        has_best: true,
    };
    round_trip(&WorldRunList { runs: vec![run] });
}

#[test]
fn events_metrics_and_sse_round_trip() {
    let loss = WorldLoss { flow: 0.12, reward: 0.01, done: 0.02, total: 0.15 };
    let step = WorldStep {
        epoch: 1,
        step: 10,
        lr: 3e-4,
        loss,
        samples_per_s: 256.0,
        eta_s: 42.0,
        steps_per_epoch: 50,
        epochs: 50,
    };
    let horizon =
        WorldHorizonMetric { horizon: 8, psnr: Some(24.1), ssim: 0.84, mse: 0.0039, delta_l1: 0.04 };
    let epoch = WorldEpoch {
        epoch: 1,
        train_loss: loss,
        val_psnr_1step: Some(28.5),
        val_ssim_1step: 0.90,
        copy_last_delta_psnr: Some(3.2),
        acs_acc: 0.92,
        acs_div: 0.08,
        rollout: vec![horizon],
        duration_s: 14.3,
    };
    let sample = WorldSample {
        epoch: 1,
        sample_id: "ws_1".into(),
        episode_id: "ep_0001".into(),
        start_frame: 4,
        horizon: 8,
        psnr_per_step: vec![Some(29.0), Some(27.5), None],
        filmstrip_url: "/api/world/runs/wrun_7d1e/samples/ws_1.png".into(),
    };
    round_trip(&WorldRunMetrics { steps: vec![step], epochs: vec![epoch.clone()] });
    round_trip(&WorldRunSamples { epoch: 1, samples: vec![sample.clone()] });

    let events = [
        (WorldEvent::Status(StatusEvent::new(RunStatus::Running, None).with_length(50, 50)), "status"),
        (WorldEvent::Step(step), "step"),
        (WorldEvent::Epoch(epoch), "epoch"),
        (WorldEvent::Sample(sample), "sample"),
        (
            WorldEvent::Log(LogLine {
                t: "2026-12-01T00:00:06Z".into(),
                level: LogLevel::Info,
                message: "epoch 1 complete".into(),
            }),
            "log",
        ),
        (
            WorldEvent::Cloud(Box::new(crate::RunCloud {
                connection_id: "cc_1".into(),
                provider: "remote".into(),
                offer: crate::CloudOffer {
                    id: "gpu".into(),
                    gpu: "RTX 4090".into(),
                    gpu_count: 1,
                    vram_bytes: 24 << 30,
                    price_per_hour: Some(0.45),
                    region: None,
                    detail: None,
                    availability: crate::CloudAvailability::High,
                },
                instance_id: None,
                phase: crate::CloudPhase::Training,
                progress: None,
                max_hours: crate::DEFAULT_MAX_HOURS,
                deadline: None,
                cost_usd: None,
                synced: None,
                ended_in: None,
                unanswered_since: None,
            })),
            "cloud",
        ),
    ];
    for (ev, expected_name) in events {
        assert_eq!(ev.name(), expected_name);
        let decoded = WorldEvent::from_sse(ev.name(), &ev.data_json()).unwrap().unwrap();
        assert_eq!(decoded, ev);
    }
    assert!(WorldEvent::from_sse("future_event", "{}").is_none());
    assert!(WorldEvent::from_sse("step", "{").unwrap().is_err());
}

#[test]
fn model_and_export_types_round_trip() {
    for f in WorldExportFormat::ALL {
        assert_eq!(WorldExportFormat::parse(f.as_str()), Some(f));
        round_trip(&f);
    }

    let eval_req: WorldEvalRequest = serde_json::from_str("{}").unwrap();
    assert_eq!(eval_req, WorldEvalRequest::default());
    round_trip(&eval_req);

    let report = WorldEvalReport {
        psnr_1step: Some(30.2),
        ssim_1step: 0.93,
        copy_last_delta_psnr: Some(4.1),
        acs_acc: 0.96,
        acs_div: 0.09,
        rollout: vec![
            WorldHorizonMetric { horizon: 1, psnr: Some(30.2), ssim: 0.93, mse: 0.00095, delta_l1: 0.03 },
            WorldHorizonMetric { horizon: 8, psnr: Some(25.0), ssim: 0.85, mse: 0.0031, delta_l1: 0.05 },
        ],
        step_ms: 8.5,
        fps: 117.6,
        reward_mae: Some(0.04),
        done_f1: Some(0.95),
    };
    round_trip(&report);

    let model = WorldModel {
        id: "wm_31aa".into(),
        name: "pong-n".into(),
        arch: WorldArch::FoloWorldN,
        imgsz: 64,
        context_frames: 4,
        denoise_steps: 4,
        solver: WorldOdeSolver::Midpoint,
        action_space: discrete_space(),
        predict_reward: true,
        predict_done: true,
        params: 3_200_000,
        bytes: 6_500_000,
        created: "2026-12-01T00:05:00Z".into(),
        run_id: Some("wrun_7d1e".into()),
        dataset_id: Some("wds_1a2b".into()),
        eval: Some(report),
        precision: Some(ModelPrecision::F16),
        path: Some("/data/world/models/wm_31aa.folo".into()),
        width: Some(96),
        height: Some(64),
        memory_channels: 16,
        latent_space: false,
    };
    round_trip(&WorldModelList { models: vec![model] });

    let spec: WorldExportSpec = serde_json::from_str("{}").unwrap();
    assert_eq!(spec, WorldExportSpec { format: WorldExportFormat::FoloF16, dynamic: false });
    round_trip(&spec);
    round_trip(&WorldExportResult {
        path: "/data/world/exports/pong-n.onnx".into(),
        bytes: 12_345,
        format: WorldExportFormat::Onnx,
    });
}

#[test]
fn session_types_round_trip_and_defaults() {
    for f in WorldStepFormat::ALL {
        assert_eq!(WorldStepFormat::parse(f.as_str()), Some(f));
        round_trip(&f);
    }

    let inits = [
        WorldSessionInit::EnvSeed { env: "pong".into(), seed: 42 },
        WorldSessionInit::DatasetFrame {
            dataset_id: "wds_1a2b".into(),
            episode_id: "ep_0001".into(),
            frame: 4,
        },
        WorldSessionInit::FrameBase64 { png_base64: "iVBORw0KGgo=".into() },
    ];
    for init in &inits {
        round_trip(init);
    }

    let create: CreateWorldSession =
        serde_json::from_value(json!({"model_id": "wm_31aa", "init": {"kind": "env_seed", "env": "pong"}}))
            .unwrap();
    assert_eq!(create.format, WorldStepFormat::Url);
    assert_eq!(create.seed, 0);
    assert_eq!((create.run_id.as_deref(), create.checkpoint.as_deref()), (None, None));
    round_trip(&create);

    let from_run: CreateWorldSession = serde_json::from_value(json!({
        "run_id": "wrun_7d1e",
        "checkpoint": "last",
        "init": {"kind": "env_seed", "env": "pong"}
    }))
    .unwrap();
    assert_eq!(
        (from_run.model_id.as_str(), from_run.run_id.as_deref(), from_run.checkpoint.as_deref()),
        ("", Some("wrun_7d1e"), Some("last"))
    );
    round_trip(&from_run);

    let frame = WorldStepFrame {
        index: 0,
        width: 64,
        height: 64,
        url: Some("/api/world/sessions/ws_9b1c/frames/0".into()),
        png_base64: None,
    };
    let session = WorldSession {
        id: "ws_9b1c".into(),
        model_id: "wm_31aa".into(),
        arch: WorldArch::FoloWorldN,
        resolution: 64,
        action_space: discrete_space(),
        denoise_steps: 4,
        solver: WorldOdeSolver::Heun,
        step: 0,
        created: "2026-12-01T00:10:00Z".into(),
        frame: frame.clone(),
        width: Some(96),
        height: Some(64),
        memory_channels: 16,
        latent_space: false,
    };
    round_trip(&session);

    let step_req: WorldStepRequest = serde_json::from_str(r#"{"action":1}"#).unwrap();
    assert_eq!((step_req.steps, step_req.format), (1, WorldStepFormat::Url));
    round_trip(&step_req);

    round_trip(&WorldStepResponse {
        session_id: "ws_9b1c".into(),
        step: 1,
        frame: WorldStepFrame { index: 1, ..frame.clone() },
        reward: Some(0.5),
        done: Some(false),
        latency_ms: 9.2,
    });

    let reset: WorldResetRequest = serde_json::from_str("{}").unwrap();
    assert_eq!(reset, WorldResetRequest::default());
    round_trip(&reset);

    let rollout_req = WorldRolloutRequest {
        branches: vec![
            vec![WorldAction::Discrete(1), WorldAction::Discrete(1)],
            vec![WorldAction::Discrete(2), WorldAction::Discrete(2)],
        ],
        denoise_steps: Some(4),
        solver: Some(WorldOdeSolver::Euler),
        seed: Some(7),
        format: WorldStepFormat::Base64,
    };
    round_trip(&rollout_req);

    let rollout_resp = WorldRolloutResponse {
        session_id: "ws_9b1c".into(),
        start_step: 1,
        branches: vec![WorldRolloutBranch {
            index: 0,
            frames: vec![WorldStepFrame {
                index: 2,
                width: 64,
                height: 64,
                url: None,
                png_base64: Some("iVBORw0KGgo=".into()),
            }],
            rewards: Some(vec![0.0]),
            dones: Some(vec![false]),
        }],
        latency_ms: 18.4,
    };
    round_trip(&rollout_resp);
}

#[test]
fn world_error_codes_match_invariants() {
    let expected = [
        ("invalid_action", 400, 2),
        ("world_env_not_found", 404, 3),
        ("world_dataset_not_found", 404, 3),
        ("world_episode_not_found", 404, 3),
        ("world_run_not_found", 404, 3),
        ("world_model_not_found", 404, 3),
        ("world_session_not_found", 404, 3),
        ("world_run_active", 409, 1),
        ("world_run_not_active", 409, 1),
        ("world_session_limit", 409, 1),
    ];
    for (code, status, exit) in expected {
        let entry = codes::find(code).unwrap_or_else(|| panic!("missing error code `{code}`"));
        assert_eq!((entry.status, entry.exit), (status, exit), "{code}");
        assert_eq!(codes::exit_code(code), exit, "{code}");
    }
}

#[test]
fn static_clip_zero_mse_and_non_finite_psnr_round_trip() {
    let loss = WorldLoss { flow: 0.0, reward: 0.0, done: 0.0, total: 0.0 };
    let epoch = WorldEpoch {
        epoch: 1,
        train_loss: loss,
        val_psnr_1step: Some(f32::INFINITY),
        val_ssim_1step: 1.0,
        copy_last_delta_psnr: Some(f32::NEG_INFINITY),
        acs_acc: 0.5,
        acs_div: 0.0,
        rollout: vec![WorldHorizonMetric {
            horizon: 1,
            psnr: Some(f32::NAN),
            ssim: 1.0,
            mse: 0.0,
            delta_l1: 0.0,
        }],
        duration_s: 1.2,
    };
    let ev = WorldEvent::Epoch(epoch);
    let json_text = ev.data_json();
    let decoded = WorldEvent::from_sse(ev.name(), &json_text).unwrap().unwrap();
    let WorldEvent::Epoch(back) = decoded else { panic!("expected Epoch") };
    assert_eq!(back.val_psnr_1step, None);
    assert_eq!(back.copy_last_delta_psnr, None);
    assert_eq!(back.rollout[0].psnr, None);

    let sample = WorldSample {
        epoch: 1,
        sample_id: "ws_static".into(),
        episode_id: "ep_0".into(),
        start_frame: 0,
        horizon: 2,
        psnr_per_step: vec![Some(f32::INFINITY), Some(31.5)],
        filmstrip_url: "/api/world/runs/wrun_1/samples/ws_static.png".into(),
    };
    let sev = WorldEvent::Sample(sample);
    let WorldEvent::Sample(sback) = WorldEvent::from_sse(sev.name(), &sev.data_json()).unwrap().unwrap()
    else {
        panic!("expected Sample");
    };
    assert_eq!(sback.psnr_per_step, vec![None, Some(31.5)]);

    let report = WorldEvalReport {
        psnr_1step: Some(f32::INFINITY),
        ssim_1step: 1.0,
        copy_last_delta_psnr: Some(f32::NEG_INFINITY),
        acs_acc: 0.5,
        acs_div: 0.0,
        rollout: vec![WorldHorizonMetric {
            horizon: 1,
            psnr: Some(f32::INFINITY),
            ssim: 1.0,
            mse: 0.0,
            delta_l1: 0.0,
        }],
        step_ms: 4.0,
        fps: 250.0,
        reward_mae: None,
        done_f1: None,
    };
    let rep_json = serde_json::to_string(&report).unwrap();
    let rep_back: WorldEvalReport = serde_json::from_str(&rep_json).unwrap();
    assert_eq!(rep_back.psnr_1step, None);
    assert_eq!(rep_back.copy_last_delta_psnr, None);
    assert_eq!(rep_back.rollout[0].psnr, None);
}

#[test]
fn forward_compat_unknown_variants_and_minimal_defaults() {
    let models: WorldModelList = serde_json::from_value(json!({
        "models": [{
            "id": "wm_future",
            "name": "future-model",
            "arch": "folo-world-xxl",
            "imgsz": 128,
            "context_frames": 4,
            "denoise_steps": 4,
            "solver": "rk4",
            "action_space": {"kind": "hybrid", "extra": [1, 2]},
            "params": 1000,
            "bytes": 2000,
            "created": "2026-12-01T00:00:00Z",
            "run_id": null,
            "precision": "bf16"
        }]
    }))
    .unwrap();
    let m = &models.models[0];
    assert_eq!(m.arch, WorldArch::Unknown);
    assert_eq!(m.solver, WorldOdeSolver::Unknown);
    assert_eq!(m.action_space, WorldActionSpace::Unknown);
    assert_eq!(m.precision, None);
    assert!(!m.predict_reward && !m.predict_done);

    let datasets: WorldDatasetList = serde_json::from_value(json!({
        "datasets": [{
            "id": "wds_future",
            "name": "future-ds",
            "path": "/data/future",
            "format": "shards",
            "resolution": 64,
            "action_space": {"kind": "hybrid"},
            "episodes": 10,
            "frames": 640,
            "splits": {"train": 8, "val": 2, "test": 0},
            "created": "2026-12-01T00:00:00Z"
        }]
    }))
    .unwrap();
    let d = &datasets.datasets[0];
    assert_eq!(d.format, WorldDatasetFormat::Unknown);
    assert_eq!(d.action_space, WorldActionSpace::Unknown);
    assert_eq!(d.fps, 0.0);
    assert!(!d.has_rewards && !d.has_dones);

    let df_init: WorldSessionInit =
        serde_json::from_str(r#"{"kind":"dataset_frame","dataset_id":"wds_1","episode_id":"ep_0"}"#).unwrap();
    assert_eq!(
        df_init,
        WorldSessionInit::DatasetFrame { dataset_id: "wds_1".into(), episode_id: "ep_0".into(), frame: 0 }
    );

    let step: WorldStep = serde_json::from_value(json!({
        "epoch": 1,
        "step": 1,
        "lr": 1e-4,
        "loss": {"flow": 0.5, "total": 0.5},
        "samples_per_s": 100.0,
        "eta_s": 10.0
    }))
    .unwrap();
    assert_eq!((step.loss.reward, step.loss.done, step.steps_per_epoch, step.epochs), (0.0, 0.0, 0, 0));
}

#[cfg(feature = "schema")]
#[test]
fn world_schemas_generate_and_leave_unknown_out() {
    for (name, schema) in [
        ("WorldArch", serde_json::to_value(schemars::schema_for!(WorldArch)).unwrap().to_string()),
        ("WorldOdeSolver", serde_json::to_value(schemars::schema_for!(WorldOdeSolver)).unwrap().to_string()),
        (
            "WorldDatasetFormat",
            serde_json::to_value(schemars::schema_for!(WorldDatasetFormat)).unwrap().to_string(),
        ),
        (
            "WorldActionSpace",
            serde_json::to_value(schemars::schema_for!(WorldActionSpace)).unwrap().to_string(),
        ),
        (
            "WorldTrainConfig",
            serde_json::to_value(schemars::schema_for!(WorldTrainConfig)).unwrap().to_string(),
        ),
    ] {
        assert!(
            !schema.to_ascii_lowercase().contains("\"unknown\""),
            "{name} schema leaked unknown variant: {schema}"
        );
    }

    let action_schema = serde_json::to_value(schemars::schema_for!(WorldAction)).unwrap().to_string();
    assert!(action_schema.contains("4294967295"), "WorldAction schema missing u32 maximum: {action_schema}");

    let splits_schema = serde_json::to_value(schemars::schema_for!(WorldSplits)).unwrap().to_string();
    assert!(
        splits_schema.contains("Training episodes") && !splits_schema.contains("Training images"),
        "WorldSplits schema should describe episodes, not images: {splits_schema}"
    );

    let _ = [
        serde_json::to_value(schemars::schema_for!(WorldEnvList)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldActionSpace)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldAction)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldDataset)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldDatasetList)).unwrap(),
        serde_json::to_value(schemars::schema_for!(RegisterWorldDataset)).unwrap(),
        serde_json::to_value(schemars::schema_for!(SyntheticWorldDataset)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldEpisodePage)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldEpisodeDetail)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldTrainConfig)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldRun)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldRunList)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldRunMetrics)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldRunSamples)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldModel)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldModelList)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldEvalRequest)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldEvalReport)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldExportSpec)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldExportResult)).unwrap(),
        serde_json::to_value(schemars::schema_for!(CreateWorldSession)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldSession)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldStepRequest)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldStepResponse)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldResetRequest)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldRolloutRequest)).unwrap(),
        serde_json::to_value(schemars::schema_for!(WorldRolloutResponse)).unwrap(),
    ];
}
