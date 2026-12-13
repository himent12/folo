//! Mock world backend parity tests and narrow-width unclipped layout assertions.

use crate::api::mock::MockBackend;
use crate::api::*;
use crate::app::test_helpers::{assert_sprites_unclipped, sprites_in};
use crate::world::{WorldTab, frame_key_from_url};

use super::{open_world, sess_req, step_req};

#[test]
fn mock_world_backend_detail_session_parity_and_checkpoint_contract() {
    let api = MockBackend::new(0, true);
    assert_eq!(api.world_dataset("wds_arena").unwrap().name, "arena-64");
    let first_ep_id = api.world_episodes("wds_arena", None, 0, 10).unwrap().episodes[0].id.clone();
    assert!(api.world_episode("wds_arena", &first_ep_id).unwrap().frames > 0);
    assert!(matches!(
        api.world_episode_frame("wds_arena", &first_ep_id, 0).unwrap(),
        ImageData::Encoded(b) if b.starts_with(b"\x89PNG\r\n\x1a\n")
    ));
    assert_eq!(api.world_run("wrun_a101").unwrap().id, "wrun_a101");
    assert_eq!(api.world_model("wm_breakout").unwrap().id, "wm_breakout");

    let del_sess = api.world_create_session(&sess_req("wm_arena", WorldStepFormat::Url)).unwrap();
    api.world_delete_session(&del_sess.id).unwrap();
    assert!(api.world_session_frame(&del_sess.id, "0").is_err());

    // Format handling (Base64 vs None) and non-mutating overrides / reset semantics.
    let s = api.world_create_session(&sess_req("wm_arena", WorldStepFormat::Base64)).unwrap();
    assert!(
        s.frame.url.is_none() && s.frame.png_base64.as_deref().is_some_and(|b| b.starts_with("iVBORw0KGgo"))
    );

    let step_none = api
        .world_step_session(
            &s.id,
            &step_req(WorldAction::Discrete(1), Some(2), Some(WorldOdeSolver::Heun), WorldStepFormat::None),
        )
        .unwrap();
    assert!(step_none.frame.url.is_none() && step_none.frame.png_base64.is_none());

    let r_ov = api
        .world_reset_session(
            &s.id,
            &WorldResetRequest {
                init: Some(WorldSessionInit::EnvSeed { env: "arena".into(), seed: 99 }),
                seed: Some(99),
                format: WorldStepFormat::Base64,
            },
        )
        .unwrap();
    assert_eq!((r_ov.solver, r_ov.denoise_steps), (WorldOdeSolver::Euler, 4));
    assert_ne!(r_ov.frame.png_base64, s.frame.png_base64);
    let r_def = api
        .world_reset_session(
            &s.id,
            &WorldResetRequest { init: None, seed: None, format: WorldStepFormat::Base64 },
        )
        .unwrap();
    assert_eq!(r_def.frame.png_base64, s.frame.png_base64);

    // Step validation errors.
    for (req, code) in [
        (
            step_req(
                WorldAction::Discrete(99),
                Some(0),
                Some(WorldOdeSolver::Unknown),
                WorldStepFormat::None,
            ),
            "invalid_action",
        ),
        (
            step_req(WorldAction::Discrete(0), None, Some(WorldOdeSolver::Unknown), WorldStepFormat::None),
            "invalid_config",
        ),
        (step_req(WorldAction::Discrete(0), Some(0), None, WorldStepFormat::None), "invalid_config"),
    ] {
        assert_eq!(api.world_step_session(&s.id, &req).unwrap_err().code, code);
    }

    // Rollout cache capacity (2x64 stays cached) and bounds enforcement.
    let rollout = api
        .world_rollout_session(
            &s.id,
            &WorldRolloutRequest {
                branches: vec![vec![WorldAction::Discrete(1); 64], vec![WorldAction::Discrete(2); 64]],
                denoise_steps: None,
                solver: None,
                seed: Some(7),
                format: WorldStepFormat::Url,
            },
        )
        .unwrap();
    for frame in rollout.branches.iter().flat_map(|b| &b.frames) {
        let key = frame_key_from_url(frame.url.as_deref().unwrap()).unwrap();
        assert!(api.world_session_frame(&s.id, &key).is_ok());
    }
    for branches in [vec![vec![WorldAction::Discrete(0); 65]], vec![vec![WorldAction::Discrete(0)]; 17]] {
        let req = WorldRolloutRequest {
            branches,
            denoise_steps: None,
            solver: None,
            seed: None,
            format: WorldStepFormat::None,
        };
        assert_eq!(api.world_rollout_session(&s.id, &req).unwrap_err().code, "invalid_body");
    }

    // Rectangular W×H run -> mid-run checkpoint session + invalid combinations.
    let mut cfg = api.world_run("wrun_a101").unwrap().config;
    (
        cfg.name,
        cfg.imgsz,
        cfg.width,
        cfg.height,
        cfg.memory_channels,
        cfg.bptt_steps,
        cfg.self_forcing_prob,
        cfg.terminal_oversample,
        cfg.cache_ram,
        cfg.vae_id,
    ) = (
        "wide-arena".into(),
        128,
        Some(128),
        Some(72),
        16,
        2,
        Some(0.25),
        Some(2),
        true,
        Some("vae_128".into()),
    );
    let wide_run = api.world_create_run(&cfg).unwrap();
    let ckpt = api
        .world_create_session(&CreateWorldSession {
            run_id: Some(wide_run.id.clone()),
            checkpoint: Some("best".into()),
            denoise_steps: None,
            solver: None,
            ..sess_req("", WorldStepFormat::Url)
        })
        .unwrap();
    assert_eq!(
        (
            ckpt.width,
            ckpt.height,
            ckpt.frame.width,
            ckpt.frame.height,
            ckpt.memory_channels,
            ckpt.latent_space
        ),
        (Some(128), Some(72), 128, 72, 16, true)
    );
    for (mid, ckpt_s, code) in [("wm_arena", None, "invalid_body"), ("", Some("epoch5"), "invalid_config")] {
        let req = CreateWorldSession {
            run_id: Some(wide_run.id.clone()),
            checkpoint: ckpt_s.map(Into::into),
            denoise_steps: None,
            solver: None,
            ..sess_req(mid, WorldStepFormat::None)
        };
        assert_eq!(api.world_create_session(&req).unwrap_err().code, code);
    }
}

#[test]
fn world_models_and_runs_fit_without_clipping_at_1120px_full_sidebar() {
    let mut h = open_world(1120., 800.);
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Models, cx));
    h.frame();
    assert!(!h.read(|t| t.narrow));
    h.assert_keys(&[
        "world-model-eval-wm_arena",
        "world-model-f16-wm_arena",
        "world-model-f32-wm_arena",
        "world-model-play-wm_arena",
    ]);
    assert_sprites_unclipped(sprites_in(h.scene(), |_| true), Some(1120.), "World Models at 1120px");

    h.activate_settle("world-model-play-wm_arena");
    h.check(|t| {
        t.world.tab == WorldTab::Playground && t.world.session.as_ref().unwrap().model_id == "wm_arena"
    });

    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    h.frame();
    h.assert_keys(&[
        "world-run-new-open",
        "world-run-play-wrun_c303",
        "world-run-stop-wrun_c303",
        "world-run-play-wrun_b202",
        "world-run-del-wrun_b202",
        "world-run-test-best",
        "world-run-test-last",
    ]);
    assert_sprites_unclipped(sprites_in(h.scene(), |_| true), Some(1120.), "World Runs at 1120px");

    h.drive_settle(|t, _, cx| {
        if let Some(first) = t.world.runs.ready_mut().and_then(|l| l.runs.first_mut()) {
            (first.config.width, first.config.height, first.config.memory_channels, first.config.vae_id) =
                (Some(128), Some(72), 32, Some("vae_wide_128".into()));
        }
        cx.notify();
    });
    h.frame();
    assert_sprites_unclipped(
        sprites_in(h.scene(), |_| true),
        Some(1120.),
        "World Runs W×H+Mem+VAE at 1120px",
    );
}

#[test]
fn rl_lab_example_has_keyboard_replay_and_never_trains_on_demo() {
    let mut h = open_world(1120., 800.);
    h.nav(crate::app::Route::Overview);
    h.drive_settle(|t, w, cx| {
        t.open_palette(w, cx);
        t.set_text(&t.pal().input, "reinforcement learning", cx);
    });
    h.check(|t| t.pal().shown.first().is_some_and(|item| item.1 == "Open RL Lab"));
    h.press_settle("enter");
    h.assert_route(crate::app::Route::World);
    h.check(|t| t.world.tab == WorldTab::Rl);
    h.frame();
    h.assert_keys(&["rl-export", "rl-play", "rl-next", "rl-step", "rl-metric", "rl-next-reward"]);
    assert!(h.keys_with("rl-start").is_empty());
    let frames = h.read(|t| {
        let lab = &t.world.rl;
        assert!(lab.example && !lab.busy() && !t.rl_available());
        let sample = lab.current.as_ref().unwrap();
        assert_eq!(sample.phase, WorldRlPhase::Completed);
        assert_eq!(sample.config.iterations as usize, sample.curve.len());
        let report = sample.report.as_ref().unwrap();
        assert_eq!(report.replay.len(), lab.frames.len());
        assert!(report.replay.last().unwrap().done);
        lab.frames.len()
    });
    assert!(frames > 1);
    assert_sprites_unclipped(sprites_in(h.scene(), |_| true), Some(1120.), "RL Lab at 1120px");
    h.activate_settle("rl-next");
    assert_eq!(h.read(|t| t.world.rl.index), 1);
    h.activate_settle("rl-prev");
    assert_eq!(h.read(|t| t.world.rl.index), 0);
    h.focus("rl-step");
    h.press("end");
    assert_eq!(h.read(|t| t.world.rl.index), frames - 1);
    let first_reward = h.read(|t| {
        t.world
            .rl
            .current
            .as_ref()
            .unwrap()
            .report
            .as_ref()
            .unwrap()
            .replay
            .iter()
            .position(|f| f.reward != 0.)
            .unwrap()
    });
    h.activate_settle("rl-next-reward");
    assert_eq!(h.read(|t| t.world.rl.index), first_reward);
    h.focus("rl-step");
    h.press("home");
    assert_eq!(h.read(|t| t.world.rl.index), 0);
    h.drive_settle(|t, _, cx| t.rl_start(cx));
    assert!(h.read(|t| t.world.rl.example && !t.world.rl.busy()));
}

#[test]
fn rl_lab_preserves_busy_setup_and_recovers_only_disconnected_experiments() {
    let mut h = open_world(960., 620.);
    h.act_settle(|t, cx| {
        t.store.features.push(FEATURE_WORLD_RL.into());
        t.world_set_tab(WorldTab::Rl, cx);
    });
    h.assert_mounted(&["rl-start", "rl-env", "rl-budget"]);
    h.mutate_settle(|t| {
        let lab = &mut t.world.rl;
        let mut run = lab.current.as_ref().unwrap().as_ref().clone();
        run.phase = WorldRlPhase::WorldTraining;
        run.report = None;
        run.curve.clear();
        lab.current = Some(std::sync::Arc::new(run));
        lab.example = false;
        lab.error = Some(ApiError::new("server_unreachable", "Offline"));
    });
    h.assert_mounted(&["rl-stop", "rl-env", "rl-budget", "rl-retry", "rl-metric"]);
    h.frame();
    assert_sprites_unclipped(sprites_in(h.scene(), |_| true), Some(960.), "RL Lab during world training");
    let budget = h.read(|t| t.world.rl.budget);
    h.focus("rl-budget");
    h.press_settle("end");
    h.check_eq(|t| t.world.rl.budget, budget);
    h.activate_settle("rl-metric");
    h.press_settle("home");
    h.check_eq(|t| t.menu_hl, 4);
    h.press_settle("escape");
    h.act_settle(|t, cx| t.forget_unreachable_world(cx));
    h.check(|t| t.world.rl.running() && t.world.rl.error.is_none());
    // The owned server has no detector runs. Closing would still erase this in-memory experiment.
    h.drive_settle(|t, w, cx| {
        assert!(!t.should_close_with(Some(Vec::new()), w, cx));
        assert!(t.confirm_close.is_some());
    });
    h.activate_settle("close-cancel");
    h.check(|t| t.confirm_close.is_none() && t.world.rl.running());
    h.act_settle(|t, cx| {
        t.world.rl.error = Some(ApiError::new("invalid_response", "Invalid experiment"));
        t.forget_unreachable_world(cx);
    });
    h.check(|t| t.world.rl.error.as_ref().is_some_and(|e| e.code == "invalid_response"));
}

#[test]
fn rl_lab_seed_matches_the_unsigned_api_range() {
    let mut h = open_world(1120., 800.);
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Rl, cx));
    h.drive(|t, _, cx| {
        let lab = &t.world.rl;
        let seed = lab.seed.clone().unwrap();
        assert_eq!(lab.seed_value(cx), Some(42));
        for (raw, expected) in [
            ("0", Some(0)),
            ("4294967295", Some(u32::MAX)),
            ("4294967296", None),
            ("-3", None),
            ("1.5", None),
            ("", None),
        ] {
            seed.update(cx, |field, cx| field.set_text(raw.to_string(), cx));
            assert_eq!(lab.seed_value(cx), expected);
        }
    });
}

/// End-to-end acceptance with a disposable, RL-enabled service (see the Desktop README).
#[test]
#[ignore = "requires an isolated folo serve with world_rl"]
fn real_server_rl_lab_round_trip() {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use crate::api::http::HttpBackend;
    use crate::app::Route;
    use crate::app::test_helpers::AppHarness;
    use crate::theme::Mode;

    let url =
        std::env::var("FOLO_RL_TEST_SERVER").expect("set FOLO_RL_TEST_SERVER to an isolated folo serve");
    let api = Arc::new(HttpBackend::new(&url));
    let mut h = AppHarness::open_live(api.clone(), 1440., 1000., Mode::Dark);
    h.nav(Route::World);
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Rl, cx));
    h.assert_mounted(&["rl-start"]);
    assert!(h.read(|t| t.world.rl.example && t.rl_available()));
    h.capture_live("rl-example");
    h.resize(960., 620.);
    h.capture_live("rl-compact");
    h.resize(1440., 1000.);
    for stop in [true, false] {
        h.mutate_settle(|t| {
            t.world.rl.budget = if stop { 3 } else { 0 };
            t.world.rl.environment = WorldRlEnvironment::Arena;
        });
        h.activate_settle("rl-start");
        // An interrupted Start response is recovered with a read, never another start.
        if h.read(|t| t.world.rl.recovering()) {
            h.act_settle(|t, cx| t.rl_poll(cx));
        }
        h.assert_mounted(&["rl-stop"]);
        assert!(h.read(|t| t.world.rl.running() && !t.world.rl.example));
        if stop {
            h.capture_live("rl-running");
            h.activate_settle("rl-stop");
        }
        let deadline = Instant::now() + Duration::from_secs(180);
        while h.read(|t| t.world.rl.running()) {
            assert!(Instant::now() < deadline);
            h.act_settle(|t, cx| t.rl_poll(cx));
            h.read(|t| assert!(t.world.rl.error.is_none(), "{:?}", t.world.rl.error));
        }
        let result = h.read(|t| t.world.rl.current.clone().unwrap());
        if stop {
            assert_eq!(result.phase, WorldRlPhase::Cancelled);
            assert!(result.report.is_none());
            continue;
        }
        assert_eq!(result.phase, WorldRlPhase::Completed, "{:?}", result.error);
        assert_eq!(result.curve.len(), 4);
        let snapshot = api.world_rl(&result.id).unwrap();
        assert_eq!(result.as_ref(), &snapshot);
        if let Some(output) = std::env::var_os("FOLO_DESKTOP_QA_DIR") {
            let json = serde_json::to_vec_pretty(result.as_ref()).unwrap();
            std::fs::write(std::path::PathBuf::from(output).join("rl-completed.json"), json).unwrap();
        }
        let wire = snapshot.report.unwrap();
        assert!(wire.world_steps > 0 && wire.actor_steps > 0 && wire.critic_steps > 0);
        assert_eq!(h.read(|t| t.world.rl.frames.len()), wire.replay.len());
        h.capture_live("rl-completed");
        h.activate_settle("rl-next");
        assert_eq!(h.read(|t| t.world.rl.index), 1);
        h.focus("rl-step");
        h.press_settle("end");
        assert_eq!(h.read(|t| t.world.rl.index + 1), wire.replay.len());
        h.assert_mounted(&["rl-export", "rl-play"]);
        h.capture_live("rl-last-step");
    }
}
