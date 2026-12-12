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
