//! Mock world backend parity tests (including rectangular W×H, mid-run checkpoint sessions,
//! and cloud world runs) and narrow-width layout unclipped assertions.

use crate::api::mock::MockBackend;
use crate::api::{
    Backend, CreateWorldSession, ImageData, Optimizer, WorldAction, WorldArch, WorldOdeSolver,
    WorldResetRequest, WorldRolloutRequest, WorldSessionInit, WorldStepFormat, WorldStepRequest,
    WorldTrainConfig,
};
use crate::app::Route;
use crate::app::test_helpers::{AppHarness, assert_sprites_unclipped, sprites_in};
use crate::theme::Mode;
use crate::world::{WorldTab, frame_key_from_url};

#[test]
fn mock_world_backend_detail_and_frame_contract() {
    let api = MockBackend::new(0, true);
    let ds = api.world_dataset("wds_arena").expect("seeded arena dataset");
    assert_eq!(ds.name, "arena-64");

    let eps = api.world_episodes("wds_arena", None, 0, 10).expect("seeded episodes");
    let first_ep_id = eps.episodes.first().expect("at least one episode").id.clone();

    let ep = api.world_episode("wds_arena", &first_ep_id).expect("seeded episode detail");
    assert_eq!(ep.id, first_ep_id);
    assert!(ep.frames > 0);

    let frame = api.world_episode_frame("wds_arena", &first_ep_id, 0).expect("episode frame PNG");
    match frame {
        ImageData::Encoded(bytes) => {
            assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"), "episode frame must be valid PNG");
        }
        ImageData::Rgba { .. } => panic!("expected encoded PNG bytes from mock world episode frame"),
    }

    let run = api.world_run("wrun_a101").expect("seeded world run");
    assert_eq!(run.id, "wrun_a101");

    let model = api.world_model("wm_breakout").expect("seeded breakout model");
    assert_eq!(model.id, "wm_breakout");

    let sess = api
        .world_create_session(&CreateWorldSession {
            model_id: "wm_arena".into(),
            run_id: None,
            checkpoint: None,
            init: WorldSessionInit::EnvSeed { env: "arena".into(), seed: 7 },
            denoise_steps: Some(4),
            solver: None,
            seed: 7,
            format: WorldStepFormat::Url,
        })
        .expect("create session");
    api.world_delete_session(&sess.id).expect("delete session");
    assert!(api.world_session_frame(&sess.id, "0").is_err());
}

#[test]
fn mock_world_session_parity_with_server() {
    let api = MockBackend::new(0, true);

    // 1. Format handling (Url vs Base64 vs None) on create, step, reset, rollout.
    let s_b64 = api
        .world_create_session(&CreateWorldSession {
            model_id: "wm_arena".into(),
            run_id: None,
            checkpoint: None,
            init: WorldSessionInit::EnvSeed { env: "arena".into(), seed: 7 },
            denoise_steps: Some(4),
            solver: Some(WorldOdeSolver::Euler),
            seed: 7,
            format: WorldStepFormat::Base64,
        })
        .unwrap();
    assert!(s_b64.frame.url.is_none());
    assert!(s_b64.frame.png_base64.as_deref().is_some_and(|b| b.starts_with("iVBORw0KGgo")));

    let step_none = api
        .world_step_session(
            &s_b64.id,
            &WorldStepRequest {
                action: WorldAction::Discrete(1),
                steps: 1,
                denoise_steps: Some(2),
                solver: Some(WorldOdeSolver::Heun),
                format: WorldStepFormat::None,
            },
        )
        .unwrap();
    assert!(step_none.frame.url.is_none() && step_none.frame.png_base64.is_none());

    // 2. Per-step overrides must NOT mutate session's stored solver/denoise_steps, and reset with
    // explicit override must NOT overwrite original_init / original_seed.
    let reset_override = api
        .world_reset_session(
            &s_b64.id,
            &WorldResetRequest {
                init: Some(WorldSessionInit::EnvSeed { env: "arena".into(), seed: 99 }),
                seed: Some(99),
                format: WorldStepFormat::Base64,
            },
        )
        .unwrap();
    assert_eq!((reset_override.solver, reset_override.denoise_steps), (WorldOdeSolver::Euler, 4));
    assert_ne!(reset_override.frame.png_base64, s_b64.frame.png_base64);

    let reset_default = api
        .world_reset_session(
            &s_b64.id,
            &WorldResetRequest { init: None, seed: None, format: WorldStepFormat::Base64 },
        )
        .unwrap();
    assert_eq!(
        reset_default.frame.png_base64, s_b64.frame.png_base64,
        "empty reset must return to original creation init/seed"
    );

    // 3. Action validation returns `invalid_action` and rejects Unknown solver / 0 denoise_steps.
    let bad_act = api
        .world_step_session(
            &s_b64.id,
            &WorldStepRequest {
                action: WorldAction::Discrete(99),
                steps: 1,
                denoise_steps: Some(0),
                solver: Some(WorldOdeSolver::Unknown),
                format: WorldStepFormat::None,
            },
        )
        .unwrap_err();
    assert_eq!(bad_act.code, "invalid_action");

    let bad_solver = api
        .world_step_session(
            &s_b64.id,
            &WorldStepRequest {
                action: WorldAction::Discrete(0),
                steps: 1,
                denoise_steps: None,
                solver: Some(WorldOdeSolver::Unknown),
                format: WorldStepFormat::None,
            },
        )
        .unwrap_err();
    assert_eq!(bad_solver.code, "invalid_config");

    let bad_steps = api
        .world_step_session(
            &s_b64.id,
            &WorldStepRequest {
                action: WorldAction::Discrete(0),
                steps: 1,
                denoise_steps: Some(0),
                solver: None,
                format: WorldStepFormat::None,
            },
        )
        .unwrap_err();
    assert_eq!(bad_steps.code, "invalid_config");

    // 4. Rollout cache capacity (320): 2 branches x 64 steps (128 frames) never evicts its own URLs.
    let rollout = api
        .world_rollout_session(
            &s_b64.id,
            &WorldRolloutRequest {
                branches: vec![vec![WorldAction::Discrete(1); 64], vec![WorldAction::Discrete(2); 64]],
                denoise_steps: None,
                solver: None,
                seed: Some(7),
                format: WorldStepFormat::Url,
            },
        )
        .unwrap();
    for br in &rollout.branches {
        for frame in &br.frames {
            let key = frame_key_from_url(frame.url.as_deref().expect("Url format")).unwrap();
            assert!(
                api.world_session_frame(&s_b64.id, &key).is_ok(),
                "frame key {key} must stay cached after 2x64 rollout"
            );
        }
    }

    // 5. Rollout bounds enforcement matches folo-server.
    let too_many_steps = api
        .world_rollout_session(
            &s_b64.id,
            &WorldRolloutRequest {
                branches: vec![vec![WorldAction::Discrete(0); 65]],
                denoise_steps: None,
                solver: None,
                seed: None,
                format: WorldStepFormat::None,
            },
        )
        .unwrap_err();
    assert_eq!(too_many_steps.code, "invalid_body");

    let too_many_branches = api
        .world_rollout_session(
            &s_b64.id,
            &WorldRolloutRequest {
                branches: vec![vec![WorldAction::Discrete(0)]; 17],
                denoise_steps: None,
                solver: None,
                seed: None,
                format: WorldStepFormat::None,
            },
        )
        .unwrap_err();
    assert_eq!(too_many_branches.code, "invalid_body");

    // 6. Rectangular W×H run -> mid-run checkpoint session (`run_id` + `checkpoint: best | last`).
    let wide_run = api
        .world_create_run(&WorldTrainConfig {
            name: "wide-arena".into(),
            dataset_id: "wds_arena".into(),
            arch: WorldArch::FoloWorldN,
            epochs: 10,
            batch: 16,
            imgsz: 128,
            context_frames: 4,
            rollout_horizon: 8,
            denoise_steps: 4,
            solver: WorldOdeSolver::Euler,
            lr0: 3e-4,
            optimizer: Optimizer::Adamw,
            device: "auto".into(),
            amp: false,
            seed: 42,
            predict_reward: true,
            predict_done: true,
            width: Some(128),
            height: Some(72),
            memory_channels: 16,
            bptt_steps: 2,
            self_forcing_prob: Some(0.25),
            terminal_oversample: Some(2),
            cache_ram: true,
            flip_augment: false,
            vae_id: Some("vae_128".into()),
            compute: None,
        })
        .unwrap();
    let ckpt_sess = api
        .world_create_session(&CreateWorldSession {
            model_id: String::new(),
            run_id: Some(wide_run.id.clone()),
            checkpoint: Some("best".into()),
            init: WorldSessionInit::EnvSeed { env: "arena".into(), seed: 7 },
            denoise_steps: None,
            solver: None,
            seed: 7,
            format: WorldStepFormat::Url,
        })
        .unwrap();
    assert_eq!((ckpt_sess.width, ckpt_sess.height), (Some(128), Some(72)));
    assert_eq!((ckpt_sess.frame.width, ckpt_sess.frame.height), (128, 72));
    assert_eq!((ckpt_sess.memory_channels, ckpt_sess.latent_space), (16, true));

    // Rejects specifying both model_id and run_id, or invalid checkpoint string.
    let both_err = api
        .world_create_session(&CreateWorldSession {
            model_id: "wm_arena".into(),
            run_id: Some(wide_run.id.clone()),
            checkpoint: None,
            init: WorldSessionInit::EnvSeed { env: "arena".into(), seed: 7 },
            denoise_steps: None,
            solver: None,
            seed: 7,
            format: WorldStepFormat::None,
        })
        .unwrap_err();
    assert_eq!(both_err.code, "invalid_body");
    let bad_ckpt = api
        .world_create_session(&CreateWorldSession {
            model_id: String::new(),
            run_id: Some(wide_run.id),
            checkpoint: Some("epoch5".into()),
            init: WorldSessionInit::EnvSeed { env: "arena".into(), seed: 7 },
            denoise_steps: None,
            solver: None,
            seed: 7,
            format: WorldStepFormat::None,
        })
        .unwrap_err();
    assert_eq!(bad_ckpt.code, "invalid_config");
}

#[test]
fn world_models_rows_fit_without_clipping_at_1120px_full_sidebar() {
    let mut h = AppHarness::open_keys(1120., 800., Mode::Dark);
    h.nav(Route::World);
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Models, cx));
    h.frame();

    // At 1120px the full sidebar is visible (~840px content width).
    assert!(!h.read(|t| t.narrow));
    h.assert_keys(&[
        "world-model-eval-wm_arena",
        "world-model-f16-wm_arena",
        "world-model-f32-wm_arena",
        "world-model-play-wm_arena",
    ]);
    assert_sprites_unclipped(
        sprites_in(h.scene(), |_| true),
        Some(1120.),
        "World Models at 1120px full sidebar",
    );

    // Every operation button remains keyboard-activatable at 1120px.
    h.activate_settle("world-model-play-wm_arena");
    assert_eq!(h.read(|t| t.world.tab), WorldTab::Playground);
    assert_eq!(h.read(|t| t.world.session.as_ref().unwrap().model_id.clone()), "wm_arena");
}

#[test]
fn world_runs_table_and_diagnostics_fit_without_clipping_at_1120px_full_sidebar() {
    let mut h = AppHarness::open_keys(1120., 800., Mode::Dark);
    h.nav(Route::World);
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    h.frame();

    // At 1120px the full sidebar is visible (~840px content width).
    assert!(!h.read(|t| t.narrow));
    h.assert_keys(&[
        "world-run-new-open",
        "world-run-play-wrun_c303",
        "world-run-stop-wrun_c303",
        "world-run-play-wrun_b202",
        "world-run-del-wrun_b202",
        "world-run-test-best",
        "world-run-test-last",
    ]);
    assert_sprites_unclipped(
        sprites_in(h.scene(), |_| true),
        Some(1120.),
        "World Runs & Diagnostics at 1120px full sidebar",
    );

    // Also verify a cloud + memory + VAE run in the table & diagnostics header stays unclipped.
    h.drive_settle(|t, _, cx| {
        if let Some(list) = t.world.runs.ready_mut()
            && let Some(first) = list.runs.first_mut()
        {
            first.config.width = Some(128);
            first.config.height = Some(72);
            first.config.memory_channels = 32;
            first.config.vae_id = Some("vae_wide_128".into());
        }
        cx.notify();
    });
    h.frame();
    assert_sprites_unclipped(
        sprites_in(h.scene(), |_| true),
        Some(1120.),
        "World Runs & Diagnostics (W×H + Mem + VAE) at 1120px",
    );
}
