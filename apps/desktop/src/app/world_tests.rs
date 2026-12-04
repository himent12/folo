//! Behavior tests for the World Models screen, interactive World Playground, synthetic datasets,
//! world training runs, model evaluation/export, and counterfactual branching rollouts.

use crate::api::{FEATURE_WORLD_MODELS, RunStatus, WorldAction, WorldExportFormat};
use crate::app::Route;
use crate::app::test_helpers::AppHarness;
use crate::theme::Mode;
use crate::world::WorldTab;

#[test]
fn world_navigation_shortcut_and_feature_gate() {
    assert_eq!(Route::parse("world"), Some(Route::World));

    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.press("ctrl-8");
    h.settle();
    assert_eq!(h.read(|t| t.route.clone()), Route::World);
    assert!(h.read(|t| t.world_on()));
    assert!(h.read(|t| t.world.envs.ready().is_some_and(|e| e.envs.len() == 3)));
    assert!(h.read(|t| t.world.models.ready().is_some_and(|m| m.models.len() == 3)));

    // Verify feature gate shows informative empty state with settings button when feature absent.
    h.drive_frame(|this, _, cx| {
        this.store.features.retain(|f| f != FEATURE_WORLD_MODELS);
        cx.notify();
    });
    h.assert_keys(&["world-settings"]);
}

#[test]
fn world_playground_session_step_reset_and_non_mutating_counterfactuals() {
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.nav(Route::World);
    assert_eq!(h.read(|t| t.world.tab), WorldTab::Playground);

    // Start Arena session via button and verify real decoded frame.
    h.activate_settle("world-start-session");
    let (sess_id, init_step, has_frame) = h.read(|t| {
        let s = t.world.session.as_ref().expect("active world session");
        (s.id.clone(), s.step, t.world.session_frame.is_some())
    });
    assert_eq!(init_step, 0);
    assert!(has_frame, "initial frame PNG should decode to RenderImage");

    // Step twice with discrete actions.
    h.activate_settle("world-act-1");
    h.activate_settle("world-act-2");
    let (step_before_rollout, frame_before_rollout, lat_len) = h.read(|t| {
        let s = t.world.session.as_ref().unwrap();
        (s.step, s.frame.clone(), t.world.latency_history.len())
    });
    assert_eq!(step_before_rollout, 2);
    assert_eq!(lat_len, 2);

    // Compare counterfactuals: branches must NOT mutate live session step or frame.
    h.activate_settle("world-rollout-btn");
    let (step_after_rollout, frame_after_rollout, branch_count, all_decoded) = h.read(|t| {
        let s = t.world.session.as_ref().unwrap();
        let r = t.world.rollout.as_ref().expect("counterfactual rollout result");
        (
            s.step,
            s.frame.clone(),
            r.branches.len(),
            r.branches.iter().all(|b| b.decoded.is_some() && b.cumulative_reward.is_some()),
        )
    });
    assert_eq!(step_after_rollout, step_before_rollout);
    assert_eq!(frame_after_rollout, frame_before_rollout);
    assert!(branch_count >= 3, "expected at least 3 counterfactual branches");
    assert!(all_decoded, "every counterfactual branch should render a crisp preview frame");

    // Reset session back to step 0.
    h.activate_settle("world-reset-session");
    let (reset_id, reset_step, reset_lat_len) = h.read(|t| {
        let s = t.world.session.as_ref().unwrap();
        (s.id.clone(), s.step, t.world.latency_history.len())
    });
    assert_eq!(reset_id, sess_id);
    assert_eq!(reset_step, 0);
    assert_eq!(reset_lat_len, 0);
}

#[test]
fn world_datasets_runs_and_models_end_to_end() {
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.nav(Route::World);

    // 1. Datasets tab: switch tab, open synthetic form, generate dataset, verify episodes & delete.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Datasets, cx));
    let before_ds = h.read(|t| t.world.datasets.ready().unwrap().datasets.len());
    h.activate_settle("world-ds-synth-open");
    h.drive(|t, _, cx| {
        let input = t.world.synth_form.as_ref().unwrap().name.clone();
        t.set_text(&input, "test-arena-mini", cx);
    });
    h.activate_settle("world-synth-submit");
    let new_ds_id = h.read(|t| {
        let list = &t.world.datasets.ready().unwrap().datasets;
        assert_eq!(list.len(), before_ds + 1);
        list.iter().find(|d| d.name == "test-arena-mini").expect("generated dataset").id.clone()
    });
    assert!(h.read(|t| {
        t.world.episodes.get(&new_ds_id).and_then(|l| l.ready()).is_some_and(|p| !p.episodes.is_empty())
    }));
    h.drive_settle(|t, _, cx| t.world_delete_dataset(new_ds_id.clone(), cx));
    assert_eq!(h.read(|t| t.world.datasets.ready().unwrap().datasets.len()), before_ds);

    // 2. Runs tab: switch tab, create new run, stop it, delete it, verify metrics load.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    let before_runs = h.read(|t| t.world.runs.ready().unwrap().runs.len());
    h.activate_settle("world-run-new-open");
    h.drive(|t, _, cx| {
        let input = t.world.new_run_form.as_ref().unwrap().name.clone();
        t.set_text(&input, "arena-exp-1", cx);
    });
    h.activate_settle("world-run-submit");
    let new_run_id = h.read(|t| {
        let runs = &t.world.runs.ready().unwrap().runs;
        assert_eq!(runs.len(), before_runs + 1);
        let r = runs.iter().find(|r| r.name == "arena-exp-1").expect("created run");
        assert_eq!(r.status, RunStatus::Running);
        r.id.clone()
    });
    assert!(h.read(|t| t.world.run_metrics.get(&new_run_id).and_then(|l| l.ready()).is_some()));

    h.drive_settle(|t, _, cx| t.world_stop_run(new_run_id.clone(), cx));
    assert_eq!(
        h.read(|t| t.world.runs.ready().unwrap().runs.iter().find(|r| r.id == new_run_id).unwrap().status),
        RunStatus::Stopped
    );
    h.drive_settle(|t, _, cx| t.world_delete_run(new_run_id.clone(), cx));
    assert_eq!(h.read(|t| t.world.runs.ready().unwrap().runs.len()), before_runs);

    // 3. Models tab: evaluate on-demand, export f16/f32, and open continuous model in Playground.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Models, cx));
    h.activate_settle("world-model-eval-wm_arena");
    assert!(h.read(|t| {
        t.world
            .eval_reports
            .get("wm_arena")
            .and_then(|l| l.ready())
            .is_some_and(|r| r.psnr_1step.is_some() && !r.rollout.is_empty() && r.fps > 0.0)
    }));
    h.drive_settle(|t, _, cx| t.world_export_model("wm_arena".into(), WorldExportFormat::FoloF16, cx));
    assert!(h.read(|t| t.toasts.iter().any(|x| x.title.contains("Exported folo-f16"))));
    h.drive_settle(|t, _, cx| t.world_export_model("wm_arena".into(), WorldExportFormat::FoloF32, cx));
    assert!(h.read(|t| t.toasts.iter().any(|x| x.title.contains("Exported folo-f32"))));

    // Open continuous `wm_drive` model in Playground and verify continuous stepping works.
    h.activate_settle("world-model-play-wm_drive");
    assert_eq!(h.read(|t| t.world.tab), WorldTab::Playground);
    assert_eq!(h.read(|t| t.world.session.as_ref().unwrap().model_id.clone()), "wm_drive");
    h.drive_settle(|t, _, cx| t.world_step(WorldAction::Continuous(vec![0.25, 0.5]), cx));
    assert_eq!(h.read(|t| t.world.session.as_ref().unwrap().step), 1);
}

#[test]
fn mock_world_backend_detail_and_frame_contract() {
    use crate::api::mock::MockBackend;
    use crate::api::{Backend, CreateWorldSession, ImageData, WorldSessionInit, WorldStepFormat};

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
