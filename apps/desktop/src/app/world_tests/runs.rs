//! World Datasets, Runs, Models E2E tests: rectangular W×H presets & validation, SOTA training
//! knobs (memory/BPTT/self-forcing/terminal/RAM/flip/VAE), cloud compute selector, rollout/ACS
//! diagnostic charts, mid-run checkpoint Playground launch, and live polling.

use std::sync::atomic::Ordering;

use crate::api::{
    Backend, CloudPhase, RunStatus, WorldAction, WorldExportFormat, WorldModel, WorldModelList,
};
use crate::app::Route;
use crate::app::test_helpers::AppHarness;
use crate::theme::Mode;
use crate::world::WorldTab;

use super::WorldSpyBackend;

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
fn world_new_run_amp_defaults_false_and_respects_capabilities() {
    // 1. CPU-only / non-AMP server: toggle is disabled and submit forces amp = false.
    let cpu_api = WorldSpyBackend::new(false);
    let mut h = AppHarness::open_api_keys(cpu_api.clone(), 1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    h.activate_settle("world-run-new-open");
    assert!(!h.read(|t| t.world.new_run_form.as_ref().unwrap().amp));
    assert!(!h.is_mounted("world-run-amp"), "AMP toggle must be disabled when amp.available is false");

    // Even if form.amp is flipped programmatically, submit must clamp amp = false without capability.
    h.drive(|t, _, _| t.world.new_run_form.as_mut().unwrap().amp = true);
    h.activate_settle("world-run-submit");
    assert!(!cpu_api.created_runs.lock().unwrap().last().unwrap().amp);

    // 2. AMP-capable server: default is still false, toggling enables amp = true.
    let gpu_api = WorldSpyBackend::new(true);
    let mut h = AppHarness::open_api_keys(gpu_api.clone(), 1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    h.activate_settle("world-run-new-open");
    assert!(!h.read(|t| t.world.new_run_form.as_ref().unwrap().amp));
    assert!(h.is_mounted("world-run-amp"), "AMP toggle must be enabled when amp.available is true");
    h.activate_settle("world-run-submit");
    assert!(!gpu_api.created_runs.lock().unwrap().last().unwrap().amp);

    h.activate_settle("world-run-new-open");
    h.activate_settle("world-run-amp");
    assert!(h.read(|t| t.world.new_run_form.as_ref().unwrap().amp));
    h.activate_settle("world-run-submit");
    assert!(gpu_api.created_runs.lock().unwrap().last().unwrap().amp);
}

#[test]
fn world_new_run_wxh_sota_controls_vae_and_cloud_compute_submission() {
    let api = WorldSpyBackend::new(true);
    let mut h = AppHarness::open_api_keys(api.clone(), 1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    h.activate_settle("world-run-new-open");

    // Verify invalid non-multiple-of-8 width blocks submission with inline error.
    h.drive(|t, _, cx| {
        let wi = t.world.new_run_form.as_ref().unwrap().width_input.clone();
        t.set_text(&wi, "70", cx);
    });
    h.activate_settle("world-run-submit");
    assert!(api.created_runs.lock().unwrap().is_empty(), "invalid width must not submit");
    assert!(h.read(|t| t.world.new_run_form.as_ref().unwrap().width_invalid));

    // Apply rectangular 128×72 preset + SOTA knobs + VAE + cloud compute target.
    h.drive_settle(|t, _, cx| {
        t.world_apply_size_preset(128, 72, cx);
        let f = t.world.new_run_form.as_mut().unwrap();
        f.memory_idx = 2; // 32 ch
        f.bptt_idx = 2; // 4 steps
        f.self_forcing_idx = 3; // 0.50
        f.terminal_oversample_idx = 2; // 4x
        f.cache_ram = true;
        f.flip_augment = true;
        let vae = f.vae_id.clone();
        let hrs = f.hours_input.clone();
        let conn_id = t.cloud.connections.ready().unwrap()[0].id.clone();
        f.run_on = Some(conn_id);
        t.set_text(&vae, "vae_wide_128", cx);
        t.set_text(&hrs, "6", cx);
        t.world_sync_compute(cx);
    });
    // Wait for cloud offers fetch and offer auto-selection.
    h.settle();
    assert!(
        h.read(|t| t.world.new_run_form.as_ref().unwrap().offer.is_some()),
        "cloud GPU offer should be preselected once offers load"
    );

    h.activate_settle("world-run-submit");
    let cfg = api.created_runs.lock().unwrap().pop().expect("submitted world run config");
    assert_eq!(cfg.width, Some(128));
    assert_eq!(cfg.height, Some(72));
    assert_eq!(cfg.imgsz, 128);
    assert_eq!(cfg.memory_channels, 32);
    assert_eq!(cfg.bptt_steps, 4);
    assert_eq!(cfg.self_forcing_prob, Some(0.5));
    assert_eq!(cfg.terminal_oversample, Some(4));
    assert!(cfg.cache_ram);
    assert!(cfg.flip_augment);
    assert_eq!(cfg.vae_id.as_deref(), Some("vae_wide_128"));
    let compute = cfg.compute.as_ref().expect("cloud compute attached");
    assert_eq!(compute.max_hours, 6.0);
    assert_eq!(cfg.device, "auto");

    // Newly created run is selected, carries cloud status, and renders diagnostics charts cleanly.
    let created = h.read(|t| t.world.runs.ready().unwrap().runs[0].clone());
    assert_eq!(created.cloud.as_ref().map(|c| c.phase), Some(CloudPhase::Training));
    assert_eq!(created.config.resolved_size(), [128, 72]);
    h.frame();
}

#[test]
fn world_run_diagnostics_and_mid_run_checkpoint_playground_launch() {
    let api = WorldSpyBackend::new(true);
    let mut h = AppHarness::open_api_keys(api.clone(), 1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    h.frame();

    // Seeded running run `wrun_c303` has 18 epochs of rollout & ACS metrics plus best/last checkpoints.
    assert_eq!(h.read(|t| t.world.selected_run_id.as_deref().map(str::to_string)), Some("wrun_c303".into()));
    h.assert_keys(&["world-run-test-best", "world-run-test-last", "world-run-play-wrun_c303"]);

    // 1. Click "Test best in Playground" on the running run -> calls create_world_session with run_id + "best".
    h.activate_settle("world-run-test-best");
    assert_eq!(h.read(|t| t.world.tab), WorldTab::Playground);
    let req_best = api.created_session_reqs.lock().unwrap().last().cloned().expect("session request");
    assert_eq!(req_best.model_id, "");
    assert_eq!(req_best.run_id.as_deref(), Some("wrun_c303"));
    assert_eq!(req_best.checkpoint.as_deref(), Some("best"));
    assert!(h.read(|t| t.world.session.is_some() && t.world.session_frame.is_some()));

    // 2. Switch back to Runs, click "Test last" -> calls create_world_session with run_id + "last".
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    h.activate_settle("world-run-test-last");
    assert_eq!(h.read(|t| t.world.tab), WorldTab::Playground);
    let req_last = api.created_session_reqs.lock().unwrap().last().cloned().expect("last session request");
    assert_eq!(req_last.run_id.as_deref(), Some("wrun_c303"));
    assert_eq!(req_last.checkpoint.as_deref(), Some("last"));
    assert!(h.read(|t| t.world.session.as_ref().unwrap().model_id.ends_with("-last")));

    // 3. Even when `world.models` is empty, Playground still renders the live checkpoint session!
    *api.models_override.lock().unwrap() = Some(WorldModelList { models: Vec::new() });
    h.drive_frame(|t, _, cx| {
        t.world.models = crate::store::Load::Ready(WorldModelList { models: Vec::new() });
        cx.notify();
    });
    h.assert_keys(&["world-start-session", "world-reset-session"]);

    // 4. Completed run (`wrun_b202`) also launches cleanly via checkpoint Playground.
    h.drive_settle(|t, _, cx| {
        t.world_set_tab(WorldTab::Runs, cx);
        t.world_select_run("wrun_b202".into(), cx);
    });
    h.activate_settle("world-run-test-best");
    assert_eq!(h.read(|t| t.world.tab), WorldTab::Playground);
    let req_done = api.created_session_reqs.lock().unwrap().last().cloned().unwrap();
    assert_eq!(req_done.run_id.as_deref(), Some("wrun_b202"));
    assert_eq!(req_done.checkpoint.as_deref(), Some("best"));
}

#[test]
fn world_form_shortcuts_are_scoped_to_active_tab() {
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.nav(Route::World);

    // Open synthetic dataset form on Datasets tab, then switch to Playground.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Datasets, cx));
    h.activate_settle("world-ds-synth-open");
    assert!(h.read(|t| t.world.synth_form.is_some()));

    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Playground, cx));
    assert!(!h.drive(|t, w, cx| t.dismiss_world_form(w, cx)));
    assert!(!h.drive(|t, _, cx| t.submit_world_form(cx)));
    assert!(h.read(|t| t.world.synth_form.is_some()), "hidden synth form must stay untouched on Playground");

    // Open new run form on Runs tab, switch back to Datasets: Esc dismisses synth_form, NOT new_run_form.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    h.activate_settle("world-run-new-open");
    assert!(h.read(|t| t.world.new_run_form.is_some()));

    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Datasets, cx));
    assert!(h.drive(|t, w, cx| t.dismiss_world_form(w, cx)));
    assert!(h.read(|t| t.world.synth_form.is_none()));
    assert!(
        h.read(|t| t.world.new_run_form.is_some()),
        "hidden new_run_form must not dismiss on Datasets tab"
    );

    // Back on Runs tab: Esc now dismisses new_run_form.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    assert!(h.drive(|t, w, cx| t.dismiss_world_form(w, cx)));
    assert!(h.read(|t| t.world.new_run_form.is_none()));
}

#[test]
fn world_delete_selected_dataset_and_run_fetches_next_details() {
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.nav(Route::World);

    // Datasets: only wds_arena episodes loaded initially; deleting it auto-selects & loads wds_breakout.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Datasets, cx));
    assert_eq!(
        h.read(|t| t.world.selected_dataset_id.as_deref().map(str::to_string)),
        Some("wds_arena".into())
    );
    assert!(h.read(|t| !t.world.episodes.contains_key("wds_breakout")));
    h.drive_settle(|t, _, cx| t.world_delete_dataset("wds_arena".into(), cx));
    assert_eq!(
        h.read(|t| t.world.selected_dataset_id.as_deref().map(str::to_string)),
        Some("wds_breakout".into())
    );
    assert!(
        h.read(|t| t.world.episodes.get("wds_breakout").and_then(|l| l.ready()).is_some()),
        "auto-selected next dataset must fetch its episodes immediately"
    );

    // Runs: stop wrun_c303, verify wrun_b202 metrics aren't loaded yet, delete wrun_c303 -> fetches wrun_b202.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    assert_eq!(h.read(|t| t.world.selected_run_id.as_deref().map(str::to_string)), Some("wrun_c303".into()));
    assert!(h.read(|t| !t.world.run_metrics.contains_key("wrun_b202")));
    h.drive_settle(|t, _, cx| t.world_stop_run("wrun_c303".into(), cx));
    h.drive_settle(|t, _, cx| t.world_delete_run("wrun_c303".into(), cx));
    assert_eq!(h.read(|t| t.world.selected_run_id.as_deref().map(str::to_string)), Some("wrun_b202".into()));
    assert!(
        h.read(|t| t.world.run_metrics.get("wrun_b202").and_then(|l| l.ready()).is_some()),
        "auto-selected next run must fetch its metrics immediately"
    );
}

#[test]
fn world_live_run_polling_updates_progress_refreshes_models_on_completion_and_stops() {
    let api = WorldSpyBackend::new(true);
    let mut h = AppHarness::open_api_keys(api.clone(), 1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));

    // Seed an active run progression (epoch 18 -> epoch 25) and verify poll updates run + selected metrics.
    let mut runs_progressed = api.inner.world_runs().unwrap();
    runs_progressed.runs[0].epoch = 25;
    *api.runs_override.lock().unwrap() = Some(runs_progressed.clone());
    let metrics_before = api.metrics_poll_count.load(Ordering::SeqCst);
    h.drive_settle(|t, _, cx| {
        t.world_pump(20, cx);
    });
    assert_eq!(h.read(|t| t.world.runs.ready().unwrap().runs[0].epoch), 25);
    assert!(api.metrics_poll_count.load(Ordering::SeqCst) > metrics_before);

    // Now transition the active run to Completed and add a newly trained model on the server.
    let mut runs_done = runs_progressed;
    runs_done.runs[0].status = RunStatus::Completed;
    runs_done.runs[0].epoch = 50;
    runs_done.runs[0].model_id = Some("wm_new_trained".into());
    *api.runs_override.lock().unwrap() = Some(runs_done);

    let mut models_next = api.inner.world_models().unwrap();
    let mut new_model: WorldModel = models_next.models[0].clone();
    new_model.id = "wm_new_trained".into();
    new_model.name = "fresh-world-s".into();
    models_next.models.insert(0, new_model);
    *api.models_override.lock().unwrap() = Some(models_next);

    let metrics_before_done = api.metrics_poll_count.load(Ordering::SeqCst);
    h.drive_settle(|t, _, cx| {
        t.world_pump(40, cx);
    });
    assert_eq!(h.read(|t| t.world.runs.ready().unwrap().runs[0].status), RunStatus::Completed);
    assert!(
        h.read(|t| t.world.models.ready().unwrap().models.iter().any(|m| m.id == "wm_new_trained")),
        "completing a world run must refresh world.models automatically"
    );
    assert!(
        api.metrics_poll_count.load(Ordering::SeqCst) > metrics_before_done,
        "completing the selected world run must refresh its final metrics"
    );

    // Once no runs remain active, subsequent pump ticks stop polling world_runs automatically.
    let runs_polls_after_done = api.runs_poll_count.load(Ordering::SeqCst);
    h.drive_settle(|t, _, cx| {
        t.world_pump(60, cx);
        t.world_pump(80, cx);
    });
    assert_eq!(api.runs_poll_count.load(Ordering::SeqCst), runs_polls_after_done);
}
