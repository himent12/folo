//! World Datasets, Runs, Models E2E tests: rectangular W×H presets & validation, SOTA training
//! knobs (memory/BPTT/self-forcing/terminal/RAM/flip/VAE), cloud compute selector, rollout/ACS
//! diagnostic charts, mid-run checkpoint Playground launch, and live polling.

use std::sync::atomic::Ordering;

use crate::api::{
    Backend, CloudPhase, RunStatus, WorldAction, WorldEpoch, WorldExportFormat, WorldHorizonMetric,
    WorldLoss, WorldModel, WorldModelList, WorldRunMetrics,
};
use crate::app::Route;
use crate::app::test_helpers::AppHarness;
use crate::screens::world::{is_eval_world_epoch, latest_eval_world_epoch, world_acs_eval_points};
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

    // Apply rectangular 128×72 preset + SOTA knobs + cloud compute target (VAE is local-only,
    // so any stale VAE text must be omitted when submitting a cloud run).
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
    assert_eq!(cfg.vae_id, None, "cloud world runs must omit local-only vae_id");
    let compute = cfg.compute.as_ref().expect("cloud compute attached");
    assert_eq!(compute.max_hours, 6.0);
    assert_eq!(cfg.device, "auto");

    // Newly created cloud run is selected, has no local checkpoint until finished, tracks its
    // cloud instance ID for billing/termination polling, and renders diagnostics cleanly.
    let created = h.read(|t| t.world.runs.ready().unwrap().runs[0].clone());
    assert_eq!(created.cloud.as_ref().map(|c| c.phase), Some(CloudPhase::Training));
    assert_eq!(created.config.resolved_size(), [128, 72]);
    assert!(
        !created.has_checkpoint && !created.has_best,
        "running cloud world run must not advertise local checkpoints before completion"
    );
    assert!(
        h.read(|t| t.instances_missing()),
        "cloud world run instance ID must be tracked by FoloApp::run_instance_ids()"
    );
    h.frame();

    // Stopping the cloud world run downloads/publishes its checkpoints.
    h.drive_settle(|t, _, cx| t.world_stop_run(created.id.clone(), cx));
    let stopped = h.read(|t| t.world.runs.ready().unwrap().runs[0].clone());
    assert_eq!(stopped.status, RunStatus::Stopped);
    assert!(
        stopped.has_checkpoint && stopped.has_best,
        "stopped cloud world run should expose checkpoints for Playground testing"
    );

    // Local run with Spatial VAE submits vae_id without cloud compute.
    h.activate_settle("world-run-new-open");
    h.drive_settle(|t, _, cx| {
        let f = t.world.new_run_form.as_mut().unwrap();
        let vae = f.vae_id.clone();
        t.set_text(&vae, "vae_wide_128", cx);
    });
    h.activate_settle("world-run-submit");
    let local_cfg = api.created_runs.lock().unwrap().pop().expect("submitted local VAE run config");
    assert_eq!(local_cfg.vae_id.as_deref(), Some("vae_wide_128"));
    assert!(local_cfg.compute.is_none());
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

#[test]
fn world_diagnostics_handles_sparse_eval_epochs_without_zero_sawtooth() {
    let mk_loss = |flow: f32| WorldLoss { flow, reward: 0.01, done: 0.01, total: flow + 0.003 };
    let mk_rollout = |base_psnr: f32, base_ssim: f32| {
        vec![
            WorldHorizonMetric {
                horizon: 1,
                psnr: Some(base_psnr),
                ssim: base_ssim,
                mse: 0.002,
                delta_l1: 0.01,
            },
            WorldHorizonMetric {
                horizon: 4,
                psnr: Some(base_psnr - 2.1),
                ssim: base_ssim - 0.05,
                mse: 0.004,
                delta_l1: 0.02,
            },
            WorldHorizonMetric {
                horizon: 8,
                psnr: Some(base_psnr - 4.4),
                ssim: base_ssim - 0.11,
                mse: 0.007,
                delta_l1: 0.03,
            },
        ]
    };

    // Simulate `eval_every = 5` across 12 epochs: only epochs 5 and 10 ran validation & rollout.
    let epochs: Vec<WorldEpoch> = (1..=12)
        .map(|ep| {
            let flow = 0.25 - ep as f32 * 0.015;
            if ep == 5 {
                WorldEpoch {
                    epoch: ep,
                    train_loss: mk_loss(flow),
                    val_psnr_1step: Some(25.2),
                    val_ssim_1step: 0.86,
                    copy_last_delta_psnr: Some(2.4),
                    acs_acc: 0.80,
                    acs_div: 0.06,
                    rollout: mk_rollout(25.2, 0.86),
                    duration_s: 3.0,
                }
            } else if ep == 10 {
                WorldEpoch {
                    epoch: ep,
                    train_loss: mk_loss(flow),
                    val_psnr_1step: Some(28.1),
                    val_ssim_1step: 0.91,
                    copy_last_delta_psnr: Some(4.2),
                    acs_acc: 0.92,
                    acs_div: 0.08,
                    rollout: mk_rollout(28.1, 0.91),
                    duration_s: 3.0,
                }
            } else {
                WorldEpoch {
                    epoch: ep,
                    train_loss: mk_loss(flow),
                    val_psnr_1step: None,
                    val_ssim_1step: 0.0,
                    copy_last_delta_psnr: None,
                    acs_acc: 0.0,
                    acs_div: 0.0,
                    rollout: Vec::new(),
                    duration_s: 1.8,
                }
            }
        })
        .collect();

    let metrics = WorldRunMetrics { steps: Vec::new(), epochs };
    assert!(!is_eval_world_epoch(metrics.epochs.last().unwrap()));
    let latest_eval = latest_eval_world_epoch(&metrics).expect("epoch 10 evaluated");
    assert_eq!(latest_eval.epoch, 10);
    assert_eq!(latest_eval.val_psnr_1step, Some(28.1));
    assert_eq!(latest_eval.rollout.len(), 3);

    let acs_pts = world_acs_eval_points(&metrics);
    assert_eq!(acs_pts, vec![(5.0, 80.0), (10.0, 92.0)]);

    // Before the first eval epoch (epochs 1..=3), no eval epoch or ACS points exist.
    let pre_eval = WorldRunMetrics { steps: Vec::new(), epochs: metrics.epochs[..3].to_vec() };
    assert!(latest_eval_world_epoch(&pre_eval).is_none());
    assert!(world_acs_eval_points(&pre_eval).is_empty());

    // Render full Runs screen with sparse metrics (last epoch 12 non-eval) and pre-eval metrics.
    let api = WorldSpyBackend::new(true);
    *api.metrics_override.lock().unwrap() = Some(metrics);
    let mut h = AppHarness::open_api_keys(api.clone(), 1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    h.frame();

    // Verify rendering when no epoch has evaluated yet does not panic or emit stale values.
    h.drive_frame(|t, _, cx| {
        t.world.run_metrics.insert("wrun_c303".into(), crate::store::Load::Ready(pre_eval));
        cx.notify();
    });
}

#[test]
fn world_delete_run_clears_active_run_source_and_vae_input_has_no_model_dropdown() {
    let api = WorldSpyBackend::new(true);
    // Mark a WorldModel as latent_space = true to prove the new-run form never turns WorldModels
    // into a VAE dropdown (`world-run-vae-sel`).
    let mut models_with_latent = api.inner.world_models().unwrap();
    models_with_latent.models[0].latent_space = true;
    *api.models_override.lock().unwrap() = Some(models_with_latent);

    let mut h = AppHarness::open_api_keys(api.clone(), 1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    h.activate_settle("world-run-new-open");
    h.frame();
    assert!(
        !h.is_mounted("world-run-vae-sel"),
        "WorldModel.latent_space must not populate a vae_id dropdown"
    );
    h.activate_settle("world-run-cancel");

    // Launch completed run `wrun_b202` in Playground, then delete `wrun_b202`: active_run_source
    // and its live session must both be cleared and deleted on the backend.
    h.drive_settle(|t, _, cx| t.world_select_run("wrun_b202".into(), cx));
    h.activate_settle("world-run-test-best");
    let sess_id = h.read(|t| t.world.session.as_ref().unwrap().id.clone());
    assert_eq!(h.read(|t| t.world.active_run_source.clone()), Some(("wrun_b202".into(), "best".into())));

    h.drive_settle(|t, _, cx| {
        t.world_set_tab(WorldTab::Runs, cx);
        t.world_delete_run("wrun_b202".into(), cx);
    });
    assert!(h.read(|t| t.world.active_run_source.is_none()));
    assert!(h.read(|t| t.world.session.is_none()));
    assert!(
        api.deleted_sessions.lock().unwrap().iter().any(|id| id == &sess_id),
        "deleting a run backing the active Playground session must close that server session"
    );
}
