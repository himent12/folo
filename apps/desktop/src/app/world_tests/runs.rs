//! World Datasets, Runs, Models E2E tests: rectangular W×H, SOTA knobs, cloud compute,
//! rollout/ACS diagnostics, mid-run checkpoint Playground launch, and live polling.

use std::sync::atomic::Ordering;

use crate::api::*;
use crate::app::Route;
use crate::app::test_helpers::AppHarness;
use crate::screens::world::{is_eval_world_epoch, latest_eval_world_epoch, world_acs_eval_points};
use crate::theme::Mode;
use crate::world::WorldTab;

use super::{WorldSpyBackend, open_world, open_world_spy};

#[test]
fn world_datasets_runs_models_e2e_shortcuts_and_next_selection() {
    let mut h = open_world(1280., 800.);

    // 1. Datasets: generate synthetic, verify episodes, delete, verify next auto-select fetches episodes.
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
        list.iter().find(|d| d.name == "test-arena-mini").unwrap().id.clone()
    });
    h.check(|t| {
        t.world.inspector.dataset == new_ds_id
            && t.world.inspector.page.ready().is_some_and(|p| !p.episodes.is_empty())
    });
    h.drive_settle(|t, _, cx| t.world_delete_dataset(new_ds_id, cx));
    assert_eq!(h.read(|t| t.world.datasets.ready().unwrap().datasets.len()), before_ds);
    assert!(h.read(|t| t.world.selected_dataset_id.as_deref() == Some("wds_arena")
        && t.world.inspector.dataset == "wds_arena"));
    h.drive_settle(|t, _, cx| t.world_delete_dataset("wds_arena".into(), cx));
    h.check(|t| {
        t.world.selected_dataset_id.as_deref() == Some("wds_breakout")
            && t.world.inspector.dataset == "wds_breakout"
            && t.world.inspector.detail.ready().is_some()
    });

    // 2. Form shortcuts scoped to active tab.
    h.activate_settle("world-ds-synth-open");
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Playground, cx));
    assert!(!h.drive(|t, w, cx| t.dismiss_world_form(w, cx)) && !h.drive(|t, _, cx| t.submit_world_form(cx)));
    assert!(h.read(|t| t.world.synth_form.is_some()));
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    h.activate_settle("world-run-new-open");
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Datasets, cx));
    assert!(h.drive(|t, w, cx| t.dismiss_world_form(w, cx)));
    h.check(|t| t.world.synth_form.is_none() && t.world.new_run_form.is_some());
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    assert!(h.drive(|t, w, cx| t.dismiss_world_form(w, cx)));
    h.check(|t| t.world.new_run_form.is_none());

    // 3. Runs: create, stop, delete, and auto-select next run fetches metrics.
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
        let r = runs.iter().find(|r| r.name == "arena-exp-1").unwrap();
        assert_eq!(r.status, RunStatus::Running);
        r.id.clone()
    });
    h.check(|t| t.world.run_metrics.get(&new_run_id).and_then(|l| l.ready()).is_some());
    h.drive_settle(|t, _, cx| t.world_stop_run(new_run_id.clone(), cx));
    h.check(|t| {
        t.world.runs.ready().unwrap().runs.iter().find(|r| r.id == new_run_id).unwrap().status
            == RunStatus::Stopped
    });
    h.drive_settle(|t, _, cx| t.world_delete_run(new_run_id, cx));
    assert!(h.read(|t| t.world.runs.ready().unwrap().runs.len() == before_runs
        && t.world.selected_run_id.as_deref() == Some("wrun_c303")));
    assert!(h.read(|t| !t.world.run_metrics.contains_key("wrun_b202")));
    h.drive_settle(|t, _, cx| t.world_stop_run("wrun_c303".into(), cx));
    h.drive_settle(|t, _, cx| t.world_delete_run("wrun_c303".into(), cx));
    h.check(|t| {
        t.world.selected_run_id.as_deref() == Some("wrun_b202")
            && t.world.run_metrics.get("wrun_b202").and_then(|l| l.ready()).is_some()
    });

    // 4. Models: evaluate, export f16/f32, and open continuous model in Playground.
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Models, cx));
    h.activate_settle("world-model-eval-wm_arena");
    h.check(|t| {
        t.world
            .eval_reports
            .get("wm_arena")
            .and_then(|l| l.ready())
            .is_some_and(|r| r.psnr_1step.is_some() && !r.rollout.is_empty() && r.fps > 0.0)
    });
    for (fmt, msg) in
        [(WorldExportFormat::FoloF16, "Exported folo-f16"), (WorldExportFormat::FoloF32, "Exported folo-f32")]
    {
        h.drive_settle(|t, _, cx| t.world_export_model("wm_arena".into(), fmt, cx));
        h.check(|t| t.toasts.iter().any(|x| x.title.contains(msg)));
    }
    h.activate_settle("world-model-play-wm_drive");
    h.check(|t| {
        t.world.tab == WorldTab::Playground && t.world.session.as_ref().unwrap().model_id == "wm_drive"
    });
    h.drive_settle(|t, _, cx| t.world_step(WorldAction::Continuous(vec![0.25, 0.5]), cx));
    h.check(|t| t.world.session.as_ref().unwrap().step == 1);
}

#[test]
fn world_new_run_amp_wxh_sota_vae_and_cloud_compute_submission() {
    // 1. CPU-only vs AMP-capable server: default false, capability clamp, toggle on.
    let (cpu_api, mut h) = open_world_spy(false, WorldTab::Runs);
    h.activate_settle("world-run-new-open");
    assert!(!h.read(|t| t.world.new_run_form.as_ref().unwrap().amp) && !h.is_mounted("world-run-amp"));
    h.drive(|t, _, _| t.world.new_run_form.as_mut().unwrap().amp = true);
    h.activate_settle("world-run-submit");
    assert!(!cpu_api.created_runs.lock().unwrap().last().unwrap().amp);

    let (api, mut h) = open_world_spy(true, WorldTab::Runs);
    h.activate_settle("world-run-new-open");
    assert!(!h.read(|t| t.world.new_run_form.as_ref().unwrap().amp) && h.is_mounted("world-run-amp"));
    h.activate_settle("world-run-submit");
    assert!(!api.created_runs.lock().unwrap().pop().unwrap().amp);
    h.activate_settle("world-run-new-open");
    h.activate_settle("world-run-amp");
    assert!(h.read(|t| t.world.new_run_form.as_ref().unwrap().amp));
    h.activate_settle("world-run-submit");
    assert!(api.created_runs.lock().unwrap().pop().unwrap().amp);

    // 2. Invalid non-multiple-of-8 width blocks submission; W×H + SOTA + cloud omits local VAE.
    h.activate_settle("world-run-new-open");
    h.drive(|t, _, cx| {
        let wi = t.world.new_run_form.as_ref().unwrap().width_input.clone();
        t.set_text(&wi, "70", cx);
    });
    h.activate_settle("world-run-submit");
    assert!(
        api.created_runs.lock().unwrap().is_empty()
            && h.read(|t| t.world.new_run_form.as_ref().unwrap().width_invalid)
    );

    h.drive_settle(|t, _, cx| {
        t.world_apply_size_preset(128, 72, cx);
        let f = t.world.new_run_form.as_mut().unwrap();
        (
            f.memory_idx,
            f.bptt_idx,
            f.self_forcing_idx,
            f.terminal_oversample_idx,
            f.cache_ram,
            f.flip_augment,
        ) = (2, 2, 3, 2, true, true);
        let (vae, hrs, conn_id) =
            (f.vae_id.clone(), f.hours_input.clone(), t.cloud.connections.ready().unwrap()[0].id.clone());
        f.run_on = Some(conn_id);
        t.set_text(&vae, "vae_wide_128", cx);
        t.set_text(&hrs, "6", cx);
        t.world_sync_compute(cx);
    });
    h.settle();
    assert!(h.read(|t| t.world.new_run_form.as_ref().unwrap().offer.is_some()));

    h.activate_settle("world-run-submit");
    let cfg = api.created_runs.lock().unwrap().pop().unwrap();
    assert_eq!(
        (
            cfg.width,
            cfg.height,
            cfg.imgsz,
            cfg.memory_channels,
            cfg.bptt_steps,
            cfg.self_forcing_prob,
            cfg.terminal_oversample,
            cfg.cache_ram,
            cfg.flip_augment,
            cfg.vae_id.as_deref(),
            cfg.device.as_str()
        ),
        (Some(128), Some(72), 128, 32, 4, Some(0.5), Some(4), true, true, None, "auto")
    );
    assert_eq!(cfg.compute.as_ref().unwrap().max_hours, 6.0);

    let created = h.read(|t| t.world.runs.ready().unwrap().runs[0].clone());
    assert!(
        created.cloud.as_ref().map(|c| c.phase) == Some(CloudPhase::Training)
            && created.config.resolved_size() == [128, 72]
            && !created.has_checkpoint
            && !created.has_best
            && h.read(|t| t.instances_missing())
    );
    h.frame();
    h.drive_settle(|t, _, cx| t.world_stop_run(created.id, cx));
    h.check(|t| {
        let s = &t.world.runs.ready().unwrap().runs[0];
        s.status == RunStatus::Stopped && s.has_checkpoint && s.has_best
    });

    // Local run with Spatial VAE submits vae_id without cloud compute.
    h.activate_settle("world-run-new-open");
    h.drive_settle(|t, _, cx| {
        let vae = t.world.new_run_form.as_ref().unwrap().vae_id.clone();
        t.set_text(&vae, "vae_wide_128", cx);
    });
    h.activate_settle("world-run-submit");
    let local = api.created_runs.lock().unwrap().pop().unwrap();
    assert_eq!((local.vae_id.as_deref(), local.compute.is_none()), (Some("vae_wide_128"), true));
}

#[test]
fn world_diagnostics_mid_run_checkpoints_sparse_eval_and_live_polling() {
    // 1. Mid-run checkpoint Playground launch (best, last, empty models list, completed run, delete cleanup, no VAE dropdown).
    let api = WorldSpyBackend::new(true);
    let mut models_latent = api.inner.world_models().unwrap();
    models_latent.models[0].latent_space = true;
    *api.models_override.lock().unwrap() = Some(models_latent);
    let mut h = AppHarness::open_api_keys(api.clone(), 1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
    h.frame();
    h.activate_settle("world-run-new-open");
    h.frame();
    assert!(!h.is_mounted("world-run-vae-sel"));
    h.activate_settle("world-run-cancel");
    assert_eq!(h.read(|t| t.world.selected_run_id.as_deref().map(str::to_string)), Some("wrun_c303".into()));
    h.assert_keys(&["world-run-test-best", "world-run-test-last", "world-run-play-wrun_c303"]);

    for (btn, want_ckpt) in [("world-run-test-best", "best"), ("world-run-test-last", "last")] {
        h.drive_settle(|t, _, cx| t.world_set_tab(WorldTab::Runs, cx));
        h.activate_settle(btn);
        let req = api.created_session_reqs.lock().unwrap().last().cloned().unwrap();
        assert_eq!(
            (req.model_id.as_str(), req.run_id.as_deref(), req.checkpoint.as_deref()),
            ("", Some("wrun_c303"), Some(want_ckpt))
        );
        h.check(|t| {
            t.world.tab == WorldTab::Playground
                && t.world.session.is_some()
                && t.world.session_frame.is_some()
        });
    }
    *api.models_override.lock().unwrap() = Some(WorldModelList { models: Vec::new() });
    h.drive_frame(|t, _, cx| {
        t.world.models = crate::store::Load::Ready(WorldModelList { models: Vec::new() });
        cx.notify();
    });
    h.assert_keys(&["world-start-session", "world-reset-session"]);

    h.drive_settle(|t, _, cx| {
        t.world_set_tab(WorldTab::Runs, cx);
        t.world_select_run("wrun_b202".into(), cx);
    });
    h.activate_settle("world-run-test-best");
    let sess_id = h.read(|t| t.world.session.as_ref().unwrap().id.clone());
    assert_eq!(h.read(|t| t.world.active_run_source.clone()), Some(("wrun_b202".into(), "best".into())));
    h.drive_settle(|t, _, cx| {
        t.world_set_tab(WorldTab::Runs, cx);
        t.world_delete_run("wrun_b202".into(), cx);
    });
    h.check(|t| t.world.active_run_source.is_none() && t.world.session.is_none());
    assert!(api.deleted_sessions.lock().unwrap().contains(&sess_id));

    // 2. Live run polling updates progress, refreshes models on completion, and stops once idle.
    let (api, mut h) = open_world_spy(true, WorldTab::Runs);
    let mut runs_prog = api.inner.world_runs().unwrap();
    runs_prog.runs[0].epoch = 25;
    *api.runs_override.lock().unwrap() = Some(runs_prog.clone());
    let m0 = api.metrics_poll_count.load(Ordering::SeqCst);
    h.drive_settle(|t, _, cx| {
        t.world_pump(20, cx);
    });
    assert!(
        h.read(|t| t.world.runs.ready().unwrap().runs[0].epoch == 25)
            && api.metrics_poll_count.load(Ordering::SeqCst) > m0
    );

    let mut runs_done = runs_prog;
    (runs_done.runs[0].status, runs_done.runs[0].epoch, runs_done.runs[0].model_id) =
        (RunStatus::Completed, 50, Some("wm_new_trained".into()));
    *api.runs_override.lock().unwrap() = Some(runs_done);
    let mut models_next = api.inner.world_models().unwrap();
    let mut nm = models_next.models[0].clone();
    (nm.id, nm.name) = ("wm_new_trained".into(), "fresh-world-s".into());
    models_next.models.insert(0, nm);
    *api.models_override.lock().unwrap() = Some(models_next);
    let m1 = api.metrics_poll_count.load(Ordering::SeqCst);
    h.drive_settle(|t, _, cx| {
        t.world_pump(40, cx);
    });
    h.check(|t| {
        t.world.runs.ready().unwrap().runs[0].status == RunStatus::Completed
            && t.world.models.ready().unwrap().models.iter().any(|m| m.id == "wm_new_trained")
    });
    assert!(api.metrics_poll_count.load(Ordering::SeqCst) > m1);
    let r_after = api.runs_poll_count.load(Ordering::SeqCst);
    h.drive_settle(|t, _, cx| {
        t.world_pump(60, cx);
        t.world_pump(80, cx);
    });
    assert_eq!(api.runs_poll_count.load(Ordering::SeqCst), r_after);

    // 3. Sparse eval epochs skip non-eval epochs without zero-sawtooth.
    let mk_h =
        |h, psnr, ssim| WorldHorizonMetric { horizon: h, psnr: Some(psnr), ssim, mse: 0.002, delta_l1: 0.01 };
    let epochs: Vec<WorldEpoch> = (1..=12)
        .map(|ep| {
            let flow = 0.25 - ep as f32 * 0.015;
            let eval = match ep {
                5 => Some((25.2, 0.86, 2.4, 0.80)),
                10 => Some((28.1, 0.91, 4.2, 0.92)),
                _ => None,
            };
            WorldEpoch {
                epoch: ep,
                train_loss: WorldLoss { flow, reward: 0.01, done: 0.01, total: flow + 0.003 },
                val_psnr_1step: eval.map(|e| e.0),
                val_ssim_1step: eval.map_or(0.0, |e| e.1),
                copy_last_delta_psnr: eval.map(|e| e.2),
                acs_acc: eval.map_or(0.0, |e| e.3),
                acs_div: eval.map_or(0.0, |_| 0.07),
                rollout: eval.map_or_else(Vec::new, |e| {
                    vec![mk_h(1, e.0, e.1), mk_h(4, e.0 - 2.1, e.1 - 0.05), mk_h(8, e.0 - 4.4, e.1 - 0.11)]
                }),
                duration_s: 2.0,
            }
        })
        .collect();
    let metrics = WorldRunMetrics { steps: Vec::new(), epochs };
    assert!(!is_eval_world_epoch(metrics.epochs.last().unwrap()));
    assert_eq!(
        latest_eval_world_epoch(&metrics).map(|e| (e.epoch, e.val_psnr_1step, e.rollout.len())),
        Some((10, Some(28.1), 3))
    );
    assert_eq!(world_acs_eval_points(&metrics), vec![(5.0, 80.0), (10.0, 92.0)]);
    let pre_eval = WorldRunMetrics { steps: Vec::new(), epochs: metrics.epochs[..3].to_vec() };
    assert!(latest_eval_world_epoch(&pre_eval).is_none() && world_acs_eval_points(&pre_eval).is_empty());

    *api.metrics_override.lock().unwrap() = Some(metrics);
    h.drive_frame(|t, _, cx| {
        t.world.run_metrics.insert("wrun_c303".into(), crate::store::Load::Ready(pre_eval));
        cx.notify();
    });
}
