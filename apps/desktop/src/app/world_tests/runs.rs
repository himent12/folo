//! World Datasets, Runs, Models E2E tests: rectangular W×H, SOTA knobs, cloud compute,
//! rollout/ACS diagnostics, mid-run checkpoint Playground launch, and live polling.

use std::sync::atomic::Ordering;

use crate::api::*;
use crate::app::Route;
use crate::app::test_helpers::{AppHarness, assert_sprites_unclipped, glyphs_in, quads_in, sp, sprites_in};
use crate::screens::world::{
    WORLD_SOLVER_LABELS, is_eval_world_epoch, latest_eval_world_epoch, world_acs_eval_points,
};
use crate::store::Load;
use crate::theme::Mode;
use crate::world::{WORLD_SOLVERS, WorldTab};

use super::{CallGate, WorldSpyBackend, open_world, open_world_spy};

#[test]
fn world_datasets_runs_models_e2e_shortcuts_and_next_selection() {
    let mut h = open_world(1280., 800.);

    // 1. Datasets: generate synthetic, verify episodes, delete, verify next auto-select fetches episodes.
    h.world_tab(WorldTab::Datasets);
    let before_ds = h.read(|t| t.world.datasets.ready().unwrap().datasets.len());
    h.activate_settle("world-ds-synth-open");
    h.set_input(|t| t.world.synth_form.as_ref().unwrap().name.clone(), "test-arena-mini");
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
    h.act_settle(|t, cx| t.world_delete_dataset(new_ds_id, cx));
    assert_eq!(h.read(|t| t.world.datasets.ready().unwrap().datasets.len()), before_ds);
    assert!(h.read(|t| t.world.selected_dataset_id.as_deref() == Some("wds_arena")
        && t.world.inspector.dataset == "wds_arena"));
    h.act_settle(|t, cx| t.world_delete_dataset("wds_arena".into(), cx));
    h.check(|t| {
        t.world.selected_dataset_id.as_deref() == Some("wds_breakout")
            && t.world.inspector.dataset == "wds_breakout"
            && t.world.inspector.detail.ready().is_some()
    });

    // 2. Form shortcuts scoped to active tab.
    h.activate_settle("world-ds-synth-open");
    h.world_tab(WorldTab::Playground);
    assert!(!h.drive(|t, w, cx| t.dismiss_world_form(w, cx)) && !h.drive(|t, _, cx| t.submit_world_form(cx)));
    assert!(h.read(|t| t.world.synth_form.is_some()));
    h.world_tab(WorldTab::Runs);
    h.activate_settle("world-run-new-open");
    h.world_tab(WorldTab::Datasets);
    assert!(h.drive(|t, w, cx| t.dismiss_world_form(w, cx)));
    h.check(|t| t.world.synth_form.is_none() && t.world.new_run_form.is_some());
    h.world_tab(WorldTab::Runs);
    assert!(h.drive(|t, w, cx| t.dismiss_world_form(w, cx)));
    h.check(|t| t.world.new_run_form.is_none());

    // 3. Runs: create, stop, delete, and auto-select next run fetches metrics.
    let before_runs = h.read(|t| t.world_runs().len());
    h.activate_settle("world-run-new-open");
    h.set_input(|t| t.world_run_form().name.clone(), "arena-exp-1");
    h.activate_settle("world-run-submit");
    let new_run_id = h.read(|t| {
        let runs = t.world_runs();
        assert_eq!(runs.len(), before_runs + 1);
        let r = runs.iter().find(|r| r.name == "arena-exp-1").unwrap();
        assert_eq!(r.status, RunStatus::Running);
        r.id.clone()
    });
    h.check(|t| t.world.run_metrics.get(&new_run_id).and_then(|l| l.ready()).is_some());
    h.act_settle(|t, cx| t.world_stop_run(new_run_id.clone(), cx));
    h.check(|t| t.world_runs().iter().find(|r| r.id == new_run_id).unwrap().status == RunStatus::Stopped);
    h.act_settle(|t, cx| t.world_delete_run(new_run_id, cx));
    assert!(
        h.read(|t| t.world_runs().len() == before_runs
            && t.world.selected_run_id.as_deref() == Some("wrun_c303"))
    );
    assert!(h.read(|t| !t.world.run_metrics.contains_key("wrun_b202")));
    h.act_settle(|t, cx| t.world_stop_run("wrun_c303".into(), cx));
    h.act_settle(|t, cx| t.world_delete_run("wrun_c303".into(), cx));
    h.check(|t| {
        t.world.selected_run_id.as_deref() == Some("wrun_b202")
            && t.world.run_metrics.get("wrun_b202").and_then(|l| l.ready()).is_some()
    });

    // 4. Models: evaluate, export f16/f32, and open continuous model in Playground.
    h.world_tab(WorldTab::Models);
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
        h.act_settle(|t, cx| t.world_export_model("wm_arena".into(), fmt, cx));
        h.check(|t| t.toasts.iter().any(|x| x.title.contains(msg)));
    }
    h.activate_settle("world-model-play-wm_drive");
    h.check(|t| t.world.tab == WorldTab::Playground && t.world_session().model_id == "wm_drive");
    h.act_settle(|t, cx| t.world_step(WorldAction::Continuous(vec![0.25, 0.5]), cx));
    h.check(|t| t.world_session().step == 1);
}

#[test]
fn world_new_run_amp_wxh_sota_vae_and_cloud_compute_submission() {
    // 1. CPU-only vs AMP-capable server: default false, capability clamp, toggle on.
    let (cpu_api, mut h) = open_world_spy(false, WorldTab::Runs);
    h.activate_settle("world-run-new-open");
    assert!(!h.read(|t| t.world_run_form().amp) && !h.is_mounted("world-run-amp"));
    h.act(|t, _| t.world.new_run_form.as_mut().unwrap().amp = true);
    h.activate_settle("world-run-submit");
    assert!(!cpu_api.created_runs.lock().unwrap().last().unwrap().amp);

    let (api, mut h) = open_world_spy(true, WorldTab::Runs);
    h.activate_settle("world-run-new-open");
    assert!(!h.read(|t| t.world_run_form().amp) && h.is_mounted("world-run-amp"));
    h.activate_settle("world-run-submit");
    assert!(!api.created_runs.lock().unwrap().pop().unwrap().amp);
    h.activate_settle("world-run-new-open");
    h.activate_settle("world-run-amp");
    assert!(h.read(|t| t.world_run_form().amp));
    h.activate_settle("world-run-submit");
    assert!(api.created_runs.lock().unwrap().pop().unwrap().amp);

    // 2. Invalid non-multiple-of-8 width blocks submission; W×H + SOTA + cloud omits local VAE.
    h.activate_settle("world-run-new-open");
    h.set_input(|t| t.world_run_form().width_input.clone(), "70");
    h.activate_settle("world-run-submit");
    assert!(api.created_runs.lock().unwrap().is_empty() && h.read(|t| t.world_run_form().width_invalid));

    h.act_settle(|t, cx| {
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
    assert!(h.read(|t| t.world_run_form().offer.is_some()));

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

    let created = h.read(|t| t.world_runs()[0].clone());
    assert!(
        created.cloud.as_ref().map(|c| c.phase) == Some(CloudPhase::Training)
            && created.config.resolved_size() == [128, 72]
            && !created.has_checkpoint
            && !created.has_best
            && h.read(|t| t.instances_missing())
    );
    h.frame();
    h.act_settle(|t, cx| t.world_stop_run(created.id, cx));
    h.check(|t| {
        let s = &t.world_runs()[0];
        s.status == RunStatus::Stopped && s.has_checkpoint && s.has_best
    });

    // Local run with Spatial VAE submits vae_id without cloud compute.
    h.activate_settle("world-run-new-open");
    h.set_input(|t| t.world_run_form().vae_id.clone(), "vae_wide_128");
    h.settle();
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
    h.world_tab(WorldTab::Runs);
    h.frame();
    h.activate_settle("world-run-new-open");
    h.frame();
    assert!(!h.is_mounted("world-run-vae-sel"));
    h.activate_settle("world-run-cancel");
    assert_eq!(h.read(|t| t.world.selected_run_id.as_deref().map(str::to_string)), Some("wrun_c303".into()));
    h.assert_keys(&["world-run-test-best", "world-run-test-last", "world-run-play-wrun_c303"]);

    for (btn, want_ckpt) in [("world-run-test-best", "best"), ("world-run-test-last", "last")] {
        h.world_tab(WorldTab::Runs);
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
    h.mutate_frame(|t| t.world.models = crate::store::Load::Ready(WorldModelList { models: Vec::new() }));
    h.assert_keys(&["world-start-session", "world-reset-session"]);

    h.act_settle(|t, cx| {
        t.world_set_tab(WorldTab::Runs, cx);
        t.world_select_run("wrun_b202".into(), cx);
    });
    h.activate_settle("world-run-test-best");
    let sess_id = h.read(|t| t.world_session().id.clone());
    assert_eq!(h.read(|t| t.world.active_run_source.clone()), Some(("wrun_b202".into(), "best".into())));
    h.act_settle(|t, cx| {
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
    h.act_settle(|t, cx| {
        t.world_pump(20, cx);
    });
    assert!(h.read(|t| t.world_runs()[0].epoch == 25) && api.metrics_poll_count.load(Ordering::SeqCst) > m0);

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
    h.act_settle(|t, cx| {
        t.world_pump(40, cx);
    });
    h.check(|t| {
        t.world_runs()[0].status == RunStatus::Completed
            && t.world.models.ready().unwrap().models.iter().any(|m| m.id == "wm_new_trained")
    });
    assert!(api.metrics_poll_count.load(Ordering::SeqCst) > m1);
    let r_after = api.runs_poll_count.load(Ordering::SeqCst);
    h.act_settle(|t, cx| {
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
    h.mutate_frame(|t| {
        t.world.run_metrics.insert("wrun_c303".into(), crate::store::Load::Ready(pre_eval));
    });
}

#[test]
fn world_new_run_invalid_inputs_render_danger_border_and_unipc2_solver() {
    let (api, mut h) = open_world_spy(true, WorldTab::Runs);
    let danger = h.theme(|t| t.danger_solid);

    h.activate_settle("world-run-new-open");
    h.act_settle(|t, cx| {
        let conn_id = t.cloud.connections.ready().unwrap()[0].id.clone();
        t.world.new_run_form.as_mut().unwrap().run_on = Some(conn_id);
        t.world_sync_compute(cx);
    });
    h.frame();

    let danger_box_widths = |h: &mut AppHarness| -> Vec<f32> {
        let mut seen = Vec::new();
        for q in quads_in(h.scene(), |q| q.border_color == danger) {
            if !seen.contains(&q.bounds) {
                seen.push(q.bounds);
            }
        }
        seen.into_iter().map(|b| sp(b.size.width)).collect()
    };
    assert!(danger_box_widths(&mut h).is_empty(), "valid form should have no danger borders");

    // 1. Invalid width, height, and cloud stop-after hours each paint a danger_solid border.
    h.set_input(|t| t.world_run_form().width_input.clone(), "70");
    h.frame();
    let w_bad = danger_box_widths(&mut h);
    assert_eq!(w_bad.len(), 1);
    assert!((w_bad[0] - 72.).abs() <= 1.5, "width box border width: {w_bad:?}");

    h.set_input(|t| t.world_run_form().height_input.clone(), "65");
    h.frame();
    assert_eq!(danger_box_widths(&mut h).len(), 2);

    h.set_input(|t| t.world_run_form().hours_input.clone(), "0");
    h.frame();
    let all_bad = danger_box_widths(&mut h);
    assert_eq!(all_bad.len(), 3);
    assert!(all_bad.iter().any(|&w| (w - 76.).abs() <= 1.5), "hours box border width: {all_bad:?}");

    // Even when focused, an invalid numeric field retains its danger border.
    h.drive_frame(|t, w, cx| {
        let fh = folo_ui::Focusable::focus_handle(t.world_run_form().width_input.read(cx), cx);
        w.focus(&fh);
    });
    assert_eq!(danger_box_widths(&mut h).len(), 3);

    // Invalid numeric inputs keep proportional SANS (never flip to MONO on validation errors).
    let mut hf = AppHarness::open_fonts(1280., 800.);
    hf.nav(Route::World);
    hf.world_tab(WorldTab::Runs);
    hf.activate_settle("world-run-new-open");
    let measure_invalid_width_span = |h: &mut AppHarness, val: &str| -> f32 {
        h.set_input(|t| t.world_run_form().width_input.clone(), val);
        h.frame();
        let scene = h.scene();
        let box_q = quads_in(scene, |q| q.border_color == danger)
            .into_iter()
            .find(|q| (sp(q.bounds.size.width) - 72.).abs() <= 1.5)
            .expect("invalid width_box danger quad")
            .bounds;
        let xs: Vec<f32> = glyphs_in(scene, |g| {
            g.bounds.origin.x >= box_q.origin.x
                && g.bounds.right() <= box_q.right()
                && g.bounds.origin.y >= box_q.origin.y
                && g.bounds.bottom() <= box_q.bottom()
        })
        .into_iter()
        .flat_map(|g| [sp(g.bounds.origin.x), sp(g.bounds.right())])
        .collect();
        let lo = xs.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        hi - lo
    };
    let span_i = measure_invalid_width_span(&mut hf, "iii");
    let span_w = measure_invalid_width_span(&mut hf, "www");
    assert!(
        span_w > span_i * 1.5,
        "invalid width input should stay proportional SANS, not MONO (iii={span_i:.1}, www={span_w:.1})"
    );

    // Restoring valid inputs clears every danger border.
    h.set_input(|t| t.world_run_form().width_input.clone(), "64");
    h.set_input(|t| t.world_run_form().height_input.clone(), "64");
    h.set_input(|t| t.world_run_form().hours_input.clone(), "12");
    h.frame();
    assert!(danger_box_widths(&mut h).is_empty());

    // 2. New World Run solver picker exposes all WORLD_SOLVERS including UniPc2.
    assert!(WORLD_SOLVER_LABELS.iter().copied().eq(WORLD_SOLVERS.iter().map(|s| s.label())));
    h.focus("world-run-solver");
    h.press_settle("end");
    assert_eq!(h.read(|t| WORLD_SOLVERS[t.world_run_form().solver_idx]), WorldOdeSolver::UniPc2);
    h.activate_settle("world-run-submit");
    assert_eq!(api.created_runs.lock().unwrap().pop().unwrap().solver, WorldOdeSolver::UniPc2);
}

#[test]
fn world_run_diagnostics_failed_metrics_shows_retry_and_recovers() {
    let api = WorldSpyBackend::new(true);
    api.fail_next_run_metrics.store(true, Ordering::SeqCst);
    let mut h = AppHarness::open_api_keys(api.clone(), 1280., 800., Mode::Dark);
    h.nav(Route::World);
    h.world_tab(WorldTab::Runs);
    h.frame();

    let run_id = h.read(|t| t.world.selected_run_id.clone().unwrap());
    assert!(matches!(h.read(|t| t.world.run_metrics.get(&run_id).cloned()), Some(Load::Failed(_))));
    h.assert_mounted(&["world-rm-retry"]);
    assert_sprites_unclipped(sprites_in(h.scene(), |_| true), Some(1280.), "Diagnostics error retry");

    // A second failure keeps the Retry button mounted.
    let polls_before = api.metrics_poll_count.load(Ordering::SeqCst);
    api.fail_next_run_metrics.store(true, Ordering::SeqCst);
    h.activate_settle("world-rm-retry");
    assert_eq!(api.metrics_poll_count.load(Ordering::SeqCst), polls_before + 1);
    assert!(matches!(h.read(|t| t.world.run_metrics.get(&run_id).cloned()), Some(Load::Failed(_))));
    h.assert_mounted(&["world-rm-retry"]);

    // Successful retry loads diagnostics and removes the Retry button.
    h.activate_settle("world-rm-retry");
    assert_eq!(api.metrics_poll_count.load(Ordering::SeqCst), polls_before + 2);
    assert!(h.read(|t| t.world.run_metrics.get(&run_id).and_then(|l| l.ready()).is_some()));
    assert!(!h.is_mounted("world-rm-retry"));

    // Guard: retrying a Ready run or a missing/unknown run is a clean no-op.
    let polls_ready = api.metrics_poll_count.load(Ordering::SeqCst);
    h.act_settle(|t, cx| {
        t.retry_world_run_metrics(&run_id, cx);
        t.retry_world_run_metrics("wrun_nonexistent", cx);
    });
    assert_eq!(api.metrics_poll_count.load(Ordering::SeqCst), polls_ready);
}

#[test]
fn completion_during_a_background_read_updates_cached_metrics_after_switching_runs() {
    let (api, mut h) = open_world_spy(true, WorldTab::Runs);
    let id = "wrun_c303";
    let mut runs = api.inner.world_runs().unwrap();
    let run = runs.runs.iter_mut().find(|r| r.id == id).unwrap();
    assert!(run.status.is_active());
    run.status = RunStatus::Completed;
    let mut stale = api.inner.world_run_metrics(id).unwrap();
    let final_len = stale.epochs.len();
    assert!(final_len > 1);
    stale.epochs.truncate(1);

    h.act_settle(|t, cx| t.world_select_run("wrun_b202".into(), cx));
    let release = CallGate::hold(&api.metrics_gate, &mut h, |t, cx| {
        t.refresh_world_run_metrics(id, cx);
    });
    let before = api.metrics_poll_count.load(Ordering::SeqCst);
    *api.metrics_override.lock().unwrap() = Some(stale);
    *api.runs_override.lock().unwrap() = Some(runs);
    h.step_cx(1, |t, cx| t.poll_world_active_runs(cx));
    assert!(h.upd(|t| t.world.metrics_refresh_queued.contains(id)));
    h.step_cx(1, |t, cx| t.refresh_world_run_metrics(id, cx));
    assert_eq!(api.metrics_poll_count.load(Ordering::SeqCst), before);
    release.send(()).unwrap();
    h.settle();
    assert_eq!(api.metrics_poll_count.load(Ordering::SeqCst), before + 1);
    h.check(|t| {
        t.world.run_metrics[id].ready().unwrap().epochs.len() == final_len
            && t.world.metrics_refresh_queued.is_empty()
            && t.world.metrics_polling.is_empty()
    });
}

#[test]
fn failed_final_refresh_keeps_the_chart_and_offers_retry_after_polling_stops() {
    let (api, mut h) = open_world_spy(true, WorldTab::Runs);
    let id = "wrun_c303";
    let mut runs = api.inner.world_runs().unwrap();
    runs.runs.iter_mut().find(|r| r.id == id).unwrap().status = RunStatus::Completed;
    *api.runs_override.lock().unwrap() = Some(runs);
    let mut old = api.inner.world_run_metrics(id).unwrap();
    let final_len = old.epochs.len();
    assert!(final_len > 1);
    old.epochs.truncate(1);
    let release = CallGate::hold(&api.metrics_gate, &mut h, |t, cx| {
        t.refresh_world_run_metrics(id, cx);
    });
    h.step_cx(1, |t, cx| t.poll_world_active_runs(cx));
    assert!(h.upd(|t| t.world.metrics_refresh_queued.contains(id)));
    // The in-flight read returns old data. Only the queued final read fails.
    *api.metrics_override.lock().unwrap() = Some(old);
    api.fail_next_run_metrics.store(true, Ordering::SeqCst);
    release.send(()).unwrap();
    h.settle();
    h.check(|t| {
        !t.world.has_active_run()
            && t.world.metrics_stale.contains(id)
            && t.world.run_metrics[id].ready().unwrap().epochs.len() == 1
    });
    h.assert_mounted(&["world-rm-retry"]);
    api.fail_next_run_metrics.store(true, Ordering::SeqCst);
    h.activate_settle("world-rm-retry");
    h.assert_mounted(&["world-rm-retry"]);
    h.check(|t| t.world.run_metrics[id].ready().unwrap().epochs.len() == 1);
    h.activate_settle("world-rm-retry");
    h.check(|t| {
        !t.world.metrics_stale.contains(id)
            && t.world.run_metrics[id].ready().unwrap().epochs.len() == final_len
    });
    assert!(!h.is_mounted("world-rm-retry"));
}

#[test]
fn a_run_created_during_the_initial_list_read_survives_the_delayed_empty_reply() {
    let (api, mut h) = open_world_spy(true, WorldTab::Runs);
    let previous = h.read(|t| t.world_runs().len());
    let polls = api.runs_poll_count.load(Ordering::SeqCst);
    *api.runs_override.lock().unwrap() = Some(WorldRunList { runs: vec![] });
    let release = CallGate::hold(&api.runs_gate, &mut h, |t, cx| {
        t.world.runs = Load::Idle;
        t.world.selected_run_id = None;
        t.ensure_world(cx);
    });
    *api.runs_override.lock().unwrap() = None;
    h.step_held(1, |t, w, cx| t.world_open_new_run_form(w, cx));
    h.step_cx(1, |t, cx| t.world_submit_new_run_form(cx));
    let id = h.upd(|t| t.world.selected_run_id.clone()).expect("new run is selected");
    assert!(h.upd(|t| t.world_runs().iter().any(|r| r.id == id)));
    // If the new run stops before the first full list arrives there may be no
    // more automatic polls. A failed reconciliation must stay recoverable.
    h.step_cx(1, |t, cx| t.world_stop_run(id.clone(), cx));
    api.fail_next_runs.store(true, Ordering::SeqCst);
    release.send(()).unwrap();
    h.settle();
    assert_eq!(api.runs_poll_count.load(Ordering::SeqCst), polls + 2);
    h.check(|t| t.world.runs_stale && !t.world.has_active_run() && t.world_runs()[0].id == id);
    h.assert_mounted(&["world-runs-retry"]);
    h.activate_settle("world-runs-retry");
    assert_eq!(api.runs_poll_count.load(Ordering::SeqCst), polls + 3);
    assert!(!h.is_mounted("world-runs-retry"));
    h.check(|t| {
        !t.world.runs_stale
            && t.world_runs().len() == previous + 1
            && t.world_runs().iter().any(|r| r.id == id)
            && t.world.selected_run_id.as_ref() == Some(&id)
            && t.world.run_metrics[&id].ready().is_some()
    });
}

#[test]
fn a_poll_started_before_deletion_cannot_restore_a_removed_world_run() {
    let (api, mut h) = open_world_spy(true, WorldTab::Runs);
    let deleted = "wrun_b202";
    h.act_settle(|t, cx| t.world_select_run(deleted.into(), cx));
    let mut snapshot = api.inner.world_runs().unwrap();
    snapshot.runs[0].status = RunStatus::Completed;
    *api.runs_override.lock().unwrap() = Some(snapshot.clone());
    let before = api.runs_poll_count.load(Ordering::SeqCst);
    let release = CallGate::hold(&api.runs_gate, &mut h, |t, cx| t.poll_world_active_runs(cx));
    h.step_cx(1, |t, cx| t.world_delete_run(deleted.into(), cx));
    assert!(h.upd(|t| t.world_runs().iter().all(|r| r.id != deleted)));
    snapshot.runs.retain(|r| r.id != deleted);
    *api.runs_override.lock().unwrap() = Some(snapshot);
    release.send(()).unwrap();
    h.settle();
    assert_eq!(api.runs_poll_count.load(Ordering::SeqCst), before + 2);
    h.check(|t| {
        !t.world.has_active_run()
            && !t.world.runs_polling
            && t.world_runs().iter().all(|r| r.id != deleted)
            && t.world.selected_run_id.as_deref() == Some(t.world_runs()[0].id.as_str())
            && !t.world.run_metrics.contains_key(deleted)
    });
}

#[test]
fn world_run_metrics_retry_coordinates_with_loading_selection_refresh_and_delete() {
    let (api, mut h) = open_world_spy(true, WorldTab::Runs);
    let run_a = "wrun_c303".to_string();
    let run_b = "wrun_b202".to_string();
    assert_eq!(h.read(|t| t.world.selected_run_id.clone()), Some(run_a.clone()));

    // 1. Gated retry transitions immediately to Load::Loading (unmounting world-rm-retry),
    //    suppresses duplicate retry and live refresh, and switching runs does not leak metrics.
    h.mutate_frame(|t| {
        t.world.run_metrics.insert(run_a.clone(), Load::Failed(ApiError::new("internal", "boom")));
    });
    h.assert_mounted(&["world-rm-retry"]);
    let polls0 = api.metrics_poll_count.load(Ordering::SeqCst);
    let release_retry = CallGate::hold(&api.metrics_gate, &mut h, |t, cx| {
        t.retry_world_run_metrics("wrun_c303", cx);
    });
    h.frame();
    assert!(matches!(h.upd(|t| t.world.run_metrics.get(&run_a).cloned()), Some(Load::Loading)));
    assert!(
        !h.update(|t, w, _| t.focus.borrow().get("world-rm-retry").is_some_and(|fh| w.is_focus_mounted(fh)))
    );
    assert_eq!(api.metrics_poll_count.load(Ordering::SeqCst), polls0 + 1);

    // Second retry while Loading no-ops; live poll while Loading queues a follow-up refresh
    // without issuing an immediate duplicate request.
    h.step_cx(1, |t, cx| {
        t.retry_world_run_metrics("wrun_c303", cx);
        t.refresh_world_run_metrics("wrun_c303", cx);
    });
    assert_eq!(api.metrics_poll_count.load(Ordering::SeqCst), polls0 + 1);
    assert!(h.upd(|t| t.world.metrics_refresh_queued.contains(&run_a)));

    // Switching to wrun_b202 while wrun_c303's retry is gated loads wrun_b202 independently without leak.
    let mut b_metrics = api.inner.world_run_metrics(&run_b).unwrap();
    b_metrics.epochs.truncate(1);
    let a_metrics = api.inner.world_run_metrics(&run_a).unwrap();
    let mut a_stale = a_metrics.clone();
    a_stale.epochs.truncate(2);
    assert!(a_metrics.epochs.len() > a_stale.epochs.len() && a_stale.epochs.len() > b_metrics.epochs.len());
    *api.metrics_override.lock().unwrap() = Some(b_metrics.clone());
    h.step_cx(1, |t, cx| t.world_select_run(run_b.clone(), cx));
    assert_eq!(
        h.upd(|t| t.world.run_metrics.get(&run_b).and_then(|l| l.ready()).map(|m| m.epochs.len())),
        Some(1)
    );
    // Releasing wrun_c303's retry lands a_stale, then immediately fires the queued follow-up refresh
    // so final epochs are never dropped when a run finishes mid-load.
    let before_release = api.metrics_poll_count.load(Ordering::SeqCst);
    *api.metrics_override.lock().unwrap() = Some(a_stale);
    release_retry.send(()).unwrap();
    h.settle();
    assert_eq!(api.metrics_poll_count.load(Ordering::SeqCst), before_release + 1);
    assert_eq!(
        h.read(|t| (
            t.world.run_metrics.get(&run_a).and_then(|l| l.ready()).map(|m| m.epochs.len()),
            t.world.run_metrics.get(&run_b).and_then(|l| l.ready()).map(|m| m.epochs.len()),
            t.world.metrics_refresh_queued.is_empty(),
        )),
        (Some(a_metrics.epochs.len()), Some(1), true)
    );
    // 2. Older failing live poll finishing after user clicks Retry cannot clobber Load::Loading or Ready.
    h.act_settle(|t, cx| t.world_select_run(run_a.clone(), cx));
    h.mutate_frame(|t| {
        t.world.run_metrics.insert(run_a.clone(), Load::Failed(ApiError::new("internal", "initial fail")));
    });
    let release_stale_poll = CallGate::hold(&api.metrics_gate, &mut h, |t, cx| {
        t.refresh_world_run_metrics("wrun_c303", cx);
    });
    // Now user clicks Retry: supersedes stale poll's ticket and moves to Load::Loading.
    let (entered_retry, release_fresh_retry) = CallGate::arm(&api.metrics_gate);
    h.step_cx(2, |t, cx| t.retry_world_run_metrics("wrun_c303", cx));
    entered_retry
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("fresh retry reached gate within 5s");
    assert!(matches!(h.upd(|t| t.world.run_metrics.get(&run_a).cloned()), Some(Load::Loading)));
    // Fail and release the stale poll first: must be ignored so Load::Loading stays intact.
    api.fail_next_run_metrics.store(true, Ordering::SeqCst);
    release_stale_poll.send(()).unwrap();
    h.step_read(1, |_| ());
    assert!(matches!(h.upd(|t| t.world.run_metrics.get(&run_a).cloned()), Some(Load::Loading)));
    // Releasing the fresh retry succeeds cleanly.
    release_fresh_retry.send(()).unwrap();
    h.settle();
    assert!(h.read(|t| t.world.run_metrics.get(&run_a).and_then(|l| l.ready()).is_some()));

    // 3. Deleting a run while a retry is in flight invalidates its ticket and never resurrects metrics.
    h.act_settle(|t, cx| t.world_select_run(run_b.clone(), cx));
    h.mutate_frame(|t| {
        t.world.run_metrics.insert(run_b.clone(), Load::Failed(ApiError::new("internal", "err")));
    });
    let release_deleted_retry = CallGate::hold(&api.metrics_gate, &mut h, |t, cx| {
        t.retry_world_run_metrics("wrun_b202", cx);
    });
    h.step_cx(1, |t, cx| t.refresh_world_run_metrics(&run_b, cx));
    h.step_cx(1, |t, cx| t.world_delete_run(run_b.clone(), cx));
    assert!(h.upd(|t| !t.world.run_metrics.contains_key(&run_b)));
    assert!(h.upd(|t| !t.world.metrics_refresh_queued.contains(&run_b)));
    release_deleted_retry.send(()).unwrap();
    h.settle();
    assert!(
        h.read(|t| !t.world.run_metrics.contains_key(&run_b) && !t.world.metrics_ticket.contains_key(&run_b))
    );

    // 4. Reconnecting while a diagnostics retry is in flight and later returns `server_unreachable`
    // re-fetches the selected run's metrics instead of leaving the panel stuck loading.
    h.act_settle(|t, cx| t.world_select_run(run_a.clone(), cx));
    h.mutate_frame(|t| {
        t.world.run_metrics.insert(run_a.clone(), Load::Failed(ApiError::new("internal", "initial fail")));
    });
    let release_unreach = CallGate::hold(&api.metrics_gate, &mut h, |t, cx| {
        t.retry_world_run_metrics("wrun_c303", cx);
    });
    h.step_cx(1, |t, cx| t.reconnected(cx));
    api.fail_next_run_metrics_unreachable.store(true, Ordering::SeqCst);
    release_unreach.send(()).unwrap();
    h.settle();
    assert!(
        h.read(|t| t.world.run_metrics.get(&run_a).and_then(|l| l.ready()).is_some()),
        "selected run metrics must re-load after reconnect drops a late server_unreachable retry"
    );
}
