//! A run's page: header and actions, failure banner, KPI strip, and config panel (`folo train` CLI).

use std::sync::Arc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, InteractiveElement, IntoElement, ParentElement, Styled, Window, div, px};

use super::{
    RunDivExt, delta_color, duration_of, flex_panel, fmt_optimizer_name, head_label, hstack, mono_sm,
    mosaic_label, precision_label, tnum_sm, two_col, vstack,
};
use crate::api::{Head, QueueAction, Run, RunExt, RunStatus, time};
use crate::app::{DeleteTarget, FoloApp, Route};
use crate::charts::sparkline;
use crate::controls::Btn;
use crate::screens::{detail_header, loading_rows, page_header};
use crate::store::Load;
use crate::theme::{Theme, radius, theme, ty};
use crate::ui::*;

const DEMO_NO_RESUME: &str = "Demo data can't resume runs";

impl FoloApp {
    fn last_finished_epoch(&self, r: &Run) -> Option<u32> {
        Some(self.ready_run_data(&r.id)?.metrics.epochs.last().map_or(0, |e| e.epoch))
    }

    /// The last epoch with completed validation metrics (0 until the first evaluation finishes).
    pub(crate) fn evaluated_epoch(&self, r: &Run) -> u32 {
        if let Some(d) = self.ready_run_data(&r.id) {
            return d.metrics.epochs.last().map_or(0, |e| e.epoch);
        }
        if r.epoch == 0 {
            return 0;
        }
        let from_samples = self.store.samples.get(&r.id).and_then(|l| l.ready()).map_or(0, |s| s.epoch);
        let fallback = if matches!(r.status, RunStatus::Completed | RunStatus::Stopped) {
            r.epoch
        } else if r.status.is_active() {
            r.epoch.saturating_sub(1)
        } else {
            0
        };
        from_samples.max(fallback)
    }

    fn resume_button(&self, r: &Run, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        let rid = r.id.clone();
        let again = !r.can_continue() || self.last_finished_epoch(r) == Some(0);
        let label = match self.last_finished_epoch(r).map(|e| e + 1) {
            _ if again => "Start again".into(),
            Some(f) => format!("Resume from epoch {f}"),
            None => "Resume".into(),
        };
        let ic = if again { "icons/refresh-cw.svg" } else { "icons/play.svg" };
        let mut ui = self.ui_ctx(window, cx);
        if self.store.health.ready().is_some_and(|h| h.mock) {
            return ui.dis("run-resume", label, Btn::Secondary, Some(ic), DEMO_NO_RESUME).into_any_element();
        }
        let why = if again {
            "No epoch finished: starts over with the same config"
        } else {
            "Continues from the last saved checkpoint"
        };
        ui.sec_tip("run-resume", label, Some(ic), why, move |this, _, cx| this.resume_run(rid.clone(), cx))
            .into_any_element()
    }

    pub fn run_view(&mut self, id: &str, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let Some(r) = self.store.run(id).cloned() else {
            let header = page_header(&t, "Run", "", vec![]);
            let body = if self.store.runs.is_loading() {
                panel(&t).child(loading_rows(&t, "run", 6)).into_any_element()
            } else if let Some(e) = self.store.runs.error().cloned() {
                self.error_panel(&e, "run-retry", window, cx)
            } else {
                panel(&t)
                    .child(empty_state(
                        &t,
                        "icons/circle-alert.svg",
                        "Run not found",
                        "It may have been deleted.",
                        Tone::Neutral,
                    ))
                    .into_any_element()
            };
            return self.page_frame(&t, header, body, cx);
        };
        self.ensure_run_data(id, cx);
        self.ensure_logs(id, cx);
        self.ensure_run_preemption(&r, cx);
        if self.evaluated_epoch(&r) > 0 {
            self.ensure_samples(id, cx);
        }
        let now = self.store.api.now();
        let ds_name = self.store.run_dataset_name(&r);
        let subtitle = self.run_subtitle(&t, &r, ty::BASE, t.text_secondary, "hdr");

        let waiting = r.status == RunStatus::Queued && r.cloud.is_none();
        let mut actions = Vec::new();
        match r.status {
            RunStatus::Running | RunStatus::Queued => {
                let mut ui = self.ui_ctx(window, cx);
                if r.status == RunStatus::Queued
                    && r.queue_position.is_some_and(|p| p > 1)
                    && self.store.features.iter().any(|f| f == "queue_control")
                {
                    let rid = r.id.clone();
                    actions.push(
                        ui.sec_tip(
                            "run-next",
                            "Start next",
                            Some("icons/play.svg"),
                            "Move it to the front of the queue",
                            move |this, _, cx| this.move_queued(rid.clone(), QueueAction::Top, cx),
                        )
                        .into_any_element(),
                    );
                }
                let rid = r.id.clone();
                let lbl = if waiting { "Remove from queue" } else { "Stop run" };
                actions.push(
                    ui.btn("run-stop", lbl, Btn::Danger, Some("icons/stop.svg"), move |this, w, cx| {
                        this.ask_stop(rid.clone(), w, cx);
                        cx.notify();
                    })
                    .into_any_element(),
                );
            }
            RunStatus::Completed | RunStatus::Stopped => {
                if r.status == RunStatus::Stopped {
                    actions.push(self.resume_button(&r, window, cx));
                }
                let (run_clone, cfg) = (r.clone(), r.config.clone());
                let mut ui = self.ui_ctx(window, cx);
                actions.push(
                    ui.sec_tip(
                        "run-clone-cfg",
                        "Clone config",
                        Some("icons/copy.svg"),
                        "Open New run prefilled with this run's configuration",
                        move |this, w, cx| this.open_new_run_from_run(&run_clone, &cfg, None, w, cx),
                    )
                    .into_any_element(),
                );
                if let Some(mid) = r.model_id.clone() {
                    let m2 = mid.clone();
                    actions.push(
                        ui.sec(
                            "run-try",
                            "Try in Playground",
                            Some("icons/scan-eye.svg"),
                            move |this, w, cx| {
                                this.play_pred = Load::Idle;
                                this.navigate(Route::Playground, w, cx);
                                this.pick_play_model(m2.clone(), cx);
                            },
                        )
                        .into_any_element(),
                    );
                    actions.push(
                        ui.btn(
                            "run-model",
                            "Open model",
                            Btn::Primary,
                            Some("icons/box.svg"),
                            move |this, w, cx| this.navigate(Route::Model(mid.clone()), w, cx),
                        )
                        .into_any_element(),
                    );
                }
            }
            RunStatus::Failed => {
                let mut cfg = r.config.clone();
                let oom = is_gpu_oom(r.error_code.as_deref(), r.error.as_deref());
                let no_amp = r.error_code.as_deref() == Some("not_supported") && cfg.amp;
                if !oom && !no_amp {
                    actions.push(self.resume_button(&r, window, cx));
                }
                let note = if no_amp {
                    cfg.amp = false;
                    Some("Mixed precision turned off: it isn't available on this run's device.".into())
                } else {
                    oom.then(|| crate::app::retry_batch(cfg.batch)).flatten().map(|to| {
                        let from = cfg.batch;
                        cfg.batch = to;
                        format!("Batch reduced from {from} to {to} to use less GPU memory. Review the settings before starting.")
                    })
                };
                let retry_name = if cfg.batch < r.config.batch {
                    "Review with smaller batch"
                } else {
                    "New run from this config"
                };
                let run_retry = r.clone();
                let mut ui = self.ui_ctx(window, cx);
                actions.push(
                    ui.btn(
                        "run-retry-cfg",
                        retry_label(r.config.batch, cfg.batch),
                        Btn::Primary,
                        Some("icons/refresh-cw.svg"),
                        move |this, w, cx| this.open_new_run_from_run(&run_retry, &cfg, note.clone(), w, cx),
                    )
                    .accessible(retry_name, folo_ui::AccessibleRole::Button)
                    .into_any_element(),
                );
            }
            RunStatus::Stopping => {}
        }

        let has_compare = self.store.runs.ready().is_some_and(|l| l.len() >= 2);
        {
            let mut ui = self.ui_ctx(window, cx);
            let delete = if waiting {
                None
            } else if r.status.is_active() {
                Some(ui.dis(
                    "run-delete",
                    "Delete",
                    Btn::Secondary,
                    Some("icons/trash-2.svg"),
                    "Stop it first: an active run can't be deleted",
                ))
            } else {
                let target = DeleteTarget::Run(r.id.clone());
                Some(ui.sec("run-delete", "Delete", Some("icons/trash-2.svg"), move |this, w, cx| {
                    this.ask_delete(target.clone(), w, cx)
                }))
            };
            let has_delete = delete.is_some();
            if let Some(d) = delete {
                actions.insert(0, d.into_any_element());
            }
            if has_compare {
                let rid = r.id.clone();
                actions.insert(
                    usize::from(has_delete),
                    ui.sec_tip(
                        "run-compare",
                        "Compare",
                        Some("icons/git-compare-arrows.svg"),
                        "Compare this run against other runs side by side",
                        move |this, w, cx| this.open_run_compare(Some(&rid), w, cx),
                    )
                    .into_any_element(),
                );
            }
        }

        let spot_badge = r.cloud.as_ref().and_then(|c| self.run_spot_recovery(&r, c).header_badge());
        let title = hstack(12.)
            .w_full()
            .min_w_0()
            .child(text(ty::X2XL, t.text_primary).min_w_0().ellipsis().child(r.name.clone()))
            .child(div().flex_none().child(status_badge(
                &t,
                &r,
                &format!("hdr-{}", r.id),
                self.store.run_is_stale(&r),
            )))
            .when_some(spot_badge, |d, (ic, label, tone)| {
                d.child(div().flex_none().child(badge_icon(&t, ic, label, tone)))
            })
            .when(r.cloud.as_ref().is_some_and(|c| c.unanswered_since.is_some()), |d| {
                d.child(div().flex_none().child(badge_icon(
                    &t,
                    "icons/wifi-off.svg",
                    "Worker not answering",
                    Tone::Warning,
                )))
            })
            .when(r.config.head == Head::O2o, |d| {
                d.child(div().flex_none().child(self.help_icon(
                    "run-head-help",
                    FoloApp::E2E_HELP,
                    window,
                    cx,
                )))
            });
        // On compact completed runs, preserve the run name and primary action.
        // Keep secondary commands in a separate row with their normal tab order.
        let header = if self.content_width(window) < 1136. && actions.len() >= 4 {
            let primary = actions.pop().into_iter().collect();
            vstack(4.)
                .child(detail_header(&t, title, subtitle, primary))
                .child(hstack(8.).flex_wrap().children(actions))
        } else {
            detail_header(&t, title, subtitle, actions)
        };

        // Leave room for both chart footers below a failure message on short windows.
        let short = window.viewport_size().height < px(700.);
        let mut body = vstack(if short { 10. } else { 16. });
        if r.status == RunStatus::Failed {
            body = body.child(self.failure_banner(&r, short, window, cx));
        }
        if let Some(c) = r.cloud.clone() {
            body = body.child(self.cloud_run_panel(&r, &c, now, window, cx));
        } else if r.status == RunStatus::Queued && !self.store.run_is_stale(&r) {
            let runs = self.store.runs.ready().map_or(&[][..], Vec::as_slice);
            let ahead = crate::api::training_now(runs, &r.id).map(|a| (a.name.as_str(), a.eta_s));
            body = body.child(notice_panel(
                &t,
                "icons/timer.svg",
                queue_text(r.queue_position),
                queue_wait_text(r.queue_position, ahead),
            ));
        } else if r.status == RunStatus::Stopped {
            body =
                body.child(notice_panel(&t, "icons/stop.svg", r.stopped_title(), r.stopped_detail().into()));
        }

        let data = self.store.run_data.get(id).map(|l| match l {
            Load::Ready(d) => Ok((
                d.derived(),
                d.recent_ips(120),
                d.last_epoch().cloned(),
                d.metrics.epochs.len().checked_sub(2).map(|i| d.metrics.epochs[i].val.map50_95),
            )),
            Load::Failed(e) => Err(Some(e.clone())),
            _ => Err(None),
        });
        match data {
            Some(Ok((d, _, _, _)))
                if d.loss.iter().all(|points| points.is_empty())
                    && d.ips.is_empty()
                    && d.lr.is_empty()
                    && d.map50_95.is_empty()
                    && d.map50.is_empty()
                    && d.precision.is_empty()
                    && d.recall.is_empty() =>
            {
                let (title, detail) = if r.status.is_active() {
                    (
                        "Waiting for metrics",
                        "Loss and throughput appear after the first step. Validation adds accuracy, samples and per-class scores.",
                    )
                } else {
                    (
                        "No metrics recorded",
                        "This run ended without reporting a training step or validation result.",
                    )
                };
                body = body.child(notice_panel(&t, "icons/activity.svg", title.into(), detail.into()));
            }
            Some(Ok((d, ips, last, prev))) => {
                let window_w = f32::from(window.viewport_size().width);
                body = body
                    .child(self.kpi_strip(&r, &ips, last.as_ref(), prev, now, window_w, short, cx))
                    .child(self.run_charts(&r, &d, window, cx));
            }
            Some(Err(Some(e))) => {
                body = body.child(self.error_panel_for(
                    Some("Training history unavailable"),
                    &e,
                    "run-data-retry",
                    window,
                    cx,
                ));
            }
            _ => {
                body = body
                    .child(panel(&t).h(px(96.)).child(loading_rows(&t, "kpi", 2)))
                    .child(div().h(px(560.)).child(skeleton(&t, "charts")));
            }
        }

        let stack = window.viewport_size().width < px(1120.);
        // Before the first evaluation, keep logs and configuration in reach instead
        // of showing unavailable sample filters and two identical empty states.
        if self.evaluated_epoch(&r) > 0 || self.ready_run_data(&r.id).is_none() {
            let samples = self.samples_panel(&r, window, cx);
            let per_class = self.per_class_panel(&r, !stack, window, cx);
            body = body.child(two_col(samples, per_class, 2. / 3., 1. / 3., stack, true));
        }
        let ckpt_cli = self.run_checkpoint_cli_panel(&r, window, cx);
        let logs = self.logs_panel(&r, !stack, ckpt_cli.is_some(), window, cx);
        let logs_col = match ckpt_cli {
            Some(cli) => vstack(16.).grow_min0().child(logs).child(cli).into_any_element(),
            None => logs,
        };
        let config = self.config_panel(&r, &ds_name, window, cx);
        body = body.child(two_col(logs_col, config, 2. / 3., 1. / 3., stack, true));
        self.page_frame(&t, header, body, cx)
    }

    fn failure_banner(&self, r: &Run, short: bool, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let oom = is_gpu_oom(r.error_code.as_deref(), r.error.as_deref());
        let expanded = self.run_error_details.as_deref() == Some(&r.id);
        let details = (oom && r.error.is_some()).then(|| {
            let id = r.id.clone();
            self.ui_ctx(window, cx)
                .sec(
                    "run-error-details",
                    if expanded { "Hide details" } else { "Technical details" },
                    Some(if expanded { "icons/chevron-up.svg" } else { "icons/chevron-down.svg" }),
                    move |a, _, cx| {
                        a.run_error_details = (!expanded).then(|| id.clone());
                        cx.notify();
                    },
                )
                .h(px(24.))
        });
        let spot_hint = r.cloud.as_ref().and_then(|c| self.run_spot_recovery(r, c).failure_hint());
        let hint = if r.error_code.as_deref() == Some("not_supported") && r.config.amp {
            "This device cannot use mixed precision. New run from this config opens the settings with mixed precision turned off.".into()
        } else if let Some(h) = spot_hint {
            h
        } else if oom {
            match crate::app::retry_batch(r.config.batch) {
                Some(to) => format!("Batch {} exceeded GPU memory. Review a new run with batch {to} before starting, or choose a smaller image size or model.", r.config.batch),
                None => "The smallest batch exceeded GPU memory. Choose a smaller image size or model in New run from this config.".into(),
            }
        } else {
            "See the log below for details.".into()
        };
        div()
            .flex()
            .gap(px(12.))
            .pad_xy(14., if short { 10. } else { 14. })
            .surface_box(t.danger_muted, crate::theme::alpha(t.danger_solid, 0.35), radius::LG)
            .child(icon("icons/circle-x.svg", 18., t.danger_solid))
            .child(
                vstack(4.)
                    .grow_min0()
                    .child(
                        hstack(8.)
                            .justify_between()
                            .child(
                                text(ty::BASE, t.text_primary)
                                    .med()
                                    .child(failed_title(r.failed_epoch(), r.epochs)),
                            )
                            .children(details),
                    )
                    .when(oom, |d| d.child(text(ty::SM, t.text_secondary).child(hint.clone())))
                    .when(!oom || expanded, |d| {
                        d.when_some(r.error.as_ref(), |d, msg| {
                            d.child(
                                div()
                                    .font_family(crate::theme::MONO)
                                    .text_size(px(ty::SM.size))
                                    .text_color(t.danger_text)
                                    .child(msg.clone()),
                            )
                        })
                    })
                    .when(!oom, |d| d.child(text(ty::SM, t.text_secondary).child(hint))),
            )
            .into_any_element()
    }

    #[allow(clippy::too_many_arguments)]
    fn kpi_strip(
        &self,
        r: &Run,
        ips: &[f32],
        last: Option<&crate::api::Epoch>,
        prev: Option<f32>,
        now: i64,
        window_w: f32,
        short: bool,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let (narrow, compact) = (window_w < 1000., short);
        let big = if narrow { ty::XL } else { KPI_VALUE };
        let stale = self.store.run_is_stale(r);
        let live = !stale && r.status == RunStatus::Running;
        let unstarted = r.status == RunStatus::Queued && r.epoch == 0;
        let delta = match (last, prev) {
            (Some(l), Some(p)) if live => {
                let (s, dir) = score_delta(l.val.map50_95 - p);
                let best = r.best.as_ref().map_or(String::new(), |b| format!("· best {}", f3(b.map50_95)));
                Some(
                    div()
                        .flex()
                        .gap(px(4.))
                        .child(tnum_sm(delta_color(&t, dir), format!("{s} vs last")))
                        .child(kpi_note(&t).child(best)),
                )
            }
            _ => None,
        };
        let ips_now = ips.last().copied();
        let ips_avg = (!ips.is_empty()).then(|| ips.iter().sum::<f32>() / ips.len() as f32);
        let pts: Vec<(f32, f32)> = ips.iter().enumerate().map(|(i, v)| (i as f32, *v)).collect();
        let smooth: Vec<f32> = crate::charts::ema(&pts, 0.85).into_iter().map(|p| p.1).collect();
        let (time_label, time_secs, time_detail) = if stale {
            ("Time left", None, "Awaiting update".to_owned())
        } else if live || r.status == RunStatus::Queued {
            (
                "Time left",
                r.eta_s,
                duration_of(r, now).map_or(String::new(), |d| format!("{} elapsed", time::duration(d))),
            )
        } else {
            (
                "Duration",
                duration_of(r, now),
                r.finished
                    .as_deref()
                    .and_then(time::parse)
                    .map_or(String::new(), |f| format!("ended {}", time::ago(f, now))),
            )
        };
        let shown_epoch = if r.status == RunStatus::Failed { r.failed_epoch() } else { r.epoch };
        let map_label = if live {
            "mAP50-95 · latest"
        } else if unstarted {
            "mAP50-95"
        } else if r.status == RunStatus::Completed {
            "mAP50-95 · final"
        } else {
            "mAP50-95 · last evaluated"
        };
        let tiles = vec![
            vstack(6.)
                .child(kpi_label(&t, "Epoch"))
                .child(metric(&t, shown_epoch.to_string(), &format!("/ {}", r.epochs), big, KPI_UNIT))
                .child(div().pt(px(if compact { 4. } else { 6. })).child(progress(
                    &t,
                    r.progress(),
                    if live { t.accent_fill() } else { t.text_tertiary },
                    3.,
                ))),
            stat_sized(
                &t,
                map_label,
                last.map_or("–".into(), |e| fmt_score(e.val.map50_95)),
                big,
                delta.or_else(|| {
                    r.best
                        .as_ref()
                        .map(|b| kpi_note(&t).child(format!("best {} @ {}", fmt_score(b.map50_95), b.epoch)))
                }),
            ),
            vstack(6.)
                .child(kpi_label(&t, "Precision / Recall"))
                .child(metric_pair(
                    &t,
                    big,
                    last.map_or("–".into(), |e| format!("{:.3}", e.val.precision)),
                    last.map_or("–".into(), |e| format!("{:.3}", e.val.recall)),
                ))
                .child(kpi_note(&t).ellipsis().child(pr_caption(
                    last.and_then(|e| operating_conf(e.val.best_f1_conf, e.val.precision, e.val.recall)),
                    self.eval_split(r),
                    false,
                ))),
            vstack(6.)
                .child(kpi_label(
                    &t,
                    if stale {
                        "Last throughput"
                    } else if live || unstarted {
                        "Throughput"
                    } else {
                        "Final throughput"
                    },
                ))
                .child(
                    div()
                        .flex()
                        .items_end()
                        .gap(px(10.))
                        .child(metric(
                            &t,
                            ips_now.map_or("–".into(), |v| format!("{v:.0}")),
                            "img/s",
                            big,
                            KPI_UNIT,
                        ))
                        .child(
                            div()
                                .flex_1()
                                .min_w(px(40.))
                                .max_w(px(if narrow { 240. } else { 160. }))
                                .h(px(28.))
                                .pb(px(4.))
                                .when(smooth.len() > 2, |d| {
                                    d.child(sparkline(
                                        &t,
                                        Arc::new(smooth.clone()),
                                        t.text_secondary,
                                        24.,
                                        live,
                                    ))
                                }),
                        ),
                )
                .child(kpi_note(&t).child(
                    ips_avg.map_or(String::new(), |a| format!("avg {a:.0} · last {} steps", ips.len())),
                )),
            vstack(6.)
                .min_w_0()
                .child(kpi_label(&t, time_label))
                .child(duration_metric(&t, time_secs, big, KPI_UNIT))
                .child(kpi_note(&t).child(time_detail)),
        ];
        let tile = |content: folo_ui::Div| {
            div()
                .grow_min0()
                .pad_xy(16., if compact { 8. } else { 12. })
                .child(content.when(compact, |d| d.gap(px(2.))))
        };
        let per_row = if narrow { 3 } else { 5 };
        let (mut rows, mut it) = (Vec::new(), tiles.into_iter().peekable());
        for row_idx in 0.. {
            if it.peek().is_none() {
                break;
            }
            let wrapped = row_idx > 0;
            let mut row = div().w_full().flex().when(wrapped, |d| d.rule_t(&t));
            for (i, c) in it.by_ref().take(per_row).enumerate() {
                if i > 0 {
                    row = row.child(vline(&t));
                }
                row = row.child(if wrapped && per_row == 3 && i == 0 {
                    tile(c).flex_none().flex_basis(folo_ui::relative(2. / 3.))
                } else {
                    tile(c)
                });
            }
            rows.push(row);
        }
        panel(&t).col().children(rows).into_any_element()
    }

    fn copy_run_cli(&mut self, id: String, cx: &mut Context<Self>) {
        let rid = id.clone();
        self.fetch(
            cx,
            move |api| api.run_cli(&id),
            move |this, r, cx| match r {
                Ok(c) => {
                    this.store.sync_known_archs();
                    if let Some(arch) = crate::arch::ModelArch::from_cli_argv(&c.argv) {
                        this.store.note_run_arch(&rid, arch);
                    }
                    cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(c.cli.clone()));
                    this.toast(
                        Tone::Neutral,
                        "Copied the training command",
                        Some("Paste it in a terminal on the server's machine.".into()),
                        cx,
                    );
                }
                Err(e) => this.toast(Tone::Danger, "Couldn't get the command", Some(e.message.into()), cx),
            },
        );
    }

    fn config_panel(&self, r: &Run, ds_name: &str, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let (c, a) = (&r.config, &r.config.augment);
        let mv = |s: String| sci(ty::SM, t.text_primary, s).into_any_element();
        let arch = self.store.run_arch(r);
        let arch_el = hstack(6.)
            .justify_end()
            .child(mv(arch.as_str().into()))
            .when(arch.is_v2(), |d| d.child(badge(&t, "v2", Tone::Accent)))
            .into_any_element();
        let weights = c.weights.as_deref().map_or("none".into(), |w| self.model_name_or_id(w));
        let lr0 = r.resolved.as_ref().map_or(c.lr0 as f64, |s| s.lr0);
        let close_n = r.close_mosaic_epochs();
        let close_mosaic = if a.mosaic <= 0. {
            "–".into()
        } else if close_n < a.close_mosaic {
            format!("last {close_n} epochs ({} capped at half)", a.close_mosaic)
        } else {
            format!("last {close_n} epochs")
        };

        let mut rows: Vec<(&str, AnyElement)> = vec![
            ("Dataset", mv(ds_name.into())),
            ("Architecture", arch_el),
            ("Pretrained weights", mv(weights)),
            ("Head", mv(head_label(c.head).into())),
            ("Seed", mv(c.seed.to_string())),
            ("Device", mv(c.device.clone())),
            ("Epochs", mv(c.epochs.to_string())),
            ("Batch", mv(c.batch.to_string())),
            ("Image size", mv(format!("{} px", c.imgsz))),
            ("Precision", mv(precision_label(c.amp).into())),
            ("Optimizer", mv(format!("{} · lr0 {}", fmt_optimizer_name(r), fmt_lr(lr0)))),
        ];
        if let Some(w) = fmt_ema_window(r.resolved.as_ref().and_then(|s| s.ema_decay)) {
            rows.push(("EMA", mv(w)));
        }
        if let Some(m) = r.resolved.as_ref().and_then(|s| s.musgd) {
            rows.push(("MuSGD steps", mv(format!("muon {} · sgd {}", m.muon, m.sgd))));
        }
        rows.extend([
            ("Mosaic", mv(mosaic_label(a.mosaic))),
            ("Close mosaic", mv(close_mosaic)),
            ("Mixup", mv(fmt_aug(a.mixup))),
            ("Horizontal flip", mv(fmt_aug(a.fliplr))),
            ("HSV (h / s / v)", mv(format!("{:.3} / {:.2} / {:.2}", a.hsv[0], a.hsv[1], a.hsv[2]))),
            ("Scale", mv(fmt_scale(a.scale))),
        ]);

        let copy_cli = self.store.features.iter().any(|f| f == "run_cli").then(|| {
            let rid = r.id.clone();
            self.ui_ctx(window, cx).sec_tip(
                "run-copy-cli",
                "Copy command",
                Some("icons/copy.svg"),
                "The folo train command for this run's settings, for a terminal on the server's machine",
                move |this, _, cx| this.copy_run_cli(rid.clone(), cx),
            )
        });
        let column = |items: Vec<(&str, AnyElement)>| {
            div().col().grow_min0().children(items.into_iter().map(|(k, v)| kv(&t, k, v)))
        };
        // The config panel occupies a full row below the logs when the two panels stack.
        // Keep the run inputs together on the left, with optimization and augmentation at right.
        let columns = if window.viewport_size().width < px(1120.) && self.content_width(window) >= 760. {
            let rest = rows.split_off(9);
            div().flex().gap(px(32.)).child(column(rows)).child(column(rest))
        } else {
            div().flex().child(column(rows))
        };
        flex_panel(&t)
            .child(
                panel_header(&t, "Config").child(
                    hstack(12.)
                        .child(mono_sm(t.text_tertiary, r.id.clone()).min_w_0().ellipsis())
                        .children(copy_cli),
                ),
            )
            .child(columns.pad_xy(16., 8.))
            .into_any_element()
    }
}

fn notice_panel(t: &Theme, icon_path: &'static str, title: String, detail: String) -> AnyElement {
    panel(t)
        .flex()
        .items_center()
        .gap(px(12.))
        .pad_xy(16., 14.)
        .child(icon(icon_path, 18., t.text_secondary))
        .child(
            vstack(2.)
                .grow_min0()
                .child(text(ty::BASE, t.text_primary).med().child(title))
                .child(text(ty::SM, t.text_secondary).child(detail)),
        )
        .into_any_element()
}

fn is_gpu_oom(code: Option<&str>, message: Option<&str>) -> bool {
    if code == Some("gpu_out_of_memory") {
        return true;
    }
    // Older runs may carry only the driver's failure message.
    let m = message.unwrap_or_default().to_ascii_lowercase();
    m.contains("out of memory") || m.contains("outofmemory")
}

fn retry_label(original: u32, proposed: u32) -> String {
    if proposed < original {
        format!("Review with batch {proposed}")
    } else {
        "New run from this config".into()
    }
}

fn failed_title(failed_epoch: u32, epochs: u32) -> String {
    if failed_epoch == 0 {
        "Failed before training started".into()
    } else {
        format!("Failed in epoch {failed_epoch} of {epochs}")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn failed_title_and_oom_recognition() {
        assert_eq!(super::retry_label(64, 32), "Review with batch 32");
        assert_eq!(super::retry_label(1, 1), "New run from this config");
        assert_eq!(super::failed_title(0, 2), "Failed before training started");
        assert_eq!(super::failed_title(2, 3), "Failed in epoch 2 of 3");
        assert!(super::is_gpu_oom(Some("gpu_out_of_memory"), Some("Allocation failed")));
        assert!(super::is_gpu_oom(Some("gpu_out_of_memory"), None));
        assert!(super::is_gpu_oom(
            None,
            Some("the GPU ran out of memory (Out of Memory: tried to allocate 2.1 GiB)")
        ));
        assert!(super::is_gpu_oom(None, Some("wgpu: OutOfMemory")));
        assert!(!super::is_gpu_oom(None, Some("invalid dataset: no training images")));
    }
}
