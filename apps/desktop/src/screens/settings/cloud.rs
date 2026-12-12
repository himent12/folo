//! Settings › Cloud: the cloud connections and the instances FOLO launched.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Hsla, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::page::COLUMN_MAX;
use super::{ScreenDivExt, col, dot, hstack, panel_col, retry_anchor, sm, sm_tnum, tip0, vstack};
use crate::api::Label;
use crate::app::{FoloApp, Route};
use crate::controls::Btn;
use crate::screens::{loading_rows, th};
use crate::store::Load;
use crate::theme::{radius, theme, ty};
use crate::ui::*;

impl FoloApp {
    pub(super) fn cloud_panel(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let now = self.store.api.now();
        let connect_off = match &self.cloud.providers {
            Load::Ready(p) if !p.is_empty() => None,
            Load::Failed(_) => Some("The server didn't list its cloud providers"),
            _ => Some("Loading the providers…"),
        };
        let show_providers_retry =
            self.cloud.providers.error().is_some() && self.cloud.connections.error().is_none();
        super::sync_disabled_focus(self, "cloud-connect", connect_off.is_some(), window, cx);
        let providers_retry_anchor = retry_anchor(self, "cloud-providers-retry", show_providers_retry, cx);
        let cloud_retry_anchor =
            retry_anchor(self, "cloud-retry", self.cloud.connections.error().is_some(), cx);
        let connections = self.cloud.connections.ready().cloned();
        let conn_err =
            self.cloud.connections.error().map(|e| format!("Couldn't load the connections: {}", e.message));
        let mut ui = self.kit(window, cx);
        let mut connect = Some(
            ui.opt(
                "cloud-connect",
                "Connect",
                Btn::Secondary,
                Some("icons/plug.svg"),
                connect_off,
                |this, w, cx| this.open_connect(w, cx),
            )
            .into_any_element(),
        );
        let providers_retry = show_providers_retry.then(|| {
            ui.sec("cloud-providers-retry", "Retry", Some("icons/refresh-cw.svg"), |this, _, cx| {
                this.retry_cloud(cx)
            })
            .into_any_element()
        });
        let body = if let Some(msg) = conn_err {
            ui.failed_row(&t, msg, "cloud-retry", |this, _, cx| this.retry_cloud(cx))
        } else if let Some(list) = connections {
            if list.is_empty() {
                empty_state(
                    &t,
                    "icons/cloud.svg",
                    "No cloud connected",
                    "Connect RunPod, Google Colab, Google Cloud, or another FOLO server of yours.",
                    Tone::Neutral,
                )
                .py(px(28.))
                .children(connect.take())
                .into_any_element()
            } else {
                col()
                    .children(list.iter().map(|c| self.connection_row(c, now, window, cx)))
                    .into_any_element()
            }
        } else {
            loading_rows(&t, "cloud-sk", 2).into_any_element()
        };
        let header_actions = (providers_retry.is_some() || connect.is_some())
            .then(|| hstack(8.).children(providers_retry).children(connect));
        panel_col(&t)
            .children(providers_retry_anchor)
            .child(panel_header(&t, "Cloud").children(header_actions))
            .children(cloud_retry_anchor)
            .child(body)
            .into_any_element()
    }

    fn connection_row(
        &mut self,
        c: &crate::api::CloudConnection,
        now: i64,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let failed = c.status == crate::api::CloudConnectionStatus::Error;
        let provider = self.provider_name(&c.provider);
        let mut facts: Vec<String> = c.account.iter().cloned().collect();
        if let Some(b) = c.balance_usd {
            facts.push(format!("Balance {}", fmt_cost(b)));
        }
        if let Some(at) = c.checked.as_deref().and_then(crate::api::time::parse) {
            facts.push(format!("checked {}", crate::api::time::ago(at, now)));
        }
        let (dot_c, status, status_c) = if failed {
            (t.danger_solid, "Error", t.danger_text)
        } else {
            (t.success_solid, "Connected", t.text_secondary)
        };
        let (id, checking) = (c.id.clone(), self.cloud.checking.contains(&c.id));
        let mut ui = self.kit(window, cx);
        let check = ui.opt_tip(
            &format!("cloud-check-{}", c.id),
            if checking {
                "Checking…"
            } else if failed {
                "Check again"
            } else {
                "Check"
            },
            Btn::Secondary,
            Some("icons/refresh-cw.svg"),
            checking.then_some("Checking the credentials with the provider"),
            ("Checks the credentials with the provider again", None),
            {
                let id = id.clone();
                move |this, _, cx| this.check_connection(id.clone(), cx)
            },
        );
        let disconnect = ui.sec(&format!("cloud-disc-{}", c.id), "Disconnect", None, move |this, w, cx| {
            this.ask_disconnect(id.clone(), w, cx)
        });
        let line = |mark: &'static str, mark_c: Hsla, ink: Hsla, words: &str| {
            div()
                .flex()
                .items_start()
                .gap(px(6.))
                .pt(px(4.))
                .child(div().pt(px(2.)).flex_none().child(icon(mark, 12., mark_c)))
                .child(rich(&t, ty::SM, ink, words).text_left().grow())
        };
        col()
            .justify_center()
            .pad_xy(16., 10.)
            .min_h(px(56.))
            .rule_b(&t)
            .child(
                hstack(24.)
                    .child(
                        vstack(2.)
                            .grow()
                            .child(
                                hstack(8.)
                                    .child(text(ty::BASE, t.text_primary).med().child(c.name.clone()))
                                    .when(c.name != provider, |d| d.child(sm(t.text_tertiary, provider)))
                                    .child(hstack(6.).child(dot(dot_c)).child(sm(status_c, status))),
                            )
                            .when(!facts.is_empty(), |d| {
                                d.child(sm_tnum(t.text_tertiary, facts.join(" · ")).ellipsis())
                            }),
                    )
                    .child(hstack(8.).flex_none().child(check).child(disconnect)),
            )
            .when_some(c.error.as_deref().filter(|_| failed), |d, e| {
                d.child(line("icons/circle-alert.svg", t.danger_solid, t.danger_text, e))
            })
            .when_some(c.note.as_deref().filter(|_| !failed), |d, n| {
                d.child(line("icons/triangle-alert.svg", t.warning_solid, t.text_secondary, n))
            })
            .into_any_element()
    }

    pub(super) fn instances_panel(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let t = theme(cx);
        let provisions = |p: &str| {
            self.cloud.providers.ready().is_some_and(|ps| ps.iter().any(|x| x.id == p && x.provisions))
        };
        let any_provisioning =
            self.cloud.connections.ready().is_some_and(|l| l.iter().any(|c| provisions(&c.provider)));
        let instances = self.cloud.instances.ready().cloned();
        if !any_provisioning
            && (instances.as_ref().is_some_and(Vec::is_empty) || self.cloud.instances.is_loading())
        {
            return None;
        }
        let now = self.store.api.now();
        let running = instances
            .as_ref()
            .map_or(0, |l| l.iter().filter(|i| i.status == crate::api::CloudInstanceStatus::Running).count());
        let deadline = |i: &crate::api::CloudInstance| -> SharedString {
            i.deadline
                .as_deref()
                .and_then(crate::api::time::parse)
                .filter(|_| i.status.is_alive())
                .map_or_else(|| "—".into(), |d| crate::api::time::local_deadline(d, now).into())
        };
        let list = instances.as_deref().unwrap_or_default();
        let measure = |window: &mut Window, s: &str| {
            f32::from(crate::charts::text_width(window, s, ty::SM.size)).ceil()
        };
        let heading_w = (measure(window, "Stop request") * 1.04).ceil();
        let stops_w = list.iter().map(|i| measure(window, &deadline(i))).fold(heading_w, f32::max);
        let gpu_need = list.iter().map(|i| measure(window, &offer_line(&i.offer))).fold(0., f32::max);
        const GAP: f32 = 12.;
        let fixed = 2. + 32. + (128. + 100. + 64. + 88. + 4. * GAP) + stops_w + GAP;
        let show_started = self.content_width(window).min(COLUMN_MAX) - fixed - (72. + GAP) >= gpu_need;
        let cell =
            |w: f32, right: bool, el: folo_ui::Div| el.w(px(w)).flex_none().when(right, |d| d.text_right());
        let cols = || hstack(GAP).px(px(16.)).h(px(36.)).rule_b(&t);
        let head = cols()
            .child(th(&t, "GPU").grow())
            .child(cell(128., false, th(&t, "Run")))
            .child(cell(100., false, th(&t, "Status")))
            .when(show_started, |d| d.child(cell(72., true, th(&t, "Started"))))
            .child(cell(64., true, th(&t, "Cost")))
            .child(cell(stops_w, true, th(&t, "Stop request")))
            .child(cell(88., false, div()));
        let inst_err =
            self.cloud.instances.error().map(|e| format!("Couldn't load the instances: {}", e.message));
        let body = if let Some(msg) = inst_err {
            self.kit(window, cx)
                .failed_row(&t, msg, "cloud-inst-retry", |this, _, cx| this.refresh_instances(cx))
        } else if let Some(list) = instances {
            if list.is_empty() {
                div()
                    .p(px(16.))
                    .child(sm(
                        t.text_tertiary,
                        "No instances. FOLO starts one per cloud run and terminates it when the run ends.",
                    ))
                    .into_any_element()
            } else {
                let rows: Vec<AnyElement> = list
                    .iter()
                    .map(|i| {
                        let live = i.status.is_alive();
                        let (ink, quiet) = if live {
                            (t.text_primary, t.text_secondary)
                        } else {
                            (t.text_tertiary, t.text_tertiary)
                        };
                        let line = offer_line(&i.offer);
                        let run = i.run_id.as_ref().map(|r| {
                            (r.clone(), self.store.run(r).map_or(r.clone(), |run| run.name.clone()))
                        });
                        let mut ui = self.kit(window, cx);
                        let run_cell = match run {
                            Some((rid, name)) => {
                                let k = format!("cloud-run-{}", i.id);
                                let el = div()
                                    .id(SharedString::from(k.clone()))
                                    .rounded(px(radius::SM))
                                    .cursor_pointer()
                                    .hover(|s| s.bg(t.bg_hover))
                                    .child(sm(quiet, name).ellipsis());
                                ui.bind_any(el, &k, radius::SM, move |this, w, cx| {
                                    this.navigate(Route::Run(rid.clone()), w, cx)
                                })
                            }
                            None => sm(t.text_tertiary, "—").into_any_element(),
                        };
                        let action = if !live {
                            div().into_any_element()
                        } else {
                            let id = i.id.clone();
                            ui.sec(&format!("cloud-term-{}", i.id), "Terminate", None, move |this, w, cx| {
                                this.ask_terminate(id.clone(), w, cx)
                            })
                            .into_any_element()
                        };
                        let cost: SharedString = if i.provider == "colab" {
                            "Compute units".into()
                        } else {
                            i.cost_usd.map_or_else(|| "—".into(), |c| fmt_cost(c).into())
                        };
                        cols()
                            .id(SharedString::from(format!("cloud-inst-{}", i.id)))
                            .tooltip(tip0(format!("{line} · {}", i.name)))
                            .child(sm(ink, line).grow().ellipsis())
                            .child(cell(128., false, div().child(run_cell)))
                            .child(cell(
                                100.,
                                false,
                                status_cell(
                                    &t,
                                    StatusKind::of_instance(i.status),
                                    i.status.label(),
                                    format!("inst-{}", i.id),
                                ),
                            ))
                            .when(show_started, |d| {
                                let started = crate::api::time::parse(&i.created)
                                    .map_or(String::new(), |c| crate::api::time::ago(c, now));
                                d.child(cell(72., true, sm_tnum(quiet, started).nw()))
                            })
                            .child(cell(64., true, sm_tnum(ink, cost)))
                            .child(cell(stops_w, true, sm_tnum(quiet, deadline(i)).nw()))
                            .child(cell(88., false, div().flex().justify_end().child(action)))
                            .into_any_element()
                    })
                    .collect();
                let stuck: Vec<AnyElement> = list
                    .iter()
                    .filter(|i| i.status == crate::api::CloudInstanceStatus::Terminating && i.error.is_some())
                    .map(|i| {
                        let provider = self.provider_name(&i.provider);
                        let reference = i.provider_ref.as_ref().map_or(String::new(), |r| format!(" Its {provider} id is `{r}`."));
                        let err_txt = i.error.as_deref().unwrap_or_default().trim_end_matches('.');
                        div()
                            .m(px(12.))
                            .mb(px(4.))
                            .p(px(10.))
                            .flex()
                            .items_start()
                            .gap(px(8.))
                            .rounded(px(radius::MD))
                            .bg(t.warning_muted)
                            .child(icon("icons/triangle-alert.svg", 14., t.warning_solid))
                            .child(rich(&t, ty::SM, t.text_primary, &format!("FOLO could not confirm that `{}` is terminated: {err_txt}. It keeps trying. Check the provider's console; the instance may still be billed.{reference}", i.name)).text_left().grow())
                            .into_any_element()
                    })
                    .collect();
                col().children(stuck).child(head).children(rows).into_any_element()
            }
        } else {
            loading_rows(&t, "cloud-inst-sk", 2).into_any_element()
        };
        Some(
            panel_col(&t)
                .child(panel_header(&t, "Instances").when(running > 0, |d| {
                    d.child(sm(t.text_tertiary, format!("{running} running · refreshes every 5 s")))
                }))
                .child(body)
                .into_any_element(),
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::api::ApiError;
    use crate::app::Route;
    use crate::app::test_helpers::AppHarness;
    use crate::store::Load;

    fn err() -> ApiError {
        ApiError { status: Some(500), ..ApiError::new("internal", "Temporary failure") }
    }

    #[test]
    fn settings_cloud_retry_recovers_failed_providers_and_connections() {
        let mut h = AppHarness::open();
        h.nav(Route::Settings);
        h.notify_frame(|this, _| {
            (this.cloud.providers, this.cloud.connections) = (Load::Failed(err()), Load::Failed(err()));
        });
        h.activate_enter("cloud-retry");
        h.frame();
        assert!(h.is_focused("cloud-retry"), "cloud-retry keeps its focus anchor while reloading");
        h.settle();
        h.drive(|this, w, cx| {
            assert!(
                this.fh("cloud-retry", cx).is_focused(w),
                "cloud-retry keeps its focus anchor after reload"
            );
            assert!(this.cloud.providers.ready().is_some(), "cloud-retry also reloads failed providers");
            let conns = this.cloud.connections.ready().expect("cloud-retry reloads failed connections");
            let next_key =
                conns.first().map_or_else(|| "cloud-connect".into(), |c| format!("cloud-check-{}", c.id));
            w.focus_next();
            assert!(
                this.fh(next_key, cx).is_focused(w),
                "Tab after cloud-retry continues in the Cloud panel instead of restarting at the top"
            );
        });
        h.notify_frame(|this, _| this.cloud.providers = Load::Failed(err()));
        h.activate_enter("cloud-providers-retry");
        h.app.run_until_idle();
        assert!(h.read(|t| t.cloud.providers.ready().is_some()), "cloud-providers-retry reloads providers");
    }
}
