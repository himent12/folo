//! A cloud run's panel: its phases, the current transfer and the machine it runs on.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Hsla, InteractiveElement, IntoElement, ParentElement, StatefulInteractiveElement,
    Styled, Window, div, px,
};

use super::spot::{SpotRecoveryStatus, spot_recovery_status};
use super::{RunDivExt, hstack, vstack};
use crate::api::{CloudPhase, Label, Run, RunCloud, RunExt, time};
use crate::app::{FoloApp, Route, act};
use crate::cloud::PhaseState;
use crate::controls::tip;
use crate::theme::{Theme, radius, theme, ty};
use crate::ui::*;

impl FoloApp {
    pub(super) fn run_spot_recovery(&self, r: &Run, c: &RunCloud) -> SpotRecoveryStatus {
        let provisions = self
            .cloud
            .providers
            .ready()
            .and_then(|ps| ps.iter().find(|p| p.id == c.provider))
            .map_or(c.provider != "remote", |p| p.provisions);
        let logs = self.store.logs.get(&r.id).and_then(|l| l.ready()).map(|h| h.lines.as_slice());
        spot_recovery_status(r, c, provisions, logs, self.cloud.instances.ready().map(Vec::as_slice))
    }

    pub(super) fn cloud_run_panel(
        &self,
        r: &Run,
        c: &RunCloud,
        now: i64,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let provider = self.provider_name(&c.provider);
        let (released, live) = (c.phase == CloudPhase::Released, r.status.is_active());
        let ledger = self.released_instance(c);
        let unconfirmed = ledger.is_some_and(|i| i.status.is_alive());
        let (unverified, unknown) = (self.released_instance_unverified(c), self.released_instance_unknown(c));
        let phases = crate::cloud::phase_states(c, r, unconfirmed || unverified);
        let count = phases.len();

        let steps = phases.into_iter().enumerate().map(|(i, (p, state))| {
            let (done, current) = (state == PhaseState::Done, state == PhaseState::Now);
            let dot_el = match state {
                PhaseState::Now => {
                    dot(t.accent_fill(), 8., live, format!("cloud-{}", r.id)).into_any_element()
                }
                PhaseState::Failed => {
                    div().size(px(8.)).flex_none().rounded_full().bg(t.danger_text).into_any_element()
                }
                PhaseState::Done => {
                    div().size(px(8.)).flex_none().rounded_full().bg(t.text_secondary).into_any_element()
                }
                _ => div()
                    .size(px(8.))
                    .flex_none()
                    .rounded_full()
                    .border_1()
                    .border_color(t.line_strong)
                    .into_any_element(),
            };
            let label_col = match state {
                PhaseState::Now => t.text_primary,
                PhaseState::Failed => t.danger_text,
                PhaseState::Done => t.text_secondary,
                _ => t.text_tertiary,
            };
            vstack(6.)
                .flex_1()
                .flex_basis(px(0.))
                .min_w_0()
                .child(hstack(6.).h(px(8.)).child(dot_el).when(i + 1 < count, |d| {
                    d.child(div().flex_1().mr(px(6.)).h(px(2.)).rounded_full().bg(if done {
                        t.text_tertiary
                    } else {
                        t.line_default
                    }))
                }))
                .child(
                    text(ty::SM, label_col).when(current, |d| d.med()).whitespace_nowrap().child(p.label()),
                )
                .when_some(c.progress.filter(|_| current), |d, p| {
                    d.child(text(ty::SM, t.text_secondary).tnum().whitespace_nowrap().child(fmt_transfer(&p)))
                        .when_some(transfer_frac(&p), |d, f| {
                            d.child(div().w(px(96.)).child(progress(&t, f, t.accent_fill(), 2.)))
                        })
                })
        });

        let fact = |label: &str, width: Option<f32>, val: AnyElement| {
            vstack(4.)
                .map(|d| match width {
                    Some(w) => d.w_fix(w),
                    None => d.flex_1().min_w(px(210.)),
                })
                .child(caption(&t, label))
                .child(val)
        };
        let value = |s: String| text(ty::SM, t.text_primary).tnum().ellipsis().child(s).into_any_element();
        let line = offer_line(&c.offer);
        let warn =
            crate::cloud::panel_warning(c, unconfirmed, unknown, now).map(|(mark, words, to_settings)| {
                let row = notice_line(&t, mark, words, t.warning_solid, false);
                if !to_settings {
                    return row;
                }
                let link = div()
                    .id("cloud-warn-settings")
                    .flex_none()
                    .px(px(4.))
                    .mx(px(-4.))
                    .rounded(px(radius::SM))
                    .cursor_pointer()
                    .hover(|s| s.bg(t.bg_hover))
                    .child(text(ty::SM, t.accent_text).whitespace_nowrap().child("Settings › Cloud"));
                row.child(self.bind(
                    link,
                    "cloud-warn-settings",
                    radius::SM,
                    window,
                    cx,
                    act(|this, w, cx| this.navigate(Route::Settings, w, cx)),
                ))
            });

        let instance = if c.instance_id.is_some() {
            let el = div()
                .id("cloud-instance")
                .max_w_full()
                .px(px(4.))
                .mx(px(-4.))
                .rounded(px(radius::SM))
                .cursor_pointer()
                .hover(|s| s.bg(t.bg_hover))
                .tooltip(tip(format!("{line} — Open in Settings › Cloud"), None))
                .child(
                    hstack(4.)
                        .child(text(ty::SM, t.text_primary).min_w_0().ellipsis().child(line))
                        .child(icon("icons/chevron-right.svg", 12., t.text_secondary)),
                );
            self.bind(
                el,
                "cloud-instance",
                radius::SM,
                window,
                cx,
                act(|this, w, cx| this.navigate(Route::Settings, w, cx)),
            )
            .into_any_element()
        } else {
            div()
                .id("cloud-instance-plain")
                .max_w_full()
                .tooltip(tip(line.clone(), None))
                .child(value(line))
                .into_any_element()
        };

        let cost = crate::cloud::panel_cost(c, ledger, unverified);
        let limit = match c.deadline.as_deref().and_then(time::parse).filter(|_| !released) {
            Some(d) => format!("{} · stops by {}", fmt_hours(c.max_hours), time::local_deadline(d, now)),
            None => fmt_hours(c.max_hours),
        };
        let synced =
            c.synced.as_deref().and_then(time::parse).map_or("none yet".into(), |s| time::ago(s, now));
        let spot = self.run_spot_recovery(r, c);
        let spot_banner = spot.banner().map(|(mark, words, tone)| {
            let col = match tone {
                Tone::Danger => t.danger_solid,
                Tone::Warning => t.warning_solid,
                Tone::Info | Tone::Accent => t.accent_text,
                Tone::Success => t.success_solid,
                Tone::Neutral => t.text_secondary,
            };
            notice_line(&t, mark, words, col, true)
        });
        let spot_fact = div()
            .id("cloud-spot-fact")
            .tooltip(tip(spot.fact_tooltip(), None))
            .child(value(spot.fact_value()))
            .into_any_element();
        let title = r.cloud_pending().map_or_else(|| "Cloud".into(), |p| cloud_wait_title(p, &provider));
        let strip = |d: folo_ui::Div| d.pad_xy(16., 8.).rule_t(&t);

        panel(&t)
            .col()
            .overflow_hidden()
            .child(panel_header(&t, &title))
            .child(div().flex().gap(px(8.)).px(px(16.)).pt(px(14.)).pb(px(12.)).children(steps))
            .children(warn.map(strip))
            .children(spot_banner.map(strip))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_x(px(24.))
                    .gap_y(px(12.))
                    .pad_xy(16., 12.)
                    .rule_t(&t)
                    .child(fact("Instance", None, instance))
                    .child(fact("Cost", Some(120.), value(cost)))
                    .child(fact("Limit", Some(220.), value(limit)))
                    .child(fact("Last checkpoint copy", Some(140.), value(synced)))
                    .child(fact("Spot auto-resume", Some(170.), spot_fact)),
            )
            .into_any_element()
    }
}

fn notice_line(t: &Theme, mark: &'static str, words: String, icon_color: Hsla, wrap: bool) -> folo_ui::Div {
    div()
        .flex()
        .items_start()
        .gap(px(8.))
        .child(div().pt(px(2.)).flex_none().child(icon(mark, 14., icon_color)))
        .child(text(ty::SM, t.text_secondary).grow_min0().when(wrap, |d| d.whitespace_normal()).child(words))
}
