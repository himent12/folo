//! Cloud run panel (phases, transfer, instance facts) and spot-preemption automatic checkpoint
//! recovery status derived from run state, `folo-server` preemption logs, errors, and instance ledger.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Hsla, InteractiveElement, IntoElement, ParentElement, StatefulInteractiveElement,
    Styled, Window, div, px,
};

use super::{RunDivExt, hstack, tnum_sm, vstack};
use crate::api::{
    CloudInstance, CloudPhase, Label, LogLevel, LogLine, Run, RunCloud, RunExt, RunStatus, time,
};
use crate::app::{FoloApp, act};
use crate::cloud::PhaseState;
use crate::controls::tip;
use crate::theme::{Theme, radius, theme, ty};
use crate::ui::*;

/// Default automatic preemption retry budget in `folo-server` (`MAX_PREEMPTION_RETRIES = 3`, `docs/CLOUD.md`).
pub const DEFAULT_MAX_PREEMPTION_RETRIES: u32 = 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SpotRecoveryState {
    Recovering,
    Recovered,
    RecoveryFailed,
    Exhausted,
    NoCheckpoint,
    StoppedDuringRecovery,
    Armed,
    WaitingForCheckpoint,
    NotUsed,
    Unsupported,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpotRecoveryStatus {
    pub state: SpotRecoveryState,
    pub retries: u32,
    pub max_retries: u32,
    pub replaced_instances: u32,
    pub resume_epoch: Option<u32>,
    pub backoff_s: Option<f32>,
    pub reason: Option<String>,
    pub server_restarted_during_recovery: bool,
}

fn plural_s(n: u32) -> &'static str {
    if n == 1 { "" } else { "s" }
}

impl SpotRecoveryStatus {
    pub fn fact_value(&self) -> String {
        use SpotRecoveryState as S;
        let (u, m) = (self.retries.max(1), self.max_retries);
        match self.state {
            S::Recovering => self.resume_epoch.map_or_else(
                || format!("Recovering · {u}/{m}"),
                |ep| format!("Recovering · {u}/{m} (ep {ep})"),
            ),
            S::Recovered => format!("Recovered · {u}/{m} used"),
            S::RecoveryFailed => format!("Recovery failed · {u}/{m}"),
            S::Exhausted => format!("Exhausted · {}/{m}", self.retries.max(m)),
            S::NoCheckpoint => "No checkpoint yet".into(),
            S::StoppedDuringRecovery => format!("Stopped · {u}/{m}"),
            S::Armed => format!("Armed · 0/{m} used"),
            S::WaitingForCheckpoint => format!("Waiting for ckpt · 0/{m}"),
            S::NotUsed => format!("0/{m} used"),
            S::Unsupported => "Not applicable".into(),
        }
    }

    pub fn fact_tooltip(&self) -> String {
        use SpotRecoveryState as S;
        let (u, m) = (self.retries.max(1), self.max_retries);
        match self.state {
            S::Recovering => format!("Worker preemption detected; folo serve is automatically replacing the instance and resuming from weights/last.folo (retry budget: {u}/{m})."),
            S::Recovered => {
                let wait = self.backoff_s.filter(|s| *s > 0.).map_or(String::new(), |s| format!(" after a {s:.1} s wait"));
                let reason = self.reason.as_deref().filter(|s| !s.is_empty()).map_or(String::new(), |s| format!(" ({s})"));
                format!("The replacement worker resumed from weights/last.folo{wait}. {u} of {m} retries used{reason}.")
            },
            S::RecoveryFailed => format!("Replacement instance failed before training resumed (attempt {u}/{m}). Synced checkpoint weights remain on disk — use Resume to continue manually."),
            S::Exhausted => format!("Automatic checkpoint resume used all {m} retry attempt(s). Synced weights are preserved on disk — use Resume to continue manually."),
            S::NoCheckpoint => "Worker was preempted without a resumable synced checkpoint (weights/last.folo), so automatic resume could not continue.".into(),
            S::StoppedDuringRecovery => "Run ended while automatic preemption recovery was underway; the last synced checkpoint stays on disk.".into(),
            S::Armed => format!("A synced checkpoint is on disk; if the spot instance is preempted, folo serve auto-resumes up to {m} times."),
            S::WaitingForCheckpoint => format!("Auto-resume (up to {m} retries) activates once the first checkpoint copies back to this server."),
            S::NotUsed => "No spot preemption occurred during this run.".into(),
            S::Unsupported => "Remote FOLO servers do not provision replacement instances automatically.".into(),
        }
    }

    pub fn header_badge(&self) -> Option<(&'static str, String, Tone)> {
        use SpotRecoveryState as S;
        let (u, m) = (self.retries.max(1), self.max_retries);
        match self.state {
            S::Recovering => Some(("icons/refresh-cw.svg", format!("Auto-resuming {u}/{m}"), Tone::Warning)),
            S::Recovered => Some(("icons/refresh-cw.svg", "Spot recovered".into(), Tone::Info)),
            S::RecoveryFailed => {
                Some(("icons/triangle-alert.svg", format!("Spot recovery failed ({u}/{m})"), Tone::Danger))
            }
            S::Exhausted => Some((
                "icons/triangle-alert.svg",
                format!("Spot retries exhausted ({}/{m})", self.retries.max(m)),
                Tone::Danger,
            )),
            _ => None,
        }
    }

    pub fn banner(&self) -> Option<(&'static str, String, Tone)> {
        use SpotRecoveryState as S;
        let ep = self.resume_epoch.map_or(String::new(), |e| format!(" from epoch {e}"));
        let backoff =
            self.backoff_s.filter(|s| *s > 0.0).map_or(String::new(), |s| format!(" after {s:.1}s backoff"));
        let cause =
            self.reason.as_deref().filter(|s| !s.is_empty()).map_or(String::new(), |r| format!(" ({r})"));
        let repl = if self.replaced_instances > 0 {
            format!(
                " · {} prior instance{} replaced",
                self.replaced_instances,
                plural_s(self.replaced_instances)
            )
        } else {
            String::new()
        };
        let (u, m) = (self.retries.max(1), self.max_retries);
        let restart = if self.server_restarted_during_recovery {
            " Server restarted mid-recovery and is continuing auto-resume."
        } else {
            ""
        };
        Some(match self.state {
            S::Recovering => (
                "icons/refresh-cw.svg",
                format!(
                    "Spot preemption recovery in progress (attempt {u}/{m}{backoff}): replacing instance and resuming{ep} from synced checkpoint weights/last.folo{cause}.{restart}{repl}"
                ),
                Tone::Warning,
            ),
            S::Recovered => {
                ("icons/refresh-cw.svg", format!("Resumed{ep} · {u} of {m} retries used"), Tone::Info)
            }
            S::RecoveryFailed => (
                "icons/triangle-alert.svg",
                format!(
                    "Spot preemption recovery failed (attempt {u}/{m}): replacement worker did not reach training{cause}. Synced checkpoint weights stay on disk — resume the run to try again.{repl}"
                ),
                Tone::Danger,
            ),
            S::Exhausted => (
                "icons/triangle-alert.svg",
                format!(
                    "Spot auto-resume exhausted all {}/{m} retry attempt(s){cause}. Synced checkpoint weights stay on disk — resume the run to continue.{repl}",
                    self.retries.max(m)
                ),
                Tone::Danger,
            ),
            S::NoCheckpoint => (
                "icons/triangle-alert.svg",
                format!(
                    "Worker was preempted{cause} without a resumable synced checkpoint (weights/last.folo unavailable), so automatic resume could not continue."
                ),
                Tone::Warning,
            ),
            S::StoppedDuringRecovery => (
                "icons/stop.svg",
                format!(
                    "Stopped during spot preemption recovery (attempt {u}/{m}). Synced checkpoint weights/last.folo kept on disk."
                ),
                Tone::Neutral,
            ),
            S::Armed | S::WaitingForCheckpoint | S::NotUsed | S::Unsupported => return None,
        })
    }

    pub fn failure_hint(&self) -> Option<String> {
        match self.state {
            SpotRecoveryState::RecoveryFailed => Some("Replacement instance provisioning or startup failed during automatic spot recovery. Synced weights stay on disk — click Resume to try again.".into()),
            SpotRecoveryState::Exhausted => Some(format!("Automatic spot recovery exhausted its {}-retry budget. Synced weights stay on disk — click Resume to launch a fresh instance from the last checkpoint.", self.max_retries)),
            SpotRecoveryState::NoCheckpoint => Some("The spot instance was lost without a resumable synced checkpoint. Use New run from this config to start again, or pick an on-demand offer.".into()),
            _ => None,
        }
    }
}

#[derive(Default)]
struct ParsedPreemptLog {
    attempt: Option<u32>,
    max_retries: Option<u32>,
    resume_epoch: Option<u32>,
    backoff_s: Option<f32>,
    reason: Option<String>,
    restarted_during_recovery: bool,
    confirmed_resumed_after_preempt: bool,
    stopped_during_recovery_log: bool,
    manual_resume_t: Option<String>,
}

const PREEMPT_SPLIT: &str = "); auto-resuming from synced checkpoint";

fn leading_u32(s: &str) -> Option<(u32, &str)> {
    let end = s.bytes().take_while(u8::is_ascii_digit).count();
    Some((s[..end].parse::<u32>().ok()?, &s[end..]))
}

fn leading_f32(s: &str) -> Option<f32> {
    let end = s.bytes().take_while(|b| b.is_ascii_digit() || *b == b'.').count();
    s[..end].parse::<f32>().ok().filter(|v| v.is_finite())
}

fn parse_preempt_logs(logs: &[LogLine]) -> ParsedPreemptLog {
    let mut out = ParsedPreemptLog::default();
    for line in logs.iter().filter(|l| matches!(l.level, LogLevel::Warn | LogLevel::Error | LogLevel::Info)) {
        let msg = line.message.as_str();
        if msg == "resuming from weights/last.folo" || msg == "no epoch finished before; starting over" {
            out = ParsedPreemptLog { manual_resume_t: Some(line.t.clone()), ..Default::default() };
            continue;
        }
        if msg.contains("server restarted during preemption recovery") {
            (out.restarted_during_recovery, out.confirmed_resumed_after_preempt) = (true, false);
            continue;
        }
        let lower = msg.to_ascii_lowercase();
        let active = out.attempt.is_some() || out.restarted_during_recovery;
        if lower.contains("during preemption recovery")
            || lower.contains("before a replacement worker could launch")
            || lower.contains("ended the run after worker preemption")
            || (active
                && !out.confirmed_resumed_after_preempt
                && lower.contains("ended the run before it trained"))
        {
            out.stopped_during_recovery_log = true;
            continue;
        }
        if let Some((prefix, suffix)) = msg.split_once(PREEMPT_SPLIT) {
            (out.confirmed_resumed_after_preempt, out.stopped_during_recovery_log) = (false, false);
            if let Some(why) =
                prefix.strip_prefix("worker preempted or lost (").map(str::trim).filter(|s| !s.is_empty())
            {
                out.reason = Some(why.into());
            }
            if let Some((ep, _)) = suffix.split_once("epoch ").and_then(|(_, r)| leading_u32(r)) {
                out.resume_epoch = Some(ep);
            }
            if let Some((a, rest)) = suffix.split_once("attempt ").and_then(|(_, r)| leading_u32(r)) {
                out.attempt = Some(out.attempt.map_or(a, |prev| prev.max(a)));
                if let Some((m, _)) = rest.strip_prefix('/').and_then(leading_u32).filter(|&(m, _)| m > 0) {
                    out.max_retries = Some(m);
                }
            }
            match suffix.split_once("after ") {
                Some((_, r)) => {
                    if let Some(s) = leading_f32(r) {
                        out.backoff_s = Some(s);
                    }
                }
                None => out.backoff_s = None,
            }
        } else if active && (msg.starts_with("the worker took the run as ") || msg.starts_with("epoch ")) {
            out.confirmed_resumed_after_preempt = true;
        }
    }
    out
}

fn parse_exhausted_max(error: &str) -> Option<u32> {
    leading_u32(error.split_once("exhausted all ")?.1).map(|(n, _)| n).filter(|&n| n > 0)
}

pub fn spot_recovery_status(
    r: &Run,
    c: &RunCloud,
    provider_provisions: bool,
    logs: Option<&[LogLine]>,
    instances: Option<&[CloudInstance]>,
) -> SpotRecoveryStatus {
    if !provider_provisions {
        return SpotRecoveryStatus {
            state: SpotRecoveryState::Unsupported,
            retries: 0,
            max_retries: 0,
            replaced_instances: 0,
            resume_epoch: None,
            backoff_s: None,
            reason: None,
            server_restarted_during_recovery: false,
        };
    }
    let parsed = logs.map(parse_preempt_logs).unwrap_or_default();
    let floor = parsed.manual_resume_t.as_deref();
    // One swarm attempt has multiple ledger records. Use the controller's actual
    // retry count from the log instead of counting siblings as replacements.
    let single = r.config.compute.as_ref().is_none_or(|v| v.swarm_size == 1);
    let ledger_replaced = instances.filter(|_| single).map_or(0, |list| {
        list.iter()
            .filter(|i| {
                i.run_id.as_deref() == Some(r.id.as_str())
                    && c.instance_id.as_deref() != Some(i.id.as_str())
                    && floor.is_none_or(|t| i.created.as_str() >= t)
            })
            .count() as u32
    });
    let err_lower = r.error.as_deref().unwrap_or("").to_ascii_lowercase();
    let exhausted_max = parse_exhausted_max(&err_lower);
    let max_retries = exhausted_max.or(parsed.max_retries).unwrap_or(DEFAULT_MAX_PREEMPTION_RETRIES);
    let err_exhausted = r.status == RunStatus::Failed
        && (exhausted_max.is_some() || err_lower.contains("automatic checkpoint resume exhausted"));
    let err_no_ckpt = r.status == RunStatus::Failed
        && ((err_lower.contains("no synced checkpoint") && err_lower.contains("auto-resume"))
            || err_lower.contains("no incomplete training state to auto-resume")
            || err_lower.contains("no incomplete weights/last.folo"));
    let has_evidence = parsed.attempt.is_some()
        || parsed.restarted_during_recovery
        || parsed.stopped_during_recovery_log
        || err_exhausted
        || err_no_ckpt
        || err_lower.contains("during preemption recovery");
    let replaced_instances = if has_evidence { ledger_replaced } else { 0 };
    let retries = parsed.attempt.unwrap_or(0).max(replaced_instances).max(exhausted_max.unwrap_or(0));

    let has_activity = retries > 0 || parsed.restarted_during_recovery;
    let ended_early = c.ended_in.is_some_and(|p| p < CloudPhase::Training);
    let unconfirmed = logs.is_some()
        && (parsed.attempt.is_some() || parsed.restarted_during_recovery)
        && !parsed.confirmed_resumed_after_preempt;
    let releasing_failed = r.status.is_active()
        && c.phase >= CloudPhase::Releasing
        && has_activity
        && (ended_early || unconfirmed);
    let stopped_in_recovery = (r.status == RunStatus::Stopped
        && (parsed.stopped_during_recovery_log
            || err_lower.contains("during preemption recovery")
            || (has_activity && ended_early)))
        || (releasing_failed && parsed.stopped_during_recovery_log);
    let failed_in_recovery = (r.status == RunStatus::Failed && has_activity && (ended_early || unconfirmed))
        || (releasing_failed && !parsed.stopped_during_recovery_log);

    let state = if err_exhausted {
        SpotRecoveryState::Exhausted
    } else if err_no_ckpt {
        SpotRecoveryState::NoCheckpoint
    } else if stopped_in_recovery {
        SpotRecoveryState::StoppedDuringRecovery
    } else if failed_in_recovery {
        SpotRecoveryState::RecoveryFailed
    } else if has_activity {
        if r.status.is_active() && c.phase < CloudPhase::Training {
            SpotRecoveryState::Recovering
        } else {
            SpotRecoveryState::Recovered
        }
    } else if r.status.is_active() {
        if c.synced.is_some() { SpotRecoveryState::Armed } else { SpotRecoveryState::WaitingForCheckpoint }
    } else {
        SpotRecoveryState::NotUsed
    };

    SpotRecoveryStatus {
        state,
        retries,
        max_retries,
        replaced_instances,
        resume_epoch: parsed.resume_epoch,
        backoff_s: parsed.backoff_s,
        reason: parsed.reason,
        server_restarted_during_recovery: parsed.restarted_during_recovery,
    }
}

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
        let width = r.config.compute.as_ref().map_or(1, |v| v.swarm_size);
        let swarm = width > 1;
        let pending_peer = self.cloud.instances.ready().filter(|_| released && swarm).and_then(|list| {
            list.iter().find(|i| i.run_id.as_deref() == Some(r.id.as_str()) && i.status.is_alive())
        });
        let ledger = pending_peer.or_else(|| self.released_instance(c));
        let unconfirmed = ledger.is_some_and(|i| i.status.is_alive());
        let (unverified, unknown) = (self.released_instance_unverified(c), self.released_instance_unknown(c));
        let phases = crate::cloud::phase_states(c, r, unconfirmed || unverified);
        let count = phases.len();

        let steps = phases.into_iter().enumerate().map(|(i, (p, state))| {
            let (done, current) = (state == PhaseState::Done, state == PhaseState::Now);
            let dot_base = || div().size(px(8.)).flex_none().rounded_full();
            let (dot_el, label_col) = match state {
                PhaseState::Now => (
                    dot(t.accent_fill(), 8., live, format!("cloud-{}", r.id)).into_any_element(),
                    t.text_primary,
                ),
                PhaseState::Failed => (dot_base().bg(t.danger_text).into_any_element(), t.danger_text),
                PhaseState::Done => (dot_base().bg(t.text_secondary).into_any_element(), t.text_secondary),
                _ => (dot_base().border_1().border_color(t.line_strong).into_any_element(), t.text_tertiary),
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
                    d.child(tnum_sm(t.text_secondary, fmt_transfer(&p)).whitespace_nowrap())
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
        let value = |s: String| tnum_sm(t.text_primary, s).ellipsis().into_any_element();
        let line = if swarm { format!("{width} × {}", offer_line(&c.offer)) } else { offer_line(&c.offer) };
        let settings_link =
            |key: &'static str, el: folo_ui::Stateful<folo_ui::Div>, cx: &mut Context<Self>| {
                let instance_id = pending_peer.map(|i| i.id.clone()).or_else(|| c.instance_id.clone());
                self.bind(
                    el.accessible("Cloud settings", folo_ui::AccessibleRole::Button)
                        .px(px(4.))
                        .mx(px(-4.))
                        .rounded(px(radius::SM))
                        .cursor_pointer()
                        .hover(|s| s.bg(t.bg_hover)),
                    key,
                    radius::SM,
                    window,
                    cx,
                    act(move |this, w, cx| this.open_cloud_settings(instance_id.clone(), w, cx)),
                )
            };
        let warn =
            crate::cloud::panel_warning(c, unconfirmed, unknown, now).map(|(mark, words, to_settings)| {
                let row = notice_line(&t, mark, words, t.warning_solid, false);
                if !to_settings {
                    return row;
                }
                let link = div()
                    .id("cloud-warn-settings")
                    .flex_none()
                    .child(text(ty::SM, t.accent_text).whitespace_nowrap().child("Settings › Cloud"));
                row.child(settings_link("cloud-warn-settings", link, cx))
            });

        let instance = if swarm || c.instance_id.is_some() {
            let el = div()
                .id("cloud-instance")
                .max_w_full()
                .tooltip(tip(format!("{line} — Open in Settings › Cloud"), None))
                .child(
                    hstack(4.)
                        .child(text(ty::SM, t.text_primary).min_w_0().ellipsis().child(line))
                        .child(icon("icons/chevron-right.svg", 12., t.text_secondary)),
                );
            settings_link("cloud-instance", el, cx).into_any_element()
        } else {
            div()
                .id("cloud-instance-plain")
                .max_w_full()
                .tooltip(tip(line.clone(), None))
                .child(value(line))
                .into_any_element()
        };

        let cost = crate::cloud::panel_cost(c, ledger, unverified);
        let (limit_label, limit) = match c.deadline.as_deref().and_then(time::parse).filter(|_| !released) {
            Some(d) => {
                (format!("Stop request · {} limit", fmt_hours(c.max_hours)), time::local_deadline(d, now))
            }
            None => ("Time limit".into(), fmt_hours(c.max_hours)),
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
        let title = if swarm {
            format!("Colab · {width} GPUs")
        } else {
            r.cloud_pending().map_or_else(|| "Cloud".into(), |p| cloud_wait_title(p, &provider))
        };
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
                    .child(fact(if swarm { "GPU swarm" } else { "Instance" }, None, instance))
                    .child(fact("Cost", Some(120.), value(cost)))
                    .child(fact(&limit_label, Some(184.), tnum_sm(t.text_primary, limit).into_any_element()))
                    .child(fact("Last checkpoint copy", Some(140.), value(synced)))
                    .child(fact(
                        if swarm { "Swarm retries" } else { "Spot auto-resume" },
                        Some(170.),
                        spot_fact,
                    )),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Backend, CloudInstanceStatus, mock::MockBackend};

    fn fixture() -> (Run, RunCloud) {
        let r = MockBackend::with_cloud_runs(0, true).run("run_c2e1").unwrap();
        let c = r.cloud.clone().unwrap();
        (r, c)
    }

    fn log_at(t: &str, level: LogLevel, message: &str) -> LogLine {
        LogLine { t: t.into(), level, message: message.into() }
    }

    fn old_inst(r: &Run, c: &RunCloud, id: &str, created: &str) -> CloudInstance {
        CloudInstance {
            id: id.into(),
            connection_id: c.connection_id.clone(),
            provider: c.provider.clone(),
            provider_ref: Some("pod-old".into()),
            name: "folo-old".into(),
            run_id: Some(r.id.clone()),
            offer: c.offer.clone(),
            status: CloudInstanceStatus::Terminated,
            created: created.into(),
            ended: Some("2026-11-08T06:00:00Z".into()),
            deadline: None,
            cost_usd: Some(0.50),
            error: None,
        }
    }

    #[test]
    fn armed_waiting_unsupported_and_preemption_log_parsing() {
        let (mut r, mut c) = fixture();
        let remote = spot_recovery_status(&r, &c, false, None, None);
        assert_eq!(
            (remote.state, remote.fact_value()),
            (SpotRecoveryState::Unsupported, "Not applicable".into())
        );
        assert!(remote.banner().is_none() && remote.header_badge().is_none());

        c.synced = Some("2026-11-08T07:20:00Z".into());
        let armed = spot_recovery_status(&r, &c, true, Some(&[]), Some(&[]));
        assert_eq!((armed.state, armed.fact_value()), (SpotRecoveryState::Armed, "Armed · 0/3 used".into()));
        assert!(armed.banner().is_none());

        c.synced = None;
        let waiting = spot_recovery_status(&r, &c, true, Some(&[]), Some(&[]));
        assert!(
            waiting.state == SpotRecoveryState::WaitingForCheckpoint && waiting.fact_value().contains("0/3")
        );

        (r.status, c.phase) = (RunStatus::Completed, CloudPhase::Released);
        let done = spot_recovery_status(&r, &c, true, Some(&[]), Some(&[]));
        assert_eq!((done.state, done.fact_value()), (SpotRecoveryState::NotUsed, "0/3 used".into()));

        let logs = [log_at(
            "2026-11-08T07:20:00Z",
            LogLevel::Warn,
            "worker preempted or lost (attempt 9/9 after 99s epoch 999); auto-resuming from synced checkpoint weights/last.folo (epoch 14, attempt 2/3 after 10.0s backoff)",
        )];
        (r.status, c.phase) = (RunStatus::Queued, CloudPhase::Syncing);
        let st = spot_recovery_status(&r, &c, true, Some(&logs), None);
        assert_eq!(
            (st.state, st.retries, st.max_retries, st.resume_epoch, st.backoff_s, st.reason.as_deref()),
            (
                SpotRecoveryState::Recovering,
                2,
                3,
                Some(14),
                Some(10.0),
                Some("attempt 9/9 after 99s epoch 999")
            )
        );
        assert!(st.header_badge().is_some_and(|(_, l, t)| l == "Auto-resuming 2/3" && t == Tone::Warning));

        (r.status, c.phase) = (RunStatus::Running, CloudPhase::Training);
        let rec = spot_recovery_status(&r, &c, true, Some(&logs), None);
        assert_eq!(
            (rec.state, rec.fact_value()),
            (SpotRecoveryState::Recovered, "Recovered · 2/3 used".into())
        );
        assert!(rec.header_badge().is_some_and(|(_, l, t)| l == "Spot recovered" && t == Tone::Info));
        assert!(
            rec.banner().is_some_and(
                |(_, l, t)| l == "Resumed from epoch 14 · 2 of 3 retries used" && t == Tone::Info
            )
        );
        assert!(rec.fact_tooltip().contains("weights/last.folo after a 10.0 s wait"));

        for (t, msg, want) in [
            (
                "2026-11-08T07:21:00Z",
                "worker preempted or lost (spot reclaimed); auto-resuming from synced checkpoint weights/last.folo (epoch 15, attempt 3/3 after .s backoff)",
                Some(10.0),
            ),
            (
                "2026-11-08T07:22:00Z",
                "worker preempted or lost (spot reclaimed); auto-resuming from synced checkpoint weights/last.folo (epoch 15, attempt 3/3)",
                None,
            ),
        ] {
            assert_eq!(
                spot_recovery_status(
                    &r,
                    &c,
                    true,
                    Some(&[logs[0].clone(), log_at(t, LogLevel::Warn, msg)]),
                    None
                )
                .backoff_s,
                want
            );
        }
    }

    #[test]
    fn failure_deadline_manual_resume_exhausted_and_ledger_rules() {
        let (mut r, mut c) = fixture();
        let eval =
            |r: &Run, c: &RunCloud, logs: &[LogLine]| spot_recovery_status(r, c, true, Some(logs), None);
        let preempt = log_at(
            "2026-11-08T06:00:00Z",
            LogLevel::Warn,
            "worker preempted or lost (spot reclaimed); auto-resuming from synced checkpoint weights/last.folo (epoch 12, attempt 1/3 after 10.0s backoff)",
        );
        let p1 = std::slice::from_ref(&preempt);

        (r.status, r.error_code, r.error, c.phase, c.ended_in) = (
            RunStatus::Failed,
            Some("cloud_provider_error".into()),
            Some("RunPod out of stock".into()),
            CloudPhase::Released,
            Some(CloudPhase::Provisioning),
        );
        let failed_rec = eval(&r, &c, p1);
        assert_eq!(failed_rec.state, SpotRecoveryState::RecoveryFailed);
        assert!(
            failed_rec.header_badge().is_some_and(|(_, _, t)| t == Tone::Danger)
                && failed_rec.failure_hint().is_some()
        );

        (r.status, c.phase) = (RunStatus::Running, CloudPhase::Releasing);
        assert_eq!(eval(&r, &c, p1).state, SpotRecoveryState::RecoveryFailed);

        let dl = |lvl, msg| [preempt.clone(), log_at("2026-11-08T06:01:00Z", lvl, msg)];
        assert_eq!(
            eval(&r, &c, &dl(LogLevel::Warn, "the time limit of 4 h ended the run before it trained")).state,
            SpotRecoveryState::StoppedDuringRecovery
        );

        let (mut r_i, mut c_i) = fixture();
        (r_i.status, c_i.phase, c_i.ended_in) =
            (RunStatus::Stopped, CloudPhase::Released, Some(CloudPhase::Provisioning));
        let init_st = eval(
            &r_i,
            &c_i,
            &[log_at(
                "2026-11-08T06:01:00Z",
                LogLevel::Info,
                "the time limit of 4 h ended the run before it trained",
            )],
        );
        assert_eq!((init_st.state, init_st.retries), (SpotRecoveryState::NotUsed, 0));

        (r.status, r.error) = (RunStatus::Stopped, None);
        assert_eq!(
            eval(
                &r,
                &c,
                &dl(LogLevel::Warn, "the time limit of 4 h ended the run during preemption recovery")
            )
            .state,
            SpotRecoveryState::StoppedDuringRecovery
        );
        (r.status, r.error) = (
            RunStatus::Failed,
            Some("server restarted during preemption recovery, but no incomplete weights/last.folo is available to resume from".into()),
        );
        assert_eq!(eval(&r, &c, p1).state, SpotRecoveryState::NoCheckpoint);

        let (mut r3, mut c3) = fixture();
        (r3.status, c3.phase, c3.synced) =
            (RunStatus::Queued, CloudPhase::Provisioning, Some("2026-11-08T06:00:00Z".into()));
        let resumed =
            [preempt, log_at("2026-11-08T07:00:00Z", LogLevel::Info, "resuming from weights/last.folo")];
        let fresh = spot_recovery_status(
            &r3,
            &c3,
            true,
            Some(&resumed),
            Some(&[old_inst(&r3, &c3, "ci_old_attempt", "2026-11-08T05:30:00Z")]),
        );
        assert_eq!((fresh.state, fresh.retries, fresh.replaced_instances), (SpotRecoveryState::Armed, 0, 0));

        (r.status, r.error_code, c.phase) =
            (RunStatus::Failed, Some("cloud_instance_lost".into()), CloudPhase::Released);
        r.error = Some("worker terminated by provider; automatic checkpoint resume exhausted all 4 attempt(s) — the weights copied so far stay".into());
        let ex = spot_recovery_status(&r, &c, true, None, None);
        assert_eq!((ex.state, ex.retries, ex.max_retries), (SpotRecoveryState::Exhausted, 4, 4));
        r.error = Some("spot reclaimed; the synced weights/last.folo has no incomplete training state to auto-resume from".into());
        assert_eq!(spot_recovery_status(&r, &c, true, None, None).state, SpotRecoveryState::NoCheckpoint);

        let (r2, mut c2) = fixture();
        c2.synced = Some("2026-11-08T06:05:00Z".into());
        let replaced = old_inst(&r2, &c2, "ci_old_spot", "2026-11-08T05:00:00Z");
        let no_logs = spot_recovery_status(&r2, &c2, true, None, Some(std::slice::from_ref(&replaced)));
        assert_eq!(
            (no_logs.state, no_logs.replaced_instances, no_logs.retries),
            (SpotRecoveryState::Armed, 0, 0)
        );
        let p_log = [log_at(
            "2026-11-08T06:01:00Z",
            LogLevel::Warn,
            "worker preempted or lost (reclaimed); auto-resuming from synced checkpoint weights/last.folo (epoch 4, attempt 1/3 after 10.0s backoff)",
        )];
        let with_logs = spot_recovery_status(&r2, &c2, true, Some(&p_log), Some(&[replaced]));
        assert_eq!(
            (with_logs.state, with_logs.replaced_instances, with_logs.retries),
            (SpotRecoveryState::Recovered, 1, 1)
        );
    }
}
