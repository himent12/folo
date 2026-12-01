//! A run's log panel: its lines, level and search filters, truncation notice, keyboard scrolling and copying.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Focusable, InteractiveElement, IntoElement, ParentElement,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::{RunDivExt, flex_panel, hbetween, hstack, hwrap, nbsp_count, scroll_key_offset};
use crate::api::{LogLevel, LogLine, Run, RunStatus, time};
use crate::app::{FoloApp, LogFilter, act};
use crate::controls::Btn;
use crate::screens::loading_rows;
use crate::store::Load;
use crate::theme::{radius, theme, ty};
use crate::ui::*;

pub(crate) const LOG_DISPLAY_CAP: usize = 300;
const LOG_LINE: f32 = 21.;
const LOG_H: f32 = 372.;

type BufKey = (String, u64, usize, usize);

#[derive(Default)]
pub(crate) struct LogFilterCache {
    counts_key: Option<BufKey>,
    counts: (usize, usize),
    filter_key: Option<(BufKey, LogFilter, String)>,
    indices: Vec<usize>,
    #[cfg(test)]
    recomputes: usize,
}

impl LogFilterCache {
    pub(crate) fn ensure(
        &mut self,
        run_id: &str,
        log_rev: u64,
        lines: &[LogLine],
        filter: LogFilter,
        query: &str,
    ) {
        let (ptr, len) = (lines.as_ptr() as usize, lines.len());
        let matches_buf = |k: &BufKey| k.0 == run_id && k.1 == log_rev && k.2 == ptr && k.3 == len;
        if !self.counts_key.as_ref().is_some_and(matches_buf) {
            self.counts = level_counts(lines);
            self.counts_key = Some((run_id.into(), log_rev, ptr, len));
        }
        if !self.filter_key.as_ref().is_some_and(|(b, f, q)| matches_buf(b) && *f == filter && q == query) {
            self.indices = filter_log_indices(lines, filter, query);
            self.filter_key = Some(((run_id.into(), log_rev, ptr, len), filter, query.into()));
            #[cfg(test)]
            {
                self.recomputes += 1;
            }
        }
    }

    pub(crate) fn counts(&self) -> (usize, usize) {
        self.counts
    }
    pub(crate) fn indices(&self) -> &[usize] {
        &self.indices
    }
    pub(crate) fn clear(&mut self) {
        (self.counts_key, self.counts, self.filter_key) = (None, (0, 0), None);
        self.indices.clear();
    }
}

fn level_tag(level: LogLevel) -> &'static str {
    match level {
        LogLevel::Debug => "DBG",
        LogLevel::Info => "INF",
        LogLevel::Warn => "WRN",
        LogLevel::Error => "ERR",
    }
}

impl FoloApp {
    pub(super) fn logs_panel(
        &mut self,
        r: &Run,
        beside: bool,
        with_ckpt_cli: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let filter = self.log_filter;
        let query = self.log_search.read(cx).text().to_string();
        let filtered = filter != LogFilter::All || !query.trim().is_empty();
        let log_fh = self.fh("log-scroll", cx);
        let log_ring = self.ring(&log_fh, window);
        if log_ring {
            self.hint_keys("↑ ↓ a line · PgUp / PgDn a screen · Home / End the first and last lines");
        }
        let log_chrome = self.scroll_chrome(self.log_scroll.clone(), t.bg_inset, 0., 0., cx);
        if let Some(Load::Ready(hist)) = self.store.logs.get(&r.id) {
            self.log_cache.ensure(&r.id, self.store.log_rev, &hist.lines, filter, &query);
        }
        let logs_failed = self.store.logs.get(&r.id).is_some_and(|l| l.error().is_some());
        let retry_anchor = self.passing_anchor("run-logs-retry", logs_failed, cx);

        let (notice, copy_btn, warns, errors, body) = match self.store.logs.get(&r.id) {
            Some(Load::Ready(hist)) => {
                let (total_in_buf, dropped) = (hist.lines.len(), hist.dropped);
                let (warns, errors) = self.log_cache.counts();
                let shown = self.log_cache.indices();
                let matched = shown.len();
                let start = matched.saturating_sub(LOG_DISPLAY_CAP);
                let notice = truncation_notice(total_in_buf, dropped, matched, matched - start, filtered);
                let empty_msg =
                    empty_log_message(total_in_buf, dropped, r.status.is_active(), filter, &query);
                let (copy_btn, clear_btn) = {
                    let mut ui = self.ui_ctx(window, cx);
                    let copy = if total_in_buf == 0 {
                        None
                    } else if matched == 0 {
                        Some(
                            ui.dis(
                                "log-copy",
                                "Copy matching",
                                Btn::Secondary,
                                Some("icons/copy.svg"),
                                "No matching log lines to copy",
                            )
                            .into_any_element(),
                        )
                    } else {
                        let rid = r.id.clone();
                        let label = if filtered { "Copy matching" } else { "Copy log" };
                        let tip_msg = if filtered {
                            format!(
                                "Copy {}",
                                counted(matched as u64, "matching log line", "matching log lines")
                            )
                        } else if dropped > 0 {
                            format!(
                                "Copy the latest {}",
                                counted(matched as u64, "loaded log line", "loaded log lines")
                            )
                        } else {
                            format!("Copy {}", counted(matched as u64, "log line", "log lines"))
                        };
                        Some(
                            ui.sec_tip(
                                "log-copy",
                                label,
                                Some("icons/copy.svg"),
                                tip_msg,
                                move |this, _, cx| this.copy_log(&rid, cx),
                            )
                            .into_any_element(),
                        )
                    };
                    let clear = (total_in_buf > 0 && matched == 0).then(|| {
                        ui.sec("log-clear-filters", "Clear filters", None, |this, w, cx| {
                            this.log_filter = LogFilter::All;
                            this.log_search.update(cx, |i, cx| i.set_text("", cx));
                            this.log_follow = true;
                            this.log_scroll.scroll_to_bottom();
                            w.focus(&this.log_search.read(cx).focus_handle(cx));
                            cx.notify();
                        })
                    });
                    (copy, clear)
                };
                let scroll = div()
                    .relative()
                    .flex_1()
                    .col()
                    .child(
                        div()
                            .id("log-scroll")
                            .track_focus(&log_fh)
                            .on_key_down(cx.listener(|this, ev: &folo_ui::KeyDownEvent, _, cx| {
                                let Some((to, max)) =
                                    scroll_key_offset(&this.log_scroll, LOG_LINE, &ev.keystroke.key)
                                else {
                                    return;
                                };
                                this.log_follow = max - to < px(8.);
                                this.log_last_y = to;
                                cx.stop_propagation();
                                cx.notify();
                            }))
                            .flex_1()
                            .when(beside, |d| {
                                d.flex_basis(px(0.)).min_h(px(if with_ckpt_cli { 220. } else { LOG_H }))
                            })
                            .when(!beside, |d| d.h(px(LOG_H)))
                            .overflow_y_scroll()
                            .track_scroll(&self.log_scroll)
                            .bg(t.bg_inset)
                            .py(px(10.))
                            .when(shown.is_empty(), |d| {
                                d.child(
                                    hwrap(10.)
                                        .pad_xy(16., 4.)
                                        .child(text(ty::SM, t.text_tertiary).child(empty_msg))
                                        .children(clear_btn),
                                )
                            })
                            .children(shown[start..].iter().map(|&idx| {
                                let l = &hist.lines[idx];
                                let color = match l.level {
                                    LogLevel::Debug | LogLevel::Info => t.text_tertiary,
                                    LogLevel::Warn => t.warning_text,
                                    LogLevel::Error => t.danger_text,
                                };
                                let clock = time::parse(&l.t).map(time::local_clock).unwrap_or_default();
                                div()
                                    .flex()
                                    .gap(px(12.))
                                    .pad_xy(16., 2.)
                                    .font_family(crate::theme::MONO)
                                    .text_size(px(ty::SM.size))
                                    .line_height(px(17.))
                                    .when(l.level == LogLevel::Error, |d| d.bg(t.danger_muted))
                                    .child(div().flex_none().text_color(t.text_tertiary).child(clock))
                                    .child(div().w_fix(24.).text_color(color).child(level_tag(l.level)))
                                    .child(
                                        div()
                                            .grow_min0()
                                            .text_color(if l.level == LogLevel::Debug {
                                                t.text_tertiary
                                            } else {
                                                t.text_secondary
                                            })
                                            .flex()
                                            .flex_wrap()
                                            .gap_x(px(7.))
                                            .children(log_fields(&l.message).into_iter().map(|f| {
                                                let long = f.chars().count() > 36;
                                                div()
                                                    .max_w_full()
                                                    .when(!long, |d| d.whitespace_nowrap())
                                                    .child(f)
                                            })),
                                    )
                            })),
                    )
                    .children(log_chrome)
                    .when(log_ring, |d| d.child(crate::app::focus_ring(&t, radius::SM)))
                    .into_any_element();
                (notice, copy_btn, warns, errors, scroll)
            }
            Some(Load::Failed(e)) => {
                let (msg, rid) = (e.message.clone(), r.id.clone());
                let body =
                    self.ui_ctx(window, cx)
                        .retry_row(&t, "run-logs-retry", msg, move |this, _, cx| this.retry_logs(&rid, cx));
                (None, None, 0, 0, body)
            }
            _ => (None, None, 0, 0, loading_rows(&t, "logs", 8).into_any_element()),
        };

        let switched = self.log_run.as_deref() != Some(r.id.as_str());
        if switched {
            (self.log_run, self.log_follow, self.log_last_y) =
                (Some(r.id.clone()), true, -self.log_scroll.offset().y);
        }
        let (y, max) = (-self.log_scroll.offset().y, self.log_scroll.max_offset().height);
        if !switched && y != self.log_last_y {
            (self.log_follow, self.log_last_y) = (max - y < px(8.), y);
        }
        let rev = self.store.log_rev;
        if self.log_follow && (switched || rev != self.log_seen || max - y >= px(8.)) {
            self.log_scroll.scroll_to_bottom();
        }
        self.log_seen = rev;
        let at_bottom = self.log_follow;

        let filters = [LogFilter::All, LogFilter::Warn, LogFilter::Error];
        let (warn_lbl, err_lbl) =
            (nbsp_count("Warn", int(warns as u64)), nbsp_count("Error", int(errors as u64)));
        let levels = self.ui_ctx(window, cx).seg(
            "log-level",
            &["All", &warn_lbl, &err_lbl],
            filters.iter().position(|f| *f == filter).unwrap_or(0),
            move |this, i, _, _| {
                this.log_filter = filters[i];
                this.log_follow = true;
                this.log_scroll.scroll_to_bottom();
            },
        );
        let search = self.search_field("log-search", self.log_search.clone(), 210., window, cx);
        let follow = if r.status != RunStatus::Running {
            div().into_any_element()
        } else if at_bottom {
            hstack(6.)
                .child(dot(t.accent_fill(), 6., true, "log-live"))
                .child(text(ty::SM, t.text_tertiary).child("Following"))
                .into_any_element()
        } else {
            let el = hstack(4.)
                .id("log-resume")
                .px(px(6.))
                .h(px(20.))
                .rounded(px(radius::SM))
                .cursor_pointer()
                .hover(|s| s.bg(t.bg_hover))
                .active(|s| s.bg(t.bg_active))
                .child(text(ty::SM, t.text_secondary).child("Resume following"))
                .child(icon("icons/chevron-down.svg", 12., t.text_secondary));
            self.bind(
                el,
                "log-resume",
                radius::SM,
                window,
                cx,
                act(|this, _, cx| {
                    this.log_follow = true;
                    this.log_scroll.scroll_to_bottom();
                    cx.notify();
                }),
            )
            .into_any_element()
        };
        let toolbar = hbetween(8.).pad_xy(16., 8.).rule_b(&t).child(levels).child(search);

        flex_panel(&t)
            .overflow_hidden()
            .child(panel_header(&t, "Logs").child(hstack(12.).child(follow).children(copy_btn)))
            .child(toolbar)
            .children(retry_anchor)
            .when_some(notice, |d, msg| {
                d.child(
                    div()
                        .id("log-truncation-notice")
                        .pad_xy(16., 6.)
                        .rule_b(&t)
                        .bg(t.bg_panel)
                        .flex()
                        .items_start()
                        .gap(px(6.))
                        .child(div().pt(px(2.)).flex_none().child(icon(
                            "icons/info.svg",
                            12.,
                            t.text_tertiary,
                        )))
                        .child(text(ty::SM, t.text_tertiary).grow_min0().whitespace_normal().child(msg)),
                )
            })
            .child(body)
            .into_any_element()
    }

    pub(crate) fn copy_log(&mut self, id: &str, cx: &mut Context<Self>) {
        let query = self.log_search.read(cx).text().to_string();
        let filtered = self.log_filter != LogFilter::All || !query.trim().is_empty();
        if let Some(Load::Ready(hist)) = self.store.logs.get(id) {
            self.log_cache.ensure(id, self.store.log_rev, &hist.lines, self.log_filter, &query);
        } else {
            return;
        }
        let Some(hist) = self.store.logs.get(id).and_then(|l| l.ready()) else { return };
        let indices = self.log_cache.indices();
        if indices.is_empty() {
            return;
        }
        let shown: Vec<&LogLine> = indices.iter().map(|&i| &hist.lines[i]).collect();
        cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(format_log_lines(&shown)));
        let label = if filtered {
            counted(shown.len() as u64, "matching log line", "matching log lines")
        } else {
            counted(shown.len() as u64, "log line", "log lines")
        };
        self.toast(Tone::Neutral, format!("Copied {label}"), None, cx);
    }
}

pub(crate) fn format_log_lines(lines: &[&LogLine]) -> String {
    lines
        .iter()
        .map(|l| {
            format!(
                "{} {} {}\n",
                time::parse(&l.t).map(time::local_clock).unwrap_or_default(),
                level_tag(l.level),
                l.message
            )
        })
        .collect()
}

fn level_matches_query(level: LogLevel, q: &str) -> bool {
    match level {
        LogLevel::Debug => matches!(q, "dbg" | "debug"),
        LogLevel::Info => matches!(q, "inf" | "info"),
        LogLevel::Warn => matches!(q, "wrn" | "warn" | "warning"),
        LogLevel::Error => matches!(q, "err" | "error"),
    }
}

pub(crate) fn filter_log_indices(lines: &[LogLine], filter: LogFilter, query: &str) -> Vec<usize> {
    let q = query.trim().to_lowercase();
    let q_slash = q.contains('\\').then(|| q.replace('\\', "/"));
    let q_norm = q_slash.as_deref().unwrap_or(&q);
    lines
        .iter()
        .enumerate()
        .filter_map(|(i, l)| {
            if !shows(filter, l.level) {
                return None;
            }
            if q.is_empty() || level_matches_query(l.level, &q) {
                return Some(i);
            }
            let lower = l.message.to_lowercase();
            (lower.contains(&q)
                || (q_slash.is_some() && lower.contains(q_norm))
                || (lower.contains('\\') && lower.replace('\\', "/").contains(q_norm)))
            .then_some(i)
        })
        .collect()
}

#[cfg(test)]
pub(crate) fn filter_log_lines<'a>(lines: &'a [LogLine], filter: LogFilter, query: &str) -> Vec<&'a LogLine> {
    filter_log_indices(lines, filter, query).into_iter().map(|i| &lines[i]).collect()
}

pub(crate) fn empty_log_message(
    total_lines: usize,
    dropped: u64,
    active: bool,
    filter: LogFilter,
    query: &str,
) -> &'static str {
    if total_lines == 0 {
        return if active { "No log entries yet." } else { "No log entries in this run." };
    }
    if !query.trim().is_empty() {
        return match filter {
            LogFilter::All => "No log lines match your search.",
            LogFilter::Warn => "No warnings or errors match your search.",
            LogFilter::Error => "No errors match your search.",
        };
    }
    match (filter, dropped > 0) {
        (LogFilter::Error, true) => "No errors in the loaded log lines.",
        (LogFilter::Error, false) => "No errors in this run's log.",
        (LogFilter::Warn, true) => "No warnings or errors in the loaded log lines.",
        (LogFilter::Warn, false) => "No warnings or errors in this run's log.",
        (LogFilter::All, _) => "No log entries yet.",
    }
}

pub(crate) fn truncation_notice(
    buf_len: usize,
    dropped: u64,
    matched: usize,
    displayed: usize,
    filtered: bool,
) -> Option<String> {
    let hidden = matched.saturating_sub(displayed) as u64;
    if filtered {
        match (hidden > 0, dropped > 0) {
            (true, true) => Some(format!(
                "Showing the latest {} of {} matching lines ({} earlier omitted from history).",
                int(displayed as u64),
                int(matched as u64),
                int(dropped)
            )),
            (true, false) => Some(format!(
                "Showing the latest {} of {} matching lines.",
                int(displayed as u64),
                int(matched as u64)
            )),
            (false, true) => Some(format!(
                "Filtered over the latest {} lines ({} earlier omitted from history).",
                int(buf_len as u64),
                int(dropped)
            )),
            (false, false) => None,
        }
    } else {
        let omitted = dropped.saturating_add(hidden);
        (omitted > 0).then(|| {
            format!(
                "Showing the latest {} of {} lines ({} earlier omitted).",
                int(displayed as u64),
                int(dropped.saturating_add(buf_len as u64)),
                int(omitted)
            )
        })
    }
}

fn log_fields(s: &str) -> Vec<String> {
    slash_paths(s)
        .split(" · ")
        .enumerate()
        .map(|(i, f)| if i > 0 { format!("· {f}") } else { f.into() })
        .collect()
}

fn slash_paths(s: &str) -> String {
    if !s.contains('\\') {
        return s.into();
    }
    let drive = |w: &str| {
        let b = w.trim_start_matches(['"', '\'', '(']).as_bytes();
        b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/')
    };
    s.split_inclusive(' ').map(|w| if drive(w) { w.replace('\\', "/") } else { w.into() }).collect()
}

fn shows(filter: LogFilter, level: LogLevel) -> bool {
    match filter {
        LogFilter::All => true,
        LogFilter::Warn => matches!(level, LogLevel::Warn | LogLevel::Error),
        LogFilter::Error => level == LogLevel::Error,
    }
}

fn level_counts(lines: &[LogLine]) -> (usize, usize) {
    let n = |lv: LogLevel| lines.iter().filter(|l| l.level == lv).count();
    (n(LogLevel::Warn), n(LogLevel::Error))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ln(level: LogLevel, message: &str) -> LogLine {
        LogLine { t: String::new(), level, message: message.into() }
    }

    #[test]
    fn filter_counts_search_and_cache() {
        let lvl = [LogLevel::Info, LogLevel::Warn, LogLevel::Debug, LogLevel::Error, LogLevel::Warn]
            .map(|l| ln(l, ""));
        assert_eq!(level_counts(&lvl), (2, 1));
        assert_eq!(
            (
                lvl.iter().filter(|l| shows(LogFilter::All, l.level)).count(),
                lvl.iter().filter(|l| shows(LogFilter::Warn, l.level)).count(),
                lvl.iter().filter(|l| shows(LogFilter::Error, l.level)).count()
            ),
            (5, 3, 1)
        );

        let lines = vec![
            ln(LogLevel::Info, "loaded weights from C:\\Program Files\\FOLO\\models\\best.folo"),
            ln(LogLevel::Warn, "lr warmup spike detected"),
            ln(LogLevel::Error, "GPU Out Of Memory during batch 16"),
        ];
        for (f, q, want) in [
            (LogFilter::All, "C:/Program Files/FOLO/models", 1),
            (LogFilter::All, "C:\\Program Files\\FOLO", 1),
            (LogFilter::All, "out of memory", 1),
            (LogFilter::Warn, "WARMUP", 1),
            (LogFilter::Error, "warmup", 0),
            (LogFilter::All, "ERROR", 1),
            (LogFilter::All, "err", 1),
            (LogFilter::All, "WARN", 1),
            (LogFilter::All, "wrn", 1),
            (LogFilter::All, "INFO", 1),
            (LogFilter::All, "inf", 1),
            (LogFilter::Error, "INFO", 0),
        ] {
            assert_eq!(filter_log_lines(&lines, f, q).len(), want, "{f:?} {q:?}");
        }
        assert_eq!(filter_log_lines(&[ln(LogLevel::Info, "epoch 1 done")], LogFilter::All, "in").len(), 0);

        let mut cl =
            vec![ln(LogLevel::Info, "epoch 1"), ln(LogLevel::Warn, "slow io"), ln(LogLevel::Error, "oom")];
        let mut cache = LogFilterCache::default();
        cache.ensure("run_1", 1, &cl, LogFilter::All, "ERROR");
        assert_eq!((cache.counts(), cache.indices(), cache.recomputes), ((1, 1), &[2][..], 1));
        cache.ensure("run_1", 1, &cl, LogFilter::All, "ERROR");
        assert_eq!(cache.recomputes, 1);
        cache.ensure("run_1", 1, &cl, LogFilter::Warn, "");
        assert_eq!((cache.indices(), cache.recomputes), (&[1, 2][..], 2));
        cache.ensure("run_1", 1, &cl, LogFilter::Error, "");
        assert_eq!((cache.indices(), cache.recomputes), (&[2][..], 3));
        cl.push(ln(LogLevel::Error, "cuda fail"));
        cache.ensure("run_1", 2, &cl, LogFilter::Error, "");
        assert_eq!((cache.counts(), cache.indices(), cache.recomputes), ((1, 2), &[2, 3][..], 4));
        cache.ensure("run_2", 2, &cl, LogFilter::Error, "");
        assert_eq!(cache.recomputes, 5);
    }

    #[test]
    fn empty_messages_notices_fields_and_windows_paths() {
        for (total, dropped, active, f, q, want) in [
            (0, 0, true, LogFilter::All, "", "No log entries yet."),
            (0, 0, false, LogFilter::All, "", "No log entries in this run."),
            (10, 0, true, LogFilter::Warn, "", "No warnings or errors in this run's log."),
            (10, 50, true, LogFilter::Warn, "", "No warnings or errors in the loaded log lines."),
            (10, 0, true, LogFilter::Error, "", "No errors in this run's log."),
            (10, 50, true, LogFilter::Error, "", "No errors in the loaded log lines."),
            (10, 0, true, LogFilter::All, "oom", "No log lines match your search."),
            (10, 0, true, LogFilter::Warn, "oom", "No warnings or errors match your search."),
            (10, 0, true, LogFilter::Error, "oom", "No errors match your search."),
        ] {
            assert_eq!(empty_log_message(total, dropped, active, f, q), want);
        }
        for (buf, dropped, matched, disp, filt, want) in [
            (50, 0, 50, 50, false, None),
            (500, 0, 500, 300, false, Some("Showing the latest 300 of 500 lines (200 earlier omitted).")),
            (
                1000,
                400,
                1000,
                300,
                false,
                Some("Showing the latest 300 of 1,400 lines (1,100 earlier omitted)."),
            ),
            (
                1000,
                400,
                12,
                12,
                true,
                Some("Filtered over the latest 1,000 lines (400 earlier omitted from history)."),
            ),
            (1000, 0, 450, 300, true, Some("Showing the latest 300 of 450 matching lines.")),
            (
                1000,
                200,
                450,
                300,
                true,
                Some("Showing the latest 300 of 450 matching lines (200 earlier omitted from history)."),
            ),
        ] {
            assert_eq!(truncation_notice(buf, dropped, matched, disp, filt).as_deref(), want);
        }
        assert_eq!(
            log_fields("epoch 32/100 · mAP50-95 0.594 · mAP50 0.745 · 14.3 s"),
            ["epoch 32/100", "· mAP50-95 0.594", "· mAP50 0.745", "· 14.3 s"]
        );
        assert_eq!(log_fields("loaded 3 classes"), ["loaded 3 classes"]);
        assert_eq!(
            slash_paths("transferred 417 of 417 tensors from D:/folo/data\\models\\n.folo"),
            "transferred 417 of 417 tensors from D:/folo/data/models/n.folo"
        );
        assert_eq!(slash_paths("dataset /data/a\\b ok"), "dataset /data/a\\b ok");
        assert_eq!(slash_paths("loaded \"C:\\x\\y\""), "loaded \"C:/x/y\"");
    }
}
