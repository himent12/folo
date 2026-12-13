//! Links to work outside the training queue. Reuse the lists reconciled with the
//! detail screens' streams and request benchmark details only while work is active.
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString, Styled, Window, div,
    px,
};

use super::{ClickBgExt, ScreenDivExt, hstack, sm, vstack};
use crate::api::{BenchEntryStatus, BenchLoopStatus, CloudInstanceStatus, Label, LabelJobStatus};
use crate::app::{FoloApp, Route};
use crate::bench::{BenchTab, Reload};
use crate::store::Load;
use crate::theme::{radius, theme, ty};
use crate::ui::*;

struct Work {
    key: String,
    kind: &'static str,
    name: String,
    detail: String,
    alert: bool,
    route: Route,
    loops: bool,
    instance: Option<String>,
}

impl Work {
    fn new(kind: &'static str, id: &str, name: &str, detail: String, route: Route) -> Self {
        Self {
            key: format!("ov-work-{kind}-{id}"),
            kind,
            name: name.into(),
            detail,
            alert: false,
            route,
            loops: false,
            instance: None,
        }
    }
}

impl FoloApp {
    /// Start with list requests only. The five-second pump refreshes visible work in place.
    pub(crate) fn ensure_overview_work(&mut self, refresh: bool, cx: &mut Context<Self>) {
        if self.route != Route::Overview
            || self.hold_loading
            || self.store.unreachable()
            || self.store.runs.error().is_some()
        {
            return;
        }
        if self.label_on()
            && self.label.jobs_refreshing.is_none()
            && (refresh || self.label.jobs.needs_fetch())
        {
            if self.label.jobs.needs_fetch() {
                self.label.jobs = Load::Loading;
            }
            self.refresh_label_jobs(cx);
        }
        if !self.bench_on() {
            return;
        }
        if (refresh || self.bench.list.needs_fetch())
            && !self.bench.reloading.contains_key(&(String::new(), Reload::List))
        {
            if self.bench.list.needs_fetch() {
                self.bench.list = Load::Loading;
            }
            self.refresh_benches(cx);
        }
        let active: Vec<_> = self
            .bench
            .list
            .ready()
            .into_iter()
            .flatten()
            .filter(|b| b.active)
            .map(|b| b.id.clone())
            .collect();
        for id in active {
            let need_entries = self.bench.entries.get(&id).is_none_or(Load::needs_fetch);
            if (refresh || need_entries) && !self.bench.reloading.contains_key(&(id.clone(), Reload::Entries))
            {
                if need_entries {
                    self.bench.entries.insert(id.clone(), Load::Loading);
                }
                self.load_bench_entries(&id, cx);
            }
            let need_loops = self.bench.loops.get(&id).is_none_or(Load::needs_fetch);
            if (refresh || need_loops) && !self.bench.reloading.contains_key(&(id.clone(), Reload::Loops)) {
                if need_loops {
                    self.bench.loops.insert(id.clone(), Load::Loading);
                }
                self.load_bench_loops(&id, cx);
            }
        }
    }

    fn active_work(&self) -> Vec<Work> {
        let mut links = vec![];
        for i in self.cloud.instances.ready().into_iter().flatten() {
            if i.status == CloudInstanceStatus::Terminating && i.error.is_some() {
                let mut link = Work::new(
                    "Cloud",
                    &i.id,
                    &i.name,
                    "Termination unconfirmed. Charges may continue.".into(),
                    Route::Settings,
                );
                link.instance = Some(i.id.clone());
                link.alert = true;
                links.push(link);
            }
        }
        if self.label_on() {
            for job in self.label.jobs.ready().into_iter().flatten() {
                if job.status == LabelJobStatus::Idle {
                    continue;
                }
                let detail = match job.run.as_ref().filter(|r| r.finished.is_none()) {
                    Some(r) => format!("{} of {} images", r.done, r.total),
                    None => format!("{} of {} images labeled", job.counts.labeled, job.counts.images),
                };
                links.push(Work::new(
                    "Labeling",
                    &job.id,
                    &job.name,
                    detail,
                    Route::LabelJob(job.id.clone()),
                ));
            }
        }
        if !self.bench_on() {
            return links;
        }
        for b in self.bench.list.ready().into_iter().flatten().filter(|b| b.active) {
            let entries = self.bench.entries.get(&b.id).and_then(Load::ready).map_or(&[][..], Vec::as_slice);
            let entry = entries
                .iter()
                .find(|e| matches!(e.status, BenchEntryStatus::Running | BenchEntryStatus::Stopping))
                .or_else(|| entries.iter().find(|e| e.status == BenchEntryStatus::Queued));
            let mut loops = self
                .bench
                .loops
                .get(&b.id)
                .and_then(Load::ready)
                .into_iter()
                .flatten()
                .filter(|l| l.status.is_active())
                .peekable();
            if entry.is_some() || loops.peek().is_none() {
                let detail = entry.map_or_else(
                    || "An entry or loop is active".into(),
                    |e| {
                        if e.status == BenchEntryStatus::Running && e.progress.total > 0 {
                            let percent = (e.progress.done as f64 / e.progress.total as f64 * 100.)
                                .clamp(0., 100.)
                                .floor();
                            format!("{} · {percent:.0}%", e.name)
                        } else {
                            format!("{} · {}", e.name, e.status.label())
                        }
                    },
                );
                links.push(Work::new("Benchmark", &b.id, &b.name, detail, Route::Bench(b.id.clone())));
            }
            for l in loops {
                let phase = if l.status == BenchLoopStatus::Stopping {
                    "Stopping"
                } else {
                    l.phase.map_or("Running", |p| p.label())
                };
                let mut link = Work::new(
                    "Loop",
                    &l.id,
                    &l.name,
                    format!("{phase} · {}", b.name),
                    Route::Bench(b.id.clone()),
                );
                link.loops = true;
                links.push(link);
            }
        }
        links
    }

    pub(super) fn overview_work(&self, w: &Window, cx: &mut Context<Self>) -> Option<AnyElement> {
        let items = self.active_work();
        let mut stale = vec![];
        if self.label_on() && self.label.jobs_refresh_failed {
            stale.push("labeling jobs");
        }
        if self.bench_on()
            && self.bench.refresh_failures.iter().any(|(id, _)| {
                id.is_empty()
                    || self.bench.list.ready().is_some_and(|bs| bs.iter().any(|b| &b.id == id && b.active))
            })
        {
            stale.push("benchmarks");
        }
        if self.cloud_on() && (self.cloud.instances_failed || self.cloud.instances.error().is_some()) {
            stale.push("cloud instances");
        }
        if items.is_empty() && stale.is_empty() {
            return None;
        }
        let t = theme(cx);
        let cols = if items.len() <= 3 { items.len().max(1) } else { 1 };
        let mut section = vstack(8.).min_w_0();
        if !items.is_empty() {
            let tiles = items.into_iter().map(|item| {
                let color = if item.alert { t.warning_text } else { t.accent_text };
                let link = vstack(4.)
                    .accessible(
                        if item.alert {
                            "Cloud termination unconfirmed. Charges may continue."
                        } else {
                            item.kind
                        },
                        folo_ui::AccessibleRole::Link { current: false },
                    )
                    .id(SharedString::from(item.key.clone()))
                    .click_bg(&t)
                    .rounded(px(radius::MD))
                    .min_w_0()
                    .pad_xy(12., 10.)
                    .child(
                        hstack(6.)
                            .child(icon(
                                if item.alert { "icons/triangle-alert.svg" } else { "icons/activity.svg" },
                                14.,
                                color,
                            ))
                            .child(sm(color, item.kind).med())
                            .child(div().flex_1())
                            .child(icon("icons/arrow-right.svg", 14., t.text_tertiary)),
                    )
                    .child(text(ty::MD, t.text_primary).med().ellipsis().child(item.name))
                    .child(sm(t.text_secondary, item.detail).ellipsis());
                self.kit(w, cx).bind_any(link, &item.key, radius::MD, move |app, w, cx| {
                    if let Some(instance) = &item.instance {
                        app.open_cloud_settings(Some(instance.clone()), w, cx);
                    } else {
                        app.navigate(item.route.clone(), w, cx);
                        if item.loops {
                            app.bench.tab = BenchTab::Loops;
                        }
                    }
                })
            });
            section = section.child(panel(&t).p(px(4.)).grid().grid_cols(cols as u16).children(tiles));
        }
        if !stale.is_empty() {
            let sources = match stale.as_slice() {
                [a, b, c] => format!("{a}, {b} and {c}"),
                _ => stale.join(" and "),
            };
            section = section.child(sm(t.warning_text, format!("Could not refresh {sources}. Retrying…")));
        }
        Some(section.into_any_element())
    }
}
