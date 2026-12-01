//! The Labeling jobs list screen (`Route::LabelJobs`).

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Focusable, InteractiveElement, IntoElement, ParentElement, SharedString, Styled,
    Window, div, px,
};

use super::{
    ClickBgExt, ScreenDivExt, empty_panel, hstack, hwrap, job_status, r_cell, run_agent_summary, sm, sm_tnum,
    vstack, w_fix, xs,
};
use crate::api::{LabelJob, time};
use crate::app::{FoloApp, Route};
use crate::label::{LabelJobFilter, filter_label_jobs};
use crate::screens::{loading_rows, page_header, th};
use crate::theme::theme;
use crate::ui::*;

impl FoloApp {
    pub fn label_jobs_screen(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        self.ensure_label_jobs(cx);
        if std::mem::take(&mut self.label.list_stale) && self.label.jobs.ready().is_some() {
            self.refresh_label_jobs(cx);
        }
        if self.label_unsupported() {
            return self.label_unsupported_frame(&t, window, cx);
        }
        let list = self.label.jobs.ready().cloned();
        let agents = self.label.agents.ready().cloned();
        let list_err = self.label_jobs_error();
        let subtitle = match (&list, &list_err) {
            (Some(l), _) => {
                let active = l.iter().filter(|j| j.status.is_active()).count();
                let images: u64 = l.iter().map(|j| j.counts.images).sum();
                let labeled: u64 = l.iter().map(|j| j.counts.labeled).sum();
                let mut parts = vec![counted(l.len() as u64, "job", "jobs")];
                if active > 0 {
                    parts.push(format!("{active} labeling"));
                }
                parts.push(format!("{} / {} labeled", int(labeled), int(images)));
                parts.join(" · ")
            }
            (None, Some(_)) => "Could not load labeling jobs".into(),
            _ => "Loading…".into(),
        };
        let actions = if self.label_on() && self.label.new_job.is_none() {
            vec![
                self.kit(window, cx)
                    .pri("label-new", "New labeling job", Some("icons/plus.svg"), |this, w, cx| {
                        this.open_new_label_job(w, cx)
                    })
                    .into_any_element(),
            ]
        } else {
            Vec::new()
        };
        let header = page_header(&t, "Labeling", subtitle, actions);
        if let Some(e) = list_err {
            let err = self.error_panel(&e, "label-jobs-retry", window, cx);
            return self.page_frame(&t, header, err, cx);
        }

        let form = self.label.new_job.is_some().then(|| self.new_label_job_form(&t, window, cx));
        let content = self.content_width(window);
        let (show_agent, show_created) = (content >= 860., content >= 960.);
        let query = self.label_search.read(cx).text().to_string();
        let filter = self.label.list_filter;
        let filters_active = filter != LabelJobFilter::All || !query.trim().is_empty();

        let toolbar = list.as_ref().filter(|l| !l.is_empty()).map(|l| {
            let active_n = l.iter().filter(|j| j.status.is_active()).count();
            let failed_n =
                l.iter().filter(|j| !j.status.is_active() && job_status(j).2 == StatusKind::Failed).count();
            let idle_n = l.len().saturating_sub(active_n + failed_n);
            let labels = [
                format!("All\u{a0}{}", int(l.len() as u64)),
                format!("Labeling\u{a0}{}", int(active_n as u64)),
                format!("Failed\u{a0}{}", int(failed_n as u64)),
                format!("Idle\u{a0}{}", int(idle_n as u64)),
            ];
            let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
            let buckets =
                [LabelJobFilter::All, LabelJobFilter::Active, LabelJobFilter::Failed, LabelJobFilter::Idle];
            let sel = buckets.iter().position(|b| *b == filter).unwrap_or(0);
            let search = self.search_field(
                "label-search",
                self.label_search.clone(),
                if self.narrow { 180. } else { 220. },
                window,
                cx,
            );
            let mut ui = self.kit(window, cx);
            let seg = ui.seg("label-filter", &refs, sel, move |this, i, cx| {
                this.label.list_filter = buckets[i.min(buckets.len() - 1)];
                cx.notify();
            });
            let reset_btn = filters_active.then(|| {
                ui.sec("label-filter-reset", "Reset", None, |this, _, cx| this.reset_label_list_filters(cx))
                    .into_any_element()
            });
            hwrap(8.).child(seg).child(div().flex_1()).child(search).children(reset_btn)
        });

        let head = hstack(16.)
            .px(px(16.))
            .h(px(36.))
            .rule_b(&t)
            .child(th(&t, "Job").flex_1().min_w(px(160.)))
            .child(r_cell(72., th(&t, "Images")))
            .child(w_fix(156.).child(th(&t, "Labeled")))
            .child(w_fix(108.).child(th(&t, "Status")))
            .when(show_agent, |d| d.child(w_fix(164.).child(th(&t, "Last agent"))))
            .when(show_created, |d| d.child(r_cell(84., th(&t, "Created"))));

        let now = self.store.api.now();
        let table = match list {
            None => panel(&t).child(head).child(loading_rows(&t, "label-jobs", 3)).into_any_element(),
            Some(l) if l.is_empty() => {
                let cta = self
                    .kit(window, cx)
                    .pri("label-empty-new", "New labeling job", Some("icons/plus.svg"), |this, w, cx| {
                        this.open_new_label_job(w, cx)
                    })
                    .into_any_element();
                empty_panel(
                    &t,
                    "icons/sparkles.svg",
                    "No labeling jobs yet",
                    "Point a job at a folder of unlabeled images, name the classes, let Claude Code, Codex or Antigravity draw the draft boxes, then review and export a YOLO dataset.",
                    Tone::Neutral,
                    Some(cta),
                )
            }
            Some(l) => {
                let shown: Vec<&LabelJob> = filter_label_jobs(&l, filter, &query);
                if shown.is_empty() {
                    let reset = self.kit(window, cx).sec(
                        "label-empty-reset",
                        "Reset filters",
                        None,
                        |this, w, cx| {
                            this.reset_label_list_filters(cx);
                            w.focus(&this.label_search.read(cx).focus_handle(cx));
                        },
                    );
                    panel(&t)
                        .overflow_hidden()
                        .child(head)
                        .child(
                            empty_state(
                                &t,
                                "icons/list-filter.svg",
                                "No labeling jobs match",
                                "Try another status filter or search term.",
                                Tone::Neutral,
                            )
                            .child(reset),
                        )
                        .into_any_element()
                } else {
                    let first_id = shown.first().map(|j| j.id.clone());
                    let last_id = shown.last().map(|j| j.id.clone());
                    let rows: Vec<AnyElement> = (0..shown.len())
                        .map(|i| {
                            let job = shown[i];
                            let (id, key) = (job.id.clone(), format!("label-row-{}", job.id));
                            let (prev_id, next_id) = (
                                i.checked_sub(1).map(|j| shown[j].id.clone()),
                                shown.get(i + 1).map(|j| j.id.clone()),
                            );
                            let (home_id, end_id) = (
                                (i > 0).then(|| first_id.clone()).flatten(),
                                (i + 1 < shown.len()).then(|| last_id.clone()).flatten(),
                            );
                            let (st_label, st_tone, st_kind) = job_status(job);
                            let ratio = if job.counts.images > 0 {
                                (job.counts.labeled as f32 / job.counts.images as f32).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let bar_color =
                                if job.status.is_active() { t.accent_fill() } else { t.text_tertiary };
                            let row = hstack(16.)
                                .id(SharedString::from(key.clone()))
                                .px(px(16.))
                                .h(px(44.))
                                .rule_b(&t)
                                .click_bg(&t)
                                .on_key_down(cx.listener(move |this, ev: &folo_ui::KeyDownEvent, w, cx| {
                                    let m = &ev.keystroke.modifiers;
                                    if m.control || m.alt || m.platform || m.shift {
                                        return;
                                    }
                                    let target = match ev.keystroke.key.as_str() {
                                        "down" => next_id.as_deref(),
                                        "up" => prev_id.as_deref(),
                                        "home" => home_id.as_deref(),
                                        "end" => end_id.as_deref(),
                                        _ => return,
                                    };
                                    if let Some(tid) = target {
                                        this.focus_key_and_reveal(&format!("label-row-{tid}"), w, cx);
                                        cx.stop_propagation();
                                    }
                                }))
                                .child(
                                    vstack(1.)
                                        .flex_1()
                                        .min_w(px(160.))
                                        .child(
                                            hstack(6.)
                                                .child(sm(t.text_primary, job.name.clone()).med().ellipsis())
                                                .when(job.status.is_active(), |d| {
                                                    d.child(status_mark(
                                                        StatusKind::Running,
                                                        StatusKind::Running.hue(&t),
                                                        format!("label-live-{}", job.id),
                                                    ))
                                                }),
                                        )
                                        .child(xs(t.text_tertiary, job.classes.join(", ")).ellipsis()),
                                )
                                .child(r_cell(72., sm_tnum(t.text_secondary, int(job.counts.images))))
                                .child(
                                    hstack(8.)
                                        .w(px(156.))
                                        .flex_none()
                                        .child(sm_tnum(t.text_secondary, int(job.counts.labeled)).w(px(44.)))
                                        .child(div().flex_1().child(progress(&t, ratio, bar_color, 4.))),
                                )
                                .child(
                                    hstack(6.)
                                        .w(px(108.))
                                        .flex_none()
                                        .child(status_mark(
                                            st_kind,
                                            st_kind.hue(&t),
                                            format!("label-st-{}", job.id),
                                        ))
                                        .child(badge(&t, st_label, st_tone)),
                                )
                                .when(show_agent, |d| {
                                    let agent_text: SharedString = job.run.as_ref().map_or_else(
                                        || "No run yet".into(),
                                        |r| run_agent_summary(r, agents.as_deref()).into(),
                                    );
                                    d.child(
                                        sm(
                                            if job.run.is_some() {
                                                t.text_secondary
                                            } else {
                                                t.text_tertiary
                                            },
                                            agent_text,
                                        )
                                        .w(px(164.))
                                        .flex_none()
                                        .ellipsis(),
                                    )
                                })
                                .when(show_created, |d| {
                                    let ago = time::parse(&job.created)
                                        .map_or(String::new(), |c| time::ago(c, now));
                                    d.child(r_cell(84., sm_tnum(t.text_tertiary, ago).nw()))
                                });
                            self.kit(window, cx).bind_any(row, &key, 0., move |this, w, cx| {
                                this.navigate(Route::LabelJob(id.clone()), w, cx)
                            })
                        })
                        .collect();
                    panel(&t).overflow_hidden().child(head).children(rows).into_any_element()
                }
            }
        };
        let body = vstack(16.).children(form).children(toolbar).child(table);
        self.page_frame(&t, header, body, cx)
    }

    fn reset_label_list_filters(&mut self, cx: &mut Context<Self>) {
        self.label.list_filter = LabelJobFilter::All;
        self.label_search.update(cx, |i, cx| i.set_text("", cx));
        cx.notify();
    }
}
