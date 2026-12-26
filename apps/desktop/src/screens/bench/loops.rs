//! A benchmark's Loops tab and its table.

use folo_ui::{AnyElement, Context, IntoElement, ParentElement, Styled, Window, div, px};

use super::cells::name_with_badges;
use super::format::loop_trend;
use super::{hrow, hstack, sm, sm_tnum, vstack};
use crate::api::{Bench, BenchLoop, BenchLoopStatus, BenchLoopVerdict, Label, time};
use crate::app::FoloApp;
use crate::screens::kit::tnum_cell;
use crate::screens::loading_rows;
use crate::store::Load;
use crate::theme::Theme;
use crate::ui::*;

impl FoloApp {
    pub(super) fn bench_loops(
        &mut self,
        t: &Theme,
        b: &Bench,
        loops: &Load<Vec<BenchLoop>>,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let form = self.bench.new_loop.is_some().then(|| self.new_loop_form(t, b, w, cx));
        vstack(16.).children(form).child(self.bench_loops_table(t, b, loops, w, cx)).into_any_element()
    }

    fn bench_loops_table(
        &mut self,
        t: &Theme,
        b: &Bench,
        loops: &Load<Vec<BenchLoop>>,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = *t;
        let retry_anchor = self.retry_anchor("bench-loops-retry", loops.error().is_some(), cx);
        let now = self.store.api.now();
        let name_w = (self.content_width(w) - (220. + 84. + 116.) - 3. * 16. - 42.).clamp(120., 640.);
        let new_btn = self.bench.new_loop.is_none().then(|| {
            self.bui(t, w, cx).sec("bench-loop-new", "New loop", Some("icons/repeat.svg"), |this, w, cx| {
                this.open_new_loop(cx);
                this.focus_key("bench-loop-teacher", w, cx);
            })
        });
        let header = panel_header(&t, "Self-improvement loops").child(
            hstack(12.)
                .child(sm(t.text_tertiary, "A model labels a pool, a student trains on those labels"))
                .children(new_btn),
        );
        let list = match loops {
            Load::Ready(l) if l.is_empty() => {
                return panel(&t)
                    .child(header)
                    .children(retry_anchor)
                    .child(empty_state(
                        &t,
                        "icons/repeat.svg",
                        "No loops yet",
                        "A loop asks whether a model's own labels can train a better one: it labels a pool of images, a student trains on those labels alone, and this benchmark grades the student.",
                        Tone::Neutral,
                    ))
                    .into_any_element();
            }
            Load::Ready(l) => l.clone(),
            Load::Failed(e) => {
                let bid = b.id.clone();
                let err = self.bui(t, w, cx).retry_empty(
                    &t,
                    "bench-loops-retry",
                    "Loops didn't load",
                    &e.message,
                    move |this, _, cx| this.retry_bench_loops(&bid, cx),
                );
                return panel(&t).pair(header, err).into_any_element();
            }
            _ => {
                return panel(&t)
                    .child(header)
                    .children(retry_anchor)
                    .child(loading_rows(&t, "loops", 3))
                    .into_any_element();
            }
        };
        let rows: Vec<AnyElement> = list
            .iter()
            .map(|l| {
                let key = format!("bench-loop-{}", l.id);
                let (busy, confirming) =
                    (self.bench.busy.contains(&l.id), self.is_confirming(&b.id, Some(&l.id)));
                let total = l.config.generations.unwrap_or(1);
                let done_gens =
                    l.generations.iter().filter(|g| g.generation > 0 && g.score.is_some()).count();
                let state = match (l.status, l.phase) {
                    (BenchLoopStatus::Running, Some(p)) => format!(
                        "{} · generation {} of {total}",
                        p.label(),
                        (done_gens + 1).min(total as usize)
                    ),
                    (BenchLoopStatus::Failed, _) => l.error.clone().unwrap_or_else(|| "Failed".into()),
                    _ => format!("{done_gens} of {total} generations"),
                };
                let verdict: Vec<_> = l
                    .verdict
                    .map(|v| {
                        let tone = match v {
                            BenchLoopVerdict::Improved => Tone::Success,
                            BenchLoopVerdict::Held => Tone::Neutral,
                            BenchLoopVerdict::Regressed => Tone::Danger,
                        };
                        (v.label(), tone, None)
                    })
                    .into_iter()
                    .collect();
                let status = (StatusKind::of_loop(l.status), l.status.label());
                let name_el = name_with_badges(&t, w, &l.name, Some(status), &verdict, name_w, &key);
                let mut u = self.bui(t, w, cx);
                let actions: AnyElement = if busy {
                    sm(t.text_tertiary, "…").into_any_element()
                } else if confirming {
                    u.del_confirm(&key)
                } else if l.status == BenchLoopStatus::Running {
                    let (bid, lid) = (b.id.clone(), l.id.clone());
                    u.ico(&format!("{key}-stop"), "icons/stop.svg", "Stop this loop", move |this, _, cx| {
                        this.stop_bench_loop(&bid, &lid, cx)
                    })
                    .into_any_element()
                } else if l.status.is_active() {
                    div().into_any_element()
                } else {
                    u.del_icon(&key, "Delete this loop", b.id.clone(), l.id.clone()).into_any_element()
                };
                let ago = time::parse(&l.created).map_or(String::new(), |c| time::ago(c, now));
                hrow(&t, 16., 16.)
                    .min_h(px(56.))
                    .py(px(8.))
                    .child(vstack(2.).grow_from(200.).pair(
                        name_el,
                        if l.status == BenchLoopStatus::Failed {
                            sm(t.danger_text, state)
                        } else {
                            sm(t.text_tertiary, state).ellipsis()
                        },
                    ))
                    .child(sm_tnum(t.text_secondary, loop_trend(l)).w_fix(220.))
                    .child(tnum_cell(84., t.text_tertiary, ago))
                    .child(right_cell(116., actions))
                    .into_any_element()
            })
            .collect();
        panel(&t).overflow_hidden().child(header).children(retry_anchor).children(rows).into_any_element()
    }
}
