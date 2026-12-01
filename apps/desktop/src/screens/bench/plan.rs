//! A benchmark's Plan tab: its conditions, each previewed on the first image.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::cells::{num_cell, tnum_cell};
use super::format::{agent_name, pct, plan_intro};
use super::{hrow, hstack, pad, sm, sm_tnum, table_head, tip0, vpad, vstack, w_fix};
use crate::api::{BENCH_SEVERITIES, Bench, BenchEntryStatus, Label};
use crate::app::FoloApp;
use crate::bench::preview_severity;
use crate::screens::{image_canvas, th};
use crate::theme::{Theme, radius};
use crate::ui::*;
use crate::viz::Fit;

impl FoloApp {
    /// The plan can still change: no entry has finished or is under way (docs/BENCH.md).
    fn plan_open(&self, b: &Bench) -> bool {
        !b.active
            && self.bench.entries.get(&b.id).and_then(|l| l.ready()).is_some_and(|l| {
                l.iter().all(|e| e.status != BenchEntryStatus::Done && !e.status.is_active())
            })
    }

    /// A 72 × 48 thumbnail of the benchmark's first image, unchanged or under a condition.
    fn condition_thumb(
        &mut self,
        t: &Theme,
        b: &Bench,
        condition: Option<(&str, u8)>,
        w: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let first =
            self.bench.previews.get(&b.id).and_then(|l| l.ready()).and_then(|p| p.images.first()).cloned();
        let frame = div().w(px(72.)).h(px(48.)).flex_none().rounded(px(radius::SM)).bg(t.bg_inset);
        let Some(im) = first else { return frame.into_any_element() };
        let img = self.bench_image(&b.id, &im.id, condition, cx);
        let failed = img.is_none() && self.bench_image_failed(&b.id, &im.id, condition);
        let painted =
            image_canvas(t, img, (im.width as f32, im.height as f32), Vec::new(), Fit::Cover, false, false);
        let painted = if failed { crate::screens::unavailable_over(t, painted, false) } else { painted };
        let frame = frame.child(div().size_full().rounded(px(radius::SM)).overflow_hidden().child(painted));
        let key = condition
            .map_or_else(|| "bench-preview-retry".into(), |(c, s)| format!("bench-preview-retry-{c}-{s}"));
        if !failed {
            return match self.passing_stop(&key, false, cx) {
                Some(fh) => frame.track_focus(&fh).into_any_element(),
                None => frame.into_any_element(),
            };
        }
        self.passing_stop(&key, true, cx);
        let (bid, iid, cond) = (b.id.clone(), im.id.clone(), condition.map(|(c, s)| (c.to_string(), s)));
        let el = frame
            .id(SharedString::from(key.clone()))
            .cursor_pointer()
            .tooltip(tip0(format!("{} · Retry", crate::screens::TILE_UNAVAILABLE)));
        self.bui(*t, w, cx)
            .bind(el, &key, radius::SM, move |this, _, cx| {
                this.retry_bench_image(&bid, &iid, cond.as_ref().map(|(c, s)| (c.as_str(), *s)), cx)
            })
            .into_any_element()
    }

    pub(super) fn bench_plan(
        &mut self,
        t: &Theme,
        b: &Bench,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = *t;
        self.ensure_previews(&b.id, cx);
        let open = self.plan_open(b);
        let design_here = self.bench.design.as_ref().is_some_and(|f| f.bench == b.id);
        let design_btn = (open && self.agents_on() && !design_here).then(|| {
            let bid = b.id.clone();
            self.bui(t, w, cx).btn(
                "bench-design",
                "Design with an agent",
                Some("icons/sparkles.svg"),
                move |this, w, cx| this.open_design(&bid, w, cx),
            )
        });
        let lock = (!open).then(|| {
            hstack(6.)
                .child(icon("icons/lock.svg", 12., t.text_tertiary))
                .child(sm(t.text_tertiary, "Fixed: entries have run on it"))
        });
        let header = panel_header(&t, "Plan").child(hstack(8.).children(lock).children(design_btn));
        let catalog = self.bench.catalog.ready().cloned();
        let total: f32 = b.plan.conditions.iter().map(|c| c.weight).sum::<f32>().max(1e-6);
        let who = b.plan.designed_by.as_ref().map(|d| {
            format!(
                "Designed by {}{}",
                agent_name(d.agent),
                d.model.as_ref().map_or(String::new(), |m| format!(" ({m})"))
            )
        });
        let default_len = catalog.as_ref().map(|c| c.default_plan.conditions.len());
        let intro = vpad(4., 16., 12.)
            .border_b_1()
            .border_color(t.line_subtle)
            .child(sm(t.text_secondary, plan_intro(who.as_deref(), &b.plan, default_len)))
            .when_some(b.plan.rationale.clone(), |d, r| d.child(sm(t.text_tertiary, r)));
        let design = design_here.then(|| self.design_panel(&t, b, w, cx));
        if b.plan.conditions.is_empty() {
            let plan = panel(&t).child(header).child(empty_state(
                &t,
                "icons/sliders-horizontal.svg",
                "Unchanged images only",
                "This plan runs no conditions, so no entry has a robustness axis.",
                Tone::Neutral,
            ));
            return vstack(16.).children(design).child(plan).into_any_element();
        }
        let (gap, pad_x, cond_min, group_w, sev_w, share_w, share_hdr) = if self.content_width(w) < 740. {
            (10., 12., 140., 68., 130., 64., "Share")
        } else {
            (16., 16., 220., 84., 150., 110., "Share of robustness")
        };
        let head = table_head(&t, gap, pad_x)
            .child(w_fix(72.).child(th(&t, "Preview")))
            .child(th(&t, "Condition").flex_1().min_w(px(cond_min)))
            .child(th(&t, "Group").w(px(group_w)).flex_none())
            .child(th(&t, "Severities").w(px(sev_w)).flex_none())
            .child(num_cell(share_w, th(&t, share_hdr)));
        let row =
            |thumb: AnyElement, name: String, what: String, group: &str, sev: folo_ui::Div, share: String| {
                hrow(&t, gap, pad_x)
                    .py(px(8.))
                    .min_h(px(64.))
                    .child(thumb)
                    .child(
                        vstack(2.)
                            .flex_1()
                            .min_w(px(cond_min))
                            .child(
                                sm(t.text_primary, name).font_weight(FontWeight::MEDIUM).whitespace_normal(),
                            )
                            .child(sm(t.text_tertiary, what).whitespace_normal()),
                    )
                    .child(sm(t.text_secondary, group.to_string()).w(px(group_w)).flex_none())
                    .child(sev.w(px(sev_w)).flex_none())
                    .child(tnum_cell(share_w, t.text_secondary, share))
                    .into_any_element()
            };
        let unchanged = self.condition_thumb(&t, b, None, w, cx);
        let mut rows = vec![row(
            unchanged,
            "Unchanged".into(),
            "The images as they were frozen: accuracy is measured on these.".into(),
            "",
            div(),
            String::new(),
        )];
        for c in &b.plan.conditions {
            let info = catalog.as_ref().and_then(|cat| cat.conditions.iter().find(|x| x.id == c.condition));
            let name = info.map_or_else(|| c.condition.clone(), |i| i.name.clone());
            let what = c.why.clone().or_else(|| info.map(|i| i.description.clone())).unwrap_or_default();
            let group = info.map_or("", |i| i.group.label());
            let shown = self
                .bench
                .plan_preview_sev
                .get(&(b.id.clone(), c.condition.clone()))
                .copied()
                .filter(|s| c.severities.contains(s))
                .unwrap_or_else(|| preview_severity(&c.severities));
            let thumb = self.condition_thumb(&t, b, Some((&c.condition, shown)), w, cx);
            let mut u = self.bui(t, w, cx);
            let sev = hstack(4.).children((1..=BENCH_SEVERITIES).map(|s| {
                let (on, key) = (c.severities.contains(&s), format!("plan-sev-{}-{s}", c.condition));
                let active = s == shown && on;
                let (bg, fg) = match (active, on) {
                    (true, _) => (t.accent_muted, t.accent_text),
                    (false, true) => (t.bg_raised, t.text_secondary),
                    (false, false) => (t.bg_inset, t.text_disabled),
                };
                let base = div()
                    .id(SharedString::from(key.clone()))
                    .size(px(22.))
                    .rounded(px(radius::XS))
                    .flex()
                    .items_center()
                    .justify_center()
                    .bg(bg)
                    .when(on, |d| {
                        d.border_1().border_color(if active { t.accent_line } else { t.line_subtle })
                    })
                    .child(sm_tnum(fg, s.to_string()));
                if on {
                    let (bid, cond_id) = (b.id.clone(), c.condition.clone());
                    let el = base
                        .cursor_pointer()
                        .hover(|st| st.bg(t.bg_hover))
                        .active(|st| st.bg(t.bg_active))
                        .tooltip(tip0(format!("Preview {name} at severity {s}")));
                    u.bind(el, &key, radius::XS, move |this, _, cx| {
                        this.bench.plan_preview_sev.insert((bid.clone(), cond_id.clone()), s);
                        cx.notify();
                    })
                    .into_any_element()
                } else {
                    base.tooltip(tip0(format!("Severity {s} is not in this plan"))).into_any_element()
                }
            }));
            rows.push(row(thumb, name, what, group, sev, pct(c.weight / total)));
        }
        let plan = panel(&t).overflow_hidden().child(header).child(intro).child(head).children(rows).child(
            pad(16., 10.).child(sm(
                t.text_tertiary,
                format!("Click a severity (1–{BENCH_SEVERITIES}) to preview the first image under it."),
            )),
        );
        vstack(16.).children(design).child(plan).into_any_element()
    }
}
