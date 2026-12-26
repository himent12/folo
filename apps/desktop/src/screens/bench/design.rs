//! "Design with an agent" beside the plan: the request, then the proposal.

use folo_ui::{AnyElement, Context, IntoElement, ParentElement, SharedString, Styled, Window, div, px};

use super::format::pct;
use super::{col, field, form_body, form_row, hstack, sm, sm_tnum, vstack, with_form_error};
use crate::api::{Bench, LabelAgentId};
use crate::app::FoloApp;
use crate::bench::BenchForm;
use crate::controls::Btn;
use crate::screens::kit::tnum_cell;
use crate::theme::Theme;
use crate::ui::*;

impl FoloApp {
    /// "Design with an agent": pick the agent, add a note, ask; then the proposal, to use or discard.
    pub(super) fn design_panel(
        &mut self,
        t: &Theme,
        b: &Bench,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = *t;
        let agents = self.bench_agents();
        let Some(f) = self.bench.design.as_ref() else { return div().into_any_element() };
        let (agent, asking, applying, error, proposal, note_input) =
            (f.agent, f.asking, f.applying, f.error.clone(), f.proposal.clone(), f.note.clone());
        let mut u = self.bui(t, w, cx);
        let close = u.ico("bench-design-close", "icons/x.svg", "Close", |this, w, cx| {
            this.close_bench_form(BenchForm::Design, w, cx)
        });
        let title = if proposal.is_some() { "Proposed plan" } else { "Design the plan with an agent" };
        let header = panel_header(&t, title).child(close);
        let mut body = form_body();
        if let Some(d) = &proposal {
            let total: f32 = d.plan.conditions.iter().map(|c| c.weight).sum::<f32>().max(1e-6);
            let current: Vec<&str> = b.plan.conditions.iter().map(|c| c.condition.as_str()).collect();
            let rows: Vec<_> = d
                .plan
                .conditions
                .iter()
                .map(|c| {
                    let sev = c.severities.iter().map(u8::to_string).collect::<Vec<_>>().join(", ");
                    let is_new = !current.contains(&c.condition.as_str());
                    div()
                        .top_row(12.)
                        .py(px(6.))
                        .border_b_1()
                        .border_color(t.line_subtle)
                        .child(
                            vstack(2.)
                                .grow()
                                .child(
                                    hstack(8.)
                                        .child(
                                            sm(t.text_primary, u.app.bench_condition_name(&c.condition))
                                                .med(),
                                        )
                                        .child_if(is_new, || badge(&t, "new", Tone::Accent)),
                                )
                                .children(c.why.clone().map(|why| sm(t.text_tertiary, why))),
                        )
                        .child(sm_tnum(t.text_secondary, format!("severities {sev}")).w_fix(140.))
                        .child(tnum_cell(56., t.text_secondary, pct(c.weight / total)))
                })
                .collect();
            let dropped: Vec<String> = b
                .plan
                .conditions
                .iter()
                .filter(|c| !d.plan.conditions.iter().any(|x| x.condition == c.condition))
                .map(|c| u.app.bench_condition_name(&c.condition))
                .collect();
            let cost = d.usage.cost_usd.map_or(String::new(), |c| format!(" · {}", fmt_cost(c)));
            let use_btn = u.opt(
                "bench-design-use",
                if applying { "Saving…" } else { "Use this plan" },
                Btn::Primary,
                Some("icons/check.svg"),
                applying.then_some("Saving the plan"),
                |this, _, cx| this.apply_design(cx),
            );
            let discard = u.plain("bench-design-discard", "Discard", |this, w, cx| {
                this.close_bench_form(BenchForm::Design, w, cx)
            });
            body = body
                .children(d.plan.rationale.clone().map(|r| sm(t.text_secondary, r)))
                .child(col().children(rows))
                .child_if(!dropped.is_empty(), || {
                    sm(t.text_tertiary, format!("Leaves out: {}.", dropped.join(", ")))
                })
                .child(sm_tnum(t.text_tertiary, format!("{}{cost}", plural(d.usage.calls as usize, "call"))))
                .child(div().flex_gap(8.).pair(use_btn, discard));
        } else {
            let names: Vec<String> = agents.iter().map(|a| a.name.clone()).collect();
            let ids: Vec<LabelAgentId> = agents.iter().map(|a| a.id).collect();
            let sel = ids.iter().position(|a| *a == agent).unwrap_or(0);
            let picker = (!names.is_empty()).then(|| {
                let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                u.seg("bench-design-agent", &refs, sel, move |this, i, cx| {
                    if let (Some(f), Some(a)) = (this.bench.design.as_mut(), ids.get(i)) {
                        f.agent = *a;
                    }
                    cx.notify();
                })
            });
            let note = u.text_field(&t, note_input, 420., false, false);
            let who = agents.iter().find(|a| a.id == agent).map_or("the agent", |a| a.name.as_str());
            let (ask_label, ask_off): (SharedString, Option<&'static str>) = if agents.is_empty() {
                ("Ask".into(), Some("Install Claude Code, Codex or Antigravity on the server's machine"))
            } else if asking {
                (format!("Asking {who}…").into(), Some("Waiting for the plan"))
            } else {
                (format!("Ask {who}").into(), None)
            };
            let ask = u.opt(
                "bench-design-ask",
                ask_label,
                Btn::Primary,
                Some("icons/sparkles.svg"),
                ask_off,
                |this, _, cx| this.ask_design(cx),
            );
            body = body
                .child(sm(t.text_secondary, "One request, no tools: the agent reads the description, the classes and a few of the images, and answers with a plan from the catalog. You see it here before anything changes."))
                .child(
                    form_row()
                        .child_some(picker, |p| field(&t, "Agent", p))
                        .child(field(&t, "Note", note)),
                )
                .child(div().flex().child(ask));
        }
        panel(&t).pair(header, with_form_error(body, &t, error, false)).into_any_element()
    }
}
