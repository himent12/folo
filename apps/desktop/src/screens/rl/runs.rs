//! RL Runs tab: training run list with status/phase/return telemetry, Stop/Delete actions,
//! and selected run iteration history + return sparkline.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString, Styled, Window, div,
    px,
};

use crate::api::*;
use crate::app::FoloApp;
use crate::charts::sparkline;
use crate::controls::Btn;
use crate::screens::overview::kit::*;
use crate::screens::{loading_rows, th};
use crate::store::Load;
use crate::theme::{Theme, radius, size as tsize, space, ty};
use crate::ui::*;

use super::{base_kind_tone, run_status_tone};

impl FoloApp {
    pub(super) fn rl_runs_tab(
        &mut self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let list_panel = match &self.rl.runs {
            Load::Idle | Load::Loading => panel_col(t)
                .child(panel_header(t, "RL Training Runs"))
                .child(loading_rows(t, "rl-runs-load", 3))
                .into_any_element(),
            Load::Failed(e) => self.error_panel(e, "rl-runs-retry", window, cx),
            Load::Ready(runs) if runs.is_empty() => empty_panel(
                t,
                "icons/zap.svg",
                "No RL runs yet",
                "Configure a base model and environments in Studio, then launch RL training.",
                Tone::Neutral,
                None,
            ),
            Load::Ready(runs) => {
                let runs = runs.clone();
                let selected_id = self.rl.active_run().map(|r| r.id.clone());
                let head = hstack(space::S_3)
                    .h(px(tsize::ROW_DENSE))
                    .mx(px(space::S_1))
                    .px(px(space::S_3))
                    .rule_b(t)
                    .child(div().grow().child(th(t, "Run")))
                    .child(w_fix(96.).child(th(t, "Status")))
                    .child(w_fix(132.).child(th(t, "Phase")))
                    .child(r_cell(76., th(t, "Iters")))
                    .child(r_cell(84., th(t, "Return")))
                    .child(w_fix(140.).flex().justify_end().child(th(t, "Actions")));

                let rows: Vec<AnyElement> = runs
                    .into_iter()
                    .map(|run| {
                        let sel = selected_id.as_deref() == Some(run.id.as_str());
                        let busy = self.rl.busy_runs.contains(&run.id);
                        let active = !run.status.is_terminal();
                        let (sel_id, stop_id, del_id) = (run.id.clone(), run.id.clone(), run.id.clone());
                        let mut ui = self.kit(window, cx);
                        let act_btn = if active {
                            ui.opt(
                                &format!("rl-runs-stop-{}", run.id),
                                if busy { "Stopping…" } else { "Stop" },
                                Btn::Danger,
                                Some("icons/stop.svg"),
                                busy.then_some("Stopping run"),
                                move |this, _, cx| this.rl_stop_run(stop_id.clone(), cx),
                            )
                        } else {
                            ui.opt(
                                &format!("rl-runs-del-{}", run.id),
                                if busy { "Deleting…" } else { "Delete" },
                                Btn::Secondary,
                                Some("icons/trash-2.svg"),
                                busy.then_some("Deleting run"),
                                move |this, _, cx| this.rl_delete_run(del_id.clone(), cx),
                            )
                        };
                        let key = format!("rl-run-row-{}", run.id);
                        let row = hstack(space::S_3)
                            .id(SharedString::from(key.clone()))
                            .h(px(tsize::ROW))
                            .mx(px(space::S_1))
                            .px(px(space::S_3))
                            .rounded(px(radius::MD))
                            .when(sel, |d| d.bg(t.bg_selected).cursor_pointer())
                            .when(!sel, |d| d.click_bg(t))
                            .child(
                                hstack(space::S_2)
                                    .grow()
                                    .child(text(ty::BASE, t.text_primary).med().ellipsis().child(run.name))
                                    .child(badge(
                                        t,
                                        run.base_model_kind.label(),
                                        base_kind_tone(run.base_model_kind),
                                    ))
                                    .child(xs(t.text_tertiary, format!("{} envs", run.env_ids.len()))),
                            )
                            .child(w_fix(96.).child(badge(
                                t,
                                run.status.label(),
                                run_status_tone(run.status),
                            )))
                            .child(w_fix(132.).child(sm(t.text_secondary, run.phase.label()).ellipsis()))
                            .child(r_cell(
                                76.,
                                sm_tnum(
                                    t.text_secondary,
                                    format!("{}/{}", run.iteration, run.total_iterations),
                                ),
                            ))
                            .child(r_cell(
                                84.,
                                sm_tnum(
                                    t.text_primary,
                                    run.mean_return.map_or_else(|| "–".into(), |v| format!("{v:.2}")),
                                ),
                            ))
                            .child(w_fix(140.).flex().justify_end().child(act_btn));
                        ui.bind_any(row, &key, radius::MD, move |this, _, cx| {
                            this.rl_select_run(sel_id.clone(), cx);
                        })
                    })
                    .collect();

                panel_col(t)
                    .child(panel_header(t, "RL Training Runs"))
                    .child(head)
                    .child(vstack(space::S_0_5).py(px(space::S_1)).children(rows))
                    .into_any_element()
            }
        };

        let detail = self.rl.active_run().cloned().map(|run| {
            let live = self.rl_live_run_panel(t, &run, window, cx);
            let metrics = self.rl.active_metrics.as_ref().filter(|m| m.run_id == run.id);
            let history = metrics.filter(|m| !m.iterations.is_empty()).map(|m| {
                let returns = std::sync::Arc::new(m.iterations.iter().map(|i| i.mean_return).collect());
                let spark = div().w(px(220.)).h(px(40.)).child(sparkline(
                    t,
                    returns,
                    t.accent_fill(),
                    36.,
                    !run.status.is_terminal(),
                ));
                let rows: Vec<_> = m
                    .iterations
                    .iter()
                    .rev()
                    .take(12)
                    .map(|it| {
                        hstack(space::S_3)
                            .h(px(tsize::ROW_DENSE))
                            .px(px(space::S_3))
                            .rule_b(t)
                            .child(w_fix(60.).child(sm_tnum(t.text_primary, format!("#{}", it.iteration))))
                            .child(r_cell(88., sm_tnum(t.text_primary, format!("{:.2}", it.mean_return))))
                            .child(r_cell(88., sm_tnum(t.text_secondary, format!("{:.3}", it.actor_loss))))
                            .child(r_cell(88., sm_tnum(t.text_secondary, format!("{:.3}", it.critic_loss))))
                            .child(r_cell(80., sm_tnum(t.text_secondary, format!("{:.3}", it.entropy))))
                            .child(r_cell(76., sm_tnum(t.text_tertiary, format!("{:.1}s", it.elapsed_s))))
                    })
                    .collect();
                panel_col(t)
                    .child(panel_header(t, "Iteration Metrics").child(spark))
                    .child(
                        hstack(space::S_3)
                            .h(px(tsize::ROW_DENSE))
                            .px(px(space::S_3))
                            .rule_b(t)
                            .child(w_fix(60.).child(th(t, "Iter")))
                            .child(r_cell(88., th(t, "Return")))
                            .child(r_cell(88., th(t, "Actor loss")))
                            .child(r_cell(88., th(t, "Critic loss")))
                            .child(r_cell(80., th(t, "Entropy")))
                            .child(r_cell(76., th(t, "Elapsed"))),
                    )
                    .children(rows)
            });
            vstack(space::S_3).child(live).children(history).into_any_element()
        });

        vstack(space::S_4).child(list_panel).children(detail).into_any_element()
    }
}
