//! World Datasets tab: dataset table, inline Generate Synthetic form, delete action, and episode
//! list preview for the selected dataset.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, IntoElement, ParentElement, Styled, Window, div, px};

use crate::api::*;
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::screens::overview::kit::*;
use crate::screens::{loading_rows, th};
use crate::store::Load;
use crate::theme::{Theme, radius, size as tsize, space, ty};
use crate::ui::*;
use crate::world::{WORLD_ENV_OPTIONS, WORLD_EPISODES_OPTIONS, WORLD_RES_OPTIONS, WORLD_STEPS_OPTIONS};

use super::{action_space_summary, world_field, world_table_head, world_table_row};

impl FoloApp {
    pub(super) fn world_datasets_tab(
        &mut self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let header_btn = self
            .kit(window, cx)
            .opt(
                "world-ds-synth-open",
                "Generate Synthetic",
                Btn::Primary,
                Some("icons/plus.svg"),
                self.world.synth_form.is_some().then_some("Synthetic dataset form is already open"),
                |this, w, cx| this.world_open_synth_form(w, cx),
            )
            .into_any_element();

        let synth_form = self.world_synth_form_panel(t, window, cx);

        let table_panel = match &self.world.datasets {
            Load::Loading | Load::Idle => panel_col(t)
                .child(panel_header(t, "World Datasets").child(header_btn))
                .child(loading_rows(t, "world-ds-load", 3))
                .into_any_element(),
            Load::Failed(e) => self.error_panel(e, "world-ds-retry", window, cx),
            Load::Ready(list) if list.datasets.is_empty() => panel_col(t)
                .child(panel_header(t, "World Datasets").child(header_btn))
                .child(empty_state(
                    t,
                    "icons/database.svg",
                    "No world datasets yet",
                    "Generate a synthetic episode dataset from Arena, Breakout, or Drive to start training.",
                    Tone::Neutral,
                ))
                .into_any_element(),
            Load::Ready(list) => {
                let datasets = list.datasets.clone();
                let selected_id = self.world.selected_dataset_id.clone();
                let deleting = self.world.deleting_datasets.clone();
                let head = world_table_head(t)
                    .child(div().grow().child(th(t, "Dataset")))
                    .child(w_fix(space::S_16 + space::S_6).child(th(t, "Env")))
                    .child(w_fix(space::S_16 + space::S_4).child(th(t, "Res")))
                    .child(w_fix(space::S_16 * 2.).child(th(t, "Action Space")))
                    .child(r_cell(space::S_16 + space::S_4, th(t, "Episodes")))
                    .child(r_cell(space::S_16 + space::S_6, th(t, "Frames")))
                    .child(r_cell(space::S_16 + space::S_8, th(t, "Action")));

                let rows: Vec<AnyElement> = datasets
                    .into_iter()
                    .map(|ds| {
                        let is_sel = selected_id.as_deref() == Some(ds.id.as_str());
                        let is_del = deleting.contains(&ds.id);
                        let (sel_id, del_id) = (ds.id.clone(), ds.id.clone());
                        let env_label = ds.env.clone().unwrap_or_else(|| "custom".into());
                        let mut ui = self.kit(window, cx);
                        let del_btn = ui.opt(
                            &format!("world-ds-del-{}", ds.id),
                            if is_del { "Removing…" } else { "Delete" },
                            Btn::Danger,
                            Some("icons/trash-2.svg"),
                            is_del.then_some("Deleting dataset"),
                            move |this, _, cx| this.world_delete_dataset(del_id.clone(), cx),
                        );
                        let row_el = world_table_row(t, format!("world-ds-row-{}", ds.id), is_sel)
                            .child(
                                div()
                                    .grow()
                                    .child(text(ty::BASE, t.text_primary).med().ellipsis().child(ds.name)),
                            )
                            .child(w_fix(space::S_16 + space::S_6).child(badge(t, env_label, Tone::Neutral)))
                            .child(w_fix(space::S_16 + space::S_4).child(sm_tnum(
                                t.text_secondary,
                                format!("{}×{}", ds.resolution, ds.resolution),
                            )))
                            .child(
                                w_fix(space::S_16 * 2.)
                                    .child(sm(t.text_secondary, action_space_summary(&ds.action_space))),
                            )
                            .child(r_cell(
                                space::S_16 + space::S_4,
                                sm_tnum(t.text_primary, int(ds.episodes)),
                            ))
                            .child(r_cell(
                                space::S_16 + space::S_6,
                                sm_tnum(t.text_secondary, int(ds.frames)),
                            ))
                            .child(r_cell(space::S_16 + space::S_8, del_btn));
                        ui.bind_any(
                            row_el,
                            &format!("world-ds-row-{}", ds.id),
                            radius::MD,
                            move |this, _, cx| {
                                this.world_select_dataset(sel_id.clone(), cx);
                            },
                        )
                    })
                    .collect();

                panel_col(t)
                    .child(panel_header(t, "World Datasets").child(header_btn))
                    .child(head)
                    .child(vstack(space::S_0_5).py(px(space::S_1)).children(rows))
                    .into_any_element()
            }
        };

        let episodes_panel = self.world_episodes_preview_panel(t);

        vstack(space::S_4).children(synth_form).child(table_panel).children(episodes_panel).into_any_element()
    }

    fn world_synth_form_panel(
        &mut self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let f = self.world.synth_form.as_ref()?;
        let (name_input, env_idx, ep_idx, steps_idx, res_idx, submitting, err) = (
            f.name.clone(),
            f.env_idx,
            f.episodes_idx,
            f.steps_idx,
            f.res_idx,
            f.submitting,
            f.error.clone(),
        );
        let name_box =
            text_box(t, self, name_input, false, tsize::CONTROL_LG, window, cx).w(px(tsize::SIDEBAR));
        let mut ui = self.kit(window, cx);
        let env_seg = ui.seg("world-synth-env", &["Arena", "Breakout", "Drive"], env_idx, |this, i, cx| {
            if let Some(f) = this.world.synth_form.as_mut() {
                f.env_idx = i % WORLD_ENV_OPTIONS.len();
            }
            cx.notify();
        });
        let ep_seg = ui.seg("world-synth-ep", &["8", "16", "32"], ep_idx, |this, i, cx| {
            if let Some(f) = this.world.synth_form.as_mut() {
                f.episodes_idx = i % WORLD_EPISODES_OPTIONS.len();
            }
            cx.notify();
        });
        let steps_seg = ui.seg("world-synth-steps", &["16", "32", "64"], steps_idx, |this, i, cx| {
            if let Some(f) = this.world.synth_form.as_mut() {
                f.steps_idx = i % WORLD_STEPS_OPTIONS.len();
            }
            cx.notify();
        });
        let res_seg = ui.seg("world-synth-res", &["64×64", "128×128"], res_idx, |this, i, cx| {
            if let Some(f) = this.world.synth_form.as_mut() {
                f.res_idx = i % WORLD_RES_OPTIONS.len();
            }
            cx.notify();
        });
        let cancel = ui.sec("world-synth-cancel", "Cancel", None, |this, _, cx| {
            this.world_close_synth_form(cx);
        });
        let submit = ui.opt(
            "world-synth-submit",
            if submitting { "Generating…" } else { "Generate" },
            Btn::Primary,
            Some("icons/sparkles.svg"),
            submitting.then_some("Generating synthetic world dataset"),
            |this, _, cx| this.world_submit_synth_form(cx),
        );

        Some(
            panel_col(t)
                .child(
                    panel_header(t, "Generate Synthetic World Dataset")
                        .child(hstack(space::S_2).child(cancel).child(submit)),
                )
                .when_some(err, |d, e| {
                    d.child(
                        div().pad_xy(space::S_4, space::S_2).rule_b(t).child(sm(t.danger_text, e.message)),
                    )
                })
                .child(
                    hwrap(space::S_4)
                        .pad_xy(space::S_4, space::S_3)
                        .child(world_field(t, "Name", name_box))
                        .child(world_field(t, "Environment", env_seg))
                        .child(world_field(t, "Episodes", ep_seg))
                        .child(world_field(t, "Steps / Episode", steps_seg))
                        .child(world_field(t, "Resolution", res_seg)),
                )
                .into_any_element(),
        )
    }

    fn world_episodes_preview_panel(&self, t: &Theme) -> Option<AnyElement> {
        let ds_id = self.world.selected_dataset_id.as_ref()?;
        let ds = self.world.datasets.ready()?.datasets.iter().find(|d| &d.id == ds_id)?;
        let header = panel_header(t, &format!("Episodes · {}", ds.name)).child(sm_tnum(
            t.text_tertiary,
            format!(
                "{} train · {} val · {} fps",
                int(ds.splits.train),
                int(ds.splits.val),
                ds.fps.round() as u32
            ),
        ));
        let body: AnyElement = match self.world.episodes.get(ds_id) {
            None | Some(Load::Idle | Load::Loading) => loading_rows(t, "world-ep-load", 3).into_any_element(),
            Some(Load::Failed(e)) => {
                div().p(px(space::S_4)).child(sm(t.danger_text, e.message.clone())).into_any_element()
            }
            Some(Load::Ready(page)) if page.episodes.is_empty() => {
                div().p(px(space::S_4)).child(sm(t.text_tertiary, "No episodes recorded.")).into_any_element()
            }
            Some(Load::Ready(page)) => {
                let head = world_table_head(t)
                    .child(div().grow().child(th(t, "Episode")))
                    .child(w_fix(space::S_16 + space::S_4).child(th(t, "Split")))
                    .child(r_cell(space::S_16 + space::S_4, th(t, "Frames")))
                    .child(r_cell(space::S_16 + space::S_6, th(t, "Total Reward")))
                    .child(r_cell(space::S_16 + space::S_6, th(t, "Outcome")));
                let rows = page.episodes.iter().take(10).map(|ep| {
                    let rew = ep.total_reward.map_or_else(|| "–".into(), |r| format!("{r:+.2}"));
                    let outcome = if ep.terminated {
                        badge(t, "Terminated", Tone::Warning)
                    } else {
                        badge(t, "Full horizon", Tone::Neutral)
                    };
                    hstack(space::S_3)
                        .h(px(tsize::ROW))
                        .mx(px(space::S_1))
                        .px(px(space::S_3))
                        .rule_b(t)
                        .child(div().grow().child(text(ty::SM, t.text_primary).child(ep.id.clone())))
                        .child(w_fix(space::S_16 + space::S_4).child(badge(
                            t,
                            ep.split.label(),
                            Tone::Neutral,
                        )))
                        .child(r_cell(
                            space::S_16 + space::S_4,
                            sm_tnum(t.text_secondary, int(ep.frames as u64)),
                        ))
                        .child(r_cell(space::S_16 + space::S_6, sm_tnum(t.text_primary, rew)))
                        .child(r_cell(space::S_16 + space::S_6, outcome))
                });
                vstack(space::S_0).child(head).children(rows).into_any_element()
            }
        };
        Some(panel_col(t).child(header).child(body).into_any_element())
    }
}
