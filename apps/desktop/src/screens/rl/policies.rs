//! RL Policies tab: saved RL policies trained from runs, with return metrics, size,
//! "Use as base" handoff back into Studio, and Delete action.

use folo_ui::{AnyElement, Context, IntoElement, ParentElement, Styled, Window, px};

use crate::api::*;
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::rl::RlTab;
use crate::screens::overview::kit::*;
use crate::screens::{loading_rows, th};
use crate::store::Load;
use crate::theme::{Theme, size as tsize, space, ty};
use crate::ui::*;

use super::{base_kind_tone, rl_action_space_summary};

impl FoloApp {
    pub(super) fn rl_policies_tab(
        &mut self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        match &self.rl.policies {
            Load::Idle | Load::Loading => panel_col(t)
                .pair(panel_header(t, "Saved RL Policies"), loading_rows(t, "rl-policies-load", 3))
                .into_any_element(),
            Load::Failed(e) => self.error_panel(e, "rl-policies-retry", window, cx),
            Load::Ready(policies) if policies.is_empty() => empty_panel(
                t,
                "icons/zap.svg",
                "No saved RL policies yet",
                "Complete an RL training run in Studio to save a trained policy checkpoint.",
                Tone::Neutral,
                None,
            ),
            Load::Ready(policies) => {
                let policies = policies.clone();
                let head = dense_table_row(t, space::S_3)
                    .child(flex_cell(th(t, "Policy")))
                    .child(fixed_cell(160., th(t, "Base model")))
                    .child(fixed_cell(112., th(t, "Actions")))
                    .child(right_cell(76., th(t, "Return")))
                    .child(right_cell(76., th(t, "Size")))
                    .child(right_cell(188., th(t, "Operations")));

                let rows: Vec<AnyElement> = policies
                    .into_iter()
                    .map(|p| {
                        let busy = self.rl.busy_policies.contains(&p.id);
                        let (sz_val, sz_unit) = bytes(p.size_bytes);
                        let base_id = format!("omni-rl:{}", p.id);
                        let del_id = p.id.clone();
                        let mut ui = self.kit(window, cx);
                        let use_btn = ui.sec(
                            &format!("rl-policy-use-{}", p.id),
                            "Use as base",
                            Some("icons/zap.svg"),
                            move |this, _, cx| {
                                this.rl.selected_base_id = Some(base_id.clone());
                                this.rl.tab = RlTab::Studio;
                                cx.notify();
                            },
                        );
                        let del_btn = ui.opt(
                            &format!("rl-policy-del-{}", p.id),
                            if busy { "Deleting…" } else { "Delete" },
                            Btn::Secondary,
                            Some("icons/trash-2.svg"),
                            busy.then_some("Deleting policy"),
                            move |this, _, cx| this.rl_delete_policy(del_id.clone(), cx),
                        );
                        hstack(space::S_3)
                            .h(px(tsize::ROW))
                            .mx(px(space::S_1))
                            .px(px(space::S_3))
                            .rule_b(t)
                            .child(
                                hstack(space::S_2)
                                    .grow()
                                    .child(text(ty::BASE, t.text_primary).med().ellipsis().child(p.name))
                                    .child(xs(t.text_tertiary, format!("{} envs", p.env_ids.len()))),
                            )
                            .child(fixed_cell(
                                160.,
                                hstack(space::S_1_5).pair(
                                    badge(t, p.base_model_kind.label(), base_kind_tone(p.base_model_kind)),
                                    sm(t.text_secondary, p.base_model_name).ellipsis(),
                                ),
                            ))
                            .child(fixed_cell(
                                112.,
                                sm(t.text_secondary, rl_action_space_summary(&p.action_space)).ellipsis(),
                            ))
                            .child(tnum_cell(
                                76.,
                                t.text_primary,
                                p.mean_return.map_or_else(|| "–".into(), |v| format!("{v:.2}")),
                            ))
                            .child(tnum_cell(76., t.text_tertiary, format!("{sz_val} {sz_unit}")))
                            .child(right_cell(188., hstack(space::S_1_5).pair(use_btn, del_btn)))
                            .into_any_element()
                    })
                    .collect();

                panel_col(t)
                    .child(panel_header(t, "Saved RL Policies"))
                    .child(head)
                    .child(vstack(space::S_0_5).py(px(space::S_1)).children(rows))
                    .into_any_element()
            }
        }
    }
}
