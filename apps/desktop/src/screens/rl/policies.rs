//! RL Policies tab: saved RL policies trained from runs, with return metrics, size,
//! "Use as base" handoff back into Studio, and Delete action.

use crate::screens::kit::prelude::*;

use crate::api::*;
use crate::rl::RlTab;
use crate::screens::th;
use crate::theme::{Theme, size as tsize, space, ty};

use super::{base_kind_tone, rl_action_space_summary};

impl FoloApp {
    pub(super) fn rl_policies_tab(&mut self, t: &Theme, w: &mut Window, cx: &mut Cx<'_>) -> El {
        match &self.rl.policies {
            Load::Idle | Load::Loading => {
                titled_loading_panel(t, panel_header(t, "Saved RL Policies"), "rl-policies-load", 3)
            }
            Load::Failed(e) => self.error_panel(e, "rl-policies-retry", w, cx),
            Load::Ready(policies) if policies.is_empty() => empty_panel(
                t,
                "icons/zap.svg",
                "No saved RL policies yet",
                "Complete an RL training run in Studio to save a trained policy checkpoint.",
                None,
            ),
            Load::Ready(policies) => {
                let policies = policies.clone();
                let head = dense_table_row(t, space::S_3)
                    .trio(
                        flex_cell(th(t, "Policy")),
                        fixed_cell(160., th(t, "Base model")),
                        fixed_cell(112., th(t, "Actions")),
                    )
                    .trio(
                        right_cell(76., th(t, "Return")),
                        right_cell(76., th(t, "Size")),
                        right_cell(188., th(t, "Operations")),
                    );

                let rows: Vec<AnyElement> = policies
                    .into_iter()
                    .map(|p| {
                        let busy = self.rl.busy_policies.contains(&p.id);
                        let base_id = format!("omni-rl:{}", p.id);
                        let mut ui = self.kit(w, cx);
                        let use_btn = ui.sec(
                            &format!("rl-policy-use-{}", p.id),
                            "Use as base",
                            "icons/zap.svg",
                            move |this, _, _| {
                                this.rl.selected_base_id = Some(base_id.clone());
                                this.rl.tab = RlTab::Studio;
                            },
                        );
                        let del_btn = ui.delete_btn(
                            "rl-policy-del",
                            &p.id,
                            busy,
                            "Deleting policy",
                            Self::rl_delete_policy,
                        );
                        hstack(space::S_3)
                            .h(px(tsize::ROW))
                            .mx(px(space::S_1))
                            .px(px(space::S_3))
                            .rule_b(t)
                            .trio(
                                hstack(space::S_2).grow().pair(
                                    text(ty::BASE, t.text_primary).med().ellipsis().child(p.name),
                                    xs(t.text_tertiary, format!("{} envs", p.env_ids.len())),
                                ),
                                fixed_cell(
                                    160.,
                                    hstack(space::S_1_5).pair(
                                        badge(
                                            t,
                                            p.base_model_kind.label(),
                                            base_kind_tone(p.base_model_kind),
                                        ),
                                        sm(t.text_secondary, p.base_model_name).ellipsis(),
                                    ),
                                ),
                                fixed_cell(
                                    112.,
                                    sm(t.text_secondary, rl_action_space_summary(&p.action_space)).ellipsis(),
                                ),
                            )
                            .trio(
                                tnum_cell(
                                    76.,
                                    t.text_primary,
                                    p.mean_return.map_or_else(|| "–".into(), |v| format!("{v:.2}")),
                                ),
                                tnum_cell(76., t.text_tertiary, fmt_pair(bytes(p.size_bytes))),
                                right_cell(188., hstack(space::S_1_5).pair(use_btn, del_btn)),
                            )
                            .any()
                    })
                    .collect();

                dense_table_panel(t, panel_header(t, "Saved RL Policies"), head, rows)
            }
        }
    }
}
