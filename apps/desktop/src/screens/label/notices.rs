//! Inline error, remote-edit conflict, and unsaved-switch banners inside the Agent Labeling review
//! workspace.

use crate::screens::kit::prelude::*;

use super::sync_disabled_focus;
use crate::api::LabelImage;

fn simple_notice(t_bg: Hsla, ic: &'static str, ic_c: Hsla, fg: Hsla, msg: impl Str) -> El {
    hstack(8.)
        .mx(px(14.))
        .mt(px(10.))
        .pad(10.)
        .rad(radius::MD)
        .bg(t_bg)
        .pair(unshrunk(icon(ic, 14., ic_c)), sm(fg, msg).grow().wrap())
        .any()
}

#[allow(clippy::too_many_arguments)]
fn action_notice(
    t: &Theme,
    bordered: bool,
    min_w: f32,
    ic: &'static str,
    bold: bool,
    msg: impl Str,
    actions: Vec<AnyElement>,
) -> El {
    hwrap(8.)
        .mx(px(14.))
        .mt(px(10.))
        .pad(10.)
        .rad(radius::MD)
        .bg(t.warning_muted)
        .when(bordered, |d| d.border_col(t.warning_solid))
        .justify_between()
        .pair(
            hstack(8.).grow_from(min_w).max_w_full().pair(
                unshrunk(icon(ic, 14., t.warning_solid)),
                sm(t.warning_text, msg).when(bold, |d| d.med()).grow().wrap(),
            ),
            hwrap(6.).flex_none().max_w_full().children(actions),
        )
        .any()
}

impl FoloApp {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn label_review_notices(
        &self,
        t: &Theme,
        jid: &str,
        active: &LabelImage,
        changed_elsewhere: bool,
        has_pending_switch: bool,
        busy: bool,
        w: &mut Window,
        cx: &mut Cx<'_>,
    ) -> Vec<AnyElement> {
        let mut notices = Vec::new();
        if let Some(err) = &active.error {
            notices.push(simple_notice(
                t.danger_muted,
                "icons/circle-alert.svg",
                t.danger_solid,
                t.danger_text,
                err.clone(),
            ));
        }
        if let Some(err) = &self.label.review_error
            && !(changed_elsewhere && err.code == "label_classes_changed")
        {
            notices.push(simple_notice(
                t.warning_muted,
                "icons/triangle-alert.svg",
                t.warning_solid,
                t.warning_text,
                err.message.clone(),
            ));
        }
        let busy_off = busy.then_some("Saving…");
        let missing = self.label_draft_has_missing_class(jid);
        let overwrite_off = self.label_overwrite_blocked(jid, active);
        let save_cont_off = self.label_save_blocked(jid, active);
        if changed_elsewhere {
            sync_disabled_focus(self, "label-overwrite-edits", overwrite_off.is_some(), w, cx);
        }
        if has_pending_switch {
            sync_disabled_focus(self, "label-sw-save", save_cont_off.is_some(), w, cx);
        }
        let mut ui = self.kit(w, cx);
        if changed_elsewhere {
            let (j_ov, i_ov) = (jid.to_string(), active.id.clone());
            let (j_ld, i_ld) = (jid.to_string(), active.id.clone());
            let overwrite_btn = ui
                .opt_pri(
                    "label-overwrite-edits",
                    "Overwrite server boxes",
                    if overwrite_off.is_some() { None } else { Some("icons/check.svg") },
                    overwrite_off,
                    move |this, _, cx| this.save_label_edits_overwrite(&j_ov, &i_ov, cx),
                )
                .any();
            let load_btn = ui
                .opt_sec("label-load-server", "Load server boxes", None, busy_off, move |this, _, cx| {
                    this.discard_label_edits(&j_ld, &i_ld, cx)
                })
                .any();
            notices.push(action_notice(
                t,
                false,
                200.,
                "icons/info.svg",
                false,
                if missing {
                    "A class in this draft was removed. Load the latest server boxes to continue."
                } else if self.label.review_error.as_ref().is_some_and(|e| e.code == "label_classes_changed") {
                    "Classes changed on the server. Check each box before overwriting, or load the latest server boxes."
                } else {
                    "Boxes changed on the server while you edited. Choose whether to overwrite with your draft or load the latest server boxes."
                },
                vec![load_btn, overwrite_btn],
            ));
        }
        if has_pending_switch {
            let (j_save, j_disc) = (jid.to_string(), jid.to_string());
            let save_cont = ui
                .opt_pri(
                    "label-sw-save",
                    "Save & continue",
                    if save_cont_off.is_some() { None } else { Some("icons/check.svg") },
                    save_cont_off,
                    move |this, _, cx| this.resolve_pending_label_switch(&j_save, true, cx),
                )
                .any();
            let disc_cont = ui
                .opt("label-sw-discard", "Discard", Btn::Danger, None, busy_off, move |this, _, cx| {
                    this.resolve_pending_label_switch(&j_disc, false, cx)
                })
                .any();
            let stay_btn =
                ui.plain("label-sw-stay", "Stay", |this, _, _| this.label.editor.pending_switch = None).any();
            let msg = if missing && !changed_elsewhere {
                format!(
                    "Unsaved box edits on {}. A class in this draft was removed — discard to continue.",
                    active.file
                )
            } else {
                format!("Unsaved box edits on {}.", active.file)
            };
            notices.push(action_notice(
                t,
                true,
                180.,
                "icons/triangle-alert.svg",
                true,
                msg,
                vec![stay_btn, disc_cont, save_cont],
            ));
        }
        notices
    }
}
