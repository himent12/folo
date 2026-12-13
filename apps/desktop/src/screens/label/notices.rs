//! Inline error, remote-edit conflict, and unsaved-switch banners inside the Agent Labeling review
//! workspace.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, Hsla, IntoElement, ParentElement, Styled, Window, div, px};

use super::{ScreenDivExt, Str, hstack, hwrap, sm};
use crate::api::LabelImage;
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::theme::{Theme, radius};
use crate::ui::*;

fn simple_notice(t_bg: Hsla, ic: &'static str, ic_c: Hsla, fg: Hsla, msg: impl Str) -> AnyElement {
    hstack(8.)
        .mx(px(14.))
        .mt(px(10.))
        .p(px(10.))
        .rounded(px(radius::MD))
        .bg(t_bg)
        .child(div().flex_none().child(icon(ic, 14., ic_c)))
        .child(sm(fg, msg).grow().wrap())
        .into_any_element()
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
) -> AnyElement {
    hwrap(8.)
        .mx(px(14.))
        .mt(px(10.))
        .p(px(10.))
        .rounded(px(radius::MD))
        .bg(t.warning_muted)
        .when(bordered, |d| d.border_1().border_color(t.warning_solid))
        .justify_between()
        .child(
            hstack(8.)
                .flex_1()
                .min_w(px(min_w))
                .max_w_full()
                .child(div().flex_none().child(icon(ic, 14., t.warning_solid)))
                .child(sm(t.warning_text, msg).when(bold, |d| d.med()).grow().wrap()),
        )
        .child(hwrap(6.).flex_none().max_w_full().children(actions))
        .into_any_element()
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
        lock: Option<&'static str>,
        busy: bool,
        window: &Window,
        cx: &mut Context<Self>,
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
        let mut ui = self.kit(window, cx);
        let locked_or_busy = lock.or(busy.then_some("Saving…"));
        let busy_off = busy.then_some("Saving…");
        if changed_elsewhere {
            let missing = self.label_draft_has_missing_class(jid);
            let locked_or_busy = locked_or_busy.or(missing.then_some("A class in this draft was removed"));
            let (j_ov, i_ov) = (jid.to_string(), active.id.clone());
            let (j_ld, i_ld) = (jid.to_string(), active.id.clone());
            let overwrite_btn = ui
                .opt(
                    "label-overwrite-edits",
                    "Overwrite server boxes",
                    Btn::Primary,
                    if locked_or_busy.is_some() { None } else { Some("icons/check.svg") },
                    locked_or_busy,
                    move |this, _, cx| this.save_label_edits_overwrite(&j_ov, &i_ov, cx),
                )
                .into_any_element();
            let load_btn = ui
                .opt(
                    "label-load-server",
                    "Load server boxes",
                    Btn::Secondary,
                    None,
                    busy_off,
                    move |this, _, cx| this.discard_label_edits(&j_ld, &i_ld, cx),
                )
                .into_any_element();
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
                .opt(
                    "label-sw-save",
                    "Save & continue",
                    Btn::Primary,
                    if locked_or_busy.is_some() { None } else { Some("icons/check.svg") },
                    locked_or_busy,
                    move |this, _, cx| this.resolve_pending_label_switch(&j_save, true, cx),
                )
                .into_any_element();
            let disc_cont = ui
                .opt("label-sw-discard", "Discard", Btn::Danger, None, busy_off, move |this, _, cx| {
                    this.resolve_pending_label_switch(&j_disc, false, cx)
                })
                .into_any_element();
            let stay_btn = ui
                .btn("label-sw-stay", "Stay", Btn::Secondary, None, |this, _, cx| {
                    this.label.editor.pending_switch = None;
                    cx.notify();
                })
                .into_any_element();
            notices.push(action_notice(
                t,
                true,
                180.,
                "icons/triangle-alert.svg",
                true,
                format!("Unsaved box edits on {}.", active.file),
                vec![stay_btn, disc_cont, save_cont],
            ));
        }
        notices
    }
}
