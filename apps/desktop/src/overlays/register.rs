//! Dataset registration modal. A server path can point to a different operating system.

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, InteractiveElement, KeyDownEvent, ParentElement, Styled, Window};

use super::{dialog_body, dialog_ok_footer, dialog_para, error_note, field_label, hstack, vstack};
use crate::app::{FoloApp, act};
use crate::controls::Btn;
use crate::theme::{theme, ty};
use crate::ui::*;

impl FoloApp {
    pub(super) fn register_dialog(&mut self, w: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let form = self.register.as_ref().unwrap();
        let fields = form.fields(cx);
        let suggestion = self.dataset_name_suggestion(&fields.path);
        let path_error = fields.path_error();
        let name_error = fields.name_error();
        let close = act(|app, w, cx| app.close_register(w, cx));
        let submitting = form.submitting;
        let mut body = dialog_body(Some(16.));
        if submitting {
            body = body.child(dialog_para(
                &t,
                "Indexing images and checking labels. You can close this dialog and keep working.",
            ));
        } else {
            let path = form.path.clone();
            let name = form.name.clone();
            let selection = form.format;
            let error = form.error.clone();
            let input = |app: &Self, entity, bad, cx: &mut Context<Self>| {
                app.dialog_input_box(&t, entity, 36., 10., ty::BASE.size, bad, w, cx).on_key_down(
                    cx.listener(|app, ev: &KeyDownEvent, _, cx| {
                        if ev.keystroke.key == "enter" && !ev.keystroke.modifiers.control {
                            app.submit_register(cx);
                            cx.stop_propagation();
                        }
                    }),
                )
            };
            let browse = self.button(
                "reg-browse",
                "Browse",
                Btn::Secondary,
                Some("icons/folder-open.svg"),
                w,
                cx,
                act(|app, _, cx| app.browse_dataset(cx)),
            );
            let path_box =
                input(self, path, path_error.is_some() && !fields.path.is_empty(), cx).flex_1().min_w_0();
            let name_box = input(self, name, name_error.is_some(), cx).w_full();
            let formats = self.segmented(
                "reg-format",
                &["Auto-detect", "YOLO", "COCO"],
                selection,
                w,
                cx,
                Rc::new(|app, index, _, cx| {
                    if let Some(form) = app.register.as_mut().filter(|f| !f.submitting) {
                        form.format = index;
                        form.error = None;
                        cx.notify();
                    }
                }),
            );
            let name_note = if let Some(err) = name_error {
                text(ty::SM, t.danger_text).whitespace_normal().child(err)
            } else if fields.name.is_empty() && !suggestion.is_empty() && path_error.is_none() {
                text(ty::SM, t.text_secondary).ellipsis().child(format!("Will use {suggestion}"))
            } else if !fields.name.is_empty()
                && self
                    .store
                    .datasets
                    .ready()
                    .is_some_and(|list| list.iter().any(|d| d.name.eq_ignore_ascii_case(&fields.name)))
            {
                text(ty::SM, t.warning_text).child("Another dataset already uses this name.")
            } else {
                text(ty::SM, t.text_tertiary).child("Leave blank to use the folder name.")
            };
            body = body
                .child(
                    vstack(6.)
                        .child(field_label(&t, "Server path"))
                        .child(hstack(8.).w_full().child(path_box).child(browse))
                        .child(if let Some(err) = path_error.filter(|_| !fields.path.is_empty()) {
                            text(ty::SM, t.danger_text).child(err)
                        } else {
                            text(ty::SM, t.text_secondary).whitespace_normal().child(
                                "Paste a path on the server. Browse selects a folder on this computer.",
                            )
                        }),
                )
                .child(
                    vstack(6.)
                        .child(field_label(&t, "Dataset name (optional)"))
                        .child(name_box)
                        .child(name_note),
                )
                .child(vstack(6.).child(field_label(&t, "Format")).child(hstack(8.).child(formats)))
                .when_some(error, |d, e| d.child(error_note(&t, e.message, e.hint)));
        }
        let cancel = self.button(
            "reg-cancel",
            if submitting { "Close" } else { "Cancel" },
            Btn::Secondary,
            None,
            w,
            cx,
            close.clone(),
        );
        let disabled = if submitting { Some("Indexing images…") } else { path_error.or(name_error) };
        let add = self.action_button(
            "reg-add",
            if submitting { "Indexing…" } else { "Add dataset" },
            Btn::Primary,
            Some("icons/plus.svg"),
            disabled,
            w,
            cx,
            act(|app, _, cx| app.submit_register(cx)),
        );
        self.dialog_frame(
            &t,
            "register-dialog",
            560.,
            "Add dataset",
            Some("Register an existing dataset where FOLO can read it. Files stay in place.".into()),
            body,
            dialog_ok_footer(&t, cancel, add),
            w,
            cx,
            close,
        )
    }
}
