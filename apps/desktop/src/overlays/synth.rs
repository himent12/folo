//! The Generate synthetic dataset dialog.

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, KeyDownEvent, ParentElement, SharedString, Styled,
    Window, px,
};

use crate::app::{FoloApp, act};
use crate::controls::Btn;
use crate::theme::{theme, ty};
use crate::ui::*;

use super::{dialog_body, dialog_footer, field_label, hstack, vstack};

impl FoloApp {
    /// Generate a synthetic shapes dataset on folo serve: name, size, image size and classes.
    pub(super) fn synth_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let f = self.synth.as_ref().unwrap();
        let (name, images, imgsz, classes, submitting, error) =
            (f.name.clone(), f.images.clone(), f.imgsz, f.classes, f.submitting, f.error.clone());
        let (name_err, images_err) = crate::app::synth_errors(&name.read(cx).text(), &images.read(cx).text());
        let input_box = |this: &Self,
                         input: folo_ui::Entity<crate::input::TextInput>,
                         bad: bool,
                         w: f32,
                         window: &Window,
                         cx: &mut Context<Self>| {
            this.dialog_input_box(&t, input, 32., 10., ty::BASE.size, bad, window, cx)
                .w(px(w))
                .on_key_down(cx.listener(|this, ev: &KeyDownEvent, w, cx| {
                    if ev.keystroke.key == "enter" && !ev.keystroke.modifiers.control {
                        this.submit_synth(w, cx);
                        cx.stop_propagation();
                    }
                }))
                .into_any_element()
        };
        let row = |name: &'static str, control: AnyElement, help: SharedString, bad: Option<&'static str>| {
            hstack(16.)
                .justify_between()
                .child(vstack(2.).child(field_label(&t, name)).child(match bad {
                    Some(msg) => text(ty::SM, t.danger_text).child(msg),
                    None => text(ty::SM, t.text_tertiary).child(help),
                }))
                .child(control)
        };
        let name_box = input_box(self, name, name_err.is_some(), 200., window, cx);
        let images_box = input_box(self, images, images_err.is_some(), 120., window, cx);
        let size_labels: Vec<String> = crate::app::SYNTH_IMGSZ.iter().map(|s| format!("{s} px")).collect();
        let size_refs: Vec<&str> = size_labels.iter().map(String::as_str).collect();
        let size_seg = self.segmented(
            "syn-size",
            &size_refs,
            imgsz,
            window,
            cx,
            Rc::new(|this, i, _, _| {
                if let Some(f) = this.synth.as_mut() {
                    f.imgsz = i;
                }
            }),
        );
        let class_seg = self.segmented(
            "syn-classes",
            &["3 shapes", "5 shapes", "8 shapes"],
            classes,
            window,
            cx,
            Rc::new(|this, i, _, _| {
                if let Some(f) = this.synth.as_mut() {
                    f.classes = i;
                }
            }),
        );
        let body = dialog_body(Some(16.))
            .child(row("Name", name_box, "Folder under the server's data dir".into(), name_err))
            .child(row("Images", images_box, "Split 80 / 20 into train and val".into(), images_err))
            .child(row("Image size", size_seg.into_any_element(), "Square JPEGs".into(), None))
            .child(row(
                "Classes",
                class_seg.into_any_element(),
                crate::app::SYNTH_CLASSES[classes].join(", ").into(),
                None,
            ))
            .when_some(error, |d, e| {
                d.child(
                    hstack(8.)
                        .child(icon("icons/circle-alert.svg", 14., t.danger_solid))
                        .child(text(ty::SM, t.danger_text).child(e.message)),
                )
            });
        let close = act(|this, w, cx| this.close_synth(w, cx));
        let cancel = self.button("syn-cancel", "Cancel", Btn::Secondary, None, window, cx, close.clone());
        let disabled = if submitting {
            Some("Writing images…")
        } else if name_err.is_some() || images_err.is_some() {
            Some("Fix the highlighted fields first")
        } else {
            None
        };
        let go = self.action_button(
            "syn-go",
            if submitting { "Generating…" } else { "Generate" },
            Btn::Primary,
            Some("icons/zap.svg"),
            disabled,
            window,
            cx,
            act(|this, w, cx| this.submit_synth(w, cx)),
        );
        self.dialog_frame(
            &t,
            "synth-dialog",
            520.,
            "Generate a synthetic dataset",
            Some("Procedural shapes with exact labels: a quick way to try training end to end.".into()),
            body,
            dialog_footer(&t).justify_end().child(cancel).child(go),
            window,
            cx,
            close,
        )
    }
}
