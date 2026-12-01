//! The cloud dialogs: connect a cloud, disconnect a connection, terminate an instance.

use std::rc::Rc;

use folo_ui::Focusable;
use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, KeyDownEvent, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::app::{FoloApp, act};
use crate::controls::Btn;
use crate::theme::{radius, theme, ty};
use crate::ui::*;

use super::{dialog_body, dialog_footer, error_note, field_label, hstack, vstack};

impl FoloApp {
    /// Connect a cloud: provider, server-listed fields (secrets masked), and optional name.
    pub(super) fn connect_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let providers = self.cloud.providers.ready().cloned().unwrap_or_default();
        let Some(f) = self.cloud.connect.as_ref() else { return div().into_any_element() };
        let (chosen, inputs, name, submitting, error) =
            (f.provider, f.fields.clone(), f.name.clone(), f.submitting, f.error.clone());
        let Some(p) = providers.get(chosen).cloned() else { return div().into_any_element() };
        let names: Vec<&str> = providers.iter().map(|p| p.name.as_str()).collect();
        let provider_disabled: Vec<Option<SharedString>> = (0..providers.len())
            .map(|i| {
                (submitting && i != chosen)
                    .then(|| SharedString::from("Wait for the current check to finish"))
            })
            .collect();
        let provider_seg = self.segmented_fill_with(
            "cc-provider",
            &names,
            chosen,
            &provider_disabled,
            window,
            cx,
            Rc::new(|this, i, _, cx| this.set_connect_provider(i, cx)),
        );
        let last = inputs.len();
        let input_box = |this: &Self,
                         input: folo_ui::Entity<crate::input::TextInput>,
                         index: usize,
                         bad: bool,
                         mono: bool,
                         window: &Window,
                         cx: &mut Context<Self>| {
            this.dialog_input_box(&t, input, 32., 10., ty::BASE.size, bad, window, cx)
                .w_full()
                .when(mono, |d| d.font_family(crate::theme::MONO).text_size(px(ty::SM.size)))
                .on_key_down(cx.listener(move |this, ev: &KeyDownEvent, w, cx| {
                    if ev.keystroke.key != "enter" || ev.keystroke.modifiers.control {
                        return;
                    }
                    let next = this
                        .cloud
                        .connect
                        .as_ref()
                        .and_then(|f| f.fields.get(index + 1).or((index + 1 == last).then_some(&f.name)));
                    match next {
                        Some(next) => w.focus(&next.read(cx).focus_handle(cx)),
                        None => this.submit_connect(w, cx),
                    }
                    cx.stop_propagation();
                }))
                .into_any_element()
        };
        let first_secret = p.fields.iter().position(|f| f.secret);
        let rows: Vec<AnyElement> = p
            .fields
            .iter()
            .zip(inputs)
            .enumerate()
            .map(|(i, (field, input))| {
                let err = match &error {
                    Some(crate::cloud::ConnectError::Field(j, m)) if *j == i => Some(m.clone()),
                    _ => None,
                };
                let control = input_box(
                    self,
                    input,
                    i,
                    err.is_some(),
                    field.secret || field.key.ends_with("url"),
                    window,
                    cx,
                );
                let docs = p.docs_url.clone().filter(|_| Some(i) == first_secret).map(|url| {
                    let tip_url = url.clone();
                    let link = div()
                        .id("cc-docs")
                        .flex_none()
                        .px(px(4.))
                        .rounded(px(radius::SM))
                        .cursor_pointer()
                        .hover(|s| s.bg(t.bg_hover))
                        .child(
                            hstack(4.)
                                .child(
                                    text(ty::SM, t.text_secondary)
                                        .whitespace_nowrap()
                                        .child("Where to find it"),
                                )
                                .child(icon("icons/external-link.svg", 12., t.text_secondary)),
                        );
                    self.bind(link, "cc-docs", radius::SM, window, cx, act(move |_, _, cx| cx.open_url(&url)))
                        .tooltip(crate::controls::tip(tip_url, None))
                });
                vstack(6.)
                    .child(
                        hstack(0.)
                            .justify_between()
                            .child(field_label(&t, field.label.clone()))
                            .when(!field.required, |d| {
                                d.child(text(ty::SM, t.text_tertiary).child("Optional"))
                            }),
                    )
                    .child(control)
                    .when_some(err, |d, e| d.child(text(ty::SM, t.danger_text).whitespace_normal().child(e)))
                    .when(field.help.is_some() || docs.is_some(), |d| {
                        d.child(
                            div()
                                .flex()
                                .items_start()
                                .justify_between()
                                .gap(px(12.))
                                .child(
                                    rich(
                                        &t,
                                        ty::SM,
                                        t.text_tertiary,
                                        field.help.as_deref().unwrap_or_default(),
                                    )
                                    .text_left()
                                    .flex_1()
                                    .min_w_0(),
                                )
                                .children(docs),
                        )
                    })
                    .into_any_element()
            })
            .collect();
        let name_box = input_box(self, name, last, false, false, window, cx);
        let dialog_err = match &error {
            Some(crate::cloud::ConnectError::Dialog(e)) => Some(e.clone()),
            _ => None,
        };
        let body = dialog_body(Some(16.))
            .when_some(dialog_err, |d, e| d.child(error_note(&t, e.message, e.hint)))
            .child(
                vstack(6.)
                    .child(field_label(&t, "Provider"))
                    .child(provider_seg)
                    .when(!p.about.is_empty(), |d| {
                        d.child(rich(&t, ty::SM, t.text_tertiary, &p.about).text_left())
                    }),
            )
            .children(rows)
            .child(
                vstack(6.)
                    .child(
                        hstack(0.)
                            .justify_between()
                            .child(field_label(&t, "Name"))
                            .child(text(ty::SM, t.text_tertiary).child("Optional")),
                    )
                    .child(name_box),
            );
        let close = act(|this, w, cx| this.close_connect(w, cx));
        let cancel = self.button("cc-cancel", "Cancel", Btn::Secondary, None, window, cx, close.clone());
        let go = self.action_button(
            "cc-go",
            if submitting { "Connecting…" } else { "Connect" },
            Btn::Primary,
            Some("icons/plug.svg"),
            submitting.then_some("Checking the credentials with the provider…"),
            window,
            cx,
            act(|this, w, cx| this.submit_connect(w, cx)),
        );
        self.dialog_frame(
            &t,
            "cloud-connect",
            520.,
            "Connect a cloud",
            Some("FOLO checks these with the provider, then keeps them on the server.".into()),
            body,
            dialog_footer(&t).justify_end().child(cancel).child(go),
            window,
            cx,
            close,
        )
    }

    /// Disconnect a connection: the server forgets its credentials; runs and models stay.
    pub(super) fn disconnect_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let Some(c) = self.cloud.disconnect.as_ref() else { return div().into_any_element() };
        let (busy, error) = (c.busy, c.error.clone());
        let conn = self.connection(&c.id).cloned();
        let name = conn.as_ref().map_or_else(|| c.id.clone(), |c| c.name.clone());
        let secret = conn
            .as_ref()
            .and_then(|c| self.cloud.providers.ready()?.iter().find(|p| p.id == c.provider))
            .and_then(|p| p.fields.iter().find(|f| f.secret))
            .map_or_else(|| "credentials".to_string(), |f| crate::cloud::in_sentence(&f.label));
        let body = dialog_body(Some(12.))
            .child(
                text(ty::BASE, t.text_secondary)
                    .whitespace_normal()
                    .child(format!("FOLO forgets the {secret}. Runs and models stay.")),
            )
            .when_some(error, |d, e| d.child(error_note(&t, e.message, e.hint)));
        self.danger_confirm(
            &t,
            "cloud-disconnect",
            format!("Disconnect {name}?"),
            body,
            ("cd-cancel", "Cancel"),
            (
                "cd-confirm",
                if busy { "Disconnecting…" } else { "Disconnect" },
                None,
                busy.then_some("Asking the server…"),
            ),
            act(|this, _, cx| this.disconnect(cx)),
            act(|this, w, cx| this.close_confirm(w, cx)),
            window,
            cx,
        )
    }

    /// Terminate an instance by hand: shut down now and fail its run, keeping copied checkpoints.
    pub(super) fn terminate_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let Some(c) = self.cloud.terminate.as_ref() else { return div().into_any_element() };
        let (busy, error) = (c.busy, c.error.clone());
        let inst = self.cloud.instances.ready().and_then(|l| l.iter().find(|i| i.id == c.id)).cloned();
        let what = inst.as_ref().map_or_else(
            || "instance".to_string(),
            |i| format!("{} at {}", i.offer.gpu, self.provider_name(&i.provider)),
        );
        let run = inst
            .as_ref()
            .and_then(|i| i.run_id.as_deref())
            .map(|r| self.store.run(r).map_or_else(|| r.to_string(), |run| run.name.clone()));
        let sentence = match run {
            Some(r) => format!(
                "The {what} is shut down now. Its run `{r}` fails; the checkpoints already copied to this machine stay."
            ),
            None => format!("The {what} is shut down now."),
        };
        let body = dialog_body(Some(12.))
            .child(rich(&t, ty::BASE, t.text_secondary, &sentence).text_left())
            .when_some(error, |d, e| d.child(error_note(&t, e.message, e.hint)));
        self.danger_confirm(
            &t,
            "cloud-terminate",
            "Terminate this instance?",
            body,
            ("ct-cancel", "Cancel"),
            (
                "ct-confirm",
                if busy { "Terminating…" } else { "Terminate" },
                Some("icons/stop.svg"),
                busy.then_some("Asking the provider…"),
            ),
            act(|this, _, cx| this.terminate(cx)),
            act(|this, w, cx| this.close_confirm(w, cx)),
            window,
            cx,
        )
    }
}
