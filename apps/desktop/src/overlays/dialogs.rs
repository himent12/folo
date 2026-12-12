//! Modal dialogs: close/stop/delete confirmations, cloud connect/disconnect/terminate,
//! and synthetic dataset generation.

use std::rc::Rc;

use folo_ui::Focusable;
use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, FontWeight, InteractiveElement, IntoElement, KeyDownEvent, ParentElement,
    SharedString, StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::api::{Run, RunExt};
use crate::app::{DeleteTarget, FoloApp, act};
use crate::controls::Btn;
use crate::theme::{radius, theme, ty};
use crate::ui::*;

use super::{
    danger_wrap, dialog_body, dialog_ok_footer, dialog_para, error_note, field_label, help_wrap, hstack,
    vstack,
};

/// Runs closing the window would stop on the app-owned server (local active runs only).
pub fn closing_stops(runs: &[Run]) -> Vec<String> {
    runs.iter().filter(|r| r.cloud.is_none() && r.status.is_active()).map(|r| r.name.clone()).collect()
}

fn what_stops(names: &[String]) -> String {
    const SERVER: &str = "the folo serve FOLO Desktop started, which stops when it closes";
    const KEPT: &str = "A stopped run keeps its last finished epoch, and you can resume it.";
    match names {
        [] => format!("FOLO Desktop couldn't check whether a run is training on {SERVER}. {KEPT}"),
        [one] => format!("{one} is training or waiting to train on {SERVER}. {KEPT}"),
        many => format!("{} runs are training or waiting to train on {SERVER}. {KEPT}", many.len()),
    }
}

fn kept_epoch(validated: Option<u32>, run: Option<&Run>) -> Option<u32> {
    let done =
        run.filter(|r| r.epoch > 0 && r.steps_per_epoch > 0 && r.step >= r.epoch as u64 * r.steps_per_epoch);
    match done {
        Some(r) if validated.is_none_or(|v| v < r.epoch) => Some(r.epoch),
        _ => validated,
    }
}

fn stop_text(finished: Option<Option<u32>>, never_started: bool, waiting: bool) -> String {
    match finished {
        _ if never_started => "It hasn't started, so nothing is lost: it leaves the queue and the runs list, and the runs behind it move up.".to_string(),
        _ if waiting => "It stops waiting and keeps what it trained so far. You can resume it later.".to_string(),
        Some(Some(e)) => format!("Stops after the current batch and keeps the epoch {e} checkpoint for export or resume. Progress after epoch {e} is lost."),
        Some(None) => "Stops after the current batch. No epoch has finished yet: unless one finishes first, nothing is saved.".to_string(),
        None => "Stops after the current batch and keeps the last finished epoch's checkpoint for export or resume. Progress after it is lost.".to_string(),
    }
}

impl FoloApp {
    pub(super) fn close_dialog(
        &mut self,
        names: &[String],
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        self.danger_confirm(
            &t,
            "close-dialog",
            "Close FOLO Desktop?",
            dialog_body(None).child(dialog_para(&t, what_stops(names))),
            ("close-cancel", "Keep open"),
            ("close-confirm", "Stop and close", Some("icons/stop.svg"), None),
            act(|this, w, cx| {
                this.confirm_close = None;
                this.close_now(w, cx);
            }),
            act(|this, w, cx| this.keep_open(w, cx)),
            window,
            cx,
        )
    }

    pub(super) fn stop_dialog(
        &mut self,
        id: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let run = self.store.run(id).cloned();
        let name = run.as_ref().map_or_else(|| id.to_string(), |r| r.name.clone());
        let finished = self
            .store
            .run_data
            .get(id)
            .and_then(|d| d.ready())
            .map(|d| kept_epoch(d.metrics.epochs.last().map(|e| e.epoch), run.as_ref()));
        let rid = id.to_string();
        let waiting =
            run.as_ref().is_some_and(|r| r.status == crate::api::RunStatus::Queued && r.cloud.is_none());
        let never_started = run.as_ref().is_some_and(|r| r.never_started());
        let title = if waiting { format!("Remove {name} from the queue?") } else { format!("Stop {name}?") };
        self.danger_confirm(
            &t,
            "stop-dialog",
            title,
            dialog_body(None).child(dialog_para(&t, stop_text(finished, never_started, waiting))),
            ("stop-cancel", if waiting { "Keep in queue" } else { "Keep training" }),
            (
                "stop-confirm",
                if waiting { "Remove from queue" } else { "Stop run" },
                Some("icons/stop.svg"),
                None,
            ),
            act(move |this, w, cx| {
                this.restore_focus(w);
                if never_started {
                    this.remove_queued(rid.clone(), cx)
                } else {
                    this.stop_run(rid.clone(), cx)
                }
            }),
            act(|this, w, cx| {
                this.confirm_stop = None;
                this.restore_focus(w);
                cx.notify();
            }),
            window,
            cx,
        )
    }

    pub(super) fn delete_dialog(
        &mut self,
        target: &DeleteTarget,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let (title, confirm_label, body) = match target {
            DeleteTarget::Run(id) => {
                let name = self.store.run(id).map_or_else(|| id.clone(), |r| r.name.clone());
                let models = self
                    .store
                    .models
                    .ready()
                    .map_or(0, |m| m.iter().filter(|m| m.run_id.as_deref() == Some(id)).count());
                let text_body = match models {
                    0 => {
                        "Deletes its folder: metrics, log and checkpoints. This can't be undone.".to_string()
                    }
                    n => format!(
                        "Deletes its folder: metrics, log and checkpoints, and its {} with them. This can't be undone.",
                        plural(n, "model")
                    ),
                };
                (format!("Delete {name}?"), "Delete run", dialog_para(&t, text_body).into_any_element())
            }
            DeleteTarget::Dataset(id) => {
                let body = self.remove_dataset_body(id, window, cx);
                let confirm = if self.delete_files && self.dataset_files_deletable(id) {
                    "Remove and delete files"
                } else {
                    "Remove from FOLO"
                };
                (format!("Remove {} from FOLO?", self.store.dataset_name(id)), confirm, body)
            }
        };
        self.danger_confirm(
            &t,
            "delete-dialog",
            title,
            dialog_body(None).child(body),
            ("del-cancel", "Cancel"),
            ("del-confirm", confirm_label, Some("icons/trash-2.svg"), None),
            act(|this, w, cx| {
                this.restore_focus(w);
                this.delete_confirmed(cx)
            }),
            act(|this, w, cx| {
                this.confirm_delete = None;
                this.restore_focus(w);
                cx.notify();
            }),
            window,
            cx,
        )
    }

    /// Whether a dataset's folder can go with it: generated by the server and no run is active.
    pub(crate) fn dataset_files_deletable(&self, id: &str) -> bool {
        let (Some(d), Some(runs)) = (self.store.dataset_summary(id), self.store.runs.ready()) else {
            return false;
        };
        self.store.written_by_server(d) && !runs.iter().any(|r| r.status.is_active())
    }

    fn remove_dataset_body(&mut self, id: &str, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let (ds, name, deletable) = (
            self.store.dataset_summary(id).cloned(),
            self.store.dataset_name(id),
            self.dataset_files_deletable(id),
        );
        let files = self.delete_files && deletable;
        let used: Vec<(String, bool)> = self
            .store
            .runs
            .ready()
            .into_iter()
            .flatten()
            .filter(|r| r.config.dataset_id == id)
            .map(|r| (r.name.clone(), r.status.is_active()))
            .collect();
        let lead = match (&ds, files) {
            (Some(_), true) => format!("{name} will be unregistered, and its folder deleted:"),
            (Some(_), false) => {
                format!("{name} will be unregistered. The files in this folder stay on disk:")
            }
            (None, _) => format!("{name} will be unregistered. Its files stay on disk."),
        };
        let impact = match used.len() {
            0 => None,
            1 => Some("1 run trained on it. It keeps its metrics and models, but its sample images will not show until the folder is registered again.".to_string()),
            n => Some(format!("{n} runs trained on it. They keep their metrics and models, but their sample images will not show until the folder is registered again.")),
        };
        let active: Vec<&str> = used.iter().filter(|(_, a)| *a).map(|(n, _)| n.as_str()).collect();
        let active = match active.as_slice() {
            [] => None,
            [one] => Some(format!("{one} is training or queued on it now: it carries on.")),
            many => Some(format!("{} runs are training or queued on it now: they carry on.", many.len())),
        };
        let path =
            ds.as_ref().map(|ds| path_text(window, ty::SM, t.text_primary, &display_path(&ds.path), 400.));
        let images = ds.as_ref().map_or_else(
            || "generated images".to_string(),
            |d| counted(d.splits.train + d.splits.val + d.splits.test, "generated image", "generated images"),
        );
        let switch_row = deletable.then(|| {
            let toggle = act(|this, _, cx| {
                this.delete_files = !this.delete_files;
                cx.notify();
            });
            let switch = self.switch("del-files", files, window, cx, toggle);
            hstack(16.)
                .mt(px(4.))
                .justify_between()
                .child(
                    vstack(2.)
                        .id("del-files-label")
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.delete_files = !this.delete_files;
                            cx.notify();
                        }))
                        .flex_1()
                        .min_w_0()
                        .child(
                            text(ty::BASE, t.text_primary)
                                .font_weight(FontWeight::MEDIUM)
                                .child(format!("Also delete the {images}")),
                        )
                        .child(help_wrap(&t, "FOLO made them in its own data folder. This can't be undone.")),
                )
                .child(switch)
        });
        vstack(8.)
            .child(dialog_para(&t, lead))
            .children(path)
            .when_some(impact, |d, s| d.child(dialog_para(&t, s)))
            .children(switch_row)
            .when_some(active, |d, s| d.child(dialog_para(&t, s)))
            .into_any_element()
    }

    /// Split the public login example out of provider help. Leave unfamiliar text inline.
    fn colab_example<'a>(provider: &str, field: &str, help: &'a str) -> Option<(String, &'a str)> {
        if provider != "colab" || field != "credentials_key" {
            return None;
        }
        let (before, rest) = help.split_once("(`")?;
        let (command, after) = rest.split_once("`)")?;
        (command.starts_with("gcloud auth application-default login ")
            && command.bytes().all(|b| b.is_ascii_alphanumeric() || b" .-_:,=/".contains(&b)))
        .then(|| (format!("{}{after}", before.trim_end()), command))
    }

    fn colab_setup(&self, command: &str, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let expanded = self.cloud.connect.as_ref().is_some_and(|form| form.show_command);
        let toggle = self.button(
            "cc-show-command",
            if expanded { "Hide command" } else { "Show command" },
            Btn::Secondary,
            Some(if expanded { "icons/chevron-down.svg" } else { "icons/chevron-right.svg" }),
            window,
            cx,
            act(|this, _, cx| {
                if let Some(form) = this.cloud.connect.as_mut() {
                    form.show_command = !form.show_command;
                    cx.notify();
                }
            }),
        );
        let line = command.to_owned();
        let copy = self.button(
            "cc-copy-command",
            "Copy command",
            Btn::Secondary,
            Some("icons/copy.svg"),
            window,
            cx,
            act(move |this, _, cx| {
                cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(line.clone()));
                this.toast(Tone::Neutral, "Setup command copied", None, cx);
            }),
        );
        vstack(8.)
            .p(px(8.))
            .bg(t.bg_inset)
            .rounded(px(radius::MD))
            .child(
                hstack(8.)
                    .justify_between()
                    .child(field_label(&t, "Colab setup"))
                    .child(hstack(8.).child(toggle).child(copy)),
            )
            .when(expanded, |d| {
                // Wrap the preview at scope boundaries. Copy the original single line.
                let display = command.replace(" --scopes=", "\n--scopes=").replace(",https:", ",\n  https:");
                d.child(
                    text(ty::SM, t.text_primary)
                        .font_family(crate::theme::MONO)
                        .whitespace_normal()
                        .child(display),
                )
            })
            .into_any_element()
    }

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
        let input_box = |this: &Self, input, index, bad, mono, cx: &mut Context<Self>| {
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
                let control =
                    input_box(self, input, i, err.is_some(), field.secret || field.key.ends_with("url"), cx);
                let help = field.help.as_deref().unwrap_or_default();
                let setup = Self::colab_example(&p.id, &field.key, help);
                let help = setup.as_ref().map_or(help, |(text, _)| text.as_str());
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
                    .when_some(err, |d, e| d.child(danger_wrap(&t, e)))
                    .when(field.help.is_some() || docs.is_some(), |d| {
                        d.child(
                            div()
                                .flex()
                                .items_start()
                                .justify_between()
                                .gap(px(12.))
                                .child(rich(&t, ty::SM, t.text_tertiary, help).text_left().flex_1().min_w_0())
                                .children(docs),
                        )
                    })
                    .when_some(setup, |d, (_, command)| d.child(self.colab_setup(command, window, cx)))
                    .into_any_element()
            })
            .collect();
        let name_box = input_box(self, name, last, false, false, cx);
        let dialog_err = match &error {
            Some(crate::cloud::ConnectError::Dialog(e)) => Some(e.clone()),
            _ => None,
        };
        let body = dialog_body(Some(if window.viewport_size().height < px(760.) { 12. } else { 16. }))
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
            624.,
            "Connect a cloud",
            Some("FOLO checks these with the provider, then keeps them on the server.".into()),
            body,
            dialog_ok_footer(&t, cancel, go),
            window,
            cx,
            close,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn cloud_confirm_dialog(
        &self,
        t: &crate::theme::Theme,
        id: &'static str,
        title: impl Into<SharedString>,
        para: impl IntoElement,
        error: Option<crate::api::ApiError>,
        cancel: (&str, &'static str),
        confirm: (&str, &'static str, Option<&'static str>, Option<&'static str>),
        on_confirm: crate::app::Action,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let body = dialog_body(Some(12.))
            .child(para)
            .when_some(error, |d, e| d.child(error_note(t, e.message, e.hint)));
        self.danger_confirm(
            t,
            id,
            title,
            body,
            cancel,
            confirm,
            on_confirm,
            act(|this, w, cx| this.close_confirm(w, cx)),
            window,
            cx,
        )
    }

    pub(super) fn disconnect_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let Some(c) = self.cloud.disconnect.as_ref() else { return div().into_any_element() };
        let (busy, error, conn) = (c.busy, c.error.clone(), self.connection(&c.id).cloned());
        let name = conn.as_ref().map_or_else(|| c.id.clone(), |c| c.name.clone());
        let secret = conn
            .as_ref()
            .and_then(|c| self.cloud.providers.ready()?.iter().find(|p| p.id == c.provider))
            .and_then(|p| p.fields.iter().find(|f| f.secret))
            .map_or_else(|| "credentials".to_string(), |f| crate::cloud::in_sentence(&f.label));
        let para = text(ty::BASE, t.text_secondary)
            .whitespace_normal()
            .child(format!("FOLO forgets the {secret}. Runs and models stay."));
        self.cloud_confirm_dialog(
            &t,
            "cloud-disconnect",
            format!("Disconnect {name}?"),
            para,
            error,
            ("cd-cancel", "Cancel"),
            (
                "cd-confirm",
                if busy { "Disconnecting…" } else { "Disconnect" },
                None,
                busy.then_some("Asking the server…"),
            ),
            act(|this, _, cx| this.disconnect(cx)),
            window,
            cx,
        )
    }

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
        self.cloud_confirm_dialog(
            &t,
            "cloud-terminate",
            "Terminate this instance?",
            rich(&t, ty::BASE, t.text_secondary, &sentence).text_left(),
            error,
            ("ct-cancel", "Cancel"),
            (
                "ct-confirm",
                if busy { "Terminating…" } else { "Terminate" },
                Some("icons/stop.svg"),
                busy.then_some("Asking the provider…"),
            ),
            act(|this, _, cx| this.terminate(cx)),
            window,
            cx,
        )
    }

    pub(super) fn synth_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let f = self.synth.as_ref().unwrap();
        let (name, images, imgsz, classes, submitting, error) =
            (f.name.clone(), f.images.clone(), f.imgsz, f.classes, f.submitting, f.error.clone());
        let (name_err, images_err) = crate::app::synth_errors(&name.read(cx).text(), &images.read(cx).text());
        let input_box = |this: &Self, input, bad, w: f32, cx: &mut Context<Self>| {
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
        let (name_box, images_box) = (
            input_box(self, name, name_err.is_some(), 200., cx),
            input_box(self, images, images_err.is_some(), 120., cx),
        );
        let size_labels: Vec<String> = crate::app::SYNTH_IMGSZ.iter().map(|s| format!("{s} px")).collect();
        let size_refs: Vec<&str> = size_labels.iter().map(String::as_str).collect();
        let size_seg = self.segmented(
            "syn-size",
            &size_refs,
            imgsz,
            window,
            cx,
            Rc::new(|this, i, _, _| _ = this.synth.as_mut().map(|f| f.imgsz = i)),
        );
        let class_seg = self.segmented(
            "syn-classes",
            &["3 shapes", "5 shapes", "8 shapes"],
            classes,
            window,
            cx,
            Rc::new(|this, i, _, _| _ = this.synth.as_mut().map(|f| f.classes = i)),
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
            dialog_ok_footer(&t, cancel, go),
            window,
            cx,
            close,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Backend, RunStatus};

    #[test]
    fn colab_setup_copies_only_the_public_command_and_keeps_form_focus() {
        use crate::app::{Route, test_helpers::AppHarness};
        let mut h = AppHarness::open_keys(960., 620., crate::theme::Mode::Dark);
        h.nav(Route::Settings);
        h.activate_settle("cloud-connect");
        assert!(!h.is_mounted("cc-copy-command"));
        let command = h.drive_settle(|t, _, cx| {
            let providers = t.cloud.providers.ready().unwrap();
            let index = providers.iter().position(|p| p.id == "colab").unwrap();
            let command =
                providers[index].fields[0].help.as_deref().unwrap().split('`').nth(1).unwrap().to_owned();
            t.set_connect_provider(index, cx);
            t.set_text(&t.cloud.connect.as_ref().unwrap().fields[0], "test-only input", cx);
            command
        });
        h.focus("cc-docs");
        h.press_settle("tab");
        assert!(h.is_focused("cc-show-command"));
        for expanded in [true, false] {
            h.press_settle("enter");
            assert!(h.is_focused("cc-show-command"));
            assert_eq!(h.read(|t| t.cloud.connect.as_ref().unwrap().show_command), expanded);
        }
        h.press_settle("tab");
        assert!(h.is_focused("cc-copy-command"));
        h.press_settle("enter");
        assert_eq!(h.clipboard(), command);
        assert!(command.contains("--scopes=") && command.ends_with("/colaboratory"));
        assert!(h.is_focused("cc-copy-command"));
        assert!(h.read(|t| !t.cloud.connect.as_ref().unwrap().submitting));
    }

    #[test]
    fn confirm_dialog_closing_stops_and_stop_text_logic() {
        let api = crate::api::mock::MockBackend::with_cloud_runs(4200, true);
        let runs = api.runs().unwrap();
        let stops = closing_stops(&runs);
        let active: Vec<&Run> = runs.iter().filter(|r| r.cloud.is_none() && r.status.is_active()).collect();
        assert!(!active.is_empty() && stops.len() == active.len(), "{stops:?}");
        assert!(runs.iter().any(|r| r.cloud.is_some() && r.status.is_active()));
        assert!(stops.iter().all(|n| runs.iter().any(|r| &r.name == n && r.cloud.is_none())));
        assert!(!stops.iter().any(|n| runs.iter().any(|r| &r.name == n && r.status == RunStatus::Completed)));
        assert!(what_stops(&stops[..1]).starts_with(&format!("{} is training", stops[0])));
        assert!(what_stops(&["a".into(), "b".into()]).starts_with("2 runs are training"));
        assert!(what_stops(&[]).starts_with("FOLO Desktop couldn't check"));

        assert_eq!(
            stop_text(Some(None), false, false),
            "Stops after the current batch. No epoch has finished yet: unless one finishes first, nothing is saved."
        );
        assert!(stop_text(Some(Some(3)), false, false).contains("keeps the epoch 3 checkpoint"));

        let api = crate::api::mock::MockBackend::new(4200, true);
        let run = api.run("run_a19f").unwrap();
        let spe = run.steps_per_epoch;
        let at = |epoch: u32, step: u64| Run { epoch, step, ..run.clone() };
        assert_eq!(kept_epoch(Some(16), Some(&at(17, 16 * spe + 3))), Some(16));
        assert_eq!(kept_epoch(Some(16), Some(&at(17, 17 * spe))), Some(17));
        assert_eq!(kept_epoch(Some(17), Some(&at(17, 17 * spe))), Some(17));
        assert_eq!(kept_epoch(None, Some(&at(1, 2))), None);
    }
}
