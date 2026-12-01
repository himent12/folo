//! Confirmation dialogs: close window with active runs, stop/dequeue a run, delete a run or dataset.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement,
    StatefulInteractiveElement, Styled, Window, px,
};

use crate::api::{Run, RunExt};
use crate::app::{DeleteTarget, FoloApp, act};
use crate::theme::{theme, ty};
use crate::ui::*;

use super::{dialog_body, dialog_para, hstack, vstack};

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
        let ds = self.store.dataset_summary(id).cloned();
        let name = self.store.dataset_name(id);
        let deletable = self.dataset_files_deletable(id);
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
            1 => Some(
                "1 run trained on it. It keeps its metrics and models, but its sample images will not show \
                 until the folder is registered again."
                    .to_string(),
            ),
            n => Some(format!(
                "{n} runs trained on it. They keep their metrics and models, but their sample images will not \
                 show until the folder is registered again."
            )),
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
                        .child(
                            text(ty::SM, t.text_tertiary)
                                .whitespace_normal()
                                .child("FOLO made them in its own data folder. This can't be undone."),
                        ),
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Backend, RunStatus};

    #[test]
    fn only_this_machines_active_runs_stop_with_the_apps_server() {
        let api = crate::api::mock::MockBackend::with_cloud_runs(4200, true);
        let runs = api.runs().unwrap();
        let stops = closing_stops(&runs);
        let active: Vec<&Run> = runs.iter().filter(|r| r.cloud.is_none() && r.status.is_active()).collect();
        assert!(!active.is_empty() && stops.len() == active.len(), "{stops:?}");
        assert!(
            runs.iter().any(|r| r.cloud.is_some() && r.status.is_active()),
            "the demo has a cloud run training"
        );
        assert!(stops.iter().all(|n| runs.iter().any(|r| &r.name == n && r.cloud.is_none())));
        assert!(!stops.iter().any(|n| runs.iter().any(|r| &r.name == n && r.status == RunStatus::Completed)));
        assert!(what_stops(&stops[..1]).starts_with(&format!("{} is training", stops[0])));
        assert!(what_stops(&["a".into(), "b".into()]).starts_with("2 runs are training"));
        assert!(what_stops(&[]).starts_with("FOLO Desktop couldn't check"));
    }

    #[test]
    fn a_stop_with_no_finished_epoch_says_nothing_is_saved_only_unless_one_finishes() {
        assert_eq!(
            stop_text(Some(None), false, false),
            "Stops after the current batch. No epoch has finished yet: unless one finishes first, nothing is saved."
        );
        assert!(stop_text(Some(Some(3)), false, false).contains("keeps the epoch 3 checkpoint"));
    }

    #[test]
    fn a_stop_keeps_the_epoch_being_validated() {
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
