//! Server mutations: generate/register datasets, resume/reorder/stop/delete runs, and export models.

use folo_ui::{Context, Focusable, Window};

use crate::api::*;
use crate::ui::*;

use super::forms::{SYNTH_CLASSES, SYNTH_IMGSZ, SynthForm, parse_images};
use super::lists::List;
use super::{DeleteTarget, FoloApp, Route, ServerMode, act, text_input};

impl FoloApp {
    fn run_mut(&mut self, id: &str) -> Option<&mut Run> {
        self.store.runs.ready_mut()?.iter_mut().find(|r| r.id == id)
    }

    /// Opens the Generate synthetic dataset dialog (or explains why it needs `folo serve`).
    pub fn open_synth(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.server_mode == ServerMode::Mock {
            return self.toast(
                Tone::Info,
                "Synthetic datasets need folo serve",
                Some("Run `folo dataset synth`, or connect to folo serve in Settings.".into()),
                cx,
            );
        }
        self.remember_focus(window, cx);
        let taken: Vec<String> = self
            .store
            .datasets
            .ready()
            .map(|d| d.iter().map(|d| d.name.clone()).collect())
            .unwrap_or_default();
        let default_name = (1..)
            .map(|n| if n == 1 { "shapes".to_string() } else { format!("shapes-{n}") })
            .find(|n| !taken.contains(n))
            .unwrap_or_default();
        let name = text_input("shapes", default_name, cx);
        let images = text_input("1000", "1000", cx);
        window.focus(&name.read(cx).focus_handle(cx));
        self.synth_seq += 1;
        self.synth = Some(SynthForm {
            id: self.synth_seq,
            name,
            images,
            imgsz: 1,
            classes: 0,
            submitting: false,
            sent_name: String::new(),
            error: None,
        });
        cx.notify();
    }

    pub fn close_synth(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(f) = self.synth.take().filter(|f| f.submitting) {
            self.toast(
                Tone::Info,
                format!("Generating {} in the background", f.sent_name),
                Some("It's added to Datasets when it's ready.".into()),
                cx,
            );
        }
        self.restore_focus(window);
        cx.notify();
    }

    pub fn submit_synth(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        let Some(f) = self.synth.as_mut() else { return };
        if f.submitting {
            return;
        }
        let name = f.name.read(cx).text().trim().to_string();
        let (Some(images), false) = (parse_images(&f.images.read(cx).text()), name.is_empty()) else {
            return;
        };
        f.submitting = true;
        f.sent_name = name.clone();
        f.error = None;
        let form = f.id;
        let req = SyntheticDataset {
            name,
            images,
            classes: SYNTH_CLASSES[f.classes].iter().map(|s| s.to_string()).collect(),
            imgsz: SYNTH_IMGSZ[f.imgsz],
            seed: 0,
        };
        cx.notify();
        self.fetch(
            cx,
            move |api| api.synth_dataset(&req),
            move |this, r, cx| {
                let mine = this.synth.as_ref().is_some_and(|f| f.id == form);
                match r {
                    Ok(ds) => {
                        if mine {
                            this.synth = None;
                            this.restore_pending = true;
                        }
                        this.dataset_added(ds, "Generated", cx);
                    }
                    Err(e) if mine => {
                        if let Some(f) = this.synth.as_mut() {
                            f.submitting = false;
                            f.error = Some(e);
                        }
                    }
                    Err(e) => this.toast_api_err(e, cx),
                }
            },
        );
    }

    /// Prompts for a local dataset folder and registers it with `folo serve`.
    pub fn add_dataset_folder(&mut self, cx: &mut Context<Self>) {
        if self.server_mode == ServerMode::Mock {
            return self.toast(
                Tone::Info,
                "Registering folders needs folo serve",
                Some("The built-in demo has a fixed set of datasets.".into()),
                cx,
            );
        }
        let rx = cx.prompt_for_paths(folo_ui::PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Add dataset".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Some(p) = picked(&this, rx.await, cx) {
                this.update(cx, |this, cx| {
                    let path = p.to_string_lossy().to_string();
                    let folder = p.file_name().map_or(path.clone(), |n| n.to_string_lossy().to_string());
                    this.toast(
                        Tone::Info,
                        format!("Indexing {folder}"),
                        Some("Reading every image header…".into()),
                        cx,
                    );
                    let req = RegisterDataset { name: None, path, format: Default::default() };
                    this.fetch(
                        cx,
                        move |api| api.register_dataset(&req),
                        |this, r, cx| match r {
                            Ok(ds) => this.dataset_added(ds, "Added", cx),
                            Err(e) => this.toast_api_err(e, cx),
                        },
                    );
                })
                .ok();
            }
        })
        .detach();
    }

    pub(super) fn dataset_added(&mut self, ds: Dataset, verb: &str, cx: &mut Context<Self>) {
        let (id, name) = (ds.id.clone(), ds.name.clone());
        self.deleted.remove(&id);
        let body = format!("{} · {}", counted(ds.splits.total(), "image", "images"), ds.classes.join(", "));
        let existed = self.store.datasets.ready().map(|l| l.iter().any(|d| d.id == ds.id));
        let unusable = ds.splits.total() == 0;
        if let Some(list) = self.store.datasets.ready_mut() {
            upsert_dataset(list, ds);
        }
        self.changed_here(List::Datasets, cx);
        let (tone, title, body) = match existed {
            _ if unusable => (
                Tone::Warning,
                format!("{name} has no usable images"),
                "FOLO added it but can't read any of its images with their labels. Its page says what's wrong."
                    .to_string(),
            ),
            Some(true) => (Tone::Info, format!("{name} is already added"), body),
            Some(false) => (Tone::Accent, format!("{verb} {name}"), body),
            None => (Tone::Accent, format!("{name} is ready"), body),
        };
        self.toast_with(
            tone,
            title,
            Some(body.into()),
            Some(("Open".into(), act(move |this, w, cx| this.navigate(Route::Dataset(id.clone()), w, cx)))),
            cx,
        );
    }

    /// Resumes a stopped or failed run from its last checkpoint.
    pub fn resume_run(&mut self, id: String, cx: &mut Context<Self>) {
        let again = self.store.run(&id).is_some_and(|r| !r.can_continue());
        self.fetch(
            cx,
            move |api| api.resume_run(&id),
            move |this, r, cx| match r {
                Ok(run) => {
                    let (rid, name) = (run.id.clone(), run.name.clone());
                    if let Some(slot) = this.run_mut(&rid) {
                        *slot = run;
                    }
                    this.changed_here(List::Runs, cx);
                    this.reset_run_stream(&rid);
                    this.store.reset_for_resume(&rid);
                    for what in ["metrics", "logs", "samples"] {
                        this.history_ticket(&rid, what);
                    }
                    this.resubscribe(rid, cx);
                    let (title, body) = if again {
                        (format!("Starting {name} again"), "No epoch had finished, so it starts over.")
                    } else {
                        (
                            format!("Resuming {name}"),
                            "From its last finished epoch, with the optimizer state.",
                        )
                    };
                    this.toast(Tone::Accent, title, Some(body.into()), cx);
                }
                Err(e) => this.toast_api_err(e, cx),
            },
        );
    }

    /// Moves a queued run in the training queue (`queue_control`).
    pub fn move_queued(&mut self, id: String, action: QueueAction, cx: &mut Context<Self>) {
        let req = QueueRequest { action: Some(action), position: None };
        self.fetch(
            cx,
            move |api| api.queue_run(&id, req),
            move |this, r, cx| match r {
                Ok(run) => {
                    let (name, started) = (run.name.clone(), run.status != RunStatus::Queued);
                    if let Some(slot) = this.run_mut(&run.id.clone()) {
                        *slot = run;
                    }
                    this.changed_here(List::Runs, cx);
                    let title =
                        if started { format!("Started {name}") } else { format!("{name} starts next") };
                    this.toast(Tone::Neutral, title, None, cx);
                }
                Err(e) => {
                    let msg = if e.code == "run_not_queued" {
                        "It has already left the queue."
                    } else {
                        &e.message
                    };
                    this.toast(Tone::Danger, "Couldn't move the run", Some(msg.to_string().into()), cx);
                }
            },
        );
    }

    /// Executes the confirmed deletion of a run or dataset.
    pub fn delete_confirmed(&mut self, cx: &mut Context<Self>) {
        let Some(target) = self.confirm_delete.take() else { return };
        let name = match &target {
            DeleteTarget::Run(id) => self.store.run(id).map_or(id.clone(), |r| r.name.clone()),
            DeleteTarget::Dataset(id) => {
                self.store.dataset_summary(id).map_or(id.clone(), |d| d.name.clone())
            }
        };
        let files = matches!(&target, DeleteTarget::Dataset(id) if self.delete_files && self.dataset_files_deletable(id));
        let images = match &target {
            DeleteTarget::Dataset(id) => self
                .store
                .dataset_summary(id)
                .map(|d| counted(d.splits.total(), "generated image", "generated images")),
            DeleteTarget::Run(_) => None,
        };
        let call = target.clone();
        self.fetch(
            cx,
            move |api| match &call {
                DeleteTarget::Run(id) => api.delete_run(id),
                DeleteTarget::Dataset(id) => api.delete_dataset(id, files),
            },
            move |this, r, cx| match r {
                Ok(()) => match &target {
                    DeleteTarget::Run(id) => {
                        this.forget_run(id, cx);
                        this.toast(Tone::Info, format!("Deleted {name}"), None, cx);
                    }
                    DeleteTarget::Dataset(id) => {
                        this.forget_dataset(id, cx);
                        let body = if files {
                            format!("{name} and its {} were deleted.", images.as_deref().unwrap_or("files"))
                        } else {
                            format!("{name} is no longer registered. Files on disk were not touched.")
                        };
                        this.toast(Tone::Info, "Dataset removed", Some(body.into()), cx);
                    }
                },
                Err(e) => {
                    let verb = if matches!(target, DeleteTarget::Run(_)) { "delete" } else { "remove" };
                    this.toast(
                        Tone::Danger,
                        format!("Couldn't {verb} {name}"),
                        Some(removal_refused(&e, files).into()),
                        cx,
                    )
                }
            },
        );
        cx.notify();
    }

    fn forget_run(&mut self, id: &str, cx: &mut Context<Self>) {
        if let Some(r) = self.store.run(id) {
            self.deleted.insert(id.to_string(), r.name.clone());
        }
        if let Some(runs) = self.store.runs.ready_mut() {
            runs.retain(|r| r.id != id);
        }
        self.run_compare.ids.retain(|r| r != id);
        if self.run_compare.pinned_run.as_deref() == Some(id) {
            self.run_compare.pinned_run = None;
        }
        self.changed_here(List::Runs, cx);
        self.purge_run_cache(id);
        let made: Vec<String> = self
            .store
            .models
            .ready()
            .into_iter()
            .flatten()
            .filter(|m| m.run_id.as_deref() == Some(id))
            .map(|m| {
                self.deleted.insert(m.id.clone(), m.name.clone());
                m.id.clone()
            })
            .collect();
        if self.play_model_made_by(id, &made) {
            let name = self.play_model.as_ref().and_then(|m| self.deleted.get(m)).cloned();
            self.drop_play_model(name);
        }
        if self.play_model_b_made_by(id, &made) {
            let name = self.play_compare.model_b.as_ref().and_then(|m| self.deleted.get(m)).cloned();
            self.drop_play_model_b(name);
        }
        if let Some(models) = self.store.models.ready_mut() {
            models.retain(|m| !made.contains(&m.id));
        }
        self.reconcile_play_model(cx);
        self.changed_here(List::Models, cx);
        self.close_menus();
        self.leave_deleted();
    }

    fn leave_deleted(&mut self) {
        if let Some((_, list)) = super::navigation::deleted_route(&self.deleted, &self.route) {
            self.route_pending = Some(list);
        }
    }

    fn forget_dataset(&mut self, id: &str, cx: &mut Context<Self>) {
        if let Some(d) = self.store.dataset_summary(id) {
            self.deleted.insert(id.to_string(), d.name.clone());
        }
        self.purge_dataset_cache(id, cx);
        if let Some(list) = self.store.datasets.ready_mut() {
            list.retain(|d| d.id != id);
        }
        self.changed_here(List::Datasets, cx);
        self.close_menus();
        self.leave_deleted();
    }

    /// Removes a queued run that has not started yet.
    pub fn remove_queued(&mut self, id: String, cx: &mut Context<Self>) {
        self.confirm_stop = None;
        let name = self.store.run(&id).map_or(id.clone(), |r| r.name.clone());
        let rid = id.clone();
        self.fetch(
            cx,
            move |api| api.delete_run(&rid),
            move |this, r, cx| match r {
                Ok(()) => {
                    this.forget_run(&id, cx);
                    this.toast(
                        Tone::Neutral,
                        format!("Removed {name} from the queue"),
                        Some("It hadn't started, so nothing was lost.".into()),
                        cx,
                    );
                }
                Err(e) => {
                    this.toast(Tone::Danger, format!("Couldn't remove {name}"), Some(e.message.into()), cx)
                }
            },
        );
        cx.notify();
    }

    pub fn stop_run(&mut self, id: String, cx: &mut Context<Self>) {
        self.confirm_stop = None;
        let rid = id.clone();
        let prev = self.run_mut(&id).map(|r| std::mem::replace(&mut r.status, RunStatus::Stopping));
        self.list_tickets.changed(List::Runs);
        self.fetch(
            cx,
            move |api| api.stop_run(&rid),
            move |this, r, cx| match r {
                Ok(run) => {
                    if let Some(slot) =
                        this.run_mut(&run.id.clone()).filter(|r| r.status == RunStatus::Stopping)
                    {
                        *slot = run.clone();
                    }
                    this.changed_here(List::Runs, cx);
                    let shown = this.store.run(&run.id).cloned().unwrap_or(run);
                    let dequeued = prev == Some(RunStatus::Queued) && shown.cloud.is_none();
                    if let Some((title, body)) = stop_toast(&shown, dequeued) {
                        this.toast(Tone::Neutral, title, body.map(Into::into), cx);
                    }
                }
                Err(e) => {
                    if let Some(prev) = prev
                        && let Some(r) = this.run_mut(&id).filter(|r| r.status == RunStatus::Stopping)
                    {
                        r.status = prev;
                    }
                    this.toast(Tone::Danger, "Could not stop the run", Some(e.message.into()), cx);
                }
            },
        );
        cx.notify();
    }

    pub fn export_model(&mut self, id: String, format: &'static str, cx: &mut Context<Self>) {
        self.export_model_with_options(id, ModelExportOptions::plain(format), cx);
    }

    pub fn export_model_with_options(
        &mut self,
        id: String,
        opts: ModelExportOptions,
        cx: &mut Context<Self>,
    ) {
        self.export_open = false;
        let format = opts.format;
        if self.hold_loading || !self.exporting.insert((id.clone(), format)) {
            return cx.notify();
        }
        cx.notify();
        let req_id = id.clone();
        self.fetch(
            cx,
            move |api| {
                let res = api.export_model_with_options(&req_id, opts)?;
                let local_file = !api.is_remote() && std::path::Path::new(&res.path).exists();
                let download_url =
                    (!local_file).then(|| api.export_download_url_with_options(&req_id, opts)).flatten();
                Ok((res, local_file, download_url))
            },
            move |this, r, cx| {
                this.exporting.remove(&(id, format));
                match r {
                    Ok((res, local_file, download_url)) => {
                        let (v, u) = bytes(res.bytes);
                        let shown_path = if local_file { display_path(&res.path) } else { res.path.clone() };
                        let action = if local_file {
                            let path = res.path;
                            Some((
                                "Show in folder".into(),
                                act(move |_, _, cx| cx.reveal_path(std::path::Path::new(&path))),
                            ))
                        } else {
                            download_url
                                .map(|url| ("Download".into(), act(move |_, _, cx| cx.open_url(&url))))
                        };
                        this.toast_with(
                            Tone::Success,
                            "Export complete",
                            Some(format!("{shown_path} · {v} {u}").into()),
                            action,
                            cx,
                        );
                    }
                    Err(e) => this.toast(Tone::Danger, "Export failed", Some(e.message.into()), cx),
                }
            },
        );
    }
}

pub(super) fn stop_toast(r: &Run, dequeued: bool) -> Option<(String, Option<&'static str>)> {
    let (name, kept) = (&r.name, r.can_continue());
    match r.status {
        RunStatus::Stopping | RunStatus::Stopped if dequeued => Some((
            format!("Removed {name} from the queue"),
            kept.then_some("It keeps what it trained so far."),
        )),
        RunStatus::Stopping => Some((
            format!("Stopping {name}"),
            Some(if kept {
                "Finishing the current batch; the last finished epoch's checkpoint is kept."
            } else {
                "Finishing the current batch. No epoch had finished yet. Unless one finishes before it stops, \
                 nothing is saved."
            }),
        )),
        RunStatus::Stopped => Some((format!("Stopped {name}"), kept.then_some("Last checkpoint kept."))),
        _ => None,
    }
}

pub(super) fn picked_dialog<T>(
    this: &folo_ui::WeakEntity<FoloApp>,
    answer: Result<anyhow::Result<Option<T>>, folo_ui::oneshot::Canceled>,
    err_title: &'static str,
    cx: &mut folo_ui::AsyncApp,
) -> Option<T> {
    match answer {
        Ok(Ok(value)) => value,
        Ok(Err(e)) => {
            this.update(cx, |this, cx| this.toast(Tone::Danger, err_title, Some(e.to_string().into()), cx))
                .ok();
            None
        }
        Err(_) => None,
    }
}

pub(crate) fn picked(
    this: &folo_ui::WeakEntity<FoloApp>,
    answer: Result<anyhow::Result<Option<Vec<std::path::PathBuf>>>, folo_ui::oneshot::Canceled>,
    cx: &mut folo_ui::AsyncApp,
) -> Option<std::path::PathBuf> {
    picked_dialog(this, answer, "The file dialog didn't open", cx)?.into_iter().next()
}

fn upsert_dataset(list: &mut Vec<Dataset>, ds: Dataset) {
    match list.iter_mut().find(|d| d.id == ds.id) {
        Some(slot) => *slot = ds,
        None => list.push(ds),
    }
}

fn removal_refused(e: &ApiError, files: bool) -> String {
    let mut body = e.message.clone();
    let way = if files && matches!(e.code.as_str(), "dataset_in_use" | "invalid_query") {
        Some("To unregister it and keep its files, remove it again with “Also delete” off.".to_string())
    } else {
        e.hint.clone().filter(|h| !h.contains("files=true") && !h.contains("/api/"))
    };
    if let Some(way) = way {
        if !body.ends_with(['.', '!', '?']) {
            body.push('.');
        }
        body.push(' ');
        let mut c = way.chars();
        body.extend(c.next().map(|f| f.to_ascii_uppercase()));
        body.push_str(c.as_str());
    }
    body
}

#[cfg(test)]
mod tests {
    use crate::api::{ApiError, Backend};

    #[test]
    fn a_refused_file_deletion_says_how_to_unregister_alone() {
        let chk = |code, msg, hint: Option<&str>, files| {
            let e = hint.map_or_else(|| ApiError::new(code, msg), |h| ApiError::new(code, msg).with_hint(h));
            super::removal_refused(&e, files)
        };
        let body = chk(
            "dataset_in_use",
            "the files of broken could not be checked, so they may be in that folder",
            Some("fix broken first, or unregister this dataset without files=true"),
            true,
        );
        assert!(
            body.starts_with("the files of broken could not be checked")
                && body.contains("“Also delete” off")
                && !body.contains("files=true")
        );
        for (code, msg, hint, files, want) in [
            (
                "run_active",
                "run a is queued or training",
                Some("wait for it to end, or stop it first"),
                false,
                "run a is queued or training. Wait for it to end, or stop it first",
            ),
            (
                "run_active",
                "run a is queued or training",
                Some("wait for it to end, or stop it first"),
                true,
                "run a is queued or training. Wait for it to end, or stop it first",
            ),
            (
                "run_active",
                "run 'a' is still active",
                Some("stop it first: POST /api/runs/a/stop"),
                false,
                "run 'a' is still active",
            ),
            (
                "server_unreachable",
                "Lost connection to folo serve.",
                None,
                true,
                "Lost connection to folo serve.",
            ),
            (
                "unauthorized",
                "folo serve wants a token",
                Some("enter the server's token in Settings"),
                true,
                "folo serve wants a token. Enter the server's token in Settings",
            ),
        ] {
            assert_eq!(chk(code, msg, hint, files), want);
        }
        assert!(
            !chk("internal", "broken was unregistered, but deleting 'D:/x' failed: denied", None, true)
                .contains("remove it again")
        );
        assert!(
            chk(
                "invalid_query",
                "'D:/photos' is not a folder FOLO wrote into its data dir",
                Some("unregister it without files=true"),
                true,
            )
            .ends_with("with “Also delete” off.")
        );
    }

    #[test]
    fn a_new_dataset_goes_where_the_server_lists_it() {
        let all = crate::api::mock::MockBackend::new(4200, true).datasets().unwrap();
        let mut list = all[..2].to_vec();
        super::upsert_dataset(&mut list, all[2].clone());
        let ids: Vec<&str> = list.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(ids, [&all[0].id, &all[1].id, &all[2].id].map(String::as_str));
        super::upsert_dataset(&mut list, crate::api::Dataset { name: "again".into(), ..all[0].clone() });
        assert_eq!((list.len(), list[0].name.as_str()), (3, "again"));
    }
}
