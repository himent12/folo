//! The New run dialog's state: opening (fresh, from a run, or kept draft), config, estimate, and submit.

use std::time::Duration;

use folo_ui::{App, Context, Entity, Focusable, Subscription, Window, point, px};

use crate::api::*;
use crate::arch::{ArchFamily, ModelArch};
use crate::input::{InputEvent, TextInput};
use crate::store::*;
use crate::ui::*;

use super::forms::{
    ARCHS, BATCHES, IMGSZ, NewRunForm, OPTIMIZERS, ParsedDevice, again_run_name, auto_close_mosaic,
    batch_index, carry_over, free_model_run_name, parse_device, parse_epochs, parse_lr, run_name_error,
};
use super::{Action, FoloApp, Route, act, set_input, text_input};

fn sub_nr(
    entity: &Entity<TextInput>,
    notify: bool,
    cx: &mut Context<FoloApp>,
    f: impl Fn(&mut NewRunForm, &str, &mut Context<FoloApp>) + 'static,
) -> Subscription {
    cx.subscribe(entity, move |this: &mut FoloApp, _, InputEvent::Changed(s), cx| {
        if let Some(form) = this.new_run.as_mut() {
            f(form, s, cx);
            if notify {
                cx.notify();
            }
        }
    })
}

fn set_form_arch(f: &mut NewRunForm, arch: ModelArch) {
    f.arch_family = arch.family;
    f.arch = ARCHS.iter().position(|a| *a == arch.scale).unwrap_or(f.arch);
}

impl FoloApp {
    fn is_cloud_run(&self, f: &NewRunForm) -> bool {
        self.cloud_on() && f.run_on.is_some()
    }

    fn probe_new_run_sources(&mut self, run_id: Option<&str>, weights: Option<&str>, cx: &mut Context<Self>) {
        if let Some(rid) = run_id {
            self.probe_run_arch(rid, cx);
        }
        if let Some(wid) = weights {
            self.probe_model_arch(wid, cx);
        }
    }
    fn toast_once_with(
        &mut self,
        tone: Tone,
        title: &'static str,
        body: impl Into<folo_ui::SharedString>,
        action: (&'static str, Action),
        cx: &mut Context<Self>,
    ) {
        if !self.toasts.iter().any(|t| &*t.title == title) {
            self.toast_with(tone, title, Some(body.into()), Some((action.0.into(), action.1)), cx);
        }
    }

    /// Draft kept when the dialog closes without starting (none while a submission is pending).
    pub(super) fn keep_draft(&mut self, mut f: NewRunForm) -> Option<NewRunForm> {
        (!f.submitting).then(|| {
            f.error = None;
            f
        })
    }

    pub fn nr_dataset(&self) -> Option<&Dataset> {
        self.store.dataset_summary(&self.new_run.as_ref()?.dataset)
    }

    pub fn nr_dataset_gone(&self) -> bool {
        self.new_run.is_some() && self.store.datasets.ready().is_some() && self.nr_dataset().is_none()
    }

    pub fn nr_gone_name(&self) -> String {
        let Some(id) = self.new_run.as_ref().map(|f| &f.dataset) else { return String::new() };
        self.deleted
            .get(id)
            .cloned()
            .or_else(|| {
                self.store
                    .runs
                    .ready()?
                    .iter()
                    .filter(|r| r.config.dataset_id == *id)
                    .find_map(|r| r.dataset.as_ref())
                    .map(|d| d.name.clone())
            })
            .unwrap_or_else(|| "That dataset".into())
    }

    pub fn close_new_run(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.new_run_draft = self.new_run.take().and_then(|f| self.keep_draft(f));
        self.restore_focus(window);
        cx.notify();
    }

    #[cfg(test)]
    pub fn open_new_run_from(
        &mut self,
        config: &TrainConfig,
        note: Option<String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.open_new_run_from_arch(config, ModelArch::v1(config.arch), note, window, cx);
    }

    /// Opens the New run dialog prefilled from an existing run, resolving its canonical arch.
    pub fn open_new_run_from_run(
        &mut self,
        run: &Run,
        config: &TrainConfig,
        note: Option<String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.open_new_run_from_arch(config, self.store.run_arch(run), note, window, cx);
        if let Some(f) = self.new_run.as_mut() {
            (f.source_run_id, f.arch_touched) = (Some(run.id.clone()), false);
        }
        self.probe_missing_model_archs(cx);
        self.probe_new_run_sources(Some(&run.id), config.weights.as_deref(), cx);
    }

    /// Opens the New run dialog prefilled from a `TrainConfig` and canonical `ModelArch`.
    pub fn open_new_run_from_arch(
        &mut self,
        config: &TrainConfig,
        arch: ModelArch,
        note: Option<String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.open_new_run(Some(&config.dataset_id), window, cx);
        let name =
            again_run_name(&config.name, self.store.runs.ready().map(Vec::as_slice).unwrap_or_default());
        let cloud_on = self.cloud_on();
        if let Some(f) = self.new_run.as_mut() {
            set_form_arch(f, arch);
            f.epochs = config.epochs as f32;
            (f.batch, f.custom_batch) = BATCHES
                .iter()
                .position(|x| *x == config.batch)
                .map_or((batch_index(config.batch), Some(config.batch)), |i| (i, None));
            (f.imgsz, f.custom_imgsz) = IMGSZ
                .iter()
                .position(|x| *x == config.imgsz)
                .map_or((f.imgsz, Some(config.imgsz)), |i| (i, None));
            (f.device, f.custom_device) = match parse_device(&config.device) {
                ParsedDevice::Preset(i) => (i, None),
                ParsedDevice::Gpu(i) => (0, Some(format!("gpu:{i}"))),
                ParsedDevice::Unknown(s) => (0, Some(s)),
            };
            f.prefill_optimizer(config.optimizer);
            f.lr0 = config.lr0;
            let close = if config.augment.close_mosaic > config.epochs {
                capped_close_mosaic(config.augment.close_mosaic, config.epochs)
            } else {
                config.augment.close_mosaic
            };
            for (input, text) in [
                (f.close_input.clone(), close.to_string()),
                (f.epochs_input.clone(), config.epochs.to_string()),
                (f.lr_input.clone(), format!("{}", config.lr0)),
                (f.name.clone(), name),
            ] {
                set_input(&input, text, cx);
            }
            (f.mosaic, f.mixup, f.fliplr, f.scale) =
                (config.augment.mosaic, config.augment.mixup, config.augment.fliplr, config.augment.scale);
            (f.close_mosaic, f.close_invalid, f.close_auto) =
                (close as f32, false, close == auto_close_mosaic(config.epochs));
            (f.amp, f.e2e) = (config.amp, config.head == Head::O2o);
            (f.note, f.weights, f.base, f.name_suggested) =
                (note, config.weights.clone(), Some(config.clone()), None);
            if let Some(c) = config.compute.as_ref().filter(|_| cloud_on) {
                f.swarm_size = c.swarm_size;
                (f.run_on, f.want_offer, f.max_hours, f.hours_edited) =
                    (Some(c.connection_id.clone()), Some(c.offer_id.clone()), c.max_hours, true);
                set_input(&f.hours_input.clone(), hours_value(c.max_hours), cx);
            }
        }
        self.sync_compute(cx);
        cx.notify();
    }

    pub fn open_new_run(&mut self, dataset: Option<&str>, window: &mut Window, cx: &mut Context<Self>) {
        if self.store.datasets.ready().is_none_or(|d| d.is_empty()) {
            if let Some(err) = self.store.datasets.error().cloned() {
                self.toast_once_with(
                    Tone::Danger,
                    "Datasets didn't load",
                    err.message,
                    (
                        "Retry",
                        act(|this, _, cx| {
                            if this.store.runs.error().is_some() {
                                this.retry_all(cx);
                                this.ensure_core(cx);
                            } else {
                                this.retry_datasets(cx);
                            }
                        }),
                    ),
                    cx,
                );
            } else if self.store.datasets.ready().is_some() {
                self.toast_once_with(
                    Tone::Info,
                    "Add a dataset first",
                    "Training needs a dataset: add a YOLO or COCO folder, or generate a synthetic one.",
                    (
                        "Add dataset",
                        act(|this, w, cx| {
                            this.navigate(Route::Datasets, w, cx);
                            this.add_dataset_folder(w, cx);
                        }),
                    ),
                    cx,
                );
            }
            return;
        }
        if self.new_run.is_none() {
            self.remember_focus(window, cx);
        }
        if let Some(draft) = self.new_run_draft.take()
            && self.new_run.is_none()
            && dataset.is_none()
            && self.store.dataset_summary(&draft.dataset).is_some()
        {
            let fh = draft.name.read(cx).focus_handle(cx);
            let (draft_run, draft_weights) = (draft.source_run_id.clone(), draft.weights.clone());
            self.new_run = Some(draft);
            self.sync_new_run_arch_after_probe(cx);
            self.probe_new_run_sources(draft_run.as_deref(), draft_weights.as_deref(), cx);
            self.nr_recheck_dataset(cx);
            window.focus(&fh);
            return cx.notify();
        }
        let list = self.store.datasets.ready().map(Vec::as_slice).unwrap_or_default();
        let (ds_id, ds_name) = match dataset {
            Some(id) => list.iter().find(|d| d.id == id).map_or_else(
                || (id.to_string(), self.deleted.get(id).cloned().unwrap_or_else(|| "run".into())),
                |ds| (ds.id.clone(), ds.name.clone()),
            ),
            None => match list.first() {
                Some(ds) => (ds.id.clone(), ds.name.clone()),
                None => return,
            },
        };
        let (mut arch_family, arch, imgsz, epochs) =
            self.new_run_last.unwrap_or((ArchFamily::Folo, 1, 2, 100.0));
        if self.store.system.ready().is_some() && !self.store.supports_folo2() {
            arch_family = ArchFamily::Folo;
        }
        let suggested = free_model_run_name(
            &ds_name,
            ModelArch::new(arch_family, ARCHS[arch]),
            self.store.runs.ready().map(Vec::as_slice).unwrap_or_default(),
        );
        let name = text_input("run name", suggested.clone(), cx);
        let fh = name.read(cx).focus_handle(cx);
        let close = auto_close_mosaic(epochs.round() as u32);
        let epochs_input = text_input("100", format!("{epochs:.0}"), cx);
        let lr_input = text_input("0.01", "0.010", cx);
        let close_input = text_input("10", close.to_string(), cx);
        let hours_input = text_input("12", hours_value(folo_api::DEFAULT_MAX_HOURS), cx);
        let subs = vec![
            sub_nr(&name, false, cx, |f, s, _| {
                if f.name_suggested.as_deref().is_some_and(|n| n != s) {
                    f.name_suggested = None;
                }
            }),
            sub_nr(&hours_input, true, cx, |f, s, _| {
                match crate::cloud::parse_hours(s) {
                    Some(v) => {
                        if hours_value(v) != hours_value(f.max_hours) {
                            f.hours_edited = true;
                        }
                        (f.max_hours, f.hours_invalid) = (v, false);
                    }
                    None => f.hours_invalid = true,
                }
                f.compute_error.take_if(|(c, _)| *c == crate::cloud::ComputeField::StopAfter);
            }),
            sub_nr(&close_input, true, cx, |f, s, _| {
                if s.trim() != format!("{:.0}", f.close_mosaic) {
                    f.close_auto = false;
                }
                f.check_close(s);
            }),
            sub_nr(&epochs_input, true, cx, |f, s, cx| {
                match parse_epochs(s) {
                    Some(v) => (f.epochs, f.epochs_invalid) = (v as f32, false),
                    None => f.epochs_invalid = true,
                }
                if let Some(v) = f.follow_epochs() {
                    set_input(&f.close_input.clone(), v, cx);
                } else if !f.close_auto {
                    let close = f.close_input.read(cx).text();
                    f.check_close(&close);
                }
            }),
            sub_nr(&lr_input, true, cx, |f, s, _| match parse_lr(s) {
                Some(v) => (f.lr0, f.lr_invalid) = (v, false),
                None => (f.lr_invalid, f.advanced) = (true, true),
            }),
        ];
        self.new_run = Some(NewRunForm {
            name,
            name_suggested: Some(suggested),
            dataset: ds_id,
            arch_family,
            arch,
            epochs,
            batch: batch_index(16),
            custom_batch: None,
            imgsz,
            custom_imgsz: None,
            device: 0,
            custom_device: None,
            optimizer: 0,
            optimizer_unknown: false,
            lr0: 0.01,
            mosaic: 1.0,
            mixup: 0.0,
            fliplr: 0.5,
            close_mosaic: close as f32,
            scale: 0.5,
            note: None,
            weights: None,
            weights_name: None,
            base: None,
            source_run_id: None,
            arch_touched: false,
            epochs_input,
            lr_input,
            close_input,
            close_invalid: false,
            close_auto: true,
            amp: false,
            e2e: false,
            advanced: false,
            run_on: None,
            swarm_size: 1,
            preempt_retries: crate::cloud::DEFAULT_RETRIES,
            offer: None,
            max_hours: folo_api::DEFAULT_MAX_HOURS,
            hours_input,
            hours_invalid: false,
            hours_edited: false,
            compute_error: None,
            want_offer: None,
            epochs_invalid: false,
            lr_invalid: false,
            _subs: subs,
            submitting: false,
            error: None,
        });
        self.nr_recheck_dataset(cx);
        window.focus(&fh);
        cx.notify();
    }

    /// Re-suggests the run name for the form's dataset and architecture, unless typed by hand.
    pub fn resuggest_run_name(&mut self, cx: &mut Context<Self>) {
        let Some(f) = self.new_run.as_mut() else { return };
        let Some(ds) = self.store.dataset_summary(&f.dataset) else { return };
        let name = free_model_run_name(
            &ds.name,
            f.model_arch(),
            self.store.runs.ready().map(Vec::as_slice).unwrap_or_default(),
        );
        if f.name_suggested.as_ref().is_none_or(|s| *s == name) {
            return;
        }
        f.name_suggested = Some(name.clone());
        set_input(&f.name.clone(), name, cx);
    }

    /// Reconciles an open New run form after an async `x-folo-arch` or `/cli` probe completes.
    pub(super) fn sync_new_run_arch_after_probe(&mut self, cx: &mut Context<Self>) {
        let desired = {
            let Some(f) = self.new_run.as_ref() else { return };
            f.weights.as_deref().and_then(|wid| self.store.model_archs.get(wid).copied()).or_else(|| {
                (!f.arch_touched)
                    .then(|| {
                        f.source_run_id
                            .as_deref()
                            .and_then(|rid| self.store.run(rid))
                            .map(|r| self.store.run_arch(r))
                    })
                    .flatten()
            })
        };
        if let Some(arch) = desired
            && let Some(f) = self.new_run.as_mut()
            && f.model_arch() != arch
        {
            set_form_arch(f, arch);
            self.resuggest_run_name(cx);
            self.ensure_estimate(cx);
        }
        cx.notify();
    }

    pub fn nr_arch_probe_pending(&self) -> bool {
        let Some(f) = self.new_run.as_ref() else { return false };
        if f.weights.as_deref().is_some_and(|w| self.store.probing_model_archs.contains(w)) {
            return true;
        }
        !f.arch_touched
            && f.source_run_id.as_deref().is_some_and(|rid| {
                self.store.probing_run_archs.contains(rid)
                    || self.store.run(rid).is_some_and(|run| {
                        [run.model_id.as_deref(), run.config.weights.as_deref()]
                            .into_iter()
                            .flatten()
                            .any(|id| self.store.probing_model_archs.contains(id))
                    })
            })
    }

    pub fn nr_folo2_blocked(&self) -> Option<&'static str> {
        let f = self.new_run.as_ref().filter(|f| f.arch_family.is_v2())?;
        if self.store.system.ready().is_some() && !self.store.supports_folo2() {
            Some("This server does not support FOLO v2 (folo2_arch). Switch to FOLO v1.")
        } else if self.is_cloud_run(f) {
            Some("FOLO v2 training is local-only for now — switch to Local or FOLO v1.")
        } else {
            None
        }
    }

    /// Builds the `TrainConfig` that the New run form would submit (or estimate).
    pub fn form_config(&self, cx: &App) -> Option<TrainConfig> {
        let form = self.new_run.as_ref()?;
        let mut compute = crate::cloud::form_compute(
            self.cloud_on(),
            form.run_on.as_deref(),
            form.offer.as_deref(),
            form.max_hours,
        );
        if let Some(target) = &mut compute {
            target.swarm_size = self.colab_swarm_size();
        }
        let device_val = form.device_value();
        let amp_ok = compute.is_some() || self.amp_blocked(device_val).is_none();
        let ds = self.store.dataset_summary(&form.dataset)?;
        Some(carry_over(
            form.base.as_ref(),
            TrainConfig {
                name: form.name.read(cx).text().trim().to_string(),
                dataset_id: ds.id.clone(),
                arch: ARCHS[form.arch],
                epochs: form.epochs.round() as u32,
                batch: form.batch_value(),
                imgsz: form.imgsz_value(),
                device: if compute.is_some() { "auto".into() } else { device_val.into() },
                optimizer: OPTIMIZERS[form.optimizer],
                lr0: form.lr0,
                weights: form.weights.clone(),
                augment: Augment {
                    mosaic: form.mosaic,
                    mixup: form.mixup,
                    fliplr: form.fliplr,
                    close_mosaic: form.close_mosaic.round() as u32,
                    scale: form.scale,
                    ..Augment::default()
                },
                seed: 0,
                amp: form.amp && amp_ok,
                head: if form.e2e { Head::O2o } else { Head::O2m },
                compute,
                cos_lr: None,
                patience: None,
                lrf: None,
                warmup_epochs: None,
            },
        ))
    }

    pub fn dataset_val_note(&self) -> Option<&'static str> {
        let f = self.new_run.as_ref()?;
        let ds = self.store.dataset_summary(&f.dataset)?;
        (ds.splits.train > 0 && ds.splits.val == 0 && !self.dataset_unreadable(&f.dataset)).then_some(
            "No validation images: each epoch is scored on the training images, so its mAP shows fit to them, not accuracy on new images. Add a val split for a held-out score.",
        )
    }

    pub fn dataset_blocked(&self) -> Option<String> {
        let ds = self.store.dataset_summary(&self.new_run.as_ref()?.dataset)?;
        (ds.splits.train == 0).then(|| format!("{} has no training images. Pick another dataset.", ds.name))
    }

    pub fn nr_recheck_dataset(&mut self, cx: &mut Context<Self>) {
        let Some(id) = self.new_run.as_ref().map(|f| f.dataset.clone()) else { return };
        if self.store.dataset_summary(&id).is_none_or(|d| d.splits.train > 0) {
            return;
        }
        self.fetch(
            cx,
            move |api| api.dataset(&id),
            |this, r, cx| {
                if let Ok(ds) = r
                    && let Some(list) = this.store.datasets.ready_mut()
                    && recount_dataset(list, ds)
                {
                    cx.notify();
                }
            },
        );
    }

    pub fn compute_blocked(&self) -> Option<&'static str> {
        let f = self.new_run.as_ref()?;
        let conn = f.run_on.as_deref().filter(|_| self.cloud_on())?;
        if f.hours_invalid {
            Some("Fix the highlighted fields first")
        } else if f.swarm_size > 1 && !self.colab_swarm_available() {
            Some("Choose a Colab connection with swarm support")
        } else if f.swarm_size > 1
            && self
                .store
                .dataset_summary(&f.dataset)
                .is_some_and(|d| d.splits.train < u64::from(f.swarm_size))
        {
            Some("Choose at most one GPU per training image")
        } else if f.offer.is_some() {
            None
        } else if self.cloud.offers.get(conn).is_none_or(|l| l.is_loading()) {
            Some("Loading offers…")
        } else {
            Some("Choose a GPU first")
        }
    }

    fn nr_common_blocked(&self) -> bool {
        self.new_run.as_ref().is_some_and(|f| {
            f.epochs_invalid
                || f.close_invalid
                || (f.lr_invalid && f.optimizer != 0)
                || f.optimizer_blocks().is_some()
        }) || self.compute_blocked().is_some()
            || self.nr_arch_probe_pending()
            || self.nr_folo2_blocked().is_some()
    }

    fn estimate_key(&self, cx: &App) -> Option<(String, TrainConfig, ModelArch)> {
        let arch = self.new_run.as_ref()?.model_arch();
        let mut config = self.form_config(cx)?;
        config.name = "estimate".into();
        let json = serde_json::to_string(&config).unwrap_or_default();
        let key = if arch.is_v2() { format!("{}|{json}", arch.as_str()) } else { json };
        Some((key, config, arch))
    }

    pub fn ensure_estimate(&mut self, cx: &mut Context<Self>) {
        if !self.store.features.iter().any(|f| f == "run_estimate") {
            return;
        }
        if self.nr_common_blocked() || self.nr_device_local_gone().is_some() {
            self.nr_estimate_gen += 1;
            if matches!(self.nr_estimate, Some((_, Load::Loading))) {
                self.nr_estimate = None;
            }
            return;
        }
        let Some((key, config, arch)) = self.estimate_key(cx) else { return };
        if self.nr_estimate.as_ref().is_some_and(|(k, _)| *k == key) {
            return;
        }
        self.nr_estimate = Some((key.clone(), Load::Loading));
        self.nr_estimate_gen += 1;
        let generation = self.nr_estimate_gen;
        if self.frozen {
            return self.request_estimate(key, config, arch, cx);
        }
        self.spawn_after(Duration::from_millis(250), cx, move |this, cx| {
            if this.nr_estimate_gen == generation {
                this.request_estimate(key, config, arch, cx);
            }
        });
    }

    fn request_estimate(
        &mut self,
        key: String,
        config: TrainConfig,
        arch: ModelArch,
        cx: &mut Context<Self>,
    ) {
        self.fetch(
            cx,
            move |api| api.estimate_run_with_arch(&config, arch.wire_override()),
            move |this, r, cx| {
                if this.nr_estimate.as_ref().is_none_or(|(k, _)| *k != key) {
                    return;
                }
                if let Ok(e) = &r {
                    this.nr_estimate_last = Some(e.clone());
                }
                this.nr_estimate = Some((key, r.map_or_else(Load::Failed, Load::Ready)));
                this.sync_compute(cx);
                cx.notify();
            },
        );
    }

    fn toast_run_created(&mut self, id: &str, name: &str, cx: &mut Context<Self>) {
        let run = self.store.run(id).cloned();
        let cloud = run.as_ref().and_then(|r| Some(self.cloud_device(r, r.cloud.as_ref()?)));
        let runs = self.store.runs.ready().map(Vec::as_slice).unwrap_or_default();
        let wait = run.as_ref().filter(|r| waits_to_start(r, runs)).map(|r| {
            match (r.queue_position, training_now(runs, &r.id)) {
                (Some(p), _) if p > 1 => {
                    format!("{}: it starts after the runs ahead of it.", queue_text(Some(p)))
                }
                (_, Some(a)) => format!("It starts when {} finishes.", a.name),
                _ => "It starts when the current run finishes.".to_string(),
            }
        });
        let (tone, title, body, action) = if let Some(on) = cloud {
            self.refresh_instances(cx);
            (
                Tone::Accent,
                format!("Launching {name}"),
                format!("On {on}: the instance starts, then the data uploads."),
                None,
            )
        } else if let Some(wait) = wait {
            (
                Tone::Info,
                format!("Queued {name}"),
                wait,
                Some((
                    "View queue".into(),
                    act(|this, w, cx| {
                        this.navigate(Route::Runs, w, cx);
                        this.reset_run_filters(super::RunFilter::Active, cx);
                    }),
                )),
            )
        } else {
            (Tone::Accent, format!("Started {name}"), "Live metrics stream into the dashboard.".into(), None)
        };
        self.toast_with(tone, title, Some(body.into()), action, cx);
    }

    pub fn submit_new_run(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let config = self.form_config(cx);
        let retries = self.preemption_retries();
        let blocked = self.nr_common_blocked()
            || self.dataset_blocked().is_some()
            || self.nr_weights_gone().is_some()
            || self.nr_device_gone(cx).is_some();
        let Some(form) = self.new_run.as_mut().filter(|f| !f.submitting && !blocked) else { return };
        let model_arch = form.model_arch();
        let Some(config) = config else { return };
        if let Some(why) = run_name_error(&config.name) {
            form.error = Some(ApiError::new("invalid_name", why));
            window.focus(&form.name.read(cx).focus_handle(cx));
            self.dialog_scroll.set_offset(point(px(0.), px(0.)));
            return cx.notify();
        }
        form.submitting = true;
        let form_id = form.name.entity_id();
        self.fetch(
            cx,
            move |api| api.create_run_with_options(config, model_arch.wire_override(), retries),
            move |this, r, cx| {
                let mine = this.new_run.as_ref().is_some_and(|f| f.name.entity_id() == form_id);
                match r {
                    Ok(run) => {
                        let (id, name) = (run.id.clone(), run.name.clone());
                        this.store.note_run_arch(&id, model_arch);
                        if let Some(runs) = this.store.runs.ready_mut() {
                            runs.insert(0, run);
                        }
                        this.changed_here(super::lists::List::Runs, cx);
                        this.subscribe_active(cx);
                        this.toast_run_created(&id, &name, cx);
                        if mine {
                            this.new_run_last =
                                this.new_run.as_ref().map(|f| (f.arch_family, f.arch, f.imgsz, f.epochs));
                            (this.new_run, this.overlay_return, this.route_pending) =
                                (None, None, Some(Route::Run(id)));
                            this.close_menus();
                        }
                    }
                    Err(e) if mine => {
                        if let Some(f) = this.new_run.as_mut() {
                            f.submitting = false;
                            match crate::cloud::compute_error_field(&e).filter(|_| f.run_on.is_some()) {
                                Some(field) => {
                                    let conn = f.run_on.clone();
                                    f.compute_error = Some((field, e.message));
                                    if field == crate::cloud::ComputeField::Gpu
                                        && let Some(conn) = conn
                                    {
                                        this.ensure_offers(&conn, true, cx);
                                    }
                                }
                                None => f.error = Some(e),
                            }
                            this.dialog_scroll.set_offset(point(px(0.), px(0.)));
                        }
                    }
                    Err(e) => this.toast_api_err(e, cx),
                }
            },
        );
        cx.notify();
    }

    fn known_gpu_count(&self) -> Option<usize> {
        self.store.system.ready().map(|s| s.gpus.len()).or(self.store.last_gpu_count)
    }

    pub fn amp_blocked(&self, device: &str) -> Option<String> {
        if device == "cpu" {
            return Some("Off on the CPU: it needs a GPU with tensor cores".into());
        }
        let caps = self.store.capabilities.as_ref()?;
        (!caps.amp.available).then(|| match (&caps.tensor_cores.reason, &caps.amp.reason) {
            (Some(tc), _) => format!("Not available: tensor cores {tc}"),
            (None, Some(amp)) => amp.clone(),
            (None, None) => "Mixed precision isn't available on this server".into(),
        })
    }

    pub fn nr_no_gpu(&self) -> Option<&'static str> {
        (self.known_gpu_count()? == 0).then_some("This server has no GPU: Auto and CPU train on its CPU")
    }

    fn nr_device_local_gone(&self) -> Option<String> {
        let f = self.new_run.as_ref()?;
        if self.is_cloud_run(f) {
            return None;
        }
        let gpus = self.known_gpu_count();
        let pick = if gpus == Some(0) { "Auto or CPU" } else { "Auto, GPU 0, or CPU" };
        match parse_device(f.device_value()) {
            ParsedDevice::Preset(1) | ParsedDevice::Gpu(_) if gpus == Some(0) => {
                Some("This server has no GPU: pick Auto or CPU".into())
            }
            ParsedDevice::Gpu(idx) if gpus.is_some_and(|n| idx >= n) => {
                Some(format!("GPU {idx} isn't available on this server: pick {pick}"))
            }
            ParsedDevice::Unknown(raw) => {
                Some(format!("Device '{raw}' isn't available on this server: pick {pick}"))
            }
            ParsedDevice::Preset(_) | ParsedDevice::Gpu(_) => None,
        }
    }

    pub fn nr_device_gone(&self, cx: &App) -> Option<String> {
        if let Some(why) = self.nr_device_local_gone() {
            return Some(why);
        }
        let f = self.new_run.as_ref()?;
        if self.is_cloud_run(f) {
            return None;
        }
        let (key, _, _) = self.estimate_key(cx)?;
        match &self.nr_estimate {
            Some((k, Load::Failed(e))) if *k == key && e.code == "device_not_found" => {
                Some(e.message.clone())
            }
            _ => None,
        }
    }
}

/// Replaces a 0-train-image list entry when a fresh per-dataset answer counts > 0 images.
pub(super) fn recount_dataset(list: &mut [Dataset], ds: Dataset) -> bool {
    match list.iter_mut().find(|d| d.id == ds.id) {
        Some(slot) if slot.splits.train == 0 && ds.splits.train > 0 => {
            *slot = ds;
            true
        }
        _ => false,
    }
}
