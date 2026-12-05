//! World Models management actions for Datasets, Runs, and Models tabs (synthetic dataset
//! generation, episode listing, training run lifecycle & metrics, evaluation, and export).

use folo_ui::{Context, Focusable, Window};

use crate::api::*;
use crate::app::{FoloApp, Route, text_input};
use crate::input::InputEvent;
use crate::store::Load;
use crate::ui::*;

use super::actions::{sanitize_solver, snap_denoise_steps};
use super::state::{
    WORLD_ARCHS, WORLD_BPTT_OPTIONS, WORLD_ENV_OPTIONS, WORLD_EPISODES_OPTIONS, WORLD_EPOCHS_OPTIONS,
    WORLD_MEMORY_OPTIONS, WORLD_RES_OPTIONS, WORLD_SELF_FORCING_OPTIONS, WORLD_SOLVERS, WORLD_STEPS_OPTIONS,
    WORLD_TERMINAL_OVERSAMPLE_OPTIONS, WorldNewRunForm, WorldSynthForm, WorldTab, parse_world_dim,
};

impl FoloApp {
    // ---- Datasets tab actions ----

    pub fn world_select_dataset(&mut self, id: String, cx: &mut Context<Self>) {
        self.world.selected_dataset_id = Some(id.clone());
        self.ensure_world_episodes(&id, cx);
        cx.notify();
    }

    pub fn ensure_world_episodes(&mut self, dataset_id: &str, cx: &mut Context<Self>) {
        if !self.world_on() || self.hold_loading {
            return;
        }
        if !self.world.episodes.get(dataset_id).is_none_or(|l| l.needs_fetch()) {
            return;
        }
        let id = dataset_id.to_string();
        let key = id.clone();
        let epoch = self.world.epoch;
        self.world.episodes.insert(id.clone(), Load::Loading);
        self.fetch(
            cx,
            move |api| api.world_episodes(&id, None, 0, 24),
            move |this, r, _| {
                if this.world.epoch == epoch {
                    this.world.episodes.insert(key, r.into());
                }
            },
        );
    }

    pub fn world_open_synth_form(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.world.form_seq += 1;
        let name = text_input("arena-synth", "arena-custom", cx);
        window.focus(&name.read(cx).focus_handle(cx));
        self.world.synth_form = Some(WorldSynthForm {
            seq: self.world.form_seq,
            name,
            env_idx: 0,
            episodes_idx: 1,
            steps_idx: 1,
            res_idx: 0,
            submitting: false,
            error: None,
        });
        cx.notify();
    }

    pub fn world_close_synth_form(&mut self, cx: &mut Context<Self>) {
        self.world.synth_form = None;
        cx.notify();
    }

    pub fn world_submit_synth_form(&mut self, cx: &mut Context<Self>) {
        let Some(f) = self.world.synth_form.as_mut().filter(|f| !f.submitting) else {
            return;
        };
        let raw_name = f.name.read(cx).text().trim().to_string();
        if raw_name.is_empty() {
            f.error = Some(ApiError::new("invalid_body", "Enter a dataset name"));
            return cx.notify();
        }
        f.submitting = true;
        f.error = None;
        let seq = f.seq;
        let epoch = self.world.epoch;
        let env = WORLD_ENV_OPTIONS[f.env_idx % WORLD_ENV_OPTIONS.len()].to_string();
        let req = SyntheticWorldDataset {
            name: raw_name,
            env,
            episodes: WORLD_EPISODES_OPTIONS[f.episodes_idx % WORLD_EPISODES_OPTIONS.len()],
            steps: WORLD_STEPS_OPTIONS[f.steps_idx % WORLD_STEPS_OPTIONS.len()],
            resolution: WORLD_RES_OPTIONS[f.res_idx % WORLD_RES_OPTIONS.len()],
            val_fraction: 0.2,
            seed: self.world.seed,
        };
        cx.notify();
        self.fetch(
            cx,
            move |api| api.world_create_synthetic_dataset(&req),
            move |this, r, cx| {
                if this.world.epoch != epoch {
                    return;
                }
                let mine = this.world.synth_form.as_ref().is_some_and(|f| f.seq == seq);
                match r {
                    Ok(ds) => {
                        if mine {
                            this.world.synth_form = None;
                        }
                        let (id, name) = (ds.id.clone(), ds.name.clone());
                        if let Some(list) = this.world.datasets.ready_mut() {
                            list.datasets.retain(|d| d.id != ds.id);
                            list.datasets.push(ds);
                        }
                        this.world.selected_dataset_id = Some(id.clone());
                        this.ensure_world_episodes(&id, cx);
                        this.toast(Tone::Success, format!("Generated {name}"), None, cx);
                    }
                    Err(e) if mine => {
                        if let Some(f) = this.world.synth_form.as_mut() {
                            f.submitting = false;
                            f.error = Some(e);
                        }
                    }
                    Err(e) => this.toast_api_err(e, cx),
                }
            },
        );
    }

    pub fn world_delete_dataset(&mut self, id: String, cx: &mut Context<Self>) {
        if !self.world.deleting_datasets.insert(id.clone()) {
            return;
        }
        let epoch = self.world.epoch;
        let req_id = id.clone();
        cx.notify();
        self.fetch(
            cx,
            move |api| api.world_delete_dataset(&req_id),
            move |this, r, cx| {
                if this.world.epoch != epoch {
                    return;
                }
                this.world.deleting_datasets.remove(&id);
                match r {
                    Ok(()) => {
                        if let Some(list) = this.world.datasets.ready_mut() {
                            list.datasets.retain(|d| d.id != id);
                        }
                        this.world.episodes.remove(&id);
                        if this.world.selected_dataset_id.as_deref() == Some(id.as_str()) {
                            let next_id = this
                                .world
                                .datasets
                                .ready()
                                .and_then(|l| l.datasets.first())
                                .map(|d| d.id.clone());
                            this.world.selected_dataset_id = next_id.clone();
                            if let Some(next_id) = next_id {
                                this.ensure_world_episodes(&next_id, cx);
                            }
                        }
                        this.toast(Tone::Info, "World dataset removed", None, cx);
                    }
                    Err(e) => this.toast_api_err(e, cx),
                }
            },
        );
    }

    // ---- Runs tab actions ----

    pub fn world_select_run(&mut self, id: String, cx: &mut Context<Self>) {
        self.world.selected_run_id = Some(id.clone());
        self.ensure_world_run_metrics(&id, cx);
        cx.notify();
    }

    pub fn ensure_world_run_metrics(&mut self, run_id: &str, cx: &mut Context<Self>) {
        if !self.world_on() || self.hold_loading {
            return;
        }
        if !self.world.run_metrics.get(run_id).is_none_or(|l| l.needs_fetch()) {
            return;
        }
        let id = run_id.to_string();
        let key = id.clone();
        let epoch = self.world.epoch;
        self.world.run_metrics.insert(id.clone(), Load::Loading);
        self.fetch(
            cx,
            move |api| api.world_run_metrics(&id),
            move |this, r, _| {
                if this.world.epoch == epoch {
                    this.world.run_metrics.insert(key, r.into());
                }
            },
        );
    }

    pub fn world_open_new_run_form(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.ensure_cloud(cx);
        self.world.form_seq += 1;
        let name = text_input("Leave blank for auto name", "", cx);
        let width_input = text_input("64", "64", cx);
        let height_input = text_input("64", "64", cx);
        let vae_id = text_input("Optional registered WorldVae ID (leave blank for pixel space)", "", cx);
        let default_hours = folo_api::DEFAULT_MAX_HOURS;
        let hours_input = text_input("12", hours_value(default_hours), cx);
        let sub_w = cx.subscribe(&width_input, |this: &mut FoloApp, _, InputEvent::Changed(s), cx| {
            if let Some(f) = this.world.new_run_form.as_mut() {
                match parse_world_dim(s) {
                    Some(v) => (f.width, f.width_invalid) = (v, false),
                    None => f.width_invalid = true,
                }
                cx.notify();
            }
        });
        let sub_h = cx.subscribe(&height_input, |this: &mut FoloApp, _, InputEvent::Changed(s), cx| {
            if let Some(f) = this.world.new_run_form.as_mut() {
                match parse_world_dim(s) {
                    Some(v) => (f.height, f.height_invalid) = (v, false),
                    None => f.height_invalid = true,
                }
                cx.notify();
            }
        });
        let sub_hrs = cx.subscribe(&hours_input, |this: &mut FoloApp, _, InputEvent::Changed(s), cx| {
            if let Some(f) = this.world.new_run_form.as_mut() {
                match crate::cloud::parse_hours(s) {
                    Some(h) => (f.max_hours, f.hours_invalid) = (h, false),
                    None => f.hours_invalid = true,
                }
                cx.notify();
            }
        });
        window.focus(&name.read(cx).focus_handle(cx));
        self.world.new_run_form = Some(WorldNewRunForm {
            seq: self.world.form_seq,
            name,
            dataset_idx: 0,
            arch_idx: 0,
            epochs_idx: 1,
            width: 64,
            height: 64,
            width_input,
            height_input,
            width_invalid: false,
            height_invalid: false,
            solver_idx: 0,
            amp: false,
            memory_idx: 0,
            bptt_idx: 0,
            self_forcing_idx: 0,
            terminal_oversample_idx: 0,
            cache_ram: false,
            flip_augment: false,
            vae_id,
            run_on: None,
            offer: None,
            max_hours: default_hours,
            hours_input,
            hours_invalid: false,
            submitting: false,
            error: None,
            _subs: vec![sub_w, sub_h, sub_hrs],
        });
        cx.notify();
    }

    /// Applies a `(width, height)` resolution preset to the open New World Run form.
    pub fn world_apply_size_preset(&mut self, w: u32, h: u32, cx: &mut Context<Self>) {
        let Some(f) = self.world.new_run_form.as_mut() else {
            return;
        };
        f.width = w;
        f.height = h;
        f.width_invalid = false;
        f.height_invalid = false;
        let (wi, hi) = (f.width_input.clone(), f.height_input.clone());
        wi.update(cx, |i, cx| i.set_text(w.to_string(), cx));
        hi.update(cx, |i, cx| i.set_text(h.to_string(), cx));
        cx.notify();
    }

    /// Ensures cloud offers are fetched and a valid GPU offer is preselected for the open World
    /// New Run form when a cloud connection is selected.
    pub fn world_sync_compute(&mut self, cx: &mut Context<Self>) {
        let Some(conn) =
            self.world.new_run_form.as_ref().and_then(|f| f.run_on.clone()).filter(|_| self.cloud_on())
        else {
            return;
        };
        if self
            .cloud
            .connections
            .ready()
            .is_some_and(|l| !l.iter().any(|c| c.id == conn && c.status == CloudConnectionStatus::Ok))
        {
            if let Some(f) = self.world.new_run_form.as_mut() {
                (f.run_on, f.offer) = (None, None);
            }
            return;
        }
        self.ensure_offers(&conn, false, cx);
        let offers = self.cloud.offers.get(&conn).and_then(|l| l.ready()).map(|l| l.offers.clone());
        let Some(f) = self.world.new_run_form.as_mut() else {
            return;
        };
        if let Some(offers) = &offers
            && f.offer.as_deref().is_none_or(|id| !offers.iter().any(|o| o.id == id))
        {
            f.offer = crate::cloud::pick_offer(offers, None).map(|o| o.id.clone());
        }
    }

    pub fn world_close_new_run_form(&mut self, cx: &mut Context<Self>) {
        self.world.new_run_form = None;
        cx.notify();
    }

    pub fn world_submit_new_run_form(&mut self, cx: &mut Context<Self>) {
        let Some(datasets) = self.world.datasets.ready().map(|l| l.datasets.clone()) else {
            return;
        };
        let cloud_on = self.cloud_on();
        let amp_available = self.world_amp_available();
        let Some(f) = self.world.new_run_form.as_mut().filter(|f| !f.submitting) else {
            return;
        };
        let Some(ds) = datasets.get(f.dataset_idx).or_else(|| datasets.first()) else {
            f.error = Some(ApiError::new("invalid_body", "Create a world dataset first"));
            return cx.notify();
        };
        let w_text = f.width_input.read(cx).text().to_string();
        let h_text = f.height_input.read(cx).text().to_string();
        let (Some(w), Some(h)) = (parse_world_dim(&w_text), parse_world_dim(&h_text)) else {
            f.width_invalid = parse_world_dim(&w_text).is_none();
            f.height_invalid = parse_world_dim(&h_text).is_none();
            f.error =
                Some(ApiError::new("invalid_config", "Width and height must be multiples of 8 in 8..=512"));
            return cx.notify();
        };
        (f.width, f.height, f.width_invalid, f.height_invalid) = (w, h, false, false);

        let is_cloud = cloud_on && f.run_on.is_some();
        let compute = if is_cloud {
            let hrs_text = f.hours_input.read(cx).text().to_string();
            let Some(hrs) = crate::cloud::parse_hours(&hrs_text) else {
                f.hours_invalid = true;
                f.error = Some(ApiError::new("invalid_config", "Stop after must be from 0.25 to 720 hours"));
                return cx.notify();
            };
            (f.max_hours, f.hours_invalid) = (hrs, false);
            let Some(c) = crate::cloud::form_compute(true, f.run_on.as_deref(), f.offer.as_deref(), hrs)
            else {
                f.error = Some(ApiError::new("invalid_config", "Choose an available cloud GPU offer first"));
                return cx.notify();
            };
            Some(c)
        } else {
            None
        };

        let vae_text = f.vae_id.read(cx).text().trim().to_string();
        let vae_id = (!is_cloud && !vae_text.is_empty()).then_some(vae_text);
        f.submitting = true;
        f.error = None;
        let seq = f.seq;
        let epoch = self.world.epoch;
        let cfg = WorldTrainConfig {
            name: f.name.read(cx).text().trim().to_string(),
            dataset_id: ds.id.clone(),
            arch: WORLD_ARCHS[f.arch_idx % WORLD_ARCHS.len()],
            epochs: WORLD_EPOCHS_OPTIONS[f.epochs_idx % WORLD_EPOCHS_OPTIONS.len()],
            batch: 16,
            imgsz: w.max(h),
            context_frames: 4,
            rollout_horizon: 8,
            denoise_steps: 4,
            solver: WORLD_SOLVERS[f.solver_idx % WORLD_SOLVERS.len()],
            lr0: 3e-4,
            optimizer: Optimizer::Adamw,
            device: "auto".into(),
            amp: f.amp && (amp_available || is_cloud),
            seed: self.world.seed,
            predict_reward: true,
            predict_done: true,
            width: Some(w),
            height: Some(h),
            memory_channels: WORLD_MEMORY_OPTIONS[f.memory_idx % WORLD_MEMORY_OPTIONS.len()],
            bptt_steps: WORLD_BPTT_OPTIONS[f.bptt_idx % WORLD_BPTT_OPTIONS.len()],
            self_forcing_prob: WORLD_SELF_FORCING_OPTIONS
                [f.self_forcing_idx % WORLD_SELF_FORCING_OPTIONS.len()],
            terminal_oversample: WORLD_TERMINAL_OVERSAMPLE_OPTIONS
                [f.terminal_oversample_idx % WORLD_TERMINAL_OVERSAMPLE_OPTIONS.len()],
            cache_ram: f.cache_ram,
            flip_augment: f.flip_augment,
            vae_id,
            compute,
        };
        cx.notify();
        self.fetch(
            cx,
            move |api| api.world_create_run(&cfg),
            move |this, r, cx| {
                if this.world.epoch != epoch {
                    return;
                }
                let mine = this.world.new_run_form.as_ref().is_some_and(|f| f.seq == seq);
                match r {
                    Ok(run) => {
                        if mine {
                            this.world.new_run_form = None;
                        }
                        let (id, name) = (run.id.clone(), run.name.clone());
                        if let Some(list) = this.world.runs.ready_mut() {
                            list.runs.retain(|x| x.id != run.id);
                            list.runs.insert(0, run);
                        }
                        this.world.selected_run_id = Some(id.clone());
                        this.ensure_world_run_metrics(&id, cx);
                        this.toast(Tone::Accent, format!("Started world run {name}"), None, cx);
                    }
                    Err(e) if mine => {
                        if let Some(f) = this.world.new_run_form.as_mut() {
                            f.submitting = false;
                            f.error = Some(e);
                        }
                    }
                    Err(e) => this.toast_api_err(e, cx),
                }
            },
        );
    }

    pub fn world_stop_run(&mut self, id: String, cx: &mut Context<Self>) {
        if !self.world.busy_runs.insert(id.clone()) {
            return;
        }
        let epoch = self.world.epoch;
        let req_id = id.clone();
        cx.notify();
        self.fetch(
            cx,
            move |api| api.world_stop_run(&req_id),
            move |this, r, cx| {
                if this.world.epoch != epoch {
                    return;
                }
                this.world.busy_runs.remove(&id);
                match r {
                    Ok(updated) => {
                        let name = updated.name.clone();
                        let terminal = !updated.status.is_active();
                        let updated_id = updated.id.clone();
                        if let Some(list) = this.world.runs.ready_mut()
                            && let Some(slot) = list.runs.iter_mut().find(|r| r.id == updated.id)
                        {
                            *slot = updated;
                        }
                        if terminal {
                            if this.world.selected_run_id.as_deref() == Some(updated_id.as_str()) {
                                this.refresh_world_run_metrics(&updated_id, cx);
                            }
                            this.refresh_world_models(cx);
                        }
                        this.toast(Tone::Neutral, format!("Stopped {name}"), None, cx);
                    }
                    Err(e) => this.toast_api_err(e, cx),
                }
            },
        );
    }

    pub fn world_delete_run(&mut self, id: String, cx: &mut Context<Self>) {
        if !self.world.busy_runs.insert(id.clone()) {
            return;
        }
        let epoch = self.world.epoch;
        let req_id = id.clone();
        cx.notify();
        self.fetch(
            cx,
            move |api| api.world_delete_run(&req_id),
            move |this, r, cx| {
                if this.world.epoch != epoch {
                    return;
                }
                this.world.busy_runs.remove(&id);
                match r {
                    Ok(()) => {
                        if let Some(list) = this.world.runs.ready_mut() {
                            list.runs.retain(|r| r.id != id);
                        }
                        this.world.run_metrics.remove(&id);
                        if this.world.active_run_source.as_ref().is_some_and(|(rid, _)| rid == &id) {
                            this.world.active_run_source = None;
                            this.world_invalidate_session(cx);
                        }
                        if this.world.selected_run_id.as_deref() == Some(id.as_str()) {
                            let next_id =
                                this.world.runs.ready().and_then(|l| l.runs.first()).map(|r| r.id.clone());
                            this.world.selected_run_id = next_id.clone();
                            if let Some(next_id) = next_id {
                                this.ensure_world_run_metrics(&next_id, cx);
                            }
                        }
                        this.toast(Tone::Info, "World run deleted", None, cx);
                    }
                    Err(e) => this.toast_api_err(e, cx),
                }
            },
        );
    }

    // ---- Models tab actions ----

    pub fn world_eval_model(&mut self, id: String, cx: &mut Context<Self>) {
        if matches!(self.world.eval_reports.get(&id), Some(Load::Loading)) {
            return;
        }
        self.world.selected_model_detail_id = Some(id.clone());
        self.world.eval_reports.insert(id.clone(), Load::Loading);
        let epoch = self.world.epoch;
        let req_id = id.clone();
        let req = WorldEvalRequest {
            rollout_horizon: Some(8),
            denoise_steps: Some(snap_denoise_steps(self.world.denoise_steps)),
            solver: Some(sanitize_solver(self.world.solver)),
            seed: self.world.seed,
            ..Default::default()
        };
        cx.notify();
        self.fetch(
            cx,
            move |api| api.world_eval_model(&req_id, &req),
            move |this, r, cx| {
                if this.world.epoch != epoch {
                    return;
                }
                match r {
                    Ok(report) => {
                        if let Some(list) = this.world.models.ready_mut()
                            && let Some(m) = list.models.iter_mut().find(|m| m.id == id)
                        {
                            m.eval = Some(report.clone());
                        }
                        this.world.eval_reports.insert(id, Load::Ready(report));
                        this.toast(Tone::Success, "World model evaluated", None, cx);
                    }
                    Err(e) => {
                        this.world.eval_reports.insert(id, Load::Failed(e.clone()));
                        this.toast_api_err(e, cx);
                    }
                }
            },
        );
    }

    pub fn world_export_model(&mut self, id: String, format: WorldExportFormat, cx: &mut Context<Self>) {
        let key = format!("{id}:{}", format.as_str());
        if !self.world.exporting_models.insert(key.clone()) {
            return;
        }
        let epoch = self.world.epoch;
        let spec = WorldExportSpec { format, dynamic: false };
        cx.notify();
        self.fetch(
            cx,
            move |api| api.world_export_model(&id, &spec),
            move |this, r, cx| {
                if this.world.epoch != epoch {
                    return;
                }
                this.world.exporting_models.remove(&key);
                match r {
                    Ok(res) => {
                        let (v, u) = bytes(res.bytes);
                        this.toast(
                            Tone::Success,
                            format!("Exported {} ({v} {u})", res.format.label()),
                            Some(res.path.into()),
                            cx,
                        );
                    }
                    Err(e) => this.toast_api_err(e, cx),
                }
            },
        );
    }

    pub fn dismiss_world_form(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        if self.route != Route::World {
            return false;
        }
        let dismissed = match self.world.tab {
            WorldTab::Datasets => self.world.synth_form.take().is_some(),
            WorldTab::Runs => self.world.new_run_form.take().is_some(),
            WorldTab::Playground | WorldTab::Models => false,
        };
        if dismissed {
            window.focus(&self.root_focus);
            cx.notify();
        }
        dismissed
    }

    pub fn submit_world_form(&mut self, cx: &mut Context<Self>) -> bool {
        if self.route != Route::World {
            return false;
        }
        match self.world.tab {
            WorldTab::Datasets if self.world.synth_form.is_some() => {
                self.world_submit_synth_form(cx);
                true
            }
            WorldTab::Runs if self.world.new_run_form.is_some() => {
                self.world_submit_new_run_form(cx);
                true
            }
            _ => false,
        }
    }
}
