//! RL data fetching, agent environment synthesis, preview decoding, training launch,
//! live SSE streaming, and backend-switch cleanup.

use std::sync::mpsc::TryRecvError;

use folo_ui::{Context, Window};

use crate::api::*;
use crate::app::{FoloApp, Route};
use crate::store::{Load, world_frame_image};
use crate::ui::Tone;

use super::state::{RlState, RlTab};

fn upsert_run(runs: &mut Vec<RlRun>, run: RlRun) {
    match runs.iter_mut().find(|r| r.id == run.id) {
        Some(slot) => *slot = run,
        None => runs.insert(0, run),
    }
}

/// Merges fetched `incoming` metrics into `existing` (deduplicated and sorted by `iteration`),
/// filling in missed iterations without discarding newer live SSE events received while the fetch
/// was in flight.
fn merge_rl_metrics(existing: &mut Option<RlRunMetrics>, incoming: RlRunMetrics) {
    match existing {
        Some(cur) if cur.run_id == incoming.run_id => {
            let prev_max = cur.iterations.iter().map(|i| i.iteration).max().unwrap_or(0);
            let inc_max = incoming.iterations.iter().map(|i| i.iteration).max().unwrap_or(0);
            for it in incoming.iterations {
                if cur.iterations.iter().all(|prev| prev.iteration != it.iteration) {
                    let pos = cur.iterations.partition_point(|prev| prev.iteration < it.iteration);
                    cur.iterations.insert(pos, it);
                }
            }
            if !incoming.env_scores.is_empty() && (cur.env_scores.is_empty() || inc_max >= prev_max) {
                cur.env_scores = incoming.env_scores;
            }
        }
        _ => *existing = Some(incoming),
    }
}

/// True only when `device: auto` explicitly resolves to a non-CPU device that supports AMP.
pub(crate) fn auto_amp_supported(capabilities: Option<&Capabilities>) -> bool {
    capabilities.is_some_and(|c| {
        let dev = c.device.trim();
        !dev.is_empty() && !dev.eq_ignore_ascii_case("cpu") && c.amp.available
    })
}

impl FoloApp {
    /// True when the connected server advertises the `rl` feature.
    pub fn rl_on(&self) -> bool {
        self.store.features.iter().any(|f| f == FEATURE_RL)
    }

    fn fetch_rl<T: Send + 'static>(
        &mut self,
        cx: &mut Context<Self>,
        req: impl FnOnce(&dyn Backend) -> ApiResult<T> + Send + 'static,
        done: impl FnOnce(&mut Self, ApiResult<T>, &mut Context<Self>) + 'static,
    ) {
        let epoch = self.rl.epoch;
        self.fetch(cx, req, move |this, r, cx| {
            if this.rl.epoch == epoch {
                done(this, r, cx);
            }
        });
    }

    /// Drops cached RL state, closes any SSE stream, and releases preview textures.
    pub fn clear_rl(&mut self, cx: &mut Context<Self>) {
        let textures = self.rl.take_textures();
        if !textures.is_empty() {
            cx.defer(move |cx| {
                for img in textures {
                    cx.drop_image(img, None);
                }
            });
        }
        self.rl = RlState { epoch: self.rl.epoch + 1, tab: self.rl.tab, ..Default::default() };
    }

    /// Resets unreachable RL loads after reconnect.
    pub fn forget_unreachable_rl(&mut self) {
        let unreachable = |e: &ApiError| e.code == "server_unreachable";
        fn reset<T>(l: &mut Load<T>, pred: fn(&ApiError) -> bool) {
            if l.error().is_some_and(pred) {
                *l = Load::Idle;
            }
        }
        reset(&mut self.rl.agents, unreachable);
        reset(&mut self.rl.base_models, unreachable);
        reset(&mut self.rl.envs, unreachable);
        reset(&mut self.rl.runs, unreachable);
        reset(&mut self.rl.policies, unreachable);
        self.rl.preview_failed.clear();
    }

    /// Picks the first available coding agent if the current selection is unavailable.
    pub(crate) fn sync_default_rl_agent(&mut self, agents: &[LabelAgent]) {
        let cur_ok = agents.iter().any(|a| a.id == self.rl.agent_id && a.available);
        if !cur_ok && let Some(first) = agents.iter().find(|a| a.available).or_else(|| agents.first()) {
            self.rl.agent_id = first.id;
            self.rl.model_idx = 0;
            self.rl.effort = first.default_effort;
            self.rl.fast = false;
        }
    }

    /// Pre-selects `base_model_id` (e.g. `detect:<id>` or `world:<id>`) and opens `Route::Rl`.
    pub fn open_rl_for_base(&mut self, base_model_id: String, window: &mut Window, cx: &mut Context<Self>) {
        self.rl.selected_base_id = Some(base_model_id);
        self.rl.on_base_model_changed();
        self.rl.tab = RlTab::Studio;
        self.rl.gen_error = None;
        self.rl.run_error = None;
        self.navigate(Route::Rl, window, cx);
    }

    /// Loads RL agents, base models, environments, runs, and policies once `rl` is advertised.
    pub fn ensure_rl(&mut self, cx: &mut Context<Self>) {
        if !self.rl_on() || self.hold_loading {
            return;
        }
        if self.rl.agents.needs_fetch() {
            self.rl.agents = Load::Loading;
            self.fetch_rl(
                cx,
                |api| api.rl_agents(),
                |this, r, _| {
                    if let Ok(list) = &r {
                        this.sync_default_rl_agent(list);
                    }
                    this.rl.agents = r.into();
                },
            );
        }
        if self.rl.base_models.needs_fetch() {
            self.rl.base_models = Load::Loading;
            self.fetch_rl(
                cx,
                |api| api.rl_base_models(),
                |this, r, _| {
                    if let Ok(list) = &r
                        && this.rl.selected_base_id.is_none()
                    {
                        this.rl.selected_base_id = list.first().map(|m| m.id.clone());
                    }
                    this.rl.base_models = r.into();
                    if !this.rl.env_selection_touched && this.rl.envs.ready().is_some() {
                        this.rl.select_default_env();
                    }
                },
            );
        }
        if self.rl.envs.needs_fetch() {
            self.rl.envs = Load::Loading;
            self.fetch_rl(
                cx,
                |api| api.rl_envs(),
                |this, r, cx| {
                    if let Ok(list) = &r {
                        let ids: Vec<String> = list.iter().map(|e| e.id.clone()).collect();
                        this.rl.envs = r.into();
                        if !this.rl.env_selection_touched && this.rl.selected_env_ids.is_empty() {
                            this.rl.select_default_env();
                        }
                        for id in ids {
                            this.rl_ensure_env_preview(id, cx);
                        }
                    } else {
                        this.rl.envs = r.into();
                    }
                },
            );
        } else if let Some(envs) = self.rl.envs.ready() {
            let missing: Vec<String> = envs
                .iter()
                .filter(|e| {
                    !self.rl.preview_images.contains_key(&e.id)
                        && !self.rl.preview_loading.contains(&e.id)
                        && !self.rl.preview_failed.contains(&e.id)
                })
                .map(|e| e.id.clone())
                .collect();
            for id in missing {
                self.rl_ensure_env_preview(id, cx);
            }
        }
        if self.rl.runs.needs_fetch() {
            self.rl.runs = Load::Loading;
            self.fetch_rl(
                cx,
                |api| api.rl_runs(),
                |this, r, cx| {
                    if let Ok(list) = &r {
                        if this.rl.active_run_id.is_none() {
                            this.rl.active_run_id = list
                                .iter()
                                .find(|run| !run.status.is_terminal())
                                .or_else(|| list.first())
                                .map(|run| run.id.clone());
                        }
                        let active = this.rl.active_run_id.clone();
                        this.rl.runs = r.into();
                        if let Some(rid) = active {
                            this.rl_fetch_run_metrics(rid, cx);
                        }
                    } else {
                        this.rl.runs = r.into();
                    }
                },
            );
        }
        if self.rl.policies.needs_fetch() {
            self.rl.policies = Load::Loading;
            self.fetch_rl(cx, |api| api.rl_policies(), |this, r, _| this.rl.policies = r.into());
        }
    }

    pub fn rl_set_tab(&mut self, tab: RlTab, cx: &mut Context<Self>) {
        self.rl.tab = tab;
        cx.notify();
    }

    pub fn rl_ensure_env_preview(&mut self, env_id: String, cx: &mut Context<Self>) {
        if self.hold_loading
            || self.rl.preview_images.contains_key(&env_id)
            || !self.rl.preview_loading.insert(env_id.clone())
        {
            return;
        }
        let id = env_id.clone();
        self.fetch_rl(
            cx,
            move |api| {
                let bytes = api.rl_env_preview(&id, 42)?;
                let img = world_frame_image(ImageData::Encoded(bytes.clone()));
                Ok((bytes, img))
            },
            move |this, r, cx| {
                this.rl.preview_loading.remove(&env_id);
                match r {
                    Ok((bytes, Some(img))) => {
                        this.rl.preview_failed.remove(&env_id);
                        this.rl.previews.insert(env_id.clone(), bytes);
                        if let Some(old) = this.rl.preview_images.insert(env_id, img) {
                            cx.drop_image(old, None);
                        }
                    }
                    Ok((bytes, None)) => {
                        this.rl.previews.insert(env_id.clone(), bytes);
                        this.rl.preview_failed.insert(env_id);
                    }
                    Err(_) => {
                        this.rl.preview_failed.insert(env_id);
                    }
                }
            },
        );
    }

    /// Invokes the selected coding agent (`Claude Code`, `Codex`, or `Antigravity`) to generate RL envs.
    pub fn rl_generate_envs(&mut self, cx: &mut Context<Self>) {
        if self.hold_loading || self.rl.generating {
            return;
        }
        let Some(base) = self.rl.selected_base().cloned() else {
            self.rl.gen_error = Some("Select a base model first.".into());
            cx.notify();
            return;
        };
        let Some(agent) = self.rl.selected_agent().cloned() else {
            self.rl.gen_error = Some("No coding agent available on this server.".into());
            cx.notify();
            return;
        };
        if !agent.available {
            self.rl.gen_error = Some(
                agent.hint.unwrap_or_else(|| format!("{} is not available on this server.", agent.name)),
            );
            cx.notify();
            return;
        }
        let req = GenerateRlEnvsRequest {
            agent: agent.id,
            model: self.rl.selected_model_id(),
            effort: Some(self.rl.effort),
            fast: self.rl.supports_fast().then_some(self.rl.fast),
            base_model_id: base.id,
            goal: self.rl.goal.trim().to_string(),
            count: self.rl.count.clamp(1, 16),
            difficulty_spread: Some(self.rl.difficulty_spread.clone()),
            resolution: None,
            action_space: None,
        };
        self.rl.generating = true;
        self.rl.gen_error = None;
        self.rl.gen_seq += 1;
        let seq = self.rl.gen_seq;
        let agent_name = agent.name;
        cx.notify();
        self.fetch_rl(
            cx,
            move |api| api.generate_rl_envs(&req),
            move |this, r, cx| {
                if this.rl.gen_seq != seq {
                    return;
                }
                this.rl.generating = false;
                match r {
                    Ok(resp) => {
                        let new_count = resp.envs.len();
                        let new_ids: Vec<String> = resp.envs.iter().map(|e| e.id.clone()).collect();
                        let gen_space = resp.envs.first().map(|e| e.action_space.clone());
                        this.rl.last_rationale = resp.rationale;
                        this.rl.last_usage = Some(resp.usage);
                        match &mut this.rl.envs {
                            Load::Ready(list) => {
                                for (i, env) in resp.envs.into_iter().enumerate() {
                                    list.retain(|e| e.id != env.id);
                                    list.insert(i, env);
                                }
                            }
                            other => *other = Load::Ready(resp.envs),
                        }
                        if let Some(ref sp) = gen_space
                            && let Some(list) = this.rl.envs.ready()
                        {
                            this.rl.selected_env_ids.retain(|id| {
                                list.iter().find(|e| &e.id == id).is_some_and(|e| &e.action_space == sp)
                            });
                        }
                        for id in new_ids {
                            this.rl.selected_env_ids.insert(id.clone());
                            this.rl_ensure_env_preview(id, cx);
                        }
                        this.toast(
                            Tone::Success,
                            format!("Generated {new_count} RL environments"),
                            Some(format!("Designed by {agent_name}").into()),
                            cx,
                        );
                    }
                    Err(e) => {
                        this.rl.gen_error = Some(e.message);
                    }
                }
            },
        );
    }

    pub fn rl_delete_env(&mut self, env_id: String, cx: &mut Context<Self>) {
        if self.hold_loading || !self.rl.busy_envs.insert(env_id.clone()) {
            return;
        }
        let id = env_id.clone();
        cx.notify();
        self.fetch_rl(
            cx,
            move |api| api.delete_rl_env(&id),
            move |this, r, cx| {
                this.rl.busy_envs.remove(&env_id);
                match r {
                    Ok(()) => {
                        if let Some(list) = this.rl.envs.ready_mut() {
                            list.retain(|e| e.id != env_id);
                        }
                        this.rl.selected_env_ids.remove(&env_id);
                        this.rl.previews.remove(&env_id);
                        if let Some(img) = this.rl.preview_images.remove(&env_id) {
                            cx.drop_image(img, None);
                        }
                        this.toast(Tone::Neutral, "Deleted RL environment", None, cx);
                    }
                    Err(e) => {
                        this.toast(Tone::Danger, "Could not delete environment", Some(e.message.into()), cx);
                    }
                }
            },
        );
    }

    /// Launches a multi-environment RL training run from the current Studio configuration.
    pub fn rl_start_run(&mut self, cx: &mut Context<Self>) {
        if self.hold_loading || self.rl.starting_run {
            return;
        }
        let Some(base) = self.rl.selected_base().cloned() else {
            self.rl.run_error = Some("Select a base model first.".into());
            cx.notify();
            return;
        };
        let env_ids: Vec<String> = self
            .rl
            .envs
            .ready()
            .map(|list| {
                list.iter()
                    .filter(|e| self.rl.selected_env_ids.contains(&e.id))
                    .map(|e| e.id.clone())
                    .collect()
            })
            .unwrap_or_else(|| self.rl.selected_env_ids.iter().cloned().collect());
        if env_ids.is_empty() {
            self.rl.run_error = Some("Select at least one RL environment.".into());
            cx.notify();
            return;
        }
        let cfg = RlRunConfig {
            name: None,
            base_model_id: base.id,
            env_ids,
            preset: self.rl.preset,
            iterations: self.rl.iterations.max(1),
            episodes_per_env: self.rl.episodes_per_env.max(1),
            dyna_rounds: self.rl.dyna_rounds.max(1),
            horizon: self.rl.horizon.max(1),
            batch_size: 8,
            adapt_epochs: self.rl.adapt_epochs,
            device: "auto".into(),
            amp: auto_amp_supported(self.store.capabilities.as_ref()),
            ranked: false,
            seed: 42,
            objectives: Vec::new(),
        };
        self.rl.starting_run = true;
        self.rl.run_error = None;
        cx.notify();
        self.fetch_rl(
            cx,
            move |api| api.create_rl_run(&cfg),
            |this, r, cx| {
                this.rl.starting_run = false;
                match r {
                    Ok(run) => {
                        let rid = run.id.clone();
                        let name = run.name.clone();
                        match &mut this.rl.runs {
                            Load::Ready(list) => upsert_run(list, run),
                            other => *other = Load::Ready(vec![run]),
                        }
                        this.rl.active_run_id = Some(rid.clone());
                        this.rl.active_metrics = Some(RlRunMetrics {
                            run_id: rid.clone(),
                            iterations: Vec::new(),
                            env_scores: Vec::new(),
                        });
                        this.rl.events = None;
                        this.rl.subscribing = None;
                        this.rl_subscribe_run(rid, cx);
                        this.toast(Tone::Info, format!("Started {name}"), None, cx);
                    }
                    Err(e) => {
                        this.rl.run_error = Some(e.message);
                    }
                }
            },
        );
    }

    pub fn rl_select_run(&mut self, run_id: String, cx: &mut Context<Self>) {
        self.rl.active_run_id = Some(run_id.clone());
        self.rl.active_metrics = None;
        self.rl.events = None;
        self.rl.subscribing = None;
        self.rl_fetch_run_metrics(run_id.clone(), cx);
        let is_active = self
            .rl
            .runs
            .ready()
            .and_then(|l| l.iter().find(|r| r.id == run_id))
            .is_some_and(|r| !r.status.is_terminal());
        if is_active {
            self.rl_subscribe_run(run_id, cx);
        }
        cx.notify();
    }

    pub fn rl_fetch_run_metrics(&mut self, run_id: String, cx: &mut Context<Self>) {
        if self.hold_loading {
            return;
        }
        let id = run_id.clone();
        self.fetch_rl(
            cx,
            move |api| api.rl_run_metrics(&id),
            move |this, r, _| {
                if this.rl.active_run_id.as_deref() == Some(run_id.as_str())
                    && let Ok(metrics) = r
                {
                    merge_rl_metrics(&mut this.rl.active_metrics, metrics);
                }
            },
        );
    }

    pub fn rl_stop_run(&mut self, run_id: String, cx: &mut Context<Self>) {
        if self.hold_loading || !self.rl.busy_runs.insert(run_id.clone()) {
            return;
        }
        let id = run_id.clone();
        cx.notify();
        self.fetch_rl(
            cx,
            move |api| api.stop_rl_run(&id),
            move |this, r, cx| {
                this.rl.busy_runs.remove(&run_id);
                match r {
                    Ok(run) => {
                        let name = run.name.clone();
                        if let Some(list) = this.rl.runs.ready_mut() {
                            upsert_run(list, run);
                        }
                        this.toast(Tone::Neutral, format!("Stopped {name}"), None, cx);
                    }
                    Err(e) => {
                        this.toast(Tone::Danger, "Could not stop RL run", Some(e.message.into()), cx);
                    }
                }
            },
        );
    }

    pub fn rl_delete_run(&mut self, run_id: String, cx: &mut Context<Self>) {
        if self.hold_loading || !self.rl.busy_runs.insert(run_id.clone()) {
            return;
        }
        let id = run_id.clone();
        cx.notify();
        self.fetch_rl(
            cx,
            move |api| api.delete_rl_run(&id),
            move |this, r, cx| {
                this.rl.busy_runs.remove(&run_id);
                match r {
                    Ok(()) => {
                        if let Some(list) = this.rl.runs.ready_mut() {
                            list.retain(|r| r.id != run_id);
                        }
                        if this.rl.active_run_id.as_deref() == Some(run_id.as_str()) {
                            this.rl.active_run_id =
                                this.rl.runs.ready().and_then(|l| l.first()).map(|r| r.id.clone());
                            this.rl.active_metrics = None;
                            this.rl.events = None;
                        }
                        this.toast(Tone::Neutral, "Deleted RL run", None, cx);
                    }
                    Err(e) => {
                        this.toast(Tone::Danger, "Could not delete RL run", Some(e.message.into()), cx);
                    }
                }
            },
        );
    }

    pub fn rl_delete_policy(&mut self, policy_id: String, cx: &mut Context<Self>) {
        if self.hold_loading || !self.rl.busy_policies.insert(policy_id.clone()) {
            return;
        }
        let id = policy_id.clone();
        cx.notify();
        self.fetch_rl(
            cx,
            move |api| api.delete_rl_policy(&id),
            move |this, r, cx| {
                this.rl.busy_policies.remove(&policy_id);
                match r {
                    Ok(()) => {
                        if let Some(list) = this.rl.policies.ready_mut() {
                            list.retain(|p| p.id != policy_id);
                        }
                        this.rl_refresh_base_models(cx);
                        this.toast(Tone::Neutral, "Deleted RL policy", None, cx);
                    }
                    Err(e) => {
                        this.toast(Tone::Danger, "Could not delete RL policy", Some(e.message.into()), cx);
                    }
                }
            },
        );
    }

    fn rl_refresh_base_models(&mut self, cx: &mut Context<Self>) {
        self.fetch_rl(
            cx,
            |api| api.rl_base_models(),
            |this, r, _| {
                if let Ok(list) = r {
                    this.rl.base_models = Load::Ready(list);
                }
            },
        );
    }

    fn rl_refresh_policies(&mut self, cx: &mut Context<Self>) {
        self.fetch_rl(
            cx,
            |api| api.rl_policies(),
            |this, r, _| {
                if let Ok(list) = r {
                    this.rl.policies = Load::Ready(list);
                }
            },
        );
    }

    fn rl_refresh_runs(&mut self, cx: &mut Context<Self>) {
        self.fetch_rl(
            cx,
            |api| api.rl_runs(),
            |this, r, cx| {
                if let Ok(mut list) = r {
                    let mut newly_terminal = false;
                    if let Some(prev) = this.rl.runs.ready() {
                        for next in &mut list {
                            let Some(old) = prev.iter().find(|p| p.id == next.id) else {
                                continue;
                            };
                            if old.status.is_terminal() && !next.status.is_terminal() {
                                *next = old.clone();
                            } else if next.status.is_terminal() && !old.status.is_terminal() {
                                newly_terminal = true;
                            } else if !next.status.is_terminal() && old.iteration > next.iteration {
                                next.iteration = old.iteration;
                                if old.mean_return.is_some() {
                                    next.mean_return = old.mean_return;
                                }
                                next.best_return = match (old.best_return, next.best_return) {
                                    (Some(a), Some(b)) => Some(a.max(b)),
                                    (a, b) => a.or(b),
                                };
                                if !old.env_scores.is_empty() {
                                    next.env_scores = old.env_scores.clone();
                                }
                            }
                        }
                    }
                    this.rl.runs = Load::Ready(list);
                    if newly_terminal {
                        this.rl_refresh_policies(cx);
                        this.rl_refresh_base_models(cx);
                    }
                }
            },
        );
    }

    fn rl_subscribe_run(&mut self, run_id: String, cx: &mut Context<Self>) {
        if self.frozen || self.hold_loading || self.rl.subscribing.as_deref() == Some(run_id.as_str()) {
            return;
        }
        self.rl.subscribing = Some(run_id.clone());
        let id = run_id.clone();
        self.fetch_rl(
            cx,
            move |api| api.rl_run_events(&id),
            move |this, r, cx| {
                if this.rl.subscribing.as_deref() == Some(run_id.as_str()) {
                    this.rl.subscribing = None;
                }
                if let Ok(sub) = r
                    && this.rl.active_run_id.as_deref() == Some(run_id.as_str())
                {
                    this.rl.events = Some((run_id.clone(), sub));
                    this.rl_refresh_runs(cx);
                    this.rl_fetch_run_metrics(run_id, cx);
                }
            },
        );
    }

    /// Called from the app's 100 ms pump: drains live RL SSE events and refreshes completed runs/policies.
    pub fn rl_pump(&mut self, tick: u64, cx: &mut Context<Self>) -> bool {
        if !self.rl_on() {
            self.rl.events = None;
            self.rl.subscribing = None;
            return false;
        }
        let mut changed = false;
        let mut ended = false;
        let mut completed_id: Option<String> = None;
        let stream_id = self.rl.events.as_ref().map(|(id, _)| id.clone());
        if let Some(run_id) = stream_id.as_deref() {
            loop {
                let ev = match self.rl.events.as_ref().map(|(_, rx)| rx.try_recv()) {
                    Some(Ok(ev)) => ev,
                    Some(Err(TryRecvError::Empty)) | None => break,
                    Some(Err(TryRecvError::Disconnected)) => {
                        ended = true;
                        break;
                    }
                };
                changed = true;
                self.apply_rl_event(run_id, ev, &mut completed_id, cx);
            }
        }
        if ended || completed_id.is_some() {
            self.rl.events = None;
            if let Some(rid) = completed_id {
                self.rl_refresh_runs(cx);
                self.rl_refresh_policies(cx);
                self.rl_refresh_base_models(cx);
                self.rl_fetch_run_metrics(rid, cx);
            } else if ended && let Some(rid) = stream_id {
                self.rl_refresh_runs(cx);
                self.rl_fetch_run_metrics(rid, cx);
            }
        }
        if self.route == Route::Rl
            && tick.is_multiple_of(20)
            && self.rl.events.is_none()
            && self.rl.subscribing.is_none()
            && let Some(active) = self.rl.active_run().filter(|r| !r.status.is_terminal())
        {
            let id = active.id.clone();
            self.rl_subscribe_run(id, cx);
        }
        changed
    }

    fn apply_rl_event(
        &mut self,
        run_id: &str,
        ev: RlEvent,
        completed_id: &mut Option<String>,
        cx: &mut Context<Self>,
    ) {
        let run_mut = self.rl.runs.ready_mut().and_then(|l| l.iter_mut().find(|r| r.id == run_id));
        match ev {
            RlEvent::Status(s) => {
                if let Some(r) = run_mut {
                    r.status = match s.status {
                        RunStatus::Queued => RlRunStatus::Queued,
                        RunStatus::Running | RunStatus::Stopping => RlRunStatus::Running,
                        RunStatus::Completed => RlRunStatus::Done,
                        RunStatus::Failed => RlRunStatus::Failed,
                        RunStatus::Stopped => RlRunStatus::Stopped,
                    };
                    match s.status {
                        RunStatus::Completed => r.phase = RlRunPhase::Done,
                        RunStatus::Failed => {
                            r.phase = RlRunPhase::Failed;
                            if s.error.is_some() {
                                r.error = s.error.clone();
                            }
                        }
                        RunStatus::Stopped => r.phase = RlRunPhase::Stopped,
                        RunStatus::Queued | RunStatus::Running | RunStatus::Stopping => {}
                    }
                }
                if !s.status.is_active() {
                    *completed_id = Some(run_id.to_string());
                }
            }
            RlEvent::Phase(p) => {
                if let Some(r) = run_mut {
                    r.phase = p.phase;
                    if p.detail.is_some() {
                        r.phase_detail = p.detail;
                    }
                    if p.transfer.is_some() {
                        r.transfer = p.transfer;
                    }
                }
            }
            RlEvent::Iteration(it) => {
                if let Some(r) = run_mut {
                    if it.iteration >= r.iteration {
                        r.iteration = it.iteration;
                        r.total_iterations = it.total_iterations;
                        r.mean_return = Some(it.mean_return);
                    }
                    r.best_return = Some(r.best_return.map_or(it.mean_return, |b| b.max(it.mean_return)));
                }
                if self.rl.active_run_id.as_deref() == Some(run_id) {
                    let metrics = self.rl.active_metrics.get_or_insert_with(|| RlRunMetrics {
                        run_id: run_id.to_string(),
                        iterations: Vec::new(),
                        env_scores: Vec::new(),
                    });
                    if let Some(slot) =
                        metrics.iterations.iter_mut().find(|prev| prev.iteration == it.iteration)
                    {
                        *slot = it;
                    } else {
                        let pos = metrics.iterations.partition_point(|prev| prev.iteration < it.iteration);
                        metrics.iterations.insert(pos, it);
                    }
                }
            }
            RlEvent::EnvEval(ev) => {
                if let Some(r) = run_mut {
                    r.env_scores = ev.scores.clone();
                }
                if self.rl.active_run_id.as_deref() == Some(run_id)
                    && let Some(m) = self.rl.active_metrics.as_mut()
                {
                    m.env_scores = ev.scores;
                }
            }
            RlEvent::Done(d) => {
                let name = if let Some(r) = run_mut {
                    r.status = RlRunStatus::Done;
                    r.phase = RlRunPhase::Done;
                    if d.mean_return.is_some() {
                        r.mean_return = d.mean_return;
                    }
                    if d.best_return.is_some() {
                        r.best_return = d.best_return;
                    }
                    if d.policy_id.is_some() {
                        r.policy_id = d.policy_id.clone();
                    }
                    r.name.clone()
                } else {
                    run_id.to_string()
                };
                *completed_id = Some(run_id.to_string());
                let detail = d.policy_id.map(|p| format!("Saved policy {p}").into());
                self.toast(Tone::Success, format!("{name} finished"), detail, cx);
            }
            RlEvent::Failed(f) => {
                let name = if let Some(r) = run_mut {
                    r.status = RlRunStatus::Failed;
                    r.phase = RlRunPhase::Failed;
                    r.error = Some(f.error.clone());
                    r.name.clone()
                } else {
                    run_id.to_string()
                };
                *completed_id = Some(run_id.to_string());
                self.toast(Tone::Danger, format!("{name} failed"), Some(f.error.into()), cx);
            }
            RlEvent::Stopped => {
                if let Some(r) = run_mut {
                    r.status = RlRunStatus::Stopped;
                    r.phase = RlRunPhase::Stopped;
                }
                *completed_id = Some(run_id.to_string());
            }
        }
    }
}
