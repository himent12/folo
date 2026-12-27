//! RL data fetching, agent environment synthesis, preview decoding, training launch,
//! live SSE streaming, and backend-switch cleanup.

use folo_ui::{Context, Window};

use crate::api::*;
use crate::app::{Cx, FoloApp, Route};
use crate::store::{Load, drain_rx, upsert_by_id, world_frame_image};
use crate::ui::Tone;

use super::state::{RlState, RlTab};

fn upsert_run(runs: &mut Vec<RlRun>, run: RlRun) {
    upsert_by_id(runs, run, |r| r.id.as_str(), true);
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
        self.store.has_feature(FEATURE_RL)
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

    fn rl_fetch_if_needed<T: Send + 'static>(
        &mut self,
        slot: fn(&mut RlState) -> &mut Load<T>,
        req: fn(&dyn Backend) -> ApiResult<T>,
        done: impl FnOnce(&mut Self, ApiResult<T>, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) {
        if slot(&mut self.rl).needs_fetch() {
            *slot(&mut self.rl) = Load::Loading;
            self.fetch_rl(cx, req, done);
        }
    }

    fn rl_busy_op<T: Send + 'static>(
        &mut self,
        id: String,
        set: fn(&mut RlState) -> &mut std::collections::HashSet<String>,
        err_title: &'static str,
        call: impl FnOnce(&dyn Backend) -> ApiResult<T> + Send + 'static,
        on_ok: impl FnOnce(&mut Self, T, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) {
        if self.hold_loading || !set(&mut self.rl).insert(id.clone()) {
            return;
        }
        cx.notify();
        self.fetch_rl(cx, call, move |this, r, cx| {
            set(&mut this.rl).remove(&id);
            match r {
                Ok(v) => on_ok(this, v, cx),
                Err(e) => this.toast_detail(Tone::Danger, err_title, e.message, cx),
            }
        });
    }

    /// Drops cached RL state, closes any SSE stream, and releases preview textures.
    pub fn clear_rl(&mut self, cx: &mut Cx<'_>) {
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
        self.rl.agents.reset_unreachable();
        self.rl.base_models.reset_unreachable();
        self.rl.envs.reset_unreachable();
        self.rl.runs.reset_unreachable();
        self.rl.policies.reset_unreachable();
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
    pub fn open_rl_for_base(&mut self, base_model_id: String, window: &mut Window, cx: &mut Cx<'_>) {
        self.rl.selected_base_id = Some(base_model_id);
        self.rl.on_base_model_changed();
        self.rl.tab = RlTab::Studio;
        self.rl.gen_error = None;
        self.rl.run_error = None;
        self.navigate(Route::Rl, window, cx);
    }

    /// Loads RL agents, base models, environments, runs, and policies once `rl` is advertised.
    pub fn ensure_rl(&mut self, cx: &mut Cx<'_>) {
        if !self.rl_on() || self.hold_loading {
            return;
        }
        self.rl_fetch_if_needed(
            |s| &mut s.agents,
            Backend::rl_agents,
            |this, r, _| {
                if let Ok(list) = &r {
                    this.sync_default_rl_agent(list);
                }
                this.rl.agents = r.into();
            },
            cx,
        );
        self.rl_fetch_if_needed(
            |s| &mut s.base_models,
            Backend::rl_base_models,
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
            cx,
        );
        if self.rl.envs.needs_fetch() {
            self.rl_fetch_if_needed(
                |s| &mut s.envs,
                Backend::rl_envs,
                |this, r, cx| {
                    let ids: Vec<String> =
                        r.as_ref().map_or_else(|_| Vec::new(), |l| l.iter().map(|e| e.id.clone()).collect());
                    this.rl.envs = r.into();
                    if !ids.is_empty()
                        && !this.rl.env_selection_touched
                        && this.rl.selected_env_ids.is_empty()
                    {
                        this.rl.select_default_env();
                    }
                    for id in ids {
                        this.rl_ensure_env_preview(id, cx);
                    }
                },
                cx,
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
        self.rl_fetch_if_needed(
            |s| &mut s.runs,
            Backend::rl_runs,
            |this, r, cx| {
                if let Ok(list) = &r
                    && this.rl.active_run_id.is_none()
                {
                    this.rl.active_run_id = list
                        .iter()
                        .find(|run| !run.status.is_terminal())
                        .or_else(|| list.first())
                        .map(|run| run.id.clone());
                }
                let ok = r.is_ok();
                this.rl.runs = r.into();
                if ok && let Some(rid) = this.rl.active_run_id.clone() {
                    this.rl_fetch_run_metrics(rid, cx);
                }
            },
            cx,
        );
        self.rl_fetch_if_needed(
            |s| &mut s.policies,
            Backend::rl_policies,
            |this, r, _| this.rl.policies = r.into(),
            cx,
        );
    }

    pub fn rl_set_tab(&mut self, tab: RlTab, cx: &mut Cx<'_>) {
        self.rl.tab = tab;
        cx.notify();
    }

    pub fn rl_ensure_env_preview(&mut self, env_id: String, cx: &mut Cx<'_>) {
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
    pub fn rl_generate_envs(&mut self, cx: &mut Cx<'_>) {
        if self.hold_loading || self.rl.generating {
            return;
        }
        let err = if self.rl.selected_base().is_none() {
            Some("Select a base model first.".into())
        } else if let Some(agent) = self.rl.selected_agent() {
            (!agent.available).then(|| {
                agent
                    .hint
                    .clone()
                    .unwrap_or_else(|| format!("{} is not available on this server.", agent.name))
            })
        } else {
            Some("No coding agent available on this server.".into())
        };
        if let Some(msg) = err {
            self.rl.gen_error = Some(msg);
            return cx.notify();
        }
        let (base, agent) =
            (self.rl.selected_base().unwrap().clone(), self.rl.selected_agent().unwrap().clone());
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
                        this.toast_detail(
                            Tone::Success,
                            format!("Generated {new_count} RL environments"),
                            format!("Designed by {agent_name}"),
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

    pub fn rl_delete_env(&mut self, env_id: String, cx: &mut Cx<'_>) {
        let req_id = env_id.clone();
        self.rl_busy_op(
            env_id.clone(),
            |s| &mut s.busy_envs,
            "Could not delete environment",
            move |api| api.delete_rl_env(&req_id),
            move |this, (), cx| {
                if let Some(list) = this.rl.envs.ready_mut() {
                    list.retain(|e| e.id != env_id);
                }
                this.rl.selected_env_ids.remove(&env_id);
                this.rl.previews.remove(&env_id);
                if let Some(img) = this.rl.preview_images.remove(&env_id) {
                    cx.drop_image(img, None);
                }
                this.toast(Tone::Neutral, "Deleted RL environment", None, cx);
            },
            cx,
        );
    }

    /// Launches a multi-environment RL training run from the current Studio configuration.
    pub fn rl_start_run(&mut self, cx: &mut Cx<'_>) {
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

    pub fn rl_select_run(&mut self, run_id: String, cx: &mut Cx<'_>) {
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

    pub fn rl_fetch_run_metrics(&mut self, run_id: String, cx: &mut Cx<'_>) {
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

    pub fn rl_stop_run(&mut self, run_id: String, cx: &mut Cx<'_>) {
        let req_id = run_id.clone();
        self.rl_busy_op(
            run_id,
            |s| &mut s.busy_runs,
            "Could not stop RL run",
            move |api| api.stop_rl_run(&req_id),
            |this, run, cx| {
                let name = run.name.clone();
                if let Some(list) = this.rl.runs.ready_mut() {
                    upsert_run(list, run);
                }
                this.toast(Tone::Neutral, format!("Stopped {name}"), None, cx);
            },
            cx,
        );
    }

    pub fn rl_delete_run(&mut self, run_id: String, cx: &mut Cx<'_>) {
        let req_id = run_id.clone();
        self.rl_busy_op(
            run_id.clone(),
            |s| &mut s.busy_runs,
            "Could not delete RL run",
            move |api| api.delete_rl_run(&req_id),
            move |this, (), cx| {
                if let Some(list) = this.rl.runs.ready_mut() {
                    list.retain(|r| r.id != run_id);
                }
                if this.rl.active_run_id.as_deref() == Some(run_id.as_str()) {
                    this.rl.active_run_id =
                        this.rl.runs.ready().and_then(|l| l.first()).map(|r| r.id.clone());
                    (this.rl.active_metrics, this.rl.events) = (None, None);
                }
                this.toast(Tone::Neutral, "Deleted RL run", None, cx);
            },
            cx,
        );
    }

    pub fn rl_delete_policy(&mut self, policy_id: String, cx: &mut Cx<'_>) {
        let req_id = policy_id.clone();
        self.rl_busy_op(
            policy_id.clone(),
            |s| &mut s.busy_policies,
            "Could not delete RL policy",
            move |api| api.delete_rl_policy(&req_id),
            move |this, (), cx| {
                if let Some(list) = this.rl.policies.ready_mut() {
                    list.retain(|p| p.id != policy_id);
                }
                this.rl_refresh_base_models(cx);
                this.toast(Tone::Neutral, "Deleted RL policy", None, cx);
            },
            cx,
        );
    }

    fn rl_refresh_slot<T: Send + 'static>(
        &mut self,
        slot: fn(&mut RlState) -> &mut Load<T>,
        req: fn(&dyn Backend) -> ApiResult<T>,
        cx: &mut Context<Self>,
    ) {
        self.fetch_rl(cx, req, move |this, r, _| {
            if let Ok(list) = r {
                *slot(&mut this.rl) = Load::Ready(list);
            }
        });
    }

    fn rl_refresh_base_models(&mut self, cx: &mut Cx<'_>) {
        self.rl_refresh_slot(|s| &mut s.base_models, Backend::rl_base_models, cx);
    }

    fn rl_refresh_policies(&mut self, cx: &mut Cx<'_>) {
        self.rl_refresh_slot(|s| &mut s.policies, Backend::rl_policies, cx);
    }

    fn rl_refresh_runs(&mut self, cx: &mut Cx<'_>) {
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

    fn rl_subscribe_run(&mut self, run_id: String, cx: &mut Cx<'_>) {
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
    pub fn rl_pump(&mut self, tick: u64, cx: &mut Cx<'_>) -> bool {
        if !self.rl_on() {
            self.rl.events = None;
            self.rl.subscribing = None;
            return false;
        }
        let mut completed_id: Option<String> = None;
        let stream_id = self.rl.events.as_ref().map(|(id, _)| id.clone());
        let mut events = Vec::new();
        let (changed, ended) =
            self.rl.events.as_ref().map_or((false, false), |(_, rx)| drain_rx(rx, |ev| events.push(ev)));
        if let Some(run_id) = stream_id.as_deref() {
            for ev in events {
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
        cx: &mut Cx<'_>,
    ) {
        let run_mut = self.rl.runs.ready_mut().and_then(|l| l.iter_mut().find(|r| r.id == run_id));
        match ev {
            RlEvent::Status(s) => {
                if let Some(r) = run_mut {
                    (r.status, r.phase) = match s.status {
                        RunStatus::Queued => (RlRunStatus::Queued, r.phase),
                        RunStatus::Running | RunStatus::Stopping => (RlRunStatus::Running, r.phase),
                        RunStatus::Completed => (RlRunStatus::Done, RlRunPhase::Done),
                        RunStatus::Failed => {
                            if s.error.is_some() {
                                r.error = s.error.clone();
                            }
                            (RlRunStatus::Failed, RlRunPhase::Failed)
                        }
                        RunStatus::Stopped => (RlRunStatus::Stopped, RlRunPhase::Stopped),
                    };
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
                        (r.iteration, r.total_iterations, r.mean_return) =
                            (it.iteration, it.total_iterations, Some(it.mean_return));
                    }
                    r.best_return = Some(r.best_return.map_or(it.mean_return, |b| b.max(it.mean_return)));
                }
                if self.rl.active_run_id.as_deref() == Some(run_id) {
                    let m = self.rl.active_metrics.get_or_insert_with(|| RlRunMetrics {
                        run_id: run_id.to_string(),
                        iterations: Vec::new(),
                        env_scores: Vec::new(),
                    });
                    if let Some(slot) = m.iterations.iter_mut().find(|p| p.iteration == it.iteration) {
                        *slot = it;
                    } else {
                        let pos = m.iterations.partition_point(|p| p.iteration < it.iteration);
                        m.iterations.insert(pos, it);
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
                let name = run_mut.map_or_else(
                    || run_id.to_string(),
                    |r| {
                        (r.status, r.phase) = (RlRunStatus::Done, RlRunPhase::Done);
                        r.mean_return = d.mean_return.or(r.mean_return);
                        r.best_return = d.best_return.or(r.best_return);
                        if d.policy_id.is_some() {
                            r.policy_id = d.policy_id.clone();
                        }
                        r.name.clone()
                    },
                );
                *completed_id = Some(run_id.to_string());
                self.toast(
                    Tone::Success,
                    format!("{name} finished"),
                    d.policy_id.map(|p| format!("Saved policy {p}").into()),
                    cx,
                );
            }
            RlEvent::Failed(f) => {
                let name = run_mut.map_or_else(
                    || run_id.to_string(),
                    |r| {
                        (r.status, r.phase, r.error) =
                            (RlRunStatus::Failed, RlRunPhase::Failed, Some(f.error.clone()));
                        r.name.clone()
                    },
                );
                *completed_id = Some(run_id.to_string());
                self.toast_detail(Tone::Danger, format!("{name} failed"), f.error, cx);
            }
            RlEvent::Stopped => {
                if let Some(r) = run_mut {
                    (r.status, r.phase) = (RlRunStatus::Stopped, RlRunPhase::Stopped);
                }
                *completed_id = Some(run_id.to_string());
            }
        }
    }
}
