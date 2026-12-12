//! World Models data loading, interactive session actions, counterfactual branching rollouts,
//! and dataset/run/model mutations.

use std::collections::HashSet;
use std::sync::Arc;

use folo_ui::{BackgroundExecutor, Context, RenderImage};

use crate::api::*;
use crate::app::{FoloApp, Route};
use crate::store::{Load, world_frame_image};
use crate::ui::Tone;

use super::state::{WorldBranchPreview, WorldRolloutView, WorldTab, is_world_vae};

/// Extracts the frame cache key `{key}` from a session frame URL `/api/world/sessions/{id}/frames/{key}`.
pub fn frame_key_from_url(url: &str) -> Option<String> {
    url.rsplit('/').next().filter(|s| !s.is_empty()).map(str::to_string)
}

/// Snaps a model's default denoise steps to the discrete Playground selector options `{1, 2, 4}`.
pub(super) fn snap_denoise_steps(steps: u32) -> u32 {
    if steps <= 1 {
        1
    } else if steps <= 2 {
        2
    } else {
        4
    }
}

/// Maps an unknown/forward-compat ODE solver to `Euler` before sending requests to the server.
pub(super) fn sanitize_solver(solver: WorldOdeSolver) -> WorldOdeSolver {
    match solver {
        WorldOdeSolver::Unknown => WorldOdeSolver::Euler,
        other => other,
    }
}

/// RAII adoption guard for a newly created server session.
///
/// If the session is never adopted into `WorldState` (because `epoch`, `session_seq`, or
/// `backend_gen` changed, or the app closed before the UI callback ran), `Drop` fires a
/// best-effort `world_delete_session` on the exact backend that created it.
struct CreatedWorldSession {
    session: Option<WorldSession>,
    api: Arc<dyn Backend>,
    frame: ApiResult<Arc<RenderImage>>,
    bg: BackgroundExecutor,
}

impl CreatedWorldSession {
    fn adopt(mut self) -> (WorldSession, Arc<dyn Backend>, ApiResult<Arc<RenderImage>>) {
        let session = self.session.take().expect("created world session not yet adopted");
        let api = self.api.clone();
        let frame = std::mem::replace(&mut self.frame, Err(ApiError::new("internal", "adopted")));
        (session, api, frame)
    }

    fn take_image(&mut self) -> Option<Arc<RenderImage>> {
        std::mem::replace(&mut self.frame, Err(ApiError::new("internal", "discarded"))).ok()
    }
}

impl Drop for CreatedWorldSession {
    fn drop(&mut self) {
        if let Some(sess) = self.session.take() {
            let api = self.api.clone();
            let id = sess.id;
            self.bg
                .spawn(async move {
                    let _ = api.world_delete_session(&id);
                })
                .detach();
        }
    }
}

/// Builds 3–4 deterministic 4-step counterfactual action branches for the given action space.
pub fn build_counterfactual_branches(space: &WorldActionSpace) -> Vec<(String, Vec<WorldAction>)> {
    const HORIZON: usize = 4;
    match space {
        WorldActionSpace::Discrete { names } => {
            if names.is_empty() {
                return vec![("No-op".into(), vec![WorldAction::Discrete(0); HORIZON])];
            }
            let max_branches = names.len().min(4);
            (0..max_branches)
                .map(|idx| {
                    let label = names.get(idx).cloned().unwrap_or_else(|| format!("Action {idx}"));
                    (format!("{label} ×{HORIZON}"), vec![WorldAction::Discrete(idx as u32); HORIZON])
                })
                .collect()
        }
        WorldActionSpace::Continuous { dim, low, high, .. } => {
            let n = (*dim as usize).max(1);
            let clamp_axis = |i: usize, v: f32| {
                let lo = low.get(i).copied().unwrap_or(-1.0);
                let hi = high.get(i).copied().unwrap_or(1.0);
                v.clamp(lo, hi)
            };
            let make = |a0: f32, a1: f32| {
                let mut v = vec![0.0f32; n];
                v[0] = clamp_axis(0, a0);
                if n > 1 {
                    v[1] = clamp_axis(1, a1);
                }
                vec![WorldAction::Continuous(v); HORIZON]
            };
            vec![
                ("Steer Left ×4".into(), make(-0.8, 0.6)),
                ("Straight ×4".into(), make(0.0, 0.8)),
                ("Steer Right ×4".into(), make(0.8, 0.6)),
            ]
        }
        WorldActionSpace::Unknown => Vec::new(),
    }
}

fn decode_session_frame(
    api: &dyn Backend,
    session_id: &str,
    frame: &WorldStepFrame,
) -> ApiResult<Arc<RenderImage>> {
    let key =
        frame.url.as_deref().and_then(frame_key_from_url).ok_or_else(|| {
            ApiError::new("bad_response", "World session response did not include a frame URL")
        })?;
    let data = api.world_session_frame(session_id, &key)?;
    world_frame_image(data)
        .ok_or_else(|| ApiError::new("bad_response", "Could not decode world session frame image"))
}

fn spawn_delete_world_session(api: Arc<dyn Backend>, id: String, cx: &mut Context<FoloApp>) {
    cx.background_executor()
        .spawn(async move {
            let _ = api.world_delete_session(&id);
        })
        .detach();
}

fn infer_env_for_model(model: &WorldModel) -> &'static str {
    let lower = model.name.to_ascii_lowercase();
    if lower.contains("breakout") {
        "breakout"
    } else if lower.contains("drive") || matches!(model.action_space, WorldActionSpace::Continuous { .. }) {
        "drive"
    } else {
        "arena"
    }
}

impl FoloApp {
    /// True when the connected server advertises the `world_models` feature.
    pub fn world_on(&self) -> bool {
        self.store.features.iter().any(|f| f == FEATURE_WORLD_MODELS)
    }

    /// True when server capabilities explicitly advertise mixed precision (AMP) support.
    pub fn world_amp_available(&self) -> bool {
        self.store.capabilities.as_ref().is_some_and(|c| c.amp.available)
    }

    /// Closes any active Playground session on its originating backend, drops GPU textures, and
    /// bumps `session_seq` + `rollout_seq` so in-flight requests are discarded cleanly.
    pub(super) fn world_invalidate_session(&mut self, cx: &mut Context<Self>) {
        if let Some(sess) = self.world.session.take() {
            let api = self.world.session_backend.take().unwrap_or_else(|| self.store.api.clone());
            spawn_delete_world_session(api, sess.id, cx);
        } else {
            self.world.session_backend = None;
        }
        for img in self.world.take_textures() {
            cx.drop_image(img, None);
        }
        self.world.session_seq += 1;
        self.world.rollout_seq += 1;
        self.world.session_busy = false;
        self.world.session_error = None;
        self.world.rollout_busy = false;
        self.world.rollout_error = None;
        self.world.last_reward = None;
        self.world.last_done = None;
        self.world.last_latency_ms = None;
        self.world.latency_history.clear();
        self.world.reward_history.clear();
    }

    /// Drops cached World Models state, closes any live server session on its originating backend,
    /// and releases GPU textures (on backend switch or Retry).
    pub fn clear_world(&mut self, cx: &mut Context<Self>) {
        if let Some(sess) = self.world.session.take() {
            let api = self.world.session_backend.take().unwrap_or_else(|| self.store.api.clone());
            spawn_delete_world_session(api, sess.id, cx);
        } else {
            self.world.session_backend = None;
        }
        let textures = self.world.take_textures();
        if !textures.is_empty() {
            cx.defer(move |cx| {
                for img in textures {
                    cx.drop_image(img, None);
                }
            });
        }
        let next_epoch = self.world.epoch + 1;
        let tab = self.world.tab;
        self.world = super::WorldState { epoch: next_epoch, tab, ..Default::default() };
    }

    /// Resets unreachable World loads after a reconnect.
    pub fn forget_unreachable_world(&mut self) {
        fn reset<T>(l: &mut Load<T>) {
            if l.error().is_some_and(|e| e.code == "server_unreachable") {
                *l = Load::Idle;
            }
        }
        reset(&mut self.world.envs);
        reset(&mut self.world.datasets);
        reset(&mut self.world.runs);
        reset(&mut self.world.models);
        self.world.episodes.retain(|_, l| !l.error().is_some_and(|e| e.code == "server_unreachable"));
        self.world.run_metrics.retain(|_, l| !l.error().is_some_and(|e| e.code == "server_unreachable"));
        self.world.eval_reports.retain(|_, l| !l.error().is_some_and(|e| e.code == "server_unreachable"));
    }

    pub fn after_world_navigate(&mut self) {
        if self.route != Route::World {
            self.world.synth_form = None;
            self.world.new_run_form = None;
        }
    }

    /// Loads envs, datasets, runs, and models once the server advertises `world_models`.
    pub fn ensure_world(&mut self, cx: &mut Context<Self>) {
        if !self.world_on() || self.hold_loading {
            return;
        }
        if self.cloud_on() {
            self.ensure_cloud(cx);
        }
        let epoch = self.world.epoch;
        if self.world.envs.needs_fetch() {
            self.world.envs = Load::Loading;
            self.fetch(
                cx,
                |api| api.world_envs(),
                move |this, r, _| {
                    if this.world.epoch == epoch {
                        this.world.envs = r.into();
                    }
                },
            );
        }
        if self.world.datasets.needs_fetch() {
            self.world.datasets = Load::Loading;
            self.fetch(
                cx,
                |api| api.world_datasets(),
                move |this, r, cx| {
                    if this.world.epoch != epoch {
                        return;
                    }
                    if let Ok(list) = &r
                        && this.world.selected_dataset_id.is_none()
                        && let Some(first) = list.datasets.first()
                    {
                        this.world.selected_dataset_id = Some(first.id.clone());
                    }
                    this.world.datasets = r.into();
                    if let Some(ds_id) = this.world.selected_dataset_id.clone() {
                        this.ensure_world_episodes(&ds_id, cx);
                    }
                },
            );
        }
        if self.world.runs.needs_fetch() {
            self.world.runs = Load::Loading;
            self.fetch(
                cx,
                |api| api.world_runs(),
                move |this, r, cx| {
                    if this.world.epoch != epoch {
                        return;
                    }
                    if let Ok(list) = &r
                        && this.world.selected_run_id.is_none()
                        && let Some(first) = list.runs.first()
                    {
                        this.world.selected_run_id = Some(first.id.clone());
                    }
                    this.world.runs = r.into();
                    if let Some(run_id) = this.world.selected_run_id.clone() {
                        this.ensure_world_run_metrics(&run_id, cx);
                    }
                },
            );
        }
        if self.world.models.needs_fetch() {
            self.world.models = Load::Loading;
            self.fetch(
                cx,
                |api| api.world_models(),
                move |this, r, _| {
                    if this.world.epoch != epoch {
                        return;
                    }
                    if let Ok(list) = &r
                        && this.world.selected_model_id.is_none()
                        && let Some(first) = list.models.iter().find(|m| !is_world_vae(m))
                    {
                        this.world.selected_model_id = Some(first.id.clone());
                        if this.world.active_run_source.is_none() {
                            this.world.selected_env = infer_env_for_model(first).into();
                            this.world.solver = sanitize_solver(first.solver);
                            this.world.denoise_steps = snap_denoise_steps(first.denoise_steps);
                            this.world.reset_continuous_for(&first.action_space);
                        }
                        if this.world.selected_model_detail_id.is_none() {
                            this.world.selected_model_detail_id = Some(first.id.clone());
                        }
                    }
                    this.world.models = r.into();
                },
            );
        }
    }

    /// Called from the app's 100 ms pump: polls active world training runs every 2 s and stops
    /// automatically once no runs remain active.
    pub fn world_pump(&mut self, tick: u64, cx: &mut Context<Self>) -> bool {
        if !self.world_on() || self.hold_loading {
            return false;
        }
        if tick.is_multiple_of(20) && self.world.has_active_run() {
            self.poll_world_active_runs(cx);
        }
        false
    }

    /// Polls `world_runs` in place while any run is active; refreshes metrics for active or newly
    /// finished runs and refreshes `world.models` when any run transitions to a terminal state.
    pub fn poll_world_active_runs(&mut self, cx: &mut Context<Self>) {
        if !self.world_on() || self.hold_loading || self.world.runs_polling {
            return;
        }
        if !self.world.has_active_run() {
            return;
        }
        self.world.runs_polling = true;
        let epoch = self.world.epoch;
        self.fetch(
            cx,
            |api| api.world_runs(),
            move |this, r, cx| {
                if this.world.epoch != epoch {
                    return;
                }
                this.world.runs_polling = false;
                let Ok(next_list) = r else {
                    return;
                };
                let prev_active: HashSet<String> = this
                    .world
                    .runs
                    .ready()
                    .map(|l| l.runs.iter().filter(|r| r.status.is_active()).map(|r| r.id.clone()).collect())
                    .unwrap_or_default();
                let newly_terminal: Vec<String> = next_list
                    .runs
                    .iter()
                    .filter(|r| prev_active.contains(&r.id) && !r.status.is_active())
                    .map(|r| r.id.clone())
                    .collect();
                this.world.runs = Load::Ready(next_list);
                if !newly_terminal.is_empty() {
                    this.refresh_world_models(cx);
                }
                if let Some(sel_id) = this.world.selected_run_id.clone() {
                    let sel_finished = newly_terminal.iter().any(|id| id == &sel_id);
                    let sel_active = this
                        .world
                        .runs
                        .ready()
                        .and_then(|l| l.runs.iter().find(|r| r.id == sel_id))
                        .is_some_and(|r| r.status.is_active());
                    if sel_finished || sel_active {
                        this.refresh_world_run_metrics(&sel_id, cx);
                    }
                }
            },
        );
    }

    /// Refreshes `world_run_metrics` for `run_id` in place without flashing a loading skeleton.
    pub(super) fn refresh_world_run_metrics(&mut self, run_id: &str, cx: &mut Context<Self>) {
        if !self.world_on() || self.hold_loading || !self.world.metrics_polling.insert(run_id.to_string()) {
            return;
        }
        let id = run_id.to_string();
        let key = id.clone();
        let epoch = self.world.epoch;
        self.fetch(
            cx,
            move |api| api.world_run_metrics(&id),
            move |this, r, _| {
                if this.world.epoch != epoch {
                    return;
                }
                this.world.metrics_polling.remove(&key);
                match r {
                    Ok(m) => {
                        this.world.run_metrics.insert(key, Load::Ready(m));
                    }
                    Err(e) if !matches!(this.world.run_metrics.get(&key), Some(Load::Ready(_))) => {
                        this.world.run_metrics.insert(key, Load::Failed(e));
                    }
                    Err(_) => {}
                }
            },
        );
    }

    /// Refreshes `world.models` in place so newly trained checkpoints appear in Models & Playground.
    pub(super) fn refresh_world_models(&mut self, cx: &mut Context<Self>) {
        if !self.world_on() || self.hold_loading || self.world.models_polling {
            return;
        }
        self.world.models_polling = true;
        let epoch = self.world.epoch;
        self.fetch(
            cx,
            |api| api.world_models(),
            move |this, r, _| {
                if this.world.epoch != epoch {
                    return;
                }
                this.world.models_polling = false;
                if let Ok(list) = r {
                    if this.world.selected_model_id.is_none()
                        && let Some(first) = list.models.iter().find(|m| !is_world_vae(m))
                    {
                        this.world.selected_model_id = Some(first.id.clone());
                        if this.world.active_run_source.is_none() {
                            this.world.selected_env = infer_env_for_model(first).into();
                            this.world.solver = sanitize_solver(first.solver);
                            this.world.denoise_steps = snap_denoise_steps(first.denoise_steps);
                            this.world.reset_continuous_for(&first.action_space);
                        }
                        if this.world.selected_model_detail_id.is_none() {
                            this.world.selected_model_detail_id = Some(first.id.clone());
                        }
                    }
                    this.world.models = Load::Ready(list);
                }
            },
        );
    }

    pub fn world_set_tab(&mut self, tab: WorldTab, cx: &mut Context<Self>) {
        self.world.tab = tab;
        match tab {
            WorldTab::Datasets => {
                if let Some(id) = self.world.selected_dataset_id.clone() {
                    self.ensure_world_episodes(&id, cx);
                }
            }
            WorldTab::Runs => {
                if let Some(id) = self.world.selected_run_id.clone() {
                    self.ensure_world_run_metrics(&id, cx);
                }
            }
            WorldTab::Playground | WorldTab::Models => {}
        }
        cx.notify();
    }

    pub fn world_select_model(&mut self, model_id: String, cx: &mut Context<Self>) {
        let was_run_source = self.world.active_run_source.take().is_some();
        let prev_id =
            self.world.active_model().map(|m| m.id.clone()).or_else(|| self.world.selected_model_id.clone());
        let switched = was_run_source
            || prev_id.as_deref() != Some(model_id.as_str())
            || self.world.session.as_ref().is_some_and(|s| s.model_id != model_id);
        if switched {
            self.world_invalidate_session(cx);
        }
        self.world.selected_model_id = Some(model_id.clone());
        if let Some(m) =
            self.world.models.ready().and_then(|l| l.models.iter().find(|m| m.id == model_id)).cloned()
        {
            self.world.selected_env = infer_env_for_model(&m).into();
            self.world.solver = sanitize_solver(m.solver);
            self.world.denoise_steps = snap_denoise_steps(m.denoise_steps);
            self.world.reset_continuous_for(&m.action_space);
        }
        cx.notify();
    }

    pub fn world_open_model_in_playground(&mut self, model_id: String, cx: &mut Context<Self>) {
        self.world_select_model(model_id, cx);
        self.world.tab = WorldTab::Playground;
        self.world_start_session(cx);
    }

    /// Opens a running or completed world training run's checkpoint (`best` or `last`) directly in
    /// the World Playground, falling back to `run.model_id` when no run-local checkpoint is flagged.
    pub fn world_open_run_in_playground(
        &mut self,
        run_id: String,
        checkpoint: Option<&'static str>,
        cx: &mut Context<Self>,
    ) {
        let run = self.world.runs.ready().and_then(|l| l.runs.iter().find(|r| r.id == run_id)).cloned();
        let Some(run) = run else {
            return;
        };
        if !run.has_best && !run.has_checkpoint {
            if let Some(model_id) = run.model_id {
                self.world_open_model_in_playground(model_id, cx);
            } else {
                self.toast(Tone::Warning, "No checkpoint saved for this run yet", None, cx);
            }
            return;
        }
        let ckpt = match checkpoint {
            Some("best") if run.has_best => "best",
            Some("last") => "last",
            _ if run.has_best => "best",
            _ => "last",
        };
        let ds_env = self
            .world
            .datasets
            .ready()
            .and_then(|l| l.datasets.iter().find(|d| d.id == run.config.dataset_id))
            .and_then(|d| d.env.clone());
        let env = match ds_env.as_deref() {
            Some(e @ ("arena" | "breakout" | "drive")) => e,
            _ => {
                let lower = run.name.to_ascii_lowercase();
                if lower.contains("breakout") {
                    "breakout"
                } else if lower.contains("drive") {
                    "drive"
                } else {
                    "arena"
                }
            }
        };
        self.world.selected_env = env.into();
        self.world.solver = sanitize_solver(run.config.solver);
        self.world.denoise_steps = snap_denoise_steps(run.config.denoise_steps);
        self.world.active_run_source = Some((run_id, ckpt.into()));
        self.world.tab = WorldTab::Playground;
        self.world_start_session(cx);
    }

    /// Starts (or replaces) the active interactive World Playground session.
    pub fn world_start_session(&mut self, cx: &mut Context<Self>) {
        if self.hold_loading {
            return;
        }
        let (model_id, run_id, checkpoint) = if let Some((rid, ckpt)) = self.world.active_run_source.clone() {
            (String::new(), Some(rid), Some(ckpt))
        } else if let Some(model) = self.world.active_model().cloned() {
            (model.id, None, None)
        } else {
            self.toast(Tone::Warning, "No world model available", None, cx);
            return;
        };
        let prev_session = self
            .world
            .session
            .take()
            .map(|s| (s.id, self.world.session_backend.take().unwrap_or_else(|| self.store.api.clone())));
        self.world.session_backend = None;
        for img in self.world.take_textures() {
            cx.drop_image(img, None);
        }
        self.world.session_seq += 1;
        self.world.rollout_seq += 1;
        let seq = self.world.session_seq;
        let epoch = self.world.epoch;
        self.world.session_busy = true;
        self.world.session_error = None;
        self.world.rollout_busy = false;
        self.world.rollout_error = None;
        self.world.last_reward = None;
        self.world.last_done = None;
        self.world.last_latency_ms = None;
        self.world.latency_history.clear();
        self.world.reward_history.clear();
        let solver = sanitize_solver(self.world.solver);
        let denoise_steps = snap_denoise_steps(self.world.denoise_steps);
        self.world.solver = solver;
        self.world.denoise_steps = denoise_steps;
        let req = CreateWorldSession {
            model_id,
            run_id,
            checkpoint,
            init: WorldSessionInit::EnvSeed { env: self.world.selected_env.clone(), seed: self.world.seed },
            denoise_steps: Some(denoise_steps),
            solver: Some(solver),
            seed: self.world.seed,
            format: WorldStepFormat::Url,
        };
        let create_api = self.store.api.clone();
        let bg = cx.background_executor().clone();
        cx.notify();
        self.fetch(
            cx,
            move |api| {
                if let Some((prev_id, prev_api)) = prev_session {
                    let _ = prev_api.world_delete_session(&prev_id);
                }
                let sess = api.world_create_session(&req)?;
                let frame = decode_session_frame(api, &sess.id, &sess.frame);
                Ok(CreatedWorldSession { session: Some(sess), api: create_api, frame, bg })
            },
            move |this, r, cx| {
                if this.world.epoch != epoch || this.world.session_seq != seq {
                    if let Ok(mut created) = r
                        && let Some(img) = created.take_image()
                    {
                        cx.drop_image(img, None);
                    }
                    // `CreatedWorldSession::drop` cleans up the orphaned server session.
                    return;
                }
                this.world.session_busy = false;
                match r {
                    Ok(created) => {
                        let (sess, sess_api, frame_res) = created.adopt();
                        for t in this.world.take_textures() {
                            cx.drop_image(t, None);
                        }
                        this.world.sync_continuous_for(&sess.action_space);
                        let step = sess.step;
                        this.world.session = Some(sess);
                        this.world.session_backend = Some(sess_api);
                        this.world.last_reward = None;
                        this.world.last_done = Some(false);
                        this.world.last_latency_ms = None;
                        this.world.latency_history.clear();
                        this.world.reward_history.clear();
                        this.apply_world_frame(step, frame_res, cx);
                    }
                    Err(e) => {
                        this.world.session_error = Some(e);
                    }
                }
            },
        );
    }

    fn apply_world_frame(&mut self, step: u64, frame: ApiResult<Arc<RenderImage>>, cx: &mut Context<Self>) {
        match frame {
            Ok(img) => {
                if let Some(old) = self.world.set_session_frame(step, img) {
                    cx.drop_image(old, None);
                }
                self.world.session_error = None;
            }
            // A step may have committed even if its image failed. Keep the old texture
            // and its own step number until we have replacement pixels.
            Err(error) => self.world.session_error = Some(error),
        }
    }

    /// Fetch an already committed step again without stepping, resetting or changing the rollout.
    pub(crate) fn world_retry_frame(&mut self, cx: &mut Context<Self>) {
        if self.hold_loading || self.world.session_busy || self.world.rollout_busy {
            return;
        }
        let Some(session) = &self.world.session else { return };
        if self.world.session_frame.as_ref().is_some_and(|f| f.step == session.step)
            || session.frame.url.as_deref().and_then(frame_key_from_url).is_none()
        {
            return;
        }
        let (id, step, frame) = (session.id.clone(), session.step, session.frame.clone());
        self.world.session_seq += 1;
        let (epoch, seq) = (self.world.epoch, self.world.session_seq);
        self.world.session_busy = true;
        cx.notify();
        self.fetch(
            cx,
            move |api| decode_session_frame(api, &id, &frame),
            move |this, result, cx| {
                if (this.world.epoch, this.world.session_seq) != (epoch, seq) {
                    if let Ok(img) = result {
                        cx.drop_image(img, None);
                    }
                    return;
                }
                this.world.session_busy = false;
                this.apply_world_frame(step, result, cx);
            },
        );
    }

    /// Steps the active interactive World session with `action`.
    pub fn world_step(&mut self, action: WorldAction, cx: &mut Context<Self>) {
        if self.hold_loading {
            return;
        }
        let Some(sess_id) = self.world.session.as_ref().map(|s| s.id.clone()) else {
            return;
        };
        if self.world.session_busy {
            return;
        }
        self.world.session_seq += 1;
        self.world.rollout_seq += 1;
        let seq = self.world.session_seq;
        let epoch = self.world.epoch;
        self.world.session_busy = true;
        self.world.session_error = None;
        self.world.rollout_busy = false;
        let solver = sanitize_solver(self.world.solver);
        let denoise_steps = snap_denoise_steps(self.world.denoise_steps);
        self.world.solver = solver;
        self.world.denoise_steps = denoise_steps;
        let req = WorldStepRequest {
            action,
            steps: 1,
            denoise_steps: Some(denoise_steps),
            solver: Some(solver),
            format: WorldStepFormat::Url,
        };
        cx.notify();
        self.fetch(
            cx,
            move |api| {
                let res = api.world_step_session(&sess_id, &req)?;
                let frame = decode_session_frame(api, &res.session_id, &res.frame);
                Ok((res, frame))
            },
            move |this, r, cx| {
                if this.world.epoch != epoch || this.world.session_seq != seq {
                    if let Ok((_, Ok(img))) = r {
                        cx.drop_image(img, None);
                    }
                    return;
                }
                this.world.session_busy = false;
                match r {
                    Ok((res, frame_res)) => {
                        if let Some(sess) = this.world.session.as_mut() {
                            sess.step = res.step;
                            sess.frame = res.frame;
                            sess.solver = solver;
                            sess.denoise_steps = denoise_steps;
                        }
                        this.world.last_reward = res.reward;
                        this.world.last_done = res.done;
                        this.world.last_latency_ms = Some(res.latency_ms);
                        this.world.push_latency(res.latency_ms);
                        if let Some(rw) = res.reward {
                            this.world.push_reward(rw);
                        }
                        this.apply_world_frame(res.step, frame_res, cx);
                    }
                    Err(e) => {
                        this.world.session_error = Some(e);
                    }
                }
            },
        );
    }

    /// Resets the active World session to the selected environment & seed.
    pub fn world_reset_session(&mut self, cx: &mut Context<Self>) {
        if self.hold_loading {
            return;
        }
        let Some(sess_id) = self.world.session.as_ref().map(|s| s.id.clone()) else {
            return self.world_start_session(cx);
        };
        for img in self.world.take_rollout_textures() {
            cx.drop_image(img, None);
        }
        self.world.session_seq += 1;
        self.world.rollout_seq += 1;
        let seq = self.world.session_seq;
        let epoch = self.world.epoch;
        self.world.session_busy = true;
        self.world.session_error = None;
        self.world.rollout_busy = false;
        self.world.rollout_error = None;
        let req = WorldResetRequest {
            init: Some(WorldSessionInit::EnvSeed {
                env: self.world.selected_env.clone(),
                seed: self.world.seed,
            }),
            seed: Some(self.world.seed),
            format: WorldStepFormat::Url,
        };
        cx.notify();
        self.fetch(
            cx,
            move |api| {
                let sess = api.world_reset_session(&sess_id, &req)?;
                let frame = decode_session_frame(api, &sess.id, &sess.frame);
                Ok((sess, frame))
            },
            move |this, r, cx| {
                if this.world.epoch != epoch || this.world.session_seq != seq {
                    if let Ok((_, Ok(img))) = r {
                        cx.drop_image(img, None);
                    }
                    return;
                }
                this.world.session_busy = false;
                match r {
                    Ok((sess, frame_res)) => {
                        // Step zero after a reset can have a different seed. Never reuse
                        // pixels from the preceding simulation when this decode fails.
                        let step = sess.step;
                        for t in this.world.take_textures() {
                            cx.drop_image(t, None);
                        }
                        this.world.session = Some(sess);
                        this.world.last_reward = None;
                        this.world.last_done = Some(false);
                        this.world.last_latency_ms = None;
                        this.world.latency_history.clear();
                        this.world.reward_history.clear();
                        this.world.rollout_error = None;
                        this.apply_world_frame(step, frame_res, cx);
                    }
                    Err(e) => {
                        this.world.session_error = Some(e);
                    }
                }
            },
        );
    }

    /// Runs a non-mutating counterfactual branching rollout from the active session's current state.
    pub fn world_compare_counterfactuals(&mut self, cx: &mut Context<Self>) {
        if self.hold_loading {
            return;
        }
        let Some(sess) = self.world.session.as_ref() else {
            return;
        };
        if self.world.session_busy || self.world.rollout_busy {
            return;
        }
        let specs = build_counterfactual_branches(&sess.action_space);
        if specs.is_empty() {
            return;
        }
        let sess_id = sess.id.clone();
        let labels: Vec<String> = specs.iter().map(|(l, _)| l.clone()).collect();
        let branches: Vec<Vec<WorldAction>> = specs.into_iter().map(|(_, a)| a).collect();
        let solver = sanitize_solver(self.world.solver);
        let denoise_steps = snap_denoise_steps(self.world.denoise_steps);
        let req = WorldRolloutRequest {
            branches,
            denoise_steps: Some(denoise_steps),
            solver: Some(solver),
            seed: Some(self.world.seed),
            format: WorldStepFormat::Url,
        };
        self.world.rollout_seq += 1;
        let epoch = self.world.epoch;
        let seq = self.world.session_seq;
        let rseq = self.world.rollout_seq;
        self.world.rollout_busy = true;
        self.world.rollout_error = None;
        cx.notify();
        self.fetch(
            cx,
            move |api| {
                let res = api.world_rollout_session(&sess_id, &req)?;
                let mut previews = Vec::with_capacity(res.branches.len());
                for (i, br) in res.branches.into_iter().enumerate() {
                    let decoded = match br.frames.last() {
                        Some(f) => Some(decode_session_frame(api, &res.session_id, f)?),
                        None => None,
                    };
                    let cumulative_reward = br.rewards.as_ref().map(|rs| rs.iter().copied().sum());
                    let any_done = br.dones.as_ref().is_some_and(|ds| ds.iter().any(|&d| d));
                    let label = labels.get(i).cloned().unwrap_or_else(|| format!("Branch {}", i + 1));
                    previews.push(WorldBranchPreview {
                        label,
                        frames: br.frames,
                        decoded,
                        cumulative_reward,
                        any_done,
                    });
                }
                Ok(WorldRolloutView {
                    start_step: res.start_step,
                    latency_ms: res.latency_ms,
                    branches: previews,
                })
            },
            move |this, r, cx| {
                if this.world.epoch == epoch && this.world.rollout_seq == rseq {
                    this.world.rollout_busy = false;
                }
                if this.world.epoch != epoch
                    || this.world.session_seq != seq
                    || this.world.rollout_seq != rseq
                {
                    if let Ok(v) = r {
                        for b in v.branches {
                            if let Some(img) = b.decoded {
                                cx.drop_image(img, None);
                            }
                        }
                    }
                    return;
                }
                match r {
                    Ok(view) => {
                        for img in this.world.take_rollout_textures() {
                            cx.drop_image(img, None);
                        }
                        this.world.rollout = Some(view);
                    }
                    Err(e) => {
                        this.world.rollout_error = Some(e);
                    }
                }
            },
        );
    }
}
