//! World Models data loading, interactive session actions, counterfactual branching rollouts,
//! and dataset/run/model mutations.

use std::sync::Arc;

use folo_ui::{Context, RenderImage};

use crate::api::*;
use crate::app::{FoloApp, Route};
use crate::store::{Load, to_render_image};
use crate::ui::Tone;

use super::state::{WorldBranchPreview, WorldRolloutView, WorldTab};

/// Extracts the frame cache key `{key}` from a session frame URL `/api/world/sessions/{id}/frames/{key}`.
pub fn frame_key_from_url(url: &str) -> Option<String> {
    url.rsplit('/').next().filter(|s| !s.is_empty()).map(str::to_string)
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
) -> Option<Arc<RenderImage>> {
    let key = frame.url.as_deref().and_then(frame_key_from_url)?;
    let data = api.world_session_frame(session_id, &key).ok()?;
    to_render_image(data)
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

    /// Drops cached World Models state and textures (on backend switch or Retry).
    pub fn clear_world(&mut self, cx: &mut Context<Self>) {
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
                        && let Some(first) = list.models.first()
                    {
                        this.world.selected_model_id = Some(first.id.clone());
                        this.world.selected_env = infer_env_for_model(first).into();
                        this.world.solver = first.solver;
                        this.world.denoise_steps = first.denoise_steps.clamp(1, 4);
                        this.world.sync_continuous_for(&first.action_space);
                        if this.world.selected_model_detail_id.is_none() {
                            this.world.selected_model_detail_id = Some(first.id.clone());
                        }
                    }
                    this.world.models = r.into();
                },
            );
        }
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
        self.world.selected_model_id = Some(model_id.clone());
        if let Some(m) =
            self.world.models.ready().and_then(|l| l.models.iter().find(|m| m.id == model_id)).cloned()
        {
            self.world.selected_env = infer_env_for_model(&m).into();
            self.world.solver = m.solver;
            self.world.denoise_steps = if m.denoise_steps <= 1 {
                1
            } else if m.denoise_steps <= 2 {
                2
            } else {
                4
            };
            self.world.sync_continuous_for(&m.action_space);
        }
        cx.notify();
    }

    pub fn world_open_model_in_playground(&mut self, model_id: String, cx: &mut Context<Self>) {
        self.world_select_model(model_id, cx);
        self.world.tab = WorldTab::Playground;
        self.world_start_session(cx);
    }

    /// Starts (or replaces) the active interactive World Playground session.
    pub fn world_start_session(&mut self, cx: &mut Context<Self>) {
        let Some(model) = self.world.active_model().cloned() else {
            self.toast(Tone::Warning, "No world model available", None, cx);
            return;
        };
        let old_id = self.world.session.as_ref().map(|s| s.id.clone());
        self.world.session_seq += 1;
        let seq = self.world.session_seq;
        let epoch = self.world.epoch;
        self.world.session_busy = true;
        self.world.session_error = None;
        self.world.rollout = None;
        self.world.rollout_error = None;
        let req = CreateWorldSession {
            model_id: model.id.clone(),
            init: WorldSessionInit::EnvSeed { env: self.world.selected_env.clone(), seed: self.world.seed },
            denoise_steps: Some(self.world.denoise_steps),
            solver: Some(self.world.solver),
            seed: self.world.seed,
            format: WorldStepFormat::Url,
        };
        cx.notify();
        self.fetch(
            cx,
            move |api| {
                if let Some(prev) = old_id {
                    let _ = api.world_delete_session(&prev);
                }
                let sess = api.world_create_session(&req)?;
                let img = decode_session_frame(api, &sess.id, &sess.frame);
                Ok((sess, img))
            },
            move |this, r, cx| {
                if this.world.epoch != epoch || this.world.session_seq != seq {
                    if let Ok((_, Some(img))) = r {
                        cx.drop_image(img, None);
                    }
                    return;
                }
                this.world.session_busy = false;
                match r {
                    Ok((sess, img)) => {
                        let old = this.world.take_textures();
                        for t in old {
                            cx.drop_image(t, None);
                        }
                        this.world.sync_continuous_for(&sess.action_space);
                        this.world.session = Some(sess);
                        this.world.session_frame = img;
                        this.world.last_reward = None;
                        this.world.last_done = Some(false);
                        this.world.last_latency_ms = None;
                        this.world.latency_history.clear();
                        this.world.reward_history.clear();
                        this.world.session_error = None;
                    }
                    Err(e) => {
                        this.world.session_error = Some(e);
                    }
                }
            },
        );
    }

    /// Steps the active interactive World session with `action`.
    pub fn world_step(&mut self, action: WorldAction, cx: &mut Context<Self>) {
        let Some(sess_id) = self.world.session.as_ref().map(|s| s.id.clone()) else {
            return;
        };
        if self.world.session_busy {
            return;
        }
        self.world.session_seq += 1;
        let seq = self.world.session_seq;
        let epoch = self.world.epoch;
        self.world.session_busy = true;
        self.world.session_error = None;
        let req = WorldStepRequest {
            action,
            steps: 1,
            denoise_steps: Some(self.world.denoise_steps),
            solver: Some(self.world.solver),
            format: WorldStepFormat::Url,
        };
        cx.notify();
        self.fetch(
            cx,
            move |api| {
                let res = api.world_step_session(&sess_id, &req)?;
                let img = decode_session_frame(api, &res.session_id, &res.frame);
                Ok((res, img))
            },
            move |this, r, cx| {
                if this.world.epoch != epoch || this.world.session_seq != seq {
                    if let Ok((_, Some(img))) = r {
                        cx.drop_image(img, None);
                    }
                    return;
                }
                this.world.session_busy = false;
                match r {
                    Ok((res, img)) => {
                        if let Some(old) = this.world.session_frame.replace_opt(img) {
                            cx.drop_image(old, None);
                        }
                        if let Some(sess) = this.world.session.as_mut() {
                            sess.step = res.step;
                            sess.frame = res.frame;
                            sess.solver = this.world.solver;
                            sess.denoise_steps = this.world.denoise_steps;
                        }
                        this.world.last_reward = res.reward;
                        this.world.last_done = res.done;
                        this.world.last_latency_ms = Some(res.latency_ms);
                        this.world.push_latency(res.latency_ms);
                        if let Some(rw) = res.reward {
                            this.world.push_reward(rw);
                        }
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
        let Some(sess_id) = self.world.session.as_ref().map(|s| s.id.clone()) else {
            return self.world_start_session(cx);
        };
        self.world.session_seq += 1;
        let seq = self.world.session_seq;
        let epoch = self.world.epoch;
        self.world.session_busy = true;
        self.world.session_error = None;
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
                let img = decode_session_frame(api, &sess.id, &sess.frame);
                Ok((sess, img))
            },
            move |this, r, cx| {
                if this.world.epoch != epoch || this.world.session_seq != seq {
                    if let Ok((_, Some(img))) = r {
                        cx.drop_image(img, None);
                    }
                    return;
                }
                this.world.session_busy = false;
                match r {
                    Ok((sess, img)) => {
                        let old = this.world.take_textures();
                        for t in old {
                            cx.drop_image(t, None);
                        }
                        this.world.session = Some(sess);
                        this.world.session_frame = img;
                        this.world.last_reward = None;
                        this.world.last_done = Some(false);
                        this.world.last_latency_ms = None;
                        this.world.latency_history.clear();
                        this.world.reward_history.clear();
                        this.world.rollout_error = None;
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
        let Some(sess) = self.world.session.as_ref() else {
            return;
        };
        if self.world.rollout_busy {
            return;
        }
        let specs = build_counterfactual_branches(&sess.action_space);
        if specs.is_empty() {
            return;
        }
        let sess_id = sess.id.clone();
        let labels: Vec<String> = specs.iter().map(|(l, _)| l.clone()).collect();
        let branches: Vec<Vec<WorldAction>> = specs.into_iter().map(|(_, a)| a).collect();
        let req = WorldRolloutRequest {
            branches,
            denoise_steps: Some(self.world.denoise_steps),
            solver: Some(self.world.solver),
            seed: Some(self.world.seed),
            format: WorldStepFormat::Url,
        };
        let epoch = self.world.epoch;
        let seq = self.world.session_seq;
        self.world.rollout_busy = true;
        self.world.rollout_error = None;
        cx.notify();
        self.fetch(
            cx,
            move |api| {
                let res = api.world_rollout_session(&sess_id, &req)?;
                let mut previews = Vec::with_capacity(res.branches.len());
                for (i, br) in res.branches.into_iter().enumerate() {
                    let decoded =
                        br.frames.last().and_then(|f| decode_session_frame(api, &res.session_id, f));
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
                if this.world.epoch != epoch || this.world.session_seq != seq {
                    if let Ok(v) = r {
                        for b in v.branches {
                            if let Some(img) = b.decoded {
                                cx.drop_image(img, None);
                            }
                        }
                    }
                    return;
                }
                this.world.rollout_busy = false;
                match r {
                    Ok(view) => {
                        if let Some(prev) = this.world.rollout.replace(view) {
                            for b in prev.branches {
                                if let Some(img) = b.decoded {
                                    cx.drop_image(img, None);
                                }
                            }
                        }
                    }
                    Err(e) => {
                        this.world.rollout_error = Some(e);
                    }
                }
            },
        );
    }
}

trait OptionReplaceExt<T> {
    fn replace_opt(&mut self, next: Option<T>) -> Option<T>;
}

impl<T> OptionReplaceExt<T> for Option<T> {
    fn replace_opt(&mut self, next: Option<T>) -> Option<T> {
        std::mem::replace(self, next)
    }
}
