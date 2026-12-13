//! Mock RL store (`MockRl`) for `folo serve --mock`: mock coding agents (`claude`, `codex`,
//! `antigravity`), base models across `detect` / `world` / `omni`, deterministic procedural environment
//! generation with real smoke-testing and PNG previews, and fast simulated RL runs emitting live SSE.
//!
//! Files: `mod.rs` ([`MockRl`] and [`RlStore`] impl), `sim.rs` (mock agents, procedural env generator,
//! and simulated RL run worker).

mod sim;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::SystemTime;

use axum::body::Bytes;
use folo_api::{
    CreateRlEnvRequest, GenerateRlEnvsRequest, GenerateRlEnvsResponse, LabelAgent, LabelEffort, LabelUsage,
    RegisterRlBaseModel, RlBaseModel, RlBaseModelKind, RlEnv, RlEnvDifficulty, RlEnvGenerator, RlEnvSource,
    RlEvent, RlPolicy, RlRun, RlRunConfig, RlRunIteration, RlRunMetrics, RlRunPhase, RlRunStatus,
    StatusEvent, WorldActionSpace,
};
use folo_data::world::{EnvConfig, ProceduralEnv, ProceduralEnvSpec, create_env};
use tokio::sync::broadcast;

use crate::error::{Error, Result};
use crate::label::check_text;
use crate::rl::envs::{builtin_env_meta, builtin_envs, derive_default_objectives, render_preview_png};
use crate::rl::generate::{
    MAX_ENV_COUNT, MAX_GOAL_CHARS, MIN_ENV_COUNT, resolve_target_action_space, resolve_target_resolution,
};
use crate::rl::runs::validate_rl_run_config;
use crate::rl::{
    RlEnvFilter, RlRunSseResync, RlRunSseSubscription, RlStore, err_base_model_not_found, err_env_not_found,
    err_invalid_body, err_invalid_config, err_policy_in_use, err_policy_not_found, err_run_active,
    err_run_not_active, err_run_not_found, from_data_action_space, rl_status_to_run_status,
    to_data_action_space,
};
use crate::store::{ImageData, SseFrame, Store, Weights, WeightsBody, WeightsFormat, weights_file_name};
use crate::util::{fnv1a, rfc3339, unique_id, unix_now};

use sim::{build_mock_generated_spec, mock_agents, simulate_mock_rl_run};

const EVENT_BUFFER: usize = 256;

pub(super) struct MockRlRunState {
    pub(super) run: RlRun,
    pub(super) iterations: Vec<RlRunIteration>,
    pub(super) deleted: bool,
}

pub(super) struct MockRlRunEntry {
    pub(super) id: String,
    pub(super) state: Mutex<MockRlRunState>,
    pub(super) sse_tx: broadcast::Sender<SseFrame>,
    pub(super) stop: Arc<AtomicBool>,
}

impl MockRlRunEntry {
    pub(super) fn status_event(r: &RlRun) -> StatusEvent {
        StatusEvent::new(rl_status_to_run_status(r.status), r.error.clone())
    }

    pub(super) fn broadcast(&self, ev: &RlEvent) {
        let _ = self.sse_tx.send(SseFrame::rl(ev));
    }
}

#[derive(Clone)]
pub(super) struct MockPolicyEntry {
    pub(super) policy: RlPolicy,
    pub(super) weights: Bytes,
}

/// Deterministic mock implementation of [`RlStore`] backing `/api/rl/*` in `--mock` mode.
pub struct MockRl {
    base_models: RwLock<Vec<RlBaseModel>>,
    envs: RwLock<Vec<RlEnv>>,
    runs: RwLock<Vec<Arc<MockRlRunEntry>>>,
    policies: Arc<RwLock<Vec<MockPolicyEntry>>>,
}

impl MockRl {
    /// Creates a seeded [`MockRl`] with representative `detect`, `world`, and `omni` base models.
    pub fn new() -> Self {
        let discrete_5 = WorldActionSpace::Discrete {
            names: vec!["stay".into(), "up".into(), "down".into(), "left".into(), "right".into()],
        };
        let seeded_bases = vec![
            RlBaseModel {
                id: "omni:om_mock1".into(),
                source_id: "om_mock1".into(),
                kind: RlBaseModelKind::Omni,
                name: "folo-omni-n-arena".into(),
                arch: "folo-omni-n".into(),
                classes: vec!["player".into(), "target".into(), "hazard".into()],
                resolution: [64, 64],
                action_space: Some(discrete_5.clone()),
                predict_reward_done: true,
                size_bytes: 4_850_112,
                created: "2026-01-12T10:00:00Z".into(),
                path: Some("mock://models/folo-omni-n-arena.folo".into()),
                ready_for_direct_rl: true,
            },
            RlBaseModel {
                id: "world:wm_mock1".into(),
                source_id: "wm_mock1".into(),
                kind: RlBaseModelKind::World,
                name: "arena-world-n".into(),
                arch: "folo-world-n".into(),
                classes: Vec::new(),
                resolution: [64, 64],
                action_space: Some(discrete_5),
                predict_reward_done: true,
                size_bytes: 3_412_480,
                created: "2026-01-11T09:00:00Z".into(),
                path: Some("mock://models/arena-world-n.folo".into()),
                ready_for_direct_rl: false,
            },
            RlBaseModel {
                id: "detect:m_mock1".into(),
                source_id: "m_mock1".into(),
                kind: RlBaseModelKind::Detect,
                name: "warehouse-folo-n".into(),
                arch: "folo-n".into(),
                classes: vec!["robot".into(), "pallet".into(), "forklift".into(), "cone".into()],
                resolution: [640, 640],
                action_space: None,
                predict_reward_done: false,
                size_bytes: 6_291_456,
                created: "2026-01-10T08:00:00Z".into(),
                path: Some("mock://models/warehouse-folo-n.folo".into()),
                ready_for_direct_rl: false,
            },
        ];

        Self {
            base_models: RwLock::new(seeded_bases),
            envs: RwLock::new(Vec::new()),
            runs: RwLock::new(Vec::new()),
            policies: Arc::new(RwLock::new(Vec::new())),
        }
    }

    fn all_base_models(&self, store: &dyn Store) -> Vec<RlBaseModel> {
        let mut out = self.base_models.read().unwrap().clone();
        let mut seen: std::collections::HashSet<String> = out.iter().map(|m| m.id.clone()).collect();
        if let Ok(models) = store.list_models_with_arch() {
            for (m, arch) in models {
                let id = format!("detect:{}", m.id);
                if seen.insert(id.clone()) {
                    out.push(RlBaseModel {
                        id,
                        source_id: m.id,
                        kind: RlBaseModelKind::Detect,
                        name: m.name,
                        arch,
                        classes: m.classes,
                        resolution: [m.imgsz, m.imgsz],
                        action_space: None,
                        predict_reward_done: false,
                        size_bytes: m.bytes,
                        created: m.created,
                        path: m.path,
                        ready_for_direct_rl: false,
                    });
                }
            }
        }
        if let Ok(worlds) = store.worlds()
            && let Ok(wmodels) = worlds.list_models()
        {
            for m in wmodels {
                if m.imgsz == 0 || m.context_frames == 0 {
                    continue;
                }
                let id = format!("world:{}", m.id);
                if seen.insert(id.clone()) {
                    out.push(RlBaseModel {
                        id,
                        source_id: m.id,
                        kind: RlBaseModelKind::World,
                        name: m.name,
                        arch: m.arch.as_str().to_string(),
                        classes: Vec::new(),
                        resolution: [m.width.unwrap_or(m.imgsz), m.height.unwrap_or(m.imgsz)],
                        action_space: Some(m.action_space),
                        predict_reward_done: m.predict_reward || m.predict_done,
                        size_bytes: m.bytes,
                        created: m.created,
                        path: m.path,
                        ready_for_direct_rl: false,
                    });
                }
            }
        }
        for p in self.policies.read().unwrap().iter() {
            let id = format!("omni-rl:{}", p.policy.id);
            if seen.insert(id.clone()) {
                out.push(RlBaseModel {
                    id,
                    source_id: p.policy.id.clone(),
                    kind: RlBaseModelKind::OmniRl,
                    name: p.policy.name.clone(),
                    arch: "folo-omni-rl".into(),
                    classes: Vec::new(),
                    resolution: [64, 64],
                    action_space: Some(p.policy.action_space.clone()),
                    predict_reward_done: true,
                    size_bytes: p.policy.size_bytes,
                    created: p.policy.created.clone(),
                    path: Some(format!("mock://policies/{}.folo", p.policy.id)),
                    ready_for_direct_rl: true,
                });
            }
        }
        out.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| b.id.cmp(&a.id)));
        out
    }

    fn find_base_model(&self, store: &dyn Store, id: &str) -> Result<RlBaseModel> {
        self.all_base_models(store)
            .into_iter()
            .find(|m| m.id == id)
            .ok_or_else(|| err_base_model_not_found(id))
    }

    fn find_run(&self, id: &str) -> Result<Arc<MockRlRunEntry>> {
        self.runs.read().unwrap().iter().find(|r| r.id == id).cloned().ok_or_else(|| err_run_not_found(id))
    }
}

impl Default for MockRl {
    fn default() -> Self {
        Self::new()
    }
}

impl RlStore for MockRl {
    fn list_agents(&self, _store: &dyn Store) -> Result<Vec<LabelAgent>> {
        Ok(mock_agents())
    }

    fn list_base_models(&self, store: &dyn Store) -> Result<Vec<RlBaseModel>> {
        Ok(self.all_base_models(store))
    }

    fn register_base_model(&self, req: RegisterRlBaseModel) -> Result<RlBaseModel> {
        let path = req.path.trim();
        if path.is_empty() {
            return Err(err_invalid_body("path must not be empty"));
        }
        let stem = std::path::Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or("custom-omni");
        let name = req.name.as_deref().map(str::trim).filter(|s| !s.is_empty()).unwrap_or(stem).to_string();
        let mut guard = self.base_models.write().unwrap();
        let source_id = unique_id("om", fnv1a(path.as_bytes()) ^ unix_now().to_bits(), |c| {
            guard.iter().any(|m| m.source_id == c)
        });
        let model = RlBaseModel {
            id: format!("omni:{source_id}"),
            source_id,
            kind: RlBaseModelKind::Omni,
            name,
            arch: "folo-omni-n".into(),
            classes: vec!["player".into(), "target".into(), "hazard".into()],
            resolution: [64, 64],
            action_space: Some(WorldActionSpace::Discrete {
                names: vec!["stay".into(), "up".into(), "down".into(), "left".into(), "right".into()],
            }),
            predict_reward_done: true,
            size_bytes: 4_194_304,
            created: rfc3339(unix_now()),
            path: Some(path.to_string()),
            ready_for_direct_rl: true,
        };
        guard.push(model.clone());
        Ok(model)
    }

    fn list_envs(&self, filter: &RlEnvFilter) -> Result<Vec<RlEnv>> {
        let mut out = self.envs.read().unwrap().clone();
        out.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| b.id.cmp(&a.id)));
        out.extend(builtin_envs());
        out.retain(|e| filter.matches(e));
        Ok(out)
    }

    fn get_env(&self, id: &str) -> Result<RlEnv> {
        if let Some(name) = id.strip_prefix("builtin:") {
            return builtin_env_meta(name).ok_or_else(|| err_env_not_found(id));
        }
        self.envs.read().unwrap().iter().find(|e| e.id == id).cloned().ok_or_else(|| err_env_not_found(id))
    }

    fn create_env(&self, req: CreateRlEnvRequest) -> Result<RlEnv> {
        let mut spec: ProceduralEnvSpec = serde_json::from_value(req.spec)
            .map_err(|e| err_invalid_body(format!("invalid ProceduralEnvSpec: {e}")))?;
        if let Some(name) = req.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            spec.name = name.chars().take(80).collect();
        }
        let mut env = ProceduralEnv::new(spec.clone())
            .map_err(|e| err_invalid_body(format!("invalid env spec: {e}")))?;
        env.smoke_test(0, 8).map_err(|e| err_invalid_body(format!("environment failed smoke test: {e}")))?;
        let classes = env.class_names().to_vec();
        let objectives =
            if req.objectives.is_empty() { derive_default_objectives(&spec) } else { req.objectives };
        let spec_json = serde_json::to_value(&spec).map_err(|e| Error::internal(e.to_string()))?;

        let mut guard = self.envs.write().unwrap();
        let id = unique_id("rlenv", fnv1a(spec.name.as_bytes()) ^ unix_now().to_bits(), |c| {
            guard.iter().any(|e| e.id == c)
        });
        let record = RlEnv {
            id: id.clone(),
            name: spec.name,
            description: spec.description,
            source: RlEnvSource::Custom,
            difficulty: req.difficulty,
            base_model_id: req.base_model_id.clone(),
            base_model_kind: req
                .base_model_id
                .as_deref()
                .and_then(|s| s.split_once(':'))
                .and_then(|(k, _)| RlBaseModelKind::parse(k)),
            rationale: req.rationale,
            goal: None,
            generated_by: None,
            resolution: spec.resolution,
            fps: spec.fps,
            max_steps: spec.max_steps,
            action_space: from_data_action_space(&spec.action_space),
            classes,
            objectives,
            spec: Some(spec_json),
            preview_url: format!("/api/rl/envs/{id}/preview"),
            created: rfc3339(unix_now()),
        };
        guard.push(record.clone());
        Ok(record)
    }

    fn generate_envs(&self, store: &dyn Store, req: GenerateRlEnvsRequest) -> Result<GenerateRlEnvsResponse> {
        if !(MIN_ENV_COUNT..=MAX_ENV_COUNT).contains(&req.count) {
            return Err(err_invalid_body(format!(
                "count must be in {MIN_ENV_COUNT}..={MAX_ENV_COUNT}, got {}",
                req.count
            )));
        }
        let goal = check_text("goal", &req.goal, MAX_GOAL_CHARS)?;
        let base = self.find_base_model(store, &req.base_model_id)?;
        let target_res = resolve_target_resolution(req.resolution, &base)?;
        let target_space = resolve_target_action_space(req.action_space.as_ref(), &base)?;

        let diffs: &[RlEnvDifficulty] =
            match req.difficulty_spread.as_deref().map(str::trim).map(str::to_ascii_lowercase).as_deref() {
                Some("hard") => &[RlEnvDifficulty::Hard, RlEnvDifficulty::Adversarial],
                Some("uniform") => &[RlEnvDifficulty::Medium],
                _ => &[
                    RlEnvDifficulty::Easy,
                    RlEnvDifficulty::Medium,
                    RlEnvDifficulty::Hard,
                    RlEnvDifficulty::Adversarial,
                ],
            };
        let mut generated = Vec::with_capacity(req.count as usize);
        let created = rfc3339(unix_now());
        let generator = RlEnvGenerator {
            agent: req.agent,
            model: req.model.or_else(|| {
                mock_agents().into_iter().find(|a| a.id == req.agent).and_then(|a| a.default_model)
            }),
            effort: Some(req.effort.unwrap_or(LabelEffort::Medium)),
        };

        let mut guard = self.envs.write().unwrap();
        for idx in 0..req.count {
            let difficulty = diffs[(idx as usize) % diffs.len()];
            let (spec, rationale) =
                build_mock_generated_spec(&base, &goal, idx, difficulty, target_res, &target_space);
            let mut env = ProceduralEnv::new(spec.clone())
                .map_err(|e| Error::internal(format!("mock generated invalid spec: {e}")))?;
            env.smoke_test(u64::from(idx), 8)
                .map_err(|e| Error::internal(format!("mock generated spec failed smoke test: {e}")))?;

            let classes = env.class_names().to_vec();
            let objectives = derive_default_objectives(&spec);
            let spec_json = serde_json::to_value(&spec).map_err(|e| Error::internal(e.to_string()))?;
            let id = unique_id(
                "rlenv",
                fnv1a(spec.name.as_bytes())
                    ^ fnv1a(base.id.as_bytes())
                    ^ u64::from(idx)
                    ^ unix_now().to_bits(),
                |c| guard.iter().any(|e| e.id == c),
            );
            let record = RlEnv {
                id: id.clone(),
                name: spec.name,
                description: spec.description,
                source: RlEnvSource::Agent,
                difficulty,
                base_model_id: Some(base.id.clone()),
                base_model_kind: Some(base.kind),
                rationale: Some(rationale),
                goal: (!goal.trim().is_empty()).then(|| goal.trim().to_string()),
                generated_by: Some(generator.clone()),
                resolution: spec.resolution,
                fps: spec.fps,
                max_steps: spec.max_steps,
                action_space: from_data_action_space(&spec.action_space),
                classes,
                objectives,
                spec: Some(spec_json),
                preview_url: format!("/api/rl/envs/{id}/preview"),
                created: created.clone(),
            };
            guard.push(record.clone());
            generated.push(record);
        }

        let usage = LabelUsage {
            calls: 1,
            input_tokens: 1850 + u64::from(req.count) * 140,
            cached_input_tokens: 0,
            output_tokens: 420 + u64::from(req.count) * 320,
            cost_usd: Some(0.012 + f64::from(req.count) * 0.004),
        };
        Ok(GenerateRlEnvsResponse {
            envs: generated,
            rationale: Some(format!(
                "Synthesized {} progressively harder RL environments tailored to '{}' ({}).",
                req.count,
                base.name,
                base.kind.as_str()
            )),
            usage,
        })
    }

    fn preview_env(&self, id: &str, seed: u64, step: u32) -> Result<ImageData> {
        if let Some(name) = id.strip_prefix("builtin:") {
            let meta = builtin_env_meta(name).ok_or_else(|| err_env_not_found(id))?;
            let mut env = create_env(
                name,
                EnvConfig {
                    resolution: meta.resolution,
                    fps: meta.fps,
                    max_steps: meta.max_steps,
                    continuous: None,
                },
            )
            .map_err(|e| Error::internal(e.to_string()))?;
            return render_preview_png(env.as_mut(), seed, step);
        }
        let meta = self.get_env(id)?;
        let spec_val = meta.spec.ok_or_else(|| Error::internal(format!("mock env '{id}' missing spec")))?;
        let spec: ProceduralEnvSpec =
            serde_json::from_value(spec_val).map_err(|e| Error::internal(e.to_string()))?;
        let mut env = ProceduralEnv::new(spec).map_err(|e| Error::internal(e.to_string()))?;
        render_preview_png(&mut env, seed, step)
    }

    fn delete_env(&self, id: &str) -> Result<()> {
        if id.starts_with("builtin:") {
            return Err(err_invalid_body("built-in environments cannot be deleted"));
        }
        let mut guard = self.envs.write().unwrap();
        let pos = guard.iter().position(|e| e.id == id).ok_or_else(|| err_env_not_found(id))?;
        guard.remove(pos);
        Ok(())
    }

    fn list_runs(&self) -> Result<Vec<RlRun>> {
        let mut out: Vec<RlRun> =
            self.runs.read().unwrap().iter().map(|r| r.state.lock().unwrap().run.clone()).collect();
        out.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| b.id.cmp(&a.id)));
        Ok(out)
    }

    fn create_run(&self, store: &dyn Store, mut config: RlRunConfig) -> Result<RlRun> {
        validate_rl_run_config(&config)?;
        let base = self.find_base_model(store, &config.base_model_id)?;

        let mut env_metas = Vec::with_capacity(config.env_ids.len());
        let mut first_space = None;
        for env_id in &config.env_ids {
            let meta = self.get_env(env_id)?;
            let sp = to_data_action_space(&meta.action_space)?;
            if let Some(ref f) = first_space {
                if f != &sp {
                    return Err(err_invalid_config(format!(
                        "all selected environments must share the same action space ('{env_id}' differs)"
                    )));
                }
            } else {
                first_space = Some(sp);
            }
            env_metas.push(meta);
        }
        let action_space = first_space.expect("validated non-empty");
        if let Some(ref base_sp) = base.action_space {
            let base_data_sp = to_data_action_space(base_sp)?;
            if base_data_sp != action_space {
                return Err(err_invalid_config(format!(
                    "base model '{}' action space ({base_data_sp:?}) does not match selected environment action space ({action_space:?})",
                    base.id
                )));
            }
        }

        let run_name = config
            .name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("{}-rl-{}", base.name, config.preset.as_str()));
        config.name = Some(run_name.clone());

        let mut guard = self.runs.write().unwrap();
        let id = unique_id("rlrun", fnv1a(run_name.as_bytes()) ^ unix_now().to_bits(), |c| {
            guard.iter().any(|r| r.id == c)
        });
        let run = RlRun {
            id: id.clone(),
            name: run_name,
            status: RlRunStatus::Queued,
            phase: RlRunPhase::Queued,
            phase_detail: None,
            base_model_id: base.id.clone(),
            base_model_kind: base.kind,
            base_model_name: base.name.clone(),
            env_ids: config.env_ids.clone(),
            env_names: env_metas.iter().map(|e| e.name.clone()).collect(),
            total_iterations: config.iterations,
            config: config.clone(),
            transfer: None,
            iteration: 0,
            mean_return: None,
            best_return: None,
            env_scores: Vec::new(),
            policy_id: None,
            error: None,
            created: rfc3339(unix_now()),
            started: None,
            finished: None,
        };
        let (sse_tx, _) = broadcast::channel(EVENT_BUFFER);
        let entry = Arc::new(MockRlRunEntry {
            id: id.clone(),
            state: Mutex::new(MockRlRunState { run: run.clone(), iterations: Vec::new(), deleted: false }),
            sse_tx,
            stop: Arc::new(AtomicBool::new(false)),
        });
        guard.push(entry.clone());
        drop(guard);

        let policies = self.policies.clone();
        let _ = std::thread::Builder::new().name(format!("folo-mock-rl-{id}")).spawn(move || {
            simulate_mock_rl_run(entry, base, env_metas, action_space, config, policies);
        });

        Ok(run)
    }

    fn get_run(&self, id: &str) -> Result<RlRun> {
        let e = self.find_run(id)?;
        let st = e.state.lock().unwrap();
        if st.deleted {
            return Err(err_run_not_found(id));
        }
        Ok(st.run.clone())
    }

    fn stop_run(&self, id: &str) -> Result<RlRun> {
        let e = self.find_run(id)?;
        let st = e.state.lock().unwrap();
        if st.deleted {
            return Err(err_run_not_found(id));
        }
        if st.run.status.is_terminal() {
            return Err(err_run_not_active(id, st.run.status.as_str()));
        }
        e.stop.store(true, Ordering::Release);
        Ok(st.run.clone())
    }

    fn delete_run(&self, id: &str) -> Result<()> {
        let e = self.find_run(id)?;
        {
            let mut st = e.state.lock().unwrap();
            if st.deleted {
                return Err(err_run_not_found(id));
            }
            if !st.run.status.is_terminal() {
                return Err(err_run_active(id));
            }
            st.deleted = true;
        }
        self.runs.write().unwrap().retain(|r| r.id != id);
        Ok(())
    }

    fn run_metrics(&self, id: &str) -> Result<RlRunMetrics> {
        let e = self.find_run(id)?;
        let st = e.state.lock().unwrap();
        if st.deleted {
            return Err(err_run_not_found(id));
        }
        Ok(RlRunMetrics {
            run_id: id.to_string(),
            iterations: st.iterations.clone(),
            env_scores: st.run.env_scores.clone(),
        })
    }

    fn subscribe_run_sse(&self, id: &str) -> Result<RlRunSseSubscription> {
        let e = self.find_run(id)?;
        let (initial, stream) = {
            let st = e.state.lock().unwrap();
            if st.deleted {
                return Err(err_run_not_found(id));
            }
            (SseFrame::rl(&RlEvent::Status(MockRlRunEntry::status_event(&st.run))), e.sse_tx.subscribe())
        };
        let weak = Arc::downgrade(&e);
        let resync: RlRunSseResync = Arc::new(move || {
            let entry = weak.upgrade()?;
            let st = entry.state.lock().unwrap();
            (!st.deleted).then(|| (MockRlRunEntry::status_event(&st.run), entry.sse_tx.subscribe()))
        });
        Ok(RlRunSseSubscription { initial, stream, resync: Some(resync) })
    }

    fn list_policies(&self) -> Result<Vec<RlPolicy>> {
        let mut out: Vec<RlPolicy> = self.policies.read().unwrap().iter().map(|p| p.policy.clone()).collect();
        out.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| b.id.cmp(&a.id)));
        Ok(out)
    }

    fn get_policy(&self, id: &str) -> Result<RlPolicy> {
        self.policies
            .read()
            .unwrap()
            .iter()
            .find(|p| p.policy.id == id)
            .map(|p| p.policy.clone())
            .ok_or_else(|| err_policy_not_found(id))
    }

    fn policy_weights(&self, id: &str) -> Result<Weights> {
        let entry = self
            .policies
            .read()
            .unwrap()
            .iter()
            .find(|p| p.policy.id == id)
            .cloned()
            .ok_or_else(|| err_policy_not_found(id))?;
        let len = entry.weights.len() as u64;
        Ok(Weights {
            body: WeightsBody::Bytes(entry.weights),
            len,
            modified: SystemTime::UNIX_EPOCH,
            etag: format!("\"{id}-{len:x}\""),
            file_name: weights_file_name(&entry.policy.name, WeightsFormat::Stored),
        })
    }

    fn delete_policy(&self, id: &str) -> Result<()> {
        let mut guard = self.policies.write().unwrap();
        let pos = guard.iter().position(|p| p.policy.id == id).ok_or_else(|| err_policy_not_found(id))?;
        let base_id = format!("omni-rl:{id}");
        let active = self.runs.read().unwrap().iter().any(|r| {
            let st = r.state.lock().unwrap();
            !st.deleted && !st.run.status.is_terminal() && st.run.base_model_id == base_id
        });
        if active {
            return Err(err_policy_in_use(id));
        }
        guard.remove(pos);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::MockStore;
    use folo_api::LabelAgentId;

    #[test]
    fn mock_generate_envs_honors_difficulty_spread() {
        let store = MockStore::new();
        let rl = store.rl().unwrap();
        let make_req = |spread: Option<&str>| GenerateRlEnvsRequest {
            agent: LabelAgentId::Codex,
            model: None,
            effort: None,
            fast: None,
            base_model_id: "omni:om_mock1".into(),
            goal: "test spread".into(),
            count: 4,
            difficulty_spread: spread.map(str::to_string),
            resolution: None,
            action_space: None,
        };

        let hard = rl.generate_envs(&store, make_req(Some("hard"))).unwrap();
        assert_eq!(
            hard.envs.iter().map(|e| e.difficulty).collect::<Vec<_>>(),
            vec![
                RlEnvDifficulty::Hard,
                RlEnvDifficulty::Adversarial,
                RlEnvDifficulty::Hard,
                RlEnvDifficulty::Adversarial,
            ]
        );

        let uniform = rl.generate_envs(&store, make_req(Some("uniform"))).unwrap();
        assert!(uniform.envs.iter().all(|e| e.difficulty == RlEnvDifficulty::Medium));

        let curriculum = rl.generate_envs(&store, make_req(Some("curriculum"))).unwrap();
        assert_eq!(
            curriculum.envs.iter().map(|e| e.difficulty).collect::<Vec<_>>(),
            vec![
                RlEnvDifficulty::Easy,
                RlEnvDifficulty::Medium,
                RlEnvDifficulty::Hard,
                RlEnvDifficulty::Adversarial,
            ]
        );
    }
}
