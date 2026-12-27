//! Built-in and procedural RL environment catalog (`/api/rl/envs`): listing, creation, validation,
//! smoke-testing, instantiation, deterministic PNG previews, and deletion.

use std::path::PathBuf;
use std::sync::RwLock;

use folo_api::{CreateRlEnvRequest, OmniPlanObjective, RlBaseModelKind, RlEnv, RlEnvDifficulty, RlEnvSource};
use folo_data::world::{
    ALL_ENV_NAMES, Action, ActionSpace, EnvConfig, Environment, ProceduralEnv, ProceduralEnvSpec, create_env,
    env_entity_classes,
};

use crate::error::{Error, Result};
use crate::store::ImageData;
use crate::util::{
    fnv1a, read_json, read_rw, remove_file_if_exists, rfc3339, sort_newest, trimmed, unique_id, unix_now,
    write_rw,
};

use super::{RlEnvFilter, encode_png, err_env_not_found, err_invalid_body, from_data_action_space};

/// Default square resolution for built-in environments listed in `/api/rl/envs`.
pub const DEFAULT_BUILTIN_RES: u32 = 64;
/// Default maximum steps per episode for built-in environments.
pub const DEFAULT_BUILTIN_STEPS: u32 = 128;
/// Maximum preview rollout steps clamped on `GET /api/rl/envs/{id}/preview?step=`.
pub const MAX_PREVIEW_STEPS: u32 = 64;
/// Fixed timestamp for built-in environments so listing order is deterministic.
const BUILTIN_CREATED: &str = "2026-01-01T00:00:00Z";

/// Manages built-in simulation environments and persisted procedural RL environments under `<data_dir>/rl/envs/`.
pub struct RlEnvs {
    dir: PathBuf,
    saved: RwLock<Vec<RlEnv>>,
}

impl RlEnvs {
    /// Opens `<data_dir>/rl/envs/` and loads all persisted custom and agent-generated environments.
    pub fn open(dir: PathBuf) -> Self {
        let mut saved = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for entry in rd.flatten() {
                let path = entry.path();
                if path.extension().and_then(|s| s.to_str()) != Some("json") {
                    continue;
                }
                match read_json::<RlEnv>(&path) {
                    Some(env) => saved.push(env),
                    None => tracing::warn!("skipping unreadable RL env {}", path.display()),
                }
            }
        }
        sort_newest(&mut saved, |e| (&e.created, &e.id));
        Self { dir, saved: RwLock::new(saved) }
    }

    crate::util::delegate_methods! {
        /// Lists persisted (newest first) and built-in RL environments matching `filter`.
        pub fn list(&self, filter: &RlEnvFilter) -> Vec<RlEnv> => list_saved_and_builtin(&self.saved, filter);
        /// Returns one RL environment by id (built-in or persisted).
        pub fn get(&self, id: &str) -> Result<RlEnv> => get_saved_or_builtin(&self.saved, id);
        /// Instantiates a live executable [`Environment`] along with its semantic class list and [`RlEnv`] metadata.
        pub fn instantiate(&self, id: &str) -> Result<(Box<dyn Environment>, Vec<String>, RlEnv)> => instantiate_env_meta(self.get(id)?);
        /// Renders a deterministic preview frame of environment `id` at `seed` after `step.min(64)` steps as PNG.
        pub fn preview(&self, id: &str, seed: u64, step: u32) -> Result<ImageData> => preview_env_meta(self.get(id)?, seed, step);
        fn write_env(&self, env: &RlEnv) -> Result<()> => crate::util::write_pretty(&self.dir.join(format!("{}.json", env.id)), env);
    }

    /// Validates, smoke-tests, and persists a custom procedural RL environment (`POST /api/rl/envs`).
    pub fn create(&self, req: CreateRlEnvRequest) -> Result<RlEnv> {
        let validated = validate_custom_env(req)?;
        let mut guard = write_rw(&self.saved);
        let id = self.next_id(&guard, &validated.name);
        let record = validated.into_record(id);
        self.write_env(&record)?;
        guard.push(record.clone());
        Ok(record)
    }

    /// Persists an already validated and smoke-tested agent-generated [`RlEnv`].
    pub(crate) fn save_generated(&self, mut record: RlEnv) -> Result<RlEnv> {
        let mut guard = write_rw(&self.saved);
        let id = self.next_id(&guard, &record.name);
        record.id = id.clone();
        record.preview_url = format!("/api/rl/envs/{id}/preview");
        self.write_env(&record)?;
        guard.push(record.clone());
        Ok(record)
    }

    /// Deletes a saved custom or agent-generated environment (`400 invalid_body` for built-ins).
    pub fn delete(&self, id: &str) -> Result<()> {
        if id.starts_with("builtin:") {
            return Err(err_invalid_body("built-in environments cannot be deleted")
                .hint("only custom and agent-generated environments can be deleted"));
        }
        let mut guard = write_rw(&self.saved);
        let pos = guard.iter().position(|e| e.id == id).ok_or_else(|| err_env_not_found(id))?;
        remove_file_if_exists(&self.dir.join(format!("{id}.json")))?;
        guard.remove(pos);
        Ok(())
    }

    fn next_id(&self, existing: &[RlEnv], name: &str) -> String {
        let seed = fnv1a(name.as_bytes()) ^ unix_now().to_bits();
        unique_id("rlenv", seed, |cand| {
            existing.iter().any(|e| e.id == cand) || self.dir.join(format!("{cand}.json")).exists()
        })
    }
}

crate::util::delegate_methods! {
    /// Renders a deterministic PNG preview of an [`RlEnv`] descriptor at `(seed, step)`.
    pub(crate) fn preview_env_meta(meta: RlEnv, seed: u64, step: u32) -> Result<ImageData> => render_preview_png(instantiate_env_meta(meta)?.0.as_mut(), seed, step);
    /// Returns metadata for all 10 built-in simulation environments (`builtin:<name>`).
    pub(crate) fn builtin_envs() -> Vec<RlEnv> => ALL_ENV_NAMES.iter().filter_map(|&n| builtin_env_meta(n)).collect();
    fn infer_base_kind(base_model_id: &str) -> Option<RlBaseModelKind> => RlBaseModelKind::parse(base_model_id.split_once(':')?.0);
}

/// Lists saved (newest first) + built-in RL environments matching `filter` (shared by real & mock).
pub(crate) fn list_saved_and_builtin(saved: &RwLock<Vec<RlEnv>>, filter: &RlEnvFilter) -> Vec<RlEnv> {
    let mut out = read_rw(saved).clone();
    sort_newest(&mut out, |e| (&e.created, &e.id));
    out.extend(builtin_envs());
    out.retain(|e| filter.matches(e));
    out
}

/// Finds one RL environment by id across built-ins and `saved` (shared by real & mock).
pub(crate) fn get_saved_or_builtin(saved: &RwLock<Vec<RlEnv>>, id: &str) -> Result<RlEnv> {
    if let Some(name) = id.strip_prefix("builtin:") {
        return builtin_env_meta(name).ok_or_else(|| err_env_not_found(id));
    }
    read_rw(saved).iter().find(|e| e.id == id).cloned().ok_or_else(|| err_env_not_found(id))
}

/// Instantiates a live [`Environment`] from its [`RlEnv`] descriptor (shared by real & mock).
pub(crate) fn instantiate_env_meta(meta: RlEnv) -> Result<(Box<dyn Environment>, Vec<String>, RlEnv)> {
    if let Some(name) = meta.id.strip_prefix("builtin:") {
        let env = create_env(
            name,
            EnvConfig {
                resolution: meta.resolution,
                fps: meta.fps,
                max_steps: meta.max_steps,
                continuous: None,
            },
        )
        .map_err(|e| Error::internal(format!("instantiating built-in env '{name}': {e}")))?;
        let classes = meta.classes.clone();
        return Ok((env, classes, meta));
    }
    let id = &meta.id;
    let spec_val = meta
        .spec
        .clone()
        .ok_or_else(|| Error::internal(format!("RL environment '{id}' is missing its spec")))?;
    let spec: ProceduralEnvSpec = serde_json::from_value(spec_val)
        .map_err(|e| Error::internal(format!("parsing spec of RL environment '{id}': {e}")))?;
    let proc_env = ProceduralEnv::new(spec)
        .map_err(|e| Error::internal(format!("building ProceduralEnv '{id}': {e}")))?;
    let classes = proc_env.class_names().to_vec();
    Ok((Box::new(proc_env), classes, meta))
}

/// Validated, smoke-tested custom environment ready to be assigned an id and stored.
pub(crate) struct ValidatedCustomEnv {
    pub(crate) name: String,
    record: RlEnv,
}

impl ValidatedCustomEnv {
    /// Set the assigned environment identifier and its matching preview URL.
    pub(crate) fn into_record(mut self, id: String) -> RlEnv {
        self.record.preview_url = format!("/api/rl/envs/{id}/preview");
        self.record.id = id;
        self.record
    }
}

/// Validates and smoke-tests a [`CreateRlEnvRequest`], returning a [`ValidatedCustomEnv`].
pub(crate) fn validate_custom_env(req: CreateRlEnvRequest) -> Result<ValidatedCustomEnv> {
    let mut spec: ProceduralEnvSpec = serde_json::from_value(req.spec)
        .map_err(|e| err_invalid_body(format!("invalid ProceduralEnvSpec: {e}")))?;
    if let Some(name) = trimmed(req.name.as_deref()) {
        spec.name = name.chars().take(80).collect();
    }
    let mut env =
        ProceduralEnv::new(spec.clone()).map_err(|e| err_invalid_body(format!("invalid env spec: {e}")))?;
    env.smoke_test(0, 8).map_err(|e| err_invalid_body(format!("environment failed smoke test: {e}")))?;
    let classes = env.class_names().to_vec();
    let objectives =
        if req.objectives.is_empty() { derive_default_objectives(&spec) } else { req.objectives };
    let base_model_kind = req.base_model_id.as_deref().and_then(infer_base_kind);
    let spec_json = serde_json::to_value(&spec)
        .map_err(|e| Error::internal(format!("serializing ProceduralEnvSpec: {e}")))?;
    let name = spec.name.clone();
    let record = RlEnv {
        id: String::new(),
        name: spec.name,
        description: spec.description,
        source: RlEnvSource::Custom,
        difficulty: req.difficulty,
        base_model_id: req.base_model_id,
        base_model_kind,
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
        preview_url: String::new(),
        created: rfc3339(unix_now()),
    };
    Ok(ValidatedCustomEnv { name, record })
}

/// Renders a deterministic PNG preview of any [`Environment`] at `(seed, step)`.
pub(crate) fn render_preview_png(env: &mut dyn Environment, seed: u64, step: u32) -> Result<ImageData> {
    let steps = step.min(MAX_PREVIEW_STEPS);
    let mut out = env.reset(seed);
    let actions = deterministic_preview_actions(&env.action_space());
    if !actions.is_empty() {
        for s in 0..steps {
            let act = &actions[(s as usize) % actions.len()];
            out = env.step(act);
            if out.done.is_done() && s + 1 < steps {
                out = env.reset(seed.wrapping_add(u64::from(s) + 1));
            }
        }
    }
    encode_png(&out.frame)
}

fn deterministic_preview_actions(space: &ActionSpace) -> Vec<Action> {
    match space {
        ActionSpace::Discrete { names } => (0..names.len() as u32).map(Action::Discrete).collect(),
        ActionSpace::Continuous { dim, low, high, .. } => vec![
            space.default_action(),
            Action::Continuous((0..*dim).map(|i| 0.5 * high[i]).collect()),
            Action::Continuous((0..*dim).map(|i| 0.5 * low[i]).collect()),
            Action::Continuous(
                (0..*dim).map(|i| if i % 2 == 0 { 0.4 * high[i] } else { 0.4 * low[i] }).collect(),
            ),
        ],
    }
}

/// Derives object-aware [`OmniPlanObjective`]s from a [`ProceduralEnvSpec`]'s reward rules.
pub(crate) fn derive_default_objectives(spec: &ProceduralEnvSpec) -> Vec<OmniPlanObjective> {
    let mut out = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];
    let player = spec.player.class_name.clone();
    if let Some(ref target) = spec.rules.approach_class
        && spec.rules.approach_weight.abs() > 1e-4
    {
        out.push(OmniPlanObjective::Approach {
            actor_class: player.clone(),
            target_class: target.clone(),
            weight: spec.rules.approach_weight.abs().clamp(0.1, 5.0),
        });
    }
    if let Some(ref hazard) = spec.rules.avoid_class
        && spec.rules.avoid_penalty.abs() > 1e-4
    {
        out.push(OmniPlanObjective::Avoid {
            actor_class: player,
            hazard_class: hazard.clone(),
            min_dist_norm: spec.rules.avoid_min_dist.clamp(0.05, 0.8),
            penalty: spec.rules.avoid_penalty.abs().clamp(0.1, 5.0),
        });
    }
    out
}

/// Returns metadata for one built-in simulation environment by bare name (`arena`, `pong`, ...).
pub(crate) fn builtin_env_meta(name: &str) -> Option<RlEnv> {
    let canonical = ALL_ENV_NAMES.iter().copied().find(|&n| n.eq_ignore_ascii_case(name))?;
    let env = create_env(
        canonical,
        EnvConfig {
            resolution: [DEFAULT_BUILTIN_RES, DEFAULT_BUILTIN_RES],
            max_steps: DEFAULT_BUILTIN_STEPS,
            ..EnvConfig::default()
        },
    )
    .ok()?;
    let (display, description, difficulty) = builtin_copy(canonical);
    let classes: Vec<String> =
        env_entity_classes(canonical).unwrap_or(&[]).iter().map(|s| (*s).to_string()).collect();
    let id = format!("builtin:{canonical}");
    Some(RlEnv {
        id: id.clone(),
        name: display.to_string(),
        description: description.to_string(),
        source: RlEnvSource::Builtin,
        difficulty,
        base_model_id: None,
        base_model_kind: None,
        rationale: None,
        goal: None,
        generated_by: None,
        resolution: env.resolution(),
        fps: env.fps(),
        max_steps: DEFAULT_BUILTIN_STEPS,
        action_space: from_data_action_space(&env.action_space()),
        classes,
        objectives: vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
        spec: None,
        preview_url: format!("/api/rl/envs/{id}/preview"),
        created: BUILTIN_CREATED.to_string(),
    })
}

fn builtin_copy(name: &str) -> (&'static str, &'static str, RlEnvDifficulty) {
    use RlEnvDifficulty::{Easy, Hard, Medium};
    match name {
        "arena" => (
            "Arena",
            "2D physics arena with a controllable player disc, elastic obstacles, and collectible stars.",
            Easy,
        ),
        "breakout" => (
            "Breakout",
            "Arcade brick-breaker with paddle control, swept ball collisions, and a persistent brick grid.",
            Medium,
        ),
        "drive" => (
            "Drive",
            "Top-down continuous steering and throttle driving on a closed track with checkpoints and hazards.",
            Medium,
        ),
        "pong" => {
            ("Pong", "Classic paddle rally against an AI opponent with elastic angle deflection.", Easy)
        }
        "snake" => {
            ("Snake", "Grid navigation collecting food while avoiding walls and a growing tail.", Medium)
        }
        "shooter" => (
            "Space Shooter",
            "Top-down arcade shooter dodging incoming waves and firing at moving enemies.",
            Hard,
        ),
        "pacman" => ("Maze Chaser", "Corridor maze pellet collection while evading patrolling ghosts.", Hard),
        "fps3d" => (
            "Raycaster 3D Arena",
            "First-person 3D raycasted corridor navigation and target engagement.",
            Hard,
        ),
        "flight3d" => (
            "3D Flight Rings",
            "First-person 3D flight control threading through aerial checkpoint rings.",
            Hard,
        ),
        "racer3d" => (
            "3D Pseudo-3D Racer",
            "High-speed pseudo-3D road racing overtaking traffic around curved horizons.",
            Hard,
        ),
        _ => ("Built-in Environment", "Built-in FOLO simulation environment.", Medium),
    }
}
