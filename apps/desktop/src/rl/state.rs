//! Client state for the Reinforcement Learning screen: agent config, base model catalog,
//! generated environments + decoded previews, training form, live SSE monitor, and policies.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use folo_ui::RenderImage;

use crate::api::*;
use crate::store::Load;

pub const RL_ENV_COUNTS: [u32; 4] = [2, 4, 6, 8];
pub const RL_DIFFICULTY_SPREADS: [(&str, &str); 4] = [
    ("curriculum", "Curriculum"),
    ("easy-to-hard", "Easy to hard"),
    ("balanced", "Balanced"),
    ("adversarial", "Adversarial"),
];
pub const RL_PRESETS: [RlPreset; 3] = [RlPreset::Fast, RlPreset::Balanced, RlPreset::Sota];

/// Active sub-tab of the RL screen.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum RlTab {
    #[default]
    Studio,
    Runs,
    Policies,
}

impl RlTab {
    pub fn index(self) -> usize {
        match self {
            Self::Studio => 0,
            Self::Runs => 1,
            Self::Policies => 2,
        }
    }

    pub fn from_index(i: usize) -> Self {
        match i {
            1 => Self::Runs,
            2 => Self::Policies,
            _ => Self::Studio,
        }
    }
}

/// All RL screen state held per connected server.
pub struct RlState {
    pub epoch: u64,
    pub tab: RlTab,

    // Coding agent selection (Claude Code / Codex / Antigravity)
    pub agents: Load<Vec<LabelAgent>>,
    pub agent_id: LabelAgentId,
    pub model_idx: usize,
    pub effort: LabelEffort,
    pub fast: bool,

    // Base models & environments
    pub base_models: Load<Vec<RlBaseModel>>,
    pub selected_base_id: Option<String>,
    pub envs: Load<Vec<RlEnv>>,
    pub selected_env_ids: BTreeSet<String>,
    pub env_selection_touched: bool,
    pub previews: HashMap<String, Vec<u8>>,
    pub preview_images: HashMap<String, Arc<RenderImage>>,
    pub preview_loading: HashSet<String>,
    pub preview_failed: HashSet<String>,

    // Agent environment generation form
    pub goal: String,
    pub count: u32,
    pub difficulty_spread: String,
    pub generating: bool,
    pub gen_seq: u64,
    pub last_rationale: Option<String>,
    pub last_usage: Option<LabelUsage>,
    pub gen_error: Option<String>,

    // Training form & live tracking
    pub preset: RlPreset,
    pub iterations: u32,
    pub episodes_per_env: u32,
    pub dyna_rounds: u32,
    pub horizon: u32,
    pub adapt_epochs: u32,
    pub runs: Load<Vec<RlRun>>,
    pub active_run_id: Option<String>,
    pub active_metrics: Option<RlRunMetrics>,
    pub policies: Load<Vec<RlPolicy>>,
    pub starting_run: bool,
    pub run_error: Option<String>,
    pub busy_runs: HashSet<String>,
    pub busy_envs: HashSet<String>,
    pub busy_policies: HashSet<String>,
    pub events: Option<(String, RlSubscription)>,
    pub subscribing: Option<String>,
}

impl Default for RlState {
    fn default() -> Self {
        Self {
            epoch: 0,
            tab: RlTab::Studio,
            agents: Load::Idle,
            agent_id: LabelAgentId::Codex,
            model_idx: 0,
            effort: LabelEffort::Medium,
            fast: false,
            base_models: Load::Idle,
            selected_base_id: None,
            envs: Load::Idle,
            selected_env_ids: BTreeSet::new(),
            env_selection_touched: false,
            previews: HashMap::new(),
            preview_images: HashMap::new(),
            preview_loading: HashSet::new(),
            preview_failed: HashSet::new(),
            goal: String::new(),
            count: 4,
            difficulty_spread: "curriculum".into(),
            generating: false,
            gen_seq: 0,
            last_rationale: None,
            last_usage: None,
            gen_error: None,
            preset: RlPreset::Balanced,
            iterations: 20,
            episodes_per_env: 4,
            dyna_rounds: 2,
            horizon: 6,
            adapt_epochs: 1,
            runs: Load::Idle,
            active_run_id: None,
            active_metrics: None,
            policies: Load::Idle,
            starting_run: false,
            run_error: None,
            busy_runs: HashSet::new(),
            busy_envs: HashSet::new(),
            busy_policies: HashSet::new(),
            events: None,
            subscribing: None,
        }
    }
}

impl RlState {
    /// Applies a preset's default iteration/rollout/Dyna/horizon/adaptation budgets.
    pub fn apply_preset(&mut self, preset: RlPreset) {
        self.preset = preset;
        match preset {
            RlPreset::Fast => {
                self.iterations = 8;
                self.episodes_per_env = 2;
                self.dyna_rounds = 1;
                self.horizon = 4;
                self.adapt_epochs = 1;
            }
            RlPreset::Balanced => {
                self.iterations = 20;
                self.episodes_per_env = 4;
                self.dyna_rounds = 2;
                self.horizon = 6;
                self.adapt_epochs = 1;
            }
            RlPreset::Sota => {
                self.iterations = 50;
                self.episodes_per_env = 8;
                self.dyna_rounds = 4;
                self.horizon = 10;
                self.adapt_epochs = 3;
            }
        }
    }

    /// Currently selected coding agent entry, falling back to the first available or first listed.
    pub fn selected_agent(&self) -> Option<&LabelAgent> {
        let list = self.agents.ready()?;
        list.iter()
            .find(|a| a.id == self.agent_id)
            .or_else(|| list.iter().find(|a| a.available))
            .or_else(|| list.first())
    }

    /// Selected model override string (or `None` when using the agent's default model).
    pub fn selected_model_id(&self) -> Option<String> {
        let a = self.selected_agent()?;
        if self.model_idx == 0 { None } else { a.models.get(self.model_idx - 1).map(|m| m.id.clone()) }
    }

    /// Whether the currently selected agent/model supports the fast service tier.
    pub fn supports_fast(&self) -> bool {
        let Some(a) = self.selected_agent() else { return false };
        if self.model_idx == 0 { a.fast } else { a.models.get(self.model_idx - 1).is_some_and(|m| m.fast) }
    }

    /// Currently selected base model, falling back to the first loaded base model.
    pub fn selected_base(&self) -> Option<&RlBaseModel> {
        let list = self.base_models.ready()?;
        self.selected_base_id
            .as_deref()
            .and_then(|id| list.iter().find(|m| m.id == id))
            .or_else(|| list.first())
    }

    /// Currently focused/active RL run.
    pub fn active_run(&self) -> Option<&RlRun> {
        let list = self.runs.ready()?;
        self.active_run_id
            .as_deref()
            .and_then(|id| list.iter().find(|r| r.id == id))
            .or_else(|| list.iter().find(|r| !r.status.is_terminal()))
            .or_else(|| list.first())
    }

    /// Auto-selects a single compatible default environment: when the selected base model declares
    /// an explicit `action_space`, picks the first environment matching it (or leaves selection
    /// empty when none match); otherwise falls back to the first available environment.
    pub fn select_default_env(&mut self) {
        let Some(envs) = self.envs.ready() else { return };
        let picked = match self.selected_base().and_then(|b| b.action_space.as_ref()) {
            Some(sp) => envs.iter().find(|e| action_spaces_compatible(&e.action_space, sp)),
            None => envs.first(),
        };
        self.selected_env_ids.clear();
        if let Some(env) = picked {
            self.selected_env_ids.insert(env.id.clone());
        }
    }

    /// Revalidates selected environments whenever the active base model changes: recomputes the
    /// automatic default if untouched, or prunes environments incompatible with the new base's
    /// declared `action_space`.
    pub fn on_base_model_changed(&mut self) {
        if !self.env_selection_touched {
            self.select_default_env();
            return;
        }
        let Some(sp) = self.selected_base().and_then(|b| b.action_space.clone()) else { return };
        let Some(envs) = self.envs.ready() else { return };
        self.selected_env_ids.retain(|id| {
            envs.iter().find(|e| &e.id == id).is_some_and(|e| action_spaces_compatible(&e.action_space, &sp))
        });
    }

    /// Toggles selection of an RL environment id.
    pub fn toggle_env(&mut self, id: &str) {
        self.env_selection_touched = true;
        if !self.selected_env_ids.remove(id) {
            self.selected_env_ids.insert(id.to_string());
        }
    }

    /// Selects loaded environments sharing a compatible action space: scoped to the selected
    /// base model's action space (if any), else the first currently selected environment, else the
    /// first available environment.
    pub fn select_all_envs(&mut self) {
        self.env_selection_touched = true;
        let Some(envs) = self.envs.ready() else { return };
        if envs.is_empty() {
            self.selected_env_ids.clear();
            return;
        }
        let target_space = self.selected_base().and_then(|b| b.action_space.clone()).or_else(|| {
            envs.iter()
                .find(|e| self.selected_env_ids.contains(&e.id))
                .or_else(|| envs.first())
                .map(|e| e.action_space.clone())
        });
        let Some(target) = target_space else {
            self.selected_env_ids.clear();
            return;
        };
        self.selected_env_ids = envs
            .iter()
            .filter(|e| action_spaces_compatible(&e.action_space, &target))
            .map(|e| e.id.clone())
            .collect();
    }

    /// Clears environment selection.
    pub fn clear_env_selection(&mut self) {
        self.env_selection_touched = true;
        self.selected_env_ids.clear();
    }

    /// Collects all held decoded preview textures for clean GPU/image release.
    pub fn take_textures(&mut self) -> Vec<Arc<RenderImage>> {
        self.preview_images.drain().map(|(_, img)| img).collect()
    }
}

/// True when both action spaces are valid, non-empty, and match in full meaning (exact ordered
/// discrete `names`, or exact continuous `dim`, `names`, `low`, and `high`), matching the live
/// server's `ActionSpace` validation.
pub fn action_spaces_compatible(a: &WorldActionSpace, b: &WorldActionSpace) -> bool {
    match (a, b) {
        (WorldActionSpace::Discrete { names: x }, WorldActionSpace::Discrete { names: y }) => {
            !x.is_empty() && x.iter().all(|n| !n.trim().is_empty()) && x == y
        }
        (
            WorldActionSpace::Continuous { dim: dx, names: nx, low: lx, high: hx },
            WorldActionSpace::Continuous { dim: dy, names: ny, low: ly, high: hy },
        ) => {
            let d = *dx as usize;
            *dx > 0
                && dx == dy
                && lx.len() == d
                && hx.len() == d
                && (nx.is_empty() || nx.len() == d)
                && nx.iter().all(|n| !n.trim().is_empty())
                && lx.iter().zip(hx.iter()).all(|(lo, hi)| lo.is_finite() && hi.is_finite() && lo <= hi)
                && nx == ny
                && lx == ly
                && hx == hy
        }
        _ => false,
    }
}
