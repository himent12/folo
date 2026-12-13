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

    /// Toggles selection of an RL environment id.
    pub fn toggle_env(&mut self, id: &str) {
        if !self.selected_env_ids.remove(id) {
            self.selected_env_ids.insert(id.to_string());
        }
    }

    /// Selects every loaded environment.
    pub fn select_all_envs(&mut self) {
        if let Some(envs) = self.envs.ready() {
            self.selected_env_ids = envs.iter().map(|e| e.id.clone()).collect();
        }
    }

    /// Clears environment selection.
    pub fn clear_env_selection(&mut self) {
        self.selected_env_ids.clear();
    }

    /// Collects all held decoded preview textures for clean GPU/image release.
    pub fn take_textures(&mut self) -> Vec<Arc<RenderImage>> {
        self.preview_images.drain().map(|(_, img)| img).collect()
    }
}
