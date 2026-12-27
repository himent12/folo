//! Client state for the World Models screen: fetched lists, active interactive session,
//! decoded frames, counterfactual rollout branches, sparkline history, and inline forms.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use folo_ui::{App, Entity, Focusable, RenderImage, Subscription, Window};

use crate::api::*;
use crate::input::TextInput;
use crate::store::Load;

pub const WORLD_ENV_OPTIONS: [&str; 3] = ["arena", "breakout", "drive"];
pub const WORLD_SOLVERS: [WorldOdeSolver; 4] =
    [WorldOdeSolver::Euler, WorldOdeSolver::Midpoint, WorldOdeSolver::Heun, WorldOdeSolver::UniPc2];
pub const WORLD_DENOISE_STEPS: [u32; 3] = [1, 2, 4];
pub const WORLD_EPISODES_OPTIONS: [u32; 3] = [8, 16, 32];
pub const WORLD_STEPS_OPTIONS: [u32; 3] = [16, 32, 64];
pub const WORLD_RES_OPTIONS: [u32; 2] = [64, 128];
pub const WORLD_SIZE_PRESETS: [(u32, u32); 5] = [(64, 64), (128, 72), (128, 128), (256, 144), (256, 256)];
pub const WORLD_ARCHS: [WorldArch; 3] = [WorldArch::FoloWorldN, WorldArch::FoloWorldS, WorldArch::FoloWorldM];
pub const WORLD_EPOCHS_OPTIONS: [u32; 3] = [10, 25, 50];
pub const WORLD_MEMORY_OPTIONS: [u32; 4] = [0, 16, 32, 64];
pub const WORLD_BPTT_OPTIONS: [u32; 4] = [1, 2, 4, 8];
pub const WORLD_SELF_FORCING_OPTIONS: [Option<f32>; 5] = [None, Some(0.0), Some(0.25), Some(0.5), Some(0.75)];
pub const WORLD_TERMINAL_OVERSAMPLE_OPTIONS: [Option<u32>; 4] = [None, Some(2), Some(4), Some(8)];

/// Parses a world frame width or height: must be a multiple of 8 in `8..=512`.
pub fn parse_world_dim(s: &str) -> Option<u32> {
    s.trim().parse::<u32>().ok().filter(|&v| (8..=512).contains(&v) && v.is_multiple_of(8))
}

/// Active sub-tab of the World Models screen.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum WorldTab {
    #[default]
    Playground,
    Datasets,
    Runs,
    Models,
    Rl,
}

impl WorldTab {
    pub fn index(self) -> usize {
        match self {
            Self::Playground => 0,
            Self::Datasets => 1,
            Self::Runs => 2,
            Self::Models => 3,
            Self::Rl => 4,
        }
    }

    pub fn from_index(i: usize) -> Self {
        match i {
            1 => Self::Datasets,
            2 => Self::Runs,
            3 => Self::Models,
            4 => Self::Rl,
            _ => Self::Playground,
        }
    }
}

/// Inline form to generate a synthetic world episode dataset.
pub struct WorldSynthForm {
    pub seq: u64,
    pub name: Entity<TextInput>,
    pub env_idx: usize,
    pub episodes_idx: usize,
    pub steps_idx: usize,
    pub res_idx: usize,
    pub submitting: bool,
    pub error: Option<ApiError>,
}

/// Inline form to launch a new world model training run (rectangular W×H, SOTA memory/BPTT/
/// self-forcing/terminal/RAM/flip/VAE controls, and optional cloud compute target).
pub struct WorldNewRunForm {
    pub seq: u64,
    pub name: Entity<TextInput>,
    pub dataset_idx: usize,
    pub arch_idx: usize,
    pub epochs_idx: usize,
    pub width: u32,
    pub height: u32,
    pub width_input: Entity<TextInput>,
    pub height_input: Entity<TextInput>,
    pub width_invalid: bool,
    pub height_invalid: bool,
    pub solver_idx: usize,
    pub amp: bool,
    pub memory_idx: usize,
    pub bptt_idx: usize,
    pub self_forcing_idx: usize,
    pub terminal_oversample_idx: usize,
    pub cache_ram: bool,
    pub flip_augment: bool,
    pub vae_id: Entity<TextInput>,
    pub run_on: Option<String>,
    pub offer: Option<String>,
    pub max_hours: f32,
    pub hours_input: Entity<TextInput>,
    pub hours_invalid: bool,
    pub submitting: bool,
    pub error: Option<ApiError>,
    pub _subs: Vec<Subscription>,
}

/// One decoded counterfactual branch in the Playground comparison view.
#[derive(Clone)]
pub struct WorldBranchPreview {
    pub label: String,
    pub frames: Vec<WorldStepFrame>,
    pub decoded: Option<Arc<RenderImage>>,
    pub cumulative_reward: Option<f32>,
    pub any_done: bool,
}

/// Non-mutating counterfactual rollout results branched from the current session state.
#[derive(Clone)]
pub struct WorldRolloutView {
    pub start_step: u64,
    pub latency_ms: f64,
    pub branches: Vec<WorldBranchPreview>,
}

/// A decoded session image and the step it actually shows. The simulation can
/// advance even when downloading the next image fails.
pub struct SessionFrame {
    pub step: u64,
    pub image: Arc<RenderImage>,
}

/// All World Models UI state held per connected server.
pub struct WorldState {
    pub epoch: u64,
    pub tab: WorldTab,
    pub(crate) rl: super::rl::Lab,
    pub envs: Load<WorldEnvList>,
    pub datasets: Load<WorldDatasetList>,
    pub runs: Load<WorldRunList>,
    pub models: Load<WorldModelList>,

    // Interactive World Playground state
    pub selected_model_id: Option<String>,
    /// When set (`(run_id, checkpoint)` where checkpoint is `"best"` or `"last"`), Playground
    /// starts/restarts sessions directly from that world training run's checkpoint.
    pub active_run_source: Option<(String, String)>,
    pub selected_env: String,
    pub seed: u64,
    pub solver: WorldOdeSolver,
    pub denoise_steps: u32,
    pub session: Option<WorldSession>,
    pub session_backend: Option<Arc<dyn Backend>>,
    pub session_frame: Option<SessionFrame>,
    pub session_busy: bool,
    pub session_error: Option<ApiError>,
    pub last_reward: Option<f32>,
    pub last_done: Option<bool>,
    pub last_latency_ms: Option<f64>,
    pub latency_history: Vec<f32>,
    pub reward_history: Vec<f32>,
    pub continuous_values: Vec<f32>,
    pub rollout: Option<WorldRolloutView>,
    pub rollout_busy: bool,
    pub rollout_error: Option<ApiError>,
    pub session_seq: u64,
    pub rollout_seq: u64,

    // Datasets tab
    pub selected_dataset_id: Option<String>,
    pub(crate) inspector: super::episodes::Inspector,
    pub synth_form: Option<WorldSynthForm>,
    pub deleting_datasets: HashSet<String>,

    // Runs tab
    pub selected_run_id: Option<String>,
    pub run_metrics: HashMap<String, Load<WorldRunMetrics>>,
    pub new_run_form: Option<WorldNewRunForm>,
    pub busy_runs: HashSet<String>,
    pub runs_polling: bool,
    /// A successful mutation made the outstanding list snapshot obsolete.
    pub(super) runs_refresh_queued: bool,
    /// The displayed run list is provisional or its latest refresh failed.
    pub(crate) runs_stale: bool,
    pub metrics_polling: HashSet<String>,
    /// Runs whose last good diagnostic snapshot survived a failed refresh.
    pub(crate) metrics_stale: HashSet<String>,
    pub metrics_refresh_queued: HashSet<String>,
    pub metrics_seq: u64,
    pub metrics_ticket: HashMap<String, u64>,

    // Models tab
    pub selected_model_detail_id: Option<String>,
    pub eval_reports: HashMap<String, Load<WorldEvalReport>>,
    pub exporting_models: HashSet<String>,
    pub models_polling: bool,

    pub form_seq: u64,
}

impl Default for WorldState {
    fn default() -> Self {
        Self {
            epoch: 0,
            tab: WorldTab::Playground,
            rl: Default::default(),
            envs: Load::Idle,
            datasets: Load::Idle,
            runs: Load::Idle,
            models: Load::Idle,
            selected_model_id: None,
            active_run_source: None,
            selected_env: "arena".into(),
            seed: 42,
            solver: WorldOdeSolver::Euler,
            denoise_steps: 4,
            session: None,
            session_backend: None,
            session_frame: None,
            session_busy: false,
            session_error: None,
            last_reward: None,
            last_done: None,
            last_latency_ms: None,
            latency_history: Vec::new(),
            reward_history: Vec::new(),
            continuous_values: Vec::new(),
            rollout: None,
            rollout_busy: false,
            rollout_error: None,
            session_seq: 0,
            rollout_seq: 0,
            selected_dataset_id: None,
            inspector: Default::default(),
            synth_form: None,
            deleting_datasets: HashSet::new(),
            selected_run_id: None,
            run_metrics: HashMap::new(),
            new_run_form: None,
            busy_runs: HashSet::new(),
            runs_polling: false,
            runs_refresh_queued: false,
            runs_stale: false,
            metrics_polling: HashSet::new(),
            metrics_stale: HashSet::new(),
            metrics_refresh_queued: HashSet::new(),
            metrics_seq: 0,
            metrics_ticket: HashMap::new(),
            selected_model_detail_id: None,
            eval_reports: HashMap::new(),
            exporting_models: HashSet::new(),
            models_polling: false,
            form_seq: 0,
        }
    }
}

impl WorldState {
    /// Issues a fresh per-run metrics request ticket, superseding any older in-flight fetch.
    pub(super) fn bump_metrics_ticket(&mut self, run_id: &str) -> u64 {
        self.metrics_seq += 1;
        self.metrics_ticket.insert(run_id.to_string(), self.metrics_seq);
        self.metrics_seq
    }

    /// True when `ticket` is still the latest metrics request for `run_id`.
    pub(super) fn metrics_ticket_matches(&self, run_id: &str, ticket: u64) -> bool {
        self.metrics_ticket.get(run_id).copied() == Some(ticket)
    }

    /// Installs a successful decode, returning the old texture for release on the UI thread.
    pub fn set_session_frame(&mut self, step: u64, image: Arc<RenderImage>) -> Option<Arc<RenderImage>> {
        self.session_frame.replace(SessionFrame { step, image }).map(|old| old.image)
    }

    /// True if any inline World form text field currently holds focus.
    pub fn any_input_focused(&self, window: &Window, cx: &App) -> bool {
        let focused = |e: &Entity<TextInput>| e.read(cx).focus_handle(cx).is_focused(window);
        (self.tab == WorldTab::Rl && self.rl.seed.as_ref().is_some_and(focused))
            || self.synth_form.as_ref().is_some_and(|f| focused(&f.name))
            || self.new_run_form.as_ref().is_some_and(|f| {
                [&f.name, &f.width_input, &f.height_input, &f.vae_id, &f.hours_input].into_iter().any(focused)
            })
    }

    /// True if any loaded world training run is currently queued, running, or stopping.
    pub fn has_active_run(&self) -> bool {
        self.runs.ready().is_some_and(|l| l.runs.iter().any(|r| r.status.is_active()))
    }

    /// Drops the current counterfactual rollout and returns its decoded textures for GPU release.
    pub fn take_rollout_textures(&mut self) -> Vec<Arc<RenderImage>> {
        self.rollout
            .take()
            .map_or_else(Vec::new, |r| r.branches.into_iter().filter_map(|b| b.decoded).collect())
    }

    /// Collects all currently held `RenderImage` textures so they can be dropped cleanly.
    pub fn take_textures(&mut self) -> Vec<Arc<RenderImage>> {
        let mut out = self.take_rollout_textures();
        if let Some(frame) = self.session_frame.take() {
            out.push(frame.image);
        }
        out
    }

    fn push_capped(buf: &mut Vec<f32>, v: f32) {
        buf.push(v);
        if buf.len() > 48 {
            buf.remove(0);
        }
    }

    /// Pushes a latency sample (capped at 48 points) for the Playground sparkline.
    pub fn push_latency(&mut self, ms: f64) {
        if ms.is_finite() && ms >= 0.0 {
            Self::push_capped(&mut self.latency_history, ms as f32);
        }
    }

    /// Pushes a reward sample (capped at 48 points).
    pub fn push_reward(&mut self, r: f32) {
        if r.is_finite() {
            Self::push_capped(&mut self.reward_history, r);
        }
    }

    fn apply_continuous(&mut self, space: &WorldActionSpace, reset: bool) {
        let WorldActionSpace::Continuous { dim, low, high, .. } = space else {
            return self.continuous_values.clear();
        };
        let n = *dim as usize;
        if reset || self.continuous_values.len() != n {
            self.continuous_values.clear();
            self.continuous_values.resize(n, 0.0);
        }
        for (i, slot) in self.continuous_values.iter_mut().enumerate() {
            *slot = slot.clamp(low.get(i).copied().unwrap_or(-1.0), high.get(i).copied().unwrap_or(1.0));
        }
    }

    /// Ensures `continuous_values` matches `space` dimensions and bounds.
    pub fn sync_continuous_for(&mut self, space: &WorldActionSpace) {
        self.apply_continuous(space, false);
    }

    /// Resets `continuous_values` to clamped zeroes for `space` (used when switching models).
    pub fn reset_continuous_for(&mut self, space: &WorldActionSpace) {
        self.apply_continuous(space, true);
    }

    /// Returns the currently selected runnable world model (excluding registered VAE codecs),
    /// falling back to the first runnable model.
    pub fn active_model(&self) -> Option<&WorldModel> {
        let models = &self.models.ready()?.models;
        self.selected_model_id
            .as_deref()
            .and_then(|id| models.iter().find(|m| m.id == id && !is_world_vae(m)))
            .or_else(|| models.iter().find(|m| !is_world_vae(m)))
    }
}

/// True when a catalog entry is a registered `world-vae` spatial codec rather than a runnable
/// world flow model (`folo-server` marks VAE entries with `imgsz == 0`).
pub fn is_world_vae(m: &WorldModel) -> bool {
    m.imgsz == 0
}
