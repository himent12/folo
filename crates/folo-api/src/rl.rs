//! Reinforcement learning and agent-generated RL environments (docs/API.md, *Reinforcement learning*):
//! base model catalog and registration, agent-generated and custom RL environments, RL training runs,
//! SSE progress events, metrics, and trained policies. Everything under `/api/rl`.

use serde::{Deserialize, Serialize};

use crate::{LabelAgentId, LabelEffort, LabelUsage, OmniPlanObjective, StatusEvent, WorldActionSpace};

/// [`SystemResponse::features`](crate::SystemResponse::features): the `/api/rl` endpoints exist.
pub const FEATURE_RL: &str = "rl";

defaults! {
    fn default_rl_env_count() -> u32 = 4;
    fn default_rl_iterations() -> u32 = 20;
    fn default_rl_episodes_per_env() -> u32 = 4;
    fn default_rl_dyna_rounds() -> u32 = 2;
    fn default_rl_horizon() -> u32 = 6;
    fn default_rl_batch_size() -> u32 = 8;
    fn default_rl_device() -> String = "auto".into();
    fn default_rl_seed() -> u64 = 42;
}

api_enums! {
    /// Kind of model that can seed an RL training run.
    #[serde(rename_all = "kebab-case")]
    [Hash]
    RlBaseModelKind {
        Detect => "Object detection model (`detect:<id>`), whose backbone features can transfer to RL.",
        World => "Action-conditioned video world model (`world:<id>`).",
        Omni => "Unified Vision-World (`FoloOmniModel`) model (`omni:<id>`).",
        OmniRl => "Unified Vision-World model that already includes RL actor-critic heads (`omni-rl:<id>`).",
    }
    /// Origin of an [`RlEnv`].
    #[serde(rename_all = "lowercase")]
    [Hash]
    RlEnvSource {
        Builtin => "Built-in simulation environment bundled with FOLO.",
        Agent => "Procedural environment synthesized by a coding agent CLI.",
        Custom => "User-supplied environment created directly via the API.",
    }
    /// Target difficulty tier of an [`RlEnv`].
    #[serde(rename_all = "lowercase")]
    [Default, Hash]
    RlEnvDifficulty {
        Easy => "Introductory environment with forgiving dynamics and clear rewards.",
        #[default] Medium => "Balanced environment testing core control and perception skills.",
        Hard => "Challenging environment with tight margins, sparse rewards, or fast dynamics.",
        Adversarial => "Stress-test environment designed to expose failure modes and edge cases.",
    }
    /// Lifecycle state of an [`RlRun`].
    #[serde(rename_all = "lowercase")]
    [Hash]
    RlRunStatus {
        Queued => "Waiting to start on a compute device.",
        Running => "Actively executing the RL pipeline.",
        Done => "Finished all scheduled iterations.",
        Failed => "Ended on an error; see `error`.",
        Stopped => "Stopped on request before completing all iterations.",
    }
    /// Current pipeline stage of an [`RlRun`].
    #[serde(rename_all = "snake_case")]
    [Default, Hash]
    RlRunPhase {
        #[default] Queued => "Waiting in the queue.",
        PreparingBase => "Loading or adapting the base model weights into the RL architecture.",
        AdaptingDynamics => "Fine-tuning world dynamics on the selected environments before RL updates.",
        CollectingEpisodes => "Rolling out trajectories in the selected environments.",
        TrainingRl => "Optimizing actor-critic policy and value heads (real and/or imagined Dyna rollouts).",
        Evaluating => "Measuring policy returns across the selected environments.",
        Done => "All phases completed and artifacts saved.",
        Failed => "Pipeline aborted due to an error.",
        Stopped => "Pipeline halted on user stop request.",
    }
    /// High-level training recipe preset for an [`RlRunConfig`].
    #[serde(rename_all = "lowercase")]
    [Default, Hash]
    RlPreset {
        Fast => "Fast iteration preset with lightweight rollout and update budgets.",
        #[default] Balanced => "Balanced preset trading off sample efficiency, quality, and wall time.",
        Sota => "Maximum-quality preset with deeper imagination horizons and full optimization budgets.",
    }
}

enum_str!(RlBaseModelKind [ALL, parse] {
    Detect => "detect",
    World => "world",
    Omni => "omni",
    OmniRl => "omni-rl",
});

enum_str!(RlEnvSource [ALL, parse] {
    Builtin => "builtin",
    Agent => "agent",
    Custom => "custom",
});

enum_str!(RlEnvDifficulty [ALL, parse] {
    Easy => "easy",
    Medium => "medium",
    Hard => "hard",
    Adversarial => "adversarial",
});

enum_str!(RlRunStatus [ALL, parse] {
    Queued => "queued",
    Running => "running",
    Done => "done",
    Failed => "failed",
    Stopped => "stopped",
});

enum_str!(RlRunPhase [ALL, parse] {
    Queued => "queued",
    PreparingBase => "preparing_base",
    AdaptingDynamics => "adapting_dynamics",
    CollectingEpisodes => "collecting_episodes",
    TrainingRl => "training_rl",
    Evaluating => "evaluating",
    Done => "done",
    Failed => "failed",
    Stopped => "stopped",
});

enum_str!(RlPreset [ALL, parse] {
    Fast => "fast",
    Balanced => "balanced",
    Sota => "sota",
});

impl RlRunStatus {
    /// True once the run has reached a terminal state (`done`, `failed`, or `stopped`).
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Done | Self::Failed | Self::Stopped)
    }
}

api_structs! {
    /// One base model available to seed an RL training run (`GET /api/rl/base-models`).
    RlBaseModel {
        pub id: String => "Composite id scoped by kind, e.g. `detect:<id>`, `world:<id>`, `omni:<id>`, or `omni-rl:<id>`.",
        pub source_id: String => "Underlying model or checkpoint id within its source registry.",
        pub kind: RlBaseModelKind => "Base model family.",
        pub name: String => "Display name.",
        pub arch: String => "Architecture identifier, e.g. `folo-omni-n` or `folo-world-s`.",
        #[serde(default)] pub classes: Vec<String> => "Detection class names known by this model, in index order.",
        pub resolution: [u32; 2] => "Nominal input frame resolution `[width, height]` in pixels.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub action_space: Option<WorldActionSpace> =>
            "Action space supported by this model, if it already has an action interface.",
        #[serde(default)] pub predict_reward_done: bool =>
            "True when the model includes auxiliary reward and terminal (`done`) prediction heads.",
        #[serde(default)] pub size_bytes: u64 => "Weights file size on disk in bytes.",
        pub created: String => "RFC 3339 creation or registration time.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub path: Option<String> =>
            "Server-local path to the weights file when registered from disk.",
        #[serde(default)] pub ready_for_direct_rl: bool =>
            "True when the model can enter RL optimization immediately without a prior architecture adaptation stage.",
    }
    /// `GET /api/rl/base-models`.
    RlBaseModelList {
        pub models: Vec<RlBaseModel> => "Available RL base models, newest first.",
    }
    /// `POST /api/rl/base-models`: register a local weights file as an RL base model.
    RegisterRlBaseModel {
        #[serde(default)] pub name: Option<String> => "Optional display name; defaults to the file stem.",
        pub path: String => "Server-local path to the `.folo` weights file.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub vae_path: Option<String> =>
            "Optional server-local path to a matching spatial VAE weights file for latent-space models.",
    }
    /// Coding agent provenance metadata for an agent-generated [`RlEnv`].
    [Eq]
    RlEnvGenerator {
        pub agent: LabelAgentId => "Coding agent CLI that synthesized this environment.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub model: Option<String> =>
            "Model identifier requested from the agent CLI, if specified.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub effort: Option<LabelEffort> =>
            "Reasoning effort requested from the agent CLI, if specified.",
    }
    /// One RL training/evaluation environment (built-in, agent-generated, or custom).
    RlEnv {
        pub id: String => "Opaque environment id, e.g. `rlenv_7a3c` or a built-in id.",
        pub name: String => "Display name.",
        #[serde(default)] pub description: String => "Short summary of the environment rules, observations, and rewards.",
        pub source: RlEnvSource => "How this environment was created (`builtin`, `agent`, or `custom`).",
        #[serde(default)] pub difficulty: RlEnvDifficulty => "Difficulty tier (`easy`, `medium`, `hard`, or `adversarial`).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub base_model_id: Option<String> =>
            "Composite id of the base model this environment was tailored for, if any.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub base_model_kind: Option<RlBaseModelKind> =>
            "Kind of the base model this environment was tailored for, if any.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub rationale: Option<String> =>
            "Why this environment was designed and what capability it targets.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub goal: Option<String> =>
            "User goal prompt that requested generation of this environment, if any.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub generated_by: Option<RlEnvGenerator> =>
            "Agent provenance metadata when `source` is `agent`.",
        pub resolution: [u32; 2] => "Rendered observation resolution `[width, height]` in pixels.",
        pub fps: f32 => "Nominal simulation frame rate in frames per second.",
        pub max_steps: u32 => "Maximum steps per episode before truncation.",
        pub action_space: WorldActionSpace => "Action space accepted by this environment.",
        #[serde(default)] pub classes: Vec<String> => "Semantic object classes rendered or tracked in this environment.",
        #[serde(default)] pub objectives: Vec<OmniPlanObjective> =>
            "Object-aware reward/planning objectives associated with this environment.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub spec: Option<serde_json::Value> =>
            "Declarative procedural specification JSON for agent-generated or custom environments.",
        pub preview_url: String => "Relative URL to a rendered preview image of this environment.",
        pub created: String => "RFC 3339 creation time.",
    }
    /// `GET /api/rl/envs`.
    RlEnvList {
        pub envs: Vec<RlEnv> => "Available RL environments.",
    }
    /// `POST /api/rl/envs/generate`: ask a coding agent CLI to design procedural RL environments for a base model.
    GenerateRlEnvsRequest {
        pub agent: LabelAgentId => "Coding agent CLI to invoke.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub model: Option<String> =>
            "Agent model override; absent or `null` uses the agent's default model.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub effort: Option<LabelEffort> =>
            "Reasoning effort override; absent or `null` uses the agent's default effort.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub fast: Option<bool> =>
            "Request the agent's faster service tier when supported.",
        pub base_model_id: String => "Composite id of the base model the generated environments should match.",
        #[serde(default)] pub goal: String => "High-level training goal or curriculum description in the user's words.",
        #[serde(default = "default_rl_env_count")] pub count: u32 => "Number of environments to generate (default `4`).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub difficulty_spread: Option<String> =>
            "Optional guidance on difficulty progression (e.g. `easy-to-hard` or `adversarial`).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub resolution: Option<[u32; 2]> =>
            "Optional observation resolution override `[width, height]` in pixels.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub action_space: Option<WorldActionSpace> =>
            "Optional action space override; defaults to the base model's action space.",
    }
    /// Response of `POST /api/rl/envs/generate`.
    GenerateRlEnvsResponse {
        pub envs: Vec<RlEnv> => "Newly generated and registered RL environments.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub rationale: Option<String> =>
            "Curriculum-level design rationale returned by the agent.",
        pub usage: LabelUsage => "Token and cost usage reported by the agent CLI.",
    }
    /// `POST /api/rl/envs`: create a custom RL environment from a declarative JSON specification.
    CreateRlEnvRequest {
        #[serde(default, skip_serializing_if = "Option::is_none")] pub name: Option<String> =>
            "Optional display name override; defaults to the name inside `spec`.",
        #[serde(default)] pub difficulty: RlEnvDifficulty => "Difficulty tier (`medium` by default).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub base_model_id: Option<String> =>
            "Optional composite base model id this environment is associated with.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub rationale: Option<String> =>
            "Optional description of what capability this environment tests.",
        #[serde(default)] pub objectives: Vec<OmniPlanObjective> =>
            "Optional object-aware reward/planning objectives for this environment.",
        pub spec: serde_json::Value => "Declarative environment specification JSON.",
    }
    /// Training configuration for an RL run (`POST /api/rl/runs` body).
    RlRunConfig {
        #[serde(default, skip_serializing_if = "Option::is_none")] pub name: Option<String> =>
            "Optional run display name; auto-generated when absent.",
        pub base_model_id: String => "Composite id of the base model to train from.",
        pub env_ids: Vec<String> => "Ids of one or more RL environments to collect episodes and evaluate in.",
        #[serde(default)] pub preset: RlPreset => "High-level training recipe preset (`balanced` by default).",
        #[serde(default = "default_rl_iterations")] pub iterations: u32 =>
            "Outer RL training iterations (default `20`).",
        #[serde(default = "default_rl_episodes_per_env")] pub episodes_per_env: u32 =>
            "Episodes collected per environment per iteration (default `4`).",
        #[serde(default = "default_rl_dyna_rounds")] pub dyna_rounds: u32 =>
            "Imagined Dyna actor-critic update rounds per iteration (default `2`).",
        #[serde(default = "default_rl_horizon")] pub horizon: u32 =>
            "Imagination rollout horizon in steps (default `6`).",
        #[serde(default = "default_rl_batch_size")] pub batch_size: u32 =>
            "Minibatch size for dynamics and policy updates (default `8`).",
        #[serde(default = "crate::default_one_u32")] pub adapt_epochs: u32 =>
            "Dynamics adaptation epochs before RL optimization (default `1`).",
        #[serde(default = "default_rl_device")] pub device: String =>
            "Compute device (`auto`, `cpu`, or `gpu:<ordinal>`; default `auto`).",
        #[serde(default)] pub amp: bool => "Enable automatic mixed-precision training (f16) when supported.",
        #[serde(default)] pub ranked: bool =>
            "Enable ranked imagined-action preference optimization from shared replay states.",
        #[serde(default = "default_rl_seed")] pub seed: u64 => "Deterministic RNG seed (default `42`).",
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub objectives: Vec<OmniPlanObjective> =>
            "Optional object-aware reward objectives overriding or augmenting environment rewards.",
    }
    /// Summary of weight transfer from the chosen base model into the RL model.
    [Eq]
    RlTransferSummary {
        pub source_task: String => "Source task or checkpoint format transferred from, e.g. `detect`, `world`, or `omni`.",
        pub loaded_tensors: u64 => "Number of tensors matched and copied from the base model.",
        pub total_tensors: u64 => "Total number of tensors in the target RL model.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub note: Option<String> =>
            "Human-readable note describing partial transfer, head initialization, or adaptation.",
    }
    /// Evaluation score of a policy on one RL environment.
    RlEnvScore {
        pub env_id: String => "Evaluated environment id.",
        pub env_name: String => "Evaluated environment display name.",
        pub mean_return: f32 => "Mean episodic return across evaluated episodes.",
        pub episodes: u32 => "Number of evaluation episodes averaged.",
    }
    /// Metrics emitted for one completed RL training iteration (SSE `iteration`, and `/metrics` history).
    [Copy]
    RlRunIteration {
        pub iteration: u32 => "1-based iteration index.",
        pub total_iterations: u32 => "Total planned iterations for the run.",
        pub actor_loss: f32 => "Actor / policy optimization loss.",
        pub critic_loss: f32 => "Critic / value function loss.",
        pub entropy: f32 => "Mean policy action entropy.",
        pub mean_return: f32 => "Mean episodic return achieved during this iteration.",
        pub elapsed_s: f64 => "Wall-clock seconds elapsed since the run started.",
    }
    /// SSE `phase` payload emitted when an RL run transitions between pipeline phases.
    [Eq]
    RlPhaseEvent {
        pub phase: RlRunPhase => "New pipeline phase.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub detail: Option<String> =>
            "Optional human-readable detail for the current phase.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub transfer: Option<RlTransferSummary> =>
            "Weight transfer summary, populated once the base model has been prepared.",
    }
    /// SSE `env_eval` payload reporting per-environment evaluation scores at an iteration.
    RlEnvEvalEvent {
        pub iteration: u32 => "Iteration at which the evaluation ran.",
        pub scores: Vec<RlEnvScore> => "Per-environment evaluation scores.",
    }
    /// SSE `done` payload emitted when an RL run finishes successfully.
    RlRunDone {
        pub mean_return: Option<f32> => "Final mean episodic return across environments, if evaluated.",
        pub best_return: Option<f32> => "Best mean episodic return observed during the run, if any.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub policy_id: Option<String> =>
            "Id of the saved [`RlPolicy`] produced by this run, if one was written.",
    }
    /// SSE `failed` payload emitted when an RL run ends with an error.
    [Eq]
    RunFailed {
        pub error: String => "Human-readable error message describing why the run failed.",
    }
    /// One RL training run (`GET /api/rl/runs/{id}`).
    RlRun {
        pub id: String => "Opaque RL run id, e.g. `rlrun_4f2a`.",
        pub name: String => "Display name.",
        pub status: RlRunStatus => "Current lifecycle status.",
        #[serde(default)] pub phase: RlRunPhase => "Current pipeline phase.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub phase_detail: Option<String> =>
            "Optional human-readable status line for the active phase.",
        pub base_model_id: String => "Composite id of the base model used to seed this run.",
        pub base_model_kind: RlBaseModelKind => "Kind of the base model.",
        pub base_model_name: String => "Display name of the base model.",
        #[serde(default)] pub env_ids: Vec<String> => "Ids of the environments used by this run.",
        #[serde(default)] pub env_names: Vec<String> => "Display names of the environments, matching `env_ids`.",
        pub config: RlRunConfig => "Configuration requested for this run.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub transfer: Option<RlTransferSummary> =>
            "Weight transfer summary once the base model has been loaded.",
        #[serde(default)] pub iteration: u32 => "Most recently completed 1-based iteration (`0` before the first).",
        #[serde(default)] pub total_iterations: u32 => "Total planned iterations.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub mean_return: Option<f32> =>
            "Latest mean episodic return across environments.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub best_return: Option<f32> =>
            "Best mean episodic return observed across iterations.",
        #[serde(default)] pub env_scores: Vec<RlEnvScore> => "Most recent per-environment evaluation scores.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub policy_id: Option<String> =>
            "Id of the trained [`RlPolicy`] saved by this run, once available.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub error: Option<String> =>
            "Error message when `status` is `failed`.",
        pub created: String => "RFC 3339 creation time.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub started: Option<String> =>
            "RFC 3339 start time once execution begins.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub finished: Option<String> =>
            "RFC 3339 finish time once the run reaches a terminal status.",
    }
    /// `GET /api/rl/runs`.
    RlRunList {
        pub runs: Vec<RlRun> => "RL training runs, newest first.",
    }
    /// `GET /api/rl/runs/{id}/metrics`.
    RlRunMetrics {
        pub run_id: String => "RL run id.",
        #[serde(default)] pub iterations: Vec<RlRunIteration> => "Per-iteration training history, oldest first.",
        #[serde(default)] pub env_scores: Vec<RlEnvScore> => "Latest per-environment evaluation scores.",
    }
    /// A saved RL policy produced by an [`RlRun`] (`GET /api/rl/policies/{id}`).
    RlPolicy {
        pub id: String => "Opaque policy id, e.g. `rlpol_8c1d`.",
        pub name: String => "Display name.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub run_id: Option<String> =>
            "Id of the [`RlRun`] that trained this policy, if known.",
        pub base_model_id: String => "Composite id of the base model this policy was trained from.",
        pub base_model_kind: RlBaseModelKind => "Kind of the base model.",
        pub base_model_name: String => "Display name of the base model.",
        #[serde(default)] pub env_ids: Vec<String> => "Ids of the environments this policy was trained on.",
        pub action_space: WorldActionSpace => "Action space emitted by this policy.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub mean_return: Option<f32> =>
            "Final mean evaluation return across training environments, if measured.",
        #[serde(default)] pub size_bytes: u64 => "Policy weights file size on disk in bytes.",
        pub created: String => "RFC 3339 creation time.",
    }
    /// `GET /api/rl/policies`.
    RlPolicyList {
        pub policies: Vec<RlPolicy> => "Saved RL policies, newest first.",
    }
}

/// One event of `GET /api/rl/runs/{id}/events`. On the wire the SSE `event:` field is [`RlEvent::name`] and
/// `data:` is the JSON of the payload alone.
#[derive(Clone, Debug, PartialEq)]
pub enum RlEvent {
    /// `status`: run status update.
    Status(StatusEvent),
    /// `phase`: pipeline phase transition (with optional detail and weight-transfer summary).
    Phase(RlPhaseEvent),
    /// `iteration`: metrics for one completed RL iteration.
    Iteration(RlRunIteration),
    /// `env_eval`: per-environment evaluation scores at an iteration.
    EnvEval(RlEnvEvalEvent),
    /// `done`: run completed successfully.
    Done(RlRunDone),
    /// `failed`: run ended with an error.
    Failed(RunFailed),
    /// `stopped` (payload `{}`): run stopped on request.
    Stopped,
}

sse_event!(RlEvent {
    Status(p) => "status",
    Phase(p) => "phase",
    Iteration(p) => "iteration",
    EnvEval(p) => "env_eval",
    Done(p) => "done",
    Failed(p) => "failed",
    Stopped => "stopped",
});

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::RunStatus;

    #[test]
    fn enums_wire_names_defaults_and_terminal() {
        assert_eq!(FEATURE_RL, "rl");

        let kinds = [
            (RlBaseModelKind::Detect, "detect"),
            (RlBaseModelKind::World, "world"),
            (RlBaseModelKind::Omni, "omni"),
            (RlBaseModelKind::OmniRl, "omni-rl"),
        ];
        assert_eq!(kinds.len(), RlBaseModelKind::ALL.len());
        for (v, wire) in kinds {
            assert_eq!((v.as_str(), RlBaseModelKind::parse(wire)), (wire, Some(v)));
            assert_eq!(serde_json::to_value(v).unwrap(), json!(wire));
            assert_eq!(serde_json::from_value::<RlBaseModelKind>(json!(wire)).unwrap(), v);
        }
        assert!(RlBaseModelKind::parse("omni_rl").is_none());

        let sources = [
            (RlEnvSource::Builtin, "builtin"),
            (RlEnvSource::Agent, "agent"),
            (RlEnvSource::Custom, "custom"),
        ];
        assert_eq!(sources.len(), RlEnvSource::ALL.len());
        for (v, wire) in sources {
            assert_eq!((v.as_str(), RlEnvSource::parse(wire)), (wire, Some(v)));
            assert_eq!(serde_json::to_value(v).unwrap(), json!(wire));
            assert_eq!(serde_json::from_value::<RlEnvSource>(json!(wire)).unwrap(), v);
        }

        assert_eq!(RlEnvDifficulty::default(), RlEnvDifficulty::Medium);
        let diffs = [
            (RlEnvDifficulty::Easy, "easy"),
            (RlEnvDifficulty::Medium, "medium"),
            (RlEnvDifficulty::Hard, "hard"),
            (RlEnvDifficulty::Adversarial, "adversarial"),
        ];
        assert_eq!(diffs.len(), RlEnvDifficulty::ALL.len());
        for (v, wire) in diffs {
            assert_eq!((v.as_str(), RlEnvDifficulty::parse(wire)), (wire, Some(v)));
            assert_eq!(serde_json::to_value(v).unwrap(), json!(wire));
            assert_eq!(serde_json::from_value::<RlEnvDifficulty>(json!(wire)).unwrap(), v);
        }

        let statuses = [
            (RlRunStatus::Queued, "queued", false),
            (RlRunStatus::Running, "running", false),
            (RlRunStatus::Done, "done", true),
            (RlRunStatus::Failed, "failed", true),
            (RlRunStatus::Stopped, "stopped", true),
        ];
        assert_eq!(statuses.len(), RlRunStatus::ALL.len());
        for (v, wire, term) in statuses {
            assert_eq!((v.as_str(), RlRunStatus::parse(wire), v.is_terminal()), (wire, Some(v), term));
            assert_eq!(serde_json::to_value(v).unwrap(), json!(wire));
            assert_eq!(serde_json::from_value::<RlRunStatus>(json!(wire)).unwrap(), v);
        }

        assert_eq!(RlRunPhase::default(), RlRunPhase::Queued);
        let phases = [
            (RlRunPhase::Queued, "queued"),
            (RlRunPhase::PreparingBase, "preparing_base"),
            (RlRunPhase::AdaptingDynamics, "adapting_dynamics"),
            (RlRunPhase::CollectingEpisodes, "collecting_episodes"),
            (RlRunPhase::TrainingRl, "training_rl"),
            (RlRunPhase::Evaluating, "evaluating"),
            (RlRunPhase::Done, "done"),
            (RlRunPhase::Failed, "failed"),
            (RlRunPhase::Stopped, "stopped"),
        ];
        assert_eq!(phases.len(), RlRunPhase::ALL.len());
        for (v, wire) in phases {
            assert_eq!((v.as_str(), RlRunPhase::parse(wire)), (wire, Some(v)));
            assert_eq!(serde_json::to_value(v).unwrap(), json!(wire));
            assert_eq!(serde_json::from_value::<RlRunPhase>(json!(wire)).unwrap(), v);
        }

        assert_eq!(RlPreset::default(), RlPreset::Balanced);
        let presets = [(RlPreset::Fast, "fast"), (RlPreset::Balanced, "balanced"), (RlPreset::Sota, "sota")];
        assert_eq!(presets.len(), RlPreset::ALL.len());
        for (v, wire) in presets {
            assert_eq!((v.as_str(), RlPreset::parse(wire)), (wire, Some(v)));
            assert_eq!(serde_json::to_value(v).unwrap(), json!(wire));
            assert_eq!(serde_json::from_value::<RlPreset>(json!(wire)).unwrap(), v);
        }
    }

    #[test]
    fn request_defaults_and_struct_roundtrips() {
        let gen_req: GenerateRlEnvsRequest = serde_json::from_value(json!({
            "agent": "codex",
            "base_model_id": "omni:om_1"
        }))
        .unwrap();
        assert_eq!(gen_req.agent, LabelAgentId::Codex);
        assert_eq!(gen_req.base_model_id, "omni:om_1");
        assert_eq!(gen_req.goal, "");
        assert_eq!(gen_req.count, 4);
        assert!(
            gen_req.model.is_none()
                && gen_req.effort.is_none()
                && gen_req.fast.is_none()
                && gen_req.difficulty_spread.is_none()
                && gen_req.resolution.is_none()
                && gen_req.action_space.is_none()
        );
        let gen_json = serde_json::to_value(&gen_req).unwrap();
        assert!(gen_json.get("model").is_none() && gen_json.get("fast").is_none());

        let create_req: CreateRlEnvRequest = serde_json::from_value(json!({
            "spec": {"kind": "arena", "width": 64, "height": 64}
        }))
        .unwrap();
        assert_eq!(create_req.difficulty, RlEnvDifficulty::Medium);
        assert!(create_req.name.is_none() && create_req.objectives.is_empty());

        let run_cfg: RlRunConfig = serde_json::from_value(json!({
            "base_model_id": "omni-rl:pol_1",
            "env_ids": ["rlenv_1", "rlenv_2"]
        }))
        .unwrap();
        assert_eq!(run_cfg.preset, RlPreset::Balanced);
        assert_eq!(
            (
                run_cfg.iterations,
                run_cfg.episodes_per_env,
                run_cfg.dyna_rounds,
                run_cfg.horizon,
                run_cfg.batch_size,
                run_cfg.adapt_epochs,
                run_cfg.device.as_str(),
                run_cfg.amp,
                run_cfg.ranked,
                run_cfg.seed,
            ),
            (20, 4, 2, 6, 8, 1, "auto", false, false, 42)
        );
        assert!(run_cfg.name.is_none() && run_cfg.objectives.is_empty());
        let cfg_json = serde_json::to_value(&run_cfg).unwrap();
        assert!(cfg_json.get("objectives").is_none() && cfg_json.get("name").is_none());

        let action_space = WorldActionSpace::Discrete { names: vec!["left".into(), "right".into()] };
        let base_model = RlBaseModel {
            id: "omni:om_1".into(),
            source_id: "om_1".into(),
            kind: RlBaseModelKind::Omni,
            name: "omni-n".into(),
            arch: "folo-omni-n".into(),
            classes: vec!["player".into(), "goal".into()],
            resolution: [64, 64],
            action_space: Some(action_space.clone()),
            predict_reward_done: true,
            size_bytes: 1_048_576,
            created: "2026-01-01T00:00:00Z".into(),
            path: None,
            ready_for_direct_rl: true,
        };
        let list = RlBaseModelList { models: vec![base_model.clone()] };
        assert_eq!(
            serde_json::from_str::<RlBaseModelList>(&serde_json::to_string(&list).unwrap()).unwrap(),
            list
        );

        let reg = RegisterRlBaseModel {
            name: Some("custom-omni".into()),
            path: "/models/custom.folo".into(),
            vae_path: None,
        };
        let reg_val = serde_json::to_value(&reg).unwrap();
        assert!(reg_val.get("vae_path").is_none());
        assert_eq!(serde_json::from_value::<RegisterRlBaseModel>(reg_val).unwrap(), reg);

        let env = RlEnv {
            id: "rlenv_1".into(),
            name: "Arena Chase".into(),
            description: "Reach the target while avoiding hazards.".into(),
            source: RlEnvSource::Agent,
            difficulty: RlEnvDifficulty::Hard,
            base_model_id: Some("omni:om_1".into()),
            base_model_kind: Some(RlBaseModelKind::Omni),
            rationale: Some("Tests spatial evasion.".into()),
            goal: Some("Improve hazard avoidance".into()),
            generated_by: Some(RlEnvGenerator {
                agent: LabelAgentId::Codex,
                model: Some("gpt-5".into()),
                effort: Some(LabelEffort::High),
            }),
            resolution: [64, 64],
            fps: 15.0,
            max_steps: 200,
            action_space: action_space.clone(),
            classes: vec!["player".into(), "goal".into()],
            objectives: vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
            spec: Some(json!({"arena": true})),
            preview_url: "/api/rl/envs/rlenv_1/preview".into(),
            created: "2026-01-01T00:00:00Z".into(),
        };
        let gen_resp = GenerateRlEnvsResponse {
            envs: vec![env.clone()],
            rationale: Some("Progressive curriculum.".into()),
            usage: LabelUsage::default(),
        };
        assert_eq!(
            serde_json::from_str::<GenerateRlEnvsResponse>(&serde_json::to_string(&gen_resp).unwrap())
                .unwrap(),
            gen_resp
        );
        let env_list = RlEnvList { envs: vec![env] };
        assert_eq!(
            serde_json::from_str::<RlEnvList>(&serde_json::to_string(&env_list).unwrap()).unwrap(),
            env_list
        );

        let score = RlEnvScore {
            env_id: "rlenv_1".into(),
            env_name: "Arena Chase".into(),
            mean_return: 12.5,
            episodes: 4,
        };
        let transfer = RlTransferSummary {
            source_task: "omni".into(),
            loaded_tensors: 42,
            total_tensors: 48,
            note: Some("Initialized actor-critic heads".into()),
        };
        let run = RlRun {
            id: "rlrun_1".into(),
            name: "chase-rl".into(),
            status: RlRunStatus::Running,
            phase: RlRunPhase::TrainingRl,
            phase_detail: Some("Dyna round 1/2".into()),
            base_model_id: "omni:om_1".into(),
            base_model_kind: RlBaseModelKind::Omni,
            base_model_name: "omni-n".into(),
            env_ids: vec!["rlenv_1".into()],
            env_names: vec!["Arena Chase".into()],
            config: run_cfg,
            transfer: Some(transfer),
            iteration: 3,
            total_iterations: 20,
            mean_return: Some(12.5),
            best_return: Some(14.0),
            env_scores: vec![score.clone()],
            policy_id: None,
            error: None,
            created: "2026-01-01T00:00:00Z".into(),
            started: Some("2026-01-01T00:00:05Z".into()),
            finished: None,
        };
        let run_list = RlRunList { runs: vec![run] };
        assert_eq!(
            serde_json::from_str::<RlRunList>(&serde_json::to_string(&run_list).unwrap()).unwrap(),
            run_list
        );

        let metrics = RlRunMetrics {
            run_id: "rlrun_1".into(),
            iterations: vec![RlRunIteration {
                iteration: 1,
                total_iterations: 20,
                actor_loss: 0.25,
                critic_loss: 0.5,
                entropy: 0.9,
                mean_return: 4.5,
                elapsed_s: 1.25,
            }],
            env_scores: vec![score],
        };
        assert_eq!(
            serde_json::from_str::<RlRunMetrics>(&serde_json::to_string(&metrics).unwrap()).unwrap(),
            metrics
        );

        let policy = RlPolicy {
            id: "rlpol_1".into(),
            name: "chase-policy".into(),
            run_id: Some("rlrun_1".into()),
            base_model_id: "omni:om_1".into(),
            base_model_kind: RlBaseModelKind::Omni,
            base_model_name: "omni-n".into(),
            env_ids: vec!["rlenv_1".into()],
            action_space,
            mean_return: Some(14.0),
            size_bytes: 2_097_152,
            created: "2026-01-01T00:05:00Z".into(),
        };
        let policy_list = RlPolicyList { policies: vec![policy] };
        assert_eq!(
            serde_json::from_str::<RlPolicyList>(&serde_json::to_string(&policy_list).unwrap()).unwrap(),
            policy_list
        );
    }

    #[test]
    fn sse_events_roundtrip_and_unknown_ignored() {
        let events = [
            (RlEvent::Status(StatusEvent::new(RunStatus::Running, None)), "status"),
            (
                RlEvent::Phase(RlPhaseEvent {
                    phase: RlRunPhase::PreparingBase,
                    detail: Some("Loading weights".into()),
                    transfer: Some(RlTransferSummary {
                        source_task: "detect".into(),
                        loaded_tensors: 30,
                        total_tensors: 50,
                        note: None,
                    }),
                }),
                "phase",
            ),
            (
                RlEvent::Iteration(RlRunIteration {
                    iteration: 2,
                    total_iterations: 10,
                    actor_loss: 0.1,
                    critic_loss: 0.2,
                    entropy: 0.7,
                    mean_return: 8.25,
                    elapsed_s: 3.5,
                }),
                "iteration",
            ),
            (
                RlEvent::EnvEval(RlEnvEvalEvent {
                    iteration: 2,
                    scores: vec![RlEnvScore {
                        env_id: "rlenv_1".into(),
                        env_name: "Chase".into(),
                        mean_return: 8.25,
                        episodes: 4,
                    }],
                }),
                "env_eval",
            ),
            (
                RlEvent::Done(RlRunDone {
                    mean_return: Some(10.0),
                    best_return: Some(11.5),
                    policy_id: Some("rlpol_1".into()),
                }),
                "done",
            ),
            (RlEvent::Failed(RunFailed { error: "OOM".into() }), "failed"),
            (RlEvent::Stopped, "stopped"),
        ];
        for (ev, name) in events {
            assert_eq!(ev.name(), name);
            let data = ev.data_json();
            assert_eq!(RlEvent::from_sse(name, &data).unwrap().unwrap(), ev);
        }
        assert_eq!(RlEvent::Stopped.data_json(), "{}");
        assert!(RlEvent::from_sse("future_event", "{}").is_none());
        assert!(RlEvent::from_sse("phase", "{").unwrap().is_err());
    }

    #[cfg(feature = "schema")]
    #[test]
    fn rl_schemas_generate() {
        macro_rules! s {
            ($t:ty) => {
                serde_json::to_value(schemars::schema_for!($t)).unwrap().to_string()
            };
        }
        assert!(s!(RlBaseModelKind).contains("\"omni-rl\""));
        assert!(s!(RlEnvSource).contains("\"agent\""));
        assert!(s!(RlEnvDifficulty).contains("\"adversarial\""));
        assert!(s!(RlRunStatus).contains("\"done\""));
        assert!(s!(RlRunPhase).contains("\"adapting_dynamics\""));
        assert!(s!(RlPreset).contains("\"sota\""));
        let _ = (
            s!(RlBaseModel),
            s!(RlBaseModelList),
            s!(RegisterRlBaseModel),
            s!(RlEnvGenerator),
            s!(RlEnv),
            s!(RlEnvList),
            s!(GenerateRlEnvsRequest),
            s!(GenerateRlEnvsResponse),
            s!(CreateRlEnvRequest),
            s!(RlRunConfig),
            s!(RlTransferSummary),
            s!(RlEnvScore),
            s!(RlRunIteration),
            s!(RlPhaseEvent),
            s!(RlEnvEvalEvent),
            s!(RlRunDone),
            s!(RunFailed),
            s!(RlRun),
            s!(RlRunList),
            s!(RlRunMetrics),
            s!(RlPolicy),
            s!(RlPolicyList),
        );
    }
}
