//! Reinforcement learning and agent-generated RL environments (docs/API.md, *Reinforcement learning*):
//! base model catalog and registration, agent-generated and custom RL environments, RL training runs,
//! SSE progress events, metrics, and trained policies. Everything under `/api/rl`.

use serde::{Deserialize, Serialize};

use crate::{LabelAgentId, LabelEffort, LabelUsage, OmniPlanObjective, StatusEvent, WorldActionSpace};

/// [`SystemResponse::features`](crate::SystemResponse::features): the `/api/rl` endpoints exist.
pub const FEATURE_RL: &str = "rl";

defaults! {
    fn default_rl_env_count() -> u32 = 4; fn default_rl_iterations() -> u32 = 20;
    fn default_rl_episodes_per_env() -> u32 = 4; fn default_rl_dyna_rounds() -> u32 = 2;
    fn default_rl_horizon() -> u32 = 6; fn default_rl_batch_size() -> u32 = 8;
    fn default_rl_device() -> String = "auto".into(); fn default_rl_seed() -> u64 = 42;
}

api_enums! {
    /// Kind of model that can seed an RL training run.
    #[serde(rename_all = "kebab-case")] [Hash] RlBaseModelKind(ALL, parse) {
        Detect = "detect" => "Object detection model (`detect:<id>`), whose backbone features can transfer to RL.",
        World = "world" => "Action-conditioned video world model (`world:<id>`).",
        Omni = "omni" => "Unified Vision-World (`FoloOmniModel`) model (`omni:<id>`).",
        OmniRl = "omni-rl" => "Unified Vision-World model that already includes RL actor-critic heads (`omni-rl:<id>`).",
    }
    /// Origin of an [`RlEnv`].
    #[serde(rename_all = "lowercase")] [Hash] RlEnvSource(ALL, parse) {
        Builtin = "builtin" => "Built-in simulation environment bundled with FOLO.",
        Agent = "agent" => "Procedural environment synthesized by a coding agent CLI.",
        Custom = "custom" => "User-supplied environment created directly via the API.",
    }
    /// Target difficulty tier of an [`RlEnv`].
    #[serde(rename_all = "lowercase")] [Default, Hash] RlEnvDifficulty(ALL, parse) {
        Easy = "easy" => "Introductory environment with forgiving dynamics and clear rewards.",
        #[default] Medium = "medium" => "Balanced environment testing core control and perception skills.",
        Hard = "hard" => "Challenging environment with tight margins, sparse rewards, or fast dynamics.",
        Adversarial = "adversarial" => "Stress-test environment designed to expose failure modes and edge cases.",
    }
    /// Lifecycle state of an [`RlRun`].
    #[serde(rename_all = "lowercase")] [Hash] RlRunStatus(ALL, parse) {
        Queued = "queued" => "Waiting to start on a compute device.", Running = "running" => "Actively executing the RL pipeline.",
        Done = "done" => "Finished all scheduled iterations.", Failed = "failed" => "Ended on an error; see `error`.",
        Stopped = "stopped" => "Stopped on request before completing all iterations.",
    }
    /// Current pipeline stage of an [`RlRun`].
    #[serde(rename_all = "snake_case")] [Default, Hash] RlRunPhase(ALL, parse) {
        #[default] Queued = "queued" => "Waiting in the queue.",
        PreparingBase = "preparing_base" => "Loading or adapting the base model weights into the RL architecture.",
        AdaptingDynamics = "adapting_dynamics" => "Fine-tuning world dynamics on the selected environments before RL updates.",
        CollectingEpisodes = "collecting_episodes" => "Rolling out trajectories in the selected environments.",
        TrainingRl = "training_rl" => "Optimizing actor-critic policy and value heads (real and/or imagined Dyna rollouts).",
        Evaluating = "evaluating" => "Measuring policy returns across the selected environments.",
        Done = "done" => "All phases completed and artifacts saved.",
        Failed = "failed" => "Pipeline aborted due to an error.", Stopped = "stopped" => "Pipeline halted on user stop request.",
    }
    /// High-level training recipe preset for an [`RlRunConfig`].
    #[serde(rename_all = "lowercase")] [Default, Hash] RlPreset(ALL, parse) {
        Fast = "fast" => "Fast iteration preset with lightweight rollout and update budgets.",
        #[default] Balanced = "balanced" => "Balanced preset trading off sample efficiency, quality, and wall time.",
        Sota = "sota" => "Maximum-quality preset with deeper imagination horizons and full optimization budgets.",
    }
}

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
        pub source_id: String => "Underlying model or checkpoint id within its source registry.", pub kind: RlBaseModelKind => "Base model family.",
        pub name: String => "Display name.", pub arch: String => "Architecture identifier, e.g. `folo-omni-n` or `folo-world-s`.",
        @def pub classes: Vec<String> => "Detection class names known by this model, in index order.",
        pub resolution: [u32; 2] => "Nominal input frame resolution `[width, height]` in pixels.",
        @opt pub action_space: Option<WorldActionSpace> => "Action space supported by this model, if it already has an action interface.",
        @def pub predict_reward_done: bool => "True when the model includes auxiliary reward and terminal (`done`) prediction heads.",
        @def pub size_bytes: u64 => "Weights file size on disk in bytes.", pub created: String => "RFC 3339 creation or registration time.",
        @opt pub path: Option<String> => "Server-local path to the weights file when registered from disk.",
        @def pub ready_for_direct_rl: bool => "True when the model can enter RL optimization immediately without a prior architecture adaptation stage.",
    }
    /// `GET /api/rl/base-models`.
    RlBaseModelList { pub models: Vec<RlBaseModel> => "Available RL base models, newest first." }
    /// `POST /api/rl/base-models`: register a local weights file as an RL base model.
    RegisterRlBaseModel {
        @def pub name: Option<String> => "Optional display name; defaults to the file stem.",
        pub path: String => "Server-local path to the `.folo` weights file.",
        @opt pub vae_path: Option<String> => "Optional server-local path to a matching spatial VAE weights file for latent-space models.",
    }
    /// Coding agent provenance metadata for an agent-generated [`RlEnv`].
    [Eq] RlEnvGenerator {
        pub agent: LabelAgentId => "Coding agent CLI that synthesized this environment.",
        @opt pub model: Option<String> => "Model identifier requested from the agent CLI, if specified.",
        @opt pub effort: Option<LabelEffort> => "Reasoning effort requested from the agent CLI, if specified.",
    }
    /// One RL training/evaluation environment (built-in, agent-generated, or custom).
    RlEnv {
        pub id: String => "Opaque environment id, e.g. `rlenv_7a3c` or a built-in id.", pub name: String => "Display name.",
        @def pub description: String => "Short summary of the environment rules, observations, and rewards.",
        pub source: RlEnvSource => "How this environment was created (`builtin`, `agent`, or `custom`).",
        @def pub difficulty: RlEnvDifficulty => "Difficulty tier (`easy`, `medium`, `hard`, or `adversarial`).",
        @opt pub base_model_id: Option<String> => "Composite id of the base model this environment was tailored for, if any.",
        @opt pub base_model_kind: Option<RlBaseModelKind> => "Kind of the base model this environment was tailored for, if any.",
        @opt pub rationale: Option<String> => "Why this environment was designed and what capability it targets.",
        @opt pub goal: Option<String> => "User goal prompt that requested generation of this environment, if any.",
        @opt pub generated_by: Option<RlEnvGenerator> => "Agent provenance metadata when `source` is `agent`.",
        pub resolution: [u32; 2] => "Rendered observation resolution `[width, height]` in pixels.",
        pub fps: f32 => "Nominal simulation frame rate in frames per second.", pub max_steps: u32 => "Maximum steps per episode before truncation.",
        pub action_space: WorldActionSpace => "Action space accepted by this environment.",
        @def pub classes: Vec<String> => "Semantic object classes rendered or tracked in this environment.",
        @def pub objectives: Vec<OmniPlanObjective> => "Object-aware reward/planning objectives associated with this environment.",
        @opt pub spec: Option<serde_json::Value> => "Declarative procedural specification JSON for agent-generated or custom environments.",
        pub preview_url: String => "Relative URL to a rendered preview image of this environment.", pub created: String => "RFC 3339 creation time.",
    }
    /// `GET /api/rl/envs`.
    RlEnvList { pub envs: Vec<RlEnv> => "Available RL environments." }
    /// `POST /api/rl/envs/generate`: ask a coding agent CLI to design procedural RL environments for a base model.
    GenerateRlEnvsRequest {
        pub agent: LabelAgentId => "Coding agent CLI to invoke.",
        @opt pub model: Option<String> => "Agent model override; absent or `null` uses the agent's default model.",
        @opt pub effort: Option<LabelEffort> => "Reasoning effort override; absent or `null` uses the agent's default effort.",
        @opt pub fast: Option<bool> => "Request the agent's faster service tier when supported.",
        pub base_model_id: String => "Composite id of the base model the generated environments should match.",
        @def pub goal: String => "High-level training goal or curriculum description in the user's words.",
        @def("default_rl_env_count") pub count: u32 => "Number of environments to generate (default `4`).",
        @opt pub difficulty_spread: Option<String> => "Optional guidance on difficulty progression (e.g. `easy-to-hard` or `adversarial`).",
        @opt pub resolution: Option<[u32; 2]> => "Optional observation resolution override `[width, height]` in pixels.",
        @opt pub action_space: Option<WorldActionSpace> => "Optional action space override; defaults to the base model's action space.",
    }
    /// Response of `POST /api/rl/envs/generate`.
    GenerateRlEnvsResponse {
        pub envs: Vec<RlEnv> => "Newly generated and registered RL environments.",
        @opt pub rationale: Option<String> => "Curriculum-level design rationale returned by the agent.",
        pub usage: LabelUsage => "Token and cost usage reported by the agent CLI.",
    }
    /// `POST /api/rl/envs`: create a custom RL environment from a declarative JSON specification.
    CreateRlEnvRequest {
        @opt pub name: Option<String> => "Optional display name override; defaults to the name inside `spec`.",
        @def pub difficulty: RlEnvDifficulty => "Difficulty tier (`medium` by default).",
        @opt pub base_model_id: Option<String> => "Optional composite base model id this environment is associated with.",
        @opt pub rationale: Option<String> => "Optional description of what capability this environment tests.",
        @def pub objectives: Vec<OmniPlanObjective> => "Optional object-aware reward/planning objectives for this environment.",
        pub spec: serde_json::Value => "Declarative environment specification JSON.",
    }
    /// Training configuration for an RL run (`POST /api/rl/runs` body).
    RlRunConfig {
        @opt pub name: Option<String> => "Optional run display name; auto-generated when absent.",
        pub base_model_id: String => "Composite id of the base model to train from.",
        pub env_ids: Vec<String> => "Ids of one or more RL environments to collect episodes and evaluate in.",
        @def pub preset: RlPreset => "High-level training recipe preset (`balanced` by default).",
        @def("default_rl_iterations") pub iterations: u32 => "Outer RL training iterations (default `20`).",
        @def("default_rl_episodes_per_env") pub episodes_per_env: u32 => "Episodes collected per environment per iteration (default `4`).",
        @def("default_rl_dyna_rounds") pub dyna_rounds: u32 => "Imagined Dyna actor-critic update rounds per iteration (default `2`).",
        @def("default_rl_horizon") pub horizon: u32 => "Imagination rollout horizon in steps (default `6`).",
        @def("default_rl_batch_size") pub batch_size: u32 => "Minibatch size for dynamics and policy updates (default `8`).",
        @def("crate::default_one_u32") pub adapt_epochs: u32 => "Dynamics adaptation epochs before RL optimization (default `1`).",
        @def("default_rl_device") pub device: String => "Compute device (`auto`, `cpu`, or `gpu:<ordinal>`; default `auto`).",
        @def pub amp: bool => "Enable automatic mixed-precision training (f16) when supported.",
        @def pub ranked: bool => "Enable ranked imagined-action preference optimization from shared replay states.",
        @def("default_rl_seed") pub seed: u64 => "Deterministic RNG seed (default `42`).",
        @vec pub objectives: Vec<OmniPlanObjective> => "Optional object-aware reward objectives overriding or augmenting environment rewards.",
    }
    /// Summary of weight transfer from the chosen base model into the RL model.
    [Eq] RlTransferSummary {
        pub source_task: String => "Source task or checkpoint format transferred from, e.g. `detect`, `world`, or `omni`.",
        pub loaded_tensors: u64 => "Number of tensors matched and copied from the base model.", pub total_tensors: u64 => "Total number of tensors in the target RL model.",
        @opt pub note: Option<String> => "Human-readable note describing partial transfer, head initialization, or adaptation.",
    }
    /// Evaluation score of a policy on one RL environment.
    RlEnvScore {
        pub env_id: String => "Evaluated environment id.", pub env_name: String => "Evaluated environment display name.",
        pub mean_return: f32 => "Mean episodic return across evaluated episodes.", pub episodes: u32 => "Number of evaluation episodes averaged.",
    }
    /// Metrics emitted for one completed RL training iteration (SSE `iteration`, and `/metrics` history).
    [Copy] RlRunIteration {
        pub iteration: u32 => "1-based iteration index.", pub total_iterations: u32 => "Total planned iterations for the run.",
        pub actor_loss: f32 => "Actor / policy optimization loss.", pub critic_loss: f32 => "Critic / value function loss.",
        pub entropy: f32 => "Mean policy action entropy.", pub mean_return: f32 => "Mean episodic return achieved during this iteration.",
        pub elapsed_s: f64 => "Wall-clock seconds elapsed since the run started.",
    }
    /// SSE `phase` payload emitted when an RL run transitions between pipeline phases.
    [Eq] RlPhaseEvent {
        pub phase: RlRunPhase => "New pipeline phase.",
        @opt pub detail: Option<String> => "Optional human-readable detail for the current phase.",
        @opt pub transfer: Option<RlTransferSummary> => "Weight transfer summary, populated once the base model has been prepared.",
    }
    /// SSE `env_eval` payload reporting per-environment evaluation scores at an iteration.
    RlEnvEvalEvent { pub iteration: u32 => "Iteration at which the evaluation ran.", pub scores: Vec<RlEnvScore> => "Per-environment evaluation scores." }
    /// SSE `done` payload emitted when an RL run finishes successfully.
    RlRunDone {
        pub mean_return: Option<f32> => "Final mean episodic return across environments, if evaluated.",
        pub best_return: Option<f32> => "Best mean episodic return observed during the run, if any.",
        @opt pub policy_id: Option<String> => "Id of the saved [`RlPolicy`] produced by this run, if one was written.",
    }
    /// SSE `failed` payload emitted when an RL run ends with an error.
    [Eq] RunFailed { pub error: String => "Human-readable error message describing why the run failed." }
    /// One RL training run (`GET /api/rl/runs/{id}`).
    RlRun {
        pub id: String => "Opaque RL run id, e.g. `rlrun_4f2a`.", pub name: String => "Display name.",
        pub status: RlRunStatus => "Current lifecycle status.", @def pub phase: RlRunPhase => "Current pipeline phase.",
        @opt pub phase_detail: Option<String> => "Optional human-readable status line for the active phase.",
        pub base_model_id: String => "Composite id of the base model used to seed this run.",
        pub base_model_kind: RlBaseModelKind => "Kind of the base model.", pub base_model_name: String => "Display name of the base model.",
        @def pub env_ids: Vec<String> => "Ids of the environments used by this run.",
        @def pub env_names: Vec<String> => "Display names of the environments, matching `env_ids`.",
        pub config: RlRunConfig => "Configuration requested for this run.",
        @opt pub transfer: Option<RlTransferSummary> => "Weight transfer summary once the base model has been loaded.",
        @def pub iteration: u32 => "Most recently completed 1-based iteration (`0` before the first).", @def pub total_iterations: u32 => "Total planned iterations.",
        @opt pub mean_return: Option<f32> => "Latest mean episodic return across environments.",
        @opt pub best_return: Option<f32> => "Best mean episodic return observed across iterations.",
        @def pub env_scores: Vec<RlEnvScore> => "Most recent per-environment evaluation scores.",
        @opt pub policy_id: Option<String> => "Id of the trained [`RlPolicy`] saved by this run, once available.",
        @opt pub error: Option<String> => "Error message when `status` is `failed`.", pub created: String => "RFC 3339 creation time.",
        @opt pub started: Option<String> => "RFC 3339 start time once execution begins.",
        @opt pub finished: Option<String> => "RFC 3339 finish time once the run reaches a terminal status.",
    }
    /// `GET /api/rl/runs`.
    RlRunList { pub runs: Vec<RlRun> => "RL training runs, newest first." }
    /// `GET /api/rl/runs/{id}/metrics`.
    RlRunMetrics {
        pub run_id: String => "RL run id.",
        @def pub iterations: Vec<RlRunIteration> => "Per-iteration training history, oldest first.",
        @def pub env_scores: Vec<RlEnvScore> => "Latest per-environment evaluation scores.",
    }
    /// A saved RL policy produced by an [`RlRun`] (`GET /api/rl/policies/{id}`).
    RlPolicy {
        pub id: String => "Opaque policy id, e.g. `rlpol_8c1d`.", pub name: String => "Display name.",
        @opt pub run_id: Option<String> => "Id of the [`RlRun`] that trained this policy, if known.",
        pub base_model_id: String => "Composite id of the base model this policy was trained from.",
        pub base_model_kind: RlBaseModelKind => "Kind of the base model.", pub base_model_name: String => "Display name of the base model.",
        @def pub env_ids: Vec<String> => "Ids of the environments this policy was trained on.",
        pub action_space: WorldActionSpace => "Action space emitted by this policy.",
        @opt pub mean_return: Option<f32> => "Final mean evaluation return across training environments, if measured.",
        @def pub size_bytes: u64 => "Policy weights file size on disk in bytes.", pub created: String => "RFC 3339 creation time.",
    }
    /// `GET /api/rl/policies`.
    RlPolicyList { pub policies: Vec<RlPolicy> => "Saved RL policies, newest first." }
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
    Status(p) => "status", Phase(p) => "phase", Iteration(p) => "iteration",
    EnvEval(p) => "env_eval", Done(p) => "done", Failed(p) => "failed", Stopped => "stopped",
});

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::test_util::{assert_json_rt, assert_roundtrip, check_wire_enums};

    #[test]
    fn enums_wire_names_defaults_and_terminal() {
        assert_eq!(FEATURE_RL, "rl");
        check_wire_enums! {
            RlBaseModelKind => [(Detect, "detect"), (World, "world"), (Omni, "omni"), (OmniRl, "omni-rl")];
            RlEnvSource => [(Builtin, "builtin"), (Agent, "agent"), (Custom, "custom")];
            RlEnvDifficulty => [(Easy, "easy"), (Medium, "medium"), (Hard, "hard"), (Adversarial, "adversarial")];
            RlRunStatus => [(Queued, "queued"), (Running, "running"), (Done, "done"), (Failed, "failed"), (Stopped, "stopped")];
            RlRunPhase => [(Queued, "queued"), (PreparingBase, "preparing_base"), (AdaptingDynamics, "adapting_dynamics"),
                (CollectingEpisodes, "collecting_episodes"), (TrainingRl, "training_rl"), (Evaluating, "evaluating"),
                (Done, "done"), (Failed, "failed"), (Stopped, "stopped")];
            RlPreset => [(Fast, "fast"), (Balanced, "balanced"), (Sota, "sota")];
        }
        assert!(RlBaseModelKind::parse("omni_rl").is_none());
        assert_eq!(
            (RlEnvDifficulty::default(), RlRunPhase::default(), RlPreset::default()),
            (RlEnvDifficulty::Medium, RlRunPhase::Queued, RlPreset::Balanced)
        );
        for (st, term) in [
            (RlRunStatus::Queued, false),
            (RlRunStatus::Running, false),
            (RlRunStatus::Done, true),
            (RlRunStatus::Failed, true),
            (RlRunStatus::Stopped, true),
        ] {
            assert_eq!(st.is_terminal(), term);
        }
    }

    #[test]
    fn request_defaults_and_struct_roundtrips() {
        let gen_req: GenerateRlEnvsRequest =
            serde_json::from_value(json!({"agent": "codex", "base_model_id": "omni:om_1"})).unwrap();
        assert_eq!(
            (gen_req.agent, gen_req.base_model_id.as_str(), gen_req.goal.as_str(), gen_req.count),
            (LabelAgentId::Codex, "omni:om_1", "", 4)
        );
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

        let create_req: CreateRlEnvRequest =
            serde_json::from_value(json!({"spec": {"kind": "arena", "width": 64, "height": 64}})).unwrap();
        assert!(
            create_req.difficulty == RlEnvDifficulty::Medium
                && create_req.name.is_none()
                && create_req.objectives.is_empty()
        );

        let run_cfg: RlRunConfig = serde_json::from_value(json!({
            "base_model_id": "omni-rl:pol_1", "env_ids": ["rlenv_1", "rlenv_2"]
        }))
        .unwrap();
        assert_eq!(
            (
                run_cfg.preset,
                run_cfg.iterations,
                run_cfg.episodes_per_env,
                run_cfg.dyna_rounds,
                run_cfg.horizon,
                run_cfg.batch_size,
                run_cfg.adapt_epochs,
                run_cfg.device.as_str(),
                run_cfg.amp,
                run_cfg.ranked,
                run_cfg.seed
            ),
            (RlPreset::Balanced, 20, 4, 2, 6, 8, 1, "auto", false, false, 42)
        );
        assert!(run_cfg.name.is_none() && run_cfg.objectives.is_empty());
        let cfg_json = serde_json::to_value(&run_cfg).unwrap();
        assert!(cfg_json.get("objectives").is_none() && cfg_json.get("name").is_none());

        let act = json!({"kind": "discrete", "names": ["left", "right"]});
        let _ = assert_json_rt::<RlBaseModelList>(json!({"models": [{
            "id": "omni:om_1", "source_id": "om_1", "kind": "omni", "name": "omni-n", "arch": "folo-omni-n",
            "classes": ["player", "goal"], "resolution": [64, 64], "action_space": act, "predict_reward_done": true,
            "size_bytes": 1_048_576, "created": "2026-01-01T00:00:00Z", "ready_for_direct_rl": true
        }]}));
        let reg = assert_roundtrip(&RegisterRlBaseModel {
            name: Some("custom-omni".into()),
            path: "/models/custom.folo".into(),
            vae_path: None,
        });
        assert!(serde_json::to_value(&reg).unwrap().get("vae_path").is_none());

        let env_j = json!({
            "id": "rlenv_1", "name": "Arena Chase", "description": "Reach target.", "source": "agent", "difficulty": "hard",
            "base_model_id": "omni:om_1", "base_model_kind": "omni", "rationale": "Evasion.", "goal": "Hazard avoidance",
            "generated_by": {"agent": "codex", "model": "gpt-5", "effort": "high"}, "resolution": [64, 64], "fps": 15.0,
            "max_steps": 200, "action_space": act, "classes": ["player", "goal"],
            "objectives": [{"kind": "neural_reward", "weight": 1.0}], "spec": {"arena": true},
            "preview_url": "/api/rl/envs/rlenv_1/preview", "created": "2026-01-01T00:00:00Z"
        });
        let _ = assert_json_rt::<GenerateRlEnvsResponse>(
            json!({"envs": [env_j], "rationale": "Curriculum.", "usage": LabelUsage::default()}),
        );
        let _ = assert_json_rt::<RlEnvList>(json!({"envs": [env_j]}));
        let score_j =
            json!({"env_id": "rlenv_1", "env_name": "Arena Chase", "mean_return": 12.5, "episodes": 4});
        let _ = assert_json_rt::<RlRunList>(json!({"runs": [{
            "id": "rlrun_1", "name": "chase-rl", "status": "running", "phase": "training_rl", "phase_detail": "Dyna 1/2",
            "base_model_id": "omni:om_1", "base_model_kind": "omni", "base_model_name": "omni-n", "env_ids": ["rlenv_1"],
            "env_names": ["Arena Chase"], "config": run_cfg, "transfer": {"source_task": "omni", "loaded_tensors": 42, "total_tensors": 48, "note": "init"},
            "iteration": 3, "total_iterations": 20, "mean_return": 12.5, "best_return": 14.0, "env_scores": [score_j],
            "created": "2026-01-01T00:00:00Z", "started": "2026-01-01T00:00:05Z"
        }]}));
        let _ = assert_json_rt::<RlRunMetrics>(json!({
            "run_id": "rlrun_1", "env_scores": [score_j],
            "iterations": [{"iteration": 1, "total_iterations": 20, "actor_loss": 0.25, "critic_loss": 0.5, "entropy": 0.9, "mean_return": 4.5, "elapsed_s": 1.25}]
        }));
        let _ = assert_json_rt::<RlPolicyList>(json!({"policies": [{
            "id": "rlpol_1", "name": "chase-policy", "run_id": "rlrun_1", "base_model_id": "omni:om_1",
            "base_model_kind": "omni", "base_model_name": "omni-n", "env_ids": ["rlenv_1"],
            "action_space": act, "mean_return": 14.0, "size_bytes": 2_097_152, "created": "2026-01-01T00:05:00Z"
        }]}));
    }

    #[test]
    fn sse_events_roundtrip_and_unknown_ignored() {
        for (name, data) in [
            ("status", r#"{"status":"running","error":null}"#),
            (
                "phase",
                r#"{"phase":"preparing_base","detail":"Loading","transfer":{"source_task":"detect","loaded_tensors":30,"total_tensors":50}}"#,
            ),
            (
                "iteration",
                r#"{"iteration":2,"total_iterations":10,"actor_loss":0.1,"critic_loss":0.2,"entropy":0.7,"mean_return":8.25,"elapsed_s":3.5}"#,
            ),
            (
                "env_eval",
                r#"{"iteration":2,"scores":[{"env_id":"rlenv_1","env_name":"Chase","mean_return":8.25,"episodes":4}]}"#,
            ),
            ("done", r#"{"mean_return":10.0,"best_return":11.5,"policy_id":"rlpol_1"}"#),
            ("failed", r#"{"error":"OOM"}"#),
            ("stopped", "{}"),
        ] {
            let ev = RlEvent::from_sse(name, data).unwrap().unwrap();
            assert_eq!(ev.name(), name);
            assert_eq!(RlEvent::from_sse(name, &ev.data_json()).unwrap().unwrap(), ev);
        }
        assert_eq!(RlEvent::Stopped.data_json(), "{}");
        assert!(
            RlEvent::from_sse("future_event", "{}").is_none()
                && RlEvent::from_sse("phase", "{").unwrap().is_err()
        );
    }

    #[cfg(feature = "schema")]
    #[test]
    fn rl_schemas_generate() {
        use crate::test_util::{check_schemas, schema_json as s};
        for (schema, needle) in [
            (s::<RlBaseModelKind>(), "\"omni-rl\""),
            (s::<RlEnvSource>(), "\"agent\""),
            (s::<RlEnvDifficulty>(), "\"adversarial\""),
            (s::<RlRunStatus>(), "\"done\""),
            (s::<RlRunPhase>(), "\"adapting_dynamics\""),
            (s::<RlPreset>(), "\"sota\""),
        ] {
            assert!(schema.contains(needle));
        }
        check_schemas!(
            RlBaseModel,
            RlBaseModelList,
            RegisterRlBaseModel,
            RlEnvGenerator,
            RlEnv,
            RlEnvList,
            GenerateRlEnvsRequest,
            GenerateRlEnvsResponse,
            CreateRlEnvRequest,
            RlRunConfig,
            RlTransferSummary,
            RlEnvScore,
            RlRunIteration,
            RlPhaseEvent,
            RlEnvEvalEvent,
            RlRunDone,
            RunFailed,
            RlRun,
            RlRunList,
            RlRunMetrics,
            RlPolicy,
            RlPolicyList
        );
    }
}
