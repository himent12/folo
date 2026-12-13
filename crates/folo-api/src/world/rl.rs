//! Wire contract for the in-memory Omni RL Lab under `/api/world/rl/experiments`.

use serde::{Deserialize, Serialize};

/// Server supports CPU Omni experiments on built-in discrete worlds.
pub const FEATURE_WORLD_RL: &str = "world_rl";
/// Inclusive upper bound on requested actor-critic iterations.
pub const WORLD_RL_MAX_ITERATIONS: u32 = 32;

api_enums! {
    /// Closed set of built-in simulator presets accepted by RL Lab.
    #[serde(rename_all = "snake_case")]
    WorldRlEnvironment {
        Arena => "Collect stars in Arena.",
        Breakout => "Control the paddle in Breakout.",
    }

    /// Current work or terminal outcome of a seeded experiment.
    #[serde(rename_all = "snake_case")]
    WorldRlPhase {
        Collecting => "Generate training episodes.",
        WorldTraining => "Fit the Omni dynamics, reward and termination heads.",
        Baseline => "Measure random actions and the untrained actor on held-out starts.",
        ActorTraining => "Train an actor and critics in the frozen world.",
        Evaluating => "Compare policies in the simulator.",
        Cancelling => "Waiting for the current unit of work to stop.",
        Cancelled => "Stopped on request.",
        Completed => "Simulator report available.",
        Failed => "Experiment ended with an error.",
        #[serde(other)]
        #[cfg_attr(feature = "schema", schemars(skip))]
        Unknown => "A phase introduced by a newer server.",
    }
}

enum_str!(WorldRlEnvironment [ALL, parse] { Arena => "arena", Breakout => "breakout" });

// Serde also accepts externally tagged unit variants as objects. The wire
// contract accepts just the simulator name.
fn environment_name<'de, D: serde::Deserializer<'de>>(d: D) -> Result<WorldRlEnvironment, D::Error> {
    let name = String::deserialize(d)?;
    WorldRlEnvironment::parse(&name).ok_or_else(|| serde::de::Error::custom("unknown RL environment"))
}

impl WorldRlPhase {
    /// The worker has finished and its snapshot will no longer change.
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Cancelled | Self::Completed | Self::Failed)
    }
}

api_structs! {
    /// Complete request body for a new experiment. All compute and dataset settings are fixed by the server.
    #[serde(deny_unknown_fields)]
    [Copy, Eq]
    WorldRlConfig {
        #[serde(deserialize_with = "environment_name")]
        pub environment: WorldRlEnvironment => "Discrete simulator.",
        pub seed: u32 => "Master seed for collection, training and held-out simulation.",
        #[cfg_attr(feature = "schema", schemars(range(min = 1, max = 32)))]
        pub iterations: u32 => "Actor-critic iterations, 1 through 32 inclusive.",
    }

    /// One actor-critic update in the learned world.
    WorldRlPoint {
        pub iteration: u32 => "One-based iteration.",
        pub imagined_return: f32 => "Mean imagined root TD(lambda) return.",
        pub actor_loss: f32 => "Policy loss.",
        pub critic_loss: f32 => "Critic loss.",
        pub entropy: f32 => "Mean policy entropy in nats.",
    }

    /// A measured simulator transition in the trained actor's first held-out episode.
    WorldRlFrame {
        pub png_base64: String => "RGB PNG after this action, standard base64 without a data URI prefix.",
        pub action: String => "Simulator action name.",
        pub reward: f32 => "Immediate simulator reward.",
        pub done: bool => "The episode terminated or reached its step limit.",
    }

    /// Measured, undiscounted mean episode returns over the same held-out simulator starts.
    WorldRlReport {
        pub world_steps: u32 => "Applied Omni world optimizer steps.",
        pub actor_steps: u32 => "Applied actor optimizer steps.",
        pub critic_steps: u32 => "Applied critic optimizer steps.",
        pub episodes: u32 => "Held-out episodes per policy.",
        pub max_steps: u32 => "Step cap per episode.",
        pub random_return: f32 => "Seeded random policy.",
        pub baseline_return: f32 => "Greedy actor before actor-critic training.",
        pub trained_return: f32 => "Greedy actor after actor-critic training.",
        pub replay: Vec<WorldRlFrame> => "First trained episode in chronological order.",
    }

    /// Snapshot returned by creation, polling and cancellation.
    WorldRlExperiment {
        pub id: String => "Opaque server-assigned identifier.",
        pub config: WorldRlConfig => "Submitted configuration.",
        pub phase: WorldRlPhase => "Current stage or terminal outcome.",
        pub progress: f32 => "Fraction of work completed, from 0 to 1.",
        pub world_losses: Vec<f32> => "Total training loss at each world optimizer step.",
        pub curve: Vec<WorldRlPoint> => "Training history in the learned world.",
        pub report: Option<WorldRlReport> => "Simulator results only on completion.",
        pub error: Option<String> => "Diagnostic only on failure.",
    }
}
