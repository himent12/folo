//! Interactive world sessions (docs/API.md, *World models*): creating sessions, stepping with
//! actions, resetting initial context and running counterfactual branching rollouts.

use serde::{Deserialize, Serialize};

use super::{is_false, is_zero_u32};
use crate::{WorldAction, WorldActionSpace, WorldArch, WorldOdeSolver};

/// How a world session's initial context frames are seeded.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WorldSessionInit {
    /// Seed from a built-in environment reset with `seed`.
    EnvSeed {
        /// Built-in environment id (`WorldEnvInfo::id`).
        env: String,
        /// Environment reset seed.
        #[serde(default)]
        seed: u64,
    },
    /// Seed from a frame (and its preceding context) in a registered world dataset.
    DatasetFrame {
        /// World dataset id.
        dataset_id: String,
        /// Episode id within the dataset.
        episode_id: String,
        /// 0-based frame index within the episode.
        #[serde(default)]
        frame: u32,
    },
    /// Seed from a client-supplied base64-encoded PNG frame.
    FrameBase64 {
        /// Base64-encoded PNG image bytes.
        png_base64: String,
    },
}

api_enums! {
    /// How predicted frames are returned in session responses.
    #[serde(rename_all = "lowercase")]
    [Default, Hash]
    WorldStepFormat {
        #[default] Url => "Return a relative URL to fetch the rendered PNG frame.",
        Base64 => "Embed the rendered PNG frame inline as base64.",
        None => "Omit frame pixels (return index, dimensions, reward and done only).",
    }
}

enum_str!(WorldStepFormat [ALL, parse] {
    Url => "url",
    Base64 => "base64",
    None => "none",
});

api_structs! {
    /// `POST /api/world/sessions` body.
    CreateWorldSession {
        #[serde(default)] pub model_id: String => "World model id to run (empty when opening from `run_id`).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub run_id: Option<String> =>
            "Optional world training run id to open directly from its latest/best checkpoint.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub checkpoint: Option<String> =>
            "Checkpoint of `run_id` to load (`best` or `last`; default `best`).",
        pub init: WorldSessionInit => "How to seed the session's initial context.",
        #[serde(default)] pub denoise_steps: Option<u32> =>
            "Override ODE denoising steps; absent uses the model's default.",
        #[serde(default)] pub solver: Option<WorldOdeSolver> =>
            "Override ODE solver; absent uses the model's default.",
        #[serde(default)] pub seed: u64 => "RNG seed for sampling noise.",
        #[serde(default)] pub format: WorldStepFormat =>
            "How the initial frame is returned (default `url`).",
    }
    /// An active interactive world session.
    WorldSession {
        pub id: String => "Opaque session id, e.g. `ws_9b1c`.",
        pub model_id: String => "World model id.",
        pub arch: WorldArch => "World model architecture.",
        pub resolution: u32 => "Square frame side in pixels.",
        pub action_space: WorldActionSpace => "Action space accepted by this session.",
        pub denoise_steps: u32 => "Active ODE denoising steps per frame.",
        pub solver: WorldOdeSolver => "Active ODE solver.",
        pub step: u64 => "Transitions stepped since creation or last reset (0 initially).",
        pub created: String => "RFC 3339 creation time.",
        pub frame: WorldStepFrame => "Current frame.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub width: Option<u32> =>
            "Frame width in pixels.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub height: Option<u32> =>
            "Frame height in pixels.",
        #[serde(default, skip_serializing_if = "is_zero_u32")] pub memory_channels: u32 =>
            "Recurrent spatial bottleneck memory channels (`0` for stateless models).",
        #[serde(default, skip_serializing_if = "is_false")] pub latent_space: bool =>
            "True when the model operates in a spatial VAE latent space.",
    }
    /// `POST /api/world/sessions/{id}/step` body.
    WorldStepRequest {
        pub action: WorldAction => "Action to apply.",
        #[serde(default = "crate::default_one_u32")] pub steps: u32 =>
            "Number of consecutive transitions to apply `action` (default `1`).",
        #[serde(default)] pub denoise_steps: Option<u32> =>
            "Override ODE denoising steps for this step.",
        #[serde(default)] pub solver: Option<WorldOdeSolver> =>
            "Override ODE solver for this step.",
        #[serde(default)] pub format: WorldStepFormat =>
            "How the predicted frame is returned (default `url`).",
    }
    /// One frame produced by a world session.
    [Eq]
    WorldStepFrame {
        pub index: u64 => "Frame index within the session (0 for the initial frame).",
        pub width: u32 => "Frame width in pixels.",
        pub height: u32 => "Frame height in pixels.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub url: Option<String> =>
            "Relative URL to fetch the PNG frame (present when format is `url`).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub png_base64: Option<String> =>
            "Base64-encoded PNG bytes (present when format is `base64`).",
    }
    /// `POST /api/world/sessions/{id}/step` response.
    WorldStepResponse {
        pub session_id: String => "Session id.",
        pub step: u64 => "New session step count after applying the action.",
        pub frame: WorldStepFrame => "Latest predicted frame.",
        #[serde(default)] pub reward: Option<f32> =>
            "Predicted scalar reward, or `null` when the model has no reward head.",
        #[serde(default)] pub done: Option<bool> =>
            "Predicted terminal flag, or `null` when the model has no done head.",
        pub latency_ms: f64 => "Wall-clock inference time in milliseconds.",
    }
    /// `POST /api/world/sessions/{id}/reset` body.
    [Default]
    WorldResetRequest {
        #[serde(default)] pub init: Option<WorldSessionInit> =>
            "New initial state; absent resets to the session's original init.",
        #[serde(default)] pub seed: Option<u64> =>
            "Optional new RNG seed for sampling.",
        #[serde(default)] pub format: WorldStepFormat =>
            "How the reset frame is returned (default `url`).",
    }
    /// `POST /api/world/sessions/{id}/rollout` body: counterfactual branching rollouts from the current state.
    WorldRolloutRequest {
        pub branches: Vec<Vec<WorldAction>> =>
            "Action sequences to roll out from the session's current state (one sequence per branch).",
        #[serde(default)] pub denoise_steps: Option<u32> => "Override ODE denoising steps.",
        #[serde(default)] pub solver: Option<WorldOdeSolver> => "Override ODE solver.",
        #[serde(default)] pub seed: Option<u64> =>
            "Optional RNG seed shared across branches for paired counterfactual comparisons.",
        #[serde(default)] pub format: WorldStepFormat =>
            "How rolled-out frames are returned (default `url`).",
    }
    /// One rolled-out branch in [`WorldRolloutResponse`].
    WorldRolloutBranch {
        pub index: u32 => "0-based branch index matching `WorldRolloutRequest::branches`.",
        pub frames: Vec<WorldStepFrame> => "Predicted frames along this branch, one per action.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub rewards: Option<Vec<f32>> =>
            "Predicted per-step rewards, when the model has a reward head.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub dones: Option<Vec<bool>> =>
            "Predicted per-step terminal flags, when the model has a done head.",
    }
    /// `POST /api/world/sessions/{id}/rollout` response.
    WorldRolloutResponse {
        pub session_id: String => "Session id the rollout branched from.",
        pub start_step: u64 => "Session step from which every branch started.",
        pub branches: Vec<WorldRolloutBranch> => "Rolled-out branches in request order.",
        pub latency_ms: f64 => "Total wall-clock inference time in milliseconds.",
    }
}
