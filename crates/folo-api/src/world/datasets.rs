//! World datasets (docs/API.md, *World models*): episode datasets, their statistics, registration,
//! synthetic generation and episode browsing.

use serde::{Deserialize, Serialize};

use crate::{Split, WorldAction, WorldActionSpace};

defaults! {
    fn default_world_episodes() -> u32 = 100;
    fn default_world_steps() -> u32 = 64;
    fn default_world_resolution() -> u32 = 64;
    fn default_world_val_fraction() -> f32 = 0.2;
}

api_enums! {
    /// On-disk layout of a world episode dataset. `auto` is only valid in requests.
    #[serde(rename_all = "lowercase")]
    [Default, Hash]
    WorldDatasetFormat {
        #[default] Auto => "Detect from the folder contents (requests only).",
        Packed => "Packed binary episode archive.",
        Frames => "Per-episode folders of image frames plus action and metadata JSON.",
        #[serde(other)] #[cfg_attr(feature = "schema", schemars(skip))] Unknown =>
            "A format this build does not know (from a newer server or client): decodes instead of failing the whole list, and is refused in requests (`unknown_format`). Never sent; not in the schema.",
    }
}

enum_str!(WorldDatasetFormat [ALL, parse] {
    Auto => "auto",
    Packed => "packed",
    Frames => "frames",
} extra {
    Unknown => "unknown",
});

api_structs! {
    /// Episode counts per split of a [`WorldDataset`].
    [Copy, Default, Eq]
    WorldSplits {
        pub train: u64 => "Training episodes.",
        pub val: u64 => "Validation episodes.",
        pub test: u64 => "Test episodes.",
    }
    /// `GET /api/world/datasets`.
    WorldDatasetList {
        pub datasets: Vec<WorldDataset> => "Registered world datasets, oldest first.",
    }
    /// A registered world episode dataset.
    WorldDataset {
        pub id: String => "Opaque id, e.g. `wds_8f2c`.",
        pub name: String => "Display name.",
        pub path: String => "Root folder on disk (`mock://<name>` in mock mode).",
        pub format: WorldDatasetFormat => "On-disk format.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub env: Option<String> =>
            "Source built-in environment id when generated synthetically; absent otherwise.",
        pub resolution: u32 => "Square frame side in pixels.",
        #[serde(default)] pub fps: f32 => "Nominal frame rate in frames per second (0 when unknown).",
        pub action_space: WorldActionSpace => "Action space of the episodes.",
        pub episodes: u64 => "Total episodes across all splits.",
        pub frames: u64 => "Total frames across all episodes.",
        pub splits: WorldSplits => "Episode counts per split (train / val / test).",
        #[serde(default)] pub has_rewards: bool => "True when episodes carry per-step scalar rewards.",
        #[serde(default)] pub has_dones: bool => "True when episodes carry per-step terminal flags.",
        pub created: String => "RFC 3339 registration time.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub stats: Option<WorldDatasetStats> =>
            "Statistics; present on `GET /api/world/datasets/{id}`, omitted in lists.",
    }
    /// Summary statistics of a [`WorldDataset`].
    WorldDatasetStats {
        pub episodes: u64 => "Total episodes.",
        pub frames: u64 => "Total frames.",
        pub min_episode_len: u64 => "Shortest episode length in frames.",
        pub max_episode_len: u64 => "Longest episode length in frames.",
        pub mean_episode_len: f64 => "Mean episode length in frames.",
        #[serde(default)] pub action_counts: Vec<u64> =>
            "Counts per discrete action index; empty for continuous action spaces.",
        #[serde(default)] pub bytes: u64 => "Total on-disk size in bytes.",
    }
    /// `POST /api/world/datasets`: register a world episode dataset folder on disk.
    RegisterWorldDataset {
        #[serde(default)] pub name: Option<String> => "Display name; defaults to the folder name.",
        pub path: String => "Root folder on disk.",
        #[serde(default)] pub format: WorldDatasetFormat => "Format; `auto` detects it.",
    }
    /// `POST /api/world/datasets/synthetic`: generate episodes from a built-in environment.
    SyntheticWorldDataset {
        pub name: String => "Display name.",
        pub env: String => "Built-in environment id (`WorldEnvInfo::id`).",
        #[serde(default = "default_world_episodes")] pub episodes: u32 => "Number of episodes to generate.",
        #[serde(default = "default_world_steps")] pub steps: u32 => "Steps per episode.",
        #[serde(default = "default_world_resolution")] pub resolution: u32 => "Square frame side in pixels.",
        #[serde(default = "default_world_val_fraction")] pub val_fraction: f32 =>
            "Fraction of episodes assigned to the validation split (default `0.2`).",
        #[serde(default)] pub seed: u64 => "RNG seed.",
    }
    /// Summary of one episode in `GET /api/world/datasets/{id}/episodes`.
    WorldEpisodeSummary {
        pub id: String => "Opaque episode id, unique within the dataset.",
        pub split: Split => "Dataset split.",
        pub frames: u32 => "Number of frames in the episode.",
        #[serde(default)] pub total_reward: Option<f32> =>
            "Sum of rewards over the episode, or `null` when the dataset has no rewards.",
        #[serde(default)] pub terminated: bool => "True when the episode ended with a terminal `done` flag.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub thumb_url: Option<String> =>
            "Relative URL to a representative frame thumbnail, when available.",
    }
    /// `GET /api/world/datasets/{id}/episodes`.
    WorldEpisodePage {
        pub total: u64 => "Episodes matching the filter (before `offset` / `limit`).",
        pub episodes: Vec<WorldEpisodeSummary> => "This page.",
    }
    /// `GET /api/world/datasets/{id}/episodes/{episode_id}`: full metadata and frame URLs of one episode.
    WorldEpisodeDetail {
        pub id: String => "Opaque episode id.",
        pub dataset_id: String => "Dataset id.",
        pub split: Split => "Dataset split.",
        pub frames: u32 => "Number of frames in the episode.",
        pub resolution: u32 => "Square frame side in pixels.",
        pub actions: Vec<WorldAction> =>
            "Action taken at each transition (typically `frames - 1` entries).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub rewards: Option<Vec<f32>> =>
            "Per-step scalar rewards when recorded; absent otherwise.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub dones: Option<Vec<bool>> =>
            "Per-step terminal flags when recorded; absent otherwise.",
        #[serde(default)] pub frame_urls: Vec<String> =>
            "Relative URLs for each frame (`/api/world/datasets/{dataset_id}/episodes/{id}/frames/{i}`).",
    }
}
