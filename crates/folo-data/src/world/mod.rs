//! World-model data pipeline: `.fep` shards, [`SequenceLoader`], synthetic envs, policies, and metrics.

pub mod augment;
pub mod boxes;
pub mod check;
pub mod dataset;
pub mod env;
pub mod import;
pub mod loader;
pub mod manifest;
pub mod metrics;
pub mod multi;
pub mod pack;
pub mod policy;
pub mod ram_cache;
pub mod scene_cut;
pub mod shard;
pub mod split;
pub mod stats;
pub mod synth;
pub mod types;

pub use augment::{FlipActionMap, ResizeMode, SequenceAugmentConfig, resize_frame};
pub use boxes::{
    FrameBox, WorldBoxSidecar, entities_to_frame_boxes, env_entity_classes, export_world_split_to_yolo,
    load_world_boxes, render_object_mask, save_world_boxes, world_boxes_path,
};
pub use check::{WorldCheckIssue, WorldCheckKind, WorldCheckOptions, WorldCheckReport, check_world};
pub use dataset::{
    EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, LoadedWorldDataset, WorldDataset,
    WorldSplitDataset, open_world,
};
pub use env::{
    ALL_ENV_NAMES, ARCADE_ENV_NAMES, ContinuousControlMode, ENV_NAMES, EnvConfig, Environment,
    GAME_3D_ENV_NAMES, ProceduralActionBinding, ProceduralBackdrop, ProceduralContactEffect,
    ProceduralContactRule, ProceduralDomainRandConfig, ProceduralEntitySpec, ProceduralEnv,
    ProceduralEnvSpec, ProceduralMotion, ProceduralPlayerSpec, ProceduralRole, ProceduralRules,
    ProceduralShape, ProceduralSpawnRegion, ProceduralTheme, ProceduralWall, create_env,
};
pub use import::{
    ActionLogMapping, TimestampAlignMode, TimestampUnit, VideoImportConfig, WorldImportConfig,
    WorldImportReport, chunk_episode_ranges, import_episodes_jsonl, import_frames_passive,
    import_frames_with_log, import_video_passive, import_video_with_log, infer_flip_action_map,
};
pub use loader::{
    FrameNormalize, SequenceBatch, SequenceEpochIter, SequenceLoader, SequenceLoaderConfig, StartPadding,
    WindowSampling,
};
pub use manifest::{
    FrameCodec, WORLD_FORMAT_VERSION, WORLD_MANIFEST_FILE, WorldLocation, WorldManifest, WorldSplits,
    WorldStorage, is_world_dataset, locate_world,
};
pub use metrics::{
    EntityTrack, l1, mean_tracking_error, motion_delta_error, motion_delta_l1, mse, psnr, ssim,
    track_entities_by_color, visibility_recall,
};
pub use multi::{DomainBalanceMode, MultiWorldDataset, merge_box_sidecars};
pub use pack::{pack_frames_to_fep, pack_world, packed_world_len};
pub use policy::{Policy, PolicyKind, ScriptedPolicy, expert_action};
pub use ram_cache::{WorldRamCache, world_ram_cache_bytes, world_ram_cache_frame_bytes};
pub use scene_cut::{
    SceneCut, SceneCutConfig, SceneCutDetector, ShotSpan, detect_dataset_scene_cuts, detect_scene_cuts,
    frame_hist_delta, frame_l1_delta, split_into_shots,
};
pub use shard::{
    EpisodeIndexEntry, EpisodeWrite, FEP_HEADER_SIZE, FEP_INDEX_ENTRY_SIZE, FEP_MAGIC, FEP_VERSION,
    FepHeader, FepShard, FepWriter, ParsedEpisodeBlock, decode_frame_bytes, encode_frame,
};
pub use split::{WorldSplitConfig, WorldSplitIndices, split_episode_indices, split_world_dataset};
pub use stats::{
    ActionStats, ContinuousDimStats, DoneStats, EPISODE_LEN_EDGES, RewardStats, WorldDatasetStats,
    WorldSplitStats, compute_split_stats, compute_world_stats, normalized_discrete_entropy,
};
pub use synth::{WorldSynthConfig, WrittenWorldDataset, write_world_synth, write_world_synth_claimed};
pub use types::{Action, ActionSpace, DoneFlag, EntityState, StepInfo, StepOut, WindowMeta, event};

use crate::error::{DataError, Result};
use std::path::Path;

/// Guards `path` against the process-wide read confinement rule, mapping failures to [`DataError::Io`].
#[inline]
pub(crate) fn guard_io(path: &Path) -> Result<()> {
    crate::guard::check(path).map_err(|e| DataError::io(path, e))
}

/// Strips a leading UTF-8 BOM (`\u{feff}`), if present.
#[inline]
pub(crate) fn strip_bom(s: &str) -> &str {
    s.strip_prefix('\u{feff}').unwrap_or(s)
}

/// Checked RGB24 byte count `width * height * 3`, returning `None` on overflow.
#[inline]
pub(crate) fn checked_rgb_bytes(width: u32, height: u32) -> Option<usize> {
    (width as usize).checked_mul(height as usize).and_then(|px| px.checked_mul(3))
}

/// Validates that `v` is finite and lies in `[lo, hi]`.
#[inline]
pub(crate) fn check_closed_f32(label: &str, v: f32, lo: f32, hi: f32) -> Result<()> {
    if !v.is_finite() || v < lo || v > hi {
        return Err(DataError::Config(format!("{label} must be finite in [{lo}, {hi}], got {v}")));
    }
    Ok(())
}

/// Returns `Err(DataError::Config(format!(...)))`.
macro_rules! bail_cfg {
    ($($arg:tt)*) => {
        return Err($crate::error::DataError::Config(format!($($arg)*)))
    };
}
pub(crate) use bail_cfg;

/// Returns `Err(DataError::Format(format!(...)))`.
macro_rules! bail_fmt {
    ($($arg:tt)*) => {
        return Err($crate::error::DataError::Format(format!($($arg)*)))
    };
}
pub(crate) use bail_fmt;
