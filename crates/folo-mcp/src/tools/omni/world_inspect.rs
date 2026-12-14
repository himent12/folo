//! Bounded, handle-confined world-dataset pre-flight reader for `check_omni_dataset_compat`:
//! reads `world.yaml`/`world.yml`, `.fep` shard headers/indexes/episode headers/actions (without
//! loading frame pixel payloads into RAM), loose `frames/` metadata, and `<split>_boxes.json`
//! sidecars strictly through handle-verified [`PathPolicy::open_confined_file`] descriptors.

use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use folo_data::DataError;
use folo_data::world::boxes::WorldBoxSidecar;
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EpisodeIndexEntry, FEP_HEADER_SIZE, FEP_INDEX_ENTRY_SIZE, FepHeader,
    WORLD_MANIFEST_FILE, WorldManifest, WorldStorage,
};
use http::StatusCode;
use serde::Deserialize;

use super::missing_file_err;
use crate::errors::Error;
use crate::paths::{ConfinedFile, PathPolicy};

const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;
const MAX_SIDECAR_BYTES: u64 = 128 * 1024 * 1024;
const MAX_STEPS_JSONL_BYTES: u64 = 64 * 1024 * 1024;
const MAX_FEP_INDEX_BYTES: usize = 64 * 1024 * 1024;
const MAX_EPISODE_ID_BYTES: usize = 4096;
const MAX_ACTION_CHUNK_BYTES: usize = 32 * 1024 * 1024;
const MAX_REPORTED_ACTION_ERRORS: usize = 16;

/// Metadata for one episode collected without decoding or buffering pixel frames.
pub(super) struct InspectedEpisode {
    pub(super) id: String,
    pub(super) num_frames: usize,
}

/// Pre-flight metadata collected for one split (`train`, `val`, or `test`).
pub(super) struct InspectedSplit {
    pub(super) episodes: Vec<InspectedEpisode>,
    pub(super) action_errors: Vec<String>,
    pub(super) sidecar: Result<Option<WorldBoxSidecar>, String>,
}

/// Bounded pre-flight summary of a local world dataset.
pub(super) struct InspectedWorld {
    pub(super) root: PathBuf,
    pub(super) manifest: WorldManifest,
    pub(super) train: InspectedSplit,
    pub(super) val: InspectedSplit,
    pub(super) test: InspectedSplit,
}

fn invalid_dataset_err(path: &Path, msg: impl std::fmt::Display) -> Error {
    Error::new(
        StatusCode::BAD_REQUEST,
        "invalid_dataset",
        format!("invalid world dataset {}: {msg}", folo_api::json::path(path)),
    )
    .hint("verify `world.yaml`, shard files, and episode folders")
}

pub(super) fn map_world_data_err(path: &Path, err: DataError) -> Error {
    let shown = folo_api::json::path(path);
    if err.to_string().contains(folo_data::guard::DENIED) {
        return Error::new(StatusCode::FORBIDDEN, "path_outside_data_dir", err.to_string())
            .hint(crate::paths::CONFINE_HINT);
    }
    match err {
        DataError::Io { source, .. } if source.kind() == ErrorKind::NotFound => missing_file_err(path),
        DataError::Io { source, .. } => Error::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "io_error",
            format!("cannot read world dataset {shown}: {source}"),
        ),
        DataError::Format(m) if m.starts_with("UNDETECTED:") => {
            Error::new(StatusCode::BAD_REQUEST, "unknown_format", m)
                .hint("pass a world dataset directory containing `world.yaml` or a `world.yaml` file")
        }
        DataError::Unfinished(ref p) => Error::new(
            StatusCode::BAD_REQUEST,
            "dataset_unfinished",
            format!("world dataset {} is unfinished ({err})", folo_api::json::path(p)),
        )
        .hint("wait for dataset generation to finish or regenerate the folder"),
        other => invalid_dataset_err(path, other),
    }
}

fn read_bounded_bytes(file: &mut std::fs::File, path: &Path, max_bytes: u64) -> Result<Vec<u8>, Error> {
    let len = file
        .metadata()
        .map_err(|e| {
            Error::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "io_error",
                format!("cannot stat {}: {e}", folo_api::json::path(path)),
            )
        })?
        .len();
    if len > max_bytes {
        return Err(invalid_dataset_err(
            path,
            format!("{} is too large ({len} bytes, limit {max_bytes})", folo_api::json::path(path)),
        ));
    }
    let mut buf = Vec::with_capacity(len as usize);
    file.take(max_bytes + 1).read_to_end(&mut buf).map_err(|e| {
        Error::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "io_error",
            format!("cannot read {}: {e}", folo_api::json::path(path)),
        )
    })?;
    if buf.len() as u64 > max_bytes {
        return Err(invalid_dataset_err(
            path,
            format!("{} exceeds {max_bytes}-byte inspection limit", folo_api::json::path(path)),
        ));
    }
    Ok(buf)
}

fn resolve_under(base: &Path, entry: &str) -> PathBuf {
    let p = Path::new(entry);
    if p.is_absolute() { p.to_path_buf() } else { base.join(p) }
}

fn is_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "webp" | "bmp"))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, DataError> {
    let slice =
        buf.get(off..off + 4).ok_or_else(|| DataError::Format(format!("truncated u32 at offset {off}")))?;
    Ok(u32::from_le_bytes(slice.try_into().expect("4 bytes")))
}

fn align_up(v: usize, align: usize) -> Result<usize, DataError> {
    let mask = align - 1;
    v.checked_add(mask).map(|x| x & !mask).ok_or_else(|| DataError::Format("alignment overflow".into()))
}

fn validate_shard_header(hdr: &FepHeader, manifest: &WorldManifest, path: &Path) -> Result<(), DataError> {
    let shown = folo_api::json::path(path);
    if hdr.continuous_actions != manifest.action_space.is_continuous() {
        return Err(DataError::Format(format!(
            "shard {shown} action kind disagrees with world.yaml action_space"
        )));
    }
    if hdr.action_dim as usize != manifest.action_space.size() {
        return Err(DataError::Format(format!(
            "shard {shown} action_dim={} disagrees with world.yaml action_space size {}",
            hdr.action_dim,
            manifest.action_space.size()
        )));
    }
    if hdr.codec != manifest.codec {
        return Err(DataError::Format(format!(
            "shard {shown} codec {:?} disagrees with world.yaml codec {:?}",
            hdr.codec, manifest.codec
        )));
    }
    if [hdr.width, hdr.height] != manifest.resolution {
        return Err(DataError::Format(format!(
            "shard {shown} resolution {}x{} disagrees with world.yaml {}x{}",
            hdr.width, hdr.height, manifest.resolution[0], manifest.resolution[1]
        )));
    }
    if hdr.has_rewards != manifest.has_rewards {
        return Err(DataError::Format(format!(
            "shard {shown} has_rewards={} disagrees with world.yaml has_rewards={}",
            hdr.has_rewards, manifest.has_rewards
        )));
    }
    if hdr.has_dones != manifest.has_dones {
        return Err(DataError::Format(format!(
            "shard {shown} has_dones={} disagrees with world.yaml has_dones={}",
            hdr.has_dones, manifest.has_dones
        )));
    }
    Ok(())
}

fn validate_recorded_actions(
    ep_id: &str,
    space: &ActionSpace,
    raw_actions: &[u8],
    num_transitions: usize,
    action_errors: &mut Vec<String>,
) {
    match space {
        ActionSpace::Discrete { names } => {
            let max_a = names.len() as u32;
            for t in 0..num_transitions {
                let off = t * 4;
                let a = u32::from_le_bytes(raw_actions[off..off + 4].try_into().expect("4 bytes"));
                if a >= max_a && action_errors.len() < MAX_REPORTED_ACTION_ERRORS {
                    action_errors.push(format!(
                        "episode `{ep_id}` step {t}: discrete action {a} out of range [0, {max_a})"
                    ));
                }
            }
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            for t in 0..num_transitions {
                for d in 0..*dim {
                    let off = (t * *dim + d) * 4;
                    let v = f32::from_bits(u32::from_le_bytes(
                        raw_actions[off..off + 4].try_into().expect("4 bytes"),
                    ));
                    if (!v.is_finite() || v < low[d] || v > high[d])
                        && action_errors.len() < MAX_REPORTED_ACTION_ERRORS
                    {
                        action_errors.push(format!(
                            "episode `{ep_id}` step {t} dim {d}: continuous action {v} outside [{}, {}]",
                            low[d], high[d]
                        ));
                    }
                }
            }
        }
    }
}

/// Inspects an opened `.fep` shard using bounded seeks/reads (O(metadata) RAM, zero frame pixel reads).
fn inspect_fep_shard_file(
    file: &mut std::fs::File,
    path: &Path,
    manifest: &WorldManifest,
    episodes: &mut Vec<InspectedEpisode>,
    action_errors: &mut Vec<String>,
) -> Result<(), Error> {
    let io_map =
        |e: std::io::Error| map_world_data_err(path, DataError::Io { path: path.to_path_buf(), source: e });
    let fmt_map = |e: DataError| map_world_data_err(path, e);

    let file_len = file.metadata().map_err(io_map)?.len();
    if file_len < FEP_HEADER_SIZE as u64 {
        return Err(fmt_map(DataError::Format(format!(
            "truncated .fep header: {file_len} bytes (need {FEP_HEADER_SIZE})"
        ))));
    }
    file.seek(SeekFrom::Start(0)).map_err(io_map)?;
    let mut hdr_buf = [0u8; FEP_HEADER_SIZE];
    file.read_exact(&mut hdr_buf).map_err(io_map)?;
    let hdr = FepHeader::from_bytes(&hdr_buf).map_err(fmt_map)?;
    validate_shard_header(&hdr, manifest, path).map_err(fmt_map)?;

    let idx_bytes_u64 = (hdr.episode_count as u64)
        .checked_mul(FEP_INDEX_ENTRY_SIZE as u64)
        .ok_or_else(|| fmt_map(DataError::Format("episode index size overflow".into())))?;
    let expected_end = hdr
        .index_offset
        .checked_add(idx_bytes_u64)
        .ok_or_else(|| fmt_map(DataError::Format("shard end offset overflow".into())))?;
    if file_len < expected_end {
        return Err(fmt_map(DataError::Format(format!(
            "truncated .fep shard: file has {file_len} bytes, index requires {expected_end}"
        ))));
    }
    if file_len != expected_end {
        return Err(fmt_map(DataError::Format(format!(
            "corrupt .fep shard: file has {file_len} bytes, expected exact end {expected_end}"
        ))));
    }
    let idx_bytes = usize::try_from(idx_bytes_u64)
        .ok()
        .filter(|&n| n <= MAX_FEP_INDEX_BYTES)
        .ok_or_else(|| fmt_map(DataError::Format("episode index exceeds inspection limit".into())))?;
    file.seek(SeekFrom::Start(hdr.index_offset)).map_err(io_map)?;
    let mut idx_raw = vec![0u8; idx_bytes];
    file.read_exact(&mut idx_raw).map_err(io_map)?;

    let mut index = Vec::with_capacity(hdr.episode_count as usize);
    let mut prev_end = FEP_HEADER_SIZE as u64;
    for i in 0..hdr.episode_count as usize {
        let pos = i * FEP_INDEX_ENTRY_SIZE;
        let entry =
            EpisodeIndexEntry::from_bytes(&idx_raw[pos..pos + FEP_INDEX_ENTRY_SIZE]).map_err(fmt_map)?;
        let end = entry
            .offset
            .checked_add(entry.length)
            .ok_or_else(|| fmt_map(DataError::Format(format!("episode {i} offset/length overflow"))))?;
        if entry.offset % 8 != 0 || entry.length < 16 || entry.length % 8 != 0 {
            return Err(fmt_map(DataError::Format(format!(
                "episode {i} block [{}..{end}) is unaligned or shorter than 16 bytes",
                entry.offset
            ))));
        }
        if entry.offset < prev_end || end > hdr.index_offset {
            return Err(fmt_map(DataError::Format(format!(
                "episode {i} block [{}..{end}) overlaps prior data or lies outside payload [{prev_end}..{})",
                entry.offset, hdr.index_offset
            ))));
        }
        prev_end = end;
        if entry.num_frames < 2 {
            return Err(fmt_map(DataError::Format(format!(
                "episode {i} has {} frames (need >= 2)",
                entry.num_frames
            ))));
        }
        if entry.width == 0 || entry.height == 0 {
            return Err(fmt_map(DataError::Format(format!("episode {i} has zero resolution"))));
        }
        index.push(entry);
    }

    for (i, entry) in index.into_iter().enumerate() {
        file.seek(SeekFrom::Start(entry.offset)).map_err(io_map)?;
        let mut prefix = [0u8; 16];
        file.read_exact(&mut prefix).map_err(io_map)?;
        let num_frames = read_u32_le(&prefix, 0).map_err(fmt_map)? as usize;
        let num_transitions = read_u32_le(&prefix, 4).map_err(fmt_map)? as usize;
        let id_len = read_u32_le(&prefix, 8).map_err(fmt_map)? as usize;
        let meta_len = read_u32_le(&prefix, 12).map_err(fmt_map)? as usize;
        if num_frames != entry.num_frames as usize || num_frames < 2 || num_transitions != num_frames - 1 {
            return Err(fmt_map(DataError::Format(format!(
                "episode {i} frame/transition mismatch: num_frames={num_frames}, transitions={num_transitions}, index={}",
                entry.num_frames
            ))));
        }
        if id_len > MAX_EPISODE_ID_BYTES {
            return Err(fmt_map(DataError::Format(format!(
                "episode {i} id length {id_len} exceeds inspection limit"
            ))));
        }
        let id_end = 16usize
            .checked_add(id_len)
            .ok_or_else(|| fmt_map(DataError::Format("episode id length overflow".into())))?;
        let meta_end = id_end
            .checked_add(meta_len)
            .ok_or_else(|| fmt_map(DataError::Format("episode meta length overflow".into())))?;
        if meta_end as u64 > entry.length {
            return Err(fmt_map(DataError::Format(format!("episode {i} id/meta truncated"))));
        }
        let mut id_bytes = vec![0u8; id_len];
        file.read_exact(&mut id_bytes).map_err(io_map)?;
        let id = String::from_utf8(id_bytes)
            .map_err(|_| fmt_map(DataError::Format(format!("episode {i} id is not valid UTF-8"))))?;

        // Seek past meta + frame offsets/lengths to inspect only the compact action transition vector.
        let frame_offsets_pos = align_up(meta_end, 4).map_err(fmt_map)?;
        let offsets_and_lens = num_frames
            .checked_mul(12)
            .ok_or_else(|| fmt_map(DataError::Format("episode frame table overflow".into())))?;
        let actions_pos = frame_offsets_pos
            .checked_add(offsets_and_lens)
            .ok_or_else(|| fmt_map(DataError::Format("episode actions offset overflow".into())))?;
        let stride = if hdr.continuous_actions {
            (hdr.action_dim as usize)
                .checked_mul(4)
                .ok_or_else(|| fmt_map(DataError::Format("action byte size overflow".into())))?
        } else {
            4
        };
        let action_bytes = num_transitions
            .checked_mul(stride)
            .ok_or_else(|| fmt_map(DataError::Format("action byte size overflow".into())))?;
        let actions_end = actions_pos
            .checked_add(action_bytes)
            .ok_or_else(|| fmt_map(DataError::Format("actions end overflow".into())))?;
        if actions_end as u64 > entry.length {
            return Err(fmt_map(DataError::Format(format!("episode {i} actions truncated"))));
        }
        if action_bytes <= MAX_ACTION_CHUNK_BYTES {
            let seek_to = entry
                .offset
                .checked_add(actions_pos as u64)
                .ok_or_else(|| fmt_map(DataError::Format("actions seek overflow".into())))?;
            file.seek(SeekFrom::Start(seek_to)).map_err(io_map)?;
            let mut raw_actions = vec![0u8; action_bytes];
            file.read_exact(&mut raw_actions).map_err(io_map)?;
            validate_recorded_actions(
                &id,
                &manifest.action_space,
                &raw_actions,
                num_transitions,
                action_errors,
            );
        }
        episodes.push(InspectedEpisode { id, num_frames });
    }
    Ok(())
}

#[derive(Deserialize)]
struct StepJsonLine {
    action: Action,
    #[serde(default)]
    reward: Option<f32>,
    #[serde(default)]
    done: Option<DoneFlag>,
}

fn inspect_frames_episode(
    policy: &PathPolicy,
    ep_dir: &Path,
    manifest: &WorldManifest,
    episodes: &mut Vec<InspectedEpisode>,
    action_errors: &mut Vec<String>,
) -> Result<(), Error> {
    policy.check_existing_inside(ep_dir)?;
    let id = ep_dir
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| invalid_dataset_err(ep_dir, "invalid episode directory name"))?
        .to_string();
    let frames_dir = ep_dir.join("frames");
    if !frames_dir.is_dir() {
        return Err(invalid_dataset_err(&frames_dir, format!("episode `{id}` is missing frames/ directory")));
    }
    policy.check_existing_inside(&frames_dir)?;
    let mut frame_paths: Vec<PathBuf> = std::fs::read_dir(&frames_dir)
        .map_err(|e| map_world_data_err(&frames_dir, DataError::Io { path: frames_dir.clone(), source: e }))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| is_image_path(p))
        .collect();
    frame_paths.sort();
    for f in &frame_paths {
        policy.check_path_if_present(f)?;
        let checked = policy.check_existing_inside(f)?;
        if !checked.is_file() {
            return Err(invalid_dataset_err(f, format!("episode `{id}` frame is not a regular file")));
        }
    }
    if frame_paths.len() < 2 {
        return Err(invalid_dataset_err(
            &frames_dir,
            format!("episode `{id}` has {} frames (need at least 2)", frame_paths.len()),
        ));
    }

    let steps_path = ep_dir.join("steps.jsonl");
    let mut steps_file = match policy.open_confined_file(&steps_path, None)? {
        ConfinedFile::File(f, _) => f,
        ConfinedFile::NotRegularFile(_) => {
            return Err(invalid_dataset_err(&steps_path, format!("episode `{id}` missing steps.jsonl")));
        }
    };
    let raw = read_bounded_bytes(&mut steps_file, &steps_path, MAX_STEPS_JSONL_BYTES)?;
    let text = String::from_utf8(raw)
        .map_err(|e| invalid_dataset_err(&steps_path, format!("steps.jsonl is not UTF-8: {e}")))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let expected = frame_paths.len() - 1;
    if lines.len() != expected {
        return Err(invalid_dataset_err(
            &steps_path,
            format!("expected {expected} transitions for {} frames, got {}", frame_paths.len(), lines.len()),
        ));
    }
    for (idx, line) in lines.iter().enumerate() {
        let parsed: StepJsonLine = serde_json::from_str(line).map_err(|e| {
            invalid_dataset_err(&steps_path, format!("line {}: invalid step JSON: {e}", idx + 1))
        })?;
        let _ = (parsed.reward, parsed.done);
        match (&manifest.action_space, parsed.action) {
            (ActionSpace::Discrete { names }, Action::Discrete(a)) => {
                if (a as usize) >= names.len() && action_errors.len() < MAX_REPORTED_ACTION_ERRORS {
                    action_errors.push(format!(
                        "episode `{id}` step {idx}: discrete action {a} out of range [0, {})",
                        names.len()
                    ));
                }
            }
            (ActionSpace::Continuous { dim, low, high, .. }, Action::Continuous(vals)) => {
                if vals.len() != *dim {
                    return Err(invalid_dataset_err(
                        &steps_path,
                        format!(
                            "line {}: continuous action length {} != expected dim {dim}",
                            idx + 1,
                            vals.len()
                        ),
                    ));
                }
                for (d, &v) in vals.iter().enumerate() {
                    if (!v.is_finite() || v < low[d] || v > high[d])
                        && action_errors.len() < MAX_REPORTED_ACTION_ERRORS
                    {
                        action_errors.push(format!(
                            "episode `{id}` step {idx} dim {d}: continuous action {v} outside [{}, {}]",
                            low[d], high[d]
                        ));
                    }
                }
            }
            _ => {
                return Err(invalid_dataset_err(
                    &steps_path,
                    format!("line {}: action kind does not match world.yaml action_space", idx + 1),
                ));
            }
        }
    }
    episodes.push(InspectedEpisode { id, num_frames: frame_paths.len() });
    Ok(())
}

fn load_split_sidecar(
    policy: &PathPolicy,
    root: &Path,
    split_name: &str,
) -> Result<Result<Option<WorldBoxSidecar>, String>, Error> {
    let sidecar_path = root.join(format!("{split_name}_boxes.json"));
    policy.check_path_if_present(&sidecar_path)?;
    match std::fs::symlink_metadata(&sidecar_path) {
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Ok(None)),
        Err(e) => return Ok(Err(format!("cannot stat {split_name}_boxes.json: {e}"))),
    }
    let mut file = match policy.open_confined_file(&sidecar_path, Some(root)) {
        Ok(ConfinedFile::File(f, _)) => f,
        Ok(ConfinedFile::NotRegularFile(_)) => {
            return Ok(Err(format!("{split_name}_boxes.json is not a regular file")));
        }
        Err(e) if e.body.code == "path_outside_data_dir" => return Err(e),
        Err(e) => return Ok(Err(e.body.message)),
    };
    let bytes = match read_bounded_bytes(&mut file, &sidecar_path, MAX_SIDECAR_BYTES) {
        Ok(b) => b,
        Err(e) => return Ok(Err(e.body.message)),
    };
    let sidecar: WorldBoxSidecar = match serde_json::from_slice(&bytes) {
        Ok(s) => s,
        Err(e) => return Ok(Err(format!("invalid JSON: {e}"))),
    };
    if let Err(e) = sidecar.validate() {
        return Ok(Err(e.to_string()));
    }
    Ok(Ok(Some(sidecar)))
}

fn inspect_split(
    policy: &PathPolicy,
    root: &Path,
    split_name: &str,
    entries: &[String],
    manifest: &WorldManifest,
) -> Result<InspectedSplit, Error> {
    let mut episodes = Vec::new();
    let mut action_errors = Vec::new();
    for raw in entries {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(invalid_dataset_err(root, "world.yaml split entry must not be empty"));
        }
        for candidate_str in [raw.as_str(), trimmed] {
            let cand = resolve_under(root, candidate_str);
            policy.check_dir_inside(&cand)?;
        }
        if raw != trimmed {
            return Err(invalid_dataset_err(
                root,
                format!("world.yaml split entry `{raw}` must not have leading or trailing whitespace"),
            ));
        }
        let full = resolve_under(root, raw);
        match manifest.storage {
            WorldStorage::Packed => {
                let mut file = match policy.open_confined_file(&full, None)? {
                    ConfinedFile::File(f, _) => f,
                    ConfinedFile::NotRegularFile(_) => {
                        return Err(invalid_dataset_err(
                            &full,
                            format!("packed split entry `{raw}` is not a regular .fep file"),
                        ));
                    }
                };
                inspect_fep_shard_file(&mut file, &full, manifest, &mut episodes, &mut action_errors)?;
            }
            WorldStorage::Frames => {
                let dir = policy.check_existing_inside(&full)?;
                if !dir.is_dir() {
                    return Err(missing_file_err(&full));
                }
                if dir.join("frames").is_dir() && dir.join("steps.jsonl").is_file() {
                    inspect_frames_episode(policy, &dir, manifest, &mut episodes, &mut action_errors)?;
                } else {
                    let mut subdirs: Vec<PathBuf> = std::fs::read_dir(&dir)
                        .map_err(|e| {
                            map_world_data_err(&dir, DataError::Io { path: dir.clone(), source: e })
                        })?
                        .filter_map(|e| e.ok().map(|e| e.path()))
                        .filter(|p| p.is_dir())
                        .collect();
                    subdirs.sort();
                    for ep_dir in subdirs {
                        inspect_frames_episode(policy, &ep_dir, manifest, &mut episodes, &mut action_errors)?;
                    }
                }
            }
        }
    }
    let sidecar = load_split_sidecar(policy, root, split_name)?;
    Ok(InspectedSplit { episodes, action_errors, sidecar })
}

/// Inspects a local world dataset with handle-level confinement and bounded O(metadata) memory.
pub(super) fn inspect_world_confined(
    policy: &PathPolicy,
    dataset_path: &Path,
) -> Result<InspectedWorld, Error> {
    if policy.confine {
        policy.check_dir_inside(dataset_path)?;
    }
    let md = std::fs::metadata(dataset_path).map_err(|e| {
        if e.kind() == ErrorKind::NotFound {
            missing_file_err(dataset_path)
        } else {
            Error::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "io_error",
                format!("cannot stat {}: {e}", folo_api::json::path(dataset_path)),
            )
        }
    })?;

    let (root, manifest_path) = if md.is_file() {
        let canon = policy.check_existing_inside(dataset_path)?;
        let parent = canon.parent().unwrap_or(Path::new(".")).to_path_buf();
        let canon_root = policy.check_existing_inside(&parent)?;
        (canon_root, canon)
    } else if md.is_dir() {
        let canon_root = policy.check_existing_inside(dataset_path)?;
        policy.check_path_if_present(&canon_root.join(WORLD_MANIFEST_FILE))?;
        policy.check_path_if_present(&canon_root.join("world.yml"))?;
        let mut found = None;
        for name in [WORLD_MANIFEST_FILE, "world.yml"] {
            let candidate = canon_root.join(name);
            if candidate.is_file() {
                found = Some(candidate);
                break;
            }
        }
        let Some(manifest_path) = found else {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "unknown_format",
                format!(
                    "UNDETECTED: {} does not contain `{WORLD_MANIFEST_FILE}`",
                    folo_api::json::path(&canon_root)
                ),
            )
            .hint("pass a world dataset directory containing `world.yaml` or a `world.yaml` file"));
        };
        (canon_root, manifest_path)
    } else {
        return Err(missing_file_err(dataset_path));
    };

    if std::fs::symlink_metadata(root.join(folo_data::unfinished::MARKER)).is_ok() {
        return Err(map_world_data_err(&root, DataError::Unfinished(root.clone())));
    }

    let mut manifest_file = match policy.open_confined_file(&manifest_path, None)? {
        ConfinedFile::File(f, _) => f,
        ConfinedFile::NotRegularFile(_) => {
            return Err(invalid_dataset_err(&manifest_path, "world manifest is not a regular file"));
        }
    };
    let yaml_bytes = read_bounded_bytes(&mut manifest_file, &manifest_path, MAX_MANIFEST_BYTES)?;
    let yaml_str = String::from_utf8(yaml_bytes)
        .map_err(|e| invalid_dataset_err(&manifest_path, format!("world.yaml is not valid UTF-8: {e}")))?;
    let manifest =
        WorldManifest::from_yaml_str(&yaml_str).map_err(|e| map_world_data_err(&manifest_path, e))?;

    let train = inspect_split(policy, &root, "train", &manifest.splits.train, &manifest)?;
    let val = inspect_split(policy, &root, "val", &manifest.splits.val, &manifest)?;
    let test = inspect_split(policy, &root, "test", &manifest.splits.test, &manifest)?;
    Ok(InspectedWorld { root, manifest, train, val, test })
}
