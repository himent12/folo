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

use crate::confine::resolve_under;
use crate::errors::{Error, forbidden_outside, invalid_dataset, io_error, path_not_found};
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
    invalid_dataset(format!("invalid world dataset {}: {msg}", folo_api::json::path(path)))
        .hint("verify `world.yaml`, shard files, and episode folders")
}

fn open_regular(
    policy: &PathPolicy,
    path: &Path,
    not_reg_msg: impl std::fmt::Display,
) -> Result<std::fs::File, Error> {
    match policy.open_confined_file(path, None)? {
        ConfinedFile::File(f, _) => Ok(f),
        ConfinedFile::NotRegularFile(_) => Err(invalid_dataset_err(path, not_reg_msg)),
    }
}

pub(super) fn map_world_data_err(path: &Path, err: DataError) -> Error {
    let shown = folo_api::json::path(path);
    if err.to_string().contains(folo_data::guard::DENIED) {
        return forbidden_outside(err.to_string());
    }
    match err {
        DataError::Io { source, .. } if source.kind() == ErrorKind::NotFound => path_not_found(path),
        DataError::Io { source, .. } => io_error(format!("cannot read world dataset {shown}: {source}")),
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
    let shown = || folo_api::json::path(path);
    let len = file.metadata().map_err(|e| io_error(format!("cannot stat {}: {e}", shown())))?.len();
    if len > max_bytes {
        return Err(invalid_dataset_err(
            path,
            format_args!("{} is too large ({len} bytes, limit {max_bytes})", shown()),
        ));
    }
    let mut buf = Vec::with_capacity(len as usize);
    file.take(max_bytes + 1)
        .read_to_end(&mut buf)
        .map_err(|e| io_error(format!("cannot read {}: {e}", shown())))?;
    if buf.len() as u64 > max_bytes {
        return Err(invalid_dataset_err(
            path,
            format_args!("{} exceeds {max_bytes}-byte inspection limit", shown()),
        ));
    }
    Ok(buf)
}

fn is_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "webp" | "bmp"))
}

fn sorted_dir_paths(dir: &Path, keep: impl Fn(&Path) -> bool) -> Result<Vec<PathBuf>, Error> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| map_world_data_err(dir, DataError::Io { path: dir.to_path_buf(), source: e }))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| keep(p))
        .collect();
    out.sort();
    Ok(out)
}

fn read_exact_at(
    file: &mut std::fs::File,
    off: u64,
    buf: &mut [u8],
    io_map: &impl Fn(std::io::Error) -> Error,
) -> Result<(), Error> {
    file.seek(SeekFrom::Start(off)).map_err(io_map)?;
    file.read_exact(buf).map_err(io_map)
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
    let shown = || folo_api::json::path(path);
    if hdr.continuous_actions != manifest.action_space.is_continuous() {
        return Err(DataError::Format(format!(
            "shard {} action kind disagrees with world.yaml action_space",
            shown()
        )));
    }
    if hdr.action_dim as usize != manifest.action_space.size() {
        return Err(DataError::Format(format!(
            "shard {} action_dim={} disagrees with world.yaml action_space size {}",
            shown(),
            hdr.action_dim,
            manifest.action_space.size()
        )));
    }
    if hdr.codec != manifest.codec {
        return Err(DataError::Format(format!(
            "shard {} codec {:?} disagrees with world.yaml codec {:?}",
            shown(),
            hdr.codec,
            manifest.codec
        )));
    }
    if [hdr.width, hdr.height] != manifest.resolution {
        return Err(DataError::Format(format!(
            "shard {} resolution {}x{} disagrees with world.yaml {}x{}",
            shown(),
            hdr.width,
            hdr.height,
            manifest.resolution[0],
            manifest.resolution[1]
        )));
    }
    if hdr.has_rewards != manifest.has_rewards {
        return Err(DataError::Format(format!(
            "shard {} has_rewards={} disagrees with world.yaml has_rewards={}",
            shown(),
            hdr.has_rewards,
            manifest.has_rewards
        )));
    }
    if hdr.has_dones != manifest.has_dones {
        return Err(DataError::Format(format!(
            "shard {} has_dones={} disagrees with world.yaml has_dones={}",
            shown(),
            hdr.has_dones,
            manifest.has_dones
        )));
    }
    Ok(())
}

fn check_discrete_val(ep_id: &str, step: usize, a: u32, max_a: usize, errors: &mut Vec<String>) {
    if (a as usize) >= max_a && errors.len() < MAX_REPORTED_ACTION_ERRORS {
        errors.push(format!("episode `{ep_id}` step {step}: discrete action {a} out of range [0, {max_a})"));
    }
}

fn check_continuous_val(
    ep_id: &str,
    step: usize,
    d: usize,
    v: f32,
    lo: f32,
    hi: f32,
    errors: &mut Vec<String>,
) {
    if (!v.is_finite() || v < lo || v > hi) && errors.len() < MAX_REPORTED_ACTION_ERRORS {
        errors.push(format!(
            "episode `{ep_id}` step {step} dim {d}: continuous action {v} outside [{lo}, {hi}]"
        ));
    }
}

fn validate_recorded_actions(
    ep_id: &str,
    space: &ActionSpace,
    raw_actions: &[u8],
    num_transitions: usize,
    action_errors: &mut Vec<String>,
) {
    let u32_at = |off: usize| u32::from_le_bytes(raw_actions[off..off + 4].try_into().expect("4 bytes"));
    match space {
        ActionSpace::Discrete { names } => {
            for t in 0..num_transitions {
                check_discrete_val(ep_id, t, u32_at(t * 4), names.len(), action_errors);
            }
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            for t in 0..num_transitions {
                for d in 0..*dim {
                    let v = f32::from_bits(u32_at((t * *dim + d) * 4));
                    check_continuous_val(ep_id, t, d, v, low[d], high[d], action_errors);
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
    let bad = |msg: String| fmt_map(DataError::Format(msg));
    let ensure_fmt = |ok: bool, msg: &dyn Fn() -> String| if ok { Ok(()) } else { Err(bad(msg())) };
    let ovf_u64 = |v: Option<u64>, msg: &str| v.ok_or_else(|| bad(msg.into()));
    let ovf_usize = |v: Option<usize>, msg: &str| v.ok_or_else(|| bad(msg.into()));

    let file_len = file.metadata().map_err(io_map)?.len();
    ensure_fmt(file_len >= FEP_HEADER_SIZE as u64, &|| {
        format!("truncated .fep header: {file_len} bytes (need {FEP_HEADER_SIZE})")
    })?;
    let mut hdr_buf = [0u8; FEP_HEADER_SIZE];
    read_exact_at(file, 0, &mut hdr_buf, &io_map)?;
    let hdr = FepHeader::from_bytes(&hdr_buf).map_err(fmt_map)?;
    validate_shard_header(&hdr, manifest, path).map_err(fmt_map)?;

    let idx_bytes_u64 = ovf_u64(
        (hdr.episode_count as u64).checked_mul(FEP_INDEX_ENTRY_SIZE as u64),
        "episode index size overflow",
    )?;
    let expected_end = ovf_u64(hdr.index_offset.checked_add(idx_bytes_u64), "shard end offset overflow")?;
    ensure_fmt(file_len >= expected_end, &|| {
        format!("truncated .fep shard: file has {file_len} bytes, index requires {expected_end}")
    })?;
    ensure_fmt(file_len == expected_end, &|| {
        format!("corrupt .fep shard: file has {file_len} bytes, expected exact end {expected_end}")
    })?;
    let idx_bytes = ovf_usize(
        usize::try_from(idx_bytes_u64).ok().filter(|&n| n <= MAX_FEP_INDEX_BYTES),
        "episode index exceeds inspection limit",
    )?;
    let mut idx_raw = vec![0u8; idx_bytes];
    read_exact_at(file, hdr.index_offset, &mut idx_raw, &io_map)?;

    let mut index = Vec::with_capacity(hdr.episode_count as usize);
    let mut prev_end = FEP_HEADER_SIZE as u64;
    for i in 0..hdr.episode_count as usize {
        let pos = i * FEP_INDEX_ENTRY_SIZE;
        let entry =
            EpisodeIndexEntry::from_bytes(&idx_raw[pos..pos + FEP_INDEX_ENTRY_SIZE]).map_err(fmt_map)?;
        let end = entry
            .offset
            .checked_add(entry.length)
            .ok_or_else(|| bad(format!("episode {i} offset/length overflow")))?;
        ensure_fmt(entry.offset % 8 == 0 && entry.length >= 16 && entry.length % 8 == 0, &|| {
            format!("episode {i} block [{}..{end}) is unaligned or shorter than 16 bytes", entry.offset)
        })?;
        ensure_fmt(entry.offset >= prev_end && end <= hdr.index_offset, &|| {
            format!(
                "episode {i} block [{}..{end}) overlaps prior data or lies outside payload [{prev_end}..{})",
                entry.offset, hdr.index_offset
            )
        })?;
        prev_end = end;
        ensure_fmt(entry.num_frames >= 2, &|| {
            format!("episode {i} has {} frames (need >= 2)", entry.num_frames)
        })?;
        ensure_fmt(entry.width > 0 && entry.height > 0, &|| format!("episode {i} has zero resolution"))?;
        index.push(entry);
    }

    for (i, entry) in index.into_iter().enumerate() {
        let mut prefix = [0u8; 16];
        read_exact_at(file, entry.offset, &mut prefix, &io_map)?;
        let [num_frames, num_transitions, id_len, meta_len] =
            [0, 4, 8, 12].map(|o| read_u32_le(&prefix, o).map(|v| v as usize).map_err(fmt_map));
        let (num_frames, num_transitions, id_len, meta_len) =
            (num_frames?, num_transitions?, id_len?, meta_len?);
        ensure_fmt(
            num_frames == entry.num_frames as usize && num_frames >= 2 && num_transitions == num_frames - 1,
            &|| {
                format!(
                    "episode {i} frame/transition mismatch: num_frames={num_frames}, transitions={num_transitions}, index={}",
                    entry.num_frames
                )
            },
        )?;
        ensure_fmt(id_len <= MAX_EPISODE_ID_BYTES, &|| {
            format!("episode {i} id length {id_len} exceeds inspection limit")
        })?;
        let id_end = ovf_usize(16usize.checked_add(id_len), "episode id length overflow")?;
        let meta_end = ovf_usize(id_end.checked_add(meta_len), "episode meta length overflow")?;
        ensure_fmt(meta_end as u64 <= entry.length, &|| format!("episode {i} id/meta truncated"))?;
        let mut id_bytes = vec![0u8; id_len];
        file.read_exact(&mut id_bytes).map_err(io_map)?;
        let id =
            String::from_utf8(id_bytes).map_err(|_| bad(format!("episode {i} id is not valid UTF-8")))?;

        // Seek past meta + frame offsets/lengths to inspect only the compact action transition vector.
        let frame_offsets_pos = align_up(meta_end, 4).map_err(fmt_map)?;
        let offsets_and_lens = ovf_usize(num_frames.checked_mul(12), "episode frame table overflow")?;
        let actions_pos =
            ovf_usize(frame_offsets_pos.checked_add(offsets_and_lens), "episode actions offset overflow")?;
        let stride = if hdr.continuous_actions {
            ovf_usize((hdr.action_dim as usize).checked_mul(4), "action byte size overflow")?
        } else {
            4
        };
        let action_bytes = ovf_usize(num_transitions.checked_mul(stride), "action byte size overflow")?;
        let actions_end = ovf_usize(actions_pos.checked_add(action_bytes), "actions end overflow")?;
        ensure_fmt(actions_end as u64 <= entry.length, &|| format!("episode {i} actions truncated"))?;
        if action_bytes <= MAX_ACTION_CHUNK_BYTES {
            let seek_to = ovf_u64(entry.offset.checked_add(actions_pos as u64), "actions seek overflow")?;
            let mut raw_actions = vec![0u8; action_bytes];
            read_exact_at(file, seek_to, &mut raw_actions, &io_map)?;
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
    let frame_paths = sorted_dir_paths(&frames_dir, is_image_path)?;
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
    let mut steps_file =
        open_regular(policy, &steps_path, format_args!("episode `{id}` missing steps.jsonl"))?;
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
                check_discrete_val(&id, idx, a, names.len(), action_errors);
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
                    check_continuous_val(&id, idx, d, v, low[d], high[d], action_errors);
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
                let mut file = open_regular(
                    policy,
                    &full,
                    format_args!("packed split entry `{raw}` is not a regular .fep file"),
                )?;
                inspect_fep_shard_file(&mut file, &full, manifest, &mut episodes, &mut action_errors)?;
            }
            WorldStorage::Frames => {
                let dir = policy.check_existing_inside(&full)?;
                if !dir.is_dir() {
                    return Err(path_not_found(&full));
                }
                if dir.join("frames").is_dir() && dir.join("steps.jsonl").is_file() {
                    inspect_frames_episode(policy, &dir, manifest, &mut episodes, &mut action_errors)?;
                } else {
                    for ep_dir in sorted_dir_paths(&dir, Path::is_dir)? {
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
            path_not_found(dataset_path)
        } else {
            io_error(format!("cannot stat {}: {e}", folo_api::json::path(dataset_path)))
        }
    })?;

    let (root, manifest_path) = if md.is_file() {
        let canon = policy.check_existing_inside(dataset_path)?;
        let parent = canon.parent().unwrap_or(Path::new(".")).to_path_buf();
        (policy.check_existing_inside(&parent)?, canon)
    } else if md.is_dir() {
        let canon_root = policy.check_existing_inside(dataset_path)?;
        let mut found = None;
        for name in [WORLD_MANIFEST_FILE, "world.yml"] {
            let candidate = canon_root.join(name);
            policy.check_path_if_present(&candidate)?;
            if found.is_none() && candidate.is_file() {
                found = Some(candidate);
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
        return Err(path_not_found(dataset_path));
    };

    if std::fs::symlink_metadata(root.join(folo_data::unfinished::MARKER)).is_ok() {
        return Err(map_world_data_err(&root, DataError::Unfinished(root.clone())));
    }

    let mut manifest_file = open_regular(policy, &manifest_path, "world manifest is not a regular file")?;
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
