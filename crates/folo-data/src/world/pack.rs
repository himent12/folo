//! Packing world datasets: loose `frames` -> `.fep` shard conversion (`pack_frames_to_fep`) and deterministic
//! ustar tar streaming (`pack_world`, `packed_world_len`).

use crate::dataset::Split;
use crate::error::{DataError, Result};
use crate::world::boxes::{
    load_world_boxes_from_path, resolve_contained_sidecar, save_world_boxes, world_boxes_path,
};
use crate::world::dataset::{LoadedWorldDataset, WorldDataset, open_world};
use crate::world::manifest::{FrameCodec, WORLD_MANIFEST_FILE, WorldManifest, WorldSplits, WorldStorage};
use crate::world::shard::{FepHeader, ShardRoller};
use std::io::{Read, Write};
use std::path::Path;

const BLOCK: u64 = 512;
const END: [u8; 1024] = [0; 1024];
const MTIME: u64 = 0;

/// Converts a world dataset (typically loose `frames` layout, or re-encoding an existing `packed` dataset)
/// into `.fep` binary shards under `out_dir`, protected by [`crate::unfinished::claim`].
pub fn pack_frames_to_fep(
    src_path: &Path,
    out_dir: &Path,
    codec: FrameCodec,
    jpeg_quality: u8,
    max_shard_bytes: Option<u64>,
) -> Result<WorldManifest> {
    let ds = open_world(src_path)?;
    if ds.train.is_empty() && ds.val.is_empty() && ds.test.is_empty() {
        return Err(DataError::Config("cannot pack an empty world dataset".into()));
    }
    let mut split_sidecars = Vec::new();
    for split in Split::ALL {
        let src = ds.split(split);
        if src.is_empty() {
            continue;
        }
        let sidecar_path = world_boxes_path(&ds.root, split.as_str())?;
        if let Some((canon_path, meta)) = resolve_contained_sidecar(&ds.root, &sidecar_path)? {
            if !meta.is_file() {
                return Err(DataError::Config(format!(
                    "expected box sidecar {} to be a regular file",
                    crate::paths::shown(&sidecar_path)
                )));
            }
            split_sidecars.push((split, load_world_boxes_from_path(&canon_path)?));
        }
    }
    let claim = crate::unfinished::claim(out_dir)?;
    let shards_dir = claim.dir().join("shards");
    std::fs::create_dir_all(&shards_dir).map_err(|e| DataError::io(&shards_dir, e))?;

    let max_bytes = max_shard_bytes.unwrap_or(256 * 1024 * 1024).max(1);
    let hdr = FepHeader::for_dataset(
        &ds.manifest.action_space,
        codec,
        ds.manifest.resolution,
        ds.manifest.fps,
        ds.manifest.has_rewards,
        ds.manifest.has_dones,
    );
    let mut splits = WorldSplits::default();

    for split in Split::ALL {
        let src = ds.split(split);
        if src.is_empty() {
            continue;
        }
        let mut roller = ShardRoller::new(claim.dir(), split.as_str(), hdr, max_bytes);
        for ep in 0..src.len() {
            roller.write_dataset_episode(src, ep, jpeg_quality)?;
        }
        splits.paths_mut(split).extend(roller.finish()?);
    }
    for (split, sidecar) in &split_sidecars {
        save_world_boxes(claim.dir(), split.as_str(), sidecar)?;
    }

    let mut manifest = ds.manifest.clone();
    manifest.storage = WorldStorage::Packed;
    manifest.codec = codec;
    manifest.splits = splits;
    manifest.write_to(&claim.dir().join(WORLD_MANIFEST_FILE))?;
    claim.finish()?;
    Ok(manifest)
}

enum TarContent<'a> {
    File(&'a Path, u64),
    SidecarFile(&'a Path, u64),
    Bytes(&'a [u8]),
}

impl TarContent<'_> {
    fn len(&self) -> u64 {
        match self {
            TarContent::File(_, len) | TarContent::SidecarFile(_, len) => *len,
            TarContent::Bytes(b) => b.len() as u64,
        }
    }
}

#[inline]
fn padded(len: u64) -> u64 {
    len.div_ceil(BLOCK) * BLOCK
}

fn push_file(
    entries: &mut Vec<(String, std::path::PathBuf, u64, bool)>,
    rel: String,
    path: &Path,
) -> Result<()> {
    crate::guard::check(path).map_err(|e| DataError::io(path, e))?;
    let len = std::fs::metadata(path).map_err(|e| DataError::io(path, e))?.len();
    entries.push((rel, path.to_path_buf(), len, false));
    Ok(())
}

fn copy_exact_len<W: Write + ?Sized>(file: &Path, len: u64, out: &mut W) -> Result<()> {
    let f = std::fs::File::open(file).map_err(|e| DataError::io(file, e))?;
    let copied = std::io::copy(&mut f.take(len), out).map_err(|e| DataError::io(file, e))?;
    if copied != len {
        let msg = format!("file shrank from {len} to {copied} bytes while packing");
        return Err(DataError::io(file, std::io::Error::new(std::io::ErrorKind::UnexpectedEof, msg)));
    }
    Ok(())
}

fn visit_world(ds: &LoadedWorldDataset, mut f: impl FnMut(&str, TarContent<'_>) -> Result<()>) -> Result<()> {
    if ds.train.is_empty() && ds.val.is_empty() && ds.test.is_empty() {
        return Err(DataError::Config(format!(
            "nothing to pack: {} has no episodes",
            crate::paths::shown(&ds.root)
        )));
    }
    let mut canonical_splits = WorldSplits::default();
    let mut entries = Vec::new();
    for split in Split::ALL {
        let s = ds.split(split);
        match ds.manifest.storage {
            WorldStorage::Packed => {
                for (i, shard_path) in s.shard_paths().iter().enumerate() {
                    let rel = format!("shards/{split}-{i:04}.fep");
                    canonical_splits.paths_mut(split).push(rel.clone());
                    push_file(&mut entries, rel, shard_path)?;
                }
            }
            WorldStorage::Frames => {
                if s.is_empty() {
                    continue;
                }
                canonical_splits.paths_mut(split).push(format!("episodes/{split}"));
                for ep in s.frame_episodes() {
                    let base = format!("episodes/{split}/{}", ep.id);
                    for frame_path in &ep.frame_paths {
                        let fname = frame_path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .ok_or_else(|| DataError::Format("non-UTF-8 frame filename".into()))?;
                        push_file(&mut entries, format!("{base}/frames/{fname}"), frame_path)?;
                    }
                    push_file(&mut entries, format!("{base}/steps.jsonl"), &ep.steps_path)?;
                    if let Some(meta_path) = &ep.meta_path {
                        push_file(&mut entries, format!("{base}/meta.json"), meta_path)?;
                    }
                }
            }
        }
    }
    for split in Split::ALL {
        if ds.split(split).is_empty() {
            continue;
        }
        let name = format!("{split}_boxes.json");
        let path = ds.root.join(&name);
        if let Some((_, meta)) = resolve_contained_sidecar(&ds.root, &path)?
            && meta.is_file()
        {
            entries.push((name, path, meta.len(), true));
        }
    }
    let mut out_manifest = ds.manifest.clone();
    out_manifest.splits = canonical_splits;
    let yaml = out_manifest.to_yaml_string()?;
    f(WORLD_MANIFEST_FILE, TarContent::Bytes(yaml.as_bytes()))?;
    for (name, path, len, is_sidecar) in &entries {
        let content =
            if *is_sidecar { TarContent::SidecarFile(path, *len) } else { TarContent::File(path, *len) };
        f(name, content)?;
    }
    Ok(())
}

/// Streams a deterministic ustar tar archive of `ds` into `out` and returns exact bytes written.
pub fn pack_world<W: Write + ?Sized>(ds: &LoadedWorldDataset, out: &mut W) -> Result<u64> {
    let mut written = 0u64;
    visit_world(ds, |name, content| {
        let mut header = tar::Header::new_ustar();
        header.set_path(name).map_err(|e| DataError::io(name, e))?;
        header.set_size(content.len());
        header.set_mode(0o644);
        header.set_mtime(MTIME);
        header.set_uid(0);
        header.set_gid(0);
        header.set_entry_type(tar::EntryType::Regular);
        header.set_cksum();
        out.write_all(header.as_bytes()).map_err(|e| DataError::io(name, e))?;
        match content {
            TarContent::File(file, len) => {
                crate::guard::check(file).map_err(|e| DataError::io(file, e))?;
                copy_exact_len(file, len, out)?;
            }
            TarContent::SidecarFile(file, len) => {
                let (canon, meta) = resolve_contained_sidecar(&ds.root, file)?.ok_or_else(|| {
                    DataError::io(
                        file,
                        std::io::Error::new(
                            std::io::ErrorKind::NotFound,
                            "box sidecar disappeared while packing",
                        ),
                    )
                })?;
                if !meta.is_file() {
                    return Err(DataError::Config(format!(
                        "expected box sidecar {} to be a regular file",
                        crate::paths::shown(file)
                    )));
                }
                copy_exact_len(&canon, len, out)?;
            }
            TarContent::Bytes(bytes) => out.write_all(bytes).map_err(|e| DataError::io(name, e))?,
        }
        let padding = padded(content.len()) - content.len();
        out.write_all(&END[..padding as usize]).map_err(|e| DataError::io(name, e))?;
        written += BLOCK + padded(content.len());
        Ok(())
    })?;
    out.write_all(&END).map_err(|e| DataError::io("end of world archive", e))?;
    Ok(written + END.len() as u64)
}

/// Returns the exact byte length of [`pack_world`]'s tar stream without reading shard/frame payloads.
pub fn packed_world_len(ds: &LoadedWorldDataset) -> Result<u64> {
    let mut len = 0u64;
    visit_world(ds, |_, content| {
        len += BLOCK + padded(content.len());
        Ok(())
    })?;
    Ok(len + END.len() as u64)
}
