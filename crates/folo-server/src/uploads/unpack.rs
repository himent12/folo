//! Streaming tar archive extraction, path validation, case-folding collision detection, and partial-file cleanup.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use crate::error::{Error, Result};

use super::pipe::{Pipe, PipeReader};
use super::{invalid, io_error, truncated};

fn unreadable(e: std::io::Error) -> Error {
    invalid(format!("not a readable tar archive: {e}"))
}

fn bad_rel(p: &Path) -> Error {
    invalid(format!("{}: only relative paths inside the dataset folder are accepted", p.display()))
}

pub(super) fn unpack(pipe: &Arc<Pipe>, root: &Path) -> Result<()> {
    let mut archive = tar::Archive::new(PipeReader(pipe.clone()));
    let mut buf = vec![0u8; 64 * 1024];
    let mut files: HashMap<String, String> = HashMap::new();
    for entry in archive.entries().map_err(unreadable)? {
        let mut entry = entry.map_err(unreadable)?;
        let kind = entry.header().entry_type();
        if kind.is_pax_global_extensions() {
            continue;
        }
        let rel = entry_path(&entry)?;
        let path = root.join(&rel);
        if !path.starts_with(root) {
            return Err(bad_rel(&rel));
        }
        if let Some(clash) = file_folder_clash(root, &rel, kind.is_dir()) {
            return Err(invalid(format!(
                "{clash} is both a file and a folder in the archive; rename one and pack again"
            )));
        }
        if kind.is_dir() {
            std::fs::create_dir_all(&path).map_err(|e| io_error("creating", &path, e))?;
        } else if kind.is_file() || kind.is_contiguous() {
            if rel.as_os_str().is_empty() {
                return Err(invalid("a file entry without a name"));
            }
            let name = folo_api::json::path(&rel);
            if let Some(other) = files.insert(folded(&rel), name.clone())
                && other != name
            {
                return Err(invalid(format!(
                    "{other} and {name} differ only by letter case or a trailing dot or space, so one would \
                     overwrite the other on Windows; rename one (and the labels that refer to it) and pack again"
                )));
            }
            pipe.reading(&name);
            write_entry(&mut entry, &path, &name, &mut buf)?;
            pipe.read();
        } else {
            let what = if kind.is_symlink() {
                "a symbolic link"
            } else if kind.is_hard_link() {
                "a hard link"
            } else {
                "a special file (device, FIFO, sparse file)"
            };
            return Err(invalid(format!("{} is {what}; only files and folders are accepted", rel.display())));
        }
    }
    pipe.end();
    std::io::copy(&mut archive.into_inner(), &mut std::io::sink()).map_err(unreadable)?;
    Ok(())
}

pub(super) fn entry_path(entry: &tar::Entry<impl Read>) -> Result<PathBuf> {
    let raw = entry.path().map_err(|e| invalid(format!("an entry's name is not a path: {e}")))?;
    let mut parts = Vec::new();
    for c in raw.components() {
        match c {
            Component::CurDir => {}
            Component::Normal(n) => {
                let s = n.to_string_lossy();
                if s.contains([':', '\0']) || s.starts_with('\\') || s.split('\\').any(|seg| seg == "..") {
                    return Err(bad_rel(&raw));
                }
                parts.push(n.to_os_string());
            }
            _ => return Err(bad_rel(&raw)),
        }
    }
    #[cfg(windows)]
    for (i, n) in parts.iter().enumerate() {
        if let Some(why) = windows_unsafe_component(&n.to_string_lossy(), i + 1 < parts.len()) {
            return Err(invalid(format!("{}: {why}; rename it and pack again", raw.display())));
        }
    }
    Ok(parts.into_iter().collect())
}

#[cfg(windows)]
fn windows_unsafe_component(name: &str, is_parent: bool) -> Option<&'static str> {
    if name.bytes().any(|b| b < 0x20 || matches!(b, b'<' | b'>' | b'"' | b'|' | b'?' | b'*')) {
        return Some("contains characters Windows forbids in file names");
    }
    let trimmed = name.trim_end_matches(['.', ' ']);
    if trimmed.is_empty() {
        return Some("is empty on Windows (only dots or spaces)");
    }
    if trimmed.eq_ignore_ascii_case("nul") {
        return Some("uses the reserved Windows device name NUL");
    }
    if is_parent && trimmed != name && !name.strip_suffix('.').is_some_and(|s| s == trimmed) {
        return Some(
            "has a folder name ending in spaces or multiple dots that Windows cannot open files under",
        );
    }
    None
}

fn file_folder_clash(root: &Path, rel: &Path, dir: bool) -> Option<String> {
    let mut at = root.to_path_buf();
    let parts: Vec<_> = rel.components().collect();
    for (i, c) in parts.iter().enumerate() {
        at.push(c);
        let Ok(meta) = std::fs::symlink_metadata(&at) else { return None };
        if (i + 1 < parts.len() || dir) != meta.is_dir() {
            return Some(folo_api::json::path(parts[..=i].iter().collect::<PathBuf>()));
        }
    }
    None
}

fn folded(rel: &Path) -> String {
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy().trim_end_matches(['.', ' ']).to_lowercase())
        .collect::<Vec<_>>()
        .join("/")
}

pub(super) fn write_entry(
    entry: &mut tar::Entry<impl Read>,
    path: &Path,
    name: &str,
    buf: &mut [u8],
) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| io_error("creating", dir, e))?;
    }
    let res = (|| -> Result<()> {
        let mut file = std::fs::File::create(path).map_err(|e| io_error("creating", path, e))?;
        let mut left = entry.size();
        while left > 0 {
            let n = entry.read(buf).map_err(unreadable)?;
            if n == 0 {
                return Err(truncated(format!("the stream ends inside {name}")));
            }
            file.write_all(&buf[..n]).map_err(|e| io_error("writing", path, e))?;
            left = left.saturating_sub(n as u64);
        }
        Ok(())
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(path);
    }
    res
}
