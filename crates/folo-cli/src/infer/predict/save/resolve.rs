//! Filesystem path resolution, symlink projection, and missing-path alias tracking for `--save`.

use std::collections::HashMap;
#[cfg(any(target_os = "macos", test))]
use std::ffi::OsStr;
use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Component, Path, PathBuf};

pub(super) fn redirected(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
        meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
    }
    #[cfg(not(windows))]
    {
        meta.is_symlink()
    }
}

// A one-component relative path has an empty parent, which is not a valid
// argument to canonicalize. It denotes the current directory.
pub(super) fn parent_dir(path: &Path) -> &Path {
    path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

/// Walk `tail` from `start` (already canonical if non-empty), canonicalizing each
/// existing directory component and recording peak missing directories popped by `..`.
/// When `skip_last_normal` is true, a trailing normal component is attached without
/// canonicalizing it so callers can inspect the directory entry itself.
pub(super) fn walk_components(
    mut resolved: PathBuf,
    tail: &Path,
    skip_last_normal: bool,
) -> io::Result<(PathBuf, Vec<PathBuf>)> {
    let mut comps: Vec<Component<'_>> = tail.components().collect();
    let final_name = if skip_last_normal && matches!(comps.last(), Some(Component::Normal(_))) {
        match comps.pop() {
            Some(Component::Normal(name)) => Some(name),
            _ => None,
        }
    } else {
        None
    };
    let mut missing_depth = 0usize;
    let mut just_pushed = false;
    let mut barriers = Vec::new();
    for c in comps {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if missing_depth > 0 {
                    if just_pushed {
                        barriers.push(resolved.clone());
                    }
                    missing_depth -= 1;
                }
                just_pushed = false;
                resolved.pop();
            }
            Component::Normal(name) => {
                resolved.push(name);
                if missing_depth > 0 {
                    missing_depth += 1;
                    just_pushed = true;
                } else {
                    match fs::symlink_metadata(&resolved) {
                        Ok(_) => {
                            resolved = fs::canonicalize(&resolved)?;
                            just_pushed = false;
                        }
                        Err(e) if e.kind() == ErrorKind::NotFound => {
                            // A missing first component has no existing name above it
                            // to resolve the drive. Match a junction to the same root.
                            #[cfg(windows)]
                            if let Some(root) =
                                resolved.parent().filter(|p| p.parent().is_none() && p.has_root())
                            {
                                resolved = fs::canonicalize(root)?.join(name);
                            }
                            missing_depth = 1;
                            just_pushed = true;
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
            _ => {
                resolved.push(c.as_os_str());
                just_pushed = false;
            }
        }
    }
    #[cfg(windows)]
    if missing_depth == 0 && resolved.parent().is_none() && resolved.has_root() {
        resolved = fs::canonicalize(&resolved)?;
    }
    if let Some(name) = final_name {
        resolved.push(name);
    }
    Ok((resolved, barriers))
}

/// Resolve an existing parent, or its existing prefix with the missing suffix attached,
/// also returning any missing directories crossed by `..` that `create_dir_all` would create.
pub(super) fn resolve_dir_with_barriers(dir: &Path) -> io::Result<(PathBuf, Vec<PathBuf>)> {
    match fs::canonicalize(dir) {
        Ok(path) => return Ok((path, Vec::new())),
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    walk_components(PathBuf::new(), &std::path::absolute(dir)?, false)
}

#[cfg(all(windows, test))]
pub(super) fn resolve_dir(dir: &Path) -> io::Result<PathBuf> {
    Ok(resolve_dir_with_barriers(dir)?.0)
}

pub(super) fn missing_ancestors(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let mut missing = Vec::new();
    for ancestor in dir.ancestors() {
        match fs::symlink_metadata(ancestor) {
            Ok(_) => break,
            Err(e) if e.kind() == ErrorKind::NotFound => missing.push(ancestor.to_owned()),
            Err(e) => return Err(e),
        }
    }
    Ok(missing)
}

// Unicode simple case folding has only two non-ASCII code points that cross into ASCII.
#[cfg(any(target_os = "macos", test))]
fn fold_ascii_boundary(s: &str) -> std::borrow::Cow<'_, str> {
    if !s.contains(['\u{017F}', '\u{212A}']) {
        return std::borrow::Cow::Borrowed(s);
    }
    std::borrow::Cow::Owned(
        s.chars()
            .map(|c| match c {
                '\u{017F}' => 's',
                '\u{212A}' => 'k',
                other => other,
            })
            .collect(),
    )
}

// On macOS (APFS / HFS+), canonically equivalent NFC/NFD spellings resolve to the same entry.
// ASCII components cannot canonically normalize to non-ASCII; conservatively match pairs of
// non-ASCII components when their ASCII extensions (if any) agree.
#[cfg(any(target_os = "macos", test))]
pub(super) fn could_alias_unicode(a: &Path, b: &Path) -> bool {
    let ac: Vec<_> = a.components().collect();
    let bc: Vec<_> = b.components().collect();
    if ac.len() != bc.len() {
        return false;
    }
    let last = ac.len().saturating_sub(1);
    for (i, (ca, cb)) in ac.into_iter().zip(bc).enumerate() {
        if ca == cb {
            continue;
        }
        let (Component::Normal(sa), Component::Normal(sb)) = (ca, cb) else {
            return false;
        };
        let (Some(sa), Some(sb)) = (sa.to_str(), sb.to_str()) else {
            return false;
        };
        let fa = fold_ascii_boundary(sa);
        let fb = fold_ascii_boundary(sb);
        if fa.is_ascii() || fb.is_ascii() {
            if !fa.eq_ignore_ascii_case(&fb) {
                return false;
            }
        } else if i == last {
            let ext_a = Path::new(fa.as_ref()).extension().and_then(OsStr::to_str);
            let ext_b = Path::new(fb.as_ref()).extension().and_then(OsStr::to_str);
            match (ext_a, ext_b) {
                (Some(ea), Some(eb)) if ea.is_ascii() && eb.is_ascii() => {
                    if !ea.eq_ignore_ascii_case(eb) {
                        return false;
                    }
                }
                (Some(e), None) | (None, Some(e)) if e.is_ascii() => return false,
                _ => {}
            }
        }
    }
    true
}

pub(super) struct MissingSet<V> {
    exact: HashMap<String, V>,
    #[cfg(any(target_os = "macos", test))]
    non_ascii: Vec<(PathBuf, V)>,
}

impl<V> Default for MissingSet<V> {
    fn default() -> Self {
        Self {
            exact: HashMap::new(),
            #[cfg(any(target_os = "macos", test))]
            non_ascii: Vec::new(),
        }
    }
}

impl<V: Copy> MissingSet<V> {
    fn key(path: &Path) -> String {
        let lower = path.to_string_lossy().to_lowercase();
        #[cfg(any(target_os = "macos", test))]
        {
            fold_ascii_boundary(&lower).into_owned()
        }
        #[cfg(not(any(target_os = "macos", test)))]
        {
            lower
        }
    }

    pub(super) fn insert(&mut self, path: PathBuf, value: V) {
        let key = Self::key(&path);
        if self.exact.contains_key(&key) {
            return;
        }
        self.exact.insert(key, value);
        #[cfg(any(target_os = "macos", test))]
        if !path.as_os_str().is_ascii() {
            self.non_ascii.push((path, value));
        }
    }

    pub(super) fn get(&self, path: &Path) -> Option<V> {
        if let Some(&v) = self.exact.get(&Self::key(path)) {
            return Some(v);
        }
        #[cfg(any(target_os = "macos", test))]
        if !self.non_ascii.is_empty()
            && let Some((_, v)) = self.non_ascii.iter().find(|(p, _)| could_alias_unicode(p, path))
        {
            return Some(*v);
        }
        None
    }

    pub(super) fn contains(&self, path: &Path) -> bool {
        self.get(path).is_some()
    }
}

pub(super) fn missing_path_matches(a: &Path, b: &Path) -> bool {
    let exact = MissingSet::<()>::key(a) == MissingSet::<()>::key(b);
    #[cfg(any(target_os = "macos", test))]
    {
        exact || could_alias_unicode(a, b)
    }
    #[cfg(not(any(target_os = "macos", test)))]
    {
        exact
    }
}

#[cfg(windows)]
pub(super) fn link_key(path: &Path) -> io::Result<PathBuf> {
    use std::os::windows::{ffi::OsStringExt, fs::OpenOptionsExt, io::AsRawHandle};
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, GetFinalPathNameByHandleW,
    };

    // Ask Windows for the stored name, including case and long-name expansion, of
    // the link itself. This also opens directory junctions without traversing them.
    let file = fs::OpenOptions::new()
        .access_mode(0)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)?;
    let mut name = vec![0u16; 512];
    loop {
        // SAFETY: file outlives the call and name holds the indicated number of writable UTF-16 units.
        let n = unsafe {
            GetFinalPathNameByHandleW(file.as_raw_handle(), name.as_mut_ptr(), name.len() as u32, 0)
        };
        if n == 0 {
            return Err(io::Error::last_os_error());
        }
        if (n as usize) < name.len() {
            return Ok(std::ffi::OsString::from_wide(&name[..n as usize]).into());
        }
        name.resize(n as usize + 1, 0);
    }
}

#[cfg(not(any(windows, unix)))]
pub(super) fn link_key(path: &Path) -> io::Result<PathBuf> {
    let name = path.file_name().ok_or(ErrorKind::InvalidInput)?;
    Ok(fs::canonicalize(parent_dir(path))?.join(name))
}
