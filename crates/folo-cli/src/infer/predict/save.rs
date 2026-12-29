//! Static image destinations. Plan all names before decoding, while skipped inputs are still available.

use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Component, Path, PathBuf};

use folo_api::json;
use folo_data::ImageFormat;

use crate::bench::{io_err, usage_err};
use crate::output::CliError;

#[derive(Debug)]
pub(super) struct Destination {
    path: PathBuf,
    format: ImageFormat,
    check: io::Result<Check>,
}

#[derive(Debug)]
enum Check {
    Ready,
    // A name that did not exist in a tree with possible aliases. Another annotation could
    // create it, e.g. through a filesystem-specific short name or Unicode normalization.
    Absent,
}

impl Destination {
    /// Report write errors only for frames that decoded successfully, in processing order.
    pub(super) fn output(&self) -> Result<(&Path, ImageFormat), CliError> {
        let fail = |e: &io::Error| io_err(format!("cannot write {}: {e}", json::path(&self.path)));
        if let Check::Absent = self.check.as_ref().map_err(fail)? {
            match fs::symlink_metadata(&self.path) {
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(fail(&e)),
                Ok(_) => {
                    return Err(fail(&io::Error::new(
                        ErrorKind::AlreadyExists,
                        "destination appeared after planning",
                    )));
                }
            }
        }
        Ok((&self.path, self.format))
    }
}

// Only ordinary components can establish that joining a name will stay below the
// inspected directory. All other spellings still work through the checked planner.
fn ordinary(name: &OsStr) -> bool {
    let Some(name) = name.to_str() else { return false };
    #[cfg(windows)]
    {
        let stem = name.split('.').next().unwrap().trim_end().as_bytes();
        if [b"CON", b"NUL", b"PRN", b"AUX"].iter().any(|s| stem.eq_ignore_ascii_case(*s))
            || (stem.len() == 4
                && stem[3].is_ascii_digit()
                && (stem[..3].eq_ignore_ascii_case(b"COM") || stem[..3].eq_ignore_ascii_case(b"LPT")))
        {
            return false;
        }
    }
    !name.ends_with(['.', ' ']) && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"._- ".contains(&b))
}

fn redirected(meta: &fs::Metadata) -> bool {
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

/// Check the original spelling before absolute() can fold '..' or Windows aliases.
fn empty_tree(dir: &Path) -> bool {
    fn ordinary_path(p: &Path) -> bool {
        p.components().all(|c| match c {
            Component::Normal(s) => ordinary(s),
            Component::RootDir | Component::CurDir => true,
            #[cfg(windows)]
            Component::Prefix(prefix) => {
                p.is_absolute() && matches!(prefix.kind(), std::path::Prefix::Disk(_))
            }
            _ => false,
        })
    }
    if !ordinary_path(dir) {
        return false;
    }
    let Ok(abs) = std::path::absolute(dir) else { return false };
    if !ordinary_path(&abs) {
        return false;
    }
    let mut prefix = PathBuf::new();
    for c in abs.components() {
        prefix.push(c.as_os_str());
        if !matches!(c, Component::Normal(_)) {
            continue;
        }
        match fs::symlink_metadata(&prefix) {
            Ok(meta) if meta.is_dir() && !redirected(&meta) => {}
            Err(e) if e.kind() == ErrorKind::NotFound => return true,
            _ => return false,
        }
    }
    fs::read_dir(&prefix).is_ok_and(|mut entries| entries.next().is_none())
}

// A one-component relative path has an empty parent, which is not a valid
// argument to canonicalize. It denotes the current directory.
fn parent_dir(path: &Path) -> &Path {
    path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

/// Resolve an existing parent, or its existing prefix with the missing suffix attached.
/// In particular, two linked folders can share a child that has yet to be created.
fn resolve_dir(dir: &Path) -> io::Result<PathBuf> {
    match fs::canonicalize(dir) {
        Ok(path) => return Ok(path),
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let mut resolved = PathBuf::new();
    for c in std::path::absolute(dir)?.components() {
        match c {
            Component::ParentDir => {
                resolved.pop();
            }
            Component::Normal(name) => {
                resolved.push(name);
                match fs::symlink_metadata(&resolved) {
                    Ok(_) => resolved = fs::canonicalize(&resolved)?,
                    Err(e) if e.kind() == ErrorKind::NotFound => {
                        // A missing first component has no existing name above it
                        // to resolve the drive. Match a junction to the same root.
                        #[cfg(windows)]
                        if let Some(root) = resolved.parent().filter(|p| p.parent().is_none() && p.has_root())
                        {
                            resolved = fs::canonicalize(root)?.join(name);
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
            _ => resolved.push(c.as_os_str()),
        }
    }
    Ok(resolved)
}

#[cfg(windows)]
fn link_key(path: &Path) -> io::Result<PathBuf> {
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
fn link_key(path: &Path) -> io::Result<PathBuf> {
    let name = path.file_name().ok_or(ErrorKind::InvalidInput)?;
    Ok(fs::canonicalize(parent_dir(path))?.join(name))
}

enum Reservation<'a> {
    Taken,
    Input(&'a Path),
    LinkTarget(&'a Path),
    DirectoryLink,
    Free(Check),
}

#[derive(Default)]
struct Checked<'a> {
    inputs: HashMap<PathBuf, &'a Path>,
    missing_targets: HashMap<String, &'a Path>,
    unknown: Option<&'a Path>,
    parents: HashMap<PathBuf, PathBuf>,
    #[cfg(unix)]
    unix: UnixEntries,
    used: HashSet<String>,
}

#[cfg(unix)]
#[derive(Default)]
struct UnixEntries {
    directories: HashMap<(u64, u64), PathBuf>,
    files: HashMap<(u64, u64), PathBuf>,
    hard_link_names: HashMap<PathBuf, HashMap<std::ffi::OsString, u64>>,
}

#[cfg(unix)]
impl UnixEntries {
    // A bind mount can give even a canonical directory two names. Anchor a
    // missing suffix at the nearest existing directory before reserving it.
    fn directory(&mut self, real: &Path) -> io::Result<PathBuf> {
        use std::os::unix::fs::MetadataExt;
        for ancestor in real.ancestors() {
            match fs::metadata(ancestor) {
                Ok(meta) => {
                    let root = self
                        .directories
                        .entry((meta.dev(), meta.ino()))
                        .or_insert_with(|| ancestor.to_owned());
                    return Ok(root.join(real.strip_prefix(ancestor).unwrap()));
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        Err(ErrorKind::NotFound.into())
    }

    // realpath can retain the requested spelling on a case-insensitive volume.
    // A single-link inode identifies one entry. For hard links, rename replaces
    // just one name, so use its stored spelling in the resolved parent instead.
    fn file(&mut self, entry: PathBuf, meta: &fs::Metadata) -> io::Result<PathBuf> {
        use std::collections::hash_map::Entry;
        use std::os::unix::fs::{DirEntryExt, MetadataExt};
        if meta.nlink() == 1 {
            return Ok(self.files.entry((meta.dev(), meta.ino())).or_insert(entry).clone());
        }
        let (Some(parent), Some(name)) = (entry.parent(), entry.file_name()) else {
            return Ok(entry);
        };
        // Scan at most once per directory with hard links, even for a whole
        // dataset made by linking images. Never guess between two stored names.
        let names = match self.hard_link_names.entry(parent.to_owned()) {
            Entry::Occupied(names) => names.into_mut(),
            Entry::Vacant(slot) => slot.insert(
                fs::read_dir(parent)?
                    .map(|item| item.map(|e| (e.file_name(), e.ino())))
                    .collect::<io::Result<_>>()?,
            ),
        };
        if names.contains_key(name) {
            return Ok(entry);
        }
        let mut matches = names.iter().filter(|(_, ino)| **ino == meta.ino());
        match (matches.next(), matches.next()) {
            (Some((stored, _)), None) => Ok(parent.join(stored)),
            _ => Err(io::Error::other("cannot identify the directory entry")),
        }
    }
}

impl<'a> Checked<'a> {
    fn new(images: &'a [(PathBuf, PathBuf)]) -> Self {
        let mut checked = Self::default();
        let mut ancestors = HashSet::new();
        for (src, _) in images {
            // Replacing a directory link loses access to all the inputs below it.
            // Check each distinct ancestor only once, including explicit sources.
            for dir in src.ancestors().skip(1) {
                if !ancestors.insert(dir) {
                    break;
                }
                if dir.file_name().is_some() {
                    match fs::symlink_metadata(dir) {
                        Ok(meta) if redirected(&meta) => {
                            let key = checked.existing(dir);
                            checked.protect(key, src);
                        }
                        Err(_) => {
                            checked.unknown.get_or_insert(src);
                        }
                        _ => {}
                    }
                }
            }
            // Protect resolved targets as before. A dangling final link still
            // has a directory entry that the atomic rename would replace.
            let target = fs::canonicalize(src);
            let missing = target.as_ref().is_err_and(|e| e.kind() == ErrorKind::NotFound);
            #[cfg(unix)]
            let key = checked.existing(target.as_deref().unwrap_or(src));
            #[cfg(not(unix))]
            let key = target.or_else(|_| link_key(src));
            checked.protect(key, src);
            if missing && checked.protect_missing_target(src).is_err() {
                checked.unknown.get_or_insert(src);
            }
        }
        checked
    }

    fn protect(&mut self, key: io::Result<PathBuf>, src: &'a Path) {
        match key {
            Ok(key) => {
                self.inputs.entry(key).or_insert(src);
            }
            Err(_) => {
                self.unknown.get_or_insert(src);
            }
        }
    }

    // A save must not turn a failed decode into a prediction of an earlier
    // annotation. Resolve relative link targets from their own parent.
    fn protect_missing_target(&mut self, src: &'a Path) -> io::Result<()> {
        let mut path = src.to_owned();
        let mut seen = HashSet::new();
        loop {
            let target = fs::read_link(&path)?;
            // Resolve the containing directory before joining a relative target:
            // folding ".." against the spelling of a junction can pick a different parent.
            let raw = fs::canonicalize(parent_dir(&path))?.join(target);
            // A missing directory before '..' can hide an existing target until
            // another annotation creates its parent. Use the same projection as saves.
            path = self.entry(&raw)?;
            match fs::symlink_metadata(&path) {
                Ok(meta) if redirected(&meta) => {
                    let entry = self.existing(&path)?;
                    if !seen.insert(entry.clone()) {
                        return Ok(());
                    }
                    self.inputs.entry(entry).or_insert(src);
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {
                    self.missing_targets.entry(path.to_string_lossy().to_lowercase()).or_insert(src);
                    return Ok(());
                }
                Err(e) => return Err(e),
                Ok(_) if raw.components().any(|c| c == Component::ParentDir) => {
                    let entry = self.existing(&path)?;
                    self.inputs.entry(entry).or_insert(src);
                    return Ok(());
                }
                Ok(_) => return Err(io::Error::other("input link target changed")),
            }
        }
    }

    fn entry(&mut self, dst: &Path) -> io::Result<PathBuf> {
        let Some(name) = dst.file_name() else {
            // An existing output link can even resolve to the filesystem root.
            return Ok(dst.to_owned());
        };
        let parent = parent_dir(dst);
        if let Some(real) = self.parents.get(parent) {
            return Ok(real.join(name));
        }
        let real = resolve_dir(parent)?;
        #[cfg(unix)]
        let real = self.unix.directory(&real)?;
        let entry = real.join(name);
        self.parents.insert(parent.to_owned(), real);
        Ok(entry)
    }

    #[cfg(unix)]
    fn existing(&mut self, path: &Path) -> io::Result<PathBuf> {
        let entry = self.entry(path)?;
        self.unix.file(entry, &fs::symlink_metadata(path)?)
    }

    #[cfg(not(unix))]
    fn existing(&self, path: &Path) -> io::Result<PathBuf> {
        link_key(path)
    }

    fn reserve(&mut self, dst: &Path) -> io::Result<Reservation<'a>> {
        let entry = self.entry(dst)?;
        // Inspect the spelling used for the write. A missing component before '..'
        // can also become traversable when ensure_parent creates it.
        let (lookup, metadata) = match fs::symlink_metadata(dst) {
            Ok(meta) => (dst, Some(meta)),
            Err(e) if e.kind() == ErrorKind::NotFound => {
                let meta = if dst.components().any(|c| c == Component::ParentDir) {
                    match fs::symlink_metadata(&entry) {
                        Ok(meta) => Some(meta),
                        Err(e) if e.kind() == ErrorKind::NotFound => None,
                        Err(e) => return Err(e),
                    }
                } else {
                    None
                };
                (entry.as_path(), meta)
            }
            Err(e) => return Err(e),
        };
        // Resolve aliases of the entry being renamed separately from the final
        // link target, including Windows short names and case-folded Unix names.
        let actual = metadata.as_ref().map(|_| self.existing(lookup)).transpose()?;
        let entry = actual.as_deref().unwrap_or(&entry);
        let name = entry.to_string_lossy().to_lowercase();
        if metadata.is_none()
            && let Some(src) = self.missing_targets.get(&name)
        {
            return Ok(Reservation::LinkTarget(src));
        }
        if !self.used.insert(name) {
            return Ok(Reservation::Taken);
        }
        let Some(meta) = metadata else {
            return self.free(Check::Absent);
        };
        if let Some(src) = self.inputs.get(entry) {
            return Ok(Reservation::Input(src));
        }
        match fs::canonicalize(lookup) {
            Ok(path) => {
                // A directory link can be part of an indirect input path or
                // another annotation's saved path. Never rename a file over it.
                if redirected(&meta) && fs::metadata(&path)?.is_dir() {
                    return Ok(Reservation::DirectoryLink);
                }
                #[cfg(unix)]
                let path = self.existing(&path)?;
                if let Some(src) = self.inputs.get(&path) {
                    return Ok(Reservation::Input(src));
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        self.free(Check::Ready)
    }

    fn free(&self, check: Check) -> io::Result<Reservation<'a>> {
        if let Some(src) = self.unknown {
            return Err(io::Error::other(format!("cannot verify input {}", json::path(src))));
        }
        Ok(Reservation::Free(check))
    }
}

/// Plan the selected names in order, retaining all original inputs for overwrite checks.
pub(super) fn plan(
    dir: &Path,
    images: &[(PathBuf, PathBuf)],
    stride: usize,
    limit: usize,
    may_have_dangling_links: bool,
) -> Result<Vec<Destination>, CliError> {
    let selected = images.iter().step_by(stride).take(limit);
    let fresh = !may_have_dangling_links
        && empty_tree(dir)
        && selected
            .clone()
            .all(|(_, rel)| rel.components().all(|c| matches!(c, Component::Normal(s) if ordinary(s))));
    let mut checked = (!fresh).then(|| Checked::new(images));
    let mut used = HashSet::with_capacity(selected.len());
    let mut out = Vec::with_capacity(selected.len());
    for (path, rel) in selected {
        let (format, ext) = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) {
            (ImageFormat::Png, ".png")
        } else {
            (ImageFormat::Jpeg(92), ".jpg")
        };
        let base = dir.join(rel).with_extension("").into_os_string();
        for n in 1usize.. {
            let mut name = base.clone();
            if n > 1 {
                name.push(format!("_{n}"));
            }
            name.push(ext);
            let dst = PathBuf::from(name);
            // Preserve the historical case-insensitive numbering. Display text must never
            // determine the path passed to the filesystem.
            let key = dst.to_string_lossy().to_lowercase();
            if used.contains(&key) {
                continue;
            }
            let check = match checked.as_mut().map(|c| c.reserve(&dst)) {
                None => Ok(Check::Ready),
                Some(Ok(Reservation::Taken)) => continue,
                Some(Ok(Reservation::Input(src))) => {
                    return Err(usage_err(format!(
                        "--save would overwrite the input image {}",
                        json::path(src)
                    ))
                    .hint("pass a --save folder outside the source folders"));
                }
                Some(Ok(Reservation::LinkTarget(src))) => {
                    return Err(usage_err(format!(
                        "--save would make the input link {} read an annotation",
                        json::path(src)
                    ))
                    .hint("choose a --save folder outside the input link targets"));
                }
                Some(Ok(Reservation::DirectoryLink)) => {
                    return Err(usage_err(format!(
                        "--save would replace the directory link {}",
                        json::path(&dst)
                    ))
                    .hint("choose a different --save folder"));
                }
                Some(Ok(Reservation::Free(check))) => Ok(check),
                Some(Err(e)) => Err(e),
            };
            used.insert(key);
            out.push(Destination { path: dst, format, check });
            break;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_test_support::TestDir;

    fn test_root(t: &TestDir) -> PathBuf {
        // The test directory's own ancestors may be linked (e.g. /tmp on macOS).
        #[cfg(windows)]
        {
            PathBuf::from(json::path(t.canonicalize().unwrap()))
        }
        #[cfg(not(windows))]
        {
            t.canonicalize().unwrap()
        }
    }

    #[cfg(windows)]
    #[test]
    fn missing_child_of_drive_root_uses_the_canonical_prefix() {
        let t = TestDir::new("predict-save-drive-root");
        let root = test_root(&t);
        let drive = root.ancestors().last().unwrap();
        // Only look up the unique name at the volume root. Never create it there.
        let mut child = root.file_name().unwrap().to_os_string();
        child.push("-missing");
        let path = drive.join(&child);
        assert!(!path.try_exists().unwrap());
        assert_eq!(resolve_dir(&path).unwrap(), drive.canonicalize().unwrap().join(child));
    }

    #[test]
    fn shortcut_needs_a_clean_tree_and_relative_names() {
        let t = TestDir::new("predict-empty-tree");
        let root = test_root(&t);
        let out = root.join("out");
        let nested = out.join("new");
        let ordinary_root = root.components().all(|c| match c {
            Component::Normal(s) => ordinary(s),
            _ => true,
        });
        if ordinary_root {
            assert!(empty_tree(&nested));
        }
        assert!(!out.exists());
        fs::create_dir(&out).unwrap();
        if ordinary_root {
            assert!(empty_tree(&out));
        }
        #[cfg(unix)]
        {
            let link = root.join("linked");
            std::os::unix::fs::symlink(&out, &link).unwrap();
            assert!(!empty_tree(&link));
            assert!(!empty_tree(&link.join("new")));
        }
        assert!(!empty_tree(&out.join("missing/../other")));
        fs::write(out.join("existing"), []).unwrap();
        assert!(!empty_tree(&out));
        assert!(!empty_tree(&out.join("existing/subdir")));
        assert!(!ordinary(OsStr::new("trailing.")));
        assert!(!ordinary(OsStr::new("trailing ")));
        assert!(!ordinary(OsStr::new("SHORT~1")));
        #[cfg(windows)]
        assert!(!ordinary(OsStr::new("NUL.jpg")));
    }

    #[test]
    fn names_and_formats_follow_selection_on_both_paths() {
        let t = TestDir::new("predict-save-names");
        let out = test_root(&t).join("out");
        let all =
            ["B.JPEG", "skipped.jpg", "b_2.jpg", "b.png", "b.BMP", "b.jpg", "b.PNG", "B.jpg", "last.png"]
                .map(|name| (t.join(name), PathBuf::from(name)));
        for (file, _) in &all {
            fs::write(file, []).unwrap();
        }
        for kind in 0..3 {
            if kind == 1 {
                fs::create_dir(&out).unwrap();
            }
            if kind == 2 {
                fs::write(out.join("unrelated"), []).unwrap();
            }
            let planned = plan(&out, &all, 2, 4, false).unwrap();
            let names = ["B.jpg", "b_2.jpg", "b_3.jpg", "b.png"].map(|n| out.join(n));
            assert_eq!(planned.iter().map(|d| &d.path).collect::<Vec<_>>(), names.iter().collect::<Vec<_>>());
            assert!(matches!(planned[0].format, ImageFormat::Jpeg(92)));
            assert!(matches!(planned[3].format, ImageFormat::Png));
            assert_eq!(out.exists(), kind != 0);
        }
    }

    #[cfg(unix)]
    #[test]
    fn separate_hard_link_can_be_replaced_even_with_a_dangling_input() {
        let t = TestDir::new("predict-save-hard-link");
        let src = t.join("a.png");
        let dangling = t.join("z.png");
        let out = t.join("out");
        fs::write(&src, b"original").unwrap();
        fs::create_dir(&out).unwrap();
        let copy = out.join("a.png");
        fs::hard_link(&src, &copy).unwrap();
        std::os::unix::fs::symlink("missing.png", &dangling).unwrap();
        let all = [(src, "a.png".into()), (dangling, "z.png".into())];
        let planned = plan(&out, &all, 1, 1, true).unwrap();
        assert_eq!(planned[0].output().unwrap().0, copy);
    }

    #[test]
    fn unexpected_entry_after_planning_is_not_a_free_name() {
        let t = TestDir::new("predict-save-appeared");
        let src = t.join("frame.png");
        fs::write(&src, []).unwrap();
        let out = t.join("out");
        fs::create_dir(&out).unwrap();
        fs::write(out.join("prior"), []).unwrap();
        let names = plan(&out, &[(src, "frame.png".into())], 1, 1, false).unwrap();
        fs::write(out.join("frame.png"), b"other annotation").unwrap();
        assert_eq!(names[0].output().unwrap_err().code, "io_error");
    }

    #[cfg(unix)]
    #[test]
    fn unix_entry_identity_uses_the_lookup_result_and_distinguishes_hard_links() {
        let t = TestDir::new("predict-save-unix-entries");
        let stored = t.join("SAME_2.PNG");
        let requested = t.join("same_2.png");
        fs::write(&stored, b"input").unwrap();
        // Supply the metadata a case-folded volume would return for both
        // spellings. This also exercises the alias on case-sensitive CI hosts.
        let meta = fs::symlink_metadata(&stored).unwrap();
        let mut entries = UnixEntries::default();
        assert_eq!(entries.file(stored.clone(), &meta).unwrap(), stored);
        assert_eq!(entries.file(requested.clone(), &meta).unwrap(), stored);

        let other = t.join("other.png");
        fs::hard_link(&stored, &other).unwrap();
        let meta = fs::symlink_metadata(&stored).unwrap();
        let mut entries = UnixEntries::default();
        assert_eq!(entries.file(stored.clone(), &meta).unwrap(), stored);
        assert_eq!(entries.file(other.clone(), &meta).unwrap(), other);
        // No exact match and two stored names for one inode. Do not guess.
        assert!(entries.file(requested, &meta).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn missing_children_share_the_existing_ancestor_identity() {
        use std::os::unix::fs::MetadataExt;
        let t = TestDir::new("predict-save-existing-prefix");
        let a = t.join("a");
        let b = t.join("b");
        fs::create_dir(&a).unwrap();
        fs::create_dir(&b).unwrap();
        let mut checked = Checked::default();
        // Simulate a bind mount without requiring mount privileges. The inode
        // observed at b is already known under the canonical path of a.
        let meta = fs::metadata(&b).unwrap();
        checked.unix.directories.insert((meta.dev(), meta.ino()), a.canonicalize().unwrap());
        assert!(matches!(checked.reserve(&a.join("new/img.png")), Ok(Reservation::Free(Check::Absent))));
        assert!(matches!(checked.reserve(&b.join("new/img.png")), Ok(Reservation::Taken)));
        assert!(matches!(checked.reserve(&b.join("new/img_2.png")), Ok(Reservation::Free(Check::Absent))));
        assert!(!a.join("new").exists() && !b.join("new").exists());
    }

    #[cfg(unix)]
    #[test]
    fn linked_roots_share_missing_children_and_cannot_hide_skipped_inputs() {
        use std::os::unix::fs::symlink;
        let t = TestDir::new("predict-save-aliases");
        let out = t.join("out");
        let shared = t.join("shared");
        fs::create_dir(&out).unwrap();
        fs::create_dir(&shared).unwrap();
        for name in ["a", "b"] {
            symlink(&shared, out.join(name)).unwrap();
        }
        let src = t.join("src.png");
        fs::write(&src, []).unwrap();
        let mut all =
            ["a/new/img.png", "b/new/img.png"].map(|rel| (src.clone(), PathBuf::from(rel))).to_vec();
        let planned = plan(&out, &all, 1, 2, false).unwrap();
        assert_eq!(planned[1].path, out.join("b/new/img_2.png"));
        assert!(!shared.join("new").exists());
        fs::create_dir(shared.join("new")).unwrap();
        let skipped = shared.join("new/img.png");
        fs::write(&skipped, b"protected").unwrap();
        all.push((skipped, "img.png".into()));
        for root in [out.clone(), out.join("missing/..")] {
            assert_eq!(plan(&root, &all, 1, 1, false).unwrap_err().code, "usage");
        }
    }

    #[cfg(unix)]
    #[test]
    fn native_names_survive_suffixes_and_non_utf8_save_roots() {
        use std::os::unix::ffi::OsStrExt;
        let t = TestDir::new("predict-save-native");
        let name = Path::new(OsStr::from_bytes(b"\xff.png"));
        let root = t.join(OsStr::from_bytes(b"save-\xfe"));
        let src = t.join(name);
        if fs::write(&src, []).is_err() {
            return;
        }
        let all = vec![(src, name.to_owned()); 2];
        let names = plan(&root, &all, 1, 2, false).unwrap();
        assert_eq!(names[0].path, root.join(name));
        assert_eq!(names[1].path, root.join(OsStr::from_bytes(b"\xff_2.png")));
        assert!(!root.exists());
    }
}
