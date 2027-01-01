//! Destinations of annotated copies, label files and maps. Plan all names before decoding, while skipped inputs are still available.

mod resolve;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Component, Path, PathBuf};

use folo_api::json;
use folo_data::ImageFormat;

#[cfg(not(unix))]
use self::resolve::link_key;
use self::resolve::{
    MissingSet, missing_ancestors, missing_path_matches, redirected, resolve_dir_with_barriers,
    walk_components,
};
use super::input::image_url;
use crate::bench::{io_err, usage_err};
use crate::output::CliError;
use crate::output_file::parent_dir;

#[derive(Debug)]
pub(super) struct Destination {
    path: PathBuf,
    check: io::Result<Check>,
}

#[derive(Debug)]
enum Check {
    Ready,
    // A name that did not exist in a tree with possible aliases. Another annotation could
    // create it, e.g. through a filesystem-specific short name or Unicode normalization.
    Absent,
}

/// The encoding of an annotated copy, by the extension the planner gave it.
pub(super) fn copy_format(path: &Path) -> ImageFormat {
    if is_png(path) { ImageFormat::Png } else { ImageFormat::Jpeg(92) }
}

fn is_png(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png"))
}

/// What a dataset can have for each image: the folder next to `images`, the extension and the name for people. The copy of
/// `images/a.png` has the name of its depth map and of its mask.
const OF_DATASET: [(&str, &str, &str); 3] =
    [("labels", "txt", "label file"), ("depths", "png", "depth map"), ("masks", "png", "mask")];

/// What to name for each input: its annotated copy, its label file or its map.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Copy,
    Label,
    Map,
}

impl Kind {
    fn extension(self, input: &Path) -> &'static str {
        match self {
            Self::Label => ".txt",
            Self::Map => ".png",
            Self::Copy if is_png(input) => ".png",
            Self::Copy => ".jpg",
        }
    }

    /// Whether an output of this kind can have the name of `path`.
    fn writes(self, path: &Path) -> bool {
        let extension = path.extension().unwrap_or_default();
        let names: &[&str] = match self {
            Self::Copy => &["png", "jpg"],
            Self::Label => &["txt"],
            Self::Map => &["png"],
        };
        names.iter().any(|name| extension.eq_ignore_ascii_case(name))
    }

    fn flag(self) -> &'static str {
        match self {
            Self::Copy => "--save",
            Self::Label => "--save-txt",
            Self::Map => "--save-maps",
        }
    }
}

impl Destination {
    /// The planned path, unless planning already found that the write must fail.
    pub(super) fn planned(&self) -> Option<&Path> {
        self.check.is_ok().then_some(&self.path)
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    /// Report write errors only for frames that decoded successfully, in processing order.
    pub(super) fn output(&self) -> Result<&Path, CliError> {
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
        Ok(&self.path)
    }
}

/// The existing folders that can hold the labels of the images in `folder`: the folder itself, and its `labels`
/// counterparts when it is below `images`. `name` is `labels` or another folder of [`OF_DATASET`]. The name typed for
/// a folder may lack that part or differ from the stored one, so both count, in any letter case. Every `images` folder of
/// the path counts, although a dataset replaces only the last one: refusing a write is the safe side.
fn label_folders(folder: &Path, name: &str) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for spelled in [std::path::absolute(folder), fs::canonicalize(folder)].into_iter().flatten() {
        let parts: Vec<_> = spelled.components().map(Component::as_os_str).collect();
        let images = (0..parts.len()).filter(|&i| parts[i].eq_ignore_ascii_case("images"));
        let mirrors = images.map(|i| {
            let mut dir: PathBuf = parts[..i].iter().collect();
            dir.push(name);
            dir.extend(&parts[i + 1..]);
            dir
        });
        for dir in mirrors.chain([spelled.clone()]).filter_map(|dir| fs::canonicalize(dir).ok()) {
            if !found.contains(&dir) {
                found.push(dir);
            }
        }
    }
    found
}

/// A file that a dataset has for an input.
pub(super) struct DatasetFile<'a> {
    /// Its folder is resolved.
    pub(super) path: PathBuf,
    image: &'a Path,
    /// What people call it.
    what: &'static str,
    /// Whether a link leads to it. Then it can have any name.
    linked: bool,
}

/// The existing files of [`OF_DATASET`] for `images`, next to an image or in its dataset.
pub(super) fn dataset_files(images: &[(PathBuf, PathBuf)]) -> Vec<DatasetFile<'_>> {
    let mut files = Vec::new();
    let mut folders: HashMap<PathBuf, [Vec<PathBuf>; 3]> = HashMap::new();
    for (src, _) in images.iter().filter(|(src, _)| image_url(src).is_none()) {
        // The labels of a linked image can also belong to its target.
        let linked = fs::symlink_metadata(src).is_ok_and(|m| m.file_type().is_symlink());
        let target = linked.then(|| fs::canonicalize(src).ok()).flatten();
        for image in [Some(src.as_path()), target.as_deref()].into_iter().flatten() {
            let (parent, Some(name)) = (parent_dir(image), image.file_name()) else { continue };
            if !folders.contains_key(parent) {
                let found = OF_DATASET.map(|(folder, ..)| label_folders(parent, folder));
                folders.insert(parent.to_owned(), found);
            }
            for (dirs, (_, extension, what)) in folders[parent].iter().zip(OF_DATASET) {
                for path in dirs.iter().map(|dir| dir.join(name).with_extension(extension)) {
                    let Ok(meta) = fs::symlink_metadata(&path) else { continue };
                    // A label can be a link. Keep the link, even one without a target, and the file behind it.
                    let real = redirected(&meta).then(|| fs::canonicalize(&path).ok()).flatten();
                    let both = [real.map(|end| (end, true)), Some((path, false))];
                    let file = |(path, linked)| DatasetFile { path, image: src, what, linked };
                    files.extend(both.into_iter().flatten().map(file));
                }
            }
        }
    }
    files
}

/// Names that Windows gives to devices, with or without an extension.
pub(super) fn is_windows_device_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or("").trim_end();
    ["CON", "NUL", "PRN", "AUX"].iter().any(|device| stem.eq_ignore_ascii_case(device))
        || stem.split_at_checked(3).is_some_and(|(device, port)| {
            (device.eq_ignore_ascii_case("COM") || device.eq_ignore_ascii_case("LPT"))
                && matches!(port, "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³")
        })
}

// Only ordinary components can establish that joining a name will stay below the
// inspected directory. All other spellings still work through the checked planner.
fn ordinary(name: &OsStr) -> bool {
    let Some(name) = name.to_str() else { return false };
    if cfg!(windows) && is_windows_device_name(name) {
        return false;
    }
    !name.ends_with(['.', ' ']) && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"._- ".contains(&b))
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

enum Reservation<'a> {
    Taken,
    /// An input image, or what the dataset has for it.
    Input(&'a Path, Option<&'static str>),
    LinkTarget(&'a Path),
    DirectoryLink,
    Free(Check),
}

#[derive(Default)]
struct Checked<'a> {
    inputs: HashMap<PathBuf, (&'a Path, Option<&'static str>)>,
    missing_targets: MissingSet<&'a Path>,
    missing_barriers: MissingSet<&'a Path>,
    created_dirs: MissingSet<()>,
    unknown: Option<&'a Path>,
    parents: HashMap<PathBuf, (PathBuf, Vec<PathBuf>)>,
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
        for (src, _) in images.iter().filter(|(src, _)| image_url(src).is_none()) {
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
                            checked.protect(key, src, None);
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
            checked.protect(key, src, None);
            if missing && checked.protect_missing_target(src).is_err() {
                checked.unknown.get_or_insert(src);
            }
        }
        checked
    }

    /// Predictions must not replace what a dataset has for an input. All of it counts for every kind of output, because the
    /// file behind a link can have any name, a mask also that of a label. It is kept whatever its name is: an output can also
    /// replace a second link on the way to it.
    fn protect_dataset(&mut self, images: &'a [(PathBuf, PathBuf)], kind: Kind) {
        for DatasetFile { path, image, what, linked } in dataset_files(images) {
            if linked || kind.writes(&path) {
                let key = self.existing(&path);
                self.protect(key, image, Some(what));
            }
        }
    }

    fn protect(&mut self, key: io::Result<PathBuf>, src: &'a Path, file: Option<&'static str>) {
        match key {
            Ok(key) => {
                self.inputs.entry(key).or_insert((src, file));
            }
            Err(_) => {
                self.unknown.get_or_insert(src);
            }
        }
    }

    fn resolve_link_target(
        &mut self,
        link_path: &Path,
        target: &Path,
    ) -> io::Result<(PathBuf, Vec<PathBuf>)> {
        let (start, tail) = if target.is_absolute() {
            (PathBuf::new(), target)
        } else if target.has_root() {
            let base = fs::canonicalize(parent_dir(link_path))?;
            let mut prefix = PathBuf::new();
            if let Some(c @ Component::Prefix(_)) = base.components().next() {
                prefix.push(c.as_os_str());
            }
            (prefix, target)
        } else {
            // Resolve the containing directory before walking a relative target:
            // folding ".." against the spelling of a junction can pick a different parent,
            // and walking target components separately keeps ".." working on Windows \\?\ paths.
            (fs::canonicalize(parent_dir(link_path))?, target)
        };
        let (resolved, barriers) = walk_components(start, tail, true)?;
        #[cfg(unix)]
        let (resolved, barriers) = {
            let resolved = if let Some(name) = resolved.file_name().map(OsStr::to_os_string) {
                self.unix.directory(parent_dir(&resolved))?.join(name)
            } else {
                self.unix.directory(&resolved)?
            };
            let barriers =
                barriers.into_iter().map(|b| self.unix.directory(&b)).collect::<io::Result<Vec<_>>>()?;
            (resolved, barriers)
        };
        Ok((resolved, barriers))
    }

    // A save must not turn a failed decode into a prediction of an earlier
    // annotation or activate a broken input link by creating a missing parent.
    fn protect_missing_target(&mut self, src: &'a Path) -> io::Result<()> {
        let mut path = src.to_owned();
        let mut seen = HashSet::new();
        let mut chain_barriers = Vec::new();
        loop {
            let target = fs::read_link(&path)?;
            let (next, barriers) = self.resolve_link_target(&path, &target)?;
            chain_barriers.extend(barriers);
            path = next;
            match fs::symlink_metadata(&path) {
                Ok(meta) if redirected(&meta) => {
                    let entry = self.existing(&path)?;
                    if !seen.insert(entry.clone()) {
                        return Ok(());
                    }
                    self.inputs.entry(entry).or_insert((src, None));
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {
                    self.missing_targets.insert(path, src);
                    return Ok(());
                }
                Err(e) => return Err(e),
                Ok(_) if !chain_barriers.is_empty() => {
                    let entry = self.existing(&path)?;
                    self.inputs.entry(entry).or_insert((src, None));
                    for barrier in chain_barriers {
                        self.missing_barriers.insert(barrier, src);
                    }
                    return Ok(());
                }
                Ok(_) => return Err(io::Error::other("input link target changed")),
            }
        }
    }

    fn dir_will_exist(&self, dir: &Path, current_created: &[PathBuf]) -> bool {
        self.created_dirs.contains(dir)
            || current_created.iter().any(|planned| missing_path_matches(planned, dir))
    }

    fn dangling_link_becomes_dir(
        &mut self,
        link_path: &Path,
        current_created: &[PathBuf],
    ) -> io::Result<bool> {
        let mut path = link_path.to_owned();
        let mut seen = HashSet::new();
        loop {
            let target = fs::read_link(&path)?;
            let (next, barriers) = self.resolve_link_target(&path, &target)?;
            if !barriers.iter().all(|b| self.dir_will_exist(b, current_created)) {
                return Ok(false);
            }
            path = next;
            match fs::symlink_metadata(&path) {
                Ok(meta) if redirected(&meta) => {
                    let entry = self.existing(&path)?;
                    if !seen.insert(entry) {
                        return Ok(false);
                    }
                }
                Ok(meta) => return Ok(meta.is_dir()),
                Err(e) if e.kind() == ErrorKind::NotFound => {
                    return Ok(self.dir_will_exist(&path, current_created));
                }
                Err(e) => return Err(e),
            }
        }
    }

    fn parent_entry(&mut self, parent: &Path) -> io::Result<(PathBuf, Vec<PathBuf>)> {
        if let Some(cached) = self.parents.get(parent) {
            return Ok(cached.clone());
        }
        let (real, barriers) = resolve_dir_with_barriers(parent)?;
        #[cfg(unix)]
        let (real, barriers) = {
            let real = self.unix.directory(&real)?;
            let barriers =
                barriers.into_iter().map(|b| self.unix.directory(&b)).collect::<io::Result<Vec<_>>>()?;
            (real, barriers)
        };
        let mut missing = missing_ancestors(&real)?;
        for barrier in barriers {
            missing.extend(missing_ancestors(&barrier)?);
        }
        let value = (real, missing);
        self.parents.insert(parent.to_owned(), value.clone());
        Ok(value)
    }

    #[cfg(unix)]
    fn entry(&mut self, dst: &Path) -> io::Result<PathBuf> {
        let Some(name) = dst.file_name() else {
            // An existing output link can even resolve to the filesystem root.
            return Ok(dst.to_owned());
        };
        let (real, _) = self.parent_entry(parent_dir(dst))?;
        Ok(real.join(name))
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
        let (entry, created_dirs) = match dst.file_name() {
            Some(name) => {
                let (real, missing) = self.parent_entry(parent_dir(dst))?;
                (real.join(name), missing)
            }
            None => (dst.to_owned(), Vec::new()),
        };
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
        if self.used.contains(&name) {
            return Ok(Reservation::Taken);
        }
        if metadata.is_none()
            && let Some(src) = self.missing_targets.get(entry)
        {
            return Ok(Reservation::LinkTarget(src));
        }
        for dir in &created_dirs {
            if let Some(src) = self.missing_barriers.get(dir) {
                return Ok(Reservation::LinkTarget(src));
            }
        }
        self.used.insert(name);
        let Some(meta) = metadata else {
            let res = self.free(Check::Absent)?;
            for dir in created_dirs {
                self.created_dirs.insert(dir, ());
            }
            return Ok(res);
        };
        if let Some(&(src, file)) = self.inputs.get(entry) {
            return Ok(Reservation::Input(src, file));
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
                if let Some(&(src, file)) = self.inputs.get(&path) {
                    return Ok(Reservation::Input(src, file));
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                if redirected(&meta) && self.dangling_link_becomes_dir(lookup, &created_dirs)? {
                    return Ok(Reservation::DirectoryLink);
                }
            }
            Err(e) => return Err(e),
        }
        let res = self.free(Check::Ready)?;
        for dir in created_dirs {
            self.created_dirs.insert(dir, ());
        }
        Ok(res)
    }

    fn free(&self, check: Check) -> io::Result<Reservation<'a>> {
        if let Some(src) = self.unknown {
            return Err(io::Error::other(format!("cannot verify input {}", json::path(src))));
        }
        Ok(Reservation::Free(check))
    }
}

/// Plan the selected names in order, retaining all original inputs and what their datasets have for them for
/// overwrite checks.
pub(super) fn plan(
    dir: &Path,
    images: &[(PathBuf, PathBuf)],
    stride: usize,
    limit: usize,
    may_have_dangling_links: bool,
) -> Result<Vec<Destination>, CliError> {
    plan_kind(Kind::Copy, dir, images, stride, limit, may_have_dangling_links)
}

/// [`plan`] for the `--save-txt` files in `dir`.
pub(super) fn plan_labels(
    dir: &Path,
    images: &[(PathBuf, PathBuf)],
    stride: usize,
    limit: usize,
    may_have_dangling_links: bool,
) -> Result<Vec<Destination>, CliError> {
    plan_kind(Kind::Label, dir, images, stride, limit, may_have_dangling_links)
}

/// [`plan`] for the `--save-maps` files in `dir`.
pub(super) fn plan_maps(
    dir: &Path,
    images: &[(PathBuf, PathBuf)],
    stride: usize,
    limit: usize,
    may_have_dangling_links: bool,
) -> Result<Vec<Destination>, CliError> {
    plan_kind(Kind::Map, dir, images, stride, limit, may_have_dangling_links)
}

/// Refuses a map, which people call `name`, and a picture that would be the same file. Each plan only knows its own files,
/// and a link inside the `--save` folder can lead the maps to the pictures.
pub(super) fn check_apart(
    pictures: &[Destination],
    maps: &[Destination],
    name: &str,
) -> Result<(), CliError> {
    let mut checked = Checked::default();
    // A folder that cannot be resolved already has its error in the plan.
    let mut place = |file: &Destination| {
        let (folder, _) = checked.parent_entry(parent_dir(&file.path)).ok()?;
        Some(folder.join(file.path.file_name()?).to_string_lossy().to_lowercase())
    };
    let taken: HashMap<_, _> = pictures.iter().filter_map(|file| Some((place(file)?, file.path()))).collect();
    let Some((map, picture)) = maps.iter().find_map(|map| Some((map.path(), *taken.get(&place(map)?)?)))
    else {
        return Ok(());
    };
    Err(usage_err(format!(
        "the {name} {} and the picture {} would be the same file",
        json::path(map),
        json::path(picture)
    ))
    .hint("remove the link in the --save folder, or pass a different one"))
}

fn plan_kind(
    kind: Kind,
    dir: &Path,
    images: &[(PathBuf, PathBuf)],
    stride: usize,
    limit: usize,
    may_have_dangling_links: bool,
) -> Result<Vec<Destination>, CliError> {
    let flag = kind.flag();
    let selected = images.iter().step_by(stride).take(limit);
    let fresh = !may_have_dangling_links
        && empty_tree(dir)
        && selected.clone().all(|(_, rel)| {
            // An empty name would be the folder itself.
            rel.file_name().is_some()
                && rel.components().all(|c| matches!(c, Component::Normal(s) if ordinary(s)))
        });
    let mut checked = (!fresh).then(|| Checked::new(images));
    if let Some(checked) = &mut checked {
        checked.protect_dataset(images, kind);
    }
    let mut used = HashSet::with_capacity(selected.len());
    let mut out = Vec::with_capacity(selected.len());
    for (_, rel) in selected {
        let ext = kind.extension(rel);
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
                Some(Ok(Reservation::Input(src, file))) => {
                    let what = file.map_or(String::new(), |file| format!("the {file} of "));
                    return Err(usage_err(format!(
                        "{flag} would overwrite {what}the input image {}",
                        json::path(src)
                    ))
                    .hint("pass a --save folder outside the source folders"));
                }
                Some(Ok(Reservation::LinkTarget(src))) => {
                    return Err(usage_err(format!(
                        "{flag} would make the input link {} read an annotation",
                        json::path(src)
                    ))
                    .hint("choose a --save folder outside the input link targets"));
                }
                Some(Ok(Reservation::DirectoryLink)) => {
                    return Err(usage_err(format!(
                        "{flag} would replace the directory link {}",
                        json::path(&dst)
                    ))
                    .hint("choose a different --save folder"));
                }
                Some(Ok(Reservation::Free(check))) => Ok(check),
                Some(Err(e)) => Err(e),
            };
            used.insert(key);
            out.push(Destination { path: dst, check });
            break;
        }
    }
    Ok(out)
}
