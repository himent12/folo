//! Input path resolution and `--confine` sandbox enforcement (canonicalizing symlinks and junctions so `..`,
//! links, and junctions cannot escape `--data-dir`).

use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::path::{Component, Path, PathBuf};

use http::StatusCode;

use crate::errors::{Error, invalid_arguments};

/// Largest number of images `predict_batch` accepts (after glob expansion).
pub const MAX_BATCH: usize = 256;

/// Shared hint for `--confine` `path_outside_data_dir` errors.
pub(crate) const CONFINE_HINT: &str =
    "`folo mcp --confine` only reads inside --data-dir; copy the files there or restart without --confine";

const MAX_SYMLINK_HOPS: u8 = 40;
const MAX_GLOB_SEGMENTS: usize = 256;

/// Outcome of resolving one `predict_batch` path entry under [`PathPolicy`].
pub enum BatchPath {
    /// Path exists (or confinement is off) and is ready to read.
    Ready(PathBuf),
    /// Path stays inside `--data-dir` under `--confine` but does not exist; record in `failed[]`.
    Missing(Error),
}

/// Outcome of opening an input path under [`PathPolicy::open_confined_file`].
pub enum ConfinedFile {
    /// Opened regular file handle and its verified canonical/resolved path.
    File(std::fs::File, PathBuf),
    /// Confined path exists, but is a directory or other non-regular file.
    NotRegularFile(PathBuf),
}

/// How input paths are resolved and checked.
#[derive(Clone, Debug)]
pub struct PathPolicy {
    /// Base for relative paths (and the sandbox with `confine`).
    pub data_dir: PathBuf,
    /// Reject paths outside `data_dir`.
    pub confine: bool,
}

impl PathPolicy {
    fn join_input(&self, input: &str) -> Result<PathBuf, Error> {
        if input.trim().is_empty() {
            return Err(invalid_arguments("path must not be empty"));
        }
        let p = Path::new(input);
        Ok(if p.is_absolute() { p.to_path_buf() } else { self.data_dir.join(p) })
    }

    /// Joins `input` against `data_dir` without touching the filesystem (for atomic open inside `run_blocking`).
    pub fn join_path(&self, input: &str) -> Result<PathBuf, Error> {
        self.join_input(input)
    }

    /// Opens a regular file at `path` while verifying confinement inside `--data-dir` (when `confine` is set)
    /// and optional `extra_root` directly against the opened [`std::fs::File`] handle, avoiding pathname re-opens.
    pub fn open_confined_file(&self, path: &Path, extra_root: Option<&Path>) -> Result<ConfinedFile, Error> {
        let data_root = if self.confine { Some(self.canonical_root()?) } else { None };
        let extra_canon = match extra_root {
            Some(r) => Some(std::fs::canonicalize(r).map_err(|_| missing_path_err(r))?),
            None => None,
        };
        let open_path = if let Some(ref root) = data_root {
            match check_confined(root, path)? {
                Some(canon) => canon,
                None => return Err(missing_path_err(path)),
            }
        } else {
            path.to_path_buf()
        };
        if let Some(ref eroot) = extra_canon {
            let canon = std::fs::canonicalize(&open_path).map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    missing_path_err(path)
                } else {
                    path_outside_error(eroot, path)
                }
            })?;
            if !canon.starts_with(eroot) || canon == *eroot {
                return Err(path_outside_error(eroot, &canon));
            }
        }
        if std::fs::metadata(&open_path).is_ok_and(|m| m.is_dir()) {
            return Ok(ConfinedFile::NotRegularFile(open_path));
        }
        let file = std::fs::File::open(&open_path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                missing_path_err(path)
            } else {
                Error::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "io_error",
                    format!("cannot open {}: {e}", folo_api::json::path(path)),
                )
            }
        })?;
        let md = file.metadata().map_err(|e| {
            Error::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "io_error",
                format!("cannot stat {}: {e}", folo_api::json::path(path)),
            )
        })?;
        if !md.is_file() {
            return Ok(ConfinedFile::NotRegularFile(open_path));
        }
        if let Some(ref root) = data_root {
            verify_opened_handle_inside(root, &file, &open_path, &md)?;
        }
        if let Some(ref eroot) = extra_canon {
            verify_opened_handle_inside(eroot, &file, &open_path, &md)?;
        }
        Ok(ConfinedFile::File(file, open_path))
    }

    /// Resolves `input` for reading: relative to `data_dir`, canonicalized and confined when `confine` is set.
    pub fn resolve(&self, input: &str) -> Result<PathBuf, Error> {
        let joined = self.join_input(input)?;
        if !self.confine {
            return Ok(joined);
        }
        let canon = std::fs::canonicalize(&joined).map_err(|_| missing_path_err(&joined))?;
        outside_error(&self.canonical_root()?, &canon)?;
        Ok(canon)
    }

    /// Resolves one `predict_batch` path entry: escaping paths fail the call; missing confined paths return
    /// [`BatchPath::Missing`].
    pub fn resolve_for_batch(&self, input: &str) -> Result<BatchPath, Error> {
        let joined = self.join_input(input)?;
        if !self.confine {
            return Ok(BatchPath::Ready(joined));
        }
        Ok(match check_confined(&self.canonical_root()?, &joined)? {
            Some(canon) => BatchPath::Ready(canon),
            None => BatchPath::Missing(missing_path_err(&joined)),
        })
    }

    /// The canonical data dir (created if missing).
    pub(crate) fn canonical_root(&self) -> Result<PathBuf, Error> {
        std::fs::create_dir_all(&self.data_dir)
            .and_then(|_| std::fs::canonicalize(&self.data_dir))
            .map_err(|e| Error::internal(format!("data dir {}: {e}", folo_api::json::path(&self.data_dir))))
    }

    /// With `confine`, fails unless `dir` (which may not exist yet) resolves inside the canonical data dir.
    pub fn check_dir_inside(&self, dir: &Path) -> Result<(), Error> {
        if self.confine {
            check_confined(&self.canonical_root()?, dir)?;
        }
        Ok(())
    }

    /// With `confine`, fails closed unless `path` canonicalizes locally inside the canonical data dir.
    pub fn check_existing_inside(&self, path: &Path) -> Result<PathBuf, Error> {
        let root = self.canonical_root()?;
        if !self.confine {
            return Ok(path.to_path_buf());
        }
        canonical_inside(&root, path)
    }

    /// With `confine`, checks `path` whenever an entry exists (including dangling symlinks); skips `NotFound`
    /// and fails closed on other metadata errors (e.g. `PermissionDenied`).
    pub fn check_path_if_present(&self, path: &Path) -> Result<(), Error> {
        if !self.confine {
            return Ok(());
        }
        let root = self.canonical_root()?;
        match std::fs::symlink_metadata(path) {
            Ok(_) => check_confined(&root, path).map(|_| ()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(_) => canonical_inside(&root, path).map(|_| ()),
        }
    }

    /// With `confine`, verifies every resolvable path in `files` lies inside the data dir.
    pub fn check_files<'a>(&self, files: impl IntoIterator<Item = &'a Path>) -> Result<(), Error> {
        if !self.confine {
            return Ok(());
        }
        let root = self.canonical_root()?;
        for f in files {
            if let Ok(canon) = std::fs::canonicalize(f) {
                outside_error(&root, &canon)?;
            }
        }
        Ok(())
    }

    /// Expands a glob into at most [`MAX_BATCH`] sorted files, enforcing `--confine` boundaries before
    /// enumerating any directory.
    pub fn expand_glob(&self, pattern: &str) -> Result<Vec<PathBuf>, Error> {
        if pattern.trim().is_empty() {
            return Err(invalid_arguments("glob must not be empty"));
        }
        glob::Pattern::new(pattern)
            .map_err(|e| invalid_arguments(format!("glob `{pattern}` is invalid: {e}")))?;
        let parsed = parse_glob(&self.data_dir, pattern)?;
        let root = self.confine.then(|| self.canonical_root()).transpose()?;
        let first_wild = parsed
            .segs
            .iter()
            .position(|s| matches!(s, Seg::Pattern(_) | Seg::GlobStar))
            .unwrap_or(parsed.segs.len());
        let (static_segs, wild_segs) = parsed.segs.split_at(first_wild);

        let base = resolve_static_prefix(&parsed, static_segs, root.as_deref())?;
        if base.crossed_missing_dir || !base.exists || (parsed.trailing_sep && root.is_none()) {
            return Ok(Vec::new());
        }
        if wild_segs.is_empty() {
            return Ok(if !parsed.trailing_sep && base.dir.is_file() { vec![base.dir] } else { Vec::new() });
        }
        if !base.dir.is_dir() {
            return Ok(Vec::new());
        }

        let mut walker = GlobWalker {
            root: root.as_deref(),
            pattern,
            trailing_sep: parsed.trailing_sep,
            opts: glob::MatchOptions::new(),
            visited: HashSet::new(),
            seen: HashSet::new(),
            out: Vec::new(),
        };
        walker.run(base.dir, wild_segs)?;
        walker.out.sort();
        Ok(walker.out)
    }
}

fn verify_opened_handle_inside(
    root: &Path,
    file: &std::fs::File,
    opened_path: &Path,
    md: &std::fs::Metadata,
) -> Result<(), Error> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        let _ = md;
        let fd_path = PathBuf::from(format!("/proc/self/fd/{}", file.as_raw_fd()));
        let fd_canon = std::fs::canonicalize(&fd_path).map_err(|_| path_outside_error(root, opened_path))?;
        outside_error(root, &fd_canon)?;
        Ok(())
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        use std::os::unix::fs::MetadataExt;
        let _ = file;
        let canon_after =
            std::fs::canonicalize(opened_path).map_err(|_| path_outside_error(root, opened_path))?;
        outside_error(root, &canon_after)?;
        let lstat =
            std::fs::symlink_metadata(&canon_after).map_err(|_| path_outside_error(root, opened_path))?;
        if lstat.file_type().is_symlink() || lstat.dev() != md.dev() || lstat.ino() != md.ino() {
            return Err(path_outside_error(root, opened_path));
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = (file, md);
        let canon_after =
            std::fs::canonicalize(opened_path).map_err(|_| path_outside_error(root, opened_path))?;
        outside_error(root, &canon_after)?;
        let lstat =
            std::fs::symlink_metadata(&canon_after).map_err(|_| path_outside_error(root, opened_path))?;
        if lstat.file_type().is_symlink() {
            return Err(path_outside_error(root, opened_path));
        }
        Ok(())
    }
}

fn canonical_inside(root: &Path, path: &Path) -> Result<PathBuf, Error> {
    let canon = std::fs::canonicalize(path).map_err(|_| path_outside_error(root, path))?;
    outside_error(root, &canon)?;
    Ok(canon)
}

/// Checks `path` against `root`: returns `Ok(Some(canon))` if it canonicalizes inside `root`, `Ok(None)` if it
/// does not exist yet but resolves inside `root`, or `Err(path_outside_data_dir)` if it escapes or cannot resolve.
fn check_confined(root: &Path, path: &Path) -> Result<Option<PathBuf>, Error> {
    if let Ok(canon) = std::fs::canonicalize(path) {
        outside_error(root, &canon)?;
        return Ok(Some(canon));
    }
    let target = resolve_nonexistent(path, 0).ok_or_else(|| path_outside_error(root, path))?;
    outside_error(root, &target)?;
    Ok(None)
}

fn missing_path_err(path: &Path) -> Error {
    Error::new(
        StatusCode::NOT_FOUND,
        "path_not_found",
        format!("{} does not exist", folo_api::json::path(path)),
    )
}

/// Strips a Windows drive or UNC `\\?\` verbatim prefix before `Path::components()` so `.`, `..`, and `/` parse
/// identically to normal paths.
fn normalize_verbatim_for_components(p: &Path) -> PathBuf {
    #[cfg(windows)]
    if let Some(s) = p.to_str() {
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\").or_else(|| s.strip_prefix(r"\\?\unc\")) {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\")
            && rest.as_bytes().get(..2).is_some_and(|b| b[0].is_ascii_alphabetic() && b[1] == b':')
        {
            return PathBuf::from(rest);
        }
    }
    p.to_path_buf()
}

fn step_canon_parent(cur: &mut PathBuf, missing: &mut bool) {
    let _ = cur.pop();
    match std::fs::canonicalize(&*cur) {
        Ok(canon) => (*cur, *missing) = (canon, false),
        Err(_) => *missing = true,
    }
}

/// Appends one literal segment to `cur`, following symlinks and Windows junctions when `!missing`.
/// Returns `None` if a symlink cannot be resolved safely (e.g. cycle or unreadable symlink target).
fn step_confined_literal(cur: &mut PathBuf, missing: &mut bool, part: &OsStr, depth: u8) -> Option<()> {
    cur.push(part);
    if !*missing {
        if let Ok(canon) = std::fs::canonicalize(&*cur) {
            *cur = canon;
        } else if let Ok(target) = std::fs::read_link(&*cur) {
            let next = if target.is_absolute() {
                target
            } else {
                cur.parent().unwrap_or(Path::new("")).join(target)
            };
            *cur = resolve_nonexistent(&next, depth + 1)?;
            *missing = !cur.exists();
        } else if std::fs::symlink_metadata(&*cur).is_ok_and(|m| m.file_type().is_symlink()) {
            return None;
        } else {
            *missing = true;
        }
    }
    Some(())
}

/// Resolves a path that failed `canonicalize` left-to-right so symlinks and Windows junctions (live or broken)
/// are followed before `..`.
pub(crate) fn resolve_nonexistent(p: &Path, depth: u8) -> Option<PathBuf> {
    if depth >= MAX_SYMLINK_HOPS || p.as_os_str().is_empty() {
        return None;
    }
    let abs = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    let (mut cur, mut missing) = (PathBuf::new(), false);
    for c in normalize_verbatim_for_components(&abs).components() {
        match c {
            Component::CurDir => {}
            Component::Normal(part) if part == "." => {}
            Component::Prefix(prefix) => cur.push(prefix.as_os_str()),
            Component::RootDir => {
                cur.push(Component::RootDir);
                match std::fs::canonicalize(&cur) {
                    Ok(canon) => (cur, missing) = (canon, false),
                    Err(_) => missing = true,
                }
            }
            Component::ParentDir => step_canon_parent(&mut cur, &mut missing),
            Component::Normal(part) if part == ".." => step_canon_parent(&mut cur, &mut missing),
            Component::Normal(part) => step_confined_literal(&mut cur, &mut missing, part, depth)?,
        }
    }
    if cur.as_os_str().is_empty() || (missing && !cur.ancestors().skip(1).any(Path::exists)) {
        return None;
    }
    Some(cur)
}

enum Seg {
    Parent,
    GlobStar,
    Literal(OsString),
    Pattern(glob::Pattern),
}

struct ParsedGlob {
    start_dir: PathBuf,
    has_prefix_or_root: bool,
    trailing_sep: bool,
    segs: Vec<Seg>,
}

fn unescape_glob_literal(raw: &str) -> Option<String> {
    let (mut out, mut chars) = (String::with_capacity(raw.len()), raw.chars());
    while let Some(c) = chars.next() {
        match c {
            '*' | '?' => return None,
            '[' => {
                let inner = chars.next()?;
                if !matches!(inner, '[' | ']' | '*' | '?') || chars.next() != Some(']') {
                    return None;
                }
                out.push(inner);
            }
            other => out.push(other),
        }
    }
    Some(out)
}

fn parse_glob(data_dir: &Path, pattern: &str) -> Result<ParsedGlob, Error> {
    let trailing_sep = pattern.ends_with('/') || (cfg!(windows) && pattern.ends_with('\\'));
    let mut comps = Path::new(pattern).components().peekable();
    let (mut prefix_path, mut has_prefix_or_root) = (PathBuf::new(), false);
    while let Some(c @ (Component::Prefix(_) | Component::RootDir)) = comps.peek().copied() {
        prefix_path.push(c);
        comps.next();
        has_prefix_or_root = true;
    }
    let start_dir = if has_prefix_or_root {
        std::path::absolute(&prefix_path).unwrap_or(prefix_path)
    } else {
        data_dir.to_path_buf()
    };
    let (mut segs, mut raw_count) = (Vec::new(), 0usize);
    let mut bump = || -> Result<(), Error> {
        raw_count += 1;
        (raw_count <= MAX_GLOB_SEGMENTS).then_some(()).ok_or_else(|| {
            invalid_arguments(format!(
                "glob `{pattern}` has too many path segments (max {MAX_GLOB_SEGMENTS})"
            ))
        })
    };
    for comp in comps {
        match comp {
            Component::CurDir | Component::Prefix(_) | Component::RootDir => {}
            Component::ParentDir => {
                bump()?;
                segs.push(Seg::Parent);
            }
            Component::Normal(os) => {
                let raw = os.to_string_lossy();
                if raw == "." {
                    continue;
                }
                bump()?;
                if raw == ".." {
                    segs.push(Seg::Parent);
                } else if raw == "**" {
                    if !matches!(segs.last(), Some(Seg::GlobStar)) {
                        segs.push(Seg::GlobStar);
                    }
                } else if raw.contains("**") {
                    return Err(invalid_arguments(format!(
                        "glob `{pattern}` is invalid: recursive wildcards must form a single path component"
                    )));
                } else if raw.contains(['*', '?', '[']) {
                    segs.push(match unescape_glob_literal(&raw) {
                        Some(lit) => Seg::Literal(OsString::from(lit)),
                        None => {
                            Seg::Pattern(glob::Pattern::new(&raw).map_err(|e| {
                                invalid_arguments(format!("glob `{pattern}` is invalid: {e}"))
                            })?)
                        }
                    });
                } else {
                    segs.push(Seg::Literal(os.to_os_string()));
                }
            }
        }
    }
    Ok(ParsedGlob { start_dir, has_prefix_or_root, trailing_sep, segs })
}

struct StaticBase {
    dir: PathBuf,
    exists: bool,
    crossed_missing_dir: bool,
}

fn resolve_static_prefix(
    parsed: &ParsedGlob,
    static_segs: &[Seg],
    root: Option<&Path>,
) -> Result<StaticBase, Error> {
    let Some(root) = root else {
        let (mut cur, mut crossed_missing_dir) = (parsed.start_dir.clone(), false);
        for seg in static_segs {
            match seg {
                Seg::Literal(lit) => cur.push(lit),
                Seg::Parent => {
                    crossed_missing_dir |= !cur.is_dir();
                    step_unconfined_parent(&mut cur);
                }
                Seg::GlobStar | Seg::Pattern(_) => unreachable!("static prefix has no wildcards"),
            }
        }
        let exists = cur.exists();
        return Ok(StaticBase { dir: cur, exists, crossed_missing_dir });
    };

    let (mut cur, mut missing) = if !parsed.has_prefix_or_root {
        (root.to_path_buf(), false)
    } else if let Ok(canon) = std::fs::canonicalize(&parsed.start_dir) {
        (canon, false)
    } else {
        let resolved = resolve_nonexistent(&parsed.start_dir, 0)
            .ok_or_else(|| path_outside_error(root, &parsed.start_dir))?;
        let miss = !resolved.exists();
        (resolved, miss)
    };

    let mut crossed_missing_dir = false;
    for seg in static_segs {
        match seg {
            Seg::Literal(lit) => {
                step_confined_literal(&mut cur, &mut missing, lit, 0)
                    .ok_or_else(|| path_outside_error(root, &cur))?;
                if !parsed.has_prefix_or_root {
                    outside_error(root, &cur)?;
                }
            }
            Seg::Parent => {
                // Reject `..` from outside `root` so `/nonexistent/../data/*.png` cannot act as an oracle.
                if !cur.starts_with(root) {
                    return Err(path_outside_error(root, &cur));
                }
                crossed_missing_dir |= missing || !cur.is_dir();
                step_canon_parent(&mut cur, &mut missing);
                outside_error(root, &cur)?;
            }
            Seg::GlobStar | Seg::Pattern(_) => unreachable!("static prefix has no wildcards"),
        }
    }
    outside_error(root, &cur)?;
    Ok(StaticBase { dir: cur, exists: !missing, crossed_missing_dir })
}

fn step_unconfined_parent(cur: &mut PathBuf) {
    if cfg!(windows) && cur.as_os_str().to_string_lossy().starts_with(r"\\?\") {
        let _ = cur.pop();
    } else {
        cur.push("..");
    }
}

fn check_link_confined(root: &Path, path: &Path) -> Result<(), Error> {
    if std::fs::read_link(path).is_ok()
        || std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink())
    {
        check_confined(root, path)?;
    }
    Ok(())
}

fn sorted_dir_names(dir: &Path) -> Option<Vec<OsString>> {
    let mut names: Vec<_> =
        std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok().map(|e| e.file_name())).collect();
    names.sort();
    Some(names)
}

struct Frame {
    dir: PathBuf,
    seg_idx: usize,
    star_ancestors: Vec<PathBuf>,
}

impl Frame {
    fn at(dir: PathBuf, seg_idx: usize) -> Self {
        Self { dir, seg_idx, star_ancestors: Vec::new() }
    }
}

struct GlobWalker<'a> {
    root: Option<&'a Path>,
    pattern: &'a str,
    trailing_sep: bool,
    opts: glob::MatchOptions,
    visited: HashSet<(PathBuf, usize)>,
    seen: HashSet<PathBuf>,
    out: Vec<PathBuf>,
}

impl GlobWalker<'_> {
    fn enter_dir(
        &mut self,
        next: PathBuf,
        star_ancestors: Option<&[PathBuf]>,
    ) -> Result<Option<(PathBuf, PathBuf)>, Error> {
        let canon = match self.root {
            Some(root) => match check_confined(root, &next)? {
                Some(canon) if canon.is_dir() => canon,
                _ => return Ok(None),
            },
            None if next.is_dir() => match std::fs::canonicalize(&next) {
                Ok(canon) => canon,
                Err(_) => return Ok(None),
            },
            None => return Ok(None),
        };
        Ok((!star_ancestors.is_some_and(|anc| anc.iter().any(|a| a == &canon))).then_some((next, canon)))
    }

    fn enter_parent(&mut self, dir: &Path) -> Result<Option<PathBuf>, Error> {
        if let Some(root) = self.root {
            let mut canon = std::fs::canonicalize(dir)
                .ok()
                .or_else(|| resolve_nonexistent(dir, 0))
                .ok_or_else(|| path_outside_error(root, dir))?;
            let _ = canon.pop();
            outside_error(root, &canon)?;
            Ok(canon.is_dir().then_some(canon))
        } else {
            let mut next = dir.to_path_buf();
            step_unconfined_parent(&mut next);
            Ok(next.is_dir().then_some(next))
        }
    }

    fn push_file(&mut self, path: PathBuf) -> Result<(), Error> {
        let (key, value) = match self.root {
            Some(root) => match std::fs::canonicalize(&path) {
                Ok(canon) => {
                    outside_error(root, &canon)?;
                    if !canon.is_file() {
                        return Ok(());
                    }
                    (path, canon)
                }
                Err(_) => {
                    check_link_confined(root, &path)?;
                    return Ok(());
                }
            },
            None if path.is_file() => (path.clone(), path),
            None => return Ok(()),
        };
        if !self.seen.insert(key) {
            return Ok(());
        }
        if self.out.len() == MAX_BATCH {
            return Err(too_many_inputs(format!(
                "glob `{}` matches more than {MAX_BATCH} files",
                self.pattern
            )));
        }
        self.out.push(value);
        Ok(())
    }

    fn step_entry(
        &mut self,
        next: PathBuf,
        seg_idx: usize,
        is_last: bool,
        dst: &mut Vec<Frame>,
    ) -> Result<(), Error> {
        if is_last && !self.trailing_sep {
            self.push_file(next)?;
        } else if let Some((dir, _)) = self.enter_dir(next, None)? {
            dst.push(Frame::at(dir, seg_idx + 1));
        }
        Ok(())
    }

    fn run(&mut self, start_dir: PathBuf, segs: &[Seg]) -> Result<(), Error> {
        let mut stack = vec![Frame::at(start_dir, 0)];
        while let Some(frame) = stack.pop() {
            if !self.visited.insert((frame.dir.clone(), frame.seg_idx)) {
                continue;
            }
            if frame.seg_idx == segs.len() {
                if !self.trailing_sep {
                    self.push_file(frame.dir)?;
                }
                continue;
            }
            let is_last = frame.seg_idx + 1 == segs.len();
            match &segs[frame.seg_idx] {
                Seg::Literal(lit) => {
                    self.step_entry(frame.dir.join(lit), frame.seg_idx, is_last, &mut stack)?
                }
                Seg::Parent => {
                    if let Some(dir) = self.enter_parent(&frame.dir)?
                        && !is_last
                    {
                        stack.push(Frame::at(dir, frame.seg_idx + 1));
                    }
                }
                Seg::Pattern(pat) => {
                    let Some(names) = sorted_dir_names(&frame.dir) else { continue };
                    let (opts, mut next_frames) = (self.opts, Vec::new());
                    for name in names.into_iter().filter(|n| pat.matches_with(&n.to_string_lossy(), opts)) {
                        self.step_entry(frame.dir.join(name), frame.seg_idx, is_last, &mut next_frames)?;
                    }
                    stack.extend(next_frames.into_iter().rev());
                }
                Seg::GlobStar => {
                    let mut star_anc = frame.star_ancestors;
                    if star_anc.is_empty()
                        && let Ok(canon) = std::fs::canonicalize(&frame.dir)
                    {
                        star_anc.push(canon);
                    }
                    if let Some(names) = sorted_dir_names(&frame.dir) {
                        let mut next_frames = Vec::new();
                        for name in names {
                            let next = frame.dir.join(name);
                            if next.is_dir() {
                                if let Some((dir, canon)) = self.enter_dir(next, Some(&star_anc))? {
                                    let mut child_anc = star_anc.clone();
                                    child_anc.push(canon);
                                    next_frames.push(Frame {
                                        dir,
                                        seg_idx: frame.seg_idx,
                                        star_ancestors: child_anc,
                                    });
                                }
                            } else {
                                if let Some(root) = self.root {
                                    check_link_confined(root, &next)?;
                                }
                                if is_last && !self.trailing_sep {
                                    self.push_file(next)?;
                                }
                            }
                        }
                        stack.extend(next_frames.into_iter().rev());
                    }
                    if !is_last {
                        stack.push(Frame::at(frame.dir, frame.seg_idx + 1));
                    }
                }
            }
        }
        Ok(())
    }
}

fn path_outside_error(root: &Path, path: &Path) -> Error {
    Error::new(
        StatusCode::FORBIDDEN,
        "path_outside_data_dir",
        format!("{} is outside the data dir {}", folo_api::json::path(path), folo_api::json::path(root)),
    )
    .hint(CONFINE_HINT)
}

fn outside_error(root: &Path, canon: &Path) -> Result<(), Error> {
    if canon.starts_with(root) { Ok(()) } else { Err(path_outside_error(root, canon)) }
}

/// `too_many_inputs`.
pub fn too_many_inputs(message: impl Into<String>) -> Error {
    Error::new(StatusCode::BAD_REQUEST, "too_many_inputs", message)
        .hint(format!("split the images into batches of at most {MAX_BATCH}"))
}

#[cfg(test)]
#[path = "paths_tests.rs"]
mod tests;
