//! Finding dataset files: guarded existence checks, folder listings, and lookups of many names in a few folders.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub(crate) fn guarded_is_file(p: &Path) -> bool {
    crate::guard::check(p).is_ok() && p.is_file()
}
pub(crate) fn guarded_is_dir(p: &Path) -> bool {
    crate::guard::check(p).is_ok() && p.is_dir()
}

/// [`Path::is_file`] of a listed entry, which asks the file system only about links.
fn entry_is_file(entry: &std::fs::DirEntry, path: &Path) -> bool {
    match entry.file_type() {
        Ok(t) if !t.is_symlink() => t.is_file(),
        _ => path.is_file(),
    }
}

/// The files in `dir` with one of the extensions `exts` (any case), sorted.
pub(crate) fn files_with_ext(dir: &Path, exts: &[&str]) -> Vec<PathBuf> {
    let Ok(rd) = crate::guard::check(dir).and_then(|_| std::fs::read_dir(dir)) else { return Vec::new() };
    let mut out: Vec<PathBuf> = rd
        .filter_map(|e| {
            let e = e.ok()?;
            let p = e.path();
            let wanted = p.extension().is_some_and(|e| exts.iter().any(|x| e.eq_ignore_ascii_case(x)));
            (wanted && entry_is_file(&e, &p)).then_some(p)
        })
        .collect();
    // A folder that can be listed but not entered: none of its files can be read.
    if out.first().is_some_and(|p| !p.is_file()) {
        out.retain(|p| p.is_file());
    }
    sort_below(dir, &mut out);
    out
}

/// `paths.sort()` for paths made by joining names to `dir`. `Path`'s own comparison parses both paths every time.
pub(crate) fn sort_below(dir: &Path, paths: &mut [PathBuf]) {
    fn bytes(p: &Path) -> &[u8] {
        p.as_os_str().as_encoded_bytes()
    }
    let dir = bytes(dir);
    if paths.iter().all(|p| bytes(p).starts_with(dir)) {
        paths.sort_by(|a, b| cmp_names(&bytes(a)[dir.len()..], &bytes(b)[dir.len()..]));
    } else {
        paths.sort();
    }
}

/// Compares component by component: a separator ends a name, so it sorts before every other byte.
fn cmp_names(a: &[u8], b: &[u8]) -> Ordering {
    let rank = |c: u8| if std::path::is_separator(c as char) { 0 } else { c };
    match a.iter().zip(b).position(|(&x, &y)| rank(x) != rank(y)) {
        Some(i) => rank(a[i]).cmp(&rank(b[i])),
        None => a.len().cmp(&b.len()),
    }
}

/// A folder in which names are looked up, from its listing when there is one.
#[derive(Clone, Debug)]
pub(crate) struct Folder {
    pub path: PathBuf,
    names: Option<Arc<Names>>,
}

impl Folder {
    /// The path of the file `name` in this folder, if it exists and may be read.
    pub fn file(&self, name: &Path) -> Option<PathBuf> {
        if let Some(known) = self.names.as_ref().and_then(|n| n.has_file(name)) {
            return known.then(|| self.path.join(name));
        }
        Some(self.path.join(name)).filter(|p| guarded_is_file(p))
    }
}

/// The entries of a folder by ASCII lower-case name.
#[derive(Debug, Default)]
struct Names {
    entries: HashMap<Vec<u8>, Named>,
    /// Whether a name that is not listed is certainly not there.
    complete: bool,
}

#[derive(Debug)]
struct Named {
    exact: Vec<u8>,
    regular_file: bool,
}

impl Names {
    /// `None` when `dir` cannot be listed, or when it can but its files cannot be reached: then each one is asked for.
    fn list(dir: &Path) -> Option<Self> {
        let mut out = Names { complete: true, ..Default::default() };
        let mut reached = false;
        for e in std::fs::read_dir(dir).ok()? {
            let Ok(e) = e else {
                out.complete = false;
                continue;
            };
            let exact = e.file_name().into_encoded_bytes();
            // Some file systems fold non-ASCII letters to ASCII ones.
            out.complete &= exact.is_ascii();
            let regular_file = e.file_type().is_ok_and(|t| t.is_file());
            if regular_file && !reached {
                reached = e.path().is_file();
                if !reached {
                    return None;
                }
            }
            out.entries
                .entry(exact.to_ascii_lowercase())
                .and_modify(|n| n.regular_file = false)
                .or_insert(Named { exact, regular_file });
        }
        Some(out)
    }

    /// Whether `name` is a file, or `None` when only the file system can tell (links, other spellings).
    fn has_file(&self, name: &Path) -> Option<bool> {
        let name = name.as_os_str().as_encoded_bytes();
        if !is_plain_name(name) {
            return None;
        }
        match self.entries.get(&name.to_ascii_lowercase()) {
            Some(n) => (n.regular_file && n.exact == name).then_some(true),
            None => self.complete.then_some(false),
        }
    }
}

/// Whether the file system can only find `name` under this spelling or another case: one ASCII component, without the
/// trailing dots, `~` short names and device names (`nul.jpg`) that Windows resolves to something else.
pub(crate) fn is_plain_name(name: &[u8]) -> bool {
    let stem = name.iter().position(|&b| b == b'.').unwrap_or(name.len());
    name.iter().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        && !name.ends_with(b".")
        && (stem > 4 || (stem > 0 && name[0].is_ascii_digit()))
}

/// The [`Folder`]s of one open. Each is checked once, and listed once when many files are looked up.
pub(crate) struct Folders {
    list: bool,
    known: Mutex<HashMap<PathBuf, Option<Folder>>>,
}

impl Folders {
    /// Folders for about `lookups` files. A read guard judges every path, so then nothing is listed.
    pub fn new(lookups: usize) -> Self {
        let s = super::cache::Settings::current();
        Folders { list: s.list && lookups >= s.min_files.max(1), known: Mutex::default() }
    }

    /// The folder at `path`, if it exists and may be read.
    pub fn get(&self, path: &Path) -> Option<Folder> {
        // Held while listing, so that threads that want the same folder wait for it.
        let mut known = self.known.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(f) = known.get(path) {
            return f.clone();
        }
        let found = guarded_is_dir(path).then(|| Folder {
            path: path.to_path_buf(),
            names: self.list.then(|| Names::list(path).map(Arc::new)).flatten(),
        });
        known.insert(path.to_path_buf(), found.clone());
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn sort_below_matches_path_order() {
        let mut rng = Rng::new(3);
        // `a/b` and `a\b` are the same path on Windows, where both separators may meet.
        let parts = [
            "a", "A", "a-b", "a.b", "a b", "a!", "ab", "b", "é", "z_9", "0", "10", "9", "a/b", "a\\b",
            "images",
        ];
        for dir in ["", ".", "ds", "ds/", "D:/x/images", "/x"] {
            let mut paths: Vec<PathBuf> = (0..300)
                .map(|_| {
                    let mut p = PathBuf::from(dir);
                    (0..1 + rng.below(4)).for_each(|_| p.push(parts[rng.below(parts.len())]));
                    p
                })
                .collect();
            let mut want = paths.clone();
            want.sort();
            sort_below(Path::new(dir), &mut paths);
            assert_eq!(paths, want, "{dir:?}");
        }
        let mut elsewhere = vec![PathBuf::from("b/a"), PathBuf::from("a-b"), PathBuf::from("a/b")];
        sort_below(Path::new("b"), &mut elsewhere);
        assert_eq!(elsewhere, ["a/b", "a-b", "b/a"].map(PathBuf::from));
    }

    /// Folders that may be listed but not entered: their files are there and cannot be read.
    #[cfg(unix)]
    #[test]
    fn folders_that_cannot_be_entered_answer_like_the_file_system() {
        use std::os::unix::fs::PermissionsExt;
        let dir = folo_test_support::TestDir::new("dataset-files-locked");
        let inner = dir.join("inner");
        std::fs::create_dir_all(&inner).unwrap();
        let file = inner.join("image_1.jpg");
        std::fs::write(&file, b"x").unwrap();
        let mode = |m| std::fs::set_permissions(&inner, std::fs::Permissions::from_mode(m)).unwrap();
        mode(0o444);
        // The superuser may enter it all the same.
        let readable = file.is_file();
        let folder = Folder { path: inner.clone(), names: Names::list(&inner).map(Arc::new) };
        let (found, listed) = (folder.file(Path::new("image_1.jpg")), files_with_ext(&inner, &["jpg"]));
        mode(0o755);
        assert_eq!((found.is_some(), listed.len()), (readable, usize::from(readable)));
    }

    #[test]
    fn listed_folders_answer_like_the_file_system() {
        let dir = folo_test_support::TestDir::new("dataset-files");
        std::fs::create_dir_all(dir.join("folder.jpg")).unwrap();
        std::fs::create_dir_all(dir.join("inner")).unwrap();
        for f in [
            "Image_01.jpg",
            "image-02.PNG",
            "nul_0.jpg",
            "x.jpg",
            "a b.jpg",
            "inner/deep_1.jpg",
            "b.XML",
            "a.xml",
        ] {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        let asked = [
            "Image_01.jpg",
            "image_01.jpg",
            "IMAGE_01.JPG",
            "image-02.PNG",
            "image-02.png",
            "missing.jpg",
            "x.jpg",
            "y.jpg",
            "nul.jpg",
            "a b.jpg",
            "a c.jpg",
            "folder.jpg",
            "inner/deep_1.jpg",
            "inner/deep_2.jpg",
            "Image_01.jpg.",
            "IMAGE_~1.JPG",
            "Image_01",
        ];
        let check = |listed: bool| {
            let folder = Folder {
                path: dir.path().to_path_buf(),
                names: listed.then(|| Arc::new(Names::list(dir.path()).unwrap())),
            };
            for name in asked {
                let want = Some(dir.join(name)).filter(|p| p.is_file());
                assert_eq!(folder.file(Path::new(name)), want, "{name} listed {listed}");
            }
            folder.names
        };
        assert!(check(false).is_none());
        let names = check(true).unwrap();
        assert_eq!(names.has_file(Path::new("Image_01.jpg")), Some(true));
        assert_eq!(names.has_file(Path::new("missing.jpg")), Some(false));
        for unsure in ["image_01.jpg", "x.jpg", "folder.jpg", "inner/deep_1.jpg", "Image_01.jpg."] {
            assert_eq!(names.has_file(Path::new(unsure)), None, "{unsure}");
        }
        std::fs::write(dir.join("é.jpg"), b"x").unwrap();
        assert_eq!(check(true).unwrap().has_file(Path::new("missing.jpg")), None);

        assert_eq!(files_with_ext(dir.path(), &["xml"]), [dir.join("a.xml"), dir.join("b.XML")]);
        assert!(files_with_ext(&dir.join("absent"), &["xml"]).is_empty());
        let folders = Folders { list: true, known: Mutex::default() };
        assert!(folders.get(&dir.join("absent")).is_none() && folders.get(&dir.join("inner")).is_some());
        assert!(folders.get(&dir.join("inner")).unwrap().names.is_some());
    }
}
