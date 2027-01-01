//! Whether a run's command still loads the weights files that the run loaded (docs/FORMAT.md, "Weights files a run
//! used"). The command names them, and another file can have taken the name since.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::engine::FileKey;
use crate::label::dataset::sha256_file;

/// The SHA-256 of weights files. A file is read again only when its size or its time of change differs.
#[derive(Default)]
pub(crate) struct Digests(Mutex<HashMap<PathBuf, (FileKey, String)>>);

impl Digests {
    fn of(&self, path: &Path) -> Option<String> {
        let key = FileKey::of(path).ok()?;
        if let Some((known, sha256)) = self.0.lock().unwrap().get(path)
            && *known == key
        {
            return Some(sha256.clone());
        }
        let sha256 = sha256_file(path).ok()?;
        self.0.lock().unwrap().insert(path.to_path_buf(), (key, sha256.clone()));
        Some(sha256)
    }

    /// Of the file that `folo train` loads for `name`, a path or published weights. `cache` is the folder that
    /// `folo weights pull` fills. `None` for a file that is not there: the command stops and says so itself.
    fn loaded(&self, name: &str, cache: Option<&Path>) -> Option<String> {
        match folo_api::weights::find(name) {
            Some(p) if !Path::new(name).is_file() => {
                cache.and_then(|dir| self.of(&dir.join(p.asset))).or_else(|| Some(p.sha256.into()))
            }
            _ => self.of(Path::new(name)),
        }
    }
}

/// What the user should know about the command of the run in `run_dir`, which starts from `weights`: it loads other
/// files than the run did, or leaves one out. `None` if they are the same or the run did not record them.
pub(crate) fn files_warning(
    run_dir: &Path,
    weights: Option<&str>,
    cache: Option<&Path>,
    digests: &Digests,
) -> Option<String> {
    let (train, files) = super::recorded(run_dir)?;
    let files = files?;
    let short = |sha256: &str| sha256.get(..8).unwrap_or(sha256).to_string();
    let other = |name: &str, then: &str, flag: &str| {
        let now = digests.loaded(name, cache).filter(|now| now != then)?;
        Some(format!(
            "{name} is not the file this run used (SHA-256 {} now, {} then), so the result will differ. Put the \
             earlier file back or pass its path with {flag}.",
            short(&now),
            short(then)
        ))
    };
    let mut out = Vec::new();
    // `none` stands for random weights.
    if files.weights != "none" {
        out.extend(match weights {
            Some(name) => other(name, &files.weights, "--weights"),
            None => Some(format!(
                "This run started from weights that the command does not name (SHA-256 {}). Add them with --weights.",
                short(&files.weights)
            )),
        });
    }
    let teacher = train["distill"]["teacher"].as_str().unwrap_or_default();
    let teachers: Vec<&str> = if Path::new(teacher).is_file() {
        vec![teacher]
    } else {
        teacher.split(',').map(str::trim).collect()
    };
    out.extend(
        teachers.iter().zip(&files.teachers).filter_map(|(name, then)| other(name, then, "--teacher")),
    );
    if !files.earlier_teachers.is_empty() {
        let earlier: Vec<String> = files.earlier_teachers.iter().map(|s| short(s)).collect();
        out.push(format!(
            "This run changed its teacher on the way (SHA-256 {} before), so no single command repeats it.",
            earlier.join(", ")
        ));
    }
    (!out.is_empty()).then(|| out.join(" "))
}
