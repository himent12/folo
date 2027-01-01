//! Whether a run's command still loads the weights files that the run loaded (docs/FORMAT.md, "Weights files a run
//! used"). The command names them, and another file can have taken the name since.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use folo_api::weights::{Published, find};

use crate::engine::FileKey;
use crate::label::dataset::sha256_file;

/// The start weights that a run's command names.
pub(crate) enum Start<'a> {
    /// As `folo train` reads it: a file, or else published weights.
    Local(&'a str),
    /// For `folo train --cloud`: a model of this server, and its file if the server has it. A local file never counts.
    Model(&'a str, Option<PathBuf>),
}

/// The SHA-256 of weights files. A file is read again only when its size or its time of change differs.
#[derive(Default)]
pub(crate) struct Digests(Mutex<HashMap<PathBuf, (FileKey, String)>>);

impl Digests {
    /// Of a regular file. Opening a named pipe would wait for a writer, and the command refuses anything else too.
    fn of(&self, path: &Path) -> Option<String> {
        if !path.is_file() {
            return None;
        }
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

    /// Of published weights in `cache`, the folder that `folo weights pull` fills. What is not there yet counts as the
    /// published file. `None` if something is there that cannot be read.
    fn published(&self, p: &Published, cache: Option<&Path>) -> Option<String> {
        let path = cache?.join(p.asset);
        if matches!(path.try_exists(), Ok(false)) { Some(p.sha256.into()) } else { self.of(&path) }
    }

    /// Of the file that `folo train` loads for `name`. `None` for a file that is not there: the command stops and says
    /// so itself.
    fn local(&self, name: &str, cache: Option<&Path>) -> Option<String> {
        match find(name) {
            Some(p) if !Path::new(name).is_file() => self.published(p, cache),
            _ => self.of(Path::new(name)),
        }
    }
}

/// What the user should know about the command of the run in `run_dir`: it loads other files than the run did, or leaves
/// one out. `None` if they are the same, or if the run did not record them.
pub(crate) fn files_warning(
    run_dir: &Path,
    start: Option<Start<'_>>,
    cache: Option<&Path>,
    digests: &Digests,
) -> Option<String> {
    let (train, files) = super::recorded(run_dir)?;
    let files = files?;
    let short = |sha256: &str| sha256.get(..8).unwrap_or(sha256).to_string();
    let other = |name: &str, now: Option<String>, then: &str, advice: &str| {
        let now = now.filter(|now| now != then)?;
        Some(format!(
            "{name} is not the file this run used (SHA-256 {} now, {} then), so the result will differ. Put the \
             earlier file back{advice}.",
            short(&now),
            short(then)
        ))
    };
    let mut out = Vec::new();
    // `none` stands for random weights.
    if files.weights != "none" {
        out.extend(match start {
            Some(Start::Local(name)) => {
                let now = digests.local(name, cache);
                other(name, now, &files.weights, " or pass its path with --weights")
            }
            Some(Start::Model(id, file)) => {
                let now = match (file, find(id)) {
                    (Some(file), _) => digests.of(&file),
                    (None, published) => published.and_then(|p| digests.published(p, cache)),
                };
                other(id, now, &files.weights, "")
            }
            None => Some(format!(
                "This run started from weights that the command does not name (SHA-256 {}). Add them with --weights.",
                short(&files.weights)
            )),
        });
    }
    let teacher = train["distill"]["teacher"].as_str().unwrap_or_default();
    if !teacher.is_empty() {
        // As `folo train` reads it: one name keeps its spaces.
        let names: Vec<&str> = if Path::new(teacher).is_file() || !teacher.contains(',') {
            vec![teacher]
        } else {
            teacher.split(',').map(str::trim).collect()
        };
        let now: Vec<Option<String>> = names.iter().map(|name| digests.local(name, cache)).collect();
        if names.len() == files.teachers.len() {
            let advice = " or pass its path with --teacher";
            let pairs = names.iter().zip(now).zip(&files.teachers);
            out.extend(pairs.filter_map(|((name, now), then)| other(name, now, then, advice)));
        } else if now.iter().all(Option::is_some) {
            // A file with a comma in its name came or went, and the setting is read as another list.
            out.push(format!(
                "--teacher {teacher} names {} files now, and this run used {}, so the result will differ.",
                names.len(),
                files.teachers.len()
            ));
        }
    }
    if !files.earlier_teachers.is_empty() {
        let earlier: Vec<String> = files.earlier_teachers.iter().map(|s| short(s)).collect();
        out.push(format!(
            "This run changed its teacher on the way (SHA-256 {} before), so no single command repeats it.",
            earlier.join(", ")
        ));
    }
    (!out.is_empty()).then(|| out.join(" "))
}

#[cfg(test)]
mod tests {
    use folo_test_support::TestDir;
    use serde_json::{Value, json};

    use super::*;
    use crate::label::dataset::sha256_bytes;

    /// The warning of a run in `dir` that recorded `files` and `teacher`, with `dir/cache` for published weights.
    fn warning(dir: &Path, start: Option<Start<'_>>, teacher: &str, files: Value) -> Option<String> {
        let config = json!({ "train": { "distill": { "teacher": teacher } }, "source_sha256": files });
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        files_warning(dir, start, Some(&dir.join("cache")), &Digests::default())
    }

    #[test]
    fn a_cloud_command_never_takes_a_local_file_for_a_model() {
        let dir = TestDir::new("cli-sources-cloud");
        let (local, model) = (dir.join("local.folo"), dir.join("model.folo"));
        std::fs::write(&local, "local").unwrap();
        std::fs::write(&model, "model").unwrap();
        // The model has the name of the local file, as `folo-n` in the working folder would have.
        let id = folo_api::json::path(&local);
        let run = |used: &str, start| {
            warning(
                dir.path(),
                Some(start),
                "",
                json!({ "weights": sha256_bytes(used.as_bytes()), "teachers": [] }),
            )
        };
        assert_eq!(run("model", Start::Model(&id, Some(model.clone()))), None);
        assert_eq!(run("local", Start::Local(&id)), None);
        let text = run("local", Start::Model(&id, Some(model.clone()))).unwrap();
        assert!(text.ends_with("so the result will differ. Put the earlier file back."), "{text}");
        let text = run("model", Start::Local(&id)).unwrap();
        assert!(text.ends_with("Put the earlier file back or pass its path with --weights."), "{text}");
        // A model that is gone stops the command.
        assert_eq!(run("local", Start::Model("m_gone", None)), None);
    }

    #[test]
    fn only_regular_files_are_read() {
        let dir = TestDir::new("cli-sources-regular");
        let asset = dir.join("cache").join(find("folo-n").unwrap().asset);
        std::fs::create_dir_all(dir.join("cache")).unwrap();
        let run = || {
            let used = json!({ "weights": sha256_bytes(b"used"), "teachers": [] });
            warning(dir.path(), Some(Start::Local("folo-n")), "", used)
        };
        assert!(run().unwrap().starts_with("folo-n is not the file this run used"));
        std::fs::create_dir(&asset).unwrap();
        assert_eq!(run(), None, "a folder");
        #[cfg(unix)]
        {
            std::fs::remove_dir(&asset).unwrap();
            assert!(std::process::Command::new("mkfifo").arg(&asset).status().unwrap().success());
            assert_eq!(run(), None, "a named pipe");
        }
    }

    #[test]
    fn a_teacher_list_of_another_length_is_noticed() {
        let dir = TestDir::new("cli-sources-teachers");
        let (one, first) = (dir.join("a.folo,folo-n"), dir.join("a.folo"));
        std::fs::write(&one, "teacher").unwrap();
        let teacher = folo_api::json::path(&one);
        let run = |teacher: &str| {
            let used = json!({ "weights": "none", "teachers": [sha256_bytes(b"teacher")] });
            warning(dir.path(), None, teacher, used)
        };
        assert_eq!(run(&teacher), None);
        // The first file of the new list even has the content of the one teacher.
        std::fs::rename(&one, &first).unwrap();
        let want =
            format!("--teacher {teacher} names 2 files now, and this run used 1, so the result will differ.");
        assert_eq!(run(&teacher), Some(want));
        std::fs::remove_file(&first).unwrap();
        assert_eq!(run(&teacher), None, "the command stops");
        // One name keeps its spaces, and no file has this one. Windows leaves the last space out.
        #[cfg(unix)]
        {
            std::fs::write(&first, "another").unwrap();
            assert_eq!(run(&format!("{} ", folo_api::json::path(&first))), None);
        }
    }
}
