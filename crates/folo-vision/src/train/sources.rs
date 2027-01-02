//! Which files a run took weights from: the SHA-256 of its start weights and of its teachers.

use std::path::PathBuf;

use folo_nn::io::ModelFile;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{LogLevel, SOURCES_KEY, Trainer};
use crate::error::{Error, Result};
use crate::preset::coco::sha256_hex;

/// [`SourceFiles::weights`] of a run that started from random weights.
pub(super) const NONE: &str = "none";

crate::pub_structs! {
    /// The weights files a run used, each as the SHA-256 (lowercase hex) of the bytes that were loaded.
    ///
    /// Stored as [`SOURCES_KEY`] in `folo.train` and `config.json`. A run without the key did not record its files.
    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    pub struct SourceFiles {
        pub weights: String => "The start weights, or `none` for random weights.",
        pub teachers: Vec<String> => "The teachers in their order. Empty without one.",
        @skip("Vec::is_empty") pub earlier_teachers: Vec<String> => "Teachers of earlier epochs that a resume replaced or dropped.",
    }
}

/// The digest of the bytes `file` was opened with.
pub(super) fn digest(file: &ModelFile) -> String {
    sha256_hex(file.raw_bytes())
}

impl SourceFiles {
    fn new(weights: Option<&ModelFile>, teachers: Vec<String>) -> Self {
        Self { weights: weights.map_or_else(|| NONE.into(), digest), teachers, earlier_teachers: Vec::new() }
    }

    /// The record in a checkpoint's `folo.train`, `None` if it has none.
    fn read(train: &Value, shown: &str) -> Result<Option<Self>> {
        let Some(v) = train.get(SOURCES_KEY) else { return Ok(None) };
        let hex = |s: &String| s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
        serde_json::from_value::<Self>(v.clone())
            .ok()
            .filter(|s| {
                (s.weights == NONE || hex(&s.weights))
                    && s.teachers.iter().chain(&s.earlier_teachers).all(hex)
            })
            .map(Some)
            .ok_or_else(|| Error::Config(format!("{shown}: invalid folo.train.{SOURCES_KEY}")))
    }

    /// The record of a resumed run that loaded `teachers`. Other files than before need `new_teacher`.
    fn resumed(mut self, teachers: Vec<String>, new_teacher: bool) -> Result<Self> {
        if teachers == self.teachers {
            return Ok(self);
        }
        config_error_if!(
            !new_teacher,
            "the teacher file (distill.teacher) is not the one this run used so far (sha256 {} then, {} now), so the \
             training target would change halfway. Restore that file, or name the teacher again with --teacher to \
             continue with the new one",
            self.teachers.join(", "),
            teachers.join(", ")
        );
        for old in std::mem::replace(&mut self.teachers, teachers) {
            if !self.teachers.contains(&old) && !self.earlier_teachers.contains(&old) {
                self.earlier_teachers.push(old);
            }
        }
        Ok(self)
    }
}

impl Trainer {
    crate::short_fns!(
        pub(super) fn teacher_sha256(&self) -> Vec<String> => self.teacher.as_ref().map_or_else(Vec::new, |t| t.sha256().to_vec());
        pub(super) fn same_files(&self, other: &Self) -> bool => self.sources == other.sources && self.teacher_sha256() == other.teacher_sha256() => "Whether `other` loaded the same files. Also compares the teachers when the run has no record of them.";
        pub(super) fn record_sources(&mut self, weights: Option<&(PathBuf, ModelFile)>) => { self.sources = Some(SourceFiles::new(weights.map(|(_, file)| file), self.teacher_sha256())); self.weights_file = weights.map(|(path, _)| path.clone()); } => "Records the files of a new run.";
    );

    /// Takes over the record of the checkpoint `shown` with the settings `train`, and compares the teachers with it.
    /// `new_teacher`: see [`super::ResumeOverrides::new_teacher`].
    pub(super) fn resume_sources(&mut self, train: &Value, new_teacher: bool, shown: &str) -> Result<()> {
        let stored = train["distill"]["teacher"].as_str().unwrap_or_default();
        let new_teacher = new_teacher || self.cfg.distill.as_ref().map_or("", |d| &d.teacher) != stored;
        self.sources = SourceFiles::read(train, shown)?
            .map(|s| s.resumed(self.teacher_sha256(), new_teacher))
            .transpose()?;
        if self.sources.is_none() && self.teacher.is_some() {
            self.pending_logs.push((
                LogLevel::Info,
                format!(
                    "{shown} does not say which teacher file it used, so a changed teacher would go unnoticed"
                ),
            ));
        }
        Ok(())
    }
}
