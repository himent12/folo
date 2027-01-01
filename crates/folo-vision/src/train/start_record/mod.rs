//! The start record ([`TrainConfig::start_record`]): what a run read and what it started from, in [`START_RECORD_DIR`]
//! of the run folder. A new run writes it before its first step, a resumed one compares itself with it. Every weights
//! file of the run names it ([`Metadata::START_RECORD`]). docs/FORMAT.md describes the files.

mod inputs;

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use folo_data::CacheMode;
use folo_nn::io::Metadata;
use folo_nn::io::safetensors::Container;
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::sources::NONE;
use super::{LogLevel, TrainConfig, TrainData, TrainOptions, Trainer, rfc3339_now};
use crate::error::{Error, Result};
use crate::preset::coco::sha256_hex;
use inputs::Inputs;

/// The folder of the start record in a run folder.
pub const START_RECORD_DIR: &str = "start";

const RECORD: &str = "record.json";
const INPUTS: &str = "inputs.sha256";
const TRAIN: &str = "train.txt";
const VAL: &str = "val.txt";
const INITIAL: &str = "initial.folo";
const FORMAT: &str = "folo-start-record";

/// A file named in the record: its name without the folder, and the SHA-256 of its content.
#[derive(Debug, PartialEq, Eq, Serialize)]
struct Named {
    file: String,
    sha256: String,
}

impl Named {
    /// Reads and hashes `content`, which the record calls `file`.
    fn read(file: String, content: &Path) -> Result<Self> {
        let hash = || -> std::io::Result<String> {
            let mut from = std::fs::File::open(content)?;
            let (mut sha, mut buf) = (Sha256::new(), vec![0; 1 << 20]);
            while let n @ 1.. = from.read(&mut buf)? {
                sha.update(&buf[..n]);
            }
            Ok(hex(&sha.finalize()))
        };
        Ok(Named { file, sha256: hash().map_err(|e| Error::io(content, e))? })
    }
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// The last part of `path`. Only `/` and paths that end in `..` have none.
fn file_name(path: &Path) -> String {
    path.file_name().map_or("?".into(), |name| name.to_string_lossy().into_owned())
}

/// Refuses an image cache that a run with [`TrainConfig::start_record`] cannot use. The trainer does that too. A program
/// can ask before it reads a whole dataset for the record.
pub fn check_start_record_cache(cache: CacheMode) -> Result<()> {
    config_error_if!(
        cache == CacheMode::Disk,
        "start_record does not work with --cache disk, which notices a changed image only by its length and time; use \
         --cache ram or none"
    );
    Ok(())
}

/// Checks early what a run with [`TrainConfig::start_record`] needs.
pub(super) fn check_setup(cfg: &TrainConfig, data: &TrainData, opts: &TrainOptions) -> Result<()> {
    if !cfg.start_record {
        return Ok(());
    }
    // The other workers of a local swarm have no run folder.
    let leads = opts.swarm.as_ref().is_none_or(|s| s.rank() == 0);
    config_error_if!(leads && opts.run_dir.is_none(), "start_record needs a run folder");
    check_start_record_cache(opts.cache)?;
    let together = match (data.train.file_log(), data.val.file_log()) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (Some(_), None) => data.val.is_empty(),
        _ => false,
    };
    config_error_if!(
        !together,
        "a run with start_record needs a dataset of image files that folo_data::open_recorded opened, with its training \
         and validation images; `folo train` does that"
    );
    Ok(())
}

/// Removes what names places of this machine: where the dataset, teachers and features are, and where trackers report to.
fn without_places(train: &mut Value) {
    for (object, keys) in [("", &["dataset", "trackers"][..]), ("/distill", &["teacher", "vfm_dir"])] {
        if let Some(o) = train.pointer_mut(object).and_then(Value::as_object_mut) {
            keys.iter().for_each(|k| drop(o.remove(*k)));
        }
    }
}

/// The number of tensors in a `.folo` file and one SHA-256 over all of them. Unlike the file's own digest it does not
/// depend on the header, which has the time of writing. In the order of their names, each tensor adds its name, type and
/// dimensions, each followed by a zero byte, and then its data.
pub(super) fn tensors_sha256(file: &[u8]) -> Result<(usize, String)> {
    let container = Container::parse(file)?;
    let mut tensors: Vec<_> = container.tensors.iter().collect();
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    let mut sha = Sha256::new();
    for t in &tensors {
        let dims: Vec<String> = t.shape.iter().map(ToString::to_string).collect();
        sha.update(format!("{}\0{}\0{}\0", t.name, t.dtype.as_str(), dims.join(",")));
        sha.update(container.data(file, t));
    }
    Ok((tensors.len(), hex(&sha.finalize())))
}

/// The program that is running.
fn program() -> Result<Named> {
    let path = std::env::current_exe().map_err(|e| Error::io("the running program", e))?;
    // Also right when somebody has replaced the file since.
    let running = if cfg!(target_os = "linux") { Path::new("/proc/self/exe") } else { &path };
    Named::read(file_name(&path), running)
}

fn or_none<T: Serialize>(files: &[T]) -> Value {
    if files.is_empty() { json!(NONE) } else { json!(files) }
}

impl Trainer {
    /// Before the first step: writes the start record of a new run, or compares a resumed run with its own.
    pub(super) fn keep_start_record(&mut self) -> Result<()> {
        let entry = self.extra_meta.get(Metadata::START_RECORD).cloned();
        if !self.cfg.start_record {
            // A version of FOLO without this setting resumed the run and compared nothing.
            if self.extra_meta.remove(Metadata::START_RECORD).is_some() {
                self.pending_logs.push((
                    LogLevel::Warn,
                    "this run was continued without comparing it with its start record, so its weights files no longer \
                     name the record"
                        .into(),
                ));
            }
            return Ok(());
        }
        let dir = self.opts_dir.as_ref().expect("checked at setup").join(START_RECORD_DIR);
        // A file says `none` for its start weights only if the run had none.
        let scratch = self.sources.as_ref().is_some_and(|s| s.weights == NONE);
        config_error_if!(
            scratch == self.cfg.transfer,
            "the run has transfer={} but its start weights are {}, so a start record would be wrong",
            self.cfg.transfer,
            self.sources.as_ref().map_or("unknown", |s| &s.weights)
        );
        let inputs = Inputs::of(&self.data)?;
        match entry {
            Some(entry) => self.compare_start_record(&dir, &entry, &inputs),
            None => {
                config_error_if!(
                    self.epoch > 0 || self.last_saved.is_some(),
                    "this checkpoint has start_record but does not name its start record, and a record cannot be made \
                     after the start"
                );
                self.write_start_record(&dir, &inputs)
            }
        }
    }

    /// Adds the run's start record to the header of a weights file. Checkpoints have it with the other extra entries.
    pub(super) fn name_start_record(&self, extra: &mut BTreeMap<String, String>) {
        let key = Metadata::START_RECORD;
        extra.extend(self.extra_meta.get(key).map(|v| (key.to_string(), v.clone())));
    }

    fn write_start_record(&mut self, dir: &Path, inputs: &Inputs) -> Result<()> {
        std::fs::create_dir(dir).map_err(|e| Error::io(dir, e))?;
        let write = |name: &str, content: &str| {
            let path = dir.join(name);
            std::fs::write(&path, content).map_err(|e| Error::io(&path, e))
        };
        for (name, content, _) in inputs.files() {
            write(name, content)?;
        }

        let (mut header, tensors) = self.checkpoint_snapshot()?;
        let mut train: Value = serde_json::from_str(&header["folo.train"]).expect("config serialises");
        without_places(&mut train);
        header.insert("folo.train".into(), train.to_string());
        let initial = dir.join(INITIAL);
        folo_nn::io::write_checkpoint(&initial, &header, &tensors)?;
        drop(tensors);
        let initial = std::fs::read(&initial).map_err(|e| Error::io(&initial, e))?;
        let (count, tensors_sha256) = tensors_sha256(&initial)?;

        let mut settings = serde_json::to_value(&self.cfg).expect("config serialises");
        without_places(&mut settings);
        let program = program()?;
        let version = self.program.as_deref().unwrap_or(env!("CARGO_PKG_VERSION"));
        let weights = match &self.weights_file {
            Some(path) => json!(Named { file: file_name(path), sha256: self.start_weights().into() }),
            None => json!(NONE),
        };
        let record = json!({
            "format": FORMAT,
            "version": 1,
            "created": rfc3339_now(),
            "run": self.cfg.name,
            "program": { "version": version, "file": program.file, "sha256": program.sha256 },
            "seed": self.cfg.seed,
            "settings": settings,
            "classes": self.data.classes,
            "outside": {
                "weights": weights,
                "teachers": or_none(&self.teacher_files()?),
                "features": or_none(&self.feature_files()?),
                "matched_features": self.matched_features(),
            },
            "data": inputs.summary(),
            "start": {
                "epoch": self.epoch,
                "file_sha256": sha256_hex(&initial),
                "tensors": count,
                "tensors_sha256": tensors_sha256,
            },
        });
        let text = serde_json::to_string_pretty(&record).expect("record serialises") + "\n";
        write(RECORD, &text)?;
        let entry = sha256_hex(text.as_bytes());
        self.pending_logs.push((
            LogLevel::Info,
            format!(
                "start record: {} of {} and the initial state are in {}; the weights files of this run name it \
                 (sha256 {entry})",
                RECORD,
                inputs.count(),
                folo_api::json::path(dir),
            ),
        ));
        self.extra_meta.insert(Metadata::START_RECORD.into(), entry);
        Ok(())
    }

    /// Compares a resumed run with the record in `dir`, whose SHA-256 has to be `entry`.
    fn compare_start_record(&mut self, dir: &Path, entry: &str, inputs: &Inputs) -> Result<()> {
        let read = |name: &str| -> Result<(PathBuf, Vec<u8>)> {
            let path = dir.join(name);
            let bytes = std::fs::read(&path).map_err(|e| {
                Error::Config(format!(
                    "this run has a start record and cannot go on without it: {}: {e}",
                    folo_api::json::path(&path)
                ))
            })?;
            Ok((path, bytes))
        };
        let changed = |path: &Path| {
            Error::Config(format!(
                "{} is not the file that this run wrote when it started, so it no longer shows what the run was trained \
                 on. Restore it, or start a new run",
                folo_api::json::path(path)
            ))
        };
        let (path, bytes) = read(RECORD)?;
        if sha256_hex(&bytes) != entry {
            return Err(changed(&path));
        }
        let record: Value = serde_json::from_slice(&bytes).map_err(|_| changed(&path))?;
        config_error_if!(
            record["version"] != 1,
            "{} has version {}, which this version of FOLO does not know",
            folo_api::json::path(&path),
            record["version"]
        );

        let (path, bytes) = read(INITIAL)?;
        if record["start"]["file_sha256"] != sha256_hex(&bytes) {
            return Err(changed(&path));
        }
        for (name, now, key) in inputs.files() {
            let (path, then) = read(name)?;
            if record.pointer(key).and_then(Value::as_str) != Some(&sha256_hex(&then)) {
                return Err(changed(&path));
            }
            if then != now.as_bytes() {
                let what = inputs::first_difference(name == INPUTS, &String::from_utf8_lossy(&then), now);
                return Err(Error::Dataset(format!(
                    "the dataset is not the one this run started with: {what} ({})",
                    folo_api::json::path(&path)
                )));
            }
        }
        if let Some(name) = inputs.other_description(&record["data"]["about"]) {
            return Err(Error::Dataset(format!(
                "the dataset is not the one this run started with: {name} has other content or another name"
            )));
        }

        let digests = |v: &Value| -> Vec<String> {
            let files = v.as_array().map_or(&[][..], |a| a);
            files.iter().map(|f| f["sha256"].as_str().unwrap_or_default().to_string()).collect()
        };
        let outside = &record["outside"];
        let weights = outside["weights"]["sha256"].as_str().unwrap_or(NONE);
        let features: Vec<String> = self.feature_files()?.into_iter().map(|f| f.sha256).collect();
        for (what, same) in [
            ("start weights", weights == self.start_weights()),
            ("teachers", digests(&outside["teachers"]) == self.teacher_sha256()),
            ("cached features (distill.vfm_dir)", digests(&outside["features"]) == features),
        ] {
            config_error_if!(
                !same,
                "the {what} of this run are not those in its start record ({}); a run with start_record keeps them",
                folo_api::json::path(dir.join(RECORD))
            );
        }
        config_error_if!(
            outside["matched_features"] != self.matched_features(),
            "the training images get other cached features than at the start of this run ({}), although no file has \
             changed. An image finds its features by the end of its path, so put the dataset back into a folder of the \
             same name",
            folo_api::json::path(dir.join(RECORD))
        );
        if record["program"]["sha256"] != program()?.sha256 {
            self.pending_logs.push((
                LogLevel::Warn,
                "another program than the one in the start record continues this run".into(),
            ));
        }
        self.pending_logs.push((
            LogLevel::Info,
            format!("start record: {} are unchanged since the start of the run", inputs.count()),
        ));
        Ok(())
    }

    /// The SHA-256 of the start weights, or `none`.
    fn start_weights(&self) -> &str {
        self.sources.as_ref().map_or(NONE, |s| &s.weights)
    }

    fn teacher_files(&self) -> Result<Vec<Named>> {
        let Some(distill) = self.cfg.distill.as_ref().filter(|d| d.has_teacher()) else {
            return Ok(Vec::new());
        };
        let paths = super::resolve_teachers(&distill.teacher)?;
        Ok(paths
            .iter()
            .zip(self.teacher_sha256())
            .map(|(p, sha256)| Named { file: file_name(p), sha256 })
            .collect())
    }

    /// The files of the cached features, as the loader has them open.
    fn feature_files(&self) -> Result<Vec<Named>> {
        let Some(store) = &self.loader.config().vfm else { return Ok(Vec::new()) };
        let banks = store.dirs().into_iter().zip(store.sha256()?);
        let files = banks.flat_map(|(dir, [meta, features])| {
            [("meta.json", meta), ("features.bin", features)]
                .map(|(f, sha)| Named { file: format!("{}/{f}", file_name(dir)), sha256: hex(&sha) })
        });
        Ok(files.collect())
    }

    /// Which cached features each training image has. That can depend on the folders above the dataset, which are not in
    /// the record.
    fn matched_features(&self) -> Value {
        let Some(slots) = self.loader.vfm_slots() else { return json!(NONE) };
        let line = |slot: &Option<folo_data::VfmLoc>| {
            slot.map_or("-\n".into(), |at| format!("{} {}\n", at.bank, at.slot))
        };
        let lines: String = slots.iter().map(line).collect();
        json!({ "images": slots.iter().flatten().count(), "sha256": sha256_hex(lines.as_bytes()) })
    }
}
