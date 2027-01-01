//! Atomic output files, written to a sibling `.folo-<pid>-<n>.tmp` file through its exclusively created handle.
//! `OutputFile` (`export`, `quantize`, `bench compare`) never overwrites: it publishes with `publish_new` /
//! `publish_free`. `StagedFile` (`predict --save`) replaces its destination when published and is removed otherwise.
//! `write_atomic` stages and publishes in one call, and `parent_dir` is the folder a path's temporary file goes to.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use folo_vision::train::{Reads, check_weights};

use crate::output::{CliError, ExitCode};

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

/// Create a unique temporary output and return its path and handle, skipping the reserved name.
pub(crate) fn create_temp_file_with(
    dir: &Path,
    skip_name: Option<&str>,
    next: &AtomicU64,
) -> std::io::Result<(PathBuf, std::fs::File)> {
    loop {
        let n = next.fetch_add(1, Ordering::Relaxed);
        let name = format!("{}{}-{n}.tmp", folo_nn::io::TEMP_PREFIX, std::process::id());
        if skip_name.is_some_and(|s| s == name.to_lowercase()) {
            continue;
        }
        let candidate = dir.join(&name);
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&candidate) {
            Ok(f) => return Ok((candidate, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
}

/// `path`'s folder. A bare name has an empty parent, which file system calls reject, so it gives `.`.
pub(crate) fn parent_dir(path: &Path) -> &Path {
    path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

/// Creates `path`'s parent directory when non-empty.
pub(crate) fn ensure_parent(path: &Path) -> std::io::Result<()> {
    match path.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(parent) => std::fs::create_dir_all(parent),
        None => Ok(()),
    }
}

/// Synced bytes in a temporary file next to their destination, removed on drop unless published.
pub(crate) struct StagedFile {
    tmp: PathBuf,
    published: bool,
}

impl StagedFile {
    /// Writes and syncs `bytes` to a unique short-named sibling of `dst`.
    pub(crate) fn write(dst: &Path, bytes: &[u8]) -> std::io::Result<Self> {
        Self::write_with(dst, bytes, &NEXT_TEMP)
    }

    fn write_with(dst: &Path, bytes: &[u8], next: &AtomicU64) -> std::io::Result<Self> {
        let name = dst.file_name().map(|n| n.to_string_lossy().to_lowercase());
        let (tmp, mut file) = create_temp_file_with(parent_dir(dst), name.as_deref(), next)?;
        let staged = Self { tmp, published: false };
        let written = file.write_all(bytes).and_then(|()| file.sync_all());
        // Close the file before `staged` can remove or rename it.
        drop(file);
        written.map(|()| staged)
    }

    /// Atomically renames the file over `dst`.
    pub(crate) fn publish(mut self, dst: &Path) -> std::io::Result<()> {
        folo_nn::io::rename_over(&self.tmp, dst)?;
        self.published = true;
        Ok(())
    }
}

impl Drop for StagedFile {
    fn drop(&mut self) {
        if !self.published {
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

/// Atomically writes `bytes` to `dst`, replacing an existing file.
pub(crate) fn write_atomic(dst: &Path, bytes: &[u8]) -> std::io::Result<()> {
    StagedFile::write(dst, bytes)?.publish(dst)
}

/// Sorted file names in `dir`, for unit tests verifying atomic temp-file cleanup.
#[cfg(test)]
pub(crate) fn dir_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn create_temp_file(dir: &Path, skip_name: Option<&str>) -> std::io::Result<(PathBuf, std::fs::File)> {
    create_temp_file_with(dir, skip_name, &NEXT_TEMP)
}

/// An output file staged in a sibling temp file and published atomically without overwriting existing files.
pub(crate) struct OutputFile {
    command: &'static str,
    given: Option<PathBuf>,
    has_model: bool,
    model: PathBuf,
    suffix: &'static str,
    ext: &'static str,
    tmp: PathBuf,
    file: Option<std::fs::File>,
}

impl OutputFile {
    /// Stages an output file at `output` or a free `<stem><suffix>.<ext>` name next to `model`.
    pub(crate) fn new(
        command: &'static str,
        model: &Path,
        output: Option<PathBuf>,
        suffix: &'static str,
        ext: &'static str,
    ) -> Result<OutputFile, CliError> {
        if let Some(o) = &output {
            if crate::serve_lock::same_dir(o, model) {
                return Err(CliError::new(ExitCode::Usage, "usage", "--output must differ from --model"));
            }
            check_target(command, o, true)?;
        }
        Self::create(command, output, true, model.to_path_buf(), suffix, ext)
    }

    /// Stages an explicit output file for a command without `--model` (e.g. `folo bench compare --out`).
    pub(crate) fn new_explicit(command: &'static str, output: PathBuf) -> Result<OutputFile, CliError> {
        if output.as_os_str().is_empty() {
            return Err(CliError::new(ExitCode::Usage, "usage", "--out path must not be empty"));
        }
        check_target(command, &output, false)?;
        Self::create(command, Some(output), false, PathBuf::new(), "", "")
    }

    /// Stage an explicit output and atomically publish it, protecting the input files even
    /// when creating missing directories makes a path containing `..` resolve to an input.
    pub(crate) fn write_explicit(
        command: &'static str,
        path: &Path,
        overwrite: bool,
        protected: &[Option<&Path>],
        write: impl FnOnce(&mut std::io::BufWriter<std::fs::File>) -> Result<(), CliError>,
    ) -> Result<(), CliError> {
        let exists = || {
            CliError::new(
                ExitCode::Runtime,
                "output_exists",
                format!("{} exists", folo_api::json::path(path)),
            )
            .hint("pass --overwrite to replace the output or choose another path")
        };
        if !overwrite && std::fs::symlink_metadata(path).is_ok() {
            return Err(exists());
        }
        ensure_parent(path).map_err(|e| io_error(path, e))?;
        let check_inputs = || {
            if protected.iter().flatten().any(|input| crate::serve_lock::same_dir(path, input)) {
                return Err(crate::output::usage_err(
                    "--output must differ from the input weights and table paths",
                ));
            }
            Ok(())
        };
        check_inputs()?;
        let mut output = Self::create(command, Some(path.to_owned()), false, PathBuf::new(), "", "")?;
        output.write_with(write)?;
        if overwrite {
            check_inputs()?;
            folo_nn::io::rename_over(output.tmp(), path)
        } else {
            folo_nn::io::publish_new(output.tmp(), path)
        }
        .map_err(|e| {
            if !overwrite && e.kind() == std::io::ErrorKind::AlreadyExists {
                exists()
            } else {
                io_error(path, e)
            }
        })
    }

    fn create(
        command: &'static str,
        given: Option<PathBuf>,
        has_model: bool,
        model: PathBuf,
        suffix: &'static str,
        ext: &'static str,
    ) -> Result<OutputFile, CliError> {
        let mut out =
            OutputFile { command, given, has_model, model, suffix, ext, tmp: PathBuf::new(), file: None };
        let first = out.name(1);
        let first_name = first.file_name().map(|n| n.to_string_lossy().to_lowercase());
        let (tmp, handle) = create_temp_file(parent_dir(&first), first_name.as_deref())
            .map_err(|e| cannot_create(&out.place(), e))?;
        out.tmp = tmp;
        out.file = Some(handle);
        Ok(out)
    }

    /// Path of the temporary file (for read-back verification after [`OutputFile::write_with`]).
    pub(crate) fn tmp(&self) -> &Path {
        &self.tmp
    }

    /// Writes through a 1 MiB `BufWriter`, flushes, `sync_all`s, and closes the handle before returning.
    pub(crate) fn write_with(
        &mut self,
        write: impl FnOnce(&mut std::io::BufWriter<std::fs::File>) -> Result<(), CliError>,
    ) -> Result<(), CliError> {
        let f = self.file.take().ok_or_else(|| {
            CliError::new(ExitCode::Runtime, "internal", "temporary output file handle was already consumed")
        })?;
        let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
        write(&mut w)?;
        let f = w.into_inner().map_err(|e| cannot_create(&self.place(), e.into_error()))?;
        f.sync_all().map_err(|e| cannot_create(&self.place(), e))
    }

    /// [`OutputFile::write_with`] for a `.folo` writer. That does not know the file, so a failed write gets its name here.
    /// `other` is for the rest.
    pub(crate) fn write_folo(
        &mut self,
        write: impl FnOnce(&mut std::io::BufWriter<std::fs::File>) -> folo_nn::Result<()>,
        other: impl FnOnce(folo_nn::Error) -> CliError,
    ) -> Result<(), CliError> {
        let place = self.place();
        self.write_with(|w| {
            write(w).map_err(|e| match e {
                folo_nn::Error::Io { source, .. } => cannot_create(&place, source),
                e => other(e),
            })
        })
    }

    /// Writes `bytes` directly to the temporary file handle, syncs, and closes it.
    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), CliError> {
        let place = self.place();
        self.write_with(|w| w.write_all(bytes).map_err(|e| cannot_create(&place, e)))
    }

    /// Atomically publishes the temporary file under its final name.
    pub(crate) fn publish(mut self) -> Result<PathBuf, CliError> {
        self.file.take();
        let published = match &self.given {
            Some(o) => folo_nn::io::publish_new(&self.tmp, o).map(|()| o.clone()),
            None => folo_nn::io::publish_free(&self.tmp, |n| self.name(n)),
        };
        published.map_err(|e| match &self.given {
            Some(o) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                exists(self.command, o, self.has_model)
            }
            _ => cannot_create(&self.place(), e),
        })
    }

    /// What a message calls the file. Without a given path it gets the first free name, which is open until it is
    /// published, and the usual name can be that of an older, intact file. So this names the folder then.
    fn place(&self) -> String {
        match &self.given {
            Some(o) => folo_api::json::path(o),
            None => format!("a new file in {}", folo_api::json::path(parent_dir(&self.model))),
        }
    }

    fn name(&self, n: u32) -> PathBuf {
        if let Some(o) = &self.given {
            return o.clone();
        }
        let stem =
            self.model.file_stem().map_or_else(|| "model".into(), |s| s.to_string_lossy().into_owned());
        let tag = if n == 1 { String::new() } else { format!("-{n}") };
        self.model.with_file_name(format!("{stem}{}{tag}.{}", self.suffix, self.ext))
    }
}

impl Drop for OutputFile {
    fn drop(&mut self) {
        self.file.take();
        let _ = std::fs::remove_file(&self.tmp);
    }
}

fn check_target(command: &str, o: &Path, has_model: bool) -> Result<(), CliError> {
    match std::fs::symlink_metadata(o) {
        Ok(m) if m.is_dir() => Err(match std::fs::OpenOptions::new().write(true).create_new(true).open(o) {
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => exists(command, o, has_model),
            Err(e) => io_error(o, e),
            Ok(_) => io_error(o, std::io::ErrorKind::IsADirectory.into()),
        }),
        Ok(_) => Err(exists(command, o, has_model)),
        Err(_) => Ok(()),
    }
}

fn exists(command: &str, o: &Path, has_model: bool) -> CliError {
    CliError::new(
        ExitCode::Runtime,
        "output_exists",
        format!("{} exists; {command} never overwrites", folo_api::json::path(o)),
    )
    .hint(if has_model {
        "pass another --output, or leave it out for a free name next to --model"
    } else {
        "pass another --out path, or remove the existing file first"
    })
}

fn io_error(o: &Path, e: std::io::Error) -> CliError {
    cannot_create(&folo_api::json::path(o), e)
}

fn cannot_create(place: &str, e: std::io::Error) -> CliError {
    CliError::new(ExitCode::Runtime, "io_error", format!("cannot create {place}: {e}"))
}

/// Shared header fields extracted by `world inspect` and `omni export --info`.
pub(crate) struct InspectSummary {
    pub(crate) kind: &'static str,
    pub(crate) precision: String,
    pub(crate) has_ema: bool,
    pub(crate) bytes: u64,
    pub(crate) params: u64,
    pub(crate) cm: folo_nn::io::CustomMetadata,
}

/// Open a `.folo` file, verify its `TaskKind` and refuse a damaged checkpoint, returning
/// `(file, source, custom_metadata)`. The caller loads the weights from `file`, so they are the
/// ones that were compared.
pub(crate) fn open_folo_for_export(
    model_path: &Path,
    expected_task: folo_nn::io::TaskKind,
    expected_label: &str,
    wrong_task_hint: &str,
    map_err: impl FnOnce(folo_nn::Error) -> CliError,
) -> Result<(folo_nn::io::FoloFile, &'static str, Option<folo_nn::io::CustomMetadata>), CliError> {
    let opened = folo_nn::io::FoloFile::open(model_path).map_err(map_err)?;
    if opened.task() != expected_task {
        return Err(CliError::new(
            ExitCode::Runtime,
            "invalid_weights",
            format!(
                "{} has folo.task = `{}`, expected `{expected_label}`",
                folo_api::json::path(model_path),
                opened.task()
            ),
        )
        .hint(wrong_task_hint));
    }
    check_weights(model_path, &opened, Reads::Averaged)
        .map_err(|e| crate::engine::engine_error("export", e))?;
    let (source, metadata) =
        (if opened.has_ema() { "ema" } else { "model" }, opened.as_custom_metadata().cloned());
    Ok((opened, source, metadata))
}

/// Write exported tensors to an already-staged [`OutputFile`], returning `(published_path, file_bytes)`.
pub(crate) fn write_folo_to_output(
    mut output: OutputFile,
    command: &'static str,
    fm: &folo_nn::io::FileMetadata,
    model: &dyn folo_nn::Module,
    dtype: folo_nn::io::FloatDType,
) -> Result<(PathBuf, u64), CliError> {
    let tensors: Vec<_> = model.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor)).collect();
    output.write_folo(
        |w| folo_nn::io::write_export_any(w, fm, tensors, dtype, false),
        |e| crate::engine::engine_error(command, e.into()),
    )?;
    let published = output.publish()?;
    let bytes = std::fs::metadata(&published).map(|m| m.len()).unwrap_or(0);
    Ok((published, bytes))
}

/// Write exported tensors atomically via [`OutputFile`], returning `(published_path, file_bytes)`.
pub(crate) fn write_exported_folo(
    command: &'static str,
    model_path: &Path,
    output_path: Option<PathBuf>,
    suffix: &'static str,
    fm: &folo_nn::io::FileMetadata,
    model: &dyn folo_nn::Module,
    dtype: folo_nn::io::FloatDType,
) -> Result<(PathBuf, u64), CliError> {
    write_folo_to_output(
        OutputFile::new(command, model_path, output_path, suffix, "folo")?,
        command,
        fm,
        model,
        dtype,
    )
}

/// Move a loaded module to `device` (when non-CPU) and switch it to eval mode.
pub(crate) fn place_eval<M: folo_nn::Module>(
    model: &mut M,
    device: folo_core::Device,
    map_err: impl FnOnce(folo_nn::Error) -> CliError,
) -> Result<(), CliError> {
    if !device.is_cpu() {
        model.to_device(device).map_err(map_err)?;
    }
    model.eval();
    Ok(())
}

/// Build a capped `invalid_weights` runtime error with an actionable recovery hint.
pub(crate) fn invalid_weights_err(path: &Path, detail: &str, hint: &str) -> CliError {
    crate::bench::rt_err(
        "invalid_weights",
        folo_api::codes::cap(
            &format!("{} {detail}", folo_api::json::path(path)),
            folo_api::codes::MAX_MESSAGE_CHARS,
        ),
    )
    .hint(hint)
}

/// Read common inspection header fields (`kind`, `precision`, `has_ema`, `bytes`, `params`, `CustomMetadata`).
pub(crate) fn read_inspect_summary(
    path: &Path,
    kind_label: &str,
    skip_buffer: impl Fn(&str) -> bool,
    map_err: impl FnOnce(folo_nn::Error) -> CliError,
) -> Result<InspectSummary, CliError> {
    let file = folo_nn::io::FoloFile::open(path).map_err(map_err)?;
    let cm = file
        .as_custom_metadata()
        .ok_or_else(|| {
            CliError::new(
                ExitCode::Runtime,
                "invalid_weights",
                format!("{kind_label} `.folo` file is missing custom metadata"),
            )
        })?
        .clone();
    let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let params = crate::world::count_model_params(&file, skip_buffer);
    Ok(InspectSummary {
        kind: cm.kind.as_str(),
        precision: cm.dtype.as_str().to_ascii_lowercase(),
        has_ema: file.has_ema(),
        bytes,
        params,
        cm,
    })
}

/// Checks that a `.folo` model path exists, returning `NotFound` (`world_model_not_found` or `model_not_found`).
pub(crate) fn require_model_exists(path: &Path, world: bool, hint: &str) -> Result<(), CliError> {
    if path.exists() {
        return Ok(());
    }
    let msg = format!("{} does not exist", folo_api::json::path(path));
    let err = if world {
        crate::bench::not_found_err("world_model_not_found", msg)
    } else {
        crate::bench::not_found_err("model_not_found", msg)
    };
    Err(err.hint(hint))
}

/// Maps `f16` / `f32` export choice to `(FloatDType, filename_suffix, format_name, dtype_str)`.
pub(crate) fn export_dtype_info(
    is_f16: bool,
) -> (folo_nn::io::FloatDType, &'static str, &'static str, &'static str) {
    if is_f16 {
        (folo_nn::io::FloatDType::F16, "-f16", "folo-f16", "f16")
    } else {
        (folo_nn::io::FloatDType::F32, "-f32", "folo-f32", "f32")
    }
}

/// Formats an action space description, falling back to `Debug` formatting of the config.
pub(crate) fn action_description(
    space: Option<&folo_data::world::ActionSpace>,
    fallback: &impl std::fmt::Debug,
) -> String {
    match space {
        Some(s) => crate::world::describe_action_space(s),
        None => format!("{fallback:?}"),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::Ordering;

    use folo_test_support::TestDir;

    use super::{NEXT_TEMP, OutputFile, StagedFile, dir_names, write_atomic};
    use crate::output::{CliError, ExitCode};

    fn fixture(tag: &str) -> (TestDir, PathBuf) {
        let dir = TestDir::new(tag);
        let model = dir.join("best.folo");
        std::fs::write(&model, b"model").unwrap();
        (dir, model)
    }

    fn names(dir: &TestDir) -> Vec<String> {
        dir_names(dir.path())
    }

    #[test]
    fn existing_output_skips_the_writer() {
        let (dir, model) = fixture("cli-output-preflight");
        let err = OutputFile::write_explicit("weights tables", &model, false, &[], |_| {
            panic!("an existing output must be rejected before streaming")
        })
        .unwrap_err();
        assert_eq!(err.code, "output_exists");
        assert_eq!(names(&dir), ["best.folo"]);
    }

    #[test]
    fn a_killed_export_leaves_its_output_absent_or_complete_never_empty() {
        let (dir, model) = fixture("cli-output-killed");
        let out = dir.join("new.onnx");
        for (step, data) in
            [(0, None), (1, Some(&b"ha"[..])), (2, Some(&b"done"[..])), (3, Some(&b"done"[..]))]
        {
            let mut f = OutputFile::new("export", &model, Some(out.clone()), "", "onnx").unwrap();
            if let Some(b) = data {
                f.write_bytes(b).unwrap();
            }
            if step == 3 {
                assert_eq!(
                    (f.publish().unwrap(), std::fs::read(&out).unwrap()),
                    (out.clone(), b"done".to_vec())
                );
                continue;
            }
            f.file.take();
            std::mem::forget(f);
            assert!(!out.exists(), "step {step}: the output exists before the export finished");
            assert!(
                names(&dir)
                    .iter()
                    .all(|n| n == "best.folo" || (n.starts_with(".folo-") && n.ends_with(".tmp")))
            );
        }
        assert_eq!(names(&dir).iter().filter(|n| n.ends_with(".tmp")).count(), 3, "{:?}", names(&dir));
        std::fs::remove_file(&out).unwrap();
        let mut retry = OutputFile::new("export", &model, Some(out.clone()), "", "onnx").unwrap();
        retry.write_bytes(b"again").unwrap();
        assert_eq!((retry.publish().unwrap(), std::fs::read(&out).unwrap()), (out, b"again".to_vec()));
    }

    #[test]
    fn failed_write_cleans_up_temp_file_and_leaves_no_output() {
        let (dir, model) = fixture("cli-output-write-fail");
        let out = dir.join("failed.onnx");
        {
            let mut file = OutputFile::new("export", &model, Some(out.clone()), "", "onnx").unwrap();
            let err = file
                .write_with(|w| {
                    w.write_all(b"partial")
                        .map_err(|e| CliError::new(ExitCode::Runtime, "io_error", e.to_string()))?;
                    Err(CliError::new(ExitCode::Runtime, "io_error", "simulated write error"))
                })
                .unwrap_err();
            assert_eq!(err.code, "io_error");
        }
        assert!(!out.exists(), "failed write must not publish output");
        assert_eq!(names(&dir), ["best.folo"], "temp file must be removed on failure");
    }

    #[test]
    fn concurrent_exports_never_replace_a_finished_file() {
        let (dir, model) = fixture("cli-output-race");
        let out = dir.join("new.onnx");
        let mut a = OutputFile::new("export", &model, Some(out.clone()), "", "onnx").unwrap();
        let mut b = OutputFile::new("export", &model, Some(out.clone()), "", "onnx").unwrap();
        a.write_bytes(b"a").unwrap();
        b.write_bytes(b"b").unwrap();
        a.publish().unwrap();
        assert_eq!(b.publish().unwrap_err().code, "output_exists");
        assert_eq!(std::fs::read(&out).unwrap(), b"a");

        let mut c = OutputFile::new("export", &model, None, "-f16", "folo").unwrap();
        let mut d = OutputFile::new("export", &model, None, "-f16", "folo").unwrap();
        c.write_bytes(b"c").unwrap();
        d.write_bytes(b"d").unwrap();
        assert_eq!(d.publish().unwrap(), dir.join("best-f16.folo"));
        assert_eq!(c.publish().unwrap(), dir.join("best-f16-2.folo"));
        assert_eq!(names(&dir), ["best-f16-2.folo", "best-f16.folo", "best.folo", "new.onnx"]);
    }

    #[test]
    fn long_and_temp_colliding_output_names_succeed() {
        let (dir, model) = fixture("cli-output-names");
        let long = dir.join(format!("{}.onnx", "q".repeat(250)));
        let mut f = OutputFile::new("export", &model, Some(long.clone()), "", "onnx").unwrap();
        f.write_bytes(b"done").unwrap();
        assert_eq!((f.publish().unwrap(), std::fs::read(&long).unwrap()), (long, b"done".to_vec()));

        let tmp_name =
            dir.join(format!(".folo-{}-{}.tmp", std::process::id(), NEXT_TEMP.load(Ordering::Relaxed)));
        let mut f = OutputFile::new("export", &model, Some(tmp_name.clone()), "", "onnx").unwrap();
        assert_ne!(f.tmp(), tmp_name);
        f.write_bytes(b"done").unwrap();
        assert_eq!(f.publish().unwrap(), tmp_name);
        assert_eq!((std::fs::read(&tmp_name).unwrap(), names(&dir).len()), (b"done".to_vec(), 3));
    }

    #[test]
    fn errors_name_the_output_as_before() {
        let (dir, model) = fixture("cli-output-errors");
        let folder = dir.join("folder");
        std::fs::create_dir(&folder).unwrap();
        let e = OutputFile::new("export", &model, Some(folder.clone()), "", "onnx").err().unwrap();
        let p = folo_api::json::path(&folder);
        let (code, start) = if cfg!(windows) {
            ("io_error", format!("cannot create {p}: "))
        } else {
            ("output_exists", format!("{p} exists"))
        };
        assert_eq!(e.code, code);
        assert!(e.message.starts_with(&start), "{}", e.message);

        let missing = dir.join("nope").join("x.onnx");
        let e = OutputFile::new("export", &model, Some(missing.clone()), "", "onnx").err().unwrap();
        assert_eq!(e.code, "io_error");
        assert!(
            e.message.starts_with(&format!("cannot create {}: ", folo_api::json::path(&missing)))
                && !e.message.contains(".tmp"),
            "{}",
            e.message
        );

        std::fs::write(dir.join("taken.onnx"), b"old").unwrap();
        let e = OutputFile::new("export", &model, Some(dir.join("taken.onnx")), "", "onnx").err().unwrap();
        assert_eq!(e.code, "output_exists");
        assert_eq!(std::fs::read(dir.join("taken.onnx")).unwrap(), b"old");
    }

    #[test]
    fn write_new_replaces_atomically_handles_long_names_and_cleans_up_on_error() {
        let dir = TestDir::new("infer-write-new");
        let dst = dir.join("out.png");
        write_atomic(&dst, b"first").unwrap();
        assert_eq!(std::fs::read(&dst).unwrap(), b"first");
        write_atomic(&dst, b"second").unwrap();
        assert_eq!(
            (std::fs::read(&dst).unwrap(), dir_names(dir.path())),
            (b"second".to_vec(), vec!["out.png".into()])
        );

        let (src, linked) = (dir.join("source.png"), dir.join("linked.png"));
        std::fs::write(&src, b"original").unwrap();
        std::fs::hard_link(&src, &linked).unwrap();
        write_atomic(&linked, b"annotated").unwrap();
        assert_eq!(
            (std::fs::read(&src).unwrap(), std::fs::read(&linked).unwrap()),
            (b"original".to_vec(), b"annotated".to_vec())
        );

        let long_dst = dir.join(format!("{}.png", "a".repeat(246)));
        write_atomic(&long_dst, b"long").unwrap();
        assert_eq!(std::fs::read(&long_dst).unwrap(), b"long");

        let colliding_name = format!("{}{}-0.tmp", folo_nn::io::TEMP_PREFIX, std::process::id());
        let colliding = dir.join(&colliding_name);
        let counter = std::sync::atomic::AtomicU64::new(0);
        StagedFile::write_with(&colliding, b"exact", &counter).unwrap().publish(&colliding).unwrap();
        assert_eq!(
            (counter.load(std::sync::atomic::Ordering::Relaxed), std::fs::read(&colliding).unwrap()),
            (2, b"exact".to_vec())
        );

        let existing_dir = dir.join("taken");
        std::fs::create_dir(&existing_dir).unwrap();
        assert!(write_atomic(&existing_dir, b"nope").is_err() && existing_dir.is_dir());
        drop(StagedFile::write(&dst, b"dropped").unwrap());
        assert_eq!(std::fs::read(&dst).unwrap(), b"second");
        assert!(dir_names(dir.path()).iter().all(|n| n == &colliding_name || !n.ends_with(".tmp")));
    }
}
