//! Atomic, no-overwrite output files for `export`, `quantize`, and `bench compare`: writes into a sibling
//! `.folo-<pid>-<n>.tmp` file via its exclusively created handle, then publishes with `publish_new` / `publish_free`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::output::{CliError, ExitCode};

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

fn create_temp_file(dir: &Path, skip_name: Option<&str>) -> std::io::Result<(PathBuf, std::fs::File)> {
    loop {
        let n = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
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
        let dir = first.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let first_name = first.file_name().map(|n| n.to_string_lossy().to_lowercase());
        let (tmp, handle) = create_temp_file(dir, first_name.as_deref()).map_err(|e| io_error(&first, e))?;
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
        let target = self.name(1);
        let f = self.file.take().ok_or_else(|| {
            CliError::new(ExitCode::Runtime, "internal", "temporary output file handle was already consumed")
        })?;
        let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
        write(&mut w)?;
        let f = w.into_inner().map_err(|e| io_error(&target, e.into_error()))?;
        f.sync_all().map_err(|e| io_error(&target, e))
    }

    /// Writes `bytes` directly to the temporary file handle, syncs, and closes it.
    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), CliError> {
        let target = self.name(1);
        self.write_with(|w| w.write_all(bytes).map_err(|e| io_error(&target, e)))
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
            _ => io_error(&self.name(1), e),
        })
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
    let hint = if has_model {
        "pass another --output, or leave it out for a free name next to --model"
    } else {
        "pass another --out path, or remove the existing file first"
    };
    CliError::new(
        ExitCode::Runtime,
        "output_exists",
        format!("{} exists; {command} never overwrites", folo_api::json::path(o)),
    )
    .hint(hint)
}

fn io_error(o: &Path, e: std::io::Error) -> CliError {
    CliError::new(ExitCode::Runtime, "io_error", format!("cannot create {}: {e}", folo_api::json::path(o)))
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::Ordering;

    use folo_test_support::TestDir;

    use super::{NEXT_TEMP, OutputFile};
    use crate::output::{CliError, ExitCode};

    fn fixture(tag: &str) -> (TestDir, PathBuf) {
        let dir = TestDir::new(tag);
        let model = dir.join("best.folo");
        std::fs::write(&model, b"model").unwrap();
        (dir, model)
    }

    fn names(dir: &TestDir) -> Vec<String> {
        let mut n: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        n.sort();
        n
    }

    #[test]
    fn a_killed_export_leaves_its_output_absent_or_complete_never_empty() {
        let (dir, model) = fixture("cli-output-killed");
        let out = dir.join("new.onnx");
        for step in 0..4 {
            let mut killed = OutputFile::new("export", &model, Some(out.clone()), "", "onnx").unwrap();
            if step == 1 {
                killed.write_bytes(b"ha").unwrap();
            } else if step >= 2 {
                killed.write_bytes(b"done").unwrap();
            }
            if step == 3 {
                assert_eq!(killed.publish().unwrap(), out);
                assert_eq!(std::fs::read(&out).unwrap(), b"done");
                continue;
            }
            killed.file.take();
            std::mem::forget(killed);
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
        assert_eq!(retry.publish().unwrap(), out);
        assert_eq!(std::fs::read(&out).unwrap(), b"again");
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
    fn an_output_name_as_long_as_the_file_system_allows_is_written() {
        let (dir, model) = fixture("cli-output-long");
        let out = dir.join(format!("{}.onnx", "q".repeat(250)));
        let mut file = OutputFile::new("export", &model, Some(out.clone()), "", "onnx").unwrap();
        file.write_bytes(b"done").unwrap();
        assert_eq!(file.publish().unwrap(), out);
        assert_eq!(std::fs::read(&out).unwrap(), b"done");
    }

    #[test]
    fn an_output_named_like_the_next_temporary_file_is_not_written_through_it() {
        let (dir, model) = fixture("cli-output-tmp-name");
        let out = dir.join(format!(".folo-{}-{}.tmp", std::process::id(), NEXT_TEMP.load(Ordering::Relaxed)));
        let mut file = OutputFile::new("export", &model, Some(out.clone()), "", "onnx").unwrap();
        assert_ne!(file.tmp(), out);
        file.write_bytes(b"done").unwrap();
        assert_eq!(file.publish().unwrap(), out);
        assert_eq!(std::fs::read(&out).unwrap(), b"done");
        assert_eq!(names(&dir).len(), 2, "{:?}", names(&dir));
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
}
